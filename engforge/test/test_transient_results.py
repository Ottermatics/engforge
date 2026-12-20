"""A value evaluated over time is a result of a run, read with a query.

A problem that does not march (an eval, a solve, a search) holds no value over time of its own: a run
of its step marches the states and puts them back, so at the problem's read the states (and every
value that reads them: a property, a rate, a field a signal or a procedure writes from them) are where
the step started. Its declarations reading such a value plainly, of its own system
(``obj="quality"``) or of a problem its steps ran, at any depth (``SUM(inner.J)``, where ``inner`` ran
inside ``mid``), are refused, naming the query that reads the runs from the record by their label
(``runs.quality[-1]``, ``runs.J[-1, inner=-1]`` where inner ran several steps): when its points start
where a laid-out child marches, at the first read where only a run of the step showed it. What the problem
itself sets (its unknowns, its inputs) is its own and read as it is; so is a state nothing marched, a
state a run kept, and a state read inside a march (its time is the march's). A simulate that keeps its
march inside a march of the same states is refused. A solve or a search whose objective took one value
at every point it tried warns once.

A warm start is always possible: runs from one kept start, each putting back what it did, and runs
chained, each going on from where the one before ended."""

import math
import unittest
import warnings

import numpy as np

from engforge import System, forge, field, Signal, Slot, Solver, Time
from engforge.problem import IllegalArgument
from engforge.properties import system_property
from engforge.test.test_repeat_scope import Lg, Site, Basin, Trap, clean, sites


def body(s, proc, **kw):
    while proc.next():
        s.simulate(endtime=0.5, dt=0.1, name="runs", **kw)()


@forge
class Tank(System):
    """dh/dt = q - h; a post signal copies h into copy_post, a post procedure keeps its peak"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    copy_post: float = field(default=0.0)
    peak: float = field(default=0.0)
    fill = Time.integrate("h", "dh")
    feed_post = Signal.define("copy_post", "h", mode="post")

    @system_property
    def dh(self) -> float:
        return self.q - self.h

    @Solver.procedure(mode="post")
    def track(self):
        self.peak = max(self.peak, self.h)


@forge
class Capped(System):
    """dh/dt = q - h; a limit (selected by combos="cap") reads h: hmax >= h"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    hmax: float = field(default=0.5)
    fill = Time.integrate("h", "dh")
    qv = Solver.declare_var("q", combos="cap")
    qv.add_var_constraint(0.0, "min", combos="cap")
    qv.add_var_constraint(5.0, "max", combos="cap")
    lim = Solver.constraint_inequality("hmax", "h", combos="cap")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class SeenTank(Tank):
    """its step code copies h into seen at every step"""

    seen: float = field(default=0.0)

    @Solver.procedure(mode="each")
    def look(self):
        self.seen = self.h


@forge
class CopiedTank(Tank):
    """a pre signal copies h into copy_pre too"""

    copy_pre: float = field(default=0.0)
    feed_pre = Signal.define("copy_pre", "h")


#: what the step code of `Legs` saw: each leg's rows
LEGS = []


@forge
class Legs(Basin):
    """its step code (selected by combos="legs") runs two kept transients, one after the other"""

    @Solver.procedure(mode="each", combos="legs")
    def legs(self):
        one = yield self.simulate(time=0.5, dt=0.25, revert=False, name="leg1")
        two = yield self.simulate(time=0.5, dt=0.25, revert=False, name="leg2")
        LEGS.append((one.dataframe, two.dataframe))


@forge
class NamedLegs(Basin):
    """its step code (selected by combos="named") gives two transients it names itself: a kept second,
    then a second from where it ended"""

    @Solver.procedure(mode="each", combos="named")
    def legs(self):
        yield self.simulate(time=0.5, dt=0.25, revert=False, name="leg1")
        yield self.simulate(time=0.5, dt=0.25, name="leg2")


TABLE = [0.0]


@forge
class LgT(Lg):
    """a pre procedure the access map cannot follow (it reads a module-level table)"""

    extra: float = field(default=0.0)

    @Solver.procedure(mode="pre")
    def bump(self):
        self.extra = TABLE[0]


H0 = 1 - math.exp(-1.0)  # Basin's h after a second at q = 1 from h = 0
E = math.exp(-0.5)
COLD = 0.75 / (1 - E)  # 2 (q (1 - e^-0.5)) = 1.5: two half-second runs from h = 0
WARM = (0.75 - H0 * E) / (1 - E)  # 2 (q + (H0 - q) e^-0.5) = 1.5: from the warm state


class TestTransientReadsAreRefused(unittest.TestCase):
    def test_a_loop_reading_the_marched_value_of_its_own_system_is_refused(self):
        # (obj="quality" would read 0.0 at every candidate, J put back)
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="quality") as proc:
                body(s, proc)
        text = str(said.exception)
        self.assertIn("over time", text)
        self.assertIn("runs.quality", text)
        self.assertEqual((s.kp, s.J), (1.0, 0.0))
        self.assertTrue(clean())

    def test_the_laid_out_form_is_refused_when_its_points_start(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.search(vars="kp", obj="quality", config={"options": {"maxiter": 1, "popsize": 3, "seed": 0}}) as pb:
                pb.simulate(endtime=0.5, dt=0.1, name="runs")
        self.assertIn("runs.quality", str(said.exception))
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())

    def test_the_refusal_names_the_declaration_that_reads_the_state(self):
        # (a declared limit reads h; the runs march it in the loop body, or laid out)
        for laid in (False, True):
            c = Capped()
            with self.assertRaises(IllegalArgument, msg=laid) as said:
                with c.solve(combos="cap", obj="(q - 2.0)**2") as p:
                    if laid:
                        p.simulate(endtime=1.0, dt=0.1, name="runs")
                    while p.next():
                        if not laid:
                            c.simulate(endtime=1.0, dt=0.1, name="runs")()
            text = str(said.exception)
            self.assertTrue(text.startswith("the limit 'lim': h is evaluated over time"), (laid, text[:60]))
            self.assertIn("runs.h[-1]", text, laid)
            self.assertTrue(clean())

    def test_a_state_a_rate_and_a_property_two_links_away_are_all_refused(self):
        for obj in ("J", "dJ", "u**2", "quality + kp"):
            s = Lg(site=Site())
            with self.assertRaises(IllegalArgument, msg=obj) as said:
                with s.solve(vars="kp", obj=obj) as proc:
                    body(s, proc)
            self.assertIn("over time", str(said.exception), obj)
            self.assertTrue(clean())

    def test_a_nested_problems_marched_value_read_by_its_name_is_refused(self):
        # (SUM(inner.J) would read 0.0 at every candidate)
        for value in ("J", "x", "dJ", "quality"):
            s = Lg(site=Site())
            with self.assertRaises(IllegalArgument, msg=value) as said:
                with s.solve(vars="kp", obj=f"SUM(inner.{value})") as pb:
                    with pb.solve(vars="kf", obj="SUM(runs.quality[-1])", name="inner") as inner:
                        inner.simulate(endtime=0.5, dt=0.1, name="runs")
            self.assertIn(f"runs.{value}[-1, inner=-1]", str(said.exception))
            self.assertEqual((s.kp, s.kf), (1.0, 0.0))
            self.assertTrue(clean())

    def test_the_nested_loop_form_is_refused_at_the_first_read(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(inner.J)") as outer:
                while outer.next():
                    with s.solve(vars="kf", obj="SUM(runs.quality[-1])", name="inner") as inner:
                        body(s, inner)
        self.assertIn("runs.J[-1, inner=-1]", str(said.exception))
        self.assertTrue(clean())

    def test_the_query_it_names_works(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="runs.quality[-1]") as proc:
            body(s, proc)
        laid = Lg(site=Site())
        with laid.solve(vars="kp", obj="SUM(runs.quality[-1])") as pb:
            pb.simulate(endtime=0.5, dt=0.1, name="runs")
        self.assertEqual(s.kp, laid.kp)
        self.assertNotEqual(s.kp, 1.0)


class TestWhatTheProblemSetsIsItsOwn(unittest.TestCase):
    def test_a_steady_solve_of_its_own_state_runs(self):
        b = Basin(q=2.0)
        b.solve(dxdt=0)()  # (every state an unknown, its rate an equation: h = q)
        self.assertAlmostEqual(b.h, 2.0, places=6)
        with b.solve(dxdt=0, q=3.0) as proc:
            while proc.next():
                b.simulate(dt=0.5, endtime=1.0, name="runs")()  # (a run of its steps marches h)
        self.assertAlmostEqual(b.h, 3.0, places=6)

    def test_a_rate_other_than_zero_is_refused(self):
        for given in ({"dh": 0.5}, {"h": 0.5}, 0.5):
            with self.assertRaises(IllegalArgument) as said:
                Basin(q=1.0).solve(dxdt=given)()
            self.assertIn("dxdt", str(said.exception))

    def test_a_state_given_as_an_input_is_the_problems_own(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="(u - 0.25)**2", x=0.5) as proc:
            body(s, proc)
        self.assertAlmostEqual(s.kp, 0.5, places=4)

    def test_a_state_nothing_marches_is_read_as_it_is(self):
        s = Lg(site=Site(), x=0.5)
        s.solve(vars="kp", obj="(u - 0.25)**2")()
        self.assertAlmostEqual(s.kp, 0.5, places=4)

    def test_a_solve_inside_a_march_reads_the_state_at_the_marchs_time(self):
        s = Lg(site=Site())
        seen = []
        with s.simulate(endtime=0.3, dt=0.1) as proc:
            while proc.next():
                out = s.solve(vars="kf", obj="(u - 1.0)**2")()
                seen.append(out["output"][0]["Xans"]["kf"])
        self.assertEqual(len(seen), 4)
        self.assertGreater(seen[-1], seen[0])  # u = kp (r - x) + kf r, x grows: kf grows
        self.assertTrue(clean())


class TestInsideAMarch(unittest.TestCase):
    """a problem inside a march reads the march's state at its time; a state a run inside the problem
    marched and put back is refused there as anywhere"""

    def test_the_loop_in_the_body_of_another_systems_march_is_refused(self):
        s, b = Lg(site=Site()), Basin(q=1.0)
        with self.assertRaises(IllegalArgument) as said:
            with b.simulate(endtime=0.2, dt=0.1) as march:
                while march.next():
                    with s.solve(vars="kp", obj="quality") as proc:
                        body(s, proc)
        self.assertIn("runs.quality", str(said.exception))
        self.assertEqual((s.kp, s.J, b.h), (1.0, 0.0, 0.0))
        self.assertTrue(clean())

    def test_the_loop_in_the_body_of_its_own_systems_march_is_refused(self):
        # (it would read the march's quality at each output time, 0.0, 0.100, 0.184, not the runs')
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.simulate(endtime=0.2, dt=0.1) as march:
                while march.next():
                    with s.solve(vars="kp", obj="quality") as proc:
                        body(s, proc)
        self.assertIn("runs.quality", str(said.exception))
        self.assertTrue(clean())

    def test_the_laid_out_form_in_a_march_is_refused_when_its_points_start(self):
        s, b = Lg(site=Site()), Basin(q=1.0)
        with self.assertRaises(IllegalArgument) as said:
            with b.simulate(endtime=0.1, dt=0.1) as march:
                while march.next():
                    with s.solve(vars="kp", obj="quality") as pb:
                        pb.simulate(endtime=0.5, dt=0.1, name="runs")
        self.assertIn("runs.quality", str(said.exception))
        self.assertTrue(clean())

    def test_a_state_only_the_march_around_marches_is_read_at_its_time(self):
        # (its runs march another system: what it reads of its own system is the march's state)
        s, b = Lg(site=Site()), Basin(q=1.0)
        seen = []
        with s.simulate(endtime=0.2, dt=0.1) as march:
            while march.next():
                with s.solve(vars="kf", obj="(u - 1.0)**2") as proc:
                    while proc.next():
                        b.simulate(endtime=0.25, dt=0.25, name="runs")()
                seen.append(proc.result.cases[-1].output["Xans"]["kf"])
        self.assertEqual(len(seen), 3)
        self.assertGreater(seen[-1], seen[0])  # u = kp (r - x) + kf r, x grows: kf grows
        self.assertTrue(clean())


class TestWhatAnyPhaseWritesFromAState(unittest.TestCase):
    """a field a post signal, a post procedure or step code writes from a state is a value over time
    too"""

    def test_a_field_a_post_signal_or_a_post_procedure_writes_from_a_state_is_refused(self):
        for obj in ("(copy_post - 0.5)**2", "(peak - 0.5)**2"):
            t = Tank()
            with self.assertRaises(IllegalArgument, msg=obj) as said:
                with t.solve(vars="q", obj=obj) as proc:
                    while proc.next():
                        t.simulate(endtime=1.0, dt=0.25, name="runs")()
            self.assertIn("over time", str(said.exception), obj)
            self.assertEqual((t.q, t.copy_post, t.peak), (1.0, 0.0, 0.0))
            self.assertTrue(clean())

    def test_a_field_step_code_writes_from_a_state_is_refused(self):
        t = SeenTank()
        with self.assertRaises(IllegalArgument) as said:
            with t.solve(vars="q", obj="(seen - 0.5)**2") as proc:
                while proc.next():
                    t.simulate(endtime=1.0, dt=0.25, name="runs")()
        self.assertIn("over time", str(said.exception))
        self.assertTrue(clean())

    def test_the_runs_read_by_name_give_the_answer(self):
        t = Tank()
        with t.solve(vars="q", obj="(runs.copy_post[-1] - 0.5)**2") as proc:
            while proc.next():
                t.simulate(endtime=1.0, dt=0.25, name="runs")()
        self.assertAlmostEqual(proc.result.cases[-1].output["Xans"]["q"], 0.5 / (1 - math.exp(-1.0)), places=5)
        self.assertTrue(clean())


class TestAFlatObjectiveWarns(unittest.TestCase):
    def test_a_solve_whose_objective_never_changed_warns_once_naming_what_it_reads(self):
        s = Lg(site=Site())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s.solve(vars="kp", obj="(r - 2.0)**2")()
        flat = [w for w in caught if "one value" in str(w.message)]
        self.assertEqual(len(flat), 1, [str(w.message) for w in caught])
        self.assertIn("(r - 2.0)**2", str(flat[0].message))

    def test_an_objective_that_moves_does_not_warn(self):
        s = Lg(site=Site())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s.solve(vars="kp", obj="(kp - 2.0)**2")()
        self.assertFalse([w for w in caught if "one value" in str(w.message)])


def first_row(run):
    row = run.dataframe.iloc[0]
    return float(row["time"]), float(row["h"])


def last_row(run):
    row = run.dataframe.iloc[-1]
    return float(row["time"]), float(row["h"])


class TestWarmStartBothWays(unittest.TestCase):
    """(a) reverting: "a bunch of transients from the same start condition"; (b) chaining: "extending
    them with others where keeping the state warm is physically accurate" """

    def test_reverting_transients_from_one_kept_warm_start(self):
        b = Basin()
        starts = []
        with b.solve(vars="q", obj="(SUM(runs.h[-1]) - 1.5)**2") as proc:
            b.simulate(time=1.0, dt=0.5, revert=False)()  # the warm start, kept
            warm = (b.time, b.h)
            while proc.next():
                for _ in range(2):  # two transients from the same start
                    run = b.simulate(time=0.5, dt=0.25, name="runs")()
                    starts.append(first_row(run) + (b.time, b.h))  # (and back there after it)
        self.assertEqual(warm[0], 1.0)
        self.assertAlmostEqual(warm[1], H0, places=6)
        self.assertGreater(len(starts), 4)
        for t, h, t_after, h_after in starts:
            self.assertEqual((t, h), warm)  # the clock and the state at each run's start
            self.assertEqual((t_after, h_after), warm)
        self.assertAlmostEqual(b.q, WARM, places=4)
        self.assertTrue(clean())

    def test_chained_transients_in_the_loop_body(self):
        b = Basin()
        legs = []
        with b.solve(vars="q", obj="(h - 0.6)**2") as proc:
            while proc.next():
                one = b.simulate(time=0.5, dt=0.25, revert=False, name="leg1")()
                two = b.simulate(time=0.5, dt=0.25, revert=False, name="leg2")()
                legs.append((one, two))
        for one, two in legs:
            self.assertEqual(first_row(one)[0], 0.0)  # (each step starts from the solve's start)
            self.assertEqual(first_row(two), last_row(one))  # time and state go on
            self.assertEqual(last_row(two)[0], 1.0)
        self.assertAlmostEqual(b.q, 0.6 / H0, places=4)  # h(1) = q (1 - e^-1)
        self.assertTrue(clean())

    def test_chained_transients_in_step_code(self):
        del LEGS[:]
        b = Legs()
        b.solve(vars="q", obj="(h - 0.6)**2", combos="legs")()
        self.assertGreater(len(LEGS), 2)
        for one, two in LEGS:
            self.assertEqual(float(one["time"].iloc[0]), 0.0)
            self.assertEqual((float(two["time"].iloc[0]), float(two["h"].iloc[0])), (float(one["time"].iloc[-1]), float(one["h"].iloc[-1])))
        self.assertAlmostEqual(b.q, 0.6 / H0, places=4)
        self.assertTrue(clean())

    def test_chained_transients_in_the_block_before_the_steps(self):
        b = Basin()
        starts = []
        with b.solve(vars="q", obj="(SUM(runs.h[-1]) - 1.5)**2") as proc:
            one = b.simulate(time=0.5, dt=0.25, revert=False)()
            two = b.simulate(time=0.5, dt=0.25, revert=False)()
            while proc.next():
                for _ in range(2):
                    starts.append(first_row(b.simulate(time=0.5, dt=0.25, name="runs")()))
        self.assertEqual(first_row(two), last_row(one))  # time and state go on
        for start in starts:
            self.assertEqual(start, last_row(two))  # the steps begin where the chain ended
        self.assertAlmostEqual(last_row(two)[1], H0, places=5)
        self.assertAlmostEqual(b.q, WARM, places=4)
        self.assertTrue(clean())


class TestAProblemStepCodeGivesIsReadByItsName(unittest.TestCase):
    """a problem step code gives with name= is read by that name, called, opened with no loop, or
    stepped"""

    def test_it_is_read_by_the_name_it_was_given_in_every_form(self):
        obj = "(leg2.h[-1] - 0.6)**2"  # (h after a second from h = 0: q (1 - e^-1))
        kw = dict(vars="q", obj=obj, combos="named", config={"options": {"maxiter": 20}})
        called = NamedLegs()
        called.solve(**kw)()
        opened = NamedLegs()
        with opened.solve(**kw):
            pass
        stepped = NamedLegs()
        with stepped.solve(**kw) as proc:
            while proc.next():
                pass
        self.assertAlmostEqual(called.q, 0.6 / H0, places=4)
        self.assertEqual((opened.q, stepped.q), (called.q, called.q))
        self.assertTrue(clean())

    def test_the_step_codes_own_name_reads_nothing_and_says_what_ran(self):
        b = NamedLegs()
        with self.assertRaises(IllegalArgument) as said:
            b.solve(vars="q", obj="(SUM(legs.h[-1]) - 0.6)**2", combos="named")()
        self.assertIn("leg1, leg2", str(said.exception))
        self.assertEqual((b.q, b.h, b.time), (1.0, 0.0, 0.0))
        self.assertTrue(clean())


class TestTheFixesTheRefusalsNameRun(unittest.TestCase):
    """each refusal whose message names a warm start, a kept run or a reverting run as its fix:
    followed literally, it runs and gives the answer of what it says"""

    def solve(self, block=None, body=None):
        b = Basin()
        with b.solve(vars="q", obj="(SUM(runs.h[-1]) - 1.5)**2") as proc:
            if block:
                block(b, proc)
            while proc.next():
                if body:
                    body(b)
                for _ in range(2):
                    b.simulate(time=0.5, dt=0.25, name="runs")()
        self.assertTrue(clean())
        return b.q

    def test_each_fix_the_refusal_of_a_reverting_run_before_the_steps_names(self):
        with self.assertRaises(IllegalArgument) as said:
            self.solve(block=lambda b, p: b.simulate(time=1.0, dt=0.5)())
        text = str(said.exception)
        for fix in ("while proc.next(): system.simulate(", "without the call", "revert=False", "before the with block"):
            self.assertIn(fix, text)
        # in the loop: it runs at every step and puts back, so the runs start cold
        self.assertAlmostEqual(self.solve(body=lambda b: b.simulate(time=1.0, dt=0.5, name="warm")()), COLD, places=4)
        # laid out, without the call: a child at every step, and it puts back
        self.assertAlmostEqual(self.solve(block=lambda b, p: p.simulate(time=1.0, dt=0.5, name="warm")), COLD, places=4)
        # kept: a warm start, the steps begin where it ends
        self.assertAlmostEqual(self.solve(block=lambda b, p: b.simulate(time=1.0, dt=0.5, revert=False)()), WARM, places=4)
        # before the with block: on its own, it puts back
        b = Basin()
        b.simulate(time=1.0, dt=0.5)()
        self.assertEqual((b.time, b.h), (0.0, 0.0))
        self.assertAlmostEqual(self.solve(), COLD, places=4)

    def test_each_fix_the_refusal_of_a_laid_out_child_called_in_the_block_names(self):
        with self.assertRaises(IllegalArgument) as said:
            self.solve(block=lambda b, p: p.simulate(time=1.0, dt=0.5, name="warm")())
        text = str(said.exception)
        self.assertIn("without the call", text)
        self.assertIn("revert=False", text)  # (the expressions do not read warm: a warm start applies)
        self.assertAlmostEqual(self.solve(block=lambda b, p: p.simulate(time=1.0, dt=0.5, name="warm")), COLD, places=4)
        self.assertAlmostEqual(self.solve(block=lambda b, p: b.simulate(time=1.0, dt=0.5, revert=False)()), WARM, places=4)
        # (where the expressions read it by name, only the spelling without the call applies)
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="(SUM(runs.h[-1]) - 1.5)**2") as proc:
                proc.simulate(time=0.5, dt=0.25, name="runs")()
        self.assertIn("without the call", str(said.exception))
        self.assertNotIn("revert=False", str(said.exception))
        with b.solve(vars="q", obj="(SUM(runs.h[-1]) - 0.75)**2") as proc:
            proc.simulate(time=0.5, dt=0.25, name="runs")
        self.assertAlmostEqual(b.q, COLD, places=4)
        self.assertTrue(clean())

    def test_the_refusal_of_a_second_kept_run_names_time_and_followed_the_runs_chain(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="(h - 0.6)**2") as proc:
                while proc.next():
                    b.simulate(endtime=0.5, dt=0.25, revert=False, name="leg1")()
                    b.simulate(endtime=0.5, dt=0.25, revert=False, name="leg2")()
        self.assertIn("time=", str(said.exception))
        self.assertEqual((b.time, b.h, b.q), (0.0, 0.0, 1.0))
        with b.solve(vars="q", obj="(h - 0.6)**2") as proc:
            while proc.next():
                b.simulate(time=0.5, dt=0.25, revert=False, name="leg1")()
                b.simulate(time=0.5, dt=0.25, revert=False, name="leg2")()
        self.assertAlmostEqual(b.q, 0.6 / H0, places=4)
        self.assertTrue(clean())

    def test_each_fix_the_input_watch_names_in_a_solves_body(self):
        t = Trap()  # q = (d - c)^2
        with self.assertRaises(IllegalArgument) as said:
            with t.solve(vars="d", obj="q") as proc:
                while proc.next():
                    t.eval(c=2.0, name="sub")()  # (it puts c back before q is read)
        text = str(said.exception)
        self.assertIn("revert=False", text)
        self.assertIn("sub.<value>", text)
        t = Trap()
        with t.solve(vars="d", obj="q") as proc:
            while proc.next():
                t.eval(c=2.0, name="sub", revert=False)()
        self.assertAlmostEqual(t.d, 2.0, places=4)
        t = Trap()
        with t.solve(vars="d", obj="sub.q") as proc:
            while proc.next():
                t.eval(c=2.0, name="sub")()
        self.assertAlmostEqual(t.d, 2.0, places=4)
        self.assertTrue(clean())


class TestTheTransientRefusalNamesWhatWorks(unittest.TestCase):
    """each query the refusal names, followed literally, runs and gives the answer"""

    def refused(self, body, obj="quality", system=None):
        s = system or Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj=obj) as proc:
                while proc.next():
                    body(s)
        self.assertTrue(clean())
        return str(said.exception)

    def kp(self, body, obj):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj) as proc:
            while proc.next():
                body(s)
        self.assertTrue(clean())
        return s.kp

    def laid(self, obj):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj) as pb:
            for site in sites():
                pb.simulate(site=site, endtime=0.5, dt=0.1, name="runs")
        self.assertTrue(clean())
        return s.kp

    def test_runs_of_several_names_are_named_by_their_pattern(self):
        def body(s):
            for name, site in zip(("run_cold", "run_hot"), sites()):
                s.simulate(site=site, endtime=0.5, dt=0.1, name=name)()

        text = self.refused(body)
        self.assertIn("MEAN(MEAN(run_*.quality[-10:], by=run))", text)
        self.assertIn("SUM(run_*.quality[-1])", text)
        self.assertNotIn("run_cold.quality", text)
        # (each named fix, followed, gives what its spelling by the runs' labels gives)
        self.assertEqual(
            self.kp(body, "SUM(run_*.quality[-1])"), self.kp(body, "SUM(run_cold.quality[-1], run_hot.quality[-1])")
        )
        self.assertEqual(
            self.kp(body, "MEAN(MEAN(run_*.quality[-10:], by=run))"),
            self.kp(body, "MEAN(MEAN(run_cold.quality[-10:], run_hot.quality[-10:], by=run))"),
        )

    def test_several_runs_of_one_name_are_named_with_sum_and_mean_and_no_own_clause(self):
        def body(s):
            for site in sites():
                s.simulate(site=site, endtime=0.5, dt=0.1, name="runs")()

        text = self.refused(body)
        self.assertIn("SUM(runs.quality[-1])", text)
        self.assertIn("MEAN(runs.quality[-1])", text)
        self.assertIn("MEAN(MEAN(runs.quality[-10:], by=run))", text)
        self.assertNotIn("this problem's own", text)
        # (followed, the loop gives the laid-out children's answer, bit for bit)
        self.assertEqual(self.kp(body, "SUM(runs.quality[-1])"), self.laid("SUM(runs.quality[-1])"))
        self.assertEqual(
            self.kp(body, "MEAN(MEAN(runs.quality[-10:], by=run))"), self.laid("MEAN(MEAN(runs.quality[-10:], by=run))")
        )

    def test_a_kept_run_inside_a_reverting_problem_is_named_by_its_label(self):
        # (wrap, an eval of one point, holds the run: it is read by its label, wherever it ran)
        def body(s):
            with s.eval(name="wrap") as wrap:
                while wrap.next():
                    s.simulate(endtime=0.5, dt=0.1, revert=False, name="runs")()

        text = self.refused(body)
        self.assertIn("runs.quality[-1]", text)
        self.assertNotIn("wrap.runs", text)
        self.assertNotIn("a run is labelled on its verb", text)

        def plain(s):
            s.simulate(endtime=0.5, dt=0.1, name="runs")()

        self.assertEqual(self.kp(body, "SUM(runs.quality[-1])"), self.kp(plain, "SUM(runs.quality[-1])"))
        self.assertEqual(self.kp(body, "runs.quality[-1]"), self.kp(plain, "runs.quality[-1]"))

    def test_the_runs_that_put_back_are_named_apart_from_one_that_kept(self):
        def body(s):
            s.simulate(site=Site(g=1.5), endtime=0.5, dt=0.1, name="look")()
            s.simulate(endtime=0.5, dt=0.1, revert=False, name="runs")()

        text = self.refused(body)
        self.assertIn("its runs (look) marched J and put it back", text)
        self.assertIn("it holds where runs ended (it kept its march)", text)
        self.assertIn("the run that kept it: runs.quality[-1]", text)

        # (followed: each run's own value, as each alone gives it; look puts back, so runs starts
        # where the step started)
        def look(s):
            s.simulate(site=Site(g=1.5), endtime=0.5, dt=0.1, name="look")()

        def kept(s):
            s.simulate(endtime=0.5, dt=0.1, revert=False, name="runs")()

        self.assertEqual(self.kp(body, "look.quality[-1]"), self.kp(look, "look.quality[-1]"))
        self.assertEqual(self.kp(body, "runs.quality[-1]"), self.kp(kept, "runs.quality[-1]"))

    def test_a_field_a_post_signal_copies_from_a_state_is_named_by_its_own_query(self):
        # (followed: TestWhatAnyPhaseWritesFromAState.test_the_runs_read_by_name_give_the_answer)
        for value in ("copy_post", "peak"):
            t = Tank()
            with self.assertRaises(IllegalArgument, msg=value) as said:
                with t.solve(vars="q", obj=f"({value} - 0.5)**2") as proc:
                    while proc.next():
                        t.simulate(endtime=1.0, dt=0.25, name="runs")()
            self.assertIn(f"runs.{value}", str(said.exception), value)
            self.assertTrue(clean())

    def test_a_nested_problems_runs_of_several_names_are_named_by_their_pattern(self):
        # (the refusal of a nested problem's value names every run below it, by their pattern)
        def body(s):
            with s.eval(name="inner") as inner:
                while inner.next():
                    for name, site in zip(("run_a", "run_b"), sites()):
                        s.simulate(site=site, endtime=0.5, dt=0.1, name=name)()

        text = self.refused(body, obj="SUM(inner.quality)")
        self.assertIn("SUM(run_*.quality[-1])", text)
        self.assertNotIn("run_a.quality", text)
        self.assertEqual(
            self.kp(body, "SUM(run_*.quality[-1])"), self.kp(body, "SUM(run_a.quality[-1], run_b.quality[-1])")
        )


class TestThroughANestedName(unittest.TestCase):
    """a nested problem's value: the rule follows its properties, signals and procedures:
    SUM(inner.copy_post), a field a post signal copies from a state, is refused, naming its runs'"""

    def test_a_field_a_signal_or_a_procedure_writes_from_a_state_read_through_a_nested_name_is_refused(self):
        for value in ("copy_pre", "copy_post", "peak"):
            t = CopiedTank()
            with self.assertRaises(IllegalArgument, msg=value) as said:
                with t.solve(vars="q", obj=f"(SUM(inner.{value}) - 0.5)**2") as proc:
                    while proc.next():
                        with t.eval(name="inner") as inner:
                            while inner.next():
                                t.simulate(endtime=1.0, dt=0.25, name="runs")()
            self.assertIn(f"runs.{value}[-1]", str(said.exception), value)
            self.assertEqual(t.q, 1.0)
            self.assertTrue(clean())

    def test_the_laid_out_form_is_refused_at_the_first_read(self):
        t = CopiedTank()
        with self.assertRaises(IllegalArgument) as said:
            with t.solve(vars="q", obj="(SUM(inner.copy_post) - 0.5)**2") as pb:
                with pb.eval(name="inner") as inner:
                    inner.simulate(endtime=1.0, dt=0.25, name="runs")
        self.assertIn("runs.copy_post[-1]", str(said.exception))
        self.assertTrue(clean())

    def test_the_query_it_names_gives_the_answer(self):
        t = CopiedTank()
        with t.solve(vars="q", obj="(SUM(runs.copy_post[-1]) - 0.5)**2") as proc:
            while proc.next():
                with t.eval(name="inner") as inner:
                    while inner.next():
                        t.simulate(endtime=1.0, dt=0.25, name="runs")()
        self.assertAlmostEqual(t.q, 0.5 / H0, places=4)
        self.assertTrue(clean())

    def test_a_state_no_run_below_marched_is_read_as_it_is(self):
        # (the runs below march a.h; yb reads b.h, which none of them marched: inner.yb is read as it
        # is, at depth one and through a problem between; yb = k b.h, so k is 2)
        for depth in (1, 2):
            p = Plant()
            solve_plant(p, "(SUM(inner.yb) - 1.0)**2", depth, runs=("a",))
            self.assertAlmostEqual(p.k, 2.0, places=5, msg=depth)
            self.assertEqual((p.a.h, p.b.h), (0.0, 0.5))
            self.assertTrue(clean())

    def test_the_refusal_names_only_the_runs_that_marched_the_state(self):
        # (runs_a marches a.h, runs_b marches b.h; yb reads b.h: refused, naming runs_b's, not runs_a's)
        p = Plant()
        with self.assertRaises(IllegalArgument) as said:
            solve_plant(p, "(SUM(inner.yb) - 1.0)**2", 1, runs=("a", "b"))
        text = str(said.exception)
        self.assertIn("b.h", text)
        self.assertIn("runs_b", text)
        self.assertNotIn("runs_a", text)
        self.assertEqual(p.k, 1.0)
        self.assertTrue(clean())


@forge
class Reservoir(System):
    """dh/dt = q - h"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class Plant(System):
    """two reservoirs; yb = k b.h, where b holds 0.5"""

    a: Reservoir = Slot.define(Reservoir)
    b: Reservoir = Slot.define(Reservoir)
    k: float = field(default=1.0)
    kv = Solver.declare_var("k")
    kv.add_var_constraint(0.0, "min")
    kv.add_var_constraint(5.0, "max")

    @system_property
    def yb(self) -> float:
        return self.k * self.b.h


def solve_plant(p, obj, depth, runs):
    """solve k, its loop body running an eval `inner` (at depth 2 inside an eval `mid`) whose body marches
    each of `runs` (``"a"``, ``"b"``: the reservoir it marches, ``runs_a``, ``runs_b``) and puts it back"""
    p.b.h = 0.5

    def inner():
        with p.eval(name="inner") as e:
            while e.next():
                for slot in runs:
                    getattr(p, slot).simulate(endtime=1.0, dt=0.1, name="runs" if runs == ("a",) else f"runs_{slot}")()

    with p.solve(vars="k", obj=obj) as proc:
        while proc.next():
            if depth == 2:
                with p.eval(name="mid") as mid:
                    while mid.next():
                        inner()
            else:
                inner()


@forge
class Stepper(Basin):
    """its step code (selected by combos="leg") runs the system on for 0.1 s and keeps it"""

    @Solver.procedure(mode="each", combos="leg")
    def leg(self):
        return self.simulate(time=0.1, dt=0.05, revert=False, name="leg")


@forge
class Swing(System):
    """dh/dt = w cos(t): what a leg adds depends on the time its clock starts at"""

    h: float = field(default=0.0)
    w: float = field(default=1.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.w * math.cos(self.time)


class TestAKeptRunInsideAMarch(unittest.TestCase):
    """a simulate that keeps its march, run at an output time of a march of the same states, would move
    the state on while the march's clock stands at the output time (two clocks on one state): refused,
    naming what works. A run of another system, or one that puts back, runs"""

    def test_a_kept_simulate_of_the_marchs_own_system_is_refused_in_every_form(self):
        def body(b, sim):
            while sim.next():
                b.simulate(time=0.1, dt=0.05, revert=False, name="leg")()

        def laid(b, sim):
            sim.simulate(time=0.1, dt=0.05, revert=False, name="leg")

        def stopped(b, sim):
            while sim.next():
                with b.simulate(time=0.1, dt=0.05, name="leg") as leg:
                    while leg.next():
                        leg.stop(revert=False)

        for form in (body, laid, stopped):
            b = Basin()
            with self.assertRaises(IllegalArgument, msg=form.__name__) as said:
                with b.simulate(endtime=1.0, dt=0.25) as sim:
                    form(b, sim)
            text = str(said.exception)
            for what in ("two clocks", "write it in the loop body (system.", "revert=False)()", "after the with block"):
                self.assertIn(what, text, form.__name__)
            self.assertEqual((b.time, b.h), (0.0, 0.0))
            self.assertTrue(clean())
        b = Stepper()
        with self.assertRaises(IllegalArgument) as said:
            b.simulate(endtime=1.0, dt=0.25, combos="leg")()
        self.assertIn("two clocks", str(said.exception))
        self.assertTrue(clean())

    def test_a_run_that_puts_back_or_of_another_system_runs_in_a_march(self):
        b, other = Basin(), Basin()
        with b.simulate(endtime=1.0, dt=0.25) as sim:
            while sim.next():
                b.simulate(time=0.1, dt=0.05, name="look")()  # (a look ahead: put back)
                other.simulate(time=0.1, dt=0.05, revert=False, name="leg")()  # (its own clock)
        self.assertAlmostEqual(sim.result.dataframe["h"].iloc[-1], 1 - math.exp(-1.0), places=5)
        self.assertAlmostEqual(other.time, 0.5, places=12)  # (five output times, 0.1 s each)
        self.assertTrue(clean())

    def test_a_carried_sweep_in_a_march_chains_its_legs_from_where_each_ended(self):
        # (carry=True: each leg starts at the time and the state the one before ended at, as outside a
        # march; the sweep puts its run back, so the march's rows are its own: h = sin t)
        def legs(r):
            return [(c.dataframe["time"].iloc[0], c.dataframe["time"].iloc[-1], c.dataframe["h"].iloc[-1]) for c in r.cases]

        c = Swing()
        alone = legs(c.simulate(time=0.1, dt=0.05, w=[1.0, 1.0], carry=True, name="look")())
        np.testing.assert_allclose(alone, [(0.0, 0.1, math.sin(0.1)), (0.1, 0.2, math.sin(0.2))], atol=1e-6)
        seen = []
        with c.simulate(endtime=0.5, dt=0.25, name="sim") as sim:
            while sim.next():
                t, h = c.time, c.h
                r = c.simulate(time=0.1, dt=0.05, w=[1.0, 1.0], carry=True, name="look")()
                want = [
                    (t, t + 0.1, h + math.sin(t + 0.1) - math.sin(t)),
                    (t + 0.1, t + 0.2, h + math.sin(t + 0.2) - math.sin(t)),
                ]
                seen.append((legs(r), want))
                self.assertEqual((c.time, c.h), (t, h))  # (put back: the march's state and clock)
        for got, want in seen:
            np.testing.assert_allclose(got, want, atol=1e-6)
        np.testing.assert_allclose(sim.result.dataframe["h"], [math.sin(t) for t in (0.0, 0.25, 0.5)], atol=1e-6)
        self.assertTrue(clean())

    def test_a_look_ahead_given_an_input_in_a_march_runs_on_its_own_input(self):
        # (a simulate that puts its run back is a look ahead: the q it is given is its own, and the
        # march goes on at its own q; each look ends at 2 + (h - 2) e^-0.1. The march is given q by a
        # write in the loop body or by an eval that keeps it)
        b = Basin()
        looks = []
        with b.simulate(endtime=1.0, dt=0.25) as sim:
            while sim.next():
                h = b.h
                look = b.simulate(time=0.1, dt=0.05, q=2.0, name="look")()
                looks.append((look.dataframe["h"].iloc[-1], 2.0 + (h - 2.0) * math.exp(-0.1)))
                self.assertEqual((b.q, b.h), (1.0, h))
        np.testing.assert_allclose(*zip(*looks), atol=1e-6)
        np.testing.assert_allclose(
            sim.result.dataframe["h"].to_numpy(), [1 - math.exp(-t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)], atol=1e-6
        )
        self.assertTrue(clean())
        want = [2.0 * (1 - math.exp(-t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        for write in (lambda b: setattr(b, "q", 2.0), lambda b: b.eval(q=2.0, revert=False)()):
            b = Basin()
            with b.simulate(endtime=1.0, dt=0.25) as sim:
                while sim.next():
                    write(b)
            np.testing.assert_allclose(sim.result.dataframe["h"].to_numpy(), want, atol=1e-6)
            self.assertTrue(clean())


@forge
class Holder(CopiedTank):
    """a CopiedTank with a value of its own a middle solve finds: (k - 1)^2 is least at k = 1"""

    k: float = field(default=0.0)
    kv = Solver.declare_var("k", combos="middle")
    kv.add_var_constraint(-5.0, "min", combos="middle")
    kv.add_var_constraint(5.0, "max", combos="middle")

    @system_property
    def off(self) -> float:
        return (self.k - 1.0) ** 2


def mid_inner_runs(t, mid_verb="eval"):
    """mid (an eval, or a solve of k) runs inner, an eval, which runs runs, a reverting simulate"""
    mid = t.eval(name="mid") if mid_verb == "eval" else t.solve(vars="k", obj="off", name="mid")
    with mid:
        while mid.next():
            with t.eval(name="inner") as inner:
                while inner.next():
                    t.simulate(endtime=1.0, dt=0.25, name="runs")()


class TestAtEveryDepth(unittest.TestCase):
    """a value of a problem that does not march, at any depth of the problems the step ran, that reads a
    state the runs below it marched and put back holds where that problem started: refused, naming the
    query of the runs in the record, with a key for each loop below that ran them at several steps"""

    def refused(self, obj, body):
        t = Holder()
        with self.assertRaises(IllegalArgument, msg=obj) as said:
            with t.solve(vars="q", obj=obj) as proc:
                body(t, proc)
        self.assertEqual((t.q, t.h, t.k), (1.0, 0.0, 0.0))
        self.assertTrue(clean())
        return str(said.exception)

    def test_a_value_two_levels_down_is_refused_naming_the_runs_query(self):
        def loop(t, proc, mid_verb="eval"):
            while proc.next():
                mid_inner_runs(t, mid_verb)

        for obj in (
            "(SUM(inner.h) - 0.5)**2",
            "(SUM(inner.h) - 0.5)**2 + 0.01*(q - 1)**2",
            "(SUM(inner.copy_pre) - 0.5)**2",
            "(SUM(inner.copy_post) - 0.5)**2",
            "(SUM(inner.peak) - 0.5)**2",
        ):
            text = self.refused(obj, loop)
            value = obj.split("inner.")[1].split(")")[0]
            self.assertIn(f"SUM(runs.{value}[-1])", text, obj)
            self.assertIn("over time", text, obj)
        # (mid a solve: the runs ran at each of its steps; at its last, its answer)
        text = self.refused("(SUM(inner.h) - 0.5)**2", lambda t, proc: loop(t, proc, "solve"))
        self.assertIn("SUM(runs.h[-1, mid=-1])", text)

    def test_a_nested_path_reads_a_label_by_its_own_name(self):
        def loop(t, proc):
            while proc.next():
                mid_inner_runs(t)

        text = self.refused("(SUM(mid.inner.h) - 0.5)**2", loop)
        self.assertIn("mid recorded no value 'inner.h'", text)
        self.assertIn("inner labels runs of its own", text)

    def test_the_laid_out_form_two_levels_down_is_refused(self):
        def laid(t, proc):
            with proc.eval(name="mid") as mid:
                with mid.eval(name="inner") as inner:
                    inner.simulate(endtime=1.0, dt=0.25, name="runs")

        for obj in ("(SUM(inner.h) - 0.5)**2", "(SUM(inner.copy_post) - 0.5)**2"):
            self.assertIn("SUM(runs.", self.refused(obj, laid), obj)
        self.assertIn("inner labels runs it makes", self.refused("(SUM(mid.inner.h) - 0.5)**2", laid))

    def test_a_value_through_an_eval_that_holds_the_runs_names_the_runs(self):
        # (the refusal of mid.h names the runs mid's step ran, not the eval that holds them)
        def loop(t, proc):
            while proc.next():
                mid_inner_runs(t)

        def laid(t, proc):
            with proc.eval(name="mid") as mid:
                with mid.eval(name="inner") as inner:
                    inner.simulate(endtime=1.0, dt=0.25, name="runs")

        for body in (loop, laid):
            text = self.refused("(SUM(mid.h) - 0.5)**2", body)
            self.assertIn("SUM(runs.h[-1])", text, body.__name__)
            self.assertNotIn("SUM(inner.h", text, body.__name__)
            self.assertNotIn("mid.runs", text, body.__name__)

    def test_the_query_it_names_gives_the_answer(self):
        kw = dict(vars="q", obj="(SUM(runs.h[-1]) - 0.5)**2", config={"options": {"maxiter": 30}})
        t = Holder()
        with t.solve(**kw) as proc:
            while proc.next():
                mid_inner_runs(t)
        laid = Holder()
        with laid.solve(**kw) as proc:
            with proc.eval(name="mid") as mid:
                with mid.eval(name="inner") as inner:
                    inner.simulate(endtime=1.0, dt=0.25, name="runs")
        self.assertAlmostEqual(t.q, 0.5 / H0, places=5)
        self.assertEqual(laid.q, t.q)
        self.assertTrue(clean())


class TestAnUnfollowableFeeder(unittest.TestCase):
    """a pre procedure the map cannot follow is asked about only where it may feed what a declaration
    reads: a declaration that reads no value of the system is not refused for it"""

    def solve(self, obj, system=LgT):
        s = system(site=Site())
        with s.solve(vars="kp", obj=obj, config={"options": {"maxiter": 2}}) as proc:
            while proc.next():
                s.simulate(endtime=0.5, dt=0.1, name="runs")()
        self.assertTrue(clean())
        return proc.result.cases[-1].output

    def test_a_declaration_that_reads_no_value_of_the_system_is_not_refused_for_it(self):
        # (it runs, and as the same model without the procedure does: the procedure feeds nothing
        # it reads. Two iterations do not converge, so the answer is put back: compared by its
        # report, not by kp)
        got, plain = self.solve("SUM(runs.quality[-1])"), self.solve("SUM(runs.quality[-1])", system=Lg)
        self.assertEqual((got["Xans"], got["Yobj"]), (plain["Xans"], plain["Yobj"]))
        self.assertNotEqual(got["Xans"]["kp"], 1.0)

    def test_one_that_reads_a_value_of_the_system_still_asks_what_it_reads(self):
        with self.assertRaises(IllegalArgument) as said:
            self.solve("extra + SUM(runs.quality[-1])")
        text = str(said.exception)
        self.assertIn("reads=", text)
        self.assertEqual(text.count("@Solver.procedure(reads=[...], writes=[...])"), 1)  # (the fix, once)
        self.assertIn("'extra + SUM(runs.quality[-1])': extra ", text)  # (the term that needs it)
        self.assertNotIn("SUM(runs.<value>)", text)
        self.assertTrue(clean())


if __name__ == "__main__":
    unittest.main()
