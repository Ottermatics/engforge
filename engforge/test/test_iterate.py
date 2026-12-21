"""A problem stepped in its own `with` block: the engine's side. ``while
proc.next():`` runs the loop body at each of its steps (an eval point, each x a solve or a search
evaluates and its answer, an output time of a transient), with the problem open at that step;
``proc.final`` says the step's state is one the problem records (an eval point, an output time, the
answer), not a candidate. The leaving rules, the names and the refusals of the repeat scope are in
`test_repeat_scope`; this module holds the engine's cases: the same answer as step code, the steps of
each verb, nesting, the pause, and the refusals of the loop."""

import logging
import math
import threading
import unittest
import warnings

from engforge import Component, System, forge, field, Signal, Slot, Solver, Time
from engforge import configuration
from engforge.problem import options
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Tank(System):
    """dh/dt = q - h"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    miss: float = field(default=0.0)
    fill = Time.integrate("h", "dh")
    qv = Solver.declare_var("q", combos="fit")
    qv.add_var_constraint(0.0, "min", combos="fit")
    qv.add_var_constraint(5.0, "max", combos="fit")
    best = Solver.objective("miss", combos="fit")

    @system_property
    def dh(self) -> float:
        return self.q - self.h

    @Solver.procedure(mode="each", combos="fit")
    def run(self):
        h1 = self.simulate(dt=0.1, duration=1.0)().dataframe["h"].iloc[-1]
        self.miss = (h1 - 0.5) ** 2


@forge
class Rung(Component):
    u: float = field(default=0.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def work(self):
        self.out = 2.0 * self.u


@forge
class Redone(System):
    """total = 3x - 1 = 7 (x = 8/3) once settled. Above x = 2 one stale pass reads total = x + 1,
    so a first attempt that trusts one pass ends at x = 6 and the solve goes again from there"""

    rung = Slot.define(Rung)
    x: float = field(default=1.0)
    total: float = field(default=0.0)
    feed = Signal.define("rung.u", "x")
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = self.rung.out + self.x - 1.0
        else:
            self.total = 3.0 * self.x - 1.0

    @system_property
    def resid(self) -> float:
        return self.total - 7.0


@forge
class RedoneDeclared(Redone):
    """Redone on a pass in the declared order (the rung read by a name the rule cannot follow), so its
    first attempt reads ahead above x = 2"""

    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = getattr(self, "rung").out + self.x - 1.0
        else:
            self.total = 3.0 * self.x - 1.0


@forge
class Hook(System):
    """step code that runs what the test hands it (Hook.CALL)"""

    q: float = field(default=1.0)
    CALL = []

    @Solver.procedure(mode="each")
    def hook(self):
        while Hook.CALL:
            Hook.CALL.pop()()


class Said:
    """what the problem log says at warning level or above"""

    def __enter__(self):
        self.records = []
        self.handler = logging.Handler(level=logging.WARNING)
        self.handler.emit = self.records.append
        logger = options.log.logger
        self.level = logger.level
        logger.setLevel(min(logger.level, logging.WARNING))
        logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logger = options.log.logger
        logger.removeHandler(self.handler)
        logger.setLevel(self.level)

    @property
    def text(self) -> str:
        return "\n".join(r.getMessage() for r in self.records)


def miss_of(tank):
    return (tank.simulate(dt=0.1, duration=1.0)().dataframe["h"].iloc[-1] - 0.5) ** 2


def clean():
    return (
        bool(graph.active),
        list(graph.open_problems),
        dict(graph.membership),
    ) == (False, [], {})


class TestLoopAndStepCode(unittest.TestCase):
    def test_the_loop_and_the_step_code_give_the_same_answer_bit_for_bit(self):
        embedded = Tank()
        embedded.solve(combos="fit")()

        loop = Tank()
        with loop.solve(vars="q", obj="miss") as proc:
            while proc.next():
                loop.miss = miss_of(loop)
        self.assertEqual(loop.q, embedded.q)
        self.assertAlmostEqual(loop.q, 0.5 / (1 - math.exp(-1.0)), places=5)
        self.assertTrue(clean())

    def test_the_answer_is_the_final_step(self):
        t = Tank()
        finals = []
        with t.solve(vars="q", obj="miss") as proc:
            while proc.next():
                finals.append(proc.final)
                t.miss = miss_of(t)
        self.assertEqual(finals[-1], True)
        self.assertEqual(finals.count(True), 1)

    def test_a_solve_made_again_from_its_answer_has_one_final_step(self):
        # the first attempt ends at x = 6, unsettled, and the solve goes again from there: that
        # answer is not kept, so it is no step; the kept answer is the one final step (a pass in the
        # declared order: with the rows known, the read-ahead is ordered away and the solve goes once)
        r = RedoneDeclared(rung=Rung())
        finals = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (the class warning: the rule cannot follow `add`)
            with r.solve() as proc:
                while proc.next():
                    if proc.final:
                        finals.append(r.x)
        self.assertEqual(len(finals), 1)
        self.assertAlmostEqual(finals[0], 8.0 / 3.0, places=5)
        self.assertAlmostEqual(r.x, 8.0 / 3.0, places=5)


class TestStepsOfEachVerb(unittest.TestCase):
    def test_an_eval_steps_through_its_points(self):
        t = Tank()
        seen = []
        with t.eval(q=[1.0, 2.0, 3.0]) as proc:
            while proc.next():
                seen.append(t.q)
                t.miss = t.q * 10.0  # recorded in the point's row
        self.assertEqual(seen, [1.0, 2.0, 3.0])
        self.assertEqual(proc.result.dataframe["miss"].tolist(), [10.0, 20.0, 30.0])
        self.assertTrue(clean())

    def test_a_transient_steps_through_its_output_times(self):
        t = Tank()
        times = []
        with t.simulate(dt=0.25, duration=1.0) as proc:
            while proc.next():
                times.append(t.time)
        self.assertEqual(times, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_a_body_that_writes_restarts_the_march_there(self):
        # q steps from 1 to 0 at t = 0.5: h rises to 1 - e^-0.5, then decays from there
        t = Tank()
        with t.simulate(dt=0.25, duration=1.0, revert=False) as proc:
            while proc.next():
                if t.time == 0.5:
                    t.q = 0.0
        h_half = 1 - math.exp(-0.5)
        self.assertAlmostEqual(t.h, h_half * math.exp(-0.5), places=5)

    def test_a_step_that_changes_nothing_leaves_the_march_alone(self):
        # a child that sets a field and puts it back changes no field: the stepper goes on, bit for
        # bit (one given q, which the rate reads, is refused: the input watch)
        plain = Tank()
        plain.simulate(dt=0.25, duration=1.0, revert=False)()
        t = Tank()
        with t.simulate(dt=0.25, duration=1.0, revert=False) as pb:
            pb.eval(miss=[3.0])
        self.assertEqual((t.h, t.miss), (plain.h, 0.0))


class TestNesting(unittest.TestCase):
    def test_loops_nest_and_the_inner_closes_first(self):
        outer, inner = Tank(), Tank()
        pairs = []
        with outer.eval(q=[1.0, 2.0]) as a:
            while a.next():
                with inner.eval(q=[3.0, 4.0]) as b:
                    while b.next():
                        pairs.append((outer.q, inner.q))
        self.assertEqual(pairs, [(1.0, 3.0), (1.0, 4.0), (2.0, 3.0), (2.0, 4.0)])
        self.assertTrue(clean())

    def test_an_outer_problem_is_not_stepped_while_an_inner_one_is_open(self):
        outer, inner = Tank(), Tank()
        with self.assertRaises(IllegalArgument):
            with outer.eval(q=[1.0, 2.0]) as a:
                while a.next():
                    with inner.eval(q=[3.0, 4.0]) as b:
                        while b.next():
                            a.next()  # the outer while the inner is open
        self.assertEqual((outer.q, inner.q), (1.0, 1.0))
        self.assertTrue(clean())

    def test_a_loop_is_not_stepped_inside_a_block_opened_at_its_step(self):
        t = Tank()
        with self.assertRaises(IllegalArgument):
            with t.eval(q=[1.0, 2.0]) as proc:
                while proc.next():
                    with Scope(t, {}):
                        t.miss = 5.0
                        try:
                            proc.next()
                        finally:
                            self.assertEqual(t.miss, 5.0)  # the block's own write holds
        self.assertEqual((t.q, t.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_a_loop_is_not_stopped_inside_a_block_opened_at_its_step(self):
        t = Tank()
        with t.eval(q=[2.0, 3.0]) as proc:
            while proc.next():
                with Scope(t, {}):
                    t.miss = 5.0
                    with self.assertRaises(IllegalArgument):
                        proc.stop()
                    self.assertEqual(t.miss, 5.0)
                proc.stop()
        self.assertEqual((t.q, t.miss), (1.0, 0.0))
        self.assertTrue(clean())


class TestThePause(unittest.TestCase):
    """a run paused at a step holds the pause: the log its loop body writes in, and nothing more"""

    def test_a_paused_run_holds_its_pause(self):
        t = Tank()
        with t.eval(q=[1.0, 2.0]) as proc:
            proc.next()
            run = proc._open
            self.assertIs(run._paused, configuration._open_logs()[-1])
            self.assertFalse(hasattr(run, "_said"))
            proc.stop()
        self.assertTrue(clean())

    def test_a_loop_leaves_no_pause_on_the_run_it_stepped(self):
        t = Tank()
        with t.eval(q=[1.0, 2.0]) as pb:
            while pb.next():
                pass
            self.assertIsNone(pb._open._paused)  # (the pause was the loop's use of the run)
        self.assertTrue(clean())


class TestRefusals(unittest.TestCase):
    """the loop's own refusals"""

    def test_stop_iteration_inside_the_problem_is_an_error_of_the_loop(self):
        h = Hook()
        Hook.CALL.append(lambda: next(iter(())))  # the model raises StopIteration at its 1st step
        with self.assertRaises(RuntimeError):
            with h.eval(q=[1.0, 2.0, 3.0]) as proc:
                while proc.next():
                    pass
        self.assertTrue(clean())

    def test_a_problem_is_not_called_at_its_own_step(self):
        t = Tank()
        with self.assertRaises(IllegalArgument):
            with t.eval(q=[1.0, 2.0]) as pb:
                while pb.next():
                    pb()
        self.assertTrue(clean())

    def test_a_verb_on_a_problem_whose_points_run_attaches_nothing(self):
        t = Tank()
        pb = t.eval(q=[1.0, 2.0])
        with self.assertRaises(IllegalArgument) as said:
            with pb:
                while pb.next():
                    pb.simulate(dt=0.5, duration=1.0, name="sim")
        self.assertIn("name=", str(said.exception))
        self.assertTrue(clean())
        self.assertEqual([case.children for case in pb().cases], [[], []])

    def test_a_problem_built_at_a_step_and_never_run_says_to_call_it(self):
        import gc

        t = Tank()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            with t.eval(q=[1.0]) as proc:
                while proc.next():
                    t.simulate(dt=0.5, duration=1.0)  # the () forgotten
            gc.collect()
        text = " ".join(str(w.message) for w in said)
        self.assertIn("was never run", text)
        self.assertIn("simulate(...)()", text)
        self.assertNotIn("attaches a child", text)

    def test_a_loop_is_stepped_in_its_thread(self):
        t = Tank()
        errors = []
        with t.eval(q=[1.0, 2.0]) as proc:
            while proc.next():
                for act in (proc.next, proc.stop):
                    other = threading.Thread(target=lambda act=act: _catch(act, errors))
                    other.start()
                    other.join()
        self.assertEqual([type(e) for e in errors], [IllegalArgument] * 4)
        self.assertEqual(proc.result.dataframe["q"].tolist(), [1.0, 2.0])  # stepped on, here
        self.assertTrue(clean())

    def test_a_loop_is_stepped_from_outside_its_problem(self):
        h = Hook()
        with self.assertRaises(IllegalArgument):
            with h.eval(q=[1.0, 2.0]) as inside:
                Hook.CALL.append(lambda: inside.next())  # its own step code asks for its next step
                while inside.next():
                    pass
        Hook.CALL.clear()
        self.assertTrue(clean())


def _catch(act, errors):
    try:
        act()
    except Exception as error:
        errors.append(error)


def tearDownModule():
    for cls in (Tank, Rung, Redone, RedoneDeclared, Hook):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
