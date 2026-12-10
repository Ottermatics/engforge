"""I2: iterating a problem. ``for step in pb:`` opens the problem and runs the loop body at each
of its steps (an eval point, each x a solve or a search evaluates and its answer, an output time
of a transient), with the problem open at that step. ``step.tell(value)`` gives a solve or a search
the objective at that step; ``step.final`` says the step's state is one the problem records (an eval
point, an output time, the answer), not a candidate. Leaving the loop early puts the step back and
closes the problem with no answer."""

import gc
import logging
import math
import threading
import unittest
import warnings

from engforge import Component, System, forge, field, Signal, Slot, Solver, Time
from engforge import problem_context
from engforge.problem_context import ProblemExec, IllegalArgument
from engforge.problem_graph import graph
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
        h1 = self.simulate(dt=0.1, endtime=1.0)().dataframe["h"].iloc[-1]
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
class Hook(System):
    """step code that runs what the test hands it (Hook.CALL)"""

    q: float = field(default=1.0)
    CALL = []

    @Solver.procedure(mode="each")
    def hook(self):
        while Hook.CALL:
            Hook.CALL.pop()()


@forge
class Booker(System):
    """y = 2x by a pre procedure; every post phase books one"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    posts: float = field(default=0.0)

    @Solver.procedure
    def calc(self):
        self.y = 2.0 * self.x

    @Solver.procedure(mode="post")
    def book(self):
        self.posts += 1.0


class Said:
    """what the problem log says at warning level or above"""

    def __enter__(self):
        self.records = []
        self.handler = logging.Handler(level=logging.WARNING)
        self.handler.emit = self.records.append
        logger = problem_context.log.logger
        self.level = logger.level
        logger.setLevel(min(logger.level, logging.WARNING))
        logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logger = problem_context.log.logger
        logger.removeHandler(self.handler)
        logger.setLevel(self.level)

    @property
    def text(self) -> str:
        return "\n".join(r.getMessage() for r in self.records)


def miss_of(tank):
    return (tank.simulate(dt=0.1, endtime=1.0)().dataframe["h"].iloc[-1] - 0.5) ** 2


def clean():
    return (
        ProblemExec.cls_is_active(),
        list(graph.open_problems),
        dict(graph.membership),
    ) == (False, [], {})


class TestLoopAndStepCode(unittest.TestCase):
    def test_the_loop_and_the_step_code_give_the_same_answer_bit_for_bit(self):
        embedded = Tank()
        embedded.solve(combos="fit")()

        loop = Tank()
        for step in loop.solve(vars="q"):
            step.tell(miss_of(loop))
        self.assertEqual(loop.q, embedded.q)
        self.assertAlmostEqual(loop.q, 0.5 / (1 - math.exp(-1.0)), places=5)
        self.assertTrue(clean())

    def test_the_answer_is_the_final_step(self):
        t = Tank()
        finals = []
        for step in t.solve(vars="q"):
            finals.append(step.final)
            step.tell(miss_of(t))
        self.assertEqual(finals[-1], True)
        self.assertEqual(finals.count(True), 1)

    def test_a_solve_made_again_from_its_answer_has_one_final_step(self):
        # the first attempt ends at x = 6, unsettled, and the solve goes again from there: that
        # answer is not kept, so it is no step; the kept answer is the one final step
        r = Redone(rung=Rung())
        finals = []
        for step in r.solve():
            if step.final:
                finals.append(r.x)
        self.assertEqual(len(finals), 1)
        self.assertAlmostEqual(finals[0], 8.0 / 3.0, places=5)
        self.assertAlmostEqual(r.x, 8.0 / 3.0, places=5)


class TestStepsOfEachVerb(unittest.TestCase):
    def test_an_eval_steps_through_its_points(self):
        t = Tank()
        seen = []
        for step in t.eval(q=[1.0, 2.0, 3.0]):
            seen.append(t.q)
            t.miss = t.q * 10.0  # recorded in the point's row
        self.assertEqual(seen, [1.0, 2.0, 3.0])
        self.assertTrue(clean())

    def test_a_transient_steps_through_its_output_times(self):
        t = Tank()
        times = []
        for step in t.simulate(dt=0.25, endtime=1.0):
            times.append(t.time)
        self.assertEqual(times, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_a_body_that_writes_restarts_the_march_there(self):
        # q steps from 1 to 0 at t = 0.5: h rises to 1 - e^-0.5, then decays from there
        t = Tank()
        for step in t.simulate(dt=0.25, endtime=1.0, revert=False):
            if t.time == 0.5:
                t.q = 0.0
        h_half = 1 - math.exp(-0.5)
        self.assertAlmostEqual(t.h, h_half * math.exp(-0.5), places=5)

    def test_a_step_that_changes_nothing_leaves_the_march_alone(self):
        # a child that sets q and puts it back changes no field: the stepper goes on, bit for bit
        plain = Tank()
        plain.simulate(dt=0.25, endtime=1.0, revert=False)()
        t = Tank()
        with t.simulate(dt=0.25, endtime=1.0, revert=False) as pb:
            pb.eval(q=[3.0])
        self.assertEqual((t.h, t.q), (plain.h, 1.0))

    def test_tell_is_for_a_solve_or_a_search(self):
        with self.assertRaises(IllegalArgument):
            for step in Tank().eval():
                step.tell(1.0)
        self.assertTrue(clean())


class TestLeaving(unittest.TestCase):
    def test_a_break_puts_back_and_closes(self):
        t = Tank()
        for step in t.solve(vars="q"):
            t.miss = 99.0
            break
        self.assertEqual((t.q, t.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_an_error_in_the_body_puts_back_and_closes(self):
        t = Tank()
        with self.assertRaises(ZeroDivisionError):
            for i, step in enumerate(t.eval(q=[1.0, 2.0, 3.0])):
                t.miss = 7.0
                if i == 1:
                    1 / 0
        self.assertEqual((t.q, t.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_loops_nest_and_the_inner_closes_first(self):
        outer, inner = Tank(), Tank()
        pairs = []
        for a in outer.eval(q=[1.0, 2.0]):
            for b in inner.eval(q=[3.0, 4.0]):
                pairs.append((outer.q, inner.q))
        self.assertEqual(pairs, [(1.0, 3.0), (1.0, 4.0), (2.0, 3.0), (2.0, 4.0)])
        self.assertTrue(clean())

    def test_an_outer_problem_is_not_stepped_while_an_inner_one_is_open(self):
        outer, inner = Tank(), Tank()
        steps = iter(outer.eval(q=[1.0, 2.0]))
        next(steps)
        with self.assertRaises(IllegalArgument):
            for b in inner.eval(q=[3.0, 4.0]):
                next(steps)  # the outer while the inner is open
        steps.close()
        self.assertTrue(clean())

    def test_many_abandoned_loops_leave_nothing(self):
        for _ in range(50):
            for step in Tank().solve(vars="q"):
                break
        self.assertTrue(clean())


class TestReview(unittest.TestCase):
    """found in the review of I2"""

    def test_stop_iteration_inside_the_problem_is_an_error_of_the_loop(self):
        h = Hook()
        loop = h.eval(q=[1.0, 2.0, 3.0])
        Hook.CALL.append(lambda: next(iter(())))  # the model raises StopIteration at its 1st step
        with self.assertRaises(RuntimeError):
            for step in loop:
                pass
        self.assertTrue(clean())

    def test_one_loop_steps_a_problem_at_a_time(self):
        t = Tank()
        pb = t.eval(q=[2.0, 3.0])
        a = iter(pb)
        next(a)
        seen = [t.q]
        with self.assertRaises(IllegalArgument):
            next(iter(pb))
        for step in a:
            seen.append(t.q)
        self.assertEqual(seen, [2.0, 3.0])
        self.assertTrue(clean())

    def test_a_problem_is_not_called_at_its_own_step(self):
        t = Tank()
        pb = t.eval(q=[1.0, 2.0])
        with self.assertRaises(IllegalArgument):
            for step in pb:
                pb()
        self.assertTrue(clean())

    def test_a_verb_on_a_problem_whose_points_run_attaches_nothing(self):
        t = Tank()
        pb = t.eval(q=[1.0, 2.0])
        with self.assertRaises(IllegalArgument):
            for step in pb:
                pb.simulate(dt=0.5, endtime=1.0, name="sim")
        self.assertTrue(clean())
        self.assertEqual([case.children for case in pb().cases], [[], []])

    def test_a_problem_built_at_a_step_and_never_run_says_to_call_it(self):
        t = Tank()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for step in t.eval(q=[1.0]):
                t.simulate(dt=0.5, endtime=1.0)  # the () forgotten
            gc.collect()
        text = " ".join(str(w.message) for w in said)
        self.assertIn("was never run", text)
        self.assertIn("simulate(...)()", text)
        self.assertNotIn("attaches a child", text)

    def test_a_loop_dropped_inside_a_problem_opened_at_its_step_is_left_after_it(self):
        # dropped (here: by step code of a problem run at the loop's step), the loop is not left
        # there, which would close that problem under its own run: it is left once that closes
        t, c = Tank(), Hook()
        loops = [iter(t.eval(q=[5.0]))]
        next(loops[0])
        Hook.CALL.append(loops.clear)
        res = c.eval(q=[1.0, 2.0, 3.0])()
        self.assertEqual(res.dataframe["q"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual((c.q, t.q), (1.0, 1.0))
        self.assertTrue(clean())

    def test_a_loop_dropped_in_another_thread_is_left_in_its_own(self):
        t = Tank()
        loops = [iter(t.eval(q=[5.0]))]
        next(loops[0])
        other = threading.Thread(target=loops.clear)
        other.start()
        other.join()
        self.assertEqual(t.q, 5.0)  # at its step still: it is left in the thread that runs it
        Tank().eval()()  # the next problem of this thread leaves it first
        self.assertEqual(t.q, 1.0)
        self.assertTrue(clean())

    def test_a_loop_whose_problem_closed_under_it_changes_nothing_later(self):
        b = Booker()
        with Said() as said:
            with ProblemExec(b, {}):
                loops = [iter(b.eval(x=[3.0, 4.0]))]
                next(loops[0])
            self.assertEqual((b.x, b.y, b.posts), (0.0, 0.0, 0.0))
            with self.assertRaises(IllegalArgument) as refused:
                next(loops[0])
            self.assertIn("closed", str(refused.exception))
            loops.clear()
            gc.collect()
        self.assertEqual((b.x, b.y, b.posts), (0.0, 0.0, 0.0))
        self.assertEqual(said.text, "")
        self.assertTrue(clean())

    def test_a_loop_is_not_stepped_inside_a_block_opened_at_its_step(self):
        t = Tank()
        loop = iter(t.eval(q=[1.0, 2.0]))
        next(loop)
        with ProblemExec(t, {}):
            t.miss = 5.0
            with self.assertRaises(IllegalArgument):
                next(loop)
            self.assertEqual(t.miss, 5.0)  # the block's own write holds
        loop.close()
        self.assertTrue(clean())

    def test_a_loop_is_stepped_from_its_thread_and_from_outside_its_problem(self):
        t = Tank()
        loop = iter(t.eval(q=[1.0, 2.0]))
        next(loop)
        errors = []

        def step_elsewhere():
            try:
                next(loop)
            except Exception as error:
                errors.append(error)

        other = threading.Thread(target=step_elsewhere)
        other.start()
        other.join()
        self.assertIsInstance(errors[0], IllegalArgument)
        loop.close()

        h = Hook()
        inside = iter(h.eval(q=[1.0, 2.0]))
        Hook.CALL.append(lambda: next(inside))  # its own step code asks for its next step
        with self.assertRaises(IllegalArgument):
            next(inside)
        self.assertTrue(clean())

    def test_left_early_in_its_own_block_says_left(self):
        t = Tank()
        with t.eval(q=[1.0, 2.0]) as pb:
            for step in pb:
                break
        self.assertIn("left", repr(pb))
        self.assertTrue(clean())

    def test_a_refusal_does_not_keep_the_loop_it_refuses(self):
        outer, inner = Tank(), Tank()
        loops = [iter(outer.eval(q=[1.0, 2.0]))]
        next(loops[0])
        kept = []
        for b in inner.eval(q=[3.0]):
            try:
                next(loops[0])
            except IllegalArgument as error:
                kept.append(error)  # kept, as IPython keeps the last error
        loops.clear()
        self.assertTrue(clean())

    def test_a_problem_run_inside_a_loop_paused_elsewhere_says_so(self):
        t = Tank()
        loops = []

        def start():
            loops.append(iter(t.eval(q=[5.0])))
            next(loops[0])

        start()  # paused at its step; the code that stepped it has returned
        with Said() as said:
            Tank().eval()()
        self.assertIn("paused", said.text)
        loops[0].close()
        self.assertTrue(clean())

    def test_a_vars_only_problem_not_told_at_its_answer_reports_the_objective_minimized(self):
        t = Tank()
        pb = t.solve(vars="q")
        for step in pb:
            if not step.final:
                step.tell(miss_of(t))
        out = pb.result["output"][0]
        self.assertEqual(out["Yobj"], {"told": out["ans"].fun})


class TestReviewOfI3(unittest.TestCase):
    """found in the verification round of I3"""

    def test_a_loop_is_not_left_inside_a_block_opened_at_its_step(self):
        t = Tank()
        loop = iter(t.eval(q=[2.0, 3.0]))
        next(loop)
        with ProblemExec(t, {}):
            t.miss = 5.0
            with self.assertRaises(IllegalArgument):
                loop.close()
            self.assertEqual(t.miss, 5.0)
        loop.close()
        self.assertEqual((t.q, t.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_a_loop_dropped_inside_a_block_opened_at_its_step_is_left_after_it(self):
        t = Tank()
        loops = [iter(t.eval(q=[2.0, 3.0]))]
        next(loops[0])
        with ProblemExec(t, {}):
            t.miss = 5.0
            loops.clear()
            t.h = 7.0
            self.assertEqual((t.miss, t.h), (5.0, 7.0))  # the block goes on whole
        self.assertEqual((t.q, t.miss, t.h), (1.0, 0.0, 0.0))
        self.assertTrue(clean())

    def test_a_close_refused_in_another_thread_changes_nothing(self):
        t = Tank()
        loop = iter(t.eval(q=[5.0, 6.0, 7.0]))
        next(loop)
        errors = []

        def close_elsewhere():
            try:
                loop.close()
            except Exception as error:
                errors.append(type(error))

        other = threading.Thread(target=close_elsewhere)
        other.start()
        other.join()
        self.assertEqual(errors, [IllegalArgument])
        rest = [t.q for step in loop]
        self.assertEqual(rest, [6.0, 7.0])
        self.assertTrue(clean())

    def test_a_loop_wrapped_by_a_generator_is_its_own_code(self):
        def tracked(pb):
            for st in pb:
                yield st

        with Said() as said:
            for step in tracked(Tank().eval(q=[1.0, 2.0])):
                Hook().eval()()
        self.assertNotIn("paused", said.text)

    def test_a_dropped_loop_left_later_says_so(self):
        t = Tank()
        loops = [iter(t.eval(q=[5.0]))]
        next(loops[0])
        other = threading.Thread(target=loops.clear)
        other.start()
        other.join()
        with Said() as said:
            Tank().eval()()
        self.assertIn("dropped", said.text)
        self.assertTrue(clean())


def tearDownModule():
    for cls in (Tank, Rung, Redone, Hook, Booker):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
