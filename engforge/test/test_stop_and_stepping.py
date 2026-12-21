"""`proc.stop()` ends the run; the first step is checked to be asked where the `with` that opened the
problem runs, and a problem left open is caught when another problem opens.

- ``proc.stop()`` ends the run: an eval keeps the points done (this one the last), a simulate ends at
  this output time; a solve or a search tries no more candidates: the next ``next()`` is its answer
  step at the best point it tried (``proc.final`` True; a point whose objective or a limit is nan
  ranks after every point of numbers), where the body runs once, marked not converged (a solve's
  failed answer goes back unless ``on_fail="keep"``; a search out of its budget keeps its best), and its row
  and kept state are that point's. At the answer step ``stop()`` adds nothing. ``stop(revert=True)``
  puts back everything the problem changed, ``stop(revert=False)`` keeps the end it reached;
- the first ``next()`` checks that the ``with`` statement that opened the problem runs below it, in a
  frame no generator or coroutine runs (a block that can be suspended at a step): a contextmanager or
  a fixture holding the ``with``, an ExitStack, an async cell are refused naming the fix, and the
  problem is put back; a helper, a progress bar, a notebook cell and a class wrapping the problem (one
  that steps it in its ``__enter__`` or its ``__exit__`` too) step it. A problem a wrapper left open
  (its ``__exit__`` does not end it) is refused and put back when another problem opens once the
  ``with``'s frame has returned, whether or not its loop ran, and a step asked while one is open
  inside names it;
- the misuses each test names, each refused naming the fix."""

import ast
import asyncio
import contextlib
import functools
import gc
import logging
import math
import unittest
import warnings

from engforge import System, forge, field, Solver, Time
from engforge.problem import IllegalArgument
from engforge.properties import system_property
from engforge.test.test_pins import Follower
from engforge.test.test_repeat_scope import Lg, Site, Basin, Trap, clean, miss_of


def h_at(t, q=1.0):
    return q * (1 - math.exp(-t))


@forge
class Driven(System):
    """dh/dt = u x - h; u and x are unknowns of every problem (declared with no combos)"""

    u: float = field(default=1.0)
    x: float = field(default=1.0)
    h: float = field(default=0.0)
    uv = Solver.declare_var("u")
    xv = Solver.declare_var("x")
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.u * self.x - self.h


@forge
class Tuned(System):
    """f = (k - 2u)^2: k is solved (combos="fit"); u is an unknown of every problem"""

    u: float = field(default=1.0)
    m: float = field(default=0.0)
    k: float = field(default=0.0)
    uv = Solver.declare_var("u")
    kv = Solver.declare_var("k", combos="fit")

    @system_property
    def f(self) -> float:
        return (self.k - 2.0 * self.u) ** 2


@forge
class Given(Basin):
    """its step code gives two problems with lift= (selected by combos="give")"""

    @Solver.procedure(mode="each", combos="give")
    def give(self):
        return [self.eval(q=v, lift="h") for v in (1.0, 3.0)]


@forge
class Rooted(System):
    """g = sqrt(x - 1.2) + (x - 2)^2: nan below x = 1.2"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-5.0, "min")
    xv.add_var_constraint(5.0, "max")

    @system_property
    def g(self) -> float:
        return (math.sqrt(self.x - 1.2) if self.x >= 1.2 else float("nan")) + (self.x - 2.0) ** 2


@forge
class Limited(System):
    """g = (x - 2)^2, and a limit cv >= 0 (selected by combos="con") where cv is nan at every x"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-5.0, "min")
    xv.add_var_constraint(5.0, "max")
    lim = Solver.constraint_inequality("cv", 0.0, combos="con")

    @system_property
    def g(self) -> float:
        return (self.x - 2.0) ** 2

    @system_property
    def cv(self) -> float:
        return float("nan")


#: a small differential evolution: seed 0, a few points
QUICK = {"options": {"seed": 0, "maxiter": 3, "popsize": 3, "polish": False}}


class Run:
    """a class that wraps a problem: its __enter__ opens the problem"""

    def __init__(self, problem):
        self.p = problem

    def __enter__(self):
        return self.p.__enter__()

    def __exit__(self, *exc):
        return self.p.__exit__(*exc)


class Through(Run):
    """its __enter__ opens the problem through a method of its own"""

    def _open(self):
        return self.p.__enter__()

    def __enter__(self):
        return self._open()


def logged(method):
    @functools.wraps(method)
    def wrapper(*args, **kw):
        return method(*args, **kw)

    return wrapper


class Logged(Run):
    """its __enter__ under a decorator"""

    @logged
    def __enter__(self):
        return self.p.__enter__()


class Stack(Run):
    """its __enter__ opens the problem on an ExitStack its __exit__ closes"""

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        return self.stack.enter_context(self.p)

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


class Forgets(Run):
    """a wrapper whose __exit__ does not end the problem"""

    def __exit__(self, *exc):
        return False


class TestStop(unittest.TestCase):
    def stopped_eval(self, revert=None, **kw):
        b = Basin()
        seen = []
        with b.eval(q=[2.0, 3.0, 4.0], **kw) as proc:
            while proc.next():
                seen.append(b.q)
                b.miss = 10 * b.q
                if b.q == 3.0:
                    proc.stop() if revert is None else proc.stop(revert=revert)
        self.assertEqual(seen, [2.0, 3.0])
        self.assertEqual(proc.result.dataframe["q"].tolist(), [2.0, 3.0])  # the points done
        self.assertEqual(proc.result.dataframe["miss"].tolist(), [20.0, 30.0])
        self.assertIn("stopped", repr(proc))
        self.assertTrue(clean())
        return b

    def test_an_eval_keeps_the_points_done_as_its_options_say(self):
        self.assertEqual(self.stopped_eval().q, 1.0)  # an eval puts back (its default)
        b = Basin()
        with b.eval(q=[2.0, 3.0, 4.0], revert=False) as proc:
            while proc.next():
                if b.q == 3.0:
                    proc.stop()
        self.assertEqual((b.q, proc.result.dataframe["q"].tolist()), (3.0, [2.0, 3.0]))

    def test_stop_takes_revert_for_what_state_it_leaves(self):
        self.assertEqual(self.stopped_eval(revert=False).q, 3.0)
        b = Basin()
        with b.eval(q=[2.0, 3.0, 4.0], revert=False) as proc:
            while proc.next():
                if b.q == 3.0:
                    proc.stop(revert=True)
        self.assertEqual(b.q, 1.0)

    def test_a_simulate_ends_at_this_output_time(self):
        b = Basin()
        with b.simulate(dt=0.25, duration=1.0, revert=False) as proc:
            while proc.next():
                if b.time == 0.5:
                    proc.stop()
        self.assertEqual(proc.result.dataframe["time"].tolist(), [0.0, 0.25, 0.5])
        self.assertEqual(b.time, 0.5)
        self.assertAlmostEqual(b.h, h_at(0.5), places=5)
        b = Basin()
        with b.simulate(dt=0.25, duration=1.0) as proc:  # (it puts back: its default)
            while proc.next():
                if b.time == 0.5:
                    proc.stop()
        self.assertEqual((b.time, b.h), (0.0, 0.0))
        self.assertEqual(len(proc.result.dataframe), 3)
        self.assertTrue(clean())

    def test_a_solve_answers_with_its_best_point_marked_not_converged(self):
        b = Basin()
        tried = []
        with b.solve(vars="q", obj="miss") as proc:
            while proc.next():
                b.miss = miss_of(b)
                tried.append((b.miss, b.q))
                if len(tried) == 3:
                    proc.stop()
        out = proc.result.cases[-1].output
        best = min(tried)
        self.assertFalse(out["success"])
        self.assertEqual(out["Xans"]["q"], best[1])
        self.assertEqual(b.q, 1.0)  # a failed answer goes back (on_fail=None, its default)
        self.assertIn("stopped", repr(proc))
        b = Basin()
        tried = []
        with b.solve(vars="q", obj="miss") as proc:
            while proc.next():
                b.miss = miss_of(b)
                tried.append((b.miss, b.q))
                if len(tried) == 3:
                    proc.stop(revert=False)
        self.assertEqual(b.q, min(tried)[1])  # kept
        self.assertTrue(clean())

    def test_a_stopped_solve_reports_its_best_points_own_results(self):
        # (its answer step runs the body at the best point: the case holds the run that step ran,
        # whose value is the best candidate's)
        s = Lg(site=Site())
        seen = []
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
            while proc.next():
                run = s.simulate(duration=0.5, dt=0.1, name="runs")()
                seen.append((run.dataframe["quality"].iloc[-1], s.kp, run, proc.final))
                if not proc.final and len(seen) >= 2 and seen[-1][0] > min(t[0] for t in seen):
                    proc.stop()  # (at a candidate worse than one before it)
        case = proc.result.cases[-1]
        candidates, (answer,) = seen[:-1], seen[-1:]
        best = min(candidates, key=lambda t: t[0])
        self.assertTrue(answer[3])  # (proc.final at the answer step)
        self.assertEqual(answer[:2], best[:2])  # (at the best point: the same value)
        self.assertEqual(case.output["Xans"]["kp"], best[1])
        self.assertEqual(case.output["Yobj"]["SUM(runs.quality[-1])"], best[0])
        self.assertEqual([r for r in case.children if r.name == "runs"], [answer[2]])
        self.assertTrue(clean())

    def test_a_stopped_solve_answers_at_its_best_point_where_the_body_runs_once(self):
        # (the next step is the answer step at the best point, proc.final True, where the body runs
        # once; the answer's row and the state it keeps are that point's, with what the body wrote)
        for revert in (None, False):
            b = Basin()
            seen = []
            with b.solve(vars="q", obj="miss") as proc:
                while proc.next():
                    b.miss = miss_of(b)
                    seen.append((proc.final, b.q, b.miss))
                    if len(seen) == 3:
                        proc.stop() if revert is None else proc.stop(revert=revert)
            candidates, answer = seen[:3], seen[3:]
            best = min(candidates, key=lambda t: t[2])
            self.assertEqual([t[0] for t in candidates], [False] * 3)
            self.assertEqual(answer, [(True, best[1], best[2])])  # (once, at the best point)
            out = proc.result.cases[-1].output
            self.assertEqual((out["success"], out["stopped"]), (False, True))
            self.assertEqual((out["Xans"]["q"], out["Yobj"]["miss"]), best[1:])
            self.assertEqual(proc.result.dataframe[["q", "miss"]].values.tolist(), [list(best[1:])])
            self.assertEqual(proc.result.outcome, "stopped")
            if revert is False:  # (kept: the best point's state, what the body wrote there included)
                self.assertEqual((b.q, b.miss), best[1:])
            else:  # (a solve's failed answer goes back: its own on_fail)
                self.assertEqual((b.q, b.miss), (1.0, 0.0))
            self.assertTrue(clean())

    def test_a_search_answers_at_its_best_and_keeps_it_as_out_of_its_budget(self):
        s = Lg(site=Site())
        tried = []
        config = {"options": {"maxiter": 3, "popsize": 3, "seed": 0}}
        with s.search(vars="kp", obj="SUM(runs.quality[-1])", config=config) as proc:
            while proc.next():
                run = s.simulate(duration=0.5, dt=0.1, name="runs")()
                tried.append((run.dataframe["quality"].iloc[-1], s.kp, proc.final))
                if len(tried) == 4:
                    proc.stop()
        out = proc.result.cases[-1].output
        best = min(tried[:4])
        self.assertEqual(tried[4:], [(best[0], best[1], True)])  # (its answer step, once, at its best)
        self.assertFalse(out["success"])
        self.assertEqual(s.kp, best[1])  # its best point, kept
        self.assertTrue(clean())

    def test_stop_at_the_answer_step_adds_nothing(self):
        # (the answer step is the last step: stop() there ends nothing early)
        b = Basin()
        with b.solve(vars="q", obj="miss") as proc:
            while proc.next():
                b.miss = miss_of(b)
                if proc.final:
                    proc.stop()
        out = proc.result.cases[-1].output
        plain = Basin()
        with plain.solve(vars="q", obj="miss") as again:
            while again.next():
                plain.miss = miss_of(plain)
        self.assertTrue(out["success"])
        self.assertNotIn("stopped", out)
        self.assertEqual(proc.result.outcome, "ran")
        self.assertEqual(out["Xans"], again.result.cases[-1].output["Xans"])
        self.assertTrue(clean())

    def test_a_break_after_stop_before_a_solves_answer_step_leaves_the_loop(self):
        # (the answer step is still to come, and its body: leaving the loop there is a loop left)
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="miss") as proc:
                while proc.next():
                    b.miss = miss_of(b)
                    proc.stop()
                    break
        self.assertIn("answer step", str(said.exception))
        self.assertEqual((b.q, b.miss, proc.result.outcome), (1.0, 0.0, "left"))
        self.assertTrue(clean())

    def test_a_stop_ends_the_run_after_the_point_it_is_at_and_is_stopped_where_it_left_some(self):
        # (an input matrix of solves: a stop at a point's answer step runs no point after it; at a
        # candidate, that point answers at its best and no point after it runs. The outcome is
        # "stopped" where the stop left a candidate, a point or an output time; a stop at the last
        # step of a run ends nothing early)
        def solves(stop_at):
            t = Trap()  # (q = (d - c)^2: each point solves d to c)
            seen = []
            with t.solve(vars="d", obj="q", c=[1.0, 2.0, 3.0]) as proc:
                while proc.next():
                    seen.append((t.c, proc.final))
                    if stop_at(t, proc, seen):
                        proc.stop()
            return proc, seen

        proc, seen = solves(lambda t, p, seen: t.c == 1.0 and p.final)  # (point 1's answer step)
        self.assertEqual({c for c, _ in seen}, {1.0})
        self.assertEqual(len(proc.result.cases), 1)
        self.assertTrue(proc.result.cases[-1].output["success"])
        self.assertEqual(proc.result.outcome, "stopped")  # (points 2 and 3 left)

        proc, seen = solves(lambda t, p, seen: t.c == 2.0 and not p.final)  # (point 2's candidate)
        self.assertEqual([c for c, _ in seen if c == 2.0][-1:], [2.0])
        self.assertEqual(seen[-1], (2.0, True))  # (point 2's answer step, its body once)
        self.assertEqual(len(proc.result.cases), 2)
        self.assertEqual(proc.result.cases[0].output["success"], True)
        last = proc.result.cases[-1].output
        self.assertEqual((last["success"], last["stopped"]), (False, True))
        self.assertEqual(proc.result.outcome, "stopped")

        proc, seen = solves(lambda t, p, seen: t.c == 3.0 and p.final)  # (the last answer step)
        self.assertEqual(proc.result.outcome, "ran")
        self.assertTrue(all(c.output["success"] for c in proc.result.cases))

        b = Basin()
        with b.eval(q=[2.0, 3.0]) as ev:
            while ev.next():
                if b.q == 3.0:
                    ev.stop()  # (at the last point)
        with b.simulate(dt=0.25, duration=0.5) as sim:
            while sim.next():
                if b.time == 0.5:
                    sim.stop()  # (at the last output time)
        self.assertEqual((ev.result.outcome, sim.result.outcome), ("ran", "ran"))
        self.assertEqual(len(ev.result.dataframe), 2)
        self.assertEqual(sim.result.dataframe["time"].tolist(), [0.0, 0.25, 0.5])
        self.assertTrue(clean())

    def test_a_stopped_nested_solve_is_read_as_one_that_did_not_converge(self):
        # (a stopped run is read by name where it stopped, as a nested solve that did not converge is
        # read at its answer, success False)
        from engforge.test.test_result_query import Pair

        def outer(how):
            p = Pair()
            inner_results = []
            with p.solve(vars="q", obj="SUM(inner.cost)", config={"options": {"maxiter": 1}}) as proc:
                while proc.next():
                    cfg = {"options": {"maxiter": 1}} if how == "budget" else None
                    with p.solve(vars="k", obj="fit", c=3.0, name="inner", config=cfg) as inner:
                        n = 0
                        while inner.next():
                            n += 1
                            if how == "stop" and n == 2:
                                inner.stop()
                    inner_results.append(inner.result)
            case = proc.result.cases[-1]
            (read,) = [r for r in case.children if r.name == "inner"]
            self.assertEqual(case.output["Yobj"]["SUM(inner.cost)"], read.dataframe["cost"].iloc[-1])
            return read

        stopped, failed = outer("stop"), outer("budget")
        self.assertEqual((stopped.outcome, stopped.cases[-1].output["success"]), ("stopped", False))
        self.assertTrue(stopped.cases[-1].output["stopped"])
        self.assertEqual((failed.outcome, failed.cases[-1].output["success"]), ("ran", False))
        self.assertTrue(clean())

    def test_a_point_whose_objective_is_nan_ranks_after_every_finite_one(self):
        r = Rooted()  # (its start, x = 1.0, gives nan)
        seen = []
        with r.search(vars="x", obj="g", config=QUICK) as proc:
            while proc.next():
                seen.append((proc.final, r.x, r.g))
                if len(seen) == 8:
                    proc.stop()
        tried, answer = seen[:8], seen[8:]
        self.assertTrue(math.isnan(tried[0][2]))
        best = min((t for t in tried if math.isfinite(t[2])), key=lambda t: t[2])
        self.assertEqual(answer, [(True, best[1], best[2])])  # (its answer step, at the best finite point)
        out = proc.result.cases[-1].output
        self.assertEqual((out["Xans"]["x"], out["Yobj"]["g"]), best[1:])
        self.assertEqual((out["success"], out["stopped"]), (False, True))
        self.assertEqual(r.x, best[1])  # (a search out of its budget keeps its best)
        self.assertTrue(clean())

    def test_a_point_whose_constraint_is_nan_ranks_after_every_point_of_numbers(self):
        # (the best of the points a stopped solve tried: a nan limit is not a limit met)
        from engforge.problem import drivers

        def tried(*points):
            evaluate = lambda x: None
            evaluate.tried = [([x], out) for x, out in points]
            evaluate.constraints = [{"type": "ineq"}]
            return evaluate

        nan = float("nan")
        best = drivers._best_tried([tried((1.0, (1.0, (nan,), {"f": 1.0})), (2.5, (6.25, (1.3,), {"f": 6.25})))])
        self.assertEqual((best.x.tolist(), best.fun), ([2.5], 6.25))
        self.assertFalse(best.all_nan)
        best = drivers._best_tried([tried((1.0, (1.0, (nan,), {"f": 1.0})), (0.5, (nan, (0.2,), {"f": nan})))])
        self.assertEqual((best.x.tolist(), best.all_nan), ([1.0], True))  # (no point of numbers)
        # (where every point's limit is nan, the least objective among them; a nan objective after those)
        best = drivers._best_tried(
            [tried((1.0, (1.0, (nan,), {"f": 1.0})), (2.0, (0.0, (nan,), {"f": 0.0})), (3.0, (nan, (nan,), {"f": nan})))]
        )
        self.assertEqual((best.x.tolist(), best.fun, best.all_nan, best.nan_in), ([2.0], 0.0, True, "limits"))
        best = drivers._best_tried([tried((1.0, (nan, (1.0,), {"f": nan})), (2.0, (nan, (0.5,), {"f": nan})))])
        self.assertEqual((best.x.tolist(), best.all_nan, best.nan_in), ([1.0], True, "objective"))

    def test_a_limit_nan_at_every_point_answers_at_the_least_objective_and_names_the_limit(self):
        s = Limited()
        seen = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with s.search(vars="x", obj="g", combos="con", config=QUICK) as proc:
                while proc.next():
                    seen.append((proc.final, s.x, s.g))
                    if len(seen) == 6:
                        proc.stop()
        tried, answer = seen[:6], seen[6:]
        best = min(tried, key=lambda t: t[2])
        self.assertEqual(answer, [(True, best[1], best[2])])  # (its answer step, at the least objective)
        said = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(len(said), 1, said)
        self.assertIn("lim (cv >= 0.0)", said[0])  # (what gave nan: the limit)
        self.assertNotIn("in what it reads", said[0])
        out = proc.result.cases[-1].output
        self.assertEqual((out["Xans"]["x"], out["Yobj"]["g"]), best[1:])
        self.assertEqual((out["success"], out["stopped"]), (False, True))
        self.assertTrue(clean())

    def test_a_stop_where_every_point_tried_gave_nan_says_so(self):
        r = Rooted()
        seen = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with r.search(vars="x", obj="SQRT(x - 10)", config=QUICK) as proc:
                while proc.next():
                    seen.append((proc.final, r.x))
                    if len(seen) == 3:
                        proc.stop()
        said = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(len(said), 1, said)
        self.assertIn("every one", said[0])
        self.assertIn("nan", said[0])
        self.assertEqual(seen[3:], [(True, seen[0][1])])  # (it answers at the first point it tried)
        out = proc.result.cases[-1].output
        self.assertEqual((out["success"], out["stopped"]), (False, True))
        self.assertTrue(math.isnan(out["Yobj"]["SQRT(x - 10)"]))
        self.assertTrue(clean())

    def test_a_stopped_run_whose_objective_never_changed_warns(self):
        # (a warm start kept in the block, then an objective that reads only it: flat whether the
        # run is stopped or not)
        for obj in ("h", "(h - 0.3)**2"):
            b = Basin()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with b.search(vars="q", obj=obj, config=QUICK) as proc:
                    b.simulate(duration=1.0, dt=0.25, revert=False)()
                    tried = 0
                    while proc.next():
                        tried += 1
                        if tried == 4:
                            proc.stop()
            self.assertTrue(proc.result.cases[-1].output["stopped"], obj)
            flat = [str(w.message) for w in caught if "one value" in str(w.message)]
            self.assertEqual(len(flat), 1, obj)
            self.assertIn(obj, flat[0])
            self.assertTrue(clean())

    def test_a_stopped_run_whose_objective_moved_does_not_warn(self):
        b = Basin()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with b.search(vars="q", obj="(q - 2.0)**2", config=QUICK) as proc:
                tried = 0
                while proc.next():
                    tried += 1
                    if tried == 4:
                        proc.stop()
        self.assertFalse([w for w in caught if "one value" in str(w.message)])
        self.assertTrue(clean())

    def test_the_body_goes_on_after_stop_and_next_then_says_false(self):
        b = Basin()
        with b.eval(q=[2.0, 3.0]) as proc:
            after = []
            while proc.next():
                proc.stop()
                after.append(b.q)  # (still at the step)
            with self.assertRaises(IllegalArgument) as said:
                proc.next()
        self.assertEqual(after, [2.0])
        self.assertIn("stop()", str(said.exception))  # (the refusal names what ended it)
        self.assertTrue(clean())

    def test_stop_then_break_ends_the_same_way(self):
        b = Basin()
        with b.eval(q=[2.0, 3.0], revert=False) as proc:
            while proc.next():
                proc.stop()
                break
        self.assertEqual((b.q, proc.result.dataframe["q"].tolist()), (2.0, [2.0]))
        self.assertTrue(clean())

    def test_stop_outside_a_step_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0]) as proc:
            with self.assertRaises(IllegalArgument):
                proc.stop()
            while proc.next():
                pass
        self.assertTrue(clean())


def advance(proc):
    return proc.next()


class _Collect(logging.Handler):
    """the messages of the records it is given"""

    def __init__(self, into):
        super().__init__()
        self.into = into

    def emit(self, record):
        self.into.append(record.getMessage())


def progress(steps):
    for step in steps:  # (a progress bar: tqdm's __iter__ is a generator)
        yield step


class TestTheSteppingCheck(unittest.TestCase):
    """the forms that step a problem in its block, and those refused"""

    def steps_in(self, loop):
        b = Basin()
        seen = []
        with b.eval(q=[2.0, 3.0]) as proc:
            loop(proc, lambda: seen.append(b.q))
        self.assertEqual(seen, [2.0, 3.0])
        self.assertTrue(clean())

    def test_a_helper_steps_it(self):
        def loop(proc, body):
            while advance(proc):
                body()

        self.steps_in(loop)

    def test_a_progress_bar_steps_it(self):
        def loop(proc, body):
            for _ in progress(iter(proc.next, None)):
                body()

        self.steps_in(loop)

    def test_a_helper_or_a_progress_bar_whose_body_runs_a_problem_says_nothing_of_a_paused_loop(self):
        # (the frame that asked for the step, a helper's or a bar's, is gone when the body runs: the
        # problems the body runs say nothing of a paused loop)
        from engforge.problem import options

        def helper(proc, s):
            while advance(proc):
                s.simulate(duration=0.2, dt=0.1, name="runs")()

        def bar(proc, s):
            for _ in progress(iter(proc.next, None)):
                s.simulate(duration=0.2, dt=0.1, name="runs")()

        for loop in (helper, bar):
            s = Lg(site=Site())
            said = []
            handler = _Collect(said)
            logger = options.log.logger
            level = logger.level
            logger.addHandler(handler)
            logger.setLevel("WARNING")
            try:
                with s.eval(kp=[1.0, 2.0]) as proc:
                    loop(proc, s)
            finally:
                logger.removeHandler(handler)
                logger.setLevel(level)
            self.assertEqual(len(proc.result.cases), 2)
            self.assertFalse([m for m in said if "paused at a step" in m], loop.__name__)
            self.assertTrue(clean())

    def test_a_notebook_cell_steps_it(self):
        b = Basin()
        cell = "seen = []\nwith b.eval(q=[2.0, 3.0]) as proc:\n    while proc.next():\n        seen.append(b.q)\n"
        space = {"b": b}
        exec(compile(cell, "<cell>", "exec"), space)
        self.assertEqual(space["seen"], [2.0, 3.0])
        self.assertTrue(clean())

    def test_a_with_held_by_a_contextmanager_is_refused_and_its_block_runs_nothing(self):
        @contextlib.contextmanager
        def opened(b):
            with b.eval(q=[2.0, 3.0]) as proc:
                yield proc

        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with opened(b) as proc:
                while proc.next():
                    pass
        self.assertIn("generator", str(said.exception))
        self.assertEqual(sum(len(c.rows) for c in proc.result.cases), 0)  # (no points ran: no 2nd error)
        self.assertTrue(clean())

    def test_a_fixture_holding_the_with_is_refused_once(self):
        # (the teardown runs no points and raises no second error that would hide the first)
        def fixture(b):
            with b.solve(vars="q", obj="SUM(runs.h[-1])") as proc:
                yield proc

        b = Basin()
        held = fixture(b)
        proc = next(held)
        with self.assertRaises(IllegalArgument):
            proc.next()
        with self.assertRaises(StopIteration):  # the teardown: no second error
            next(held)
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_an_exit_stack_is_refused_naming_the_with(self):
        b = Basin()
        with contextlib.ExitStack() as stack:
            proc = stack.enter_context(b.eval(q=[2.0]))
            with self.assertRaises(IllegalArgument) as said:
                proc.next()
        self.assertIn("with", str(said.exception))
        self.assertTrue(clean())

    def test_a_generator_holding_an_exit_stack_and_a_helper_is_refused(self):
        def steps(b):
            with contextlib.ExitStack() as stack:
                proc = stack.enter_context(b.eval(q=[2.0, 3.0]))
                while advance(proc):
                    yield proc

        b = Basin()
        held = steps(b)
        with self.assertRaises(IllegalArgument):
            next(held)
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_the_first_next_from_another_thread_is_refused_naming_the_thread(self):
        import threading

        b = Basin()
        said = []

        def step(proc):
            try:
                proc.next()
            except IllegalArgument as error:
                said.append(str(error))

        with b.eval(q=[2.0]) as proc:
            other = threading.Thread(target=step, args=(proc,))
            other.start()
            other.join()
        self.assertIn("another thread", said[0])
        self.assertTrue(clean())

    def test_the_with_the_user_wrote_opens_it_through_any_wrapper(self):
        # (a wrapper's __enter__ that opens the problem through a method of its own, under a decorator,
        # nine wrappers deep, or on an ExitStack its __exit__ closes: the with in the code that steps it
        # is the opener)
        def nine(p):
            for _ in range(9):
                p = Run(p)
            return p

        for wrap in (Through, Logged, nine, Stack):
            b = Basin()
            seen = []
            with wrap(b.eval(q=[2.0, 3.0])) as proc:
                while proc.next():
                    seen.append(b.q)
            self.assertEqual(seen, [2.0, 3.0], wrap.__name__)
            self.assertEqual(b.q, 1.0)
            self.assertTrue(clean())

    def test_a_problem_no_with_opened_is_refused_and_put_back(self):
        # (__enter__ called by hand: no with statement ends its loop)
        b = Basin()
        p = b.eval(q=[2.0, 3.0], revert=False)
        p.__enter__()
        with self.assertRaises(IllegalArgument) as said:
            p.next()
        self.assertIn("with", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_a_wrapper_whose_exit_does_not_end_the_problem_is_caught_at_the_next_problem(self):
        # (the loop ran out, or was left by a break, and the block ended with the problem open: the
        # next problem is refused, and the open one put back)
        def ran_out(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                while p.next():
                    s.total = 10 * s.kp
            return p

        def left(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                while p.next():
                    s.total = 10 * s.kp
                    if s.kp == 2.0:
                        break
            return p

        for form in (ran_out, left):
            s = Lg(site=Site())
            p = form(s)
            with self.assertRaises(IllegalArgument, msg=form.__name__) as said:
                s.eval(kp=[5.0])()
            text = str(said.exception)
            self.assertIn(repr(p).rsplit(":", 1)[0], text, form.__name__)
            self.assertIn("__exit__", text, form.__name__)
            self.assertEqual((s.kp, s.total), (1.0, 0.0), form.__name__)  # (put back)
            self.assertTrue(clean())

    def test_a_problem_stepped_past_its_block_is_caught_once_its_frame_returns(self):
        # (the first step is checked and the later ones are not: a problem a wrapper left open at a
        # step goes on when a loop past its block, or a generator made there, asks for its steps; the
        # next problem opened once that code returned refuses it and puts back what it did)
        def past(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                while p.next():
                    s.total = 10 * s.kp
                    if s.kp == 2.0:
                        break
            while p.next():
                s.total = 100 * s.kp
            return p

        def generated(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                while p.next():
                    if s.kp == 2.0:
                        break

            def later():
                while p.next():
                    s.total = 100 * s.kp
                    yield s.kp

            self.assertEqual(list(later()), [3.0])
            return p

        for form in (past, generated):
            s = Lg(site=Site())
            p = form(s)
            self.assertEqual((s.kp, s.total), (3.0, 300.0), form.__name__)  # (it went on, left open)
            with self.assertRaises(IllegalArgument, msg=form.__name__) as said:
                s.eval(kp=[5.0])()
            self.assertIn(repr(p).rsplit(":", 1)[0], str(said.exception), form.__name__)
            self.assertIn("self.p.__exit__(*exc)", str(said.exception), form.__name__)
            self.assertEqual((s.kp, s.total), (1.0, 0.0), form.__name__)
            self.assertTrue(clean())

    def test_a_problem_left_open_whose_loop_never_ran_is_caught_once_its_frame_returns(self):
        # (a plain block, or a call in the block, in a wrapper whose __exit__ does not end the problem:
        # the next problem opened once that code returned refuses it, and puts back what it did)
        def plain(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                s.total = 7.0
            return p

        def called(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                p()
            return p

        for form in (plain, called):
            s = Lg(site=Site())
            p = form(s)
            self.assertTrue(p._is_open, form.__name__)  # (its wrapper did not end it)
            with self.assertRaises(IllegalArgument, msg=form.__name__) as said:
                s.eval(kp=[5.0])()
            text = str(said.exception)
            self.assertIn(repr(p).rsplit(":", 1)[0], text, form.__name__)
            self.assertIn("self.p.__exit__(*exc)", text, form.__name__)
            self.assertEqual((s.kp, s.total), (1.0, 0.0), form.__name__)  # (put back)
            self.assertTrue(clean())

    def test_a_problem_a_call_left_open_is_caught_at_the_next_call_of_the_same_function(self):
        # (the second call's frame is another frame, whatever its address: the first one is held
        # while its problem is open)
        def chunk(s):
            with Forgets(s.eval(kp=[1.0, 2.0, 3.0])) as p:
                p.next()
                s.total = 10 * s.kp
            return p

        s = Lg(site=Site())
        first = chunk(s)
        with self.assertRaises(IllegalArgument) as said:
            chunk(s)
        self.assertIn(repr(first).rsplit(":", 1)[0], str(said.exception))
        self.assertEqual((s.kp, s.total), (1.0, 0.0))
        self.assertTrue(clean())

    def test_a_wrapper_that_steps_in_its_enter_or_its_exit_steps_it(self):
        # (the with's frame runs the wrapper's __enter__ and __exit__: each steps the problem)
        class Primed(Run):
            def __enter__(self):
                p = self.p.__enter__()
                p.next()
                return p

        class Drained(Run):
            def __exit__(self, *exc):
                while self.p.next():
                    self.seen.append(self.p.system.kp)
                return self.p.__exit__(*exc)

        s = Lg(site=Site())
        seen = []
        with Primed(s.eval(kp=[1.0, 2.0, 3.0])) as p:
            seen.append(s.kp)
            while p.next():
                seen.append(s.kp)
        self.assertEqual(seen, [1.0, 2.0, 3.0])
        drained = Drained(s.eval(kp=[1.0, 2.0, 3.0]))
        drained.seen = []
        with drained as p:
            p.next()
            drained.seen.append(s.kp)
        self.assertEqual(drained.seen, [1.0, 2.0, 3.0])
        self.assertEqual(p.result.outcome, "ran")
        self.assertTrue(clean())

    def test_a_step_asked_while_a_problem_its_body_opened_is_left_open_names_it(self):
        # (the inner loop ran to its end, and its wrapper did not end it: the outer step names the
        # inner problem and the wrapper's fix)
        s, t = Lg(site=Site()), Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.eval(kp=[1.0, 2.0]) as outer:
                while outer.next():
                    with Forgets(t.eval(kf=[0.5, 1.0])) as inner:
                        while inner.next():
                            t.total = t.kf
        text = str(said.exception)
        self.assertIn(repr(inner).rsplit(":", 1)[0], text)
        self.assertIn("self.p.__exit__(*exc)", text)
        self.assertEqual((s.kp, t.kf, t.total), (1.0, 0.0, 0.0))
        self.assertTrue(clean())

    def test_the_steps_taken_from_other_code_inside_its_block_run(self):
        # (the first step in the block, the others through a helper, then a progress bar)
        b = Basin()
        seen = []
        with b.eval(q=[2.0, 3.0, 4.0]) as proc:
            proc.next()
            seen.append(b.q)
            advance(proc)
            seen.append(b.q)
            for _ in progress(iter(proc.next, None)):
                seen.append(b.q)
        self.assertEqual(seen, [2.0, 3.0, 4.0])
        self.assertTrue(clean())

    def test_an_async_cell_is_refused_naming_the_await(self):
        b = Basin()
        cell = (
            "await asyncio.sleep(0)\nwith b.eval(q=[2.0, 3.0]) as proc:\n    while proc.next():\n"
            "        pass\n"
        )
        code = compile(cell, "<cell>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        with self.assertRaises(IllegalArgument) as said:
            asyncio.run(eval(code, {"b": b, "asyncio": asyncio}))
        self.assertIn("await", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())


class TestMisusesNameTheirFix(unittest.TestCase):
    def test_while_proc_next_without_the_call_is_refused(self):
        b = Basin()
        with b.eval(q=[2.0]) as proc:
            with self.assertRaises(IllegalArgument) as said:
                while proc.next:
                    break
        self.assertIn("proc.next()", str(said.exception))
        self.assertTrue(clean())

    def test_a_for_loop_over_a_problem_names_the_loop(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(IllegalArgument) as said:
                for step in Basin().eval(q=[1.0]):
                    pass
        self.assertIn("while proc.next():", str(said.exception))
        self.assertTrue(clean())

    def test_a_reverting_simulate_is_at_its_end_after_the_loop(self):
        b = Basin()
        with b.simulate(dt=0.25, duration=1.0) as proc:
            while proc.next():
                pass
            end = (b.time, b.h)
        self.assertEqual(end[0], 1.0)
        self.assertAlmostEqual(end[1], h_at(1.0), places=5)
        self.assertEqual((b.time, b.h), (0.0, 0.0))  # put back when the block ends
        self.assertTrue(clean())

    def test_a_reverting_eval_in_a_simulates_body_that_sets_its_input_is_refused(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.simulate(dt=0.25, duration=1.0) as proc:
                while proc.next():
                    b.eval(q=2.0 - b.h)()
        self.assertIn("puts its run back", str(said.exception))
        self.assertTrue(clean())

    def test_a_field_the_body_writes_at_some_steps_only_is_refused(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="miss") as proc:
                while proc.next():
                    if proc.final:
                        b.miss = miss_of(b)
        self.assertIn("every step", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_a_body_problem_named_like_a_slot_of_the_stepped_system_is_refused(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(site.w)") as proc:
                while proc.next():
                    Basin(q=(s.kp - 2.0) ** 2).eval(name="site")()
        self.assertIn("site", str(said.exception))
        self.assertTrue(clean())

    def test_lift_on_a_problem_that_is_not_a_laid_out_child_is_refused(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            b.eval(q=2.0, lift="h")()
        self.assertIn("laid out", str(said.exception))
        self.assertTrue(clean())

    def test_default_names_do_not_take_a_name_given(self):
        b = Basin()
        with b.eval() as pb:
            one = pb.simulate(dt=0.5, duration=1.0, name="simulate1")
            two = pb.simulate(dt=0.5, duration=1.0, q=2.0)
        self.assertNotEqual(two.name, "simulate1")
        self.assertEqual(one.name, "simulate1")

    def test_a_call_after_the_loop_in_its_block_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0, 2.0]) as proc:
            while proc.next():
                b.miss = 10 * b.q
            with self.assertRaises(IllegalArgument) as said:
                proc()
        self.assertIn("open it again", str(said.exception))
        self.assertTrue(clean())

    def test_a_laid_out_child_called_in_the_block_names_dropping_the_call(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
                proc.simulate(duration=0.5, dt=0.1, name="runs")()
        self.assertIn("without the call", str(said.exception))
        self.assertTrue(clean())

    def test_the_refusal_of_a_laid_out_child_called_at_its_step_names_both_ways(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="SUM(sim.h)") as proc:
                sim = proc.simulate(dt=0.5, duration=1.0, name="sim")
                while proc.next():
                    sim()
        self.assertIn("not laid out", str(said.exception))
        self.assertTrue(clean())

    def test_names_that_cannot_be_read_are_refused(self):
        for name in ("runs.a", "time", "run*"):
            with self.assertRaises(IllegalArgument, msg=name):
                Basin().simulate(dt=0.5, duration=1.0, name=name)
        with self.assertRaises(IllegalArgument) as said:
            Basin().eval(name=["a", "b"])
        self.assertIn("inputs={'name'", str(said.exception))

    def test_next_on_a_child_names_the_parents_loop_body(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="SUM(sub.miss)") as pb:
                with pb.eval(name="sub") as sub:
                    sub.next()
        self.assertIn("loop body", str(said.exception))
        self.assertTrue(clean())

    def test_the_missing_name_refusal_names_the_verb_that_ran(self):
        t = Trap()
        with self.assertRaises(IllegalArgument) as said:
            with t.solve(vars="d", obj="SUM(inner.q)") as proc:
                while proc.next():
                    t.solve(vars="d", obj="q", c=2.0)()
        self.assertIn("system.solve(", str(said.exception))
        self.assertTrue(clean())

    def test_outer_stop_from_an_inner_body_names_inner_stop(self):
        b = Basin()
        with b.eval(q=[1.0, 2.0], revert=False) as outer:
            while outer.next():
                with b.eval(q=[3.0]) as inner:
                    while inner.next():
                        with self.assertRaises(IllegalArgument) as said:
                            outer.stop()
        self.assertIn(".stop()", str(said.exception))
        self.assertNotIn("leave the inner loop", str(said.exception))
        self.assertTrue(clean())

    def test_two_problems_in_one_with_name_the_fix(self):
        b, t = Basin(), Trap()
        with self.assertRaises(IllegalArgument) as said:
            with b.eval(q=[1.0, 2.0]) as proc, t.eval(c=[1.0, 2.0]):
                while proc.next():
                    pass
        self.assertIn("in the loop body", str(said.exception))
        self.assertTrue(clean())

    def test_the_d_refusal_offers_a_warm_start_only_for_what_it_is(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="quality"):
                s.simulate(duration=0.5, dt=0.1)()
        self.assertIn("warm start", str(said.exception))
        s = Lg(site=Site())
        with warnings.catch_warnings(record=True) as caught:  # (followed: a warm start, a flat objective)
            warnings.simplefilter("always")
            with s.solve(vars="kp", obj="quality") as proc:
                s.simulate(duration=0.5, dt=0.1, revert=False)()
                while proc.next():
                    pass
        self.assertTrue([w for w in caught if "one value" in str(w.message)])
        self.assertTrue(clean())


class TestWhatAProblemOwnsAndWhatStepsIt(unittest.TestCase):
    def test_a_declared_unknown_given_by_a_reverting_eval_in_a_simulates_body_is_refused(self):
        # (a simulate solves for none of the system's unknowns: they are not its own)
        for given in ({"u": 3.0}, {"x": 2.0}):
            d = Driven()
            with self.assertRaises(IllegalArgument, msg=given) as said:
                with d.simulate(dt=0.25, duration=1.0) as proc:
                    while proc.next():
                        d.eval(**given)()
            self.assertIn("puts its run back", str(said.exception), given)
            self.assertEqual((d.u, d.x, d.h), (1.0, 1.0, 0.0))
            self.assertTrue(clean())

    def test_a_simulates_states_are_its_own(self):
        # (a reverting eval given the state looks at another state; the march goes on from its own)
        d = Driven()
        with d.simulate(dt=0.25, duration=1.0) as proc:
            while proc.next():
                d.eval(h=[0.9], name="look")()
        self.assertAlmostEqual(proc.result.dataframe["h"].iloc[-1], h_at(1.0), places=5)
        self.assertTrue(clean())

    def test_a_simulate_that_solves_at_its_rates_owns_its_unknowns(self):
        f = Follower()
        with f.simulate(dt=0.05, duration=0.2, run_solver=True) as proc:
            while proc.next():
                f.eval(q=10.0)()  # (q is solved at every rate: the march's own)
        df = proc.result.dataframe
        self.assertLess(abs(df["q"] - (2.0 + df["h"])).max(), 1e-7)
        f = Follower()
        with self.assertRaises(IllegalArgument):
            with f.simulate(dt=0.05, duration=0.2) as proc:
                while proc.next():
                    f.eval(q=10.0)()
        self.assertTrue(clean())

    def test_a_reverting_eval_given_a_field_at_the_value_it_holds_loses_nothing(self):
        # (a look in a march given k at its own value: put back, k is what it was, so nothing is lost
        # and nothing is refused)
        for system, name in ((Basin(), "q"), (Driven(), "u")):
            with system.simulate(duration=0.3, dt=0.1) as sim:
                while sim.next():
                    system.eval(**{name: [getattr(system, name)]}, name="look")()
            self.assertAlmostEqual(sim.result.dataframe["h"].iloc[-1], h_at(0.3), places=5)
            self.assertTrue(clean())

    def test_a_problem_that_moves_no_unknown_records_none_as_written(self):
        # (an eval writes none of the system's unknowns: a reverting eval given m alone is watched for
        # m only)
        t = Tuned()
        with t.solve(vars="k", obj="f") as proc:
            while proc.next():
                t.eval(m=[0.5], name="look")()
        self.assertAlmostEqual(t.k, 2.0, places=5)
        self.assertTrue(clean())

    def test_a_field_the_body_writes_at_every_step_is_written_whatever_its_value(self):
        # (the first candidate's value is the value the field holds, 0.0, which the change log does not
        # hold: a write counts whatever its value)
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="total") as proc:
            while proc.next():
                s.total = (s.kp - 1.0) ** 2
        self.assertTrue(proc.result.cases[-1].output["success"])
        self.assertAlmostEqual(s.kp, 1.0, places=4)
        s = Lg(site=Site())
        with s.search(vars="kp", obj="total", config={"options": {"seed": 0, "maxiter": 2, "popsize": 3}}) as proc:
            while proc.next():
                s.total = max(0.0, s.kp - 4.0)  # (a clipped penalty: 0.0 over part of the range)
        self.assertEqual(proc.result.cases[-1].output["Yobj"]["total"], 0.0)
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="total") as proc:  # (through a problem that keeps)
            while proc.next():
                s.eval(total=[(s.kp - 1.0) ** 2], revert=False)()
        self.assertAlmostEqual(s.kp, 1.0, places=4)
        self.assertTrue(clean())

    def test_a_class_that_wraps_the_problem_steps_it_in_its_with(self):
        b = Basin()
        seen = []
        with Run(b.eval(q=[2.0, 3.0])) as proc:
            while proc.next():
                seen.append(b.q)
        self.assertEqual(seen, [2.0, 3.0])
        self.assertIn("ran", repr(proc))
        self.assertTrue(clean())

    def test_a_wrapping_class_entered_by_a_generator_is_refused(self):
        @contextlib.contextmanager
        def opened(b):
            with Run(b.eval(q=[2.0, 3.0])) as proc:
                yield proc

        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with opened(b) as proc:
                while proc.next():
                    pass
        self.assertIn("generator", str(said.exception))
        self.assertTrue(clean())

    def test_an_async_def_is_refused_naming_a_plain_def(self):
        async def main(b):
            with b.eval(q=[2.0, 3.0]) as proc:
                while proc.next():
                    pass

        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            asyncio.run(main(b))
        text = str(said.exception)
        self.assertIn("plain def", text)
        self.assertNotIn("yield", text)
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_stop_given_another_keyword_names_revert(self):
        b = Basin()
        with b.eval(q=[2.0, 3.0]) as proc:
            while proc.next():
                for wrong in ({"keep": True}, {"on_fail": "keep"}):
                    with self.assertRaises(IllegalArgument, msg=wrong) as said:
                        proc.stop(**wrong)
                    self.assertIn("revert=", str(said.exception))
        self.assertEqual(proc.result.dataframe["q"].tolist(), [2.0, 3.0])
        self.assertTrue(clean())

    def test_the_input_refusal_in_a_simulates_body_offers_only_revert_false(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.simulate(dt=0.25, duration=1.0) as proc:
                while proc.next():
                    b.eval(q=2.0 - b.h)()
        text = str(said.exception)
        self.assertIn("revert=False", text)
        self.assertNotIn("by name", text)
        b = Basin()
        with b.simulate(dt=0.25, duration=1.0) as proc:  # (followed: the input reaches the march)
            while proc.next():
                b.eval(q=2.0 - b.h, revert=False)()
        self.assertGreater(proc.result.dataframe["h"].iloc[-1], h_at(1.0) + 0.05)
        self.assertTrue(clean())

    def test_the_problems_given_with_a_refused_one_do_not_warn_they_never_ran(self):
        b = Given()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(IllegalArgument) as said:
                b.solve(vars="q", obj="SUM(give.h)", combos="give")()
            del said
            gc.collect()
        self.assertFalse([str(w.message) for w in caught if "never run" in str(w.message)])
        self.assertTrue(clean())


if __name__ == "__main__":
    unittest.main()
