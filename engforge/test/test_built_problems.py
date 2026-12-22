"""A verb builds a problem and runs nothing: ``pb = system.solve(...)``. The problem is run by calling
it (``pb()``: every point, returns the Result) or by opening it (``with pb as p:``: the block runs once
inside the open problem, and leaving it runs the points). A problem built and never run warns."""

import gc
import inspect
import math
import os
import subprocess
import sys
import textwrap
import threading
import unittest
import warnings

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge.problem.drivers import NESTED_SOLVE_TOL
from engforge.problem import Scope, Problem, IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.results import Result

QUICK = {"options": {"seed": 0, "maxiter": 10, "popsize": 5}}


@forge
class Bowl(System):
    """f is least at x = 2"""

    x: float = field(default=0.0)
    w: float = field(default=5.0)

    xv = Solver.declare_var("x", combos="pick")
    xv.add_var_constraint(-3.0, "min", combos="pick")
    xv.add_var_constraint(4.0, "max", combos="pick")
    best = Solver.objective("f", combos="pick")

    @system_property
    def f(self) -> float:
        return (self.x - 2.0) ** 2 + 1.0


@forge
class Tank(System):
    """dh/dt = q - k h, h(0) = 0, so h(T) = q/k (1 - exp(-k T))"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    k: float = field(default=1.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.k * self.h


@forge
class Root(System):
    """x^2 = load, x >= 0"""

    load: float = field(default=4.0)
    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    r = Solver.con_eq("resid", 0.0)

    @system_property
    def resid(self) -> float:
        return self.x**2 - self.load


@forge
class Tripping(System):
    """its procedure raises while `trip` is set"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    trip: float = field(default=0.0)

    @Solver.procedure()
    def double(self):
        if self.trip > 0:
            raise ValueError("tripped")
        self.y = 2 * self.x


@forge
class Named(System):
    """fields named like the options of other libraries: carry and scope are inputs"""

    carry: float = field(default=1.0)
    scope: float = field(default=1.0)


@forge
class Part(Component):
    v: float = field(default=1.0)

    @system_property
    def twice(self) -> float:
        return 2.0 * self.v


@forge
class Holder(System):
    part: Part = Slot.define(Part)
    a: float = field(default=0.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)


def never_run(caught) -> list:
    return [str(w.message) for w in caught if "never run" in str(w.message)]


class TestBuilding(unittest.TestCase):
    def test_a_verb_builds_a_problem_and_runs_nothing(self):
        b, t = Bowl(), Tank()
        written = graph.stamp
        built = {
            "eval": b.eval(w=1.0),
            "solve": b.solve(combos="pick"),
            "search": b.search(combos="pick", config=QUICK),
            "simulate": t.simulate(dt=0.01, duration=1.0),
        }
        for verb, pb in built.items():
            with self.subTest(verb=verb):
                self.assertIsInstance(pb, Problem)
                self.assertEqual(pb.verb, verb)
                self.assertIsNone(pb.result)
                self.assertIn("not run", repr(pb))
        self.assertEqual(graph.stamp, written)  # nothing was written anywhere
        self.assertEqual((b.x, b.w, t.h), (0.0, 5.0, 0.0))
        self.assertIsNone(graph.innermost(b))
        self.assertIsNone(graph.innermost(t))
        self.assertFalse(bool(graph.active))
        for verb, pb in built.items():
            with self.subTest(ran=verb):
                self.assertIsInstance(pb(), Result)

    def test_a_problem_dropped_without_running_warns_at_that_statement(self):
        b = Bowl()
        with self.assertWarns(RuntimeWarning) as caught:
            b.solve(combos="pick"); line = inspect.currentframe().f_lineno  # fmt: skip
        text = str(caught.warning)
        self.assertIn("never run", text)
        self.assertIn("solve", text)
        self.assertTrue(os.path.samefile(caught.filename, __file__), caught.filename)
        self.assertEqual(caught.lineno, line)
        self.assertEqual(b.x, 0.0)
        self.assertIsNone(graph.innermost(b))

    def test_every_verb_warns_by_its_name(self):
        b, t = Bowl(), Tank()
        for verb, build in {
            "eval": lambda: b.eval(),
            "solve": lambda: b.solve(combos="pick"),
            "search": lambda: b.search(combos="pick"),
            "simulate": lambda: t.simulate(dt=0.01, duration=1.0),
        }.items():
            with self.subTest(verb=verb):
                with self.assertWarns(RuntimeWarning) as caught:
                    build()
                self.assertIn(f"{verb} problem", str(caught.warning))

    def test_a_problem_that_ran_does_not_warn(self):
        b = Bowl()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b.solve(combos="pick")()  # called
            with b.eval():  # opened
                pass
            kept = b.eval()
            kept()
            del kept
            gc.collect()
        self.assertEqual(never_run(caught), [])

    def test_a_problem_that_failed_does_not_warn(self):
        b = Bowl()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(IllegalArgument):
                b.eval(nothing_of_that_name=1.0)  # refused when it was built
            with self.assertRaises(IllegalArgument):
                b.eval(vars="x")
            with self.assertRaises(IllegalArgument):
                b.eval()(combos="other")  # refused at the call
            with self.assertRaises(ZeroDivisionError):
                with b.eval():
                    1 / 0
            gc.collect()
        self.assertEqual(never_run(caught), [])
        self.assertFalse(bool(graph.active))

    def test_a_problem_never_run_warns_when_the_script_ends(self):
        script = textwrap.dedent(
            """
            import engforge.logging as _elog
            _elog.LOG_LEVEL = 50
            _elog.LoggingMixin.log_level = 50
            from engforge import System, forge, field

            @forge
            class S(System):
                x: float = field(default=0.0)

            pb = S().eval(x=1.0)
            """
        )
        # -B: a suite run that writes no bytecode stays that way in the child
        out = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("never run", out.stderr)
        self.assertNotIn("Exception ignored", out.stderr)

    def test_a_block_left_suspended_in_a_generator_ends_the_script_quietly(self):
        script = textwrap.dedent(
            """
            from engforge import System, forge, field

            @forge
            class S(System):
                x: float = field(default=0.0)

            def held(s):
                with s.eval(x=1.0) as p:
                    yield p

            s = S()
            g = held(s)
            next(g)  # the problem is open when the script ends
            """
        )
        out = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("Traceback", out.stderr)
        self.assertNotIn("Exception ignored", out.stderr)

    def test_what_the_problem_says_it_is(self):
        b = Bowl()
        pb = b.solve(combos="pick")
        self.assertIn("not run", repr(pb))
        pb()
        self.assertIn("ran", repr(pb))
        bad = b.solve(combos="pick", vars="nothing_there")  # refused when it opens
        with self.assertRaises(IllegalArgument):
            bad()
        self.assertIn("failed", repr(bad))
        self.assertIsNone(bad.result)
        raising = b.eval()
        with self.assertRaises(ZeroDivisionError):
            with raising:
                1 / 0
        self.assertIn("failed", repr(raising))
        raising()  # and it runs afterwards
        self.assertIn("ran", repr(raising))


class TestCalling(unittest.TestCase):
    def test_a_call_runs_every_point_and_returns_the_result(self):
        b = Bowl()
        pb = b.solve(combos="pick", w=[1.0, 2.0])
        res = pb()
        self.assertIsInstance(res, Result)
        self.assertIs(pb.result, res)
        self.assertEqual(res.dataframe["w"].tolist(), [1.0, 2.0])
        self.assertAlmostEqual(b.x, 2.0, places=5)  # solve keeps its answer
        self.assertIn("ran", repr(pb))
        self.assertFalse(bool(graph.active))

    def test_a_second_call_runs_again(self):
        b = Bowl()
        pb = b.solve(combos="pick")
        first = pb()
        b.x = -1.0
        second = pb()
        self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertIsNot(first, second)
        self.assertIs(pb.result, second)
        self.assertEqual(len(first.dataframe), 1)  # a run's rows are its own
        self.assertEqual(len(second.dataframe), 1)

    def test_a_call_takes_inputs_for_that_run(self):
        b = Bowl()
        pb = b.eval(w=1.0)
        self.assertEqual(pb(w=[2.0, 3.0]).dataframe["w"].tolist(), [2.0, 3.0])
        self.assertEqual(pb().dataframe["w"].tolist(), [1.0])
        self.assertEqual(pb(x=1.5).dataframe[["w", "x"]].values.tolist(), [[1.0, 1.5]])

    def test_a_call_takes_no_options(self):
        b, t = Bowl(), Tank()
        pb = b.solve(combos="pick")
        for option in ("combos", "revert", "after", "on_fail", "config", "inputs"):
            with self.subTest(option=option):
                with self.assertRaises(IllegalArgument) as caught:
                    pb(**{option: None})  # it belongs to the problem as it was built
                self.assertIn(f"{option} is an option", str(caught.exception))
                self.assertIn("solve(", str(caught.exception))
        with self.assertRaises(IllegalArgument):
            t.simulate(dt=0.01, duration=1.0)(duration=2.0)
        self.assertEqual(b.x, 0.0)
        self.assertFalse(bool(graph.active))
        pb()
        self.assertAlmostEqual(b.x, 2.0, places=5)

    def test_an_input_is_checked_when_the_problem_is_built(self):
        b = Bowl()
        with self.assertRaises(IllegalArgument):
            b.eval(lod=3.0)  # no field of that name: refused at the verb, nothing to run
        with self.assertRaises(IllegalArgument):
            b.solve(combos="pick", inputs=[{"lod": 1.0}])
        pb = b.eval()
        with self.assertRaises(IllegalArgument):
            pb(lod=3.0)  # and at a call, before the problem opens
        self.assertIsNone(pb.result)
        self.assertFalse(bool(graph.active))

    def test_a_call_cannot_replace_what_a_row_of_inputs_sets(self):
        b = Bowl()
        pb = b.eval(inputs=[{"w": 1.0}, {"w": 2.0}])
        with self.assertRaises(IllegalArgument) as caught:
            pb(w=5.0)
        self.assertIn("rows of inputs", str(caught.exception))
        self.assertEqual(pb(x=1.0).dataframe[["w", "x"]].values.tolist(), [[1.0, 1.0], [2.0, 1.0]])

    def test_a_run_that_fails_as_it_opens_has_no_result(self):
        s = Tripping()
        pb = s.eval(x=[2.0, 3.0])
        first = pb()
        s.trip = 1.0  # the problem's first pass, when it opens, now raises
        with self.assertRaises(ValueError):
            pb()
        self.assertIsNone(pb.result)
        self.assertIn("failed", repr(pb))
        self.assertEqual(first.dataframe["x"].tolist(), [2.0, 3.0])

    def test_a_point_that_fails_as_it_starts_is_skipped_when_told_to_go_on(self):
        s = Tripping()
        res = s.eval(trip=[0.0, 1.0, 0.0], x=[3.0], on_fail="skip")()
        self.assertEqual(res.dataframe["trip"].tolist(), [0.0, 0.0])
        self.assertEqual(res.dataframe["y"].tolist(), [6.0, 6.0])
        self.assertEqual((s.trip, s.x), (0.0, 1.0))
        self.assertFalse(bool(graph.active))
        with self.assertRaises(ValueError):
            s.eval(trip=[0.0, 1.0, 0.0])()  # by default the first failure ends the run

    def test_a_problem_holds_what_it_was_built_with(self):
        b = Bowl()
        ws, rows, given = [1.0, 2.0], [{"x": 0.5}], {"w": [1.0]}
        pb = b.eval(rows, w=ws)
        other = b.eval(given)
        ws.append(3.0)  # the caller's lists, rows and dict change afterwards
        rows[0]["x"] = 9.0
        rows.append({"x": 0.25})
        given["w"].append(4.0)
        given["x"] = 7.0
        self.assertEqual(pb().dataframe[["w", "x"]].values.tolist(), [[1.0, 0.5], [2.0, 0.5]])
        self.assertEqual(other().dataframe[["w", "x"]].values.tolist(), [[1.0, 0.0]])

    def test_a_solve_is_nested_when_it_runs_inside_another_problem(self):
        r, b = Root(), Bowl()
        pb = r.solve()  # built outside any problem
        with pb:
            self.assertIsNone(graph.innermost(r)._run_config.tol)
        with b.eval():
            with pb:
                self.assertEqual(graph.innermost(r)._run_config.tol, NESTED_SOLVE_TOL)
        self.assertAlmostEqual(r.x, 2.0, places=6)

    def test_the_nested_tolerance_is_read_where_it_is_kept(self):
        """the drivers module keeps it: set there, a nested solve takes it"""
        from unittest import mock

        from engforge.problem import drivers

        r, b = Root(), Bowl()
        with mock.patch.object(drivers, "NESTED_SOLVE_TOL", 1e-6):
            with b.eval():
                with r.solve():
                    self.assertEqual(graph.innermost(r)._run_config.tol, 1e-6)

    def test_a_transient(self):
        t = Tank()
        pb = t.simulate(dt=0.01, duration=1.0)
        res = pb()
        self.assertAlmostEqual(res.dataframe["h"].iloc[-1], 1 - math.exp(-1.0), places=4)
        self.assertEqual((t.h, t.time), (0.0, 0.0))  # simulate puts back, the clock too
        again = pb(q=2.0)
        self.assertAlmostEqual(again.dataframe["h"].iloc[-1], 2 * (1 - math.exp(-1.0)), places=4)
        self.assertEqual((t.h, t.q, t.time), (0.0, 1.0, 0.0))


class TestOpening(unittest.TestCase):
    def test_leaving_the_block_runs_the_points(self):
        b = Bowl()
        with b.solve(combos="pick") as p:
            self.assertIsInstance(p, Problem)
            self.assertIn("open", repr(p))
            self.assertTrue(bool(graph.active))
            self.assertEqual(b.x, 0.0)  # no point has run
        self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertFalse(bool(graph.active))
        self.assertEqual(len(p.result.dataframe), 1)

    def test_what_the_block_writes_is_part_of_the_problem(self):
        b = Bowl()
        with b.eval() as p:  # eval puts back what changed
            b.w = 9.0
        self.assertEqual(p.result.dataframe["w"].tolist(), [9.0])
        self.assertEqual(b.w, 5.0)
        with b.solve(combos="pick"):  # solve keeps it
            b.w = 9.0
        self.assertEqual(b.w, 9.0)
        self.assertAlmostEqual(b.x, 2.0, places=5)

    def test_a_call_in_the_block_runs_the_points_there_and_leaving_does_not_run_them_again(self):
        b = Bowl()
        with b.eval(w=[1.0, 2.0]) as p:
            res = p()
            self.assertEqual(res.dataframe["w"].tolist(), [1.0, 2.0])
            self.assertTrue(bool(graph.active))  # still open
        self.assertIs(p.result, res)
        self.assertEqual(res.dataframe["w"].tolist(), [1.0, 2.0])

    def test_each_call_in_the_block_runs_the_points_again(self):
        b = Bowl()
        with b.eval() as p:
            b.w = 1.0
            p()
            b.w = 2.0
            p(x=0.5)
        self.assertEqual(p.result.dataframe[["w", "x"]].values.tolist(), [[1.0, 0.0], [2.0, 0.5]])
        self.assertEqual((b.w, b.x), (5.0, 0.0))

    def test_an_error_in_the_block_puts_the_system_back_and_runs_no_point(self):
        b = Bowl()
        pb = b.solve(combos="pick")
        with self.assertRaises(ZeroDivisionError):
            with pb:
                b.w = 9.0
                1 / 0
        self.assertEqual((b.x, b.w), (0.0, 5.0))
        self.assertFalse(bool(graph.active))
        pb()  # and it runs afterwards
        self.assertAlmostEqual(b.x, 2.0, places=5)

    def test_an_error_at_a_point_leaves_nothing_open(self):
        b = Bowl()
        with self.assertRaises(IllegalArgument):
            with b.eval(nothing_of_that_name=1.0):
                b.w = 9.0
        self.assertEqual(b.w, 5.0)
        self.assertFalse(bool(graph.active))

    def test_a_problem_opens_again_after_it_closed(self):
        b = Bowl()
        pb = b.eval()
        with pb:
            b.w = 1.0
        first = pb.result
        with pb:
            b.w = 2.0
        self.assertEqual(first.dataframe["w"].tolist(), [1.0])
        self.assertEqual(pb.result.dataframe["w"].tolist(), [2.0])

    def test_an_open_problem_cannot_be_opened_again(self):
        b = Bowl()
        pb = b.eval()
        with pb:
            with self.assertRaises(IllegalArgument):
                with pb:
                    pass
            self.assertTrue(bool(graph.active))  # the first is still open
        self.assertFalse(bool(graph.active))
        self.assertEqual(len(pb.result.dataframe), 1)

    def test_only_the_innermost_open_problem_runs_its_points(self):
        b = Bowl()
        with b.eval(w=1.0) as outer:
            # (kept: one that puts back what it does, opened before the outer's steps, is refused)
            with b.eval(w=2.0, revert=False) as inner:
                with self.assertRaises(IllegalArgument):
                    outer()
            self.assertEqual(inner.result.dataframe["w"].tolist(), [2.0])
        self.assertEqual(outer.result.dataframe["w"].tolist(), [1.0])
        self.assertEqual(b.w, 5.0)
        self.assertFalse(bool(graph.active))

    def test_a_refused_call_in_the_block_leaves_the_points_to_the_exit(self):
        b = Bowl()
        with b.eval(w=[1.0, 2.0]) as p:
            with self.assertRaises(IllegalArgument):
                p(lod=3.0)
            with self.assertRaises(IllegalArgument):
                p(revert=True)
        self.assertEqual(p.result.dataframe["w"].tolist(), [1.0, 2.0])

    def test_a_call_from_another_thread_is_refused_and_the_block_still_runs(self):
        b = Bowl()
        refused = []

        def other():
            try:
                p()
            except IllegalArgument as error:
                refused.append(error)

        with b.eval(w=[1.0, 2.0]) as p:
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()
        self.assertEqual(len(refused), 1)
        self.assertIn("thread", str(refused[0]))
        self.assertEqual(p.result.dataframe["w"].tolist(), [1.0, 2.0])
        self.assertFalse(bool(graph.active))

    def test_a_block_whose_problem_was_closed_under_it_says_so(self):
        b, r = Bowl(), Root()

        def held():
            with b.solve(combos="pick"):
                yield

        outer = held()
        next(outer)  # the generator's problem opens first
        with self.assertRaises(IllegalArgument) as caught:
            with r.solve() as inner:
                r.load = 9.0
                outer.close()  # closes it, and the problem opened inside it, out of order
        self.assertIn("closed by a problem around it", str(caught.exception))
        self.assertIn("failed", repr(inner))
        self.assertEqual(r.x, 1.0)  # its points did not run
        self.assertFalse(bool(graph.active))
        r.load = 4.0
        self.assertAlmostEqual(inner().dataframe["x"].iloc[-1], 2.0, places=5)

    def test_a_problem_closed_by_the_problem_around_it_is_not_left_open(self):
        b = Bowl()
        inner = b.eval(w=2.0, revert=False)  # (kept: a reverting one would be refused as it opens)
        with self.assertRaises(IllegalArgument) as said:
            with b.eval(w=1.0):
                inner.__enter__()  # opened by hand and never left: the outer block refuses
        self.assertIn("another problem open inside it", str(said.exception))
        self.assertFalse(bool(graph.active))
        self.assertEqual(b.w, 5.0)
        self.assertNotIn("open", repr(inner))
        self.assertEqual(inner().dataframe["w"].tolist(), [2.0])

    def test_a_problem_run_in_the_block_is_nested_in_it(self):
        b = Bowl()
        with b.eval() as p:
            b.solve(combos="pick")()
            self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertAlmostEqual(p.result.dataframe["x"].iloc[0], 2.0, places=5)
        self.assertEqual(b.x, 0.0)  # what the nested solve kept went back with the eval

    def test_the_block_sets_where_a_transient_starts(self):
        t = Tank()
        with t.simulate(dt=0.01, duration=1.0) as p:
            t.q = 2.0
        self.assertAlmostEqual(p.result.dataframe["h"].iloc[-1], 2 * (1 - math.exp(-1.0)), places=4)
        self.assertEqual((t.h, t.q, t.time), (0.0, 1.0, 0.0))


class TestRoundTwo(unittest.TestCase):
    """what the second review of P1 found"""

    def test_a_field_named_like_no_option_is_an_input_and_an_option_is_no_field(self):
        n = Named()
        res = n.eval({"carry": 7.0, "scope": 2.0})()
        self.assertEqual(res.dataframe[["carry", "scope"]].values.tolist(), [[7.0, 2.0]])
        self.assertEqual(n.eval(carry=7.0)().dataframe["carry"].tolist(), [7.0])
        self.assertEqual(n.eval()(carry=8.0, scope=9.0).dataframe[["carry", "scope"]].values.tolist(), [[8.0, 9.0]])
        with self.assertRaises(IllegalArgument) as caught:
            n.eval(kind=3.0)  # an option of the solve: eval does not solve
        self.assertIn("does not solve", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            n.eval()(kind=3.0)
        self.assertIn("kind is an option", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            forge(type("Kinded", (System,), {"__annotations__": {"kind": float}, "kind": field(default=1.0)}))
        self.assertIn("kind", str(caught.exception))

    def test_a_call_hints_only_at_options_its_verb_takes(self):
        b = Bowl()
        with self.assertRaises(IllegalArgument) as caught:
            b.eval()(dt=1.0)  # an option: a call takes inputs only
        self.assertIn("dt is an option", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            b.eval()(config={})
        self.assertIn("config is an option", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            Tank().simulate(dt=0.1, duration=1.0)(dt=0.2)
        self.assertIn("Tank.simulate(dt=", str(caught.exception))

    def test_a_misspelt_path_through_a_slot_is_refused(self):
        h = Holder(part=Part())
        with self.assertRaises(IllegalArgument):
            h.eval(**{"part.vv": 2.0})  # before: built, ran, and the input was dropped
        with self.assertRaises(IllegalArgument):
            h.eval(**{"part.twice": 2.0})  # a property is not an input
        with self.assertRaises(IllegalArgument):
            h.eval()(**{"part.vv": 2.0})
        self.assertEqual(h.eval(**{"part.v": 2.0})().dataframe["part.v"].tolist(), [2.0])

    def test_a_call_and_the_groups_a_problem_was_built_with(self):
        h = Holder(part=Part())
        pb = h.eval(**{"a,b": [(1.0, 2.0), (3.0, 4.0)]})
        with self.assertRaises(IllegalArgument) as caught:
            pb(a=5.0)  # part of the group: the whole group is replaced or nothing
        self.assertIn("a,b", str(caught.exception))
        res = pb(**{"a,b,c": [(5.0, 6.0, 7.0)]})  # covers the built group: replaces it
        self.assertEqual(res.dataframe[["a", "b", "c"]].values.tolist(), [[5.0, 6.0, 7.0]])
        plain = h.eval(a=1.0)
        self.assertEqual(plain(**{"a,b": [(8.0, 9.0)]}).dataframe[["a", "b"]].values.tolist(), [[8.0, 9.0]])
        rows = h.eval(inputs=[{"a": 1.0}, {"a": 2.0}])
        with self.assertRaises(IllegalArgument):
            rows(**{"a,b": [(5.0, 6.0)]})  # through a group too

    def test_a_problem_keeps_its_own_run_config_and_rows(self):
        from collections import UserDict
        from engforge.run_config import RunConfig

        cfg = RunConfig(method="SLSQP", options={"maxiter": 1})
        alone = Root(x=1.0).solve(load=9.0, config=RunConfig(method="SLSQP", options={"maxiter": 1}))()
        r = Root(x=1.0)
        pb = r.solve(load=9.0, config=cfg)
        cfg.options["maxiter"] = 200
        self.assertEqual(pb().dataframe["x"].tolist(), alone.dataframe["x"].tolist())
        row = UserDict({"a": 1.0})
        h = Holder(part=Part())
        built = h.eval(inputs=[row])
        row["a"] = 99.0
        self.assertEqual(built().dataframe["a"].tolist(), [1.0])
        kw = {"options": {"maxiter": 5}}
        sim = Tank().simulate(dt=0.1, duration=0.5, config=kw)
        kw["options"]["maxiter"] = 7
        self.assertEqual(sim._given["config"].options, {"maxiter": 5})
        sim()

    def test_a_failed_point_keeps_its_own_case(self):
        s = Tripping()
        res = s.eval(inputs=[{"trip": 0.0}, {"trip": 1.0}, {"trip": 0.0}], x=[2.0], on_fail="skip")()
        self.assertEqual([c.inputs.get("trip") for c in res.cases], [0.0, 1.0, 0.0])
        self.assertEqual([len(c.rows) for c in res.cases], [1, 0, 1])

    def test_a_block_whose_call_failed_says_failed(self):
        s = Tripping()
        with s.eval(x=[2.0, 3.0]) as p:
            with self.assertRaises(ValueError):
                p(trip=1.0)
        self.assertIn("failed", repr(p))
        p()
        self.assertIn("ran", repr(p))

    def test_a_problem_abandoned_inside_another_is_put_back(self):
        a, b, c = Tripping(), Tripping(), Tripping()
        A, B, C = a.eval(x=[2.0]), b.eval(x=[3.0]), c.eval(x=[4.0])
        A.__enter__()
        a.x = 10.0
        B.__enter__()
        b.x = 20.0
        C.__enter__()
        c.x = 30.0
        with self.assertRaises(IllegalArgument):
            A.__exit__(None, None, None)  # out of order: B and C are still open inside it
        repr(B), repr(C)  # looking at them changes nothing
        for inner in (C, B):
            with self.assertRaises(IllegalArgument) as caught:
                inner.__exit__(None, None, None)
            self.assertIn("closed by a problem around it", str(caught.exception))
        self.assertEqual((a.x, b.x, c.x), (1.0, 1.0, 1.0))
        self.assertFalse(bool(graph.active))
        self.assertEqual(C().dataframe["x"].tolist(), [4.0])


if __name__ == "__main__":
    unittest.main()
