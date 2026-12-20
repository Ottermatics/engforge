"""The System verbs: eval, solve, search, simulate, what `revert` and `carry` leave on the system,
and nesting them through procedures.

Each verb is its own problem. Called inside another problem (from a procedure) it gets its own
selection and Result, and the enclosing problem resumes when it returns.
"""

import math
import unittest

import numpy as np

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph
from engforge.problem.options import REMOVED_OPTIONS
from engforge.results import Result


@forge
class Wavy(System):
    """f = cos(3x) + 0.1 (x - 0.5)^2 on [-3, 4]: a local minimum near x = 3.08, the global one at
    x = 1.03530 (f = -0.970708, from a 700,001-point grid)."""

    x: float = field(default=3.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-3.0, "min")
    xv.add_var_constraint(4.0, "max")
    obj = Solver.objective("f")

    @system_property
    def f(self) -> float:
        return float(np.cos(3 * self.x) + 0.1 * (self.x - 0.5) ** 2)


@forge
class Fenced(System):
    """the limit x <= -5 cannot be met inside the bounds [-3, 4]"""

    x: float = field(default=3.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-3.0, "min")
    xv.add_var_constraint(4.0, "max")
    obj = Solver.objective("f")
    fence = Solver.con_ineq("room", 0.0)

    @system_property
    def f(self) -> float:
        return (self.x - 1.0) ** 2

    @system_property
    def room(self) -> float:
        return -5.0 - self.x


@forge
class Open(System):
    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    obj = Solver.objective("f")

    @system_property
    def f(self) -> float:
        return (self.x - 2.0) ** 2


@forge
class Tank(System):
    """dh/dt = q - k h, h(0) = 0, so h(T) = q/k (1 - exp(-k T))."""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    k: float = field(default=1.0)
    h_end: float = field(default=0.0)
    hi = Time.integrate("h", "dh")
    qv = Solver.declare_var("q", combos="design")
    miss_eq = Solver.con_eq("miss", 0.0, combos="design")

    @system_property
    def dh(self) -> float:
        return self.q - self.k * self.h

    @Solver.procedure(combos="design")
    def march(self):
        res = self.simulate(dt=0.01, endtime=1.0)()
        self.h_end = float(res.dataframe["h"].iloc[-1])

    @system_property
    def miss(self) -> float:
        return self.h_end - 1.0


@forge
class Sizer(System):
    """x^2 = load, x >= 0."""

    load: float = field(default=4.0)
    x: float = field(default=1.0)
    xv = Solver.declare_var("x", combos="inner")
    r = Solver.con_eq("resid", 0.0, combos="inner")

    @system_property
    def resid(self) -> float:
        return self.x**2 - self.load


@forge
class Plant(System):
    """choose d so the sizer, solved for load = d, returns x = 3 (d = 9)."""

    sizer: Sizer = Slot.define(Sizer)
    d: float = field(default=2.0)
    dv = Solver.declare_var("d", combos="outer")
    g = Solver.con_eq("gap", 0.0, combos="outer")

    @Solver.procedure(combos="outer")
    def size(self):
        self.sizer.load = self.d
        self.sizer.solve(combos="inner")()

    @system_property
    def gap(self) -> float:
        return self.sizer.x - 3.0


@forge
class Recursive(System):
    """an UNTAGGED procedure that simulates its own system: the simulate selects it again."""

    h: float = field(default=0.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return 1.0 - self.h

    @Solver.procedure
    def march(self):
        self.simulate(dt=0.01, endtime=0.1)()


@forge
class Root(System):
    """x^2 = a: the root a solve finds depends on where it starts (a warm start)"""

    a: float = field(default=4.0)
    b: float = field(default=0.0)
    x: float = field(default=-1.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        return self.x**2 - self.a


@forge
class Shadowed(System):
    """y = 10 a, in a field and outside fields (as econ keeps its costs). A procedure refuses
    a < 0, a post procedure a > 100."""

    a: float = field(default=1.0)
    y: float = field(default=0.0)

    @Solver.procedure
    def compute(self):
        if self.a < 0:
            raise ValueError("a < 0")
        self._shadow = 10.0 * self.a
        self.y = 10.0 * self.a

    @Solver.procedure(mode="post")
    def check(self):
        if self.a > 100:
            raise ValueError("a > 100")

    @system_property
    def shadow(self) -> float:
        return getattr(self, "_shadow", 0.0)


@forge
class Cell(Component):
    v: float = field(default=1.0)


@forge
class Cells(ComponentDict):
    component_type: type = field(default=Cell)


@forge
class Narrow(System):
    """out = a * v of the active cell; a sweep takes the cells one at a time"""

    cells = Slot.define_iterator(Cells, wide=False)
    a: float = field(default=1.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def mul(self):
        self.out = self.a * self.cells.current.v


@forge
class Osc(System):
    w: float = field(default=1.0)

    @system_property
    def force(self) -> float:
        return math.cos(self.w * self.time)


@forge
class Driven(System):
    """x' = cos t from a system in a slot: x(1) = sin 1"""

    osc: Osc = Slot.define(Osc)
    x: float = field(default=0.0)
    xi = Time.integrate("x", "osc.force")


@forge
class Holder(System):
    tank: Tank = Slot.define(Tank)


@forge
class Hull(System):
    """a model whose own field is named like an option removed in 1.0"""

    cb: float = field(default=0.6)  # block coefficient
    L: float = field(default=100.0)

    @system_property
    def disp(self) -> float:
        return self.cb * self.L


@forge
class Acc(System):
    """a procedure that never gives the same result twice: refused"""

    x: float = field(default=1.0)
    k: float = field(default=0.0)

    @Solver.procedure
    def bump(self):
        self.k = self.k + self.x


@forge
class Pre(System):
    """y = 2x, and a procedure refusing x past a limit"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    lim: float = field(default=4.0)

    @Solver.procedure
    def double(self):
        self.y = 2.0 * self.x

    @Solver.procedure
    def limit(self):
        if self.x > self.lim:
            raise ValueError("x past the limit")


@forge
class Guard(System):
    """a post procedure undefined below x = 2, where the system starts"""

    x: float = field(default=1.0)
    z: float = field(default=0.0)

    @Solver.procedure(mode="post")
    def check(self):
        if self.x < 2.0:
            raise RuntimeError("undefined below x = 2")
        self.z = 10.0 * self.x


@forge
class Undeclared(System):
    """an equation and no declared unknown: the unknown comes from add_vars"""

    x: float = field(default=1.0)
    eq = Solver.con_eq("err")

    @system_property
    def err(self) -> float:
        return self.x - 3.0


class TestSolveAndEval(unittest.TestCase):
    def test_solve_keeps_the_answer(self):
        w = Wavy(x=3.0)
        res = w.solve()()
        self.assertIsInstance(res, Result)
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(w.x, 3.08389, places=3)  # the local minimum, kept on the object

    def test_a_reverting_solve_puts_the_system_back(self):
        w = Wavy(x=3.0)
        res = w.solve(revert=True)()
        self.assertEqual(w.x, 3.0)
        self.assertAlmostEqual(res["output"][0]["Xans"]["x"], 3.08389, places=3)
        self.assertAlmostEqual(res.dataframe["x"].iloc[-1], 3.08389, places=3)

    def test_eval_records_without_solving_and_puts_the_system_back(self):
        s = Root()
        res = s.eval(a=[9.0, 16.0])()
        self.assertEqual(res.dataframe["x"].tolist(), [-1.0, -1.0])  # not solved
        self.assertEqual(res.dataframe["r"].tolist(), [-8.0, -15.0])
        self.assertEqual((s.a, s.x), (4.0, -1.0))

    def test_eval_refuses_a_solver_option(self):
        with self.assertRaises(IllegalArgument):
            Root().eval(slv_vars="x")()

    def test_run_is_gone(self):
        self.assertFalse(hasattr(Root(), "run"))

    def test_add_vars_on_a_class_that_declares_no_unknown(self):
        u = Undeclared()
        u.solve(add_vars="x")()  # raised KeyError: 'solver.var'
        self.assertAlmostEqual(u.x, 3.0, places=6)


class TestRevertAndCarry(unittest.TestCase):
    """the table of the verbs: revert says what stays after the verb, carry where each point starts"""

    def solve(self, **kw):
        s = Root()
        res = s.solve(a=[4.0, 9.0], **kw)()
        return s, [round(v, 6) for v in res.dataframe["x"]]

    def test_solve_carries_and_keeps_by_default(self):
        s, rows = self.solve()
        self.assertEqual(rows, [-2.0, -3.0])  # the second point started from -2
        self.assertAlmostEqual(s.x, -3.0, places=6)
        self.assertEqual(s.a, 9.0)

    def test_solve_without_carry(self):
        s = Root(x=1.0)
        res = s.solve(a=[4.0, 9.0], carry=False)()
        self.assertEqual([round(v, 6) for v in res.dataframe["x"]], [2.0, 3.0])
        # the verb keeps: the last point stays, started from the verb's start (x = 1)
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertEqual(s.a, 9.0)

    def test_solve_that_reverts(self):
        s, rows = self.solve(revert=True)
        self.assertEqual(rows, [-2.0, -3.0])
        self.assertEqual((s.a, s.x), (4.0, -1.0))

    def test_solve_without_carry_that_reverts(self):
        s, rows = self.solve(revert=True, carry=False)
        self.assertEqual(rows, [-2.0, -3.0])
        self.assertEqual((s.a, s.x), (4.0, -1.0))

    def test_where_a_point_starts_with_and_without_carry(self):
        # the second point of the sequence sets nothing: it starts from the first, or from the start
        for carry, want in ((True, [5.0, 5.0]), (False, [5.0, 0.0])):
            s = Root()
            res = s.eval(a=[1.0], sequence=[{"b": 5.0}, {}], carry=carry, revert=False)()
            self.assertEqual(res.dataframe["b"].tolist(), want, f"carry={carry}")
            self.assertEqual(s.b, want[-1])

    def test_eval_that_keeps(self):
        s = Root()
        s.eval(a=[9.0, 16.0], revert=False)()
        self.assertEqual((s.a, s.x), (16.0, -1.0))

    def test_simulate_with_carry(self):
        # S4 (option B): a carrying sweep carries the time with the state, so each transient
        # starts where and when the previous one ended (given a duration, time=). Until S4 the
        # clock went back to 0 for each, with the state of t = 1.
        tk = Tank()
        res = tk.simulate(dt=0.01, time=1.0, q=[1.0, 1.0], carry=True)()
        starts = [(c.dataframe["time"].iloc[0], c.dataframe["h"].iloc[0]) for c in res.cases]
        self.assertEqual(starts[0], (0.0, 0.0))
        self.assertEqual(starts[1][0], 1.0)
        self.assertAlmostEqual(starts[1][1], 1 - math.exp(-1.0), places=3)  # where the first ended
        self.assertEqual((tk.h, tk.time), (0.0, 0))

    def test_simulate_that_keeps_continues_from_its_clock(self):
        tk = Tank()
        tk.simulate(dt=0.01, endtime=1.0, revert=False)()
        self.assertEqual(tk.time, 1.0)
        res = tk.simulate(dt=0.01, endtime=2.0, revert=False)()
        self.assertEqual(res.dataframe["time"].iloc[0], 1.0)
        self.assertAlmostEqual(tk.h, 1 - math.exp(-2.0), places=4)
        self.assertEqual(tk.time, 2.0)
        with self.assertRaises(IllegalArgument):
            tk.simulate(dt=0.01, endtime=1.5)()  # the clock is at 2: nothing to march

    def test_a_raw_block_follows_the_same_rule(self):
        s = Root()
        with Scope(s, {}, revert=False):
            s.a = 9.0
        self.assertEqual(s.a, 9.0)
        with Scope(s, {}):
            s.a = 16.0
        self.assertEqual(s.a, 9.0)

    def test_a_block_inside_a_keeping_block_puts_back_by_default(self):
        # until the P4 review a block inside another took the enclosing block's choice
        s = Root()
        with Scope(s, {}, revert=False):
            with Scope(s, {}):
                s.a = 9.0
            self.assertEqual(s.a, 4.0)
            with Scope(s, {}, revert=False):
                s.a = 16.0
        self.assertEqual(s.a, 16.0)

    def test_a_keeping_sweep_over_one_cell_at_a_time_leaves_the_last_point(self):
        # until the P4 review the sweep ended by making the first cell active again, beside the
        # last point's result
        cells = Cells()
        for key, v in (("p", 1.0), ("q", 2.0), ("t", 3.0)):
            cells[key] = Cell(v=v)
        s = Narrow(cells=cells)
        res = s.eval(a=[1.0, 10.0], revert=False)()
        self.assertEqual(res.dataframe["out"].tolist(), [1.0, 10.0, 2.0, 20.0, 3.0, 30.0])
        self.assertEqual((s.a, s.out, s.cells.current.v), (10.0, 30.0, 3.0))


class TestFailure(unittest.TestCase):
    """a verb that raises puts back everything it changed and brings the system up to date there"""

    def settled(self):
        s = Shadowed()
        s.eval(revert=False)()
        return s

    def test_a_verb_that_raises_is_put_back(self):
        # until the P4 review the error path put the fields back without running the procedures,
        # so what is kept outside fields stayed at the failed point
        for kw in (dict(revert=False), dict(revert=True), dict(revert=False, carry=False)):
            s = self.settled()
            with self.assertRaises(ValueError):
                s.eval(a=[4.0, -1.0, 9.0], **kw)()
            self.assertEqual((s.a, s.y, s.shadow), (1.0, 10.0, 10.0), kw)
            self.assertFalse(bool(graph.active))

    def test_a_post_procedure_that_raises(self):
        # until the P4 review the verb's inputs stayed and the next verb could not start
        s = self.settled()
        with self.assertRaises(ValueError):
            s.eval(a=[200.0])()
        self.assertEqual((s.a, s.y, s.shadow), (1.0, 10.0, 10.0))
        self.assertEqual(s.eval(a=[2.0])().dataframe["y"].tolist(), [20.0])

    def test_a_refused_procedure_is_not_run_again_on_the_way_out(self):
        # round 2 of the P4 review: bringing the system up to date after the refusal ran the
        # refused procedure once more, and k grew with every refusal
        s = Acc()
        for _ in range(2):
            with self.assertRaises(IllegalArgument):
                s.eval(x=[2.0])()
            self.assertEqual((s.x, s.k), (1.0, 0.0))

    def test_a_verb_whose_start_raises_puts_back_what_its_start_wrote(self):
        # round 3 of the P4 review: python does not exit a block whose entry raised, so what the
        # entry's pass wrote before the error stayed (y = 10 at x = 5, beside y = 2 before)
        s = Pre()
        s.eval(revert=False)()
        s.x = 5.0  # written outside any problem
        for verb in (s.eval, s.solve):
            with self.assertRaises(ValueError):
                verb()()
            self.assertEqual((s.x, s.y), (5.0, 2.0))
        self.assertFalse(bool(graph.active))

    def test_a_post_phase_undefined_where_the_verb_started_keeps_the_rows(self):
        # round 2 of the P4 review: the post phase run after putting the system back raised, and
        # the verb lost the rows of points that were all fine
        g = Guard()
        res = g.eval(x=[3.0, 4.0])()
        self.assertEqual(res.dataframe["z"].tolist(), [30.0, 40.0])
        self.assertEqual(g.x, 1.0)

    def test_a_solve_that_fails_on_its_own_runs_once(self):
        # round 2 of the P4 review: every failed solve was solved again, at twice the passes
        from engforge.problem import drivers
        from engforge.test.test_pins import NoRoot

        runs = []
        original = drivers.run_minimizer

        def counted(*args, **kw):
            runs.append(1)
            return original(*args, **kw)

        drivers.run_minimizer = counted
        try:
            out = NoRoot().solve()()["output"][0]
        finally:
            drivers.run_minimizer = original
        self.assertFalse(out["success"])
        self.assertEqual(len(runs), 1)

    def test_a_failed_solve_told_to_go_on_fails_its_point_with_its_own_error(self):
        """a solve whose failure stops it (opt_fail=True) in a problem told to go on past a failure
        (exit_on_failure=False): its block puts back and goes on, its point records the row of the
        state the block left and fails with the solve's error (it failed on an unbound local)"""
        from engforge.problem import options
        from engforge.test.test_pins import NoRoot

        s = NoRoot()
        with self.assertLogs(options.log.logger, "WARNING") as said:
            res = s.solve(opt_fail=True, exit_on_failure=False, revert=False)()
        self.assertEqual(len(res.dataframe), 1)
        self.assertIsNone(res["output"][0])
        self.assertEqual(s.x, 0.5)
        said = " ".join(said.output)
        self.assertNotIn("local variable", said)
        self.assertEqual(said.count("solver didnt converge"), 2)  # the block's, then its point's

    def test_a_failed_solve_point_leaves_nothing_for_the_collector(self):
        """the point does not keep the solve's error once it raised it (the error's traceback holds
        the point's frame): sent on or gone past, the failed solve's frames go with the error"""
        import gc

        from engforge.test.test_pins import NoRoot

        def frames_left(**kw):
            gc.collect()
            gc.disable()
            try:
                s = NoRoot()
                try:
                    s.solve(opt_fail=True, revert=False, **kw)()
                except Exception:
                    pass
                del s
                gc.set_debug(gc.DEBUG_SAVEALL)
                gc.collect()
                return {o.f_code.co_name for o in gc.garbage if type(o).__name__ == "frame"}
            finally:
                gc.set_debug(0)
                gc.garbage.clear()
                gc.enable()

        self.assertNotIn("_solve_point", frames_left())  # sent on
        self.assertNotIn("_solve_point", frames_left(exit_on_failure=False))  # gone past


class TestRemovedOptions(unittest.TestCase):
    def test_a_removed_option_is_refused_by_name(self):
        # until the P4 review a problem dropped them without a word: old code that asked to keep
        # (revert_last=False) was put back, old Xnew= code ran at another state
        for name in REMOVED_OPTIONS:
            with self.assertRaises(IllegalArgument, msg=name):
                Scope(Root(), {}, **{name: False})
            with self.assertRaises(IllegalArgument, msg=name):
                Scope(Root(), {name: False})
            with self.assertRaises(IllegalArgument, msg=name):
                Root().solve(**{name: False})()
            with self.assertRaises(IllegalArgument, msg=name) as caught:
                Root().solve()(**{name: False})  # (at a call too, by name)
            self.assertIn("removed in engforge 1.0", str(caught.exception), name)
        self.assertFalse(bool(graph.active))

    def test_a_field_with_a_removed_options_name_is_an_input(self):
        # round 2 of the P4 review: the refusal took a model's own field `cb` for the option
        self.assertEqual(Hull().eval(cb=[0.5, 0.7])().dataframe["disp"].tolist(), [50.0, 70.0])
        with self.assertRaises(IllegalArgument):
            Hull().eval(revert_last=False)()


class TestClock(unittest.TestCase):
    def test_a_system_in_a_slot_reads_the_running_problems_clock(self):
        # until the P4 review a system in a slot read time 0, or the clock of the last problem it
        # was the system of, through its parent's transient: x(1) read 1.0
        d = Driven(osc=Osc())
        x1 = d.simulate(dt=0.01, endtime=1.0)().dataframe["x"].iloc[-1]
        self.assertAlmostEqual(x1, math.sin(1.0), places=4)
        d.osc.eval()()  # the subsystem now has a problem of its own
        x1 = d.simulate(dt=0.01, endtime=1.0)().dataframe["x"].iloc[-1]
        self.assertAlmostEqual(x1, math.sin(1.0), places=4)

    def test_what_a_nested_simulate_keeps_goes_back_with_its_block(self):
        # until the P4 review the clock a nested simulate kept survived the enclosing revert
        h = Holder(tank=Tank())
        with Scope(h, {}):
            h.tank.simulate(dt=0.01, endtime=1.0, revert=False)()
            self.assertAlmostEqual(h.tank.h, 1 - math.exp(-1.0), places=3)
        self.assertEqual((h.tank.h, h.tank.time), (0.0, 0))

    def test_a_kept_transient_inside_a_block_goes_on_from_where_it_ended(self):
        # round 2 of the P4 review: inside an open problem the clock a transient kept was dropped,
        # so "to 1, then on to 2" integrated two more units from h(1): h = 1 - e^-3, not 1 - e^-2
        t = Tank()
        with Scope(t, {}):
            t.simulate(dt=0.01, endtime=1.0, revert=False)()
            self.assertEqual(t.time, 1.0)
            res = t.simulate(dt=0.01, endtime=2.0, revert=False)()
            self.assertEqual(res.dataframe["time"].iloc[0], 1.0)
            self.assertAlmostEqual(t.h, 1 - math.exp(-2.0), places=4)
        self.assertEqual((t.h, t.time), (0.0, 0))  # the block puts it all back
        h = Holder(tank=Tank())  # the same for a system in a slot
        with Scope(h, {}):
            h.tank.simulate(dt=0.01, endtime=1.0, revert=False)()
            h.tank.simulate(dt=0.01, endtime=2.0, revert=False)()
            self.assertAlmostEqual(h.tank.h, 1 - math.exp(-2.0), places=4)

    def test_a_block_that_reverts_puts_back_the_clock_its_transient_kept(self):
        # round 3 of the P4 review: a block inside a keeping block put the state back but not the
        # clock its kept transient had handed up: h = 0 at t = 1, and the next run was refused
        t = Tank()
        with Scope(t, {}, revert=False):
            with Scope(t, {}):
                t.simulate(dt=0.01, endtime=1.0, revert=False)()
            self.assertEqual((t.h, t.time), (0.0, 0))
            t.simulate(dt=0.01, endtime=1.0, revert=False)()
            self.assertAlmostEqual(t.h, 1 - math.exp(-1.0), places=4)


class TestSearch(unittest.TestCase):
    def test_search_finds_the_global_minimum(self):
        w = Wavy(x=3.0)
        res = w.search(config={"options": {"seed": 0}})()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(w.x, 1.03530, places=4)
        self.assertAlmostEqual(w.f, -0.970708, places=5)

    def test_search_needs_bounds(self):
        with self.assertRaises(ValueError):
            Open().search()()

    def test_a_search_stopped_by_its_budget_keeps_its_best_point(self):
        # it reported that it had not converged and put the system back: the best point found
        # (within 1e-8 of the minimum in one measured run) was thrown away
        w = Wavy(x=3.0)
        start = w.f
        budget = {"seed": 0, "maxiter": 3, "popsize": 5, "polish": False, "tol": 0}
        res = w.search(config={"options": budget})()
        out = res["output"][0]
        self.assertFalse(out["success"])  # not converged, and it says so
        self.assertEqual(w.x, out["Xans"]["x"])  # its best point is on the system, and in the row
        self.assertEqual(res.dataframe["x"].iloc[-1], w.x)
        self.assertLess(w.f, start)

    def test_a_search_whose_best_point_breaks_a_limit_is_put_back(self):
        w = Fenced(x=3.0)
        res = w.search(config={"options": {"seed": 0, "maxiter": 1, "popsize": 2, "polish": False}})()
        self.assertFalse(res["output"][0]["success"])
        self.assertEqual(w.x, 3.0)

    def test_a_solve_that_fails_is_still_put_back(self):
        s = Root(a=9.0)
        x = s.x
        self.assertFalse(s.solve(run_config={"options": {"maxiter": 1}})()["output"][0]["success"])
        self.assertEqual(s.x, x)

    def test_search_takes_its_settings_by_either_name(self):
        # round 2 of the P4 review: search(run_config=...) ran differential evolution with scipy's
        # defaults; only config= reached it
        rc = {"options": {"maxiter": 0, "popsize": 2, "seed": 3, "polish": False}}
        by_config = Wavy(x=3.0).search(config=rc)()["output"][0]["ans"]
        by_name = Wavy(x=3.0).search(run_config=rc)()["output"][0]["ans"]
        self.assertEqual((by_name.nfev, list(by_name.x)), (by_config.nfev, list(by_config.x)))


class TestSimulate(unittest.TestCase):
    def test_one_case_per_input_point(self):
        tk = Tank()
        res = tk.simulate(dt=0.01, endtime=1.0, q=[1.0, 2.0])()
        self.assertEqual(len(res.cases), 2)
        for case in res.cases:
            q = case.inputs["q"]
            h_T = case.dataframe["h"].iloc[-1]
            self.assertAlmostEqual(h_T, q * (1 - math.exp(-1.0)), places=3)

    def test_the_system_is_put_back(self):
        tk = Tank()
        tk.simulate(dt=0.01, endtime=1.0, q=2.0)()
        self.assertEqual(tk.h, 0.0)
        self.assertEqual(tk.q, 1.0)
        self.assertEqual(tk.time, 0)


class TestNesting(unittest.TestCase):
    def test_solve_inside_a_solve(self):
        p = Plant(sizer=Sizer())
        res = p.solve(combos="outer")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(p.d, 9.0, places=5)
        self.assertAlmostEqual(p.sizer.x, 3.0, places=5)
        self.assertFalse(bool(graph.active))  # every nested root was released

    def test_what_a_nested_verb_keeps_is_undone_when_its_caller_reverts(self):
        p = Plant(sizer=Sizer())
        res = p.solve(combos="outer", revert=True)()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(res.dataframe["sizer.x"].iloc[-1], 3.0, places=5)
        # the answer d = 9 and the inner answer x = 3 are undone; the system is then brought up
        # to date once at the restored input d = 2: the procedure sizes the sizer for it
        self.assertEqual(p.d, 2.0)
        self.assertEqual(p.sizer.load, 2.0)
        self.assertAlmostEqual(p.sizer.x, math.sqrt(2.0), places=6)

    def test_solve_over_the_result_of_a_transient(self):
        tk = Tank()
        res = tk.solve(combos="design")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(tk.q, 1.0 / (1.0 - math.exp(-1.0)), places=4)
        self.assertEqual(tk.h, 0.0)  # every transient put the state back

    def test_a_nested_solve_keeps_its_run_config(self):
        # until the P4 review a solve inside a problem replaced run_config= with its own tolerance
        one = {"options": {"maxiter": 1}}
        s = Root(a=9.0)
        self.assertFalse(s.solve(revert=True, run_config=one)()["output"][0]["success"])
        with Scope(s, {}):
            res = s.solve(run_config=one)()
        self.assertFalse(res["output"][0]["success"])

    def test_a_procedure_that_reruns_itself_is_refused(self):
        with self.assertRaises(IllegalArgument) as ctx:
            Recursive().solve()()
        self.assertIn("combos", str(ctx.exception))
        self.assertFalse(bool(graph.active))


if __name__ == "__main__":
    unittest.main()
