"""A problem run inside another leaves the unknowns of the problems around it alone, unless it names
them (``vars=``): where an unknown is named decides what it is. The problems around a system are the
open problems the graph lists for it."""

import math
import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge import problem_context
from engforge.problem_context import ProblemExec
from engforge.properties import system_property

EXACT_Q = 1 / (1 - 1 / math.e)  # h(1) = q (1 - 1/e) = 1


def rig_class(q_combos):
    @forge
    class Rig(System):
        """the inner problem (no combos): a^2 = q. The outer problem ("fit"): choose q so the tank,
        filled at a^2 from empty, holds h(1) = 1."""

        h: float = field(default=0.0)
        q: float = field(default=1.0)
        k: float = field(default=1.0)
        a: float = field(default=0.5)
        h_end: float = field(default=0.0)
        moved: float = field(default=0.0)  # how far the nested solve moved q

        qv = Solver.declare_var("q", combos=q_combos)
        qv.add_var_constraint(0.0, "min", combos=q_combos)
        qv.add_var_constraint(5.0, "max", combos=q_combos)
        hit = Solver.con_eq("miss", 0.0, combos="fit")
        hi = Time.integrate("h", "dh")

        av = Solver.declare_var("a")
        av.add_var_constraint(0.0, "min")
        av.add_var_constraint(10.0, "max")
        bal = Solver.con_eq("res", 0.0)

        @system_property
        def res(self) -> float:
            return self.a**2 - self.q

        @system_property
        def dh(self) -> float:
            return self.a**2 - self.k * self.h

        @system_property
        def miss(self) -> float:
            return self.h_end - 1.0

        @Solver.procedure(combos="fit")
        def inner(self):
            q = self.q
            self.solve()()  # the default selection, on the same system
            self.moved = self.q - q
            self.h_end = float(self.simulate(dt=0.1, endtime=1.0)().dataframe["h"].iloc[-1])

    return Rig


FitOnly = rig_class("fit")  # q is the outer problem's alone
Shared = rig_class("fit,default")  # q is also in the default selection


class TestNestedSelection(unittest.TestCase):
    def test_a_nested_default_solve_leaves_the_outer_unknown_alone(self):
        r = Shared()
        with r.solve(combos="fit") as outer:
            inner = r.solve()()
            self.assertEqual(set(inner["output"][0]["Xans"]), {"a"})
            self.assertEqual(r.q, 1.0)
            self.assertAlmostEqual(r.a, 1.0, places=6)

    def test_outside_any_problem_the_default_selection_has_both(self):
        r = Shared()
        res = r.solve()()
        self.assertEqual(set(res["output"][0]["Xans"]), {"q", "a"})

    def test_a_nested_problem_that_names_the_outer_unknown_moves_it(self):
        r = Shared()
        with r.solve(combos="fit"):
            inner = r.solve(vars="q,a", zeros="res")()  # the compositional choice
            self.assertEqual(set(inner["output"][0]["Xans"]), {"q", "a"})

    def test_the_outer_solve_is_the_same_whatever_the_default_selection_holds(self):
        counts = {}
        for cls in (FitOnly, Shared):
            r = cls()
            res = r.solve(combos="fit")()
            out = res["output"][0]
            self.assertTrue(out["success"])
            self.assertAlmostEqual(r.q, EXACT_Q, places=5)
            self.assertEqual(r.moved, 0.0)
            counts[cls] = out["ans"].nfev
        self.assertEqual(counts[FitOnly], counts[Shared])

    def test_an_unrelated_problem_inside_is_not_narrowed(self):
        r, other = Shared(), Shared()
        with r.solve(combos="fit"):
            res = other.solve()()  # another system: q there is not the outer problem's
            self.assertEqual(set(res["output"][0]["Xans"]), {"q", "a"})

    def test_nothing_is_left_open(self):
        r = Shared()
        r.solve(combos="fit")()
        self.assertFalse(ProblemExec.cls_is_active())


class TestParentProblem(unittest.TestCase):
    """the problem a nested problem runs inside is the innermost open problem that answers for its
    system (graph membership), not the problem opened just before it"""

    def test_a_nested_problem_s_result_is_under_the_outer_case(self):
        from engforge.test.test_verbs import Plant, Sizer

        p = Plant(sizer=Sizer())
        res = p.solve(combos="outer")()
        children = res.cases[0].children
        self.assertEqual(len(children), 1)  # the latest pass's: the answer's
        self.assertAlmostEqual(p.d, 9.0, places=5)
        self.assertAlmostEqual(children[0].dataframe["x"].iloc[-1], 3.0, places=5)

    def test_each_point_holds_the_problems_run_at_it(self):
        @forge
        class Sweep(System):
            load: float = field(default=4.0)
            x: float = field(default=1.0)
            xv = Solver.declare_var("x", combos="inner")
            r = Solver.con_eq("resid", 0.0, combos="inner")

            @system_property
            def resid(self) -> float:
                return self.x**2 - self.load

            @Solver.procedure(combos="outer")
            def size(self):
                self.solve(combos="inner")()

        s = Sweep()
        res = s.eval(load=[4.0, 9.0, 16.0], combos="outer")()  # the eval puts the load back after
        found = [[round(c.dataframe["x"].iloc[-1], 6) for c in case.children] for case in res.cases]
        self.assertEqual(found, [[2.0], [3.0], [4.0]])  # not the refresh after the revert

    def test_a_nested_solve_left_with_no_unknown_evaluates(self):
        r = Shared(a=0.7)
        with r.solve(combos="fit"):
            with r.solve():  # its unknown is a: q is the outer problem's
                before = (r.q, r.a)
                with self.assertLogs(problem_context.log.logger, "WARNING") as said:
                    res = r.solve()()  # q and a are both taken
                self.assertEqual(set(res["output"][0]["Xans"] or {}), set())
                self.assertEqual(len(res.dataframe), 1)
                self.assertEqual((r.q, r.a), before)
        # it says so, naming who solves each (the S3 review: it evaluated silently)
        said = " ".join(said.output)
        self.assertIn("every unknown of this solve is solved by a problem around it", said)
        self.assertIn(f"q (the solve on {type(r).__name__})", said)
        self.assertIn(f"a (the solve on {type(r).__name__})", said)

    def test_a_nested_solve_left_with_no_unknown_says_so_once_to_each_solve_around_it(self):
        # the S4 review: it said so at every evaluation of the solve around it (28 times in one)
        runs = []

        @forge
        class Both(System):
            """the outer solve takes q and a: the nested default solve has both taken"""

            q: float = field(default=1.0)
            a: float = field(default=0.5)
            qv = Solver.declare_var("q", combos="fit,default")
            av = Solver.declare_var("a", combos="fit,default")
            r1 = Solver.con_eq("res", 0.0, combos="fit")
            r2 = Solver.con_eq("res2", 0.0, combos="fit")

            @system_property
            def res(self) -> float:
                return self.a**2 - self.q

            @system_property
            def res2(self) -> float:
                return self.q - 4.0

            @Solver.procedure(combos="fit")
            def nested(self):
                self.solve()()
                runs.append(1)

        b = Both()
        for _ in range(2):  # two solves around it: once each
            runs.clear()
            with self.assertLogs(problem_context.log.logger, "WARNING") as said:
                out = b.solve(combos="fit")()["output"][0]
            self.assertTrue(out["success"])
            self.assertGreater(len(runs), 1)
            left = [m for m in said.output if "solved by a problem around it" in m]
            self.assertEqual(len(left), 1)

    def test_an_unrelated_problem_is_nobody_s_child(self):
        r, other = Shared(), Shared()
        with r.eval() as outer:
            other.eval()()
        self.assertEqual(outer.result.cases[0].children, [])

    def test_a_kept_transient_s_time_goes_back_with_the_problem_around_it(self):
        r, other = Shared(), Shared()
        with r.eval():
            with other.eval():  # opened inside, on another system
                r.simulate(dt=0.1, endtime=1.0, revert=False)()
            self.assertAlmostEqual(r.time, 1.0)  # r's problem goes on from where its transient ended
        self.assertEqual(r.time, 0.0)  # and puts it back with everything else



@forge
class Pump(Component):
    """an unknown on a component that two systems hold"""

    q: float = field(default=1.0)
    qv = Solver.declare_var("q", combos="fit,default")
    qv.add_var_constraint(0.0, "min", combos="fit,default")
    qv.add_var_constraint(5.0, "max", combos="fit,default")


@forge
class Side(System):
    """a**2 = pump.q: its default selection takes pump.q and a"""

    pump: Pump = Slot.define(Pump)
    a: float = field(default=0.5)
    av = Solver.declare_var("a")
    av.add_var_constraint(0.0, "min")
    bal = Solver.con_eq("res", 0.0)

    @system_property
    def res(self) -> float:
        return self.a**2 - self.pump.q


SIDES = {}


@forge
class Main(System):
    """solves pump.q so that the side's a is 1.5 (q = 2.25); the side system is not in a slot"""

    pump: Pump = Slot.define(Pump)
    a_seen: float = field(default=0.0)
    hit = Solver.con_eq("miss", 0.0, combos="fit")
    INNER = []

    @system_property
    def miss(self) -> float:
        return self.a_seen - 1.5

    @Solver.procedure(combos="fit")
    def inner(self):
        side = SIDES[id(self)]
        before = self.pump.q
        out = side.solve()()["output"][0]
        Main.INNER.append((sorted(out["Xans"] or {}), self.pump.q - before))
        self.a_seen = side.a


@forge
class MainAlias(Main):
    """as Main, through a field of its own: a signal writes x to pump.q, so pump.q is one quantity
    with x, the unknown of the outer problem"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(0.0, "min", combos="fit")
    xv.add_var_constraint(5.0, "max", combos="fit")
    feed = Signal.define("pump.q", "x")


class TestUnknownsOfSharedComponents(unittest.TestCase):
    """the S3 review: a nested problem on a system the outer problem does not hold still moved the
    outer's unknown on a component both hold. An unknown is left to the problem around that solves
    it, whichever system the nested problem is on."""

    def test_the_inner_solve_leaves_the_outer_unknown_on_a_shared_component(self):
        pump = Pump()
        m = Main(pump=pump)
        SIDES[id(m)] = Side(pump=pump)
        Main.INNER.clear()
        try:
            out = m.solve(combos="fit")()["output"][0]
        finally:
            SIDES.pop(id(m), None)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(pump.q, 2.25, places=6)
        self.assertTrue(Main.INNER)
        for xans, moved in Main.INNER:
            self.assertEqual((xans, moved), (["a"], 0.0))

    def test_the_inner_solve_leaves_an_unknown_the_outer_solves_through_a_signal(self):
        # the S4 review: pump.q is merged into the outer's x; the inner solve still took pump.q,
        # moved it, and the outer did not settle
        pump = Pump()
        m = MainAlias(pump=pump)
        SIDES[id(m)] = Side(pump=pump)
        Main.INNER.clear()
        try:
            out = m.solve(combos="fit")()["output"][0]
        finally:
            SIDES.pop(id(m), None)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(m.x, 2.25, places=6)
        self.assertAlmostEqual(pump.q, 2.25, places=6)
        self.assertTrue(Main.INNER)
        for xans, moved in Main.INNER:
            self.assertEqual((xans, moved), (["a"], 0.0))



@forge
class Bare(System):
    """its default selection takes pump.q only"""

    pump: Pump = Slot.define(Pump)


@forge
class Mid(System):
    """solves pump.q = 2; its procedure solves a Bare on the same pump, which leaves q to it"""

    pump: Pump = Slot.define(Pump)
    hit = Solver.con_eq("miss", 0.0, combos="fit")

    @system_property
    def miss(self) -> float:
        return self.pump.q - 2.0

    @Solver.procedure(combos="fit")
    def inner(self):
        Bare(pump=self.pump).solve()()


@forge
class Top(System):
    """solves k = 3; its procedure builds and solves a new Mid at each evaluation"""

    k: float = field(default=1.0)
    kv = Solver.declare_var("k", combos="fit")
    kv.add_var_constraint(0.0, "min", combos="fit")
    kv.add_var_constraint(10.0, "max", combos="fit")
    hit = Solver.con_eq("gap", 0.0, combos="fit")

    @system_property
    def gap(self) -> float:
        return self.k - 3.0

    @Solver.procedure(combos="fit")
    def mid(self):
        Mid(pump=Pump()).solve(combos="fit")()


class TestLeftOutSaidOnce(unittest.TestCase):
    def test_three_levels_say_it_once_for_the_outermost_problem(self):
        # the verification round: said once per middle problem, a new one at each evaluation
        with self.assertLogs(problem_context.log.logger, "WARNING") as said:
            out = Top().solve(combos="fit")()["output"][0]
        self.assertTrue(out["success"])
        lines = [s for s in said.output if "solved by a problem around it" in s]
        self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
