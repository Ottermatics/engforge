"""Limits (`engforge.limits`): a value kept at or above a ``min``, at or below a ``max``. What a side may be,
where it goes with an unknown or a state and where it is a declaration of its own (`Solver.limit`), what a
problem makes of it (a bound, a constraint, a state held within it), which problems have it, and what is
refused where it is written."""

import math
import unittest

import numpy as np

from engforge import Component, Signal, Slot, Solver, System, Time, Trace, field, forge
from engforge.access import row_of
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import SchemaError, graph
from engforge.properties import system_property
from engforge.test.test_evaluate import Said


@forge
class Rod(System):
    """a rod as light as its stress allows: load / d**2 <= allow, d between 0.1 and 10"""

    d: float = field(default=3.0)
    load: float = field(default=100.0)
    allow: float = field(default=25.0)

    size = Solver.declare_var("d", min=0.1, max=10.0)
    strong = Solver.limit("stress", max="allow")
    light = Solver.objective("mass")

    @system_property
    def stress(self) -> float:
        return self.load / self.d**2

    @system_property
    def mass(self) -> float:
        return self.d**2


@forge
class Tank(Component):
    height: float = field(default=2.0)


def push(system, problem):
    return system.top - 1.0


@forge
class Push(System):
    """x goes as far up as it may: the least of (x - 100)**2"""

    x: float = field(default=0.0)
    top: float = field(default=4.0)
    tank = Slot.define(Tank, none_ok=True, default_ok=False)
    far = Solver.objective("miss", tag="far")

    as_path = Solver.declare_var("x", max="top", tag="path")
    as_expression = Solver.declare_var("x", max="0.5*top + 1", tag="expression")
    as_function = Solver.declare_var("x", max=push, tag="function")
    as_lambda = Solver.declare_var("x", max=lambda who, where: who.top / 2, tag="lambda")
    as_number = Solver.declare_var("x", max=2.5, tag="number")
    as_constant = Solver.declare_var("x", max="5/2", tag="constant")
    in_a_part = Solver.declare_var("x", min=-10.0, max="tank.height", tag="part")

    @system_property
    def miss(self) -> float:
        return (self.x - 100.0) ** 2


def bounds(system, **options) -> dict:
    """the bounds each unknown of a problem on `system` is given, by name"""
    with Scope(system, dict(options), root=True) as run:
        return dict(zip(run.plan.Xref, run.plan.constraints["bounds"]))


def constraints(system, **options) -> list:
    """the names of the constraints of a problem on `system`"""
    with Scope(system, dict(options), root=True) as run:
        return list(run.plan.constraints["info"])


class TestWhatASideIs(unittest.TestCase):
    """a number, a path or an expression of the paths of what declares it, or a function (system, problem)"""

    def test_each_form_holds_the_unknown(self):
        for tag, x in (("path", 4.0), ("expression", 3.0), ("function", 3.0), ("lambda", 2.0), ("number", 2.5),
                       ("constant", 2.5)):
            with self.subTest(tag):
                p = Push()
                out = p.solve(tags=f"far,{tag}")()["output"][0]
                self.assertTrue(out["success"])
                self.assertAlmostEqual(p.x, x, places=6)

    def test_a_number_is_a_bound_and_the_others_are_constraints(self):
        for tag in ("number", "constant"):
            self.assertEqual(bounds(Push(), tags=tag)["x"], [None, 2.5])
            self.assertEqual(constraints(Push(), tags=tag), [])
        for tag in ("path", "expression", "function", "lambda"):
            self.assertEqual(bounds(Push(), tags=tag)["x"], [None, None])
            self.assertEqual(constraints(Push(), tags=tag), ["x.max"])

    def test_it_is_read_where_the_problem_is(self):
        p = Push()
        for top in (4.0, 7.0):
            p.solve(tags="far,path", top=top)()
            self.assertAlmostEqual(p.x, top, places=6)

    def test_through_a_slot(self):
        p = Push(tank=Tank(height=3.0))
        p.solve(tags="far,part")()
        self.assertAlmostEqual(p.x, 3.0, places=6)
        p.tank = Tank(height=1.0)  # (it follows the part that is there)
        p.solve(tags="far,part")()
        self.assertAlmostEqual(p.x, 1.0, places=6)

    def test_a_side_in_an_empty_slot_is_left_out_and_said(self):
        self.assertEqual(constraints(Push(), tags="part"), [])
        self.assertEqual(bounds(Push(), tags="part")["x"], [-10.0, None])
        with Scope(Push(), {"tags": "part"}, root=True) as run:
            self.assertEqual(run.plan._sys_refs["missing"], {"x.max": "warn"})
        with Scope(Push(tank=Tank()), {"tags": "part"}, root=True) as run:
            self.assertEqual(run.plan._sys_refs["missing"], {})

    def test_a_number_of_numpy_is_a_number(self):
        for value in (np.float64(2.5), np.int64(2), np.float32(2.5)):
            decl = Solver.declare_var("x", max=value)
            self.assertEqual(decl.limits["max"], float(value))
            self.assertIn(type(decl.limits["max"]), (int, float))

    def test_an_infinite_side_is_none(self):
        self.assertEqual(dict(Solver.declare_var("x", min=-math.inf, max=math.inf).limits), {})
        self.assertEqual(dict(Solver.declare_var("x", min=0, max=np.inf).limits), {"min": 0})


@forge
class Named(System):
    """x wants to be 100, y wants to be -100; `mirror` is x by another name"""

    x: float = field(default=1.0)
    y: float = field(default=1.0)
    mirror: float = field(default=1.0)
    room: float = field(default=8.0)
    same = Signal.define("mirror", "x")

    wide = Solver.declare_var("x", min=-50.0, max=50.0)
    deep = Solver.declare_var("y", min=-50.0, max=50.0)
    cost = Solver.objective("miss")

    tight = Solver.limit("x", max=5.0, tag="tight")
    tighter = Solver.limit("mirror", max=3.0, tag="mirror")
    read = Solver.limit("x", max="room", tag="read")
    both = Solver.limit("x + y", min=-2.0, max=2.0, tag="both")
    ratio = Solver.limit(lambda s, p: s.x - s.y, max=10.0, tag="ratio")
    off = Solver.limit("x", min=-1.0, max=6.0, active=False)

    @system_property
    def miss(self) -> float:
        return (self.x - 100.0) ** 2 + (self.y + 100.0) ** 2


class TestALimitOfItsOwn(unittest.TestCase):
    """`Solver.limit`: a bound of what the problem moves, a constraint on anything else"""

    def test_a_limit_of_a_value_holds_and_is_reported_by_its_side(self):
        rod = Rod()
        out = rod.solve()()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(rod.d, 2.0, places=6)
        self.assertEqual(set(out["Ycon"]), {"strong.max"})
        self.assertAlmostEqual(out["Ycon"]["strong.max"], 0.0, places=5)
        rod.solve(allow=100.0)()
        self.assertAlmostEqual(rod.d, 1.0, places=6)

    def test_on_an_unknown_it_is_a_bound_and_the_tightest_holds(self):
        self.assertEqual(bounds(Named()), {"x": [-50.0, 50.0], "y": [-50.0, 50.0]})
        self.assertEqual(bounds(Named(), tags="tight")["x"], [-50.0, 5.0])
        self.assertEqual(bounds(Named(), tags="tight,mirror")["x"], [-50.0, 3.0])  # (x by its other name)
        self.assertEqual(constraints(Named(), tags="tight,mirror"), [])
        n = Named()
        self.assertTrue(n.solve(tags="tight,mirror")()["output"][0]["success"])
        self.assertAlmostEqual(n.x, 3.0, places=6)

    def test_on_an_unknown_a_path_is_read_at_each_x(self):
        self.assertEqual(constraints(Named(), tags="read"), ["read.max"])
        n = Named()
        n.solve(tags="read")()
        self.assertAlmostEqual(n.x, 8.0, places=6)

    def test_two_sides(self):
        self.assertEqual(constraints(Named(), tags="both"), ["both.min", "both.max"])
        for left, x, y, within in (("!y", 1.0, 1.0, (4.0, 0.0)), ("!x", 1.0, -3.0, (0.0, 4.0))):
            with self.subTest(left):  # (one unknown left out: x goes up to the one side, y down to the other)
                n = Named()
                out = n.solve(tags=f"both,{left}")()["output"][0]
                self.assertAlmostEqual(n.x, x, places=6)
                self.assertAlmostEqual(n.y, y, places=6)
                self.assertEqual(list(out["Ycon"]), ["both.min", "both.max"])
                np.testing.assert_allclose(list(out["Ycon"].values()), within, rtol=0, atol=1e-6)

    def test_of_a_function(self):
        n = Named(x=1.0, y=-1.0)
        n.solve(tags="ratio")()
        self.assertAlmostEqual(n.x - n.y, 10.0, places=5)

    def test_which_problems_have_it(self):
        none = {"x": [-50.0, 50.0], "y": [-50.0, 50.0]}
        for tags, x in (
            ("tight", [-50.0, 5.0]),
            ("tight.max", [-50.0, 5.0]),  # (one side by its path)
            ("t*.max", [-50.0, 3.0]),
            ("off", [-1.0, 6.0]),
            ("off.min", [-1.0, 50.0]),
            ("limits", [-50.0, 3.0]),  # (every one that is active)
            ("tight,!tight", none["x"]),
            ("tight,!tight.max", none["x"]),
            ("tight,!limits", [None, None]),
            ("tight,!x.min", [None, 5.0]),
            ("*,!*.max", [-50.0, None]),
            ("default", none["x"]),
        ):
            with self.subTest(tags):
                self.assertEqual(bounds(Named(), tags=tags)["x"], x)

    def test_a_problem_named_at_the_call_has_what_goes_with_its_unknowns(self):
        rod = Rod()
        self.assertEqual(constraints(rod, vars="d", obj="mass"), [])
        self.assertEqual(bounds(rod, vars="d", obj="mass"), {"d": [0.1, 10.0]})
        self.assertEqual(constraints(rod, vars="d", obj="mass", tags="default"), ["strong.max"])

    def test_a_march_without_a_solver_reads_none(self):
        @forge
        class Falls(System):
            h: float = field(default=1.0)
            low = Solver.limit("speed", max=-1.0)
            fall = Time.integrate("h", "speed")

            @system_property
            def speed(self) -> float:
                return 2.0

        f = Falls()
        f.simulate(dt=0.5, duration=1.0, revert=False)()
        self.assertAlmostEqual(f.h, 3.0, places=9)
        graph.forget(Falls)


@forge
class Level(System):
    """a tank that fills at q: h held between 0 and its height"""

    h: float = field(default=0.0)
    q: float = field(default=0.7)
    height: float = field(default=1.0)
    gauge: float = field(default=0.0)
    seen = Signal.define("gauge", "h")

    fill = Time.integrate("h", "dh", min=0.0, max="height")
    alarm = Solver.limit("h", max=0.75, tag="alarm")
    needle = Solver.limit("gauge", max=lambda s, p: s.height / 4, tag="needle")

    @system_property
    def dh(self) -> float:
        return self.q


class TestAState(unittest.TestCase):
    """a march holds a state within its limits, its own and those declared on it"""

    def marched(self, tags=None, **inputs):
        df = Level().simulate(0.25, 4.0, **({"tags": tags} if tags else {}), **inputs)().dataframe
        return df["time"].to_numpy(dtype=float), df["h"].to_numpy(dtype=float)

    def test_its_own(self):
        t, h = self.marched()
        np.testing.assert_allclose(h, np.minimum(0.7 * t, 1.0), rtol=0, atol=1e-9)
        t, h = self.marched(height=0.6)
        np.testing.assert_allclose(h, np.minimum(0.7 * t, 0.6), rtol=0, atol=1e-9)
        t, h = self.marched(q=-0.7, h=1.0)
        np.testing.assert_allclose(h, np.maximum(1.0 - 0.7 * t, 0.0), rtol=0, atol=1e-9)

    def test_one_declared_on_it_and_by_another_name_of_it(self):
        t, h = self.marched("alarm")
        np.testing.assert_allclose(h, np.minimum(0.7 * t, 0.75), rtol=0, atol=1e-9)
        t, h = self.marched("alarm,needle")
        np.testing.assert_allclose(h, np.minimum(0.7 * t, 0.25), rtol=0, atol=1e-9)

    def test_left_out(self):
        t, h = self.marched("!h.max")
        np.testing.assert_allclose(h, 0.7 * t, rtol=0, atol=1e-9)

    def test_a_limit_read_off_another_state_is_read_where_that_state_is(self):
        @forge
        class Chase(System):
            """b chases a, which moves away at 1: b may not pass it"""

            a: float = field(default=1.0)
            b: float = field(default=0.0)
            one: float = field(default=1.0)
            five: float = field(default=5.0)
            away = Time.integrate("a", "one")
            chase = Time.integrate("b", "five", max="a")

        df = Chase().simulate(0.25, 2.0)().dataframe
        t, b = df["time"].to_numpy(dtype=float), df["b"].to_numpy(dtype=float)
        np.testing.assert_allclose(b, np.minimum(5.0 * t, 1.0 + t), rtol=0, atol=2e-2)
        self.assertTrue((b <= df["a"].to_numpy(dtype=float) + 1e-12).all())
        graph.forget(Chase)

    def test_of_a_trace(self):
        """a rate given at a call holds its field within the sides given with it, each in every form"""
        for top, end in ((1.5, 1.5), ("height", 1.0), ("2*height", 2.0), (lambda s, p: s.height + 0.25, 1.25)):
            with self.subTest(top=top):
                level = Level()
                df = level.simulate(0.25, 4.0, gauge=Trace.rate("1", max=top), tags="!signals,!states")().dataframe
                self.assertAlmostEqual(df["gauge"].iloc[-1], end, places=9)


@forge
class Basin(System):
    """what comes in less what runs off: dx = q - x, at rest at x = q; what runs off fills a second one"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    q: float = field(default=3.0)
    rim: float = field(default=2.0)
    fill = Time.integrate("x", "dx")
    pour = Time.integrate("y", "dy")
    top = Solver.limit("x", max=2.0, tag="number")
    floor = Solver.limit("x", min=4.0, tag="floor")
    edge = Solver.limit("x", max="rim", tag="path")

    @system_property
    def dx(self) -> float:
        return self.q - self.x

    @system_property
    def dy(self) -> float:
        return self.x**2 - self.y


@forge
class Shelf(Component):
    x: float = field(default=0.0)
    q: float = field(default=3.0)
    fill = Time.integrate("x", "dx", max=2.0)

    @system_property
    def dx(self) -> float:
        return self.q - self.x


class TestAtRestWithinLimits(unittest.TestCase):
    """a steady solve finds where a march would rest: a state at a limit it is pushed past is at rest there"""

    def rests(self, system, tags=None, **inputs):
        asks = {"tags": tags} if tags is not None else {}
        out = system.solve(steady=True, **asks, **inputs)()["output"][0]
        self.assertTrue(out["success"], out["ans"])
        return system, out

    def test_inside_them_it_is_where_every_rate_is_0(self):
        for tags, rim in ((None, 9.0), ("path,number", 9.0), ("path", math.inf)):
            with self.subTest(tags, rim=rim):
                basin, _ = self.rests(Basin(q=1.5, rim=rim), tags)
                self.assertAlmostEqual(basin.x, 1.5, delta=1e-12)
                self.assertAlmostEqual(basin.y, 2.25, delta=1e-12)

    def test_at_one_it_is_pushed_past(self):
        for tags, inputs, x in (
            ("number", {}, 2.0), ("path", {}, 2.0), ("path", {"rim": 2.5}, 2.5), ("path,number", {"rim": 1.0}, 1.0),
            ("floor", {}, 4.0), ("number", {"x": 2.0}, 2.0), ("number", {"x": 7.0}, 2.0), ("path", {"x": 7.0}, 2.0),
        ):
            with self.subTest(tags, **inputs):
                basin, out = self.rests(Basin(), tags, **inputs)
                self.assertAlmostEqual(basin.x, x, delta=1e-9)
                self.assertAlmostEqual(basin.y, x**2, delta=1e-8)  # (the other one is at rest for it)
                self.assertAlmostEqual(out["Ycon"]["dx"], 0.0, delta=1e-9)
                self.assertGreater(abs(basin.dx), 0.4)  # (what pushes it is still there)

    def test_a_limit_that_moves_with_another_state(self):
        """a level that rises slowly to a lip far above it, whose height is another level's, below the floor at first"""

        @forge
        class Lip(System):
            x: float = field(default=-5.0)
            y: float = field(default=0.0)
            other = Time.integrate("x", lambda s, p: 3.0 - s.x)
            slow = Time.integrate("y", lambda s, p: 1e-4, min=0.0, max="40000*x")

        self.addCleanup(graph.forget, Lip)
        with Said() as said:
            lip, out = self.rests(Lip())
        self.assertAlmostEqual(lip.x, 3.0, delta=1e-9)
        self.assertAlmostEqual(lip.y, 120000.0, delta=1e-6)
        self.assertNotIn("nit", out["ans"])
        self.assertEqual(said.text, "")

    def test_as_a_march_ends(self):
        """with a rate that is the same wherever the state is, only a limit stops it"""
        for tags, inputs, h in (
            (None, {}, 1.0), (None, {"height": 0.6}, 0.6), (None, {"q": -0.7, "h": 0.9}, 0.0), ("alarm", {}, 0.75),
            ("alarm,needle", {}, 0.25), (None, {"h": 1.0}, 1.0), (None, {"height": 40.0}, 40.0),
        ):
            with self.subTest(tags, **inputs):
                asks = {"tags": tags} if tags else {}
                end = Level().simulate("adaptive", 60.0, **asks, **inputs)().dataframe["h"].iloc[-1]
                level, _ = self.rests(Level(), tags, **inputs)
                self.assertAlmostEqual(level.h, h, delta=1e-9)
                self.assertAlmostEqual(end, h, delta=1e-9)

    def test_with_an_unknown_that_decides_the_rate(self):
        """(its start is past what the limit lets the state reach: the rates are seen as they are all the same)"""
        for limits, goal, q, x in (("number", 1.0, 1.0, 1.0), ("path", 1.0, 1.0, 1.0), ("number,path", 1.9, 1.9, 1.9)):
            for start in (3.0, 9.0, 0.5):
                with self.subTest(limits, goal=goal, start=start):
                    basin, out = self.rests(Basin(q=start), limits, vars="q", zeros=f"x - {goal}")
                    self.assertAlmostEqual(basin.q, q, delta=1e-9)
                    self.assertAlmostEqual(basin.x, x, delta=1e-9)
                    self.assertAlmostEqual(basin.y, x**2, delta=1e-8)

    def test_beside_a_state_at_its_limit_the_others_are_solved(self):
        """two basins, the first held at its rim, the second's inflow solved for its level"""

        @forge
        class Twins(System):
            one = Slot.define(Shelf)
            two = Slot.define(Shelf)
            inflow = Solver.declare_var("two.q", min=0.0, max=10.0)
            level = Solver.con_eq("two.x", "one.x / 4")

        self.addCleanup(graph.forget, Twins)
        twins, _ = self.rests(Twins())
        self.assertAlmostEqual(twins.one.x, 2.0, delta=1e-9)
        self.assertAlmostEqual(twins.two.x, 0.5, delta=1e-9)
        self.assertAlmostEqual(twins.two.q, 0.5, delta=1e-9)

    def test_the_least_of_an_objective_over_the_states_at_rest(self):
        """an optimizer is given the same equations: a state it brings to a limit rests there"""
        for start in (0.5, 3.0):
            for goal, x in ((1.0, 1.0), (5.0, 2.0)):
                with self.subTest(goal, start=start):
                    chosen = {"q": {"min": 0.0, "max": 9.0}}
                    basin, _ = self.rests(Basin(q=start), "number", vars=chosen, obj=f"(x - {goal})**2")
                    self.assertAlmostEqual(basin.x, x, delta=1e-4)
                    self.assertAlmostEqual(min(basin.q, 2.0), x, delta=1e-4)  # (more than the rim's keeps it there)

    def test_a_jacobian_has_the_response_of_the_rate_itself(self):
        for x in (0.0, 1.9, 2.0):
            with self.subTest(x):
                jac = Basin(x=x).solve(steady=True, tags="number").jacobian(wrt=["x", "q"])
                self.assertAlmostEqual(jac.loc["dx", "x"], -1.0, places=6)
                self.assertAlmostEqual(jac.loc["dx", "q"], 1.0, places=6)

    def test_two_states_of_which_one_rests_inside_its_limits(self):
        """two vessels: the root finder is at the limit of the first before the second is where it rests"""

        @forge
        class Vessels(System):
            x: float = field(default=0.0)
            y: float = field(default=0.0)
            above = Time.integrate("x", lambda s, p: 3.0 - s.x, min=-3.0, max=2.0, tag="over")
            below = Time.integrate("y", lambda s, p: s.x - 1.0 - 2.0 * s.y, max=1.0, tag="over")
            # they even out fast and drain slowly: at the start neither rate says where they come to rest
            slow = Time.integrate("x", lambda s, p: 0.1 * (s.y - s.x) - 1.0, tag="even")
            fast = Time.integrate("y", lambda s, p: 100.0 * (s.x - s.y) + 10.0, min=-5.0, tag="even")

        self.addCleanup(graph.forget, Vessels)
        for tags, x, y in (("over", 2.0, 0.5), ("even", -15.0, -5.0)):
            with self.subTest(tags):
                with Said() as said:
                    vessels, out = self.rests(Vessels(), tags)
                self.assertAlmostEqual(vessels.x, x, delta=1e-9)
                self.assertAlmostEqual(vessels.y, y, delta=1e-9)
                self.assertLess(out["ans"].fun, 1e-9)  # (found as a root)
                self.assertEqual(said.text, "")

    def test_an_equation_of_the_rate_beside_it_is_one_of_its_own(self):
        """(`zeros="dx"`: that rate is 0, which at rest at the limit it need not be)"""
        with Said():
            basin, _ = self.rests(Basin(x=2.0, y=4.0), "number", vars="q", zeros="dx")
        self.assertAlmostEqual(basin.dx, 0.0, delta=1e-7)
        self.assertLessEqual(basin.x, 2.0)

    def test_the_model_is_asked_nothing_past_a_limit_and_nothing_infinite(self):
        @forge
        class Endless(System):
            h: float = field(default=0.0)
            top: float = field(default=math.inf)
            asked: list = field(factory=list)
            fill = Time.integrate("h", "dh", min=0.0, max="top")

            @system_property(reads=["h"])
            def dh(self) -> float:
                self.asked.append(self.h)
                return 0.7

        self.addCleanup(graph.forget, Endless)
        for top in (math.inf, -1.0):  # (nothing stops it; a max below its min)
            with self.subTest(top):
                endless = Endless(top=top)
                with Said() as said:
                    self.assertFalse(endless.solve(steady=True)()["output"][0]["success"])
                self.assertTrue(all(0.0 <= h < math.inf for h in endless.asked), endless.asked)
                self.assertNotIn("root solve failed", said.text)

    def test_left_out(self):
        self.assertAlmostEqual(self.rests(Basin(), "number,!top.max")[0].x, 3.0, delta=1e-12)

    def test_nothing_stops_it(self):
        for tags, height in (("!limits", 1.0), ("!h.max", 1.0), (None, math.inf)):
            with self.subTest(tags):
                level = Level(height=height)
                self.assertFalse(level.solve(steady=True, tags=tags)()["output"][0]["success"])
                self.assertEqual(level.h, 0.0)  # (put back)

    def test_a_rate_held_at_a_value_is_the_rate_itself(self):
        basin = Basin()
        out = basin.solve(steady={"x": 1.5}, tags="number")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(basin.x, 1.5, delta=1e-12)

    def test_two_states_of_one_rate_each_rest_within_their_own(self):
        @forge
        class Pair(System):
            a: float = field(default=0.0)
            b: float = field(default=0.0)
            q: float = field(default=1.0)
            one = Time.integrate("a", "q", max=2.0)
            two = Time.integrate("b", "q", max=3.0, tag="held")
            loose = Time.integrate("b", "q", tag="loose")

        self.addCleanup(graph.forget, Pair)
        pair, _ = self.rests(Pair(), "held")
        self.assertAlmostEqual(pair.a, 2.0, delta=1e-9)
        self.assertAlmostEqual(pair.b, 3.0, delta=1e-9)
        self.assertFalse(Pair().solve(steady=True, tags="loose")()["output"][0]["success"])


@forge
class Root(System):
    """equations with one unknown each, and where the model was asked for them"""

    x: float = field(default=9.0)
    asked: list = field(factory=list)
    cap: float = field(default=2.0)

    sqrt = Solver.declare_var("x", min=0.0, tag="sqrt")
    rooted = Solver.con_eq("root_of_x", 1.5, tag="sqrt")
    log = Solver.declare_var("x", min=1e-9, tag="log")
    logged = Solver.con_eq("log_of_x", -2.0, tag="log")
    low = Solver.declare_var("x", max=3.0, tag="low")
    high = Solver.declare_var("x", min=3.0, tag="high")
    either = Solver.declare_var("x", tag="either")
    two = Solver.con_eq("one_or_five", tag="low,high,either")
    under = Solver.limit("twice", max="cap", tag="under")
    over = Solver.limit("twice", min=9.0, tag="over")
    least = Solver.limit("twice", min="cap", tag="least")
    pinned = Solver.declare_var("x", min=5.0, max=5.0, tag="pinned")
    small = Solver.declare_var("x", max=4.0, tag="small")
    five = Solver.con_eq("x", 5.0, tag="pinned,small")
    edge = Solver.declare_var("x", max=5.0, tag="edge")
    cube = Solver.con_eq("x**3", 125.0, tag="edge")
    y: float = field(default=0.5)
    first = Solver.declare_var("x", min=0.0, max=1.0, tag="pair")
    second = Solver.declare_var("y", min=0.1, tag="pair")
    one = Solver.con_eq("x", 1.0, tag="pair")
    both = Solver.con_eq("y**2 + x", 5.0, tag="pair")

    def at(self) -> float:
        self.asked.append(self.x)
        return self.x

    @system_property(reads=["x"])
    def root_of_x(self) -> float:
        return math.sqrt(self.at())

    @system_property(reads=["x"])
    def log_of_x(self) -> float:
        return math.log(self.at())

    @system_property(reads=["x"])
    def one_or_five(self) -> float:
        return (self.at() - 1.0) * (self.x - 5.0)

    @system_property
    def twice(self) -> float:
        return 2.0 * self.x


class TestASquareSystemWithinLimits(unittest.TestCase):
    """as many equations as unknowns, and limits: a root within them, found as a root"""

    def solved(self, tags, **inputs):
        root = Root()
        out = root.solve(tags=tags, **inputs)()["output"][0]
        return root, out

    def test_the_model_is_asked_within_the_limits_only(self):
        """(a square root and a logarithm raise below 0, where a step of the root finder goes)"""
        for tags, start, x, low in (("sqrt", 9.0, 2.25, 0.0), ("log", 5.0, math.exp(-2.0), 1e-9)):
            with self.subTest(tags):
                root, out = self.solved(tags, x=start)
                self.assertTrue(out["success"])
                self.assertAlmostEqual(root.x, x, delta=1e-12)
                self.assertGreaterEqual(min(root.asked), low)
                self.assertLess(len(set(root.asked)), 40)

    def test_the_root_within_the_limits_is_the_answer(self):
        for tags, start, x in (("low", 2.95, 1.0), ("high", 3.0, 5.0), ("low", 3.0, 1.0), ("high", 9.0, 5.0)):
            with self.subTest(tags, start=start):
                root, out = self.solved(tags, x=start)
                self.assertTrue(out["success"])
                self.assertAlmostEqual(root.x, x, delta=1e-12)

    def test_a_root_on_a_limit(self):
        for start in (1.0, 5.0):
            with self.subTest(start):
                root, out = self.solved("edge", x=start)
                self.assertTrue(out["success"])
                self.assertAlmostEqual(root.x, 5.0, delta=1e-9)
        with Said() as said:
            root, out = self.solved("pinned")
        self.assertTrue(out["success"])
        self.assertEqual(root.x, 5.0)
        self.assertEqual(said.text, "")

    def test_a_root_on_the_limit_of_one_unknown_and_inside_for_another(self):
        """(the solver comes to that limit before it has the other one)"""
        root, out = self.solved("pair", x=0.5)
        self.assertTrue(out["success"])
        self.assertEqual(root.x, 1.0)
        self.assertAlmostEqual(root.y, 2.0, delta=1e-10)
        self.assertNotIn("nit", out["ans"])  # (a root: no minimizer after it)

    def test_a_limit_of_a_value_holds_at_the_root(self):
        """the root nearest the start breaks it: the other one is the answer"""
        for tags, start, x in (("either", 4.5, 5.0), ("either,under", 1.5, 1.0), ("either,under", 0.5, 1.0), ("either,over", 5.5, 5.0)):
            with self.subTest(tags, start=start):
                root, out = self.solved(tags, x=start)
                self.assertTrue(out["success"], out["ans"])
                self.assertAlmostEqual(root.x, x, delta=1e-9)
        for start in (0.5, 1.0, 1.5, 20.0):  # (a root on it holds it to within its last digits)
            with self.subTest("on it", start=start):
                root, out = self.solved("log,least", cap=2.0 * math.exp(-2.0), x=start)
                self.assertTrue(out["success"], out["ans"])
                self.assertNotIn("nit", out["ans"])
        root, out = self.solved("either,under", x=4.5)
        self.assertTrue(not out["success"] or abs(root.x - 1.0) < 1e-6, out)

    def test_no_root_within_them_is_a_failed_solve_that_names_the_limit(self):
        root, out = self.solved("small", x=1.0)
        self.assertFalse(out["success"])
        self.assertEqual(root.x, 1.0)  # (put back)
        self.assertIn("x is at its max 4 (x.max)", out["ans"].message)
        root, out = self.solved("either,under", cap=1.0, x=1.5)  # (2x <= 1, and x is 1 or 5)
        self.assertFalse(out["success"])
        self.assertIn(". At the answer under.max is broken by", out["ans"].message)

    def test_the_solves_of_a_march(self):
        """an unknown within limits at each rate evaluation of a march"""

        @forge
        class Leaky(System):
            h: float = field(default=4.0)
            w: float = field(default=1.0)
            fall = Time.integrate("h", "dh")
            flow = Solver.declare_var("w", min=0.0, max=50.0)
            loss = Solver.con_eq("w**2", "h")

            @system_property
            def dh(self) -> float:
                return -self.w

        self.addCleanup(graph.forget, Leaky)
        df = Leaky().simulate(0.5, 2.0, run_solver=True)().dataframe
        t = df["time"].to_numpy(dtype=float)
        np.testing.assert_allclose(df["h"].to_numpy(dtype=float), (2.0 - t / 2.0) ** 2, rtol=0, atol=1e-9)


class TestAtACall(unittest.TestCase):
    """``vars={path: {"min": .., "max": ..}}`` gives a field that no declaration names its limits"""

    def test_each_form(self):
        for top, load in ((400.0, 400.0), ("4*allow", 100.0), ("allow", 25.0), (lambda s, p: 2 * s.allow, 50.0)):
            with self.subTest(top=top):
                rod = Rod(load=1.0)
                out = rod.solve(vars={"load": {"min": 0.0, "max": top}}, obj="load", kind="max")()["output"][0]
                self.assertTrue(out["success"])
                self.assertAlmostEqual(rod.load, load, places=4)

    def refused(self, sides, *says):
        with self.assertRaises(IllegalArgument) as refusal:
            Rod().solve(vars={"load": sides}, obj="load")()
        for text in says:
            self.assertIn(text, str(refusal.exception))

    def test_what_is_refused(self):
        self.refused({"maximum": 3.0}, "min", "max")
        self.refused({"max": "alow"}, "'alow'", "Rod")
        self.refused({"max": True}, "True", "number")
        self.refused({"min": 3.0, "max": 1.0}, "min 3.0", "max 1.0")
        self.refused({"max": "load <= allow"}, "load <= allow", "compares")
        self.refused(3.0, "min", "max")

    def test_a_declared_unknown_has_the_limits_it_declares(self):
        with self.assertRaises(IllegalArgument) as refusal:
            Rod().solve(vars={"d": {"max": 3.0}}, obj="mass")()
        self.assertIn("declared unknown", str(refusal.exception))


class TestWhatIsRefused(unittest.TestCase):
    """where it is written, naming the fix"""

    def refused(self, error, make, *says):
        with self.assertRaises(error) as refusal:
            make()
        for text in says:
            self.assertIn(text, str(refusal.exception))

    #: what may take sides, each called with the sides given
    TAKES = {
        "declare_var": lambda **sides: Solver.declare_var("x", **sides),
        "integrate": lambda **sides: Time.integrate("x", "v", **sides),
        "limit": lambda **sides: Solver.limit("x", **sides),
        "rate": lambda **sides: Trace.rate("1", **sides),
    }

    def test_a_side_that_is_none_of_the_forms(self):
        for name, make in self.TAKES.items():
            wrong = IllegalArgument if name == "rate" else (TypeError, ValueError)
            for side, value, says in (
                ("max", True, "True"),
                ("max", [1.0], "[1.0]"),
                ("min", float("nan"), "nan"),
                ("min", float("inf"), "inf"),
                ("max", "", "''"),
                ("max", "2 +", "2 +"),
                ("max", "a <= b", "compares"),
                ("max", "(a > 1) & (b < 2)", "compares"),
            ):
                with self.subTest(name, side=side, value=value):
                    self.refused(wrong, lambda: make(**{side: value}), f"{side}=", says)

    def test_sides_that_leave_nothing_between_them(self):
        for name, make in self.TAKES.items():
            wrong = IllegalArgument if name == "rate" else ValueError
            with self.subTest(name):
                self.refused(wrong, lambda: make(min=2.0, max=1.0), "min 2.0", "max 1.0")
                make(min=2.0, max=2.0)

    def test_a_function_that_does_not_take_the_system_and_the_problem(self):
        for name, make in self.TAKES.items():
            wrong = IllegalArgument if name == "rate" else TypeError
            for fn in (lambda: 1.0, lambda s: 1.0, lambda s, p, q: 1.0, lambda *, sys, prob: 1.0):
                with self.subTest(name):
                    self.refused(wrong, lambda: make(max=fn), "max=", "(system, problem)")
            for fn in (lambda s, p: 1.0, lambda *a: 1.0, lambda s, p=None: 1.0, lambda s, p, q=1: 1.0):
                make(max=fn)

    def test_a_property_is_given_by_its_name(self):
        self.refused(TypeError, lambda: Solver.limit("x", max=Rod.__dict__["stress"]), "max='stress'")
        self.refused(TypeError, lambda: Solver.limit(Rod.__dict__["stress"], max=1.0), "'stress'")

    def test_a_limit_without_a_side(self):
        self.refused(TypeError, lambda: Solver.limit("stress"), "Solver.limit('stress', max=", "min=")
        self.refused(TypeError, lambda: Solver.limit("stress", max=None), "max=", "min=")

    def test_a_side_given_by_position(self):
        self.refused(TypeError, lambda: Solver.limit("stress", 5.0), "5.0", "min=", "max=")
        self.refused(TypeError, lambda: Solver.declare_var("x", 0.0, 1.0), "0.0", "min=", "max=")
        self.refused(TypeError, lambda: Time.integrate("x", "v", 0.0), "0.0", "min=", "max=")

    def test_another_keyword(self):
        self.refused(TypeError, lambda: Solver.limit("stress", maximum=5.0), "maximum=", "max=")
        self.refused(TypeError, lambda: Solver.declare_var("x", bounds=(0, 1)), "bounds=", "max=")

    def test_what_is_limited(self):
        self.refused(TypeError, lambda: Solver.limit(5.0, max="x"), "5.0", "Solver.limit('x', min=5.0)")
        self.refused(TypeError, lambda: Solver.limit(5.0, min="x"), "Solver.limit('x', max=5.0)")
        self.refused(TypeError, lambda: Solver.limit(None, min=1.0), "None")

    def test_an_inequality_written_as_one(self):
        for text, says in (
            ("stress <= allow", "Solver.limit('stress', max='allow')"),
            ("stress < 25.0", "Solver.limit('stress', max=25.0)"),
            ("allow >= stress", "Solver.limit('allow', min='stress')"),
            ("0 <= x", "Solver.limit('x', min=0)"),
            ("0.5 <= a / b <= 2", "Solver.limit('a / b', min=0.5, max=2)"),
            ("a == b", "Solver.con_eq('a', 'b')"),
        ):
            for make in (
                lambda: Solver.limit(text, max=1.0),
                lambda: Solver.limit(text),
                lambda: Solver.con_eq(text),
                lambda: Solver.con_eq("x", text),
                lambda: Solver.objective(text),
            ):
                with self.subTest(text):
                    self.refused(ValueError, make, text, says)
        for options in ({"obj": "stress <= allow"}, {"zeros": "stress <= allow"}):
            with self.subTest(options):
                self.refused(
                    IllegalArgument, lambda: Rod().solve(vars="d", **options)(), "stress <= allow", "Solver.limit('stress'"
                )

    def test_a_comparison_inside_an_expression_is_read(self):
        @forge
        class Mask(System):
            x: float = field(default=1.0)
            a: float = field(default=2.0)
            v = Solver.declare_var("x", max="SUM(a * (a > 1), 3 * (a <= 1))")

        self.assertEqual(constraints(Mask()), ["x.max"])
        graph.forget(Mask)

    def test_a_path_that_names_nothing(self):
        for make, says in (
            (lambda: Solver.limit("stres", max="allow"), ("wrong: limited 'stres'",)),
            (lambda: Solver.limit("stress", max="alow"), ("wrong: max 'alow'",)),
            (lambda: Solver.limit("stress", min="2*alow", max=5.0), ("wrong: min 'alow'",)),
            (lambda: Solver.declare_var("d", max="alow"), ("wrong: max 'alow'",)),
            (lambda: Time.integrate("d", "stress", min="alow"), ("wrong: min 'alow'",)),
        ):
            with self.subTest(says):
                Bad = forge(type("Bad", (Rod,), {"wrong": make(), "__annotations__": {}}))
                try:
                    self.refused(SchemaError, Bad, "Bad.", *says)
                finally:
                    graph.forget(Bad)

    def test_two_units(self):
        @forge
        class Units(System):
            p: float = field(default=1.0, metadata={"units": "Pa"})
            top: float = field(default=1.0, metadata={"units": "K"})
            low: float = field(default=1.0, metadata={"units": "Pa"})
            kept = Solver.limit("p", min="low", max="top")

        try:
            self.refused(SchemaError, Units, "Units.kept", "'p' [Pa]", "'top' [K]")
        finally:
            graph.forget(Units)

    def test_the_sides_of_a_built_declaration_are_not_written(self):
        with self.assertRaises(TypeError):
            Rod.size.limits["max"] = 3.0
        self.refused(SchemaError, lambda: setattr(Rod.size, "limits", {}), "Rod.size")


@forge
class Two(System):
    """an equation, an objective and a rate given as functions"""

    x: float = field(default=1.0)
    goal: float = field(default=3.0)
    find = Solver.declare_var("x", tag="eq,obj")
    even = Solver.con_eq(lambda who, where: who.x, lambda who, where: who.goal, tag="eq")
    near = Solver.objective(lambda who, where: (who.x - who.goal) ** 2, tag="obj")
    grow = Time.integrate("x", lambda who, where: who.goal)


class TestAFunctionIsGivenTheSystemAndTheProblem(unittest.TestCase):
    """by position, whatever it calls them, wherever a declaration takes a function"""

    def test_the_sides_of_an_equation_an_objective_and_a_rate(self):
        for tags in ("eq", "obj"):
            with self.subTest(tags):
                two = Two()
                self.assertTrue(two.solve(tags=tags)()["output"][0]["success"])
                self.assertAlmostEqual(two.x, 3.0, places=6)
        two = Two()
        two.simulate(dt=0.5, duration=1.0, revert=False)()
        self.assertAlmostEqual(two.x, 4.0, places=9)

    def test_one_that_does_not_take_them_is_refused_where_it_is_written(self):
        one = lambda s: 1.0
        for make, says in (
            (lambda: Solver.con_eq(one), "con_eq"),
            (lambda: Solver.con_eq("x", one), "con_eq"),
            (lambda: Solver.objective(one), "objective"),
            (lambda: Solver.limit(one, max=1.0), "limit"),
            (lambda: Time.integrate("x", one), "integrate"),
        ):
            with self.subTest(says):
                with self.assertRaises(TypeError) as refusal:
                    make()
                self.assertIn(says, str(refusal.exception))
                self.assertIn("(system, problem)", str(refusal.exception))

    def test_a_signal_copies_a_path(self):
        with self.assertRaises(TypeError) as refusal:
            Signal.define("x", lambda s, p: 1.0)
        self.assertIn("system_property", str(refusal.exception))


@forge
class Beam(System):
    """a part whose limit reads what a study inside its problem is given"""

    d: float = field(default=3.0)
    load: float = field(default=4.0)
    allow: float = field(default=1.0)
    size = Solver.declare_var("d", min=0.1, max="allow", tag="own")
    also = Solver.declare_var("d", min=0.1, max=10.0, tag="apart")
    strong = Solver.limit("stress", max="allow", tag="apart")
    light = Solver.objective("mass", tag="own,apart")

    @system_property
    def stress(self) -> float:
        return self.load / self.d**2

    @system_property
    def mass(self) -> float:
        return self.d**2


class TestWhereElseALimitIsRead(unittest.TestCase):
    def test_its_row(self):
        self.assertEqual(row_of(Rod, "strong").reads, {"stress", "allow"})
        self.assertEqual(row_of(Rod, "size").reads, frozenset())
        self.assertEqual(row_of(Level, "fill").reads, {"dh", "height"})
        self.assertEqual(row_of(Level, "fill").writes, {"h"})

    def test_a_study_that_puts_back_what_a_limit_reads_stops_the_run(self):
        for tags in ("own", "apart"):
            with self.subTest(tags):
                with self.assertRaises(IllegalArgument) as refusal:
                    with Beam().solve(tags=tags) as pb:
                        pb.eval(allow=9.0, name="study")
                for text in ("'study'", "allow", "limit"):
                    self.assertIn(text, str(refusal.exception))
                self.assertFalse(graph.active)

    def test_a_drawing(self):
        doc = Rod().xdsm()
        self.assertIn("over 0.1 <= d <= 10", doc["optpb"])
        self.assertIn("strong: stress <= allow", doc["optpb"])
        doc = Named().xdsm(tags="both,ratio,read")
        self.assertIn("both: -2 <= x + y <= 2", doc["optpb"])
        self.assertIn("read: x <= room", doc["optpb"])
        self.assertIn("ratio: f(x) <= 10", doc["optpb"])
        self.assertIn("over x <= top", Push().xdsm(tags="path")["optpb"])
        self.assertIn("over x <= f(x)", Push().xdsm(tags="lambda")["optpb"])

    def test_a_jacobian_names_its_sides(self):
        jac = Named().solve(tags="both").jacobian()
        self.assertAlmostEqual(jac.loc["both.min", "x"], 1.0, places=6)
        self.assertAlmostEqual(jac.loc["both.max", "x"], -1.0, places=6)

    def test_an_unknown_lifted_into_the_solve_around_has_them(self):
        from engforge.problem.compiled import _declared_bounds
        from engforge.selection import Selection

        n = Named()
        self.assertEqual(_declared_bounds(n, "x", Selection(None)), (-50.0, 50.0))
        self.assertEqual(_declared_bounds(n, "x", Selection("tight")), (-50.0, 5.0))
        with self.assertRaises(IllegalArgument) as refusal:
            _declared_bounds(n, "x", Selection("read"))
        self.assertIn("!read.max", str(refusal.exception))

    def test_a_side_of_an_unknown_goes_with_it_and_is_asked_for_by_none(self):
        with self.assertRaises(IllegalArgument) as refusal:
            Rod().solve(tags="d.max")()
        self.assertIn("'d.max'", str(refusal.exception))
        self.assertIn("!d.max", str(refusal.exception))
        self.assertEqual(bounds(Rod(), tags="!d.max"), {"d": [0.1, None]})


if __name__ == "__main__":
    unittest.main()
