"""Marching: the integrator a transient uses, a cached value that reads the clock, and the axis a
transient marches along."""

import math
import unittest

import numpy as np

from engforge import System, Component, forge, field, Signal, Slot, Solver, Time, Dim
from scipy.integrate import RK45, Radau

from engforge.problem import IllegalArgument
from engforge.problem.drivers import march_stepper, resolve_integrator
from engforge.properties import system_property

YEARS = Dim.define_axis("years_integrator_test", units="yr")


@forge
class StiffPair(System):
    """x follows y a hundred thousand times faster than y decays"""

    x: float = field(default=0.0)
    y: float = field(default=1.0)
    k: float = field(default=1.0e5)
    calls: int = 0

    fast = Time.integrate("x", "dx")
    slow = Time.integrate("y", "dy")

    @system_property
    def dx(self) -> float:
        StiffPair.calls += 1
        return -self.k * (self.x - self.y)

    @system_property
    def dy(self) -> float:
        return -self.y


@forge
class Clocked(Component):
    """reads the clock through a cached value; nothing in the march writes it"""

    gain: float = field(default=2.0)

    @system_property(cache=True)
    def scaled_time(self) -> float:
        return self.gain * self.time


@forge
class ClockRig(System):
    x: float = field(default=0.0)
    clk = Slot.define(Clocked)

    move = Time.integrate("x", "one")

    @system_property
    def one(self) -> float:
        return 1.0


@forge
class TwoAxes(System):
    a: float = field(default=0.0)
    b: float = field(default=0.0)

    in_time = Time.integrate("a", "one")
    in_years = YEARS.integrate("b", "one")

    @system_property
    def one(self) -> float:
        return 1.0


@forge
class Fund(System):
    balance: float = field(default=100.0)
    rate: float = field(default=0.05)

    grow = YEARS.integrate("balance", "growth")
    calls = 0

    @system_property
    def growth(self) -> float:
        Fund.calls += 1
        return self.rate * self.balance


class TestIntegratorChoice(unittest.TestCase):

    def test_unknown_integrator_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            StiffPair().simulate(0.1, 1.0, integrator="Euler99")
        self.assertIn("Radau", str(cm.exception))

    def test_unknown_dict_option_refused(self):
        # a typo'd stepper option is rejected at build, not silently dropped (scipy only warns)
        with self.assertRaises(IllegalArgument) as cm:
            StiffPair().simulate(0.1, 1.0, integrator={"method": "RK45", "rtl": 1e-9})
        self.assertIn("rtl", str(cm.exception))

    def test_stiff_model_needs_fewer_rate_evaluations_with_radau(self):
        StiffPair.calls = 0
        a = StiffPair().simulate(0.01, 0.1)().dataframe
        explicit = StiffPair.calls
        StiffPair.calls = 0
        b = StiffPair().simulate(0.01, 0.1, integrator="Radau")().dataframe
        implicit = StiffPair.calls
        # both methods agree on the trajectory (at their default rtol 1e-3 the stiff fast mode
        # resolves a touch differently between an explicit and an implicit stepper)
        np.testing.assert_allclose(b["x"], a["x"], atol=5e-3)
        self.assertLess(implicit * 5, explicit, f"Radau {implicit} vs RK45 {explicit}")

    def test_adaptive_steps_by_its_tolerances_with_no_limit_unless_max_dt_gives_one(self):
        self.assertEqual(march_stepper("adaptive"), (RK45, {"rtol": 1e-6, "atol": 1e-9}))
        self.assertEqual(march_stepper("adaptive", max_dt=0.1), (RK45, {"rtol": 1e-6, "atol": 1e-9, "max_step": 0.1}))
        self.assertEqual(march_stepper("adaptive", {"method": "Radau", "rtol": 1e-8}), (Radau, {"rtol": 1e-8, "atol": 1e-9}))
        # a float dt, or none: each step at most 0.01, whatever the method
        self.assertEqual(march_stepper(0.5), (RK45, {"max_step": 0.01}))
        self.assertEqual(march_stepper(None, "Radau"), (Radau, {"max_step": 0.01}))
        for given in ("adaptive", {"max_step": 0.1}):  # (the integrator is the method and its tolerances)
            with self.assertRaises(IllegalArgument):
                resolve_integrator(given)

    def test_an_adaptive_march_takes_fewer_rate_evaluations_to_the_same_answer(self):
        Fund.calls = 0
        capped = Fund().simulate(1.0, 10.0)().dataframe
        fixed = Fund.calls
        Fund.calls = 0
        adaptive = Fund().simulate("adaptive", 10.0)().dataframe
        self.assertLess(Fund.calls, fixed / 5)
        np.testing.assert_allclose(adaptive["balance"], 100.0 * np.exp(0.05 * adaptive["time"]), rtol=1e-6)
        self.assertEqual(adaptive["time"].iloc[-1], 10.0)
        np.testing.assert_allclose(adaptive["balance"].iloc[-1], capped["balance"].iloc[-1], rtol=1e-6)


class TestClockCache(unittest.TestCase):
    def test_cached_clock_reader_follows_the_march(self):
        df = ClockRig(clk=Clocked()).simulate(0.1, 0.5)().dataframe
        np.testing.assert_allclose(df["clk.scaled_time"], 2.0 * df["time"], atol=1e-12)


class TestAxisOfAMarch(unittest.TestCase):
    def test_two_axes_in_one_march_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            TwoAxes().simulate(0.1, 1.0)()
        self.assertIn("'time'", str(cm.exception))
        self.assertIn("'years_integrator_test'", str(cm.exception))

    def test_march_along_years(self):
        df = Fund().simulate(1.0, 10.0)().dataframe
        self.assertAlmostEqual(df["time"].iloc[-1], 10.0)
        self.assertAlmostEqual(df["balance"].iloc[-1], 100.0 * np.exp(0.5), delta=1e-3)


@forge
class Drain(System):
    """a tank drained at a fixed flow: dh = -q, the level held at or above 0"""

    h: float = field(default=1.0)
    q: float = field(default=0.3)
    drain = Time.integrate("h", "dh")
    drain.add_var_constraint(0, kind="min")

    @system_property
    def dh(self) -> float:
        return -self.q


@forge
class Fill(System):
    """a tank filled at a fixed flow: dh = q, the level held at or below 1"""

    h: float = field(default=0.0)
    q: float = field(default=0.3)
    fill = Time.integrate("h", "dh")
    fill.add_var_constraint(1.0, kind="max")

    @system_property
    def dh(self) -> float:
        return self.q


@forge
class Floored(System):
    """a tank drained at a fixed flow down to a floor the system gives"""

    h: float = field(default=1.0)
    q: float = field(default=0.3)
    floor: float = field(default=0.45)
    drain = Time.integrate("h", "dh")
    drain.add_var_constraint(lambda s: s.floor, kind="min")

    @system_property
    def dh(self) -> float:
        return -self.q


@forge
class Tagged(System):
    """a tank drained at a fixed flow, its floor tagged ``floor``"""

    h: float = field(default=1.0)
    q: float = field(default=0.3)
    drain = Time.integrate("h", "dh")
    drain.add_var_constraint(0, kind="min", tag="floor")

    @system_property
    def dh(self) -> float:
        return -self.q


def level(df) -> tuple:
    return df["time"].to_numpy(dtype=float), df["h"].to_numpy(dtype=float)


@forge
class Warm(System):
    """a room: T is the unknown of its steady balance and the state its rate marches"""

    T: float = field(default=15.0)
    heat: float = field(default=0.64)
    ua: float = field(default=0.032)
    mass: float = field(default=0.1)

    settle = Solver.declare_var("T")
    balance = Solver.con_eq("heat", "loss")
    warming = Time.integrate("T", "dT")

    @system_property
    def loss(self) -> float:
        return self.ua * self.T

    @system_property
    def dT(self) -> float:
        return (self.heat - self.loss) / self.mass

    def at(self, t, start=15.0):
        """T, `t` after it was `start` (its rate is linear in T)"""
        end = self.heat / self.ua
        return end + (start - end) * math.exp(-self.ua / self.mass * t)


@forge
class Wall(Component):
    T: float = field(default=1.0)
    cooling = Time.integrate("T", "dT")

    @system_property
    def dT(self) -> float:
        return -self.T


@forge
class Walled(System):
    """its unknown is a state of the part it holds, by a name of its own that a signal makes the same"""

    wall: Wall = Slot.define(Wall)
    seen: float = field(default=1.0)
    same = Signal.define("seen", "wall.T")
    find = Solver.declare_var("seen")
    three = Solver.con_eq("wall.T", 3.0)


class TestAnUnknownThatIsAState(unittest.TestCase):
    """one field declared an unknown and a state: a solve moves it, a march moves it, and a problem
    in which both would is refused"""

    def test_a_solve_solves_for_it(self):
        s = Warm()
        out = s.solve()()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.T, 20.0, places=9)

    def test_a_march_integrates_it(self):
        s = Warm()
        df = s.simulate(0.5, 2)().dataframe
        for t, T in zip(df["time"], df["T"]):
            self.assertAlmostEqual(T, s.at(t), places=7)
        self.assertEqual(len(df), 5)

    def test_a_solve_finds_the_value_a_march_starts_from(self):
        start = 20.0 + (18.0 - 20.0) * math.exp(0.32 * 2)  # (at 18 two hours later)
        laid, looped = Warm(), Warm()
        with laid.solve(vars="T", zeros="runs.T[-1] - 18") as pb:
            pb.simulate(0.5, 2, name="runs")
        with looped.solve(vars="T", zeros="runs.T[-1] - 18") as p:
            while p.next():
                looped.simulate(0.5, 2, name="runs")()
        self.assertAlmostEqual(laid.T, start, places=7)
        self.assertEqual(looped.T, laid.T)

    def test_the_balance_reads_the_candidate_while_a_child_marches_from_it(self):
        s = Warm()
        with s.solve() as pb:
            pb.simulate(0.5, 2, name="runs")
        self.assertAlmostEqual(s.T, 20.0, places=9)
        run = pb.result.cases[0].children[0].dataframe["T"]
        self.assertAlmostEqual(run.iloc[0], 20.0, places=9)
        self.assertAlmostEqual(run.iloc[-1], 20.0, places=7)

    def refused(self, build, *says):
        with self.assertRaises(IllegalArgument) as cm:
            build()()
        for text in says:
            self.assertIn(text, str(cm.exception))

    def test_a_steady_solve_that_has_it_twice_is_refused(self):
        s = Warm()
        self.refused(lambda: s.solve(steady=True), "T", "settle", "warming", "steady=", "tag=")
        self.refused(lambda: s.solve(steady={"T": 1.0}), "T", "settle", "warming", "steady=")
        self.assertEqual(s.T, 15.0)

    def test_a_steady_solve_that_names_a_state_is_refused(self):
        s = Warm()
        self.refused(
            lambda: s.solve(vars="T", zeros="T - 18", steady=True), "vars='T'", "warming", "steady="
        )

    def test_a_march_that_solves_for_it_is_refused(self):
        s = Warm()
        self.refused(lambda: s.simulate(0.5, 2, run_solver=True), "T", "settle", "warming", "run_solver", "tag=")
        self.assertEqual(s.T, 15.0)

    def test_by_another_name_of_the_same_quantity(self):
        s = Walled(wall=Wall())
        self.assertTrue(s.solve()()["output"][0]["success"])
        self.assertAlmostEqual(s.wall.T, 3.0, places=9)
        s = Walled(wall=Wall())
        self.refused(lambda: s.solve(steady=True), "seen", "wall.T", "find", "wall.cooling")
        self.refused(lambda: s.simulate(0.5, 2, run_solver=True), "seen", "wall.T", "find", "wall.cooling")


class TestLimits(unittest.TestCase):
    """an integrator's limits (`add_var_constraint`) saturate its state: past a limit the rate that
    pushes it further is 0, and the state is held within them"""

    def test_a_draining_tank_holds_at_its_min(self):
        t, h = level(Drain().simulate(0.25, 5.0)().dataframe)
        np.testing.assert_allclose(h, np.maximum(1.0 - 0.3 * t, 0.0), rtol=0, atol=1e-9)
        self.assertEqual(h[-1], 0.0)
        self.assertGreaterEqual(h.min(), 0.0)

    def test_a_filling_tank_holds_at_its_max(self):
        t, h = level(Fill().simulate(0.25, 5.0)().dataframe)
        np.testing.assert_allclose(h, np.minimum(0.3 * t, 1.0), rtol=0, atol=1e-9)
        self.assertEqual(h[-1], 1.0)

    def test_a_limit_given_as_a_function_of_the_system(self):
        t, h = level(Floored(floor=0.45).simulate(0.25, 5.0)().dataframe)
        np.testing.assert_allclose(h, np.maximum(1.0 - 0.3 * t, 0.45), rtol=0, atol=1e-9)

    def test_a_limit_with_a_tag_acts_where_it_is_asked_for(self):
        for tags in ("default", "*,!floor"):
            t, h = level(Tagged().simulate(0.25, 5.0, tags=tags)().dataframe)
            np.testing.assert_allclose(h, 1.0 - 0.3 * t, rtol=0, atol=1e-9)
        for tags in ("floor", "h.min", "limits"):
            t, h = level(Tagged().simulate(0.25, 5.0, tags=tags)().dataframe)
            np.testing.assert_allclose(h, np.maximum(1.0 - 0.3 * t, 0.0), rtol=0, atol=1e-9)

    def test_the_spring_mass_holds_its_position_at_its_min(self):
        from engforge.test.models import SpringMass

        # moving down from its min, it stays there until the spring turns it (v = -1 + 15.19 t)
        df = SpringMass(Fa=0, u=0, v=-1.0).simulate(0.01, 0.05)().dataframe
        np.testing.assert_array_equal(df["x"].to_numpy(dtype=float), 0.0)
        accel = 50 * 0.5 - 9.81
        np.testing.assert_allclose(df["v"], -1.0 + accel * df["time"], rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
