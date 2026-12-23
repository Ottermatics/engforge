"""Marching: the integrator a transient uses, a cached value that reads the clock, and the axis a
transient marches along."""

import unittest

import numpy as np

from engforge import System, Component, forge, field, Slot, Time, Dim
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
    drain.add_var_constraint(0, kind="min", combos="floor")

    @system_property
    def dh(self) -> float:
        return -self.q


def level(df) -> tuple:
    return df["time"].to_numpy(dtype=float), df["h"].to_numpy(dtype=float)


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

    def test_a_limit_the_selection_leaves_out_does_not_act(self):
        t, h = level(Tagged().simulate(0.25, 5.0, combos="default,!floor")().dataframe)
        np.testing.assert_allclose(h, 1.0 - 0.3 * t, rtol=0, atol=1e-9)
        t, h = level(Tagged().simulate(0.25, 5.0)().dataframe)  # (selected by default)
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
