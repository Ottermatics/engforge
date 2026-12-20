"""Marching: the integrator a transient uses, a cached value that reads the clock, and the axis a
transient marches along."""

import unittest

import numpy as np

from engforge import System, Component, forge, field, Slot, Time, Dim
from engforge.problem import IllegalArgument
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

    @system_property
    def growth(self) -> float:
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


if __name__ == "__main__":
    unittest.main()
