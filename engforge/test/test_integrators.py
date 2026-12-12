"""Marching: the integrator a transient uses, a cached value that reads the clock, and the axis a
transient marches along."""

import unittest

import numpy as np
import pandas as pd

from engforge import System, Component, forge, field, Slot, Time, Dim
from engforge.problem_context import IllegalArgument
from engforge.properties import system_property, cached_system_property
from engforge._testing_components import DynamicComponent, DynamicSystem

YEARS = Dim.define_axis("years_integrator_test", units="yr")


def _spring(**kw):
    return DynamicSystem(comp=DynamicComponent(), x=1.0, Force=5.0).simulate(
        0.01, 1.0, run_solver=False, **kw
    )().dataframe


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

    @cached_system_property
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
    def test_default_is_unchanged(self):
        # default is RK45: the two in-tree paths are identical (the auto-generated instance name
        # differs between builds, so compare numeric columns), AND the default march's end state
        # matches the trajectory measured on 5afb015 before the split (a real baseline pin)
        a, b = _spring(), _spring(integrator="RK45")
        num = [c for c in a.columns if a[c].dtype.kind in "fiu"]
        pd.testing.assert_frame_equal(
            a[num].reset_index(drop=True), b[num].reset_index(drop=True)
        )
        final = a.iloc[-1]
        reference_5afb015 = {
            "time": 1.0,
            "x": 0.9286319994705707,
            "v": -0.1380338807589372,
            "comp.x": 0.9752158883624981,
            "comp.v": -0.04914624622162324,
        }
        for key, want in reference_5afb015.items():
            self.assertAlmostEqual(float(final[key]), want, places=9, msg=key)

    def test_radau_matches_rk45(self):
        a, b = _spring(integrator="RK45"), _spring(integrator="Radau")
        for col in ("x", "v", "comp.x", "comp.v"):
            np.testing.assert_allclose(b[col], a[col], atol=1e-4, err_msg=col)

    def test_dict_form(self):
        a = _spring()
        b = _spring(integrator={"method": "DOP853", "rtol": 1e-9, "atol": 1e-12})
        np.testing.assert_allclose(b["comp.x"], a["comp.x"], atol=1e-4)

    def test_unknown_integrator_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            DynamicSystem(comp=DynamicComponent()).simulate(0.1, 1.0, integrator="Euler99")
        self.assertIn("Radau", str(cm.exception))

    def test_unknown_dict_option_refused(self):
        # a typo'd stepper option is rejected at build, not silently dropped (scipy only warns)
        with self.assertRaises(IllegalArgument) as cm:
            DynamicSystem(comp=DynamicComponent()).simulate(
                0.1, 1.0, integrator={"method": "RK45", "rtl": 1e-9}
            )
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
