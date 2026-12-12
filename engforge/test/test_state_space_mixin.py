"""State-space (A/B/C/D) is an opt-in mixin; `time` and `simulate` belong to every model."""

import importlib.util
import math
import os
import sys
import unittest

import numpy as np

import engforge
from engforge import System, Component, forge, field, Slot, Time
from engforge.dynamics import DynamicsMixin
from engforge._testing_components import DynamicComponent, DynamicSystem, SliderCrank

#: final states measured on 5afb015, before the split (repr of each float)
REFERENCE = {
    "DynamicSystem": {
        "time": 1.0,
        "x": 0.9286319994705707,
        "v": -0.1380338807589372,
        "comp.x": 0.9752158883624981,
        "comp.v": -0.04914624622162324,
    },
    "SliderCrank": {"time": 0.2, "theta": 0.10051196373959659, "omega": 1.0051196373959654},
    "ControlLoop": {"time": 1.0, "x": 0.7577483365723188, "I": 0.30530843053815115},
}


def _example(name):
    path = os.path.join(os.path.dirname(engforge.__file__), "..", "examples", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_example_{name}", os.path.normpath(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestCoreTimeAndSimulate(unittest.TestCase):
    def test_component_without_mixin_reads_time(self):
        @forge
        class PlainTime(Component):
            k: float = field(default=1.0)

        self.assertEqual(PlainTime().time, 0.0)

    def test_system_without_mixin_has_simulate(self):
        @forge
        class PlainMarch(System):
            x: float = field(default=0.0)
            v: float = field(default=2.0)

            move = Time.integrate("x", "v")

        df = PlainMarch().simulate(0.5, 1.0)().dataframe
        self.assertAlmostEqual(df["x"].iloc[-1], 2.0, places=6)

    def test_mixin_not_in_plain_bases(self):
        self.assertNotIn(DynamicsMixin, Component.__mro__)
        self.assertNotIn(DynamicsMixin, System.__mro__)

    def test_global_dynamics_gone(self):
        import engforge.dynamics as dynamics

        self.assertFalse(hasattr(dynamics, "GlobalDynamics"))


class TestOptIn(unittest.TestCase):
    def test_state_vars_without_mixin_refused(self):
        with self.assertRaises(TypeError) as cm:

            @forge
            class Forgot(Component):
                dynamic_state_vars: list = ["x"]
                x: float = field(default=0.0)

        self.assertIn("DynamicsMixin", str(cm.exception))

    def test_state_vars_without_mixin_refused_as_field(self):
        with self.assertRaises(TypeError):

            @forge(auto_attribs=True)
            class ForgotField(System):
                dynamic_state_vars: list = ["x"]
                x: float = 0.0

    def test_no_state_vars_without_mixin_fine(self):
        @forge
        class NoStates(Component):
            dynamic_state_vars: list = []

        NoStates()

    def test_mixin_models_give_the_same_states(self):
        def close(name, row):
            for key, want in REFERENCE[name].items():
                self.assertTrue(
                    math.isclose(float(row[key]), want, rel_tol=1e-12, abs_tol=1e-15),
                    f"{name}.{key}: {float(row[key])!r} != {want!r}",
                )

        df = DynamicSystem(comp=DynamicComponent(), x=1.0, Force=5.0).simulate(
            0.01, 1.0, run_solver=False
        )().dataframe
        self.assertEqual(len(df), 101)
        close("DynamicSystem", df.iloc[-1])

        close("SliderCrank", SliderCrank(Tg=2.0).simulate(0.01, 0.2)().dataframe.iloc[-1])

        tc = _example("transient_control")
        loop = tc.ControlLoop(pid=tc.PID(kp=2.0, ki=1.0), profile=tc.StepProfile(t_on=0.2))
        close("ControlLoop", loop.simulate(0.05, 1.0)().dataframe.iloc[-1])


class TestOutputs(unittest.TestCase):
    def test_declared_output_is_written(self):
        @forge
        class Osc(Component, DynamicsMixin):
            dynamic_state_vars: list = ["x", "v"]
            dynamic_output_vars: list = ["y"]
            x: float = field(default=1.0)
            v: float = field(default=0.0)
            y: float = field(default=0.0)

            def create_state_matrix(self, **kw):
                return np.array([[0.0, 1.0], [-1.0, 0.0]])

            def create_output_matrix(self, **kw):
                return np.array([[1.0, 0.0]])

        @forge
        class OscRig(System):
            osc = Slot.define(Osc)

        df = OscRig(osc=Osc()).simulate(0.1, 1.0)().dataframe
        # the output is recomputed at the output-time state, so y = C@x = x exactly in every row
        np.testing.assert_allclose(df["osc.y"], df["osc.x"], atol=1e-9)
        self.assertNotEqual(float(df["osc.y"].iloc[-1]), 0.0)


if __name__ == "__main__":
    unittest.main()
