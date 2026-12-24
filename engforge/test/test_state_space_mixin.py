"""`time` and `simulate` belong to every model. The state-space (A/B/C/D) mixin is the engforge-control
package's; the core marches and solves a state-space part through the attributes
`engforge.binding.STATE_SPACE` names, and refuses a class that declares states without being one."""

import math
import unittest

import numpy as np

from engforge import System, Component, forge, field, Slot, Time
from engforge.problem import IllegalArgument
from engforge.system_reference import Ref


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


@forge
class Decay(Component):
    """dx/dt = u - k x, with the output y = 2 x: a state-space part given to a problem by the attributes
    `engforge.binding.STATE_SPACE` names, and no mixin"""

    _state_space = True
    is_dynamic = True
    dynamic_state_vars = ["x"]
    dynamic_input_vars = ["u"]
    dynamic_output_vars = ["y"]

    x: float = field(default=1.0)
    u: float = field(default=3.0)
    k: float = field(default=2.0)
    y: float = field(default=0.0)

    @property
    def dynamic_state(self):
        return np.array([self.x])

    @property
    def dynamic_input(self):
        return np.array([self.u])

    def create_dynamic_matricies(self, **kw):
        self.built = getattr(self, "built", 0) + 1

    def step(self, t, dt, X, U=None, set_Y=False):
        if set_Y:
            self.Yt_ref["y"].set_value(2.0 * X[0])
        return np.array([U[0] - self.k * X[0]])

    @property
    def Xt_ref(self):
        return {"x": Ref(self, "x")}

    @property
    def Ut_ref(self):
        return {"u": Ref(self, "u")}

    @property
    def Yt_ref(self):
        return {"y": Ref(self, "y")}

    @property
    def dXtdt_ref(self):
        def ref_dXdt_x(system, problem):
            return problem.root._rates(self)[0]

        return {"x": Ref(self, ref_dXdt_x)}


@forge
class Holds(System):
    part = Slot.define(Decay)


class TestTheSeam(unittest.TestCase):
    """the contract the core keeps with a state-space part: it reads what `STATE_SPACE` names, nothing
    else; x(t) = u/k + (x0 - u/k) exp(-k t), steady at x = u/k"""

    def test_the_seam_is_named_once(self):
        from engforge.binding import STATE_SPACE

        for name in STATE_SPACE:
            self.assertIn(name, vars(Decay), name)

    def test_a_part_given_by_the_seam_is_marched(self):
        df = Holds(part=Decay()).simulate(dt=0.1, duration=1.0)().dataframe
        self.assertEqual(len(df), 11)
        for t, x in zip(df["time"], df["part.x"]):
            self.assertAlmostEqual(x, 1.5 - 0.5 * math.exp(-2.0 * t), places=4)
        np.testing.assert_allclose(df["part.y"], 2.0 * df["part.x"], atol=1e-12)

    def test_a_part_given_by_the_seam_is_solved_steady(self):
        h = Holds(part=Decay())
        out = h.solve(steady=True)()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(h.part.x, 1.5, places=6)
        self.assertGreater(getattr(h.part, "built", 0), 0)

    def test_its_state_is_asked_for_and_left_out_by_name(self):
        for tags in ("part.x", "part.*", "*.x", "states"):
            with self.subTest(tags):
                self.assertEqual(len(Holds(part=Decay()).simulate(dt=0.5, duration=1.0, tags=tags)().dataframe), 3)
        for tags in ("!part.x", "!part", "!states", "!*.x"):
            with self.subTest(tags), self.assertRaises(IllegalArgument) as refusal:
                Holds(part=Decay()).simulate(dt=0.5, duration=1.0, tags=tags)()
            self.assertIn("nothing to integrate", str(refusal.exception))
        with self.assertRaises(IllegalArgument) as refusal:
            Holds(part=Decay()).simulate(dt=0.5, duration=1.0, tags="!part.xx")()
        self.assertIn("did you mean 'part.x'", str(refusal.exception))


if __name__ == "__main__":
    unittest.main()
