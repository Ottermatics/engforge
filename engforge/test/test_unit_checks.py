"""Unit checks on declared couplings (B3): a signal, a single-path equation, or an integrator whose
two ends declare incompatible units fails when the model is built; an un-annotated model is never
touched (inert). Units compare after the SI derived units are expanded, and nothing converts."""

import unittest

from engforge import System, forge, field, Solver, Signal, Time, Dim
from engforge.problem_graph import SchemaError

YR = Dim.define_axis("years_unitcheck", units="yr")


class TestIntegratorUnits(unittest.TestCase):
    def test_integrator_rule_holds(self):
        @forge
        class Good(System):
            x: float = field(default=0.0, units="m")
            v: float = field(default=1.0, units="m/s")
            move = Time.integrate("x", "v")  # [m] == [m/s]*[s]

        Good()  # builds

    def test_integrator_rule_violated_refused(self):
        with self.assertRaises(SchemaError) as cm:

            @forge
            class Bad(System):
                x: float = field(default=0.0, units="m/s")  # should be [m]
                v: float = field(default=1.0, units="m/s")
                move = Time.integrate("x", "v")

            Bad()
        msg = str(cm.exception)
        self.assertIn("'x'", msg)
        self.assertIn("'v'", msg)

    def test_years_axis_rule_holds(self):
        @forge
        class Fund(System):
            balance: float = field(default=100.0, units="USD")
            growth: float = field(default=5.0, units="USD/yr")
            grow = YR.integrate("balance", "growth")  # [USD] == [USD/yr]*[yr]

        Fund()  # builds


class TestSignalUnits(unittest.TestCase):
    def test_signal_mismatch_refused(self):
        with self.assertRaises(SchemaError) as cm:

            @forge
            class Bad(System):
                a: float = field(default=0.0, units="m/s")
                b: float = field(default=0.0, units="kg")
                sig = Signal.define("b", "a")  # target b [kg] <- source a [m/s]

            Bad()
        msg = str(cm.exception)
        self.assertIn("'a'", msg)
        self.assertIn("'b'", msg)

    def test_signal_match_builds(self):
        @forge
        class Ok(System):
            a: float = field(default=0.0, units="m/s")
            b: float = field(default=0.0, units="m/s")
            sig = Signal.define("b", "a")

        Ok()

    def test_half_annotated_builds(self):
        @forge
        class Half(System):
            a: float = field(default=0.0, units="m/s")
            b: float = field(default=0.0)  # no unit: not checked
            sig = Signal.define("b", "a")

        Half()

    def test_derived_units_match_builds(self):
        @forge
        class Force(System):
            F: float = field(default=0.0, units="N")
            p: float = field(default=0.0, units="kg*m/s^2")
            sig = Signal.define("p", "F")  # N == kg*m/s^2 once expanded

        Force()

    def test_scale_difference_is_an_error(self):
        with self.assertRaises(SchemaError):

            @forge
            class Bad(System):
                a: float = field(default=0.0, units="m")
                b: float = field(default=0.0, units="mm")  # nothing converts: mm != m
                sig = Signal.define("b", "a")

            Bad()


class TestEquationUnits(unittest.TestCase):
    def test_single_path_equation_mismatch_refused(self):
        with self.assertRaises(SchemaError) as cm:

            @forge
            class Bad(System):
                a: float = field(default=1.0, units="m")
                b: float = field(default=1.0, units="s")
                eq = Solver.con_eq("a", "b")

            Bad()
        msg = str(cm.exception)
        self.assertIn("'a'", msg)
        self.assertIn("'b'", msg)


class TestResultUnits(unittest.TestCase):
    def test_result_units_and_df_attrs(self):
        @forge
        class M(System):
            x: float = field(default=0.0, units="m")
            v: float = field(default=1.0, units="m/s")
            move = Time.integrate("x", "v")

        r = M().simulate(0.5, 1.0)()
        self.assertEqual(r.units.get("x"), "m")
        self.assertEqual(r.units.get("v"), "m/s")
        df = r.dataframe
        self.assertEqual(df.attrs.get("units", {}).get("x"), "m")
        self.assertEqual(df.attrs.get("units", {}).get("v"), "m/s")

    def test_no_units_no_attrs(self):
        @forge
        class Plain(System):
            x: float = field(default=0.0)
            v: float = field(default=1.0)
            move = Time.integrate("x", "v")

        df = Plain().simulate(0.5, 1.0)().dataframe
        self.assertEqual(df.attrs.get("units", {}), {})


class TestInertness(unittest.TestCase):
    def test_no_units_no_check(self):
        @forge
        class Plain(System):
            x: float = field(default=0.0)
            v: float = field(default=2.0)
            move = Time.integrate("x", "v")

        df = Plain().simulate(0.5, 1.0)().dataframe
        self.assertAlmostEqual(df["x"].iloc[-1], 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
