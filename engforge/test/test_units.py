"""Units: reading unit strings and comparing them (engforge.units)."""

import unittest

from engforge.units import Unit, parse, same, DIMENSIONLESS


class TestParse(unittest.TestCase):
    def test_spellings(self):
        self.assertTrue(same("W/(m*K)", "W/m/K"))
        self.assertTrue(same("m^2", "m**2"))
        self.assertTrue(same("m*m", "m^2"))
        self.assertTrue(same("s^-2", "1/s^2"))
        self.assertTrue(same(" kg * m / s ^ 2 ", "kg*m/s^2"))

    def test_derived_si_units(self):
        self.assertTrue(same("N", "kg*m/s^2"))
        self.assertTrue(same("Pa", "N/m^2"))
        self.assertTrue(same("J", "N*m"))
        self.assertTrue(same("W", "J/s"))
        self.assertTrue(same("Hz", "1/s"))

    def test_different(self):
        self.assertFalse(same("mm", "m"))
        self.assertFalse(same("degC", "K"))
        self.assertFalse(same("kN", "N"))
        self.assertFalse(same("m/s", "m"))

    def test_opaque_symbols(self):
        self.assertTrue(same("USD/yr*yr", "USD"))
        self.assertTrue(same("1", "m/m"))
        self.assertEqual(parse("m/m"), DIMENSIONLESS)

    def test_arithmetic(self):
        self.assertEqual(parse("m") / parse("s"), parse("m/s"))
        self.assertEqual(parse("m/s") * "s", parse("m"))
        self.assertEqual(parse("m") ** 3, parse("m^3"))
        with self.assertRaises(TypeError):
            parse("m") ** 0.5

    def test_round_trip(self):
        for text in ("kg*m/s^2", "W/(m*K)", "USD/yr", "1", "m^-1"):
            u = parse(text)
            self.assertEqual(parse(str(u)), u)
        self.assertEqual(str(parse("kg*m/s^2")), "kg*m/s^2")

    def test_hashable_and_immutable_value(self):
        self.assertEqual(len({parse("m/s"), parse("m*s^-1")}), 1)
        self.assertIs(parse(parse("m")).__class__, Unit)

    def test_errors(self):
        for bad in ("", "  ", "m/", "(m", "m^x", "2m", "m^", "*m", "m)", "+", "-", "m+s", "a-b"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse(bad)

    def test_negative_power_still_reads(self):  # '-' only legitimate as a number sign
        self.assertEqual(parse("m^-2").powers, (("m", -2),))
        with self.assertRaises(TypeError):
            parse(3)


if __name__ == "__main__":
    unittest.main()
