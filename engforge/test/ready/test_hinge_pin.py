"""1.0 Ready: sizing a hinge pin in double shear (examples/ready/hinge_pin.py). The answer key is
computed here, independently, in closed form."""

import math
import unittest

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "hinge_pin"
PROBLEM = "class 1: a feed-forward design study (eval over a matrix) and a driver (solve per load)"
NEEDS = ""

TAU, RHO, L = 120e6, 7850.0, 0.05  # the example's pin


def pin(F, d):
    """shear, margin and mass of a pin of diameter d at load F: two shear planes"""
    area = math.pi * d * d / 4.0
    shear = F / (2.0 * area)
    return shear, TAU - shear, RHO * area * L


def sized(F):
    """mass rises with d, the margin rises with d: the lightest pin sits on margin = 0,
    F / (2 pi d^2 / 4) = tau_allow"""
    return math.sqrt(2.0 * F / (math.pi * TAU))


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestHingePin(unittest.TestCase):
    def test_study_is_the_closed_form_over_the_matrix(self):
        ex = load(EXAMPLE)
        loads, diameters = [5e3, 20e3, 60e3], [0.008, 0.012, 0.02, 0.03]
        rows = ex.study(loads, diameters)
        self.assertEqual(len(rows), len(loads) * len(diameters))
        self.assertEqual({(F, d) for F, d, *_ in rows}, {(F, d) for F in loads for d in diameters})
        for F, d, shear, margin, mass in rows:
            want = pin(F, d)
            self.assertLess(abs(shear - want[0]), 1e-12 * TAU, f"F {F} d {d}")
            self.assertLess(abs(margin - want[1]), 1e-12 * TAU, f"F {F} d {d}")
            self.assertLess(abs(mass - want[2]), 1e-12 * want[2], f"F {F} d {d}")

    def test_driver_sizes_the_lightest_pin_that_holds(self):
        ex = load(EXAMPLE)
        loads = [5e3, 10e3, 20e3, 40e3, 80e3]
        ds = ex.size_for(loads)
        self.assertEqual(len(ds), len(loads))
        for F, d in zip(loads, ds):
            self.assertLess(abs(d - sized(F)), 1e-9 * sized(F), f"F {F}")
            self.assertGreaterEqual(pin(F, d)[1], -1e-9 * TAU, f"F {F}: the pin must hold")
