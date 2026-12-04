"""1.0 Ready: a wind turbine's operating point and its cost of energy (examples/ready/lcoe.py). The
answer key is computed here, independently: the balance divided by omega is a quadratic."""

import math
import unittest

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "lcoe"
PROBLEM = "an after-solve calculation: a post procedure at the answer of a one-unknown balance"
NEEDS = ""

RHO, R, K_GEN = 1.225, 40.0, 2.6e5  # the example's turbine
CP_A, CP_B = 0.9 / 7.0, 0.45 / 49.0
CAPEX, OPEX, CRF, CF = 3.0e6, 9.0e4, 0.08, 0.35


def operating_point(v):
    """0.5 rho pi R^2 v^3 (a lam - b lam^2) = k w^3 with lam = w R / v; divided by w (w > 0):
    k w^2 + B w - C = 0, B = 0.5 rho pi R^4 b v, C = 0.5 rho pi R^3 a v^2; the positive root.
    Returns (omega, p_gen, lcoe)."""
    B = 0.5 * RHO * math.pi * R**4 * CP_B * v
    C = 0.5 * RHO * math.pi * R**3 * CP_A * v**2
    w = 2.0 * C / (B + math.sqrt(B * B + 4.0 * K_GEN * C))  # the positive root, without cancellation
    p = K_GEN * w**3
    return w, p, (CAPEX * CRF + OPEX) / (8760.0 * CF * p / 1000.0)


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestLcoe(unittest.TestCase):
    def test_operating_point_and_cost_at_each_wind(self):
        ex = load(EXAMPLE)
        winds = [4.0, 5.0, 8.0, 11.0, 13.0]
        rows = ex.operate(winds)
        self.assertEqual([v for v, *_ in rows], winds)
        for v, omega, p_gen, lcoe in rows:
            want_w, want_p, want_lcoe = operating_point(v)
            self.assertLess(abs(omega - want_w), 1e-8 * want_w, f"v {v}")
            self.assertLess(abs(p_gen - want_p), 1e-8 * want_p, f"v {v}")
            self.assertLess(abs(lcoe - want_lcoe), 1e-8 * want_lcoe, f"v {v}")
