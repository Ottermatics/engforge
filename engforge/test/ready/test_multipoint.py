"""1.0 Ready: one rotor for several sites (examples/ready/multipoint.py). The answer key is computed
here, independently, in closed form."""

import unittest

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "multipoint"
PROBLEM = "class 5: one shared design evaluated at several sites, the objective summed"
NEEDS = (
    "XI.9 (nested problems: a verb opened as a block, vars=/obj= at the call); an optimizer that "
    "holds the design to 1e-8 (today's SLSQP stops 1.2e-6 relative on this objective)"
)

PRICE, C_POWER, K_COST = 0.05, 0.4, 0.0615  # the example's rotor
SITES = [(6.0, 0.5), (8.0, 0.3), (10.0, 0.2)]  # the example's sites: (v, weight)


def best_d(sites):
    """sum_i w_i (P cp d^2 v_i^3 - k d^3) is maximal where its derivative 2 P cp d S3 - 3 k d^2 W
    vanishes (d > 0): d* = 2 P cp S3 / (3 k W), with S3 = sum w v^3 and W = sum w"""
    S3 = sum(w * v**3 for v, w in sites)
    W = sum(w for v, w in sites)
    return 2.0 * PRICE * C_POWER * S3 / (3.0 * K_COST * W)


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestMultipoint(unittest.TestCase):
    @unittest.expectedFailure  # needs XI.9, and an optimizer that holds d to 1e-8 (today 1.2e-6)
    def test_one_rotor_for_three_sites(self):
        ex = load(EXAMPLE)
        rot = ex.rotor()
        d = ex.best_diameter(rot, ex.sites())
        want = best_d(SITES)  # 100.07588...
        self.assertLess(abs(d - want) / want, 1e-8)

    @unittest.expectedFailure  # needs XI.9, and an optimizer that holds d to 1e-8 (today 1.6e-6)
    def test_one_site_is_the_same_program(self):
        ex = load(EXAMPLE)
        for v, w in SITES:
            d = ex.best_diameter(ex.rotor(), [ex.Site(v=v, weight=w)])
            want = best_d([(v, w)])  # the weight cancels: 2 P cp v^3 / (3 k)
            self.assertLess(abs(d - want) / want, 1e-8, f"v = {v}")
