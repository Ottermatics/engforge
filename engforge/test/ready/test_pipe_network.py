"""1.0 Ready: a pump, a header and filter legs (examples/ready/pipe_network.py). The answer key reduces
the network to one equation in the header pressure: each leg's flow from its loss (brentq), the
pump's flow from its head, and the junction balance between them (brentq)."""

import math
import unittest

from scipy.optimize import brentq

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "pipe_network"
PROBLEM = "class 2: a network whose legs declare their own unknowns and equations"
NEEDS = "S3/C4 (a collection's members' declarations join the problem)"

LEGS = {"coarse": (1.0, 0.5), "medium": (4.0, 1.0), "fine": (9.0, 2.0)}
DP0, KF = 84.4, 0.4


def leg_flow(K1, K2, dP):
    return brentq(lambda w: K1 * w * w + K2 * w**1.5 - dP, 0.0, math.sqrt(dP / K1) + 1.0, xtol=1e-15)


def balanced(legs):
    """(dP, pump flow, {leg: flow})"""
    pump = lambda dP: math.sqrt((DP0 - dP) / KF)
    dP = brentq(lambda p: sum(leg_flow(*k, p) for k in legs.values()) - pump(p), 1e-9, DP0 - 1e-9, xtol=1e-14)
    return dP, pump(dP), {name: leg_flow(*k, dP) for name, k in legs.items()}


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestPipeNetwork(unittest.TestCase):
    def check(self, got, want):
        (dP, w, split), (want_dP, want_w, want_split) = got, want
        self.assertLess(abs(dP - want_dP), 1e-9 * want_dP)
        self.assertLess(abs(w - want_w), 1e-9 * want_w)
        for name, wi in want_split.items():
            self.assertLess(abs(split[name] - wi), 1e-9 * wi, name)

    @unittest.expectedFailure  # needs C4: today the legs' unknowns and equations are ignored
    def test_the_header_and_the_split(self):
        ex = load(EXAMPLE)
        self.check(ex.balance(ex.network(LEGS)), balanced(LEGS))

    @unittest.expectedFailure  # needs C4
    def test_a_leg_added_later_brings_its_unknown_and_its_equation(self):
        ex = load(EXAMPLE)
        man = ex.network(LEGS)
        ex.balance(man)
        man.legs["tap"] = ex.Leg(K1=36.0, K2=4.0)
        self.check(ex.balance(man), balanced({**LEGS, "tap": (36.0, 4.0)}))
