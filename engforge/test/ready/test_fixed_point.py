"""1.0 Ready: two coupled disciplines and the design around them (examples/ready/fixed_point.py). The
answer key is computed here, independently: the coupled equations are linear, solved by numpy."""

import unittest

import numpy as np

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "fixed_point"
PROBLEM = "class 3: a fixed point between two components, iterated inside an outer solve"
NEEDS = (
    "ready (C1: the signal loop is iterated to a fixed point at every evaluation); the design is a "
    "single linear equation, exact once the loop is, so no root solver is needed here"
)

G = 0.95  # the example's coupling gain, both ways


def agreed(d):
    """a = G b + d, b = G a + 1: (a, b) = (20, 20) at d = 1"""
    return tuple(np.linalg.solve([[1.0, -G], [-G, 1.0]], [d, 1.0]))


def designed(a_target):
    """unknowns (d, a, b): a - G b - d = 0, b - G a = 1, a = a_target; d = 1.975 and b = 29.5 at 30"""
    m = [[-1.0, 1.0, -G], [0.0, -G, 1.0], [0.0, 1.0, 0.0]]
    return tuple(np.linalg.solve(m, [0.0, 1.0, a_target]))


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestFixedPoint(unittest.TestCase):
    def test_the_disciplines_agree(self):
        ex = load(EXAMPLE)
        a, b = ex.consistent()
        want_a, want_b = agreed(1.0)
        self.assertLess(max(abs(a - want_a), abs(b - want_b)), 1e-9)

    def test_the_design_puts_the_answer_on_target(self):
        ex = load(EXAMPLE)
        for a_target in (30.0, 12.0):
            d, a, b = ex.design_for(a_target)
            want_d, want_a, want_b = designed(a_target)
            self.assertLess(abs(d - want_d), 1e-9, f"target {a_target}")
            self.assertLess(max(abs(a - want_a), abs(b - want_b)), 1e-9, f"target {a_target}")
