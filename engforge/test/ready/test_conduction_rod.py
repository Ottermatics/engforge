"""1.0 Ready: steady conduction along a rod of cells (examples/ready/conduction_rod.py). The answer key
is the straight line between the wall temperatures: with equal conductances each balance says a
cell is the mean of its neighbours."""

import unittest

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "conduction_rod"
PROBLEM = "class 4: a mesh of cells, each declaring its own unknown and balance"
NEEDS = "S3/C4 (a collection's members' declarations join the problem)"


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestConductionRod(unittest.TestCase):
    @unittest.expectedFailure  # needs C4: members' declarations join the problem
    def test_the_profile_is_a_straight_line_between_the_walls(self):
        ex = load(EXAMPLE)
        n, hot, cold = 8, 100.0, 0.0
        T = ex.profile(ex.rod(n, hot, cold))
        self.assertEqual(len(T), n)
        for i, Ti in enumerate(T):
            self.assertLess(abs(Ti - (hot + (cold - hot) * (i + 1) / (n + 1))), 1e-9, f"cell {i}")

    @unittest.expectedFailure  # needs C4
    def test_a_longer_rod_is_the_same_program(self):
        ex = load(EXAMPLE)
        n = 20
        T = ex.profile(ex.rod(n, 300.0, 20.0))
        for i, Ti in enumerate(T):
            self.assertLess(abs(Ti - (300.0 - 280.0 * (i + 1) / (n + 1))), 1e-9, f"cell {i}")
