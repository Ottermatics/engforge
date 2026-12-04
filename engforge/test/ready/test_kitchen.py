"""1.0 Ready: the room temperature from two readings, nested three deep (examples/ready/kitchen.py).
The answer key is in closed form: (90 - room) q = 70 - room and (90 - room) q^2 = 56 - room with
q = exp(-5k) give room = 70/3 and q = 0.7."""

import math
import unittest

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "kitchen"
PROBLEM = "nested problems: a solve around a solve around a simulate"
NEEDS = "XI.9 (verbs opened as blocks, vars=/zeros= at the call); C2 for 1e-8"


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestKitchen(unittest.TestCase):
    @unittest.expectedFailure  # needs XI.9: verbs opened as blocks, vars= and zeros= at the call
    def test_the_room_and_the_cooling_rate_follow_from_two_readings(self):
        ex = load(EXAMPLE)
        room, k = ex.room_from_two_readings(ex.Cup())
        # today's integrator is good to 5e-13 here (brentq around today's simulate, outside the
        # engine): 1e-8 asks the nested solves for a root, not a small sum of squares
        self.assertLess(abs(room - 70.0 / 3.0), 1e-8 * 70.0 / 3.0)
        self.assertLess(abs(k - math.log(10.0 / 7.0) / 5.0), 1e-8 * math.log(10.0 / 7.0) / 5.0)
