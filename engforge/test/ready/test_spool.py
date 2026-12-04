"""1.0 Ready: the spool, design and off-design (examples/ready/spool.py). The answer key is computed
here, independently: design in closed form, off-design by a bracketed root of the reduced equation."""

import math
import unittest

from scipy.optimize import brentq

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "spool"
PROBLEM = "class 2: one set of balances, two unknown partitions (combos)"
NEEDS = "S3 (a signal with several targets is one value); C2 (root solver)"

M = 2.0 / 7.0
P1, P2, ETA, K_WIND = 4.5, 0.5, 0.85, 0.05  # the example's compressor


def sized(N=1.0, W=1.0, theta=1.0):
    """the residuals are linear in (A_t, S_t): flow W = A_t PR / sqrt(theta), shaft S_t W theta
    (1 - PR^-m) = the compressor's bill"""
    PR = 1.0 + P1 * N**2 - P2 * W**2
    bill = W * (PR**M - 1.0) / ETA + K_WIND * N**3
    return W * math.sqrt(theta) / PR, bill / (W * theta * (1.0 - PR**-M))


def operating_point(theta, A_t, S_t):
    """pick PR -> the flow balance gives W -> the characteristic gives N -> the shaft balance is a
    function of PR alone; bracketed above the near-idle crossing at PR ~ 1"""

    def shaft(PR):
        W = A_t * PR / math.sqrt(theta)
        N = math.sqrt((PR - 1.0 + P2 * W * W) / P1)
        return S_t * W * theta * (1.0 - PR**-M) - (W * (PR**M - 1.0) / ETA + K_WIND * N**3)

    PR = brentq(shaft, 1.05, 11.0, xtol=1e-15, rtol=8.9e-16)
    W = A_t * PR / math.sqrt(theta)
    return math.sqrt((PR - 1.0 + P2 * W * W) / P1), W, PR


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestSpool(unittest.TestCase):
    # needs S3: a signal with two targets. Written with one target per signal, design reaches
    # 6.9e-10 today: it passes after S3, by a small margin (a root solver, C2, would widen it)
    @unittest.expectedFailure
    def test_design_sizes_the_turbine(self):
        ex = load(EXAMPLE)
        A_t, S_t = ex.design(ex.spool())
        want_A, want_S = sized()
        self.assertLess(abs(A_t - want_A), 1e-9)
        self.assertLess(abs(S_t - want_S), 1e-9)

    @unittest.expectedFailure  # needs S3, then C2: SLSQP on the squared residuals stops near 1e-6
    def test_offdesign_follows_the_turbine_inlet_temperature(self):
        ex = load(EXAMPLE)
        sp = ex.spool()
        A_t, S_t = ex.design(sp)
        thetas = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
        rows = ex.offdesign(sp, thetas)
        self.assertEqual(len(rows), len(thetas))
        for theta, N, W, PR in rows:
            want_N, want_W, want_PR = operating_point(theta, *sized())
            self.assertLess(max(abs(N - want_N), abs(W - want_W)), 1e-9, f"theta {theta}")
            self.assertLess(abs(PR - want_PR), 1e-8, f"theta {theta}")
        self.assertEqual((sp.turb.A_t, sp.turb.S_t), (A_t, S_t))  # the hardware held
