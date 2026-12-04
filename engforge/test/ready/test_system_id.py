"""1.0 Ready: identify a spring-mass-damper from a recorded trace (examples/ready/system_id.py). The
recording and the answer key are made here, independently: a plain numpy RK4 integration of the rig
at the true (k, c)."""

import unittest

import numpy

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "system_id"
PROBLEM = "class 7: fit model parameters to a recorded trace, an optimization over a whole march"
NEEDS = (
    "XI.9 (nested problems: a simulate laid out in a solve block, vars=/obj= at the call). Once "
    "ready it is slow: about 120 simulates of 1.2 s each today"
)

K_TRUE, C_TRUE = 10.0, 0.6  # the bench's rig: only the test knows them
M, F0, W_F = 1.0, 1.0, 2.0  # the example's mass and force
T_END, DT_REC, H = 10.0, 0.05, 0.005  # recorded every 0.05 s, integrated at 0.005 s


def recorded_trace(k=K_TRUE, c=C_TRUE):
    """(t, x) every DT_REC s over T_END s from rest: classical RK4 at step H on x' = v,
    v' = (F0 sin(w_f t) - k x - c v) / m"""

    def rate(t, y):
        x, v = y
        return numpy.array([v, (F0 * numpy.sin(W_F * t) - k * x - c * v) / M])

    every = int(round(DT_REC / H))
    n = int(round(T_END / DT_REC))
    y, t = numpy.zeros(2), 0.0
    ts, xs = [0.0], [0.0]
    for i in range(n * every):
        k1 = rate(t, y)
        k2 = rate(t + H / 2, y + H / 2 * k1)
        k3 = rate(t + H / 2, y + H / 2 * k2)
        k4 = rate(t + H, y + H * k3)
        y = y + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = (i + 1) * H
        if (i + 1) % every == 0:
            ts.append(t)
            xs.append(y[0])
    return numpy.array(ts), numpy.array(xs)


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestSystemId(unittest.TestCase):
    @unittest.expectedFailure  # needs XI.9: a simulate laid out in a solve block, vars=/obj= at the call
    def test_fit_recovers_the_rig(self):
        ex = load(EXAMPLE)
        r = ex.rig(*recorded_trace())
        k, c = ex.identify(r)
        # the misfit's minimum is not exactly at the truth: the model reads the recording linearly
        # interpolated between 0.05 s samples, and that moves the minimum to (10.0038, 0.60087)
        # (found by a fine RK4 of the same misfit, with no engforge; the engine's RK45 adds 2e-5).
        # So: k to 1e-3 of its value, c to 1.5e-3 (the shift is 8.7e-4)
        self.assertLess(abs(k - K_TRUE), 1e-3 * K_TRUE)
        self.assertLess(abs(c - C_TRUE), 1.5e-3)
