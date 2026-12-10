"""1.0 Ready: controller gains over several conditions, global or scheduled (examples/ready/
control_gains.py). The answer key is computed here, independently: the same closed loop integrated
with fixed-step RK4 in numpy, optimized with scipy."""

import math
import unittest

import numpy as np
from scipy import optimize

from engforge.test.ready._ready import SLOW, load, forget_examples

EXAMPLE = "control_gains"
PROBLEM = "nested problems: one search around several simulates; a solve around each"
NEEDS = (
    "lift (C2) for speed: since I3 the global gains (2.5 minutes) and the schedule (1 minute) are "
    "ready; the kp-global / ki-scheduled search runs three nested solves at every candidate "
    "(about 40 minutes), so it runs only with ENGFORGE_SLOW=1"
)

CONDITIONS = {"cold": (0.6, 2.0, 1.0), "nominal": (1.0, 1.0, 2.0), "hot": (1.8, 0.5, 1.0)}
BOUNDS = [(0.0, 20.0), (0.0, 20.0)]


def quality(kp, ki, gain, tau, weight, endtime=10.0, dt=0.2, level=1.0, swing=0.5, freq=0.1, rho=0.05):
    """weight * integral(e^2 + rho u^2) over the transient, RK4 with twenty steps per dt (the hot
    condition's closed loop is fast: four steps per dt left a 2e-2 error there, twenty leave 2e-5)"""

    def f(t, s):
        x, I, _ = s
        e = level + swing * math.sin(2 * math.pi * freq * t) - x
        u = kp * e + ki * I
        return np.array([(gain * u - x) / tau, e, e * e + rho * u * u])

    s, h, t = np.zeros(3), dt / 20, 0.0
    for _ in range(int(round(endtime / dt)) * 20):
        k1 = f(t, s)
        k2 = f(t + h / 2, s + h / 2 * k1)
        k3 = f(t + h / 2, s + h / 2 * k2)
        k4 = f(t + h, s + h * k3)
        s, t = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + h
    return weight * s[2]


def total(kp, ki):
    return sum(quality(kp, ki, *c) for c in CONDITIONS.values())


def best(fun):
    return optimize.minimize(lambda x: fun(*x), [2.0, 1.0], bounds=BOUNDS, method="L-BFGS-B")


def best_ki(kp, cond):
    """(quality, ki): the best ki at one condition for a given kp"""
    r = optimize.minimize_scalar(
        lambda ki: quality(kp, ki, *cond), bounds=BOUNDS[1], method="bounded", options={"xatol": 1e-6}
    )
    return r.fun, r.x


def scheduled_total(kp):
    """the total when ki is chosen per condition, for one kp"""
    return sum(best_ki(kp, c)[0] for c in CONDITIONS.values())


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestControlGains(unittest.TestCase):
    def test_global_gains_are_one_pair_for_every_condition(self):
        ex = load(EXAMPLE)
        kp, ki = ex.global_gains(ex.plant(), config={"options": {"seed": 0, "maxiter": 5, "popsize": 5}})
        ref = best(total)
        # the engine's gains are as good as the reference optimum (0.01 in a gain moves the total
        # by 7e-7 in kp, 8e-6 in ki)
        self.assertLessEqual(total(kp, ki), ref.fun * (1 + 1e-6))
        self.assertLess(abs(kp - ref.x[0]), 0.01)
        self.assertLess(abs(ki - ref.x[1]), 0.01)

    def test_a_solve_around_each_condition_gives_a_schedule(self):
        ex = load(EXAMPLE)
        sched = ex.schedule(ex.plant())
        self.assertEqual(set(sched), set(CONDITIONS))
        glob = best(total).x
        for name, (kp, ki) in sched.items():
            cond = CONDITIONS[name]
            ref = best(lambda kp, ki: quality(kp, ki, *cond))
            self.assertLessEqual(quality(kp, ki, *cond), ref.fun * (1 + 1e-6), name)
            # scheduled gains beat the one global pair at their own condition
            self.assertLess(quality(kp, ki, *cond), quality(*glob, *cond), name)

    @unittest.skipUnless(SLOW, "about 40 minutes (a search around three nested solves): ENGFORGE_SLOW=1 runs it")
    @unittest.expectedFailure  # see NEEDS
    def test_kp_named_by_the_search_and_ki_by_a_solve_per_condition(self):
        ex = load(EXAMPLE)
        kp, kis = ex.kp_global_ki_scheduled(
            ex.plant(), config={"options": {"seed": 0, "maxiter": 5, "popsize": 5}}
        )
        self.assertEqual(set(kis), set(CONDITIONS))
        ref = optimize.minimize_scalar(
            scheduled_total, bounds=BOUNDS[0], method="bounded", options={"xatol": 1e-5}
        )  # kp 6.07, ki 0.15 / 0.94 / 10.98, total 4.5561
        self.assertLessEqual(scheduled_total(kp), ref.fun * (1 + 1e-6))
        for name, ki in kis.items():  # each ki is the best for its condition at that kp
            cond = CONDITIONS[name]
            self.assertLessEqual(quality(kp, ki, *cond), best_ki(kp, cond)[0] * (1 + 1e-6), name)
        # one kp with ki scheduled lies between one pair for all (4.6168) and a full schedule (4.5507)
        self.assertLess(ref.fun, best(total).fun)
