"""1.0 Ready: a design under a random load (examples/ready/stochastic.py). The answer key is computed
here, independently, in closed form over the same draws."""

import unittest

import numpy

from engforge.test.ready._ready import load, forget_examples

EXAMPLE = "stochastic"
PROBLEM = "class 6: optimization under uncertainty, common random numbers (draws are inputs)"
NEEDS = "XI.9 (nested problems: a verb opened as a block, vars=/obj= at the call)"

SIGMA = 0.5  # the example's load strength
SEEDS = range(64)


def best_d(seeds, sigma=SIGMA):
    """sum_i [(d - 3)^2 + sigma d xi_i] has derivative 2 n (d - 3) + sigma sum xi_i: zero at
    d* = 3 - sigma mean(xi) / 2, with xi_i drawn exactly as the model draws them"""
    xi = [numpy.random.default_rng(seed).standard_normal() for seed in seeds]
    return 3.0 - sigma * float(numpy.mean(xi)) / 2.0


def setUpModule():
    load(EXAMPLE)  # unmarked: an example that does not import is BROKEN on the board, not "not ready"


def tearDownModule():
    forget_examples()


class TestStochastic(unittest.TestCase):
    @unittest.expectedFailure  # needs XI.9: a verb opened as a block, vars=/obj= at the call
    def test_best_design_over_the_draws(self):
        ex = load(EXAMPLE)
        s = ex.noisy()
        d = ex.best_design(s, SEEDS)
        self.assertLess(abs(d - best_d(SEEDS)), 1e-8)

    @unittest.expectedFailure  # needs XI.9: a verb opened as a block, vars=/obj= at the call
    def test_common_random_numbers_repeat(self):
        ex = load(EXAMPLE)
        first = ex.best_design(ex.noisy(), SEEDS)
        second = ex.best_design(ex.noisy(), SEEDS)
        self.assertEqual(first, second)  # the same draws and start: the identical answer

    @unittest.expectedFailure  # needs XI.9: a verb opened as a block, vars=/obj= at the call
    def test_no_load_is_the_deterministic_design(self):
        ex = load(EXAMPLE)
        self.assertLess(abs(ex.best_design(ex.noisy(sigma=0.0), SEEDS) - 3.0), 1e-8)
