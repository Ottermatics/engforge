"""The solve of one unknown with an objective (gradient-free, Nelder-Mead): an objective whose value
at its optimum is large is converged; a candidate the model cannot evaluate is stepped away from, but
a start it cannot evaluate raises the model's error; the engine's refusal inside it stops the solve
rather than being stepped around."""

import contextlib
import unittest
import warnings

import numpy as np

from engforge import System, forge, field, Solver
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Cost(System):
    """f(x) by `case`; x within [0, 10]"""

    x: float = field(default=1.0)
    case: str = field(default="offset")
    v = Solver.declare_var("x", combos="b")
    v.add_var_constraint(0.0, kind="min", combos="b")
    v.add_var_constraint(10.0, kind="max", combos="b")

    @system_property
    def f(self) -> float:
        if self.case == "offset":
            return 2e6 + (self.x - 3.0) ** 2
        if self.case == "domain":
            if self.x < 2.0:
                raise ValueError("outside the model's domain")
            return (self.x - 1.0) ** 2
        if self.case == "refused":
            if self.x < 2.0:
                raise IllegalArgument("the engine refuses this x")
            return (self.x - 1.0) ** 2
        if self.case == "big":
            return 1e18 * (1.0 + (self.x - 3.0) ** 2)
        raise KeyError(self.case)


@forge
class Free(System):
    """f = -x with x unbounded: no finite optimum"""

    x: float = field(default=1.0)
    v = Solver.declare_var("x", combos="b")

    @system_property
    def f(self) -> float:
        return -self.x


@forge
class CostHeld(Cost):
    """a threshold of its own, as a numpy number"""

    success_thresh = np.float32(1e3)


def tearDownModule():
    graph.forget(Cost)
    graph.forget(Free)
    graph.forget(CostHeld)


def converged(res) -> bool:
    """the converged flag the answer's row recorded"""
    return bool(res.dataframe["converged"].iloc[-1])


def solved(success_thresh=..., **kw):
    """Cost(**kw) solved for x: the system, and whether its answer converged"""
    s = Cost(**kw)
    options = {} if success_thresh is ... else {"config": {"success_thresh": success_thresh}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = s.solve(vars="x", obj="f", combos="b", **options)()
    return s, converged(res)


class TestOneUnknown(unittest.TestCase):
    def test_an_objective_large_at_its_optimum_is_converged(self):
        s, ok = solved(case="offset")
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertTrue(ok)

    def test_an_objective_of_1e18_at_its_optimum_is_converged(self):
        s, ok = solved(case="big")
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertTrue(ok)

    def test_a_threshold_given_admits_an_objective_below_it(self):
        s, ok = solved(case="big", success_thresh=1e30)
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertTrue(ok)

    def test_a_zero_or_no_threshold_makes_no_failure_a_success(self):
        for thresh in (0, None):
            with self.subTest(success_thresh=thresh):
                s = Free()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = s.solve(vars="x", obj="f", combos="b", config={"success_thresh": thresh})()
                self.assertFalse(converged(res))  # (no finite optimum: Nelder-Mead runs out of budget)

    def test_a_systems_own_threshold_as_a_numpy_number_holds(self):
        s = CostHeld(case="offset")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve(vars="x", obj="f", combos="b")()
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertFalse(converged(res))  # (2e6 at its optimum: above the 1e3 it holds)

    def test_a_threshold_given_holds_the_objective_to_it(self):
        s = Cost(case="offset")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve(vars="x", obj="f", combos="b", config={"success_thresh": 1e3})()
        self.assertAlmostEqual(s.x, 3.0, places=6)
        self.assertFalse(converged(res))  # (2e6 at its optimum: above the threshold given)

    def test_a_candidate_the_model_cannot_evaluate_is_stepped_away_from(self):
        t, _ = solved(case="domain", x=5.0)  # (the simplex meets x < 2 on its way down)
        self.assertAlmostEqual(t.x, 2.0, places=6)

    def test_a_start_the_model_cannot_evaluate_raises_its_error(self):
        with self.assertRaises(ValueError):  # (the start is read first, as every candidate is)
            solved(case="domain", x=1.0)
        self.assertFalse(bool(graph.active))

    def test_the_engines_refusal_stops_the_solve(self):
        with self.assertRaises(IllegalArgument):
            solved(case="refused", x=5.0)


@contextlib.contextmanager
def debug_level():
    """every logging unit at level 10 (debug) for the block, writing nothing"""
    import logging

    from engforge.logging import LoggingMixin, change_all_log_levels

    was = LoggingMixin.log_level
    change_all_log_levels(10)
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(logging.NOTSET)
        change_all_log_levels(was)


class TestAtEveryLogLevel(unittest.TestCase):
    """the model's error and the engine's refusal stop a solve whatever the log level"""

    def test_a_start_the_model_cannot_evaluate_raises_its_error_at_debug_level(self):
        with debug_level():
            with self.assertRaises(ValueError):
                solved(case="domain", x=1.0)
        self.assertFalse(bool(graph.active))

    def test_the_engines_refusal_stops_the_solve_at_debug_level(self):
        with debug_level():
            with self.assertRaises(IllegalArgument):
                solved(case="refused", x=5.0)


if __name__ == "__main__":
    unittest.main()
