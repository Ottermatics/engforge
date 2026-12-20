"""The optimizer's inputs: where a solve or a search starts, the first population of a search, and the
optimizer's settings.

- a solve starts from its unknowns given as inputs (``x=4.0``); a list of them is several starts, a point
  of the input matrix each, each solved from its own;
- a search starts there too, and takes its first population by the unknowns' paths
  (``config={"options": {"init": {"x": [...], "y": [...]}}}``), evaluated as given;
- the optimizer's settings are ``config=`` alone: its method (a solve's), its tolerance, and the method's
  options passed through (budgets, a seed, a population size); a setting given elsewhere, or a name the
  method does not take, is refused naming the spelling."""

import unittest

import numpy as np

from engforge import System, forge, field, Solver
from engforge.problem import IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Bowl(System):
    """f = (x - 1)^2 + (y + 2)^2, least at (1, -2); x and y in [-5, 5]"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-5.0, "min")
    xv.add_var_constraint(5.0, "max")
    yv = Solver.declare_var("y")
    yv.add_var_constraint(-5.0, "min")
    yv.add_var_constraint(5.0, "max")

    @system_property
    def f(self) -> float:
        return (self.x - 1.0) ** 2 + (self.y + 2.0) ** 2


def clean():
    return (bool(graph.active), list(graph.open_problems)) == (False, [])


class TestWhereItStarts(unittest.TestCase):
    def test_a_solve_starts_from_its_unknowns_given_as_inputs(self):
        b = Bowl()
        seen = []
        with b.solve(vars="x,y", obj="f", x=4.0, y=3.0) as proc:
            for i, state in proc:
                seen.append((state["x"], state["y"]))
        self.assertEqual(seen[0], (4.0, 3.0))  # (its first step: the start)
        np.testing.assert_allclose([b.x, b.y], [1.0, -2.0], atol=1e-4)
        self.assertTrue(clean())

    def test_a_list_of_starts_is_a_point_each_solved_from_its_own(self):
        b = Bowl()
        res = b.solve(vars="x,y", obj="f", x=[4.0, -4.0], y=3.0)()
        self.assertEqual([c.output["Xstart"] for c in res.cases], [{"x": 4.0, "y": 3.0}, {"x": -4.0, "y": 3.0}])
        for c in res.cases:
            np.testing.assert_allclose([c.output["Xans"]["x"], c.output["Xans"]["y"]], [1.0, -2.0], atol=1e-4)
        self.assertTrue(clean())

    def test_a_search_starts_there_and_takes_its_first_population_by_the_unknowns_paths(self):
        b = Bowl()
        population = {"x": [-3.0, -1.0, 0.5, 2.0, 3.5, 4.5], "y": [4.0, 2.0, -1.0, -3.0, 0.0, 1.0]}
        config = {"options": {"seed": 0, "maxiter": 1, "init": population, "polish": False}}
        seen = []
        with b.search(vars="x,y", obj="f", x=0.5, y=0.5, config=config) as proc:
            for i, state in proc:
                seen.append((round(state["x"], 9), round(state["y"], 9)))
        self.assertEqual(seen[0], (0.5, 0.5))  # (the start, its first step)
        self.assertEqual(seen[1:7], list(zip(population["x"], population["y"])))  # (the population, as given)
        self.assertTrue(clean())


class TestTheOptimizersSettings(unittest.TestCase):
    def refused(self, build, *named):
        with self.assertRaises(IllegalArgument) as said:
            build()()
        for what in named:
            self.assertIn(what, str(said.exception))
        self.assertTrue(clean())
        return str(said.exception)

    def test_the_settings_pass_through_to_the_method(self):
        b = Bowl()
        res = b.solve(vars="x,y", obj="f", x=4.0, y=3.0, config={"method": "Nelder-Mead", "options": {"maxiter": 3}})()
        self.assertFalse(res.cases[-1].output["success"])  # (three iterations: not there yet)
        b = Bowl()
        found = [
            Bowl().search(vars="x,y", obj="f", config={"options": {"seed": 7, "maxiter": 2, "popsize": 3}})().cases[-1].output["Xans"]
            for _ in range(2)
        ]
        self.assertEqual(found[0], found[1])  # (a seed: the same search twice)
        self.assertTrue(clean())

    def test_a_setting_given_elsewhere_is_refused_naming_config(self):
        b = Bowl()
        self.refused(lambda: b.solve(vars="x", obj="f", config={"seed": 0}), "config={'options': {'seed': 0}}")
        self.refused(lambda: b.solve(vars="x", obj="f", min_kw={"method": "Nelder-Mead"}), "config=")
        self.refused(lambda: b.search(vars="x", obj="f", config={"method": "SLSQP"}), "solve(", "differential evolution")

    def test_a_population_is_given_by_the_unknowns_paths(self):
        b = Bowl()
        six = [0.0] * 6
        self.refused(lambda: b.search(vars="x,y", obj="f", config={"options": {"init": [[0.0, 0.0]] * 6}}), "'x': [", "'y': [")
        self.refused(lambda: b.search(vars="x,y", obj="f", config={"options": {"init": {"x": six}}}), "y")
        self.refused(lambda: b.search(vars="x,y", obj="f", config={"options": {"init": {"x": six, "y": six, "z": six}}}), "z")
        self.refused(lambda: b.search(vars="x,y", obj="f", config={"options": {"init": {"x": [0.0] * 4, "y": [0.0] * 4}}}), "5")

    def test_an_option_the_search_does_not_take_is_refused_naming_its_options(self):
        b = Bowl()
        self.refused(lambda: b.search(vars="x,y", obj="f", config={"options": {"popsizee": 3}}), "popsizee", "popsize")


def tearDownModule():
    graph.forget(Bowl)


if __name__ == "__main__":
    unittest.main()
