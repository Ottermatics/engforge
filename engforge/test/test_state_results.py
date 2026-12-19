"""Contract tests for Result/Case (engforge/results.py)."""

import math
import unittest

from engforge import System, Component, forge, field, Slot, Solver
from engforge.properties import system_property
from engforge.problem_context import ProblemExec
from engforge.results import Result, Case


@forge
class Inner(Component):
    y: float = field(default=1.0)


@forge
class Sys(System):
    a: float = field(default=2.0)
    comp: Inner = Slot.define(Inner)

    @system_property
    def s(self) -> float:
        return self.a + 10 * self.comp.y


def mk():
    return Sys(comp=Inner())


class TestResultCases(unittest.TestCase):
    def test_run_returns_cases_with_disjoint_rows(self):
        s = mk()
        s.eval(a=[1, 2, 3], revert=False)()
        res = s.last_context.result
        cases = [c for c in res.cases if c.rows]
        self.assertEqual(len(cases), 3)
        for c in cases:
            self.assertEqual(len(c.rows), 1)  # one row per point, owned
        self.assertEqual(len(s.dataframe), 3)  # combined frame unchanged

    def test_mapping_compat(self):
        s = mk()
        out = s.eval(a=[1, 2], revert=False)()
        self.assertIn(0, out["output"])
        self.assertEqual(out["input_sets"][0]["a"], 1)
        self.assertEqual(len(out["input_sets"]), 2)

    def test_a_column_has_the_name_its_value_was_recorded_under(self):
        # the run's frame lower-cased its columns while a case's frame did not: `dP` was `dp` in one
        # and `dP` in the other
        @forge
        class Leg(Component):
            dP: float = field(default=3.0)

        @forge
        class Net(System):
            T: float = field(default=300.0)
            leg: Leg = Slot.define(Leg)

            @system_property
            def Q(self) -> float:
                return 2.0 * self.T

        n = Net(leg=Leg())
        res = n.eval(T=[300.0, 310.0])()
        for frame in (res.dataframe, res.cases[0].dataframe, n.dataframe):
            self.assertTrue({"T", "Q", "leg.dP"} <= set(frame.columns), list(frame.columns))
        self.assertEqual(res.dataframe["Q"].tolist(), [600.0, 620.0])

    def test_a_case_stores_every_row(self):
        c = Case({"a": 1})
        c.record({"v": 1})
        c.record({"v": 1})  # the same values: a row all the same
        c.record({"v": 2}, index=7)
        self.assertEqual([r["v"] for r in c.numeric_rows], [1, 1, 2])
        self.assertEqual(list(c.rows), [0, 1, 7])


class TestSimulateResult(unittest.TestCase):
    """simulate() evaluates on a COPY, so its context never attaches to the
    original system — the Result is handed back explicitly instead"""

    def test_last_result_reaches_episode_cases(self):
        from engforge._testing_components import SpringMass

        s = SpringMass()
        res = s.simulate(dt=0.01, endtime=0.2)()
        self.assertIs(s.last_result, res)
        cases = [c for c in res.cases if c.rows]
        self.assertEqual(len(cases), 1)  # one episode, one case
        self.assertEqual(len(cases[0].rows), len(res.dataframe))


@forge
class SolvedSys(System):
    """a solver variable and an objective, a field, a slot and properties"""

    a: float = field(default=2.0)
    w: float = field(default=1.0)
    comp: Inner = Slot.define(Inner)

    var_w = Solver.declare_var("w", combos="w")
    goal = Solver.objective("err", combos="w", kind="min")

    @system_property
    def err(self) -> float:
        return (self.w - self.a) ** 2

    @system_property
    def s(self) -> float:
        return self.a + 10 * self.comp.y


class TestRows(unittest.TestCase):
    def test_a_row_holds_every_value(self):
        res = SolvedSys(comp=Inner()).solve(a=[1.0, 2.0], combos="w", slv_vars="*")()
        df = res.dataframe
        self.assertEqual(len(df), 2)
        for col in ("a", "w", "s", "err", "comp.y", "name"):
            self.assertIn(col, df.columns)


if __name__ == "__main__":
    unittest.main()
