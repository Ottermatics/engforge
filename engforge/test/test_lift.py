"""C2-lift: a child verb's `lift=` names unknowns the ENCLOSING solve drives, one per child, applied
just before that child runs. A single solve over the outer unknown plus the per-child lifted ones
replaces a solve nested inside every outer candidate.

The minimal model is analytic: q = (a - c)**2 + (g - 2c)**2 at each condition c. Lifting g per
condition, for a fixed a the best g at condition c is 2c (the g-term vanishes), and the objective
SUM_c (a - c)**2 is least at a = mean(c). Over c in (1, 3): a = 2, g = 2 and 6, objective = 2.
"""

import unittest

from engforge import System, Component, forge, field, Slot, Solver
from engforge.properties import system_property
from engforge.problem import Scope
from engforge.problem.graph import graph


@forge
class Mini(System):
    a: float = field(default=0.0)  # the global unknown (named by the outer solve)
    g: float = field(default=0.0)  # the per-condition unknown (lifted, one value per child)
    c: float = field(default=1.0)  # the condition, set as the child's input

    tune_a = Solver.declare_var("a", combos="opt")
    tune_a.add_var_constraint(-10.0, "min", combos="opt")
    tune_a.add_var_constraint(10.0, "max", combos="opt")
    tune_g = Solver.declare_var("g", combos="opt")
    tune_g.add_var_constraint(-20.0, "min", combos="opt")
    tune_g.add_var_constraint(20.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return (self.a - self.c) ** 2 + (self.g - 2.0 * self.c) ** 2


@forge
class Leg(Component):
    v: float = field(default=0.0)
    tune = Solver.declare_var("v", combos="opt")
    tune.add_var_constraint(-50.0, "min", combos="opt")
    tune.add_var_constraint(50.0, "max", combos="opt")


@forge
class Pair(System):
    """two components that share a field name `v`, so lifting both (`lift="hi.v,lo.v"`) is two
    unknowns of one field name on different components — each must stay its own unknown"""

    a: float = field(default=0.0)
    c: float = field(default=1.0)
    hi: Leg = Slot.define(Leg)
    lo: Leg = Slot.define(Leg)

    tune_a = Solver.declare_var("a", combos="opt")
    tune_a.add_var_constraint(-50.0, "min", combos="opt")
    tune_a.add_var_constraint(50.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return (self.a - self.c) ** 2 + (self.hi.v - 2.0 * self.c) ** 2 + (self.lo.v - 3.0 * self.c) ** 2


class TestLift(unittest.TestCase):
    def test_a_lifted_unknown_is_solved_per_child_in_one_outer_solve(self):
        m = Mini()
        with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
            kids = [pb.eval(c=cval, name="runs", lift="g") for cval in (1.0, 3.0)]
        # one solve found the global a and a g per child
        self.assertAlmostEqual(m.a, 2.0, places=5)
        gs = sorted(k.result.dataframe["g"].iloc[-1] for k in kids)
        self.assertAlmostEqual(gs[0], 2.0, places=4)
        self.assertAlmostEqual(gs[1], 6.0, places=4)
        self.assertFalse(bool(graph.active))

    def test_the_lift_matches_a_nested_solve_per_child(self):
        # by hand: for each condition solve g, then pick a; the lifted answer must agree
        lifted = Mini()
        with lifted.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
            [pb.eval(c=cval, name="runs", lift="g") for cval in (1.0, 3.0)]
        nested = Mini()
        with nested.solve(vars="a", obj="SUM(runs.q)", combos="opt") as proc:
            while proc.next():  # (a solve of g per condition, at each step: the results named runs)
                for cval in (1.0, 3.0):
                    nested.solve(vars="g", obj="q", c=cval, combos="opt", name="runs")()
        self.assertAlmostEqual(lifted.a, nested.a, places=4)

    def test_two_lifted_fields_with_the_same_leaf_name_are_both_solved(self):
        # `hi.v` and `lo.v` share the leaf `v`: each lifted unknown must stay distinct (not collapse
        # on the leaf name), so both are driven — else the second is frozen at its default and wrong
        m = Pair(hi=Leg(), lo=Leg())
        with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
            kids = [pb.eval(c=cval, name="runs", lift="hi.v,lo.v") for cval in (1.0, 3.0)]
        self.assertAlmostEqual(m.a, 2.0, places=4)
        his = sorted(k.result.dataframe["hi.v"].iloc[-1] for k in kids)
        los = sorted(k.result.dataframe["lo.v"].iloc[-1] for k in kids)
        self.assertAlmostEqual(his[0], 2.0, places=3)  # 2·c for c = 1
        self.assertAlmostEqual(his[1], 6.0, places=3)  # 2·c for c = 3
        self.assertAlmostEqual(los[0], 3.0, places=3)  # 3·c for c = 1
        self.assertAlmostEqual(los[1], 9.0, places=3)  # 3·c for c = 3


if __name__ == "__main__":
    unittest.main()
