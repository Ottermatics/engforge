"""Constrained optimization in its smallest honest form: fence the largest
rectangle a budget buys.

Two declared unknowns (`x`, `y`), one inequality (`remaining_budget >= 0`), one
objective (`area`, maximized) — and a SECOND objective tagged `combos="fence"`,
so one tag swaps which quantity the same model optimizes. That tag is the
cheapest demonstration of the selection algebra: combos decides which
declarations exist in this run's problem.
"""

from engforge import *


@forge
class SimpleField(System):
    x: float = field(default=1)
    y: float = field(default=1)
    budget: float = field(default=100)

    cost_per_x: float = field(default=2)
    cost_per_y: float = field(default=1)

    xvar = Solver.declare_var("x")
    xvar.add_var_constraint(0)
    yvar = Solver.declare_var("y")
    yvar.add_var_constraint(0)

    cost = Solver.constraint_inequality("remaining_budget", 0)

    obj = Solver.objective("area", kind="max")
    perim = Solver.objective("perimeter", kind="max", combos="fence")

    @system_property
    def perimeter(self) -> float:
        return 2 * self.x + 2 * self.y

    @system_property
    def area(self) -> float:
        return self.x * self.y

    @system_property
    def remaining_budget(self) -> float:
        return self.budget - self.cost_per_x * self.x - self.cost_per_y * self.y


if __name__ == "__main__":
    sf = SimpleField()
    res = sf.solve(slv_vars="*", revert=True)()
    assert sf.x == 1  # keep original
    assert sf.y == 1  # keep original

    ans = res.dataframe.iloc[0]  # the answer is in the Result the verb returns
    assert abs(ans.x - 25) < 0.001
    assert abs(ans.y - 50) < 0.001
    assert abs(ans.area - 1250) < 0.001
    assert abs(ans.remaining_budget) < 0.001
    print(
        f"OK: area {ans.area:.1f} at x={ans.x:.1f}, y={ans.y:.1f} "
        f"(budget spent to {abs(ans.remaining_budget):.2e}); inputs unchanged."
    )
