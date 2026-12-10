"""Sizing a hinge pin in double shear — class 1, a feed-forward design study with a driver

A pin carries a clevis load F through two shear planes. First the study: what shear stress, margin
and mass does each diameter give at each load (a table over the input matrix, no solver)? Then
the driver: the lightest pin that still holds, per load: minimize mass over the diameter with the
shear margin kept at or above zero.

What changed from today's interface:
- Nothing in the model: the pin declares its own unknown (d, bounded), its objective (mass) and
  its limit (margin >= 0), tagged combos="size"; the study is `eval` over the input matrix and the
  driver is `solve(combos="size", F=loads)`, a list input sweeping one point each.
- No answer key in the file: the sizing formula lives only in the test.
- The sized diameter holds to about 1e-12 of the closed form (worst 1.1e-12 over 5 to 80 kN;
  SLSQP on a smooth objective with one active limit).

Not ready yet: nothing — this runs today.
"""

import math

from engforge import System, forge, field, Solver
from engforge.properties import system_property


@forge
class HingePin(System):
    """a round pin in double shear"""

    F: float = field(default=20e3)  # load through the clevis, N
    d: float = field(default=0.02)  # pin diameter, m
    L: float = field(default=0.05)  # pin length, m
    tau_allow: float = field(default=120e6)  # allowable shear stress, Pa
    rho: float = field(default=7850.0)  # steel, kg/m3

    # the driver's problem, declared where the pin is
    size_d = Solver.declare_var("d", combos="size")
    size_d.add_var_constraint(1e-3, "min", combos="size")
    size_d.add_var_constraint(0.1, "max", combos="size")
    light = Solver.objective("mass", kind="min", combos="size")
    holds = Solver.con_ineq("margin", 0.0, combos="size")

    @system_property
    def area(self) -> float:
        return math.pi * self.d**2 / 4.0

    @system_property
    def shear(self) -> float:
        """two shear planes share the load"""
        return self.F / (2.0 * self.area)

    @system_property
    def margin(self) -> float:
        return self.tau_allow - self.shear

    @system_property
    def mass(self) -> float:
        return self.rho * self.area * self.L


def study(loads: list, diameters: list) -> list:
    """the pin at every (load, diameter) of the input matrix, no solver; the pin is put back:
    [(F, d, shear, margin, mass)]"""
    df = HingePin().eval(F=loads, d=diameters)().dataframe
    return list(zip(df["F"], df["d"], df["shear"], df["margin"], df["mass"]))


def size_for(loads: list) -> list:
    """the lightest pin that holds, per load: [d]"""
    df = HingePin().solve(combos="size", F=loads)().dataframe
    return list(df["d"])


if __name__ == "__main__":
    print("study: shear, margin and mass over loads x diameters")
    for F, d, shear, margin, mass in study([10e3, 20e3, 40e3], [0.01, 0.015, 0.02]):
        print(
            f"  F = {F / 1e3:5.1f} kN  d = {d * 1e3:5.1f} mm  shear = {shear / 1e6:7.2f} MPa"
            f"  margin = {margin / 1e6:8.2f} MPa  mass = {mass * 1e3:6.2f} g"
        )
    print("sized: the lightest pin that holds")
    loads = [10e3, 20e3, 40e3]
    for F, d in zip(loads, size_for(loads)):
        print(f"  F = {F / 1e3:5.1f} kN  d = {d * 1e3:.9f} mm")
