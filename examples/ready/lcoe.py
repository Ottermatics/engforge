"""A wind turbine's operating point and its cost of energy — an after-solve calculation (post procedure)

At each wind speed the rotor settles where the aerodynamic power it captures equals what the
generator's torque law takes: one unknown (rotor speed), one equation. Only at that answer does
the levelized cost of energy mean anything, so it is computed once, after the solve, by a post
procedure, and recorded in the same row.

What changed from today's interface:
- Nothing: the balance is an equation between two of the turbine's values
  (`Solver.con_eq("p_aero", "p_gen")`), not a hand-written residual; the cost calculation is a
  `@Solver.procedure(mode="post")` that runs at the answer, never inside the solver's iterations.
- No answer key in the file: the quadratic for the rotor speed lives only in the test.
- The rotor speed, power and cost hold to 2e-13 of the closed form over winds 4 to 13 m/s.

Not ready yet: nothing — this runs today.
"""

import math

from engforge import System, forge, field, Solver
from engforge.properties import system_property


@forge
class WindTurbine(System):
    """a rotor on a generator with a cubic torque law, and the cost of what it makes"""

    v: float = field(default=8.0)  # wind speed, m/s
    R: float = field(default=40.0)  # rotor radius, m
    rho_air: float = field(default=1.225)  # kg/m3
    cp_a: float = field(default=0.9 / 7.0)  # Cp = cp_a lam - cp_b lam^2: 0.45 at its peak, lam = 7
    cp_b: float = field(default=0.45 / 49.0)
    # 0.5 rho pi R^5 Cp_max / lam^3 = 2.585e5 would hold lam at 7 at every wind; this is near it
    k_gen: float = field(default=2.6e5)  # generator power = k_gen omega^3, W s3
    omega: float = field(default=1.0)  # rotor speed, rad/s

    capex: float = field(default=3.0e6)  # installed cost, $
    opex: float = field(default=9.0e4)  # operating cost, $/yr
    crf: float = field(default=0.08)  # capital recovery factor, 1/yr
    cf: float = field(default=0.35)  # capacity factor
    lcoe: float = field(default=0.0)  # $/kWh, written after the solve

    speed = Solver.declare_var("omega")
    speed.add_var_constraint(0.05, "min")
    speed.add_var_constraint(5.0, "max")
    balance = Solver.con_eq("p_aero", "p_gen")

    @system_property
    def lam(self) -> float:
        """tip speed ratio"""
        return self.omega * self.R / self.v

    @system_property
    def cp(self) -> float:
        return self.cp_a * self.lam - self.cp_b * self.lam**2

    @system_property
    def p_aero(self) -> float:
        """power the rotor captures, W"""
        return 0.5 * self.rho_air * math.pi * self.R**2 * self.v**3 * self.cp

    @system_property
    def p_gen(self) -> float:
        """power the generator takes, W"""
        return self.k_gen * self.omega**3

    @Solver.procedure(mode="post")
    def cost_of_energy(self):
        """annual cost over annual energy, at the operating point"""
        kwh_per_yr = 8760.0 * self.cf * self.p_gen / 1000.0
        self.lcoe = (self.capex * self.crf + self.opex) / kwh_per_yr


def operate(winds: list) -> list:
    """the operating point and its cost at each wind speed: [(v, omega, p_gen, lcoe)]"""
    df = WindTurbine().solve(v=winds)().dataframe
    return list(zip(df["v"], df["omega"], df["p_gen"], df["lcoe"]))


if __name__ == "__main__":
    for v, omega, p_gen, lcoe in operate([5.0, 8.0, 11.0]):
        print(f"v = {v:4.1f} m/s: omega = {omega:.9f} rad/s, P = {p_gen / 1e3:9.3f} kW, "
              f"LCOE = {lcoe:.6f} $/kWh")
