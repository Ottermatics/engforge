"""Design and off-design of a gas-generator spool — class 2, a balanced network

The same two balances answer two questions. Design: the duty is the spec (speed, flow, turbine
inlet temperature); what turbine throat area and work capacity put the spool exactly there?
Off-design: the turbine is built; pull the turbine inlet temperature back, where does the spool
settle? The physics is written once; which symbols move is the run's choice (combos).

What changed from today's interface:
- The spool owns the shaft speed and the mass flow. One signal with two targets hands the flow to
  both machines ("comp.W,turb.W"): a signal is one value, and the off-design unknowns are declared
  on the spool's N and W, so the solver moves one value and every machine follows.
- The turbine declares its own sizing unknowns (A_t, S_t); nothing is duplicated on the spool.
- The two balances are equations between the machines' values (`Solver.con_eq("W",
  "turb.flow_capacity")`), not hand-written net-residual properties on the spool.
- The answers hold to 1e-9 of the closed form (design) and of a bracketed root (off-design).

Not ready yet:
- Building the spool raises today: "SchemaError: 1 declaration(s) cannot work: Spool.pass_flow:
  signal target 'comp.W,turb.W': the Compressor there has no slot 'W,turb'" (a signal has one
  target); needs S3.
- Written with one target per signal, design reaches 7e-10 but the off-design sweep stops 1.2e-6
  from the root: equations are solved by SLSQP on the sum of squared residuals; needs C2 (a root
  solver for a square set of equations).
"""

import math

from engforge import System, Component, forge, field, Slot, Solver, Signal
from engforge.properties import system_property

M = 2.0 / 7.0  # (gamma - 1) / gamma for air


@forge
class Compressor(Component):
    """head-flow characteristic and the shaft power it absorbs, at (N, W)"""

    N: float = field(default=1.0)  # spool speed, fraction of design
    W: float = field(default=1.0)  # mass flow, fraction of design
    p1: float = field(default=4.5)  # head coefficient (rise ~ N^2)
    p2: float = field(default=0.5)  # throttling coefficient (loss ~ W^2)
    eta: float = field(default=0.85)
    k_wind: float = field(default=0.05)  # windage and bearing drag ~ N^3

    @system_property
    def PR(self) -> float:
        return 1.0 + self.p1 * self.N**2 - self.p2 * self.W**2

    @system_property
    def pwr_absorbed(self) -> float:
        return self.W * (self.PR**M - 1.0) / self.eta + self.k_wind * self.N**3


@forge
class Turbine(Component):
    """a choked turbine: flow capacity is its throat (A_t), work capacity its staging (S_t)"""

    W: float = field(default=1.0)
    PR: float = field(default=5.0)
    theta: float = field(default=1.0)  # turbine inlet temperature / design value
    A_t: float = field(default=0.3)
    S_t: float = field(default=1.0)

    size_A = Solver.declare_var("A_t", combos="design")
    size_S = Solver.declare_var("S_t", combos="design")

    @system_property
    def flow_capacity(self) -> float:
        return self.A_t * self.PR / math.sqrt(self.theta)

    @system_property
    def pwr_delivered(self) -> float:
        return self.S_t * self.W * self.theta * (1.0 - self.PR**-M)


@forge
class Spool(System):
    """a compressor and a turbine on one shaft"""

    comp: Compressor = Slot.define(Compressor)
    turb: Turbine = Slot.define(Turbine)

    N: float = field(default=1.0)  # the shaft's speed
    W: float = field(default=1.0)  # the flow through both machines

    speed = Signal.define("comp.N", "N")
    pass_flow = Signal.define("comp.W,turb.W", "W")
    see_PR = Signal.define("turb.PR", "comp.PR")

    run_N = Solver.declare_var("N", combos="offdesign")
    run_W = Solver.declare_var("W", combos="offdesign")

    continuity = Solver.con_eq("W", "turb.flow_capacity", combos="design,offdesign")
    shaft = Solver.con_eq("turb.pwr_delivered", "comp.pwr_absorbed", combos="design,offdesign")


def spool(**kw) -> Spool:
    return Spool(comp=Compressor(), turb=Turbine(), **kw)


def design(sp: Spool) -> tuple:
    """size the turbine for the duty the spool holds now: (A_t, S_t), kept on the turbine"""
    sp.solve(combos="design")
    return sp.turb.A_t, sp.turb.S_t


def offdesign(sp: Spool, thetas: list) -> list:
    """the spool at each turbine inlet temperature, warm-started point to point:
    [(theta, N, W, PR)]"""
    df = sp.solve(combos="offdesign", **{"turb.theta": thetas}).dataframe
    return list(zip(df["turb.theta"], df["n"], df["w"], df["comp.pr"]))


if __name__ == "__main__":
    sp = spool()
    A_t, S_t = design(sp)
    print(f"design: A_t = {A_t:.12f}, S_t = {S_t:.12f}")
    for theta, N, W, PR in offdesign(sp, [1.0, 0.9, 0.8, 0.7]):
        print(f"off-design theta {theta:.2f}: N = {N:.9f}, W = {W:.9f}, PR = {PR:.6f}")
