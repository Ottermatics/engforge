"""Controller gains over several operating conditions: global gains or a schedule — nested problems

A first-order plant runs under PI control, tracking a setpoint that holds a level and swings
around it. The plant is not the same everywhere: cold it is slow and weak, hot it is fast and
strong. Which proportional and integral gains give the best control quality (tracking error plus
control effort, integrated over the transient, weighted by how often each condition occurs)?

Where the gains are named decides what they are (Kevin's example):
- named by a search AROUND the per-condition simulates, they are ONE pair for every condition;
- named by a solve around EACH condition's simulate, they become a schedule, one pair per condition;
- the choice is made var by var: kp named by the search, ki by a solve around each condition,
  gives one kp and a schedule of ki.
A nested problem never takes over the vars of the problem around it unless it names them itself.

What changed from today's interface:
- A verb opened as a block (`with SYS.search(...) as pb1:`) lays out its nested problems; leaving
  the block runs the verb, and each candidate runs every nested problem from the block's state.
- Unknowns and the objective are named at the call (`vars=`, `obj=`); the bounds come from the
  controller's declarations.
- The block's own problem owns only its vars and objective. Each nested verb selects its own
  signals (`combos="sine_input"` picks the sine setpoint for the simulates).
- The objective names the nested simulates by name: `SUM(runs.control_quality)` sums the
  control quality each simulate named `runs` ended with.
- No procedure runs a nested verb, and nothing outside the engine solves.

The global search runs 3 simulates per candidate; a 10 s transient takes about 0.6 s (51 rows at
dt 0.2), so its test takes 2.5 minutes. The kp-global / ki-scheduled case lifts each condition's ki
into the kp search (`lift="control.ki"`), so one search over kp and a ki per condition replaces the
three nested solves per candidate (which took about 40 minutes) with one solve (C2 lift).
"""

import math

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentIterator
from engforge.properties import system_property


@forge
class Condition(Component):
    """where the plant runs: its gain and time constant there, and how much that place counts"""

    gain: float = field(default=1.0)
    tau: float = field(default=1.0)  # s
    weight: float = field(default=1.0)


@forge
class Conditions(ComponentIterator):
    component_type: type = field(default=Condition)


@forge
class Env(Component):
    conditions: Conditions = Slot.define_iterator(Conditions, wide=True)


@forge
class PI(Component):
    kp: float = field(default=2.0)
    ki: float = field(default=1.0)

    tune_kp = Solver.declare_var("kp", combos="tune")
    tune_kp.add_var_constraint(0.0, "min", combos="tune")
    tune_kp.add_var_constraint(20.0, "max", combos="tune")
    tune_ki = Solver.declare_var("ki", combos="tune")
    tune_ki.add_var_constraint(0.0, "min", combos="tune")
    tune_ki.add_var_constraint(20.0, "max", combos="tune")


@forge
class Loop(System):
    """dx/dt = (gain u - x) / tau,  u = kp e + ki I,  dI/dt = e = r - x,
    dJ/dt = e^2 + rho u^2 (control quality: lower is better)"""

    control: PI = Slot.define(PI)
    env: Env = Slot.define(Env)
    site: Condition = Slot.define(Condition)  # the condition the plant runs at now

    x: float = field(default=0.0)
    I: float = field(default=0.0)
    J: float = field(default=0.0)
    r: float = field(default=0.0)  # the setpoint, from the selected input
    level: float = field(default=1.0)
    swing: float = field(default=0.5)
    freq: float = field(default=0.1)  # Hz
    rho: float = field(default=0.05)  # control effort weight

    sine = Signal.define("r", "r_sine", combos="sine_input")
    step = Signal.define("r", "r_step", combos="step_input")

    plant = Time.integrate("x", "dx")
    integral = Time.integrate("I", "e")
    quality = Time.integrate("J", "dJ")

    @system_property
    def r_sine(self) -> float:
        return self.level + self.swing * math.sin(2 * math.pi * self.freq * self.time)

    @system_property
    def r_step(self) -> float:
        return self.level

    @system_property
    def e(self) -> float:
        return self.r - self.x

    @system_property
    def u(self) -> float:
        return self.control.kp * self.e + self.control.ki * self.I

    @system_property
    def dx(self) -> float:
        return (self.site.gain * self.u - self.x) / self.site.tau

    @system_property
    def dJ(self) -> float:
        return self.e**2 + self.rho * self.u**2

    @system_property
    def control_quality(self) -> float:
        return self.site.weight * self.J


def plant(**kw) -> Loop:
    """the loop with three conditions: cold (slow, weak), nominal (counts twice), hot (fast, strong)"""
    conds = Conditions()
    conds.extend(
        [
            Condition(name="cold", gain=0.6, tau=2.0, weight=1.0),
            Condition(name="nominal", gain=1.0, tau=1.0, weight=2.0),
            Condition(name="hot", gain=1.8, tau=0.5, weight=1.0),
        ]
    )
    return Loop(control=PI(), env=Env(conditions=conds), site=conds[1], **kw)


def global_gains(SYS: Loop, config=None) -> tuple:
    """one pair of gains for every condition: the search names them, around the simulates"""
    with SYS.search(
        vars="control.kp,control.ki", obj="SUM(runs.control_quality)", config=config
    ) as pb1:
        for condition in SYS.env.conditions:
            pb1.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input", name="runs")
    return SYS.control.kp, SYS.control.ki


def schedule(SYS: Loop) -> dict:
    """a pair of gains per condition: a solve names them around each condition's simulate"""
    out = {}
    for condition in SYS.env.conditions:
        with SYS.solve(vars="control.kp,control.ki", obj="run.control_quality") as pb:
            pb.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input", name="run")
        out[condition.name] = (SYS.control.kp, SYS.control.ki)
    return out


def kp_global_ki_scheduled(SYS: Loop, config=None) -> tuple:
    """(kp, {condition: ki}): the search names kp around every condition; each condition's ki is
    LIFTED into the search (``lift="control.ki"``), so one search over kp and a ki per condition
    replaces a solve nested inside every candidate — mathematically the same answer (for a fixed kp,
    minimizing the summed quality over the per-condition ki's is each condition's own minimum), at a
    fraction of the cost (C2 lift)."""
    conds = list(SYS.env.conditions)
    with SYS.search(vars="control.kp", obj="SUM(runs.control_quality)", config=config) as pb1:
        runs = [
            pb1.simulate(
                site=c, endtime=10.0, dt=0.2, combos="sine_input", name="runs", lift="control.ki"
            )
            for c in conds
        ]
    # each lifted simulate's Result holds its run at the search's answer, with the ki it was given
    return SYS.control.kp, {c.name: r.result.dataframe["control.ki"].iloc[-1] for c, r in zip(conds, runs)}


if __name__ == "__main__":
    SYS = plant()
    kp, ki = global_gains(SYS, config={"options": {"seed": 0, "maxiter": 5, "popsize": 5}})
    print(f"global gains: kp = {kp:.4f}, ki = {ki:.4f}")
    for name, (kp, ki) in schedule(plant()).items():
        print(f"schedule {name:<8}: kp = {kp:.4f}, ki = {ki:.4f}")
