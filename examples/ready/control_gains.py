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
- The objective of a block is read at the end of each nested simulate and summed.
- No procedure runs a nested verb, and nothing outside the engine solves.

Not ready yet:
- `SYS.search(vars=..., obj=...)` runs at once, as a problem with no selection, so both setpoint
  signals are on and it raises "IllegalArgument: signals sine and step both write ... loop.r in
  this problem: one quantity has one source". Past that, verbs take no vars= or obj= ("bad input
  vars"), and a verb cannot be opened as a block (Python calls it before entering the block, and a
  Result is not a context manager); needs XI.9.
- A condition is held by the collection and by the site slot at once: several holders, which S2
  gives (not exercised yet: the call fails before it gets there).
- Once ready, the global search runs 3 simulates per candidate; a 10 s transient takes about 1.2 s
  today (rows are recorded at every rate evaluation), so it is a slow test (about 5 minutes).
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
    with SYS.search(vars="control.kp,control.ki", obj="control_quality", config=config) as pb1:
        for condition in SYS.env.conditions:
            pb1.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input")
    return SYS.control.kp, SYS.control.ki


def schedule(SYS: Loop) -> dict:
    """a pair of gains per condition: a solve names them around each condition's simulate"""
    out = {}
    for condition in SYS.env.conditions:
        with SYS.solve(vars="control.kp,control.ki", obj="control_quality") as pb:
            pb.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input")
        out[condition.name] = (SYS.control.kp, SYS.control.ki)
    return out


def kp_global_ki_scheduled(SYS: Loop, config=None) -> tuple:
    """(kp, {condition: ki}): the search names kp around every condition; a solve around each
    condition's simulate names ki. The search reads its objective at its own simulate of each
    condition, after that condition's ki was solved."""
    fits = {}
    with SYS.search(vars="control.kp", obj="control_quality", config=config) as pb1:
        for condition in SYS.env.conditions:
            with pb1.solve(vars="control.ki", obj="control_quality") as fit:
                fit.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input")
            pb1.simulate(site=condition, endtime=10.0, dt=0.2, combos="sine_input")
            fits[condition.name] = fit
    # each nested solve ran once more at the search's answer: its Result holds that run
    return SYS.control.kp, {n: fit.result.dataframe["control.ki"].iloc[-1] for n, fit in fits.items()}


if __name__ == "__main__":
    SYS = plant()
    kp, ki = global_gains(SYS, config={"options": {"seed": 0, "maxiter": 5, "popsize": 5}})
    print(f"global gains: kp = {kp:.4f}, ki = {ki:.4f}")
    for name, (kp, ki) in schedule(plant()).items():
        print(f"schedule {name:<8}: kp = {kp:.4f}, ki = {ki:.4f}")
