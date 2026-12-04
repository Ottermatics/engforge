"""One pump, one header, three filter legs — class 2, a balanced network

A pump feeds a header with three filter legs hanging off it. Each leg knows its own loss: a
turbulent part K1 w^2 and a partly laminar element K2 w^1.5, so no leg can say its flow without
solving for it. The pump knows its head curve. What header pressure, and what split, balance it?

The physics sits where it lives:
- each leg declares its own flow as an unknown and its own loss equation (drop = header pressure);
- the pump declares its own flow as an unknown;
- the header (the manifold) owns its pressure, broadcasts it into every leg, and declares the two
  junction balances: the pump delivers what the legs draw, and its head is the header pressure.

What changed from today's interface (examples/balanced_network.py):
- The legs are members of a collection and declare their own unknowns and equations: today's
  example says "A collection supplies physics. It never supplies declarations." and keeps every
  unknown on the parent.
- The pump's flow is the pump's own unknown, not a duplicate `w_total` on the manifold pushed down
  by a signal.
- The balances are equations between values (`Solver.con_eq("pump.head", "dP")`), not
  hand-written residual properties.
- Adding a leg adds its unknown and its equation; the problem stays square.

Not ready yet:
- Today the legs' declarations are ignored, so the problem is the manifold's two equations with
  two unknowns and every leg stuck at its starting flow of 1.0: the solve settles the header at
  dP = 80.8 with a pump flow of 3.0, where the network balances at dP = 39.49 and 10.60; needs
  S3 (C4).
"""

from engforge import System, Component, forge, field, Slot, Solver, Signal
from engforge.component_collections import ComponentDict
from engforge.properties import system_property


@forge
class Leg(Component):
    """a filter leg off the header: its flow is what makes its loss equal the header pressure"""

    K1: float = field(default=1.0)  # turbulent loss, dP = K1 w^2
    K2: float = field(default=0.5)  # partly laminar element, dP = K2 w^1.5
    w: float = field(default=1.0)  # its flow
    dP: float = field(default=1.0)  # the header pressure across it, from the manifold

    flow = Solver.declare_var("w")
    flow.add_var_constraint(0.0, "min")
    loss = Solver.con_eq("drop", "dP")

    @system_property
    def drop(self) -> float:
        return self.K1 * self.w**2 + self.K2 * self.w**1.5


@forge
class Legs(ComponentDict):
    component_type: type = field(default=Leg)


@forge
class Pump(Component):
    """a falling head curve: shutoff head dp0, droop kf"""

    dp0: float = field(default=84.4)
    kf: float = field(default=0.4)
    w: float = field(default=5.0)  # its flow

    delivered = Solver.declare_var("w")
    delivered.add_var_constraint(0.0, "min")

    @system_property
    def head(self) -> float:
        return self.dp0 - self.kf * self.w**2


@forge
class Manifold(System):
    """the header: its pressure, and the two balances at the junction"""

    legs: Legs = Slot.define_iterator(Legs, wide=True)
    pump: Pump = Slot.define(Pump)
    dP: float = field(default=30.0)  # the header pressure

    header = Solver.declare_var("dP")
    header.add_var_constraint(0.0, "min")
    feed = Signal.define("legs.dP", "dP")  # every leg sees the header, legs added later too

    continuity = Solver.con_eq("pump.w", "drawn")
    head_match = Solver.con_eq("pump.head", "dP")

    @system_property
    def drawn(self) -> float:
        """what the legs draw from the junction"""
        return sum(leg.w for leg in self.legs.values())


def network(legs: dict) -> Manifold:
    """a manifold with the named legs: {name: (K1, K2)}"""
    bank = Legs()
    for name, (K1, K2) in legs.items():
        bank[name] = Leg(K1=K1, K2=K2)
    return Manifold(legs=bank, pump=Pump())


def balance(man: Manifold) -> tuple:
    """solve the network: (header pressure, pump flow, {leg: flow})"""
    man.solve()
    return man.dP, man.pump.w, {name: leg.w for name, leg in man.legs.items()}


if __name__ == "__main__":
    man = network({"coarse": (1.0, 0.5), "medium": (4.0, 1.0), "fine": (9.0, 2.0)})
    dP, w, split = balance(man)
    print(f"header dP = {dP:.9f}, pump flow = {w:.9f}")
    for name, wi in split.items():
        print(f"  {name:<7} w = {wi:.9f}")
    man.legs["tap"] = Leg(K1=36.0, K2=4.0)  # someone taps the header: one more leg
    dP, w, split = balance(man)
    print(f"with a tap: header dP = {dP:.9f}, pump flow = {w:.9f}")
