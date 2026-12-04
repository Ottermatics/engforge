"""Two coupled disciplines and the design around them — class 3, a fixed point between components

An aerodynamic model needs the structure's deflection and the structure needs the aerodynamic
load: a = 0.95 b + d, b = 0.95 a + 1. Neither can be evaluated alone. What are a and b when the
two agree? And which design input d puts the aerodynamic answer a on a target, with the two
disciplines kept consistent at every design the outer solve tries?

What changed from today's interface:
- The coupling is two signals and nothing else: no update code, no residual property for the
  loop, no copy of either discipline's value on the system. The engine iterates the signal loop
  to tolerance at every evaluation (the class-3 inner iterate), inside the outer solve.
- The aerodynamic model owns its design input d and declares it as the unknown; the system holds
  only the target and the equation `Solver.con_eq("A.a", "a_target")`.

Not ready yet:
- Both functions raise today as the verb's point opens, before any row: "IllegalArgument: signals
  and procedures do not settle: ['structure-....a_in', 'aero-....b_in'] still change after 10
  passes. A procedure must give the same result when it runs again from the same inputs." The
  loop closes by 0.9025 a round trip, so plain passes need ~230 to reach 1e-9; the engine allows
  10 and does not accelerate them; needs C1 (signal loops iterated to tolerance).
- Torn by hand today (an unknown on A.b_in and an equation A.b_in = B.b), the loop alone stops
  7e-7 from a = b = 20 (SLSQP on the squared residual); needs C2. The design solve torn that way
  (by hand, outside this file) reaches 1.4e-13.
"""

from engforge import System, Component, forge, field, Slot, Solver, Signal
from engforge.properties import system_property


@forge
class Aero(Component):
    """the aerodynamic answer, given the structure's"""

    b_in: float = field(default=0.0)  # the structure's answer, as it arrives
    d: float = field(default=1.0)  # the design input

    shape = Solver.declare_var("d", combos="size")

    @system_property
    def a(self) -> float:
        return 0.95 * self.b_in + self.d


@forge
class Structure(Component):
    """the structural answer, given the aerodynamic one"""

    a_in: float = field(default=0.0)  # the aerodynamic answer, as it arrives

    @system_property
    def b(self) -> float:
        return 0.95 * self.a_in + 1.0


@forge
class Coupled(System):
    """the two disciplines, each handing its answer to the other"""

    A: Aero = Slot.define(Aero)
    B: Structure = Slot.define(Structure)

    a_target: float = field(default=30.0)  # where the design should put the aerodynamic answer

    to_B = Signal.define("B.a_in", "A.a")
    to_A = Signal.define("A.b_in", "B.b")

    on_target = Solver.con_eq("A.a", "a_target", combos="size")


def coupled(**kw) -> Coupled:
    return Coupled(A=Aero(), B=Structure(), **kw)


def consistent() -> tuple:
    """the two disciplines in agreement at the design as built, no solver: (a, b)"""
    row = coupled().eval().dataframe.iloc[-1]
    return row["a.a"], row["b.b"]


def design_for(a_target: float) -> tuple:
    """the design input that puts the aerodynamic answer on the target: (d, a, b)"""
    row = coupled().solve(combos="size", a_target=a_target).dataframe.iloc[-1]
    return row["a.d"], row["a.a"], row["b.b"]


if __name__ == "__main__":
    a, b = consistent()
    print(f"consistent at d = 1: a = {a:.12f}, b = {b:.12f}")
    d, a, b = design_for(30.0)
    print(f"designed for a = 30: d = {d:.12f}, a = {a:.12f}, b = {b:.12f}")
