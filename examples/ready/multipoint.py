"""One rotor for several sites — class 5, multipoint design

A wind-turbine rotor is built once and sold to several sites. Each site has its own mean wind speed
and a share of the sales (its weight). What one rotor diameter earns the most over all of them? The
energy a rotor sells grows as d^2 v^3, its cost as d^3: each site alone would want a different
diameter, and the design that serves them all maximizes the weighted sum of what each site earns.

What changed from today's interface:
- The design is one problem with one unknown (`vars="d"`) and one objective (`obj="score"`,
  `kind="max"`), named at the call. Opened as a block, the solve lays out one `eval` per site; each
  evaluation of the design runs them all and sums the score read at the end of each (XI.9). Today
  that sum is a hand-written loop inside a property or a procedure, or scipy outside the model.
- A site is a component the rotor holds in a slot; an `eval` puts each site in the slot
  (`pb.eval(site=site)`), so the per-site score is written once, on the rotor, for one site.
- One site is the same program with a list of one (`best_diameter(rotor, [site])`).

Not ready yet:
- Today `rotor.solve(vars="d", obj="score", kind="max")` runs before the block is entered (Python
  evaluates the call first) and raises "AssertionError: bad input vars" (solveable.py:275): a verb
  takes no vars=/obj=/kind=, and the Result it returns is no context manager; needs XI.9 (nested
  problems).
"""

from engforge import System, Component, forge, field, Slot, Solver
from engforge.properties import system_property


@forge
class Site(Component):
    """where a rotor runs: its mean wind and its share of the sales"""

    v: float = field(default=8.0)  # mean wind speed, m/s
    weight: float = field(default=1.0)  # share of the rotors sold here


@forge
class Rotor(System):
    """the rotor: its diameter is the design; it earns at the site it is held at"""

    d: float = field(default=50.0)  # rotor diameter, m (the design)
    price: float = field(default=0.05)  # what the energy sells for, per unit
    c_power: float = field(default=0.4)  # power coefficient
    k_cost: float = field(default=0.0615)  # cost of the rotor per d^3

    site: Site = Slot.define(Site)

    # the design's bounds; naming "d" at the call makes it the unknown
    size = Solver.declare_var("d", combos="size")
    size.add_var_constraint(1.0, kind="min", combos="size")
    size.add_var_constraint(500.0, kind="max", combos="size")

    @system_property
    def energy(self) -> float:
        """what the rotor sells at its site, ~ swept area x wind power"""
        return self.price * self.c_power * self.d**2 * self.site.v**3

    @system_property
    def cost(self) -> float:
        return self.k_cost * self.d**3

    @system_property
    def score(self) -> float:
        """what this site's share of the rotors earns"""
        return self.site.weight * (self.energy - self.cost)


def rotor(**kw) -> Rotor:
    return Rotor(site=Site(), **kw)


def sites() -> list:
    """three sites: light, moderate and strong wind, with their shares of the sales"""
    return [Site(v=6.0, weight=0.5), Site(v=8.0, weight=0.3), Site(v=10.0, weight=0.2)]


def best_diameter(rot: Rotor, where: list) -> float:
    """the one diameter that earns the most over every site in `where`; kept on the rotor"""
    with rot.solve(vars="d", obj="score", kind="max") as pb:
        for site in where:
            pb.eval(site=site)
    return rot.d


if __name__ == "__main__":
    rot = rotor()
    d = best_diameter(rot, sites())
    print(f"three sites: d = {d:.9f} m")
    for site in sites():
        d1 = best_diameter(rotor(), [site])
        print(f"only the {site.v:.0f} m/s site: d = {d1:.9f} m")
