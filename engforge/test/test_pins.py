"""Behavior pinned across the 1.0 core rework: results that must not move, and the defects found.

A defect test states the correct behavior and is marked ``expectedFailure`` until it is fixed.
"""

import math
import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.typing import Options
from engforge._testing_components import DynamicComponent


@forge
class Follower(System):
    """h' = q - 2 - h/2, with q solved at every step from q = 2 + h."""

    h: float = field(default=1.0)
    q: float = field(default=3.0)
    hi = Time.integrate("h", "dh")
    qv = Solver.declare_var("q")
    track = Solver.con_eq("err", 0.0)

    @system_property
    def dh(self) -> float:
        return self.q - 2.0 - 0.5 * self.h

    @system_property
    def err(self) -> float:
        return self.q - (2.0 + self.h)


@forge
class NoRoot(System):
    """x^2 + 1 = 0 has no real root."""

    x: float = field(default=0.5)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        return self.x**2 + 1.0


@forge
class Gauge(Component):
    offset: float = field(default=0.0)


@forge
class DynRig(System):
    comp = Slot.define(DynamicComponent)
    gauge = Slot.define(Gauge)


@forge
class Part(Component):
    gain: float = field(default=2.0)
    inp: float = field(default=0.0)
    x: float = field(default=1.0)

    @system_property
    def resid(self) -> float:
        return self.x * self.gain - 6.0


@forge
class Bench(System):
    """every declaration reaches through the `part` slot"""

    part = Slot.define(Part)
    drive: float = field(default=5.0)
    feed = Signal.define("part.inp", "drive")
    xv = Solver.declare_var("part.x")
    bal = Solver.con_eq("part.resid", 0.0)


@forge
class Leaf(Component):
    k: float = field(default=1.0)


@forge
class Leaves(ComponentDict):
    component_type: type = field(default=Leaf)


@forge
class Tree(System):
    leaf = Slot.define(Leaf)
    leaves = Slot.define_iterator(Leaves)

    @system_property(cache=True, save=False, reads=["leaf.k", "leaves.k"])  # (a sum: stated)
    def total(self):
        return self.leaf.k + sum(m.k for m in self.leaves.data.values())


@forge
class Switch(System):
    mode = Options("low", "high")

    @system_property(cache=True, save=False)
    def level(self):
        return 1.0 if self.mode == "low" else 2.0


@forge
class Probe(Component):
    inp: float = field(default=0.0)

    @system_property
    def miss(self) -> float:
        return (self.inp - 3.0) ** 2


@forge
class Feed(System):
    """minimize (probe.inp - 3)^2 where a signal copies x to probe.inp"""

    probe = Slot.define(Probe)
    x: float = field(default=1.0)
    feed = Signal.define("probe.inp", "x")
    xv = Solver.declare_var("x")
    obj = Solver.objective("probe.miss", combos="default", kind="min")


def x_end(**inputs):
    """comp.x at t = 5 for each point of a swept DynRig transient"""
    rig = DynRig(comp=DynamicComponent(), gauge=Gauge())
    res = rig.simulate(dt=0.01, endtime=5.0, **inputs)()
    return [float(case.dataframe["comp.x"].iloc[-1]) for case in res.cases]


class TestPinned(unittest.TestCase):
    def test_transient_with_a_solve_at_every_step(self):
        f = Follower()
        res = f.simulate(dt=0.05, endtime=1.0, run_solver=True)()
        df = res.dataframe
        self.assertEqual(len(res.cases), 1)
        self.assertEqual(len(df), 21)  # a row every 0.05 (S4: until then, one per rate evaluation)
        # with q = 2 + h solved at every step, h' = h / 2: h(1) = e^0.5. Until P3 the solve of a
        # step was applied one rate evaluation late and this row read 1.645810 and 3.645936.
        self.assertAlmostEqual(df["h"].iloc[-1], math.exp(0.5), places=8)
        self.assertAlmostEqual(df["q"].iloc[-1], 2.0 + math.exp(0.5), places=8)
        # the system is put back, fields and clock
        self.assertEqual((f.h, f.q, f.time), (1.0, 3.0, 0))

    def test_transient_without_the_solve(self):
        f = Follower()
        res = f.simulate(dt=0.05, endtime=1.0)()
        self.assertAlmostEqual(res.dataframe["h"].iloc[-1], 1.393469, places=5)
        self.assertEqual(res.dataframe["q"].iloc[-1], 3.0)

    def test_failed_solve_records_its_row_and_puts_the_system_back(self):
        n = NoRoot()
        res = n.solve()()
        out = res["output"][0]
        self.assertFalse(out["success"])
        row = res.dataframe.iloc[0]
        self.assertEqual(row["x"], out["Xans"]["x"])  # the failed answer is on record
        self.assertFalse(row["converged"])
        self.assertEqual(n.x, 0.5)

    def test_dynamic_parameter_sweep(self):
        lo, hi = x_end(**{"comp.K": [10.0, 400.0]})
        self.assertAlmostEqual(lo, 0.495631, places=5)
        self.assertAlmostEqual(hi, 0.081444, places=5)


@forge
class Shelf(System):
    part = Slot.define(Part, none_ok=True)

    @system_property
    def gain(self) -> float:
        return self.part.gain if self.part is not None else -1.0


class TestDefects(unittest.TestCase):
    def test_a_sweep_fills_an_empty_slot(self):
        # found in the P1 review: an empty slot had no reference, so the point's component was
        # dropped with a warning and its row carried the empty-slot numbers
        s = Shelf(part=None)
        df = s.eval(part=[Part(gain=5.0), Part(gain=7.0)])().dataframe
        self.assertEqual(df["gain"].tolist(), [5.0, 7.0])
        df = Shelf(part=Part()).eval(part=[None, Part(gain=7.0)])().dataframe
        self.assertEqual(df["gain"].tolist(), [-1.0, 7.0])

    def test_declarations_follow_a_swapped_slot(self):
        a, b = Part(gain=2.0), Part(gain=3.0)
        bench = Bench(part=a)
        res = bench.solve(part=[a, b])()
        self.assertAlmostEqual(a.x, 3.0, places=5)
        self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertEqual(b.inp, 5.0)
        self.assertEqual(len(res.dataframe), 2)

    def test_swapped_in_component_invalidates_its_owner(self):
        t = Tree(leaf=Leaf(), leaves=Leaves())
        new = Leaf(k=5.0)
        t.leaf = new
        self.assertEqual(t.total, 5.0)
        new.k = 50.0
        self.assertEqual(t.total, 50.0)

    def test_collection_member_invalidates_its_owner(self):
        t = Tree(leaf=Leaf(), leaves=Leaves())
        member = Leaf(k=3.0)
        t.leaves["m"] = member
        self.assertEqual(t.total, 4.0)
        member.k = 30.0
        self.assertEqual(t.total, 31.0)

    def test_options_field_invalidates_caches(self):
        s = Switch()
        self.assertEqual(s.level, 1.0)
        s.mode = "high"
        self.assertEqual(s.level, 2.0)

    def test_dynamic_parameter_followed_by_another_input(self):
        lo, hi = x_end(**{"comp.K,gauge.offset": [(10.0, 1.0), (400.0, 2.0)]})
        self.assertAlmostEqual(lo, 0.495631, places=5)
        self.assertAlmostEqual(hi, 0.081444, places=5)

    def test_recorded_row_is_the_answer(self):
        f = Feed(probe=Probe())
        res = f.solve()()
        row = res.dataframe.iloc[-1]
        self.assertEqual(row["probe.inp"], row["x"])
        self.assertEqual(f.probe.inp, f.x)


if __name__ == "__main__":
    unittest.main()
