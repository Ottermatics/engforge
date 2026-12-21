"""Input points that change what the system is made of: slots filled, emptied and swapped by a
sweep, by hand or by a procedure, and collections that change behind the change hook."""

import logging
import unittest

from engforge.problem.graph import graph

import numpy as np

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.problem import options
from engforge.problem import compiled, drivers
from engforge.component_collections import ComponentDict
from engforge.problem import Scope, IllegalArgument
from engforge.properties import system_property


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
    """every declaration reaches through the slot"""

    part = Slot.define(Part)
    drive: float = field(default=5.0)
    feed = Signal.define("part.inp", "drive")
    xv = Solver.declare_var("part.x")
    bal = Solver.con_eq("part.resid", 0.0)


def two(policy="warn"):
    @forge
    class Two(System):
        """one unknown on the system, one unknown and an equation through an optional slot"""

        part = Slot.define(Part, none_ok=True)
        y: float = field(default=1.0)
        yv = Solver.declare_var("y")
        yeq = Solver.con_eq("yres", 0.0)
        xv = Solver.declare_var("part.x", on_missing=policy)
        bal = Solver.con_eq("part.resid", 0.0)

        @system_property
        def yres(self) -> float:
            return self.y - 4.0

    return Two


@forge
class Mid(Component):
    part = Slot.define(Part, none_ok=True)
    k: float = field(default=1.0)


@forge
class Top(System):
    mid = Slot.define(Mid, none_ok=True)


@forge
class Cell(Component):
    v: float = field(default=1.0)


@forge
class Cells(ComponentDict):
    component_type: type = field(default=Cell)


@forge
class Narrow(System):
    """looks at one member at a time"""

    cells = Slot.define_iterator(Cells, wide=False)

    @system_property
    def cur(self) -> float:
        return self.cells.current.v


@forge
class Wide(System):
    cells = Slot.define_iterator(Cells)
    cell = Slot.define(Cell)


@forge
class Tank(Component):
    h: float = field(default=0.0)
    rate: float = field(default=1.0)


@forge
class ChooseFill(System):
    """a procedure decides which tank is in the slot"""

    tank = Slot.define(Tank)
    size: float = field(default=1.0)
    filling = Time.integrate("tank.h", "tank.rate")

    @Solver.procedure
    def choose(self):
        self.tank = self.big if self.size > 5 else self.small


def narrow():
    cells = Cells()
    for key, v in (("p", 1.0), ("q", 2.0), ("t", 3.0)):
        cells[key] = Cell(v=v)
    return Narrow(cells=cells)


class Said:
    """collects what the problem log says at warning level or above"""

    def __enter__(self):
        self.records = []
        self.handler = logging.Handler(level=logging.WARNING)
        self.handler.emit = self.records.append
        logger = options.log.logger
        self.level = logger.level
        logger.setLevel(min(logger.level, logging.WARNING))
        logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logger = options.log.logger
        logger.removeHandler(self.handler)
        logger.setLevel(self.level)

    @property
    def text(self) -> str:
        return "\n".join(r.getMessage() for r in self.records)


class TestPoints(unittest.TestCase):
    def test_a_field_of_the_component_the_point_puts_in(self):
        a, b = Part(gain=2.0), Part(gain=3.0)
        s = Bench(part=a)
        df = s.solve(part=[a, b], **{"part.gain": [4.0, 5.0]}, revert=True)().dataframe
        self.assertEqual(df["part.gain"].tolist(), [4.0, 5.0, 4.0, 5.0])
        self.assertEqual((a.gain, b.gain), (2.0, 3.0))  # each got the value, and gave it back

    def test_a_slot_inside_a_slot_of_the_same_point(self):
        t = Top(mid=None)
        df = t.eval(mid=[Mid(part=None)], **{"mid.part": [Part(gain=7.0)]})().dataframe
        self.assertEqual(df["mid.part.gain"].tolist(), [7.0])

    def test_a_point_that_empties_a_slot_an_equation_reaches_through(self):
        a, b = Part(gain=2.0), Part(gain=3.0)
        s = two()(part=a)
        with Said() as said:
            res = s.solve(part=[a, None, b])()
        df = res.dataframe
        self.assertEqual([round(v, 6) for v in df["y"]], [4.0, 4.0, 4.0])
        self.assertAlmostEqual(df["part.x"].iloc[0], 3.0, places=5)
        self.assertTrue(np.isnan(df["part.x"].iloc[1]))
        self.assertAlmostEqual(df["part.x"].iloc[2], 2.0, places=5)
        self.assertEqual(said.text.count("'bal' reaches into an empty slot"), 1)

    def test_the_error_policy_holds_when_a_point_empties_the_slot(self):
        s = two("error")(part=Part())
        with self.assertRaises(IllegalArgument):
            s.solve(part=[None])()
        self.assertFalse(bool(graph.active))

    def test_a_member_field_swept_over_a_collection_seen_one_at_a_time(self):
        s = narrow()
        df = s.eval(**{"cells.v": [5.0, 6.0]})().dataframe
        self.assertEqual(df["cur"].tolist(), [5.0, 6.0, 5.0, 6.0, 5.0, 6.0])
        self.assertEqual([c.v for c in s.cells.data.values()], [1.0, 2.0, 3.0])

    def test_the_first_member_of_a_collection_seen_one_at_a_time_is_removed(self):
        s = narrow()
        self.assertEqual(s.eval()().dataframe["cur"].tolist(), [1.0, 2.0, 3.0])
        del s.cells["p"]
        self.assertEqual(s.cells.current.v, 2.0)
        self.assertEqual(s.eval()().dataframe["cur"].tolist(), [2.0, 3.0])

    def test_a_collection_set_to_one_at_a_time_after_a_verb(self):
        # the holder kept the collections it goes through one at a time from its first verb, and
        # `wide` is not a field: the second verb still saw every member in one row
        s = Wide(cells=Cells(), cell=Cell())
        for key, v in (("p", 1.0), ("q", 2.0)):
            s.cells[key] = Cell(v=v)
        self.assertEqual(len(s.eval()().dataframe), 1)
        s.cells.wide = False
        self.assertEqual(s.eval()().dataframe["cells.v"].tolist(), [1.0, 2.0])


class TestBuilds(unittest.TestCase):
    def test_solving_after_a_swap_by_hand(self):
        a, b = Part(gain=2.0), Part(gain=3.0)
        s = Bench(part=a)
        with Scope(s, {}, revert=False) as px:
            s.part = b
            drivers.solve_min(px)
        self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertEqual(a.x, 1.0)

    def test_a_build_that_fails_is_tried_again(self):
        s = Bench(part=Part())
        with Scope(s, {}) as px:
            s.part = Part()
            original = compiled.sys_solver_constraints
            compiled.sys_solver_constraints = lambda *a, **kw: 1 / 0
            try:
                with self.assertRaises(ZeroDivisionError):
                    compiled.compile(px)
            finally:
                compiled.sys_solver_constraints = original
            self.assertTrue(compiled.compile(px))  # the failed build did not count
            self.assertIs(px.root.plan.Xref["part.x"].comp, s.part)

    def test_a_member_added_behind_the_hook_in_a_point_that_also_swaps(self):
        s = Wide(cells=Cells(), cell=Cell())
        with Scope(s, {}, revert=False) as px:
            late = Cell(v=10.0)
            s.cells.data["n"] = late  # nothing sees this
            s.cell = Cell()  # and this rebuilds the problem
            compiled.compile(px)
            self.assertEqual(graph.holders(late), [s.cells])
            with Scope(s, {}) as inner:
                late.v = 55.0
            self.assertEqual(late.v, 10.0)  # the inner block answered for it

    def test_a_setting_of_a_collection_changed_behind_the_hook(self):
        s = Wide(cells=Cells(), cell=Cell())
        s.cells["p"] = Cell(v=1.0)
        with Scope(s, {}) as px:
            self.assertIn("cells.p.v", px.root.plan.all_system_references)
            s.cells.wide = False  # a setting that is structure: it reports itself
            compiled.compile(px)
            self.assertNotIn("cells.p.v", px.root.plan.all_system_references)
            self.assertIn("cells.v", px.root.plan.all_system_references)


class TestTransients(unittest.TestCase):
    def test_a_procedure_picks_the_component_a_transient_integrates(self):
        small, big = Tank(h=0.0, rate=1.0), Tank(h=5.0, rate=3.0)
        f = ChooseFill(tank=small)
        f.small, f.big = small, big
        res = f.simulate(dt=0.01, duration=1.0, size=[1.0, 7.0, 2.0])()
        ends = [(c.dataframe["tank.h"].iloc[0], c.dataframe["tank.h"].iloc[-1]) for c in res.cases]
        for (first, last), (want_first, want_last) in zip(ends, [(0, 1), (5, 8), (0, 1)]):
            self.assertAlmostEqual(first, want_first, places=6)
            self.assertAlmostEqual(last, want_last, places=6)
        self.assertEqual((small.h, big.h), (0.0, 5.0))

    def test_a_field_of_the_component_a_transient_point_puts_in(self):
        @forge
        class Fill(System):
            tank = Slot.define(Tank)
            filling = Time.integrate("tank.h", "tank.rate")

        first, second = Tank(), Tank(h=5.0, rate=3.0)
        f = Fill(tank=first)
        res = f.simulate(dt=0.01, duration=1.0, tank=[second], **{"tank.rate": [4.0]})()
        df = res.cases[0].dataframe
        self.assertAlmostEqual(df["tank.h"].iloc[0], 5.0, places=6)
        self.assertAlmostEqual(df["tank.h"].iloc[-1], 9.0, places=6)
        self.assertEqual((first.rate, second.rate), (1.0, 3.0))


if __name__ == "__main__":
    unittest.main()
