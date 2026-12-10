"""The change hook and the change log: a problem owns what it changed and puts back exactly that.
Every write is an event the problem graph routes to the open problems the object is part of."""

import math
import unittest

import attrs
import numpy as np

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge import configuration
from engforge.problem_graph import graph
from engforge.component_collections import ComponentDict, ComponentIterator
from engforge.problem_context import ProblemExec, IllegalArgument
from engforge.properties import system_property
from engforge.typing import Options
from engforge._testing_components import DynamicComponent


@forge
class Cell(Component):
    v: float = field(default=1.0)
    built: float = field(default=0.0)

    def __on_init__(self):
        self.built = 7.0  # a write the object makes to itself while it is built


@forge
class Cells(ComponentDict):
    component_type: type = field(default=Cell)


@forge
class CellList(ComponentIterator):
    component_type: type = field(default=Cell)


@forge
class Board(System):
    cell = Slot.define(Cell)
    cells = Slot.define_iterator(Cells)
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    mode = Options("low", "high")

    @system_property
    def s(self) -> float:
        return self.a + self.b


def board():
    return Board(cell=Cell(), cells=Cells())


@forge
class Holder(System):
    best: float = field(default=0.0)


@forge
class Outer(System):
    inner = Slot.define(Holder)


@forge
class SpinRig(System):
    comp = Slot.define(DynamicComponent)


@forge
class Still(System):
    """a transient in which nothing moves"""

    x: float = field(default=0.0)
    xi = Time.integrate("x", "dx")

    @system_property
    def dx(self) -> float:
        return 0.0


@forge
class Blows(System):
    """the rate turns NaN once x passes 0.05"""

    x: float = field(default=0.0)
    xi = Time.integrate("x", "dx")

    @system_property
    def dx(self) -> float:
        return math.nan if self.x > 0.05 else 1.0


def _lo_below_hi(instance, attribute, value):
    if value >= instance.hi:
        raise ValueError(f"lo {value} must be below hi {instance.hi}")


def _hi_above_lo(instance, attribute, value):
    if value <= instance.lo:
        raise ValueError(f"hi {value} must be above lo {instance.lo}")


@forge
class Span(System):
    """two fields that check each other on assignment"""

    lo: float = field(default=5.0, validator=_lo_below_hi, on_setattr=attrs.setters.validate)
    hi: float = field(default=10.0, validator=_hi_above_lo, on_setattr=attrs.setters.validate)


@forge(slots=True)
class Slotted(Component):
    v: float = field(default=1.0)


@forge
class SlotHost(System):
    part = Slot.define(Slotted)


@forge
class Counter(Component):
    """stamps what its own procedure computed"""

    k: float = field(default=2.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def work(self):
        self.out = self.k * 10.0


@forge
class CounterHost(System):
    part = Slot.define(Counter, none_ok=True)


@forge
class CounterRig(System):
    host = Slot.define(CounterHost)


@forge
class LeakyRig(System):
    """its procedure opens a problem on a part of it, in the opening pass, and never closes it"""

    host = Slot.define(CounterHost)
    LEFT = []

    @Solver.procedure(combos="leak")
    def open_one(self):
        if not LeakyRig.LEFT:
            inner = self.host.eval()
            inner.__enter__()
            LeakyRig.LEFT.append(inner)


@forge
class LeakyPoint(System):
    """its procedure opens a problem on a part of it at the point go = 1 and never closes it"""

    host = Slot.define(CounterHost)
    go: float = field(default=0.0)
    LEFT = []

    @Solver.procedure
    def open_one(self):
        if self.go == 1.0 and not LeakyPoint.LEFT:
            inner = self.host.eval()
            inner.__enter__()
            LeakyPoint.LEFT.append(inner)


@forge
class Interrupted(System):
    go: float = field(default=0.0)

    @Solver.procedure
    def stop(self):
        if self.go == 1.0:
            raise KeyboardInterrupt


@forge
class Tank(Component):
    h: float = field(default=0.0)
    rate: float = field(default=1.0)


@forge
class Fill(System):
    """dh/dt = rate, both on whatever tank is in the slot"""

    tank = Slot.define(Tank)
    filling = Time.integrate("tank.h", "tank.rate")


class TestChangeLog(unittest.TestCase):
    def test_a_refused_write_back_is_tried_again(self):
        s = Span()
        with ProblemExec(s, {}):
            s.lo = 8.0
            s.hi = 20.0
            s.lo = 15.0  # newest first, hi=10 is refused while lo is still 15
        self.assertEqual((s.lo, s.hi), (5.0, 10.0))

    def test_a_slotted_class_is_logged(self):
        h = SlotHost(part=Slotted())
        before = graph.stamp
        h.part.v = 1.0  # unchanged
        self.assertEqual(graph.stamp, before)
        with ProblemExec(h, {}):
            h.part.v = 9.0
        self.assertEqual(h.part.v, 1.0)

    def test_a_component_put_back_by_a_revert_runs_its_procedures(self):
        first = Counter(k=2.0)
        h = CounterHost(part=first)
        h.eval(part=[Counter(k=5.0), None])()  # the sweep ends on the empty slot, then reverts
        self.assertIs(h.part, first)
        self.assertEqual(first.out, 20.0)

    def test_an_open_context_cannot_be_entered_again(self):
        s = board()
        ctx = ProblemExec(s, {})
        with self.assertRaises(IllegalArgument):
            with ctx:
                s.a = 5.0
                with ctx:
                    pass
        self.assertEqual(s.a, 1.0)
        self.assertEqual((graph.open_problems, graph.membership), ([], {}))
        self.assertFalse(ProblemExec.cls_is_active())
        with ctx:  # one after the other is fine
            s.a = 6.0
        self.assertEqual(s.a, 1.0)

    def test_the_first_old_value_is_the_one_restored(self):
        s = board()
        with ProblemExec(s, {}):  # reverts by default
            s.a = 5.0
            s.a = 6.0
            s.cell.v = 9.0
        self.assertEqual((s.a, s.cell.v), (1.0, 1.0))

    def test_kept_changes_stay(self):
        s = board()
        with ProblemExec(s, {}, revert=False):
            s.a = 5.0
        self.assertEqual(s.a, 5.0)

    def test_inner_keeps_and_outer_reverts(self):
        s = board()
        with ProblemExec(s, {}) as px:
            s.a = 5.0
            with ProblemExec(s, {}, level_name="inner") as inner:
                s.b = 9.0
                inner.exit_with_state()
            self.assertEqual(s.b, 9.0)  # the inner block kept it
        self.assertEqual((s.a, s.b), (1.0, 2.0))  # and the outer one put both back

    def test_inner_reverts_and_outer_keeps(self):
        s = board()
        with ProblemExec(s, {}, revert=False) as px:
            s.a = 5.0
            with ProblemExec(s, {}, level_name="inner") as inner:
                s.a = 6.0
                s.b = 9.0
                inner.exit_and_revert()
            self.assertEqual((s.a, s.b), (5.0, 2.0))
        self.assertEqual((s.a, s.b), (5.0, 2.0))

    def test_a_reverted_slot_swap_restores_the_same_object(self):
        s = board()
        first = s.cell
        swapped = Cell(v=3.0)
        with ProblemExec(s, {}):
            s.cell = swapped
            swapped.v = 4.0
        self.assertIs(s.cell, first)
        self.assertEqual(swapped.v, 3.0)  # the write on the swapped-in component is undone too

    def test_nothing_is_logged_outside_a_problem(self):
        s = board()
        s.a = 5.0
        self.assertEqual((graph.open_problems, graph.membership), ([], {}))

    def test_a_failing_restore_does_not_stop_the_rest(self):
        s = board()
        s.__dict__["mode"] = "bogus"  # a value the field's own validator refuses
        with self.assertRaises(ValueError):
            with ProblemExec(s, {}):
                s.mode = "high"
                s.a = 5.0
        self.assertEqual(s.a, 1.0)  # restored although putting `mode` back raised
        self.assertFalse(graph.restoring)
        self.assertEqual(graph.open_problems, [])
        with ProblemExec(s, {}):  # and the next problem logs as usual
            s.b = 9.0
        self.assertEqual(s.b, 2.0)

    def test_a_block_left_open_is_closed_by_the_one_around_it(self):
        s, other = board(), board()
        with ProblemExec(s, {}):
            leaked = ProblemExec(other, {}, root=True)
            leaked.__enter__()  # never exited
            other.a = 5.0
        # a problem abandoned inside another (P1 review round 2): it never finished, so what it
        # changed is put back, as for a problem that raised (before: kept, owned by no problem)
        self.assertEqual(other.a, 1.0)
        self.assertEqual((graph.open_problems, graph.membership), ([], {}))
        self.assertFalse(ProblemExec.cls_is_active())
        leaked.__exit__(None, None, None)  # exiting it late does no harm
        self.assertFalse(ProblemExec.cls_is_active())

    def test_a_problem_left_open_in_a_point_is_named_by_the_next_point(self):
        # the verification round: the next point failed with "somethings wrong! change of comp!"
        LeakyPoint.LEFT.clear()
        rig = LeakyPoint(host=CounterHost(part=Counter()))
        with self.assertRaises(IllegalArgument) as ctx:
            rig.eval(go=[0.0, 1.0, 2.0])()
        self.assertIn("left open", str(ctx.exception))
        self.assertNotIn("somethings wrong", str(ctx.exception))
        self.assertFalse(ProblemExec.cls_is_active())
        LeakyPoint.LEFT.clear()

    def test_an_interrupt_is_not_a_failure_to_go_on_past(self):
        # the verification round: exit_on_failure=False went on past a KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            Interrupted().eval(go=[0.0, 1.0], exit_on_failure=False)()
        self.assertFalse(ProblemExec.cls_is_active())

    def test_a_problem_left_open_in_the_opening_pass_is_not_the_session_after(self):
        # found by the review's diagnosis: a root opened by a procedure before the problem around
        # it became the active root was stacked under it, and made active again when it closed
        LeakyRig.LEFT.clear()
        rig = LeakyRig(host=CounterHost(part=Counter()))
        rig.eval(combos="leak")()
        self.assertEqual(len(LeakyRig.LEFT), 1)
        self.assertFalse(ProblemExec.cls_is_active())
        self.assertEqual(ProblemExec.class_cache._root_stack, [])
        self.assertEqual((graph.open_problems, graph.membership), ([], {}))
        LeakyRig.LEFT.clear()

    def test_a_problem_left_open_on_a_part_lets_the_outer_put_back_its_refresh(self):
        rig = CounterRig(host=CounterHost(part=Counter(k=2.0)))
        part = rig.host.part
        with self.assertRaises(IllegalArgument):
            with rig.eval():
                self.assertEqual(part.out, 20.0)  # the pre phase ran the part's procedure
                inner = rig.host.eval()
                inner.__enter__()  # a problem on a part of the system, never closed
                part.k = 5.0
        # leaving the block refused to run the points (the inner is still open): an error, so every
        # field is back, and what the exact revert's refresh wrote again too (before: `out` stayed
        # 20.0, the refresh's write logged by none: the inner, whose logs were closed, was still
        # the innermost problem of the part)
        self.assertEqual((part.k, part.out), (2.0, 0.0))
        self.assertEqual((graph.open_problems, graph.membership), ([], {}))
        self.assertFalse(ProblemExec.cls_is_active())


class TestOwnership(unittest.TestCase):
    """a problem answers for the objects of its own system tree and for nothing else"""

    def test_an_object_outside_the_tree_is_not_put_back(self):
        s, other = board(), Holder()
        with ProblemExec(s, {}):
            s.a = 5.0
            other.best = 9.0
            made = Holder()
            made.best = 3.0
        self.assertEqual(s.a, 1.0)
        self.assertEqual((other.best, made.best), (9.0, 3.0))

    def test_a_problem_on_another_system_keeps_its_own_answer(self):
        s, other = board(), Holder()
        with ProblemExec(s, {}):
            with ProblemExec(other, {}, root=True, revert=False):
                other.best = 9.0
                s.a = 5.0  # a write to the outer problem's system from inside the inner block
            self.assertEqual(s.a, 5.0)
        self.assertEqual(other.best, 9.0)
        self.assertEqual(s.a, 1.0)

    def test_what_a_problem_on_a_part_keeps_is_undone_with_the_whole(self):
        o = Outer(inner=Holder())
        with ProblemExec(o, {}):
            with ProblemExec(o.inner, {}, root=True, revert=False):
                o.inner.best = 9.0
            self.assertEqual(o.inner.best, 9.0)
        self.assertEqual(o.inner.best, 0.0)

    def test_an_outer_revert_by_hand_leaves_an_inner_block_its_start(self):
        s = board()
        with ProblemExec(s, {}, revert=False):
            s.a = 5.0
            with ProblemExec(s, {}, level_name="inner") as px:
                px.revert_to_start()  # `px` is the root: back to where the root started
                self.assertEqual(s.a, 1.0)
                s.b = 9.0
                px.exit_and_revert()
            self.assertEqual((s.a, s.b), (5.0, 2.0))  # where the inner block started

    def test_revert_on_a_context_that_is_not_open_does_nothing(self):
        s = board()
        with ProblemExec(s, {}, revert=False):
            inner = ProblemExec(s, {}, level_name="inner", revert=False)
            with inner:
                s.a = 5.0
            inner.revert_to_start()  # closed
            ProblemExec(s, {}, level_name="never").revert_to_start()  # never entered
            self.assertEqual(s.a, 5.0)


class TestTransientBookkeeping(unittest.TestCase):
    def test_states_are_not_dynamics_parameters(self):
        builds = []
        original = DynamicComponent.create_dynamic_matricies

        def counting(self, **kw):
            builds.append(1)
            return original(self, **kw)

        DynamicComponent.create_dynamic_matricies = counting
        try:
            SpinRig(comp=DynamicComponent()).simulate(dt=0.01, endtime=0.5)()
        finally:
            DynamicComponent.create_dynamic_matricies = original
        self.assertLess(len(builds), 10)  # not once per rate evaluation

    def test_a_transient_at_rest_records_every_step(self):
        res = Still().simulate(dt=0.01, endtime=0.1)()
        self.assertGreater(len(res.dataframe), 10)

    def test_a_nan_rate_puts_the_state_back(self):
        b = Blows()
        with self.assertRaises(ValueError):
            b.simulate(dt=0.01, endtime=1.0, fail_revert=False)()
        self.assertEqual((b.x, b.time), (0.0, 0))
        self.assertEqual(graph.open_problems, [])


class TestChangeHook(unittest.TestCase):
    def test_a_component_that_moves_is_held_by_its_new_owner(self):
        one, two = board(), board()
        moved = one.cell
        one.cell = Cell()
        two.cell = moved
        self.assertEqual(graph.holders(moved), [two])
        with ProblemExec(two, {}):  # a problem on its new owner answers for it
            before = graph.version(two)
            moved.v = 9.0
            self.assertNotEqual(graph.version(two), before)
        self.assertEqual(moved.v, 1.0)

    def test_a_reverted_swap_puts_the_first_component_back_in_the_slot(self):
        s = board()
        first, new = s.cell, Cell()
        with ProblemExec(s, {}):
            s.cell = new
            self.assertEqual(graph.holders(new), [s])
        self.assertEqual((graph.holders(first), graph.holders(new)), ([s], []))

    def test_numpy_scalars_compare_by_value(self):
        s = board()
        s.a = np.float32(1.5)
        before = graph.stamp
        s.a = 1.5
        self.assertEqual(graph.stamp, before)

    def test_unchanged_writes_are_not_changes(self):
        s = board()
        before = graph.stamp
        s.a = 1.0
        s.cell = s.cell
        self.assertEqual(graph.stamp, before)
        s.a = 2.0
        self.assertEqual(graph.stamp, before + 1)

    def test_nan_to_nan_is_not_a_change(self):
        s = board()
        s.a = math.nan
        before = graph.stamp
        s.a = float("nan")
        self.assertEqual(graph.stamp, before)

    def test_a_write_below_a_holder_reaches_it_in_a_problem(self):
        s, other = board(), board()
        with ProblemExec(s, {}):
            before = graph.version(s)
            other.a = 3.0  # not in its reach
            self.assertEqual(graph.version(s), before)
            s.cell.v = 2.0
            self.assertNotEqual(graph.version(s), before)

    def test_a_swapped_in_component_is_held_by_its_slot(self):
        s = board()
        new = Cell()
        self.assertEqual(graph.holders(new), [])
        structure = graph.structure
        s.cell = new
        self.assertEqual(graph.holders(new), [s])
        self.assertEqual(graph.structure, structure + 1)
        s.cell = new  # the same component again is not a structure change
        self.assertEqual(graph.structure, structure + 1)

    def test_a_collection_member_is_held_by_its_collection(self):
        s = board()
        member = Cell()
        structure = graph.structure
        s.cells["m"] = member
        self.assertEqual(graph.holders(member), [s.cells])
        self.assertGreater(graph.structure, structure)
        with ProblemExec(s, {}):
            before = graph.version(s)
            member.v = 5.0
            self.assertNotEqual(graph.version(s), before)

    def test_a_field_with_its_own_hook_is_still_tracked(self):
        s = board()
        before = graph.stamp
        s.mode = "high"
        self.assertEqual(graph.stamp, before + 1)
        with self.assertRaises(ValueError):
            s.mode = "sideways"  # its own validation still runs first
        with ProblemExec(s, {}):
            s.mode = "low"
        self.assertEqual(s.mode, "high")

    def test_what_an_object_writes_while_built_is_not_undone(self):
        s = board()
        with ProblemExec(s, {}):
            made = Board(cell=Cell(), cells=Cells())
        self.assertEqual(made.cell.built, 7.0)
        self.assertEqual(graph.holders(made.cell), [made])


class TestStructure(unittest.TestCase):
    """a problem builds its references once, and again only when the structure changed"""

    def test_a_problem_follows_a_swapped_component(self):
        s = board()
        with ProblemExec(s, {}) as px:
            new = Cell(v=5.0)
            s.cell = new
            self.assertTrue(px.compile())
            ref = px.sesh.all_comps_and_vars["cell.v"]
            self.assertIs(ref.comp, new)
            self.assertEqual(ref.value(), 5.0)

    def test_the_same_structure_is_not_rebuilt(self):
        s = board()
        with ProblemExec(s, {}) as px:
            s.a = 5.0
            s.cell = s.cell  # the same component again: not a structure change
            self.assertFalse(px.compile())
            s.cell = Cell()
            self.assertTrue(px.compile())
            self.assertFalse(px.compile())

    def test_an_append_is_a_structure_change(self):
        cells = CellList()
        before = graph.structure
        member = Cell()
        cells.append(member)
        self.assertGreater(graph.structure, before)
        self.assertEqual(graph.holders(member), [cells])
        self.assertIsNone(cells.current_item)

    def test_a_collection_takes_its_own_type_only(self):
        with self.assertRaises(AssertionError):
            CellList().append("not a component")
        with self.assertRaises(AssertionError):
            Cells()["k"] = "not a component"

    def test_a_member_put_in_the_container_itself_is_found_at_once(self):
        s = board()
        with ProblemExec(s, {}) as px:
            before = graph.structure
            member = Cell()
            s.cells.data["m"] = member  # the container reports the change itself
            self.assertGreater(graph.structure, before)
            self.assertEqual(graph.holders(member), [s.cells])
            self.assertIn(graph.uid(member), px._scope)  # the problem answers for it at once
            member.v = 4.0
            px.compile()
            self.assertIn("cells.m.v", px.sesh.all_comps_and_vars)
        self.assertEqual(member.v, 1.0)
        self.assertNotIn("m", s.cells)  # the membership is put back too

    def test_the_active_item_of_a_collection_is_structure(self):
        s = board()
        s.cells["m"] = Cell()
        before = graph.structure
        s.cells.current_item = "m"
        self.assertEqual(graph.structure, before + 1)

    def test_a_transient_integrates_the_component_a_sweep_put_in(self):
        f = Fill(tank=Tank())
        res = f.simulate(dt=0.01, endtime=1.0, tank=[Tank(rate=1.0), Tank(rate=3.0)])()
        ends = [float(case.dataframe["tank.h"].iloc[-1]) for case in res.cases]
        self.assertAlmostEqual(ends[0], 1.0, places=6)
        self.assertAlmostEqual(ends[1], 3.0, places=6)


class TestScopes(unittest.TestCase):
    """the change logs of an open problem, opened and closed by hand"""

    def test_close_with_revert_and_with_keep(self):
        s = board()
        with ProblemExec(s, {}, revert=False) as px:
            outer = configuration.scope_open(px)
            s.a = 5.0
            inner = configuration.scope_open(px)
            s.a = 6.0
            s.b = 9.0
            configuration.scope_close(inner)  # keep: the outer log takes b, and keeps its own a
            self.assertEqual({name for (_o, name, _old) in outer.values()}, {"a", "b"})
            configuration.scope_close(outer, revert=True)
            self.assertEqual((s.a, s.b), (1.0, 2.0))
        self.assertEqual(graph.open_problems, [])

    def test_revert_keeps_the_log_open(self):
        s = board()
        with ProblemExec(s, {}, revert=False) as px:
            log = configuration.scope_open(px)
            try:
                s.a = 5.0
                configuration.scope_revert(log)
                self.assertEqual(s.a, 1.0)
                s.a = 8.0  # still logged after a revert
                configuration.scope_revert(log)
                self.assertEqual(s.a, 1.0)
            finally:
                configuration.scope_close(log)


if __name__ == "__main__":
    unittest.main()
