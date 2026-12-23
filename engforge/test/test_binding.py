"""Binding (S3): a dotted key resolved through the graph's edges (`graph.resolve_key`), and one
Ref per (object, attribute) kept by the graph only while an open problem holds the object
(`graph.ref`, `graph._refs`)."""

import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal
from engforge.component_collections import ComponentDict, ComponentIterator
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph, split_targets, SchemaError
from engforge.properties import system_property


@forge
class Leaf(Component):
    heat: float = field(default=1.0)

    @system_property
    def double(self) -> float:
        return 2.0 * self.heat


@forge
class Leaves(ComponentDict):
    component_type: type = field(default=Leaf)


@forge
class Row(ComponentIterator):
    component_type: type = field(default=Leaf)


@forge
class Branch(Component):
    leaf: Leaf = Slot.define(Leaf)
    k: float = field(default=2.0)


@forge
class Tree(System):
    trunk: Branch = Slot.define(Branch)
    spare: Branch = Slot.define(Branch, none_ok=True, default_ok=False)
    leaves: Leaves = Slot.define_iterator(Leaves, wide=True)
    row: Row = Slot.define_iterator(Row, wide=True)
    x: float = field(default=0.0)


def tree():
    leaves = Leaves()
    leaves["a"] = Leaf(heat=3.0)
    leaves["b.c"] = Leaf(heat=4.0)  # a key with a dot in it
    row = Row()
    row.extend([Leaf(heat=5.0), Leaf(heat=6.0)])
    return Tree(trunk=Branch(leaf=Leaf()), leaves=leaves, row=row)


class TestResolveKey(unittest.TestCase):
    def test_a_key_through_slots_and_members(self):
        t = tree()
        self.assertEqual(graph.resolve_key(t, "x"), (t, "x"))
        self.assertEqual(graph.resolve_key(t, "trunk.k"), (t.trunk, "k"))
        self.assertEqual(graph.resolve_key(t, "trunk.leaf.heat"), (t.trunk.leaf, "heat"))
        self.assertEqual(graph.resolve_key(t, "trunk.leaf.double"), (t.trunk.leaf, "double"))
        self.assertEqual(graph.resolve_key(t, "trunk.leaf"), (t.trunk, "leaf"))  # the slot
        self.assertEqual(graph.resolve_key(t, "leaves.a.heat"), (t.leaves["a"], "heat"))
        self.assertEqual(graph.resolve_key(t, "leaves.b.c.heat"), (t.leaves["b.c"], "heat"))
        self.assertEqual(graph.resolve_key(t, "row.leaf.1.heat"), (t.row[1], "heat"))

    def test_a_key_that_names_nothing(self):
        t = tree()
        for key in ("nope", "trunk.nope", "spare.k", "leaves.zz.heat", "row.leaf.7.heat", "trunk.leaf.heat.x"):
            with self.subTest(key=key):
                self.assertIsNone(graph.resolve_key(t, key))

    def test_the_same_names_as_a_row(self):
        """every key the problem's rows use resolves to the object and name its Ref points at"""
        t = tree()
        with Scope(t, {}, root=True) as pb:
            refs = pb.plan.all_system_references
        self.assertTrue(refs)
        for key, ref in refs.items():
            with self.subTest(key=key):
                found = graph.resolve_key(t, key)
                self.assertIsNotNone(found)
                self.assertIs(found[0], ref.comp)
                self.assertEqual(found[1], ref.key)

    def test_it_follows_a_slot_written_since(self):
        t = tree()
        new = Branch(leaf=Leaf(heat=9.0))
        t.trunk = new
        self.assertEqual(graph.resolve_key(t, "trunk.leaf.heat"), (new.leaf, "heat"))


class TestRefs(unittest.TestCase):
    def test_one_ref_per_attribute_while_a_problem_holds_the_object(self):
        t = tree()
        with Scope(t, {}, root=True):
            r1 = graph.ref(t.trunk, "k")
            self.assertIs(graph.ref(t.trunk, "k"), r1)
            self.assertIs(graph._refs[graph.uid(t.trunk)]["k"], r1)
            r1.set_value(5.0)
            self.assertEqual(t.trunk.k, 5.0)
            prop = graph.ref(t.trunk.leaf, "double")
            self.assertFalse(prop.allow_set)
            self.assertEqual(prop.value(), 2.0)
        self.assertNotIn(graph.uid(t.trunk), graph._refs)  # gone with the last problem
        self.assertEqual(t.trunk.k, 2.0)  # (and the write was put back)

    def test_outside_a_problem_a_ref_is_kept_nowhere(self):
        t = tree()
        r1, r2 = graph.ref(t.trunk, "k"), graph.ref(t.trunk, "k")
        self.assertIsNot(r1, r2)
        self.assertNotIn(graph.uid(t.trunk), graph._refs)

    def test_nested_problems_share_the_refs_until_the_last_closes(self):
        t = tree()
        with Scope(t, {}, root=True):
            outer = graph.ref(t.trunk, "k")
            with Scope(t, {}, root=True):  # a problem inside it on the same system
                self.assertIs(graph.ref(t.trunk, "k"), outer)
            self.assertIs(graph._refs[graph.uid(t.trunk)]["k"], outer)
        self.assertNotIn(graph.uid(t.trunk), graph._refs)

    def test_a_name_that_is_nothing_raises(self):
        t = tree()
        with self.assertRaises(KeyError):
            graph.ref(t, "nope")

    def test_a_copy_does_not_carry_the_original_s_refs(self):
        import copy

        t = tree()
        with Scope(t, {}, root=True):
            mine = graph.ref(t, "x")
            twin = copy.copy(t)
            theirs = graph.ref(twin, "x")
            self.assertIsNot(theirs, mine)
            self.assertIs(theirs.comp, twin)
        self.assertNotIn(graph.uid(twin), graph._refs)

    def test_refs_for_the_objects_a_problem_holds_only(self):
        """10,000 objects, a problem on a system of a few: references on those few only"""
        crowd = [Leaf(heat=float(i)) for i in range(10_000)]
        t = tree()
        with Scope(t, {}, root=True) as pb:
            for u, obj in pb._scope.items():
                for name in graph.schema(type(obj)).fields:
                    graph.ref(obj, name)
            holding = [o for o in crowd if o.__dict__.get("_uid") in graph._refs]
            self.assertEqual(holding, [])
            self.assertTrue(all(u in graph._refs for u in pb._scope))
        self.assertTrue(all(graph.uid(o) not in graph._refs for o in [t, t.trunk, t.trunk.leaf]))



class TestBind(unittest.TestCase):
    def test_no_object_keeps_references_after_a_verb(self):
        from engforge.test.test_verbs import Plant, Sizer, Tank

        p, t = Plant(sizer=Sizer()), Tank()
        p.solve(combos="outer")()
        t.simulate(dt=0.1, duration=0.5)()
        p.eval(d=[1.0, 2.0])()
        for root in (p, t):
            for _, obj in graph.walk(root):
                self.assertNotIn(graph.uid(obj), graph._refs, obj)
        self.assertEqual(graph.membership, {})

    def test_problems_inside_an_open_one_share_its_references(self):
        """a problem on the same root, arrangement and options as an open one takes its references
        (bound once, kept on the root); a binding made inside an open problem takes the one
        reference per attribute it holds"""
        from engforge.binding import bind

        t = tree()
        with Scope(t, {}, root=True) as outer:
            first = bind(t).records
            with Scope(t, {}, root=True) as inner:
                for key, ref in inner.root.plan._all_refs["attributes"].items():
                    self.assertIs(outer.root.plan._all_refs["attributes"][key], ref, key)
            self.assertIs(bind(t).records["attributes"]["trunk.k"], first["attributes"]["trunk.k"])

    def test_a_copy_made_in_a_problem_writes_itself_not_the_original(self):
        import copy
        from engforge.binding import bind_records

        t = tree()
        with Scope(t, {}, root=True):
            graph.ref(t.trunk, "k")
            twin = copy.deepcopy(t)
        bind_records(twin)["attributes"]["trunk.k"].set_value(9.0)
        self.assertEqual((twin.trunk.k, t.trunk.k), (9.0, 2.0))

    def test_drawing_asks_no_component_for_its_references(self):
        from engforge.binding import bind

        calls = []

        @forge
        class Counting(Leaf):
            def internal_references(self, recache=False, numeric_only=False):
                calls.append(1)
                return super().internal_references(recache, numeric_only)

        t = tree()
        t.trunk.leaf = Counting()
        bind(t, records=False)
        self.assertEqual(calls, [])
        bind(t)
        self.assertEqual(len(calls), 2)  # the records and the numbers


@forge
class Pipe(Component):
    """a leg: its flow makes its loss equal the header pressure"""

    K: float = field(default=1.0)
    w: float = field(default=1.0)
    dP: float = field(default=4.0)
    flow = Solver.declare_var("w")
    flow.add_var_constraint(0.0, "min")
    loss = Solver.con_eq("drop", "dP")

    @system_property
    def drop(self) -> float:
        return self.K * self.w**2


@forge
class Pipes(ComponentDict):
    component_type: type = field(default=Pipe)


@forge
class Header(System):
    pipes: Pipes = Slot.define_iterator(Pipes, wide=True)
    spare: Pipe = Slot.define(Pipe, none_ok=True, default_ok=False)
    dP: float = field(default=4.0)
    feed = Signal.define("pipes.dP", "dP")


def header(**pipes):
    bank = Pipes()
    for name, K in pipes.items():
        bank[name] = Pipe(K=K)
    return Header(pipes=bank)


class TestMembersDeclare(unittest.TestCase):
    """C4: the members of a wide collection bring their own unknowns, equations, limits and
    objectives, under their path (``pipes.a.w``), like any held component"""

    def test_each_member_solves_its_own_unknown(self):
        h = header(a=1.0, b=4.0, c=16.0)
        res = h.solve()()
        out = res["output"][0]
        self.assertTrue(out["success"])
        self.assertEqual(set(out["Xans"]), {"pipes.a.w", "pipes.b.w", "pipes.c.w"})
        for name, K in (("a", 1.0), ("b", 4.0), ("c", 16.0)):
            self.assertAlmostEqual(h.pipes[name].w, (4.0 / K) ** 0.5, places=6)

    def test_a_member_added_adds_its_unknown(self):
        h = header(a=1.0)
        h.solve()()
        h.pipes["d"] = Pipe(K=0.25)
        out = h.solve()()["output"][0]
        self.assertEqual(set(out["Xans"]), {"pipes.a.w", "pipes.d.w"})
        self.assertAlmostEqual(h.pipes["d"].w, 4.0, places=6)

    def test_a_member_also_held_in_a_slot_joins_once(self):
        h = header(a=1.0, b=4.0)
        h.spare = h.pipes["b"]  # the same pipe, held twice
        out = h.solve()()["output"][0]
        self.assertEqual(set(out["Xans"]), {"pipes.a.w", "spare.w"})
        self.assertAlmostEqual(h.pipes["b"].w, 1.0, places=6)

    def test_a_one_at_a_time_collection_keeps_its_members_out(self):
        h = header(a=1.0, b=4.0)
        h.pipes.wide = False  # (until a problem's own iter= replaces this mode, step I4)
        with Scope(h, {}, root=True) as pb:
            self.assertEqual(sorted(pb.plan.Xref), [])



@forge
class Valve(Component):
    """x = 3, declared on itself"""

    x: float = field(default=0.0)
    xv = Solver.declare_var("x")
    xr = Solver.con_eq("xres", 0.0)

    @system_property
    def xres(self) -> float:
        return self.x - 3.0


@forge
class Seg(Component):
    """holds a valve; y**2 = target, with y computed by its own procedure from x"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    target: float = field(default=9.0)
    valve: Valve = Slot.define(Valve, none_ok=True, default_ok=False)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(0.0, "min")
    xv.add_var_constraint(10.0, "max")
    eq = Solver.con_eq("y", "target")

    @Solver.procedure
    def square(self):
        self.y = self.x**2


@forge
class Segs(ComponentDict):
    component_type: type = field(default=Seg)


@forge
class Hose(System):
    lone: Seg = Slot.define(Seg, none_ok=True, default_ok=False)
    segs: Segs = Slot.define_iterator(Segs, wide=True)


class TestMembersAreComponents(unittest.TestCase):
    """a member of a wide collection is part of a problem like a component a slot holds: what it
    holds, its procedures and its dynamics too (the S3 review found each missing)"""

    def hose(self):
        segs = Segs()
        segs["s"] = Seg(valve=Valve())
        return Hose(lone=Seg(valve=Valve()), segs=segs)

    def test_what_a_member_holds_declares(self):
        h = self.hose()
        out = h.solve()()["output"][0]
        self.assertTrue(out["success"])
        self.assertEqual(
            set(out["Xans"]), {"lone.x", "lone.valve.x", "segs.s.x", "segs.s.valve.x"}
        )
        self.assertAlmostEqual(h.segs["s"].valve.x, 3.0, places=6)
        self.assertAlmostEqual(h.lone.valve.x, 3.0, places=6)

    def test_a_member_s_procedures_run(self):
        # its equation reads what its procedure computes: as a member it solves as in a slot
        h = self.hose()
        h.solve()()
        self.assertAlmostEqual(h.segs["s"].x, 3.0, places=6)
        self.assertAlmostEqual(h.lone.x, 3.0, places=6)

    def test_what_a_member_holds_is_in_the_row(self):
        df = self.hose().eval()().dataframe
        for col in ("segs.s.x", "segs.s.valve.x", "segs.s.valve.xres", "lone.valve.x"):
            self.assertIn(col, df.columns)

    def test_an_input_by_a_member_s_key_is_written_to_that_member(self):
        # the S3 review: the key was a column and a vars= path, but refused as an input
        h = self.hose()
        df = h.eval(**{"segs.s.x,segs.s.valve.x": [(2.0, 5.0), (4.0, 6.0)]})().dataframe
        self.assertEqual(df["segs.s.x"].tolist(), [2.0, 4.0])
        self.assertEqual(df["segs.s.valve.x"].tolist(), [5.0, 6.0])
        self.assertEqual(df["segs.s.y"].tolist(), [4.0, 16.0])  # its procedure ran at each
        self.assertEqual((h.segs["s"].x, h.segs["s"].valve.x), (1.0, 0.0))  # put back

    def test_an_input_through_a_collection_to_every_member_is_refused(self):
        # it was accepted, and not written (a logged warning only)
        with self.assertRaises(IllegalArgument) as ctx:
            self.hose().eval(**{"segs.x": [2.0]})()
        self.assertIn("every member", str(ctx.exception))

    def test_an_input_through_a_narrow_collection_to_every_member_is_refused(self):
        # the S4 review: through the member a narrow collection shows into a wide collection
        # (cells.segs.x), it was accepted and written nowhere
        @forge
        class Cell(Component):
            segs: Segs = Slot.define_iterator(Segs, wide=True)

        @forge
        class Cells(ComponentDict):
            component_type: type = field(default=Cell)

        @forge
        class Grid(System):
            cells: Cells = Slot.define_iterator(Cells, wide=False)

        try:
            segs = Segs()
            segs["s"] = Seg()
            cells = Cells()
            cells["c"] = Cell(segs=segs)
            with self.assertRaises(IllegalArgument) as ctx:
                Grid(cells=cells).eval(**{"cells.segs.x": [2.0]})()
            self.assertIn("every member", str(ctx.exception))
        finally:
            for cls in (Cell, Cells, Grid):
                graph.forget(cls)

    def test_a_component_for_a_member_s_slot_is_an_input(self):
        # the S4 review: the key was accepted and the component refused as a bad value
        h = self.hose()
        h.segs["e"] = Seg()  # its valve slot is empty
        df = h.eval(**{"segs.e.valve": Valve(x=7.0)})().dataframe
        self.assertEqual(df["segs.e.valve.x"].tolist(), [7.0])
        self.assertIsNone(h.segs["e"].valve)  # put back

    def test_a_refused_input_names_what_the_member_lacks(self):
        # the S4 review: an empty slot of a member and a member that is not there were reported
        # as "Seg has no slot 'e'" and "Seg has no slot 'zz'"
        h = self.hose()
        h.segs["e"] = Seg()  # its valve slot is empty
        for key, said in (
            ("segs.e.valve.x", "the slot 'valve' of 'segs.e' is empty"),
            ("segs.zz.x", "the member 'zz' of 'segs' is not there"),
            # no object of the classes can have these: the classes say why
            ("segs.nope", "Seg has no field, property or slot 'nope'"),
            ("segs.e.valve.nope", "Valve has no field, property or slot 'nope'"),
        ):
            with self.subTest(key=key):
                with self.assertRaises(IllegalArgument) as ctx:
                    h.eval(**{key: 3.0})
                self.assertIn(said, str(ctx.exception))
        with self.assertRaises(IllegalArgument) as ctx:  # a key with a dot (a ComponentIterator's)
            tree().eval(**{"row.leaf.7.heat": 3.0})
        self.assertIn("the member 'leaf.7' of 'row' is not there", str(ctx.exception))

    def test_a_problem_s_references_are_one_walk(self):
        from engforge.binding import bind
        from unittest import mock

        h = self.hose()
        with mock.patch.object(graph, "walk", wraps=graph.walk) as walk:
            bind(h, {})
        self.assertEqual(walk.call_count, 1)

    def test_a_member_named_like_its_collection_s_slot_is_refused_by_name(self):
        @forge
        class SpareSegs(ComponentDict):
            component_type: type = field(default=Seg)
            spare: Seg = Slot.define(Seg, none_ok=True, default_ok=False)

        @forge
        class Rig(System):
            segs: SpareSegs = Slot.define_iterator(SpareSegs, wide=True)

        try:
            segs = SpareSegs()
            segs["spare"] = Seg()
            segs.spare = Seg(target=4.0)
            with self.assertRaises(IllegalArgument) as ctx:
                Rig(segs=segs).eval()()
            msg = str(ctx.exception)
            self.assertIn("'segs.spare'", msg)
            self.assertIn("slot", msg)
            self.assertIn("member", msg)
            self.assertNotIn(" at 0x", msg)
        finally:
            graph.forget(SpareSegs)
            graph.forget(Rig)

    def test_a_member_keyed_like_a_member_s_slot_is_refused_by_how_each_is_held(self):
        # the S4 review: the member keyed 's.valve' was called "its member 'valve'"
        segs = Segs()
        segs["s"] = Seg(valve=Valve())
        segs["s.valve"] = Seg()
        with self.assertRaises(IllegalArgument) as ctx:
            Hose(segs=segs).eval()()
        msg = str(ctx.exception)
        self.assertIn("the slot 'valve' of 'segs.s' (a Valve)", msg)
        self.assertIn("the member 's.valve' of 'segs' (a Seg)", msg)

    def test_an_empty_slot_and_a_member_of_its_name_are_refused_by_name(self):
        # the S4 review: refused only while the slot held a component; empty, the row's column
        # segs.spare was the slot's and segs.spare.x the member's
        @forge
        class SpareSegs(ComponentDict):
            component_type: type = field(default=Seg)
            spare: Seg = Slot.define(Seg, none_ok=True, default_ok=False)

        @forge
        class Rig(System):
            segs: SpareSegs = Slot.define_iterator(SpareSegs, wide=True)

        try:
            segs = SpareSegs()
            segs["spare"] = Seg()
            with self.assertRaises(IllegalArgument) as ctx:
                Rig(segs=segs).eval()()
            msg = str(ctx.exception)
            self.assertIn("the empty slot 'spare' of 'segs'", msg)
            self.assertIn("the member 'spare' of 'segs' (a Seg)", msg)
        finally:
            graph.forget(SpareSegs)
            graph.forget(Rig)
        # the member met before the slot: a member's empty slot named like a dotted key
        segs = Segs()
        segs["s.valve"] = Seg()
        segs["s"] = Seg()
        with self.assertRaises(IllegalArgument) as ctx:
            Hose(segs=segs).eval()()
        msg = str(ctx.exception)
        self.assertIn("the empty slot 'valve' of 'segs.s'", msg)
        self.assertIn("the member 's.valve' of 'segs' (a Seg)", msg)


def segs_of(**members) -> Segs:
    out = Segs()
    for key, member in members.items():
        out[key] = member
    return out


class TestInputPaths(unittest.TestCase):
    """an input key is checked along what the system holds now, as far as an input is written: a
    slot by its name (a collection's own slots before its members), a member by its key, and a
    collection seen one member at a time along the member it shows, to a field of that member"""

    @classmethod
    def setUpClass(cls):
        @forge
        class Cell(Component):
            v: float = field(default=1.0)
            segs: Segs = Slot.define_iterator(Segs, wide=True)

        @forge
        class Cells(ComponentDict):
            component_type: type = field(default=Cell)
            spare: Cell = Slot.define(Cell, none_ok=True, default_ok=False)

        @forge
        class Bay(Component):
            segs: Segs = Slot.define_iterator(Segs, wide=False)

        @forge
        class Bays(ComponentDict):
            component_type: type = field(default=Bay)

        @forge
        class Lot(Component):
            bays: Bays = Slot.define_iterator(Bays, wide=False)

        @forge
        class Lots(ComponentDict):
            component_type: type = field(default=Lot)

        def optional(coll, wide):  # an empty narrow collection gives a run no point
            return Slot.define_iterator(coll, wide=wide, none_ok=True, default_ok=False)

        @forge
        class Grid(System):
            cells: Cells = optional(Cells, wide=False)
            bays: Bays = optional(Bays, wide=False)
            lots: Lots = optional(Lots, wide=True)
            segs: Segs = optional(Segs, wide=False)

        cls.models = (Cell, Cells, Bay, Bays, Lot, Lots, Grid)
        cls.Cell, cls.Cells, cls.Bay, cls.Bays, cls.Lot, cls.Lots, cls.Grid = cls.models

    @classmethod
    def tearDownClass(cls):
        for model in cls.models:
            graph.forget(model)

    def refused(self, system, key, value=2.0) -> str:
        with self.assertRaises(IllegalArgument) as ctx:
            system.eval(**{key: value})
        return str(ctx.exception)

    def test_a_narrow_collection_s_own_slot_comes_before_its_members(self):
        # the S5 review: the walk went to the member it shows first, and the path through the
        # collection's own slot into a wide collection was accepted and written nowhere
        cells = self.Cells(spare=self.Cell(segs=segs_of(z=Seg(x=4.0))))
        cells["c"] = self.Cell(segs=segs_of(q=Seg(x=5.0)))
        g = self.Grid(cells=cells)
        msg = self.refused(g, "cells.spare.segs.x")
        self.assertIn("it names 'x' on every member of 'cells.spare.segs'", msg)
        df = g.eval(**{"cells.spare.segs.z.x": 9.0, "cells.spare.v": 2.0})().dataframe
        self.assertEqual(df["cells.spare.segs.z.x"].tolist(), [9.0])
        self.assertEqual(df["cells.spare.v"].tolist(), [2.0])

    def test_a_path_goes_through_one_collection_seen_one_member_at_a_time(self):
        # the S5 review: bays.segs.x was accepted and written nowhere. The problem reports the
        # fields of the member a narrow collection shows, and walks no member of it: an input
        # through a second one is written only by every member's key
        bays = self.Bays()
        bays["b"] = self.Bay(segs=segs_of(q=Seg(x=5.0)))
        g = self.Grid(bays=bays)
        for key in ("bays.segs.x", "bays.b.segs.x", "bays.segs.q.x"):
            with self.subTest(key=key):
                msg = self.refused(g, key)
                self.assertIn(
                    "a path goes through at most one collection seen one member at a time", msg
                )
                self.assertIn("'bays.b.segs.q.x'", msg)
        g.eval(revert=False, **{"bays.b.segs.q.x": 9.0})()
        self.assertEqual(bays["b"].segs["q"].x, 9.0)

    def test_a_narrow_collection_with_no_members_is_refused(self):
        # the S5 review: accepted and written nowhere (no member is shown)
        g = self.Grid(cells=self.Cells())
        for key in ("cells.segs.x", "cells.v"):
            with self.subTest(key=key):
                self.assertIn("the collection 'cells' has no members", self.refused(g, key))

    def test_refusals_through_a_narrow_collection_name_the_reason(self):
        # the S5 review: "Cell has no slot 'c'", "Bay has no field ... 'x'", "Cell has no field
        # ... 'x'" named the wrong thing
        cells = self.Cells()
        cells["c"] = self.Cell(segs=segs_of(s=Seg(x=5.0)))
        g = self.Grid(cells=cells)
        bays = self.Bays()
        bays["r"] = self.Bay(segs=segs_of(a=Seg()))
        lots = self.Lots()
        lots["p"] = self.Lot(bays=bays)
        site = self.Grid(lots=lots)
        for system, key, said in (
            (g, "cells.c.segs.x", "it names 'x' on every member of 'cells.c.segs'"),
            (g, "cells.c.segs.x", "give the member's key"),
            (site, "lots.p.bays.segs.x", "at most one collection seen one member at a time"),
            (site, "lots.p.bays.segs.x", "'lots.p.bays.r.segs.a.x'"),
            (g, "cells.segs.s.x", "'cells' is seen one member at a time"),
            (g, "cells.segs.s.x", "'cells.c.segs.s.x'"),
        ):
            with self.subTest(key=key, said=said):
                self.assertIn(said, self.refused(system, key))
        # the spelling it points to is written
        g.eval(revert=False, **{"cells.c.segs.s.x": 2.0})()
        self.assertEqual(cells["c"].segs["s"].x, 2.0)

    def test_a_slot_of_the_member_a_narrow_collection_shows(self):
        # the S5 review: segs.valve was refused as "bad values". The problem reports the fields
        # of the member it shows, not its slots: an input there was written nowhere. Its fields
        # are inputs, and its slots by the member's key
        g = self.Grid(segs=segs_of(a=Seg(), b=Seg()))
        msg = self.refused(g, "segs.valve", Valve(x=7.0))
        self.assertIn("'segs' is seen one member at a time", msg)
        self.assertIn("'segs.a.valve'", msg)
        self.assertNotIn("bad values", msg)
        self.assertIn("'segs.a.valve.x'", self.refused(g, "segs.valve.x"))  # (its valve is empty)
        df = g.eval(**{"segs.x": 3.0})().dataframe
        self.assertEqual(df["segs.x"].tolist(), [3.0, 3.0])  # each member as it is shown
        g.eval(revert=False, **{"segs.b.valve": Valve(x=8.0)})()
        self.assertEqual(g.segs["b"].valve.x, 8.0)

    def test_a_component_of_another_class_is_refused_by_the_class_the_slot_takes(self):
        # the S5 review: "bad values segs.e.valve:<...Seg object at 0x...>"
        h = Hose(lone=Seg(), segs=segs_of(e=Seg()))
        for given in (
            {"segs.e.valve": Seg()},
            {"segs.e.valve": [Valve(), Seg()]},
            {"segs.e.valve,lone.x": [(Seg(), 1.0)]},
        ):
            with self.subTest(given=list(given)):
                with self.assertRaises(IllegalArgument) as ctx:
                    h.eval(**given)
                msg = str(ctx.exception)
                self.assertIn("the slot 'valve' of 'segs.e' takes a Valve, not a Seg", msg)
                self.assertNotIn(" at 0x", msg)
        with self.assertRaises(IllegalArgument) as ctx:
            h.eval(lone=Valve())
        self.assertIn("the slot 'lone' takes a Seg, not a Valve", str(ctx.exception))

    def test_through_an_empty_slot_along_slots_the_classes_decide(self):
        # another input of the same point may fill the slot: the system's own, or a slot of what
        # it holds there (a member's empty slot is refused, above)
        h = Hose(segs=segs_of(s=Seg()))  # lone is empty
        self.assertIn("Seg has no field, property or slot 'nope'", self.refused(h, "lone.nope"))
        df = h.eval(lone=[Seg()], **{"lone.x": 3.0})().dataframe
        self.assertEqual(df["lone.x"].tolist(), [3.0])
        h.lone = Seg()  # its valve is empty
        msg = self.refused(h, "lone.valve.nope")
        self.assertIn("Valve has no field, property or slot 'nope'", msg)
        df = h.eval(**{"lone.valve": [Valve()], "lone.valve.x": 7.0})().dataframe
        self.assertEqual(df["lone.valve.x"].tolist(), [7.0])


@forge
class Stage(Component):
    W: float = field(default=0.0)
    PR: float = field(default=2.0)

    @system_property
    def work(self) -> float:
        return self.W * self.PR


@forge
class Shaft(System):
    """one flow through both stages: the signal writes it to each"""

    comp: Stage = Slot.define(Stage)
    turb: Stage = Slot.define(Stage)
    W: float = field(default=1.0)
    need: float = field(default=6.0)
    pass_flow = Signal.define("comp.W, turb.W", "W")
    flow = Solver.declare_var("W")
    balance = Solver.con_eq("turb.work", "need")


class TestKindsOfDeclaration(unittest.TestCase):
    def test_an_objects_declarations_are_read_from_one_list_of_kinds(self):
        """a kind of declaration a forgotten class made can be collected while a problem reads an
        object's declarations: both of its tables are read from one list of the kinds (read twice,
        a kind gone between the two raised KeyError)"""
        from unittest import mock

        from engforge.attributes import ATTR_BASE

        s = Shaft(W=3.0)
        kinds = ATTR_BASE.subclasses()
        parts = [c for _, c in graph.walk(s)]
        gone = next(k for k in kinds if not any(k.collect_attr_inst(c) for c in parts))
        reads = [0]

        def collected(cls, out=None):  # (the kind is gone from every second read of the list)
            reads[0] += 1
            return set(kinds) - ({gone} if reads[0] % 2 == 0 else set())

        with mock.patch.object(ATTR_BASE, "subclasses", classmethod(collected)):
            s.eval()()
        self.assertEqual((s.comp.W, s.turb.W), (3.0, 3.0))

    def test_a_binding_lists_its_kinds_in_one_order_whatever_kinds_come_and_go(self):
        """each slot of a collection makes a kind of its own; a binding made among many of them has its
        tables in the order of one made among none"""
        from engforge.binding import bind

        orders = set()
        for n in range(6):
            kept = [Slot.define_iterator(ComponentDict) for _ in range(30 * n)]
            tables = list(bind(tree()).solver["type"])
            orders.add(tuple(k for k in tables if k in ("signal", "solver", "time", "slot")))
            del kept
        self.assertEqual(len(orders), 1, orders)


class TestSeveralTargets(unittest.TestCase):
    """a signal's target may name several fields, comma separated: one value, every target"""

    def test_the_targets_of_a_string(self):
        self.assertEqual(split_targets(" comp.W , turb.W ,"), ["comp.W", "turb.W"])
        self.assertEqual(split_targets("legs.dP"), ["legs.dP"])

    def test_one_value_is_written_to_every_target(self):
        s = Shaft(W=3.0)
        row = s.eval()().dataframe.iloc[0]
        self.assertEqual((s.comp.W, s.turb.W), (3.0, 3.0))
        self.assertEqual((row["comp.W"], row["turb.W"]), (3.0, 3.0))

    def test_an_unknown_on_the_source_moves_every_target(self):
        s = Shaft()
        out = s.solve()()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.W, 3.0, places=6)  # turb.W * 2 = 6
        self.assertEqual((s.comp.W, s.turb.W), (s.W, s.W))

    def test_each_target_is_checked_when_built(self):
        @forge
        class Typo(System):
            comp: Stage = Slot.define(Stage)
            W: float = field(default=1.0)
            s = Signal.define("comp.W,comp.nope", "W")

        try:
            with self.assertRaises(SchemaError) as ctx:
                Typo()
            self.assertIn("Typo.s: signal target 'comp.nope'", str(ctx.exception))
        finally:
            graph.forget(Typo)

    def test_a_target_that_names_nothing_is_refused_when_built(self):
        # the S4 review: separators only gave no row to check, and the first problem raised a
        # bare KeyError
        for spelled in (",", " ", " , "):

            @forge
            class Blank(System):
                W: float = field(default=1.0)
                s = Signal.define(spelled, "W")

            try:
                with self.assertRaises(SchemaError) as ctx:
                    Blank()
                self.assertIn("Blank.s: signal target", str(ctx.exception))
            finally:
                graph.forget(Blank)

    def test_one_target_is_read_as_several_are(self):
        # the S3 review: the schema stripped a single target, locate did not (a KeyError at build)
        for spelled in (" comp.W ", "comp.W,"):

            @forge
            class Spelled(System):
                comp: Stage = Slot.define(Stage)
                W: float = field(default=2.0)
                s = Signal.define(spelled, "W")

            try:
                one = Spelled()
                one.eval()()
                self.assertEqual(one.comp.W, 2.0, spelled)
            finally:
                graph.forget(Spelled)

    def test_the_schema_has_one_row_per_target(self):
        rows = [r for r in graph.schema(Shaft).declarations() if r[0] == "pass_flow"]
        self.assertEqual(
            sorted((role, path) for _, role, path, _ in rows),
            [("signal source", "W"), ("signal target", "comp.W"), ("signal target", "turb.W")],
        )


def tearDownModule():
    # the classes of this module out of the registry: what a registered subclass has decides
    # other modules' checks
    for cls in (Leaf, Leaves, Row, Branch, Tree, Pipe, Pipes, Header, Stage, Shaft, Valve, Seg, Segs, Hose):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
