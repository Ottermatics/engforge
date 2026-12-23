"""S2: instances are nodes of the problem graph; writes are events the graph routes to the open
problems that contain the object; each problem owns its change logs, scope and stamps"""

import copy
import gc
import pickle
import threading
import time
import unittest
import weakref

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge.component_collections import ComponentDict, ComponentIterator
from engforge.problem import Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


def setUpModule():
    # the cache audit recomputes on every hit; a test here counts cached-getter reads, so run with
    # the audit off (restored after)
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    """the audit as it was before this module, and the classes of this module out of the registry:
    later tests see only their own (one function: a second `tearDownModule` replaces the first)"""
    from engforge.audit import audit
    from engforge.problem.graph import graph
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)
    for cls in [c for c in graph.registry if c.__module__ == __name__]:
        graph.forget(cls)


@forge
class Part(Component):
    x: float = field(default=1.0)


@forge
class Sub(System):
    part: Part = Slot.define(Part)
    y: float = field(default=0.0)


@forge
class Root(System):
    sub: Sub = Slot.define(Sub)
    z: float = field(default=0.0)
    reads = 0  # how many times `total` was computed (class-level, reset per test)

    @system_property(cache=True)
    def total(self) -> float:
        Root.reads += 1
        return self.z + self.sub.part.x


@forge
class Node(Component):
    T: float = field(default=50.0)


@forge
class Cell(Node):
    left: Node = Slot.define(Node)
    right: Node = Slot.define(Node)

    @system_property(cache=True)
    def mean(self) -> float:
        """a cached value that reads two other components"""
        return (self.left.T + self.T + self.right.T) / 3.0


@forge
class Cells(ComponentIterator):
    component_type: type = field(default=Cell)


@forge
class Rod(System):
    hot: Node = Slot.define(Node)
    cold: Node = Slot.define(Node)
    cells: Cells = Slot.define_iterator(Cells, wide=True)


@forge
class Bag(ComponentDict):
    component_type: type = field(default=Part)


@forge
class Tagged(ComponentDict):
    """names its members by a formatted key"""

    component_type: type = field(default=Part)

    def _item_key(self, itkey, item):
        return f"p_{itkey}"


@forge
class Shelf(System):
    bag: Bag = Slot.define_iterator(Bag, wide=True)
    part: Part = Slot.define(Part)


@forge
class Pair(System):
    a: Root = Slot.define(Root)
    b: Root = Slot.define(Root)


@forge
class Solved(System):
    """an unknown, an equation and an integrator: every verb has something to do"""

    a: float = field(default=1.0)
    h: float = field(default=0.0)
    av = Solver.declare_var("a")
    eq = Solver.con_eq("gap", 0.0)
    fill = Time.integrate("h", "a")

    @system_property
    def gap(self) -> float:
        return self.a - 3.0


@forge
class SolvedPart(Component):
    """a component that declares an unknown (a component has no clone())"""

    a: float = field(default=1.0)
    av = Solver.declare_var("a")


def rod(n=3):
    hot, cold = Node(T=100.0), Node(T=0.0)
    cells = Cells()
    cells.extend(Cell(left=hot, right=cold) for _ in range(n))
    for i, c in enumerate(cells):
        c.left = cells[i - 1] if i else hot
        c.right = cells[i + 1] if i < n - 1 else cold
    return Rod(hot=hot, cold=cold, cells=cells)


def out_edges(obj):
    """what the graph says `obj` holds: {edge key: uid}"""
    u = graph.uid(obj)
    return {key: v for _, v, key in graph.G.out_edges(u, keys=True) if key != "instance_of"}


def held_now(obj):
    """what `obj` holds now, read off its slots and members: {edge key: uid}"""
    out = {}
    for key, child in graph.held(obj, members=False):
        out[("holds", key)] = graph.uid(child)
    for key, child in graph.held(obj):
        if ("holds", key) not in out:
            out[("member", key)] = graph.uid(child)
    return out


class TestInstances(unittest.TestCase):
    def test_every_live_instance_has_its_instance_of_edge(self):
        r = Root(sub=Sub(part=Part()))
        for obj in (r, r.sub, r.sub.part):
            u = graph.uid(obj)
            self.assertIn((u, type(obj), "instance_of"), set(graph.G.out_edges(u, keys=True)))

    def test_holds_edges_match_the_slots(self):
        r = Root(sub=Sub(part=Part()))
        self.assertEqual(out_edges(r.sub), held_now(r.sub))
        r.sub.part = Part()  # a slot write
        self.assertEqual(out_edges(r.sub), held_now(r.sub))
        s = Shelf(bag=Bag(), part=Part())
        s.bag["a"] = Part()  # a member
        s.bag.data["b"] = Part()  # the container itself
        self.assertEqual(out_edges(s.bag), held_now(s.bag))
        self.assertEqual(len(out_edges(s.bag)), 2)

    def test_a_component_held_twice_has_two_holders(self):
        r = rod(3)
        c = r.cells
        self.assertEqual(
            {id(h) for h in graph.holders(c[1])}, {id(c), id(c[0]), id(c[2])}
        )

    def test_a_copy_gets_its_own_uid(self):
        p = Part(x=2.0)
        for twin in (copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
            self.assertNotEqual(graph.uid(twin), graph.uid(p))
            self.assertEqual(twin.x, 2.0)

    def test_a_copy_is_held_and_holds_as_soon_as_it_is_made(self):
        """what holds a part is asked outside a problem too: a copy's parts are held by the copy"""
        r = Root()
        for name, make in {
            "clone": Root.clone,
            "deepcopy": copy.deepcopy,
            "pickle": lambda obj: pickle.loads(pickle.dumps(obj)),
        }.items():
            with self.subTest(name):
                twin = make(r)
                self.assertIsNot(twin.sub, r.sub)
                self.assertEqual([id(h) for h in graph.holders(twin.sub)], [id(twin)])
                self.assertEqual([id(h) for h in graph.holders(twin.sub.part)], [id(twin.sub)])
                self.assertEqual([id(h) for h in graph.holders(r.sub)], [id(r)])

    def test_a_shallow_copy_holds_the_same_parts(self):
        c = Cell()
        c.right = part = Cell()
        twin = copy.copy(c)
        self.assertEqual({id(h) for h in graph.holders(part)}, {id(c), id(twin)})

    def test_a_copy_of_parts_that_hold_each_other(self):
        a, b = Cell(), Cell()
        a.right, b.left = b, a
        twin = copy.deepcopy(a)
        self.assertEqual([id(h) for h in graph.holders(twin)], [id(twin.right)])
        self.assertEqual([id(h) for h in graph.holders(twin.right)], [id(twin)])

    def test_a_shallow_copy_of_an_object_that_declares_is_refused(self):
        """its declarations are bound to it: a shallow copy would solve the original's parts (the
        copy's unknown stayed where it was and the original's moved, reported a success); clone()
        makes them anew"""
        s = Solved(a=1.0)
        with self.assertRaises(TypeError) as caught:
            copy.copy(s)
        self.assertIn("clone()", str(caught.exception))
        twin = s.clone()
        self.assertIs(twin.av.system, twin)
        twin.solve()()
        self.assertAlmostEqual(twin.a, 3.0, places=6)
        self.assertEqual(s.a, 1.0)
        copy.copy(Part())  # (nothing declared: a shallow copy as before)

    def test_a_class_value_that_overrides_a_field_is_each_instances_own(self):
        """a subclass may give an inherited field a component as a class value: each instance gets a
        deep copy of it, its declarations bound to that copy (every instance had shared one shallow
        copy, whose declarations stayed bound to the class value)"""

        @forge
        class Holds(System):
            part: Component = field(default=None)

        @forge
        class HoldsSolved(Holds):
            part = Solved(a=1.0)

        one, two = HoldsSolved(), HoldsSolved()
        self.assertIsNot(one.part, two.part)
        self.assertIs(one.part.av.system, one.part)
        one.part.solve()()
        self.assertAlmostEqual(one.part.a, 3.0, places=6)
        self.assertEqual(two.part.a, 1.0)

    def test_a_class_value_that_cannot_be_copied_fails_at_the_class(self):
        """a class value overriding an inherited field is copied for each instance: one that cannot
        be (a lock, a module) fails where the class is defined, naming it, not at every instance"""

        @forge
        class Opts(Component):
            opts: dict = field(factory=dict)

        with self.assertRaises(TypeError) as caught:

            @forge
            class LockedOpts(Opts):
                opts = {"lock": threading.Lock()}

        self.assertIn("LockedOpts.opts", str(caught.exception))
        self.assertIn("factory", str(caught.exception))

    def test_a_class_value_made_uncopyable_later_is_refused_by_name(self):
        """the class holds the value each instance gets a copy of: changed after the class so that it
        cannot be copied, an instance is refused naming it, as the class would have been"""

        @forge
        class Opts(Component):
            opts: dict = field(factory=dict)

        @forge
        class LaterOpts(Opts):
            opts = {"k": 1}

        LaterOpts.__dict__["opts"]["lock"] = threading.Lock()
        with self.assertRaises(TypeError) as caught:
            LaterOpts()
        self.assertIn("LaterOpts.opts", str(caught.exception))
        self.assertIn("factory", str(caught.exception))

    def test_the_way_out_a_refused_copy_names_exists(self):
        """a component or a collection that declares has no clone(): the refusal names
        copy.deepcopy, which works; a system's names clone()"""
        with self.assertRaises(TypeError) as caught:
            copy.copy(SolvedPart())
        self.assertNotIn("clone()", str(caught.exception))
        self.assertIn("copy.deepcopy", str(caught.exception))
        self.assertFalse(callable(getattr(SolvedPart(), "clone", None)))
        twin = copy.deepcopy(SolvedPart(a=2.0))
        self.assertEqual(twin.a, 2.0)

    def test_an_unreferenced_instance_leaves_the_graph(self):
        p = Part()
        u = graph.uid(p)
        del p
        gc.collect()
        Part()  # the next event reaps
        self.assertNotIn(u, graph.G)

    def test_a_getter_the_map_cannot_follow_keeps_no_run_alive(self):
        @forge
        class Noted(System):
            x: float = field(default=1.0)
            _note = "a name outside the fields"

            @system_property
            def g(self) -> float:
                return self.x + len(self._note)

        s = Noted()
        s.eval()()  # the first run of its class: what the map finds there is kept with the class
        gone = weakref.ref(s)
        del s
        gc.collect()
        self.assertIsNone(gone())

    def test_a_copy_of_a_collection_holds_the_same_members_in_its_own_container(self):
        bag = Bag()
        bag["p"], bag["q"] = Part(), Part()
        twin = copy.copy(bag)
        self.assertIs(twin.data["p"], bag.data["p"])
        bag.data.pop("p")
        self.assertEqual(list(twin.data), ["p", "q"])
        self.assertNotEqual(graph.uid(twin), graph.uid(bag))
        cells = Cells()
        cells.append(Cell(left=Node(), right=Node()))
        twin = copy.copy(cells)
        cells.data.pop()
        self.assertEqual(len(twin.data), 1)

    def test_member_edges_follow_every_container_operation(self):
        # a change by key or at the end of a list moves only its own edges: the others must stand
        cells, bag, tagged = Cells(), Bag(), Tagged()
        cell = lambda: Cell(left=Node(), right=Node())
        changes = [
            lambda: cells.append(cell()),
            lambda: cells.extend([cell(), cell()]),
            lambda: cells.data.__iadd__([cell()]),
            lambda: cells.insert(1, cell()),
            lambda: cells.__setitem__(0, cell()),
            lambda: cells.data.pop(),
            lambda: cells.data.pop(0),
            lambda: cells.data.reverse(),
            lambda: bag.__setitem__("p", Part()),
            lambda: bag.data.__setitem__("q", Part()),
            lambda: bag.__setitem__("p", Part()),
            lambda: bag.data.pop("p"),
            lambda: bag.data.pop("missing", None),
            lambda: bag.__ior__({"r": Part()}),
            lambda: bag.data.__delitem__("q"),
            lambda: tagged.__setitem__(1, Part()),
            lambda: tagged.__setitem__(1.0, Part()),  # an equal key: the member under 1 goes
            lambda: tagged.data.pop(True),
        ]
        for change in changes:
            change()
            for coll in (cells, bag, tagged):
                self.assertEqual(out_edges(coll), held_now(coll))
        s = Shelf(bag=bag, part=Part())
        before = out_edges(bag)
        with Scope(s, {}, revert=True):
            bag["s"] = Part()
            del bag.data["r"]
        self.assertEqual(out_edges(bag), before)

    def test_a_collection_keeps_one_container(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"] = Part()
        members = s.bag.data
        s.bag.data |= {"q": Part()}  # gives the container back to `data`
        s.bag.data = {"r": Part()}  # new members, in the same container
        twin = s.bag.copy()
        self.assertIs(s.bag.data, members)
        self.assertEqual(list(members), ["r"])
        self.assertEqual(out_edges(s.bag), held_now(s.bag))
        self.assertIsNot(twin.data, members)
        self.assertEqual(list(twin.data), ["r"])

    def test_growing_a_collection_one_member_at_a_time_scales_with_its_size(self):
        cells, made = Cells(), [Cell(left=Node(), right=Node()) for _ in range(3000)]
        start = time.perf_counter()
        for c in made:
            cells.append(c)
        # each append moves one edge: 3000 take hundredths of a second (re-diffing every member
        # edge at each append took about 8 s)
        self.assertLess(time.perf_counter() - start, 2.0)


class TestProblems(unittest.TestCase):
    def setUp(self):
        Root.reads = 0

    def test_after_any_verb_no_problem_is_open(self):
        s = Solved()
        s.eval()()
        s.solve()()
        s.simulate(dt=0.1, duration=0.3)()
        with self.assertRaises(Exception):
            s.eval(nonsense=1.0)()
        self.assertEqual(graph.open_problems, [])
        self.assertEqual(graph.membership, {})

    def test_a_nested_problem_that_swaps_a_slot(self):
        old = Part(x=1.0)
        r = Root(sub=Sub(part=old))
        with Scope(r, {}, revert=True) as p1:
            with Scope(r.sub, {}, revert=True, root=True) as p2:
                new = Part(x=5.0)
                r.sub.part = new
                self.assertEqual(graph.membership[graph.uid(new)], [p1, p2])  # innermost last
            self.assertIs(r.sub.part, old)  # the inner problem put the old part back
            with Scope(r.sub, {}, revert=False, root=True):
                r.sub.part = new
            self.assertIs(r.sub.part, new)  # kept: the outer problem answers for it now
        self.assertIs(r.sub.part, old)  # and puts it back

    def test_a_component_in_two_open_problems(self):
        shared = Part(x=1.0)
        r1, r2 = Sub(part=shared), Sub(part=shared)
        u = graph.uid(shared)
        with Scope(r1, {}, revert=True) as p1:
            with Scope(r2, {}, revert=False, root=True) as p2:
                shared.x = 5.0
                self.assertIn((u, "x"), p2._logs[-1])
                self.assertNotIn((u, "x"), p1._logs[-1])
            self.assertIn((u, "x"), p1._logs[-1])  # p2 kept: its entry went to p1
        self.assertEqual(shared.x, 1.0)  # p1 put it back

    def test_writes_behind_the_hook_are_seen_by_the_next_problem(self):
        s = Shelf(bag=Bag(), part=Part(x=1.0))
        s.bag.data["k"] = Part(x=3.0)
        self.assertIn("bag.k.x", s.eval()().dataframe.columns)
        other = Part(x=7.0)
        s.__dict__["part"] = other  # past the hook altogether
        self.assertEqual(s.eval()().dataframe["part.x"].tolist(), [7.0])

    def test_a_cached_property_follows_writes_below_it(self):
        r = Root(sub=Sub(part=Part(x=1.0)))
        elsewhere = Part()
        with Scope(r, {}, revert=True):
            self.assertEqual(r.total, 1.0)
            r.total
            self.assertEqual(Root.reads, 1)
            r.sub.part.x = 2.0  # below the holder
            self.assertEqual(r.total, 2.0)
            self.assertEqual(Root.reads, 2)
            elsewhere.x = 9.0  # not in its reach
            r.total
            self.assertEqual(Root.reads, 2)
        r.total  # outside a problem any write counts: the revert wrote
        self.assertEqual(Root.reads, 3)

    def test_a_mesh_row_builds_evaluates_and_reverts(self):
        r = rod(4)
        with Scope(r, {}, revert=True) as p:
            for c in r.cells:
                self.assertIn(graph.uid(c), p._scope)
                c.T = 99.0
        self.assertEqual([c.T for c in r.cells], [50.0] * 4)
        self.assertEqual(r.eval()().dataframe.shape[0], 1)

    def test_a_write_makes_stale_only_the_values_that_read_it(self):
        # cells that hold their neighbours reach the whole row; a cell's mean reads its own T and
        # its two neighbours'
        r = rod(6)
        cells = list(r.cells)
        with Scope(r, {}, revert=True):
            first = cells[1].mean
            cells[4].T = 70.0  # not one it reads
            self.assertIsNotNone(graph.kept(cells[1], "mean"))
            cells[2].T = 70.0  # its right neighbour
            self.assertIsNone(graph.kept(cells[1], "mean"))
            self.assertNotEqual(cells[1].mean, first)

    def test_every_cell_s_cached_value_follows_its_neighbours(self):
        r = rod(5)
        cells = list(r.cells)
        with Scope(r, {}, revert=True):
            for c in cells:
                c.mean
            cells[2].T = 80.0
            cells[0].left.T = 20.0  # the hot end
            want = [(c.left.T + c.T + c.right.T) / 3.0 for c in cells]
            self.assertEqual([c.mean for c in cells], want)

    def test_a_cached_value_follows_a_holder_change_made_behind_the_hook(self):
        part = Part(x=1.0)
        pair = Pair(a=Root(sub=Sub(part=part)), b=Root(sub=Sub(part=Part(x=5.0))))
        with Scope(pair, {}, revert=False):
            part.x = 2.0
        pair.b.sub.__dict__["part"] = part  # past the change hook: a problem finds it when it opens
        with Scope(pair, {}, revert=False):
            self.assertEqual(pair.b.total, 2.0)
            part.x = 9.0
            self.assertEqual(pair.b.total, 9.0)

    def test_a_reference_to_the_members_stays_the_collection_s_after_a_revert(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"] = Part()
        members = s.bag.data
        with Scope(s, {}, revert=True):
            s.bag["q"] = Part()
        self.assertIs(s.bag.data, members)
        members["r"] = Part()  # still the collection's: the graph sees it
        self.assertEqual(sorted(key[1] for key in out_edges(s.bag)), ["p", "r"])

    def test_a_problem_puts_back_whether_a_collection_is_seen_one_member_at_a_time(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"], s.bag["q"] = Part(), Part()
        with Scope(s, {}, revert=True):
            s.bag.wide = False
        self.assertTrue(s.bag.wide)
        s.bag.wide = False
        s.bag.current_item = "q"
        with Scope(s, {}, revert=True):
            s.bag.wide = True  # the member it is on stays
        self.assertEqual((s.bag.wide, s.bag.current_item), (False, "q"))

    def test_a_reverted_membership_change_keeps_the_member_a_collection_is_on(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"], s.bag["q"] = Part(), Part()
        s.bag.wide = False
        s.bag.current_item = "q"
        with Scope(s, {}, revert=True):
            del s.bag.data["q"]  # the member it is on goes
        self.assertEqual((list(s.bag.data), s.bag.current_item), (["p", "q"], "q"))

    def test_a_copy_does_not_carry_the_validity_of_a_cached_value(self):
        r = rod(3)
        cell = r.cells[1]
        with Scope(r, {}, revert=True):
            first = cell.mean
            twin = copy.copy(cell)  # it carries the value cached on the original
            twin.T = 80.0  # before it joins the problem
            r.cells[1] = twin
            self.assertEqual(twin.mean, (twin.left.T + 80.0 + twin.right.T) / 3.0)
            self.assertNotEqual(twin.mean, first)

    def test_a_holder_change_found_when_a_problem_opens_reaches_what_is_cached_above_it(self):
        sub = Sub(part=Part(x=1.0))
        a, b = Root(sub=sub), Root(sub=sub)
        with Scope(a, {}, revert=False):
            self.assertEqual(a.total, 1.0)
            sub.__dict__["part"] = Part(x=10.0)  # past the change hook
            with Scope(b, {}, revert=False, root=True):  # its opening finds the new part
                self.assertEqual(b.total, 10.0)
            self.assertEqual(a.total, 10.0)


if __name__ == "__main__":
    unittest.main()
