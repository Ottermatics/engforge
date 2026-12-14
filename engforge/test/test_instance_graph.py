"""S2: instances are nodes of the problem graph; writes are events the graph routes to the open
problems that contain the object; each problem owns its change logs, scope and stamps"""

import copy
import gc
import pickle
import time
import unittest

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge.component_collections import ComponentDict, ComponentIterator
from engforge.problem_context import ProblemExec
from engforge.problem_graph import graph
from engforge.properties import system_property, cached_system_property


def setUpModule():
    # the cache audit recomputes on every hit; a test here counts cached-getter reads, so run with
    # the audit off (restored after)
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    from engforge.audit import audit
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)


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

    @cached_system_property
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

    @cached_system_property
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

    def test_an_unreferenced_instance_leaves_the_graph(self):
        p = Part()
        u = graph.uid(p)
        del p
        gc.collect()
        Part()  # the next event reaps
        self.assertNotIn(u, graph.G)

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
        with ProblemExec(s, {}, revert=True):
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
        s.simulate(dt=0.1, endtime=0.3)()
        with self.assertRaises(Exception):
            s.eval(nonsense=1.0)()
        self.assertEqual(graph.open_problems, [])
        self.assertEqual(graph.membership, {})

    def test_a_nested_problem_that_swaps_a_slot(self):
        old = Part(x=1.0)
        r = Root(sub=Sub(part=old))
        with ProblemExec(r, {}, revert=True) as p1:
            with ProblemExec(r.sub, {}, revert=True, root=True) as p2:
                new = Part(x=5.0)
                r.sub.part = new
                self.assertEqual(graph.membership[graph.uid(new)], [p1, p2])  # innermost last
            self.assertIs(r.sub.part, old)  # the inner problem put the old part back
            with ProblemExec(r.sub, {}, revert=False, root=True):
                r.sub.part = new
            self.assertIs(r.sub.part, new)  # kept: the outer problem answers for it now
        self.assertIs(r.sub.part, old)  # and puts it back

    def test_a_component_in_two_open_problems(self):
        shared = Part(x=1.0)
        r1, r2 = Sub(part=shared), Sub(part=shared)
        u = graph.uid(shared)
        with ProblemExec(r1, {}, revert=True) as p1:
            with ProblemExec(r2, {}, revert=False, root=True) as p2:
                shared.x = 5.0
                self.assertIn((u, "x"), p2._logs[-1])
                self.assertNotIn((u, "x"), p1._logs[-1])
                self.assertEqual(p1._stamps[u], p2._stamps[u])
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
        with ProblemExec(r, {}, revert=True):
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
        with ProblemExec(r, {}, revert=True) as p:
            for c in r.cells:
                self.assertIn(graph.uid(c), p._scope)
                c.T = 99.0
        self.assertEqual([c.T for c in r.cells], [50.0] * 4)
        self.assertEqual(r.eval()().dataframe.shape[0], 1)

    def test_a_write_stamps_only_the_objects_whose_cached_values_depend_on_it(self):
        # cells that hold their neighbours: each one reaches the whole row. Stamping everything
        # that holds a written cell made each write cost the length of the row.
        r = rod(6)
        cells = list(r.cells)
        with ProblemExec(r, {}, revert=True) as p:
            cells[1].mean  # the one value cached in this problem
            before = dict(p._stamps)
            cells[4].T = 70.0
            moved = {u for u, at in p._stamps.items() if before.get(u) != at}
            self.assertEqual(moved, {graph.uid(cells[4]), graph.uid(cells[1])})

    def test_every_cell_s_cached_value_follows_its_neighbours(self):
        r = rod(5)
        cells = list(r.cells)
        with ProblemExec(r, {}, revert=True):
            for c in cells:
                c.mean
            cells[2].T = 80.0
            cells[0].left.T = 20.0  # the hot end
            want = [(c.left.T + c.T + c.right.T) / 3.0 for c in cells]
            self.assertEqual([c.mean for c in cells], want)

    def test_a_cached_value_follows_a_holder_change_made_behind_the_hook(self):
        part = Part(x=1.0)
        pair = Pair(a=Root(sub=Sub(part=part)), b=Root(sub=Sub(part=Part(x=5.0))))
        with ProblemExec(pair, {}, revert=False):
            part.x = 2.0
        pair.b.sub.__dict__["part"] = part  # past the change hook: a problem finds it when it opens
        with ProblemExec(pair, {}, revert=False):
            self.assertEqual(pair.b.total, 2.0)
            part.x = 9.0
            self.assertEqual(pair.b.total, 9.0)

    def test_a_reference_to_the_members_stays_the_collection_s_after_a_revert(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"] = Part()
        members = s.bag.data
        with ProblemExec(s, {}, revert=True):
            s.bag["q"] = Part()
        self.assertIs(s.bag.data, members)
        members["r"] = Part()  # still the collection's: the graph sees it
        self.assertEqual(sorted(key[1] for key in out_edges(s.bag)), ["p", "r"])

    def test_a_problem_puts_back_whether_a_collection_is_seen_one_member_at_a_time(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"], s.bag["q"] = Part(), Part()
        with ProblemExec(s, {}, revert=True):
            s.bag.wide = False
        self.assertTrue(s.bag.wide)
        s.bag.wide = False
        s.bag.current_item = "q"
        with ProblemExec(s, {}, revert=True):
            s.bag.wide = True  # the member it is on stays
        self.assertEqual((s.bag.wide, s.bag.current_item), (False, "q"))

    def test_a_reverted_membership_change_keeps_the_member_a_collection_is_on(self):
        s = Shelf(bag=Bag(), part=Part())
        s.bag["p"], s.bag["q"] = Part(), Part()
        s.bag.wide = False
        s.bag.current_item = "q"
        with ProblemExec(s, {}, revert=True):
            del s.bag.data["q"]  # the member it is on goes
        self.assertEqual((list(s.bag.data), s.bag.current_item), (["p", "q"], "q"))

    def test_a_copy_does_not_carry_the_validity_of_a_cached_value(self):
        r = rod(3)
        cell = r.cells[1]
        with ProblemExec(r, {}, revert=True):
            first = cell.mean
            twin = copy.copy(cell)  # it carries the value cached on the original
            twin.T = 80.0  # before it joins the problem
            r.cells[1] = twin
            self.assertEqual(twin.mean, (twin.left.T + 80.0 + twin.right.T) / 3.0)
            self.assertNotEqual(twin.mean, first)

    def test_a_holder_change_found_when_a_problem_opens_reaches_what_is_cached_above_it(self):
        sub = Sub(part=Part(x=1.0))
        a, b = Root(sub=sub), Root(sub=sub)
        with ProblemExec(a, {}, revert=False):
            self.assertEqual(a.total, 1.0)
            sub.__dict__["part"] = Part(x=10.0)  # past the change hook
            with ProblemExec(b, {}, revert=False, root=True):  # its opening finds the new part
                self.assertEqual(b.total, 10.0)
            self.assertEqual(a.total, 10.0)

    def test_objects_that_reach_each_other_share_what_they_reach(self):
        r = rod(4)
        u = [graph.uid(c) for c in r.cells]
        self.assertIs(graph.reach(u[0]), graph.reach(u[3]))
        self.assertEqual(
            graph.reach(u[0]), {*u, graph.uid(r.hot), graph.uid(r.cold)}
        )


def tearDownModule():
    """the classes of this module leave the registry: later tests see only their own"""
    from engforge.problem_graph import graph

    for cls in [c for c in graph.registry if c.__module__ == __name__]:
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
