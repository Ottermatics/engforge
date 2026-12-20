"""The access map in the problem graph: what each getter reads, and what each procedure reads and writes,
are edges of the class layer, drawn when a problem first holds the class (the static map, finalized at
the first run). An edge goes from the function's node to the attribute its path names (or to the first
link the classes cannot decide, with the rest of the path), keyed ``reads`` or ``writes``; its source
says where the row came from: the rule (``rule``) or a statement (``stated``). A function the rule
cannot follow carries its refusal on its node and draws no edge."""

import random
import unittest
import warnings
from unittest import mock

import networkx as nx

from engforge import System, Component, forge, field, Slot, Solver, Signal, access
from engforge.access import mapping
from engforge.problem import IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Part(Component):
    x: float = field(default=1.0)

    @system_property
    def twice(self) -> float:
        return 2 * self.x


@forge
class BigPart(Part):
    extra: float = field(default=3.0)


@forge
class Rig(System):
    part: Part = Slot.define(Part)
    a: float = field(default=1.0)
    b: float = field(default=0.0)

    @system_property
    def total(self) -> float:
        return self.a + self.part.twice

    @system_property(reads=["a"])
    def stated(self) -> float:
        return self.a

    @system_property
    def hidden(self) -> float:
        return getattr(self, "a")

    @system_property
    def now(self) -> float:
        return self.a * self.time

    @system_property(reads=["part.extra"])
    def beyond(self) -> float:
        return self.part.extra  # a slot typed by Part: only a BigPart has `extra` (the rule refuses it)

    @Solver.procedure(combos="tune")
    def bump(self):
        self.b = self.a + 1.0


@forge
class Spread(System):
    left: Part = Slot.define(Part)
    right: Part = Slot.define(Part)

    @system_property
    def gap(self) -> float:
        return self.left.x - self.right.x  # two paths to the same attribute of the class


@forge
class Fanned(System):
    left: Part = Slot.define(Part)
    right: Part = Slot.define(Part)
    a: float = field(default=1.0)
    s = Signal.define("left.x,right.x", "a")  # two targets, the same attribute of the class


@forge
class OtherRig(Rig):
    @system_property
    def total(self) -> float:
        return self.b


def edges(node, key="reads"):
    """{target: edge data} of the access edges keyed `key` (``(key, path)``) out of `node`"""
    return {v: d for _, v, k, d in graph.G.out_edges(node, keys=True, data=True) if k[0] == key}


def paths(node, key="reads"):
    """{path: target} of the access edges keyed `key` out of `node`"""
    return {k[1]: v for _, v, k in graph.G.out_edges(node, keys=True) if k[0] == key}


class TestTheStaticMapInTheGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        graph.verify(Rig(part=BigPart()))
        graph.verify(OtherRig(part=BigPart()))
        graph.verify(Spread(left=Part(), right=Part()))

    def test_each_path_is_an_edge_of_its_own(self):
        self.assertEqual(
            paths(("attr", Spread, "gap")),
            {"left.x": ("attr", Part, "x"), "right.x": ("attr", Part, "x")},
        )

    def test_each_path_a_declaration_names_is_an_edge_of_its_own(self):
        graph.verify(Fanned(left=Part(), right=Part()))
        node = ("decl", Fanned, "s")
        got = {k: v for _, v, k in graph.G.out_edges(node, keys=True)}
        self.assertEqual(
            got,
            {
                ("signal target", "left.x"): ("attr", Part, "x"),
                ("signal target", "right.x"): ("attr", Part, "x"),
                ("signal source", "a"): ("attr", Fanned, "a"),
                **{k: v for k, v in got.items() if k == "tagged" or k == "declares"},
            },
        )

    def test_a_getters_row_is_its_read_edges(self):
        got = edges(("attr", Rig, "total"))
        self.assertEqual(set(got), {("attr", Rig, "a"), ("attr", Part, "twice")})
        for target, path in ((("attr", Rig, "a"), "a"), (("attr", Part, "twice"), "part.twice")):
            self.assertEqual(
                {k: got[target][k] for k in ("kind", "path", "rest", "fan", "source")},
                {"kind": "read", "path": path, "rest": "", "fan": False, "source": "rule"},
            )

    def test_a_statement_is_its_row(self):
        got = edges(("attr", Rig, "stated"))
        self.assertEqual(set(got), {("attr", Rig, "a")})
        self.assertEqual(got[("attr", Rig, "a")]["source"], "stated")

    def test_a_procedure_reads_and_writes(self):
        node = ("decl", Rig, "bump")
        self.assertEqual(set(edges(node)), {("attr", Rig, "a")})
        wrote = edges(node, "writes")
        self.assertEqual(set(wrote), {("attr", Rig, "b")})
        self.assertEqual(wrote[("attr", Rig, "b")]["kind"], "write")

    def test_a_refused_function_carries_its_refusal_and_draws_nothing(self):
        node = ("attr", Rig, "hidden")
        self.assertEqual(graph.G.nodes[node]["refused"].reason, "computed")
        self.assertEqual(edges(node), {})

    def test_a_clock_read_is_an_edge_to_the_time_axis(self):
        self.assertEqual(set(edges(("attr", Rig, "now"))), {("attr", Rig, "a"), ("axis", "time")})

    def test_a_stated_path_the_classes_do_not_decide_ends_at_its_slot_with_the_rest(self):
        got = edges(("attr", Rig, "beyond"))
        self.assertEqual(set(got), {("attr", Rig, "part")})
        edge = got[("attr", Rig, "part")]
        self.assertEqual((edge["rest"], edge["source"]), ("extra", "stated"))

    def test_rows_are_per_concrete_class(self):
        self.assertEqual(set(edges(("attr", OtherRig, "total"))), {("attr", OtherRig, "b")})
        self.assertEqual(set(edges(("attr", Rig, "total"))), {("attr", Rig, "a"), ("attr", Part, "twice")})

    def test_a_class_verified_again_draws_its_procedures_edges_again(self):
        rig = Rig(part=BigPart())
        graph.pending.append(Rig)  # (what registering or forgetting a class it watches does)
        graph.verify(rig)  # its declaration nodes are made again
        self.assertEqual(set(edges(("decl", Rig, "bump"))), {("attr", Rig, "a")})
        self.assertEqual(set(edges(("decl", Rig, "bump"), "writes")), {("attr", Rig, "b")})

    def test_a_class_no_problem_has_held_has_no_access_edges(self):
        @forge
        class Fresh(System):
            a: float = field(default=1.0)

            @system_property
            def g(self) -> float:
                return 2 * self.a

        graph.verify()
        self.assertEqual(edges(("attr", Fresh, "g")), {})
        graph.verify(Fresh())
        self.assertEqual(set(edges(("attr", Fresh, "g"))), {("attr", Fresh, "a")})


@forge
class Gauge(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    c: float = field(default=0.0)

    @system_property
    def twice(self) -> float:
        return self.a + self.a  # a read twice in each opening

    @system_property
    def branch(self) -> float:
        return self.b if self.a > 0 else 0.0  # b read only where a > 0

    @system_property(reads=["a"])
    def understated(self) -> float:
        return self.a + self.c  # c is read, and not stated

    @system_property
    def hidden(self) -> float:
        return getattr(self, "b")  # the rule refuses it: its row is the tally's alone


def hits(node, key, path):
    """the hits on the edge of `path` out of `node` (keyed (key, path)), or None"""
    for _, _, k, d in graph.G.out_edges(node, keys=True, data=True):
        if k == (key, path):
            return d.get("hits")
    return None


class TestTheTallyInTheGraph(unittest.TestCase):
    """mapping mode counts into the graph: each opening of a function adds one to its node's
    `openings`, and one to the `hits` of the edge of each path it read or wrote (the static map's
    edge, or one of the tally's own, ``source="tallied"``). There is one tally: every mapping block
    adds to it. A row's value for a path is the probability that an opening accessed it."""

    def setUp(self):
        access.tally.clear()
        self.g = Gauge()
        graph.verify(self.g)

    def test_each_opening_adds_to_its_node_and_edges(self):
        with mapping() as tally:
            for _ in range(3):
                self.g.twice
        self.assertEqual(graph.G.nodes[("attr", Gauge, "twice")]["openings"], 3)
        self.assertEqual(hits(("attr", Gauge, "twice"), "reads", "a"), 3)  # once an opening, though read twice
        self.assertEqual(tally.row(Gauge, "twice").reads, {"a": 1.0})

    def test_mapping_blocks_add_into_one_tally(self):
        with mapping():
            self.g.twice
            self.g.twice
        with mapping() as tally:
            self.g.twice
        self.assertEqual(tally.row(Gauge, "twice").openings, 3)

    def test_a_read_in_one_branch_has_its_probability(self):
        with mapping() as tally:
            self.g.branch
            self.g.a = -1.0
            self.g.branch
        self.assertEqual(tally.row(Gauge, "branch").reads, {"a": 1.0, "b": 0.5})

    def test_a_read_outside_a_known_row_is_an_edge_of_the_tallys(self):
        with mapping() as tally:
            self.g.understated
        got = edges(("attr", Gauge, "understated"))
        self.assertEqual(got[("attr", Gauge, "a")]["source"], "stated")
        self.assertEqual(got[("attr", Gauge, "c")]["source"], "tallied")
        self.assertEqual(hits(("attr", Gauge, "understated"), "reads", "c"), 1)
        self.assertEqual(tally.disagreements().get((Gauge, "understated")), {"c"})

    def test_a_refused_functions_row_is_the_tallys_alone(self):
        with mapping() as tally:
            self.g.hidden
        got = edges(("attr", Gauge, "hidden"))
        self.assertEqual({v: d["source"] for v, d in got.items()}, {("attr", Gauge, "b"): "tallied"})
        self.assertEqual(tally.suggest(Gauge, "hidden"), "@system_property(reads=['b'])")

    def test_the_static_map_drawn_after_a_tally_keeps_its_hits(self):
        @forge
        class Late(System):
            a: float = field(default=1.0)

            @system_property
            def g(self) -> float:
                return 2 * self.a

        late = Late()
        with mapping():
            late.g  # before any problem holds the class: no static edge yet
        self.assertEqual(edges(("attr", Late, "g"))[("attr", Late, "a")]["source"], "tallied")
        graph.verify(late)
        got = edges(("attr", Late, "g"))[("attr", Late, "a")]
        self.assertEqual((got["source"], got["hits"]), ("rule", 1))

    def test_clear_empties_the_tally_and_keeps_the_static_map(self):
        with mapping() as tally:
            self.g.understated
            tally.clear()
        node = ("attr", Gauge, "understated")
        self.assertNotIn("openings", graph.G.nodes[node])
        self.assertEqual(set(edges(node)), {("attr", Gauge, "a")})
        self.assertIsNone(hits(node, "reads", "a"))


@forge
class Holder(Component):
    """a component held in a field that is no slot: a path through it can change with no structure
    event"""

    part: Part = field(factory=Part)

    @system_property
    def through_field(self) -> float:
        return self.part.x


@forge
class Chain(System):
    """a property read through a property of a held component, a field-held component, a clock read
    and a procedure that runs a child problem"""

    rig: Rig = Slot.define(Rig)
    holder: Holder = Slot.define(Holder)
    y: float = field(default=0.0)

    @system_property
    def deep(self) -> float:
        return self.rig.total + self.y

    @system_property
    def via_holder(self) -> float:
        return self.holder.through_field

    @system_property
    def via_hidden(self) -> float:
        return self.rig.hidden  # through a getter the rule refuses

    @Solver.procedure(combos="run")
    def kid(self):
        self.rig.eval()()


def check_against_the_live_resolution(test, root):
    """every context of `root`'s arrangement map reads (through every property), writes, and is
    flagged exactly as `access.addresses` and `access.written` say on the live objects"""
    amap = access.ArrangementMap(root)
    every = {(id(c), n) for _, c in graph.walk(root) for n in access.contexts_of(type(c))}
    test.assertEqual({(id(o), n) for o, n in amap.contexts}, every)  # no context left out
    for obj, name in amap.contexts:
        unsteady, opens = [False], [False]
        want = access.addresses(obj, name, None, unsteady, _opens=opens)
        got = amap.reads(obj, name)
        where = f"{type(obj).__name__}.{name}"
        if isinstance(want, access.Refusal):
            test.assertIsInstance(got, access.Refusal, where)
            continue
        test.assertEqual(got, want, where)
        test.assertEqual(amap.direct(obj, name), access.addresses(obj, name, through=False), where)
        test.assertEqual(amap.writes(obj, name), access.written(obj, name), where)
        test.assertEqual((amap.unsteady(obj, name), amap.opens(obj, name)), (unsteady[0], opens[0]), where)
    return amap


class TestTheArrangementMap(unittest.TestCase):
    """the access map of the objects under a root, from the rows in the graph: what each context
    reads directly (R) and writes (W), and its influence R* = R (I - G)^-1 (what it reads through
    every property), resolved with numpy for all the objects of a class at once"""

    def setUp(self):
        warnings.simplefilter("ignore")  # (the class warning: functions the rule refuses)
        self.addCleanup(warnings.resetwarnings)

    def test_it_is_the_one_access_map(self):
        self.assertFalse(hasattr(access, "AccessMap"))

    def test_the_test_models(self):
        for root in (
            Rig(part=BigPart()),
            Spread(left=Part(), right=Part()),
            Gauge(),
            Fanned(left=Part(), right=Part()),
            Chain(rig=Rig(part=BigPart()), holder=Holder()),
        ):
            graph.verify(root)
            check_against_the_live_resolution(self, root)

    def test_the_examples(self):
        import examples.balanced_network as bn
        import examples.design_offdesign as dod
        from engforge.test.ready._ready import load

        net = bn.Manifold(branches=bn.Branches(), pump=bn.Pump())
        for name, K in (("coarse", 0.5), ("medium", 1.5), ("fine", 4.0)):
            net.branches[name] = bn.Branch(K=K)
        for root in (dod.spool(theta=1.0, A_t=0.3, S_t=1.0), net, load("conduction_rod").rod(20, 100.0, 0.0)):
            graph.verify(root)
            check_against_the_live_resolution(self, root)

    def test_every_class_resolved_at_once_gives_the_same(self):
        with mock.patch.object(access, "VECTOR_MIN", 1):
            self.test_the_test_models()
            self.test_the_examples()

    def test_dense_and_sparse_give_the_same_influence(self):
        from engforge.test.ready._ready import load

        rod = load("conduction_rod").rod(200, 100.0, 0.0)
        graph.verify(rod)
        dense = access.ArrangementMap(rod)
        with mock.patch.object(access, "DENSE_ADDRESSES", 0):
            sparse = check_against_the_live_resolution(self, rod)
        self.assertEqual(
            [dense.reads(o, n) for o, n in dense.contexts], [sparse.reads(o, n) for o, n in sparse.contexts]
        )

    def test_an_object_of_a_class_defined_again_keeps_every_context(self):
        def make():
            @forge
            class Again(System):
                a: float = field(default=1.0)
                b: float = field(default=0.0)
                s = Signal.define("b", "a")

                @system_property
                def g(self) -> float:
                    return 2 * self.a

            return Again

        old = make()()
        new_class = make()  # replaces the first in the registry; `old` keeps its own class
        try:
            graph.verify(old)
            amap = check_against_the_live_resolution(self, old)
            self.assertEqual(sorted(n for _, n in amap.contexts), ["g", "s"])
        finally:
            graph.forget(new_class)
            graph.forget(type(old))

    def test_a_context_reaching_a_refused_getter_is_refused(self):
        chain = Chain(rig=Rig(part=BigPart()), holder=Holder())
        graph.verify(chain)
        amap = access.ArrangementMap(chain)
        self.assertIsInstance(amap.reads(chain, "via_hidden"), access.Refusal)
        self.assertTrue(amap.unsteady(chain, "via_holder"))
        self.assertTrue(amap.opens(chain, "kid"))


@forge
class Looped(System):
    """a loop of two signals (to_a, to_b), and a signal it feeds declared before it (to_c)"""

    x: float = field(default=1.0)
    a: float = field(default=0.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "b_half")
    to_a = Signal.define("a", "from_b")
    to_b = Signal.define("b", "from_a")

    @system_property
    def from_b(self) -> float:
        return 0.5 * self.b + self.x

    @system_property
    def from_a(self) -> float:
        return 0.25 * self.a

    @system_property
    def b_half(self) -> float:
        return self.b / 2


@forge
class Opaque(System):
    """a procedure the rule refuses (a nested function uses the object) writes what a signal declared
    before it reads"""

    x: float = field(default=2.0)
    y: float = field(default=0.0)
    z: float = field(default=0.0)
    to_z = Signal.define("z", "y")

    @Solver.procedure
    def make_y(self):
        triple = lambda: 3.0 * self.x  # noqa: E731
        self.y = triple()


@forge
class HandsItOn(Opaque):
    """the same, handing the object to a call: it may run a child problem, so its tally orders
    nothing"""

    @Solver.procedure
    def make_y(self):
        self.y = 3.0 * getattr(self, "x")


def blocks_of(m) -> dict:
    """{context: (block, loop)} of a problem map's pre-pass contexts"""
    return {n: (d["block"], d["loop"]) for n, d in m.nodes(data=True) if "block" in d}


class TestTheProblemMap(unittest.TestCase):
    """a problem's map (`Problem.map`): its system's arrangement map and its pre pass's blocks, as a
    networkx graph, a node per context and per address, named by path"""

    def setUp(self):
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)
        access.tally.clear()

    def test_its_edges_are_the_reads_and_writes_and_reach_is_influence(self):
        m = Looped().eval().map
        self.assertEqual(m.edges["x", "from_b"]["kind"], "reads")
        self.assertEqual(m.edges["to_a", "a"]["kind"], "writes")
        self.assertIn("to_c", nx.descendants(m, "x"))  # x, from_b, to_a, a, from_a, to_b, b, b_half, to_c
        self.assertNotIn("x", nx.descendants(m, "c"))

    def test_its_pre_pass_contexts_carry_their_blocks(self):
        blocks = blocks_of(Looped().eval().map)
        self.assertEqual(blocks["to_a"], blocks["to_b"])
        self.assertTrue(blocks["to_a"][1])  # the loop
        self.assertGreater(blocks["to_c"][0], blocks["to_a"][0])  # after the loop that feeds it
        self.assertFalse(blocks["to_c"][1])

    def test_a_feeding_context_has_a_feeds_edge(self):
        m = Looped().eval().map
        self.assertEqual(m.edges["to_b", "to_c"]["kind"], "feeds")

    def test_the_system_is_left_as_it_was(self):
        s = Looped()
        before = (s.a, s.b, s.c)
        s.eval().map
        self.assertEqual((s.a, s.b, s.c), before)

    def test_a_function_the_rule_refuses_is_marked_and_the_pass_is_declared(self):
        m = Opaque().eval().map
        self.assertEqual(m.nodes["make_y"]["refused"], "closure")
        self.assertEqual(blocks_of(m), {})  # (a row not known: the pass runs in the declared order)


class TestTheTallyOrdersTheBlocks(unittest.TestCase):
    """a problem's ``tally="blocks"``: a function the rule refuses, whose tally has accesses
    (hits > 0), lays the pre pass out by its tallied row; the check in the declared order still
    runs"""

    def setUp(self):
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)
        access.tally.clear()

    def test_a_refused_procedures_tally_lays_the_pass_out(self):
        with mapping():
            Opaque().eval()()
        laid = blocks_of(Opaque().eval(tally="blocks").map)
        self.assertEqual(laid, {"make_y": (0, False), "to_z": (1, False)})
        self.assertEqual(blocks_of(Opaque().eval().map), {})  # without the option, the declared order

    def test_the_answer_is_the_same(self):
        with mapping():
            Opaque().eval()()
        plain, tallied = Opaque(), Opaque()
        plain.eval(revert=False)()
        tallied.eval(tally="blocks", revert=False)()
        self.assertEqual((tallied.y, tallied.z), (plain.y, plain.z))

    def test_a_function_that_may_run_a_child_problem_keeps_the_declared_order(self):
        with mapping():
            HandsItOn().eval()()
        self.assertEqual(blocks_of(HandsItOn().eval(tally="blocks").map), {})

    def test_nothing_tallied_keeps_the_declared_order(self):
        self.assertEqual(blocks_of(Opaque().eval(tally="blocks").map), {})

    def test_another_use_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Opaque().eval(tally="cache")()
        self.assertIn('tally="blocks"', str(caught.exception))


def expected_blocks(rows):
    """`access.blocks`' contract, by networkx: None where a row is not known or two contexts write
    one address; else the strong components of "feeds" (a writer's addresses meet a reader's reads),
    each after the components that feed it, ties by the first member in declared order; a loop when
    it holds more than one context or feeds itself"""
    if any(r is None for r in rows):
        return None
    writer = {}
    for i, (_, writes) in enumerate(rows):
        for a in writes:
            if writer.setdefault(a, i) != i:
                return None
    F = nx.DiGraph()
    F.add_nodes_from(range(len(rows)))
    for i, (_, writes) in enumerate(rows):
        for j, (reads, _) in enumerate(rows):
            if writes & reads:
                F.add_edge(i, j)
    C = nx.condensation(F)
    out = []
    for c in nx.lexicographical_topological_sort(C, key=lambda c: min(C.nodes[c]["members"])):
        members = tuple(sorted(C.nodes[c]["members"]))
        out.append((members, len(members) > 1 or F.has_edge(members[0], members[0])))
    return tuple(out)


def random_rows(rng, n, addresses, duplicate=0.0, unknown=0.0):
    rows = []
    for i in range(n):
        if rng.random() < unknown:
            rows.append(None)
            continue
        reads = frozenset(rng.randrange(addresses) for _ in range(rng.randrange(5)))
        writes = frozenset({2 * i, 2 * i + 1}) if rng.random() < 0.5 else frozenset({2 * i})
        if rng.random() < duplicate and i:
            writes = writes | {2 * rng.randrange(i)}
        rows.append((reads, writes))
    return rows


class TestTheBlocksByMatrix(unittest.TestCase):
    """a pass's blocks (`access.blocks`), from the rows as matrices: F = W R^T, its strong components
    and their order, exactly as the contract says"""

    def test_random_passes(self):
        rng = random.Random(0)
        for k in range(400):
            n = rng.randrange(1, 30)
            duplicate, unknown = (0.05 if k % 7 == 0 else 0.0), (0.02 if k % 11 == 0 else 0.0)
            rows = random_rows(rng, n, 2 * n + 4, duplicate=duplicate, unknown=unknown)
            self.assertEqual(access.blocks(rows), expected_blocks(rows), k)

    def test_a_large_pass(self):
        rng = random.Random(1)
        rows = random_rows(rng, 600, 1300)
        self.assertEqual(access.blocks(rows), expected_blocks(rows))


if __name__ == "__main__":
    unittest.main()
