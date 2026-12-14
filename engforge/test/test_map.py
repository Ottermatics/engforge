"""The problem map (Phase D3-D6): `graph.map(root, problem=None, stance="pessimistic")` is a
networkx.MultiDiGraph of everything a root reaches -- attributes, declarations, procedures, the time
axis -- with read and write edges, each keyed by where the fact came from: declared, spec (reads= /
writes=), static (the inspector), observed (a run observed), assumed (the pessimistic stance)."""

import json
import unittest
import warnings

import networkx as nx

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.problem_graph import graph, SchemaError
from engforge.inspection import MapWarning
from engforge.xdsm import xdsm

warnings.simplefilter("ignore", MapWarning)


@forge
class Leaf(Component):
    x: float = field(default=1.0, units="m")
    v: float = field(default=0.5, units="m/s")
    move = Time.integrate("x", "v")

    @system_property(units="m")
    def twice(self) -> float:
        return 2 * self.x


@forge
class Root(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    leaf: Leaf = Slot.define(Leaf)

    feed = Signal.define("c", "leaf.twice")  # c <- leaf.twice
    av = Solver.declare_var("a", combos="fit")
    eq = Solver.con_eq("b", 3.0, combos="fit")

    @system_property
    def total(self) -> float:
        return self.a + self.leaf.x

    @Solver.procedure(writes=["b"])
    def set_b(self):
        self.b = self.total * 2

    @system_property
    def odd(self) -> float:
        return self.__dict__["a"]  # opaque: reaches storage by name (flagged computed)


def at(m):
    """dotted path -> node"""
    return {d["path"]: n for n, d in m.nodes(data=True)}


def has(m, a, b, kind, source):
    nodes = at(m)
    return m.has_edge(nodes[a], nodes[b], key=(kind, source))


class TestNodes(unittest.TestCase):
    def test_every_attribute_declaration_and_axis(self):
        r = Root(leaf=Leaf())
        m = graph.map(r)
        self.assertIsInstance(m, nx.MultiDiGraph)
        kinds = {d["path"]: d["kind"] for _, d in m.nodes(data=True)}
        for path, kind in (("a", "field"), ("leaf", "slot"), ("leaf.x", "field"), ("total", "property"),
                           ("leaf.twice", "property"), ("feed", "signal"), ("av", "unknown"),
                           ("eq", "equation"), ("set_b", "procedure"), ("leaf.move", "integrator"),
                           ("time", "axis")):
            self.assertEqual(kinds.get(path), kind, path)
        node = at(m)["leaf.x"]
        self.assertEqual(node, (graph.uid(r.leaf), "x"))  # keyed (uid, name)
        self.assertEqual(m.nodes[node]["units"], "m")  # a declared unit rides on its node
        self.assertEqual(m.nodes[at(m)["time"]]["units"], "s")

    def test_one_node_per_object_with_two_holders(self):
        leaf = Leaf()

        @forge
        class Twice(System):
            one: Leaf = Slot.define(Leaf)
            two: Leaf = Slot.define(Leaf)

        m = graph.map(Twice(one=leaf, two=leaf))
        xs = [n for n, d in m.nodes(data=True) if n == (graph.uid(leaf), "x")]
        self.assertEqual(len(xs), 1)
        self.assertEqual(m.nodes[xs[0]]["path"], "one.x")  # by its shortest path


class TestSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Root(leaf=Leaf())
        cls.m = graph.map(cls.r)

    def test_declared(self):
        m = self.m
        self.assertTrue(has(m, "leaf.twice", "feed", "read", "declared"))
        self.assertTrue(has(m, "feed", "c", "write", "declared"))
        self.assertTrue(has(m, "av", "a", "write", "declared"))
        self.assertTrue(has(m, "b", "eq", "read", "declared"))
        self.assertTrue(has(m, "leaf.v", "leaf.move", "read", "declared"))
        self.assertTrue(has(m, "leaf.move", "leaf.x", "write", "declared"))
        self.assertTrue(has(m, "leaf.move", "time", "along", "declared"))

    def test_static(self):
        m = self.m
        self.assertTrue(has(m, "a", "total", "read", "static"))
        self.assertTrue(has(m, "leaf.x", "total", "read", "static"))
        self.assertTrue(has(m, "total", "set_b", "read", "static"))
        self.assertTrue(has(m, "set_b", "b", "write", "static"))
        self.assertTrue(has(m, "leaf.x", "leaf.twice", "read", "static"))

    def test_spec(self):
        self.assertTrue(has(self.m, "set_b", "b", "write", "spec"))

    def test_observed(self):
        pb = Root(leaf=Leaf()).eval(observe=True)
        pb()
        for problem in (pb, pb.result):
            m = graph.map(pb.system, problem=problem)
            self.assertTrue(has(m, "set_b", "b", "write", "observed"))
            self.assertTrue(has(m, "feed", "c", "write", "observed"))
            # (property reads are observed; a field read is not)
            self.assertTrue(has(m, "leaf.twice", "feed", "read", "observed"))
            self.assertTrue(has(m, "total", "set_b", "read", "observed"))

    def test_call_site_expressions(self):
        r = Root(leaf=Leaf())
        pb = r.solve(vars="a", obj="total + leaf.x")
        m = graph.map(r, problem=pb)
        self.assertTrue(has(m, "vars=", "a", "write", "declared"))
        self.assertTrue(has(m, "total", "obj=", "read", "declared"))
        self.assertTrue(has(m, "leaf.x", "obj=", "read", "declared"))
        pb()  # (run it: a problem built and dropped warns)


class TestStance(unittest.TestCase):
    def test_pessimistic_assumes_for_flagged_functions(self):
        r = Root(leaf=Leaf())
        m = graph.map(r)  # pessimistic by default
        attrs = [p for p, n in at(m).items() if m.nodes[n]["kind"] in ("field", "property", "slot")]
        self.assertTrue(has(m, "<everything>", "odd", "read", "assumed"))
        for path in attrs + ["time"]:
            self.assertTrue(has(m, path, "<everything>", "read", "assumed"), path)
            self.assertTrue(nx.has_path(m, at(m)[path], at(m)["odd"]), path)  # it reads them all
        # covered functions are never assumed
        self.assertFalse(any(k == ("read", "assumed") for _, v, k in m.in_edges(at(m)["total"], keys=True)))

    def test_assumed_edges_grow_with_the_model(self):
        from engforge.component_collections import ComponentDict

        @forge
        class Cell(Component):
            t: float = field(default=1.0)

            @system_property
            def hidden(self) -> float:
                return self.__dict__["t"]  # flagged (opaque: storage by name)

        @forge
        class Cells(ComponentDict):
            component_type = Cell

        @forge
        class Farm(System):
            cells = Slot.define_iterator(Cells)

        sizes = {}
        for n in (20, 80):
            farm = Farm(cells=Cells(component_type=Cell))
            for i in range(n):
                farm.cells[f"c{i}"] = Cell()
            sizes[n] = graph.map(farm).number_of_edges()
        self.assertLess(sizes[80], 5 * sizes[20])  # linear (4x the cells), not quadratic (16x)

    def test_optimistic_assumes_nothing(self):
        m = graph.map(Root(leaf=Leaf()), stance="optimistic")
        self.assertFalse([k for *_, k in m.edges(keys=True) if k[1] == "assumed"])

    def test_flagged_procedure_assumed_to_write_every_field(self):
        @forge
        class Flagged(System):
            p: float = field(default=1.0)
            q: float = field(default=2.0)

            @Solver.procedure
            def stash(self):
                self.__dict__["p"] = 3.0  # opaque write (flagged): the stance assumes every field

        m = graph.map(Flagged())
        self.assertTrue(has(m, "stash", "<every field>", "write", "assumed"))
        self.assertTrue(has(m, "<every field>", "p", "write", "assumed"))
        self.assertTrue(has(m, "<every field>", "q", "write", "assumed"))

    def test_unknown_stance_refused(self):
        with self.assertRaises(ValueError):
            graph.map(Root(leaf=Leaf()), stance="hopeful")


class TestSpecRows(unittest.TestCase):
    def test_a_stated_path_naming_nothing_is_refused(self):
        @forge
        class BadRead(System):
            a: float = field(default=1.0)

            @system_property(reads=["nope"])
            def g(self) -> float:
                return self.a

        @forge
        class BadWrite(System):
            a: float = field(default=1.0)
            leaf: Leaf = Slot.define(Leaf)

            @Solver.procedure(writes=["leaf.nope"])
            def p(self):
                self.a = 2.0

        try:
            for model in (BadRead(), BadWrite(leaf=Leaf())):
                with self.subTest(type(model).__name__):
                    with self.assertRaises(SchemaError):
                        graph.map(model)
                    with self.assertRaises(SchemaError):
                        model.eval()()
        finally:  # (their findings would stand in every later graph.verify())
            graph.forget(BadRead)
            graph.forget(BadWrite)

    def test_a_stated_write_of_a_property_is_refused(self):
        @forge
        class WritesProperty(System):
            a: float = field(default=1.0)

            @system_property
            def g(self) -> float:
                return self.a

            @Solver.procedure(writes=["g"])
            def p(self):
                self.a = 2.0

        try:
            with self.assertRaises(SchemaError):
                WritesProperty().eval()()
        finally:
            graph.forget(WritesProperty)

    def test_a_stated_read_of_the_clock_is_accepted(self):  # (review of D: F6)
        @forge
        class Clocked(System):
            a: float = field(default=1.0)
            leaf: Leaf = Slot.define(Leaf)

            @system_property(reads=["time", "leaf.time", "a"])
            def g(self) -> float:
                return getattr(self, "a") * self.time

        model = Clocked(leaf=Leaf())
        m = graph.map(model)
        model.eval()()
        self.assertTrue(has(m, "time", "g", "read", "spec"))

    def test_an_empty_stated_path_is_refused(self):  # (review of D: F7)
        with self.assertRaises(ValueError):
            system_property(reads=[""])
        self.assertEqual(system_property(reads="a, b ,").reads, ("a", "b"))  # a comma string's tail

    def test_fans_allowed(self):
        @forge
        class Leaves(ComponentDict):
            component_type = Leaf

        @forge
        class Fan(System):
            leaves = Slot.define_iterator(Leaves)

            @system_property(reads=["leaves.x"])
            def biggest(self) -> float:
                return max((leaf.x for leaf in self.leaves.values()), default=0.0)

        f = Fan(leaves=Leaves(component_type=Leaf))
        f.leaves["one"], f.leaves["two"] = Leaf(), Leaf(x=3.0)
        m = graph.map(f)
        self.assertTrue(has(m, "leaves.one.x", "biggest", "read", "spec"))
        self.assertTrue(has(m, "leaves.two.x", "biggest", "read", "spec"))
        f.eval()()


class TestReport(unittest.TestCase):
    def test_report_lists_what_the_map_cannot_follow(self):
        text = graph.report(Root(leaf=Leaf()))
        self.assertIn("Root.odd (getter): computed", text)
        self.assertIn("@system_property(reads=[...])", text)


class TestXdsm(unittest.TestCase):
    def test_without_a_map_unchanged(self):
        r = Root(leaf=Leaf())
        self.assertEqual(json.dumps(xdsm(r, combos="fit")), json.dumps(xdsm(r, combos="fit", map=None)))

    def test_a_map_adds_procedure_edges_and_getter_reads(self):
        r = Root(leaf=Leaf())
        plain = xdsm(r, combos="fit")
        mapped = xdsm(r, combos="fit", map=graph.map(r, stance="optimistic"))
        names = lambda doc: {(e["from"], e["to"]) for e in doc["edges"]}
        self.assertTrue(names(plain) < names(mapped))
        self.assertIn(("p_set_b", "system"), names(mapped))  # the procedure writes b on the system
        self.assertIn(("c_leaf", "system"), names(mapped))  # total (system) reads leaf.x


if __name__ == "__main__":
    unittest.main()
