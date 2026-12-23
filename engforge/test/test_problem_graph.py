"""the problem graph: every @forge class is registered and its declarations verified once per
class; what the classes alone cannot decide is settled when a problem runs; and the graph maps the
names a root reaches"""

from engforge.binding import bind_records
import gc
import sys
import textwrap
import typing
import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentDict, ComponentIterator
from engforge.properties import system_property
from engforge.problem import Scope
from engforge.problem.graph import graph, ProblemGraph, SchemaError, Unknown, SCHEMA_ATTR
import engforge.problem.graph as problem_graph


def forget(*classes):
    """take throwaway test classes out of the process's graph"""
    for cls in classes:
        graph.forget(cls)


def cell(module, source, **names):
    """run `source` the way a notebook runs a cell: its classes are defined in module `module`, so
    running it again defines them again under the same names (`names`: what the cell can see)"""
    ns = {"__name__": module, **names}
    header = "from engforge import System, Component, forge, field, Slot, Solver, Signal, Time\n"
    exec(compile(header + textwrap.dedent(source), f"<{module}>", "exec"), ns)
    return ns


def names(cls, decl, role):
    """the attributes the declaration `decl` of `cls` names in the role `role`"""
    node = ("decl", cls, decl)
    return [v[-1] for _, v, k in graph.G.out_edges(node, keys=True) if k[0] == role]


MODEL = """
    @forge
    class Model(System):
        x: {kind} = field(default={kind}(1))
        v = Solver.declare_var("x")
"""
PIECE = """
    @forge
    class Piece(Component):
        x: float = field(default=1.0)
"""


@forge
class Hot(Component):
    T: float = field(default=300.0)


@forge
class Cold(Component):
    Q: float = field(default=0.0)


@forge
class Wall(System):
    """the slot accepts any component; only some have a T"""

    side: Component = Slot.define(Component)
    T: float = field(default=350.0)
    s = Signal.define("side.T", "T")


@forge
class Cell(Component):
    T: float = field(default=1.0)
    nbr: Component = Slot.define(Component, none_ok=True)


@forge
class Leg(Component):
    dP: float = field(default=0.0)


@forge
class Legs(ComponentDict):
    """members' class given per instance (no component_type default)"""


@forge
class Header(System):
    legs: Legs = Slot.define_iterator(Legs, wide=True)
    dP: float = field(default=2.0)
    s = Signal.define("legs.dP", "dP")


class TestRegistration(unittest.TestCase):
    def test_forge_registers_and_marks_the_graph_unverified(self):
        graph.verify()
        self.assertTrue(graph.verified or graph.unknowns)

        @forge
        class Fresh(Component):
            x: float = field(default=1.0)

        try:
            self.assertIn(Fresh, graph.registry)
            self.assertFalse(graph.verified)
            self.assertNotIn(SCHEMA_ATTR, vars(Fresh))  # scanned lazily, not at import
        finally:
            forget(Fresh)

    def test_the_schema_of_a_class(self):
        sch = graph.schema(Wall)
        self.assertIn("T", sch.fields)
        self.assertIs(sch.slots["side"], Component)
        self.assertEqual(sch.signals["s"].target, "side.T")
        self.assertIn("signal      s: side.T <- T (pre)", repr(sch))


class TestVerification(unittest.TestCase):
    def test_a_signal_naming_the_wrong_kind_raises_when_the_object_is_built(self):
        @forge
        class BadSignal(System):
            x: float = field(default=1.0)
            s = Signal.define("twice", "x")  # a property as a target

            @system_property
            def twice(self) -> float:
                return 2 * self.x

        try:
            with self.assertRaises(SchemaError) as ctx:  # attr_signals validation, restored
                BadSignal()
            self.assertIn("BadSignal.s: signal target 'twice': names a property", str(ctx.exception))
        finally:
            forget(BadSignal)

    def test_an_unknown_naming_the_wrong_kind_raises_when_the_object_is_built(self):
        @forge
        class Bad(System):
            x: float = field(default=1.0)
            label: str = field(default="a")
            v1 = Solver.declare_var("label")  # a str field

        @forge
        class Bad2(System):
            x: float = field(default=1.0)
            v2 = Solver.declare_var("twice")  # a property

            @system_property
            def twice(self) -> float:
                return 2 * self.x

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: at the first problem
                Bad()
            self.assertIn("Bad.v1: unknown 'label': is a str field; it must be int or float", str(ctx.exception))
            with self.assertRaises(SchemaError) as ctx:
                Bad2()
            self.assertIn("Bad2.v2: unknown 'twice': names a property; it must be a field", str(ctx.exception))

            @forge
            class Fine(System):
                x: float = field(default=1.0)

            Fine().eval()()  # an invalid class elsewhere does not stop this problem
            forget(Fine)
        finally:
            forget(Bad, Bad2)

    def test_a_path_that_names_nothing(self):
        g = ProblemGraph()  # a graph of its own: nothing else registered

        @forge
        class Typo(System):
            x: float = field(default=1.0)
            o = Solver.objective("x_squared")

        try:
            g.register(Typo)
            with self.assertRaises(SchemaError) as ctx:
                g.verify()
            self.assertIn("Typo.o: objective 'x_squared': Typo has no field", str(ctx.exception))
        finally:
            forget(Typo)


class TestOrderAndRedefinition(unittest.TestCase):
    def test_a_subclass_defined_after_a_problem_ran_is_taken_into_account(self):
        @forge
        class Side(System):
            side: Component = Slot.define(Component)
            glow: float = field(default=350.0)
            s = Signal.define("side.glow", "glow")

        @forge
        class Elsewhere(System):
            x: float = field(default=1.0)

        try:
            Elsewhere().eval()()  # verifies Side while no registered class has a glow
            self.assertIn(Side, graph.findings)

            @forge
            class Warm(Component):
                glow: float = field(default=300.0)

            # Side was locked as invalid: registering Warm verifies it again
            self.assertEqual(Side(side=Warm()).eval()().dataframe["side.glow"].tolist(), [350.0])
            forget(Warm)
        finally:
            forget(Side, Elsewhere)

    def test_a_class_defined_again_replaces_the_one_before(self):
        bad = cell("cell_replaces", MODEL.format(kind="str"))["Model"]
        good = cell("cell_replaces", MODEL.format(kind="float"))["Model"]
        try:
            self.assertNotIn(bad, graph.registry)
            self.assertEqual([c for c in graph.registry if c.__module__ == "cell_replaces"], [good])
            graph.verify(good())  # the str one's finding went with it
        finally:
            forget(good)

    def test_a_function_run_again_replaces_its_classes(self):
        def model(kind):
            @forge
            class Model(System):
                x: kind = field(default=kind(1))
                v = Solver.declare_var("x")

            return Model

        bad = model(str)  # a mistake, then fixed: the registry keeps the latest of each name
        for _ in range(30):
            good = model(float)
        try:
            mine = [c for c in graph.registry if c.__qualname__ == good.__qualname__]
            self.assertEqual(mine, [good])  # was: 31 classes, kept for good
            self.assertNotIn(bad, graph.findings)  # was: graph.verify() failed on it from then on
            graph.verify(good())
        finally:
            forget(good)

    def test_a_class_replaced_in_the_registry_still_works(self):
        def bank(member):
            @forge
            class Bank(ComponentDict):
                component_type: type = field(default=member)

            return Bank

        hot, cold = bank(Hot), bank(Cold)  # the same name: cold replaces hot in the registry

        @forge
        class Hold(System):
            bank: ComponentDict = Slot.define_iterator(ComponentDict, wide=True)
            T: float = field(default=9.0)
            s = Signal.define("bank.T", "T")

        try:
            h = Hold(bank=hot())
            h.bank["a"] = Hot()
            self.assertEqual(h.eval()().dataframe["bank.a.T"].tolist(), [9.0])
        finally:
            forget(cold, Hold)


class TestObjectChecks(unittest.TestCase):
    """the paths a declaration takes through what is held are checked against the objects there"""

    def test_a_subclass_in_a_slot_that_changes_a_fields_type(self):
        @forge
        class Base(Component):
            T: float = field(default=1.0)

        @forge
        class Worded(Base):
            T: str = field(default="hot")

        @forge
        class Plant(System):
            part: Base = Slot.define(Base)
            v = Solver.declare_var("part.T")

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: could not convert string to float
                Plant(part=Worded()).solve()()
            self.assertIn("Plant.v: unknown 'part.T': is a str field", str(ctx.exception))
        finally:
            forget(Base, Worded, Plant)

    def test_an_unknown_through_a_collection_is_refused_by_name(self):
        @forge
        class Rig(System):
            legs: Legs = Slot.define_iterator(Legs, wide=True)
            v = Solver.declare_var("legs.dP")

        try:
            r = Rig(legs=Legs(component_type=Leg))
            r.legs["a"] = Leg()
            with self.assertRaises(SchemaError) as ctx:  # was: key dP not found
                r.eval()()
            self.assertIn("only a signal target fans out", str(ctx.exception))
        finally:
            forget(Rig)

    def test_a_problem_whose_check_fails_is_not_left_registered(self):
        from engforge.problem import Scope

        w = Wall(side=Hot())
        w.side = Cold()
        with self.assertRaises(SchemaError):
            w.eval()()
        self.assertFalse(bool(graph.active))
        self.assertEqual((graph.active, graph.open_problems), ([], []))


class TestUnknowns(unittest.TestCase):
    def test_a_base_class_slot_is_decided_by_what_it_holds(self):
        graph.verify(Wall(side=Hot()))
        path, wants, reason = graph.unknowns[(Wall, "s", "signal target")]
        self.assertEqual(path, "side.T")
        # a registered subclass has it (which ones the reason names depends on every class the
        # process registered: three at most, sorted, out of the whole suite's)
        self.assertRegex(reason, r"^'T' is on .+, (a subclass|subclasses) of what slot 'side' holds$")

        w = Wall(side=Hot())  # constructs: per-instance validation used to refuse this
        self.assertEqual(w.eval()().dataframe["side.T"].tolist(), [350.0])

        w.side = Cold()
        with self.assertRaises(SchemaError) as ctx:
            w.eval()()
        self.assertIn("Wall.s: signal target 'side.T': the Cold there has no field", str(ctx.exception))

    def test_the_subclasses_a_reason_names_do_not_depend_on_the_order_they_were_made(self):
        """a path on subclasses of what a slot holds: the reason names them by name, sorted (the
        registry holds every class the process imported, in the order it made or forgot them)"""

        @forge
        class Held(Component):
            pass

        @forge
        class Zeta(Held):
            T: float = field(default=1.0)

        @forge
        class Alpha(Held):
            T: float = field(default=2.0)

        @forge
        class Other(Held):  # (another module's class of the same name: named by its module)
            __module__ = "elsewhere"
            T: float = field(default=3.0)

        Other.__name__ = Other.__qualname__ = "Alpha"
        more = []
        try:
            reason = graph._resolve_in(Held, "T", "slot 'side'").reason
            self.assertEqual(
                reason,
                "'T' is on elsewhere.Alpha, test_problem_graph.Alpha and Zeta, subclasses of what "
                "slot 'side' holds",
            )
            graph.forget(Other)
            reason = graph._resolve_in(Held, "T", "slot 'side'").reason
            self.assertEqual(reason, "'T' is on Alpha and Zeta, subclasses of what slot 'side' holds")
            for name in ("Beta", "Gamma"):  # four classes: three named, one more counted
                more.append(forge(type(name, (Held,), {"__annotations__": {"T": float}, "T": field(default=0.0)})))
            reason = graph._resolve_in(Held, "T", "slot 'side'").reason
            self.assertEqual(
                reason, "'T' is on Alpha, Beta, Gamma and 1 more, subclasses of what slot 'side' holds"
            )
            for cls in more + [Zeta]:
                graph.forget(cls)
            reason = graph._resolve_in(Held, "T", "slot 'side'").reason
            self.assertEqual(reason, "'T' is on Alpha, a subclass of what slot 'side' holds")
        finally:
            forget(Held, Zeta, Alpha, Other, *more)

    def test_a_collection_with_members_given_per_instance(self):
        graph.verify(Header(legs=Legs(component_type=Leg)))
        self.assertIsInstance(graph.resolve(Header, "legs.dP"), Unknown)
        h = Header(legs=Legs(component_type=Leg))
        h.legs["a"] = Leg()
        self.assertEqual(h.eval()().dataframe["legs.a.dP"].tolist(), [2.0])


@forge
class Part(Component):
    x: float = field(default=4.0)


@forge
class Holder(System):
    part: Part = Slot.define(Part)
    k: float = field(default=10.0)

    @system_property(cache=True)
    def scaled(self) -> float:
        return self.k * self.part.x


@forge
class Outer(System):
    inner: Holder = Slot.define(Holder)

    @system_property(cache=True)
    def total(self) -> float:
        return 1.0 + self.inner.part.x


@forge
class Row(System):
    a: Cell = Slot.define(Cell)
    b: Cell = Slot.define(Cell)


class TestStructure(unittest.TestCase):
    """what a root reaches, through any number of holders, decides what its caches depend on and
    what its problems answer for"""

    def test_a_component_with_two_holders(self):
        p = Part()
        h1, h2 = Holder(part=p), Holder(part=p)
        self.assertEqual((h1.scaled, h2.scaled), (40.0, 40.0))
        h1.part.x = 7.0
        self.assertEqual((h1.scaled, h2.scaled), (70.0, 70.0))  # h2 read 40: one parent only

    def test_a_system_in_a_slot(self):
        o = Outer(inner=Holder(part=Part(x=2.0)))
        self.assertEqual(o.total, 3.0)
        o.inner.part.x = 14.0
        self.assertEqual(o.total, 15.0)  # read 3: a System had no parent

    def test_a_component_swapped_in_is_followed(self):
        h = Holder(part=Part())
        self.assertEqual(h.scaled, 40.0)
        new = Part(x=1.0)
        h.part = new
        self.assertEqual(h.scaled, 10.0)
        new.x = 2.0
        self.assertEqual(h.scaled, 20.0)

    def test_slots_that_point_back(self):
        a, b = Cell(T=1.0), Cell(T=3.0)
        a.nbr, b.nbr = b, a
        r = Row(a=a, b=b)
        refs = bind_records(r)["attributes"]  # RecursionError before
        self.assertEqual(sorted(k for k in refs if k.endswith(".T")), ["a.T", "b.T"])
        res = r.eval(**{"a.T": 5.0})()
        self.assertEqual(res.dataframe["a.T"].tolist(), [5.0])
        self.assertEqual((a.T, b.T), (1.0, 3.0))  # put back


@forge
class CellList(ComponentIterator):
    """members' class given per instance"""


@forge
class Bag(System):
    items: CellList = Slot.define_iterator(CellList, wide=True)

    @system_property(cache=True, reads=["items.T"])  # (a sum over the members: stated)
    def total(self) -> float:
        return sum(c.T for c in self.items.data)


class TestCopiesAndCollections(unittest.TestCase):
    def test_a_clone_follows_its_own_writes(self):
        h = Holder(part=Part())
        self.assertEqual(h.scaled, 40.0)
        c = h.clone()  # deepcopy: its domain is its own
        c.part.x = 7.0
        self.assertEqual((c.scaled, h.scaled), (70.0, 40.0))  # the clone read 40
        with Scope(c, {}):
            c.part.x = 9.0
            h.part.x = 2.0  # the original is outside the clone's problem
        self.assertEqual((c.part.x, h.part.x), (7.0, 2.0))

    def test_a_system_whose_domain_was_built_pickles(self):
        import pickle

        h = Holder(part=Part())
        self.assertEqual(h.scaled, 40.0)
        back = pickle.loads(pickle.dumps(h))  # cannot pickle 'weakref' before
        back.part.x = 8.0
        self.assertEqual(back.scaled, 80.0)

    def test_every_change_of_a_list_collection_is_followed_and_undone(self):
        b = Bag(items=CellList(component_type=Cell))
        b.items.append(Cell(T=1.0))
        self.assertEqual(b.total, 1.0)
        b.items.extend([Cell(T=2.0)])  # behind the hook before: total stayed 1
        self.assertEqual(b.total, 3.0)
        b.items.insert(0, Cell(T=100.0))
        self.assertEqual(b.total, 103.0)
        b.items.pop(0)
        self.assertEqual(b.total, 3.0)
        late = Cell(T=5.0)
        with Scope(b, {}):
            b.items.extend([late])
            late.T = 55.0
            self.assertEqual(b.total, 58.0)
        self.assertEqual((len(b.items), late.T, b.total), (2, 5.0, 3.0))  # undone, cache follows

    def test_a_shared_component_takes_an_input_by_any_path(self):
        @forge
        class Mid(System):
            leaf: Cell = Slot.define(Cell)

        @forge
        class Top(System):
            m1: Mid = Slot.define(Mid)
            m2: Mid = Slot.define(Mid)

        try:
            leaf = Cell(T=1.0)
            t = Top(m1=Mid(leaf=leaf), m2=Mid(leaf=leaf))
            res = t.eval(**{"m2.leaf.T": 5.0})()  # recorded as m1.leaf: this input was dropped
            self.assertEqual(res.dataframe["m1.leaf.T"].tolist(), [5.0])
            self.assertEqual(leaf.T, 1.0)
        finally:
            forget(Mid, Top)

    def test_a_path_that_names_nothing_raises_when_the_object_is_built(self):
        @forge
        class Typo(System):
            x: float = field(default=1.0)
            v = Solver.declare_var("xx")

        @forge
        class SignalTypo(System):
            x: float = field(default=1.0)
            s = Signal.define("xx", "x")

        try:
            with self.assertRaises(Exception):
                Typo()
            with self.assertRaises(SchemaError) as ctx:
                SignalTypo()
            self.assertIn("SignalTypo.s: signal target 'xx': SignalTypo has no field", str(ctx.exception))
        finally:
            forget(Typo, SignalTypo)

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "typing.Any is a class from 3.11 on; before, input_fields() leaves such a field out",
    )
    def test_an_unknown_on_an_untyped_field(self):
        import typing

        @forge
        class Loose(System):
            x: typing.Any = field(default=1.0)
            v = Solver.declare_var("x")
            o = Solver.objective("sq")

            @system_property
            def sq(self) -> float:
                return (self.x - 3.0) ** 2

        try:
            lo = Loose()
            lo.solve()()  # refused as "a Any field"
            self.assertAlmostEqual(lo.x, 3.0, places=4)
        finally:
            forget(Loose)


class TestLifecycle(unittest.TestCase):
    def test_a_collected_holder_leaves_no_edge_behind(self):
        import gc

        shared = Part()
        for _ in range(20):
            h = Holder(part=shared)
            h.scaled
        del h
        gc.collect()
        Part()  # the next event reaps what was collected
        u = graph.uid(shared)
        self.assertEqual([k for _, _, k in graph.G.in_edges(u, keys=True)], [])

    def test_an_instance_of_a_class_defined_again_is_still_checked(self):
        src = """
            @forge
            class Model(System):
                side: Component = Slot.define(Component, none_ok=True, default_ok=False)
                g: float = field(default=1.0)
                s = Signal.define("side.T", "g")
        """
        old = cell("cell_still_checked", src)["Model"](side=Hot())
        new = cell("cell_still_checked", src)["Model"]
        try:
            old.side = Cold()  # no T: an old instance is checked against what it holds
            with self.assertRaises(SchemaError):
                old.eval()()
        finally:
            forget(new)

    def test_an_old_instance_in_use_keeps_its_class_in_the_map_until_it_goes(self):
        src = """
            @forge
            class Model(System):
                x: float = field(default=1.0)
                y: float = field(default=0.0)
                s = Signal.define("y", "x")
        """
        old_cls = cell("cell_old_instance", src)["Model"]
        old = old_cls()
        new_cls = cell("cell_old_instance", src)["Model"]
        try:
            old.eval()()  # checks an instance of the forgotten class
            old_cls()  # and the construction check of another one
            self.assertTrue(graph.G.nodes[old_cls].get("superseded"))  # in the map with its instance
            self.assertNotIn(old_cls, graph.registry)
            del old
            gc.collect()
            new_cls()  # the next event reaps the collected instances, and the class with them
            self.assertNotIn(old_cls, graph.G)
        finally:
            forget(new_cls)

    def test_objects_of_a_replaced_class_do_not_scan_it_again(self):
        def model():
            @forge
            class Variant(System):
                x: float = field(default=1.0)
                y: float = field(default=0.0)
                s = Signal.define("y", "x")
                v = Solver.declare_var("x")

            return Variant

        first, second = model(), model()  # second replaces first in the registry
        made = []
        real = problem_graph.ClassSchema.__init__

        def counting(sch, cls):
            made.append(cls)
            real(sch, cls)

        problem_graph.ClassSchema.__init__ = counting
        try:
            for _ in range(20):
                first()  # was: a ClassSchema per declaration of every object
            first().eval()()
            self.assertLessEqual(made.count(first), 1)
        finally:
            problem_graph.ClassSchema.__init__ = real
            forget(second)

    def test_a_cell_run_again_and_again_leaves_one_class_of_each_name(self):
        src = """
            @forge
            class Pump(Component):
                w: float = field(default=1.0)

            @forge
            class Loop(System):
                pump: Pump = Slot.define(Pump)
                v = Solver.declare_var("pump.w")
        """
        for _ in range(5):
            ns = cell("cell_again", src)  # no problem in between: the classes are still pending
        try:
            graph.verify(ns["Loop"]())
            mine = [c.__name__ for c in graph.G if isinstance(c, type) and c.__module__ == "cell_again"]
            self.assertEqual(sorted(mine), ["Loop", "Pump"])  # was: a Pump for every run
        finally:
            forget(ns["Loop"], ns["Pump"])


class TestWalk(unittest.TestCase):
    def test_each_component_once_by_its_first_path(self):
        a, b = Cell(), Cell()
        a.nbr, b.nbr = b, a  # slots that point back
        self.assertEqual([prefix for prefix, comp in graph.walk(a)], ["", "nbr."])

    def test_collection_members_by_key(self):
        h = Header(legs=Legs(component_type=Leg))
        h.legs["a"] = Leg()
        self.assertEqual(graph.paths(h)[id(h.legs["a"])], "legs.a")

    def test_a_walk_names_each_object_by_its_shortest_path(self):
        a, b = Cell(), Cell()
        a.nbr, b.nbr = b, a  # b is also a.nbr: a longer path
        r = Row(a=a, b=b)
        self.assertEqual((graph.paths(r)[id(a)], graph.paths(r)[id(b)]), ("a", "b"))
        self.assertEqual([k for k, _ in graph.walk(r, members=False)], ["", "a.", "b."])


@forge
class Impeller(Component):
    w: float = field(default=1.0)
    dP: float = field(default=0.0)

    @system_property
    def head(self) -> float:
        return self.dP - self.w**2


@forge
class Impellers(ComponentDict):
    component_type: type = field(default=Impeller)


@forge
class PumpLoop(System):
    pump: Impeller = Slot.define(Impeller)
    bank: Impellers = Slot.define_iterator(Impellers, wide=True)
    dP: float = field(default=2.0)
    h: float = field(default=0.0)
    s = Signal.define("pump.dP", "dP")
    fan = Signal.define("bank.dP", "dP", combos="spread")
    v = Solver.declare_var("pump.w", combos="flow")
    e = Solver.constraint_equality("pump.head", 0.0, combos="flow")
    hi = Time.integrate("h", "pump.head")

    @Solver.procedure(combos="flow")
    def size(self):
        pass

    @Solver.procedure
    def always(self):
        pass


class TestClassLayer(unittest.TestCase):
    """graph.G maps the classes: their attributes, their declarations, the paths the declarations
    name and the combos they are tagged with"""

    def setUp(self):
        graph.verify(PumpLoop(pump=Impeller(), bank=Impellers()))  # maps what is pending
        self.G = graph.G

    def out(self, node, key):
        return [v for _, v, k in self.G.out_edges(node, keys=True) if k == key]

    def names(self, decl):
        """(role, owner class, attribute) of every path the declaration names (its names edges)"""
        node = ("decl", PumpLoop, decl)
        return {
            (k[0], v[1].__name__, v[2]) for _, v, k in self.G.out_edges(node, keys=True)
            if v[0] == "attr" and k[0] not in ("reads", "writes")
        }

    def test_a_class_and_its_attributes(self):
        G = self.G
        kinds = {v[2]: G.nodes[v]["kind"] for v in self.out(PumpLoop, "has")}
        self.assertEqual((kinds["dP"], kinds["pump"], kinds["bank"]), ("field", "slot", "slot"))
        self.assertEqual(self.out(("attr", PumpLoop, "pump"), "accepts"), [Impeller])
        self.assertEqual(self.out(Impellers, "member_type"), [Impeller])
        self.assertEqual(G.nodes[("attr", Impeller, "head")]["kind"], "property")
        self.assertIs(G.nodes[("attr", Impeller, "head")]["type"], float)
        self.assertEqual(self.out(PumpLoop, "inherits"), [System])

    def test_the_declarations_of_a_class(self):
        kinds = {v[2]: self.G.nodes[v]["kind"] for v in self.out(PumpLoop, "declares")}
        self.assertEqual(
            kinds,
            {
                "s": "signal",
                "fan": "signal",
                "v": "unknown",
                "e": "equation",
                "hi": "integrator",
                "size": "procedure",
                "always": "procedure",
            },
        )

    def test_each_path_a_declaration_names_is_an_edge_to_its_attribute(self):
        source = ("signal source", "PumpLoop", "dP")
        self.assertEqual(self.names("s"), {("signal target", "Impeller", "dP"), source})
        self.assertEqual(self.names("fan"), {("signal target", "Impeller", "dP"), source})
        fan = self.G.get_edge_data(("decl", PumpLoop, "fan"), ("attr", Impeller, "dP"))
        self.assertEqual(fan[("signal target", "bank.dP")]["fan"], True)
        self.assertEqual(self.names("v"), {("unknown", "Impeller", "w")})
        self.assertEqual(self.names("e"), {("lhs", "Impeller", "head")})  # the rhs is a number
        self.assertEqual(
            self.names("hi"), {("integrated state", "PumpLoop", "h"), ("rate", "Impeller", "head")}
        )
        self.assertEqual(self.names("always"), set())  # a procedure names no path: its row is its access edges
        unknown = self.G.get_edge_data(("decl", PumpLoop, "v"), ("attr", Impeller, "w"))[("unknown", "pump.w")]
        self.assertEqual((unknown["path"], unknown["rest"]), ("pump.w", ""))  # decided to the end

    def test_a_path_the_classes_cannot_decide_names_the_slot_it_goes_through(self):
        graph.verify(Wall(side=Hot()))  # Wall.side accepts any component; only some have a T
        edge = self.G.get_edge_data(("decl", Wall, "s"), ("attr", Wall, "side"))[("signal target", "side.T")]
        self.assertEqual((edge["path"], edge["rest"]), ("side.T", "T"))  # was: no edge at all
        graph.verify(Header(legs=Legs(component_type=Leg)))  # members' class given per instance
        edge = self.G.get_edge_data(("decl", Header, "s"), ("attr", Header, "legs"))[("signal target", "legs.dP")]
        self.assertEqual((edge["path"], edge["rest"], edge["fan"]), ("legs.dP", "dP", True))

    def test_a_path_through_collections_of_collections_reaches_the_attribute(self):
        @forge
        class Rows(ComponentDict):
            component_type: type = field(default=Impellers)  # members are collections too

        @forge
        class Plant2(System):
            rows: Rows = Slot.define_iterator(Rows, wide=True)
            dP: float = field(default=2.0)
            s = Signal.define("rows.dP", "dP")

        try:
            graph.verify(Plant2(rows=Rows()))
            edge = self.G.get_edge_data(("decl", Plant2, "s"), ("attr", Impeller, "dP"))
            self.assertEqual((edge[("signal target", "rows.dP")]["rest"], edge[("signal target", "rows.dP")]["fan"]), ("", True))
        finally:
            forget(Rows, Plant2)

    def test_verifying_a_collection_class_again_keeps_its_node(self):
        @forge
        class Pile(ComponentDict):
            total: float = field(default=1.0)
            s = Signal.define("dP", "total")  # into members given per instance: an edge to Pile
            bad = Signal.define("total", "total.x")  # a finding: verified at every registration

        try:
            graph.verify(Hot())  # maps what is pending: Pile

            @forge
            class Another(Component):
                q: float = field(default=0.0)

            graph.verify(Hot())  # Pile verified again
            self.assertEqual(self.G.nodes[Pile].get("kind"), "class")  # was: removed, made again bare
            self.assertIn(ComponentDict, self.out(Pile, "inherits"))
            forget(Another)
        finally:
            forget(Pile)

    def test_unknowns_are_verified_again_when_a_class_registers(self):
        @forge
        class Base1(Component):
            T: float = field(default=1.0)

        @forge
        class Rig1(System):
            p: Base1 = Slot.define(Base1)
            g: float = field(default=1.0)
            s = Signal.define("p.glow", "g")

        hot_part = """
            @forge
            class HotPart(Base1):
                {attr}: float = field(default=1.0)
        """
        first = cell("cell_unknowns", hot_part.format(attr="glow"), Base1=Base1)["HotPart"]
        try:
            graph.verify(Hot())
            self.assertIn((Rig1, "s", "signal target"), graph.unknowns)  # HotPart has a glow
            again = cell("cell_unknowns", hot_part.format(attr="shine"), Base1=Base1)["HotPart"]
            graph.verify(Hot())  # was: Rig1 kept its verdict, made with the HotPart before
            self.assertNotIn((Rig1, "s", "signal target"), graph.unknowns)
            self.assertIn("Rig1.s: signal target 'p.glow'", graph.findings[Rig1][0])
            forget(again)
        finally:
            forget(Base1, Rig1, first)

    def test_the_combos_index_the_declarations(self):
        def tagged(combo):
            return sorted(u[2] for u, _ in self.G.in_edges(("combo", combo)) if u[1] is PumpLoop)

        self.assertEqual(tagged("*"), ["always", "s"])  # untagged: part of every problem
        self.assertEqual(tagged("flow"), ["e", "size", "v"])
        self.assertEqual(tagged("spread"), ["fan"])
        self.assertEqual(tagged("time"), ["hi"])

    def test_combos_and_variables_are_names_without_the_spaces_around_them(self):
        @forge
        class Spaced(System):
            x: float = field(default=5.0)
            y: float = field(default=0.0)
            s = Signal.define("y", "x", combos="flow, design")

        @forge
        class Two(System):
            x: float = field(default=0.0)
            y: float = field(default=0.0)
            vx = Solver.declare_var("x")
            vy = Solver.declare_var("y")
            ex = Solver.constraint_equality("rx")
            ey = Solver.constraint_equality("ry")

            @system_property
            def rx(self) -> float:
                return self.x - 1.0

            @system_property
            def ry(self) -> float:
                return self.y - 2.0

        try:
            sp = Spaced()
            self.assertEqual(sp.eval(combos="design")().dataframe["y"].tolist(), [5.0])  # was: [0.0]
            self.assertEqual(sp.eval(combos=" flow ,  design ")().dataframe["y"].tolist(), [5.0])
            graph.verify(sp)
            index = sorted(v[1] for v in self.out(("decl", Spaced, "s"), "tagged"))
            self.assertEqual(index, ["default", "design", "flow", "signals"])  # as a selection matches
            # combos= names the unknowns and the equations to take, by their names
            df = Two().solve(combos="x, y, ex, ey")().dataframe
            self.assertAlmostEqual(df["x"].iloc[-1], 1.0, places=6)
            self.assertAlmostEqual(df["y"].iloc[-1], 2.0, places=6)
        finally:
            forget(Spaced, Two)

    def test_a_class_defined_again_leaves_no_nodes_behind(self):
        src = """
            @forge
            class Again(System):
                x: float = field(default=1.0)
                v = Solver.declare_var("x", combos="only_again")
        """
        first = cell("cell_again_nodes", src)["Again"]
        graph.verify(first())
        gc.collect()  # the instance (in a cycle with its declarations) goes: its node is reaped
        second = cell("cell_again_nodes", src)["Again"]
        try:
            self.assertNotIn(first, self.G)
            self.assertFalse([n for n in self.G if isinstance(n, tuple) and n[1] is first])
            graph.verify(second())
            self.assertIn(("combo", "only_again"), self.G)
        finally:
            gc.collect()
            forget(second)
        self.assertNotIn(second, self.G)
        self.assertNotIn(("combo", "only_again"), self.G)  # nothing is tagged with it any more

    def test_a_class_defined_again_stays_while_a_slot_accepts_it(self):
        old = cell("cell_piece", PIECE)["Piece"]

        @forge
        class Keeps(System):
            piece: Component = Slot.define(old)
            v = Solver.declare_var("piece.x")

        new = None
        try:
            graph.verify(Keeps(piece=old()))
            gc.collect()  # those instances go: only Keeps keeps the old class in the map
            new = cell("cell_piece", PIECE)["Piece"]  # replaces old in the registry; Keeps accepts old
            self.assertTrue(self.G.nodes[old]["superseded"])
            self.assertTrue(self.G.has_edge(("decl", Keeps, "v"), ("attr", old, "x"), key=("unknown", "piece.x")))
            forget(Keeps)
            self.assertNotIn(old, self.G)  # gone with the last class that accepted it
        finally:
            forget(Keeps, *([new] if new else []))

    def test_a_forgotten_class_that_a_new_class_accepts_comes_back_superseded(self):
        old = cell("cell_back", PIECE)["Piece"]
        new = cell("cell_back", PIECE)["Piece"]  # nothing accepted old: it left the map

        @forge
        class Late(System):
            piece: Component = Slot.define(old)  # defined with the old class object

        try:
            self.assertNotIn(old, self.G)
            graph.verify(Late(piece=old()))
            self.assertTrue(self.G.nodes[old].get("superseded"))  # was: back as a live class
            forget(Late)
            self.assertNotIn(old, self.G)
        finally:
            forget(Late, new)


@forge
class Housing(System):
    """a slot its subclasses declare through"""

    comp: Impeller = Slot.define(Impeller)
    y: float = field(default=3.0)


class TestSubclasses(unittest.TestCase):
    """a subclass adds declarations through what it inherits, or replaces what it inherits"""

    def test_a_subclass_declares_through_an_inherited_slot(self):
        @forge
        class Adds(Housing):
            s = Signal.define("comp.dP", "y")
            v = Solver.declare_var("comp.w")
            hi = Time.integrate("y", "comp.head")

        try:
            a = Adds()  # was: 'Adds' object has no attribute 'comp' (built before its slot)
            self.assertEqual(a.eval()().dataframe["comp.dP"].tolist(), [3.0])
        finally:
            forget(Adds)

    def test_a_subclass_redeclares_an_inherited_signal_unknown_and_integrator(self):
        @forge
        class Tank0(System):
            x: float = field(default=1.0)
            y: float = field(default=2.0)
            h: float = field(default=0.0)
            s = Signal.define("x", "y")
            v = Solver.declare_var("x")
            hi = Time.integrate("h", "x")

        @forge
        class Tank1(Tank0):
            s = Signal.define("y", "x")  # the other way
            v = Solver.declare_var("y")
            hi = Time.integrate("h", "y")

        try:
            t = Tank1()  # was: 'member_descriptor' object has no attribute 'target'
            graph.verify(t)
            self.assertEqual(names(Tank1, "s", "signal target"), ["y"])
            self.assertEqual(names(Tank1, "v", "unknown"), ["y"])
            self.assertEqual(names(Tank1, "hi", "rate"), ["y"])
            self.assertEqual(t.eval()().dataframe["y"].tolist(), [1.0])  # y <- x
        finally:
            forget(Tank0, Tank1)

    def test_a_field_or_a_signal_replaces_an_inherited_procedure(self):
        @forge
        class Steps(System):
            x: float = field(default=1.0)
            y: float = field(default=0.0)

            @Solver.procedure
            def size(self):
                self.y = -1.0

            @Solver.procedure
            def step(self):
                self.y = -2.0

        @forge
        class Replaced(Steps):
            size: float = field(default=2.0)  # a field now
            step = Signal.define("y", "x")  # a signal now

        try:
            self.assertEqual(Replaced.procedures_classdef(), {})
            r = Replaced()
            graph.verify(r)
            self.assertEqual(graph.G.nodes[("decl", Replaced, "step")]["kind"], "signal")
            self.assertNotIn(("decl", Replaced, "size"), graph.G)
            self.assertEqual(r.eval()().dataframe["y"].tolist(), [1.0])  # was: 'float' has no __self__
        finally:
            forget(Steps, Replaced)

    def test_a_procedure_an_inherited_field_shadows_is_refused_by_name(self):
        @forge
        class Sized(System):
            size: float = field(default=2.0)
            y: float = field(default=0.0)

        @forge
        class Resized(Sized):
            @Solver.procedure
            def size(self):  # an instance's `size` is the field's value: this never runs
                self.y = 1.0

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: dropped without a word
                Resized().eval()()
            self.assertIn("Resized.size: procedure: the field 'size'", str(ctx.exception))
        finally:
            forget(Sized, Resized)

    def test_a_collection_class_with_its_own_declaration_builds(self):
        @forge
        class Fans(ComponentDict):
            component_type: type = field(default=Leg)
            total: float = field(default=4.0)
            s = Signal.define("dP", "total")  # into every member

        try:
            Fans()  # was: 'Fans' object has no attribute 'data' (its truth was its length)
        finally:
            forget(Fans)


class TestConstructionChecks(unittest.TestCase):
    """a signal's and an integrator's paths are checked when the object is built, against the
    objects it holds then; a path through an empty slot is checked when a problem runs"""

    def test_a_holder_built_before_the_class_that_fills_its_slot(self):
        @forge
        class Early(System):
            side: Component = Slot.define(Component, none_ok=True, default_ok=False)
            g: float = field(default=2.0)
            s = Signal.define("side.glow", "g")

        try:
            e = Early()  # was refused: no registered class had a glow yet

            @forge
            class Glowing(Component):
                glow: float = field(default=1.0)

            e.side = Glowing()
            self.assertEqual(e.eval()().dataframe["side.glow"].tolist(), [2.0])
            forget(Glowing)
        finally:
            forget(Early)

    def test_a_component_without_the_target_is_refused_when_built(self):
        with self.assertRaises(SchemaError) as ctx:  # was built, and refused at the first problem
            Wall(side=Cold())
        self.assertIn("Wall.s: signal target 'side.T': the Cold there has no field", str(ctx.exception))

    def test_a_declaration_is_checked_under_the_name_its_class_gave_it(self):
        to_twice = Signal.define("twice", "x")  # a property as a target

        @forge
        class First(System):
            x: float = field(default=1.0)
            s = to_twice

            @system_property
            def twice(self) -> float:
                return 2 * self.x

        try:
            with self.assertRaises(SchemaError) as ctx:

                @forge
                class Second(System):
                    x: float = field(default=1.0)
                    other = to_twice  # (it belongs to one class: no second one renames it)

            self.assertIn("Second.other: this Signal declaration is declared in First as 's'", str(ctx.exception))
            with self.assertRaises(SchemaError) as ctx:
                First()
            self.assertIn("First.s: signal target 'twice'", str(ctx.exception))
        finally:
            forget(First)

    def test_held_objects_that_have_the_attribute_are_not_refused_by_their_classes(self):
        @forge
        class Leaf1(Component):
            T: float = field(default=1.0)

        @forge
        class Mid1(Component):
            inner: Component = Slot.define(Component)

        @forge
        class Top1(System):
            side: Component = Slot.define(Component)
            g: float = field(default=5.0)
            s = Signal.define("side.inner.T", "g")  # two slots typed by a base class

        @forge
        class Shiny(Hot):  # a subclass with a property of its own
            @system_property
            def q(self) -> float:
                return 5.0

        @forge
        class Lamp(System):
            part: Hot = Slot.define(Hot)
            y: float = field(default=0.0)
            s = Signal.define("y", "part.q")

        try:
            top = Top1(side=Mid1(inner=Leaf1()))  # was refused at the first problem by the classes
            self.assertEqual(top.eval()().dataframe["side.inner.T"].tolist(), [5.0])
            self.assertEqual(Lamp(part=Shiny()).eval()().dataframe["y"].tolist(), [5.0])
        finally:
            forget(Leaf1, Mid1, Top1, Shiny, Lamp)

    def test_an_unknown_through_a_slot_is_checked_when_the_object_is_built(self):
        @forge
        class Body(Component):
            m: float = field(default=1.0)

        @forge
        class Unk(System):
            body: Body = Slot.define(Body)
            v = Solver.declare_var("body.T")

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: "key T not found"
                Unk()
            self.assertIn("Unk.v: unknown 'body.T': the Body there has no field", str(ctx.exception))
        finally:
            forget(Body, Unk)

    def test_a_wrong_value_in_a_slot_is_named_as_such(self):
        with self.assertRaises(SchemaError) as ctx:  # was: "the float there has no field ... 'T'"
            Wall(side=5.0)
        self.assertIn("Wall.s: signal target 'side.T': the slot 'side' holds 5.0", str(ctx.exception))

    def test_a_field_that_is_not_an_input_is_named_as_such(self):
        @forge
        class Opt(System):
            a: typing.Optional[float] = field(default=1.0)
            b: float = field(default=2.0)
            s = Signal.define("a", "b")

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: "Opt has no field ... 'a'"
                Opt()
            self.assertIn("Opt.s: signal target 'a': the field 'a' is typed", str(ctx.exception))
        finally:
            forget(Opt)


@forge
class Tray(ComponentDict):
    component_type: type = field(default=Leg)
    total: float = field(default=7.0)


class TestProblemStartChecks(unittest.TestCase):
    """when a problem starts, a path through an empty slot or an empty collection is checked by
    the classes: what no class can complete is refused by name (building waits for the component)"""

    def test_a_path_through_an_empty_slot_no_class_can_complete(self):
        @forge
        class Part9(Component):
            x: float = field(default=1.0)

        @forge
        class Optional9(System):
            side: Part9 = Slot.define(Part9, none_ok=True, default_ok=False)
            g: float = field(default=1.0)
            s = Signal.define("side.T", "g")

        try:
            o = Optional9()  # builds: the slot is empty, a later class may complete the path
            with self.assertRaises(SchemaError) as ctx:  # was: run without the signal, no word
                o.eval()()
            msg = str(ctx.exception)
            self.assertIn("Optional9.s: signal target 'side.T': the slot 'side' is empty", msg)
            self.assertIn("Part9 has no field, property or slot 'T'", msg)
        finally:
            forget(Part9, Optional9)

    def test_an_unknown_into_an_empty_collection_is_refused(self):
        @forge
        class Rack9(System):
            tray: Tray = Slot.define_iterator(Tray, wide=True)
            v = Solver.declare_var("tray.dP")

        try:
            with self.assertRaises(SchemaError) as ctx:  # was: solved without it, no word
                Rack9(tray=Tray()).solve()()
            self.assertIn("only a signal target fans out", str(ctx.exception))
        finally:
            forget(Rack9)

    def test_a_path_to_an_empty_collections_own_attribute(self):
        @forge
        class Rack8(System):
            tray: Tray = Slot.define_iterator(Tray, wide=True)
            g: float = field(default=0.0)
            s = Signal.define("g", "tray.total")  # the collection's own field

        try:  # was: g stayed 0.0 until the collection had a member
            self.assertEqual(Rack8(tray=Tray()).eval()().dataframe["g"].tolist(), [7.0])
        finally:
            forget(Rack8)


class TestReverification(unittest.TestCase):
    """a class's verdicts are verified again when a class that can change them registers or is
    forgotten, and only then"""

    def test_registering_a_class_verifies_again_only_what_it_can_change(self):
        @forge
        class Base5(Component):
            T: float = field(default=1.0)

        @forge
        class Holder5a(System):
            p: Base5 = Slot.define(Base5)
            g: float = field(default=1.0)
            s = Signal.define("p.glow", "g")

        @forge
        class Holder5b(System):
            q: Base5 = Slot.define(Base5)
            h: float = field(default=1.0)
            s = Signal.define("q.glow", "h")

        holders = [Holder5a, Holder5b]

        @forge
        class Glow5(Base5):
            glow: float = field(default=1.0)

        try:
            graph.verify(Hot())  # all verified: their paths are unknown (Glow5 has a glow)

            @forge
            class Elsewhere5(Component):  # not a Base5: cannot change what p.glow names
                q: float = field(default=0.0)

            self.assertFalse(set(holders) & set(graph.pending))  # was: every class with an unknown
            graph.verify(Hot())

            @forge
            class Glow6(Base5):  # a Base5: can
                shine: float = field(default=1.0)

            self.assertLessEqual({Glow6, *holders}, set(graph.pending))
            forget(Elsewhere5, Glow6)
        finally:
            forget(Base5, Glow5, *holders)

    def test_forgetting_a_class_verifies_again_what_it_completed(self):
        @forge
        class Base7(Component):
            T: float = field(default=1.0)

        @forge
        class Rig7(System):
            p: Base7 = Slot.define(Base7)
            g: float = field(default=1.0)
            s = Signal.define("p.glow", "g")

        @forge
        class Glow7(Base7):
            glow: float = field(default=1.0)

        try:
            graph.verify(Hot())
            self.assertIn((Rig7, "s", "signal target"), graph.unknowns)
            forget(Glow7)
            graph.verify(Hot())  # was: Rig7 kept the verdict Glow7 made
            self.assertNotIn((Rig7, "s", "signal target"), graph.unknowns)
            self.assertIn(Rig7, graph.findings)
        finally:
            forget(Base7, Rig7, Glow7)

    def test_a_collection_of_components_in_a_component_slot(self):
        @forge
        class AnyBag(ComponentDict):
            component_type: type = field(default=Component)

        @forge
        class Holder6(System):
            bag: AnyBag = Slot.define_iterator(AnyBag, wide=True)
            loose: Legs = Slot.define_iterator(Legs, wide=True)
            T: float = field(default=3.0)
            s1 = Signal.define("loose.glow", "T")  # an unknown: members given per instance
            s2 = Signal.define("bag.glow", "T")

        @forge
        class Lamp6(Component):
            glow: float = field(default=0.0)

        try:
            h = Holder6(bag=AnyBag(), loose=Legs(component_type=Lamp6))
            h.bag["a"], h.loose["b"] = Lamp6(), Lamp6()
            for _ in range(3):  # was: RecursionError at the first problem after every new class
                self.assertEqual(h.eval()().dataframe[["bag.a.glow", "loose.b.glow"]].values.tolist(), [[3.0, 3.0]])

                @forge
                class Another6(Component):
                    q: float = field(default=0.0)

                forget(Another6)
        finally:
            forget(AnyBag, Holder6, Lamp6)

    def test_a_deep_path_through_slots_typed_by_a_base_class_resolves_once_per_step(self):
        @forge
        class Nest(Component):
            inner: Component = Slot.define(Component, none_ok=True, default_ok=False)

        @forge
        class Deep(System):
            side: Component = Slot.define(Component, none_ok=True, default_ok=False)
            g: float = field(default=1.0)
            s = Signal.define("side.inner.inner.inner.TYPO", "g")

        calls = []
        real = ProblemGraph._resolve

        def counting(self, cls, path):
            calls.append((cls, path))
            return real(self, cls, path)

        ProblemGraph._resolve = counting
        try:
            graph.verify(Hot())  # was: millions of resolutions, seconds
            self.assertEqual(len(calls), len(set(calls)))  # each (class, path) resolved once
            self.assertIn(Deep, graph.findings)
        finally:
            ProblemGraph._resolve = real
            forget(Nest, Deep)


if __name__ == "__main__":
    unittest.main()
