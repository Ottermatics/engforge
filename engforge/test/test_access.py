"""The access map's static rule (`engforge.access`): the row a getter reads, and the rows a procedure
reads and writes, as attribute paths of its object, read off the function's source. A function the
rule cannot follow is refused, with the reason and the line, never given a row that misses a read.

Each shape of model code either gives the row or is refused: a chain that ends at a component or
at a container is refused, as is a local alias of one changed in place. Refusing is always safe."""

import functools
import os
import sys
import types
import unittest
import warnings
from unittest import mock

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.problem.graph import graph, SchemaError
from engforge.problem import IllegalArgument, Scope
from engforge import access
from engforge.access import ArrangementMap, MapWarning, Row, Refusal, addresses, mapping, row_of, reach, REASONS


def row(reads=(), writes=(), opens=False):
    return Row(frozenset(reads), frozenset(writes), opens)


EXPECT = {}


def want(exp):
    """the row (or the reason of the refusal) the rule gives the function below"""

    def deco(fn):
        name = getattr(fn, "__name__", None) or getattr(getattr(fn, "fget", None), "__name__", None)
        EXPECT[name] = exp
        return fn

    return deco


@forge
class Comp(Component):
    x: float = field(default=1.0)
    y: float = field(default=2.0)
    vals: list = field(factory=list)


@forge
class Sub(Comp):
    extra: float = field(default=3.0)

    def bump(self):
        self.y = self.y + 1.0


@forge
class Inner(Component):
    deep: Comp = Slot.define(Comp)
    z: float = field(default=0.0)


@forge
class H(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    c: float = field(default=3.0)
    lst: list = field(factory=list)
    grid: list = field(factory=list)
    d: dict = field(factory=dict)
    arr: object = field(default=None)
    comp: Comp = Slot.define(Comp)
    alt: Comp = Slot.define(Comp)
    inner: Inner = Slot.define(Inner)

    CACHE = {}  # class-level cache (not a field)
    K = 2.0  # class constant

    # ---------- helpers ----------
    def h_a(self):
        return self.a

    def h_cycle1(self, n=1):
        v = self.__dict__["c"]  # reaches storage by name
        return v + (self.h_cycle2(n - 1) if n > 0 else 0)

    def h_cycle2(self, n=1):
        return self.b + (self.h_cycle1(n) if n > 0 else 0)

    @property
    def lst_view(self):
        return self.lst

    def get_lst(self):
        return self.lst

    # ---------- getters ----------
    @want(row({"a", "b"}))
    @system_property
    def g_cond(self) -> float:
        if self.a > 0:
            return self.a
        return self.b

    @want(row({"a"}))
    @system_property
    def g_walrus(self) -> float:
        return (v := self.a) * 2

    @want(row({"a", "b"}))
    @system_property
    def g_fstr(self) -> float:
        return float(len(f"{self.a}{self.b!r}"))

    @want(row({"inner.deep.x"}))
    @system_property
    def g_slotslot(self) -> float:
        return self.inner.deep.x

    @want(row({"a"}))
    @system_property
    def g_helper(self) -> float:
        return self.h_a() * 2

    @want("computed")  # through h_cycle1
    @system_property
    def g_cyc_first(self) -> float:
        return self.h_cycle1()

    @want("computed")  # h_cycle2 calls h_cycle1
    @system_property
    def g_cyc_second(self) -> float:
        return self.h_cycle2()

    @want(row({"a"}))
    @system_property
    def g_try(self) -> float:
        try:
            return self.a
        except Exception:
            return 0.0

    @want("component")  # a component can be aliased
    @system_property
    def g_boolop_alias(self) -> float:
        c = self.comp or self.alt
        return c.x

    @want("method-call")
    @system_property
    def g_sub_method(self) -> float:
        self.comp.bump()
        return 1.0

    @want(row({"a", "K"}))  # a class constant is read by its name (a subclass may make it a field)
    @system_property
    def g_class_const(self) -> float:
        return self.a * self.K

    # ---------- procedures ----------
    @want(row({"a"}, {"a"}))
    @Solver.procedure
    def p_aug(self):
        self.a += 1.0

    @want(row((), {"a", "b"}))
    @Solver.procedure
    def p_tuple(self):
        self.a, self.b = 1.0, 2.0

    @want(row({"a"}, {"b"}))
    @Solver.procedure
    def p_early(self):
        if self.a < 0:
            return
        self.b = 1.0

    @want(row({"comp.x"}, {"comp.x"}))
    @Solver.procedure
    def p_slot_aug(self):
        self.comp.x += 1.0

    @want("container")
    @Solver.procedure
    def p_nested_subscript(self):
        self.grid[0][1] = 5.0

    @want("container")
    @Solver.procedure
    def p_subscript_attr(self):
        self.d["k"].value = 3.0

    @want("container")
    @Solver.procedure
    def p_alias_iadd(self):
        lst = self.lst
        lst += [1.0]

    @want("container")
    @Solver.procedure
    def p_row_alias(self):
        row = self.grid[0]
        row[0] = 1.0

    @want("container")
    @Solver.procedure
    def p_tuple_alias(self):
        a, b = self.lst, self.d
        a.append(1.0)

    @want("container")
    @Solver.procedure
    def p_boolop_container(self):
        items = self.lst or []
        items.append(1.0)

    @want("container")
    @Solver.procedure
    def p_annassign_alias(self):
        items: list = self.lst
        items.append(1.0)

    @want("component")
    @Solver.procedure
    def p_boolop_comp_write(self):
        c = self.comp or self.alt
        c.x = 9.0

    @want("in-place")
    @Solver.procedure
    def p_class_cache(self):
        self.CACHE["k"] = self.a

    @want("writes-constant")
    @Solver.procedure
    def p_shadow_const(self):
        self.K = self.a

    @want("method-call")
    @Solver.procedure
    def p_prop_container(self):
        self.lst_view.append(1.0)

    @want("container")  # through get_lst
    @Solver.procedure
    def p_method_container(self):
        self.get_lst().append(1.0)

    @want("container")
    @Solver.procedure
    def p_loop_item_store(self):
        for row in self.grid:
            row[0] = 0.0

    @want("unknown-name")
    @Solver.procedure
    def p_slot_unknown_write(self):
        self.comp.nowhere = 1.0

    @want("method-call")
    @Solver.procedure
    def p_sub_method(self):
        self.comp.bump()

    @want("component")
    @Solver.procedure
    def p_walrus_comp(self):
        if (c := self.comp) is not None:
            c.x = 1.0

    @want("component")
    @Solver.procedure
    def p_for_tuple_comps(self):
        for c in (self.comp, self.alt):
            c.x = 0.0

    @want("container")
    @Solver.procedure
    def p_for_tuple_lists(self):
        for l in (self.lst, self.grid):
            l.append(0.0)

    @want("container")
    @Solver.procedure
    def p_alias_chain(self):
        a = self.lst
        b = a
        b.append(1.0)

    @want(row({"comp.x"}, {"b"}))
    @Solver.procedure
    def p_with(self):
        with open(os.devnull) as fh:
            self.b = self.comp.x

    @want(row({"inner.deep.y"}, {"inner.deep.x"}))
    @Solver.procedure
    def p_slotslot_write(self):
        self.inner.deep.x = self.inner.deep.y

    @want("container")
    @Solver.procedure
    def p_slot_nested_sub(self):
        self.comp.vals[0][0] = 1.0

    @want("container")  # an `object` field: what it holds is not known
    @Solver.procedure
    def p_view_alias(self):
        v = self.arr[:]
        v[0] = 1.0

    @want("method-call")
    @Solver.procedure
    def p_get_mutate(self):
        self.d.get("k").append(1.0)

    @want(row({"a", "b"}, {"c"}))
    @Solver.procedure
    def p_comprehension(self):
        self.c = sum([v for v in (self.a, self.b)])

    @want("component")  # the component is handed to a function
    @Solver.procedure
    def p_lambda_default(self, f=None):
        g = lambda c=None: c
        g(self.comp).x = 1.0

    @want("component")
    @Solver.procedure
    def p_nested_fn(self):
        def setx(o):
            o.x = 1.0

        setx(self.comp)

    @want("container")
    @Solver.procedure
    def p_comp_field_alias(self):
        v = self.comp.vals
        v.append(1.0)

    @want("container")
    @Solver.procedure
    def p_comp_field_iadd_alias(self):
        v = self.comp.vals
        v += [1.0]


def logged(f):
    @functools.wraps(f)
    def wrapper(self, *a):
        self.b = 99.0  # the wrapper writes
        return f(self, *a)

    return wrapper


@forge
class CBase(Component):
    x = 1.0  # a class constant on the base


@forge
class CSub(CBase):
    x: float = field(default=5.0)  # a field on the subclass


class Desc:
    def __get__(self, obj, typ=None):
        return 1.0 if obj is None else obj.__dict__.get("_dv", 0.0)


@forge
class Par(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    v: float = field(default=0.0)  # typed float, may hold an array
    _p: float = None  # private state, declared on the class
    comp: CBase = Slot.define(CBase)
    dv = Desc()

    @logged
    def h_wrapped(self):
        return self.b

    @functools.lru_cache(maxsize=None)
    def h_lru(self):
        return self.a

    @want("no-source")  # the code that runs is the wrapper's
    @system_property
    def g_wrapped(self) -> float:
        return self.h_wrapped()

    @want("unknown-call")
    @system_property
    def g_lru(self) -> float:
        return self.h_lru()

    @want(row({"comp.x"}))  # a constant on the base; a held subclass may make it a field
    @system_property
    def g_base_const_slot(self) -> float:
        return self.comp.x * 2

    @want("unknown-name")  # a descriptor of its own
    @system_property
    def g_desc(self) -> float:
        return self.dv

    @want("private")
    @system_property
    def g_private(self) -> float:
        return self._p

    @want("in-place")
    @Solver.procedure
    def p_immutable_typed_subscript(self):
        self.v[0] = 1.0

    @want("alias")  # a local bound to a field, changed in place
    @Solver.procedure
    def p_immutable_alias(self):
        w = self.v
        w[0] = 1.0

    @want("alias")  # an augmented assignment to a local bound to a field changes an array in place
    @Solver.procedure
    def p_immutable_alias_augmented(self):
        w = self.v
        w += 1.0

    @want("alias")
    @system_property
    def g_immutable_alias_augmented(self) -> float:
        w = self.v
        w *= 2.0
        return w


@forge
class Plant(System):
    """the shapes an ordinary model is made of"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    comp: Comp = Slot.define(Comp)

    @system_property
    def mid(self) -> float:
        return self.comp.x + self.a

    @system_property
    def top(self) -> float:
        self.info(f"top of {self.identity}")  # the engine's neutral methods read nothing
        return self.mid * self.b

    @system_property
    def clocked(self) -> float:
        return self.a * self.time

    @system_property(reads=["a", "comp.x"])
    def stated(self) -> float:
        return getattr(self, "a") + self.comp.x  # the rule cannot follow it: the statement holds

    @system_property
    def writes(self) -> float:
        self.b = self.a  # a getter does not write
        return self.b

    @Solver.procedure
    def p_runs_a_child(self):
        self.b = self.a
        self.eval(a=[self.b])()

    @Solver.procedure(reads=["a"], writes=["b"])
    def p_stated(self):
        setattr(self, "b", self.a)


@forge
class OpenPlant(Plant):
    comp: Comp = Slot.define(Comp, none_ok=True)  # (its slot may hold None)


@forge
class Helper(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)

    def part(self):
        return self.a

    @system_property
    def g(self) -> float:
        return self.part() + 1.0


@forge
class Overrides(Helper):
    def part(self):
        return self.b


class TestTheShapes(unittest.TestCase):
    def test_each_shape_gives_its_row_or_is_refused_for_its_reason(self):
        got = {}
        for cls in (H, Par):
            for name in [n for n in EXPECT if n in cls.__dict__]:
                r = row_of(cls, name)
                got[name] = r if isinstance(r, Row) else r.reason
        self.assertEqual(got, EXPECT)

    @unittest.skipIf(sys.version_info < (3, 10), "match is Python 3.10+")
    def test_a_match_statement(self):
        import importlib, tempfile, uuid

        source = "\n".join(
            [
                "from engforge import System, forge, field, Solver",
                "@forge",
                "class Matched(System):",
                "    a: float = field(default=1.0)",
                "    b: float = field(default=0.0)",
                "    @Solver.procedure",
                "    def p_match(self):",
                "        match self.a:",
                "            case 1.0:",
                "                self.b = 1.0",
                "            case _:",
                "                self.b = 0.0",
                "",
            ]
        )
        folder = tempfile.mkdtemp()
        name = f"matched_{uuid.uuid4().hex[:8]}"
        with open(os.path.join(folder, f"{name}.py"), "w") as fh:
            fh.write(source)
        sys.path.insert(0, folder)
        try:
            mod = importlib.import_module(name)
            self.assertEqual(row_of(mod.Matched, "p_match"), row({"a"}, {"b"}))
        finally:
            sys.path.remove(folder)
            sys.modules.pop(name, None)

    def test_every_reason_is_one_the_rule_names(self):
        for exp in EXPECT.values():
            if isinstance(exp, str):
                self.assertIn(exp, REASONS)

    def test_a_refusal_names_the_line_and_the_decorator_that_states_it(self):
        r = row_of(H, "g_cyc_first")
        self.assertIsInstance(r, Refusal)
        self.assertIn("test_access.py:", r.where)  # the line of h_cycle1 the rule could not follow
        self.assertIn("reads=", r.hint)
        self.assertIn("writes=", row_of(H, "p_class_cache").hint)


class TestAModel(unittest.TestCase):
    def test_a_property_read_through_a_slot(self):
        self.assertEqual(row_of(Plant, "mid"), row({"comp.x", "a"}))

    def test_a_property_read_by_another_is_its_name(self):
        self.assertEqual(row_of(Plant, "top"), row({"mid", "b"}))  # mid's own row is mid's

    def test_the_reach_of_a_getter_takes_the_rows_of_the_properties_it_reads(self):
        self.assertEqual(reach(Plant, "top"), {"mid", "b", "comp.x", "a"})
        self.assertEqual(reach(Plant, "mid"), {"comp.x", "a"})
        self.assertIsInstance(reach(Plant, "writes"), Refusal)

    def test_the_clock_is_a_read(self):
        self.assertEqual(row_of(Plant, "clocked"), row({"a", "time"}))

    def test_a_statement_is_the_row(self):
        self.assertEqual(row_of(Plant, "stated"), row({"a", "comp.x"}))
        self.assertEqual(row_of(Plant, "p_stated"), row({"a"}, {"b"}))

    def test_a_getter_that_writes_is_refused(self):
        self.assertEqual(row_of(Plant, "writes").reason, "getter-writes")

    def test_a_verb_called_in_a_procedure_opens_a_child(self):
        self.assertEqual(row_of(Plant, "p_runs_a_child"), row({"a", "b"}, {"b"}, opens=True))

    def test_rows_are_kept_per_class_and_parsed_once(self):
        self.assertEqual(row_of(Helper, "g"), row({"a"}))
        self.assertEqual(row_of(Overrides, "g"), row({"b"}))  # the method it really calls
        self.assertIs(row_of(Helper, "g"), row_of(Helper, "g"))

    def test_a_name_that_is_no_getter_or_procedure_has_no_row(self):
        with self.assertRaises(KeyError):
            row_of(Plant, "a")


@forge
class Declares(System):
    """a declaration's row is what it names: a signal reads its source and writes its target; an
    unknown is written by the solve; an equation and an objective read their paths; an integrator
    reads its rate and writes its state"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    comp: Comp = Slot.define(Comp)

    feed = Signal.define("comp.x", "mid")
    fan = Signal.define("comp.x,comp.y", "a")
    unknown = Solver.declare_var("a")
    balance = Solver.constraint_equality("mid", "b")
    cost = Solver.objective("RSS(a, comp.x)")
    march = Time.integrate("b", "mid")

    @system_property
    def mid(self) -> float:
        return self.comp.x + self.a


class TestDeclarations(unittest.TestCase):
    def test_each_declaration_has_the_row_it_names(self):
        self.assertEqual(row_of(Declares, "feed"), row({"mid"}, {"comp.x"}))
        self.assertEqual(row_of(Declares, "fan"), row({"a"}, {"comp.x", "comp.y"}))
        self.assertEqual(row_of(Declares, "unknown"), row((), {"a"}))
        self.assertEqual(row_of(Declares, "balance"), row({"mid", "b"}))
        self.assertEqual(row_of(Declares, "cost"), row({"a", "comp.x"}))
        self.assertEqual(row_of(Declares, "march"), row({"mid"}, {"b"}))

    def test_a_declaration_reaches_through_the_properties_it_names(self):
        self.assertEqual(reach(Declares, "feed"), {"mid", "comp.x", "a"})
        self.assertEqual(reach(Declares, "balance"), {"mid", "comp.x", "a", "b"})


@forge
class Pair(System):
    """a sibling held in a field that is no slot"""

    a: float = field(default=1.0)
    other: Comp = field(default=None)

    @system_property
    def g(self) -> float:
        return self.other.x * self.a


@forge
class Fleet(System):
    parts: ComponentDict = Slot.define_iterator(ComponentDict, default_ok=True)

    @system_property
    def total(self) -> float:
        return sum(p.x for p in self.parts.values())

    @system_property
    def first(self) -> float:
        for p in self.parts:
            return p
        return 0.0


class TestResolution(unittest.TestCase):
    """a row resolved on live objects: the addresses (graph ids) it reads, through what each slot
    holds now; which component a slot holds is itself read"""

    def test_a_slot_swapped_is_followed(self):
        p = Plant(comp=Comp())
        first = p.comp
        before = addresses(p, "mid")
        self.assertEqual(before, {graph.gid(p, "comp"), graph.gid(first, "x"), graph.gid(p, "a")})
        p.comp = Comp()
        after = addresses(p, "mid")
        self.assertIn(graph.gid(p.comp, "x"), after)
        self.assertNotIn(graph.gid(first, "x"), after)

    def test_a_sibling_held_in_a_field_is_followed(self):
        sib = Comp()
        self.assertEqual(row_of(Pair, "g"), row({"other.x", "a"}))
        pair = Pair(other=sib)
        self.assertEqual(addresses(pair, "g"), {graph.gid(pair, "other"), graph.gid(sib, "x"), graph.gid(pair, "a")})

    def test_a_property_read_reaches_what_it_reads(self):
        p = Plant(comp=Comp())
        got = addresses(p, "top")
        self.assertTrue(
            {graph.gid(p, "mid"), graph.gid(p, "b"), graph.gid(p, "comp"), graph.gid(p.comp, "x"), graph.gid(p, "a")}
            <= got
        )

    def test_a_constant_a_held_subclass_makes_a_field_is_an_address(self):
        base, sub = Par(comp=CBase()), Par(comp=CSub())
        self.assertEqual(addresses(base, "g_base_const_slot"), {graph.gid(base, "comp")})  # x: the class's
        self.assertEqual(addresses(sub, "g_base_const_slot"), {graph.gid(sub, "comp"), graph.gid(sub.comp, "x")})

    def test_a_collection_of_components_is_refused(self):
        self.assertEqual(row_of(Fleet, "total").reason, "method-call")  # (.values())
        self.assertEqual(row_of(Fleet, "first").reason, "component")

    def test_an_empty_slot_reads_the_slot_only(self):
        p = OpenPlant()
        p.comp = None
        self.assertEqual(addresses(p, "mid"), {graph.gid(p, "comp"), graph.gid(p, "a")})


class TestTheMatrices(unittest.TestCase):
    """the arrangement map of the objects under a root: a row per context (an object and the name of
    its getter, procedure or declaration), a column per address; its influence R* holds the reach (a
    read through a property reads what the property reads)"""

    def setUp(self):
        warnings.simplefilter("ignore")  # (the class warning: functions the rule refuses)
        self.addCleanup(warnings.resetwarnings)

    def test_the_readers_of_an_address_include_those_reading_it_through_a_property(self):
        d = Declares(comp=Comp())
        graph.verify(d)
        m = ArrangementMap(d)
        x = graph.gid(d.comp, "x")
        readers = {name for obj, name in m.readers(x)}
        self.assertTrue({"mid", "feed", "balance", "cost"} <= readers, readers)
        self.assertEqual({name for obj, name in m.writers(x)}, {"feed", "fan"})
        self.assertEqual(m.Rstar.shape, (len(m.contexts), len(m.addresses)))
        self.assertEqual(m.W.shape, m.Rstar.shape)

    def test_a_refused_context_is_listed_and_reads_nothing(self):
        h = H(comp=Comp(), alt=Comp(), inner=Inner(deep=Comp()))
        graph.verify(h)
        m = ArrangementMap(h)
        refused = {name: r.reason for (obj, name), r in m.refused.items() if obj is h}
        self.assertEqual(refused["g_cyc_first"], "computed")
        self.assertIsInstance(m.reads(h, "g_cyc_first"), Refusal)
        self.assertNotIn(("g_cyc_first"), {name for obj, name in m.readers(graph.gid(h, "a"))})

    def test_the_engines_own_getters_are_no_context(self):
        p = Plant(comp=Comp())
        graph.verify(p)
        names = {name for obj, name in ArrangementMap(p).contexts}
        self.assertNotIn("converged", names)


@forge
class Tallied(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    c: float = field(default=3.0)
    flag: bool = field(default=False)
    comp: Comp = Slot.define(Comp)

    @system_property
    def twice(self) -> float:
        return self.a + self.a

    @system_property
    def branch(self) -> float:
        return self.c if self.flag else self.b

    @system_property
    def through(self) -> float:
        return self.comp.x + self.twice

    @system_property(reads=["a"])
    def misstated(self) -> float:
        return self.a + self.b

    @system_property
    def computed(self) -> float:
        return getattr(self, "a") + self.b

    @Solver.procedure
    def bump(self):
        self.c = self.a + 1.0

    @system_property
    def made(self) -> float:
        return Comp(x=self.a).x * 2.0  # an object of its own making is no state of its object


@forge
class Leg(Component):
    dP: float = field(default=0.0)


@forge
class Legs(ComponentDict):
    component_type: type = field(default=Leg)


@forge
class Manifold(System):
    dP: float = field(default=5.0)
    legs: Legs = Slot.define_iterator(Legs, wide=True)
    feed = Signal.define("legs.dP", "dP")  # every leg


@forge
class Kid(System):
    y: float = field(default=1.0)


@forge
class Parent(System):
    a: float = field(default=1.0)
    kid: Kid = Slot.define(Kid)

    @Solver.procedure
    def runs_the_kid(self):
        self.kid.eval(y=[self.a])()


@forge
class Copier(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    set_c = Signal.define("c", "b")  # c <- b

    @Solver.procedure
    def set_b(self):
        self.b = 2 * self.a

    @Solver.procedure
    def same(self):
        self.a = self.a  # the value it holds: a write of the procedure all the same


@forge
class NestedSolve(System):
    """a procedure that runs a solve of its own system"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    xv = Solver.declare_var("x", tag="inner")
    eq = Solver.con_eq("x", 3.0, tag="inner")  # x = 3

    @Solver.procedure(tag="outer")
    def inner_solve(self):
        self.solve(tags="inner")()
        self.y = self.x + 1.0


@forge
class Fails(System):
    x: float = field(default=1.0)

    @Solver.procedure
    def blow(self):
        raise RuntimeError("boom")


class TestMapping(unittest.TestCase):
    """mapping mode: what each opening of a getter or procedure read and wrote, counted into the one
    tally (kept for the life of the process), each path as the probability that an opening accessed
    it. Each test starts from an empty tally."""

    def setUp(self):
        access.tally.clear()

    def test_a_signal_through_a_collection_writes_its_declared_fan(self):
        legs = Legs()
        legs["a"], legs["b"] = Leg(), Leg()
        m = Manifold(legs=legs)
        with mapping() as tally:
            m.eval()()
        self.assertEqual(set(tally.row(Manifold, "feed").writes), {"legs.dP"})  # every member's
        self.assertEqual(tally.disagreements(), {})

    def test_the_reads_of_a_child_problem_are_not_the_procedures(self):
        self.assertEqual(row_of(Parent, "runs_the_kid"), row({"a", "kid"}, (), opens=True))
        with mapping() as tally:
            Parent(kid=Kid()).eval()()
        self.assertEqual(tally.row(Parent, "runs_the_kid").reads, {"kid": 1.0, "a": 1.0})
        self.assertEqual(tally.disagreements(), {})

    def test_each_opening_counts_and_a_read_is_its_share_of_the_openings(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            for _ in range(3):
                t.twice
        learned = tally.row(Tallied, "twice")
        self.assertEqual((learned.openings, learned.reads), (3, {"a": 1.0}))  # read (twice) in every one

    def test_a_read_in_one_opening_of_two_is_half(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            t.branch
            t.flag = True
            t.branch
        self.assertEqual(tally.row(Tallied, "branch").reads, {"flag": 1.0, "b": 0.5, "c": 0.5})

    def test_reads_through_a_slot_and_a_property_are_each_contexts(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            t.through
        self.assertEqual(tally.row(Tallied, "through").reads, {"comp": 1.0, "comp.x": 1.0, "twice": 1.0})
        self.assertEqual(tally.row(Tallied, "twice").reads, {"a": 1.0})  # its own opening

    def test_a_procedure_run_by_a_problem_reads_and_writes(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            t.eval()()
        learned = tally.row(Tallied, "bump")
        self.assertGreaterEqual(learned.openings, 1)
        self.assertEqual((learned.reads, learned.writes), ({"a": 1.0}, {"c": 1.0}))

    def test_a_read_outside_a_known_row_is_reported(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            t.misstated, t.through
        self.assertEqual(tally.disagreements(), {(Tallied, "misstated"): {"b"}})

    def test_an_object_the_context_does_not_reach_is_not_its_state(self):
        t = Tallied(comp=Comp())
        self.assertEqual(row_of(Tallied, "made"), row({"a"}))
        with mapping() as tally:
            t.made
        learned = tally.row(Tallied, "made")
        self.assertEqual((set(learned.reads), set(learned.writes)), ({"a"}, set()))  # not the Comp it made
        self.assertEqual(tally.disagreements(), {})

    def test_the_tally_suggests_the_statement_a_refused_getter_needs(self):
        t = Tallied(comp=Comp())
        self.assertEqual(row_of(Tallied, "computed").reason, "computed")
        with mapping() as tally:
            t.computed
        self.assertEqual(tally.suggest(Tallied, "computed"), "@system_property(reads=['a', 'b'])")

    def test_each_context_is_timed(self):
        t = Tallied(comp=Comp())
        with mapping() as tally:
            t.through
        outer, inner = tally.row(Tallied, "through"), tally.row(Tallied, "twice")
        self.assertEqual((outer.calls, inner.calls), (1, 1))
        self.assertGreaterEqual(outer.total, outer.own)
        self.assertLess(outer.own, outer.total)  # the time in `twice` is not its own
        self.assertGreater(inner.own, 0.0)

    def test_mapping_leaves_nothing_behind(self):
        from engforge import configuration
        from engforge.configuration import Configuration

        get = system_property.__dict__["__get__"]
        t = Tallied(comp=Comp())
        with mapping():
            t.twice
        self.assertNotIn("__getattribute__", Configuration.__dict__)
        self.assertIs(system_property.__dict__["__get__"], get)
        self.assertFalse(graph.observing or configuration._observing)
        self.assertIsNone(graph._tally)
        self.assertEqual(graph._marks, [])

    def test_mapping_does_not_nest(self):
        with mapping():
            with self.assertRaises(RuntimeError):
                with mapping():
                    pass

    def test_a_write_of_the_value_held_is_a_write_of_the_context(self):
        with mapping() as tally:
            Copier().eval()()
        self.assertEqual(tally.row(Copier, "same").writes, {"a": 1.0})
        self.assertEqual(tally.row(Copier, "set_b").writes, {"b": 1.0})
        self.assertEqual(set(tally.row(Copier, "set_c").writes), {"c"})  # the signal's copy (when it changes c)

    def test_a_solve_a_procedure_runs_writes_nothing_of_the_procedures(self):
        with mapping() as tally:
            NestedSolve().eval(tags="outer")()
        learned = tally.row(NestedSolve, "inner_solve")
        self.assertEqual((learned.reads, learned.writes), ({"x": 1.0}, {"y": 1.0}))  # (x: the solve's)
        self.assertEqual(tally.disagreements(), {})

    def test_the_engines_reads_are_no_context_and_no_read(self):
        with mapping() as tally:
            NestedSolve().eval(tags="outer")()
        engine = {"signals", "solvers", "transients", "converged"}
        self.assertFalse(engine & {name for _, name in tally.rows})
        self.assertFalse(engine & {p for learned in tally.rows.values() for p in learned.reads})

    def test_the_marks_are_balanced_after_a_run_an_error_and_a_loop(self):
        with mapping():
            Copier().eval()()
            self.assertEqual(graph._marks, [])
            with self.assertRaises(Exception):
                Fails().eval()()
            self.assertEqual(graph._marks, [])
            with self.assertRaises(IllegalArgument):  # (a loop left at a step: refused, all put back)
                with Copier().eval(a=[1.0, 2.0, 3.0]) as proc:
                    while proc.next():
                        break
            self.assertEqual(graph._marks, [])
            c = Copier()
            with c.eval(a=[1.0, 2.0]) as proc:
                while proc.next():
                    c.b = 9.0
                    self.assertEqual(graph._marks[-1].kind, "body")  # the loop body is a context's mark
            self.assertEqual(graph._marks, [])
        self.assertFalse(bool(graph.active))

    def test_a_property_type_made_while_mapping_is_tallied(self):
        def late_get(self, obj, objtype=None):
            return self if obj is None else self.fget(obj)

        with mapping() as tally:

            class Late(system_property):
                __get__ = late_get

            @forge
            class UsesLate(System):
                x: float = field(default=1.0)

                @Late
                def lp(self) -> float:
                    return self.x

                @system_property
                def reader(self) -> float:
                    return self.lp * 2

            UsesLate().reader
        self.assertEqual(tally.row(UsesLate, "reader").reads, {"lp": 1.0})
        self.assertEqual(tally.row(UsesLate, "lp").reads, {"x": 1.0})
        self.assertIs(Late.__dict__["__get__"], late_get)  # put back with the others

    def test_a_verb_takes_no_observe_a_run_is_mapped_by_mapping(self):
        with self.assertRaises(IllegalArgument) as caught:  # (no field of that name: refused as an input)
            Copier().eval(observe=True)
        self.assertIn("observe", str(caught.exception))

        @forge
        class Obs(System):
            observe: float = field(default=0.0)

        r = Obs().eval(observe=8.0)()  # a field of that name is an input as any other
        self.assertEqual(r.dataframe["observe"].iloc[-1], 8.0)

    def test_a_property_class_that_delegates_is_one_opening(self):
        class Before(system_property):
            def __get__(self, obj, objtype=None):
                return super().__get__(obj, objtype)

        @forge
        class UsesBefore(System):
            x: float = field(default=2.0)

            @Before
            def lp(self) -> float:
                return self.x * 3.0

        with mapping() as tally:

            class Inside(system_property):
                def __get__(self, obj, objtype=None):
                    return super().__get__(obj, objtype)

            @forge
            class UsesInside(System):
                x: float = field(default=2.0)

                @Inside
                def lp(self) -> float:
                    return self.x * 3.0

            UsesBefore().lp, UsesInside().lp
        for cls in (UsesBefore, UsesInside):
            learned = tally.row(cls, "lp")
            self.assertEqual((learned.openings, learned.reads), (1, {"x": 1.0}), cls.__name__)
        self.assertEqual(tally.disagreements(), {})

    def test_suggest_refuses_where_the_tally_cannot_see_what_is_read(self):
        @forge
        class Unseen(System):
            a: float = field(default=1.0)
            _scale = 3.0

            @system_property
            def storage(self) -> float:
                return self.__dict__["a"] * 2.0  # (its storage: which field, the tally cannot tell)

            @system_property
            def private(self) -> float:
                return self._scale * self.a  # (a name kept outside the fields)

        try:
            u = Unseen()
            with mapping() as tally:
                u.storage, u.private
            for name in ("storage", "private"):
                with self.subTest(name), self.assertRaises(ValueError):
                    tally.suggest(Unseen, name)
        finally:
            graph.forget(Unseen)

    def test_the_package_names_it(self):
        import engforge

        self.assertIs(engforge.mapping, mapping)


@forge
class Bud(Component):
    x: float = field(default=1.0)


@forge
class Buds(ComponentDict):
    component_type: type = field(default=Bud)


class TestStatements(unittest.TestCase):
    """what a getter or procedure states (``reads=`` / ``writes=``) is its row, checked against the
    classes and against what an object holds when a problem starts"""

    def test_what_a_property_class_reads_of_the_object_is_in_the_row(self):
        class times_n(system_property):
            also_reads = ("n",)

            def __get__(self, obj, objtype=None):
                return self if obj is None else obj.n * super().__get__(obj, objtype)

        class silent(times_n):
            def __get__(self, obj, objtype=None):
                return self if obj is None else obj.b * super().__get__(obj, objtype)

        class delegates(times_n):
            pass

        @forge
        class Batch(Component):
            a: float = field(default=2.0)
            b: float = field(default=2.0)
            n: float = field(default=1.0)

            @times_n
            def cost(self) -> float:
                return self.a

            @times_n(reads=["b"])
            def stated(self) -> float:
                return getattr(self, "b")

            @delegates
            def inherited(self) -> float:
                return self.a

            @silent
            def untold(self) -> float:
                return self.a

            @silent(reads=["a", "b", "n"])
            def told(self) -> float:
                return self.a

        self.assertEqual(row_of(Batch, "cost").reads, {"a", "n"})
        self.assertEqual(row_of(Batch, "stated").reads, {"b", "n"})
        self.assertEqual(row_of(Batch, "inherited").reads, {"a", "n"})
        self.assertEqual(row_of(Batch, "told").reads, {"a", "b", "n"})
        self.assertIsInstance(row_of(Batch, "untold"), Refusal)
        self.assertEqual(row_of(Batch, "untold").reason, "own-read")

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
            leaf: Bud = Slot.define(Bud)

            @Solver.procedure(writes=["leaf.nope"])
            def p(self):
                self.a = 2.0

        try:
            for model in (BadRead(), BadWrite(leaf=Bud())):
                with self.subTest(type(model).__name__):
                    with self.assertRaises(SchemaError):
                        graph.verify(model)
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

    def test_a_stated_read_of_the_clock_is_the_row(self):
        @forge
        class Clocked(System):
            a: float = field(default=1.0)
            leaf: Bud = Slot.define(Bud)

            @system_property(reads=["time", "leaf.time", "a"])
            def g(self) -> float:
                return getattr(self, "a") * self.time

        self.assertEqual(row_of(Clocked, "g"), row({"time", "leaf.time", "a"}))
        Clocked(leaf=Bud()).eval()()

    def test_an_empty_stated_path_is_refused(self):
        with self.assertRaises(ValueError):
            system_property(reads=[""])
        self.assertEqual(system_property(reads="a, b ,").reads, ("a", "b"))  # a comma string's tail

    def test_a_stated_path_may_fan_over_a_collection(self):
        @forge
        class Fan(System):
            buds: Buds = Slot.define_iterator(Buds)

            @system_property(reads=["buds.x"])
            def biggest(self) -> float:
                return max((b.x for b in self.buds.values()), default=0.0)

        f = Fan(buds=Buds())
        f.buds["one"], f.buds["two"] = Bud(), Bud(x=3.0)
        got = addresses(f, "biggest")
        self.assertIn(graph.gid(f.buds["one"], "x"), got)
        self.assertIn(graph.gid(f.buds["two"], "x"), got)
        f.eval()()


@forge
class Whole(System):
    """`total` reads whatever the object holds, by name, and says so; `twice` reads it"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    leaf: Bud = Slot.define(Bud)
    buds: Buds = Slot.define_iterator(Buds)

    @system_property(reads="*")
    def total(self) -> float:
        return sum(self.__dict__[n] for n in ("a", "b")) + sum(b.x for b in self.buds.values())

    @system_property
    def twice(self) -> float:
        return 2.0 * self.total


@forge
class Reader(System):
    """x = total, where a child is given `a` and puts it back"""

    a: float = field(default=1.0)
    x: float = field(default=0.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("miss")

    @system_property(reads="*")
    def total(self) -> float:
        return self.__dict__["a"]

    @system_property
    def miss(self) -> float:
        return self.x - self.total


class TestReadsAnything(unittest.TestCase):
    """``reads="*"``: a getter says it reads anything. Nothing asks what it reads; what needs to know
    takes it to read everything"""

    def test_it_is_not_warned_of(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", MapWarning)
            res = Whole(leaf=Bud(), buds=Buds()).eval(a=5.0)()
        self.assertEqual(res.dataframe["twice"].iloc[-1], 14.0)
        self.assertEqual(row_of(Whole, "total").reason, "anything")
        self.assertIn('reads="*"', str(row_of(Whole, "total")))

    def test_an_answer_that_reads_it_reads_what_a_child_put_back(self):
        pb = Reader().solve()
        pb.eval(a=3.0)
        with self.assertRaises(IllegalArgument) as caught:
            pb()
        for part in ("the a it is given", "the equation 'eq'", 'reads="*"'):
            self.assertIn(part, str(caught.exception))

    def test_it_goes_alone_and_on_a_getter(self):
        for reads in ("*, a", ["*", "a"], "a.*"):
            with self.assertRaises(ValueError) as caught:
                system_property(reads=reads)
            self.assertIn('reads="*"', str(caught.exception))
        for given in (dict(reads="*", writes=["a"]), dict(reads=["a"], writes="*")):
            with self.assertRaises(ValueError) as caught:
                Solver.procedure(**given)
            self.assertIn("getter", str(caught.exception))


@forge
class Unfollowed(System):
    a: float = field(default=1.0)

    @system_property
    def odd(self) -> float:
        return self.__dict__["a"]  # reached through its storage: refused

    @system_property(reads=["a"])
    def stated_odd(self) -> float:
        return self.__dict__["a"]  # the same, stated

    @system_property
    def plain(self) -> float:
        return self.a

    @Solver.procedure
    def hidden(self):
        setattr(self, "a", 2.0)  # reached by name: refused


class traced:
    """a class-based decorator: what it makes of a procedure is a callable object"""

    def __init__(self, f):
        self.f = f
        functools.update_wrapper(self, f)

    def __get__(self, obj, objtype=None):
        return self if obj is None else types.MethodType(self, obj)

    def __call__(self, *a, **kw):
        return self.f(*a, **kw)


@forge
class Decorated(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)

    @Solver.procedure
    @traced
    def p(self):
        self.b = 2 * self.a


@forge
class DecoratedStated(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)

    @Solver.procedure(reads=["a"], writes=["b"])
    @traced
    def p(self):
        self.b = 2 * self.a


@forge
class Helpers(System):
    """helpers that each call the next twice: read once each for a row"""

    a: float = field(default=1.0)

    def m11(self):
        return self.a

    def m10(self):
        return self.m11() + self.m11()

    def m9(self):
        return self.m10() + self.m10()

    def m8(self):
        return self.m9() + self.m9()

    def m7(self):
        return self.m8() + self.m8()

    def m6(self):
        return self.m7() + self.m7()

    def m5(self):
        return self.m6() + self.m6()

    def m4(self):
        return self.m5() + self.m5()

    def m3(self):
        return self.m4() + self.m4()

    def m2(self):
        return self.m3() + self.m3()

    def m1(self):
        return self.m2() + self.m2()

    def m0(self):
        return self.m1() + self.m1()

    @system_property
    def total(self) -> float:
        return self.m0() + self.m0()


EDITED = """
from engforge import System, forge, field
from engforge.properties import system_property


@forge
class Edited(System):
    a: float = field(default=1.0)

    @system_property
    def g(self) -> float:
        return 2.0 * self.a
"""


class TestTheClassAlert(unittest.TestCase):
    """the first problem on an object of a class whose getters or procedures the rule cannot follow
    warns once for the class, naming each with its reason, its line and the decorator that states
    it; a function stated is followed by its statement"""

    def test_one_warning_names_each_function_the_rule_cannot_follow(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            Unfollowed().eval()()
            Unfollowed().eval()()  # (once for the class)
        alerts = [w for w in seen if issubclass(w.category, MapWarning)]
        self.assertEqual(len(alerts), 1)
        text = str(alerts[0].message)
        self.assertIn("Unfollowed.odd (getter): ", text)
        self.assertIn("Unfollowed.hidden (procedure): ", text)
        self.assertIn("@system_property(reads=[...])", text)
        self.assertIn("@Solver.procedure(reads=[...], writes=[...])", text)
        self.assertIn("test_access.py:", text)  # where
        self.assertNotIn("stated_odd", text)
        self.assertNotIn("plain", text)

    def test_a_procedure_a_class_based_decorator_made_runs_and_is_named(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            d = Decorated()
            d.eval()()
        self.assertEqual(d.b, 2.0)
        alerts = [str(w.message) for w in seen if issubclass(w.category, MapWarning)]
        self.assertTrue(any("Decorated.p (procedure)" in a for a in alerts), alerts)
        self.assertEqual(row_of(Decorated, "p").reason, "no-source")

    def test_a_class_decorated_procedure_that_states_its_row_is_its_statement(self):
        self.assertEqual(row_of(DecoratedStated, "p"), row({"a"}, {"b"}))
        d = DecoratedStated()
        d.eval()()
        self.assertEqual(d.b, 2.0)

    def test_a_source_edited_after_import_is_refused_and_runs(self):
        import importlib
        import linecache
        import tempfile

        for label, later in (
            ("k3d_edited_away", lambda text: "\n".join("# " + line for line in text.splitlines())),
            ("k3d_edited_other", lambda text: text.replace("def g(self)", "def another(self)")),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, label + ".py")
                with open(path, "w") as f:
                    f.write(EDITED)
                sys.path.insert(0, d)
                try:
                    cls = importlib.import_module(label).Edited
                    with open(path, "w") as f:
                        f.write(later(EDITED))  # (the file holds another source than the class in memory)
                    linecache.checkcache(path)
                    self.assertEqual(row_of(cls, "g").reason, "no-source")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", MapWarning)
                        r = cls().eval()()
                    self.assertEqual(r.dataframe["g"].iloc[-1], 2.0)
                finally:
                    sys.path.remove(d)
                    sys.modules.pop(label, None)
                    graph.forget(cls)

    def test_under_warnings_as_errors_every_start_raises_alike(self):
        @forge
        class Strict(System):
            a: float = field(default=1.0)

            @system_property
            def odd(self) -> float:
                return self.__dict__["a"]

        try:
            for attempt in (1, 2):  # (not once and then never: the class is not taken as warned)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MapWarning)
                    with self.assertRaises(MapWarning):
                        Strict().eval()()
            self.assertFalse(bool(graph.active))
        finally:
            graph.forget(Strict)

    def test_the_warning_names_the_call_that_started_the_problem(self):
        @forge
        class Called(System):
            a: float = field(default=1.0)

            @system_property
            def odd(self) -> float:
                return self.__dict__["a"]

        try:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                Called().eval()()
            alerts = [w for w in seen if issubclass(w.category, MapWarning)]
            self.assertEqual(os.path.basename(alerts[0].filename), "test_access.py")
        finally:
            graph.forget(Called)

    def test_each_helper_is_read_once_for_a_row(self):
        real = access._Reader.read
        with mock.patch.object(access._Reader, "read", autospec=True, side_effect=real) as read:
            self.assertEqual(row_of(Helpers, "total"), row({"a"}))
        self.assertEqual(read.call_count, 13)  # (the getter and its twelve helpers)



if __name__ == "__main__":
    unittest.main()
