"""The inspector against the adversarial shapes of the Phase D review (critics' suite): 45 getters
and procedures, each either COVERED with exactly the right reads and writes or FLAGGED, never
covered with wrong or missing facts (the failure attempt1 died of); and the extra cases of that
review (a wrapped helper, a memoised one, a descriptor, a class attribute that is state, a
float-typed field written by item, a base class's constant that a held subclass makes a field)."""

import functools
import os
import unittest
import warnings

from engforge import System, Component, forge, field, Slot, Solver
from engforge.properties import system_property
from engforge.inspection import inspect_class, MapWarning

warnings.simplefilter("ignore", MapWarning)

FLAG = "FLAG"
EXPECT = {}


def want(exp):
    def deco(fn):
        nm = getattr(fn, "__name__", None) or getattr(getattr(fn, "fget", None), "__name__", None)
        EXPECT[nm] = exp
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

    CACHE = {}          # class-level cache (not a field)
    K = 2.0             # class constant

    # ---------- helpers ----------
    def h_a(self):
        return self.a

    def h_cycle1(self, n=1):
        v = self.__dict__["c"]  # flagged: computed (reaches storage by name)
        return v + (self.h_cycle2(n - 1) if n > 0 else 0)

    def h_cycle2(self, n=1):
        return self.b + (self.h_cycle1(n) if n > 0 else 0)

    @property
    def lst_view(self):
        return self.lst

    def get_lst(self):
        return self.lst

    # ---------- getters ----------
    @want(({"a", "b"}, set()))
    @system_property
    def g_cond(self) -> float:
        if self.a > 0:
            return self.a
        return self.b

    @want(({"a"}, set()))
    @system_property
    def g_walrus(self) -> float:
        return (v := self.a) * 2

    @want(({"a", "b"}, set()))
    @system_property
    def g_fstr(self) -> float:
        return float(len(f"{self.a}{self.b!r}"))

    @want(({"inner.deep.x"}, set()))
    @system_property
    def g_slotslot(self) -> float:
        return self.inner.deep.x

    @want(({"a"}, set()))
    @system_property
    def g_helper(self) -> float:
        return self.h_a() * 2

    @want(FLAG)  # first caller of the cycle: flagged via h_cycle1 (computed)
    @system_property
    def g_cyc_first(self) -> float:
        return self.h_cycle1()

    @want(FLAG)  # calls h_cycle2 -> h_cycle1 which is computed: must be flagged too
    @system_property
    def g_cyc_second(self) -> float:
        return self.h_cycle2()

    @want(({"a"}, set()))
    @system_property
    def g_try(self) -> float:
        try:
            return self.a
        except Exception:
            return 0.0

    @want(({"comp.x", "alt.x", "comp", "alt"}, set()))  # BoolOp alias of a component
    @system_property
    def g_boolop_alias(self) -> float:
        c = self.comp or self.alt
        return c.x

    @want(FLAG)  # reading a subclass-only method call through a base-typed slot
    @system_property
    def g_sub_method(self) -> float:
        self.comp.bump()
        return 1.0

    @want(({"a"}, set()))
    @system_property
    def g_class_const(self) -> float:
        return self.a * self.K

    # ---------- procedures ----------
    @want(({"a"}, {"a"}))
    @Solver.procedure
    def p_aug(self):
        self.a += 1.0

    @want((set(), {"a", "b"}))
    @Solver.procedure
    def p_tuple(self):
        self.a, self.b = 1.0, 2.0

    @want(({"a"}, {"b"}))
    @Solver.procedure
    def p_early(self):
        if self.a < 0:
            return
        self.b = 1.0

    @want(({"comp.x"}, {"comp.x"}))
    @Solver.procedure
    def p_slot_aug(self):
        self.comp.x += 1.0

    @want(FLAG)  # writes an element of an element of a container field
    @Solver.procedure
    def p_nested_subscript(self):
        self.grid[0][1] = 5.0

    @want(FLAG)  # writes an attribute of an object held in a dict field
    @Solver.procedure
    def p_subscript_attr(self):
        self.d["k"].value = 3.0

    @want(FLAG)  # alias of a list field, then +=
    @Solver.procedure
    def p_alias_iadd(self):
        lst = self.lst
        lst += [1.0]

    @want(FLAG)  # a row alias via subscript, then item store
    @Solver.procedure
    def p_row_alias(self):
        row = self.grid[0]
        row[0] = 1.0

    @want(FLAG)  # tuple-unpack alias of a container, then append
    @Solver.procedure
    def p_tuple_alias(self):
        a, b = self.lst, self.d
        a.append(1.0)

    @want(FLAG)  # BoolOp alias of a container, then append
    @Solver.procedure
    def p_boolop_container(self):
        items = self.lst or []
        items.append(1.0)

    @want(FLAG)  # AnnAssign alias then mutate
    @Solver.procedure
    def p_annassign_alias(self):
        items: list = self.lst
        items.append(1.0)

    @want(FLAG)  # BoolOp alias of a component then write through it
    @Solver.procedure
    def p_boolop_comp_write(self):
        c = self.comp or self.alt
        c.x = 9.0

    @want(FLAG)  # class-level cache mutated
    @Solver.procedure
    def p_class_cache(self):
        self.CACHE["k"] = self.a

    @want(FLAG)  # writing an instance attr named like a class constant: state outside fields
    @Solver.procedure
    def p_shadow_const(self):
        self.K = self.a

    @want(FLAG)  # mutate a container obtained from a plain property
    @Solver.procedure
    def p_prop_container(self):
        self.lst_view.append(1.0)

    @want(FLAG)  # mutate a container returned by a helper method
    @Solver.procedure
    def p_method_container(self):
        self.get_lst().append(1.0)

    @want(FLAG)  # loop over a list field of dicts, item store on each
    @Solver.procedure
    def p_loop_item_store(self):
        for row in self.grid:
            row[0] = 0.0

    @want(FLAG)  # a name not on Comp nor any subclass: state outside fields on a component
    @Solver.procedure
    def p_slot_unknown_write(self):
        self.comp.nowhere = 1.0

    @want(FLAG)  # subclass method through base slot
    @Solver.procedure
    def p_sub_method(self):
        self.comp.bump()

    @want(FLAG)  # alias via walrus
    @Solver.procedure
    def p_walrus_comp(self):
        if (c := self.comp) is not None:
            c.x = 1.0

    @want(FLAG)  # alias via for-loop over a tuple of components
    @Solver.procedure
    def p_for_tuple_comps(self):
        for c in (self.comp, self.alt):
            c.x = 0.0

    @want(FLAG)  # loop over fields as containers
    @Solver.procedure
    def p_for_tuple_lists(self):
        for l in (self.lst, self.grid):
            l.append(0.0)

    @want(FLAG)  # copy via chained alias
    @Solver.procedure
    def p_alias_chain(self):
        a = self.lst
        b = a
        b.append(1.0)

    @want(({"comp.x"}, {"b"}))
    @Solver.procedure
    def p_with(self):
        with open(os.devnull) as fh:
            self.b = self.comp.x

    @want(({"inner.deep.y"}, {"inner.deep.x"}))
    @Solver.procedure
    def p_slotslot_write(self):
        self.inner.deep.x = self.inner.deep.y

    @want(({"comp.vals"}, set()) if False else FLAG)  # mutate a list field of a slot via nested subscript
    @Solver.procedure
    def p_slot_nested_sub(self):
        self.comp.vals[0][0] = 1.0

    @want(FLAG)  # numpy-style view alias then item store
    @Solver.procedure
    def p_view_alias(self):
        v = self.arr[:]
        v[0] = 1.0

    @want(FLAG)  # dict.get returns a held mutable then mutated
    @Solver.procedure
    def p_get_mutate(self):
        self.d.get("k").append(1.0)

    @want(({"a", "b"}, {"c"}))
    @Solver.procedure
    def p_comprehension(self):
        self.c = sum([v for v in (self.a, self.b)])


    @want(FLAG)  # a lambda default capturing a component
    @Solver.procedure
    def p_lambda_default(self, f=None):
        g = lambda c=None: c
        g(self.comp).x = 1.0

    @want(FLAG)  # a nested function without self mutating an arg: comp handed on
    @Solver.procedure
    def p_nested_fn(self):
        def setx(o):
            o.x = 1.0
        setx(self.comp)

    @want(FLAG)  # in-place op on a field that is a mutable object via an alias of a component field
    @Solver.procedure
    def p_comp_field_alias(self):
        v = self.comp.vals
        v.append(1.0)

    @want(FLAG)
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

    @system_property
    def g_wrapped(self) -> float:
        return self.h_wrapped()

    @system_property
    def g_lru(self) -> float:
        return self.h_lru()

    @system_property
    def g_base_const_slot(self) -> float:
        return self.comp.x * 2

    @system_property
    def g_desc(self) -> float:
        return self.dv

    @system_property
    def g_private(self) -> float:
        return self._p

    @Solver.procedure
    def p_immutable_typed_subscript(self):
        self.v[0] = 1.0

    @Solver.procedure
    def p_immutable_alias(self):
        w = self.v
        w[0] = 1.0


class TestShapes(unittest.TestCase):
    @unittest.skipIf(__import__("sys").version_info < (3, 10), "match is Python 3.10+")
    def test_match_shape(self):
        source = "\n".join([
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
        ])
        import tempfile, importlib, sys, uuid

        folder = tempfile.mkdtemp()
        name = f"matched_{uuid.uuid4().hex[:8]}"
        with open(os.path.join(folder, f"{name}.py"), "w") as fh:
            fh.write(source)
        sys.path.insert(0, folder)
        try:
            mod = importlib.import_module(name)
            kind, facts = inspect_class(mod.Matched)["p_match"]
            self.assertEqual((facts.flags, set(facts.reads), set(facts.writes)), ((), {"a"}, {"b"}))
        finally:
            sys.path.remove(folder)
            sys.modules.pop(name, None)

    def test_no_shape_is_covered_with_wrong_facts(self):
        found = inspect_class(H)
        bad = []
        for name, expected in EXPECT.items():
            kind, facts = found[name]
            if facts.flags:
                continue  # flagged: never wrong (assumed under the pessimistic stance)
            if expected == FLAG:
                bad.append(f"{name}: covered, should be flagged (reads {sorted(facts.reads)}, writes {sorted(facts.writes)})")
                continue
            reads, writes = expected
            if reads - facts.reads or writes - facts.writes:
                bad.append(f"{name}: covered, missing reads {sorted(reads - facts.reads)} writes {sorted(writes - facts.writes)}")
        self.assertEqual(bad, [])

    def test_the_plain_shapes_stay_covered(self):
        found = inspect_class(H)
        plain = ["g_cond", "g_walrus", "g_fstr", "g_slotslot", "g_helper", "g_try", "g_class_const",
                 "p_aug", "p_tuple", "p_early", "p_slot_aug", "p_with", "p_slotslot_write",
                 "p_comprehension"]
        for name in plain:
            kind, facts = found[name]
            self.assertEqual(facts.flags, (), name)
            self.assertEqual((set(facts.reads), set(facts.writes)), EXPECT[name], name)

    def test_the_extra_cases(self):
        found = {n: f for n, (k, f) in inspect_class(Par).items()}
        codes = lambda name: {fl.code for fl in found[name].flags}
        self.assertIn("no-source", codes("g_wrapped"))  # the code that runs is the wrapper's
        self.assertIn("unknown-call", codes("g_lru"))
        self.assertIn("unknown-call", codes("g_desc"))
        self.assertIn("in-place", codes("g_private"))  # a class attribute that is state
        self.assertIn("in-place", codes("p_immutable_typed_subscript"))
        self.assertIn("in-place", codes("p_immutable_alias"))
        self.assertEqual((found["g_base_const_slot"].flags, found["g_base_const_slot"].reads), ((), frozenset({"comp.x"})))


if __name__ == "__main__":
    unittest.main()
