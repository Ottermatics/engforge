"""Cache validity by registration (``@system_property(cache=True)``): a kept value is stale when an
address its row reaches is written -- a field it reads, the slot it reads a component through, or
(through a property it reads) what that property reads. A getter whose row the rule cannot follow
cannot be cached: reading it raises and asks for ``reads=``. Values are kept on the graph by object,
not on the object, and survive a problem that writes nothing they read."""

import copy
import unittest

from engforge import System, Component, forge, field, Slot, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.problem.graph import graph

CALLS = {}


def setUpModule():
    # the cache audit recomputes on every hit; this module counts getter evaluations, so it runs
    # with the audit off (restored after)
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    from engforge.audit import audit
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)


def counted(name):
    CALLS[name] = CALLS.get(name, 0) + 1


@forge
class Part(Component):
    x: float = field(default=1.0)
    y: float = field(default=2.0)


@forge
class Host(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    part: Part = Slot.define(Part)
    sib: Part = field(default=None)  # a sibling held in a field that is no slot

    @system_property(cache=True)
    def heavy(self) -> float:
        counted("heavy")
        return 2.0 * self.a

    @system_property(cache=True)
    def through(self) -> float:
        counted("through")
        return self.part.x + 1.0

    @system_property
    def mid(self) -> float:
        return self.part.x + self.a

    @system_property(cache=True)
    def via(self) -> float:
        counted("via")
        return self.mid * 3.0

    # (save=False, as `unfollowed`: read by their tests, not recorded: a row reads every saved
    # getter, and these raise where the sibling is None, and where the map cannot follow)
    @system_property(cache=True, save=False)
    def sibling(self) -> float:
        counted("sibling")
        return self.sib.x + self.a

    @system_property(cache=True, save=False)
    def unfollowed(self) -> float:
        return getattr(self, "a") + 1.0

    @system_property(cache=True, reads=["a"])
    def stated(self) -> float:
        counted("stated")
        return getattr(self, "a") + 1.0


@forge
class Tank(System):
    h: float = field(default=0.0)
    q: float = field(default=1.0)
    k: float = field(default=2.0)
    fill = Time.integrate("h", "q")

    @system_property(cache=True)
    def clocked(self) -> float:
        return self.k * self.time


@forge
class Leaf(Component):
    k: float = field(default=1.0)


@forge
class Leaves(ComponentDict):
    component_type: type = field(default=Leaf)


@forge
class Tree(System):
    leaves = Slot.define_iterator(Leaves)
    z: float = field(default=0.0)

    @system_property(cache=True, reads=["leaves.k"])  # (a sum over a collection: stated)
    def total(self) -> float:
        counted("total")
        return sum(m.k for m in self.leaves.data.values())


@forge
class Whole(System):
    """its value is made of whatever it holds, and says so; dn/dt = 1"""

    a: float = field(default=1.0)
    n: float = field(default=0.0)
    part: Part = Slot.define(Part)
    leaves = Slot.define_iterator(Leaves)
    tick = Time.integrate("n", "rate")

    @system_property
    def rate(self) -> float:
        return 1.0

    @system_property(cache=True, reads="*")
    def all_of_it(self) -> float:
        counted("all_of_it")
        held = self.part.x + sum(m.k for m in self.leaves.data.values())
        return self.__dict__["a"] + held + self.time


class times_n(system_property):
    """its value is its getter's times the object's `n`"""

    also_reads = ("n",)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj.n * super().__get__(obj, objtype)


@forge
class Batch(Component):
    a: float = field(default=2.0)
    n: float = field(default=1.0)

    @times_n
    def cost(self) -> float:
        return self.a * 10

    @system_property(cache=True)
    def doubled(self) -> float:
        return 2 * self.cost

    @times_n(cache=True)
    def kept(self) -> float:
        counted("kept")
        return self.a * 10


def host(**kw) -> Host:
    CALLS.clear()
    return Host(part=Part(), **kw)


class TestAGetterThatReadsAnything(unittest.TestCase):
    """``cache=True, reads="*"``: the value is kept until anything is written, anywhere"""

    def test_any_write_makes_it_stale(self):
        s = Whole(part=Part(), leaves=Leaves())
        s.leaves["one"] = Leaf(k=1.0)
        CALLS.clear()
        self.assertEqual((s.all_of_it, s.all_of_it, CALLS["all_of_it"]), (3.0, 3.0, 1))
        writes = (
            (lambda: setattr(s, "a", 2.0), 4.0),
            (lambda: setattr(s.part, "x", 5.0), 8.0),
            (lambda: setattr(s, "part", Part(x=6.0)), 9.0),
            (lambda: setattr(s.leaves["one"], "k", 2.0), 10.0),
            (lambda: s.leaves.__setitem__("two", Leaf(k=3.0)), 13.0),
            (lambda: s.mark_changed(), 13.0),
            (lambda: setattr(Part(), "y", 7.0), 13.0),  # (an object it does not hold)
        )
        for calls, (write, value) in enumerate(writes, start=2):
            write()
            self.assertEqual((s.all_of_it, s.all_of_it, CALLS["all_of_it"]), (value, value, calls))

    def test_it_follows_the_clock(self):
        s = Whole(part=Part(), leaves=Leaves())
        df = s.simulate(dt=0.5, duration=1.0)().dataframe
        self.assertEqual(df["all_of_it"].tolist(), [2.0, 2.5, 3.0])


class TestWhatMakesAValueStale(unittest.TestCase):
    def test_a_write_to_a_field_it_does_not_read_keeps_the_value(self):
        h = host()
        self.assertEqual(h.heavy, 2.0)
        h.b = 5.0
        self.assertEqual(h.heavy, 2.0)
        self.assertEqual(CALLS["heavy"], 1)

    def test_a_write_to_what_it_reads_recomputes(self):
        h = host()
        h.heavy
        h.a = 3.0
        self.assertEqual(h.heavy, 6.0)
        self.assertEqual(CALLS["heavy"], 2)

    def test_a_field_of_a_held_component(self):
        h = host()
        h.through
        h.part.y = 9.0  # not read
        h.through
        self.assertEqual(CALLS["through"], 1)
        h.part.x = 5.0
        self.assertEqual(h.through, 6.0)
        self.assertEqual(CALLS["through"], 2)

    def test_a_slot_swapped(self):
        h = host()
        h.through
        h.part = Part(x=7.0)
        self.assertEqual(h.through, 8.0)

    def test_through_a_property_it_reads(self):
        h = host()
        self.assertEqual(h.via, 6.0)
        h.b = 9.0
        h.via
        self.assertEqual(CALLS["via"], 1)
        h.part.x = 2.0
        self.assertEqual(h.via, 9.0)

    def test_through_a_property_whose_class_reads_the_object_too(self):
        b = Batch()
        self.assertEqual((b.doubled, b.kept), (40.0, 20.0))
        b.n = 3.0
        self.assertEqual((b.doubled, b.kept), (120.0, 60.0))

    def test_a_sibling_held_in_a_field_written_inside_a_problem(self):
        s = Part(x=15.0)
        h = host(sib=s)
        with h.eval():
            self.assertEqual(h.sibling, 16.0)
            s.x = 16.0
            self.assertEqual(h.sibling, 17.0)

    def test_a_put_back_recomputes(self):
        h = host()
        self.assertEqual(h.heavy, 2.0)
        with h.eval():
            h.a = 5.0
            self.assertEqual(h.heavy, 10.0)
        self.assertEqual(h.a, 1.0)  # (eval puts the system back)
        self.assertEqual(h.heavy, 2.0)

    def test_mark_changed_recomputes_every_value_of_the_object(self):
        h = host()
        h.heavy, h.through
        h.mark_changed()
        h.heavy, h.through
        self.assertEqual((CALLS["heavy"], CALLS["through"]), (2, 2))

    def test_a_jacobian_then_a_cached_read(self):
        h = host()
        self.assertEqual(h.heavy, 2.0)
        h.jacobian(of="heavy", wrt="a")
        self.assertEqual(h.a, 1.0)
        self.assertEqual(h.heavy, 2.0)
        h.a = 4.0
        self.assertEqual(h.heavy, 8.0)

    def test_a_stated_fan_over_a_collection_follows_its_members(self):
        CALLS.clear()
        t = Tree(leaves=Leaves())
        t.leaves["a"] = Leaf(k=1.0)
        self.assertEqual(t.total, 1.0)
        t.z = 4.0  # not read
        t.total
        self.assertEqual(CALLS["total"], 1)
        t.leaves["b"] = Leaf(k=2.0)  # a member added
        self.assertEqual(t.total, 3.0)
        t.leaves["a"].k = 5.0  # a member's field
        self.assertEqual(t.total, 7.0)
        del t.leaves["b"]  # a member taken away
        self.assertEqual(t.total, 5.0)

    def test_the_clock_is_kept_with_the_value(self):
        t = Tank()
        res = t.simulate(dt=0.1, duration=1.0)()
        df = res.dataframe
        self.assertEqual(df["clocked"].tolist(), (2.0 * df["time"]).tolist())


class TestWhereValuesAreKept(unittest.TestCase):
    def test_a_value_survives_a_problem_that_writes_nothing_it_reads(self):
        h = host()
        h.heavy
        h.eval(b=[3.0])()
        h.heavy
        self.assertEqual(CALLS["heavy"], 1)

    def test_values_are_kept_on_the_graph_not_on_the_object(self):
        h = host()
        h.heavy
        self.assertFalse({"_heavy", "_heavy_tok"} & set(h.__dict__))

    def test_a_copy_keeps_none_of_the_originals(self):
        h = host()
        h.heavy
        c = copy.deepcopy(h)
        c.a = 3.0
        self.assertEqual((h.heavy, c.heavy), (2.0, 6.0))


class TestWhatCannotBeCached(unittest.TestCase):
    def test_a_property_class_that_reads_the_object_and_does_not_say_what(self):
        class silent(times_n):
            def __get__(self, obj, objtype=None):
                return self if obj is None else obj.a + super().__get__(obj, objtype)

        @forge
        class Mute(Component):
            a: float = field(default=2.0)
            n: float = field(default=1.0)

            @silent
            def cost(self) -> float:
                return 10.0

            @silent(reads=["a", "n"])
            def stated(self) -> float:
                return 10.0

            @system_property(cache=True)
            def over_cost(self) -> float:
                return self.cost

            @system_property(cache=True)
            def over_stated(self) -> float:
                return self.stated

        m = Mute()
        with self.assertRaisesRegex(TypeError, "also_reads"):
            m.over_cost
        self.assertEqual(m.over_stated, 12.0)
        m.a = 5.0
        self.assertEqual(m.over_stated, 15.0)

    def test_a_getter_the_rule_cannot_follow_asks_for_reads(self):
        h = host()
        with self.assertRaises(TypeError) as caught:
            h.unfollowed
        text = str(caught.exception)
        self.assertIn("reads=", text)
        self.assertIn("test_cache_validity.py:", text)

    def test_a_statement_makes_it_cacheable(self):
        h = host()
        self.assertEqual(h.stated, 2.0)
        h.b = 4.0
        h.stated
        self.assertEqual(CALLS["stated"], 1)
        h.a = 2.0
        self.assertEqual(h.stated, 3.0)


if __name__ == "__main__":
    unittest.main()
