"""The address registry: the problem graph gives every forge object a uid (a small int, counted, never
used again in the process) and every (object, name) a gid; a Ref's address is (uid, key), the
address the graph numbers (graph.gid). An address outlives nothing: once its object is collected, a
new object never answers to it, though Python may give the new object the same id()."""

import copy
import gc
import unittest

from engforge import System, Component, forge, field, Slot
from engforge.problem_graph import graph
from engforge.system_reference import Ref


@forge
class Leaf(Component):
    y: float = field(default=1.0)


@forge
class Holder(System):
    x: float = field(default=0.0)
    leaf: Leaf = Slot.define(Leaf)


def tearDownModule():
    for cls in (Leaf, Holder):
        graph.forget(cls)


class TestUids(unittest.TestCase):
    def test_a_uid_is_a_small_int_and_each_object_has_its_own(self):
        a, b = Holder(leaf=Leaf()), Holder(leaf=Leaf())
        ua, ub = graph.uid(a), graph.uid(b)
        self.assertIs(type(ua), int)
        self.assertLess(ua, 2**53)  # counted, not a 128-bit random number
        self.assertEqual(len({ua, ub, graph.uid(a.leaf), graph.uid(b.leaf)}), 4)

    def test_a_copy_has_its_own_uid(self):
        a = Holder(leaf=Leaf())
        c = copy.copy(a)
        self.assertNotEqual(graph.uid(c), graph.uid(a))
        self.assertIs(graph.instance(graph.uid(a)), a)
        self.assertIs(graph.instance(graph.uid(c)), c)

    def test_a_uid_is_never_given_again(self):
        a = Holder(leaf=Leaf())
        u = graph.uid(a)
        del a
        gc.collect()
        b = Holder(leaf=Leaf())  # (an event: the collected one is reaped)
        self.assertGreater(graph.uid(b), u)
        self.assertIsNone(graph.instance(u))


class TestGids(unittest.TestCase):
    def test_a_gid_names_one_object_and_name_and_stays(self):
        h = Holder(leaf=Leaf())
        g = graph.gid(h, "x")
        self.assertIs(type(g), int)
        self.assertEqual(graph.gid(h, "x"), g)
        self.assertEqual(graph.address(g), (graph.uid(h), "x"))
        self.assertNotEqual(graph.gid(h.leaf, "y"), g)
        self.assertNotEqual(graph.gid(Holder(leaf=Leaf()), "x"), g)
        h.eval(x=2.0)()
        h.eval(x=3.0)()
        self.assertEqual(graph.gid(h, "x"), g)  # problems run on it: the same gid

    def test_a_gid_goes_with_its_object(self):
        h = Holder(leaf=Leaf())
        g = graph.gid(h, "x")
        del h
        gc.collect()
        Holder(leaf=Leaf())  # (an event: the collected one is reaped)
        self.assertIsNone(graph.address(g))


class TestRefAddress(unittest.TestCase):
    def test_a_refs_address_is_its_node_in_the_map(self):
        h = Holder(leaf=Leaf())
        self.assertEqual(Ref(h, "x").address, (graph.uid(h), "x"))
        self.assertEqual(Ref(h.leaf, "y").address, (graph.uid(h.leaf), "y"))
        self.assertEqual(graph.ref(h, "x").address, (graph.uid(h), "x"))
        self.assertEqual(graph.address(graph.gid(h, "x")), Ref(h, "x").address)
        self.assertEqual(graph.address(graph.gid(h.leaf, "y")), Ref(h.leaf, "y").address)

    def test_refs_made_apart_agree_and_differ_by_object(self):
        h = Holder(leaf=Leaf())
        self.assertEqual(Ref(h, "x").address, Ref(h, "x", False, True).address)
        self.assertNotEqual(Ref(h, "x").address, Ref(copy.copy(h), "x").address)
        self.assertNotEqual(Ref(h, "x").address, Ref(h.leaf, "x").address)

    def test_a_dict_ref_is_not_an_objects_address(self):
        d = {"x": 1.0}
        self.assertNotEqual(Ref(d, "x").address[0], graph.uid(Holder(leaf=Leaf())))
        self.assertEqual(Ref(d, "x").address, Ref(d, "x").address)

    def test_an_address_does_not_come_from_id(self):
        """Python gives a new object the id() of a collected one, so an address taken from id()
        would name the new object, and whatever kept the old address (a cache, a compiled layout)
        would read or write the wrong object. Made certain here: were every object given one id(),
        two objects' fields would still have two addresses"""
        from unittest import mock
        from engforge import system_reference

        a, b = Holder(leaf=Leaf()), Holder(leaf=Leaf())
        with mock.patch.object(system_reference, "id", create=True, new=lambda obj: 42):
            self.assertNotEqual(Ref(a, "x").address, Ref(b, "x").address)


if __name__ == "__main__":
    unittest.main()
