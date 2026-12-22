"""The model layer's guarantees about the objects themselves:

- a slot takes an object of the class it accepts (or of a subclass), and None only where
  ``none_ok=True``: at ``__init__`` and on every assignment after, refused naming the slot and what
  it takes;
- each distinct ``__pre_init__`` and ``__on_init__`` of a class and its bases runs once, base first,
  and an error in one raises;
- a class's property table holds every property its objects have (a plain mixin's too, and those
  with ``save=False``), kept in the class's own ``__dict__``; rows record the saved ones;
- `ArrangementMap.refused` is looked up by ``(object, name)``;
- the graph and the access rule keep nothing of a class defined again or of a root dropped;
- building an object makes no logger until a message passes the level, and its random default name
  reads the word lists once.
"""

import gc
import logging
import re
import unittest
import warnings
import weakref
from unittest import mock

from engforge import System, Component, forge, field, Slot, Signal, Solver
from engforge import logging as forge_logging
from engforge.access import ArrangementMap, Refusal, mapping
from engforge.properties import system_property
from engforge.problem.graph import graph


@forge
class Part(Component):
    x: float = field(default=1.0)


@forge
class SubPart(Part):
    pass


@forge
class Other(Component):
    y: float = field(default=1.0)


@forge
class Host(System):
    a: float = field(default=1.0)
    part: Part = Slot.define(Part)


@forge
class MaybeHost(System):
    a: float = field(default=1.0)
    part: Part = Slot.define(Part, none_ok=True)


class TestSlotAssignment(unittest.TestCase):
    def refused(self, h, value):
        before = h.part
        with self.assertRaises(TypeError) as caught:
            h.part = value
        self.assertIs(h.part, before)  # (refused before it is stored)
        return str(caught.exception)

    def test_another_component_class_is_refused_naming_the_slot(self):
        msg = self.refused(Host(), Other())
        self.assertIn("Host.part", msg)
        self.assertIn("Part", msg)
        self.assertIn("Other", msg)

    def test_a_number_is_refused(self):
        self.assertIn("Host.part", self.refused(Host(), 5))

    def test_the_class_itself_is_refused(self):
        self.assertIn("Host.part", self.refused(Host(), Part))

    def test_none_is_refused_where_none_ok_is_false(self):
        msg = self.refused(Host(), None)
        self.assertIn("Host.part", msg)
        self.assertIn("none_ok", msg)

    def test_none_ok_alone_decides_none_at_init(self):
        with self.assertRaises(TypeError):
            Host(part=None)  # (default_ok=True makes the default, and allows no None)
        self.assertIsNone(MaybeHost(part=None).part)

    def test_an_accepted_object_is_taken_and_the_run_reads_it(self):
        h = Host()
        h.part = SubPart(x=4.0)
        m = MaybeHost()
        m.part = None
        m.part = Part(x=2.0)
        self.assertEqual(h.part.x, 4.0)
        res = h.eval()()
        self.assertEqual(res.dataframe["part.x"].iloc[-1], 4.0)
        self.assertEqual(m.eval()().dataframe["part.x"].iloc[-1], 2.0)


HOOKS = []


@forge
class PreBase(Component):
    x: float = field(default=1.0)

    def __pre_init__(self):
        HOOKS.append("pre base")

    def __on_init__(self):
        HOOKS.append("on base")


@forge
class PreMid(PreBase):
    pass


@forge
class PreLeaf(PreMid):
    def __pre_init__(self):
        HOOKS.append("pre leaf")

    def __on_init__(self):
        HOOKS.append("on leaf")


@forge
class InitBase(Component):
    x: float = field(default=1.0)

    def __on_init__(self):
        raise ValueError("base init failed")


@forge
class InitLeaf(InitBase):
    def __on_init__(self):
        pass


@forge
class PreFails(Component):
    x: float = field(default=1.0)

    def __pre_init__(self):
        raise RuntimeError("pre init failed")


class TestInitHooks(unittest.TestCase):
    def test_each_hook_runs_once_base_first(self):
        HOOKS.clear()
        PreMid()
        self.assertEqual(HOOKS, ["pre base", "on base"])
        HOOKS.clear()
        PreLeaf()
        self.assertEqual(HOOKS, ["pre base", "pre leaf", "on base", "on leaf"])

    def test_an_error_in_a_base_hook_raises(self):
        with self.assertRaises(ValueError):
            InitLeaf()
        with self.assertRaises(RuntimeError):
            PreFails()


class Extras:
    """a plain mixin"""

    @system_property
    def doubled(self) -> float:
        return 2 * self.a


@forge
class WithMixin(Extras, System):
    a: float = field(default=3.0)

    @system_property
    def own(self) -> float:
        return self.a


@forge
class Unsaved(System):
    a: float = field(default=2.0)
    t: float = field(default=0.0)
    copy_twice = Signal.define("t", "twice")

    @system_property(save=False)
    def twice(self):
        return 2 * self.a

    @system_property
    def saved(self) -> float:
        return 2 * self.a


@forge
class Twig(Component):
    x: float = field(default=1.0)


@forge
class Tree(System):
    a: float = field(default=1.0)
    twig: Twig = Slot.define(Twig)
    av = Solver.declare_var("a", combos="fit")
    eq = Solver.con_eq("a", 2.0, combos="fit")

    @system_property(save=False)
    def pulled(self):
        return self.twig.x


class TestThePropertyTable(unittest.TestCase):
    def test_a_mixin_property_is_in_the_table_and_the_row(self):
        self.assertIn("doubled", WithMixin.system_properties_classdef())
        self.assertIn("doubled", graph.schema(WithMixin).properties)
        row = WithMixin().eval()().dataframe.iloc[-1]
        self.assertEqual(row["doubled"], 6.0)
        self.assertEqual(row["own"], 3.0)

    def test_a_property_not_saved_is_in_the_schema_and_no_column(self):
        sch = graph.schema(Unsaved)
        self.assertIn("twice", sch.properties)
        self.assertFalse(sch.properties["twice"].save)
        self.assertNotIn("twice", Unsaved.system_properties_classdef())
        self.assertEqual(sch.named("twice").kind, "property")
        row = Unsaved().eval()().dataframe.iloc[-1]
        self.assertNotIn("twice", row.index)
        self.assertEqual(row["t"], 4.0)  # (the signal copied it)

    def test_a_property_not_saved_is_no_settable_ref(self):
        self.assertFalse(graph.ref(Unsaved(), "twice").allow_set)

    def test_a_property_not_saved_is_in_the_static_map_and_the_tally(self):
        u = Unsaved()
        u.eval()()
        node = ("attr", Unsaved, "twice")
        self.assertIn(node, graph.G)
        self.assertEqual(graph.G.nodes[node]["kind"], "property")
        edges = {k for _, _, k in graph.G.out_edges(node, keys=True)}
        self.assertIn(("reads", "a"), edges)
        with mapping() as t:
            u.twice
        try:
            self.assertIn((Unsaved, "twice"), t.rows)
        finally:
            t.clear()

    def test_the_problem_map_names_it(self):
        pb = Unsaved().eval()
        pb()
        self.assertIn("twice", set(pb.map.nodes))

    def test_the_diagram_draws_what_it_reads(self):
        t = Tree(twig=Twig())
        edges = {(e["from"], e["to"]) for e in t.xdsm(combos="fit", map=True)["edges"]}
        self.assertIn(("c_twig", "system"), edges)  # pulled (on the system) reads twig.x

    def test_the_table_is_the_class_own(self):
        @forge
        class Named(System):
            a: float = field(default=1.0)

            @system_property
            def p(self) -> float:
                return self.a

        Named.system_properties_classdef()  # (the base's table is made first)
        Base = Named

        class Named(Base):  # a plain subclass with its base's name
            @system_property
            def q(self) -> float:
                return 2 * self.a

        self.assertEqual(set(Named.system_properties_classdef()) - set(System.system_properties_classdef()), {"p", "q"})
        self.assertEqual(set(Base.system_properties_classdef()) - set(System.system_properties_classdef()), {"p"})
        self.assertEqual(Base().eval()().dataframe["p"].iloc[-1], 1.0)


@forge
class Hidden(System):
    a: float = field(default=1.0)

    @system_property
    def sneaky(self) -> float:
        return getattr(self, "a")  # refused: reaches the object by name


class TestRefusedLookup(unittest.TestCase):
    def test_refused_is_looked_up_by_object_and_name(self):
        h = Hidden()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h.eval()()
        refused = ArrangementMap(h).refused
        self.assertEqual(list(refused), [(h, "sneaky")])
        self.assertIn((h, "sneaky"), refused)
        self.assertIsInstance(refused[(h, "sneaky")], Refusal)
        self.assertIs(refused.get((h, "sneaky")), refused[(h, "sneaky")])
        self.assertNotIn((h, "a"), refused)
        self.assertNotIn((Hidden(), "sneaky"), refused)  # (by the object, not its class)
        self.assertIsNone(refused.get((h, "a")))
        with self.assertRaises(KeyError):
            refused[(h, "a")]


class TestTheSingletonIsBounded(unittest.TestCase):
    def test_a_class_defined_again_is_not_kept(self):
        made = []
        for i in range(50):  # as a notebook cell run again defines it

            @forge
            class Again(System):
                a: float = field(default=1.0)

                @system_property(cache=True)
                def dbl(self) -> float:
                    return 2 * self.a

            s = Again(a=float(i))
            self.assertEqual(s.dbl, 2.0 * i)
            self.assertEqual(s.eval()().dataframe["dbl"].iloc[-1], 2.0 * i)
            made.append(weakref.ref(Again))
            del s, Again
        gc.collect()
        graph._reap()
        gc.collect()
        self.assertEqual(sum(1 for r in made if r() is not None), 1)  # (the one registered now)

    def test_dropped_roots_leave_no_verification_behind(self):
        gc.collect()
        graph._reap()
        before = len(graph._verified_at)
        for i in range(300):
            h = Host(a=float(i))
            h.eval()()
            del h
        gc.collect()
        graph._reap()
        self.assertLessEqual(len(graph._verified_at), before + 1)


class TestCheapBuilds(unittest.TestCase):
    def test_a_debug_below_the_level_makes_no_logger(self):
        with mock.patch.object(forge_logging, "LOG_LEVEL", logging.INFO):
            p = Part()
            self.assertIsNone(p.__dict__.get("_log"))
            p.debug("below the level")
            self.assertIsNone(p.__dict__.get("_log"))
            with mock.patch.object(forge_logging.LoggingMixin, "installSTDLogger"):
                p.info("at the level")  # (no handler: nothing printed)
            self.assertIsNotNone(p.__dict__.get("_log"))

    def test_random_names_read_the_word_lists_once(self):
        import randomname.util

        Part()
        with mock.patch.object(randomname.util, "get_groups_list", wraps=randomname.util.get_groups_list) as read:
            names = {Part().name for _ in range(20)}
        self.assertEqual(read.call_count, 0)
        self.assertGreater(len(names), 1)  # (random)
        for name in names:
            self.assertRegex(name, re.compile(r"^part-[a-z0-9_]+(-[a-z0-9_]+)+$"))


if __name__ == "__main__":
    unittest.main()
