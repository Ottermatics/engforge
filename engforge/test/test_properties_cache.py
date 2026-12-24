"""The property surface: ``@system_property`` with ``cache=`` and ``save=``.

- ``@system_property``: computed at every read, and recorded in every row (its return annotation is
  int, float or str).
- ``cache=True``: the value is kept until something its row reads is written (the access rule's
  row, or ``reads=``).
- ``save=False``: any value, not recorded in rows (the class's property table holds it, its
  ``save`` off).
- A value computed once per object is a ``functools.cached_property``.
"""

import inspect
import unittest

import numpy as np

import engforge
from engforge import System, Component, Configuration, forge, field, Slot
from engforge import properties
from engforge.properties import system_property


def setUpModule():
    # the cache audit recomputes on every hit; this module counts getter evaluations, so it runs
    # with the audit off (restored after)
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    from engforge.audit import audit
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)


CALLS = {}


def counted(name):
    """count a getter's evaluation (a function: the getter itself keeps no table)"""
    CALLS[name] = CALLS.get(name, 0) + 1


@forge
class Part(Component):
    x: float = field(default=1.0)


@forge
class Host(System):
    a: float = field(default=1.0)
    b: float = field(default=1.0)
    part: Part = Slot.define(Part)

    @system_property
    def plain(self) -> float:
        counted("plain")
        return self.a + 1.0

    @system_property(cache=True)
    def heavy(self) -> float:
        counted("heavy")
        return 2.0 * self.a

    @system_property(cache=True, save=False)
    def table(self) -> dict:
        counted("table")
        return {"a": self.a, "x": self.part.x}

    @system_property(save=False)
    def vector(self):
        return np.array([self.a, self.b])


@forge
class Settings(Configuration):
    """a forge class that is no component: the writes to it are not followed"""

    a: float = field(default=1.0)

    @system_property(cache=True)
    def twice(self) -> float:
        return 2.0 * self.a


class Plain:
    v = 1.0

    @system_property(cache=True, save=False)
    def w(self):
        return self.v


def host() -> Host:
    CALLS.clear()
    return Host(part=Part())


class TestSurface(unittest.TestCase):
    def test_a_property_has_one_decorator_and_no_other_name(self):
        for name in (
            "cached_system_property",
            "solver_cached",
            "instance_cached",
            "cache_prop",
            "sys_prop",
            "system_prop",
            "cached_sys_prop",
            "cached_system_prop",
        ):
            self.assertFalse(hasattr(properties, name), name)
            self.assertFalse(hasattr(engforge, name), name)

    def test_the_keywords_are_given_by_name(self):
        params = inspect.signature(system_property.__init__).parameters
        self.assertEqual(
            list(params), ["self", "fget", "fset", "fdel", "doc", "desc", "label", "units", "reads", "cache", "save"]
        )
        named = [n for n, p in params.items() if p.kind is inspect.Parameter.KEYWORD_ONLY]
        self.assertEqual(named, ["desc", "label", "units", "reads", "cache", "save"])

    def test_a_plain_getter_is_computed_at_every_read(self):
        s = host()
        s.plain, s.plain
        self.assertEqual(CALLS["plain"], 2)

    def test_a_cached_getter_is_kept_until_its_object_is_written(self):
        s = host()
        self.assertEqual(s.heavy, 2.0)
        s.heavy, s.heavy
        self.assertEqual(CALLS["heavy"], 1)
        s.a = 5.0
        self.assertEqual(s.heavy, 10.0)
        self.assertEqual(CALLS["heavy"], 2)

    def test_a_cached_getter_follows_what_its_slots_hold(self):
        s = host()
        self.assertEqual(s.table["x"], 1.0)
        s.part.x = 3.0
        self.assertEqual(s.table["x"], 3.0)
        self.assertEqual(CALLS["table"], 2)

    def test_a_value_not_saved_takes_any_type_and_is_no_column(self):
        names = set(Host.system_properties_classdef())
        self.assertTrue({"plain", "heavy"} <= names)
        self.assertFalse({"table", "vector"} & names)
        row = host().eval()().dataframe.iloc[-1]
        self.assertIn("heavy", row.index)
        self.assertNotIn("table", row.index)
        self.assertNotIn("vector", row.index)
        self.assertEqual(host().vector.tolist(), [1.0, 1.0])

    def test_a_saved_value_is_a_number_or_text(self):
        with self.assertRaises(Exception):

            @system_property
            def bad(self) -> list:
                return [1]

        with self.assertRaises(Exception):

            @system_property(cache=True)
            def worse(self) -> dict:
                return {}

    def test_a_value_is_cached_only_where_writes_are_followed(self):
        for make, cls in ((Settings, "Settings"), (Plain, "Plain")):
            with self.assertRaises(TypeError) as caught:
                getattr(make(), "twice" if make is Settings else "w")
            self.assertIn(cls, str(caught.exception))

    def test_class_level_access_gives_the_descriptor(self):
        self.assertIs(Host.heavy, Host.__dict__["heavy"])
        self.assertTrue(Host.heavy.cache and Host.heavy.save)
        self.assertFalse(Host.plain.cache)
        self.assertFalse(Host.table.save)
        self.assertEqual(Host.heavy.gname, "heavy")

    def test_the_setter_chain_keeps_cache_and_save(self):
        def g(self):
            return 1

        p = system_property(cache=True, save=False, reads=["x"])(g)
        q = p.setter(lambda self, v: None)
        self.assertTrue(q.cache)
        self.assertFalse(q.save)
        self.assertEqual(q.reads, ("x",))

    def test_a_subclass_passes_its_keywords_by_name(self):
        class Sub(system_property):
            def __init__(self, fget=None, fset=None, fdel=None, doc=None, *, extra=None, **kw):
                super().__init__(fget, fset, fdel, doc, **kw)
                self.extra = extra

        @forge
        class PS(System):
            @Sub(extra=1, units="m", cache=True)
            def c(self) -> float:
                return 4.0

        self.assertEqual(PS().c, 4.0)
        self.assertEqual(PS.__dict__["c"].units, "m")
        self.assertTrue(PS.__dict__["c"].cache)
        self.assertEqual(PS.__dict__["c"].extra, 1)


if __name__ == "__main__":
    unittest.main()
