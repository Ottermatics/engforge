"""Source inspection (Phase D1, D2): what a getter or a procedure reads, writes and calls on its own
object, read off its source by the narrow rule; everything else flagged with a reason, never guessed
(attempt1's families: local aliases, loops over members, access by name or storage, the object
handed on, memoised helpers, in-place library calls); one alert per class."""

import functools
import importlib
import os
import sys
import tempfile
import textwrap
import unittest
import uuid
import warnings

from engforge import System, Component, forge, field, Slot, Solver
from engforge.component_collections import ComponentDict
from engforge.properties import system_property, solver_cached
from engforge.problem_graph import graph
from engforge.inspection import inspect_class, MapWarning, FLAGS, alert


def handle(obj):
    return obj.a


def total_of(values):
    return float(len(values))


@forge
class Part(Component):
    w: float = field(default=1.0)
    h: float = field(default=2.0)

    @system_property
    def area(self) -> float:
        return self.w * self.h

    def helper(self):
        return self.w


@forge
class Parts(ComponentDict):
    component_type = Part


_ns = {}
exec("def generated(self):\n    self.a = 1.0\n", _ns)


@forge
class Shapes(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    items: list = field(factory=list)
    table: dict = field(factory=dict)
    part: Part = Slot.define(Part)
    parts = Slot.define_iterator(Parts)

    # --- covered -------------------------------------------------------------
    @system_property
    def read_field(self) -> float:
        return self.a + self.b

    @system_property
    def read_chain(self) -> float:
        return self.part.w

    @system_property
    def read_held_property(self) -> float:
        return self.part.area

    @system_property
    def read_property(self) -> float:
        return self.read_field * 2

    @system_property
    def table_get(self) -> float:
        return self.table.get("k", 0.0)

    @system_property
    def count(self) -> float:
        return float(len(self.items))

    @system_property
    def composed(self) -> float:
        return self._covered() + 1.0

    def _covered(self):
        return self.a

    @property
    def plain(self):
        return self.b

    @system_property
    def through_plain(self) -> float:
        return self.plain

    @system_property
    def guarded(self) -> float:
        return 0.0 if self.part is None else self.part.w

    @system_property
    def logs(self) -> float:
        self.info("reading a")
        return self.a

    @system_property
    def typed(self) -> float:
        return 1.0 if isinstance(self, Shapes) else 0.0

    @staticmethod
    def twice(x):
        return 2 * x

    @system_property
    def static_call(self) -> float:
        return self.twice(self.a)

    @system_property
    def loops_values(self) -> float:
        total = 0.0
        for v in self.table.values():
            total += v
        return total

    @system_property
    def clocked(self) -> float:
        return self.time * self.a  # the time axis

    @solver_cached
    def cached(self):
        return self.b

    @system_property
    def through_cached(self) -> float:
        return self.cached

    # --- flagged ---------------------------------------------------------------
    @system_property
    def aliased(self) -> float:
        p = self.part
        return p.w

    @system_property
    def by_name(self) -> float:
        return getattr(self, "a")

    @system_property
    def by_storage(self) -> float:
        return self.__dict__["a"]

    @system_property
    def handed_on(self) -> float:
        return float(handle(self))

    @system_property
    def component_handed_on(self) -> float:
        return float(handle(self.part))

    @system_property
    def held_method(self) -> float:
        return self.part.helper()

    @system_property
    def closure(self) -> float:
        f = lambda: self.a
        return f()

    @system_property
    def uses_super(self) -> float:
        return float(len(super().__repr__()))

    @system_property
    def via_flagged(self) -> float:
        return self._by_name()

    def _by_name(self):
        return self.__dict__["b"]

    @system_property
    def container_to_call(self) -> float:
        return total_of(self.items)  # handed to a function not known to leave it alone

    @system_property
    def container_to_pure(self) -> float:
        return float(sum(self.items)) + float(max(self.items, default=0.0))

    @system_property
    def outside_state(self) -> float:
        return self._scratch

    @functools.lru_cache(maxsize=None)
    def memo(self):
        return self.a

    @system_property
    def memoised(self) -> float:
        return self.memo()

    @system_property
    def members(self) -> float:
        return sum(p.w for p in self.parts.values())

    @system_property
    def bound_method(self) -> float:
        f = self._covered
        return f()

    # --- procedures ------------------------------------------------------------
    @Solver.procedure
    def write_field(self):
        self.b = self.a * 2

    @Solver.procedure
    def write_chain(self):
        self.part.w = self.a

    @Solver.procedure
    def augment(self):
        self.a += 1.0

    @Solver.procedure
    def unpack(self):
        self.a, self.b = 1.0, 2.0

    @Solver.procedure
    def put_part(self):
        self.part = Part()

    @Solver.procedure
    def item_store(self):
        self.items[0] = 1.0

    @Solver.procedure
    def appends(self):
        self.items.append(1.0)

    @Solver.procedure
    def deletes(self):
        del self.a

    @Solver.procedure
    def outside_write(self):
        self._scratch = 1.0

    @Solver.procedure
    def marks(self):
        self.mark_changed()

    @Solver.procedure
    def runs_problem(self):
        self.eval()()

    @Solver.procedure
    def loops_members(self):
        for p in self.parts.values():
            p.w = self.a

    @Solver.procedure
    def alias_changes(self):
        xs = self.items
        xs.append(2.0)

    lam = Solver.procedure(lambda self: None)
    generated = Solver.procedure(_ns["generated"])


def facts():
    return {name: f for name, (kind, f) in inspect_class(Shapes).items()}


class TestCovered(unittest.TestCase):
    """the narrow rule: what is understood gives exact reads, writes and calls, and no flag"""

    @classmethod
    def setUpClass(cls):
        cls.f = facts()

    def covered(self, name, reads=(), writes=(), calls=()):
        f = self.f[name]
        self.assertEqual(f.flags, (), f"{name} flagged: {f.flags}")
        self.assertEqual(f.reads, frozenset(reads), name)
        self.assertEqual(f.writes, frozenset(writes), name)
        self.assertEqual(f.calls, frozenset(calls), name)

    def test_fields(self):
        self.covered("read_field", reads={"a", "b"})

    def test_chain_through_a_slot(self):
        self.covered("read_chain", reads={"part.w"})
        self.covered("read_held_property", reads={"part.area"})

    def test_property(self):
        self.covered("read_property", reads={"read_field"})

    def test_method_of_a_field_value(self):
        self.covered("table_get", reads={"table"})
        self.covered("count", reads={"items"})
        self.covered("loops_values", reads={"table"})
        self.covered("container_to_pure", reads={"items"})  # builtins that leave it alone

    def test_composed_helpers(self):
        self.covered("composed", reads={"a"}, calls={"_covered"})
        self.covered("through_plain", reads={"b"}, calls={"plain"})
        self.covered("through_cached", reads={"b"}, calls={"cached"})

    def test_clock(self):
        self.covered("clocked", reads={"time", "a"})

    def test_guards_logging_type_tests_static(self):
        self.covered("guarded", reads={"part", "part.w"})
        self.covered("logs", reads={"a"})
        self.covered("typed")
        self.covered("static_call", reads={"a"})

    def test_writes(self):
        self.covered("write_field", reads={"a"}, writes={"b"})
        self.covered("write_chain", reads={"a"}, writes={"part.w"})
        self.covered("augment", reads={"a"}, writes={"a"})
        self.covered("unpack", writes={"a", "b"})
        self.covered("put_part", writes={"part"})


class TestFlagged(unittest.TestCase):
    """everything else is flagged with its reason code, file and line, never guessed"""

    @classmethod
    def setUpClass(cls):
        cls.f = facts()

    def flagged(self, name, code):
        f = self.f[name]
        codes = {fl.code for fl in f.flags}
        self.assertIn(code, codes, f"{name}: {f.flags}")
        for fl in f.flags:
            self.assertIn(fl.code, FLAGS)
            if fl.code != "no-source":
                self.assertTrue(fl.file.endswith("test_inspection.py"), fl)
                self.assertGreater(fl.line, 0)

    def test_alias(self):
        self.flagged("aliased", "alias")

    def test_computed(self):
        self.flagged("by_storage", "computed")  # self.__dict__["a"]: storage reached by name
        # getattr(self, "a") with a literal name resolves to a read, not a computed flag
        self.assertEqual(self.f["by_name"].flags, ())
        self.assertEqual(self.f["by_name"].reads, frozenset({"a"}))

    def test_escape(self):
        self.flagged("handed_on", "escape")
        self.flagged("component_handed_on", "escape")
        self.flagged("bound_method", "escape")

    def test_slot_call(self):
        self.flagged("held_method", "slot-call")

    def test_closure_and_super(self):
        self.flagged("closure", "closure")
        self.flagged("uses_super", "super")

    def test_flag_through_a_helper(self):
        self.flagged("via_flagged", "computed")
        self.assertTrue(any("via _by_name" in fl.detail for fl in self.f["via_flagged"].flags))

    def test_in_place(self):
        for name in ("container_to_call", "outside_state", "item_store", "appends", "deletes",
                     "outside_write", "marks", "alias_changes"):
            with self.subTest(name):
                self.flagged(name, "in-place")

    def test_unknown_call(self):
        self.flagged("memoised", "unknown-call")  # a memoised helper: not a plain function
        self.flagged("runs_problem", "unknown-call")  # a verb: the problem's own reads and writes

    def test_iteration(self):
        self.flagged("members", "iteration")
        self.flagged("loops_members", "iteration")

    def test_no_source(self):
        self.flagged("lam", "no-source")
        self.flagged("generated", "no-source")

    def test_flags_are_sorted_and_unique(self):
        for name, f in self.f.items():
            self.assertEqual(list(f.flags), sorted(set(f.flags), key=lambda fl: (fl.line, fl.code, fl.detail)))


class TestSource(unittest.TestCase):
    def test_edited_source_flagged(self):
        name = f"edited_{uuid.uuid4().hex[:8]}"
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, f"{name}.py")
        src = textwrap.dedent(
            """
            from engforge import System, forge, field
            from engforge.properties import system_property

            @forge
            class Edited(System):
                a: float = field(default=1.0)
                b: float = field(default=2.0)

                @system_property
                def value(self) -> float:
                    return self.a
            """
        )
        with open(path, "w") as fh:
            fh.write(src)
        sys.path.insert(0, folder)
        try:
            mod = importlib.import_module(name)
            kind, f = inspect_class(mod.Edited)["value"]
            self.assertEqual((f.reads, f.flags), (frozenset({"a"}), ()))
            with open(path, "w") as fh:  # edited on disk after the import: the code that runs is the old
                fh.write(src.replace("return self.a", "return self.b + 10.0"))
            kind, f = inspect_class(mod.Edited)["value"]
            self.assertEqual([fl.code for fl in f.flags], ["no-source"])
        finally:
            sys.path.remove(folder)
            sys.modules.pop(name, None)


class TestAlert(unittest.TestCase):
    def test_alert_lists_flagged_functions(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lines = alert(Shapes, inspect_class(Shapes))
        self.assertTrue(lines)
        self.assertEqual(len([w for w in caught if issubclass(w.category, MapWarning)]), 1)
        text = "\n".join(lines)
        self.assertIn("Shapes.by_storage (getter): computed", text)
        self.assertIn("@system_property(reads=[...])", text)
        self.assertIn("Shapes.appends (procedure): in-place", text)
        self.assertIn("@Solver.procedure(reads=[...], writes=[...])", text)
        self.assertNotIn("Shapes.read_field", text)  # covered

    def test_specified_functions_are_not_alerted(self):
        @forge
        class Stated(System):
            a: float = field(default=1.0)

            @system_property(reads=["a"])
            def odd(self) -> float:
                return self.__dict__["a"]

            @Solver.procedure(writes=["a"])
            def stash(self):
                self.__dict__["a"] = 2.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lines = alert(Stated, inspect_class(Stated))
        self.assertEqual(lines, [])
        self.assertFalse([w for w in caught if issubclass(w.category, MapWarning)])

    def test_alert_once_per_class(self):
        @forge
        class Once(System):
            a: float = field(default=1.0)

            @system_property
            def odd(self) -> float:
                return self.__dict__["a"]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = graph.inspection(Once)
            again = graph.inspection(Once)
        self.assertIs(first, again)  # kept on the class's schema
        self.assertEqual(len([w for w in caught if issubclass(w.category, MapWarning)]), 1)


if __name__ == "__main__":
    unittest.main()
