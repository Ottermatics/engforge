"""The engine's own writes -- an unknown scattered by a solver, a field copied by a signal, a value put
back when a problem ends -- skip attrs' dispatch for a plain field (its only on_setattr is the change
hook) and do exactly what the hook does: a value equal to the one there (NaN to NaN too) is no
write; a change is logged (the first old value) by the innermost problem holding the object, told
to every problem holding it, and stored. A field with its own on_setattr (a validator), a
slot, and every write while mapping (`engforge.mapping`) go through setattr."""

import contextlib
import math
import unittest
from unittest import mock

import attrs
import numpy as np

from engforge import System, Component, forge, field, Slot, Solver, Signal
from engforge import configuration
from engforge.access import mapping, tally as the_tally
from engforge.configuration import plain_fields
from engforge.problem import settle
from engforge.problem import Scope
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.system_reference import Ref


@forge
class Gauge(Component):
    p: float = field(default=1.0)
    lim: float = field(default=1.0, validator=attrs.validators.ge(0.0), on_setattr=attrs.setters.validate)


@forge
class Counted(System):
    """an int and a bool field fed by signals from properties that give numpy values"""

    a: float = field(default=1.0)
    mode: int = field(default=0)
    hot: bool = field(default=False)
    set_mode = Signal.define("mode", "pick")
    set_hot = Signal.define("hot", "warm")

    @system_property
    def pick(self) -> int:
        return np.argmax([1.0, 0.0])  # numpy int 0

    @system_property
    def warm(self) -> int:
        return np.float64(self.a) > 5.0  # numpy bool False


@forge(slots=True)
class Tight(Component):
    v: float = field(default=1.0)  # kept in a slot of the class, not in the instance's __dict__


@forge
class TightHost(System):
    part = Slot.define(Tight)


@forge
class Rig(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    g: Gauge = Slot.define(Gauge)

    copy_a = Signal.define("g.p", "a")  # g.p <- a, before each evaluation
    av = Solver.declare_var("a", combos="fit")
    av.add_var_constraint(-10.0, "min", combos="fit")
    av.add_var_constraint(10.0, "max", combos="fit")
    r = Solver.con_eq("resid", 0.0, combos="fit")  # 2 g.p = 3: a = 1.5 through the signal

    @system_property
    def resid(self) -> float:
        return 2.0 * self.g.p - 3.0


def tearDownModule():
    for cls in (Gauge, Counted, Tight, TightHost, Rig):
        graph.forget(cls)


class FieldSetattrs:
    """count the attrs __setattr__ calls on fields of the given classes"""

    def __init__(self, *classes):
        self.classes = classes

    def __enter__(self):
        self.n, self.patches = 0, []
        for cls in self.classes:
            real, fields = cls.__setattr__, set(attrs.fields_dict(cls))

            def counted(obj, name, value, _real=real, _fields=fields):
                if name in _fields:
                    self.n += 1
                return _real(obj, name, value)

            p = mock.patch.object(cls, "__setattr__", counted)
            p.start()
            self.patches.append(p)
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


class TestPlainFields(unittest.TestCase):
    def test_the_plain_fields(self):
        self.assertIn("a", plain_fields(Rig))
        self.assertIn("p", plain_fields(Gauge))
        self.assertNotIn("g", plain_fields(Rig))  # a slot
        self.assertNotIn("lim", plain_fields(Gauge))  # its own on_setattr
        self.assertNotIn("v", plain_fields(Tight))  # a slot of a slotted class holds it

    def test_a_slotted_field_is_written_and_put_back_through_its_slot(self):
        host = TightHost(part=Tight())
        with Scope(host, {}, root=True, revert=True):
            Ref(host.part, "v").set_value(9.0)
            self.assertEqual(host.part.v, 9.0)
        self.assertEqual(host.part.v, 1.0)


class TestEngineWrites(unittest.TestCase):
    def test_a_solve_writes_its_fields_without_setattr(self):
        rig = Rig(g=Gauge())
        with FieldSetattrs(Rig, Gauge) as calls:
            rig.solve(combos="fit")()
        self.assertAlmostEqual(rig.a, 1.5)
        self.assertEqual(calls.n, 0)

    def test_a_value_equal_to_the_one_there_is_no_write(self):
        rig = Rig(g=Gauge(), b=math.nan)
        u = graph.uid(rig)
        with Scope(rig, {}, root=True) as pb:
            log = configuration.scope_open(pb)
            stamp = graph.stamp
            Ref(rig, "a").set_value(rig.a)
            Ref(rig, "b").set_value(math.nan)
            self.assertEqual(graph.stamp, stamp)
            self.assertNotIn((u, "a"), log)
            self.assertNotIn((u, "b"), log)

    def test_a_field_written_three_times_is_put_back_bit_for_bit(self):
        rig = Rig(g=Gauge(), a=0.1)
        ref = Ref(rig, "a")
        with Scope(rig, {}, root=True, revert=True):
            for v in (0.3, 0.7, 1e-17):
                ref.set_value(v)
            self.assertEqual(rig.a, 1e-17)
        self.assertEqual(rig.a, 0.1)

    def test_a_field_with_its_own_on_setattr_runs_it(self):
        g = Gauge()
        with self.assertRaises(ValueError):
            Ref(g, "lim").set_value(-1.0)  # the validator ran
        self.assertEqual(g.lim, 1.0)

    def test_a_write_in_a_nested_problem_is_logged_innermost(self):
        rig = Rig(g=Gauge())
        u = graph.uid(rig)
        with Scope(rig, {}, root=True) as outer:
            with Scope(rig, {}, root=True) as inner:
                configuration.scope_open(inner)
                Ref(rig, "a").set_value(4.0)
                self.assertIn((u, "a"), inner._logs[-1])
                self.assertFalse(any((u, "a") in log for log in outer._logs))

    def test_a_slot_written_is_still_a_structure_event(self):
        rig = Rig(g=Gauge())
        at = graph.structure
        Ref(rig, "g").set_value(Gauge())
        self.assertNotEqual(graph.structure, at)

    def test_a_numpy_value_equal_to_a_typed_field_is_no_write(self):
        c = Counted()
        with Scope(c, {}, root=True) as pb:
            log = configuration.scope_open(pb)
            settle.apply_pre_signals(pb)
            u = graph.uid(c)
            self.assertNotIn((u, "mode"), log)
            self.assertNotIn((u, "hot"), log)
        self.assertIs(type(c.mode), int)
        self.assertIs(type(c.hot), bool)

    def test_an_array_in_or_into_a_float_field_is_written(self):
        g = Gauge()
        ref = Ref(g, "p")
        ref.set_value(np.array([1.0, 2.0]))  # (an array compares element by element: no crash)
        self.assertEqual(g.p.tolist(), [1.0, 2.0])
        ref.set_value(3.0)
        self.assertEqual(g.p, 3.0)

    def test_a_ref_that_reads_through_a_function_compares_what_the_field_holds(self):
        g = Gauge(p=-2.0)
        Ref(g, "p", eval_f=abs).set_value(2.0)  # (abs(-2.0) == 2.0, but the field holds -2.0)
        self.assertEqual(g.p, 2.0)

    def test_the_engine_writes_one_way_at_every_log_level(self):
        """a plain value the engine writes for another goes to the problems holding the object the
        same way at every log level, logged with the problem: no `record_change` (at log level 6 and
        below it went through it)"""
        import logging

        rig = Rig(g=Gauge())
        seen = []
        original = configuration.record_change

        def counted(instance, name, *a, **k):
            seen.append(name)
            return original(instance, name, *a, **k)

        logging.disable(logging.CRITICAL)
        try:
            with Scope(rig, {}, root=True) as pb:
                log = configuration.scope_open(pb)
                with mock.patch.object(configuration, "record_change", counted), mock.patch.object(
                    configuration.log, "log_level", 1
                ):
                    Ref(rig, "a").set_value(4.0)
                self.assertIn((graph.uid(rig), "a"), log)
        finally:
            logging.disable(logging.NOTSET)
        self.assertEqual(seen, [])

    def test_a_problem_run_at_debug_level_closes(self):
        rig = Rig(g=Gauge())
        with mock.patch.object(Scope, "log_level", 10):
            rig.eval(a=2.0)()
        self.assertFalse(bool(graph.active))

    def test_a_mapped_run_counts_the_writes_against_the_code_running(self):
        the_tally.clear()
        rig = Rig(g=Gauge())
        with mapping() as tally:
            rig.solve(combos="fit")()
        # the signal's copy (a copy of the value already there is no write: not at every opening)
        self.assertEqual(set(tally.row(Rig, "copy_a").writes), {"g.p"})

    def test_the_answer_and_evaluations_are_the_same_through_setattr(self):
        out = []
        for mapped in (False, True):  # (a mapped run writes through setattr)
            rig = Rig(g=Gauge(), a=0.3)
            with mapping() if mapped else contextlib.nullcontext():
                res = rig.solve(combos="fit")()
            out.append((rig.a, rig.g.p, res["output"][0]["ans"].nfev))
        self.assertEqual(out[0], out[1])  # bit for bit


if __name__ == "__main__":
    unittest.main()
