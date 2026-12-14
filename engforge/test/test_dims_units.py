"""The declaration surface: `field(units=)`, `Dim` axes, `Time` as the time axis, and the
`units=` / `reads=` / `writes=` keywords of properties, cache decorators and procedures.
`dim=` on a field/property is a deferred seam (design §9); the tests below pin that it is refused."""

import copy
import pickle
import unittest

import attrs

import engforge
from engforge import System, forge, field, Solver, Dim, Time
from engforge.attr_dynamics import Integrator
from engforge.attr_solver import PROCEDURE_ATTR, PROCEDURE_IO_ATTR
from engforge.properties import system_property, solver_cached, instance_cached

X = Dim.define_axis("x_surface_test", units="m")


def setUpModule():
    # the cache audit recomputes on every hit; a test here counts getter calls, so run with it off
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    from engforge.audit import audit
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)


@forge
class Mover(System):
    x: float = field(default=0.0)
    v: float = field(default=1.0)

    move = Time.integrate("x", "v")


@forge
class MoverMode(System):
    x: float = field(default=0.0)
    v: float = field(default=1.0)

    move = Time.integrate("x", "v", mode="euler")


@forge
class MoverAlongX(System):
    x: float = field(default=0.0)
    v: float = field(default=1.0)

    move = X.integrate("x", "v")


class TestDim(unittest.TestCase):
    def test_define_and_lookup(self):
        ax = Dim.define_axis("dim_lookup_test", units="m")
        self.assertIs(Dim("dim_lookup_test"), ax)
        self.assertEqual(ax.name, "dim_lookup_test")
        self.assertEqual(ax.units, "m")

    def test_redefine_same_units_same_object(self):
        a = Dim.define_axis("dim_same_test", units="kg")
        self.assertIs(Dim.define_axis("dim_same_test", units="kg"), a)

    def test_redefine_other_units_raises(self):
        Dim.define_axis("dim_other_test", units="m")
        with self.assertRaises(ValueError) as cm:
            Dim.define_axis("dim_other_test", units="s")
        self.assertIn("'m'", str(cm.exception))
        self.assertIn("'s'", str(cm.exception))

    def test_unknown_axis_raises(self):
        with self.assertRaises(KeyError) as cm:
            Dim("no_such_axis_anywhere")
        self.assertIn("define_axis", str(cm.exception))

    def test_axis_is_a_singleton_under_copy_and_pickle(self):
        self.assertIs(copy.copy(X), X)
        self.assertIs(copy.deepcopy(X), X)
        self.assertIs(pickle.loads(pickle.dumps(X)), X)


class TestField(unittest.TestCase):
    def test_units_in_metadata(self):
        @forge
        class FieldUnits(System):
            x: float = field(default=0.0, units="m")
            y: float = field(default=1.0, units=" s ")

        f = attrs.fields_dict(FieldUnits)
        self.assertEqual(dict(f["x"].metadata), {"units": "m"})
        self.assertEqual(f["y"].metadata["units"], "s")

    def test_field_dim_is_a_deferred_seam(self):
        # dim= on a field is deferred (design §9): a value rarely sits in global coordinates, so it
        # has no coherent meaning until frames exist. Passing it reaches attrs.field, which refuses.
        with self.assertRaises(TypeError):
            field(default=0.0, dim=X)

    def test_plain_field_unchanged(self):
        @forge
        class FieldPlain(System):
            z: float = field(default=2.0)

        self.assertEqual(dict(attrs.fields_dict(FieldPlain)["z"].metadata), {})
        self.assertEqual(FieldPlain().z, 2.0)

    def test_engforge_field_is_wrapper(self):
        import engforge.fields

        self.assertIs(engforge.field, engforge.fields.field)


class TestTimeAxis(unittest.TestCase):
    def test_time_is_the_builtin_axis(self):
        import engforge.attr_dynamics as ad

        self.assertIsInstance(Time, Dim)
        self.assertIs(Dim("time"), Time)
        self.assertEqual(Time.units, "s")
        self.assertIs(engforge.Time, ad.Time)

    def test_time_integrate_unchanged(self):
        for M in (Mover, MoverMode):
            decl = attrs.fields_dict(M)["move"].type
            self.assertIs(decl.axis, Time)
            df = M().simulate(dt=0.5, endtime=1.0)().dataframe
            self.assertAlmostEqual(df["x"].iloc[-1], 1.0, places=6)

    def test_axis_integrate_stores_axis(self):
        self.assertIs(attrs.fields_dict(MoverAlongX)["move"].type.axis, X)

    def test_dim_time_integrate_is_time_integrate(self):
        @forge
        class MoverDim(System):
            x: float = field(default=0.0)
            v: float = field(default=1.0)

            move = Dim("time").integrate("x", "v")

        self.assertIs(attrs.fields_dict(MoverDim)["move"].type.axis, Time)

    def test_integrator_table_key_is_time(self):
        tables = Mover().collect_inst_attributes()
        self.assertIn("time", tables)
        self.assertIn("move", tables["time"])

    def test_template_class(self):
        self.assertTrue(issubclass(attrs.fields_dict(Mover)["move"].type, Integrator))


class TestPropertyKeywords(unittest.TestCase):
    def test_property_units_reads(self):
        @forge
        class PK(System):
            F: float = field(default=2.0)
            m: float = field(default=1.0)

            @system_property(units="m/s^2", reads=["F", "m"])
            def a(self) -> float:
                return self.F / self.m

        d = PK.__dict__["a"]
        self.assertEqual(d.units, "m/s^2")
        self.assertEqual(d.reads, ("F", "m"))
        self.assertEqual(PK().a, 2.0)

    def test_property_dim_is_a_deferred_seam(self):
        # dim= on a property is deferred (design §9).
        with self.assertRaises(TypeError):
            system_property(dim=X)

    def test_defaults_none(self):
        @forge
        class PK0(System):
            @system_property
            def b(self) -> float:
                return 1.0

        d = PK0.__dict__["b"]
        self.assertIsNone(d.units)
        self.assertIsNone(d.reads)

    def test_reads_comma_string(self):
        self.assertEqual(system_property(reads="F, m ,").reads, ("F", "m"))

    def test_reads_not_strings_refused(self):
        with self.assertRaises(TypeError):
            system_property(reads=[1, 2])

    def test_setter_chain_keeps_keywords(self):
        def g(self) -> float:
            return 1.0

        p = system_property(units="m", reads=["x"])(g)
        q = p.setter(lambda self, v: None)
        self.assertEqual(q.units, "m")
        self.assertEqual(q.reads, ("x",))

    def test_cache_decorators_take_reads(self):
        calls = []

        @forge
        class PC(System):
            k: float = field(default=3.0)

            @solver_cached(reads="k")
            def twice(self):
                calls.append(1)
                return 2 * self.k

            @instance_cached(reads=["k"])
            def once(self):
                return self.k

        self.assertEqual(PC.__dict__["twice"].reads, ("k",))
        self.assertEqual(PC.__dict__["once"].reads, ("k",))
        s = PC()
        self.assertEqual(s.twice, 6.0)
        self.assertEqual(s.twice, 6.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(s.once, 3.0)

    def test_positional_subclass_still_works(self):
        class Sub(system_property):
            def __init__(self, fget=None, fset=None, fdel=None, doc=None, desc=None, label=None,
                         stochastic=False, extra=None):
                super().__init__(fget, fset, fdel, doc, desc, label, stochastic)
                self.extra = extra

        @forge
        class PS(System):
            @Sub(extra=1)
            def c(self) -> float:
                return 4.0

        self.assertEqual(PS().c, 4.0)
        self.assertIsNone(PS.__dict__["c"].units)

    def test_return_gate_unchanged(self):
        with self.assertRaises(Exception):

            @system_property(units="m")
            def d(self) -> list:
                return [1]


class TestProcedureKeywords(unittest.TestCase):
    def test_procedure_io_attribute(self):
        @Solver.procedure(reads=["a"], writes="b, c")
        def work(self):
            pass

        self.assertEqual(getattr(work, PROCEDURE_IO_ATTR), (("a",), ("b", "c")))

    def test_only_writes(self):
        @Solver.procedure(writes=["b"])
        def work(self):
            pass

        self.assertEqual(getattr(work, PROCEDURE_IO_ATTR), (None, ("b",)))

    def test_no_io_attribute_by_default(self):
        @Solver.procedure
        def work(self):
            pass

        self.assertFalse(hasattr(work, PROCEDURE_IO_ATTR))

    def test_tag_unchanged(self):
        @Solver.procedure(writes=["b"])
        def work(self):
            pass

        self.assertEqual(getattr(work, PROCEDURE_ATTR), (None, "pre"))

    def test_procedure_still_runs(self):
        @forge
        class PR(System):
            a: float = field(default=1.0)
            b: float = field(default=0.0)

            @Solver.procedure(reads=["a"], writes=["b"])
            def set_b(self):
                self.b = 2 * self.a

        df = PR().eval()().dataframe
        self.assertEqual(df["b"].iloc[-1], 2.0)


if __name__ == "__main__":
    unittest.main()
