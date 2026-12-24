"""what @forge and the declaration decorators check when a class is defined: the mistakes attrs
cannot see, reported where the class is written instead of at the first evaluation"""

import unittest

import attrs

from engforge import Component, Configuration, System, forge, field, Solver
from engforge.problem.graph import SchemaError, graph
from engforge.properties import system_property


class TestUnderscoreFields(unittest.TestCase):
    def test_an_attrs_field_named_with_an_underscore_is_refused(self):
        # (forge drops a field named _x: its value on the class would be the attrs field marker)
        with self.assertRaises(TypeError) as ctx:

            @forge
            class Tally(Component):
                _total: float = attrs.field(default=0.0)

        self.assertIn("Tally._total", str(ctx.exception))

    def test_a_private_class_attribute_with_a_plain_default_stays(self):
        @forge
        class Keeps(Component):
            x: float = field(default=1.0)
            _cache: dict = None

        k = Keeps()
        self.assertIsNone(k._cache)
        self.assertNotIn("_cache", attrs.fields_dict(Keeps))


class TestWhereADeclarationIsWritten(unittest.TestCase):
    def test_a_declaration_in_a_base_that_is_not_forged_is_refused_naming_it(self):
        class Loose:
            xv = Solver.declare_var("x")
            eq = Solver.con_eq("resid", 0.0)

        with self.assertRaises(TypeError) as caught:

            @forge
            class Uses(Loose, System):
                x: float = field(default=1.0)

        for part in ("Uses", "Loose", "eq, xv", "@forge"):
            self.assertIn(part, str(caught.exception))

    def test_a_forged_base_gives_its_declarations(self):
        @forge
        class Shared(Configuration):
            x: float = field(default=1.0)
            xv = Solver.declare_var("x")
            eq = Solver.con_eq("resid", 0.0)

            @system_property
            def resid(self) -> float:
                return self.x - self.goal

        @forge
        class Uses(Shared, System):
            goal: float = field(default=3.0)

        self.addCleanup(graph.forget, Shared)
        self.addCleanup(graph.forget, Uses)
        u = Uses()
        u.solve()()
        self.assertAlmostEqual(u.x, 3.0, places=6)

    def test_a_base_that_names_what_only_its_subclass_holds_is_a_finding_of_its_own(self):
        @forge
        class Partial(Configuration):
            xv = Solver.declare_var("x")

        @forge
        class Whole(Partial, System):
            x: float = field(default=1.0)

        self.addCleanup(graph.forget, Partial)
        self.addCleanup(graph.forget, Whole)
        with self.assertRaises(SchemaError) as caught:
            graph.verify()
        self.assertIn("Partial.xv: unknown 'x': Partial has no field, property or slot 'x'", str(caught.exception))
        self.assertNotIn("Whole.xv", str(caught.exception))
        w = Whole()
        w.eval()()  # (a problem checks the objects it holds: Whole holds x)

    def test_a_class_is_forged_once(self):
        @forge
        class Once(System):
            x: float = field(default=1.0)

        with self.assertRaises(TypeError) as caught:
            forge(Once)
        self.assertIn("Once is forged already", str(caught.exception))

        @forge
        class Again(Once):  # (a subclass is a class of its own)
            y: float = field(default=2.0)

        self.assertEqual((Again().x, Again().y), (1.0, 2.0))


@forge
class Gas(Component):
    constant: float = field(default=287.0)


class TestAClassThatIsNotForged(unittest.TestCase):
    """nothing it writes is lost without a word: an object of it is refused where it is made, a forged
    subclass of it where it is defined"""

    def refused(self, make, *parts):
        with self.assertRaises(TypeError) as caught:
            make()
        for part in parts:
            self.assertIn(part, str(caught.exception))

    def test_an_object_of_it_is_refused(self):
        class Light(Gas):
            constant = 4124.2

        self.refused(Light, "Light", "@forge")
        self.refused(type("Heavy", (Gas,), {}), "Heavy", "@forge")

    def test_forged_it_has_the_value_it_gives_an_inherited_field(self):
        Light = forge(type("Light", (Gas,), {"constant": 4124.2}))
        self.assertEqual((Light().constant, Gas().constant), (4124.2, 287.0))

    def test_its_value_for_an_inherited_field_is_refused_in_a_subclass(self):
        class Light(Gas):
            constant = 4124.2

        def define():
            @forge
            class Hydrogen(Light):
                T: float = field(default=300.0)

        self.refused(define, "Hydrogen", "Light", "constant", "@forge")

    def test_its_field_is_refused_in_a_subclass(self):
        class Extra:
            k: float = field(default=2.0)

        def define():
            @forge
            class Uses(Extra, Component):
                T: float = field(default=300.0)

        self.refused(define, "Uses", "Extra", "k", "@forge")

    def test_a_plain_value_of_a_base_with_no_such_field_is_refused(self):
        @forge
        class Hot(Configuration):
            constant = 5.0

        def define():
            @forge
            class Uses(Hot, Gas):
                T: float = field(default=300.0)

        self.refused(define, "Uses", "Hot", "constant")

    def test_its_methods_and_properties_are_its_subclass_s(self):
        class Dense(Gas):  # (it writes no field: no object is made of it, so it needs no @forge)
            @system_property
            def density(self) -> float:
                return 1.0 / self.constant

            def doubled(self):
                return 2 * self.constant

        @forge
        class Air(Dense):
            pass

        self.assertEqual((Air().density, Air().doubled()), (1.0 / 287.0, 574.0))


class TestTwoBasesThatShareOne(unittest.TestCase):
    """an inherited field is the one the first class up the MRO writes, as Python reads an attribute"""

    def test_the_nearer_base_does_not_bring_back_the_shared_one_s_field(self):
        @forge
        class Left(Gas):
            a: float = field(default=1.0)

        @forge
        class Field(Gas):
            constant: float = field(default=4124.2)

        @forge
        class Value(Gas):
            constant = 461.5

        for right, constant in ((Field, 4124.2), (Value, 461.5)):
            Both = forge(type("Both", (Left, right), {}))
            with self.subTest(right=right.__name__):
                self.assertEqual((Both().constant, Both().a), (constant, 1.0))

    def test_a_value_given_once_is_every_later_subclass_s(self):
        @forge
        class Value(Gas):
            constant = 461.5

        @forge
        class Later(Value):
            b: float = field(default=2.0)

        self.assertEqual((Later().constant, Later(constant=3.0).constant), (461.5, 3.0))


class TestProcedureSignature(unittest.TestCase):
    def test_a_procedure_that_needs_an_argument_is_refused(self):
        with self.assertRaises(TypeError) as ctx:

            @forge
            class NeedsArg(System):
                x: float = field(default=1.0)

                @Solver.procedure
                def step(self, dt):
                    self.x += dt

        self.assertIn("dt", str(ctx.exception))

    def test_a_procedure_without_self_is_refused(self):
        with self.assertRaises(TypeError):

            @Solver.procedure(mode="post")
            def loose():
                pass

    def test_optional_arguments_are_allowed(self):
        @forge
        class Optional(System):
            x: float = field(default=1.0)
            y: float = field(default=0.0)

            @Solver.procedure
            def step(self, gain=2.0):
                self.y = gain * self.x

        o = Optional()
        o.eval()()
        self.assertEqual(o.y, 2.0)


if __name__ == "__main__":
    unittest.main()
