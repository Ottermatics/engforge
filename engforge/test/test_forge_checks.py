"""what @forge and the declaration decorators check when a class is defined: the mistakes attrs
cannot see, reported where the class is written instead of at the first evaluation"""

import unittest

import attrs

from engforge import Component, System, forge, field, Solver


class TestUnderscoreFields(unittest.TestCase):
    def test_an_attrs_field_named_with_an_underscore_is_refused(self):
        # forge drops fields named _x; the value left on the class was the attrs field marker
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

    def test_an_analysis_has_its_own_store_of_plots_before_it_runs(self):
        from engforge.analysis import Analysis

        @forge
        class Empty(System):
            x: float = field(default=1.0)

        a = Analysis(system=Empty())
        self.assertEqual(a.stored_plots, {})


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
