"""A problem's unknowns, objective and equations named at the call: ``vars=``, ``obj=`` (with
``kind=``), ``zeros=``. A problem named this way has only what is named, plus what a ``tags=``
given with it selects."""

import unittest

from engforge import System, Component, forge, field, Slot, Solver, Time, Signal
from engforge.problem import IllegalArgument
from engforge.properties import system_property


@forge
class Bowl(System):
    """f is least at x = 2, far at x = 10, h at w = 1.5; g is zero at y = 3"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    w: float = field(default=5.0)  # no declaration names it

    xv = Solver.declare_var("x", min=-3.0, max=4.0, tag="pick")
    tight = Solver.limit("x", max=3.5, tag="tight")
    best = Solver.objective("f", tag="pick")

    @system_property
    def f(self) -> float:
        return (self.x - 2.0) ** 2 + 1.0

    @system_property
    def far(self) -> float:
        return (self.x - 10.0) ** 2

    @system_property
    def hill(self) -> float:
        return 3.0 - (self.x - 1.0) ** 2

    @system_property
    def g(self) -> float:
        return self.y - 3.0

    @system_property
    def h(self) -> float:
        return (self.w - 1.5) ** 2 + 0.5 * self.x


@forge
class Part(Component):
    x: float = field(default=0.0)

    @system_property
    def miss(self) -> float:
        return self.x - 7.0


@forge
class Holder(System):
    part: Part = Slot.define(Part)


@forge
class Plain(System):
    """declarations with no tags: the problem a plain solve() selects"""

    a: float = field(default=1.0)
    c: float = field(default=0.0)
    h: float = field(default=0.0)

    av = Solver.declare_var("a", min=0.0, max=2.5)
    bal = Solver.con_eq("gap", 0.0)
    rise = Time.integrate("h", "rate")

    @system_property
    def gap(self) -> float:
        return self.a - 2.0

    @system_property
    def far(self) -> float:
        return (self.c - 9.0) ** 2

    @system_property
    def rate(self) -> float:
        return self.a - self.h


@forge
class Switched(System):
    """two setpoints, each a signal with a tag of its own (they write one field: a problem that asks for
    both is refused), a signal with no tag, and a procedure with one"""

    r: float = field(default=0.0)
    x: float = field(default=0.0)
    gain: float = field(default=0.0)
    y: float = field(default=0.0)

    to_a = Signal.define("r", "r_a", tag="a_input")
    to_b = Signal.define("r", "r_b", tag="b_input")
    feed = Signal.define("gain", "g0")  # untagged: in every problem

    @Solver.procedure(tag="double")
    def double(self):
        self.y = 2.0 * self.x

    @system_property
    def r_a(self) -> float:
        return 2.0

    @system_property
    def r_b(self) -> float:
        return 3.0

    @system_property
    def g0(self) -> float:
        return 5.0

    @system_property
    def miss(self) -> float:
        return self.x - self.r


class TestNamedAtTheCall(unittest.TestCase):
    def test_an_unknown_and_an_objective(self):
        b = Bowl()
        res = b.solve(vars="x", obj="f")()
        self.assertAlmostEqual(b.x, 2.0, places=5)
        self.assertTrue(res["output"][0]["success"])

    def test_a_field_no_declaration_names_is_an_unknown_without_bounds(self):
        b = Bowl()
        b.solve(vars="w", obj="h")()
        self.assertAlmostEqual(b.w, 1.5, places=5)
        self.assertEqual(b.x, 0.0)  # not an unknown of this problem

    def test_a_named_unknown_has_the_limits_it_gives(self):
        b = Bowl()
        b.solve(vars="x", obj="far")()  # far pulls x to 10; the unknown's own max is 4
        self.assertAlmostEqual(b.x, 4.0, places=6)
        b.solve(vars="x", obj="far", tags="tight")()  # (one declared by itself: where it is asked for)
        self.assertAlmostEqual(b.x, 3.5, places=6)

    def test_an_equation(self):
        b = Bowl()
        b.solve(vars="y", zeros="g")()
        self.assertAlmostEqual(b.y, 3.0, places=6)

    def test_a_named_problem_has_only_what_is_named(self):
        p = Plain()
        p.solve()()  # the plain problem: the declared unknown and equation
        self.assertAlmostEqual(p.a, 2.0, places=6)
        p = Plain()
        res = p.solve(vars="c", obj="far")()  # the declared equation is not in this problem
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(p.c, 9.0, places=5)
        self.assertEqual(p.a, 1.0)

    def test_what_is_named_replaces_what_the_tags_select(self):
        b = Bowl()
        b.solve(tags="pick", vars="w", obj="h")()  # "pick" selects x and the objective f
        self.assertAlmostEqual(b.w, 1.5, places=5)
        self.assertEqual(b.x, 0.0)

    def test_tags_given_with_names_add_what_they_select(self):
        b = Bowl()
        b.solve(tags="pick", vars="x")()  # the declared objective f, the named unknown
        self.assertAlmostEqual(b.x, 2.0, places=5)
        p = Plain()
        p.solve(tags="default", vars="a")()  # the declared equation, by its tag
        self.assertAlmostEqual(p.a, 2.0, places=6)

    def test_names_that_leave_nothing_to_solve(self):
        for option in ({"obj": "f"}, {"zeros": "g"}, {"vars": "x"}):
            with self.assertRaises(IllegalArgument):
                Bowl().solve(**option)()

    def test_an_integrated_state_is_an_unknown_by_name(self):
        named, steady = Plain(), Plain()
        self.assertTrue(named.solve(vars="h", zeros="rate")()["output"][0]["success"])
        steady.solve(steady=True, tags="!a,!bal")()  # (a stays 1.0 in both)
        self.assertAlmostEqual(named.h, 1.0, places=9)
        self.assertAlmostEqual(steady.h, 1.0, places=9)

    def test_several_names_as_a_list_or_with_spaces(self):
        for names in (["x", "w"], "x, w"):
            b = Bowl()
            b.solve(vars=names, obj="h, f")()  # the objectives are summed: least at x = 1.75
            self.assertAlmostEqual(b.w, 1.5, places=4)
            self.assertAlmostEqual(b.x, 1.75, places=4)

    def test_paths_through_a_slot(self):
        h = Holder(part=Part())
        h.solve(vars="part.x", zeros="part.miss")()
        self.assertAlmostEqual(h.part.x, 7.0, places=6)

    def test_every_point_of_the_matrix(self):
        b = Bowl()
        df = b.solve(vars="x", obj="f", w=[1.0, 2.0])().dataframe
        self.assertEqual(len(df), 2)
        for x in df["x"]:
            self.assertAlmostEqual(x, 2.0, places=5)

    def test_search_wants_bounds_on_a_named_unknown(self):
        with self.assertRaises(ValueError):
            Bowl().search(vars="w", obj="h")()
        b = Bowl()
        b.search(vars="x", obj="f", config={"options": {"seed": 1}})()  # its declared bounds: -3, 4
        self.assertAlmostEqual(b.x, 2.0, places=4)

    def test_eval_does_not_solve(self):
        for option in ({"vars": "x"}, {"obj": "f"}, {"zeros": "g"}):
            with self.assertRaises(IllegalArgument):
                Bowl().eval(**option)()

    def test_a_name_that_is_nothing_on_the_system(self):
        for option, text in (
            ({"vars": "nope", "obj": "f"}, "vars"),
            ({"vars": "x", "obj": "nope"}, "obj"),
            ({"vars": "y", "zeros": "nope"}, "zeros"),
            ({"vars": "f", "obj": "f"}, "vars"),  # a property cannot be an unknown
        ):
            with self.assertRaises(IllegalArgument) as raised:
                Bowl().solve(**option)()
            self.assertIn(f"{text}={option[text]!r}", str(raised.exception))

    def test_an_objective_to_maximize(self):
        b = Bowl()
        res = b.solve(vars="x", obj="hill", kind="max")()
        self.assertAlmostEqual(b.x, 1.0, places=5)
        self.assertAlmostEqual(res["output"][0]["Yobj"]["hill"], 3.0, places=8)
        b = Bowl()
        b.solve(vars="x", obj="hill")()  # minimized: down the hill to the bound declared on x
        self.assertAlmostEqual(b.x, -3.0, places=6)

    def test_kind_goes_with_a_named_objective(self):
        with self.assertRaises(IllegalArgument):
            Bowl().solve(vars="x", kind="max")()
        with self.assertRaises(IllegalArgument):
            Bowl().solve(vars="x", obj="hill", kind="up")()

    def test_a_function_is_not_a_name(self):
        with self.assertRaises(IllegalArgument):
            Bowl().solve(vars="x", obj=lambda sys, prob: sys.x)()

    def test_the_system_is_put_back_by_a_reverting_solve(self):
        b = Bowl()
        df = b.solve(vars="x", obj="f", revert=True)().dataframe
        self.assertAlmostEqual(df["x"].iloc[0], 2.0, places=5)
        self.assertEqual(b.x, 0.0)

    def test_a_named_problem_has_no_tagged_signal_or_procedure_unless_its_tags_select_it(self):
        s = Switched()
        with self.assertRaises(IllegalArgument):
            s.eval(tags="a_input,b_input")()  # both setpoints: they write one field
        s.solve(vars="x", zeros="miss")()  # named, no tags=: neither setpoint
        self.assertEqual((s.r, s.y), (0.0, 0.0))
        self.assertAlmostEqual(s.x, 0.0, places=6)
        self.assertEqual(s.gain, 5.0)  # what has no tag is in every problem
        s = Switched()
        s.solve(vars="x", zeros="miss", tags="a_input,double")()
        self.assertAlmostEqual(s.x, 2.0, places=6)
        self.assertAlmostEqual(s.y, 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
