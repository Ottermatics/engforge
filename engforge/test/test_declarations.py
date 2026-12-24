"""What a declaration names is what a problem reads and writes, as it is now: a callable side is the
object given, an expression calls the function registered last, a path through a slot reaches the
object the slot holds, and nothing is kept from a build whose structure moved. A built declaration
belongs to its class, is an attribute of it by its name and is not written again. An unknown goes
by the path the records reach its field by."""

import contextlib
import functools
import math
import pickle
import unittest
from unittest import mock

import attrs

from engforge import Component, Signal, Slot, Solver, System, Time, field, forge
from engforge.attr_dynamics import Integrator
from engforge.attributes import ATTR_BASE
from engforge.component_collections import ComponentDict
from engforge.expressions import FUNCTIONS, function
from engforge.problem import compiled
from engforge.problem.graph import SchemaError, graph
from engforge.problem.options import IllegalArgument
from engforge.properties import system_property
from engforge.test.test_state_space_mixin import Decay


def answer(system, **options) -> dict:
    """what one solve of `system` reports (``tags="fit"`` unless options are given)"""
    return system.solve(**(options or {"tags": "fit"}))()["output"][0]


# ---------------------------------------------------------------- a callable given as a side
class Gap:
    """a callable equation side with a state of its own: x less its goal, and how often it is read"""

    def __init__(self, goal):
        self.goal, self.read, self.__name__ = goal, 0, "gap"

    def __call__(self, sys=None, prob=None):
        self.read += 1
        return sys.x - self.goal

    def method(self, sys=None, prob=None):
        return sys.x - self.goal

    unnamed = lambda self, sys=None, prob=None: sys.x - self.goal


class Bare:
    """a callable equation side with no name of its own: x less its goal"""

    def __init__(self, goal):
        self.goal = goal

    def __call__(self, sys=None, prob=None):
        return sys.x - self.goal


def short_of(sys=None, prob=None, goal=0.0):
    return sys.x - goal


GAP = Gap(6.0)
METER = Gap(6.0)


@forge
class GapBox(System):
    """its one equation is a callable object and no right side: x is the object's goal"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x", tag="fit")
    xv.add_var_constraint(-100.0, "min", tag="fit")
    xv.add_var_constraint(100.0, "max", tag="fit")
    r = Solver.con_eq(GAP, None, tag="fit")


@forge
class AimedBox(GapBox):
    """a procedure sets the goal of the object its equation reads"""

    goal: float = field(default=2.0)

    @Solver.procedure(reads="goal", writes="")
    def aim(self):
        GAP.goal = self.goal


@forge
class MethodBox(System):
    x: float = field(default=1.0)
    xv = Solver.declare_var("x", tag="fit")
    xv.add_var_constraint(-100.0, "min", tag="fit")
    xv.add_var_constraint(100.0, "max", tag="fit")
    r = Solver.con_eq(METER.method, None, tag="fit")


@forge
class UnnamedBox(System):
    x: float = field(default=1.0)
    xv = Solver.declare_var("x", tag="fit")
    r = Solver.con_eq(METER.unnamed, None, tag="fit")


class TestCallableSide(unittest.TestCase):
    def setUp(self):
        GAP.goal, GAP.read, METER.goal = 6.0, 0, 6.0

    def test_the_object_given_is_the_one_read(self):
        answer(GapBox())
        self.assertGreater(GAP.read, 0)

    def test_a_solve_reports_the_object_as_it_is_now(self):
        box = GapBox()
        for goal in (6.0, 2.0, 4.0):
            GAP.goal, box.x = goal, 1.0
            out = answer(box)
            self.assertAlmostEqual(out["Xans"]["x"], goal, places=4)
            self.assertAlmostEqual(out["Ystart"]["r"], 1.0 + (1.0 - goal) ** 2)  # (at x = 1)
            self.assertAlmostEqual(out["Yobj"]["r"], 1.0, places=6)  # (1 + 0 at the answer)

    def test_what_a_procedure_writes_on_the_object_is_read(self):
        box = AimedBox()
        for goal in (2.0, 5.0):
            GAP.goal, box.goal, box.x = 6.0, goal, 1.0
            self.assertAlmostEqual(answer(box)["Xans"]["x"], goal, places=4)

    def test_a_method_replaced_on_its_object_or_its_class_is_the_one_read(self):
        box = MethodBox()
        self.assertAlmostEqual(answer(box)["Xans"]["x"], 6.0, places=4)
        METER.method = lambda sys=None, prob=None: sys.x - 2.0
        self.addCleanup(METER.__dict__.pop, "method", None)
        self.assertAlmostEqual(answer(box)["Xans"]["x"], 2.0, places=4)
        del METER.method
        with mock.patch.object(Gap, "method", lambda self, sys=None, prob=None: sys.x - 4.0):
            self.assertAlmostEqual(answer(box)["Xans"]["x"], 4.0, places=4)
        self.assertAlmostEqual(answer(box)["Xans"]["x"], 6.0, places=4)

    def test_a_method_its_object_does_not_have_by_name_is_the_one_given(self):
        """a function's own name (``<lambda>`` here) need not be the attribute that holds it"""
        box = UnnamedBox()
        for goal in (6.0, 3.0):
            METER.goal, box.x = goal, 1.0
            self.assertAlmostEqual(answer(box)["Xans"]["x"], goal, places=4)


    def test_a_callable_with_no_name_of_its_own_is_a_side(self):
        """an object that is called and a `functools.partial` have no ``__name__``: each is the one
        read, and goes by its class's name, or by the name of the function it wraps"""
        sides = ((Bare(6.0), 6.0, "Bare"), (functools.partial(short_of, goal=4.0), 4.0, "short_of"))
        for side, goal, label in sides:

            @forge
            class Box(System):
                x: float = field(default=1.0)
                xv = Solver.declare_var("x", tag="fit")
                r = Solver.con_eq(side, None, tag="fit")

            box = Box()
            self.assertAlmostEqual(answer(box)["Xans"]["x"], goal, places=4)
            self.assertIn(f".{label}]", str(graph.locate(box, side)))


# ---------------------------------------------------------------- an expression's function
class TestExpressionFunction(unittest.TestCase):
    def setUp(self):
        function("SCALED", over="each")(lambda v: 2.0 * v)
        self.addCleanup(FUNCTIONS.pop, "SCALED")

        @forge
        class ScaledBox(System):
            """an equation whose one side is an expression: SCALED(x) = 6"""

            x: float = field(default=1.0)
            xv = Solver.declare_var("x", tag="fit")
            xv.add_var_constraint(-100.0, "min", tag="fit")
            xv.add_var_constraint(100.0, "max", tag="fit")
            r = Solver.con_eq("SCALED(x) - 6.0", None, tag="fit")

        self.addCleanup(graph.forget, ScaledBox)
        self.box = ScaledBox()

    def solved(self) -> dict:
        self.box.x = 1.0
        return answer(self.box)

    def test_an_equation_is_solved_and_reported_with_the_function_registered_last(self):
        self.assertAlmostEqual(self.solved()["Xans"]["x"], 3.0, places=4)  # 2 x = 6
        function("SCALED", over="each")(lambda v: 3.0 * v)
        out = self.solved()
        self.assertAlmostEqual(out["Xans"]["x"], 2.0, places=4)  # 3 x = 6
        self.assertAlmostEqual(out["Ystart"]["r"], 10.0)  # 1 + (3 - 6)**2 at x = 1
        self.assertAlmostEqual(out["Yobj"]["r"], 1.0, places=6)  # 1 + 0 at the answer

    def test_functions_merged_into_the_registered_ones_are_seen(self):
        double = FUNCTIONS["SCALED"]
        function("SCALED", over="each")(lambda v: 3.0 * v)
        triple = {"SCALED": FUNCTIONS["SCALED"]}
        for merge in (FUNCTIONS.update, FUNCTIONS.__ior__):
            with self.subTest(merge=merge.__name__):
                FUNCTIONS["SCALED"] = double
                self.assertAlmostEqual(self.solved()["Ystart"]["r"], 17.0)  # 1 + (2 - 6)**2
                merge(triple)
                self.assertAlmostEqual(self.solved()["Ystart"]["r"], 10.0)  # 1 + (3 - 6)**2


# ---------------------------------------------------------------- a build whose structure moves
DURING = []  # what model code of a build runs: the next build that asks takes one


def during_the_build():
    if DURING:
        DURING.pop()()


@forge
class Probe(Component):
    x: float = field(default=1.0)


@forge
class Fitted(System):
    """its unknown is in its slot: probe.x = 3"""

    seen: float = field(default=0.0)
    probe: Probe = Slot.define(Probe)
    look = Signal.define("seen", "probe.x")
    pv = Solver.declare_var("probe.x", tag="fit")
    pv.add_var_constraint(-1000.0, "min", tag="fit")
    pv.add_var_constraint(1000.0, "max", tag="fit")
    r = Solver.con_eq("probe.x", 3.0, tag="fit")

    def elsewhere(self):
        """an eval with another probe in the slot, and the slot put back"""
        held, self.probe = self.probe, Probe(x=99.0)
        try:
            self.eval()()
        finally:
            self.probe = held


@forge
class Asked(Component):
    """model code runs when a build asks it for its references"""

    def internal_references(self, recache=False, numeric_only=False):
        during_the_build()
        return super().internal_references(recache=recache, numeric_only=numeric_only)


@forge
class Matrices(Decay):
    """model code runs when a build asks it for its matrices"""

    def create_dynamic_matricies(self, **kw):
        during_the_build()
        return super().create_dynamic_matricies(**kw)


@forge
class Bench(System):
    first: Component = Slot.define(Component)
    fitted: Fitted = Slot.define(Fitted)


class TestABuildThatMovesTheStructure(unittest.TestCase):
    def setUp(self):
        self.addCleanup(DURING.clear)

    def bench(self, first):
        probe = Probe()
        bench = Bench(first=first, fitted=Fitted(probe=probe))
        return bench, probe

    def binds(self, bench, bind):
        return sum(1 for call in bind.call_args_list if call.args[0] is bench)

    def test_every_solve_reads_the_object_its_slot_holds(self):
        bench, probe = self.bench(Asked())
        DURING.append(bench.fitted.elsewhere)
        for _ in range(3):
            probe.x = 1.0
            out = answer(bench)
            self.assertTrue(out["success"])
            self.assertAlmostEqual(out["Xans"]["fitted.probe.x"], 3.0, places=4)
            self.assertAlmostEqual(probe.x, 3.0, places=4)
        self.assertEqual(DURING, [])

    def test_the_build_keeps_no_binding(self):
        """whichever part of the build runs the model code: the next build of the solve binds the
        tree as it is, and that one is kept"""
        for first, options in ((Asked(), {}), (Matrices(), {"steady": True})):
            with self.subTest(first=type(first).__name__):
                bench, probe = self.bench(first)
                DURING.append(bench.fitted.elsewhere)
                with mock.patch.object(compiled, "VERIFY_JIT", False):
                    with mock.patch.object(compiled, "bind", wraps=compiled.bind) as bind:
                        answer(bench, tags="fit", **options)
                        self.assertEqual(DURING, [])  # (it ran)
                        self.assertEqual(self.binds(bench, bind), 2)
                        self.assertAlmostEqual(probe.x, 3.0, places=4)
                        answer(bench, tags="fit", **options)
                        self.assertEqual(self.binds(bench, bind), 2)

    def test_a_check_of_the_kept_binding_is_made_against_a_tree_that_stands(self):
        """the structure moves while the tree is bound again only to check the kept binding: what
        that gives is no measure of it"""
        bench, probe = self.bench(Asked())
        answer(bench)
        with mock.patch.object(compiled, "VERIFY_JIT", True):
            DURING.append(bench.fitted.elsewhere)
            probe.x = 1.0
            self.assertAlmostEqual(answer(bench)["Xans"]["fitted.probe.x"], 3.0, places=4)
        self.assertEqual(DURING, [])


# ---------------------------------------------------------------- a slot that holds an object held elsewhere
@forge
class Leaf(Component):
    x: float = field(default=1.0)
    y: float = field(default=3.0)
    q: float = field(default=1.0)
    level: float = field(default=2.0)

    @system_property
    def gap(self) -> float:
        return self.x - self.y

    @system_property
    def dq(self) -> float:
        return self.level - self.q


@forge
class Shared(System):
    """`c` holds an object that `a` or `b` holds too"""

    x: float = field(default=1.0)
    a: Leaf = Slot.define(Leaf)
    b: Leaf = Slot.define(Leaf)
    c: Leaf = Slot.define(Leaf)

    put_a = Signal.define("a.x", "x", tag="handed")
    put_b = Signal.define("b.x", "x", tag="handed")
    xv = Solver.declare_var("x", tag="handed")
    rx = Solver.con_eq("c.gap", None, tag="handed")

    cv = Solver.declare_var("c.x", tag="fit,pair")
    cv.add_var_constraint(-100.0, "min", tag="fit,pair")
    cv.add_var_constraint(2.0, "max", tag="low")
    rc = Solver.con_eq("c.gap", 0.0, tag="fit,pair")

    av = Solver.declare_var("a.x", tag="pair")
    av.add_var_constraint(-50.0, "min", tag="pair")
    ra = Solver.con_eq("a.gap", 0.0, tag="own")

    go = Time.integrate("c.q", "c.dq")


class TestASlotThatSharesItsObject(unittest.TestCase):
    def setUp(self):
        self.one, self.two = Leaf(y=3.0, level=3.0), Leaf(y=8.0, level=8.0)

    def test_an_unknown_goes_by_the_path_of_its_records(self):
        s = Shared(a=self.one, b=self.two, c=self.two)
        out = answer(s)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(self.two.x, 8.0, places=4)
        self.assertEqual(self.one.x, 1.0)
        self.assertEqual(list(out["Xstart"]), ["b.x"])
        self.assertAlmostEqual(out["Xans"]["b.x"], 8.0, places=4)
        self.assertAlmostEqual(out["Xans"]["c.x"], 8.0, places=4)  # (by its declared name too)
        self.assertAlmostEqual(s.solve(tags="fit")().dataframe["b.x"].iloc[-1], 8.0, places=4)

    def test_its_bounds_are_the_ones_declared(self):
        s = Shared(a=self.one, b=self.two, c=self.one)
        out = s.solve(tags="fit,low")()["output"][0]
        self.assertLessEqual(self.one.x, 2.0 + 1e-9)  # (c.gap = 0 is at 3)
        self.assertFalse(out["success"])

    def test_two_names_of_one_field_are_one_unknown(self):
        s = Shared(a=self.one, b=self.two, c=self.one)
        out = answer(s, tags="pair")
        self.assertEqual(list(out["Xstart"]), ["a.x"])
        self.assertAlmostEqual(out["Xans"]["a.x"], 3.0, places=4)
        self.assertAlmostEqual(out["Xans"]["c.x"], 3.0, places=4)
        s.c = self.two  # (two fields: two unknowns, an equation for each)
        out = answer(s, tags="pair,own")
        self.assertEqual(sorted(out["Xstart"]), ["a.x", "b.x"])
        self.assertAlmostEqual(out["Xans"]["a.x"], 3.0, places=4)
        self.assertAlmostEqual(out["Xans"]["b.x"], 8.0, places=4)

    def test_a_slot_given_another_shared_object_is_solved_there(self):
        s = Shared(a=self.one, b=self.two, c=self.one)
        for held, name in ((self.one, "a.x"), (self.two, "b.x"), (self.one, "a.x")):
            s.c = held
            self.one.x = self.two.x = 1.0
            out = answer(s)
            self.assertAlmostEqual(held.x, held.y, places=4)
            self.assertAlmostEqual(out["Xans"][name], held.y, places=4)

    def test_a_call_names_it_by_either_path(self):
        """by either one it is the declared unknown, with every bound declared on it (its max is 2)"""
        s = Shared(a=self.one, b=self.two, c=self.two)
        for path in ("c.x", "b.x"):
            for y, solved in ((1.5, True), (8.0, False)):
                with self.subTest(vars=path, y=y):
                    self.two.x, self.two.y = 1.0, y
                    out = answer(s, vars=path, zeros="c.gap")
                    self.assertEqual(list(out["Xstart"]), ["b.x"])
                    self.assertEqual(bool(out["success"]), solved)
                    self.assertAlmostEqual(out["Xans"][path], min(y, 2.0), places=4)
            with self.assertRaisesRegex(IllegalArgument, "c.x is a declared unknown"):
                s.solve(vars={path: {"min": 0.0, "max": 9.0}}, zeros="c.gap")()

    def test_a_call_names_a_field_no_declaration_names_by_either_path(self):
        """it goes by the path of its records, and is reported by the path given too"""
        s = Shared(a=self.one, b=self.two, c=self.two)
        for path in ("b.y", "c.y"):
            with self.subTest(vars=path):
                self.two.x, self.two.y = 1.0, 8.0
                out = answer(s, vars=path, zeros="c.gap")  # (gap = x - y: y is x)
                self.assertTrue(out["success"])
                self.assertEqual(list(out["Xstart"]), ["b.y"])
                self.assertAlmostEqual(out["Xans"][path], 1.0, places=4)
                self.assertAlmostEqual(self.two.y, 1.0, places=4)
        with self.assertRaisesRegex(IllegalArgument, "no number field at that path"):
            s.solve(vars="c.nothing", zeros="c.gap")()

    def test_a_point_starts_where_any_of_its_names_says(self):
        """not at the answer of the point before"""
        s = Shared(a=self.one, b=self.two, c=self.two)
        one_quantity = dict(vars="x,a.x", zeros="c.gap", tags="handed")  # (a signal makes a.x x)
        for given, name, options in (
            ("b.x", "b.x", {"tags": "fit"}), ("c.x", "b.x", {"tags": "fit"}), ("a.x", "x", one_quantity),
        ):
            with self.subTest(given=given):
                out = s.solve(**{given: [4.0, -4.0]}, **options)()["output"]
                self.assertEqual([out[i]["Xstart"][name] for i in (0, 1)], [4.0, -4.0])

    def test_a_march_solves_it_at_its_rates(self):
        self.two.y = 1.5
        s = Shared(a=self.one, b=self.two, c=self.two)
        options = dict(dt=0.5, duration=1.0, run_solver=True, tags="default,fit,!handed")
        rows = s.simulate(**options)().dataframe
        for x in rows["b.x"]:
            self.assertAlmostEqual(x, 1.5, places=4)
        self.assertAlmostEqual(rows["b.q"].iloc[-1], 8.0 - 7.0 * math.exp(-1.0), places=4)  # q' = 8 - q

    def test_an_equation_reads_the_object_the_slot_holds_now(self):
        s = Shared(a=self.one, b=self.two, c=self.one)
        for held in (self.one, self.two, self.one):
            s.c, s.x = held, 1.0
            out = answer(s, tags="handed")
            self.assertAlmostEqual(out["Xans"]["x"], held.y, places=4)
            self.assertAlmostEqual(out["Yobj"]["rx"], 1.0, places=6)

    def test_a_steady_state_is_solved_where_the_slot_points(self):
        s = Shared(a=self.one, b=self.two, c=self.one)
        for held, name in ((self.one, "a.q"), (self.two, "b.q"), (self.one, "a.q")):
            s.c = held
            self.one.q = self.two.q = 1.0
            out = answer(s, steady=True)
            self.assertAlmostEqual(held.q, held.level, places=4)
            self.assertAlmostEqual(out["Xans"][name], held.level, places=4)

    def test_a_member_given_another_shared_object_is_bound_there(self):
        """a signal into a collection writes what its member is now, and the kept binding, checked
        against the tree, writes that too"""

        @forge
        class Leaves(ComponentDict):
            component_type: type = field(default=Leaf)

        @forge
        class Fan(System):
            z: float = field(default=4.0)
            a: Leaf = Slot.define(Leaf)
            b: Leaf = Slot.define(Leaf)
            group: Leaves = Slot.define_iterator(Leaves, default_ok=True)
            feed = Signal.define("group.x", "z")

        self.addCleanup(graph.forget, Leaves)
        self.addCleanup(graph.forget, Fan)
        group = Leaves()
        group["k"] = self.one
        fan = Fan(a=self.one, b=self.two, group=group)
        with mock.patch.object(compiled, "VERIFY_JIT", True):
            for held, other in ((self.one, self.two), (self.two, self.one), (self.one, self.two)):
                group["k"] = held
                held.x = other.x = 1.0
                fan.eval(revert=False)()
                self.assertEqual((held.x, other.x), (4.0, 1.0))

    def test_the_pre_pass_is_laid_out_for_the_objects_the_slots_share(self):
        """a signal reads, through `c`, what a procedure gives `b`: it runs after the procedure where
        `c` holds that object, for every object of the class"""

        @forge
        class Rack(System):
            w: float = field(default=0.0)
            a: Leaf = Slot.define(Leaf)
            b: Leaf = Slot.define(Leaf)
            c: Leaf = Slot.define(Leaf)
            read = Signal.define("w", "c.gap")

            @Solver.procedure(reads="", writes="b.x")
            def fill(self):
                self.b.x = 10.0

        self.addCleanup(graph.forget, Rack)
        orders = {}
        for shared in ("a", "b"):
            held = {"a": Leaf(), "b": Leaf()}
            rack = Rack(c=held[shared], **held)
            with rack.eval() as problem:
                steps = problem._open.plan._pre_pass
                orders[shared] = [s[1] if s[0] == "procedure" else s[1].signal.name for s in steps.order]
            self.assertEqual(rack.eval()().dataframe["w"].iloc[-1], {"a": -2.0, "b": 7.0}[shared])
        self.assertEqual(orders, {"a": ["read", "fill"], "b": ["fill", "read"]})


# ---------------------------------------------------------------- a steady state through a slot
@forge
class Feed(Component):
    """its rate is its level less the state it is handed"""

    level: float = field(default=2.0)
    handed: float = field(default=0.0)

    @system_property
    def dq(self) -> float:
        return self.level - self.handed


@forge
class Unit(System):
    leaf: Leaf = Slot.define(Leaf)
    go = Time.integrate("leaf.q", "leaf.dq")


@forge
class Site(System):
    unit: Unit = Slot.define(Unit)


@forge
class Flat(System):
    q: float = field(default=1.0)
    go = Time.integrate("q", "dq")

    @system_property
    def dq(self) -> float:
        return 2.0 - self.q


@forge
class TwoLeaves(System):
    a: Leaf = Slot.define(Leaf)
    b: Leaf = Slot.define(Leaf)
    go_a = Time.integrate("a.q", "a.dq")
    go_b = Time.integrate("b.q", "b.dq")


@forge
class TwoFeeds(System):
    """two states of its own, each with the rate its feed gives it"""

    q1: float = field(default=0.5)
    q2: float = field(default=0.5)
    a: Feed = Slot.define(Feed)
    b: Feed = Slot.define(Feed)
    hand_a = Signal.define("a.handed", "q1")
    hand_b = Signal.define("b.handed", "q2")
    go_a = Time.integrate("q1", "a.dq")
    go_b = Time.integrate("q2", "b.dq")


class TestASteadyState(unittest.TestCase):
    def test_a_state_of_the_system_itself(self):
        s = Flat()
        out = answer(s, steady=True)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(out["Xans"]["q"], 2.0, places=4)
        self.assertEqual(list(out["Yobj"]), ["dq"])

    def test_a_state_through_a_slot(self):
        s = Unit(leaf=Leaf(level=2.0))
        out = answer(s, steady=True)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(out["Xans"]["leaf.q"], 2.0, places=4)
        self.assertAlmostEqual(s.leaf.q, 2.0, places=4)

    def test_a_state_through_a_slot_of_a_sub_system(self):
        s = Site(unit=Unit(leaf=Leaf(level=4.0)))
        out = answer(s, steady=True)
        self.assertTrue(out["success"])
        self.assertAlmostEqual(out["Xans"]["unit.leaf.q"], 4.0, places=4)
        self.assertAlmostEqual(s.unit.leaf.q, 4.0, places=4)

    def test_a_rate_held_at_a_value_through_a_slot(self):
        s = Unit(leaf=Leaf(level=2.0))
        out = answer(s, steady={"leaf.q": 0.5})
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.leaf.q, 1.5, places=4)  # level - q = 0.5

    def test_each_of_two_states_has_its_own_equation(self):
        s = TwoLeaves(a=Leaf(level=2.0), b=Leaf(level=5.0))
        out = answer(s, steady=True)
        self.assertTrue(out["success"])
        self.assertEqual(sorted(out["Yobj"]), ["a.dq", "b.dq"])
        self.assertAlmostEqual(s.a.q, 2.0, places=4)
        self.assertAlmostEqual(s.b.q, 5.0, places=4)

    def test_each_of_two_rates_of_one_name_is_an_equation(self):
        s = TwoFeeds(a=Feed(level=2.0), b=Feed(level=5.0))
        out = answer(s, steady=True)
        self.assertTrue(out["success"])
        self.assertEqual(sorted(out["Yobj"]), ["a.dq", "b.dq"])
        self.assertAlmostEqual(s.q1, 2.0, places=4)
        self.assertAlmostEqual(s.q2, 5.0, places=4)


# ---------------------------------------------------------------- a built declaration
@forge
class Built(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    q: float = field(default=1.0)
    leaf: Leaf = Slot.define(Leaf)
    feed = Signal.define("b", "a")
    av = Solver.declare_var("a", tag="fit")
    av.add_var_constraint(-100.0, "min", tag="fit")
    av.add_var_constraint(100.0, "max", tag="fit")
    r = Solver.con_eq("a", 6.0, tag="fit")
    go = Time.integrate("q", "dq")

    @system_property
    def dq(self) -> float:
        return 2.0 - self.q


def declaration(name):
    """the declaration class `name` of `Built`"""
    return attrs.fields_dict(Built)[name].type


@forge
class Basin(System):
    """dh/dt = q, where q solves q = need"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    need: float = field(default=2.0)
    leaf = Slot.define(Leaf)
    flow = Solver.declare_var("q")
    drawn = Solver.con_eq("q", "need")
    level = Time.integrate("h", "q")
    half = Signal.define("leaf.level", "need")


@forge
class DeepBasin(Basin):
    """`Basin`, and an equation of its own"""

    deep = Solver.con_eq("h", 1.0, tag="deep")


class TestWhereADeclarationIsFound(unittest.TestCase):
    """a declaration is an attribute of the class that declares it, by its name: another process finds
    it there"""

    def test_on_the_class_that_declares_it(self):
        for name in ("flow", "drawn", "level", "half", "leaf"):
            with self.subTest(name):
                made = getattr(Basin, name)
                self.assertTrue(issubclass(made, ATTR_BASE))
                self.assertEqual((made.__module__, made.__qualname__), (__name__, f"Basin.{name}"))
                self.assertEqual(made.__name__, name)
                self.assertIs(pickle.loads(pickle.dumps(made)), made)
                self.assertIs(getattr(DeepBasin, name), made)  # (inherited)
        self.assertEqual(DeepBasin.deep.__qualname__, "DeepBasin.deep")
        self.assertFalse(hasattr(Basin, "deep"))


class TestTheKeywordsOfADeclaration(unittest.TestCase):
    """a declaration takes the keywords it names: another one is refused where it is written"""

    #: a declaration of each kind made with the keywords given, and the keywords it takes
    MADE = (
        ("declare_var", lambda **kw: Solver.declare_var("x", **kw), "tag=, active=, on_missing="),
        ("equality", lambda **kw: Solver.con_eq("x", 1.0, **kw), "tag=, active="),
        ("inequality", lambda **kw: Solver.con_ineq("x", 1.0, **kw), "tag=, active="),
        ("objective", lambda **kw: Solver.objective("x", **kw), "kind=, tag=, active="),
        ("procedure", lambda **kw: Solver.procedure(**kw), "tag=, mode=, reads=, writes="),
        ("add_var_constraint", lambda **kw: Solver.declare_var("x").add_var_constraint(0.0, **kw), "tag=, active="),
        ("add_var_constraint", lambda **kw: Time.integrate("x", "v").add_var_constraint(0.0, **kw), "tag=, active="),
        ("define", lambda **kw: Signal.define("x", "y", **kw), "mode=, tag=, active="),
        ("integrate", lambda **kw: Time.integrate("x", "v", **kw), "mode=, tag=, active="),
    )

    def refused(self, make, given, *says):
        with self.assertRaises(TypeError) as refusal:
            make(**given)
        for text in says:
            self.assertIn(text, str(refusal.exception))

    def test_another_keyword_is_refused_naming_those_it_takes(self):
        for name, make, takes in self.MADE:
            with self.subTest(name):
                self.refused(make, {"limit": 1.0}, name, "limit=", takes)

    def test_what_a_problem_asks_with_is_refused_naming_the_tag(self):
        for name, make, _ in self.MADE:
            with self.subTest(name):
                self.refused(make, {"tags": "fit"}, name, "tags=", "tag='fit'")


class TestABuiltDeclaration(unittest.TestCase):
    @contextlib.contextmanager
    def refused(self, *says):
        """what runs in it is refused, and the message says each of `says`"""
        with self.assertRaises(SchemaError) as refusal:
            yield
        for text in says:
            self.assertIn(text, str(refusal.exception))

    @contextlib.contextmanager
    def unchanged(self, cls, attribute):
        """what `cls` itself holds as `attribute` is the same after what runs in it (and is put back
        where it is not: every later declaration would have it)"""
        absent = object()
        held = vars(cls).get(attribute, absent)
        try:
            yield
        finally:
            found = vars(cls).get(attribute, absent)
            if found is not held:
                type.__delattr__(cls, attribute) if held is absent else type.__setattr__(cls, attribute, held)
        self.assertIs(found, held)

    def still_solves(self):
        built = Built(leaf=Leaf())
        self.assertAlmostEqual(answer(built)["Xans"]["a"], 6.0, places=4)
        self.assertAlmostEqual(built.b, 6.0, places=4)

    def test_no_attribute_of_it_is_written(self):
        signal = Built(leaf=Leaf()).feed.signal  # (through an object, or through the class)
        for decl, name, attribute, value in (
            (signal, "feed", "mode", "post"),
            (declaration("r"), "r", "rhs", 2.0),
            (declaration("av"), "av", "on_missing", "skip"),
            (declaration("go"), "go", "rate", "a"),
            (declaration("leaf"), "leaf", "none_ok", True),
            (declaration("r"), "r", "note", "new"),
        ):
            with self.subTest(declaration=name, attribute=attribute):
                with self.unchanged(decl, attribute):
                    with self.refused(f"Built.{name}", f"{attribute} = {value!r}", "in the class body"):
                        setattr(decl, attribute, value)
        self.still_solves()

    def test_no_attribute_of_it_is_deleted(self):
        with self.unchanged(declaration("feed"), "mode"):
            with self.refused("Built.feed", "del mode", "select one with tags="):
                del declaration("feed").mode
        self.still_solves()

    def test_its_active_flag_is_the_objects_own(self):
        built = Built(leaf=Leaf())
        with self.unchanged(declaration("feed"), "active"):
            with self.refused("Built.feed", "signals['feed']._active"):
                declaration("feed").active = False
        built.signals["feed"]._active = False
        built.eval()()
        self.assertEqual(built.b, 0.0)
        self.still_solves()  # (another object of the class)

    def test_no_bound_is_added_to_it(self):
        for name, var in (("av", "a"), ("go", "q")):
            with self.subTest(declaration=name):
                decl = declaration(name)
                held = [dict(c) for c in decl.constraints]
                try:
                    with self.refused(f"Built.{name}", "max", f"{var!r}", "class body"):
                        decl.add_var_constraint(2.0, "max", tag="fit")
                    self.assertEqual(decl.constraints, held)
                finally:
                    decl.constraints[:] = held
        self.still_solves()

    def test_no_setting_of_what_declarations_are_made_from_is_written(self):
        """every declaration inherits it, the built ones too"""
        for template, setting, value in (
            (Solver, "on_missing", "error"),
            (Signal, "tagged", True),
            (Integrator, "axis", None),
            (Slot, "default_ok", False),
            (ATTR_BASE, "default_options", {}),
            (Solver, "active", False),
        ):
            with self.subTest(template=template.__name__, setting=setting):
                with self.unchanged(template, setting):
                    with self.refused(f"{template.__name__}.{setting}", "on the declaration itself"):
                        setattr(template, setting, value)
        with self.unchanged(Solver, "on_missing"):
            with self.refused("Solver.on_missing"):
                del Solver.on_missing
        self.still_solves()

    def test_what_python_keeps_on_a_class_is_written(self):
        # (a tool that reads a class writes there: a documentation build, its annotations)
        for one in (Integrator, declaration("feed")):
            with self.subTest(one=one.__name__):
                held = vars(one).get("__annotations__")
                one.__annotations__ = given = dict(held or {})
                self.assertIs(vars(one)["__annotations__"], given)
                if held is None:
                    del one.__annotations__
        self.still_solves()

    def test_it_belongs_to_one_class(self):
        shared = Signal.define("b", "a")

        @forge
        class Owner(System):
            a: float = field(default=1.0)
            b: float = field(default=0.0)
            s = shared

        self.addCleanup(graph.forget, Owner)
        with self.refused("Other.other", "Signal", "Owner", "'s'", "Declare it again"):

            @forge
            class Other(System):
                a: float = field(default=1.0)
                b: float = field(default=0.0)
                other = shared

        self.assertEqual((shared.name, shared.config_cls), ("s", Owner))
        owner = Owner()
        owner.eval()()
        self.assertEqual(owner.b, 1.0)

    def test_it_has_one_name(self):
        with self.refused("Twice.t", "Signal", "'s'", "Declare it again"):

            @forge
            class Twice(System):
                a: float = field(default=1.0)
                b: float = field(default=0.0)
                s = Signal.define("b", "a")
                t = s

    def test_a_class_body_writes_what_it_declares(self):
        @forge
        class Later(System):
            a: float = field(default=1.0)
            b: float = field(default=0.0)
            s = Signal.define("b", "a")
            s.mode = "post"

        self.addCleanup(graph.forget, Later)
        later = Later()
        self.assertEqual(later.eval()().dataframe["b"].iloc[-1], 1.0)
        self.assertEqual(later.s.mode, "post")


def tearDownModule():
    for cls in (
        GapBox, AimedBox, MethodBox, UnnamedBox, Probe, Fitted, Asked, Matrices, Bench, Leaf, Shared,
        Feed, Unit, Site, Flat, TwoLeaves, TwoFeeds, Built,
    ):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
