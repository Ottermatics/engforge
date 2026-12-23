"""signals as couplings: an untagged signal is part of every problem, a tagged one follows its
combos, and a target through a collection is that field on every member"""

import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.component_collections import ComponentDict
from engforge.properties import system_property
from engforge.problem import IllegalArgument, RunError


@forge
class Leg(Component):
    K: float = field(default=1.0)
    dP: float = field(default=0.0)  # broadcast by the parent

    @system_property
    def w(self) -> float:
        return (self.dP / self.K) ** 0.5


@forge
class Legs(ComponentDict):
    component_type: type = field(default=Leg)


@forge
class Header(System):
    """w_total = sum(sqrt(dP/K)) = target: the header pressure is the unknown, sent to every leg"""

    legs: Legs = Slot.define_iterator(Legs, wide=True)
    dP: float = field(default=1.0)
    target: float = field(default=3.0)

    p = Solver.declare_var("dP", combos="balance")
    flow = Solver.con_eq("flow_err", 0.0, combos="balance")
    s_dP = Signal.define("legs.dP", "dP")

    @system_property
    def flow_err(self) -> float:
        return sum(leg.w for leg in self.legs.data.values()) - self.target


@forge
class Shaft(Component):
    x: float = field(default=0.0)

    @system_property
    def err(self) -> float:
        return self.x - 2.0


@forge
class Owner(System):
    """the unknown lives on the owner and reaches the shaft only through the signal"""

    shaft: Shaft = Slot.define(Shaft)
    x: float = field(default=0.0)
    size = Solver.declare_var("x", combos="design")
    fit = Solver.con_eq("shaft.err", 0.0, combos="design")
    s_x = Signal.define("shaft.x", "x")


@forge
class TaggedOwner(System):
    shaft: Shaft = Slot.define(Shaft)
    x: float = field(default=0.0)
    s_x = Signal.define("shaft.x", "x", combos="design")


@forge
class Part(Component):
    u: float = field(default=1.0)

    @system_property
    def err(self) -> float:
        return self.u - 3.0


@forge
class OnTarget(System):
    """the unknown is declared on the signal's target; the owner holds the source"""

    part: Part = Slot.define(Part)
    u: float = field(default=1.0)
    s = Signal.define("part.u", "u")
    v = Solver.declare_var("part.u")
    e = Solver.con_eq("part.err", 0.0)


@forge
class Square(Component):
    u: float = field(default=1.0)

    @system_property
    def err(self) -> float:
        return (self.u - 1.0) ** 2 - 4.0  # roots -1 and 3


@forge
class BothEnds(System):
    """one quantity, an unknown declared under each of its names, each with its own bounds"""

    part: Square = Slot.define(Square)
    u: float = field(default=1.0)
    s = Signal.define("part.u", "u")
    v1 = Solver.declare_var("u")
    v1.add_var_constraint(-10.0, "min")
    v1.add_var_constraint(10.0, "max")
    v2 = Solver.declare_var("part.u")
    v2.add_var_constraint(-5.0, "min")
    v2.add_var_constraint(0.0, "max")  # only the negative root
    e = Solver.con_eq("part.err", 0.0)


@forge
class Rising(System):
    """u and part.u are one quantity, an unknown under each name, solved to 3 at every rate; h' = u"""

    part: Part = Slot.define(Part)
    u: float = field(default=1.0)
    h: float = field(default=0.0)
    s = Signal.define("part.u", "u")
    v1 = Solver.declare_var("u")
    v2 = Solver.declare_var("part.u")
    e = Solver.con_eq("part.err", 0.0)
    fill = Time.integrate("h", "u")


@forge
class OnSquare(System):
    """the unknown is declared on the signal's target, a quadratic with the roots -1 and 3"""

    part: Square = Slot.define(Square)
    u: float = field(default=1.0)
    s = Signal.define("part.u", "u")
    v = Solver.declare_var("part.u")
    e = Solver.con_eq("part.err", 0.0)


@forge
class TwoWriters(System):
    part: Part = Slot.define(Part)
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    s1 = Signal.define("part.u", "a")
    s2 = Signal.define("part.u", "b")


@forge
class Ring(System):
    a: float = field(default=1.0)
    b: float = field(default=2.0)
    s1 = Signal.define("a", "b")
    s2 = Signal.define("b", "a")


@forge
class PrePost(System):
    """one target written before the evaluation and again after the answer"""

    part: Part = Slot.define(Part)
    a: float = field(default=3.0)
    b: float = field(default=2.0)
    s1 = Signal.define("part.u", "a")
    s2 = Signal.define("part.u", "b", mode="post")


@forge
class PostIntoUnknown(System):
    x: float = field(default=0.0)
    y: float = field(default=7.0)
    v = Solver.declare_var("x")
    e = Solver.con_eq("err", 0.0)
    s = Signal.define("x", "y", mode="post")

    @system_property
    def err(self) -> float:
        return self.x - 2.0


@forge
class BindIntoUnknown(System):
    x: float = field(default=0.0)
    v = Solver.declare_var("x")
    e = Solver.con_eq("err", 0.0)
    s = Signal.define("x", "half")  # from a property

    @system_property
    def half(self) -> float:
        return 0.5

    @system_property
    def err(self) -> float:
        return self.x - 2.0


@forge
class Disjoint(System):
    part: Part = Slot.define(Part)
    u: float = field(default=1.0)
    s = Signal.define("part.u", "u")
    v1 = Solver.declare_var("u")
    v1.add_var_constraint(2.0, "min")
    v2 = Solver.declare_var("part.u")
    v2.add_var_constraint(0.0, "max")
    e = Solver.con_eq("part.err", 0.0)


@forge
class Chain(System):
    """declared out of order: c <- b, then b <- a"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    c: float = field(default=0.0)
    s1 = Signal.define("c", "b")
    s2 = Signal.define("b", "a")


@forge
class Tank(Component):
    h: float = field(default=0.0)
    rate: float = field(default=1.0)


@forge
class FillTank(System):
    """the integrated state is also a signal target: the integrator is its one source"""

    tank: Tank = Slot.define(Tank)
    h0: float = field(default=0.5)
    s = Signal.define("tank.h", "h0")
    filling = Time.integrate("tank.h", "tank.rate")


@forge
class SteadyLevel(System):
    """steady state dH/dt = q - k H = 0 with H a signal target: an identity, so H is src"""

    src: float = field(default=1.0)
    H: float = field(default=1.0)
    q: float = field(default=2.0)
    k: float = field(default=0.5)
    s = Signal.define("H", "src")
    filling = Time.integrate("H", "rate", combos="time")

    @system_property
    def rate(self) -> float:
        return self.q - self.k * self.H


@forge
class Axle(Component):
    x: float = field(default=0.0)


@forge
class Geared(Component):
    shaft: Axle = Slot.define(Axle)


@forge
class GearDict(ComponentDict):
    component_type: type = field(default=Geared)


@forge
class Banks(ComponentDict):
    component_type: type = field(default=Legs)


@forge
class Plant(System):
    gears: GearDict = Slot.define_iterator(GearDict, wide=True)
    banks: Banks = Slot.define_iterator(Banks, wide=True)
    x: float = field(default=3.0)
    dP: float = field(default=2.0)
    s_x = Signal.define("gears.shaft.x", "x")  # into a slot of every member
    s_dP = Signal.define("banks.dP", "dP")  # every leg of every bank


def header(*Ks):
    h = Header(legs=Legs())
    for i, K in enumerate(Ks):
        h.legs[f"leg{i}"] = Leg(K=K)
    return h


class TestSelection(unittest.TestCase):
    def test_an_untagged_signal_holds_under_a_named_combo(self):
        o = Owner(shaft=Shaft())
        res = o.solve(combos="design")()  # moved nothing: the signal was off under "design"
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(o.x, 2.0, places=6)
        self.assertEqual(o.shaft.x, o.x)

    def test_a_tagged_signal_follows_its_combos(self):
        t = TaggedOwner(shaft=Shaft())
        on = t.eval(x=5.0, combos="design")()
        off = t.eval(x=5.0, combos="other")()
        self.assertEqual(on.dataframe["shaft.x"].tolist(), [5.0])
        self.assertEqual(off.dataframe["shaft.x"].tolist(), [0.0])

    def test_an_exclusion_drops_an_untagged_signal_by_name(self):
        o = Owner(shaft=Shaft())
        o.solve(combos="design,!s_x")()
        self.assertEqual(o.shaft.x, 0.0)  # the owner's x never reached the shaft


class TestOneQuantity(unittest.TestCase):
    """a field-to-field signal makes its target the source under another name"""

    def test_an_unknown_on_the_target_is_the_sources_unknown(self):
        o = OnTarget(part=Part())
        res = o.solve()()  # the signal overwrote the solver's value: success False, nothing moved
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(o.part.u, 3.0, places=6)
        self.assertEqual(o.u, o.part.u)

    def test_unknowns_on_both_ends_are_one_unknown_within_both_bounds(self):
        b = BothEnds(part=Square(), u=2.0)  # nearest root 3; only the target's bounds exclude it
        res = b.solve()()
        xans = res["output"][0]["Xans"]
        self.assertTrue(res["output"][0]["success"])
        self.assertEqual(set(xans), {"u", "part.u"})
        # one unknown: the root's bounds [-10, 10] meet the target's [-5, 0], so the root -1
        self.assertAlmostEqual(b.u, -1.0, places=5)
        self.assertEqual(xans["u"], xans["part.u"])  # reported 1.0 for the target before

    def test_a_march_that_solves_takes_the_pair_as_one_unknown(self):
        r = Rising(part=Part())
        r.simulate(dt=0.25, duration=1.0, run_solver=True, revert=False)()
        self.assertAlmostEqual(r.h, 3.0, places=6)
        self.assertAlmostEqual(r.part.u, 3.0, places=6)
        self.assertEqual(r.u, r.part.u)

    def test_a_start_given_by_either_name_is_each_points_start(self):
        for key in ("part.u", "u"):
            res = OnSquare(part=Square()).solve(**{key: [2.0, -0.5, 2.0, -0.5]})()
            roots = [round(out["Xans"]["part.u"], 4) for out in res["output"].values()]
            self.assertEqual(roots, [3.0, -1.0, 3.0, -1.0], key)  # (the root nearest each start)

    def test_an_input_for_the_target_is_the_sources_input(self):
        o = OnTarget(part=Part())
        res = o.eval(**{"part.u": 7.0})()  # the row recorded 1.0: the signal dropped the input
        self.assertEqual(res.dataframe["part.u"].tolist(), [7.0])
        self.assertEqual((o.u, o.part.u), (1.0, 1.0))  # eval puts the system back

    def test_two_values_for_one_quantity_raise(self):
        o = OnTarget(part=Part())
        with self.assertRaises(Exception) as ctx:
            o.eval(**{"u": 5.0, "part.u": 7.0})()
        self.assertIn("one quantity", str(ctx.exception))

    def test_two_signals_writing_one_target_raise(self):
        with self.assertRaises(Exception) as ctx:
            TwoWriters(part=Part()).eval()()
        self.assertIn("both write", str(ctx.exception))

    def test_a_ring_of_field_signals_raises(self):
        with self.assertRaises(Exception) as ctx:
            Ring().eval()()
        self.assertIn("ring", str(ctx.exception))

    def test_bounds_of_merged_names_that_do_not_overlap_raise_naming_both(self):
        with self.assertRaises(IllegalArgument) as ctx:  # was scipy's opaque ValueError
            Disjoint(part=Part()).solve()()
        self.assertIn("u / part.u do not overlap", str(ctx.exception))

    def test_a_chain_declared_out_of_order_settles_in_one_pass(self):
        c = Chain()
        res = c.eval(a=[5.0, 6.0])()
        self.assertEqual(res.dataframe["c"].tolist(), [5.0, 6.0])
        self.assertEqual((c.a, c.b, c.c), (1.0, 1.0, 1.0))  # was 1, 1, 2: left half-propagated


class TestOneSource(unittest.TestCase):
    """a field a signal writes has that signal as its one source"""

    def test_a_pre_and_a_post_writer_of_one_target_raise(self):
        # the unknown went to a, then the post phase wrote b: success True, equation violated
        with self.assertRaises(IllegalArgument):
            PrePost(part=Part()).eval()()

    def test_a_signal_writing_an_unknown_after_the_answer_raises_when_solving(self):
        p = PostIntoUnknown()
        with self.assertRaises(IllegalArgument) as ctx:  # was success True, x 7, err 5
            p.solve()()
        self.assertIn("after the answer", str(ctx.exception))
        self.assertEqual(p.eval()().dataframe["x"].tolist(), [7.0])  # nothing solves in eval
        p.solve(combos="!s")()
        self.assertAlmostEqual(p.x, 2.0, places=6)

    def test_a_bind_writing_an_unknown_raises_when_solving(self):
        with self.assertRaises(IllegalArgument) as ctx:
            BindIntoUnknown().solve()()
        self.assertIn("from a property", str(ctx.exception))

    def test_a_signal_writing_an_integrated_state_raises_when_integrating(self):
        with self.assertRaises(IllegalArgument) as ctx:  # the state stayed frozen at h0
            FillTank(tank=Tank()).simulate(dt=0.1, duration=1.0)()
        self.assertIn("integrated state", str(ctx.exception))

    def test_a_steady_state_reached_through_an_identity_signal(self):
        s = SteadyLevel()
        res = s.solve(steady=True, combos="time")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(s.H, 4.0, places=5)  # q / k
        self.assertEqual(s.src, s.H)


@forge
class IntoRoot(System):
    """b is a's target; the unknown declared on b is a, which a post signal writes"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    c: float = field(default=7.0)
    s1 = Signal.define("b", "a")
    s2 = Signal.define("a", "c", mode="post")
    v = Solver.declare_var("b")
    e = Solver.con_eq("err", 0.0)

    @system_property
    def err(self) -> float:
        return self.b - 2.0


@forge
class BoundInput(System):
    part: Part = Slot.define(Part)
    s = Signal.define("part.u", "half")

    @system_property
    def half(self) -> float:
        return 0.5


class TestOneSourceRound2(unittest.TestCase):
    def test_a_post_signal_into_the_root_of_a_merged_unknown_raises(self):
        with self.assertRaises(IllegalArgument):  # was success True, then a = 7
            IntoRoot().solve()()

    def test_an_input_for_a_bind_target_raises(self):
        with self.assertRaises(IllegalArgument) as ctx:  # was silently replaced by 0.5
            BoundInput(part=Part()).eval(**{"part.u": 7.0})()
        self.assertIn("would be overwritten", str(ctx.exception))

    def test_an_input_for_an_alias_of_a_bound_field_raises(self):
        @forge
        class Alias(System):
            part: Part = Slot.define(Part)
            w: float = field(default=0.0)
            s0 = Signal.define("part.u", "half")  # from a property
            s1 = Signal.define("w", "part.u")  # w is part.u under another name

            @system_property
            def half(self) -> float:
                return 0.5

        with self.assertRaises(IllegalArgument):  # the row recorded 0.5 for w = 7
            Alias(part=Part()).eval(w=7.0)()

    def test_an_unselected_tagged_signal_is_not_pulled_in(self):
        t = TaggedOwner(shaft=Shaft())
        t.solve(combos="other", x=5.0)()
        self.assertEqual(t.shaft.x, 0.0)  # s_x is tagged design


class TestSelectionOptions(unittest.TestCase):
    def test_eval_takes_an_exclusion(self):
        o = Owner(shaft=Shaft())
        res = o.eval(x=5.0, combos="!s_x")()
        self.assertEqual(res.dataframe["shaft.x"].tolist(), [0.0])

    def test_vars_keeps_the_signals(self):
        o = Owner(shaft=Shaft())
        res = o.solve(combos="design", vars="x")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(o.shaft.x, 2.0, places=6)


class TestCollectionTargets(unittest.TestCase):
    def test_a_signal_reaches_every_member(self):
        h = header(1.0, 4.0)
        res = h.eval(dP=[4.0, 16.0])()
        self.assertEqual(res.dataframe["legs.leg0.w"].tolist(), [2.0, 4.0])
        self.assertEqual(res.dataframe["legs.leg1.w"].tolist(), [1.0, 2.0])

    def test_the_parents_unknown_is_solved_through_the_members(self):
        h = header(1.0, 4.0)  # sqrt(dP) * (1 + 1/2) = 3  ->  dP = 4
        h.solve(combos="balance")()
        self.assertAlmostEqual(h.dP, 4.0, places=6)
        self.assertEqual([leg.dP for leg in h.legs.data.values()], [h.dP, h.dP])

    def test_a_member_appended_later_is_reached(self):
        h = header(1.0, 4.0)
        h.solve(combos="balance")()
        h.legs["late"] = Leg(K=16.0)  # sqrt(dP) * (1 + 1/2 + 1/4) = 3  ->  dP = (12/7)^2
        h.solve(combos="balance")()
        self.assertAlmostEqual(h.dP, (12.0 / 7.0) ** 2, places=6)
        self.assertEqual(h.legs["late"].dP, h.dP)

    def test_an_empty_collection_takes_the_signal_as_a_no_op(self):
        h = header()
        res = h.eval(dP=2.0)()
        self.assertEqual(res.dataframe["flow_err"].tolist(), [-3.0])

    def test_into_a_slot_of_every_member_and_through_a_collection_of_collections(self):
        p = Plant(gears=GearDict(), banks=Banks())  # both raised before
        p.gears["a"] = Geared(shaft=Axle())
        p.gears["b"] = Geared(shaft=Axle())
        for k in ("A", "B"):
            legs = Legs()
            legs["l0"] = Leg()
            p.banks[k] = legs
        p.eval(x=7.0, dP=9.0, revert=False)()
        self.assertEqual([g.shaft.x for g in p.gears.data.values()], [7.0, 7.0])
        self.assertEqual([l.dP for b in p.banks.data.values() for l in b.data.values()], [9.0, 9.0])


import math


@forge
class Spiral(System):
    """an under-damped (complex-eigenvalue) coupled loop: a Jacobi map with spectral radius R < 1
    whose max-abs per-pass change oscillates as it contracts"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    R: float = field(default=0.95)
    th: float = field(default=math.radians(5.0))

    @Solver.procedure
    def step(self):
        xo, yo = self.x, self.y
        self.x = self.R * math.cos(self.th) * xo - self.R * math.sin(self.th) * yo + 1.0
        self.y = self.R * math.sin(self.th) * xo + self.R * math.cos(self.th) * yo + 1.0


def _spiral_fixed_point(R, th):
    a, b = 1 - R * math.cos(th), R * math.sin(th)
    det = a * a + b * b
    return ((a - b) / det, (b + a) / det)


class TestSettleContraction(unittest.TestCase):
    """a provably-contracting loop is iterated to its fixed point even
    when its change oscillates; a diverging loop still raises (and does not return a wrong value)"""

    def test_underdamped_loop_converges(self):
        for R, deg in [(0.9, 10.0), (0.95, 5.0), (0.95, 20.0), (0.99, 10.0)]:
            with self.subTest(R=R, deg=deg):
                th = math.radians(deg)
                xs, ys = _spiral_fixed_point(R, th)
                # (the slowest ends in a cycle of its last bits: it settles within a tolerance stated)
                tol = {"settle_tol": 1e-12} if R == 0.99 else {}
                row = Spiral(R=R, th=th).eval(**tol)().dataframe.iloc[-1]
                self.assertAlmostEqual(row["x"], xs, places=6)
                self.assertAlmostEqual(row["y"], ys, places=6)

    def test_diverging_loop_raises(self):
        with self.assertRaises(IllegalArgument):
            Spiral(R=1.05, th=math.radians(10.0)).eval()()


@forge
class Unbounded(System):
    """a single-unknown objective with no finite optimum (minimize -x): the gradient-free solver
    must report failure, not a meaningless huge x with success"""

    x: float = field(default=0.0)
    xv = Solver.declare_var("x")  # no bounds
    best = Solver.objective("f", kind="min")

    @system_property
    def f(self) -> float:
        return -self.x


@forge
class Bounded1D(System):
    """a single-unknown smooth objective with an interior minimum at x=3 (the gradient-free path's
    intended use): it converges"""

    x: float = field(default=0.0)
    xv = Solver.declare_var("x")
    best = Solver.objective("f", kind="min")

    @system_property
    def f(self) -> float:
        return (self.x - 3.0) ** 2


class TestObjectiveSolverH2(unittest.TestCase):
    def test_unbounded_objective_does_not_report_success(self):
        # the override no longer force-flips a budget-exhausted (non-converged) run to success
        with self.assertRaises(RunError):
            Unbounded().solve(on_fail="raise")()

    def test_bounded_objective_still_converges(self):
        s = Bounded1D()
        s.solve(on_fail="raise")()
        self.assertAlmostEqual(s.x, 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
