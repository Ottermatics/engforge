"""Expressions, the values a problem combines written in its definition strings
(``RSS(p1, p2, p3 + p4, config.y)``). A path names a value of the system; a label and a value
(`runs.quality`) name what the runs labelled so recorded at the step, every row of each run (its end
value is a position, `runs.quality[-1]`). Functions are registered, and the two ways of combining
declarations are registered strategies (WSUM, SS)."""

import math
import unittest

import numpy as np

from engforge import Component, System, forge, field, Slot, Solver, Time
from engforge.expressions import (
    FUNCTIONS,
    STRATEGIES,
    ExpressionError,
    Column,
    function,
    parse,
    split_top,
)
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import SchemaError, graph
from engforge.properties import system_property


@forge
class Cfg(Component):
    y: float = field(default=0.25)


@forge
class Parts(System):
    """p1 = x - 1, p2 = x - 2, p3 = x - 3, p4 = x / 2: RSS(p1, p2, p3 + p4, cfg.y) is least at
    x = 15 / 8.5; p1 + p2 = c (= 1) at x = 2"""

    x: float = field(default=0.0)
    c: float = field(default=1.0)
    cfg: Cfg = Slot.define(Cfg)
    xv = Solver.declare_var("x", combos="rss,sum")
    rss = Solver.objective("RSS(p1, p2, p3 + p4, cfg.y)", combos="rss")
    total = Solver.con_eq("SUM(p1, p2)", "c", combos="sum")

    @system_property
    def p1(self) -> float:
        return self.x - 1.0

    @system_property
    def p2(self) -> float:
        return self.x - 2.0

    @system_property
    def p3(self) -> float:
        return self.x - 3.0

    @system_property
    def p4(self) -> float:
        return 0.5 * self.x


@forge
class Spot(Component):
    """where the plant runs: its gain, its time constant, how much it counts"""

    g: float = field(default=1.0)
    tau: float = field(default=1.0)
    w: float = field(default=1.0)


SPOTS = []  # where the step code `runs` simulates


@forge
class Lag(System):
    """dx/dt = (g u - x) / tau, u = kp (1 - x); dJ/dt = (1 - x)^2 + rho u^2; quality = w J"""

    spot: Spot = Slot.define(Spot)
    x: float = field(default=0.0)
    J: float = field(default=0.0)
    kp: float = field(default=1.0)
    rho: float = field(default=0.1)
    kv = Solver.declare_var("kp", combos="tune")
    kv.add_var_constraint(0.0, "min", combos="tune")
    kv.add_var_constraint(10.0, "max", combos="tune")
    plant = Time.integrate("x", "dx")
    cost = Time.integrate("J", "dJ")

    @system_property
    def u(self) -> float:
        return self.kp * (1.0 - self.x)

    @system_property
    def dx(self) -> float:
        return (self.spot.g * self.u - self.x) / self.spot.tau

    @system_property
    def dJ(self) -> float:
        return (1.0 - self.x) ** 2 + self.rho * self.u**2

    @system_property
    def quality(self) -> float:
        return self.spot.w * self.J

    @Solver.procedure(mode="each", combos="embedded")
    def runs(self):
        return [self.simulate(spot=s, duration=1.0, dt=0.1) for s in SPOTS]


@forge
class LagSum(Lag):
    """a Lag with a field for a value the loop body computes in Python"""

    total: float = field(default=0.0)


@forge
class SpotX(Spot):
    """a spot with one more value"""

    extra: float = field(default=0.0)


@forge
class Builder(System):
    """its step code runs a Lag it does not hold, at the gain k"""

    k: float = field(default=1.0)
    kv = Solver.declare_var("k", combos="b")
    kv.add_var_constraint(0.0, "min", combos="b")
    kv.add_var_constraint(10.0, "max", combos="b")

    @Solver.procedure(mode="each", combos="b")
    def runs(self):
        return Lag(spot=Spot(), kp=self.k).simulate(duration=1.0, dt=0.1)


@forge
class Inner(System):
    y: float = field(default=2.0)

    @Solver.procedure(mode="each", combos="kids")
    def runs(self):
        return self.eval()


@forge
class Outer(System):
    """holds Inner, whose step code gives problems named `inner.runs`"""

    inner: Inner = Slot.define(Inner)
    x: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="kids")
    xv.add_var_constraint(-5.0, "min", combos="kids")
    xv.add_var_constraint(5.0, "max", combos="kids")


def spots():
    return [Spot(g=0.8, tau=1.0, w=1.0), Spot(g=1.5, tau=0.5, w=2.0)]


def clean():
    return (bool(graph.active), list(graph.open_problems)) == (False, [])


class TestGrammar(unittest.TestCase):
    def test_paths_and_functions(self):
        e = parse("RSS(p1, p2, p3 + p4, config.y)")
        self.assertEqual(e.paths, ("p1", "p2", "p3", "p4", "config.y"))
        self.assertEqual(e.functions, frozenset({"RSS"}))
        self.assertTrue(parse("config.y").is_path)
        self.assertFalse(e.is_path)

    def test_numbers_and_arithmetic(self):
        e = parse("-a + 2 * b ** 2 / c")
        values = {"a": 1.0, "b": 3.0, "c": 4.0}
        self.assertEqual(e.evaluate(values.__getitem__), -1.0 + 2 * 3.0**2 / 4.0)

    def test_a_function_not_registered_is_refused(self):
        with self.assertRaises(ExpressionError) as said:
            parse("FOO(a)")
        self.assertIn("FOO", str(said.exception))
        self.assertIn("SUM", str(said.exception))  # it names the ones there are

    def test_what_is_not_part_of_the_grammar_is_refused(self):
        for text in ("a +", "__import__('os')", "a.b()", "'a'", "[a, b]", "a and b", "a[1.5:2]",
                     "lambda: 1", "SUM(*a)"):
            with self.subTest(text=text), self.assertRaises(ExpressionError):
                parse(text)

    def test_names_in_one_string_split_outside_brackets(self):
        self.assertEqual(split_top("a,b"), ["a", "b"])
        self.assertEqual(split_top("RSS(a, b), c"), ["RSS(a, b)", " c"])
        self.assertEqual(split_top("SUM(r.x[r.t >= 2])"), ["SUM(r.x[r.t >= 2])"])


class TestRegistry(unittest.TestCase):
    def test_a_function_registered_by_a_user_is_used(self):
        @function("TOP2")
        def top2(values):
            return np.sum(np.sort(values)[-2:])

        try:
            s = Parts(cfg=Cfg(), x=4.0)
            e = parse("TOP2(p1, p2, p3)")
            self.assertEqual(e.evaluate(lambda p: getattr(s, p)), 3.0 + 2.0)
        finally:
            FUNCTIONS.pop("TOP2")

    def test_todays_two_strategies_are_registered(self):
        # several objectives: weighted, the maximized counted negative; equations alone: 1 + r**2
        self.assertEqual(STRATEGIES["WSUM"]([1.0, 2.0, 4.0], [1.0, 1.0, 0.5], [False, True, False]), 1.0)
        self.assertEqual(STRATEGIES["SS"](3.0), 10.0)


class TestPathsOfTheSystem(unittest.TestCase):
    def test_rss_at_the_call(self):
        s = Parts(cfg=Cfg())
        expr = "RSS(p1, p2, p3 + p4, cfg.y)"
        out = s.solve(vars="x", obj=expr)()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.x, 15.0 / 8.5, places=5)
        want = math.sqrt(s.p1**2 + s.p2**2 + (s.p3 + s.p4) ** 2 + s.cfg.y**2)
        self.assertAlmostEqual(out["Yobj"][expr], want, places=12)

    def test_the_declared_expression_is_the_one_at_the_call(self):
        declared, called = Parts(cfg=Cfg()), Parts(cfg=Cfg())
        declared.solve(combos="rss")()
        called.solve(vars="x", obj="RSS(p1, p2, p3 + p4, cfg.y)")()
        self.assertEqual(declared.x, called.x)

    def test_an_equation_between_expressions(self):
        s = Parts(cfg=Cfg())
        out = s.solve(combos="sum")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.x, 2.0, places=6)

    def test_two_objectives_in_one_string(self):
        s = Parts(cfg=Cfg())
        out = s.solve(vars="x", obj="RSS(p1, p2), p4")()["output"][0]
        self.assertEqual(set(out["Yobj"]), {"RSS(p1, p2)", "p4"})

    def test_an_unknown_function_or_bad_grammar_fails_when_the_problem_is_built(self):
        s = Parts(cfg=Cfg())
        for obj in ("FOO(p1)", "RSS(p1,", "p1 and p2"):
            with self.subTest(obj=obj), self.assertRaises(IllegalArgument):
                s.solve(vars="x", obj=obj)
        self.assertEqual(s.x, 0.0)

    def test_a_path_of_the_system_that_names_nothing_fails_when_the_problem_is_built(self):
        s = Parts(cfg=Cfg())
        with self.assertRaises(IllegalArgument) as said:
            s.solve(vars="x", obj="RSS(p1, cfg.nope)")
        self.assertIn("cfg.nope", str(said.exception))

    def test_a_declared_expression_is_checked_when_the_object_is_built(self):
        @forge
        class Wrong(System):
            x: float = field(default=0.0)
            xv = Solver.declare_var("x")
            bad = Solver.objective("RSS(x, nope)")

        try:
            with self.assertRaises(SchemaError) as said:
                Wrong()
            self.assertIn("nope", str(said.exception))
        finally:
            graph.forget(Wrong)

    def test_a_declared_function_not_registered_fails_where_it_is_declared(self):
        with self.assertRaises(ExpressionError):
            Solver.objective("FOO(x)")


def with_block(s, where, obj="SUM(runs.quality[-1])"):
    with s.solve(vars="kp", obj=obj) as pb:
        for spot in where:
            pb.simulate(spot=spot, duration=1.0, dt=0.1, name="runs")
    return pb


class TestChildValues(unittest.TestCase):
    def test_a_sum_over_the_children_is_the_hand_written_sum_bit_for_bit(self):
        laid_out = Lag(spot=Spot())
        out = with_block(laid_out, spots()).result["output"][0]
        self.assertTrue(out["success"])

        by_hand = LagSum(spot=Spot())
        where = spots()
        with by_hand.solve(vars="kp", obj="total") as proc:
            while proc.next():
                by_hand.total = sum(
                    by_hand.simulate(spot=spot, duration=1.0, dt=0.1)().dataframe["quality"].iloc[-1]
                    for spot in where
                )
        self.assertEqual(laid_out.kp, by_hand.kp)
        self.assertTrue(clean())

    def test_step_code_that_gives_the_children_is_the_same_problem(self):
        laid_out = Lag(spot=Spot())
        with_block(laid_out, spots())
        SPOTS[:] = spots()
        try:
            embedded = Lag(spot=Spot())
            embedded.solve(vars="kp", obj="SUM(runs.quality[-1])", combos="embedded")()
        finally:
            SPOTS.clear()
        self.assertEqual(embedded.kp, laid_out.kp)

    def test_a_row_function_reads_the_rows_a_mask_keeps(self):
        expr = "INT(runs.dJ[runs.time >= 0.45])"
        pb = with_block(Lag(spot=Spot()), [Spot()], obj=expr)
        out = pb.result["output"][0]
        (child,) = pb.result.cases[0].children  # the answer's
        df = child.dataframe
        keep = (df["time"] >= 0.45).to_numpy()
        t, dJ = df["time"].to_numpy()[keep], df["dJ"].to_numpy()[keep]
        self.assertEqual(len(t), 6)  # 0.5, 0.6, ..., 1.0
        self.assertAlmostEqual(out["Yobj"][expr], float(np.trapz(dJ, t)), places=14)

    def test_a_mask_selects_the_rows_where_it_holds(self):
        # (each run's last row, kept where its weight is above 1.5: the end values of the heavy runs)
        expr = "SUM(runs.quality[-1][runs.spot.w[-1] > 1.5])"
        pb = with_block(Lag(spot=Spot()), spots(), obj=expr)
        out = pb.result["output"][0]
        kids = pb.result.cases[0].children
        want = sum(
            k.dataframe["quality"].iloc[-1] for k in kids if k.dataframe["spot.w"].iloc[-1] > 1.5
        )
        self.assertEqual(out["Yobj"][expr], want)

    def test_one_case_needs_no_reduction_and_several_do(self):
        pb = with_block(Lag(spot=Spot()), [Spot()], obj="runs.quality[-1]")
        self.assertTrue(pb.result["output"][0]["success"])
        s = Lag(spot=Spot())
        with self.assertRaises(IllegalArgument) as said:
            with_block(s, spots(), obj="runs.quality[-1]")
        self.assertIn("SUM", str(said.exception))
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())

    def test_a_name_that_is_no_child_fails_before_a_step_runs(self):
        s = Lag(spot=Spot())
        with self.assertRaises(IllegalArgument) as said:
            s.solve(vars="kp", obj="SUM(nope.quality)")()
        self.assertIn("nope", str(said.exception))
        self.assertTrue(clean())

    def test_a_value_the_child_does_not_have_fails_before_a_step_runs(self):
        with self.assertRaises(IllegalArgument) as said:
            with_block(Lag(spot=Spot()), spots(), obj="SUM(runs.nope)")
        self.assertIn("nope", str(said.exception))
        self.assertTrue(clean())

    def test_a_child_is_not_named_like_a_value_of_its_system(self):
        s = Lag(spot=Spot())
        with self.assertRaises(IllegalArgument):
            with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as pb:
                pb.simulate(duration=1.0, dt=0.1, name="kp")
        self.assertTrue(clean())

    def test_time_is_for_a_transient(self):
        s = Lag(spot=Spot())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="INT(evs.quality)") as pb:
                pb.eval(name="evs")
        self.assertIn("time", str(said.exception))
        self.assertTrue(clean())


def trace(cases, times, name="r"):
    import numpy

    return Column(
        [numpy.asarray(c, dtype=float) for c in cases],
        [None if t is None else numpy.asarray(t, dtype=float) for t in times],
        name,
    )


class TestReviewOfI3(unittest.TestCase):
    """found in the verification round of I3"""

    def test_a_row_function_does_not_bridge_a_gap_a_mask_makes(self):
        # y = 1 on t = 0 .. 4: the mask keeps [0, 1] and [3, 4]; the integral over them is 2, and
        # the mean of the kept rows is 1
        t = [0.0, 1.0, 2.0, 3.0, 4.0]
        rows = {"r.y": trace([[1.0] * 5], [t]), "r.time": trace([t], [t])}
        read = rows.__getitem__
        self.assertEqual(parse("INT(r.y[(r.time <= 1) | (r.time >= 3)])").evaluate(read), 2.0)
        self.assertEqual(parse("MEAN(r.y[(r.time <= 1) | (r.time >= 3)])").evaluate(read), 1.0)

    def test_each_case_keeps_its_own_times(self):
        # a timed case (x on t = 0 .. 1) and an untimed one (rows 3, 5): MEAN is the mean of each one's
        # rows, whatever its kind; INT integrates over the times of the case that recorded them
        x = trace([[0.0, 0.25, 1.0], [3.0, 5.0]], [[0.0, 0.5, 1.0], None])
        self.assertAlmostEqual(parse("SUM(MEAN(r.x, by=run))").evaluate({"r.x": x}.__getitem__), 1.25 / 3 + 4.0, places=12)
        read = {"a.x": trace([[0.0, 0.25, 1.0]], [[0.0, 0.5, 1.0]], "a"), "b.x": trace([[3.0, 5.0]], [None], "b")}
        out = parse("INT(a.x) + MEAN(b.x)").evaluate(read.__getitem__)
        self.assertAlmostEqual(out, 0.25 * 0.5 / 2 + (0.25 + 1.0) * 0.5 / 2 + 4.0, places=12)
        with self.assertRaises(ExpressionError) as said:  # (the untimed one has no time to integrate over)
            parse("SUM(INT(r.x, by=run))").evaluate({"r.x": x}.__getitem__)
        self.assertIn("time", str(said.exception))

    def test_children_sharing_a_name_keep_their_own_times(self):
        # (a transient and an eval of one name: MEAN of each one's rows, then their mean; INT reads the
        # transient's own times)
        expr = "MEAN(MEAN(mix.x, by=run)) + (kp - 2) ** 2"
        s = Lag(spot=Spot())
        with s.solve(vars="kp", obj=expr) as pb:
            pb.simulate(duration=1.0, dt=0.1, name="mix")
            pb.eval(name="mix")
        out = pb.result["output"][0]
        sim, ev = pb.result.cases[0].children
        want = (sim.dataframe["x"].mean() + ev.dataframe["x"].iloc[-1]) / 2
        self.assertAlmostEqual(out["Yobj"][expr], want + (s.kp - 2.0) ** 2, places=12)
        expr = "INT(mix_t.x) + mix_e.x + (kp - 2) ** 2"
        s = Lag(spot=Spot())
        with s.solve(vars="kp", obj=expr) as pb:
            pb.simulate(duration=1.0, dt=0.1, name="mix_t")
            pb.eval(name="mix_e")
        out = pb.result["output"][0]
        sim, ev = pb.result.cases[0].children
        d = sim.dataframe
        want = float(np.trapz(d["x"], d["time"])) + ev.dataframe["x"].iloc[-1]
        self.assertAlmostEqual(out["Yobj"][expr], want + (s.kp - 2.0) ** 2, places=12)

    def test_rows_at_different_times_are_not_combined(self):
        a = trace([[1.0, 2.0, 3.0]], [[0.0, 0.1, 0.2]], "a")
        b = trace([[1.0, 2.0, 3.0]], [[0.0, 0.2, 0.4]], "b")
        with self.assertRaises(ExpressionError):
            parse("INT(a.x - b.x)").evaluate({"a.x": a, "b.x": b}.__getitem__)

    def test_arithmetic_is_numpy_s_for_every_value(self):
        import numpy

        self.assertTrue(numpy.isnan(parse("p ** 0.5").evaluate({"p": -4.0}.get)))
        self.assertEqual(parse("1 / z").evaluate({"z": 0.0}.get), numpy.inf)

    def test_a_reduction_of_nothing(self):
        # (a run a mask keeps no row of drops out: the sum of nothing is 0, its mean is refused)
        with self.assertRaises(ExpressionError):
            parse("MEAN(r.x[r.x > 1])").evaluate({"r.x": trace([[0.5]], [None])}.__getitem__)
        self.assertEqual(parse("SUM(r.x[r.x > 1])").evaluate({"r.x": trace([[0.5]], [None])}.__getitem__), 0.0)
        with self.assertRaises(ExpressionError):
            parse("r.x[r.x > 1]").evaluate({"r.x": trace([[0.5]], [None])}.__getitem__)

    def test_options_are_numbers_negative_ones_too(self):
        @function("SHIFTED", over="each")
        def shifted(values, by=0.0):
            return values + by

        try:
            self.assertEqual(parse("SHIFTED(p, by=-1)").evaluate({"p": 3.0}.get), 2.0)
            with self.assertRaises(ExpressionError):
                parse("SHIFTED(p, by='a')")
            with self.assertRaises(ExpressionError):  # an option the function does not take
                parse("SHIFTED(p, nope=1)").evaluate({"p": 3.0}.get)
        finally:
            del FUNCTIONS["SHIFTED"]
        with self.assertRaises(ExpressionError):  # removed: no longer read
            parse("SHIFTED(p)")

    def test_what_parse_refuses_it_refuses_as_an_expression_error(self):
        with self.assertRaises(ExpressionError):
            parse(["a"])
        with self.assertRaises(ExpressionError) as said:
            parse("SUM(cells.0.T, x)")
        self.assertIn("member", str(said.exception))

    def test_a_value_the_child_records_through_its_slot_input(self):
        s = Lag(spot=Spot())
        expr = "SUM(ev.spot.extra) + (kp - 2) ** 2"
        with s.solve(vars="kp", obj=expr) as pb:
            pb.eval(spot=SpotX(extra=3.0), name="ev")
        out = pb.result["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.kp, 2.0, places=5)
        self.assertAlmostEqual(out["Yobj"][expr], 3.0 + (s.kp - 2.0) ** 2, places=12)

    def test_the_problems_step_code_runs_on_a_system_it_does_not_hold(self):
        b = Builder()
        out = b.solve(obj="SUM(runs.quality[-1])", combos="b")()["output"][0]
        self.assertTrue(out["success"])
        held = Lag(spot=Spot())  # the same problem, its Lag held and laid out
        with held.solve(vars="kp", obj="SUM(sim.quality[-1])") as pb:
            pb.simulate(duration=1.0, dt=0.1, name="sim")
        self.assertEqual(b.k, held.kp)

    def test_a_component_s_step_code_names_its_problems_by_its_path(self):
        o = Outer(inner=Inner())
        expr = "SUM(inner.runs.y) + (x - 1) ** 2"
        out = o.solve(obj=expr, combos="kids")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(o.x, 1.0, places=5)
        self.assertAlmostEqual(out["Yobj"][expr], 2.0 + (o.x - 1.0) ** 2, places=12)

    def test_the_xdsm_draws_what_an_expression_reads(self):
        doc = Parts(cfg=Cfg()).xdsm(combos="rss")
        froms = {e["from"] for e in doc["edges"] if e["to"] == "opt"}
        self.assertIn("c_cfg", froms)


def tearDownModule():
    for cls in (Cfg, Parts, Spot, Lag, LagSum, SpotX, Builder, Inner, Outer):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
