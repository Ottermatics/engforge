"""The options a verb takes: the selection (`tags=`), the unknowns (`vars=`), a steady solve
(`steady=`), the optimizer's settings (`config=`), what a failure does (`on_fail=`), the rows of
inputs (`inputs=[...]`), where each point starts, a problem that starts from another's end
(`after=`), a simulate's `duration=`, the record's rows (`FORGE_RECORD_ROWS`), the names a field
cannot take and the keywords a verb refuses."""

import math
import os
import unittest
from unittest import mock


from engforge import System, forge, field, Solver, Time
from engforge.problem import IllegalArgument, RunError
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.test.test_evaluate import Said


@forge
class Picks(System):
    """x and y, each with its equation; z an unknown with no equation unless `zq` is named"""

    x: float = field(default=1.0)
    y: float = field(default=1.0)
    z: float = field(default=1.0)
    xv = Solver.declare_var("x", tag="xs")
    yv = Solver.declare_var("y", tag="ys")
    xq = Solver.con_eq("rx", 0.0, tag="xs")
    yq = Solver.con_eq("ry", 0.0, tag="ys")
    zv = Solver.declare_var("z", tag="zs", active=False)
    zq = Solver.con_eq("rz", 0.0, tag="zs", active=False)

    @system_property
    def rx(self) -> float:
        return self.x - 2.0

    @system_property
    def ry(self) -> float:
        return self.y - 3.0

    @system_property
    def rz(self) -> float:
        return self.z - 4.0


@forge
class Leaky(System):
    """dx/dt = a - k x: steady at x = a / k; held at the rate r, x = (a - r) / k"""

    x: float = field(default=0.0)
    a: float = field(default=2.0)
    k: float = field(default=0.5)
    xi = Time.integrate("x", "dx")

    @system_property
    def dx(self) -> float:
        return self.a - self.k * self.x


@forge
class Counter(System):
    """a procedure adds `step` to `n` at every pass: what a point starts from shows in `n`"""

    n: float = field(default=0.0)
    step: float = field(default=1.0)
    seen: float = field(default=0.0)

    @Solver.procedure
    def count(self):
        self.seen = self.n + self.step


@forge
class Quad(System):
    """x^2 = load: each point's answer is the next point's start"""

    load: float = field(default=4.0)
    x: float = field(default=1.0)
    xv = Solver.declare_var("x", min=0.0)
    r = Solver.con_eq("resid", 0.0)

    @system_property
    def resid(self) -> float:
        return self.x**2 - self.load


@forge
class Fragile(System):
    """its procedure raises where `bad` is 1"""

    bad: float = field(default=0.0)
    x: float = field(default=0.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def check(self):
        if self.bad == 1.0:
            raise ValueError("bad point")
        self.out = self.x + 1.0


@forge
class Walled(System):
    """the limit x <= -5 cannot be met inside the bounds [-3, 4]: no solve converges"""

    x: float = field(default=3.0)
    xv = Solver.declare_var("x", min=-3.0, max=4.0)
    obj = Solver.objective("f")
    fence = Solver.limit("room", min=0.0)

    @system_property
    def f(self) -> float:
        return (self.x - 1.0) ** 2

    @system_property
    def room(self) -> float:
        return -5.0 - self.x


@forge
class Fill(System):
    """dh/dt = q - h, h(0) = 0: h(T) = q (1 - exp(-T))"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


def drain(sys=None, prob=None):
    """the rate of a `Drained`, as a function of it"""
    return sys.a - sys.k * sys.x


@forge
class Drained(System):
    """`Leaky`, its rate given as a function"""

    x: float = field(default=0.0)
    a: float = field(default=2.0)
    k: float = field(default=0.5)
    xi = Time.integrate("x", drain)


@forge
class Spill(System):
    """dh/dt = q - r h**2: at rest at h = sqrt(q / r)"""

    h: float = field(default=0.5)
    q: float = field(default=0.04)
    r: float = field(default=1.0)
    level = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.r * self.h**2


@forge
class Bodies(System):
    """two bodies on a line, one unit apart where the spring `k` between them is at rest; `push` on the
    first, which the spring `hold` ties to the place 0. With no `hold` they rest at any place"""

    x1: float = field(default=0.3)
    v1: float = field(default=0.2)
    x2: float = field(default=1.1)
    v2: float = field(default=0.1)
    k: float = field(default=3.0)
    push: float = field(default=0.0)
    hold: float = field(default=0.0)
    p1 = Time.integrate("x1", "v1")
    p2 = Time.integrate("x2", "v2")
    s1 = Time.integrate("v1", "a1")
    s2 = Time.integrate("v2", "a2")

    @system_property
    def pull(self) -> float:
        return self.k * (self.x2 - self.x1 - 1.0)

    @system_property
    def a1(self) -> float:
        return self.push + self.pull - self.hold * self.x1

    @system_property
    def a2(self) -> float:
        return -self.pull


@forge
class Cart(System):
    """a cart that friction stops, and the distance it has run"""

    run: float = field(default=7.0)
    v: float = field(default=2.0)
    c: float = field(default=0.5)
    distance = Time.integrate("run", "v")
    speed = Time.integrate("v", "a")

    @system_property
    def a(self) -> float:
        return -self.c * self.v


@forge
class Twin(System):
    """q1 and q2 both change at the one rate dq = 1 - q1 - q2"""

    q1: float = field(default=0.0)
    q2: float = field(default=0.0)
    f1 = Time.integrate("q1", "dq")
    f2 = Time.integrate("q2", "dq")

    @system_property
    def dq(self) -> float:
        return 1.0 - self.q1 - self.q2


def solved(result):
    return result["output"][0]


class TestTags(unittest.TestCase):
    def test_a_name_selects_a_declaration(self):
        s = Picks()
        res = solved(s.solve(tags="xs,y,yq", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x", "y"})
        self.assertAlmostEqual(res["Xans"]["y"], 3.0, places=6)

    def test_an_exclusion_leaves_out_a_tag_or_a_name(self):
        s = Picks()
        by_tag = solved(s.solve(tags="xs,ys,!ys", revert=True)())
        self.assertEqual(set(by_tag["Xans"]), {"x"})
        by_name = solved(s.solve(tags="xs,ys,!y", revert=True)())
        self.assertEqual(set(by_name["Xans"]), {"x"})

    def test_exclusions_alone_leave_them_out_of_the_default_selection(self):
        @forge
        class Plain(System):
            x: float = field(default=1.0)
            y: float = field(default=1.0)
            xv = Solver.declare_var("x")
            yv = Solver.declare_var("y")
            xq = Solver.con_eq("rx", 0.0)
            yq = Solver.con_eq("ry", 0.0)

            @system_property
            def rx(self) -> float:
                return self.x - 2.0

            @system_property
            def ry(self) -> float:
                return self.y - 3.0

        res = solved(Plain().solve(tags="!y,!yq", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x"})

    def test_an_inactive_declaration_is_taken_by_its_full_name_only(self):
        s = Picks()
        tagged = solved(s.solve(tags="xs,zs", revert=True)())
        self.assertEqual(set(tagged["Xans"]), {"x"})  # (its tag does not turn it on)
        pattern = solved(s.solve(tags="xs,z*", revert=True)())
        self.assertEqual(set(pattern["Xans"]), {"x"})
        named = solved(s.solve(tags="xs,z,zq", revert=True)())
        self.assertEqual(set(named["Xans"]), {"x", "z"})
        self.assertAlmostEqual(named["Xans"]["z"], 4.0, places=6)

    def test_an_untagged_signal_is_left_out_by_its_name(self):
        from engforge import Signal

        @forge
        class Copy(System):
            a: float = field(default=2.0)
            b: float = field(default=0.0)
            s = Signal.define("b", "a")

        self.assertEqual(Copy().eval()().dataframe["b"].iloc[0], 2.0)
        self.assertEqual(Copy().eval(tags="!s")().dataframe["b"].iloc[0], 0.0)

    def test_an_option_a_verb_does_not_take_is_refused_by_name(self):
        for option in ("ign_tags", "only_tags", "activate", "deactivate", "only_active", "both_match", "slv_vars", "add_vars", "scope", "weights"):
            with self.assertRaises(IllegalArgument) as caught:
                Picks().solve(**{option: "xs"})
            self.assertIn(option, str(caught.exception))


class TestVars(unittest.TestCase):
    def test_a_pattern_names_the_declared_unknowns_it_matches(self):
        res = solved(Picks().solve(vars="*", tags="xs,ys", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x", "y"})  # (z is inactive: a pattern leaves it)

    def test_a_pattern_that_matches_no_declared_unknown_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Picks().solve(vars="q*", tags="xs")()
        self.assertIn("q*", str(caught.exception))

    def test_a_dict_gives_a_field_bounds(self):
        @forge
        class Free(System):
            w: float = field(default=3.0)

            @system_property
            def f(self) -> float:
                return (self.w - 1.0) ** 2

        res = solved(Free().solve(vars={"w": {"min": 2.0, "max": 5.0}}, obj="f", revert=True)())
        self.assertAlmostEqual(res["Xans"]["w"], 2.0, places=5)

    def test_a_declared_unknown_keeps_its_declared_bounds(self):
        with self.assertRaises(IllegalArgument) as caught:
            Picks().solve(vars={"x": {"min": 0.0}}, tags="xs")()
        self.assertIn("declared", str(caught.exception))


class TestSteady(unittest.TestCase):
    def test_steady_true_makes_every_rate_zero(self):
        res = solved(Leaky().solve(steady=True, revert=True)())
        self.assertAlmostEqual(res["Xans"]["x"], 4.0, places=6)

    def test_a_dict_holds_each_rate_at_its_value(self):
        # the rate held at 1.0 is an equation: x = (a - 1) / k = 2.0, not a bound (x = 0 meets dx >= 1)
        res = solved(Leaky().solve(steady={"x": 1.0}, revert=True)())
        self.assertTrue(res["success"])
        self.assertAlmostEqual(res["Xans"]["x"], 2.0, places=6)

    def test_a_rate_given_as_a_function_is_an_equation_too(self):
        res = solved(Drained().solve(steady=True, revert=True)())
        self.assertTrue(res["success"])
        self.assertAlmostEqual(res["Xans"]["x"], 4.0, places=6)
        self.assertEqual(list(res["Yobj"]), ["drain"])  # (the equation goes by the function's name)
        res = solved(Drained().solve(steady={"x": 1.0}, revert=True)())
        self.assertAlmostEqual(res["Xans"]["x"], 2.0, places=6)

    def test_two_rates_given_as_functions_are_two_equations(self):
        """whatever they are called: two lambdas of one class are two rates, one function of two states is one"""

        @forge
        class Pour(System):
            x: float = field(default=0.0)
            y: float = field(default=0.0)
            one = Time.integrate("x", lambda s, p: 3.0 - s.x, tag="apart")
            two = Time.integrate("y", lambda s, p: s.x - 1.0 - 2.0 * s.y, tag="apart")
            both = lambda s, p: 1.0 - s.x - s.y
            three = Time.integrate("x", both, tag="same")
            four = Time.integrate("y", both, tag="same")

        self.addCleanup(graph.forget, Pour)
        for steady, x, y in ((True, 3.0, 1.0), ({"x": 1.0}, 2.0, 0.5), ({"x": 1.0, "y": 0.5}, 2.0, 0.25)):
            with self.subTest(steady):
                res = solved(Pour().solve(steady=steady, tags="apart")())
                self.assertTrue(res["success"])
                self.assertAlmostEqual(res["Xans"]["x"], x, delta=1e-12)
                self.assertAlmostEqual(res["Xans"]["y"], y, delta=1e-12)
                self.assertEqual(len(res["Yobj"]), 2)
        with self.assertRaises(IllegalArgument) as caught:
            Pour().solve(steady={"x": 1.0}, tags="same")()
        self.assertIn("one rate has one value", str(caught.exception))

    def test_the_state_at_rest_is_a_root_of_the_rates(self):
        res = solved(Spill().solve(steady=True, revert=True)())
        self.assertTrue(res["success"])
        self.assertAlmostEqual(res["Xans"]["h"], 0.2, delta=1e-15)
        res = solved(Bodies(hold=2.0, push=0.5).solve(steady=True, revert=True)())
        self.assertTrue(res["success"])
        for name, right in (("x1", 0.25), ("v1", 0.0), ("x2", 1.25), ("v2", 0.0)):
            self.assertAlmostEqual(res["Xans"][name], right, delta=1e-14)

    def test_states_the_rates_do_not_fix_are_named_and_left_near_the_start(self):
        # (nothing holds the bodies: they are at rest at any place, one unit apart)
        for start in (0.3, 40.0):
            bodies = Bodies(x1=start, x2=start + 0.8)
            with self.subTest(start), Said() as said:
                res = solved(bodies.solve(steady=True)())
                self.assertIn("x1, x2", said.text)
                self.assertIn("nearest", said.text)
                self.assertTrue(res["success"])
                self.assertAlmostEqual(bodies.x2 - bodies.x1, 1.0, delta=1e-14)
                self.assertAlmostEqual(bodies.x1, start - 0.1, delta=1e-8)  # (each gave way as much)
                self.assertEqual((bodies.v1, bodies.v2), (0.0, 0.0))

    def test_an_unknown_no_rate_reads_stays_where_it_is(self):
        # (the distance run is read by nothing: any value of it is at rest)
        cart = Cart()
        with Said() as said:
            res = solved(cart.solve(steady=True)())
        self.assertIn("run", said.text)
        self.assertTrue(res["success"])
        self.assertAlmostEqual(cart.v, 0.0, delta=1e-12)
        self.assertAlmostEqual(cart.run, 7.0, delta=1e-12)

    def test_no_state_at_rest_is_a_failed_solve(self):
        bodies = Bodies(push=1.0)
        with Said():
            res = solved(bodies.solve(steady=True)())
        self.assertFalse(res["success"])
        self.assertEqual((bodies.x1, bodies.v1, bodies.x2, bodies.v2), (0.3, 0.2, 1.1, 0.1))

    def test_one_rate_held_at_two_values_is_refused(self):
        for steady in ({"q1": 0.5, "q2": 0.0}, {"q1": 0.5}):  # (a state not named is at rest)
            with self.assertRaises(IllegalArgument) as caught:
                Twin().solve(steady=steady)()
            for part in ("'dq'", "'q1'", "'q2'", "0.5"):
                self.assertIn(part, str(caught.exception))
        res = solved(Twin().solve(steady={"q1": 0.5, "q2": 0.5}, revert=True)())  # (one equation)
        self.assertTrue(res["success"])
        self.assertAlmostEqual(res["Xans"]["q1"] + res["Xans"]["q2"], 0.5, places=6)

    def test_a_dict_names_states(self):
        with self.assertRaises(IllegalArgument) as caught:
            Leaky().solve(steady={"a": 1.0})()
        self.assertIn("'a'", str(caught.exception))

    def test_dxdt_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Leaky().solve(dxdt=0)
        self.assertIn("dxdt", str(caught.exception))


class TestConfig(unittest.TestCase):
    def test_the_success_threshold_is_a_setting(self):
        out = solved(Quad().solve(config={"success_thresh": 1e-30}, revert=True)())
        self.assertIn("success", out)
        with self.assertRaises(IllegalArgument):
            Quad().solve(success_thresh=1.0)

    def test_run_config_and_min_kw_are_refused(self):
        for option in ("run_config", "min_kw"):
            with self.assertRaises(IllegalArgument) as caught:
                Quad().solve(**{option: {"method": "SLSQP"}})
            self.assertIn(option, str(caught.exception))
            with self.assertRaises(IllegalArgument):
                Fill().simulate(dt=0.1, duration=1.0, **{option: {"method": "SLSQP"}})

    def test_a_simulate_takes_the_settings_of_its_solves(self):
        res = Fill().simulate(0.1, 0.5, run_solver=True, config={"method": "SLSQP", "tol": 1e-9})()
        self.assertEqual(len(res.dataframe), 6)
        with self.assertRaises(IllegalArgument):
            Fill().simulate(0.1, 0.5, run_solver=True, config={"jac": "cs"})


class TestOnFail(unittest.TestCase):
    def test_by_default_an_error_raises_and_a_failed_solve_goes_on(self):
        with self.assertRaises(ValueError):
            Fragile().eval(bad=[0.0, 1.0, 0.0])()
        res = Walled().solve(x=[3.0, 2.0])()
        self.assertEqual([c.output["success"] for c in res.cases], [False, False])

    def test_raise_stops_at_a_failed_solve(self):
        w = Walled()
        with self.assertRaises(RunError):
            w.solve(on_fail="raise")()
        self.assertEqual(w.x, 3.0)

    def test_skip_records_an_error_and_goes_on(self):
        res = Fragile().eval(bad=[0.0, 1.0, 0.0], x=[2.0], on_fail="skip")()
        self.assertEqual(len(res.cases), 3)
        self.assertEqual([len(c.rows) for c in res.cases], [1, 0, 1])

    def test_keep_keeps_a_failed_solve_s_state(self):
        w = Walled()
        w.solve(on_fail="keep")()
        self.assertNotEqual(w.x, 3.0)
        w2 = Walled()
        w2.solve(on_fail="skip")()
        self.assertEqual(w2.x, 3.0)

    def test_an_unknown_value_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Walled().solve(on_fail="ignore")
        self.assertIn("on_fail", str(caught.exception))

    def test_other_names_for_what_a_failure_does_are_refused(self):
        for option in ("fail_revert", "exit_on_failure", "opt_fail"):
            with self.assertRaises(IllegalArgument) as caught:
                Walled().solve(**{option: False})
            self.assertIn(option, str(caught.exception))


class TestInputs(unittest.TestCase):
    def test_a_list_of_dicts_is_the_rows(self):
        res = Counter().eval(inputs=[{"n": 1.0}, {"n": 5.0, "step": 2.0}])()
        self.assertEqual(res.dataframe["seen"].tolist(), [2.0, 7.0])

    def test_sequence_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Counter().eval(sequence=[{"n": 1.0}])
        self.assertIn("sequence", str(caught.exception))


class TestPoints(unittest.TestCase):
    def test_each_point_starts_from_the_problem_s_start(self):
        @forge
        class Accum(System):
            n: float = field(default=0.0)
            step: float = field(default=1.0)

            @Solver.procedure(mode="post")
            def add(self):
                self.n = self.n + self.step

        res = Accum().eval(step=[1.0, 2.0, 3.0])()
        self.assertEqual(res.dataframe["n"].tolist(), [1.0, 2.0, 3.0])

    def test_a_solve_starts_its_unknowns_from_the_previous_answer(self):
        res = Quad().solve(load=[4.0, 9.0])()
        starts = [c.output["Xstart"]["x"] for c in res.cases]
        self.assertEqual(starts[0], 1.0)
        self.assertAlmostEqual(starts[1], 2.0, places=6)
        self.assertAlmostEqual(res.cases[1].output["Xans"]["x"], 3.0, places=6)

    def test_carry_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Quad().solve(carry=False)
        self.assertIn("carry", str(caught.exception))


class TestAfter(unittest.TestCase):
    def test_a_result_keeps_its_end_state(self):
        f = Fill()
        res = f.simulate(0.5, 1.0)()
        self.assertEqual(f.h, 0.0)  # (put back)
        self.assertAlmostEqual(res.end_time, 1.0)
        held = {name: value for (_, name), (_, _, value) in res.end_state.items()}
        self.assertAlmostEqual(held["h"], 1 - math.exp(-1.0), places=4)

    def test_after_starts_from_the_end_of_another_run(self):
        f = Fill()
        p1 = f.simulate(0.5, 1.0)
        p2 = f.simulate(0.5, 1.0, after=p1)
        res = p2()
        self.assertEqual(p1.result.outcome, "ran")  # (run first: it had not run)
        df = res.dataframe
        self.assertEqual(df["time"].iloc[0], 1.0)
        self.assertEqual(df["time"].iloc[-1], 2.0)
        self.assertAlmostEqual(df["h"].iloc[-1], 1 - math.exp(-2.0), places=4)
        self.assertEqual((f.h, f.time), (0.0, 0))  # (its revert puts the start it was given back)

    def test_a_chain_runs_each_problem_once_in_order(self):
        f = Fill()
        p1 = f.simulate(0.5, 1.0)
        p2 = f.simulate(0.5, 1.0, after=p1, q=2.0)
        p3 = f.simulate(0.5, 1.0, after=p2)
        r3 = p3()
        self.assertEqual(len(p1.result.dataframe), 3)
        self.assertEqual(p2.result.dataframe["time"].tolist(), [1.0, 1.5, 2.0])
        self.assertEqual(r3.dataframe["time"].tolist(), [2.0, 2.5, 3.0])
        h1 = 1 - math.exp(-1.0)
        h2 = 2.0 + (h1 - 2.0) * math.exp(-1.0)
        h3 = 2.0 + (h2 - 2.0) * math.exp(-1.0)  # (q = 2.0 is part of the end state p3 starts from)
        self.assertAlmostEqual(r3.dataframe["h"].iloc[-1], h3, places=4)

    def test_after_a_problem_of_several_points_is_refused(self):
        f = Fill()
        p1 = f.simulate(0.5, 1.0, q=[1.0, 2.0])
        with self.assertRaises(IllegalArgument) as caught:
            f.simulate(0.5, 1.0, after=p1)
        self.assertIn("points", str(caught.exception))
        p1()  # (built, so run)

    def test_after_takes_a_problem(self):
        with self.assertRaises(IllegalArgument):
            Fill().simulate(0.5, 1.0, after="p1")

    def test_an_eval_after_a_solve(self):
        q = Quad(load=9.0)
        p1 = q.solve(revert=True)
        res = q.eval(after=p1)()
        self.assertAlmostEqual(res.dataframe["x"].iloc[0], 3.0, places=6)
        self.assertEqual(q.x, 1.0)


class TestSimulate(unittest.TestCase):
    def test_dt_and_duration_are_positional(self):
        res = Fill().simulate(0.25, 1.0)()
        self.assertEqual(res.dataframe["time"].tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_duration_runs_from_the_clock_the_system_holds(self):
        f = Fill()
        f.simulate(0.5, 1.0, revert=False)()
        res = f.simulate(0.5, 1.0)()
        self.assertEqual(res.dataframe["time"].tolist(), [1.0, 1.5, 2.0])

    def test_endtime_and_time_are_refused(self):
        for option in ("endtime", "time"):
            with self.assertRaises(IllegalArgument) as caught:
                Fill().simulate(dt=0.1, **{option: 1.0})
            self.assertIn(option, str(caught.exception))


class TestRecordRows(unittest.TestCase):
    def test_the_rows_kept_are_a_setting(self):
        with mock.patch.dict(os.environ, {"FORGE_RECORD_ROWS": "3"}):
            with self.assertWarns(Warning):
                Fill().simulate(0.1, 1.0)()
        with self.assertRaises(IllegalArgument):
            Fill().simulate(0.1, 1.0, record_rows=3)


class TestNames(unittest.TestCase):
    def test_an_option_cannot_be_a_field(self):
        for option in ("dt", "duration", "tags", "inputs", "config", "kind", "after", "on_fail"):
            with self.assertRaises(IllegalArgument) as caught:
                forge(type("Bad", (System,), {"__annotations__": {option: float}, option: field(default=1.0)}))
            self.assertIn(option, str(caught.exception))

    def test_a_field_may_be_named_name(self):
        @forge
        class Named(System):
            v: float = field(default=1.0)

        n = Named(name="here")
        pb = n.eval(name="pb")
        self.assertEqual((pb.name, n.name), ("pb", "here"))
        pb()

    def test_an_unknown_keyword_is_refused_naming_it_and_the_verb(self):
        for verb, call in (
            ("solve", lambda: Quad().solve(nope=1.0)),
            ("eval", lambda: Quad().eval(nope=1.0)),
            ("simulate", lambda: Fill().simulate(0.1, 1.0, nope=1.0)),
            ("solve", lambda: Quad().solve(root=True)),
        ):
            with self.assertRaises(IllegalArgument) as caught:
                call()
            said = str(caught.exception)
            self.assertIn(verb, said)
            self.assertTrue("nope" in said or "root" in said, said)
        self.assertFalse(bool(graph.active))

    def test_a_keyword_near_one_it_takes_is_refused_naming_that_one(self):
        for given, near in (("tag", "tags="), ("var", "vars="), ("zero", "zeros="), ("in_put", "inputs=")):
            with self.subTest(given):
                with self.assertRaises(IllegalArgument) as caught:
                    Picks().solve(**{given: "x"})
                self.assertIn(f"did you mean {near}", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            Quad().eval(laod=2.0)  # (a field of it)
        self.assertIn("did you mean load=", str(caught.exception))

    def test_an_option_of_another_verb_is_refused_naming_the_verb_that_takes_it(self):
        with self.assertRaises(IllegalArgument) as caught:
            Leaky().simulate(0.1, 1.0, steady=True)
        self.assertIn("solve", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            Quad().eval(vars="x")
        self.assertIn("solve", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
