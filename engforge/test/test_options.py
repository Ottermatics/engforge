"""The options a verb takes: the selection (`combos=`), the unknowns (`vars=`), a steady solve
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


@forge
class Picks(System):
    """x and y, each with its equation; z an unknown with no equation unless `zq` is named"""

    x: float = field(default=1.0)
    y: float = field(default=1.0)
    z: float = field(default=1.0)
    xv = Solver.declare_var("x", combos="xs")
    yv = Solver.declare_var("y", combos="ys")
    xq = Solver.con_eq("rx", 0.0, combos="xs")
    yq = Solver.con_eq("ry", 0.0, combos="ys")
    zv = Solver.declare_var("z", combos="zs", active=False)
    zq = Solver.con_eq("rz", 0.0, combos="zs", active=False)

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
    xv = Solver.declare_var("x")
    xv.add_var_constraint(0.0, "min")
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
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-3.0, "min")
    xv.add_var_constraint(4.0, "max")
    obj = Solver.objective("f")
    fence = Solver.con_ineq("room", 0.0)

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


class TestCombos(unittest.TestCase):
    def test_a_name_selects_a_declaration(self):
        s = Picks()
        res = solved(s.solve(combos="xs,y,yq", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x", "y"})
        self.assertAlmostEqual(res["Xans"]["y"], 3.0, places=6)

    def test_an_exclusion_leaves_out_a_tag_or_a_name(self):
        s = Picks()
        by_tag = solved(s.solve(combos="xs,ys,!ys", revert=True)())
        self.assertEqual(set(by_tag["Xans"]), {"x"})
        by_name = solved(s.solve(combos="xs,ys,!y", revert=True)())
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

        res = solved(Plain().solve(combos="!y,!yq", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x"})

    def test_an_inactive_declaration_is_taken_by_its_full_name_only(self):
        s = Picks()
        tagged = solved(s.solve(combos="xs,zs", revert=True)())
        self.assertEqual(set(tagged["Xans"]), {"x"})  # (its tag does not turn it on)
        pattern = solved(s.solve(combos="xs,z*", revert=True)())
        self.assertEqual(set(pattern["Xans"]), {"x"})
        named = solved(s.solve(combos="xs,z,zq", revert=True)())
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
        self.assertEqual(Copy().eval(combos="!s")().dataframe["b"].iloc[0], 0.0)

    def test_the_removed_selection_options_are_refused_naming_them(self):
        for option in ("ign_combos", "only_combos", "activate", "deactivate", "only_active", "both_match", "slv_vars", "add_vars", "scope", "weights"):
            with self.assertRaises(IllegalArgument) as caught:
                Picks().solve(**{option: "xs"})
            self.assertIn(option, str(caught.exception))


class TestVars(unittest.TestCase):
    def test_a_pattern_names_the_declared_unknowns_it_matches(self):
        res = solved(Picks().solve(vars="*", combos="xs,ys", revert=True)())
        self.assertEqual(set(res["Xans"]), {"x", "y"})  # (z is inactive: a pattern leaves it)

    def test_a_pattern_that_matches_no_declared_unknown_is_refused(self):
        with self.assertRaises(IllegalArgument) as caught:
            Picks().solve(vars="q*", combos="xs")()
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
            Picks().solve(vars={"x": {"min": 0.0}}, combos="xs")()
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

    def test_the_old_failure_options_are_refused(self):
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
        for option in ("dt", "duration", "combos", "inputs", "config", "kind", "after", "on_fail"):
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

    def test_an_option_of_another_verb_is_refused_naming_the_verb_that_takes_it(self):
        with self.assertRaises(IllegalArgument) as caught:
            Leaky().simulate(0.1, 1.0, steady=True)
        self.assertIn("solve", str(caught.exception))
        with self.assertRaises(IllegalArgument) as caught:
            Quad().eval(vars="x")
        self.assertIn("solve", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
