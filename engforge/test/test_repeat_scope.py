"""The repeat scope. A problem is stepped in its own `with` block: ``while proc.next():`` steps it to its next step and
returns the step, and the body runs there, with the problem open at the step's state; None when it has
none left. There is no `tell`: a problem the body runs is a result of the step, labelled with `name=`,
and the declarations read it by that label (any number of them); a value computed in Python is
written to a field the declarations name. Leaving the loop while the problem is at a step (`break`,
`return`) is an error, raised when the block ends, after what the step and the problem changed is
put back; `proc.stop()` stops early. Each misuse is refused, naming the fix."""

import gc
import math
import unittest
import warnings

from engforge import Component, System, forge, field, Slot, Solver, Time
from engforge.problem import IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Site(Component):
    """where the plant runs: its gain, and how much it counts"""

    g: float = field(default=1.0)
    w: float = field(default=1.0)


@forge
class Lg(System):
    """dx/dt = g u - x, u = kp (r - x) + kf r; dJ/dt = (r - x)^2 + rho u^2; quality = w J"""

    site: Site = Slot.define(Site)
    x: float = field(default=0.0)
    J: float = field(default=0.0)
    r: float = field(default=1.0)
    kp: float = field(default=1.0)
    kf: float = field(default=0.0)
    rho: float = field(default=0.1)
    total: float = field(default=0.0)  # a value the loop body computes in Python
    kpv = Solver.declare_var("kp", combos="tune")
    kpv.add_var_constraint(0.0, "min", combos="tune")
    kpv.add_var_constraint(10.0, "max", combos="tune")
    kfv = Solver.declare_var("kf", combos="tune")
    kfv.add_var_constraint(-5.0, "min", combos="tune")
    kfv.add_var_constraint(5.0, "max", combos="tune")
    plant = Time.integrate("x", "dx")
    cost = Time.integrate("J", "dJ")

    @system_property
    def u(self) -> float:
        return self.kp * (self.r - self.x) + self.kf * self.r

    @system_property
    def dx(self) -> float:
        return self.site.g * self.u - self.x

    @system_property
    def dJ(self) -> float:
        return (self.r - self.x) ** 2 + self.rho * self.u**2

    @system_property
    def quality(self) -> float:
        return self.site.w * self.J


@forge
class Basin(System):
    """dh/dt = q - h; miss is what the loop body computes"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    miss: float = field(default=0.0)
    fill = Time.integrate("h", "dh")
    qv = Solver.declare_var("q", combos="fit")
    qv.add_var_constraint(0.0, "min", combos="fit")
    qv.add_var_constraint(5.0, "max", combos="fit")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class Trap(System):
    """q = (d - c)^2: the answer reads c"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt")
    dv.add_var_constraint(-10.0, "min", combos="opt")
    dv.add_var_constraint(10.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return (self.d - self.c) ** 2


def sites():
    return [Site(g=0.8, w=1.0), Site(g=1.5, w=2.0)]


def miss_of(b):
    return (b.simulate(dt=0.1, duration=1.0)().dataframe["h"].iloc[-1] - 0.5) ** 2


def clean():
    return (bool(graph.active), list(graph.open_problems), dict(graph.membership)) == (False, [], {})


def laid_out(s, obj="SUM(runs.quality[-1])"):
    """the form that needs no loop: the children laid out in the block run at every step"""
    with s.solve(vars="kp", obj=obj) as pb:
        for site in sites():
            pb.simulate(site=site, duration=0.5, dt=0.1, name="runs")
    return pb


class TestNext(unittest.TestCase):
    def test_next_steps_the_problem_and_the_body_runs_at_each_step(self):
        s = Lg(site=Site())
        seen = []
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
            while proc.next():
                seen.append(s.kp)
                for site in sites():
                    s.simulate(site=site, duration=0.5, dt=0.1, name="runs")()
        self.assertGreater(len(seen), 3)
        self.assertTrue(proc.result["output"][0]["success"])
        self.assertTrue(clean())

    def test_the_loop_and_the_laid_out_children_give_the_same_answer_bit_for_bit(self):
        laid = Lg(site=Site())
        laid_out(laid)
        looped = Lg(site=Site())
        with looped.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
            while proc.next():
                for site in sites():
                    looped.simulate(site=site, duration=0.5, dt=0.1, name="runs")()
        self.assertEqual(looped.kp, laid.kp)
        self.assertTrue(clean())

    def test_a_value_computed_in_python_is_written_to_a_field_the_objective_names(self):
        laid = Lg(site=Site())
        laid_out(laid)
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="total") as proc:
            while proc.next():
                ends = [
                    s.simulate(site=site, duration=0.5, dt=0.1)().dataframe["quality"].iloc[-1]
                    for site in sites()
                ]
                s.total = ends[0] + ends[1]
        self.assertEqual(s.kp, laid.kp)
        self.assertGreater(s.total, 0.0)  # the answer's step is kept
        self.assertTrue(clean())

    def test_several_objectives_read_by_name(self):
        # what tell could not give: two named values, each its own objective (a weighted sum)
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(slow.quality[-1]), SUM(fast.quality[-1])") as proc:
            while proc.next():
                s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="slow")()
                s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name="fast")()
        laid = Lg(site=Site())
        laid_out(laid)
        self.assertAlmostEqual(s.kp, laid.kp, places=4)
        self.assertEqual(set(proc.result["output"][0]["Yobj"]), {"SUM(slow.quality[-1])", "SUM(fast.quality[-1])"})

    def test_final_is_true_where_the_problem_records_the_state(self):
        b = Basin()
        finals = []
        with b.solve(vars="q", obj="miss") as proc:
            while proc.next():
                finals.append(proc.final)
                b.miss = miss_of(b)
        self.assertEqual(finals[-1], True)
        self.assertEqual(finals.count(True), 1)
        self.assertAlmostEqual(b.q, 0.5 / (1 - math.exp(-1.0)), places=4)
        with b.eval(q=[1.0, 2.0]) as proc:
            points = []
            while proc.next():
                points.append(proc.final)
        self.assertEqual(points, [True, True])
        with b.simulate(dt=0.25, duration=1.0) as proc:
            times = []
            while proc.next():
                times.append((b.time, proc.final))
        self.assertEqual(times, [(t, True) for t in (0.0, 0.25, 0.5, 0.75, 1.0)])
        self.assertTrue(clean())

    def test_final_is_read_at_a_step(self):
        b = Basin()
        with b.eval(q=[1.0]) as proc:
            with self.assertRaises(IllegalArgument):
                proc.final
            while proc.next():
                pass
            with self.assertRaises(IllegalArgument):
                proc.final
        self.assertTrue(clean())

    def test_a_body_that_writes_restarts_the_march_there(self):
        # q steps from 1 to 0 at t = 0.5: h rises to 1 - e^-0.5, then decays from there
        b = Basin()
        with b.simulate(dt=0.25, duration=1.0, revert=False) as proc:
            while proc.next():
                if b.time == 0.5:
                    b.q = 0.0
        self.assertAlmostEqual(b.h, (1 - math.exp(-0.5)) * math.exp(-0.5), places=5)


class TestOnlyInItsBlock(unittest.TestCase):
    def test_next_with_no_with_block_is_refused(self):
        b = Basin()
        proc = b.solve(vars="q", obj="miss")
        with self.assertRaises(IllegalArgument) as said:
            proc.next()
        self.assertIn("with", str(said.exception))
        self.assertTrue(clean())

    def test_next_after_its_block_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0]) as proc:
            pass
        with self.assertRaises(IllegalArgument):
            proc.next()
        self.assertTrue(clean())

    def test_next_on_a_child_is_refused(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="SUM(sub.miss)") as pb:
                with pb.eval(name="sub") as sub:
                    sub.next()
        self.assertIn("child", str(said.exception))
        self.assertTrue(clean())

    def test_a_second_loop_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0, 2.0]) as proc:
            while proc.next():
                pass
            with self.assertRaises(IllegalArgument):
                proc.next()
        self.assertTrue(clean())

    def test_next_after_a_call_ran_the_points_is_refused(self):
        b = Basin()
        with b.eval(q=[2.0]) as proc:
            proc()
            with self.assertRaises(IllegalArgument) as said:
                proc.next()
        self.assertIn("proc()", str(said.exception))
        self.assertTrue(clean())

    def test_an_error_caught_in_the_block_after_leaving_the_loop_is_a_loop_left_early(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.eval(q=[2.0, 3.0]) as proc:
                try:
                    while proc.next():
                        raise KeyError("in the body")
                except KeyError:
                    pass
        self.assertIn("error caught in the block", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_while_proc_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0]) as proc:
            with self.assertRaises(IllegalArgument) as said:
                while proc:
                    break
        self.assertIn("next()", str(said.exception))
        self.assertTrue(clean())

    def test_a_problem_is_no_iterator(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(IllegalArgument) as said:  # (naming the loop)
                for step in Basin().eval(q=[1.0]):
                    pass
        self.assertIn("while proc.next():", str(said.exception))
        self.assertTrue(clean())

    def test_next_from_a_generator_is_refused(self):
        def values(b):
            with b.eval(q=[2.0, 3.0]) as proc:
                while proc.next():
                    yield b.q

        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            list(values(b))
        self.assertIn("generator", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())


class TestLeavingTheLoop(unittest.TestCase):
    def test_a_break_is_an_error_raised_when_the_block_ends_after_everything_is_put_back(self):
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="miss") as proc:
                b.h = 0.25  # the block's own write goes back too
                while proc.next():
                    b.miss = 99.0
                    break
        self.assertIn("proc.stop()", str(said.exception))
        self.assertEqual((b.q, b.h, b.miss), (1.0, 0.0, 0.0))
        self.assertIn("left", repr(proc))
        self.assertTrue(clean())

    def test_a_return_out_of_the_block_is_an_error_too(self):
        def first(b):
            with b.eval(q=[2.0, 3.0]) as proc:
                while proc.next():
                    return b.q

        b = Basin()
        with self.assertRaises(IllegalArgument):
            first(b)
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_code_after_a_break_runs_at_the_step_and_goes_back(self):
        b = Basin()
        with self.assertRaises(IllegalArgument):
            with b.eval(q=[2.0, 3.0]) as proc:
                while proc.next():
                    break
                seen = b.q
                b.miss = 5.0
        self.assertEqual(seen, 2.0)
        self.assertEqual((b.q, b.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_an_error_in_the_body_puts_back_and_is_the_error_raised(self):
        b = Basin()
        with self.assertRaises(ZeroDivisionError):
            with b.eval(q=[2.0, 3.0]) as proc:
                while proc.next():
                    b.miss = 7.0
                    1 / 0
        self.assertEqual((b.q, b.miss), (1.0, 0.0))
        self.assertTrue(clean())

    def test_stop_ends_the_problem_at_that_step_and_next_says_false(self):
        b = Basin()
        with b.eval(q=[2.0, 3.0, 4.0], revert=False) as proc:
            seen = []
            while proc.next():
                seen.append(b.q)
                if b.q == 3.0:
                    proc.stop()
        self.assertEqual(seen, [2.0, 3.0])
        self.assertEqual(proc.result.dataframe["q"].tolist(), [2.0, 3.0])  # the points done
        self.assertEqual(b.q, 3.0)  # (an end, as the problem's revert=False says)
        self.assertIn("stopped", repr(proc))
        self.assertTrue(clean())

    def test_stop_then_break_is_no_error(self):
        # (at an eval point, an output time or a solve's answer step, the run ends after
        # that step. At a solve's candidate its answer step is still to come, and a break there
        # leaves the loop: test_stop_and_stepping.TestStop, the break before the answer step)
        b = Basin()
        with b.eval(q=[2.0, 3.0]) as proc:
            while proc.next():
                b.miss = 5.0
                proc.stop()
                break
        self.assertEqual(proc.result.dataframe[["q", "miss"]].values.tolist(), [[2.0, 5.0]])
        self.assertEqual((b.q, b.miss), (1.0, 0.0))
        b = Basin()
        with b.solve(vars="q", obj="miss") as proc:
            while proc.next():
                b.miss = miss_of(b)
                if proc.final:
                    proc.stop()
                    break
        self.assertTrue(proc.result.cases[-1].output["success"])
        self.assertTrue(clean())

    def test_stop_outside_a_step_is_refused(self):
        b = Basin()
        with b.eval(q=[1.0]) as proc:
            with self.assertRaises(IllegalArgument):
                proc.stop()
            while proc.next():
                pass
            with self.assertRaises(IllegalArgument):
                proc.stop()
        self.assertTrue(clean())

    def test_many_stopped_problems_leave_nothing(self):
        for _ in range(30):
            b = Basin()
            with b.solve(vars="q", obj="miss") as proc:
                while proc.next():
                    proc.stop()
        gc.collect()
        self.assertTrue(clean())


class TestResultsByName(unittest.TestCase):
    def test_name_names_the_problem_on_every_verb(self):
        b = Basin(name="basin")
        pb = b.eval(q=[2.0], name="probe")
        self.assertEqual(pb.name, "probe")
        res = pb()
        self.assertEqual(res.name, "probe")
        self.assertEqual(b.name, "basin")

    def test_a_name_that_is_a_value_of_the_system_is_refused(self):
        with self.assertRaises(IllegalArgument) as said:
            Lg(site=Site()).simulate(duration=0.5, dt=0.1, name="quality")
        self.assertIn("quality", str(said.exception))

    def test_a_name_no_problem_of_the_step_gave_is_refused_at_the_read(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
                while proc.next():
                    s.simulate(site=Site(), duration=0.5, dt=0.1)()  # (not named)
        self.assertIn("runs", str(said.exception))
        self.assertIn("name=", str(said.exception))
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())

    def test_a_problem_the_body_runs_on_another_system_is_a_result_of_the_step(self):
        one = Lg(site=Site())
        with one.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
            while proc.next():
                one.simulate(duration=0.5, dt=0.1, name="runs")()
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
            while proc.next():
                Lg(site=Site(), kp=s.kp).simulate(duration=0.5, dt=0.1, name="runs")()
        self.assertEqual(s.kp, one.kp)
        self.assertTrue(clean())

    def test_a_reverting_problem_the_body_runs_is_watched_as_a_child_is(self):
        t = Trap()
        with self.assertRaises(IllegalArgument) as said:
            with t.solve(vars="d", obj="q") as proc:
                while proc.next():
                    t.eval(c=5.0, name="sub")()  # c goes back when it ends: q reads c
        self.assertIn("puts its run back", str(said.exception))
        self.assertTrue(clean())


class TestMisuse(unittest.TestCase):
    def test_a_laid_out_child_called_at_its_parents_step_is_refused(self):
        # its parent runs it at every step: called again there, it would run twice (two results)
        b = Basin()
        with self.assertRaises(IllegalArgument) as said:
            with b.solve(vars="q", obj="SUM(sim.h)") as proc:
                sim = proc.simulate(dt=0.5, duration=1.0, name="sim")
                while proc.next():
                    sim()
        self.assertIn("runs it at each of its steps", str(said.exception))
        self.assertEqual(b.q, 1.0)
        self.assertTrue(clean())

    def test_a_problem_named_with_nothing_to_solve_for_is_refused_naming_obj(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp") as proc:
                while proc.next():
                    pass
        self.assertIn("obj=", str(said.exception))
        self.assertNotIn("tell", str(said.exception))
        self.assertTrue(clean())

    def test_a_reverting_problem_run_in_the_block_before_the_steps_is_refused(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="quality"):
                s.simulate(site=Site(), duration=0.5, dt=0.1)()
        text = str(said.exception)
        self.assertIn("revert=False", text)
        self.assertIn("next()", text)
        self.assertEqual((s.kp, s.J), (1.0, 0.0))
        self.assertTrue(clean())

    def test_a_kept_problem_in_the_block_sets_where_the_steps_start(self):
        b = Basin()
        with b.eval(q=[2.0]) as pb:
            b.simulate(dt=0.1, duration=1.0, revert=False)()
        self.assertAlmostEqual(pb.result.dataframe["h"].iloc[-1], 1 - math.exp(-1.0), places=5)
        self.assertEqual(b.h, 0.0)  # eval puts back what changed
        self.assertTrue(clean())

    def test_a_problem_in_the_block_on_another_system_or_after_the_steps_runs(self):
        b, other = Basin(), Basin()
        with b.eval(q=[2.0]) as proc:
            other.eval(q=[3.0])()  # another system: not this problem's
            while proc.next():
                pass
            after = b.eval(q=[4.0])()  # after the steps: at the end state
        self.assertEqual(after.dataframe["q"].tolist(), [4.0])
        self.assertTrue(clean())

    def test_an_outer_reading_a_nested_problems_own_value_that_its_children_recorded_is_refused(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(inner.quality)") as pb:
                with pb.solve(vars="kf", obj="SUM(runs.quality[-1])", name="inner") as inner:
                    inner.simulate(site=Site(), duration=0.5, dt=0.1, name="runs")
        self.assertIn("runs.quality[-1, inner=-1]", str(said.exception))
        self.assertEqual((s.kp, s.kf), (1.0, 0.0))
        self.assertTrue(clean())

    def test_an_outer_reads_its_nested_problems_children_by_their_label(self):
        direct = Lg(site=Site())
        with direct.solve(vars="kp", obj="SUM(runs.quality[-1])") as pb:
            pb.simulate(duration=0.5, dt=0.1, name="runs")
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as pb:
            with pb.eval(name="inner") as inner:
                inner.simulate(duration=0.5, dt=0.1, name="runs")
        self.assertEqual(s.kp, direct.kp)
        self.assertTrue(clean())

    def test_the_nested_loop_form_is_refused_the_same_way(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(inner.quality)") as outer:
                while outer.next():
                    with s.solve(vars="kf", obj="SUM(runs.quality[-1])", name="inner") as inner:
                        while inner.next():
                            s.simulate(duration=0.5, dt=0.1, name="runs")()
        self.assertIn("runs.quality[-1, inner=-1]", str(said.exception))
        self.assertTrue(clean())


def tearDownModule():
    for cls in (Site, Lg, Basin, Trap):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
