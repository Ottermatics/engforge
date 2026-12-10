"""S4: time. The simulation determines time and writes it into each row; the graph keeps the time a
kept transient left its objects at, and that time is kept or put back with the state (option B of
the 12-04 plan, section 8); a simulate is the engine's loop over its output times, one row each."""

import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from engforge import System, forge, field, Slot, Solver, Time
from engforge import configuration
from engforge.problem_context import ProblemExec, IllegalArgument
from engforge.problem_graph import graph
from engforge.properties import system_property


@forge
class Basin(System):
    """dh/dt = q - k h"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    k: float = field(default=1.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.k * self.h


@forge
class Shelf(System):
    basin: Basin = Slot.define(Basin)


class TestKeptLegsInACandidate(unittest.TestCase):
    """a solve puts each candidate back with the candidate's change log (scope_open, then
    scope_close with revert): the time that transients inside the candidate kept goes back with its
    fields. (A solve also reads its start values outside the candidates: that read goes through
    the evaluation in step I1.)"""

    def test_each_candidate_starts_at_the_time_the_problem_started(self):
        # the plan's measurement: the time the legs kept was not put back with the candidate's
        # fields, so the second candidate's first leg was refused (or, with durations, started late)
        b = Basin()
        ends = []
        with ProblemExec(b, {}) as pb:
            for q in (1.0, 2.0, 3.0):
                entries = configuration.scope_open(pb)
                try:
                    b.q = q
                    b.simulate(dt=0.1, endtime=0.5, revert=False)()
                    b.simulate(dt=0.1, endtime=1.0, revert=False)()
                    ends.append((b.time, b.h))
                finally:
                    configuration.scope_close(entries, revert=True)
                self.assertEqual((b.time, b.h, b.q), (0, 0.0, 1.0))
        for q, (t, h) in zip((1.0, 2.0, 3.0), ends):
            self.assertEqual(t, 1.0)
            self.assertAlmostEqual(h, q * (1 - math.exp(-1.0)), places=6)


class TestOutputTimes(unittest.TestCase):
    def test_one_row_per_output_time(self):
        res = Basin().simulate(dt=0.1, endtime=1.0)()
        times = res.dataframe["time"].tolist()
        expected = np.minimum(0.1 * np.arange(11), 1.0).tolist()
        self.assertEqual(times, expected)  # 11 rows, at exactly those times (today 512 rows)

    def test_the_states_at_the_output_times_are_scipy_s(self):
        b = Basin(q=2.0, k=3.0)
        h = b.simulate(dt=0.1, endtime=1.0)().dataframe["h"].to_numpy()
        t_eval = np.minimum(0.1 * np.arange(11), 1.0)
        ref = solve_ivp(lambda t, y: 2.0 - 3.0 * y, [0.0, 1.0], [0.0], t_eval=t_eval, max_step=0.01)
        np.testing.assert_array_equal(h, ref.y[0])  # bit for bit

    def test_an_output_spacing_above_the_step_bound_is_kept(self):
        # dt is the output spacing; max_step_dt bounds the integrator's step (today dt was clamped
        # to it, so dt=0.2 recorded every 0.01)
        res = Basin().simulate(dt=0.2, endtime=1.0)()
        self.assertEqual(len(res.dataframe), 6)

    def test_the_system_is_left_at_the_end_time(self):
        b = Basin()
        b.simulate(dt=0.1, endtime=1.0, revert=False)()
        self.assertEqual(b.time, 1.0)
        self.assertAlmostEqual(b.h, 1 - math.exp(-1.0), places=6)


class TestKeptTime(unittest.TestCase):
    def test_a_duration_marches_from_the_clock(self):
        b = Basin()
        b.simulate(dt=0.1, time=0.5, revert=False)()
        b.simulate(dt=0.1, time=0.5, revert=False)()
        self.assertEqual(b.time, 1.0)
        self.assertAlmostEqual(b.h, 1 - math.exp(-1.0), places=6)
        with self.assertRaises(IllegalArgument):
            b.simulate(dt=0.1, time=0.5, endtime=2.0)()  # one or the other

    def test_a_held_system_reads_the_time_its_holder_left_it_at(self):
        # today a held system read 0 after its holder's kept transient
        s = Shelf(basin=Basin())
        s.simulate(dt=0.1, endtime=1.0, revert=False)()
        self.assertEqual((s.time, s.basin.time), (1.0, 1.0))
        res = s.basin.simulate(dt=0.1, endtime=2.0)()  # it goes on from there
        self.assertEqual(res.dataframe["time"].iloc[0], 1.0)

    def test_a_carrying_sweep_goes_on_from_the_time_each_point_ended(self):
        b = Basin()
        res = b.simulate(dt=0.1, time=1.0, q=[1.0, 1.0], carry=True)()
        self.assertEqual([c.dataframe["time"].iloc[0] for c in res.cases], [0.0, 1.0])
        self.assertAlmostEqual(res.cases[1].dataframe["h"].iloc[-1], 1 - math.exp(-2.0), places=6)
        self.assertEqual((b.h, b.time), (0.0, 0))  # the sweep put everything back

    def test_a_block_that_puts_back_puts_the_time_back(self):
        s = Shelf(basin=Basin())
        with ProblemExec(s, {}):
            s.simulate(dt=0.1, endtime=1.0, revert=False)()
            self.assertEqual(s.basin.time, 1.0)
        self.assertEqual((s.time, s.basin.time, s.basin.h), (0, 0, 0.0))

    def test_a_block_that_keeps_hands_the_time_on(self):
        s = Shelf(basin=Basin())
        with ProblemExec(s, {}, revert=False):
            with ProblemExec(s, {}, revert=False):
                s.simulate(dt=0.1, endtime=1.0, revert=False)()
        self.assertEqual((s.time, s.basin.time), (1.0, 1.0))



@forge
class PreRig(System):
    """a pre procedure that marches the held basin on and keeps it: a second pass marches further"""

    basin: Basin = Slot.define(Basin)
    seen: float = field(default=0.0)

    @Solver.procedure
    def leg(self):
        self.basin.simulate(dt=0.1, time=0.5, revert=False)()
        self.seen = self.basin.h


@forge
class Decay(System):
    """dh/dt = -h; a procedure sets h = h0 and runs two kept legs of 0.5: h(1) = 1 gives h0 = e"""

    h: float = field(default=1.0)
    h0: float = field(default=1.0)
    h_end: float = field(default=0.0)
    fall = Time.integrate("h", "dh")
    start = Solver.declare_var("h0", combos="fit")
    start.add_var_constraint(0.1, "min", combos="fit")
    hit = Solver.con_eq("miss", 0.0, combos="fit")

    @system_property
    def dh(self) -> float:
        return -self.h

    @system_property
    def miss(self) -> float:
        return self.h_end - 1.0

    @Solver.procedure(combos="fit")
    def two_legs(self):
        self.h = self.h0
        self.simulate(dt=0.1, time=0.5, revert=False)()
        self.simulate(dt=0.1, time=0.5, revert=False)()
        self.h_end = self.h


@forge
class Breaks(System):
    """dh/dt = 1 - h; its procedure raises once the march passes t = 0.45"""

    h: float = field(default=0.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return 1.0 - self.h

    @Solver.procedure
    def watch(self):
        if self.time > 0.45:
            raise ValueError("past 0.45")


class TestTimeInTheSettleCheck(unittest.TestCase):
    """the second review: the kept time's change-log entry crashed the settle check (TypeError)"""

    def test_a_pre_procedure_that_marches_further_each_pass_does_not_settle(self):
        rig = PreRig()
        with self.assertRaises(IllegalArgument) as ctx:
            rig.eval()()
        self.assertIn("settle", str(ctx.exception))
        self.assertEqual((rig.basin.h, rig.basin.time, rig.seen), (0.0, 0, 0.0))

    def test_kept_legs_in_a_procedure_reach_the_solver(self):
        # the fields decide whether a pass settles: two passes give the same h here. Every
        # candidate starts at one time (its change log puts the time back), but not at the time the
        # solve started: the passes before the candidates (the entry and its settle check) march on
        # too. Step code (I1) runs once per candidate.
        d = Decay()
        out = d.solve(combos="fit")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(d.h0, math.e, places=5)


class TestSetTime(unittest.TestCase):
    """the second review: a problem whose time was set (set_time) kept that time for its whole
    life, and a block inside it that put back switched it off"""

    def test_kept_legs_in_a_block_whose_time_was_set_go_on(self):
        b = Basin()
        with ProblemExec(b, {}) as pb:
            pb.set_time(5.0, 0.1)
            first = b.simulate(dt=0.1, endtime=5.5, revert=False)().dataframe["time"].iloc[0]
            self.assertEqual((first, b.time), (5.0, 5.5))
            second = b.simulate(dt=0.1, endtime=6.0, revert=False)().dataframe["time"].iloc[0]
            self.assertEqual((second, b.time), (5.5, 6.0))
            self.assertAlmostEqual(b.h, 1 - math.exp(-1.0), places=6)
        self.assertEqual((b.h, b.time), (0.0, 0))

    def test_a_block_inside_leaves_the_time_its_problem_set(self):
        b = Basin()
        with ProblemExec(b, {}) as pb:
            pb.set_time(5.0, 0.1)
            with ProblemExec(b, {}, level_name="sub"):
                self.assertEqual(b.time, 5.0)
            self.assertEqual(b.time, 5.0)
            with ProblemExec(b, {}, level_name="kept", revert=False):
                pass
            self.assertEqual(b.time, 5.0)
            res = b.simulate(dt=0.1, time=0.5)()
            self.assertEqual(res.dataframe["time"].iloc[0], 5.0)


class TestFailedMarch(unittest.TestCase):
    def test_a_failed_march_that_keeps_its_state_keeps_its_time(self):
        # the second review: the state of the failure was kept and the time stayed at the start
        b = Breaks()
        b.simulate(dt=0.1, time=1.0, revert=False, exit_on_failure=False, fail_revert=False)()
        self.assertGreater(b.time, 0.45)
        self.assertLess(b.time, 0.6)
        self.assertAlmostEqual(b.h, 1 - math.exp(-b.time), places=3)

    def test_a_failed_march_that_puts_back_puts_the_time_back(self):
        b = Breaks()
        b.simulate(dt=0.1, time=1.0, revert=False, exit_on_failure=False)()
        self.assertEqual((b.h, b.time), (0.0, 0))


class TestMarchMessages(unittest.TestCase):
    def test_a_carried_sweep_with_an_end_time_is_told_to_give_a_duration(self):
        with self.assertRaises(IllegalArgument) as ctx:
            Basin().simulate(dt=0.1, endtime=1.0, q=[1.0, 1.0], carry=True)()
        self.assertIn("time=", str(ctx.exception))
        self.assertIn("carr", str(ctx.exception))

    def test_a_duration_that_is_not_positive_is_named(self):
        for span in (0.0, -0.5):
            with self.assertRaises(IllegalArgument) as ctx:
                Basin().simulate(dt=0.1, time=span)()
            self.assertIn("duration", str(ctx.exception))


class TestTimeAsAField(unittest.TestCase):
    """the verification round: the time is put back like a field in every path"""

    def test_a_block_open_when_an_outer_log_is_put_back_learns_the_time_too(self):
        b = Basin()
        with ProblemExec(b, {}, revert=False):
            b.simulate(dt=0.1, time=0.5, revert=False)()
            kept = (b.time, b.h)
            with ProblemExec(b, {}, level_name="inner") as px:
                px.revert_to_start()  # the outer's log put back while the inner's is open
                self.assertEqual((b.time, b.h), (0, 0.0))
                px.exit_and_revert()  # the inner puts back to where it started
            self.assertEqual((b.time, b.h), kept)

    def test_a_problem_not_open_refuses_set_time(self):
        pb = ProblemExec(Basin(), {}, level_name="never")
        with self.assertRaises(IllegalArgument) as ctx:
            pb.set_time(7.0, 0.1)
        self.assertIn("not open", str(ctx.exception))

    def test_a_row_outside_a_march_records_the_time_the_system_reads(self):
        b = Basin()
        with ProblemExec(b, {"dxdt": True}) as pb:
            pb.set_time(5.0, 0.1)
            with ProblemExec(b, {}, level_name="sub") as sub:
                sub.set_time(7.0, 0.1)
            self.assertEqual(b.time, 5.0)
            pb.save_data(force=True)
            self.assertEqual(pb.result.dataframe["time"].iloc[-1], 5.0)

    def test_a_step_or_a_duration_that_cannot_march_is_named(self):
        for kw, word in (
            (dict(dt=0.0, time=1.0), "dt"),
            (dict(dt=-0.1, time=1.0), "dt"),
            (dict(dt=float("nan"), time=1.0), "dt"),
            (dict(dt=0.1, time=float("inf")), "duration"),
            (dict(dt=0.1, endtime=float("inf")), "endtime"),
        ):
            with self.assertRaises(IllegalArgument, msg=str(kw)) as ctx:
                Basin().simulate(**kw)()
            self.assertIn(word, str(ctx.exception))

    def test_a_pre_procedure_that_keeps_a_transient_is_named_when_it_does_not_settle(self):
        with self.assertRaises(IllegalArgument) as ctx:
            PreRig().eval()()
        self.assertIn("kept transient", str(ctx.exception))


def tearDownModule():
    for cls in (Basin, Shelf, PreRig, Decay, Breaks):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
