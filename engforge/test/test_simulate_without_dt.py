"""simulate() without dt: a transient given no output spacing records a row at its start and at 100
equal intervals to its end (101 rows), and that spacing is the dt its rate hooks are handed. The
values it ends with are those of any spacing (the stepper's march does not depend on the output
times), so an expression that reads a child's end values (``SUM(runs.quality[-1])``) reads the same
number with or without dt. Code that acts at each output time (step code, a laid-out child, a loop
body, a post signal, a post procedure) is given dt; what the post phase writes that a rate reads holds
from its output time on, at any step of the integrator."""

import unittest

import numpy as np

from engforge import Component, System, forge, field, Signal, Slot, Solver, Time
from engforge.problem.drivers import output_times
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Tank(System):
    """dh/dt = q - k h"""

    h: float = field(default=0.0)
    q: float = field(default=2.0)
    k: float = field(default=3.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.k * self.h


@forge
class Site(Component):
    """where the servo runs: its gain, its time constant, how much it counts"""

    g: float = field(default=1.0)
    tau: float = field(default=1.0)
    w: float = field(default=1.0)


@forge
class Servo(System):
    """dx/dt = (g u - x) / tau, u = kp (1 - x); dJ/dt = (1 - x)^2 + rho u^2; quality = w J"""

    site: Site = Slot.define(Site)
    x: float = field(default=0.0)
    J: float = field(default=0.0)
    kp: float = field(default=1.0)
    rho: float = field(default=0.1)
    tune = Solver.declare_var("kp", combos="tune")
    tune.add_var_constraint(0.0, "min", combos="tune")
    tune.add_var_constraint(10.0, "max", combos="tune")
    plant = Time.integrate("x", "dx")
    cost = Time.integrate("J", "dJ")

    @system_property
    def u(self) -> float:
        return self.kp * (1.0 - self.x)

    @system_property
    def dx(self) -> float:
        return (self.site.g * self.u - self.x) / self.site.tau

    @system_property
    def dJ(self) -> float:
        return (1.0 - self.x) ** 2 + self.rho * self.u**2

    @system_property
    def quality(self) -> float:
        return self.site.w * self.J


def sites():
    return [Site(g=0.8, tau=1.0, w=1.0), Site(g=1.5, tau=0.5, w=2.0)]


QUICK = {"options": {"seed": 0, "maxiter": 2, "popsize": 3, "polish": False}}


def clean():
    return (bool(graph.active), list(graph.open_problems)) == (False, [])


class TestRowsWithoutDt(unittest.TestCase):
    def test_a_transient_records_its_start_and_100_equal_intervals(self):
        times = Tank().simulate(duration=1.0)().dataframe["time"]
        self.assertEqual(times.tolist(), output_times(0.0, 1.0, 0.01).tolist())
        self.assertEqual(len(times), 101)

    def test_it_is_the_transient_whose_dt_is_its_duration_over_100_bit_for_bit(self):
        without = Tank().simulate(duration=2.0)().dataframe
        given = Tank().simulate(dt=0.02, duration=2.0)().dataframe
        for col in ("time", "h", "dh"):
            np.testing.assert_array_equal(without[col].to_numpy(), given[col].to_numpy())

    def test_the_intervals_are_those_of_the_march_from_the_clock(self):
        # the second transient marches on from where the first left the system (t = 0.5)
        t = Tank()
        t.simulate(dt=0.1, duration=0.5, revert=False)()
        times = t.simulate(duration=2.0)().dataframe["time"]
        self.assertEqual(times.tolist(), output_times(0.5, 2.5, 0.02).tolist())

    def test_a_given_dt_is_still_checked(self):
        for dt in (0.0, -0.1, float("nan")):
            with self.assertRaises(IllegalArgument):
                Tank().simulate(dt, duration=1.0)()
        with self.assertRaises(IllegalArgument):
            Tank().simulate()  # neither an end time nor a duration

    def test_dt_is_one_positive_time(self):
        # (inputs sweep as lists; dt is no input: a list of spacings is refused, naming one dt)
        for dt in ([0.25, 0.5], (0.25,), np.array([0.25, 0.5]), "0.25"):
            with self.assertRaises(IllegalArgument) as said:
                Tank().simulate(dt=dt, duration=1.0)
            self.assertIn("one positive time", str(said.exception), repr(dt))
            self.assertIn("for dt in", str(said.exception), repr(dt))
        self.assertTrue(clean())

    def test_the_step_limit_is_max_dt_with_dt_adaptive(self):
        with self.assertRaises(IllegalArgument) as said:
            Tank().simulate(duration=1.0, dt=0.25, integrator={"max_step": 0.1})
        self.assertIn('dt="adaptive"', str(said.exception))
        self.assertIn("max_dt=0.1", str(said.exception))
        rows = Tank().simulate(duration=1.0, dt="adaptive", max_dt=0.1)().dataframe  # (followed)
        times = rows["time"].tolist()
        self.assertEqual((times[0], times[-1]), (0.0, 1.0))
        self.assertLessEqual(np.diff(times).max(), 0.1 + 1e-12)
        self.assertTrue(clean())


class TestValuesWithoutDt(unittest.TestCase):
    def test_the_end_value_is_that_of_any_spacing_bit_for_bit(self):
        ends = {
            repr(Tank().simulate(duration=1.0, **kw)().dataframe["h"].iloc[-1])
            for kw in ({}, {"dt": 0.25}, {"dt": 0.001})
        }
        self.assertEqual(len(ends), 1, ends)


class TestASearchOverSimulatesWithoutDt(unittest.TestCase):
    """a search over laid-out simulates given no dt: ``with SYS.search(vars=...,
    obj="SUM(runs.quality[-1])") as pb1: pb1.simulate(site=[...], duration=..., name="runs")``"""

    def search(self, **dt):
        s = Servo(site=Site())
        with s.search(vars="kp", obj="SUM(runs.quality[-1])", config=QUICK) as pb1:
            pb1.simulate(site=sites(), duration=1.0, name="runs", **dt)
        return s, pb1

    def test_it_runs_and_finds_what_the_same_search_with_any_dt_finds(self):
        s, pb1 = self.search()
        self.assertTrue(clean())
        (runs,) = pb1.result.cases[0].children  # at the answer: a case per site
        self.assertEqual([len(case.rows) for case in runs.cases], [101, 101])
        for dt in (0.01, 0.5):
            other, _ = self.search(dt=dt)
            self.assertEqual(s.kp, other.kp)  # bit for bit: the end values do not depend on dt


@forge
class Watched(Tank):
    """its step code (selected by combos="watch") reads the state at each output time"""

    seen: float = field(default=0.0)

    @Solver.procedure(mode="each", combos="watch")
    def watch(self):
        self.seen = self.h


@forge
class Held(System):
    """dh/dt = 1 - u, and u = h at each output time (a post signal): h held every dt"""

    h: float = field(default=0.0)
    u: float = field(default=0.0)
    fill = Time.integrate("h", "dh")
    hold = Signal.define("u", "h", mode="post")

    @system_property
    def dh(self) -> float:
        return 1.0 - self.u


@forge
class HeldByPost(System):
    """the same hold, by a post procedure"""

    h: float = field(default=0.0)
    u: float = field(default=0.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return 1.0 - self.u

    @Solver.procedure(mode="post")
    def hold(self):
        self.u = self.h


@forge
class Copied(Tank):
    """a post signal copies h into a field no rate reads"""

    copy: float = field(default=0.0)
    keep = Signal.define("copy", "h", mode="post")


@forge
class Fed(Tank):
    """a signal of both phases copies h into a field no rate reads (at every rate evaluation too)"""

    copy: float = field(default=0.0)
    feed = Signal.define("copy", "h", mode="both")


class TestThePostPhaseAtEachOutputTime(unittest.TestCase):
    """a post signal or a post procedure runs at each output time: what it writes that a rate reads
    holds from that output time on (the march goes on from there, as after step code); what no rate
    reads leaves the march as it is"""

    def test_a_post_write_a_rate_reads_holds_from_its_output_time_whatever_the_integrator(self):
        want = [1.0 - 0.75**k for k in range(5)]  # (h at each output time: h + (1 - h) dt, dt 0.25)
        methods = (None, "RK23", {"method": "DOP853", "rtol": 1e-9, "atol": 1e-12})
        for cls in (Held, HeldByPost):
            for integrator in methods:
                rows = cls().simulate(duration=1.0, dt=0.25, integrator=integrator)().dataframe
                np.testing.assert_allclose(rows["h"], want, atol=1e-9, err_msg=f"{cls.__name__} {integrator}")
                np.testing.assert_allclose(rows["u"], want, atol=1e-9, err_msg=f"{cls.__name__} {integrator}")
        self.assertTrue(clean())

    def test_a_post_write_no_rate_reads_leaves_the_march_as_it_is_bit_for_bit(self):
        for dt in (0.25, 0.01):
            plain = Tank().simulate(duration=1.0, dt=dt)().dataframe["h"].to_numpy()
            copied = Copied().simulate(duration=1.0, dt=dt)().dataframe
            np.testing.assert_array_equal(copied["h"].to_numpy(), plain)
            np.testing.assert_array_equal(copied["copy"].to_numpy(), plain)
        self.assertTrue(clean())


class TestDtWhereCodeRunsAtEachOutputTime(unittest.TestCase):
    """code that runs at each output time (step code, a laid-out child, a loop body, a post signal, a
    post procedure) runs as often as the output times are spaced: such a simulate is given dt, the
    spacing"""

    def refused(self, run):
        with self.assertRaises(IllegalArgument) as said:
            run()
        text = str(said.exception)
        self.assertIn("dt=", text)
        self.assertIn("how often", text)
        self.assertTrue(clean())
        return text

    def test_step_code_a_laid_out_child_or_a_loop_body_needs_dt(self):
        self.assertIn("step code", self.refused(lambda: Watched().simulate(duration=1.0, combos="watch")()))

        def laid():
            t = Tank()
            with t.simulate(duration=1.0) as sim:
                sim.eval(name="look")

        self.assertIn("children", self.refused(laid))

        def stepped():
            t = Tank()
            with t.simulate(duration=1.0) as sim:
                while sim.next():
                    pass

        self.assertIn("loop body", self.refused(stepped))

    def test_a_post_signal_or_a_post_procedure_needs_dt(self):
        self.assertIn("post signals (hold)", self.refused(lambda: Held().simulate(duration=1.0)()))
        self.assertIn("post procedures (hold)", self.refused(lambda: HeldByPost().simulate(duration=1.0)()))
        self.assertIn("post signals (keep)", self.refused(lambda: Copied().simulate(duration=1.0)()))
        rows = Held().simulate(duration=1.0, dt=0.25)().dataframe  # (followed: its spacing)
        self.assertEqual(rows["time"].tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_given_dt_they_run_at_that_spacing(self):
        w = Watched()
        rows = w.simulate(duration=1.0, dt=0.25, combos="watch")().dataframe
        self.assertEqual(rows["time"].tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])
        np.testing.assert_array_equal(rows["seen"].to_numpy(), rows["h"].to_numpy())
        t = Tank()
        times = []
        with t.simulate(duration=1.0, dt=0.5) as sim:
            while sim.next():
                times.append(t.time)
        self.assertEqual(times, [0.0, 0.5, 1.0])
        self.assertTrue(clean())

    def test_elsewhere_a_simulate_without_dt_keeps_its_hundred_intervals(self):
        # (no code at its output times: its own step code not selected, run in a loop body, laid out;
        # a signal of both phases, which runs at every rate evaluation)
        self.assertEqual(len(Watched().simulate(duration=1.0)().dataframe), 101)
        self.assertEqual(len(Fed().simulate(duration=1.0)().dataframe), 101)
        s = Servo(site=Site())
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])", config={"options": {"maxiter": 1}}) as proc:
            while proc.next():
                s.simulate(duration=0.5, name="runs")()
        self.assertEqual(len(proc.result.cases[-1].children[0].cases[0].rows), 101)
        self.assertTrue(clean())


def tearDownModule():
    for cls in (Tank, Site, Servo, Watched, Held, HeldByPost, Copied, Fed):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
