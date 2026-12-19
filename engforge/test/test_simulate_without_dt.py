"""simulate() without dt: a transient given no output spacing records a row at its start and at 100
equal intervals to its end (101 rows), and that spacing is the dt its rate hooks are handed. The
values it ends with are those of any spacing (the stepper's march does not depend on the output
times), so an expression that reads a child's end values (``SUM(runs.quality)``) reads the same
number with or without dt."""

import unittest
from unittest import mock

import numpy as np

from engforge import Component, System, forge, field, Slot, Solver, Time
from engforge._testing_components import DynamicComponent, DynamicSystem
from engforge.dynamics import DynamicsMixin
from engforge.problem_context import IllegalArgument, ProblemExec, output_times
from engforge.problem_graph import graph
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
    return (ProblemExec.cls_is_active(), list(graph.open_problems)) == (False, [])


class TestRowsWithoutDt(unittest.TestCase):
    def test_a_transient_records_its_start_and_100_equal_intervals(self):
        times = Tank().simulate(endtime=1.0)().dataframe["time"]
        self.assertEqual(times.tolist(), output_times(0.0, 1.0, 0.01).tolist())
        self.assertEqual(len(times), 101)

    def test_it_is_the_transient_whose_dt_is_its_duration_over_100_bit_for_bit(self):
        without = Tank().simulate(time=2.0)().dataframe
        given = Tank().simulate(dt=0.02, time=2.0)().dataframe
        for col in ("time", "h", "dh"):
            np.testing.assert_array_equal(without[col].to_numpy(), given[col].to_numpy())

    def test_the_intervals_are_those_of_the_march_from_the_clock(self):
        # the second transient marches on from where the first left the system (t = 0.5)
        t = Tank()
        t.simulate(dt=0.1, time=0.5, revert=False)()
        times = t.simulate(endtime=2.5)().dataframe["time"]
        self.assertEqual(times.tolist(), output_times(0.5, 2.5, 0.02).tolist())

    def test_a_given_dt_is_still_checked(self):
        for dt in (0.0, -0.1, float("nan")):
            with self.assertRaises(IllegalArgument):
                Tank().simulate(dt, time=1.0)()
        with self.assertRaises(IllegalArgument):
            Tank().simulate()  # neither an end time nor a duration


class TestValuesWithoutDt(unittest.TestCase):
    def test_the_end_value_is_that_of_any_spacing_bit_for_bit(self):
        ends = {
            repr(Tank().simulate(time=1.0, **kw)().dataframe["h"].iloc[-1])
            for kw in ({}, {"dt": 0.25}, {"dt": 0.001})
        }
        self.assertEqual(len(ends), 1, ends)

    def test_the_rate_hooks_are_handed_the_spacing(self):
        seen = []
        step = DynamicsMixin.step

        def spy(self, t, dt, X, U=None, set_Y=False):
            seen.append(dt)
            return step(self, t, dt, X, U, set_Y=set_Y)

        with mock.patch.object(DynamicsMixin, "step", spy):
            df = DynamicSystem(comp=DynamicComponent(), x=1.0, Force=5.0).simulate(
                time=2.0, run_solver=False
            )().dataframe
        self.assertEqual(len(df), 101)
        self.assertEqual(set(seen), {0.02})


class TestASearchOverSimulatesWithoutDt(unittest.TestCase):
    """Kevin's spelling (12-16): ``with SYS.search(vars=..., obj="SUM(runs.quality)") as pb1:
    pb1.simulate(site=[...], time=..., name="runs")``"""

    def search(self, **dt):
        s = Servo(site=Site())
        with s.search(vars="kp", obj="SUM(runs.quality)", config=QUICK) as pb1:
            pb1.simulate(site=sites(), time=1.0, name="runs", **dt)
        return s, pb1

    def test_it_runs_and_finds_what_the_same_search_with_any_dt_finds(self):
        s, pb1 = self.search()
        self.assertTrue(clean())
        (runs,) = pb1.result.cases[0].children  # at the answer: a case per site
        self.assertEqual([len(case.rows) for case in runs.cases], [101, 101])
        for dt in (0.01, 0.5):
            other, _ = self.search(dt=dt)
            self.assertEqual(s.kp, other.kp)  # bit for bit: the end values do not depend on dt


def tearDownModule():
    for cls in (Tank, Site, Servo):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
