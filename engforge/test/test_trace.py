"""Values given over time to a march: `Trace.input` (a table of times and values, a function of the
clock or of the clock and the system, an expression) writes a field at every time the march reads it;
`Trace.rate` marches a field by a rate. Each form against its closed form, the refusals, what is put
back, and the stops at a table's times."""

import unittest

import numpy as np

from engforge import Component, Signal, Slot, System, Time, Trace, field, forge
from engforge.problem import IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Ramp(System):
    """dx/dt = throttle"""

    x: float = field(default=0.0)
    throttle: float = field(default=0.0)
    label: str = field(default="ramp")
    move = Time.integrate("x", "throttle")


@forge
class Cell(Component):
    """q rises at the rate 1; r has no rate of its own"""

    q: float = field(default=0.0)
    r: float = field(default=0.0)
    rise = Time.integrate("q", "one")

    @system_property
    def one(self) -> float:
        return 1.0


@forge
class TwoSlots(System):
    """two slots, which may hold one cell"""

    b: Cell = Slot.define(Cell)
    c: Cell = Slot.define(Cell)


@forge
class Tank(System):
    """the level drains (dlevel = -level); x fills at the throttle"""

    level: float = field(default=1.0)
    x: float = field(default=0.0)
    throttle: float = field(default=0.0)
    drain = Time.integrate("level", "dlevel")
    fill = Time.integrate("x", "throttle")

    @system_property
    def dlevel(self) -> float:
        return -self.level


@forge
class Metered(Tank):
    """a signal copies the level's reading to flow before every evaluation"""

    flow: float = field(default=0.0)
    meter = Signal.define("flow", "reading")

    @system_property
    def reading(self) -> float:
        return self.level


@forge
class Pool(System):
    """no integrator: a field marches only by a Trace.rate"""

    level: float = field(default=2.0)
    inflow: float = field(default=1.0)


@forge
class Valve(Component):
    opening: float = field(default=0.0)


@forge
class Piped(System):
    """x fills at twice the valve's opening, read through a cached value"""

    x: float = field(default=0.0)
    valve: Valve = Slot.define(Valve)
    move = Time.integrate("x", "doubled")

    @system_property(cache=True)
    def doubled(self) -> float:
        return 2.0 * self.valve.opening


def column(result, name) -> np.ndarray:
    return result.dataframe[name].to_numpy(dtype=float)


class TestTheClock(unittest.TestCase):
    """a Trace.input of the clock alone: its value at every rate evaluation and output time"""

    def check_ramp(self, given):
        res = Ramp().simulate(dt=0.5, duration=2.0, throttle=given)()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "throttle"), 0.5 + 0.1 * t, rtol=0, atol=1e-12)
        np.testing.assert_allclose(column(res, "x"), 0.5 * t + 0.05 * t**2, rtol=0, atol=1e-9)

    def test_a_function_of_the_clock(self):
        self.check_ramp(Trace.input(lambda t: 0.5 + 0.1 * t))

    def test_an_expression_of_the_clock(self):
        self.check_ramp(Trace.input("0.5 + 0.1*time"))

    def test_a_table_is_interpolated_inside_its_times_and_held_outside(self):
        given = Trace.input([0.0, 1.0, 2.0], [0.0, 1.0, 0.0])
        res = Ramp().simulate(dt=0.5, duration=3.0, throttle=given)()
        self.assertEqual(column(res, "time").tolist(), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        np.testing.assert_allclose(column(res, "throttle"), [0, 0.5, 1, 0.5, 0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(column(res, "x"), [0, 0.125, 0.5, 0.875, 1, 1, 1], atol=1e-9)

    def test_a_step_table_holds_each_value_until_the_next_time(self):
        given = Trace.input([0.0, 0.737, 1.519], [1.0, 3.0, -2.0], step=True)
        res = Ramp().simulate(dt="adaptive", duration=2.0, throttle=given)()
        t = column(res, "time")
        rate = np.where(t < 0.737, 1.0, np.where(t < 1.519, 3.0, -2.0))
        np.testing.assert_array_equal(column(res, "throttle"), rate)
        exact = np.where(
            t < 0.737, t, np.where(t < 1.519, 0.737 + 3 * (t - 0.737), 0.737 + 3 * 0.782 - 2 * (t - 1.519))
        )
        np.testing.assert_allclose(column(res, "x"), exact, rtol=0, atol=1e-12)

    def test_the_march_stops_at_the_table_times(self):
        # each table time inside the march is a step's end: a step never spans a corner or a jump
        seen = []
        given = Trace.input([0.0, 0.737, 1.519], [1.0, 3.0, -2.0], step=True)

        @forge
        class Logged(Ramp):
            """marches x at a rate that notes the time and the throttle it is read at"""

            move = Time.integrate("x", "logged")

            @system_property
            def logged(self) -> float:
                seen.append((self.time, self.throttle))
                return self.throttle

        Logged().simulate(dt="adaptive", duration=2.0, throttle=given)()
        for corner, before, after in ((0.737, 1.0, 3.0), (1.519, 3.0, -2.0)):
            at = [v for t, v in seen if abs(t - corner) < 1e-12]
            self.assertIn(before, at)  # a step ends there, on the value before it
            self.assertIn(after, at)  # and the next one starts there
            # no rate is read on the other side of the corner with the value of this side
            self.assertFalse([t for t, v in seen if t < corner - 1e-12 and v == after])
            self.assertFalse([t for t, v in seen if t > corner + 1e-12 and v == before])

    def test_an_adaptive_march_stays_within_its_tolerance_through_a_table(self):
        times = np.linspace(0.0, 2.0, 9) + 0.0123
        values = np.sin(3.0 * times)
        given = Trace.input(times, values)
        res = Ramp().simulate(dt="adaptive", duration=2.5, throttle=given)()
        t = column(res, "time")
        fine = np.linspace(0.0, 2.5, 250001)
        rate = np.interp(fine, times, values)
        exact = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))])
        np.testing.assert_allclose(column(res, "x"), np.interp(t, fine, exact), rtol=0, atol=1e-6)


class TestTheSystem(unittest.TestCase):
    """a Trace.input that reads the system is a step of the settle"""

    def test_a_function_of_the_clock_and_the_system(self):
        res = Tank().simulate(dt=0.25, duration=2.0, throttle=Trace.input(lambda t, s: 0.2 * s.level))()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "level"), np.exp(-t), rtol=1e-6)
        np.testing.assert_allclose(column(res, "throttle"), 0.2 * np.exp(-t), rtol=1e-6)
        np.testing.assert_allclose(column(res, "x"), 0.2 * (1 - np.exp(-t)), rtol=0, atol=1e-7)

    def test_an_expression_reading_the_system_runs_after_the_signal_that_writes_what_it_reads(self):
        given = Trace.input("0.2*flow + 0.1*time")
        orders = []
        with Metered().simulate(dt=0.5, duration=2.0, throttle=given) as p:
            while p.next():
                order = p._open.plan._pre_pass.order
                orders.append([step[1].signal.name for step in order])
        self.assertEqual(orders[0], ["meter", "throttle=Trace.input"])
        t = column(p.result, "time")
        np.testing.assert_allclose(column(p.result, "flow"), np.exp(-t), rtol=1e-6)
        exact = 0.2 * (1 - np.exp(-t)) + 0.05 * t**2
        np.testing.assert_allclose(column(p.result, "x"), exact, rtol=0, atol=1e-7)


class TestTheConcepts(unittest.TestCase):
    """a Trace.input is a signal of the problem, a Trace.rate one of its integrators"""

    def test_a_trace_input_is_a_signal_node_of_the_map(self):
        M = Metered().simulate(dt=0.5, duration=2.0, throttle=Trace.input("0.2*flow + 0.1*time")).map
        node = M.nodes["throttle=Trace.input"]
        self.assertEqual(node["kind"], "signal")
        self.assertEqual(M.edges["throttle=Trace.input", "throttle"]["kind"], "writes")
        self.assertEqual(M.edges["flow", "throttle=Trace.input"]["kind"], "reads")
        self.assertEqual(M.edges["meter", "throttle=Trace.input"]["kind"], "feeds")
        self.assertLess(M.nodes["meter"]["block"], node["block"])

    def test_a_trace_of_the_clock_alone_is_a_signal_that_reads_nothing_of_the_system(self):
        M = Ramp().simulate(dt=0.5, duration=1.0, throttle=Trace.input("0.5 + 0.1*time")).map
        self.assertEqual(M.nodes["throttle=Trace.input"]["kind"], "signal")
        self.assertEqual(list(M.predecessors("throttle=Trace.input")), [])
        self.assertEqual(list(M.successors("throttle=Trace.input")), ["throttle"])

    def test_a_trace_rate_is_an_integrator_of_the_problem(self):
        from engforge.attr_dynamics import IntegratorInstance

        with Pool(level=2.0).simulate(dt=0.5, duration=1.0, level=Trace.rate("-0.5*level")) as p:
            while p.next():
                integrators = p._open.plan.integrators
        self.assertEqual(list(integrators), ["level"])
        self.assertIsInstance(integrators["level"], IntegratorInstance)
        self.assertEqual(integrators["level"].var, "level")
        self.assertEqual(integrators["level"].class_attr.name, "level=Trace.rate")


class TestLimits(unittest.TestCase):
    """Trace.rate(..., min=, max=): the sides its field is held within (`engforge.limits`)"""

    def test_a_rate_held_at_its_min(self):
        res = Pool(level=2.0).simulate(dt=0.5, duration=4.0, level=Trace.rate("-0.5", min=1.0))()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "level"), np.maximum(2.0 - 0.5 * t, 1.0), rtol=0, atol=1e-9)

    def test_a_rate_held_at_its_max_given_as_a_function_of_the_system(self):
        given = Trace.rate(lambda t: 1.0, max=lambda s, p: s.inflow + 1.5)
        res = Pool(level=2.0, inflow=1.0).simulate(dt=0.25, duration=2.0, level=given)()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "level"), np.minimum(2.0 + t, 2.5), rtol=0, atol=1e-9)

    def test_a_limit_belongs_to_a_rate(self):
        with self.assertRaises(TypeError):
            Trace.input("1.0", min=0.0)

    def test_a_limit_that_names_nothing_is_refused(self):
        for low in ("zero", "2*zero"):
            with self.subTest(low), self.assertRaises(IllegalArgument) as refusal:
                Pool(level=2.0).simulate(dt=0.5, duration=1.0, level=Trace.rate("-0.5", min=low))()
            for text in ("level=", "min", "'zero'", "Pool"):
                self.assertIn(text, str(refusal.exception))
            self.assertFalse(graph.active)

    def test_its_paths_start_from_the_system_that_runs(self):
        """whatever part holds the field"""
        @forge
        class Yard(System):
            brim: float = field(default=1.3)
            cell = Slot.define(Cell)

        try:
            res = Yard().simulate(dt=0.25, duration=2.0, **{"cell.r": Trace.rate("1.0", max="brim")})()
            np.testing.assert_allclose(column(res, "cell.r"), np.minimum(column(res, "time"), 1.3), rtol=0, atol=1e-9)
        finally:
            graph.forget(Yard)


class TestRate(unittest.TestCase):
    """a Trace.rate marches its field with the states, from its value as the march starts"""

    def test_a_rate_by_an_expression(self):
        res = Pool(level=2.0).simulate(dt=0.5, duration=4.0, level=Trace.rate("-0.5*level"))()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "level"), 2.0 * np.exp(-0.5 * t), rtol=1e-7)

    def test_a_rate_by_a_function_of_the_clock_and_the_system(self):
        q_in = lambda t: 1.0
        res = Pool(level=2.0).simulate(
            dt=0.5, duration=4.0, level=Trace.rate(lambda t, s: q_in(t) - 0.1 * s.level)
        )()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "level"), 10.0 - 8.0 * np.exp(-0.1 * t), rtol=1e-7)


class TestRunsAndPoints(unittest.TestCase):
    def test_the_field_is_put_back_after_the_run(self):
        r = Ramp(throttle=0.25)
        r.simulate(dt=0.5, duration=1.0, throttle=Trace.input(lambda t: 2.0 + t))()
        self.assertEqual((r.throttle, r.x), (0.25, 0.0))

    def test_a_run_that_keeps_keeps_the_field_at_its_end(self):
        r = Ramp()
        r.simulate(dt=0.5, duration=1.0, throttle=Trace.input(lambda t: 2.0 + t), revert=False)()
        self.assertEqual(r.throttle, 3.0)
        self.assertAlmostEqual(r.x, 2.5, places=9)

    def test_the_times_are_the_clock_of_a_march_after_another(self):
        r = Ramp()
        first = r.simulate(dt=0.5, duration=1.0)
        first()
        res = r.simulate(dt=0.5, duration=1.0, after=first, throttle=Trace.input([1.0, 2.0], [1.0, 3.0]))()
        self.assertEqual(column(res, "time").tolist(), [1.0, 1.5, 2.0])
        np.testing.assert_allclose(column(res, "throttle"), [1.0, 2.0, 3.0], atol=1e-12)
        np.testing.assert_allclose(column(res, "x"), [0.0, 0.75, 2.0], atol=1e-9)

    def test_a_field_of_a_component_by_its_path_read_through_a_cached_value(self):
        res = Piped().simulate(dt=0.5, duration=2.0, **{"valve.opening": Trace.input(lambda t: t)})()
        t = column(res, "time")
        np.testing.assert_allclose(column(res, "valve.opening"), t, atol=1e-12)
        np.testing.assert_allclose(column(res, "x"), t**2, atol=1e-9)

    def test_a_list_of_two_traces_gives_two_cases(self):
        one, two = Trace.input([0.0, 1.0], [1.0, 1.0]), Trace.input([0.0, 1.0], [2.0, 2.0])
        res = Ramp().simulate(dt=0.5, duration=1.0, throttle=[one, two])()
        self.assertEqual(len(res.cases), 2)
        ends = [case.dataframe["x"].iloc[-1] for case in res.cases]
        np.testing.assert_allclose(ends, [1.0, 2.0], atol=1e-12)


class TestRefusals(unittest.TestCase):
    def test_eval_solve_and_search_refuse_a_trace_naming_simulate(self):
        given = Trace.input(lambda t: t)
        for verb in ("eval", "solve", "search"):
            with self.subTest(verb=verb):
                with self.assertRaises(IllegalArgument) as cm:
                    getattr(Ramp(), verb)(throttle=given)
                self.assertIn("simulate", str(cm.exception))

    def test_a_trace_in_the_rows_of_an_eval_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Ramp().eval(inputs=[{"throttle": Trace.input(lambda t: t)}])
        self.assertIn("simulate", str(cm.exception))

    def test_a_function_of_three_parameters_is_refused_naming_the_two_forms(self):
        with self.assertRaises(IllegalArgument) as cm:
            Trace.input(lambda t, s, k: t)
        self.assertIn("(t)", str(cm.exception))
        self.assertIn("(t, system)", str(cm.exception))

    def test_a_table_whose_times_do_not_increase_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Trace.input([0.0, 2.0, 1.0], [1.0, 2.0, 3.0])
        self.assertIn("increas", str(cm.exception))

    def test_a_table_whose_lengths_differ_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Trace.input([0.0, 1.0], [1.0, 2.0, 3.0])
        self.assertIn("2 times and 3 values", str(cm.exception))

    def test_a_trace_on_a_field_that_is_no_number_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Ramp().simulate(dt=0.5, duration=1.0, label=Trace.input(lambda t: t))
        self.assertIn("number field", str(cm.exception))

    def test_a_trace_on_a_state_the_march_integrates_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Ramp().simulate(dt=0.5, duration=1.0, x=Trace.rate("1.0"))()
        self.assertIn("integrator", str(cm.exception))

    def test_a_rate_on_a_state_is_refused_by_whatever_path_names_it(self):
        for path in ("b.q", "c.q"):
            cell = Cell()
            with self.subTest(path=path):
                with self.assertRaises(IllegalArgument) as cm:
                    TwoSlots(b=cell, c=cell).simulate(dt=0.5, duration=1.0, **{path: Trace.rate("2.0")})()
                self.assertIn("one state, one rate", str(cm.exception))

    def test_two_rates_for_one_field_by_two_paths_are_refused(self):
        cell = Cell()
        rates = {"b.r": Trace.rate("1.0"), "c.r": Trace.rate("2.0")}
        with self.assertRaises(IllegalArgument) as cm:
            TwoSlots(b=cell, c=cell).simulate(dt=0.5, duration=1.0, **rates)()
        self.assertIn("one state, one rate", str(cm.exception))
        two = TwoSlots(b=Cell(), c=Cell())  # (two cells: two fields)
        two.simulate(dt=0.5, duration=1.0, revert=False, **rates)()
        self.assertAlmostEqual(two.b.r, 1.0, places=9)
        self.assertAlmostEqual(two.c.r, 2.0, places=9)

    def test_an_expression_naming_nothing_is_refused(self):
        with self.assertRaises(IllegalArgument) as cm:
            Ramp().simulate(dt=0.5, duration=1.0, throttle=Trace.input("2*nothing"))()
        self.assertIn("nothing", str(cm.exception))

    def test_a_step_is_a_tables(self):
        with self.assertRaises(IllegalArgument) as cm:
            Trace.input(lambda t: t, step=True)
        self.assertIn("table", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
