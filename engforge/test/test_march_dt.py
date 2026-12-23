"""How a march advances: `dt`. A float dt records a row every dt and its stepper takes steps of at most
0.01; with no dt the rows are every duration/100. ``dt="adaptive"`` steps by the stepper's tolerances
(rtol 1e-6, atol 1e-9 unless ``integrator=`` gives others) with no limit unless ``max_dt=`` gives one,
and records a row at the start and at each step the stepper accepts, the last at the end; a table's
times still end its steps. ``integrator=`` is the method and the tolerances. Under ``dt="adaptive"`` code
at an output time is refused as early as it is known, naming a float dt; a state-space part is handed
the length of the step the march last accepted."""

import contextlib
import gc
import math
import unittest
import warnings
from unittest import mock

import numpy as np
from scipy.integrate import RK45, Radau

from engforge import Component, Signal, Slot, Solver, System, Time, Trace, field, forge
from engforge.problem import IllegalArgument, drivers
from engforge.problem.drivers import output_times
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.system_reference import Ref


@forge
class Tank(System):
    """dh/dt = q - k h: from h = 0, h(t) = q/k (1 - exp(-k t))"""

    h: float = field(default=0.0)
    q: float = field(default=2.0)
    k: float = field(default=1.0)
    fill = Time.integrate("h", "dh")
    calls = 0

    @system_property
    def dh(self) -> float:
        Tank.calls += 1
        return self.q - self.k * self.h


@forge
class Ramp(System):
    """dx/dt = throttle"""

    x: float = field(default=0.0)
    throttle: float = field(default=0.0)
    move = Time.integrate("x", "throttle")


@forge
class Watched(Tank):
    """its step code (selected by combos="watch") reads the state at each output time"""

    seen: float = field(default=0.0)

    @Solver.procedure(mode="each", combos="watch")
    def watch(self):
        self.seen = self.h


@forge
class Held(Tank):
    """a post signal holds u = h at each output time"""

    u: float = field(default=0.0)
    hold = Signal.define("u", "h", mode="post")


@forge
class HeldByPost(Tank):
    """the same hold, by a post procedure"""

    u: float = field(default=0.0)

    @Solver.procedure(mode="post")
    def hold(self):
        self.u = self.h


@forge
class Fed(Tank):
    """a signal of both phases copies h, at every rate evaluation as at every row"""

    copy: float = field(default=0.0)
    feed = Signal.define("copy", "h", mode="both")


@forge
class Probe(Component):
    """step code of a component: it runs at each output time of a march of what holds it (`looked`
    counts its runs)"""

    seen: float = field(default=0.0)
    looked = 0

    @Solver.procedure(mode="each")
    def look(self):
        Probe.looked += 1
        self.seen = 1.0


@forge
class Rig(Tank):
    """a tank with a slot for a probe, empty unless one is given"""

    probe = Slot.define(Probe, none_ok=True, default_ok=False)


@forge
class Logger(Component):
    """a post procedure of a component: it runs at each output time of a march of what holds it"""

    seen: float = field(default=0.0)

    @Solver.procedure(mode="post")
    def after(self):
        self.seen += 1.0


@forge
class Hold(Component):
    """a post signal of a component: it holds a = b at each output time of a march of what holds it"""

    a: float = field(default=0.0)
    b: float = field(default=1.0)
    hold = Signal.define("a", "b", mode="post")


@forge
class Kit(Tank):
    """a tank with a slot for a logger and one for a hold, each empty unless one is given"""

    recorder = Slot.define(Logger, none_ok=True, default_ok=False)
    holder = Slot.define(Hold, none_ok=True, default_ok=False)


@forge
class Armed(Rig):
    """a pre procedure puts a probe in the empty slot once `arm` is set: what runs at the output times
    is known once a point's inputs are written"""

    arm: float = field(default=0.0)

    @Solver.procedure(mode="pre")
    def fit(self):
        if self.arm and self.probe is None:
            self.probe = Probe()


@forge
class Late(Rig):
    """a pre procedure puts a probe in the empty slot once the march passes t = 0.5"""

    @Solver.procedure(mode="pre")
    def fit(self):
        if self.time > 0.5 and self.probe is None:
            self.probe = Probe()


@forge
class Tagged(Component):
    """step code a run takes where its selection takes "watch" or names it by its path (`peeked` counts
    its runs)"""

    seen: float = field(default=0.0)
    peeked = 0

    @Solver.procedure(mode="each", combos="watch")
    def peek(self):
        Tagged.peeked += 1


@forge
class Bench(Tank):
    """a tank with a slot for a tagged probe, empty unless one is given"""

    gauge = Slot.define(Tagged, none_ok=True, default_ok=False)


#: (t, dt) of every call of `Decaying.step`
HANDED = []


@forge
class Decaying(Component):
    """dx/dt = u - k x, the output y = 2 x: a state-space part given by the attributes
    `engforge.binding.STATE_SPACE` names, noting the dt it is handed"""

    _state_space = True
    is_dynamic = True
    dynamic_state_vars = ["x"]
    dynamic_input_vars = ["u"]
    dynamic_output_vars = ["y"]

    x: float = field(default=1.0)
    u: float = field(default=3.0)
    k: float = field(default=2.0)
    y: float = field(default=0.0)

    @property
    def dynamic_state(self):
        return np.array([self.x])

    @property
    def dynamic_input(self):
        return np.array([self.u])

    def create_dynamic_matricies(self, **kw):
        pass

    def step(self, t, dt, X, U=None, set_Y=False):
        HANDED.append((t, dt))
        if set_Y:
            self.Yt_ref["y"].set_value(2.0 * X[0])
        return np.array([U[0] - self.k * X[0]])

    @property
    def Xt_ref(self):
        return {"x": Ref(self, "x")}

    @property
    def Ut_ref(self):
        return {"u": Ref(self, "u")}

    @property
    def Yt_ref(self):
        return {"y": Ref(self, "y")}

    @property
    def dXtdt_ref(self):
        def ref_dXdt_x(system, problem):
            return problem.root._rates(self)[0]

        return {"x": Ref(self, ref_dXdt_x)}


@forge
class Holds(System):
    part = Slot.define(Decaying)


class Recorded(RK45):
    """RK45, noting the options a march gives it and the time of each step it accepts"""

    options, steps = [], []

    def __init__(self, fun, t0, y0, t_bound, **opts):
        Recorded.options.append(dict(opts))
        super().__init__(fun, t0, y0, t_bound, **opts)

    def step(self):
        message = super().step()
        if self.status != "failed":
            Recorded.steps.append(float(self.t))
        return message


class RecordedRadau(Radau):
    """Radau, noting the options a march gives it"""

    options = []

    def __init__(self, fun, t0, y0, t_bound, **opts):
        RecordedRadau.options.append(dict(opts))
        super().__init__(fun, t0, y0, t_bound, **opts)


@contextlib.contextmanager
def recorded():
    """the march's steppers noted (`Recorded` for RK45, `RecordedRadau` for Radau)"""
    Recorded.options, Recorded.steps, RecordedRadau.options = [], [], []
    with mock.patch.dict(drivers._INTEGRATORS, {"RK45": Recorded, "Radau": RecordedRadau}):
        yield Recorded


def clean():
    return (bool(graph.active), list(graph.open_problems)) == (False, [])


def times_of(rows) -> list:
    return rows["time"].tolist()


class TestAFloatDt(unittest.TestCase):
    """a float dt, or none: a row every dt (every duration/100), the steps at most 0.01"""

    def test_a_row_every_dt_and_steps_of_at_most_a_hundredth(self):
        with recorded() as rec:
            rows = Tank().simulate(0.25, 1.0)().dataframe
        self.assertEqual(times_of(rows), [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(rec.options, [{"max_step": 0.01}])
        self.assertLessEqual(np.diff([0.0] + rec.steps).max(), 0.01 + 1e-12)
        np.testing.assert_allclose(rows["h"], 2.0 * (1.0 - np.exp(-rows["time"])), rtol=1e-6)

    def test_no_dt_a_row_every_hundredth_of_the_duration(self):
        with recorded() as rec:
            rows = Tank().simulate(duration=2.0)().dataframe
        self.assertEqual(times_of(rows), output_times(0.0, 2.0, 0.02).tolist())
        self.assertEqual(rec.options, [{"max_step": 0.01}])

    def test_the_integrator_gives_its_tolerances_and_the_steps_stay_at_most_a_hundredth(self):
        with recorded() as rec:
            Tank().simulate(0.5, 1.0, integrator={"rtol": 1e-9, "atol": 1e-12})()
        self.assertEqual(rec.options, [{"max_step": 0.01, "rtol": 1e-9, "atol": 1e-12}])


class TestAdaptive(unittest.TestCase):
    """dt="adaptive": the steps the tolerances allow, a row at the start and at each step accepted"""

    def test_a_row_at_the_start_and_at_each_step_the_stepper_accepts(self):
        with recorded() as rec:
            rows = Tank().simulate(dt="adaptive", duration=2.0)().dataframe
        self.assertEqual(rec.options, [{"rtol": 1e-6, "atol": 1e-9}])  # (no max_step: no limit)
        self.assertEqual(times_of(rows), [0.0] + rec.steps)
        self.assertEqual(times_of(rows)[-1], 2.0)
        self.assertGreater(np.diff(rows["time"]).max(), 0.1)
        self.assertTrue(clean())

    def test_dt_is_given_by_position_too(self):
        with recorded() as rec:
            rows = Tank().simulate("adaptive", 2.0)().dataframe
        self.assertEqual(times_of(rows), [0.0] + rec.steps)

    def test_the_march_matches_its_closed_form_to_the_tolerance_in_fewer_rates(self):
        Tank.calls = 0
        capped = Tank().simulate(0.05, 5.0)().dataframe
        fixed = Tank.calls
        Tank.calls = 0
        rows = Tank().simulate(dt="adaptive", duration=5.0)().dataframe
        np.testing.assert_allclose(rows["h"], 2.0 * (1.0 - np.exp(-rows["time"])), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(rows["h"].iloc[-1], capped["h"].iloc[-1], rtol=1e-6)
        self.assertLess(Tank.calls * 10, fixed, f"adaptive {Tank.calls} vs capped {fixed}")

    def test_max_dt_limits_the_steps(self):
        with recorded() as rec:
            rows = Tank().simulate(dt="adaptive", duration=2.0, max_dt=0.05)().dataframe
        self.assertEqual(rec.options, [{"rtol": 1e-6, "atol": 1e-9, "max_step": 0.05}])
        self.assertEqual(times_of(rows), [0.0] + rec.steps)
        self.assertLessEqual(np.diff(rows["time"]).max(), 0.05 + 1e-12)
        self.assertGreaterEqual(len(rows), 41)

    def test_the_integrator_gives_the_method_and_the_tolerances(self):
        with recorded():
            Tank().simulate(dt="adaptive", duration=1.0, integrator="Radau")()
        self.assertEqual(RecordedRadau.options, [{"rtol": 1e-6, "atol": 1e-9}])
        tight = {"method": "DOP853", "rtol": 1e-11, "atol": 1e-13}
        rows = Tank().simulate(dt="adaptive", duration=5.0, integrator=tight)().dataframe
        np.testing.assert_allclose(rows["h"], 2.0 * (1.0 - np.exp(-rows["time"])), rtol=1e-9, atol=1e-12)

    def test_a_step_tables_jumps_stop_the_stepper(self):
        # each jump is the end of a step, so a row; the state is exact on either side of it
        given = Trace.input([0.0, 0.737, 1.519], [1.0, 3.0, -2.0], step=True)
        rows = Ramp().simulate(dt="adaptive", duration=2.0, throttle=given)().dataframe
        t = rows["time"].to_numpy(dtype=float)
        self.assertIn(0.737, t.tolist())
        self.assertIn(1.519, t.tolist())
        self.assertEqual(t[-1], 2.0)
        exact = np.where(
            t < 0.737, t, np.where(t < 1.519, 0.737 + 3 * (t - 0.737), 0.737 + 3 * 0.782 - 2 * (t - 1.519))
        )
        np.testing.assert_allclose(rows["x"], exact, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(rows["throttle"], np.where(t < 0.737, 1.0, np.where(t < 1.519, 3.0, -2.0)))

    def test_code_of_both_phases_runs_under_adaptive(self):
        rows = Fed().simulate(dt="adaptive", duration=1.0)().dataframe
        np.testing.assert_array_equal(rows["copy"], rows["h"])
        rows = Watched().simulate(dt="adaptive", duration=1.0)().dataframe  # (its step code not selected)
        self.assertEqual(set(rows["seen"]), {0.0})
        self.assertTrue(clean())

    def test_an_adaptive_simulate_is_a_child_like_any_other(self):
        tank = Tank()
        with tank.solve(vars="q", obj="(SUM(runs.h[-1]) - 1.0)**2") as p:
            p.simulate(dt="adaptive", duration=1.0, name="runs")
        self.assertAlmostEqual(tank.q, 1.0 / (1.0 - math.exp(-1.0)), places=4)
        self.assertTrue(clean())


class TestRefusals(unittest.TestCase):
    """each spelling of a march's steps that is not its own is refused when the problem is built,
    naming the one that is"""

    def refused(self, build, *said):
        with self.assertRaises(IllegalArgument) as caught:
            build()
        text = str(caught.exception)
        for part in said:
            self.assertIn(part, text)
        self.assertTrue(clean())
        return text

    def test_max_dt_with_a_float_dt_or_none_is_refused_naming_dt_adaptive(self):
        self.refused(lambda: Tank().simulate(0.1, 1.0, max_dt=0.05), 'dt="adaptive"', "max_dt=0.05")
        self.refused(lambda: Tank().simulate(duration=1.0, max_dt=0.05), 'dt="adaptive"', "max_dt=0.05")

    def test_max_dt_is_one_positive_time(self):
        for bad in (0.0, -0.1, float("nan"), float("inf"), "0.1", True, [0.05]):
            self.refused(lambda: Tank().simulate("adaptive", 1.0, max_dt=bad), f"max_dt={bad!r}", "positive")

    def test_dt_is_one_positive_time_or_adaptive(self):
        for bad in ("Adaptive", "auto", "0.25", 0.0, -1.0, [0.1, 0.2]):
            self.refused(lambda: Tank().simulate(bad, 1.0), "one positive time", '"adaptive"')

    def test_integrator_adaptive_is_refused_naming_dt_adaptive(self):
        for given in ("adaptive", {"method": "adaptive", "rtol": 1e-6}):
            self.refused(lambda: Tank().simulate(0.1, 1.0, integrator=given), 'dt="adaptive"')

    def test_a_max_step_key_is_refused_naming_max_dt(self):
        for given in ({"max_step": 0.1}, {"method": "RK23", "rtol": 1e-6, "max_step": 0.1}):
            self.refused(lambda: Tank().simulate("adaptive", 1.0, integrator=given), "max_dt=0.1", 'dt="adaptive"')

    def test_max_dt_that_is_no_time_given_with_another_dt_names_a_call_that_works(self):
        for build in (
            lambda: Tank().simulate(0.25, 1.0, max_dt=-1),
            lambda: Tank().simulate(duration=1.0, max_dt="x"),
            lambda: Tank().simulate("adaptive", 1.0, integrator={"max_step": float("inf")}),
        ):
            text = self.refused(build, 'system.simulate(dt="adaptive", duration=..., max_dt=...)', "positive")
            self.assertNotRegex(text, r"max_dt=(-1|'x'|inf)\)")
        rows = Tank().simulate("adaptive", 1.0, max_dt=0.5)().dataframe  # (the call named, with a time)
        self.assertLessEqual(np.diff(rows["time"]).max(), 0.5 + 1e-12)

    def test_integrator_adaptive_in_another_case_is_refused_naming_dt_adaptive(self):
        for given in ("Adaptive", "ADAPTIVE", " adaptive ", {"method": "Adaptive"}):
            self.refused(lambda: Tank().simulate(0.1, 1.0, integrator=given), 'dt="adaptive"')

    def test_a_max_dt_or_a_dt_key_of_the_integrator_names_the_option_of_simulate(self):
        self.refused(
            lambda: Tank().simulate("adaptive", 1.0, integrator={"max_dt": 0.1}),
            'system.simulate(dt="adaptive", duration=..., max_dt=0.1)',
        )
        self.refused(
            lambda: Tank().simulate(0.25, 1.0, integrator={"dt": 0.1}),
            "system.simulate(dt=0.1, duration=...)",
            'dt="adaptive"',
        )

    def test_dt_and_the_duration_given_the_other_way_round_is_refused_naming_the_order(self):
        self.refused(lambda: Tank().simulate(1.0, "adaptive"), 'system.simulate("adaptive", 1.0)')
        rows = Tank().simulate("adaptive", 1.0)().dataframe  # (the call named)
        self.assertEqual(times_of(rows)[-1], 1.0)

    def test_max_dt_is_an_option_of_simulate_only(self):
        self.refused(lambda: Tank().eval(max_dt=0.1), "max_dt= is an option of simulate")
        self.refused(lambda: Tank().solve(max_dt=0.1), "max_dt= is an option of simulate")
        text = self.refused(lambda: Tank().simulate("adaptive", 1.0, max_step_dt=0.1), "max_step_dt")
        self.assertIn("max_dt", text.replace("max_step_dt", ""))  # (its options, named)

    def test_no_field_is_named_max_dt(self):
        with self.assertRaises(IllegalArgument) as caught:

            @forge
            class Steps(System):
                max_dt: float = field(default=0.1)

        self.assertIn("max_dt is the name of an option of a verb", str(caught.exception))


class TestCodeAtOutputTimesUnderAdaptive(unittest.TestCase):
    """dt="adaptive" puts an output time at each step the stepper accepts: code that runs at each output
    time is refused as early as it is known, naming a float dt (the spacing of the output times, which
    says how often it runs)"""

    def refused(self, build, *said):
        with self.assertRaises(IllegalArgument) as caught:
            build()
        text = str(caught.exception)
        for part in ('dt="adaptive"', "a float dt", "system.simulate(dt=0.1", *said):
            self.assertIn(part, text)
        self.assertTrue(clean())
        return text

    def test_step_code_is_refused_when_the_problem_is_built(self):
        self.refused(lambda: Watched().simulate(dt="adaptive", duration=1.0, combos="watch"), "step code (watch)")
        rows = Watched().simulate(dt=0.25, duration=1.0, combos="watch")().dataframe  # (followed)
        np.testing.assert_array_equal(rows["seen"], rows["h"])

    def test_a_post_signal_or_a_post_procedure_is_refused_when_the_problem_is_built(self):
        self.refused(lambda: Held().simulate(dt="adaptive", duration=1.0), "post signals (hold)")
        self.refused(lambda: HeldByPost().simulate(dt="adaptive", duration=1.0), "post procedures (hold)")

    def test_a_child_is_refused_when_it_is_laid_out(self):
        reached = []

        def laid():
            with Tank().simulate(dt="adaptive", duration=1.0) as sim:
                sim.eval(name="look")
                reached.append(True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.refused(laid, "look")
            gc.collect()
        self.assertEqual(reached, [])
        self.assertFalse([w for w in caught if "never run" in str(w.message)])

    def test_a_loop_body_is_refused_at_the_first_step(self):
        body = []

        def stepped():
            with Tank().simulate(dt="adaptive", duration=1.0) as sim:
                while sim.next():
                    body.append(True)

        self.refused(stepped, "loop body")
        self.assertEqual(body, [])

    def test_step_code_the_system_holds_when_it_runs_is_refused_when_its_points_start(self):
        rig = Rig()
        pb = rig.simulate(dt="adaptive", duration=1.0)  # (its slot empty: no step code yet)
        rig.probe = Probe()
        self.refused(pb, "step code (look)")

    def test_combos_given_as_any_iterable_select_as_a_run_selects(self):
        import pandas as pd

        for names in (np.array(["watch"]), {"watch": 1}.keys(), pd.Index(["watch"])):
            self.refused(lambda: Watched().simulate(dt="adaptive", duration=1.0, combos=names), "step code (watch)")
        rows = Tank().simulate(dt="adaptive", duration=1.0, combos=np.array(["default"]))().dataframe
        np.testing.assert_allclose(rows["h"], 2.0 * (1.0 - np.exp(-rows["time"])), rtol=1e-6, atol=1e-9)
        rows = Watched().simulate(dt=0.25, duration=1.0, combos=np.array(["watch"]))().dataframe  # (followed)
        np.testing.assert_array_equal(rows["seen"], rows["h"])


class TestCodeInputsBring(unittest.TestCase):
    """code at the output times that a component given as an input brings (its step code, its post
    procedures, its post signals) is refused like code the system holds: as the problem is built (the
    inputs it is built with, its rows of inputs, a sweep), when its points start (inputs given at the
    call), and when its march starts or goes on (a component a pre procedure puts in). Under
    dt="adaptive" the refusal names a float dt; given no dt, dt=. A part an input replaces brings none of
    its code."""

    ADAPTIVE = ('dt="adaptive"', "a float dt", "system.simulate(dt=0.1")
    NO_DT = ("give it dt=", "system.simulate(dt, duration)")

    def setUp(self):
        Probe.looked = 0

    def refused(self, build, *said):
        with self.assertRaises(IllegalArgument) as caught:
            build()
        text = str(caught.exception)
        for part in said:
            self.assertIn(part, text)
        self.assertTrue(clean())
        self.assertEqual(Probe.looked, 0)  # (refused before an output time)
        return text

    def test_under_adaptive_step_code_an_input_brings_is_refused_when_the_problem_is_built(self):
        for given in ({"probe": Probe()}, {"probe": [None, Probe()]}, {"inputs": [{"probe": Probe()}]}):
            self.refused(lambda: Rig().simulate("adaptive", 1.0, **given), "step code (look)", *self.ADAPTIVE)

    def test_under_adaptive_step_code_given_at_the_call_is_refused_when_its_points_start(self):
        pb = Rig().simulate("adaptive", 1.0)
        self.refused(lambda: pb(probe=Probe()), "step code (look)", *self.ADAPTIVE)
        self.assertEqual(times_of(pb().dataframe)[-1], 1.0)  # (as it was built: no step code)
        self.assertEqual(Probe.looked, 0)

    def test_under_adaptive_a_post_procedure_or_a_post_signal_an_input_brings_is_refused(self):
        self.refused(
            lambda: Kit().simulate("adaptive", 1.0, recorder=Logger()), "post procedures (after)", *self.ADAPTIVE
        )
        self.refused(lambda: Kit().simulate("adaptive", 1.0, holder=Hold()), "post signals (hold)", *self.ADAPTIVE)
        pb = Kit().simulate("adaptive", 1.0)
        self.refused(lambda: pb(recorder=Logger()), "post procedures (after)", *self.ADAPTIVE)
        self.refused(lambda: pb(holder=Hold()), "post signals (hold)", *self.ADAPTIVE)
        self.assertEqual(times_of(pb().dataframe)[-1], 1.0)

    def test_under_adaptive_code_a_pre_procedure_puts_in_is_refused_when_the_march_starts(self):
        pb = Armed().simulate("adaptive", 1.0, arm=1.0)  # (its slot empty until a point writes arm)
        self.refused(pb, "step code (look)", *self.ADAPTIVE)

    def test_code_a_pre_procedure_puts_in_during_the_march_is_refused_there(self):
        self.refused(Late().simulate("adaptive", 1.0), "step code (look)", *self.ADAPTIVE)
        self.refused(Late().simulate(duration=1.0), "step code (look)", *self.NO_DT)
        rows = Late().simulate(0.25, 1.0)().dataframe  # (a float dt: it runs at each output time from there)
        self.assertEqual(times_of(rows), [0.0, 0.25, 0.5, 0.75, 1.0])
        seen = rows["probe.seen"].fillna(0.0).tolist()
        self.assertEqual(seen[:2] + seen[-2:], [0.0, 0.0, 1.0, 1.0])  # (put in once past t = 0.5)
        self.assertEqual(Probe.looked, sum(seen))  # (once at each output time that holds it)

    def test_given_no_dt_code_an_input_brings_is_refused_when_its_points_start(self):
        for build, call in (
            (lambda: Rig().simulate(duration=1.0, probe=Probe()), {}),
            (lambda: Rig().simulate(duration=1.0, inputs=[{"probe": Probe()}]), {}),
            (lambda: Rig().simulate(duration=1.0), {"probe": Probe()}),
        ):
            pb = build()  # (given no dt: refused when its points start)
            self.refused(lambda: pb(**call), "step code (look)", *self.NO_DT)
        self.refused(Kit().simulate(duration=1.0, recorder=Logger()), "post procedures (after)", *self.NO_DT)
        self.refused(Kit().simulate(duration=1.0, holder=Hold()), "post signals (hold)", *self.NO_DT)
        self.refused(Armed().simulate(duration=1.0, arm=1.0), "step code (look)", *self.NO_DT)

    def test_the_code_an_input_brings_is_taken_by_its_path_as_a_run_takes_it(self):
        Tagged.peeked = 0
        for combos in ("default", "default,watch,!gauge.peek"):  # (not taken: it runs)
            rows = Bench().simulate("adaptive", 1.0, gauge=Tagged(), combos=combos)().dataframe
            self.assertEqual(times_of(rows)[-1], 1.0)
        for combos in ("default,watch", "default,gauge.*"):
            built = lambda: Bench().simulate("adaptive", 1.0, gauge=Tagged(), combos=combos)
            self.refused(built, "step code (peek)", *self.ADAPTIVE)
        grouped = {"q,gauge": [(1.0, None), (2.0, Tagged())]}  # (a group of inputs puts one in at its second row)
        self.refused(lambda: Bench().simulate("adaptive", 1.0, combos="default,watch", **grouped), "step code (peek)")
        self.assertEqual(Tagged.peeked, 0)
        rows = Bench().simulate(0.25, 1.0, gauge=Tagged(), combos="default,gauge.*")().dataframe  # (a float dt)
        self.assertEqual(Tagged.peeked, len(rows))

    def test_a_float_dt_runs_the_code_an_input_brings_at_each_output_time(self):
        rows = Rig().simulate(0.25, 1.0, probe=Probe())().dataframe
        self.assertEqual(times_of(rows), [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(Probe.looked, 5)
        rows = Kit().simulate(0.25, 1.0, holder=Hold(b=3.0))().dataframe
        np.testing.assert_array_equal(rows["holder.a"], 3.0)
        self.assertTrue(clean())

    def test_a_part_an_input_replaces_brings_none_of_its_code(self):
        rows = Rig(probe=Probe()).simulate("adaptive", 1.0, probe=None)().dataframe
        self.assertEqual(times_of(rows)[-1], 1.0)
        rows = Rig(probe=Probe()).simulate(duration=1.0)(probe=None).dataframe
        self.assertEqual(len(rows), 101)
        self.assertEqual(Probe.looked, 0)
        self.assertTrue(clean())


class TestAStateSpacePartUnderAdaptive(unittest.TestCase):
    """a state-space part's hooks are handed the length of the step the march last accepted (0 before
    its first): at a row, the step that ends there"""

    def test_its_hooks_are_handed_the_step_last_accepted_and_it_matches_its_closed_form(self):
        HANDED.clear()
        rows = Holds(part=Decaying()).simulate(dt="adaptive", duration=1.0)().dataframe
        t = rows["time"].tolist()
        steps = np.diff(t).tolist()
        self.assertGreater(len(steps), 3)
        self.assertIn((0.0, 0.0), HANDED)  # the start row
        for at, step in zip(t[1:], steps):
            self.assertIn((at, step), HANDED)  # each row: the step that ends there
        self.assertLessEqual({dt for _, dt in HANDED}, {0.0, *steps})
        x = rows["part.x"].to_numpy(dtype=float)
        np.testing.assert_allclose(x, 1.5 - 0.5 * np.exp(-2.0 * np.array(t)), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(rows["part.y"], 2.0 * x, rtol=0, atol=1e-12)

    def test_while_a_step_is_tried_its_hooks_are_handed_the_step_before_it(self):
        HANDED.clear()
        rows = Holds(part=Decaying()).simulate(dt="adaptive", duration=1.0)().dataframe
        t = rows["time"].tolist()
        steps = np.diff(t).tolist()
        # in the order of the calls: the start row and the rates of the first step are handed 0; the row
        # of a step its length; the rates of the step after it that length too, until its own row
        before, k = 0.0, 0
        for at, dt in HANDED:
            if k < len(steps) and (at, dt) == (t[k + 1], steps[k]):
                before, k = steps[k], k + 1  # (the row of step k)
                continue
            self.assertEqual(dt, before, at)
        self.assertEqual(k, len(steps))

    def test_a_float_dt_is_handed_the_spacing(self):
        HANDED.clear()
        rows = Holds(part=Decaying()).simulate(dt=0.25, duration=1.0)().dataframe
        self.assertEqual(len(rows), 5)
        self.assertEqual({dt for _, dt in HANDED}, {0.25})


def tearDownModule():
    for cls in (
        Tank, Ramp, Watched, Held, HeldByPost, Fed, Probe, Rig, Logger, Hold, Kit, Armed, Late, Tagged, Bench,
        Decaying, Holds,
    ):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
