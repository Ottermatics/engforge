"""The record of every run: each run (one call of a verb) adds a block per case to the record of the
outermost problem, keyed by its label, by the step of each loop it ran inside (named by that loop's
problem), its number among the runs of its label at that step, its case and its outcome. An expression
reads the record: by default the current step of the problem it belongs to; other steps and loops below
by key. ``result.record`` is the record as one DataFrame. The loop hands over each step: ``proc.next()``
returns ``(i, state)`` and None when no step is left; ``for i, state in proc:`` is the same loop."""

import math
import os
import unittest
from unittest import mock
import warnings

import numpy as np

from engforge import System, forge, field, Solver, Time
from engforge.problem import IllegalArgument
from engforge.properties import system_property
from engforge.test.test_repeat_scope import Lg, Site, clean

ONE = {"options": {"maxiter": 1}}


@forge
class Rise(System):
    """dh/dt = u x - h; m is a value the loop body writes"""

    x: float = field(default=0.5)
    m: float = field(default=0.0)
    u: float = field(default=1.0)
    h: float = field(default=0.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-5.0, "min")
    xv.add_var_constraint(5.0, "max")
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.u * self.x - self.h


def conditions(s, name="sims"):
    s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name=name)()
    s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name=name)()


def at_step(df, label, step, loop="solve"):
    """the record's rows of `label` at `step` of `loop`"""
    rows = df.xs(label, level="label")
    return rows[rows.index.get_level_values(loop) == step]


def end_values(rows, column):
    """the last row of each run (grouped by its run and case) of `rows`"""
    levels = [n for n in rows.index.names if n not in ("row",)]
    return rows.groupby(level=levels, dropna=False)[column].last().to_numpy()


class TestTheRecordKeysEveryRun(unittest.TestCase):
    def test_each_step_s_runs_are_kept_under_their_step(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
            while proc.next():
                conditions(s)
        df = proc.result.record
        self.assertEqual(list(df.index.names), ["record", "label", "solve", "nth", "case", "outcome", "row"])
        steps = sorted(set(df.xs("sims", level="label").index.get_level_values("solve")))
        self.assertGreater(len(steps), 2)
        for step in steps:  # (a plain label at every step: two runs each, never one with another step's)
            runs = at_step(df, "sims", step)
            self.assertEqual(sorted(set(runs.index.get_level_values("nth"))), [0, 1], step)
            self.assertEqual(len(runs), 2 * 6, step)
        self.assertTrue(clean())

    def test_the_default_is_the_current_step_and_matches_numpy_on_the_recorded_rows(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
            while proc.next():
                conditions(s)
        df = proc.result.record
        last = max(df.xs("sims", level="label").index.get_level_values("solve"))
        want = np.mean(end_values(at_step(df, "sims", last), "quality"))
        self.assertEqual(proc.result.cases[-1].output["Yobj"]["MEAN(sims.quality[-1])"], want)
        self.assertTrue(clean())

    def test_another_step_is_read_by_its_key(self):
        text = "MEAN(sims.quality[-1]) + 0.001 * MEAN(sims.quality[-1, solve=0])"
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=text, config=ONE) as proc:
            while proc.next():
                conditions(s)
        df = proc.result.record
        last = max(df.xs("sims", level="label").index.get_level_values("solve"))
        want = np.mean(end_values(at_step(df, "sims", last), "quality")) + 0.001 * np.mean(
            end_values(at_step(df, "sims", 0), "quality")
        )
        self.assertAlmostEqual(proc.result.cases[-1].output["Yobj"][text], want, places=14)
        self.assertTrue(clean())

    def test_labels_built_with_the_step_number_read_this_steps_runs(self):
        def objective(text, name):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj=text, config=ONE) as proc:
                for i, state in proc:
                    s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name=name(i, 0))()
                    s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name=name(i, 1))()
            self.assertTrue(clean())
            return proc.result.cases[-1].output["Yobj"][text], s.kp

        plain = objective("MEAN(sims.quality[-1])", lambda i, k: "sims")
        self.assertEqual(objective("MEAN(sims_*.quality[-1])", lambda i, k: f"sims_{i}_{k}"), plain)
        self.assertEqual(objective("MEAN(*sims*.quality[-1])", lambda i, k: f"cold_sims_{k}"), plain)

    def test_a_label_no_run_of_this_step_has_is_refused_naming_what_ran(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="MEAN(case_*.quality[-1])", config=ONE) as proc:
                while proc.next():
                    conditions(s)
        self.assertIn("sims", str(said.exception))
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())


class TestLoopsBelow(unittest.TestCase):
    def nested(self, obj):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj, config=ONE) as outer:
            while outer.next():
                with s.eval(rho=[0.1, 0.3], name="inner") as inner:
                    while inner.next():
                        s.simulate(duration=0.5, dt=0.1, name="sims")()
        self.assertTrue(clean())
        return outer

    def test_a_loop_below_that_ran_several_steps_is_named(self):
        with self.assertRaises(IllegalArgument) as said:
            self.nested("MEAN(sims.quality[-1])")
        text = str(said.exception)
        self.assertIn("sims.quality[-1, inner=-1]", text)
        self.assertIn("sims.quality[-1, inner=:]", text)

    def test_named_it_reads_those_steps(self):
        text = "MEAN(sims.quality[-1, inner=:])"
        outer = self.nested(text)
        df = outer.result.record
        last = max(df.xs("sims", level="label").index.get_level_values("solve"))
        rows = at_step(df, "sims", last)
        self.assertEqual(sorted(set(rows.index.get_level_values("inner"))), [0, 1])
        self.assertEqual(outer.result.cases[-1].output["Yobj"][text], np.mean(end_values(rows, "quality")))
        text = "MEAN(sims.quality[-1, inner=-1])"
        outer = self.nested(text)
        df = outer.result.record
        rows = at_step(df, "sims", max(df.xs("sims", level="label").index.get_level_values("solve")))
        rows = rows[rows.index.get_level_values("inner") == 1]
        self.assertEqual(outer.result.cases[-1].output["Yobj"][text], np.mean(end_values(rows, "quality")))

    def test_a_key_that_names_no_loop_is_refused_naming_the_loops(self):
        with self.assertRaises(IllegalArgument) as said:
            self.nested("MEAN(sims.quality[-1, innr=:])")
        text = str(said.exception)
        self.assertIn("innr= names no loop", text)
        self.assertIn("inner", text)

    def test_names_do_not_depend_on_where_the_run_ran(self):
        # (inner, an eval of one point, holds the runs: they are read by their label as if run at the step)
        def objective(nest):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj="SUM(sims.quality[-1])", config=ONE) as outer:
                while outer.next():
                    if nest:
                        with s.eval(name="inner") as inner:
                            while inner.next():
                                conditions(s)
                    else:
                        conditions(s)
            self.assertTrue(clean())
            return s.kp

        self.assertEqual(objective(True), objective(False))


class TestOutputTimes(unittest.TestCase):
    """a problem a simulate's loop body runs at each output time is in the record at each of them"""

    WANT = sum(0.5 * (1 - math.exp(-t)) for t in (0.0, 0.25, 0.5, 0.75))

    def start_value(self, obj, step):
        s = Rise()
        with s.solve(vars="x", obj=obj, config=ONE) as p:
            while p.next():
                with s.simulate(duration=0.75, dt=0.25, name="sim") as sim:
                    while sim.next():
                        step(s)
        self.assertTrue(clean())
        return p.result.cases[-1].output["Ystart"][obj]

    def test_every_output_time_s_problems_are_read_by_the_march_s_key(self):
        look = lambda s: s.eval(m=[s.h], name="look")()
        self.assertAlmostEqual(self.start_value("SUM(look.m[-1, sim=:])", look), self.WANT, places=5)
        self.assertAlmostEqual(self.start_value("SUM(look.m[-1, sim=-1])", look), 0.5 * (1 - math.exp(-0.75)), places=5)
        self.assertAlmostEqual(self.start_value("SUM(look.m[-1, sim=0:1])", look), 0.5 * (1 - math.exp(-0.25)), places=5)
        with self.assertRaises(IllegalArgument) as said:
            self.start_value("SUM(look.m[-1])", look)
        self.assertIn("look.m[-1, sim=:]", str(said.exception))

    def test_names_apart_at_each_output_time_are_read_by_a_pattern_and_the_key(self):
        apart = lambda s: s.eval(m=[s.h], name=f"look_{round(s.time / 0.25)}")()
        self.assertAlmostEqual(self.start_value("SUM(look_*.m[-1, sim=:])", apart), self.WANT, places=5)
        self.assertAlmostEqual(self.start_value("SUM(look_0.m[-1, sim=:])", apart), 0.0, places=12)

    def test_the_simulates_own_rows_are_its_column(self):
        def write(s):
            s.m = s.h

        self.assertAlmostEqual(self.start_value("SUM(sim.m)", write), self.WANT, places=5)


class TestOutcomes(unittest.TestCase):
    def reads(self, step, obj="SUM(runs.quality[-1])"):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj=obj) as proc:
                while proc.next():
                    step(s)
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())
        return str(said.exception)

    def test_a_run_left_or_failed_is_refused(self):
        def left(s):
            try:
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            break
            except IllegalArgument:
                pass

        def failed(s):
            try:
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            raise ValueError("past a limit")
            except ValueError:
                pass

        self.assertIn("left", self.reads(left))
        self.assertIn("failed", self.reads(failed))

    def test_a_run_inside_a_loop_run_that_was_left_is_refused(self):
        def left_inside(s):
            try:
                with s.eval(rho=[0.1, 0.2], name="inner") as inner:
                    while inner.next():
                        s.simulate(duration=0.5, dt=0.1, name="runs")()
                        break
            except IllegalArgument:
                pass

        self.assertIn("inner was left", self.reads(left_inside, "SUM(runs.quality[-1, inner=:])"))

    def test_a_stopped_run_is_read_where_it_stopped(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])", config=ONE) as proc:
            while proc.next():
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            run.stop()
        df = proc.result.record
        runs = df.xs("runs", level="label")
        self.assertEqual(set(runs.index.get_level_values("outcome")), {"stopped"})
        self.assertAlmostEqual(runs["time"].max(), 0.3, places=12)
        last = max(runs.index.get_level_values("solve"))
        want = end_values(runs[runs.index.get_level_values("solve") == last], "quality")
        self.assertEqual(proc.result.cases[-1].output["Yobj"]["SUM(runs.quality[-1])"], want.sum())
        self.assertTrue(clean())


class TestTheView(unittest.TestCase):
    def test_the_record_is_one_dataframe_equal_to_each_runs_rows(self):
        s = Lg(site=Site())
        runs = []
        with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
            for i, state in proc:
                runs.append((i, s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="sims")()))
        df = proc.result.record
        for i, result in runs:
            rows = at_step(df, "sims", i)
            np.testing.assert_array_equal(rows["quality"].to_numpy(), result.dataframe["quality"].to_numpy())
            np.testing.assert_array_equal(rows["time"].to_numpy(), result.dataframe["time"].to_numpy())
        own = df.xs("solve", level="label")  # (the problem's own rows: its answer)
        self.assertEqual(len(own), 1)
        self.assertEqual(own["kp"].iloc[0], proc.result.dataframe["kp"].iloc[-1])
        self.assertTrue(clean())

    def test_a_nested_runs_result_names_the_record_of_the_outermost(self):
        s = Lg(site=Site())
        inner = []
        with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
            while proc.next():
                inner.append(s.simulate(duration=0.5, dt=0.1, name="sims")())
        with self.assertRaises(IllegalArgument) as said:
            inner[0].record
        self.assertIn("record", str(said.exception))
        self.assertIn("solve", str(said.exception))
        self.assertGreater(len(proc.result.record), 0)
        self.assertTrue(clean())


class TestTheCap(unittest.TestCase):
    def test_past_the_cap_the_oldest_rows_go_with_one_warning(self):
        s = Lg(site=Site())
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with mock.patch.dict(os.environ, {"FORGE_RECORD_ROWS": "20"}):
                with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
                    while proc.next():
                        conditions(s)
        capped = [w for w in seen if "FORGE_RECORD_ROWS=20" in str(w.message)]
        self.assertEqual(len(capped), 1)
        self.assertLessEqual(len(proc.result.record), 20)
        self.assertTrue(clean())

    def test_a_read_of_rows_past_the_cap_is_refused_naming_it(self):
        s = Lg(site=Site())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(IllegalArgument) as said, mock.patch.dict(os.environ, {"FORGE_RECORD_ROWS": "30"}):
                with s.solve(vars="kp", obj="MEAN(sims.quality[-1, solve=0])") as proc:
                    while proc.next():
                        conditions(s)
        self.assertIn("FORGE_RECORD_ROWS=30", str(said.exception))
        self.assertTrue(clean())

    def test_the_cap_is_a_setting_not_an_option(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            s.simulate(duration=0.5, dt=0.1, name="sims", record_rows=10)
        self.assertIn("record_rows", str(said.exception))
        with mock.patch.dict(os.environ, {"FORGE_RECORD_ROWS": "0"}), self.assertRaises(IllegalArgument) as said:
            s.simulate(duration=0.5, dt=0.1)()
        self.assertIn("FORGE_RECORD_ROWS", str(said.exception))
        self.assertTrue(clean())


class TestTheLoopHandsOverTheStep(unittest.TestCase):
    def test_next_gives_the_step_number_and_its_state(self):
        s = Lg(site=Site())
        seen = []
        with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
            step = proc.next()
            while step:
                i, state = step
                seen.append((i, state["kp"], s.kp))
                with self.assertRaises(TypeError):
                    state["kp"] = 2.0  # (read-only)
                conditions(s)
                step = proc.next()
        self.assertIsNone(step)
        self.assertEqual([i for i, *_ in seen], list(range(len(seen))))
        for i, kp, now in seen:
            self.assertEqual(kp, now)  # (the unknown at the step)
        self.assertTrue(clean())

    def test_the_for_loop_is_the_same_loop(self):
        def run(form):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj="MEAN(sims.quality[-1])", config=ONE) as proc:
                if form == "for":
                    for i, state in proc:
                        conditions(s)
                else:
                    while proc.next():
                        conditions(s)
            self.assertTrue(clean())
            return s.kp, proc.result.cases[-1].output["Yobj"]

        self.assertEqual(run("for"), run("while"))

    def test_a_simulates_steps_are_its_output_times(self):
        s = Rise()
        seen = []
        with s.simulate(duration=0.75, dt=0.25) as sim:
            for i, state in sim:
                seen.append((i, state["time"], s.time))
        self.assertEqual([(i, t) for i, t, _ in seen], [(0, 0.0), (1, 0.25), (2, 0.5), (3, 0.75)])
        self.assertTrue(all(t == now for _, t, now in seen))
        self.assertTrue(clean())

    def test_an_eval_s_steps_are_its_points(self):
        s = Lg(site=Site())
        seen = []
        with s.eval(rho=[0.1, 0.2, 0.3]) as ev:
            for i, state in ev:
                seen.append((i, state["rho"], s.rho))
        self.assertEqual(seen, [(0, 0.1, 0.1), (1, 0.2, 0.2), (2, 0.3, 0.3)])
        self.assertTrue(clean())

    def test_a_progress_wrapper_stops_at_none(self):
        s = Lg(site=Site())
        n = 0
        with s.eval(rho=[0.1, 0.2]) as ev:
            for step in iter(ev.next, None):
                n += 1
        self.assertEqual(n, 2)
        self.assertTrue(clean())


if __name__ == "__main__":
    unittest.main()
