"""The query over recorded runs, on problems: what an expression reads of the runs a problem's steps ran,
against numpy on their rows.

- a label's column is every row of each run labelled so (``runs.q``); its end value is a position,
  ``runs.q[-1]``; ``[i]`` and ``[a:b:c]`` select rows by position in each run (``[-10:]`` its last ten);
- a label is read wherever its runs ran: inside a nested problem too, the loop it ran inside a key of
  the run (``runs.q[inner=-1]``) where that loop ran it at several of its steps;
- a pattern has a ``*`` anywhere in a label (``run_*``, ``*sims*``) and reads every label it matches;
- a function's name is one name whatever its case (``sum`` is ``SUM``);
- a label no run supplied is refused, naming what ran; a run that was left or failed has no value, nor
  does one that ran inside a loop run that was; a stopped run is read where it stopped;
- ``by=run`` gives one value per run (``MEAN(MEAN(run_*.q[-10:], by=run))``: the mean of each run's
  mean)."""

import unittest
import warnings

import numpy as np

from engforge import System, forge, field, Solver
from engforge.expressions import ExpressionError, Column, parse
from engforge.problem import IllegalArgument
from engforge.properties import system_property
from engforge.test.test_repeat_scope import Lg, Site, Trap, clean


@forge
class Pair(System):
    """inner: min_k (q + k - c)^2, so k = c - q and cost = k^2; outer: min_q SUM(cost) over c in (1, 3),
    so q = 2"""

    q: float = field(default=0.0)
    k: float = field(default=0.0)
    c: float = field(default=1.0)
    qv = Solver.declare_var("q", combos="outer")
    qv.add_var_constraint(-5.0, "min", combos="outer")
    qv.add_var_constraint(5.0, "max", combos="outer")
    kv = Solver.declare_var("k", combos="inner")
    kv.add_var_constraint(-10.0, "min", combos="inner")
    kv.add_var_constraint(10.0, "max", combos="inner")

    @system_property
    def fit(self) -> float:
        return (self.q + self.k - self.c) ** 2

    @system_property
    def cost(self) -> float:
        return self.k**2


_trap = getattr(np, "trapezoid", None) or np.trapz


def trace(*cases, dt=0.1):
    return Column([np.asarray(c, dtype=float) for c in cases], [dt * np.arange(len(c)) for c in cases], "runs")


def value(text, read):
    return parse(text).evaluate(read)


class TestTheGrammarOnRows(unittest.TestCase):
    """the expressions alone, over two runs' rows"""

    def setUp(self):
        self.a = [1.0, 2.0, 4.0, 8.0, 16.0]
        self.b = [3.0, 3.0, 5.0]
        self.read = lambda path, keys=None: trace(self.a, self.b)

    def test_an_index_reads_one_row_of_each_run(self):
        self.assertEqual(value("SUM(runs.q[-1])", self.read), 16.0 + 5.0)
        self.assertEqual(value("SUM(runs.q[0])", self.read), 1.0 + 3.0)
        self.assertEqual(value("SUM(runs.q)", self.read), sum(self.a) + sum(self.b))  # (every row)

    def test_a_slice_gives_its_rows_to_a_reducer_run_by_run(self):
        self.assertEqual(value("SUM(runs.q[-2:])", self.read), 8 + 16 + 3 + 5)
        self.assertEqual(value("MEAN(MEAN(runs.q[-2:], by=run))", self.read), np.mean([np.mean([8, 16]), np.mean([3, 5])]))
        self.assertEqual(value("MAX(runs.q[:2])", self.read), 3.0)

    def test_int_over_a_slice_is_each_runs_integral(self):
        per_run = [_trap(self.a[-3:], [0.2, 0.3, 0.4]), _trap(self.b[-3:], [0.0, 0.1, 0.2])]
        self.assertAlmostEqual(value("SUM(INT(runs.q[-3:], by=run))", self.read), sum(per_run))

    def test_a_slice_with_a_step_integrates_over_the_rows_it_selected_and_their_times(self):
        # ([::2] keeps the rows it picks next to each other: integrated over their own times)
        read = lambda path, keys=None: Column([np.array([0.0, 1.0, 4.0, 9.0, 16.0])], [np.array([0.0, 0.1, 0.2, 0.3, 0.4])], "runs")
        rows, times = [0.0, 4.0, 16.0], [0.0, 0.2, 0.4]
        self.assertAlmostEqual(value("INT(runs.q[::2])", read), _trap(rows, times), places=12)
        self.assertAlmostEqual(value("INT(runs.q[::-2])", read), _trap(rows, times), places=12)
        self.assertEqual(value("MEAN(runs.q[::2])", read), np.mean(rows))

    def test_rows_where_one_value_is_needed_are_refused_naming_the_end_value_and_the_reducers(self):
        with self.assertRaises(ExpressionError) as said:
            value("runs.q[-3:]", lambda path, keys=None: trace(self.a))
        self.assertIn("MEAN(runs.q[-3:])", str(said.exception))
        with self.assertRaises(ExpressionError) as said:
            value("runs.q", lambda path, keys=None: trace(self.a))
        self.assertIn("runs.q[-1]", str(said.exception))

    def test_an_empty_selection_is_refused(self):
        with self.assertRaises(ExpressionError) as said:
            value("SUM(runs.q[5:9])", self.read)
        self.assertIn("no row", str(said.exception))

    def test_a_run_with_one_row(self):
        one = lambda path, keys=None: trace([2.5])
        self.assertEqual(value("MEAN(runs.q[-10:])", one), 2.5)
        self.assertEqual(value("runs.q[-1]", one), 2.5)
        self.assertEqual(value("runs.q", one), 2.5)

    def test_runs_with_other_output_times_each_give_their_own_mean(self):
        read = lambda path, keys=None: Column(
            [np.array([1.0, 1.0, 1.0]), np.array([3.0, 3.0])], [np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.5])], "runs"
        )
        self.assertEqual(value("MEAN(MEAN(runs.q, by=run))", read), (1.0 + 3.0) / 2)

    def test_a_mask_and_a_slice_together(self):
        # (the mask selects rows in each run, then the slice the first of those)
        self.assertEqual(value("SUM(MAX(ABS(runs.q[runs.q > 3][:1]), by=run))", self.read), 4 + 5)
        self.assertEqual(value("SUM(runs.q[runs.q > 3][:1])", self.read), 4 + 5)

    def test_by_run_a_reducer_gives_one_value_per_run(self):
        means = [np.mean(self.a), np.mean(self.b)]
        self.assertAlmostEqual(value("SUM(MEAN(runs.q, by=run))", self.read), sum(means))
        self.assertAlmostEqual(value("MAX(MEAN(runs.q, by=run))", self.read), max(means))
        self.assertAlmostEqual(value("SUM(MEAN(runs.q, by=run) * 2)", self.read), 2 * sum(means))

    def test_one_function_per_name_whatever_its_case(self):
        self.assertEqual(value("sum(runs.q)", self.read), value("SUM(runs.q)", self.read))
        with self.assertRaises(ExpressionError) as said:
            value("Average(runs.q)", self.read)
        self.assertIn("MEAN", str(said.exception))

    def test_a_pattern_has_a_star_anywhere_in_a_label_and_a_product_is_written_apart(self):
        expr = parse("MEAN(run_*.quality[-10:]) + 2*kp + kp*.5")
        self.assertEqual(expr.paths, ("run_*.quality", "kp"))
        self.assertEqual(parse("SUM(*.q)").paths, ("*.q",))
        self.assertEqual(parse("w * runs.q[-1] + runs.q[-1]*2").paths, ("w", "runs.q"))
        self.assertEqual(parse("SUM(*sims*.q) + SUM(run_*a.q)").paths, ("*sims*.q", "run_*a.q"))
        self.assertEqual(parse("kp**2 + kp**.5").paths, ("kp",))  # (a power is unchanged)

    def test_a_double_star_is_no_pattern_and_is_refused_naming_one(self):
        for text in ("SUM(**.q)", "SUM(run_**.q)"):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn("any part of a label", str(said.exception), text)


def two_runs(s, a="run_a", b="run_b", endtime=1.0):
    s.simulate(site=Site(g=0.8), duration=endtime, dt=0.1, name=a)()
    s.simulate(site=Site(g=1.5, w=2.0), duration=endtime, dt=0.1, name=b)()


def rows(case, name, column):
    out = []
    for result in case.children:
        if result.name == name:
            for c in result.cases:
                out.append((np.array([c.rows[i][column] for i in sorted(c.rows)]), np.array([c.rows[i].get("time", np.nan) for i in sorted(c.rows)])))
    return out


def two_runs_apart(s):
    """run_a at dt 0.1 (11 rows), run_b at dt 0.25 (5 rows)"""
    s.simulate(site=Site(g=0.8), duration=1.0, dt=0.1, name="run_a")()
    s.simulate(site=Site(g=1.5, w=2.0), duration=1.0, dt=0.25, name="run_b")()


def start_of(proc, text):
    return proc.result.cases[-1].output["Ystart"][text]


ONE = {"options": {"maxiter": 1}}


class TestTheQueryOverRuns(unittest.TestCase):
    def test_mean_over_a_pattern_and_the_last_ten_rows_is_the_mean_of_each_runs_mean(self):
        s = Lg(site=Site())
        text = "MEAN(MEAN(run_*.quality[-10:], by=run))"
        with s.solve(vars="kp", obj=text) as proc:
            while proc.next():
                two_runs_apart(s)
        out = proc.result.cases[-1].output
        case = proc.result.cases[-1]
        series = rows(case, "run_a", "quality") + rows(case, "run_b", "quality")
        self.assertEqual([len(q) for q, t in series], [11, 5])
        self.assertAlmostEqual(out["Yobj"][text], np.mean([np.mean(q[-10:]) for q, t in series]), places=12)
        self.assertTrue(clean())

    def test_mean_inside_a_larger_expression_reads_the_same_mean(self):
        got = {}
        for text in ("MEAN(MEAN(run_*.quality[-10:], by=run))", "MEAN(MEAN(run_*.quality[-10:], by=run)) * 2 + 0.1*kp**2"):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj=text, config=ONE) as proc:
                while proc.next():
                    two_runs_apart(s)
            got[text] = start_of(proc, text)
        bare, bigger = got.values()
        self.assertAlmostEqual(bigger, 2 * bare + 0.1, places=12)  # (kp 1.0 at the start)
        self.assertTrue(clean())

    def test_mean_over_runs_with_time_and_without_is_each_ones_mean(self):
        # (an eval's point has one row: its mean is that row, beside each transient's mean)
        s = Lg(site=Site())
        text = "MEAN(MEAN(run_*.quality[-10:], by=run))"
        with s.solve(vars="kp", obj=text, config=ONE) as proc:
            while proc.next():
                two_runs_apart(s)
                s.eval(rho=[0.1], name="run_check")()
        case = proc.result.cases[0]
        series = rows(case, "run_a", "quality") + rows(case, "run_b", "quality") + rows(case, "run_check", "quality")
        want = np.mean([np.mean(q[-10:]) for q, t in series])
        self.assertAlmostEqual(case.output["Yobj"][text], want, places=12)  # (the answer's runs)
        self.assertTrue(clean())

    def test_the_cases_of_one_run_are_called_cases(self):
        # (one run given an input matrix of two points: two cases of one run, not two runs; the
        # multi-valued warning counts them)
        def warned(body):
            s = Lg(site=Site())
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                with s.solve(vars="kp", obj="INT(runs.quality)", config=ONE) as proc:
                    while proc.next():
                        body(s)
            self.assertTrue(clean())
            (said,) = [w for w in got if w.category.__name__ == "MultiValuedWarning"]
            return str(said.message)

        text = warned(lambda s: s.simulate(rho=[0.1, 0.3], duration=0.5, dt=0.1, name="runs")())
        self.assertIn("2 cases of runs (the points of its input matrix)", text)
        self.assertNotIn("runs of runs", text)
        text = warned(lambda s: [s.simulate(rho=r, duration=0.5, dt=0.1, name="runs")() for r in (0.1, 0.3)])
        self.assertIn("2 runs of runs", text)

    def test_a_floor_beside_the_runs_means_and_a_floor_of_their_mean(self):
        # (by=run, MEAN gives each run's mean: MAX takes the largest of them and the floor; the floor of
        # their mean reduces them first)
        for text, of in (
            ("MAX(MEAN(run_*.quality[-10:], by=run), 0.05)", lambda each: max(max(each), 0.05)),
            ("MAX(MEAN(MEAN(run_*.quality[-10:], by=run)), 0.05)", lambda each: max(np.mean(each), 0.05)),
            ("MIN(MEAN(run_*.quality[-10:], by=run), 100)", lambda each: min(min(each), 100.0)),
        ):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj=text, config=ONE) as proc:
                while proc.next():
                    two_runs_apart(s)
            case = proc.result.cases[0]  # (at the answer: its runs)
            series = rows(case, "run_a", "quality") + rows(case, "run_b", "quality")
            each = [np.mean(q[-10:]) for q, t in series]
            self.assertAlmostEqual(case.output["Yobj"][text], of(each), places=12, msg=text)
            self.assertTrue(clean())

    def test_mean_over_an_eval_childs_points_is_their_mean(self):
        # (an eval's points record one row each: the mean of their values)
        t = Trap()
        with t.solve(vars="d", obj="MEAN(pts.q)", config=ONE) as pb:
            pb.eval(c=[1.0, 2.0, 4.0], name="pts")
        self.assertAlmostEqual(start_of(pb, "MEAN(pts.q)"), np.mean([1.0, 4.0, 16.0]), places=12)
        self.assertTrue(clean())

    def test_a_pattern_no_run_matches_is_refused_naming_what_ran(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="MEAN(case_*.quality[-10:])") as proc:
                while proc.next():
                    two_runs(s)
        text = str(said.exception)
        self.assertIn("case_*", text)
        self.assertIn("run_a", text)
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())

    def test_a_pattern_no_laid_out_child_matches_is_refused_before_the_points(self):
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(case_*.quality[-1])") as pb:
                pb.simulate(duration=0.5, dt=0.1, name="runs")
        self.assertIn("runs", str(said.exception))
        self.assertTrue(clean())

    def test_a_pattern_over_laid_out_children(self):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(run_*.quality[-1])") as pb:
            pb.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="run_a")
            pb.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name="run_b")
        named = Lg(site=Site())
        with named.solve(vars="kp", obj="SUM(runs.quality[-1])") as pb:
            pb.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="runs")
            pb.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name="runs")
        self.assertEqual(s.kp, named.kp)


class TestRunsThatDidNotEnd(unittest.TestCase):
    """a run left, or failed with its error caught, has no value: read by its label it is refused. A
    stopped run ends where it stopped, and is read there like any run"""

    def setUp(self):
        self.s = Lg(site=Site())

    def reads(self, step):
        s = self.s
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(runs.quality[-1])") as proc:
                while proc.next():
                    step(s)
        self.assertEqual(s.kp, 1.0)
        self.assertTrue(clean())
        return str(said.exception)

    def test_a_stopped_run_is_read_where_it_stopped(self):
        s = self.s
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])", config=ONE) as proc:
            while proc.next():
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            run.stop()
        case = proc.result.cases[-1]
        (stopped,) = [r for r in case.children if r.name == "runs"]
        self.assertEqual(stopped.outcome, "stopped")
        self.assertAlmostEqual(stopped.dataframe["time"].iloc[-1], 0.3, places=12)  # (it ends there)
        self.assertEqual(case.output["Yobj"]["SUM(runs.quality[-1])"], stopped.dataframe["quality"].iloc[-1])
        self.assertTrue(clean())

    def test_a_run_left_with_its_error_caught(self):
        def step(s):
            try:
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            break
            except IllegalArgument:
                pass

        self.assertIn("left", self.reads(step))

    def test_a_run_that_failed_with_its_error_caught(self):
        def step(s):
            try:
                with s.simulate(duration=1.0, dt=0.1, name="runs") as run:
                    while run.next():
                        if s.time >= 0.3:
                            raise ValueError("past a limit")
            except ValueError:
                pass

        self.assertIn("failed", self.reads(step))


class TestLabelsWhereverTheyRan(unittest.TestCase):
    """a label is read wherever its runs ran: a problem a nested problem ran is read by its own label,
    and the loop it ran inside is a key of it where that loop ran it at several of its steps"""

    def nested(self, obj, outer_runs=False, inner_runs=("runs",), inner_name="inner"):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj, config=ONE) as outer:
            while outer.next():
                if outer_runs:
                    s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="runs")()
                with s.eval(name=inner_name) as inner:
                    while inner.next():
                        for name in inner_runs:
                            s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name=name)()
        self.assertTrue(clean())
        return start_of(outer, obj)

    def direct(self, obj, names=("runs",)):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj, config=ONE) as outer:
            while outer.next():
                for name in names:
                    s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name=name)()
        self.assertTrue(clean())
        return start_of(outer, obj)

    def test_a_label_that_ran_inside_a_nested_problem_is_read_by_it(self):
        obj = "SUM(runs.quality[-1])"
        self.assertEqual(self.nested(obj), self.direct(obj))
        self.assertEqual(self.nested(obj, inner_name=None), self.direct(obj))  # (inner with no name)

    def test_runs_of_one_label_inside_and_beside_a_nested_problem_are_read_together(self):
        both = self.nested("SUM(runs.quality[-1])", outer_runs=True)
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(runs.quality[-1])", config=ONE) as alone:
            while alone.next():
                s.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="runs")()
                s.simulate(site=Site(g=1.5, w=2.0), duration=0.5, dt=0.1, name="runs")()
        self.assertEqual(both, start_of(alone, "SUM(runs.quality[-1])"))
        self.assertTrue(clean())

    def test_a_pattern_reads_every_label_it_matches_wherever_it_ran(self):
        got = self.nested("MEAN(MEAN(run_*.quality[-10:], by=run))", inner_runs=("run_a", "run_b"))
        each = self.nested("MEAN(MEAN(run_a.quality[-10:], run_b.quality[-10:], by=run))", inner_runs=("run_a", "run_b"))
        self.assertEqual(got, each)
        self.assertEqual(self.nested("SUM(run_*a.quality[-1])", inner_runs=("run_a", "run_b")),
                         self.nested("SUM(run_a.quality[-1])", inner_runs=("run_a", "run_b")))

    def test_the_loop_a_run_ran_inside_is_a_key_of_it(self):
        def two_inner(obj):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj=obj, config=ONE) as outer:
                while outer.next():
                    for name, g in (("inner_a", 0.8), ("inner_b", 1.5)):
                        with s.eval(name=name) as inner:
                            while inner.next():
                                s.simulate(site=Site(g=g), duration=0.5, dt=0.1, name="runs")()
            self.assertTrue(clean())
            return start_of(outer, obj)

        each = two_inner("SUM(runs.quality[-1, inner_a=0]) + SUM(runs.quality[-1, inner_b=0])")
        self.assertAlmostEqual(two_inner("SUM(runs.quality[-1])"), each, places=14)

    def test_a_pattern_that_matches_nothing_is_refused_naming_what_ran(self):
        with self.assertRaises(IllegalArgument) as said:
            self.nested("SUM(case_*.quality[-1])", inner_runs=("run_a", "run_b"))
        text = str(said.exception)
        self.assertIn("case_*", text)
        self.assertIn("run_a", text)
        self.assertTrue(clean())

    def test_a_label_laid_out_inside_a_child_is_read_by_it(self):
        def laid(obj, nested):
            s = Lg(site=Site())
            with s.solve(vars="kp", obj=obj, config=ONE) as pb:
                if nested:
                    with pb.eval(name="inner") as inner:
                        inner.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="run_a")
                        inner.simulate(site=Site(g=1.5), duration=0.5, dt=0.1, name="run_b")
                else:
                    pb.simulate(site=Site(g=0.8), duration=0.5, dt=0.1, name="run_a")
                    pb.simulate(site=Site(g=1.5), duration=0.5, dt=0.1, name="run_b")
            self.assertTrue(clean())
            return start_of(pb, obj)

        self.assertEqual(laid("SUM(run_*.quality[-1])", True), laid("SUM(run_*.quality[-1])", False))
        self.assertEqual(laid("SUM(run_*.quality[-1])", True), laid("SUM(run_a.quality[-1], run_b.quality[-1])", True))

    def test_a_nested_path_names_the_label_to_read(self):
        # (inner.runs.q reads a value runs.q of inner's rows, which hold none: runs is a label of its own)
        with self.assertRaises(IllegalArgument) as said:
            self.nested("SUM(inner.runs.quality[-1])")
        self.assertIn("runs labels runs of its own", str(said.exception))
        s = Lg(site=Site())
        with self.assertRaises(IllegalArgument) as said:
            with s.solve(vars="kp", obj="SUM(inner.runs.quality[-1])", config=ONE) as pb:
                with pb.eval(name="inner") as inner:
                    inner.simulate(duration=0.5, dt=0.1, name="runs")
        self.assertIn("runs labels runs it makes", str(said.exception))
        self.assertIn("runs.quality", str(said.exception))
        self.assertTrue(clean())

    def test_a_run_that_did_not_end_is_refused_wherever_it_ran(self):
        # (a run left or failed, or one that ran inside a loop run that was left, has no value; a
        # stopped run is read where it stopped)
        def left(s, name):
            try:
                with s.eval(name=name, rho=[0.1, 0.2]) as inner:
                    while inner.next():
                        s.simulate(duration=0.5, dt=0.1, name="runs")()
                        break
            except IllegalArgument:
                pass

        def failed_inside(s, name):
            with s.eval(name=name) as inner:
                while inner.next():
                    s.simulate(duration=0.5, dt=0.1, name="run_a")()
                    try:
                        with s.simulate(duration=0.5, dt=0.1, name="run_b") as run:
                            while run.next():
                                raise ValueError("past a limit")
                    except ValueError:
                        pass

        def stopped_inside(s, name):
            with s.eval(name=name) as inner:
                while inner.next():
                    s.simulate(duration=0.5, dt=0.1, name="run_a")()
                    with s.simulate(duration=0.5, dt=0.1, name="run_b") as run:
                        while run.next():
                            if s.time >= 0.2:
                                run.stop()

        for obj, body, why in (
            ("SUM(runs.quality[-1, inner=:])", lambda s: left(s, "inner"), "inner was left"),
            ("SUM(run_*.quality[-1])", lambda s: failed_inside(s, "inner"), "run_b"),
        ):
            s = Lg(site=Site())
            with self.assertRaises(IllegalArgument, msg=obj) as said:
                with s.solve(vars="kp", obj=obj, config=ONE) as outer:
                    while outer.next():
                        body(s)
            self.assertIn(why, str(said.exception), obj)
            self.assertEqual(s.kp, 1.0)
            self.assertTrue(clean())
        s = Lg(site=Site())
        with s.solve(vars="kp", obj="SUM(run_*.quality[-1])", config=ONE) as outer:
            while outer.next():
                stopped_inside(s, "inner")
        self.assertGreater(start_of(outer, "SUM(run_*.quality[-1])"), 0.0)
        self.assertTrue(clean())


class TestAValueProblemsOfOneNameChanged(unittest.TestCase):
    """the step runs two kept problems of one name (a solve keeps its answer): a plain read of what they
    changed is what the last of them left, refused. Read by its label it is every one's value (q 2.0)"""

    def pair(self, obj, names=("inner", "inner"), laid_out=False):
        p = Pair()
        with p.solve(vars="q", obj=obj) as outer:
            if laid_out:
                for c, name in zip((1.0, 3.0), names):
                    outer.solve(vars="k", obj="fit", c=c, name=name)
            else:
                while outer.next():
                    for c, name in zip((1.0, 3.0), names):
                        p.solve(vars="k", obj="fit", c=c, name=name)()
        return p

    def test_a_plain_read_of_what_two_kept_problems_of_one_name_changed_is_refused(self):
        for obj, laid_out in (("SUM(cost)", False), ("cost", False), ("cost", True), ("fit", False)):
            with self.assertRaises(IllegalArgument, msg=(obj, laid_out)) as said:
                self.pair(obj, laid_out=laid_out)
            text = str(said.exception)
            self.assertIn("SUM(inner.", text)
            self.assertIn("MEAN(inner.", text)
            self.assertTrue(clean())
        with self.assertRaises(IllegalArgument) as said:
            self.pair("cost")
        self.assertIn("SUM(inner.cost)", str(said.exception))

    def test_read_by_name_it_is_every_ones_value(self):
        self.assertAlmostEqual(self.pair("SUM(inner.cost)").q, 2.0, places=5)
        self.assertAlmostEqual(self.pair("SUM(inner.cost)", laid_out=True).q, 2.0, places=5)
        self.assertTrue(clean())

    def test_a_chain_of_other_names_and_one_kept_problem_are_read_as_they_left_it(self):
        # (a warm start: coarse, then fine from where it ended; the outer reads where fine ended)
        self.assertAlmostEqual(self.pair("cost", names=("coarse", "fine")).q, 3.0, places=5)
        p = Pair()
        with p.solve(vars="q", obj="cost") as outer:
            while outer.next():
                p.solve(vars="k", obj="fit", c=3.0, name="inner")()
        self.assertAlmostEqual(p.q, 3.0, places=5)
        self.assertTrue(clean())


if __name__ == "__main__":
    unittest.main()
