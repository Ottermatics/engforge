"""The reduction: what a reducer reduces, and ``by=`` to segment.

- a reducer with no ``by=`` (SUM MEAN MAX MIN RSS SS) reduces everything it is given to one number: every
  selected row of every run of each column, with the numbers and segmented values given beside them,
  pooled (as pandas reduces a column);
- INT integrates each run's selected rows along that run's own time and adds the integrals (never across
  from one run into the next);
- ``by=`` segments: one value per distinct value of what it names (``run``, ``label``, ``nth``, ``case``,
  a loop, ``time``, a value the runs record, or several of them); an enclosing reducer reduces a
  segmented value's values, or regroups them by names they carry; a segmented value is no whole value;
- the multi-valued warning: rows of several runs pooled with no ``by=``, and a ``by=`` value that changes
  within a run; given once per run of a problem and expression."""

import os
import sys
import unittest
import warnings

import numpy as np

from engforge.problem import IllegalArgument
from engforge.expressions import ExpressionError, parse
from engforge.test.test_record import ONE, Lg, Site, at_step, conditions
from engforge.test.test_repeat_scope import Basin, clean
from engforge.test.test_selection import A, B, C, Reader, refused, times, value

_trap = getattr(np, "trapezoid", None) or np.trapz


def pooled(*parts):
    return np.concatenate([np.asarray(p, dtype=float) for p in parts])


def quiet(text, read=None):
    """the value, the multi-valued warning silenced"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return value(text, read)


def multi(caught) -> list:
    return [w for w in caught if w.category.__name__ == "MultiValuedWarning"]


def caught(text, read=None):
    """the value and the multi-valued warnings it gave"""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        out = value(text, read)
    return out, multi(got)


def groupby(keys, values, f) -> dict:
    """numpy's reduction `f` of the values of each key, keys in the order they first appear"""
    out = {}
    for k, v in zip(keys, values):
        out.setdefault(k, []).append(v)
    return {k: f(np.asarray(v, dtype=float)) for k, v in out.items()}


class TestNoByPools(unittest.TestCase):
    def test_each_reducer_is_numpy_on_the_concatenated_rows(self):
        rows = pooled(A, B)
        self.assertEqual(quiet("SUM(runs.q)"), np.sum(rows))
        self.assertEqual(quiet("MEAN(runs.q)"), np.mean(rows))
        self.assertEqual(quiet("MAX(runs.q)"), np.max(rows))
        self.assertEqual(quiet("MIN(runs.q)"), np.min(rows))
        self.assertEqual(quiet("RSS(runs.q)"), np.sqrt(np.sum(np.square(rows))))
        self.assertEqual(quiet("SS(runs.q)"), np.sum(np.square(rows)))

    def test_the_sum_is_one_sum_of_every_row_not_a_sum_of_run_sums(self):
        # (1e16 + 1 rounds to 1e16: the rows summed in their order give 1e16, the run sums 1e16 + 2)
        big = Reader(runs=([1e16], [1.0, 1.0]))
        self.assertEqual(quiet("SUM(runs.q)", big), np.sum(pooled([1e16], [1.0, 1.0])))
        self.assertEqual(quiet("SUM(runs.q)", big), 1e16)

    def test_numbers_and_columns_given_beside_are_pooled_too(self):
        self.assertEqual(quiet("MEAN(runs.q, kp)"), np.mean(pooled(A, B, [3.0])))
        self.assertEqual(quiet("MEAN(runs.q, more.q)"), np.mean(pooled(A, B, C)))
        self.assertEqual(quiet("MAX(runs.q, 100)"), 100.0)
        self.assertEqual(quiet("SS(runs.q, 2)"), np.sum(np.square(pooled(A, B, [2.0]))))

    def test_int_adds_each_run_s_own_integral(self):
        each = [_trap(A, times(5)), _trap(B, times(3))]
        self.assertEqual(quiet("INT(runs.q)"), np.sum(each))
        self.assertEqual(quiet("SUM(INT(runs.q))"), np.sum(each))  # (one number: its sum is itself)
        self.assertEqual(value("INT(runs.q)", Reader(runs=(A,))), each[0])  # (one run: its integral)
        # (never across from one run into the next: not the integral of the rows joined)
        self.assertNotEqual(quiet("INT(runs.q)"), _trap(pooled(A, B), pooled(times(5), times(3) + 0.5)))


class TestBySegments(unittest.TestCase):
    def test_by_run_is_one_value_per_run(self):
        self.assertEqual(value("MAX(MEAN(runs.q, by=run))"), max(np.mean(A), np.mean(B)))
        self.assertEqual(value("MIN(SUM(runs.q, by=run))"), min(np.sum(A), np.sum(B)))
        self.assertEqual(value("SUM(MAX(runs.q, by=run))"), np.sum([16.0, 5.0]))
        self.assertEqual(value("MEAN(INT(runs.q, by=run))"), np.mean([_trap(A, times(5)), _trap(B, times(3))]))

    def test_the_mean_of_run_means_over_a_window_is_numpy_s(self):
        D = [5.0, 7.0, 7.5, 9.0]
        read = Reader(runs=(A, B, D))
        got = value("MEAN(MEAN(runs.q[time=0.2:-1], by=run))", read)
        want = np.mean([np.mean(np.asarray(r)[times(len(r)) >= 0.2]) for r in (A, B, D)])
        self.assertEqual(got, want)
        self.assertNotEqual(got, quiet("MEAN(runs.q[time=0.2:-1])", read))  # (the rows pooled)

    def test_by_label(self):
        means = groupby(["runs"] * 8 + ["more"] * 2, pooled(A, B, C), np.mean)
        self.assertEqual(value("MAX(MEAN(runs.q, more.q, by=label))"), max(means.values()))
        self.assertEqual(value("MIN(MEAN(runs.q, more.q, by=label))"), min(means.values()))

    def test_by_time(self):
        keys, rows = pooled(times(5), times(3)), pooled(A, B)
        means = groupby(keys, rows, np.mean)
        self.assertEqual(value("SUM(MEAN(runs.q, by=time))"), np.sum(np.array(list(means.values()))))
        self.assertEqual(value("MAX(MIN(runs.q, by=time))"), max(groupby(keys, rows, np.min).values()))
        self.assertEqual(value("SUM(MEAN(runs.q, by=time) * 0 + 1)"), 5.0)  # (five times)

    def test_by_a_tuple_of_names(self):
        keys = list(zip(["runs"] * 8 + ["more"] * 2, pooled(times(5), times(3), times(2))))
        means = groupby(keys, pooled(A, B, C), np.mean)
        got = value("SUM(MEAN(runs.q, more.q, by=(label, time)))")
        self.assertEqual(got, np.sum(np.array(list(means.values()))))
        self.assertEqual(value("SUM(MEAN(runs.q, more.q, by=(label, time)) * 0 + 1)"), 7.0)

    def test_an_enclosing_by_regroups_by_names_the_segments_carry(self):
        # (per label, the mean of its run means)
        want = max(np.mean([np.mean(A), np.mean(B)]), np.mean(C))
        self.assertEqual(value("MAX(MEAN(MEAN(runs.q, more.q, by=run), by=label))"), want)
        said = refused(self, "SUM(MEAN(MEAN(runs.q, by=time), by=run))", None, "by=run", "time")
        self.assertIn("carry", said)

    def test_numbers_beside_a_by_join_each_segment(self):
        self.assertEqual(value("MIN(MAX(runs.q, 6, by=run))"), 6.0)  # (b's largest is 5: the floor 6)

    def test_a_segmented_value_is_no_whole_value(self):
        refused(self, "MEAN(runs.q, by=run)", None, "MEAN(MEAN(runs.q, by=run))", "MAX(MEAN(runs.q, by=run))")
        refused(self, "MEAN(runs.q, by=run) * 2", None, "MEAN(MEAN(runs.q, by=run) * 2)")
        self.assertEqual(value("MEAN(runs.q, by=run)", Reader(runs=(A,))), np.mean(A))  # (one segment)

    def test_arithmetic_on_segmented_values(self):
        means = [np.mean(A), np.mean(B)]
        self.assertEqual(value("MAX(MEAN(runs.q, by=run) * 2 + 1)"), max(means) * 2 + 1)
        self.assertEqual(value("MAX(MAX(runs.q, by=run) - MIN(runs.q, by=run))"), 15.0)
        refused(self, "SUM(MEAN(runs.q, by=run) - MEAN(runs.q, by=label))", None, "by=run", "by=label")
        refused(self, "SUM(MEAN(runs.q, by=label) - MEAN(more.q, by=label))", None, "runs", "more")
        # (a column with a segmented value: each row with its segment's value)
        self.assertAlmostEqual(quiet("SUM(runs.q - MEAN(runs.q, by=run))"), 0.0, places=12)
        self.assertEqual(quiet("SUM(runs.q[runs.q > MEAN(runs.q, by=run)])"), 8.0 + 16.0 + 5.0)

    def test_int_by_time_is_refused_naming_by_run(self):
        with self.assertRaises(ExpressionError) as said:
            parse("INT(runs.q, by=time)")
        self.assertIn("INT(runs.q, by=run)", str(said.exception))

    def test_by_names_what_it_segments_by(self):
        for text in ("SUM(runs.q, by=2)", "SUM(runs.q, by=(run, run))", "SUM(runs.q, by='run')"):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn("by=", str(said.exception), text)


class TestTheMultiValuedWarning(unittest.TestCase):
    def test_rows_of_several_runs_pooled_warn_naming_the_end_value_and_by_run(self):
        out, said = caught("SUM(runs.q)")
        self.assertEqual(len(said), 1)
        self.assertTrue(issubclass(said[0].category, UserWarning))
        text = str(said[0].message)
        for part in ("SUM(runs.q[-1])", "SUM(runs.q, by=run)", "2 runs", "8 rows"):
            self.assertIn(part, text)
        _, said = caught("MEAN(runs.q[time=0.1:] * 2)")
        self.assertIn("MEAN((runs.q[time=0.1:] * 2)[-1])", str(said[0].message))

    def test_int_over_several_runs_warns_naming_by_run(self):
        _, said = caught("INT(runs.q)")
        self.assertEqual(len(said), 1)
        self.assertIn("INT(runs.q, by=run)", str(said[0].message))

    def test_one_run_of_many_rows_or_runs_of_one_row_each_do_not_warn(self):
        for text, read in (
            ("SUM(runs.q)", Reader(runs=(A,))),
            ("INT(runs.q)", Reader(runs=(A,))),
            ("SUM(runs.q[-1])", None),
            ("MEAN(MEAN(runs.q, by=run))", None),
            ("MAX(INT(runs.q, by=run))", None),
            ("SUM(MEAN(runs.q, by=time))", None),
        ):
            self.assertEqual(caught(text, read)[1], [], text)


class TestByOnTheRecord(unittest.TestCase):
    """by= over the record's runs, against a groupby of the record's rows (`result.record`)"""

    def solved(self, obj, body, **kw):
        s = Lg(site=Site())
        with s.solve(vars="kp", obj=obj, config=ONE, **kw) as proc:
            while proc.next():
                body(s)
        self.assertTrue(clean())
        return proc, proc.result.cases[-1].output["Yobj"][obj]

    def last_step(self, proc, label="sims"):
        df = proc.result.record
        return at_step(df, label, max(df.xs(label, level="label").index.get_level_values("solve")))

    def test_by_nth(self):
        proc, got = self.solved("MAX(MEAN(sims.quality, by=nth))", conditions)
        rows = self.last_step(proc)
        means = groupby(rows.index.get_level_values("nth"), rows["quality"].to_numpy(), np.mean)
        self.assertEqual(len(means), 2)
        self.assertEqual(got, max(means.values()))

    def test_by_case(self):
        def body(s):
            s.simulate(site=Site(g=0.8), rho=[0.1, 0.3], duration=0.5, dt=0.1, name="sims")()
            s.simulate(site=Site(g=1.5), rho=[0.1, 0.3], duration=0.5, dt=0.1, name="sims")()

        proc, got = self.solved("MAX(MEAN(sims.quality, by=case))", body)
        rows = self.last_step(proc)
        means = groupby(rows.index.get_level_values("case"), rows["quality"].to_numpy(), np.mean)
        self.assertEqual(len(means), 2)
        self.assertEqual(got, max(means.values()))

    def test_by_a_loop(self):
        def body(s):
            with s.eval(rho=[0.1, 0.3], name="inner") as inner:
                while inner.next():
                    s.simulate(duration=0.5, dt=0.1, name="sims")()

        proc, got = self.solved("MIN(MEAN(sims.quality[inner=:], by=inner))", body)
        rows = self.last_step(proc)
        means = groupby(rows.index.get_level_values("inner"), rows["quality"].to_numpy(), np.mean)
        self.assertEqual(len(means), 2)
        self.assertEqual(got, min(means.values()))

    def test_by_a_recorded_value(self):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            proc, out = self.solved("MAX(MEAN(sims.quality, by=site.g))", conditions)
        self.assertEqual(multi(got), [])  # (site.g is one value in each run)
        rows = self.last_step(proc)
        means = groupby(rows["site.g"].to_numpy(), rows["quality"].to_numpy(), np.mean)
        self.assertEqual(sorted(means), [0.8, 1.5])
        self.assertEqual(out, max(means.values()))

    def test_by_a_recorded_value_that_changes_within_a_run_warns_once_a_run(self):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            self.solved("MAX(MEAN(sims.quality, by=x))", conditions)
        said = multi(got)
        self.assertEqual(len(said), 1)
        self.assertIn("by=x", str(said[0].message))
        self.assertIn("2 runs", str(said[0].message))

    def test_a_name_that_is_no_key_loop_or_recorded_value_is_refused_naming_them(self):
        with self.assertRaises(IllegalArgument) as said:
            self.solved("MAX(MEAN(sims.quality, by=nope))", conditions)
        for part in ("by=nope", "solve", "quality"):
            self.assertIn(part, str(said.exception))

    def test_by_run_where_a_loop_is_named_run_is_refused(self):
        with self.assertRaises(IllegalArgument) as said:
            self.solved("MAX(MEAN(sims.quality, by=run))", conditions, name="run")
        self.assertIn("loop", str(said.exception))
        self.assertIn("by=run", str(said.exception))

    def test_a_run_labelled_run_is_only_a_label(self):
        proc, got = self.solved("MAX(MEAN(run.quality, by=run))", lambda s: conditions(s, name="run"))
        rows = self.last_step(proc, "run")
        means = groupby(rows.index.get_level_values("nth"), rows["quality"].to_numpy(), np.mean)
        self.assertEqual(got, max(means.values()))


class TestTheWarmStartWrittenTheOldWay(unittest.TestCase):
    """the GUIDE's warm-start block with the objective over the runs' column (every row of each run)"""

    def run_it(self, obj):
        s = Basin()
        with s.solve(vars="q", obj=obj) as p:
            s.simulate(duration=1.0, dt=0.5, revert=False)()
            while p.next():
                for _ in range(2):
                    s.simulate(duration=0.5, dt=0.25, name="runs")()
        self.assertTrue(clean())
        return p

    def test_it_warns_once_a_run_naming_the_end_value_and_by_run(self):
        for obj, warned in (("(SUM(runs.h) - 1.5)**2", 1), ("(SUM(runs.h[-1]) - 1.5)**2", 0)):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                self.run_it(obj)
                self.run_it(obj)
            said = multi(got)
            self.assertEqual(len(said), 2 * warned, obj)  # (once in each run of the solve)
            for w in said:
                self.assertIn("SUM(runs.h[-1])", str(w.message))
                self.assertIn("SUM(runs.h, by=run)", str(w.message))

    def shown_at(self, got) -> set:
        return {(os.path.normcase(w.filename), w.lineno) for w in multi(got)}

    def test_the_warning_names_the_with_line_that_opened_the_problem(self):
        s = Basin()
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            line = sys._getframe().f_lineno + 1
            with s.solve(vars="q", obj="(SUM(runs.h) - 1.5)**2") as p:
                while p.next():
                    for _ in range(2):
                        s.simulate(duration=0.5, dt=0.25, name="runs")()
        self.assertTrue(clean())
        self.assertEqual(self.shown_at(got), {(os.path.normcase(__file__), line)})

    def test_the_warning_names_the_call_of_a_problem_that_is_called(self):
        s = Basin()
        pb = s.solve(vars="q", obj="(SUM(runs.h) - 1.5)**2")
        for _ in range(2):
            pb.simulate(duration=0.5, dt=0.25, name="runs")
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            line = sys._getframe().f_lineno + 1
            pb()
        self.assertTrue(clean())
        self.assertEqual(self.shown_at(got), {(os.path.normcase(__file__), line)})


if __name__ == "__main__":
    unittest.main()
