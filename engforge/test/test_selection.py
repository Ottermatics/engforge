"""The selection language and the one reduction rule, on recorded rows (the expressions alone).

- a label's column is every row of each selected run (``runs.q``); its end value is a position
  (``runs.q[-1]``);
- rows are selected by position (``[-1]``, ``[-10:]``, ``[::2]``), by time (``[time=5:]``, both ends
  in; ``[time=5:-1]`` is the same window, -1 the end), or by a mask; runs by their label, a pattern
  (``*sims*``, ``sims_*``) and keys in the same bracket (``runs.q[-1, outer=-2]``);
- the reduction (`test_reduction`): a reducer with no ``by=`` reduces every row of every run it is
  given, pooled; ``by=run`` gives one value per run, which an enclosing reducer reduces
  (``MEAN(MEAN(runs.q, by=run))``, the mean of run means; ``MAX(MEAN(runs.q, by=run))``, the largest run
  mean); INT integrates each run along its own time;
- AVG, RMS, PEAK, LAST and FIRST are refused, each naming its spelling."""

import math
import unittest
import warnings

import numpy as np

from engforge.expressions import ExpressionError, FUNCTIONS, Column, function, parse

_trap = getattr(np, "trapezoid", None) or np.trapz

A = [1.0, 2.0, 4.0, 8.0, 16.0]  # a run of five rows, dt 0.1
B = [3.0, 3.0, 5.0]  # a run of three rows, dt 0.1
C = [2.0, 6.0]  # another label's run


def times(n, dt=0.1):
    return dt * np.arange(n)


def runs(*cases, name="runs", timed=True):
    return Column(
        [np.asarray(c, dtype=float) for c in cases],
        [times(len(c)) if timed else None for c in cases],
        name,
    )


class Reader:
    """a read of the record: ``runs.q`` and ``more.q`` are runs' rows, ``kp`` a value of the system;
    the keys each read was given are kept"""

    def __init__(self, **labels):
        self.labels = labels or {"runs": (A, B), "more": (C,)}
        self.keys = []

    def __call__(self, path, keys=None):
        self.keys.append((path, keys))
        if path == "kp":
            return 3.0
        label, _, column = path.partition(".")
        cases = self.labels[label]
        if column == "time":
            return Column([times(len(c)) for c in cases], [times(len(c)) for c in cases], label)
        return runs(*cases, name=label)


def value(text, read=None):
    return parse(text).evaluate(read or Reader())


def refused(test, text, read=None, *fixes):
    with test.assertRaises(ExpressionError, msg=text) as said:
        value(text, read)
    message = str(said.exception)
    for fix in fixes:
        test.assertIn(fix, message, text)
    return message


class TestAColumnIsItsRows(unittest.TestCase):
    def test_a_reducer_given_a_column_reads_every_row(self):
        self.assertEqual(value("SUM(runs.q)"), sum(A) + sum(B))
        self.assertEqual(value("MAX(runs.q)"), 16.0)
        self.assertEqual(value("MIN(runs.q)"), 1.0)

    def test_the_end_value_is_a_position(self):
        self.assertEqual(value("SUM(runs.q[-1])"), 16.0 + 5.0)
        self.assertEqual(value("SUM(runs.q[0])"), 1.0 + 3.0)
        # (the mean of run means: not the rows pooled, 41 / 7)
        self.assertEqual(value("MEAN(MEAN(runs.q[-4:], by=run))"), np.mean([np.mean(A[-4:]), np.mean(B[-4:])]))

    def test_a_whole_value_is_one_number(self):
        one = Reader(runs=(A,))
        refused(self, "runs.q", one, "runs.q[-1]", "MEAN(runs.q)")  # (one run, five rows)
        self.assertEqual(value("runs.q[-1]", one), 16.0)
        self.assertEqual(value("runs.q[-1] * 2 - kp", one), 29.0)
        self.assertEqual(value("runs.q[0]", Reader(runs=([7.0],))), 7.0)
        self.assertEqual(value("runs.q", Reader(runs=([7.0],))), 7.0)  # (one run of one row)
        refused(self, "runs.q[-1]", None, "SUM(runs.q[-1])", "MEAN(runs.q[-1])")  # (two runs)
        refused(self, "runs.q[-1] + kp", None, "SUM(", "MEAN(")


class TestRunByRun(unittest.TestCase):
    """over several runs: with no ``by=``, every row pooled; ``by=run``, one value per run, which an
    enclosing reducer reduces"""

    def test_the_mean_of_run_means(self):
        self.assertEqual(value("MEAN(MEAN(runs.q, by=run))"), np.mean([np.mean(A), np.mean(B)]))
        self.assertNotEqual(value("MEAN(MEAN(runs.q, by=run))"), np.mean(A + B))  # (not the rows pooled)

    def test_sum_max_and_min_over_several_runs_are_the_total_and_the_extremes(self):
        self.assertEqual(value("SUM(runs.q)"), np.sum(A) + np.sum(B))
        self.assertEqual(value("MAX(runs.q)"), max(max(A), max(B)))
        self.assertEqual(value("MIN(runs.q)"), min(min(A), min(B)))

    def test_rss_and_ss_over_several_runs_are_pooled(self):
        rows = np.array(A + B)
        self.assertAlmostEqual(value("RSS(runs.q)"), math.sqrt(np.sum(rows**2)), places=12)
        self.assertAlmostEqual(value("SS(runs.q)"), np.sum(rows**2), places=9)

    def test_an_enclosing_reducer_reduces_the_values_per_run(self):
        means = [np.mean(A), np.mean(B)]
        self.assertEqual(value("MAX(MEAN(runs.q, by=run))"), max(means))
        self.assertEqual(value("MIN(MEAN(runs.q, by=run))"), min(means))
        self.assertEqual(value("SUM(MAX(runs.q, by=run))"), 16.0 + 5.0)
        self.assertEqual(value("MEAN(MAX(runs.q, by=run))"), (16.0 + 5.0) / 2)
        self.assertEqual(value("MEAN(MEAN(runs.q, by=run))"), np.mean(means))
        self.assertAlmostEqual(value("SUM(MEAN(runs.q, by=run) * 2)"), 2 * sum(means), places=12)

    def test_a_floor_given_beside_the_values_per_run_is_one_more_value(self):
        # (the enclosing reducer reduces the runs' values and what is given beside them)
        means = [np.mean(A), np.mean(B)]
        self.assertEqual(value("MAX(MEAN(runs.q, by=run), 0.05)"), max(means))
        self.assertEqual(value("MAX(MEAN(runs.q, by=run), 100)"), 100.0)
        # (the floor of the mean of run means: reduce them first)
        self.assertEqual(value("MAX(MEAN(MEAN(runs.q, by=run)), 0.05)"), np.mean(means))
        self.assertEqual(value("MAX(MEAN(runs.q[-3:], by=run), 0.05)"), max(np.mean(A[-3:]), np.mean(B[-3:])))

    def test_by_run_over_two_labels_takes_every_run_once(self):
        every = [np.mean(A), np.mean(B), np.mean(C)]
        self.assertAlmostEqual(value("MEAN(MEAN(runs.q, more.q, by=run))"), np.mean(every), places=12)
        # (each label's mean of run means, then their mean)
        self.assertAlmostEqual(
            value("(MEAN(MEAN(runs.q, by=run)) + MEAN(more.q)) / 2"), (np.mean(every[:2]) + every[2]) / 2, places=12
        )

    def test_arithmetic_around_and_inside_reducers(self):
        mean = np.mean([np.mean(A), np.mean(B)])
        self.assertAlmostEqual(value("MEAN(MEAN(runs.q, by=run)) * 2 + 0.1*kp**2"), 2 * mean + 0.9, places=12)
        self.assertAlmostEqual(value("SQRT(MEAN(MEAN(runs.q, by=run)))"), math.sqrt(mean), places=12)
        # (a run's rows minus its own mean: each run's sum of them is 0)
        self.assertAlmostEqual(value("MAX(ABS(SUM(runs.q - MEAN(runs.q, by=run), by=run)))"), 0.0, places=12)
        self.assertAlmostEqual(value("MEAN(MEAN(runs.q * 2 - kp, by=run))"), 2 * mean - 3.0, places=12)

    def test_int_integrates_each_run_along_its_own_time(self):
        each = [_trap(A, times(5)), _trap(B, times(3))]
        self.assertAlmostEqual(value("SUM(INT(runs.q, by=run))"), sum(each), places=12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(value("INT(runs.q)"), value("SUM(INT(runs.q, by=run))"))  # (their sum)
        self.assertAlmostEqual(value("MEAN(INT(runs.q, by=run))"), np.mean(each), places=12)
        self.assertAlmostEqual(value("MAX(INT(runs.q, by=run), 0.5)"), max(each), places=12)
        self.assertAlmostEqual(value("INT(runs.q)", Reader(runs=(A,))), each[0], places=12)
        # (INT integrates rows over time: a value per run, or a number, has none)
        refused(self, "INT(MEAN(runs.q, by=run))", None, "INT")
        refused(self, "INT(kp)", None, "INT")

    def test_int_over_rows_selected_by_position_and_time(self):
        self.assertAlmostEqual(
            value("INT(runs.q[-3:])", Reader(runs=(A,))), _trap(A[-3:], times(5)[-3:]), places=12
        )
        self.assertAlmostEqual(
            value("INT(runs.q[time=0.1:0.3])", Reader(runs=(A,))), _trap(A[1:4], times(5)[1:4]), places=12
        )

    def test_the_removed_spellings_of_round_four_now_read_by_the_rule(self):
        # (RMS, PEAK, LAST, FIRST as the rule spells them, against numpy)
        rms = [math.sqrt(np.mean(np.square(A))), math.sqrt(np.mean(np.square(B)))]
        self.assertAlmostEqual(value("SUM(SQRT(MEAN(runs.q**2, by=run)))"), sum(rms), places=12)
        self.assertAlmostEqual(value("SQRT(MEAN(runs.q**2))", Reader(runs=(A,))), rms[0], places=12)
        self.assertEqual(value("MAX(ABS(runs.q - 10))"), 9.0)
        self.assertEqual(value("SUM(runs.q[-1])"), A[-1] + B[-1])
        self.assertEqual(value("SUM(runs.q[0])"), A[0] + B[0])

    def test_a_registered_reducer_follows_the_rule(self):
        try:
            function("TOP2")(lambda values: float(np.sum(np.sort(values)[-2:])))
            per_run = [8.0 + 16.0, 3.0 + 5.0]
            self.assertEqual(value("MEAN(TOP2(runs.q, by=run))"), np.mean(per_run))
            self.assertEqual(value("TOP2(TOP2(runs.q, by=run))"), sum(sorted(per_run)[-2:]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual(value("TOP2(runs.q)"), 16.0 + 8.0)  # (every row of both runs)
            self.assertEqual(value("TOP2(kp, 1, 2)"), 5.0)
        finally:
            FUNCTIONS.pop("TOP2", None)


class TestTheRemovedNames(unittest.TestCase):
    def test_each_removed_name_is_refused_naming_its_spelling(self):
        for text, fix in (
            ("AVG(runs.q[-3:])", "MEAN(runs.q[-3:])"),
            ("avg(runs.q)", "MEAN(runs.q)"),
            ("RMS(runs.q)", "SQRT(MEAN(runs.q**2))"),
            ("PEAK(runs.q)", "MAX(ABS(runs.q))"),
            ("LAST(runs.q)", "runs.q[-1]"),
            ("first(runs.q)", "runs.q[0]"),
            ("SUM(AVG(runs.q)) + kp", "MEAN(runs.q)"),
        ):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn(fix, str(said.exception), text)

    def test_each_spelling_named_reads_what_the_name_read_for_one_run(self):
        one = Reader(runs=(A,))
        self.assertEqual(value("MEAN(runs.q)", one), np.mean(A))
        self.assertAlmostEqual(value("SQRT(MEAN(runs.q**2))", one), math.sqrt(np.mean(np.square(A))), places=12)
        self.assertEqual(value("MAX(ABS(runs.q))", one), 16.0)
        self.assertEqual((value("runs.q[-1]", one), value("runs.q[0]", one)), (16.0, 1.0))


class TestRowsByTime(unittest.TestCase):
    def test_a_window_holds_both_ends_within_round_off(self):
        # (0.1 * 3 is 0.30000000000000004: the row at 0.3 is in the window that ends at 0.3)
        got = value("MEAN(MEAN(runs.q[time=0.1:0.3], by=run))")
        self.assertEqual(got, np.mean([np.mean(A[1:4]), np.mean(B[1:3])]))

    def test_an_open_end_or_minus_one_is_the_end(self):
        want = np.mean([np.mean(A[2:]), np.mean(B[2:])])
        self.assertEqual(value("MEAN(MEAN(runs.q[time=0.2:], by=run))"), want)
        self.assertEqual(value("MEAN(MEAN(runs.q[time=0.2:-1], by=run))"), want)
        self.assertEqual(value("MEAN(MEAN(runs.q[time=:0.1], by=run))"), np.mean([np.mean(A[:2]), np.mean(B[:2])]))

    def test_one_time_is_the_row_at_that_time(self):
        self.assertEqual(value("SUM(runs.q[time=0.2])"), 4.0 + 5.0)
        refused(self, "SUM(runs.q[time=0.25])", None, "0.25")

    def test_a_window_a_run_has_no_row_in_is_refused_naming_its_times(self):
        refused(self, "MEAN(runs.q[time=0.3:])", None, "0.2")  # (b ran to 0.2)

    def test_a_negative_time_other_than_the_end_is_refused_naming_positions(self):
        for text in ("MEAN(runs.q[time=-2:])", "MEAN(runs.q[time=-1])", "MEAN(runs.q[time=-1:])"):
            refused(self, text, None, "runs.q[-10:]")

    def test_a_run_that_recorded_no_time_is_selected_by_position(self):
        read = lambda path, keys=None: runs([1.0, 2.0], [3.0], timed=False, name="pts")
        refused(self, "MEAN(pts.q[time=0:])", read, "pts.q[-1]")
        self.assertEqual(value("MEAN(MEAN(pts.q, by=run))", read), np.mean([1.5, 3.0]))

    def test_time_and_a_position_in_one_bracket(self):
        # (the window first, then the position within it)
        self.assertEqual(value("SUM(runs.q[-1, time=:0.2])"), 4.0 + 5.0)
        self.assertEqual(value("SUM(runs.q[time=:0.2][-1])"), 4.0 + 5.0)

    def test_a_mask_selects_rows_and_a_run_it_keeps_none_of_drops_out(self):
        self.assertEqual(value("SUM(runs.q[runs.q > 4])"), 8.0 + 16.0 + 5.0)
        self.assertEqual(value("MEAN(runs.q[runs.q > 6])"), np.mean([8.0, 16.0]))  # (b kept none)
        self.assertEqual(value("SUM(runs.q[runs.q > 100])"), 0.0)
        refused(self, "MEAN(runs.q[runs.q > 100])", None, "no value")


class TestKeysAndPatterns(unittest.TestCase):
    def test_run_keys_go_to_the_read_and_time_is_applied_to_the_rows(self):
        read = Reader()
        value("SUM(runs.q[-1, outer=-2, inner=:, time=0.1:])", read)
        (path, keys), = [k for k in read.keys if k[0] == "runs.q"]
        self.assertEqual(sorted(keys), ["inner", "outer"])
        self.assertEqual((keys["outer"], keys["inner"]), (("at", -2), ("range", None, None)))
        read = Reader()
        value("SUM(runs.q[case=1:3, nth=0])", read)
        self.assertEqual(read.keys[0][1], {"case": ("range", 1, 3), "nth": ("at", 0)})

    def test_a_key_is_a_whole_number_a_range_or_all(self):
        for text in ("SUM(runs.q[outer=*])", "SUM(runs.q[outer=a])", "SUM(runs.q[outer=0.5])", "SUM(runs.q[outer=1:2:3])"):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn("outer=:", str(said.exception), text)

    def test_a_key_selects_runs_of_a_label_not_a_value_of_the_system(self):
        refused(self, "kp[outer=-1] + 1", None, "a label")

    def test_patterns_match_any_part_of_a_label(self):
        self.assertEqual(parse("SUM(*sims*.q)").paths, ("*sims*.q",))
        self.assertEqual(parse("SUM(sims_*.q) + SUM(*_hot.q) + MEAN(*.q)").paths, ("sims_*.q", "*_hot.q", "*.q"))
        self.assertEqual(parse("SUM(run_*a.q)").paths, ("run_*a.q",))
        self.assertEqual(parse("MEAN(sims_*.q[-1, outer=-1])").paths, ("sims_*.q",))

    def test_a_product_is_written_apart_from_a_label(self):
        self.assertEqual(parse("w * runs.q[-1] + runs.q[-1]*2 + 2*kp + kp*.5 + kp**2").paths, ("w", "runs.q", "kp"))
        self.assertEqual(parse("SUM(w*runs.q)").paths, ("w*runs.q",))  # (no space: a pattern)

    def test_a_double_star_is_refused_naming_one(self):
        for text in ("SUM(**.q)", "SUM(run_**.q)"):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn("*", str(said.exception))
            self.assertIn("any part of a label", str(said.exception), text)

    def test_a_star_after_a_dot_says_where_a_pattern_goes(self):
        with self.assertRaises(ExpressionError) as said:
            parse("MEAN(outer.sims_*.q)")
        self.assertIn("sims_*.q[outer=", str(said.exception))

    def test_a_step_written_into_a_label_pattern_names_the_key(self):
        for text in ("MEAN(sims_-1_*.q)", "MEAN(sims_{ITER}.q)"):
            with self.assertRaises(ExpressionError, msg=text) as said:
                parse(text)
            self.assertIn("[outer=-1]", str(said.exception), text)


if __name__ == "__main__":
    unittest.main()
