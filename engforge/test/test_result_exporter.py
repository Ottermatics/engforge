"""Tests for the Result extension seam (ResultExporter + Result.save()).

The seam lets an optional downstream install (e.g. engforge-data) re-attach a
store/serializer to a Result without core importing any heavy dependency. Core
ships zero concrete exporters, so Result.save() is a no-op by default and never
raises on an exporter failure.
"""

import unittest

from engforge.results import Result, Case, ResultExporter


class _DummyExporter(ResultExporter):
    name = "dummy"

    def __init__(self):
        self.called = []

    def export(self, result):
        self.called.append(result)
        return len(result.cases)


class _FailingExporter(ResultExporter):
    name = "boom"

    def export(self, result):
        raise RuntimeError("boom")


class _DisabledExporter(ResultExporter):
    name = "disabled"

    def __init__(self):
        self.called = []

    def check_config(self):
        return False

    def export(self, result):
        self.called.append(result)


class TestResultExporter(unittest.TestCase):
    def _result(self, n=2) -> Result:
        r = Result(system=None)
        for i in range(n):
            c = r.new_case({"x": i})
            c.record({"y": i * 2})
        return r

    def test_result_has_exporters_list(self):
        self.assertEqual(self._result().exporters, [])

    def test_no_exporters_is_noop(self):
        # no exporters attached -> no-op, no error, empty result list
        self.assertEqual(self._result().save(), [])

    def test_exporter_called_with_result(self):
        r = self._result(3)
        ex = _DummyExporter()
        r.exporters.append(ex)
        out = r.save()
        self.assertEqual(len(ex.called), 1)
        self.assertIs(ex.called[0], r)
        self.assertEqual(out, [3])

    def test_failing_exporter_does_not_break_others(self):
        r = self._result()
        good = _DummyExporter()
        r.exporters.extend([_FailingExporter(), good])
        out = r.save()  # must not raise
        self.assertEqual(len(good.called), 1)
        self.assertEqual(out, [2])  # only the good exporter's return

    def test_check_config_gates_export(self):
        r = self._result()
        dis = _DisabledExporter()
        r.exporters.append(dis)
        r.save()
        self.assertEqual(dis.called, [])

    def test_subclasses_registry(self):
        subs = ResultExporter.subclasses()
        self.assertIn(_DummyExporter, subs)
        self.assertIn(_FailingExporter, subs)


if __name__ == "__main__":
    unittest.main()
