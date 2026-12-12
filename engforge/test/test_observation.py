"""The write-spine (Phase C): inside `graph.observe()` every field write is recorded against the
code that made it (a procedure, a signal), same-value writes included; off, nothing is recorded and
behaviour is unchanged (the hooks only add one bool check)."""

import unittest

from engforge import System, forge, field, Solver, Signal
from engforge.problem_graph import graph


@forge
class Writer(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)

    set_c = Signal.define("c", "b")  # target c <- source b

    @Solver.procedure(writes=["b"])
    def set_b_proc(self):
        self.b = 2 * self.a


class TestWriteSpine(unittest.TestCase):
    def test_off_records_nothing(self):
        Writer().eval()()  # no observe context
        self.assertFalse(graph.observing)
        self.assertIsNone(graph._records)

    def test_procedure_write_attributed(self):
        with graph.observe() as rec:
            Writer().eval()()
        proc_b = [
            m for (m, inst, fld, changed) in rec
            if m and m[0] == "procedure" and fld == "b"
        ]
        self.assertTrue(proc_b, f"no procedure write of b in {rec}")
        self.assertTrue(any("set_b_proc" in str(m[1]) for m in proc_b))

    def test_signal_write_attributed(self):
        with graph.observe() as rec:
            Writer().eval()()
        sig_c = [
            m for (m, inst, fld, changed) in rec
            if m and m[0] == "signal" and fld == "c"
        ]
        self.assertTrue(sig_c, f"no signal write of c in {rec}")

    def test_same_value_write_seen(self):
        @forge
        class Same(System):
            x: float = field(default=5.0)

            @Solver.procedure(writes=["x"])
            def noop(self):
                self.x = self.x  # same value: record_change skips it, the hook still sees it

        with graph.observe() as rec:
            Same().eval()()
        same = [
            changed for (m, inst, fld, changed) in rec
            if fld == "x" and m and m[0] == "procedure"
        ]
        self.assertTrue(same, f"no procedure write of x seen: {rec}")
        self.assertIn(False, same)  # the same-value write is recorded with changed=False

    def test_marks_balanced_after_run(self):
        with graph.observe():
            Writer().eval()()
            self.assertEqual(graph._marks, [])  # every push was popped
        self.assertFalse(graph.observing)  # the context restored the flag

    def test_revert_writes_excluded(self):
        m = Writer()
        with graph.observe() as rec:
            graph.observe_write(m, "a", True)  # a forward write: recorded
            graph.restoring = True
            try:
                graph.observe_write(m, "a", True)  # a put-back: excluded
            finally:
                graph.restoring = False
        self.assertEqual(len([r for r in rec if r[2] == "a"]), 1)  # only the forward write


if __name__ == "__main__":
    unittest.main()
