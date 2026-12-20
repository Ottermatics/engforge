"""A problem's pass of pre signals is laid out when it is built: in the order the signals are
declared, each a copy of its class's root (a field copied from a field) or the signal itself (any
other source). A pass then reads no signal table, mapped or not (each signal is its own context while
mapping). It writes exactly what the loop over the table writes; when the problem is built again in
the middle of a pass, the loop runs."""

import contextlib
import unittest
from unittest import mock

import attrs

from engforge.access import mapping, tally as the_tally
from engforge.problem import settle
from engforge.problem.compiled import Plan
from engforge.problem import Scope
from engforge.problem.graph import graph

import examples.design_offdesign as dod
import examples.balanced_network as bn


def network():
    m = bn.Manifold(branches=bn.Branches(), pump=bn.Pump())
    for name, K in (("coarse", 0.5), ("medium", 1.5), ("fine", 4.0)):
        m.branches[name] = bn.Branch(K=K)
    return m


def fields(system) -> list:
    """every number and text field of what `system` reaches but its name (each object is given a
    new one), in walk order (repr: exact)"""
    out = []
    for prefix, c in graph.walk(system):
        values = [(a.name, c.__dict__.get(a.name)) for a in attrs.fields(type(c)) if a.name != "name"]
        out.append((prefix, [(n, repr(v)) for n, v in values if isinstance(v, (int, float, str, type(None)))]))
    return out


class Reads:
    """count the reads of a run's selected signals (`Plan.signals`)"""

    def __enter__(self):
        self.n = 0
        real = Plan.signals

        def counted(plan):
            self.n += 1
            return real.fget(plan)

        self._patch = mock.patch.object(Plan, "signals", property(counted))
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


class TestCompiledPass(unittest.TestCase):
    def test_a_pass_reads_no_signal_table(self):
        s = dod.spool(theta=1.0, A_t=0.3, S_t=1.0)
        with Scope(s, {"combos": "design"}, root=True) as pb:
            with Reads() as reads:
                settle.apply_pre_signals(pb)
        self.assertEqual(reads.n, 0)

    def test_a_pass_reads_no_signal_table_at_any_log_level(self):
        s = dod.spool(theta=1.0, A_t=0.3, S_t=1.0)
        with mock.patch.object(Scope, "log_level", 1):  # (the run logs each signal)
            with Scope(s, {"combos": "design"}, root=True) as pb:
                with Reads() as reads:
                    settle.apply_pre_signals(pb)
        self.assertEqual(reads.n, 0)

    def test_a_pass_writes_what_the_loop_writes(self):
        for make, combos, change in (
            (lambda: dod.spool(theta=1.0, A_t=0.3, S_t=1.0), "design", ("A_t", 0.25)),
            (network, "balance", ("dP", 7.5)),
        ):
            after = []
            for mapped in (False, True):  # (a mapped pass runs the loop)
                system = make()
                with Scope(system, {"combos": combos}, root=True) as pb:
                    setattr(system, *change)
                    with mapping() if mapped else contextlib.nullcontext():
                        settle.apply_pre_signals(pb)
                    after.append(fields(system))
            self.assertEqual(after[0], after[1], combos)  # bit for bit

    def test_a_solve_is_the_same_through_the_loop(self):
        for make, combos, answer in (
            (lambda: dod.spool(theta=1.0, A_t=0.3, S_t=1.0), "design", lambda s: (s.A_t, s.S_t)),
            (network, "balance", lambda m: (m.dP,)),
        ):
            out = []
            for mapped in (False, True):
                system = make()
                with mapping() if mapped else contextlib.nullcontext():
                    res = system.solve(combos=combos)()
                out.append((answer(system), res["output"][0]["ans"].nfev))
            self.assertEqual(out[0], out[1], combos)  # bit for bit

    def test_a_mapped_pass_reads_no_signal_table_either(self):
        the_tally.clear()
        s = dod.spool(theta=1.0, A_t=0.3, S_t=1.0)
        with Scope(s, {"combos": "design"}, root=True) as pb:
            with mapping() as tally:
                with Reads() as reads:
                    settle.apply_pre_signals(pb)
        self.assertEqual(reads.n, 0)
        signals = {name for (cls, name) in tally.rows if name.startswith("s_")}
        self.assertEqual(len(signals), len(pb.plan._pre_pass.signals))


if __name__ == "__main__":
    unittest.main()
