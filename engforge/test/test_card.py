"""Responses and the problem card (Phase E): `pb.jacobian(of=, wrt=)` differences a problem's
outputs against its inputs on an evaluation of its own; `pb.card()` is one observed evaluation plus
the nudges, read as the problem's structure (degrees of freedom, structural rank, blocks in order,
loops) and findings in plain sentences, with who wrote what, which functions are covered, specified
(confirmed or not) or flagged, and what spec checks found. Nothing here changes the system."""

import math
import os
import subprocess
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.properties import system_property
from engforge.problem_graph import graph
from engforge.inspection import MapWarning

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from examples.ready.spool import spool, M  # noqa: E402
from examples.ready.fixed_point import coupled  # noqa: E402

warnings.simplefilter("ignore", MapWarning)


@forge
class Tank(System):
    """dh/dt = q - h: the state is read by its own rate, which is no loop of the solve"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class TwoWriters(System):
    """a signal and a procedure both write `c`"""

    a: float = field(default=1.0)
    c: float = field(default=0.0)
    copy = Signal.define("c", "a")

    @Solver.procedure
    def also(self):
        self.c = 2.0 * self.a


@forge
class Stated(System):
    """statements the card checks: `odd` reads `b` though it states `a` only; `stash` writes `c`
    though it states `b`, and states `d`, which it never writes"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    c: float = field(default=0.0)
    d: float = field(default=0.0)

    @system_property(reads=["a"])
    def odd(self) -> float:
        return self.__dict__["a"] + self.__dict__["b"]  # opaque (flagged); actually reads a and b

    @system_property(reads=["a"])
    def honest(self) -> float:
        return self.__dict__["a"] * 2.0  # opaque (flagged); actually reads only a

    @Solver.procedure(writes=["b", "d"])
    def stash(self):
        self.c = 3.0
        self.b = 2.0


def state(system) -> dict:
    """every field value the system reaches, by path"""
    return {
        d["path"]: getattr(graph.instance(n[0]), n[1])
        for n, d in graph.map(system, stance="optimistic").nodes(data=True)
        if d["kind"] == "field"
    }


class TestJacobian(unittest.TestCase):
    def test_jacobian_matches_hand_difference(self):
        sp = spool()
        jac = sp.jacobian(combos="design")
        self.assertEqual(list(jac.index), ["continuity", "shaft"])
        self.assertEqual(list(jac.columns), ["turb.A_t", "turb.S_t"])
        PR = 1.0 + 4.5 - 0.5  # the compressor's pressure ratio at N = W = 1, signalled to the turbine
        self.assertAlmostEqual(jac.loc["continuity", "turb.A_t"], -PR, places=5)  # W - A_t*PR/sqrt(theta)
        self.assertAlmostEqual(jac.loc["shaft", "turb.S_t"], 1.0 - PR**-M, places=5)
        self.assertAlmostEqual(jac.loc["continuity", "turb.S_t"], 0.0, places=9)
        self.assertAlmostEqual(jac.loc["shaft", "turb.A_t"], 0.0, places=9)

    def test_jacobian_wrt_non_unknown(self):
        sp = spool()
        jac = sp.jacobian(of=["continuity", "turb.flow_capacity"], wrt=["turb.theta"], combos="design")
        # flow_capacity = A_t PR / sqrt(theta): d/dtheta = -A_t PR / 2 at theta = 1
        self.assertAlmostEqual(jac.loc["turb.flow_capacity", "turb.theta"], -0.3 * 5.0 / 2.0, places=5)
        self.assertAlmostEqual(jac.loc["continuity", "turb.theta"], 0.3 * 5.0 / 2.0, places=5)

    def test_jacobian_leaves_problem_state(self):
        sp = spool()
        before = state(sp)
        pb = sp.solve(combos="offdesign")
        jac = pb.jacobian()
        self.assertEqual(state(sp), before)  # every nudge was put back
        self.assertIsNone(pb.result)  # the problem itself never ran: no rows, no answer
        self.assertEqual(jac.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(jac.to_numpy())))

    def test_non_numeric_inputs_and_outputs_skipped_and_listed(self):
        @forge
        class Mixed(System):
            x: float = field(default=1.0)
            n: int = field(default=2)
            label: str = field(default="a")

            @system_property
            def y(self) -> float:
                return self.x * self.n

            @system_property
            def tag(self) -> str:
                return self.label

        jac = Mixed().jacobian(of=["y", "tag"], wrt=["x", "n", "label"])
        self.assertEqual(list(jac.index), ["y"])
        self.assertEqual(list(jac.columns), ["x"])
        self.assertAlmostEqual(jac.loc["y", "x"], 2.0, places=6)
        self.assertEqual(jac.attrs["skipped"], {"of": ["tag"], "wrt": ["n", "label"], "driven": []})


class TestCard(unittest.TestCase):
    def test_card_spool_design(self):
        card = spool().card(combos="design")
        self.assertEqual((card.dof, card.rank), (0, 2))
        self.assertEqual(sorted(card.blocks), [(("continuity",), ("turb.A_t",)), (("shaft",), ("turb.S_t",))])
        self.assertFalse([f for f in card.findings if "degrees of freedom" in f])
        self.assertEqual(card.colors, 1)  # the two unknowns move different equations: one group

    def test_card_spool_offdesign(self):
        card = spool().card(combos="offdesign")
        self.assertEqual((card.dof, card.rank), (0, 2))
        self.assertEqual(card.blocks, [(("continuity", "shaft"), ("N", "W"))])
        self.assertEqual(card.colors, 2)

    def test_card_spool_both(self):
        card = spool().card(combos="design,offdesign")
        self.assertEqual((card.dof, card.rank), (2, 2))
        self.assertTrue(any("more unknowns than equations" in f for f in card.findings), card.findings)

    def test_card_prints(self):
        text = str(spool().card(combos="design"))
        for word in ("unknowns", "equations", "DOF 0", "rank 2", "block", "writers", "functions"):
            self.assertIn(word, text)

    def test_card_fixed_point_loop(self):
        card = coupled().card()
        loop = [lp for lp in card.loops if "A.a" in lp and "B.b" in lp]
        self.assertTrue(loop, card.loops)
        self.assertTrue(any("loop" in f for f in card.findings), card.findings)

    def test_card_march_no_state_loops(self):
        card = Tank().card(dxdt=0)  # the rate -> state edge of an integrator is cut for loops
        self.assertEqual(card.loops, [])

    def test_card_two_writers_finding(self):
        card = TwoWriters().card()
        self.assertEqual(sorted(card.writers["c"]), ["also", "copy"])
        self.assertTrue(any("c is written by" in f and "also" in f and "copy" in f for f in card.findings), card.findings)

    def test_card_leaves_the_system(self):
        sp = spool()
        before = state(sp)
        spool_card = sp.card(combos="offdesign")
        self.assertEqual(state(sp), before)
        self.assertIsNotNone(spool_card.incidence)

    def test_card_same_in_two_processes(self):
        code = (
            "import sys, warnings; warnings.simplefilter('ignore'); sys.path.insert(0, '.');"
            "from examples.ready.spool import spool;"
            "print(str(spool().card(combos='offdesign')))"
        )
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        texts = [
            subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=600).stdout
            for _ in range(2)
        ]
        cards = [t[t.index("Spool"):] for t in texts]  # (past the startup log)
        self.assertTrue(cards[0].strip())
        self.assertEqual(cards[0], cards[1])


@forge
class IntReader(System):
    """a getter that reads an int field it does not state (`uses_n` in the open, `opaque_n` through
    storage): the card must contradict reads=["a"], not confirm it (review of E/F: B4, B6)"""

    a: float = field(default=1.0)
    n: int = field(default=3)

    @system_property(reads=["a"])
    def uses_n(self) -> float:
        return self.a * self.n  # covered; the source cross-check catches the unstated int read

    @system_property(reads=["a"])
    def opaque_n(self) -> float:
        return self.a * self.__dict__["n"]  # flagged; the int nudge catches the unstated read


class TestIntFieldStatements(unittest.TestCase):
    def test_an_unstated_int_read_is_contradicted_not_confirmed(self):
        card = IntReader().card()
        text = "\n".join(card.findings)
        self.assertEqual(card.functions["IntReader.uses_n"], "specified, contradicted")
        self.assertEqual(card.functions["IntReader.opaque_n"], "specified, contradicted")
        self.assertIn("IntReader.uses_n reads n", text)  # the source reads it
        self.assertIn("IntReader.opaque_n reads n", text)  # a nudge of n moved it

    def test_a_contradicted_statement_does_not_confirm_in_the_map(self):
        s = IntReader()
        card = s.card()
        self.assertFalse(any("reads" in parts for parts in card.confirmed.values()))


class TestSpecChecks(unittest.TestCase):
    def test_spec_checks_findings(self):
        card = Stated().card()
        text = "\n".join(card.findings)
        self.assertIn("Stated.odd reads b", text)  # outside its reads= (a nudge of b moved it)
        self.assertIn("Stated.stash writes c", text)  # outside its writes=
        self.assertIn("Stated.stash states it writes d", text)  # stated, never seen
        self.assertEqual(card.functions["Stated.honest"], "specified, confirmed")
        self.assertEqual(card.functions["Stated.odd"], "specified, contradicted")

    def test_confirmed_spec_gains_no_assumed_edges(self):
        s = Stated()
        card = s.card()
        m = graph.map(s, problem=card)  # the card's checks confirm what they confirmed
        at = {d["path"]: n for n, d in m.nodes(data=True)}
        assumed = lambda name: [k for _, _, k in m.in_edges(at[name], keys=True) if k == ("read", "assumed")]
        self.assertEqual(assumed("honest"), [])  # confirmed: its statement stands
        self.assertTrue(assumed("odd"))  # contradicted: still assumed to read everything


@forge
class IntDefault(System):
    """a float unknown whose default (and current value) is the int 2: it must still be
    differentiated (review of E/F: B5)"""

    x: float = field(default=2)
    four: float = field(default=4.0)
    solve_x = Solver.declare_var("x")
    balance = Solver.con_eq("x_squared", "four")

    @system_property
    def x_squared(self) -> float:
        return self.x * self.x


class TestReviewOfEF(unittest.TestCase):
    def test_a_float_unknown_holding_an_int_is_differentiated(self):  # B5
        card = IntDefault().card()
        self.assertEqual(card.unknowns, ["x"])
        self.assertNotIn("x", card.jacobian.attrs["skipped"]["wrt"])
        self.assertGreaterEqual(card.rank, 1)
        self.assertFalse(any("no unknown moves" in f for f in card.findings))

    def test_card_and_jacobian_inside_the_open_block(self):  # B7
        with spool().solve(combos="offdesign") as pb:
            jac = pb.jacobian()
            card = pb.card()
        self.assertEqual(len(card.unknowns), 2)  # not 0 / "overdetermined"
        self.assertGreaterEqual(card.rank, 1)
        self.assertEqual(jac.shape[1], 2)
        self.assertEqual(sorted(jac.columns), sorted(card.unknowns))

    def test_card_and_jacobian_leave_a_coupled_system_as_found(self):  # B3
        c = coupled()
        fields = lambda: {
            (id(cm), f): getattr(cm, f)
            for _, cm in graph.walk(c)
            for f in list(cm.__dict__)
            if f.endswith("_in")
        }
        before = fields()
        c.card()
        c.jacobian()
        self.assertEqual(before, fields())  # the entry settle is put back; nothing is left changed

    def test_jacobian_notes_a_signal_driven_input(self):  # B9
        jac = spool().jacobian(of=["comp.PR"], wrt=["comp.N", "N"], combos="design")
        self.assertIn("comp.N", jac.attrs["skipped"]["driven"])  # overwritten by the signal 'speed'
        self.assertNotIn("N", jac.attrs["skipped"]["driven"])


if __name__ == "__main__":
    unittest.main()
