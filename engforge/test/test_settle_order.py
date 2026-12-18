"""The pre signals of a problem run in an order where each comes after the signals that write what
it reads (what its source reads, as the problem map reads it), the declared order kept wherever it
already is one: a chain declared backwards settles in one pass. Where the reads make a loop, or a
read cannot be followed, the declared order stands (a coupled loop is iterated as declared). The
first settle tries the order: it is taken only where the declared order needs another pass and it
does not, so a loop the map does not see is iterated as declared too."""

import math
import unittest
import warnings
from unittest import mock

from engforge import System, Component, forge, field, Signal, Slot, Solver
from engforge import problem_context
from engforge.problem_context import ProblemExec
from engforge.problem_graph import graph
from engforge.properties import system_property


@forge
class Backwards(System):
    """c <- 3 b, declared before b <- 2 a: a pass in the declared order reads b before it is written"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "b3")
    to_b = Signal.define("b", "a2")

    @system_property
    def a2(self) -> float:
        return 2.0 * self.a

    @system_property
    def b3(self) -> float:
        return 3.0 * self.b


@forge
class Hidden(System):
    """b3 reads b through an alias the inspector cannot follow: the declared order stands"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "b3")
    to_b = Signal.define("b", "a2")

    @system_property
    def a2(self) -> float:
        return 2.0 * self.a

    @system_property
    def b3(self) -> float:
        me = self
        return 3.0 * getattr(me, "b")


_TABLE = {}  # a module's table a getter reads through: the problem map does not see that read


@forge
class Stage(Component):
    i: float = field(default=0.0)
    d: float = field(default=0.0)

    @system_property
    def o(self) -> float:
        return 0.93 * self.i + 0.05 * math.sin(self.i) + self.d


@forge
class Tap(Component):
    """its output reads the last stage's input through the module's table"""

    d: float = field(default=1.0)

    @system_property
    def o(self) -> float:
        return 0.93 * _TABLE["last"].i + self.d


@forge
class HiddenLoop(System):
    """P0 <- tap <- P2 <- P1 <- P0, declared backwards: a loop the map reads as a chain (the tap's
    read of P2 is through the table)"""

    P0: Stage = Slot.define(Stage)
    P1: Stage = Slot.define(Stage)
    P2: Stage = Slot.define(Stage)
    tap: Tap = Slot.define(Tap)
    s3 = Signal.define("P2.i", "P1.o")
    s2 = Signal.define("P1.i", "P0.o")
    s1 = Signal.define("P0.i", "tap.o")
    on = Solver.con_eq("P2.o", "tgt", combos="size")
    dv = Solver.declare_var("tap.d", combos="size")
    tgt: float = field(default=30.0)


@forge
class ClosedByProcedure(System):
    """e <- 0.93 c (declared first), c <- 0.97 b + 0.3, and a pre procedure b <- 0.93 e + ...: the
    signals alone are a chain out of order, the procedure closes them into a loop"""

    b: float = field(default=0.0)
    c: float = field(default=0.0)
    e: float = field(default=0.0)
    d: float = field(default=1.0)
    tgt: float = field(default=10.0)
    s_y = Signal.define("e", "c9")
    s_x = Signal.define("c", "b1")
    v = Solver.declare_var("d", combos="pl")
    eq = Solver.con_eq("c", "tgt", combos="pl")

    @Solver.procedure
    def close(self):
        self.b = 0.93 * self.e + 0.05 * math.sin(self.e) + self.d

    @system_property
    def c9(self) -> float:
        return 0.93 * self.c

    @system_property
    def b1(self) -> float:
        return 0.97 * self.b + 0.3


@forge
class Waking(Component):
    """the tap of a loop through the module's table that wakes when d passes 1"""

    d: float = field(default=0.5)

    @system_property
    def o(self) -> float:
        g = 0.93 if self.d > 1.0 else 0.0
        return g * _TABLE["last"].i + self.d


@forge
class WakingLoop(System):
    P0: Stage = Slot.define(Stage)
    P1: Stage = Slot.define(Stage)
    P2: Stage = Slot.define(Stage)
    tap: Waking = Slot.define(Waking)
    s3 = Signal.define("P2.i", "P1.o")
    s2 = Signal.define("P1.i", "P0.o")
    s1 = Signal.define("P0.i", "tap.o")
    on = Solver.con_eq("P2.o", "tgt", combos="size")
    dv = Solver.declare_var("tap.d", combos="size")
    tgt: float = field(default=30.0)


_RUNS = {"tally": 0}


@forge
class Tallied(System):
    """a chain declared backwards, and a pre procedure that counts its runs"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    e: float = field(default=0.0)
    to_c = Signal.define("c", "b3")
    to_b = Signal.define("b", "a2")

    @system_property
    def a2(self) -> float:
        return 2.0 * self.a + 0.2

    @system_property
    def b3(self) -> float:
        return 3.0 * self.b + 0.1

    @Solver.procedure
    def tally(self):
        _RUNS["tally"] += 1
        self.e = self.c + 1.0


def hidden_loop(d, tgt) -> HiddenLoop:
    last = Stage()
    _TABLE["last"] = last
    return HiddenLoop(P0=Stage(), P1=Stage(), P2=last, tap=Tap(d=d), tgt=tgt)


def tearDownModule():
    for cls in (Backwards, Hidden, Stage, Tap, HiddenLoop, ClosedByProcedure, Waking, WakingLoop, Tallied):
        graph.forget(cls)


def settle(system):
    """the values after one pass at a new input, and whether a second pass moved them (after a
    settle the declared order leaves something to move in, where a settling order is tried)"""
    from engforge import configuration

    with ProblemExec(system, {}, root=True) as pb:
        system.a = 1.25
        pb._propagate_settled(configuration.scope_open(pb))
        system.a = 1.5
        entries = configuration.scope_open(pb)
        pb.propagate()
        first = (system.b, system.c)
        moved = bool(pb._another_pass(entries))
        return first, moved, (system.b, system.c)


class TestSettleOrder(unittest.TestCase):
    """the settling order asked for (`problem_context.SETTLE_ORDER`)"""

    def setUp(self):
        patch = mock.patch.object(problem_context, "SETTLE_ORDER", True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_settling_order_is_asked_for(self):
        from engforge import reliability

        self.assertIs(reliability.default("settle_order"), reliability.Use.OPT_IN)
        with mock.patch.object(problem_context, "SETTLE_ORDER", reliability.default("settle_order") is reliability.Use.ON):
            first, moved, final = settle(Backwards())
        self.assertTrue(moved)  # (the declared order: c read b before b was written)
        self.assertEqual(final, (3.0, 9.0))
    def test_a_chain_declared_backwards_settles_in_one_pass(self):
        first, moved, final = settle(Backwards())
        self.assertEqual(first, (3.0, 9.0))
        self.assertFalse(moved)

    def test_the_order_changes_no_value(self):
        out = []
        for ordered in (True, False):
            with mock.patch.object(problem_context, "SETTLE_ORDER", ordered):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out.append(settle(Backwards())[2])
        self.assertEqual(out[0], out[1])

    def test_a_read_the_map_cannot_follow_keeps_the_declared_order(self):
        first, moved, final = settle(Hidden())
        self.assertTrue(moved)  # as declared: c read b before b was written
        self.assertEqual(final, (3.0, 9.0))

    def test_a_loop_the_map_does_not_see_is_iterated_as_declared(self):
        # (two solves a settling order through the loop ended some ulps away)
        for d, tgt in ((0.5226, 8.0), (1.5614, 22.0)):
            out = []
            for ordered in (True, False):
                with mock.patch.object(problem_context, "SETTLE_ORDER", ordered):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        s = hidden_loop(d, tgt)
                        s.solve(combos="size")()
                out.append((float(s.tap.d).hex(), float(s.P2.o).hex(), float(s.P0.i).hex()))
            self.assertEqual(out[0], out[1], (d, tgt))

    def test_a_loop_through_a_module_table_waking_in_the_solve_is_iterated_as_declared(self):
        for k in (0, 5, 11):
            tgt, d0 = 18.0 + 1.37 * k, 0.3 + 0.05 * k
            out = []
            for ordered in (True, False):
                with mock.patch.object(problem_context, "SETTLE_ORDER", ordered):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        last = Stage()
                        _TABLE["last"] = last
                        s = WakingLoop(P0=Stage(), P1=Stage(), P2=last, tap=Waking(d=d0), tgt=tgt)
                        s.solve(combos="size")()
                out.append((float(s.tap.d).hex(), float(s.P2.o).hex(), float(s.P0.i).hex()))
            self.assertEqual(out[0], out[1], (tgt, d0))

    def test_a_pass_with_pre_procedures_runs_them_as_declared(self):
        runs = []
        for ordered in (True, False):
            _RUNS["tally"] = 0
            with mock.patch.object(problem_context, "SETTLE_ORDER", ordered):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    Tallied().eval(a=[1.0, 2.0, 3.0])()
            runs.append(_RUNS["tally"])
        self.assertEqual(runs[0], runs[1])

    def test_a_loop_a_procedure_closes_is_iterated_as_declared(self):
        # (an evaluation and a solve a settling order through the loop ended some ulps away)
        for make, run in (
            (lambda: ClosedByProcedure(d=0.3 + 0.0371 * 32), lambda s: s.eval()()),
            (lambda: ClosedByProcedure(d=0.3 + 0.0371 * 33, tgt=2.0 + 0.23 * 33), lambda s: s.solve(combos="pl")()),
        ):
            out = []
            for ordered in (True, False):
                with mock.patch.object(problem_context, "SETTLE_ORDER", ordered):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        row = run(make()).dataframe.iloc[-1]
                out.append(tuple(float(row[k]).hex() for k in ("b", "c", "e", "d")))
            self.assertEqual(out[0], out[1])


if __name__ == "__main__":
    unittest.main()
