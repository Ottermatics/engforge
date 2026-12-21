"""The settle of the pre pass: a pass with no pre signal and no pre procedure runs nothing, so it is not
checked."""

import math
import unittest
import warnings
from unittest import mock

from engforge import System, forge, field, Signal, Slot, Solver, Time
from engforge import access
from engforge.problem import IllegalArgument, Scope, compiled, settle
from engforge.access import mapping
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.test.test_evaluate import Said
from engforge.test.test_time import Basin

CALLS = {}


def tick(name):
    """count a getter's run (a module function: the rule reads past it, the row stays known)"""
    CALLS[name] = CALLS.get(name, 0) + 1


@forge
class Bare(System):
    """no pre signal and no pre procedure: an unknown with its equation, and a level that fills"""

    x: float = field(default=0.0)
    h: float = field(default=0.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def gap(self) -> float:
        return self.x - 2.0

    @system_property
    def dh(self) -> float:
        return 1.0 - self.h


@forge
class Signalled(Bare):
    """Bare with one pre signal"""

    y: float = field(default=0.0)
    to_y = Signal.define("y", "fy")

    @system_property
    def fy(self) -> float:
        return 2.0 * self.x


@forge
class OutOfOrder(System):
    """c <- 2 b, declared before b <- a + 1: both from properties (no field-to-field alias)"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")
    to_b = Signal.define("b", "fb")

    @system_property
    def fc(self) -> float:
        tick("fc")
        return 2.0 * self.b

    @system_property
    def fb(self) -> float:
        tick("fb")
        return self.a + 1.0


@forge
class FeedsSignal(System):
    """z <- y + 1 reads y, which a pre procedure writes from x (as declared, signals run first)"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    z: float = field(default=0.0)
    to_z = Signal.define("z", "fz")

    @system_property
    def fz(self) -> float:
        return self.y + 1.0

    @Solver.procedure
    def make_y(self):
        self.y = 2.0 * self.x


@forge
class LoopBeside(System):
    """a <- k b + d and b <- a: a loop at rest at a = d / (1 - k) = 2; beside it z <- 3 w"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    k: float = field(default=0.5)
    d: float = field(default=1.0)
    w: float = field(default=2.0)
    z: float = field(default=0.0)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_z = Signal.define("z", "fz")

    @system_property
    def fa(self) -> float:
        tick("fa")
        return self.k * self.b + self.d

    @system_property
    def fb(self) -> float:
        tick("fb")
        return 1.0 * self.a

    @system_property
    def fz(self) -> float:
        tick("fz")
        return 3.0 * self.w


@forge
class Unfollowed(System):
    """OutOfOrder, where b's getter is one the rule cannot follow (it reads a by name)"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")
    to_b = Signal.define("b", "fb")

    @system_property
    def fc(self) -> float:
        return 2.0 * self.b

    @system_property
    def fb(self) -> float:
        return getattr(self, "a") + 1.0


@forge
class Kid(System):
    y: float = field(default=1.0)


@forge
class RunsAChild(System):
    """a pre procedure that runs a problem: what the child keeps, no row says"""

    kid: Kid = Slot.define(Kid)
    a: float = field(default=1.0)
    b: float = field(default=0.0)

    @Solver.procedure
    def ask(self):
        self.kid.eval()()
        self.b = self.a


@forge
class AsksAChild(System):
    """a signal from a getter that runs a problem"""

    kid: Kid = Slot.define(Kid)
    a: float = field(default=1.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")

    @system_property
    def fc(self) -> float:
        self.kid.eval()()
        return self.a


@forge
class HeldInAField(System):
    """a signal whose source reads a component held in a field that is no slot"""

    other: Kid = field(default=None)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")

    @system_property
    def fc(self) -> float:
        return self.other.y


@forge
class Empty(System):
    x: float = field(default=1.0)


@forge
class TwoWriters(System):
    """x is written by a signal (from y) and by a procedure, which writes y too: as declared, the
    signal runs first and the procedure's x stands"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    a: float = field(default=1.0)
    to_x = Signal.define("x", "fx")

    @system_property
    def fx(self) -> float:
        return 10.0 * self.y

    @Solver.procedure
    def both(self):
        self.y = self.a + 1.0
        self.x = self.a


@forge
class StatedRig(System):
    """a pre procedure that marches the held basin on and keeps it, its row stated (truly): a
    statement says what it reads and writes, not that it runs no problem"""

    basin: Basin = Slot.define(Basin)
    seen: float = field(default=0.0)

    @Solver.procedure(reads=["basin.h"], writes=["seen", "basin.h"])
    def leg(self):
        tick("leg")
        self.basin.simulate(dt=0.1, duration=0.5, revert=False)()
        self.seen = self.basin.h


@forge
class Gauge(System):
    """its level is a plain read of the basin it holds"""

    basin: Basin = Slot.define(Basin)
    q: float = field(default=1.0)

    @system_property
    def level(self) -> float:
        return self.basin.h + 0.0 * self.q


@forge
class MarchingGauge(Gauge):
    """its level marches the basin on and keeps it"""

    @system_property
    def level(self) -> float:
        tick("level")
        self.basin.simulate(dt=0.1, duration=0.5, revert=False)()
        return self.basin.h + 0.0 * self.q


@forge
class Panel(System):
    """a <- gauge.level, gauge.q <- 1 + 0 a: a loop through the gauge its slot holds (declared as a
    Gauge)"""

    gauge: Gauge = Slot.define(Gauge)
    a: float = field(default=0.0)
    to_a = Signal.define("a", "gauge.level")
    to_q = Signal.define("gauge.q", "fq")

    @system_property
    def fq(self) -> float:
        return 1.0 + 0.0 * self.a


@forge
class TwoLoops(System):
    """two loops in one system: a <- b / 2 + 1, b <- a (at rest at 2); p <- q / 4 + 3, q <- p (at 4)"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    p: float = field(default=0.0)
    q: float = field(default=0.0)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_p = Signal.define("p", "fp")
    to_q = Signal.define("q", "fq")

    @system_property
    def fa(self) -> float:
        tick("fa")
        return 0.5 * self.b + 1.0

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a

    @system_property
    def fp(self) -> float:
        tick("fp")
        return 0.25 * self.q + 3.0

    @system_property
    def fq(self) -> float:
        return 1.0 * self.p


@forge
class Accumulates(System):
    """a pre procedure that counts its runs: it reads what it writes, a loop of one"""

    n: int = field(default=0)

    @Solver.procedure
    def bump(self):
        self.n += 1


@forge
class Amplified(System):
    """a loop (dp1 = s / 1.3, its last bits dithering on the grid of 101325) and, declared first,
    z = (dp1 - 12.5 / 1.3) * 1e12: a value fed by the loop that amplifies what it still moves"""

    dp1: float = field(default=0.0)
    dp2: float = field(default=0.0)
    s: float = field(default=12.5)
    z: float = field(default=0.0)
    to_z = Signal.define("z", "fz")
    to1 = Signal.define("dp1", "f1")
    to2 = Signal.define("dp2", "f2")

    @system_property
    def fz(self) -> float:
        return (self.dp1 - 12.5 / 1.3) * 1e12

    @system_property
    def f1(self) -> float:
        return (101325.0 + self.s - 0.3 * self.dp2) - 101325.0

    @system_property
    def f2(self) -> float:
        return 1.0 * self.dp1


@forge
class Bistable(System):
    """a <- tanh(3 b) + d, b <- a: a loop with two stable fixed points; d <- x, declared last, feeds it"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    d: float = field(default=0.5)
    x: float = field(default=-0.3)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_d = Signal.define("d", "fd")

    @system_property
    def fa(self) -> float:
        return math.tanh(3.0 * self.b) + self.d

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a

    @system_property
    def fd(self) -> float:
        return 1.0 * self.x


@forge
class Ringing(System):
    """a <- d - 0.9 b, b <- a, where b has no value past a = 1.99 (NaN); d <- x, declared last, feeds
    the loop: its fixed point a = d / 1.9 is inside the domain, its rounds from a = b = 0 leave it"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    d: float = field(default=1.9)
    x: float = field(default=3.6)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_d = Signal.define("d", "fd")

    @system_property
    def fa(self) -> float:
        return self.d - 0.9 * self.b

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a if self.a <= 1.99 else float("nan")

    @system_property
    def fd(self) -> float:
        return 1.0 * self.x


@forge
class HiddenWriter(System):
    """TwoWriters, where the procedure's statement leaves out its write of x: the rows show one writer
    of x, and the pass is laid out with the procedure first"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    a: float = field(default=1.0)
    to_x = Signal.define("x", "fx")

    @system_property
    def fx(self) -> float:
        return 10.0 * self.y

    @Solver.procedure(reads=["a"], writes=["y"])
    def both(self):
        self.y = self.a + 1.0
        self.x = self.a


@forge
class Misread(System):
    """c <- 2 b + a declared before b <- a + 1, where fc states it reads a only (it reads b too): the
    rows give the two no order, and the read-ahead stays"""

    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")
    to_b = Signal.define("b", "fb")

    @system_property(reads=["a"])
    def fc(self) -> float:
        return 2.0 * self.b + self.a

    @system_property
    def fb(self) -> float:
        return self.a + 1.0


@forge
class HiddenLoop(System):
    """y <- w / 2 + 1, c <- y + x, w <- c / 2: a loop (at rest at y = 2, c = 4, w = 2 for x = 2), where
    fc states it reads x only: the rows give an order with no loop, which leaves y unsettled"""

    x: float = field(default=2.0)
    y: float = field(default=0.0)
    c: float = field(default=0.0)
    w: float = field(default=0.0)
    to_y = Signal.define("y", "fy")
    to_c = Signal.define("c", "fc")
    to_w = Signal.define("w", "fw")

    @system_property
    def fy(self) -> float:
        return 0.5 * self.w + 1.0

    @system_property(reads=["x"])
    def fc(self) -> float:
        return self.y + self.x

    @system_property
    def fw(self) -> float:
        return 0.5 * self.c


@forge
class Part(System):
    u: float = field(default=1.0)
    v: float = field(default=0.0)

    @system_property
    def p(self) -> float:
        return self.u + self.v


@forge
class PartSub(Part):
    @system_property(reads=["u"])  # (it reads v too)
    def p(self) -> float:
        return self.u + 2.0 * self.v


@forge
class StatedPart(System):
    u: float = field(default=1.0)
    v: float = field(default=0.0)

    @system_property(reads=["u", "v"])
    def p(self) -> float:
        return self.u + self.v


@forge
class StatedPartSub(StatedPart):
    @system_property(reads=["u"])  # (it reads v too)
    def p(self) -> float:
        return self.u + 2.0 * self.v


@forge
class Holds(System):
    """c <- part.p, declared before part.v <- w; the slot accepts a Part"""

    part: Part = Slot.define(Part)
    w: float = field(default=3.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "part.p")
    to_v = Signal.define("part.v", "fv")

    @system_property
    def fv(self) -> float:
        return 1.0 * self.w


@forge
class HoldsStated(System):
    """Holds, where the slot accepts a StatedPart"""

    part: StatedPart = Slot.define(StatedPart)
    w: float = field(default=3.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "part.p")
    to_v = Signal.define("part.v", "fv")

    @system_property
    def fv(self) -> float:
        return 1.0 * self.w


@forge
class Owned(System):
    y: float = field(default=1.0)
    z: float = field(default=0.0)

    @Solver.procedure
    def own(self):
        self.z = 3.0 * self.y


@forge
class Swapper(System):
    """a stated procedure that puts a new component in its slot (it reads the slot it writes: a loop
    of one); c <- 2 kid.y + kid.z reads what the new component's own procedure writes"""

    kid: Owned = Slot.define(Owned)
    a: float = field(default=1.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")

    @system_property
    def fc(self) -> float:
        return 2.0 * self.kid.y + self.kid.z

    @Solver.procedure(reads=["a", "kid.y"], writes=["kid"])
    def swap(self):
        if self.kid.y != self.a:
            self.kid = Owned(y=self.a)


@forge
class Cell(System):
    v: float = field(default=0.0)


@forge
class Pair(System):
    """c <- 2 right.v, declared before left.v <- x + 1: linked only where one cell is held in both slots"""

    left: Cell = Slot.define(Cell)
    right: Cell = Slot.define(Cell)
    x: float = field(default=1.0)
    c: float = field(default=0.0)
    to_c = Signal.define("c", "fc")
    to_v = Signal.define("left.v", "fv")

    @system_property
    def fc(self) -> float:
        return 2.0 * self.right.v

    @system_property
    def fv(self) -> float:
        return self.x + 1.0


def accumulate_once():
    s = Accumulates()
    with Scope(s, {}, revert=False):
        pass
    return s.n


def laid_out(system):
    """the pre pass a build of `system` lays out"""
    with Scope(system, {}) as pb:
        return pb.root.plan._pre_pass


def names(laid):
    """the blocks of a laid-out pass by the names of their steps"""
    out = []
    for block in laid.blocks:
        steps = [step[1].signal.name if step[0] == "signal" else step[1] for step in block.steps]
        out.append((tuple(steps), block.loop))
    return out


class Counted:
    """counts the passes (`settle.propagate`), the check and the passes repeated after it
    (`settle._another_pass`) and the rounds of a loop's members (`settle._loop_round`)"""

    NAMES = ("propagate", "_another_pass", "_loop_round")

    def __enter__(self):
        self.n = dict.fromkeys(self.NAMES, 0)
        self.patches = []
        for name in self.NAMES:
            original = getattr(settle, name, None)
            if original is None:
                continue

            def counting(*a, original=original, name=name, **k):
                self.n[name] += 1
                return original(*a, **k)

            patch = mock.patch.object(settle, name, counting)
            patch.start()
            self.patches.append(patch)
        return self

    def __exit__(self, *exc):
        for patch in self.patches:
            patch.stop()

    @property
    def passes(self):
        return self.n["propagate"], self.n["_another_pass"]


def tearDownModule():
    for cls in (Bare, Signalled, OutOfOrder, FeedsSignal, LoopBeside, Unfollowed, Kid, RunsAChild, AsksAChild, HeldInAField, Empty, TwoWriters, StatedRig, Gauge, MarchingGauge, Panel, TwoLoops, Accumulates, Amplified, Bistable, Ringing, HiddenWriter, Misread, HiddenLoop, Part, PartSub, StatedPart, StatedPartSub, Holds, HoldsStated, Owned, Swapper, Cell, Pair):
        graph.forget(cls)


class TestAnEmptyPass(unittest.TestCase):
    """a pass with no pre signal and no pre procedure runs nothing: no check is made of it"""

    def test_a_solve_of_an_empty_pass_makes_no_check(self):
        s = Bare()
        with Counted() as counted:
            res = s.solve(vars="x", zeros="gap")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(s.x, 2.0, places=6)
        self.assertGreater(counted.n["propagate"], 0)
        self.assertEqual(counted.n["_another_pass"], 0)

    def test_a_march_of_an_empty_pass_makes_no_check(self):
        with Counted() as counted:
            res = Bare().simulate(dt=0.1, duration=0.5)()
        self.assertEqual(len(res.dataframe), 6)
        self.assertGreater(counted.n["propagate"], 0)
        self.assertEqual(counted.n["_another_pass"], 0)

    def test_one_pre_signal_is_checked(self):
        with Counted() as counted:
            Signalled().solve(vars="x", zeros="gap")()
        self.assertGreater(counted.n["_another_pass"], 0)
        with Counted() as counted:
            Signalled().simulate(dt=0.1, duration=0.5)()
        self.assertGreater(counted.n["_another_pass"], 0)


class TestBlocksOfRows(unittest.TestCase):
    """`access.blocks(rows)`: rows ``(reads, writes)`` in the declared order of a pass -> its blocks"""

    def test_a_chain_declared_out_of_order_comes_in_the_order_of_its_feeds(self):
        # 0 reads 1 and writes 2; 1 reads 0 and writes 1 (it feeds 0)
        self.assertEqual(access.blocks([({1}, {2}), ({0}, {1})]), (((1,), False), ((0,), False)))

    def test_contexts_feeding_each_other_are_one_loop_in_declared_order(self):
        self.assertEqual(access.blocks([({1}, {2}), ({2}, {1})]), (((0, 1), True),))

    def test_a_context_that_reads_what_it_writes_is_a_loop_of_one(self):
        self.assertEqual(access.blocks([({1}, {1})]), (((0,), True),))

    def test_contexts_no_row_links_keep_their_declared_order(self):
        self.assertEqual(
            access.blocks([({1}, {2}), ({3}, {4}), ({5}, {6})]), (((0,), False), ((1,), False), ((2,), False))
        )

    def test_a_block_comes_after_every_block_that_feeds_it_ties_in_declared_order(self):
        # 0: reads 9 (from 3); 1, 2: a loop on 5 / 6, fed by 0's write 7; 3: writes 9
        rows = [({9}, {7}), ({6, 7}, {5}), ({5}, {6}), (set(), {9})]
        self.assertEqual(access.blocks(rows), (((3,), False), ((0,), False), ((1, 2), True)))

    def test_a_row_not_known_leaves_the_pass_in_its_declared_order(self):
        self.assertIsNone(access.blocks([({1}, {2}), None]))

    def test_two_contexts_writing_one_address_leave_the_pass_in_its_declared_order(self):
        # (which value a reader between them sees, and which one stands, is the declared order's)
        self.assertIsNone(access.blocks([({1}, {2}), ({2}, {3}), ({4}, {2})]))

    def test_an_empty_pass_has_no_block(self):
        self.assertEqual(access.blocks([]), ())


class TestTheLayout(unittest.TestCase):
    """what a build lays out: the declared signals, and the blocks from the rows, or none where a row is
    not known"""

    def test_a_pass_is_laid_out_in_blocks_from_its_rows(self):
        laid = laid_out(OutOfOrder())
        self.assertEqual(names(laid), [(("to_b",), False), (("to_c",), False)])
        self.assertEqual([c[0] for c in laid.contexts], ["OutOfOrder.to_c", "OutOfOrder.to_b"])
        self.assertEqual([sig.signal.name for sig, root in laid.signals], ["to_c", "to_b"])  # (declared)

    def test_a_procedure_comes_before_the_signal_it_feeds(self):
        self.assertEqual(names(laid_out(FeedsSignal())), [(("make_y",), False), (("to_z",), False)])

    def test_a_loop_is_one_block_with_the_fields_its_members_write(self):
        laid = laid_out(LoopBeside())
        self.assertEqual(names(laid), [(("to_a", "to_b"), True), (("to_z",), False)])
        self.assertEqual({name for obj, name in laid.blocks[0].fields}, {"a", "b"})

    def test_a_row_the_rule_cannot_follow_leaves_no_blocks(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertIsNone(laid_out(Unfollowed()).blocks)

    def test_a_context_that_runs_a_problem_leaves_no_blocks(self):
        self.assertIsNone(laid_out(RunsAChild(kid=Kid())).blocks)
        self.assertIsNone(laid_out(AsksAChild(kid=Kid())).blocks)  # (through the getter it reads)

    def test_a_stated_context_that_runs_a_problem_leaves_no_blocks(self):
        self.assertTrue(access.may_open(StatedRig, "leg"))
        self.assertIsNone(laid_out(StatedRig(basin=Basin())).blocks)

    def test_a_getter_of_the_held_subclass_that_runs_a_problem_leaves_no_blocks(self):
        self.assertEqual(names(laid_out(Panel(gauge=Gauge(basin=Basin())))), [(("to_a", "to_q"), True)])
        self.assertIsNone(laid_out(Panel(gauge=MarchingGauge(basin=Basin()))).blocks)

    def test_a_path_through_a_component_held_in_a_field_leaves_no_blocks(self):
        self.assertIsNone(laid_out(HeldInAField(other=Kid())).blocks)

    def test_two_contexts_writing_one_field_keep_the_declared_order(self):
        s = TwoWriters()
        self.assertIsNone(laid_out(s).blocks)
        with Said() as said:
            res = s.eval(a=[2.0])()
        self.assertEqual(res.dataframe["x"].tolist(), [2.0])  # the procedure's, as declared
        self.assertEqual(said.text, "")

    def test_an_empty_pass_has_no_context(self):
        laid = laid_out(Empty())
        self.assertEqual((laid.blocks, laid.contexts, laid.signals), ((), (), ()))


class TestTheSettleInBlocks(unittest.TestCase):
    def setUp(self):
        CALLS.clear()

    def test_signals_declared_out_of_order_settle_in_one_pass_plus_the_check(self):
        with Counted() as counted, Said() as said:
            res = OutOfOrder().eval(a=[5.0])()
        self.assertEqual(res.dataframe["c"].tolist(), [12.0])
        self.assertEqual(said.text, "")
        # the verb's opening pass, the point's pass and its check, the pass after the put-back (a
        # pass in the declared order makes one more and finds the read-ahead)
        self.assertEqual(counted.passes, (4, 1))

    def test_a_procedure_runs_before_the_signal_it_feeds(self):
        with Counted() as counted, Said() as said:
            res = FeedsSignal().eval(x=[3.0])()
        self.assertEqual(res.dataframe["z"].tolist(), [7.0])
        self.assertEqual(said.text, "")
        self.assertEqual(counted.passes, (4, 1))

    def test_a_loop_iterates_only_its_members(self):
        s = LoopBeside()
        with Counted() as counted, Said() as said:
            s.eval(revert=False)()
        self.assertEqual((s.a, s.b, s.z), (2.0, 2.0, 6.0))
        self.assertEqual(said.text, "")
        # z's signal runs once in each pass (the opening pass, the point's pass, its check), and its
        # getter once more for the row; the loop's members until a round of them changes nothing
        self.assertEqual(CALLS["fz"], 4)
        self.assertGreater(CALLS["fa"], 40)
        self.assertEqual(counted.passes, (3, 1))  # (the check goes through `propagate` too)
        self.assertEqual(counted.n["_loop_round"], CALLS["fa"] - 3)

    def test_two_loops_iterate_apart(self):
        s = TwoLoops()
        with Said():
            s.eval(revert=False)()
        self.assertEqual((s.a, s.b, s.p, s.q), (2.0, 2.0, 4.0, 4.0))
        self.assertLess(CALLS["fp"], CALLS["fa"])  # the faster loop stops first

    def test_a_loop_starts_from_what_feeds_it(self):
        # what feeds the loop runs first (d = x = -0.3), then the loop iterates from a = b = 0: it
        # rests at its negative fixed point (run as declared, its first round read the stale d = 0.5
        # and the passes went on to the positive one, a = 0.663)
        s = Bistable()
        with Said() as said:
            s.eval(x=[-0.3], revert=False)()
        self.assertEqual(s.a, -1.2991768115198485)
        self.assertEqual((s.b, s.d), (s.a, -0.3))
        self.assertEqual(math.tanh(3.0 * s.b) + s.d, s.a)  # at rest under a pass in the declared order
        self.assertEqual(said.text, "")

    def test_a_loop_member_that_rests_at_nan_stops_the_run(self):
        # what feeds the loop runs first (d = 3.6); from a = b = 0 its rounds leave the domain of b and
        # rest at NaN: a stop, naming the value and the loop, with or without a tolerance
        for tol in (None, 1e-12):
            with self.assertRaises(IllegalArgument) as caught:
                Ringing().eval(x=[3.6], revert=False, settle_tol=tol)()
            self.assertIn(".a went to an infinite or NaN value in the loop of Ringing.to_a, Ringing.to_b and rests "
                          "there", str(caught.exception))

    def test_a_field_another_context_writes_past_its_row_is_seen_by_the_check(self):
        # the check is a pass in the declared order, where the procedure's x stands, as declared
        for tol in (None, 1e-9, 1e-3):
            with Said() as said:
                res = HiddenWriter().eval(a=[2.0], settle_tol=tol)()
            self.assertEqual(res.dataframe["x"].tolist(), [2.0])
            self.assertEqual(len(said.records), 1, tol)  # said once

    def test_the_check_measures_what_a_loop_stopped_within_a_tolerance_feeds(self):
        # the loop stops within settle_tol while it still contracts; z amplifies what it still
        # moves. The check, in the declared order, runs z before the loop: where its changes are
        # within the tolerance a second pass in that order measures z, and the run stops at the cap
        with Said(), self.assertRaises(IllegalArgument) as caught:
            Amplified().eval(revert=False, settle_tol=1e-9)()
        self.assertIn("z by up to", str(caught.exception))

    def test_a_procedure_that_runs_a_problem_keeps_the_kept_transient_bound(self):
        # a stated row, or a held subclass's getter, that runs a problem keeps the pass declared: a
        # kept transient stops the run within the short bound, naming it
        for make, name in ((lambda: StatedRig(basin=Basin()), "leg"),
                           (lambda: Panel(gauge=MarchingGauge(basin=Basin())), "level")):
            CALLS.clear()
            with Said(), self.assertRaises(IllegalArgument) as caught:
                make().eval()()
            self.assertIn("kept transient", str(caught.exception))
            self.assertLessEqual(CALLS[name], 12)

    def test_a_plain_pass_runs_each_context_once(self):
        self.assertEqual(accumulate_once(), 1)  # a loop of one is not iterated outside a settle

    def test_a_row_the_rule_cannot_follow_keeps_the_declared_order(self):
        with Counted() as counted, Said() as said, warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (the class warning: the map cannot follow fb)
            res = Unfollowed().eval(a=[5.0])()
        self.assertEqual(res.dataframe["c"].tolist(), [12.0])
        self.assertIn("unsettled", said.text)  # the read-ahead, found by the check
        self.assertEqual(counted.passes, (5, 2))

    def test_a_mapped_run_takes_the_same_blocks(self):
        access.tally.clear()
        with Counted() as plain:
            unmapped = OutOfOrder().eval(a=[5.0])().dataframe["c"].tolist()
        with Counted() as mapped, mapping() as tally:
            got = OutOfOrder().eval(a=[5.0])().dataframe["c"].tolist()
        self.assertEqual(got, unmapped)
        self.assertEqual(mapped.passes, plain.passes)
        self.assertEqual(tally.disagreements(), {})


class TestTheRowAtFault(unittest.TestCase):
    """a check that changes what a pass laid out in blocks left: a row is wrong, and the warning names
    it; passes are repeated in the declared order until nothing changes"""

    def test_a_wrong_row_falls_back_and_is_named(self):
        with Said() as said:
            res = Misread().eval(a=[5.0])()
        self.assertEqual(res.dataframe["c"].tolist(), [17.0])  # settled all the same, by passes repeated
        self.assertEqual(said.text.count("a row is wrong"), 1)
        self.assertIn("Misread.to_c", said.text)  # the context whose result moved
        self.assertIn("Misread.fc (reads=['a']", said.text)  # and the statement on its row

    def test_a_wrong_row_that_hides_a_loop_is_iterated_to_its_fixed_point(self):
        s = HiddenLoop()
        with Said() as said:
            s.eval(revert=False)()
        self.assertEqual((s.y, s.c, s.w), (2.0, 4.0, 2.0))
        self.assertIn("a row is wrong", said.text)
        self.assertIn("HiddenLoop.fc (reads=['x']", said.text)

    def test_a_write_past_a_row_is_named_with_the_statement_that_leaves_it_out(self):
        with Said() as said:
            HiddenWriter().eval(a=[2.0])()
        self.assertEqual(said.text.count("a row is wrong"), 1)
        self.assertIn("(HiddenWriter.to_x)", said.text)  # the field that moved, and its row's writer
        self.assertIn("HiddenWriter.both (reads=['a'], writes=['y']", said.text)
        self.assertIn("a context writes a field another context writes, past its row", said.text)

    def test_the_statement_named_is_the_held_subclasss(self):
        for s, named, not_named in (
            (Holds(part=PartSub()), "PartSub.p (reads=['u']", None),
            (HoldsStated(part=StatedPartSub()), "StatedPartSub.p (reads=['u']", "StatedPart.p (reads=['u', 'v']"),
        ):
            with Said() as said:
                res = s.eval(w=[5.0])()
            self.assertEqual(res.dataframe["c"].tolist(), [11.0])
            self.assertIn("a row is wrong", said.text)
            self.assertIn(named, said.text)
            if not_named:
                self.assertNotIn(not_named, said.text)

    def test_a_pass_that_changed_the_structure_keeps_the_declared_orders_words(self):
        # (the rest of the pass after the change ran as declared: what the check finds is what one
        # pass in the declared order leaves, not a wrong row)
        s = Swapper(kid=Owned())
        with Said() as said:
            s.eval(a=[5.0], revert=False)()
        self.assertEqual((s.c, s.kid.y, s.kid.z), (25.0, 5.0, 15.0))
        self.assertIn("unsettled", said.text)
        self.assertNotIn("a row is wrong", said.text)


@forge
class Forward(System):
    """p1 writes what p2, declared before it, reads: laid out p1, then p2"""

    src: float = field(default=1.0)
    a: float = field(default=0.0)
    b: float = field(default=0.0)

    @Solver.procedure
    def p2(self):
        self.b = 2.0 * self.a

    @Solver.procedure
    def p1(self):
        self.a = self.src + 1.0


@forge
class Backward(System):
    """procedures of the same names the other way round: p2 writes what p1 reads, the declared
    order"""

    src: float = field(default=1.0)
    a: float = field(default=0.0)
    b: float = field(default=0.0)

    @Solver.procedure
    def p2(self):
        self.b = self.src + 1.0

    @Solver.procedure
    def p1(self):
        self.a = 2.0 * self.b


class TestTheLayoutKept(unittest.TestCase):
    """a pass's layout is kept per class arrangement: the classes of the objects in the tree, which
    paths reach one object, and the steps"""

    def test_a_build_of_a_class_with_procedures_resolves_no_row_the_second_time(self):
        laid_out(Forward())
        with mock.patch.object(compiled, "_row_of_step", wraps=compiled._row_of_step) as rows:
            laid = laid_out(Forward())
        self.assertEqual(rows.call_count, 0)
        self.assertEqual(names(laid), [(("p1",), False), (("p2",), False)])

    def test_classes_whose_procedures_share_names_keep_their_own_layouts(self):
        for _ in range(2):  # (the second time from the kept layouts)
            self.assertEqual(names(laid_out(Forward())), [(("p1",), False), (("p2",), False)])
            self.assertEqual(names(laid_out(Backward())), [(("p2",), False), (("p1",), False)])

    def test_a_build_of_the_same_classes_held_the_same_way_resolves_no_row(self):
        laid_out(OutOfOrder())
        with mock.patch.object(compiled, "_row_of_step", wraps=compiled._row_of_step) as rows:
            laid = laid_out(OutOfOrder())
        self.assertEqual(rows.call_count, 0)
        self.assertEqual(names(laid), [(("to_b",), False), (("to_c",), False)])

    def test_a_build_on_a_kept_binding_takes_its_layout(self):
        s = OutOfOrder()
        laid_out(s)
        with mock.patch.object(compiled, "_layout_key", wraps=compiled._layout_key) as keyed:
            laid = laid_out(s)  # (another problem on the same objects: the binding kept on s)
        self.assertEqual(keyed.call_count, 0)
        self.assertEqual(names(laid), [(("to_b",), False), (("to_c",), False)])

    def test_a_kept_loop_is_given_the_fields_of_the_objects_built(self):
        laid_out(LoopBeside())
        s = LoopBeside()
        laid = laid_out(s)
        self.assertEqual({name for obj, name in laid.blocks[0].fields}, {"a", "b"})
        self.assertTrue(all(obj is s for obj, name in laid.blocks[0].fields))
        with Said():
            s.eval(revert=False)()
        self.assertEqual((s.a, s.b, s.z), (2.0, 2.0, 6.0))

    def test_paths_that_reach_one_object_are_another_arrangement(self):
        for _ in range(2):  # (the second time from the kept layouts)
            self.assertEqual(names(laid_out(Pair(left=Cell(), right=Cell()))), [(("to_c",), False), (("to_v",), False)])
            cell = Cell()
            self.assertEqual(names(laid_out(Pair(left=cell, right=cell))), [(("to_v",), False), (("to_c",), False)])
        cell = Cell()
        s = Pair(left=cell, right=cell)
        with Said() as said:
            res = s.eval(x=[2.0])()
        self.assertEqual((res.dataframe["c"].tolist(), said.text), ([6.0], ""))


if __name__ == "__main__":
    unittest.main()
