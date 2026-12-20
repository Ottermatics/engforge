"""One evaluation per x: what the optimizer is told, what stays on the system, and the row."""

import logging
import math
import sys
import unittest
import warnings

import attrs
import numpy as np
import pandas as pd

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.problem import options
from engforge.problem import kernel
from engforge.problem.compiled import Layout
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.system_reference import Ref
from engforge.test.test_pins import Follower
from engforge.test.test_verbs import Plant, Sizer


@forge
class Leaf(Component):
    y: float = field(default=0.0)


@forge
class Pushed(System):
    """x^2 = 4 through a procedure, with a limit the optimizer also asks about"""

    leaf = Slot.define(Leaf)
    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(lambda comp, prob: 0.5, kind="min")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def push(self):
        self.leaf.y = self.x

    @system_property
    def resid(self) -> float:
        return self.leaf.y**2 - 4.0


@forge
class EchoPart(Component):
    gain: float = field(default=2.0)
    inp: float = field(default=0.0)
    x: float = field(default=1.0)
    out: float = field(default=0.0)

    @system_property
    def resid(self) -> float:
        return self.x * self.gain - 6.0

    @Solver.procedure
    def work(self):
        self.out = self.gain * 10.0 + self.inp


@forge
class Echo(System):
    """a post signal feeds the part's output back into the input the next pass reads"""

    part = Slot.define(EchoPart)
    drive: float = field(default=5.0)
    feed = Signal.define("part.inp", "drive")
    back = Signal.define("drive", "part.out", mode="post")
    xv = Solver.declare_var("part.x")
    bal = Solver.con_eq("part.resid", 0.0)


@forge
class Stage(Component):
    u: float = field(default=0.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def work(self):
        self.out = 2.0 * self.u


@forge
class Chain(System):
    """total = 2x + 1 = 7. The parent's procedure reads what the child's writes, and runs first."""

    stage = Slot.define(Stage)
    x: float = field(default=1.0)
    total: float = field(default=0.0)
    feed = Signal.define("stage.u", "x")
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def add(self):
        self.total = self.stage.out + 1.0

    @system_property
    def resid(self) -> float:
        return self.total - 7.0


@forge
class Low(Component):
    u: float = field(default=0.0)
    out: float = field(default=0.0)

    @Solver.procedure
    def work(self):
        self.out = 2.0 * self.u


@forge
class Mid(Component):
    low = Slot.define(Low)
    out: float = field(default=0.0)

    @Solver.procedure
    def work(self):
        self.out = self.low.out + 1.0


@forge
class Deep(System):
    """total = 3 (2x + 1) = 21: three levels, each reading the level below, parents first"""

    mid = Slot.define(Mid)
    x: float = field(default=1.0)
    total: float = field(default=0.0)
    feed = Signal.define("mid.low.u", "x")
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def add(self):
        self.total = 3.0 * self.mid.out

    @system_property
    def resid(self) -> float:
        return self.total - 21.0


@forge
class Built(Component):
    gain: float = field(default=2.0)


@forge
class Rebuilds(System):
    """y * part.gain = 6, where a procedure builds the part from g on every call"""

    part = Slot.define(Built)
    g: float = field(default=2.0)
    y: float = field(default=1.0)
    yv = Solver.declare_var("y")
    eq = Solver.con_eq("res", 0.0)

    @Solver.procedure
    def build(self):
        self.part = Built(gain=self.g)

    @system_property
    def res(self) -> float:
        return self.y * self.part.gain - 6.0


@forge
class Restless(System):
    """a procedure that never gives the same result twice"""

    x: float = field(default=1.0)
    ticks: float = field(default=0.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def tick(self):
        self.ticks = self.ticks + 1.0

    @system_property
    def resid(self) -> float:
        return self.x - 2.0


@forge
class Stuck(System):
    """a transient whose per-step equation q^2 + 1 = 0 has no root"""

    h: float = field(default=1.0)
    q: float = field(default=0.5)
    hi = Time.integrate("h", "dh")
    qv = Solver.declare_var("q")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def dh(self) -> float:
        return -self.h

    @system_property
    def r(self) -> float:
        return self.q**2 + 1.0


@forge
class Lookup(System):
    """deterministic procedures whose results hold NaN inside an array, a list and a dict (a table
    lookup undefined past its last point): the same result every time they run"""

    x: float = field(default=1.0)
    arr: np.ndarray = attrs.field(factory=lambda: np.zeros(3))
    vals: list = attrs.field(factory=list)
    table: dict = attrs.field(factory=dict)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def fill(self):
        self.arr = np.interp([self.x, 2.0 * self.x, 99.0], [0.0, 10.0], [0.0, 1.0], right=np.nan)
        self.vals = [self.x, float("nan")]
        self.table = {"a": self.x, "ratio": math.inf - math.inf}

    @system_property
    def resid(self) -> float:
        return self.x - 2.0


@forge
class Branchy(System):
    """total = 2x + 1 = 7 (x = 3). Above x = 2 the parent reads the stage's output, which the stage
    writes after it: a read-ahead that shows only away from where the solve starts"""

    stage = Slot.define(Stage)
    x: float = field(default=1.0)
    total: float = field(default=0.0)
    feed = Signal.define("stage.u", "x")
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = self.stage.out + 1.0
        else:
            self.total = 2.0 * self.x + 1.0

    @system_property
    def resid(self) -> float:
        return self.total - 7.0


@forge
class Booked(Branchy):
    """total = 3x - 1 = 7 (x = 8/3) in both regimes once settled. Above x = 2 one stale pass reads
    total = x + 1, so a first attempt that trusts one pass ends at x = 6 and the solve goes again.
    A post procedure books each answer it is run at."""

    post_runs: int = field(default=0)
    ledger: float = field(default=0.0)

    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = self.stage.out + self.x - 1.0
        else:
            self.total = 3.0 * self.x - 1.0

    @Solver.procedure(mode="post")
    def book(self):
        self.post_runs += 1
        self.ledger += self.total


@forge
class ChainDeclared(Chain):
    """Chain, where the parent reads the child by a name the rule cannot follow: its pass keeps the
    declared order (parents first), so the parent reads ahead"""

    @Solver.procedure
    def add(self):
        self.total = getattr(self, "stage").out + 1.0


@forge
class DeepDeclared(Deep):
    @Solver.procedure
    def add(self):
        self.total = 3.0 * getattr(self, "mid").out


@forge
class BranchyDeclared(Branchy):
    """Branchy on a pass in the declared order: the read-ahead shows only above x = 2"""

    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = getattr(self, "stage").out + 1.0
        else:
            self.total = 2.0 * self.x + 1.0


@forge
class BookedDeclared(Booked):
    @Solver.procedure
    def add(self):
        if self.x > 2.0:
            self.total = getattr(self, "stage").out + self.x - 1.0
        else:
            self.total = 3.0 * self.x - 1.0


@forge
class Tabled(System):
    """a procedure writes a table and a profile, the same ones every time it runs"""

    x: float = field(default=1.0)
    table: object = attrs.field(default=None)
    prof: object = attrs.field(default=None)

    @Solver.procedure
    def fill(self):
        self.table = pd.DataFrame({"v": [self.x, 2.0 * self.x], "k": ["lo", "hi"]})
        self.prof = pd.Series([self.x, 2.0 * self.x, float("nan")])


@forge
class TankC(Component):
    h: float = field(default=0.0)
    q: float = field(default=1.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class TwoTanks(System):
    """two tanks of one class: h(1) = q (1 - e^-1) in each"""

    t1 = Slot.define(TankC)
    t2 = Slot.define(TankC)


POSTED = []  # the q each post phase of StuckChain saw (outside the system)


@forge
class StuckChain(System):
    """a transient whose per-step solve has no root (q^2 + 1 = 0), with a read-ahead and a post
    procedure: total = 2q + 1 once settled"""

    stage = Slot.define(Stage)
    h: float = field(default=1.0)
    q: float = field(default=0.5)
    total: float = field(default=0.0)
    hi = Time.integrate("h", "dh")
    qv = Solver.declare_var("q")
    eq = Solver.con_eq("r", 0.0)
    feed = Signal.define("stage.u", "q")

    @Solver.procedure
    def add(self):
        self.total = self.stage.out + 1.0

    @Solver.procedure(mode="post")
    def look(self):
        POSTED.append(self.q)

    @system_property
    def dh(self) -> float:
        return -self.h

    @system_property
    def r(self) -> float:
        return self.q**2 + 1.0


@forge
class Bowl(System):
    """(x - 3)^2: one unknown and an objective, solved gradient-free"""

    x: float = field(default=0.0)

    @system_property
    def cost(self) -> float:
        return (self.x - 3.0) ** 2


class Recorder:
    """records every x written to the model, and the state it was written onto"""

    def __init__(self, probe=None):
        self.xs, self.states, self.probe = [], [], probe

    def __enter__(self):
        original = self.original = Layout.scatter
        me = self

        def scatter(layout, x):
            me.xs.append(np.asarray(x, dtype=complex).tobytes())
            if me.probe is not None:
                me.states.append(me.probe())
            return original(layout, x)

        Layout.scatter = scatter
        return self

    def __exit__(self, *exc):
        Layout.scatter = self.original


class Said:
    """collects what the problem log says at warning level or above"""

    def __enter__(self):
        self.records = []
        self.handler = logging.Handler(level=logging.WARNING)
        self.handler.emit = self.records.append
        logger = options.log.logger
        self.level = logger.level
        logger.setLevel(min(logger.level, logging.WARNING))
        logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logger = options.log.logger
        logger.removeHandler(self.handler)
        logger.setLevel(self.level)

    @property
    def text(self) -> str:
        return "\n".join(r.getMessage() for r in self.records)


class Brought:
    """records, in order, each time the system is brought to an x (`kernel.bring_to`, with the
    function that asks) and each time an x is written to the model (`Layout.scatter`)"""

    def __enter__(self):
        self.events, self.askers = [], set()
        self.originals = kernel.bring_to, Layout.scatter
        bring_to, scatter = self.originals
        me = self

        def counted_bring_to(pbx, *args, **kw):
            me.events.append("bring_to")
            me.askers.add(sys._getframe(1).f_code.co_name)
            return bring_to(pbx, *args, **kw)

        def counted_scatter(layout, x):
            me.events.append("scatter")
            return scatter(layout, x)

        kernel.bring_to, Layout.scatter = counted_bring_to, counted_scatter
        return self

    def __exit__(self, *exc):
        kernel.bring_to, Layout.scatter = self.originals


class TestLayout(unittest.TestCase):
    def test_scatter_and_gather_by_position(self):
        s = Pushed(leaf=Leaf())
        layout = Layout({"x": Ref(s, "x", False, True), "leaf.y": Ref(s.leaf, "y", False, True)})
        self.assertEqual(layout.names, ("x", "leaf.y"))
        layout.scatter([5.0, 7.0])
        self.assertEqual((s.x, s.leaf.y), (5.0, 7.0))
        self.assertEqual(layout.gather(), [5.0, 7.0])
        self.assertEqual(layout.as_dict([1.0, 2.0]), {"x": 1.0, "leaf.y": 2.0})

    def test_an_address_names_the_target(self):
        s = Pushed(leaf=Leaf())
        self.assertEqual(Ref(s, "x").address, Ref(s, "x", False, True).address)
        self.assertNotEqual(Ref(s, "x").address, Ref(s.leaf, "y").address)

    def test_a_dict_item_is_an_address_too(self):
        table = {"k": 1.0}
        ref = Ref(table, "k", False, True)
        ref.set_value(4.0)
        self.assertEqual((table["k"], ref.value()), (4.0, 4.0))


class TestOneEvaluationPerX(unittest.TestCase):
    def test_no_x_is_evaluated_twice(self):
        s = Pushed(leaf=Leaf())
        with Recorder() as rec:
            res = s.solve()()
        evaluated = rec.xs[:-1]  # the last write is the answer being applied
        self.assertGreater(len(evaluated), 3)
        self.assertEqual(len(evaluated), len(set(evaluated)))
        self.assertAlmostEqual(s.x, 2.0, places=5)
        self.assertTrue(res["output"][0]["success"])

    def test_every_evaluation_starts_from_the_same_state(self):
        s = Pushed(leaf=Leaf())
        with Recorder(probe=lambda: (s.x, s.leaf.y)) as rec:
            s.solve()()
        # the procedure ran at the start, so y = x = 1 there; that is what every x is written onto
        self.assertEqual(set(rec.states), {(1.0, 1.0)})

    def test_the_row_is_the_answer(self):
        s = Pushed(leaf=Leaf())
        res = s.solve()()
        out = res["output"][0]
        row = res.dataframe.iloc[-1]
        self.assertEqual(row["x"], out["Xans"]["x"])
        self.assertEqual(row["leaf.y"], row["x"])  # the procedure ran at the answer
        self.assertAlmostEqual(row["resid"], 0.0, places=6)
        # the limit and the equation, read off the system at the answer
        ycon = sorted(out["Ycon"].values())
        self.assertEqual(len(ycon), 2)
        self.assertAlmostEqual(ycon[0], 0.0, places=6)  # the equation
        self.assertAlmostEqual(ycon[1], row["x"] - 0.5, places=9)  # x above its floor

    def test_a_reverting_solve_records_the_answer_and_puts_the_system_back(self):
        s = Pushed(leaf=Leaf())
        res = s.solve(revert=True)()
        row = res.dataframe.iloc[-1]
        self.assertAlmostEqual(row["x"], 2.0, places=5)
        self.assertEqual(row["leaf.y"], row["x"])
        self.assertEqual(s.x, 1.0)

    def test_a_solve_that_keeps_its_answer_keeps_nothing_of_its_trials(self):
        # until P3 every trial x of a keeping solve stayed on the system, post signals included:
        # the feedback below compounded at each one and the row read part.inp = 225
        s = Echo(part=EchoPart())
        res = s.solve()()
        row = res.dataframe.iloc[-1]
        self.assertAlmostEqual(row["part.x"], 3.0, places=5)
        self.assertEqual((row["part.inp"], row["part.out"]), (5.0, 25.0))
        self.assertEqual(s.drive, 25.0)  # the post signal, applied once, at the answer

    def test_a_solve_inside_a_procedure(self):
        p = Plant(sizer=Sizer())
        res = p.solve(combos="outer")()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(p.d, 9.0, places=6)
        self.assertAlmostEqual(p.sizer.x, 3.0, places=6)


class TestSettling(unittest.TestCase):
    def test_one_pass_is_enough_when_nothing_reads_ahead(self):
        s = Pushed(leaf=Leaf())
        with Said() as said:
            s.solve()()
        self.assertEqual(said.text, "")

    def test_a_parent_reading_what_its_child_writes_runs_after_it(self):
        # the rows put the child's procedure first: one pass settles, nothing is said
        for s, total in ((Chain(stage=Stage()), 7.0), (Deep(mid=Mid(low=Low())), 21.0)):
            with Said() as said:
                s.solve()()
            self.assertEqual(said.text, "")
            self.assertAlmostEqual(s.x, 3.0, places=5)
            self.assertAlmostEqual(s.total, total, places=5)

    def test_reading_ahead_is_reported_and_still_solved(self):
        # (on a pass in the declared order: a row the rule cannot follow)
        s = ChainDeclared(stage=Stage())
        with Said() as said, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve()()
        self.assertIn("unsettled", said.text)
        self.assertIn("total", said.text)
        self.assertEqual(said.text.count("unsettled"), 1)  # said once
        self.assertAlmostEqual(s.x, 3.0, places=5)
        self.assertAlmostEqual(res.dataframe["total"].iloc[-1], 7.0, places=5)

    def test_three_levels_reading_ahead(self):
        s = DeepDeclared(mid=Mid(low=Low()))
        with Said() as said, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.solve()()
        self.assertIn("unsettled", said.text)
        self.assertAlmostEqual(s.x, 3.0, places=5)
        self.assertAlmostEqual(s.total, 21.0, places=5)

    def test_a_component_built_again_from_the_same_inputs_is_settled(self):
        s = Rebuilds(part=Built())
        with Said() as said:
            res = s.solve(g=[2.0, 3.0])()
        self.assertEqual(said.text, "")
        self.assertEqual([round(v, 6) for v in res.dataframe["y"]], [3.0, 2.0])

    def test_a_procedure_that_never_repeats_itself_is_refused(self):
        s = Restless()
        with Said():
            with self.assertRaises(IllegalArgument) as caught:
                s.solve()()
        self.assertIn("ticks", str(caught.exception))
        self.assertFalse(bool(graph.active))

    def test_nan_inside_an_array_a_list_or_a_dict_is_the_same_value_twice(self):
        # found in the P4 review: NaN in a container compared unequal to itself, so a procedure
        # that writes one was refused as unsettled
        s = Lookup()
        with Said() as said:
            s.eval(x=[2.0])()
            s.solve()()
        self.assertEqual(said.text, "")
        self.assertAlmostEqual(s.x, 2.0, places=6)
        self.assertAlmostEqual(s.arr[0], 0.2)
        self.assertTrue(np.isnan(s.arr[2]) and np.isnan(s.vals[1]) and np.isnan(s.table["ratio"]))

    def test_a_table_built_again_from_the_same_inputs_is_settled(self):
        # round 2 of the P4 review: a pandas table compared unequal to itself (a DataFrame field
        # was refused, a Series repeated ten passes)
        s = Tabled()
        with Said() as said:
            s.eval(x=[2.0])()
        self.assertEqual(said.text, "")

    def test_a_read_ahead_that_shows_only_at_some_x_is_found(self):
        # found in the P4 review: the check made once per unknown passes near the start, where
        # nothing reads ahead; above x = 2 one pass is stale and the solve failed. A failed attempt
        # made with single passes is made again checking every evaluation (on a pass in the
        # declared order; with the rows known, the pass is in their order at every x and the first
        # attempt succeeds)
        s = BranchyDeclared(stage=Stage())
        with Said() as said, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve()()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(s.x, 3.0, places=5)
        self.assertIn("unsettled", said.text)
        s = Branchy(stage=Stage())
        with Said() as said:
            res = s.solve()()
        self.assertEqual((res["output"][0]["success"], said.text), (True, ""))
        self.assertAlmostEqual(s.x, 3.0, places=5)

    def test_the_post_phase_runs_once_when_the_solve_goes_again(self):
        # found in the P4 review: the post phase ran at the first attempt's answer (x = 6) too, so
        # the ledger read 17 + 7 = 24 (a pass in the declared order: the solve goes again)
        s = BookedDeclared(stage=Stage())
        with Said(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve()()
        self.assertAlmostEqual(s.x, 8.0 / 3.0, places=5)
        row = res.dataframe.iloc[-1]
        self.assertEqual(row["post_runs"], 1)
        self.assertAlmostEqual(row["ledger"], 7.0, places=5)


class TestTransientSolves(unittest.TestCase):
    def test_every_step_is_solved_for_its_own_state(self):
        f = Follower()
        df = f.simulate(dt=0.05, endtime=1.0, run_solver=True)().dataframe
        # q is solved from q = 2 + h at every rate evaluation, before its rate is read and its
        # row recorded: every row holds its own answer, and h' = h / 2 gives h(t) = e^(t/2)
        q, h, t = (df[c].to_numpy() for c in ("q", "h", "time"))
        self.assertLess(np.abs(q - (2.0 + h)).max(), 1e-7)
        self.assertLess(np.abs(h - np.exp(t / 2.0)).max(), 1e-6)

    def test_a_failed_step_does_not_stop_the_transient_when_asked_to_go_on(self):
        s = Stuck()
        res = s.simulate(dt=0.01, endtime=0.02, run_solver=True, opt_fail=False)()
        # every output time has its row (since S4 the rows are at the output times only)
        self.assertEqual(res.dataframe["time"].tolist(), [0.0, 0.01, 0.02])
        self.assertAlmostEqual(res.dataframe["h"].iloc[-1], np.exp(-0.02), places=6)
        self.assertEqual((s.h, s.q), (1.0, 0.5))  # put back

    def test_two_components_of_one_class_each_integrate(self):
        # round 2 of the P4 review (older than 1.0): the transient's state named an integrated
        # field by its name alone, so the second tank's h took the first's place: t1 stayed at 0
        s = TwoTanks(t1=TankC(q=1.0), t2=TankC(q=2.0))
        df = s.simulate(dt=0.01, endtime=1.0)().dataframe
        self.assertAlmostEqual(df["t1.h"].iloc[-1], 1 - math.exp(-1.0), places=4)
        self.assertAlmostEqual(df["t2.h"].iloc[-1], 2 * (1 - math.exp(-1.0)), places=4)

    def test_a_failed_step_goes_on_by_default_like_every_verb(self):
        # until the P4 review simulate raised here: it did not default opt_fail=False
        s = Stuck()
        res = s.simulate(dt=0.01, endtime=0.02, run_solver=True)()
        self.assertAlmostEqual(res.dataframe["h"].iloc[-1], np.exp(-0.02), places=6)
        with self.assertRaises(Exception):
            s.simulate(dt=0.01, endtime=0.02, run_solver=True, opt_fail=True)()
        self.assertEqual((s.h, s.q), (1.0, 0.5))
        self.assertFalse(bool(graph.active))

    def test_a_failed_step_runs_its_post_phase_once_and_records_a_settled_row(self):
        # found in the P4 review: the post phase ran at the rejected answer too, and the step went
        # on from one pass at the restored unknowns (rows read total = 1 at q = 0.5)
        # Since S4 the post phase runs with each row (at the output times), not at every rate
        # evaluation, and once more where the problem puts the system back.
        POSTED.clear()
        with Said():
            s = StuckChain(stage=Stage())
            df = s.simulate(dt=0.01, endtime=0.02, run_solver=True)().dataframe
        self.assertEqual(len(POSTED), len(df) + 1)
        self.assertEqual(set(POSTED), {0.5})  # never at a rejected answer
        np.testing.assert_allclose(df["total"], 2.0 * df["q"] + 1.0)


class TestBringTo(unittest.TestCase):
    """an x reaches the model one way: `bring_to` writes it in a log of its own and settles the
    system there; the block reads and steps, then keeps what the log holds or puts it back"""

    def assertOnlyBroughtTo(self, rec):
        self.assertGreater(len(rec.events), 0)
        self.assertEqual(rec.events, ["bring_to", "scatter"] * (len(rec.events) // 2))

    def test_a_solve_brings_the_system_to_each_x_and_to_its_answer(self):
        with Brought() as rec:
            Pushed(leaf=Leaf()).solve()()
        self.assertOnlyBroughtTo(rec)
        self.assertEqual(rec.askers, {"evaluate", "solve_min"})

    def test_so_do_a_root_solve_a_gradient_free_one_and_the_check_of_a_failed_attempt(self):
        with Said(), Brought() as rec, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ChainDeclared(stage=Stage()).solve()()  # a root, unsettled at one pass
            BranchyDeclared(stage=Stage()).solve()()  # its first attempt fails: the last x is checked
            Bowl().solve(vars="x", obj="cost")()  # one unknown and an objective: Nelder-Mead
        self.assertOnlyBroughtTo(rec)
        self.assertEqual(rec.askers, {"evaluate", "solve_min", "_read_ahead_at"})

    def test_a_march_brings_the_system_to_each_state_and_back_after_a_failed_step(self):
        with Said(), Brought() as rec:
            StuckChain(stage=Stage()).simulate(dt=0.01, endtime=0.02, run_solver=True)()
        self.assertOnlyBroughtTo(rec)
        # (its step solve has no root: the rows settle its read-ahead in one pass, so a failed
        # attempt made with one pass trusted is checked at its last x)
        self.assertEqual(rec.askers, {"_at_time", "evaluate", "solve_min", "_read_ahead_at"})

    def test_a_jacobian_brings_the_system_to_each_column(self):
        with Brought() as rec:
            Pushed(leaf=Leaf()).jacobian()
        self.assertOnlyBroughtTo(rec)
        self.assertEqual(rec.askers, {"_jacobian_on", "evaluate"})

    def test_the_block_keeps_what_its_log_holds_or_puts_it_back(self):
        s = Pushed(leaf=Leaf())
        with Scope(s, {}, root=True) as pb:
            layout = Layout({"x": Ref(s, "x", False, True)})
            with kernel.bring_to(pb, [2.5], layout, revert=True):
                self.assertEqual((s.x, s.leaf.y), (2.5, 2.5))  # written and settled
            self.assertEqual((s.x, s.leaf.y), (1.0, 1.0))  # put back
            with kernel.bring_to(pb, [3.0], layout):
                pass
            self.assertEqual((s.x, s.leaf.y), (3.0, 3.0))  # kept, by the problem around it
        self.assertEqual(s.x, 1.0)  # (the root puts back what it held)

    def test_a_write_that_fails_or_a_body_that_raises_closes_the_log_as_the_block_would(self):
        class Refuses:
            def set_value(self, value):
                raise ValueError("refused")

        s = Pushed(leaf=Leaf())
        with Scope(s, {}, root=True) as pb:
            open_logs = len(pb._logs)
            x = Ref(s, "x", False, True)
            for revert, after in ((True, 1.0), (False, 4.0)):
                with self.assertRaises(ValueError):
                    with kernel.bring_to(pb, [4.0, 0.0], Layout({"x": x, "bad": Refuses()}), revert=revert):
                        self.fail("the block runs once the system is there")
                self.assertEqual(len(pb._logs), open_logs)  # closed
                self.assertEqual(s.x, after)  # put back, or kept
            with self.assertRaises(KeyError):
                with kernel.bring_to(pb, [7.0], Layout({"x": x}), revert=True):
                    raise KeyError("the body")
            self.assertEqual(len(pb._logs), open_logs)
            self.assertEqual(s.x, 4.0)  # (put back to what the block found)
        self.assertEqual(s.x, 1.0)


if __name__ == "__main__":
    unittest.main()
