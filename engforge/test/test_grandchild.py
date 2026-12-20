"""A child that sets a parent's condition, two levels down: a middle `solve` whose objective reads a
field, with a grandchild `eval` that sets that field.

A grandchild that reverts (an eval's default) leaves only its Result, so the field it is given is
gone before the middle solve reads its objective: the middle solve is stopped, with the way out. A
grandchild that keeps (``revert=False``) makes the field the middle solve's step state, so each
middle solve optimizes and records at its own condition, whatever the order of the siblings. Where
the access rule cannot follow a reader of the answer, the run stops all the same and asks what the
reader reads (``reads=``).
"""
import unittest
import warnings

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.access import MapWarning
from engforge.problem import IllegalArgument, Problem, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class M7(System):
    a: float = field(default=0.0)
    b: float = field(default=0.0)
    d: float = field(default=0.0)
    g: float = field(default=0.0)
    c: float = field(default=1.0)

    va = Solver.declare_var("a", combos="opt"); va.add_var_constraint(-99.0, "min", combos="opt"); va.add_var_constraint(99.0, "max", combos="opt")
    vb = Solver.declare_var("b", combos="opt"); vb.add_var_constraint(-99.0, "min", combos="opt"); vb.add_var_constraint(99.0, "max", combos="opt")
    vd = Solver.declare_var("d", combos="opt"); vd.add_var_constraint(-99.0, "min", combos="opt"); vd.add_var_constraint(99.0, "max", combos="opt")
    vg = Solver.declare_var("g", combos="opt"); vg.add_var_constraint(-99.0, "min", combos="opt"); vg.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return ((self.a - self.c) ** 2 + (self.b - 3.0 * self.c) ** 2
                + (self.d - 4.0 * self.c) ** 2 + (self.g - 5.0 * self.c) ** 2)


@forge
class Unfollowed(System):
    """q reads c through an alias, which the access rule cannot follow"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        me = self
        return (me.d - 4.0 * getattr(me, "c")) ** 2


@forge
class Declared(System):
    """q is a declared objective and r a declared equation: a problem that selects them by combos
    reads c through them, as one naming them at the call (obj=, zeros=) would"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt,eq"); dv.add_var_constraint(-99.0, "min", combos="opt,eq"); dv.add_var_constraint(99.0, "max", combos="opt,eq")
    best = Solver.objective("q", combos="opt")
    zero = Solver.con_eq("r", 0.0, combos="eq")

    @system_property
    def q(self) -> float:
        return (self.d - 4.0 * self.c) ** 2

    @system_property
    def r(self) -> float:
        return self.d - 4.0 * self.c


CONDS = (1.0, 5.0)


def tearDownModule():
    for cls in (M7, Unfollowed, Declared, Dflt, TwoKids, Kb, Ks, Host, Twice, Branchy, SetsItsOwn, Rewrites, Clamps,
                Aliased, Followed, GivesAChild, AliasedInChild, Chained, SolvesC, WritesC, WritesThenGives,
                KeepsThenReverts, Part, Reads, Remakes):
        graph.forget(cls)


def recorded_cs(mids):
    """the `c` recorded on each middle child's last row"""
    out = []
    for mid in mids:
        df = mid.result.dataframe
        ccol = [c for c in df.columns if c.split(".")[-1] == "c"][0]
        out.append(round(float(df[ccol].iloc[-1]), 3))
    return out


class TestGrandchildCondition(unittest.TestCase):
    def _run_grandchild(self, conds, **sub):
        """outer solve(a); per condition a middle solve(d,g) whose grandchild eval sets c"""
        m = M7()
        mids = []
        with m.solve(vars="a", obj="SUM(mid.q)", combos="opt") as outer:
            for ci in conds:
                with outer.solve(name="mid", vars="d,g", obj="q", combos="opt") as mid:
                    mid.eval(c=ci, name="sub", **sub)
                mids.append(mid)
        return m, mids

    def test_a_reverting_grandchild_read_live_stops_the_run(self):
        with self.assertRaises(IllegalArgument) as caught:
            self._run_grandchild(CONDS)
        message = str(caught.exception)
        self.assertIn("'sub'", message)
        self.assertIn("revert=False", message)
        self.assertFalse(bool(graph.active))  # nothing is left open

    def test_a_kept_grandchild_condition_reaches_each_mid(self):
        m, mids = self._run_grandchild(CONDS, revert=False)
        self.assertEqual(recorded_cs(mids), [1.0, 5.0])
        self.assertAlmostEqual(m.a, 3.0, places=3)

    def test_kept_siblings_each_use_their_own_condition(self):
        m, mids = self._run_grandchild((5.0, 1.0), revert=False)
        self.assertEqual(recorded_cs(mids), [5.0, 1.0])
        self.assertAlmostEqual(m.a, 3.0, places=3)

    def test_a_direct_condition_on_the_mid_is_its_own(self):
        m = M7()
        mids = []
        with m.solve(vars="a", obj="SUM(mid.q)", combos="opt") as outer:
            for ci in CONDS:
                mids.append(outer.solve(c=ci, name="mid", vars="d,g", obj="q", combos="opt"))
        self.assertEqual(recorded_cs(mids), [1.0, 5.0])
        self.assertAlmostEqual(m.a, 3.0, places=3)


class TestDeclaredReads(unittest.TestCase):
    """the objective and equations a problem selects by combos read live as named ones do"""

    def test_a_declared_objective_reading_a_reverting_childs_input_stops_the_run(self):
        m = Declared()
        with self.assertRaises(IllegalArgument) as caught:
            with m.solve(combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
        message = str(caught.exception)
        self.assertIn("'sub'", message)
        self.assertIn("revert=False", message)
        self.assertFalse(bool(graph.active))

    def test_a_declared_equation_reading_a_reverting_childs_input_stops_the_run(self):
        m = Declared()
        with self.assertRaises(IllegalArgument):
            with m.solve(combos="eq") as pb:
                pb.eval(c=3.0, name="sub")
        self.assertFalse(bool(graph.active))

    def test_a_kept_childs_input_reaches_the_declared_objective(self):
        m = Declared()
        with m.solve(combos="opt") as pb:
            pb.eval(c=3.0, name="sub", revert=False)
        self.assertAlmostEqual(m.d, 12.0, places=4)


@forge
class Dflt(System):
    """an objective and a limit declared for every problem (no combos)"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d"); dv.add_var_constraint(-99.0, "min"); dv.add_var_constraint(99.0, "max")
    best = Solver.objective("q")
    lim = Solver.con_ineq("cap")

    @system_property
    def q(self) -> float:
        return (self.d - 4.0 * self.c) ** 2

    @system_property
    def cap(self) -> float:
        return 10.0 - self.c


@forge
class TwoKids(System):
    """q reads c through an alias (assumed); a second child writes c and puts it back"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    e: float = field(default=0.0)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        me = self
        return (me.d - 4.0 * getattr(me, "c")) ** 2

    @Solver.procedure(mode="each", combos="wr")
    def wr(self):
        self.c = 10.0 * self.e


@forge
class Kb(Component):
    c: float = field(default=1.0)


@forge
class Ks(Kb):
    """a subclass: armed on its own once its base is armed"""


@forge
class Host(System):
    """q reads k2.c through an alias (assumed): k2 holds a Ks, k1 a Kb"""

    d: float = field(default=0.0)
    k1: Kb = Slot.define(Kb, default_ok=False)
    k2: Kb = Slot.define(Kb, default_ok=False)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        k = getattr(self, "k2")
        return (self.d - 4.0 * getattr(k, "c")) ** 2


@forge
class Twice(System):
    """q reads c through an alias (assumed); a kept middle solve has a reverting grandchild given c"""

    d: float = field(default=0.0)
    g: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")
    gv = Solver.declare_var("g", combos="mid"); gv.add_var_constraint(-99.0, "min", combos="mid"); gv.add_var_constraint(99.0, "max", combos="mid")

    @system_property
    def q(self) -> float:
        me = self
        return (me.d - 4.0 * getattr(me, "c")) ** 2

    @system_property
    def qm(self) -> float:
        return (self.g - 2.0) ** 2


@forge
class Branchy(System):
    """q reads c through an alias only when `use` is set; on these runs it does not"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    use: float = field(default=0.0)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        me = self
        cc = getattr(me, "c") if me.use else 1.0
        return (me.d - 4.0 * cc) ** 2


@forge
class StatedReader(System):
    """q reads d through an alias the map cannot follow, and states it: c is no read of it"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property(reads=["d"])
    def q(self) -> float:
        me = self
        return (getattr(me, "d") - 4.0) ** 2


@forge
class SetsItsOwn(Unfollowed):
    """step code writes c before the child runs: the child puts back the step's own value"""

    @Solver.procedure(mode="each", combos="opt")
    def own(self):
        self.c = 3.0


@forge
class Rewrites(Unfollowed):
    """a pre procedure sets c from e: 1.0 whatever e is, the value c holds"""

    e: float = field(default=0.5)

    @Solver.procedure(combos="opt")
    def setc(self):
        self.c = 1.0 + 0.0 * self.e


@forge
class Clamps(Unfollowed):
    """a pre procedure passes c on: c <- min(c, 10), the value it reads"""

    e: float = field(default=0.5)

    @Solver.procedure(combos="opt")
    def clamp(self):
        self.c = min(self.c, 10.0)


@forge
class Followed(System):
    """q reads c, a read the access rule follows"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    e: float = field(default=0.5)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return (self.d - 4.0 * self.c) ** 2


@forge
class Aliased(Followed):
    """c2 is c under another name (a field-to-field signal): an input given for c2 is c's"""

    c2: float = field(default=1.0)
    alias = Signal.define("c2", "c")


@forge
class GivesAChild(Followed):
    """step code gives a reverting eval of c: a child of the step's case"""

    @Solver.procedure(mode="each", combos="opt")
    def given(self):
        return self.eval(c=3.0, name="given")


@forge
class AliasedInChild(Followed):
    """c2 is c under another name only where its signal is selected: in the default problem (a
    child's), not in one that selects "opt" """

    c2: float = field(default=1.0)
    alias = Signal.define("c2", "c", combos="sig")


@forge
class Chained(Followed):
    """c3 <- c2 <- c: three names of one quantity; q3 reads c3"""

    c2: float = field(default=1.0)
    c3: float = field(default=1.0)
    s1 = Signal.define("c2", "c")
    s2 = Signal.define("c3", "c2")

    @system_property
    def q3(self) -> float:
        return (self.d - 4.0 * self.c3) ** 2


@forge
class SolvesC(System):
    """c is the unknown; q2 reads c2, c under another name"""

    c: float = field(default=1.0)
    c2: float = field(default=1.0)
    alias = Signal.define("c2", "c")
    cv = Solver.declare_var("c", combos="opt"); cv.add_var_constraint(-99.0, "min", combos="opt"); cv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q2(self) -> float:
        return (self.c2 - 6.0) ** 2


@forge
class WritesC(Followed):
    """step code writes c"""

    @Solver.procedure(mode="each", combos="opt")
    def step(self):
        self.c = 2.0


@forge
class WritesThenGives(Followed):
    """step code writes c, then gives a reverting eval of c"""

    @Solver.procedure(mode="each", combos="opt")
    def step(self):
        self.c = 2.0
        return self.eval(c=3.0, name="w")


@forge
class Part(Component):
    c: float = field(default=1.0)


@forge
class Reads(System):
    """answers reading c in every way: an expression, a declared equation, through a signal, a pre
    procedure, a cached getter, a component in a slot; and an unknown c a child can solve"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    c2: float = field(default=1.0)
    e: float = field(default=0.0)
    e2: float = field(default=0.0)
    k: Part = Slot.define(Part)
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")
    cv = Solver.declare_var("c", combos="inner")
    zero = Solver.con_eq("zc", 0.0, combos="inner")
    eqd = Solver.con_eq("d", "c", combos="eqd")
    to_c2 = Signal.define("c2", "c")

    @Solver.procedure
    def quad(self):
        self.e2 = 4.0 * self.c

    @system_property(cache=True)
    def cc(self) -> float:
        return 4.0 * self.c

    @system_property
    def zc(self) -> float:
        return self.c - 3.0

    @system_property
    def q(self) -> float:
        return (self.d - 4.0 * self.c) ** 2

    @system_property
    def q2(self) -> float:
        return (self.d - 4.0 * self.c2) ** 2

    @system_property
    def qe(self) -> float:
        return (self.d - self.e2) ** 2

    @system_property
    def qc(self) -> float:
        return (self.d - self.cc) ** 2

    @system_property
    def qk(self) -> float:
        return (self.d - 4.0 * self.k.c) ** 2


@forge
class OpensAndGives(System):
    """step code opens a problem and gives it from inside its own block"""

    a: float = field(default=1.0)
    got: float = field(default=0.0)

    @Solver.procedure(mode="each", combos="open")
    def runs(self):
        with self.eval(a=2.0, combos="none") as p:
            res = yield p  # (given while it is open: the step runs its points there)
        self.got = float(len(res.dataframe)) + 10.0


@forge
class Remakes(Reads):
    """step code puts a new Part in the slot at every step"""

    @Solver.procedure(mode="each", combos="opt")
    def remake(self):
        self.k = Part(c=self.k.c)


@forge
class KeepsThenReverts(Followed):
    """step code gives a kept eval of c, then a reverting one"""

    @Solver.procedure(mode="each", combos="opt")
    def step(self):
        return [self.eval(c=3.0, name="k", revert=False), self.eval(c=5.0, name="r")]


def trap_warnings(seen) -> list:
    return [w for w in seen if issubclass(w.category, MapWarning) and "puts its run back" in str(w.message)]


class TestNoFalseStop(unittest.TestCase):
    """what is not the trap runs"""

    def test_an_eval_reads_no_objective(self):
        m = Dflt()
        with m.eval(d=[0.0, 4.0, 12.0]) as pb:
            pb.eval(c=3.0, name="whatif")
        self.assertEqual(len(pb.result.dataframe), 3)

    def test_a_child_given_one_of_the_unknowns_runs(self):
        m = Declared()
        with m.solve(combos="opt") as pb:
            pb.eval(d=5.0, name="probe")  # (the solve writes d before every read)
        self.assertAlmostEqual(m.d, 4.0, places=4)

    def test_a_child_given_the_problems_own_input_runs(self):
        m = Declared()
        with m.solve(combos="opt", c=3.0) as pb:
            pb.eval(c=3.0, name="sub")  # (it puts back the problem's own c)
        self.assertAlmostEqual(m.d, 12.0, places=4)

    def test_a_child_given_the_problems_own_sequence_input_runs(self):
        m = Declared()
        with m.solve(combos="opt", sequence=[{"c": 3.0}]) as pb:
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 12.0, places=4)

    def test_a_problem_opened_again_checks_its_children_again(self):
        m = Declared()
        pb = m.solve(combos="opt")
        with pb:
            pass
        with self.assertRaises(IllegalArgument):
            with pb as again:
                again.eval(c=3.0, name="sub")
        self.assertFalse(bool(graph.active))


class TestAssumedRead(unittest.TestCase):
    """a reader of the answer the access rule cannot follow (a function on the way it cannot read):
    where a reverting child of the step was given an input that is not the problem's own, the run
    stops and asks what the reader reads (``reads=``), whether or not it reads that input"""

    def test_an_assumed_read_that_happens_stops_the_run(self):
        m = Unfollowed()
        with self.assertRaises(IllegalArgument) as caught:
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
        message = str(caught.exception)
        self.assertIn("'sub'", message)
        self.assertIn("revert=False", message)
        self.assertIn("reads=", message)  # (what states what the reader reads)
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)  # nothing is put on the class

    def test_a_reader_the_map_cannot_follow_stops_even_where_it_reads_no_input(self):
        m = Branchy()  # (q reads c only when `use` is set; here it is not: the map cannot know)
        with self.assertRaises(IllegalArgument) as caught:
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
        self.assertIn("reads=", str(caught.exception))
        self.assertFalse(bool(graph.active))

    def test_a_statement_of_what_the_reader_reads_lets_it_run(self):
        m = StatedReader()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
        self.assertEqual(trap_warnings(seen), [])
        self.assertAlmostEqual(m.d, 4.0, places=4)

    def test_a_kept_child_arms_nothing(self):
        m = Unfollowed()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub", revert=False)
        self.assertEqual(trap_warnings(seen), [])
        self.assertAlmostEqual(m.d, 12.0, places=4)
        self.assertNotIn("c", type(m).__dict__)

    def test_a_second_child_that_writes_and_puts_back_the_field_leaves_it_armed(self):
        m = TwoKids()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
                pb.eval(e=0.5, name="b", combos="wr")  # writes c = 5 at its step, puts it back
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)

    def test_a_subclass_is_armed_whatever_is_armed_on_its_base(self):
        for given in ({"k1.c": 3.0, "k2.c": 3.0}, {"k2.c": 3.0, "k1.c": 3.0}, {"k2.c": 3.0}):
            h = Host(k1=Kb(), k2=Ks())
            with self.assertRaises(IllegalArgument, msg=str(given)):
                with h.solve(vars="d", obj="q", combos="opt") as pb:
                    pb.eval(**given, name="sub")
            self.assertNotIn("c", Kb.__dict__)
            self.assertNotIn("c", Ks.__dict__)

    def test_a_field_armed_by_two_problems_stands_for_each(self):
        m = Twice()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")
                with pb.solve(name="mid", vars="g", obj="qm", combos="mid") as mid:
                    mid.eval(c=1.0, name="gc")  # (the value c holds: no write)
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)

    def test_the_loop_body_setting_the_value_the_field_holds_stops_the_run(self):
        # (an unchanged write is no write: it does not make the put-back value the step's own)
        m = Unfollowed(c=3.0)
        pb = m.solve(vars="d", obj="q", combos="opt")
        pb.eval(c=5.0, name="sub")
        with self.assertRaises(IllegalArgument):
            with pb:
                while pb.next():
                    m.c = 3.0
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)

    def test_a_pre_procedure_setting_the_value_the_field_holds_stops_the_run(self):
        m = Rewrites()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=5.0, name="sub")
                pb.eval(e=0.75, name="keep", revert=False)  # (the settle after it runs setc again)
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)

    def test_a_procedure_passing_the_put_back_value_on_stops_the_run(self):
        m = Clamps()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=5.0, name="sub")
                pb.eval(e=0.75, name="keep", revert=False)  # (the settle after it runs clamp again)
        self.assertFalse(bool(graph.active))
        self.assertNotIn("c", type(m).__dict__)

    def test_the_steps_own_value_put_back_is_no_trap(self):
        m = SetsItsOwn()
        with m.solve(vars="d", obj="q", combos="opt") as pb:
            pb.eval(c=5.0, name="sub")
        self.assertAlmostEqual(m.d, 12.0, places=4)  # q read c = 3, the step's own
        self.assertNotIn("c", type(m).__dict__)


class TestWhichInputs(unittest.TestCase):
    """the inputs a reverting child is given, whatever name they are given by, and whichever way the
    child comes to the step; the problem's own inputs are its own at every point only"""

    def test_a_child_given_an_alias_of_the_field_stops_the_run(self):
        m = Aliased()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c2=3.0, name="sub")  # (written to c)
        self.assertFalse(bool(graph.active))

    def test_a_problem_given_an_alias_of_the_field_owns_it(self):
        m = Aliased()
        with m.solve(vars="d", obj="q", combos="opt", c2=5.0) as pb:  # (written to c)
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 20.0, places=4)

    def test_a_sequence_input_a_row_leaves_out_is_not_the_problems_own(self):
        m = Followed()
        with self.assertRaises(IllegalArgument):  # (at the second point c is the put-back value)
            with m.solve(vars="d", obj="q", combos="opt", sequence=[{"c": 2.0}, {"e": 0.7}], carry=False) as pb:
                pb.eval(c=3.0, name="sub")
        self.assertFalse(bool(graph.active))

    def test_a_sequence_input_the_first_row_sets_carries_as_the_problems_own(self):
        m = Followed()
        with m.solve(vars="d", obj="q", combos="opt", sequence=[{"c": 2.0}, {"e": 0.7}], carry=True) as pb:
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 8.0, places=4)  # (c = 2 carries to the second point)

    def test_a_sequence_input_every_row_sets_is_the_problems_own(self):
        m = Followed()
        with m.solve(vars="d", obj="q", combos="opt", sequence=[{"c": 2.0}, {"c": 2.5, "e": 0.7}]) as pb:
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 10.0, places=4)

    def test_a_reverting_problem_step_code_gives_stops_the_run(self):
        m = GivesAChild()
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt"):
                pass
        self.assertFalse(bool(graph.active))

    def test_a_child_given_an_alias_by_its_own_signals_stops_the_run(self):
        m = AliasedInChild()
        with self.assertRaises(IllegalArgument):  # (the child writes c: its signal is on in it)
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c2=3.0, name="sub")
        self.assertFalse(bool(graph.active))

    def test_an_alias_given_to_the_child_of_the_problems_own_quantity_runs(self):
        m = Chained()
        with m.solve(vars="d", obj="q3", combos="opt", c=2.0) as pb:
            pb.eval(c2=3.0, name="sub")  # (written to c: the problem's own, put back to 2)
        self.assertAlmostEqual(m.d, 8.0, places=4)

    def test_an_unknown_given_to_the_child_by_another_name_runs(self):
        m = SolvesC()
        with m.solve(vars="c", obj="q2", combos="opt") as pb:
            pb.eval(c2=3.0, name="sub")  # (written to c: the solver's)
        self.assertAlmostEqual(m.c, 6.0, places=4)

    def test_the_step_writing_the_field_and_giving_the_child_runs(self):
        m = WritesThenGives()
        with m.solve(vars="d", obj="q", combos="opt"):
            pass
        self.assertAlmostEqual(m.d, 8.0, places=4)

    def test_the_step_writing_the_field_beside_an_attached_child_runs(self):
        m = WritesC()
        with m.solve(vars="d", obj="q", combos="opt") as pb:
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 8.0, places=4)

    def test_the_loop_body_writing_the_field_after_the_child_runs(self):
        m = Followed()
        pb = m.solve(vars="d", obj="q", combos="opt")
        pb.eval(c=3.0, name="sub")
        with pb:
            while pb.next():
                m.c = 2.0
        self.assertAlmostEqual(m.d, 8.0, places=4)

    def test_a_kept_child_before_a_reverting_one_keeps_its_value(self):
        m = KeepsThenReverts()
        with m.solve(vars="d", obj="q", combos="opt"):
            pass
        self.assertAlmostEqual(m.d, 12.0, places=4)
        n = Followed()
        with n.solve(vars="d", obj="q", combos="opt") as pb:
            pb.eval(c=3.0, name="k", revert=False)
            pb.eval(c=5.0, name="r")
        self.assertAlmostEqual(n.d, 12.0, places=4)

    def test_the_steps_own_write_after_the_child_is_read_without_a_warning(self):
        m = Unfollowed()
        pb = m.solve(vars="d", obj="q", combos="opt")
        pb.eval(c=3.0, name="sub")
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with pb:
                while pb.next():
                    m.c = 7.0
        self.assertAlmostEqual(m.d, 28.0, places=4)
        self.assertEqual(trap_warnings(seen), [])


@forge
class Pot(System):
    """h integrates dh, whose rate reads k; the answer reads h"""

    d: float = field(default=0.0)
    h: float = field(default=0.0)
    k: float = field(default=1.0)
    hi = Time.integrate("h", "dh")
    dv = Solver.declare_var("d", combos="opt"); dv.add_var_constraint(-99.0, "min", combos="opt"); dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def dh(self) -> float:
        return self.k * (1.0 - self.h)

    @system_property
    def qh(self) -> float:
        return (self.d - 4.0 * self.h) ** 2


@forge
class Tank(System):
    """s integrates q; the answer reads s; nothing in the solve marches it"""

    x: float = field(default=0.0)
    q: float = field(default=1.0)
    s: float = field(default=0.0)
    fill = Time.integrate("s", "q", combos="march")
    xv = Solver.declare_var("x", combos="opt")
    o = Solver.objective("loss", combos="opt")

    @system_property
    def loss(self) -> float:
        return (self.x - 2.0) ** 2 + self.s


class TestThroughAnIntegrator(unittest.TestCase):
    def test_a_reverting_march_given_an_input_of_a_rate_the_answer_reads_stops_the_run(self):
        m = Pot()
        with self.assertRaises(IllegalArgument) as caught:
            with m.solve(vars="d", obj="qh", combos="opt") as pb:
                pb.simulate(dt=0.25, endtime=1.0, name="sim", k=2.0)
        # (the answer reads h, which sim marches and puts back: the transient rule refuses it first)
        self.assertIn("sim.qh", str(caught.exception))
        self.assertFalse(bool(graph.active))

    def test_a_reverting_eval_given_an_input_of_a_rate_runs_where_nothing_marches(self):
        t = Tank()
        with t.solve(combos="opt") as pb:
            pb.eval(q=5.0, name="sub")  # (s does not move without a march: the answer is the same)
        self.assertAlmostEqual(t.x, 2.0, places=5)
        self.assertEqual((t.q, t.s), (1.0, 0.0))


class TestHowTheAnswerReads(unittest.TestCase):
    """the field a reverting child put back stops the run however the answer reads it: directly,
    through an expression or a declaration, a signal, a pre procedure, a cached getter, a component
    in a slot; from a child within a child that reverts; the unknown a child solves"""

    def _run(self, child, keep=False, how="eval", **solve):
        m = Reads(k=Part())
        options = dict(vars="d", combos="opt")
        options.update(solve)
        with m.solve(**options) as pb:
            getattr(pb, how)(**child, name="sub", revert=not keep)
        return m

    def assertStops(self, child, **solve):
        with self.assertRaises(IllegalArgument):
            self._run(child, **solve)
        self.assertFalse(bool(graph.active))

    def test_through_an_expression(self):
        self.assertStops({"c": 3.0}, zeros="d - c")

    def test_through_a_declared_equation(self):
        self.assertStops({"c": 3.0}, combos="opt,eqd")

    def test_through_a_signal(self):
        self.assertStops({"c": 3.0}, obj="q2")

    def test_through_a_pre_procedure(self):
        self.assertStops({"c": 3.0}, obj="qe")

    def test_through_a_cached_getter(self):
        self.assertStops({"c": 3.0}, obj="qc")

    def test_a_component_in_a_slot(self):
        self.assertStops({"k": Part(c=3.0)}, obj="qk")

    def test_a_component_in_a_slot_with_a_field_of_it(self):
        self.assertStops({"k": Part(), "k.c": 3.0}, obj="qk")

    def test_the_unknown_a_child_solves(self):
        with self.assertRaises(IllegalArgument):
            self._run(dict(vars="c", combos="inner"), how="solve", obj="q")

    def test_from_a_child_within_a_reverting_child(self):
        m = Reads(k=Part())
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                with pb.eval(e=1.0, name="mid") as mid:
                    mid.eval(c=3.0, name="sub", revert=False)
        self.assertFalse(bool(graph.active))

    def test_a_kept_child_reads_its_value(self):
        self.assertAlmostEqual(self._run({"c": 3.0}, keep=True, obj="qc").d, 12.0, places=4)
        self.assertAlmostEqual(self._run({"c": 3.0}, keep=True, zeros="d - c").d, 3.0, places=4)

    def test_the_problems_own_component_is_its_own(self):
        m = Reads(k=Part())
        with m.solve(vars="d", obj="qk", combos="opt", k=Part(c=2.0)) as pb:
            pb.eval(**{"k.c": 3.0}, name="sub")
        self.assertAlmostEqual(m.d, 8.0, places=4)


class TestRecords(unittest.TestCase):
    """what a run records of its children's writes is for the step that runs it (a problem around);
    a component made again at every step is a new address each time"""

    def test_a_run_no_step_watches_keeps_no_record_of_its_children(self):
        m = Remakes(k=Part())
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with m.solve(vars="d", obj="q", combos="opt", e=[0.0, 1.0]) as pb:
                run = pb._open  # (the records are the run's: kept on its root)
                pb.eval(**{"k.c": 3.0}, name="sub")
        self.assertAlmostEqual(m.d, 4.0, places=4)
        self.assertEqual(dict(run._lost), {})
        self.assertLessEqual(len(run._wrote), 2)  # (its unknown, and its input)
        self.assertLessEqual(len(trap_warnings(seen)), 1)  # (one field to the reader, step after step)

    def test_a_problem_keeps_no_record_of_its_runs(self):
        """what a run wrote, put back and whether it marched are the run's (its root's): the step
        that ran it reads them as it ends, and the problem keeps none of them"""
        m = Reads(k=Part())
        with m.solve(vars="d", obj="qc", combos="opt") as pb:
            kept = pb.eval(c=3.0, name="keep", revert=False)
            gone = pb.eval(e=1.0, name="gone")
        self.assertAlmostEqual(m.d, 12.0, places=4)
        for problem in (pb, kept, gone):
            for name in ("_wrote", "_lost", "_limits", "_marched"):
                self.assertNotIn(name, vars(problem), name)
        self.assertFalse(hasattr(Problem, "_marched"))
        self.assertIsNone(kept._watched)  # (no step runs it now)

    def test_a_problem_given_while_it_is_open_runs_there(self):
        """step code may open a problem and give it from inside its own block: the step runs its
        points in that open run, then reads the run as it reads any child's"""
        y = OpensAndGives()
        y.eval(combos="open", revert=False)()
        self.assertEqual((y.a, y.got), (1.0, 11.0))  # (its input put back; one row read)
        self.assertEqual((graph.open_problems, graph.active), ([], []))

    def test_a_reverting_middle_run_still_hands_up_what_its_child_wrote(self):
        m = Reads(k=Part())
        with self.assertRaises(IllegalArgument):
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                with pb.eval(e=1.0, name="mid") as mid:
                    mid.eval(c=3.0, name="sub")
        self.assertFalse(bool(graph.active))


if __name__ == "__main__":
    unittest.main()
