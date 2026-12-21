"""I1: the step point. Step code (`@Solver.procedure(mode="each")`) and a problem's children run
where a step's state is settled and before anything is read: once per eval point, once per distinct
x a solve evaluates and once more at its answer, once per output time of a transient; never in a
settle pass, a rate evaluation or the refresh after a revert. A verb called on a problem builds a
child that the problem runs at each of its steps; a procedure may return or yield problems for its
problem to run."""

import gc
import math
import unittest
import warnings

from engforge import Component, System, forge, field, Signal, Slot, Solver, Time
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Square(System):
    """y = x**2 is step code; the equation y = 4 reads it: x = 2"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(0.0, "min", combos="fit")
    xv.add_var_constraint(10.0, "max", combos="fit")
    eq = Solver.con_eq("y", 4.0, combos="fit")
    RUNS = []
    KID = []

    @Solver.procedure(mode="each", combos="fit")
    def square(self):
        Square.RUNS.append(self.x)
        self.y = self.x**2

    @Solver.procedure(mode="each", combos="kid")
    def kid(self):
        Square.KID.append(self.x)


@forge
class Pot(System):
    """a held system: it has the verbs"""

    h: float = field(default=0.0)
    fill = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return 1.0 - self.h


@forge
class Marker(System):
    """step code that writes a field and keeps a transient of the pot it holds"""

    pot: Pot = Slot.define(Pot)
    mark: float = field(default=0.0)
    go: float = field(default=0.0)

    @Solver.procedure(mode="each")
    def step(self):
        self.mark = self.go + 1.0
        self.pot.simulate(dt=0.1, duration=0.5, revert=False)()


@forge
class Asker(System):
    """a procedure that yields a problem and reads its result, and one that returns a problem"""

    x: float = field(default=1.0)
    got: float = field(default=0.0)

    @Solver.procedure(mode="each", combos="yield")
    def ask(self):
        res = yield self.eval(combos="none")
        self.got = float(len(res.dataframe)) + 10.0

    @Solver.procedure(mode="each", combos="return")
    def hand(self):
        return self.eval(combos="none")


@forge
class Watched(System):
    """a callable objective that keeps a transient of its pot: what time does each read see?"""

    pot: Pot = Slot.define(Pot)
    x: float = field(default=0.0)
    SEEN = []
    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(-5.0, "min", combos="fit")
    xv.add_var_constraint(5.0, "max", combos="fit")

    def cost(sys, prob=None):
        Watched.SEEN.append(sys.pot.time)
        sys.pot.simulate(dt=0.1, duration=0.5, revert=False)()
        return (sys.x - 1.0) ** 2

    best = Solver.objective(cost, combos="fit")


@forge
class NoVar(System):
    """no unknown: a solve of it evaluates; its step code triples x"""

    x: float = field(default=1.0)
    out: float = field(default=0.0)
    RUNS = []

    @Solver.procedure(mode="each")
    def go(self):
        NoVar.RUNS.append(self.x)
        self.out = 3.0 * self.x


@forge
class Root2(System):
    """min (s - 1.5)^2 over 0 <= x <= 4, s = sqrt(x) by step code (undefined below 0). The system
    starts at x = -1, outside the bounds."""

    x: float = field(default=-1.0)
    s: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(0.0, "min", combos="fit")
    xv.add_var_constraint(4.0, "max", combos="fit")
    best = Solver.objective("miss", combos="fit")
    SEEN = []

    @Solver.procedure(mode="each", combos="fit")
    def root(self):
        Root2.SEEN.append(self.x)
        self.s = math.sqrt(self.x)

    @system_property
    def miss(self) -> float:
        return (self.s - 1.5) ** 2


@forge
class Doubler(System):
    """y = 2 q by a pre procedure, z = q by a signal; step code adds 10 to q"""

    q: float = field(default=1.0)
    y: float = field(default=0.0)
    z: float = field(default=0.0)
    zz = Signal.define("z", "q")

    @Solver.procedure
    def dbl(self):
        self.y = 2.0 * self.q

    @Solver.procedure(mode="each", combos="bump")
    def bump(self):
        self.q = self.q + 10.0


@forge
class Cell(Component):
    """dh/dt = q - h"""

    h: float = field(default=0.0)
    q: float = field(default=1.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return self.q - self.h


@forge
class Rack(System):
    """a cell in a slot; step code puts a new cell (q = 2) in the slot at t = 0.5"""

    cell = Slot.define(Cell)
    NEW = []

    @Solver.procedure(mode="each", combos="swap")
    def swap(self):
        if self.time == 0.5 and not Rack.NEW:
            Rack.NEW.append(Cell(q=2.0))
            self.cell = Rack.NEW[0]


@forge
class RackE(System):
    """a pre procedure puts a new cell in the slot at t >= 0.5, in the middle of a march"""

    cell = Slot.define(Cell)
    NEW = []

    @Solver.procedure(combos="preswap")
    def swap(self):
        if self.time >= 0.5 and not RackE.NEW:
            RackE.NEW.append(Cell(q=2.0))
            self.cell = RackE.NEW[0]


@forge
class RackCopy(System):
    """step code puts a copy of the cell (its values, another object) in the slot at t = 0.5"""

    cell = Slot.define(Cell)
    NEW = []

    @Solver.procedure(mode="each", combos="copy")
    def copy(self):
        if self.time == 0.5 and not RackCopy.NEW:
            RackCopy.NEW.append(Cell(q=self.cell.q, h=self.cell.h))
            self.cell = RackCopy.NEW[0]


@forge
class Counted(System):
    """y = x**2 by a pre procedure, which counts its runs; y = 4 at x = 2 (combos fit)"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)
    q: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(0.0, "min", combos="fit")
    xv.add_var_constraint(10.0, "max", combos="fit")
    eq = Solver.con_eq("y", 4.0, combos="fit")
    RUNS = []

    @Solver.procedure
    def square(self):
        Counted.RUNS.append(self.x)
        self.y = self.x**2


@forge
class Booking(System):
    """step code writes w; a pre procedure (combos side) runs a problem of its own"""

    w: float = field(default=0.0)
    x: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="side")
    xv.add_var_constraint(-5.0, "min", combos="side")
    xv.add_var_constraint(5.0, "max", combos="side")

    @Solver.procedure(combos="side")
    def side(self):
        self.eval(combos="none")()

    @Solver.procedure(mode="each", combos="side")
    def mark(self):
        self.w = self.x + 1.0


class TestStepCode(unittest.TestCase):
    def setUp(self):
        Square.RUNS.clear()
        Square.KID.clear()

    def test_a_solve_runs_its_step_code_once_per_candidate_and_at_the_answer(self):
        s = Square()
        out = s.solve(combos="fit")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(s.x, 2.0, places=6)
        runs = Square.RUNS
        self.assertEqual(len(runs), len(set(runs)) + 1)  # every candidate once, the answer again
        self.assertEqual(runs[-1], s.x)

    def test_an_eval_runs_it_once_per_point(self):
        df = Square().eval(x=[1.0, 3.0], combos="fit")().dataframe
        self.assertEqual(Square.RUNS, [1.0, 3.0])
        self.assertEqual(df["y"].tolist(), [1.0, 9.0])

    def test_a_reverting_eval_with_step_code_leaves_the_system_as_found(self):
        m = Marker()
        df = m.eval(go=[1.0, 2.0])().dataframe
        self.assertEqual(df["mark"].tolist(), [2.0, 3.0])
        self.assertEqual((m.mark, m.go, m.pot.h, m.pot.time), (0.0, 0.0, 0.0, 0))

    def test_a_transient_runs_it_once_per_output_time(self):
        @forge
        class Ticker(System):
            pot: Pot = Slot.define(Pot)
            TIMES = []

            @Solver.procedure(mode="each")
            def tick(self):
                Ticker.TIMES.append(self.time)

        try:
            Ticker().simulate(dt=0.25, duration=1.0)()
            self.assertEqual(Ticker.TIMES, [0.0, 0.25, 0.5, 0.75, 1.0])
        finally:
            graph.forget(Ticker)


class TestChildren(unittest.TestCase):
    def setUp(self):
        Square.RUNS.clear()
        Square.KID.clear()

    def test_a_verb_on_an_open_problem_attaches_a_child_it_runs_at_each_step(self):
        s = Square()
        with s.solve(combos="fit") as pb:
            child = pb.eval(combos="kid")
        self.assertAlmostEqual(s.x, 2.0, places=6)
        self.assertEqual(len(Square.KID), len(Square.RUNS))  # with every step, the answer too
        self.assertEqual(Square.KID[-1], s.x)
        kids = pb.result.cases[0].children
        self.assertEqual(len(kids), 1)  # the answer's pass
        self.assertEqual(kids[0].name, child.name)

    def test_a_child_opened_in_the_block_declares_its_own_children(self):
        # `with pb.solve(...) as fit: fit.simulate(...)` (control_gains): the child's block runs
        # nothing; it lays out what the child runs at each of its own steps
        s = Square()
        with s.eval(x=[1.0, 3.0], combos="none") as pb:
            with pb.solve(combos="fit") as fit:
                fit.eval(combos="kid")
            self.assertEqual((Square.RUNS, Square.KID), ([], []))  # declared, not run
        self.assertTrue(Square.RUNS)  # the child solve ran at both points of the eval
        self.assertEqual(len(Square.KID), len(Square.RUNS))  # its child at each of its steps
        self.assertEqual(fit.result.name, fit.name)

    def test_a_yielded_problem_sends_its_result_back(self):
        a = Asker()
        a.eval(combos="yield", revert=False)()
        self.assertEqual(a.got, 11.0)

    def test_a_returned_problem_is_run_by_the_problem(self):
        a = Asker()
        res = a.eval(combos="return")()
        kids = res.cases[0].children
        self.assertEqual([k.name for k in kids], ["hand"])


class TestStartRead(unittest.TestCase):
    def test_the_start_is_read_through_the_evaluation(self):
        # until I1 the start was read outside the candidates: a kept transient in the objective
        # moved the time every candidate then started from
        Watched.SEEN.clear()
        w = Watched()
        out = w.solve(combos="fit")()["output"][0]
        self.assertTrue(out["success"])
        self.assertAlmostEqual(w.x, 1.0, places=5)
        self.assertEqual(set(Watched.SEEN), {0.0})


class TestStepReview(unittest.TestCase):
    """found in the review of I1 and I2"""

    def test_a_solve_with_no_unknown_has_the_step_of_an_eval_point(self):
        NoVar.RUNS.clear()
        nv = NoVar()
        with nv.solve() as pb:
            kid = pb.eval(name="kid")
        self.assertEqual(len(NoVar.RUNS), 2)  # its own step, and the step of its child's point
        self.assertIsNotNone(kid.result)
        self.assertEqual(nv.out, 3.0)
        finals = []
        with NoVar().solve() as proc:
            while proc.next():
                finals.append(proc.final)
        self.assertEqual(finals, [True])

    def test_the_start_is_read_within_the_bounds(self):
        Root2.SEEN.clear()
        r = Root2()
        out = r.solve(combos="fit")()["output"][0]
        self.assertTrue(out["success"])
        self.assertEqual(out["Xstart"], {"x": 0.0})  # the start the solve read
        self.assertAlmostEqual(r.x, 2.25, places=5)
        self.assertGreaterEqual(min(Root2.SEEN), 0.0)  # no step outside the bounds

    def test_a_write_at_a_step_reaches_the_pre_procedures(self):
        d = Doubler()
        df = d.eval(q=[1.0, 2.0], combos="bump")().dataframe
        self.assertEqual(list(zip(df["q"], df["y"], df["z"])), [(11.0, 22.0, 11.0), (12.0, 24.0, 12.0)])

    def test_a_component_put_in_a_slot_at_an_output_time_is_marched(self):
        Rack.NEW.clear()
        rk = Rack(cell=Cell())
        rk.simulate(dt=0.25, duration=1.0, revert=False, combos="swap")()
        (new,) = Rack.NEW
        self.assertIs(rk.cell, new)
        self.assertAlmostEqual(new.h, 2.0 * (1 - math.exp(-0.5)), places=5)


class TestStepReviewOfI3(unittest.TestCase):
    """found in the verification round of I3"""

    def test_a_pre_procedure_does_not_change_what_a_march_holds(self):
        RackE.NEW.clear()
        with self.assertRaises(IllegalArgument) as said:
            RackE(cell=Cell()).simulate(dt=0.25, duration=1.5, revert=False, combos="preswap")()
        self.assertIn("step code", str(said.exception))
        self.assertFalse(bool(graph.active))

    def test_the_loop_body_sees_the_step_settled(self):
        d = Doubler()
        seen = []
        with d.eval(q=[1.0, 2.0], combos="bump") as proc:
            while proc.next():
                seen.append((d.q, d.y, d.z))
        self.assertEqual(seen, [(11.0, 22.0, 11.0), (12.0, 24.0, 12.0)])

    def test_a_child_that_puts_back_what_it_wrote_costs_no_pass(self):
        # its own point runs the pre procedure as any child's does; nothing more for what it put back
        Counted.RUNS.clear()
        with Counted().solve(combos="fit") as pb:
            pb.eval(name="ev")
        plain = len(Counted.RUNS)
        Counted.RUNS.clear()
        with Counted().solve(combos="fit") as pb:
            pb.eval(q=2.0, name="ev")
        self.assertEqual(len(Counted.RUNS), plain)

    def test_a_copy_put_in_a_slot_at_an_output_time_is_marched(self):
        # the copy has the cell's values: it is still another component, which the march integrates
        RackCopy.NEW.clear()
        rk = RackCopy(cell=Cell())
        rk.simulate(dt=0.25, duration=1.0, revert=False, combos="copy")()
        (new,) = RackCopy.NEW
        self.assertIs(rk.cell, new)
        self.assertAlmostEqual(new.h, 1 - math.exp(-1.0), places=5)

    def test_the_pass_after_a_step_books_no_problem_twice(self):
        b = Booking()
        res = b.solve(obj="(x - 1) ** 2", combos="side")()
        names = [r.name for r in res.cases[0].children]
        self.assertEqual(names.count(None), 1)  # the pre procedure's problem, of the answer's pass


class TestFreeProblem(unittest.TestCase):
    def test_a_verb_on_the_system_inside_an_open_problem_says_to_attach_it(self):
        s = Square()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            with s.eval() as pb:
                s.eval(combos="kid")  # built on the system, never run
            gc.collect()
        text = " ".join(str(w.message) for w in said)
        self.assertIn("was never run", text)
        self.assertIn("attaches a child", text)


def tearDownModule():
    for cls in (Square, Pot, Marker, Asker, Watched, NoVar, Root2, Doubler, Cell, Rack, RackE,
                Counted, Booking, RackCopy):
        graph.forget(cls)


@forge
class Conditioned(System):
    """q = (d - 4 c)^2: the best d is 4 c"""

    d: float = field(default=0.0)
    c: float = field(default=1.0)
    dv = Solver.declare_var("d", combos="opt")
    dv.add_var_constraint(-99.0, "min", combos="opt")
    dv.add_var_constraint(99.0, "max", combos="opt")

    @system_property
    def q(self) -> float:
        return (self.d - 4.0 * self.c) ** 2


class TestChildConditions(unittest.TestCase):
    """a child that sets an input of its parent's step (the deep-nesting case): a child that
    reverts leaves only its Result, so its input is gone before the parent reads -- a parent whose
    objective reads that input live is stopped, with the way out; a kept child's input belongs to
    the step, and a child's value read by name is the child's"""

    def test_a_reverting_childs_input_read_live_stops_the_run(self):
        m = Conditioned()
        with self.assertRaises(IllegalArgument) as caught:
            with m.solve(vars="d", obj="q", combos="opt") as pb:
                pb.eval(c=3.0, name="sub")  # eval reverts: c would be 1 again when q is read
        self.assertIn("revert=False", str(caught.exception))
        self.assertIn("sub.<value>", str(caught.exception))
        self.assertFalse(bool(graph.active))  # nothing is left open

    def test_a_kept_childs_input_is_the_steps(self):
        m = Conditioned()
        with m.solve(vars="d", obj="q", combos="opt") as pb:
            pb.eval(c=3.0, name="sub", revert=False)
        self.assertAlmostEqual(m.d, 12.0, places=4)

    def test_a_childs_value_read_by_name_is_the_childs(self):
        m = Conditioned()
        with m.solve(vars="d", obj="sub.q", combos="opt") as pb:
            pb.eval(c=3.0, name="sub")
        self.assertAlmostEqual(m.d, 12.0, places=4)


if __name__ == "__main__":
    unittest.main()
