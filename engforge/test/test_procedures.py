"""Procedures: methods tagged @Solver.procedure, run on every evaluation of a problem.

Untagged procedures run in every problem; a procedure tagged with combos runs only when one of its
combos is selected. Collection walks the whole tree, parents before children.
"""

import unittest

from engforge import System, Component, forge, field, Slot, Solver, Signal, Time
from engforge.properties import system_property
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph


@forge
class Grandchild(Component):
    ran: int = field(default=0)

    @Solver.procedure
    def count(self):
        self.ran += 1


@forge
class Child(Component):
    gc: Grandchild = Slot.define(Grandchild)
    ran: int = field(default=0)
    design_ran: int = field(default=0)

    @Solver.procedure
    def count(self):
        self.ran += 1

    @Solver.procedure(combos="design")
    def size(self):
        self.design_ran += 1


@forge
class Top(System):
    child: Child = Slot.define(Child)
    order: str = field(default="")

    @Solver.procedure
    def first(self):
        self.order += "a"

    @Solver.procedure
    def second(self):
        self.order += "b"


@forge
class Leaf(Component):
    y: float = field(default=0.0)


@forge
class Broadcast(System):
    """x is the unknown on the parent; a procedure hands it to the child, whose property closes it."""

    leaf: Leaf = Slot.define(Leaf)
    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure
    def push(self):
        self.leaf.y = self.x

    @system_property
    def resid(self) -> float:
        return self.leaf.y**2 - 4.0


def _top():
    return Top(child=Child(gc=Grandchild()))


class TestProcedureCollection(unittest.TestCase):
    def test_whole_tree_is_collected_parents_first(self):
        names = list(_top().collect_procedures())
        self.assertEqual(
            names, ["first", "second", "child.count", "child.size", "child.gc.count"]
        )

    def test_grandchild_procedure_runs(self):
        s = _top()
        with Scope(s, {}):
            pass  # entering applies signals and runs the procedures
        self.assertGreater(s.child.gc.ran, 0)

    def test_definition_order_within_a_component(self):
        s = _top()
        with Scope(s, {}, revert=False):
            pass
        self.assertTrue(s.order.startswith("ab"), s.order)


class TestProcedureCombos(unittest.TestCase):
    def test_tagged_procedure_runs_only_when_selected(self):
        s = _top()
        with Scope(s, {}) as px:
            self.assertNotIn("child.size", px.root.plan._procedures)
        self.assertEqual(s.child.design_ran, 0)

        with Scope(s, dict(combos="design")) as px:
            self.assertIn("child.size", px.root.plan._procedures)
        self.assertGreater(s.child.design_ran, 0)

    def test_untagged_procedure_runs_under_any_combo(self):
        s = _top()
        with Scope(s, dict(combos="design")) as px:
            self.assertIn("child.count", px.root.plan._procedures)
            self.assertIn("child.gc.count", px.root.plan._procedures)


class TestProcedureInASolve(unittest.TestCase):
    def test_procedure_runs_inside_the_solve(self):
        s = Broadcast(leaf=Leaf())
        s.solve()()
        self.assertAlmostEqual(s.x, 2.0, places=4)
        self.assertAlmostEqual(s.leaf.y, 2.0, places=4)


@forge
class Staged(System):
    """x^2 = 4; a post procedure counts its runs and reports what it saw"""

    x: float = field(default=1.0)
    post_runs: int = field(default=0)
    report: float = field(default=0.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("resid", 0.0)

    @Solver.procedure(mode="post")
    def summarize(self):
        self.post_runs += 1
        self.report = self.x * 10.0

    @system_property
    def resid(self) -> float:
        return self.x**2 - 4.0


CALLS = []  # what Both.stamp saw, in order (outside the system: not part of its state)


@forge
class Both(System):
    x: float = field(default=1.0)

    @Solver.procedure(mode="both")
    def stamp(self):
        CALLS.append(self.x)


@forge
class Leaky(System):
    """a transient with a post procedure"""

    h: float = field(default=1.0)
    mark: float = field(default=0.0)
    post_runs: int = field(default=0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return -self.h

    @Solver.procedure(mode="post")
    def tally(self):
        self.post_runs += 1
        self.mark = self.h


@forge
class Derived(Component):
    g: float = field(default=2.0)
    gain: float = field(default=0.0)

    @Solver.procedure
    def derive(self):
        self.gain = 3.0 * self.g


@forge
class Rebuilder(System):
    """a procedure builds the part from g on every call, and the part derives its own gain:
    y * 3g = 6"""

    part = Slot.define(Derived)
    g: float = field(default=2.0)
    y: float = field(default=3.0)
    yv = Solver.declare_var("y")
    eq = Solver.con_eq("res", 0.0)

    @Solver.procedure
    def build(self):
        self.part = Derived(g=self.g)

    @system_property
    def res(self) -> float:
        return self.y * self.part.gain - 6.0


@forge
class Summary(System):
    """a post procedure keeps a summary outside fields (as econ keeps its costs)"""

    x: float = field(default=1.0)

    @Solver.procedure(mode="post")
    def summarize(self):
        self._summary = 10.0 * self.x
        self.mark_changed()

    @system_property
    def summary(self) -> float:
        return getattr(self, "_summary", 0.0)


@forge
class Ledger(System):
    """a post signal books x once per state (acc <- acc + x), beside an unrelated post procedure"""

    x: float = field(default=1.0)
    acc: float = field(default=0.0)
    stamp: float = field(default=0.0)
    book = Signal.define("acc", "acc_next", mode="post")

    @system_property
    def acc_next(self) -> float:
        return self.acc + self.x

    @Solver.procedure(mode="post")
    def mark(self):
        self.stamp = 10.0 * self.x


@forge
class Note(Component):
    v: float = field(default=0.0)


@forge
class LedgerNote(Ledger):
    """and a post procedure that puts a new note in a slot"""

    note = Slot.define(Note)

    @Solver.procedure(mode="post")
    def jot(self):
        self.note = Note(v=self.x)


def _scaled(src, dst, k):
    def proc(self):  # every procedure this makes is named `proc`
        setattr(self, dst, k * getattr(self, src))

    return proc


@forge
class Made(System):
    """two procedures made by one factory: their functions share a name"""

    x: float = field(default=1.0)
    a: float = field(default=0.0)
    b: float = field(default=0.0)
    make_a = Solver.procedure(_scaled("x", "a", 2.0))
    make_b = Solver.procedure(_scaled("x", "b", 3.0))


@forge
class Pipe(Component):
    """a pipe that holds the line it is in (the line holds it too)"""

    g: float = field(default=2.0)
    gain: float = field(default=0.0)
    line = Slot.define(System, none_ok=True, default_ok=False)

    @Solver.procedure
    def resize(self):
        self.gain = 3.0 * self.g
        self.line.pipe = Pipe(g=self.g, line=self.line)  # replaces itself: the new one does the same


@forge
class Line(System):
    pipe = Slot.define(Pipe)


def line():
    out = Line(pipe=Pipe())
    out.pipe.line = out
    return out


class TestProceduresFollowTheTree(unittest.TestCase):
    """found in the P4 review: the procedures of a pass were those of the components in the slots
    when it began, so a part put in a slot by a procedure never ran its own and the pass ran again"""

    def test_a_component_put_in_a_slot_runs_its_own_procedures_in_that_pass(self):
        s = Rebuilder(part=Derived())
        with Scope(s, {}, revert=False):
            pass  # one pass
        self.assertEqual(s.part.gain, 6.0)
        self.assertEqual(s.eval(g=[2.0, 5.0])().dataframe["part.gain"].tolist(), [6.0, 15.0])

    def test_a_solve_through_a_rebuilt_component_settles(self):
        s = Rebuilder(part=Derived())
        self.assertTrue(s.solve()()["output"][0]["success"])
        self.assertAlmostEqual(s.y, 1.0, places=6)

    def test_two_procedures_whose_functions_share_a_name_both_run(self):
        # found in the P4 review (round 2): the once-per-pass key took the function's name, so
        # the second of two `proc`s was taken for the first and never ran
        df = Made().eval(x=[2.0, 3.0])().dataframe
        self.assertEqual((df["a"].tolist(), df["b"].tolist()), ([4.0, 6.0], [6.0, 9.0]))

    def test_a_component_that_keeps_replacing_itself_is_refused(self):
        # found in the P4 review (round 2): each new pipe ran its procedure, which put in the next
        # one: the pass never ended
        with self.assertRaises(IllegalArgument) as caught:
            line().eval()()
        self.assertIn("pipe.resize", str(caught.exception))
        self.assertFalse(bool(graph.active))


class TestProcedureModes(unittest.TestCase):
    def test_after_a_verb_puts_the_system_back_the_post_phase_matches_it(self):
        # found in the P4 review: only the pre phase ran after a revert, so the summary stayed at
        # the last point (50 while x = 1)
        s = Summary()
        s.eval(revert=False)()
        self.assertEqual(s.eval(x=[5.0])().dataframe["summary"].tolist(), [50.0])
        self.assertEqual((s.x, s.summary), (1.0, 10.0))

    def test_a_post_signal_is_applied_once_per_post_phase(self):
        # found in the P4 review (round 2): the post signals were applied again after the post
        # procedures, so a booking signal booked twice whenever a post procedure existed
        row = Ledger().eval(x=[2.0], revert=False)().dataframe.iloc[-1]
        self.assertEqual((row["acc"], row["stamp"]), (2.0, 20.0))
        # and when a post procedure puts a component in a slot (the rebuild applied them again)
        row = LedgerNote(note=Note()).eval(x=[2.0], revert=False)().dataframe.iloc[-1]
        self.assertEqual((row["acc"], row["note.v"]), (2.0, 2.0))

    def test_a_reverting_verb_does_not_book_its_start_again(self):
        # found in the P4 review (round 2): putting the system back ran the post phase at the
        # start state again, so a count grew by one with every reverting verb
        s = Staged()
        s.eval(revert=False)()  # brought up to date at x = 1: the post phase ran once
        self.assertEqual(s.post_runs, 1)
        s.eval(x=[2.0])()
        s.solve(revert=True)()
        self.assertEqual((s.x, s.post_runs, s.report), (1.0, 1, 10.0))

    def test_a_post_procedure_runs_once_at_each_answer(self):
        s = Staged()
        res = s.solve(revert=False)()
        self.assertAlmostEqual(s.x, 2.0, places=5)
        self.assertEqual(s.post_runs, 1)  # once, at the answer
        self.assertAlmostEqual(s.report, 20.0, places=4)  # and it saw the answer
        self.assertAlmostEqual(res.dataframe["report"].iloc[-1], 20.0, places=4)  # so does the row

    def test_a_post_procedure_in_a_sweep(self):
        s = Staged()
        res = s.eval(x=[1.0, 2.0, 3.0], revert=False)()
        self.assertEqual(res.dataframe["post_runs"].tolist(), [1, 1, 1])  # (each point from the start)
        self.assertEqual(s.post_runs, 1)

    def test_both_runs_in_both_phases(self):
        CALLS.clear()
        Both().eval(x=[3.0], revert=False)()
        # the verb's entry (pre, at x = 1), the point's entry (pre, then the check that one pass
        # settles it: pre again), the point's row (post)
        self.assertEqual(CALLS, [1.0, 3.0, 3.0, 3.0])

    def test_a_post_procedure_ends_every_rate_evaluation_of_a_transient(self):
        s = Leaky()
        res = s.simulate(dt=0.1, duration=0.5, revert=False)()
        df = res.dataframe
        # a row is the state at the end of its rate evaluation: the post procedure saw it
        self.assertEqual(df["mark"].tolist(), df["h"].tolist())
        self.assertGreaterEqual(s.post_runs, len(df))

    def test_the_mode_is_checked(self):
        with self.assertRaises(AssertionError):
            Solver.procedure(mode="later")


class TestUpdateIsAnOrdinaryMethod(unittest.TestCase):
    def test_an_update_method_is_not_called(self):
        @forge
        class Legacy(Component):
            a: float = field(default=1.0)

            def update(self, parent, *args, **kw):
                self.a = 2.0

        @forge
        class Holder(System):
            part = Slot.define(Legacy)

        h = Holder(part=Legacy())
        h.eval(revert=False)()
        self.assertEqual(h.part.a, 1.0)  # only procedures run

    def test_a_procedure_may_be_named_update(self):
        @forge
        class Named(Component):
            n: int = field(default=0)

            @Solver.procedure
            def update(self):
                self.n += 1

        self.assertIn("update", Named.procedures_classdef())


if __name__ == "__main__":
    unittest.main()
