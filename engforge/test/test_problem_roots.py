"""Per-root problems: a context names its root (`root`; a root names itself), and a context opened
inside an open problem is a `Scope` of it: it holds its change log and how it closes, and the
problem's state is its root's. A root of its own (``root=True``) may open inside another.
"""

import threading
import unittest

from engforge import System, forge, field, Time
from engforge.attr_solver import Solver
from engforge.properties import system_property
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph

#: what each output time of a march saw of the problem around it (`Marcher.look`)
HANDLES = []


@forge
class RootSys(System):
    x: float = field(default=1.0)

    @system_property
    def y(self) -> float:
        return 2 * self.x


@forge
class Marcher(System):
    x: float = field(default=0.0)
    move = Time.integrate("x", "one")

    @system_property
    def one(self) -> float:
        return 1.0

    @Solver.procedure(mode="each")
    def look(self):
        HANDLES.append(getattr(graph.innermost(self), "_tr_ctx", "absent"))


class TestScopes(unittest.TestCase):
    def test_a_context_opened_inside_a_problem_is_a_scope_that_gives_the_root(self):
        s = RootSys()
        with Scope(s, {}) as root:
            self.assertTrue(root.is_root)
            inner = Scope(s, {})
            self.assertFalse(inner.is_root)
            self.assertIs(inner.root, root)
            with inner as got:
                self.assertIs(got, root)
            with Scope(s, {}, root=True) as other:  # a root of its own
                self.assertTrue(other.is_root)
                self.assertIs(other.root, other)
            self.assertNotIn("_prob_levels", vars(root))  # (a root keeps no registry of its blocks)

    def test_a_march_runs_on_its_problems_root(self):
        HANDLES.clear()
        Marcher().simulate(dt=0.5, duration=1.0)()
        self.assertTrue(HANDLES)
        self.assertEqual(set(HANDLES), {"absent"})

    def test_a_block_keeps_no_copy_of_its_runs_options(self):
        """a block takes its system and how it closes on an error from its run, unless given (and
        puts back what it changed unless told to keep it); every other option is the run's, read on
        the run"""
        s = RootSys()
        given = dict(run_solver=True, settle_tol=1e-9)
        # (asserted after the run: a run told to go on past an error would go on past a failed one)
        with Scope(s, {}, on_fail="keep", revert=False, config={"success_thresh": 5.0}, **given) as run:
            block = Scope(s, {})
            told = Scope(s, {}, on_fail="raise", revert=False)
            read = {name: getattr(run, name) for name in given}
            self.assertEqual(run.success_thresh, 5.0)
        for name in list(given) + ["_dxdt", "config", "opt_fail", "success_thresh"]:
            self.assertNotIn(name, vars(block), name)
        self.assertIs(block.system, s)
        self.assertEqual((block.fail_revert, block.exit_on_failure, block.revert), (False, False, True))
        self.assertEqual((told.fail_revert, told.exit_on_failure, told.revert), (True, True, False))
        self.assertEqual(read, given)


class TestPerRootResolution(unittest.TestCase):
    def test_root_identity(self):
        s = RootSys()
        with Scope(s, {}) as px:
            self.assertTrue(px.is_root)
            self.assertIsNone(px.parent)
            self.assertIs(px.root, px)

    def test_interior_parent_chain(self):
        s = RootSys()
        with Scope(s, {}) as root:
            interior = Scope(s, {})
            self.assertFalse(interior.is_root)
            self.assertIs(interior.parent, root)
            self.assertIs(interior.root, root)

    def test_an_interior_context_reads_the_problems_state_from_its_root(self):
        """an interior context holds its log and how it closes; the problem's state is its root's,
        read through `root`: the interior serves none of it"""
        s = RootSys()
        with Scope(s, {}) as root:
            interior = Scope(s, {})
            self.assertIs(interior.root, root)
            self.assertFalse(hasattr(interior, "_slv_kw"))
            self.assertIsNotNone(root._slv_kw)


class TestMultiRoot(unittest.TestCase):
    def test_two_independent_roots_coexist(self):
        """root=True starts an independent root even while another is active;
        they nest LIFO and each resolves to itself."""
        a, b = RootSys(name="A", x=1.0), RootSys(name="B", x=5.0)
        with Scope(a, {}, root=True) as pa:
            self.assertTrue(pa.is_root)
            self.assertIs(pa.system, a)
            with Scope(b, {}, root=True) as pb:
                self.assertTrue(pb.is_root)
                self.assertIs(pb.system, b)  # different system allowed
                self.assertIsNot(pa, pb)
                self.assertIs(pa.root, pa)
                self.assertIs(pb.root, pb)
                self.assertEqual(graph.active, [pa, pb])  # B is active, A under it
            # B released -> A restored (LIFO)
            self.assertEqual(graph.active, [pa])
        self.assertEqual(graph.active, [])  # all released

    def test_root_problems_dict_no_eviction(self):
        """two roots have distinct ids"""
        a, b = RootSys(name="A"), RootSys(name="B")
        with Scope(a, {}, root=True) as pa:
            with Scope(b, {}, root=True) as pb:
                self.assertNotEqual(pa._problem_id, pb._problem_id)

    def test_a_second_thread_is_refused(self):
        """problems are process-wide: a run from another thread while this one has a problem
        open is refused, instead of replacing the open problem mid-solve."""
        a, b = RootSys(name="A"), RootSys(name="B")
        errors = []

        def other_thread():
            try:
                b.solve()()
            except IllegalArgument as e:
                errors.append(str(e))

        with Scope(a, {}):
            t = threading.Thread(target=other_thread)
            t.start()
            t.join()
        self.assertEqual(len(errors), 1)
        self.assertIn("thread", errors[0])
        self.assertFalse(bool(graph.active))


@forge
class DualScope(System):
    A: float = field(default=1.0)
    N: float = field(default=1.0)

    hw = Solver.declare_var("A", combos="design")
    op = Solver.declare_var("N", combos="offdesign")
    bal = Solver.constraint_equality("resid", 0, combos="design,offdesign")

    @system_property
    def resid(self) -> float:
        return self.A * self.N - 2.0


class TestChildRescope(unittest.TestCase):
    def test_nested_root_rescopes_same_system(self):
        """a nested root=True on the same system with a different combo derives
        its OWN scope (per-child re-scoping), and the outer scope is restored
        when it exits."""
        s = DualScope()
        with Scope(s, {"combos": "design"}) as outer:
            self.assertEqual(set(outer.root.plan.Xref), {"A"})
            with Scope(s, {"combos": "offdesign"}, root=True) as inner:
                self.assertTrue(inner.is_root)
                self.assertEqual(set(inner.root.plan.Xref), {"N"})  # different unknown
            self.assertEqual(set(outer.root.plan.Xref), {"A"})  # restored


class TestClockIsolation(unittest.TestCase):
    """a nested root advances its own clock; the outer clock, and what `system.time` reports, are
    untouched when it exits"""

    def test_nested_root_clock_is_independent(self):
        s = RootSys()
        with Scope(s, {}) as plant:
            plant.set_time(5.0, 0.1)
            with Scope(s, {}, root=True) as hz:
                self.assertEqual(hz.root._time, 5.0)  # the clock is the system's: it starts there
                hz.set_time(99.0, 0.1)
                self.assertEqual(hz.root._time, 99.0)
                self.assertIsNot(plant.root, hz.root)  # independent roots
            self.assertEqual(plant.root._time, 5.0)
            self.assertEqual(s.time, 5.0)


if __name__ == "__main__":
    unittest.main()
