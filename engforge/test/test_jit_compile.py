"""A problem's references are bound once per arrangement: a problem on the same root, with the same
objects in the same places, the same classes, the same declarations active and the same options,
takes the binding kept from the last one instead of walking and binding the tree again. Anything
else binds again: another object in a slot, a new object, a class defined again, a declaration made
inactive, other options, a model that makes its references from what it computes
(``volatile_references``). What a problem makes of the binding (its unknowns, its objective and
equations, its constraints) is its own, every time."""

import copy
import unittest
from unittest import mock

from engforge import System, Component, forge, field, Slot, Solver
from engforge import problem_context
from engforge.problem_context import CompileCacheError, ProblemExec
from engforge.problem_graph import graph
from engforge.properties import system_property
from engforge.test.test_lift import Mini
from engforge.test.test_verbs import Plant, Sizer


@forge
class Part(Component):
    k: float = field(default=2.0)

    @system_property
    def y(self) -> float:
        return self.k * 2.0


@forge
class Box(System):
    x: float = field(default=1.0)
    part: Part = Slot.define(Part)

    xv = Solver.declare_var("x", combos="fit")
    xv.add_var_constraint(-100.0, "min", combos="fit")
    xv.add_var_constraint(100.0, "max", combos="fit")
    r = Solver.con_eq("resid", 0.0, combos="fit")  # x = 2 k
    r3 = Solver.con_eq("resid3", 0.0, combos="fit", active=False)  # x = 6 k, when made active

    @system_property
    def resid(self) -> float:
        return self.x - self.part.y

    @system_property
    def resid3(self) -> float:
        return self.x - 3.0 * self.part.y


@forge
class Volatile(Box):
    volatile_references = True


def tearDownModule():
    for cls in (Part, Box, Volatile):
        graph.forget(cls)


class Binds:
    """count the bindings compile makes (binding.bind), with no binding made only to check a kept one
    (ENGFORGE_VERIFY=jit)"""

    def __enter__(self):
        self.n = 0
        real = problem_context.bind

        def counted(*a, **k):
            self.n += 1
            return real(*a, **k)

        self._patches = [
            mock.patch.object(problem_context, "bind", counted),
            mock.patch.object(problem_context, "VERIFY_JIT", False),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


def fit(box) -> float:
    box.solve(combos="fit")()
    return box.x


class TestKeptBinding(unittest.TestCase):
    def test_a_second_solve_binds_nothing(self):
        b = Box(part=Part())
        self.assertAlmostEqual(fit(b), 4.0)
        b.x = 1.0
        with Binds() as binds:
            self.assertAlmostEqual(fit(b), 4.0)
        self.assertEqual(binds.n, 0)

    def test_the_answer_and_evaluations_are_the_same_from_a_kept_binding(self):
        b = Box(part=Part(k=1.7))
        first = b.solve(combos="fit")()
        x1, n1 = b.x, first["output"][0]["ans"].nfev
        b.x = 1.0
        second = b.solve(combos="fit")()
        self.assertEqual((b.x, second["output"][0]["ans"].nfev), (x1, n1))  # bit for bit

    def test_the_nested_inner_solves_bind_once(self):
        p = Plant(sizer=Sizer())
        with Binds() as binds:
            p.solve(combos="outer")()
        self.assertAlmostEqual(p.d, 9.0, places=6)
        self.assertEqual(binds.n, 2)  # the outer problem once, the sizer's inner problem once

    def test_a_slot_swapped_back_and_forth_binds_once_per_arrangement(self):
        b, two, three = Box(part=Part(k=2.0)), Part(k=2.0), Part(k=3.0)
        xs = []
        with Binds() as binds:
            for part in (two, three, two, three):
                b.part = part
                xs.append(fit(b))
        self.assertEqual([round(x, 9) for x in xs], [4.0, 6.0, 4.0, 6.0])  # each time the part held
        self.assertEqual(binds.n, 2)

    def test_a_new_object_in_the_slot_binds_again_and_is_the_one_used(self):
        b = Box(part=Part(k=2.0))
        fit(b)
        b.part = Part(k=5.0)  # the same class, another object
        with Binds() as binds:
            self.assertAlmostEqual(fit(b), 10.0)
        self.assertEqual(binds.n, 1)

    def test_a_copy_binds_its_own_and_leaves_the_original(self):
        b = Box(part=Part(k=2.0))
        fit(b)
        c = copy.deepcopy(b)  # (System.clone)
        c.part = Part(k=4.0)
        with Binds() as binds:
            self.assertAlmostEqual(fit(c), 8.0)
        self.assertEqual(binds.n, 1)
        self.assertAlmostEqual(b.x, 4.0)

    def test_a_class_defined_since_binds_again(self):
        b = Box(part=Part())
        fit(b)

        @forge
        class Later(Component):  # (any class registered moves the class generation)
            z: float = field(default=0.0)

        try:
            with Binds() as binds:
                fit(b)
            self.assertEqual(binds.n, 1)
        finally:
            graph.forget(Later)

    def test_other_options_bind_again(self):
        b = Box(part=Part())
        fit(b)
        with Binds() as binds:
            b.solve(combos="fit", slv_vars="x")()
        self.assertEqual(binds.n, 1)

    def test_a_declaration_made_inactive_binds_again(self):
        b = Box(part=Part(k=1.0))
        self.assertAlmostEqual(fit(b), 2.0)  # resid: x = 2 k
        b.solvers["r"]._active = False
        b.solvers["r3"]._active = True
        with Binds() as binds:
            self.assertAlmostEqual(fit(b), 6.0)  # resid3: x = 6 k, not the binding kept for resid
        self.assertEqual(binds.n, 1)

    def test_a_volatile_model_binds_every_time(self):
        v = Volatile(part=Part())
        fit(v)
        with Binds() as binds:
            fit(v)
        self.assertGreaterEqual(binds.n, 1)

    def test_lifted_children_keep_their_own_values(self):
        for _ in range(2):  # the second problem takes the kept binding
            m = Mini()
            with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
                kids = [pb.eval(c=cval, name="runs", lift="g") for cval in (1.0, 3.0)]
            self.assertAlmostEqual(m.a, 2.0, places=5)
            gs = sorted(k.result.dataframe["g"].iloc[-1] for k in kids)
            self.assertAlmostEqual(gs[0], 2.0, places=4)
            self.assertAlmostEqual(gs[1], 6.0, places=4)
            self.assertFalse(ProblemExec.cls_is_active())

    def test_a_member_added_to_a_one_at_a_time_collection_binds_again(self):
        """a signal into a collection fans to every member, wide or not: a new member is another
        arrangement (each member then gets the signal)"""
        from engforge.test.test_binding import Pipe, Pipes, Header

        bank = Pipes()
        bank["a"], bank["b"] = Pipe(K=1.0), Pipe(K=4.0)
        h = Header(pipes=bank)
        h.pipes.wide = False
        h.dP = 7.0
        h.solve()()
        h.pipes["c"] = Pipe(K=16.0, dP=0.0)
        h.dP = 9.0
        with Binds() as binds:
            h.solve()()
        self.assertEqual(binds.n, 3)  # one point per member, each the current one: three arrangements
        self.assertEqual({k: p.dP for k, p in h.pipes.data.items()}, {"a": 9.0, "b": 9.0, "c": 9.0})
        with Binds() as binds:
            h.solve()()
        self.assertEqual(binds.n, 0)  # each kept
        h.dP = 5.0
        with mock.patch.object(problem_context, "VERIFY_JIT", True):
            h.solve()()  # the kept binding is the one the tree gives
        self.assertEqual({k: p.dP for k, p in h.pipes.data.items()}, {"a": 5.0, "b": 5.0, "c": 5.0})

    def test_unknowns_added_by_name_bind_each_time(self):
        b = Box(part=Part())
        with mock.patch.object(problem_context, "VERIFY_JIT", True), Binds() as binds:
            for _ in range(2):  # (bind declares the added unknowns anew: nothing is kept)
                b.solve(combos="fit", add_vars={"part.k": {"min": 0.1, "max": 5.0}})()
        self.assertEqual(binds.n, 2)

    def test_a_state_space_parts_lists_changed_bind_again(self):
        """a state-space part's states, inputs and outputs are its own lists (an instance may
        change them, which moves no structure): a change of one is another arrangement"""
        from engforge._testing_components import DynamicSystem, DynamicComponent, TransientSys

        ds = DynamicSystem(comp=DynamicComponent(), trns=TransientSys())

        def run():
            ds.comp.x, ds.comp.v = 1.0, 0.0
            with ProblemExec(ds, {}, root=True):
                pass
            ds.simulate(dt=0.01, endtime=0.1)()

        with mock.patch.object(problem_context, "VERIFY_JIT", True):
            run()
            ds.comp.dynamic_input_vars = ["Fext"]
            run()  # (verified: the binding taken is the one the tree gives now)

    def test_an_option_of_another_type_is_another_selection(self):
        """`both_match` 1 and True compare equal, but the selection tests for True itself"""

        def unknowns(box, both):
            with ProblemExec(box, {"combos": None, "both_match": both}, root=True) as pb:
                return sorted(pb.sesh._sys_refs["attrs"].get("solver.var") or {})

        b = Box(part=Part())
        unknowns(b, 1)
        self.assertEqual(unknowns(b, True), unknowns(Box(part=Part()), True))

    def test_a_declaration_family_made_since_is_no_difference(self):
        """a new kind of declaration (each Signal.define is one) is an empty table to a model that
        has none of it: the kept binding is still the one the tree gives"""
        from engforge import Signal

        b = Box(part=Part())
        fit(b)
        Signal.define("x", "y")
        with mock.patch.object(problem_context, "VERIFY_JIT", True):
            self.assertAlmostEqual(fit(b), 4.0)

    def test_a_kept_binding_that_differs_from_a_new_one_is_caught_when_verified(self):
        b = Box(part=Part(k=2.0))
        other = Part(k=3.0)
        fit(b)
        b.part = other
        fit(b)  # a second arrangement kept
        kept = b.__dict__["_bindings"][1]
        two, three = list(kept)
        kept[two], kept[three] = kept[three], kept[two]  # each arrangement holds the other's binding
        with mock.patch.object(problem_context, "VERIFY_JIT", True):
            with self.assertRaises(CompileCacheError):
                fit(b)
        self.assertFalse(ProblemExec.cls_is_active())


if __name__ == "__main__":
    unittest.main()
