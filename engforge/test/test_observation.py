"""Observation: inside `graph.observe()` (or a verb run with ``observe=True``) every field
write is recorded against the code that made it (a procedure, step code, a signal, a getter, the loop
body, or the engine: the solver, the integrator, an input point, a lifted unknown, a child problem),
same-value writes included, and every property read under a mark is recorded against its reader (a
getter entered under another getter is a property -> property read). Off, nothing is recorded, no
descriptor is touched and behaviour is unchanged (the write hook adds one bool check)."""

import unittest

import networkx as nx
import numpy as np

from engforge import System, Component, forge, field, Solver, Signal, Slot, Time
from engforge import configuration
from engforge.problem_graph import graph
from engforge.problem_context import IllegalArgument, ProblemExec
from engforge.properties import (
    engforge_prop,
    system_property,
    cached_system_property,
    solver_cached,
    instance_cached,
)
from engforge._testing_components import DynamicSystem
from engforge.test.test_lift import Mini


def setUpModule():
    # the cache audit recomputes a cached getter on every hit; this module measures observation
    # marks, descriptor swaps and eval counts, which that recompute perturbs, so it runs with the
    # audit off (restored to whatever the import set afterwards)
    from engforge.audit import audit

    audit(False)


def tearDownModule():
    from engforge.audit import audit
    from engforge.properties import CACHE_AUDIT

    audit(CACHE_AUDIT)


@forge
class Writer(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    c: float = field(default=0.0)

    set_c = Signal.define("c", "b")  # target c <- source b

    @Solver.procedure(writes=["b"])
    def set_b_proc(self):
        self.b = 2 * self.a


@forge
class Reader(System):
    """getters that read getters, a cached one, a procedure that reads a getter, a getter that
    writes a field"""

    x: float = field(default=2.0)
    seen: float = field(default=0.0)
    log: float = field(default=0.0)

    @system_property
    def part(self) -> float:
        return 3.0 * self.x

    @system_property
    def total(self) -> float:
        return self.part + 1.0  # a getter reading a getter

    @cached_system_property
    def kept(self) -> float:
        return self.total * 2.0  # a cached getter reading a getter

    @system_property
    def noisy(self) -> float:
        self.log = self.x  # a getter that writes a field
        return self.x

    @Solver.procedure
    def look(self):
        self.seen = self.total  # a procedure reading a getter


@forge
class Nest(System):
    """a procedure that runs a nested solve: the solve's writes are charged to the procedure"""

    x: float = field(default=0.0)
    y: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="inner")
    eq = Solver.con_eq("x", 3.0, combos="inner")  # x = 3

    @Solver.procedure(combos="outer")
    def inner_solve(self):
        self.solve(combos="inner")()
        self.y = self.x + 1.0


@forge
class Bag(System):
    """state kept outside fields, reported with mark_changed"""

    n: float = field(default=0.0)

    @Solver.procedure
    def stash(self):
        self.__dict__["_bag"] = [1, 2]
        self.mark_changed()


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
        self.pot.simulate(dt=0.1, time=0.3, revert=False)()


@forge
class Boom(System):
    x: float = field(default=1.0)

    @system_property
    def y(self) -> float:
        return self.x

    @Solver.procedure
    def blow(self):
        _ = self.y
        raise RuntimeError("boom")


def _chain(mark):
    """the kinds of a mark and the marks it ran inside, innermost first"""
    out = []
    while mark is not None:
        out.append((mark.kind, mark.name))
        mark = mark.parent
    return out


#: the property descriptor classes the engine defines (their reads are swapped while observing)
DESCRIPTORS = (engforge_prop, system_property, cached_system_property, solver_cached, instance_cached)


class Clean:
    def assertClean(self):
        self.assertFalse(graph.observing)
        self.assertEqual(graph._marks, [])
        self.assertEqual(graph._observations, [])
        for cls in DESCRIPTORS:
            get = cls.__dict__["__get__"]
            self.assertFalse(hasattr(get, "__wrapped__"), f"{cls.__name__}.__get__ is still swapped")


class TestWriteSpine(unittest.TestCase, Clean):
    def test_off_records_nothing(self):
        Writer().eval()()  # no observe context
        self.assertClean()

    def test_procedure_write_attributed(self):
        with graph.observe() as rec:
            Writer().eval()()
        proc_b = [m for (m, inst, fld, changed) in rec if m and m[0] == "procedure" and fld == "b"]
        self.assertTrue(proc_b, f"no procedure write of b in {rec}")
        self.assertTrue(any("set_b_proc" in str(m[1]) for m in proc_b))

    def test_signal_write_attributed(self):
        with graph.observe() as rec:
            Writer().eval()()
        sig_c = [m for (m, inst, fld, changed) in rec if m and m[0] == "signal" and fld == "c"]
        self.assertTrue(sig_c, f"no signal write of c in {rec}")

    def test_same_value_write_seen(self):
        @forge
        class Same(System):
            x: float = field(default=5.0)

            @Solver.procedure(writes=["x"])
            def noop(self):
                self.x = self.x  # same value: record_change skips it, the hook still sees it

        with graph.observe() as rec:
            Same().eval()()
        same = [changed for (m, inst, fld, changed) in rec if fld == "x" and m and m[0] == "procedure"]
        self.assertTrue(same, f"no procedure write of x seen: {rec}")
        self.assertIn(False, same)  # the same-value write is recorded with changed=False

    def test_marks_balanced_after_run(self):
        with graph.observe():
            Writer().eval()()
            self.assertEqual(graph._marks, [])  # every push was popped
        self.assertClean()

    def test_revert_writes_excluded(self):
        m = Writer()
        with graph.observe() as rec:
            graph.observe_write(m, "a", True)  # a forward write: recorded
            graph.restoring = True
            try:
                graph.observe_write(m, "a", True)  # a put-back: excluded
            finally:
                graph.restoring = False
        self.assertEqual(len([r for r in rec if r[2] == "a"]), 1)  # only the forward write

    def test_logged_put_back_excluded(self):
        # a put-back written as ordinary writes (a revert while later logs are open) is marked
        # `revert` and not recorded
        m = Writer()
        with graph.observe() as rec:
            configuration._put_back([(m, "a", 5.0)], logged=True)
        self.assertEqual(m.a, 5.0)
        self.assertEqual([r for r in rec if r[2] == "a"], [])
        self.assertClean()


class TestMarks(unittest.TestCase, Clean):
    def test_every_write_has_a_writer(self):
        runs = {
            "eval sweep": lambda: Writer().eval(a=[1.0, 2.0, 3.0])(),
            "nested solve": lambda: Nest().eval(combos="outer")(),
            "solve": lambda: Nest().solve(combos="inner")(),
            "march": lambda: DynamicSystem().simulate(dt=0.1, endtime=0.5)(),
            "step code + child march": lambda: Marker(pot=Pot()).eval()(),
            "getters": lambda: Reader().eval()(),
            "mark_changed": lambda: Bag().eval()(),
        }
        for label, run in runs.items():
            with self.subTest(label):
                with graph.observe() as rec:
                    run()
                self.assertTrue(rec, f"{label}: nothing observed")
                unmarked = sorted({(type(i).__name__, f) for (m, i, f, c) in rec if m is None})
                self.assertEqual(unmarked, [], f"{label}: writes with no writer")
                self.assertClean()

    def test_point_writes_marked(self):
        with graph.observe() as rec:
            Writer().eval(a=[2.0, 3.0])()
        kinds = {m.kind for (m, i, f, c) in rec if f == "a"}
        self.assertEqual(kinds, {"point"})

    def test_solver_writes_marked(self):
        with graph.observe() as rec:
            Nest().solve(combos="inner")()
        kinds = {m.kind for (m, i, f, c) in rec if f == "x"}
        self.assertEqual(kinds, {"solver"})

    def test_integrator_writes_marked(self):
        with graph.observe() as rec:
            DynamicSystem().simulate(dt=0.1, endtime=0.3)()
        states = {m.kind for (m, i, f, c) in rec if f in ("x", "v")}
        self.assertIn("integrator", states)
        self.assertNotIn(None, states)

    def test_nested_solve_charged_to_procedure(self):
        with graph.observe() as rec:
            Nest().eval(combos="outer")()
        inner = [m for (m, i, f, c) in rec if f == "x"]
        self.assertTrue(inner)
        for m in inner:
            self.assertEqual(m.kind, "solver")
            self.assertIn(("procedure", "inner_solve"), _chain(m))  # it ran inside the procedure
        own = [m for (m, i, f, c) in rec if f == "y"]
        self.assertTrue(own and all(m.kind == "procedure" for m in own))

    def test_mark_changed_seen(self):
        b = Bag()
        with graph.observe() as rec:
            b.eval()()
        whole = [(m.kind, m.name, c) for (m, i, f, c) in rec if i is b and f is None]
        self.assertIn(("procedure", "stash", True), whole)

    def test_step_code_and_child_marks(self):
        with graph.observe() as rec:
            Marker(pot=Pot()).eval()()
        own = {m.kind for (m, i, f, c) in rec if f == "mark"}
        self.assertEqual(own, {"each"})
        pot = [m for (m, i, f, c) in rec if f == "h"]
        self.assertTrue(pot)
        self.assertTrue(all(("each", "step") in _chain(m) for m in pot))  # charged to the step code

    def test_child_and_lift_marks(self):
        m = Mini()
        with graph.observe() as rec:
            with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
                [pb.eval(c=cval, name="runs", lift="g") for cval in (1.0, 3.0)]
        lifted = {mk.kind for (mk, i, f, c) in rec if f == "g"}
        self.assertEqual(lifted, {"lift"})
        conds = [mk for (mk, i, f, c) in rec if f == "c"]
        self.assertTrue(conds)
        self.assertTrue(all(any(k == "child" for k, _ in _chain(mk)) for mk in conds))
        self.assertClean()

    def test_loop_body_writes_marked(self):
        w = Writer()
        with graph.observe() as rec:
            for step in w.eval(a=[1.0, 2.0]):
                w.b = 7.0  # the loop body writes
        body = [m for (m, i, f, c) in rec if f == "b" and m.kind == "body"]
        self.assertTrue(body, "the loop body's write was not marked")
        self.assertClean()


class TestReads(unittest.TestCase, Clean):
    def observed(self):
        with graph.observe() as obs:
            Reader().eval()()
        return obs

    def test_property_reads_property(self):
        reads = {(m.kind, m.name, name) for (m, inst, name) in self.observed().reads}
        self.assertIn(("getter", "total", "part"), reads)  # total read part
        self.assertIn(("getter", "kept", "total"), reads)  # the cached kept read total

    def test_procedure_reads_property(self):
        reads = {(m.kind, m.name, name) for (m, inst, name) in self.observed().reads}
        self.assertIn(("procedure", "look", "total"), reads)

    def test_getter_write_attributed(self):
        writes = {(m.kind, m.name) for (m, inst, f, c) in self.observed() if f == "log"}
        self.assertIn(("getter", "noisy"), writes)

    def test_row_reads_not_recorded(self):
        obs = self.observed()
        self.assertFalse([r for r in obs.reads if r[0].kind == "record"])
        self.assertTrue([r for r in obs.reads if r[0].kind == "getter"])  # what a row's getter reads is

    def test_descriptors_swapped_only_while_observing(self):
        self.assertClean()
        with graph.observe():
            for cls in DESCRIPTORS:
                self.assertTrue(hasattr(cls.__dict__["__get__"], "__wrapped__"), cls.__name__)
        self.assertClean()

    def test_reads_give_the_same_values(self):
        plain = Reader()
        watched = Reader()
        with graph.observe():
            got = (watched.part, watched.total, watched.kept, watched.noisy)
        self.assertEqual(got, (plain.part, plain.total, plain.kept, plain.noisy))


class TestCleanup(unittest.TestCase, Clean):
    def test_marks_and_swaps_cleared_after_error(self):
        with self.assertRaises(Exception):
            with graph.observe():
                Boom().eval()()
        self.assertClean()
        with self.assertRaises(Exception):
            Boom().eval(observe=True)()
        self.assertClean()
        self.assertFalse(ProblemExec.cls_is_active())

    def test_marks_and_swaps_cleared_after_break(self):
        w = Writer()
        for step in w.eval(a=[1.0, 2.0, 3.0], observe=True):
            break
        self.assertClean()
        with graph.observe():
            for step in w.eval(a=[1.0, 2.0]):
                break
        self.assertClean()

    def test_marks_cleared_greenlet_body(self):
        w = Writer()
        pb = w.eval(a=[1.0, 2.0], observe=True)
        for step in pb:
            w.b = 9.0
            self.assertTrue(graph.observing)  # observed while the body runs on the loop's greenlet
            self.assertEqual(graph._marks[-1].kind, "body")
        self.assertClean()
        self.assertTrue([m for (m, i, f, c) in pb.result.observation if m.kind == "body"])

    def test_nested_observations(self):
        w = Writer()
        with graph.observe() as outer:
            with graph.observe() as inner:
                w.eval()()
            w.eval(a=5.0)()  # the outer sees this one, the inner does not
        self.assertTrue(inner)
        self.assertGreater(len(outer), len(inner))
        self.assertTrue(all(any(r is o for o in outer) for r in inner))
        self.assertClean()

    def test_observations_closed_out_of_order(self):
        w = Writer()
        first, second = graph.observe(), graph.observe()
        one = first.__enter__()
        two = second.__enter__()
        first.__exit__(None, None, None)  # the first closes first
        self.assertTrue(graph.observing)  # the second is still open
        w.eval()()
        second.__exit__(None, None, None)
        self.assertTrue(two)
        self.assertFalse(one)
        self.assertClean()


class TestObservedResult(unittest.TestCase, Clean):
    def test_observe_on_every_verb(self):
        self.assertIsNone(Writer().eval()().map)
        self.assertIsNone(Writer().eval()().observation)
        runs = {
            "eval": lambda: Writer().eval(observe=True)(),
            "solve": lambda: Nest().solve(combos="inner", observe=True)(),
            "simulate": lambda: DynamicSystem().simulate(dt=0.1, endtime=0.3, observe=True)(),
            "search": lambda: Mini().search(
                vars="a", obj="q", combos="opt", observe=True,
                config={"options": {"maxiter": 2, "popsize": 3, "seed": 1}},
            )(),
        }
        for verb, run in runs.items():
            with self.subTest(verb):
                result = run()
                self.assertIsInstance(result.map, nx.MultiDiGraph)
                self.assertGreater(result.map.number_of_edges(), 0)
                self.assertTrue(result.observation)
                self.assertClean()

    def test_result_map_writes(self):
        m = Writer().eval(observe=True)().map
        at = {d["path"]: n for n, d in m.nodes(data=True)}
        self.assertTrue(m.has_edge(at["set_b_proc"], at["b"], key=("write", "observed")))
        self.assertTrue(m.has_edge(at["set_c"], at["c"], key=("write", "observed")))
        self.assertEqual(m.nodes[at["b"]]["kind"], "field")
        self.assertEqual(m.nodes[at["set_b_proc"]]["kind"], "procedure")
        self.assertEqual(m.nodes[at["set_c"]]["kind"], "signal")
        edge = m.edges[at["set_b_proc"], at["b"], ("write", "observed")]
        self.assertEqual(edge["source"], "observed")
        self.assertGreaterEqual(edge["writes"], edge["changed"])

    def test_result_map_reads_and_nesting(self):
        m = Reader().eval(observe=True)().map
        at = {d["path"]: n for n, d in m.nodes(data=True)}
        self.assertTrue(m.has_edge(at["part"], at["total"], key=("read", "observed")))
        self.assertTrue(m.has_edge(at["total"], at["look"], key=("read", "observed")))
        self.assertTrue(m.has_edge(at["noisy"], at["log"], key=("write", "observed")))
        self.assertEqual(m.nodes[at["total"]]["kind"], "property")
        held = Marker(pot=Pot()).eval(observe=True)().map
        paths = {d["path"] for _, d in held.nodes(data=True)}
        self.assertIn("pot.h", paths)  # a held component's field, by its dotted path
        nested = Nest().eval(combos="outer", observe=True)().map
        at = {d["path"]: n for n, d in nested.nodes(data=True)}
        solver = [n for n, d in nested.nodes(data=True) if d["kind"] == "solver"]
        self.assertTrue(solver)
        self.assertTrue(any(nested.has_edge(s, at["inner_solve"], key=("within", "observed")) for s in solver))

    def test_observe_is_an_option_not_an_input(self):
        pb = Writer().eval()
        with self.assertRaises(IllegalArgument):
            pb(observe=True)
        pb()
        from engforge.xdsm import xdsm

        xdsm(Writer(), observe=True)  # not an input of the diagram either

    def test_observation_changes_no_value(self):
        def numbers(result):
            df = result.dataframe
            return df[[c for c in df.columns if df[c].dtype.kind in "fiub"]]

        pairs = {
            "eval": lambda obs: Writer().eval(a=[1.0, 2.0], observe=obs)(),
            "nested": lambda obs: Nest().eval(combos="outer", observe=obs)(),
            "march": lambda obs: DynamicSystem().simulate(dt=0.1, endtime=0.5, observe=obs)(),
            "getters": lambda obs: Reader().eval(observe=obs)(),
        }
        for label, run in pairs.items():
            with self.subTest(label):
                plain, watched = numbers(run(False)), numbers(run(True))
                self.assertEqual(list(plain.columns), list(watched.columns))
                np.testing.assert_array_equal(plain.to_numpy(), watched.to_numpy())


@forge
class NestOuter(System):
    """an outer solve of z whose procedure runs a nested solve of x, on the same system"""

    x: float = field(default=0.0)
    z: float = field(default=0.0)
    xv = Solver.declare_var("x", combos="inner")
    xeq = Solver.con_eq("x", 3.0, combos="inner")
    zv = Solver.declare_var("z", combos="outer")
    zeq = Solver.con_eq("z", 2.0, combos="outer")

    @Solver.procedure(combos="outer")
    def inner_solve(self):
        self.solve(combos="inner")()


class Slotted:
    """a helper that is no component, with an engforge property and no __dict__"""

    __slots__ = ("v",)

    def __init__(self):
        self.v = 2.0

    @engforge_prop
    def twice(self):
        return 2 * self.v


class Dicty:
    def __init__(self):
        self.v = 3.0

    @engforge_prop
    def twice(self):
        return 2 * self.v


@forge
class UsesHelpers(System):
    y: float = field(default=0.0)

    @Solver.procedure
    def use(self):
        self.y = Slotted().twice + Dicty().twice


def chain(n, decorator):
    """a class whose getters read each other n deep: p_i = p_(i-1) + 1"""
    lines = ["class Chain(System):", "    x: float = field(default=0.0)",
             f"    @{decorator}", "    def p0(self) -> float:", "        return self.x"]
    for i in range(1, n):
        lines += [f"    @{decorator}", f"    def p{i}(self) -> float:", f"        return self.p{i - 1} + 1.0"]
    ns = {"System": System, "field": field, decorator: globals()[decorator]}
    exec("\n".join(lines), ns)
    return forge(ns["Chain"])


class TestObservationEdgeCases(unittest.TestCase, Clean):
    """observation edge cases: engine reads/writes, foreign objects, getter depth, descriptor restoration"""

    def test_engine_registries_are_not_model_reads(self):
        with graph.observe() as obs:
            Nest().eval(combos="outer")()
        names = {name for (m, o, name) in obs.reads}
        self.assertFalse(names & {"signals", "solvers", "transients", "run_id", "converged"}, names)

    def test_engine_writers_keep_their_level(self):
        m = NestOuter().solve(combos="outer", observe=True)().map
        at = {d["path"]: n for n, d in m.nodes(data=True)}
        outer, inner = at["<solver>"], at["<solver in inner_solve>"]
        self.assertTrue(m.has_edge(outer, at["z"], key=("write", "observed")))
        self.assertFalse(m.has_edge(outer, at["x"], key=("write", "observed")))
        self.assertTrue(m.has_edge(inner, at["x"], key=("write", "observed")))
        self.assertTrue(m.has_edge(inner, at["inner_solve"], key=("within", "observed")))
        self.assertFalse(m.has_edge(outer, at["inner_solve"], key=("within", "observed")))

    def test_foreign_objects_cost_nothing_and_change_no_graph(self):
        result = UsesHelpers().eval(observe=True)()
        before = graph.G.number_of_nodes()
        m = result.map
        self.assertIsNotNone(m)
        self.assertEqual(graph.G.number_of_nodes(), before)  # the advisory map adds nothing to the graph
        paths = {d["path"] for _, d in m.nodes(data=True)}
        self.assertTrue({"<Slotted>.twice", "<Dicty>.twice"} <= paths, paths)

    def test_a_child_sees_its_lifted_unknown(self):
        m = Mini()
        with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
            kids = [pb.eval(c=cval, name="runs", lift="g", observe=True) for cval in (1.0, 3.0)]
        for kid in kids:
            lifted = [r for r in kid.result.observation if r[2] == "g" and r[0].kind == "lift"]
            self.assertTrue(lifted, "the child's own observation has no write of its lifted unknown")
        self.assertClean()

    def test_a_property_type_defined_while_observing_is_marked(self):  # L1
        with graph.observe() as obs:
            class Late(system_property):
                def __get__(self, obj, objtype=None):
                    if obj is None:
                        return self
                    return self.fget(obj)

            @forge
            class UsesLate(System):
                x: float = field(default=1.0)

                @Late
                def lp(self) -> float:
                    return self.x

                @system_property
                def reader(self) -> float:
                    return self.lp * 2

            UsesLate().reader
        self.assertIn(("reader", "lp"), {(m.name, name) for (m, o, name) in obs.reads})
        self.assertClean()

    def test_the_root_is_named(self):  # L2
        m = Bag().eval(observe=True)().map
        self.assertIn("<Bag>", {d["path"] for n, d in m.nodes(data=True) if d["kind"] == "object"})

    def test_observing_keeps_the_getter_depth(self):
        for decorator, depth in (("system_property", 400), ("cached_system_property", 250)):
            with self.subTest(decorator):
                Chain = chain(depth, decorator)
                try:
                    last = f"p{depth - 1}"
                    plain = getattr(Chain(), last)
                    with graph.observe():
                        watched = getattr(Chain(), last)
                    self.assertEqual(plain, watched)
                    self.assertClean()
                finally:
                    graph.forget(Chain)

    def test_a_field_named_observe_is_never_taken_by_the_verb(self):  # (review of D: B2)
        @forge
        class Obs(System):
            observe: float = field(default=0.0)
            x: float = field(default=0.0)

        s = Obs()
        for value in (True, 8.0):
            with self.subTest(value):
                with self.assertRaises(IllegalArgument):
                    s.eval(observe=value)
        r = s.eval(inputs={"observe": 8.0})()  # the field, by inputs=
        self.assertEqual(r.dataframe["observe"].iloc[-1], 8.0)
        self.assertIsNone(r.observation)

    def test_descriptors_left_as_built(self):  # (review of D: B4)
        Reader().eval(observe=True)()
        for name in ("part", "total", "kept"):
            self.assertNotIn("_engine_getter", Reader.__dict__[name].__dict__)

    def test_a_childs_map_is_made_when_read(self):  # B2
        m = Mini()
        with m.solve(vars="a", obj="SUM(runs.q)", combos="opt") as pb:
            kid = pb.eval(c=1.0, name="runs", lift="g", observe=True)
        self.assertIsNone(kid.result.__dict__.get("_map"))  # nothing made yet
        self.assertIsInstance(kid.result.map, nx.MultiDiGraph)  # made on first read
        self.assertIs(kid.result.map, kid.result.map)


if __name__ == "__main__":
    unittest.main()
