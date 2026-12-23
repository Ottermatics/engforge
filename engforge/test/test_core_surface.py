"""The core's surface: the modules it is made of, and the public names of a problem, of a system's
problem interface and of a result. A module or a name is listed here before it is added."""

import inspect
import pathlib
import unittest

import engforge
from engforge import configuration, properties
from engforge.problem import Problem, compiled, drivers, kernel, options, problem, scope, settle
from engforge.problem.graph import ProblemGraph
from engforge.results import Case, Result
from engforge.solver import SolverMixin

MODULES = {
    "access",
    "attr_dynamics",
    "attr_signals",
    "attr_slots",
    "attr_solver",
    "attributes",
    "audit",
    "binding",
    "component_collections",
    "components",
    "configuration",
    "dims",
    "engforge_attributes",
    "env_var",
    "expressions",
    "fields",
    "inputs",
    "logging",
    "properties",
    "results",
    "run_config",
    "solveable",
    "solver",
    "solver_utils",
    "system",
    "system_reference",
    "tabulation",
    "trace",
    "typing",
    "units",
    "xdsm",
}

#: the modules of the problem package (`engforge/problem/`)
PROBLEM_MODULES = {
    "__init__", "checks", "compiled", "drivers", "graph", "kernel", "options", "problem", "scope", "settle",
    "stepping",
}

#: the modules of the problem package: what must be in none of the engine's is in none of them
PACKAGE = (options, compiled, settle, kernel, scope, drivers, problem)

#: the repeat scope (``while p.next():``): the methods of a problem's that became functions of the problem,
#: and the loop's own names
STEPPING_METHODS = ("_next", "_check_opener", "_left_open", "_put_back_refused", "_run_stepped", "_refuse_before_the_steps")
STEPPING_NAMES = (
    "Step", "_Next", "_Stepping", "_not_innermost", "_with_frame", "_running", "_left_open_around", "_paused_at_step",
    "_PASSING", "_WITH_ENTRY",
)

#: what a problem checks of its children, its expressions, `dt`, transients and the inputs a reverting child
#: put back: the methods that became functions of the problem, and the helpers
CHECKS_METHODS = (
    "_check_expressions", "_check_children", "_check_dt", "_prepare_watch", "_watch", "_check_transient",
    "_transient_message", "_transient_term", "_check_kept_names", "_system_terms", "_term_reading", "_trap_message",
    "_unfollowed_message", "_two_clocks", "_own_addresses", "_addresses_given", "_readers", "_check_read_by",
    "_through",
)
CHECKS_NAMES = (
    "_check_name", "_path_in", "_marching_around", "_each_names", "_laid_out", "_marching_children", "_marches",
    "_states", "_note", "_feeders", "_close", "_state_read", "_state_fed", "_given_addresses", "_cannot_follow",
    "_refuse_transient_through",
)

#: what a run's build makes: its plan's (`compiled.Plan`), never the run's own
PRODUCTS = frozenset(
    (
        "_volatile_refs", "_all_refs", "_num_refs", "_sys_refs", "_named_vars", "_named_zeros",
        "_named_objs", "_only_untagged", "_needs_tell", "_child_terms", "_procedures",
        "_post_procedures", "_each_procedures", "_aliases", "_bound", "_pre_pass", "_left_out", "Xref",
        "_var_alias", "constraints", "_structure_seen", "_writes_checked", "_rate_plan",
        "_state_layout", "prv_ingtegral_refs", "_missing_said",
    )
)


def public(cls) -> set:
    """the public names a class defines itself"""
    return {name for name in vars(cls) if not name.startswith("_")}


class TestCoreSurface(unittest.TestCase):
    def test_the_core_is_these_modules(self):
        here = pathlib.Path(engforge.__file__).parent
        self.assertEqual({p.stem for p in here.glob("*.py")} - {"__init__"}, MODULES)
        self.assertEqual({p.stem for p in (here / "problem").glob("*.py")}, PROBLEM_MODULES)

    def test_plots_analysis_and_reporters_are_not_the_cores(self):
        from engforge.engforge_attributes import AttributedBaseMixin
        from engforge.problem.graph import graph
        from engforge.system import System

        for name in ("Plot", "Analysis", "save_all_figures_to_pdf"):
            self.assertFalse(hasattr(engforge, name), name)
        self.assertIs(engforge.Trace, engforge.trace.Trace)  # (a value over time given to a march)
        self.assertNotIn("PlottingMixin", [c.__name__ for c in System.__mro__])
        for name in ("plot_attributes", "trace_attributes"):
            self.assertFalse(hasattr(AttributedBaseMixin, name), name)
        schema = graph.schema(System)
        for name in ("plots", "traces"):
            self.assertFalse(hasattr(schema, name), name)

    def test_a_problem_has_these_public_names(self):
        self.assertEqual(
            public(Problem),
            {"eval", "final", "jacobian", "map", "name", "next", "result", "search", "simulate", "solve", "stop"},
        )

    def test_a_system_runs_problems_through_these_names(self):
        self.assertEqual(public(SolverMixin), {"eval", "jacobian", "search", "simulate", "solve"})

    def test_a_solve_point_writes_nothing_to_stdout_but_its_logs(self):
        import contextlib

        from engforge.test.test_evaluate import Leaf, Pushed

        class Writes:
            """every write to stdout, as written (a log line is one write)"""

            def __init__(self):
                self.calls = []

            def write(self, text):
                self.calls.append(text)
                return len(text)

            def flush(self):
                pass

        s = Pushed(leaf=Leaf())
        s.log_level = 20  # (a solve point wrote "." at this level and above)
        out = Writes()
        with contextlib.redirect_stdout(out):
            s.solve()()
        self.assertNotIn(".", out.calls)

    def test_what_a_run_compiles_is_its_plan(self):
        """the products of a run's build (the references of its parts, its selection, its unknowns
        and constraints, its pass, its rate plan) are its plan's (`run.plan`): none is the run's
        own, nor a class attribute of a context"""
        from engforge.problem.compiled import Plan
        from engforge.problem import Scope
        from engforge.test.test_evaluate import Leaf, Pushed, TankC, TwoTanks
        from engforge.test.test_verbs import Plant, Sizer

        runs = []
        for problem in (
            Pushed(leaf=Leaf()).solve(),
            TwoTanks(t1=TankC(q=1.0), t2=TankC(q=2.0)).simulate(dt=0.1, duration=0.5),
            Plant(sizer=Sizer()).solve(combos="outer"),
        ):
            with problem as pb:
                runs.append(pb._open)
        for run in runs:
            self.assertIsInstance(run.plan, Plan)
            self.assertIn("_sys_refs", vars(run.plan))  # (built)
            self.assertEqual(set(vars(run)) & PRODUCTS, set())
        for cls in (Scope,):
            self.assertEqual({n for n in PRODUCTS if n in vars(cls)}, set(), cls.__name__)

    def test_the_build_is_a_function_of_the_run_and_its_views_the_plans(self):
        """a run's build is the compiled module's (`compiled.compile(run)`), and what it built is
        read through the run's plan (`run.plan.ref_attrs`)"""
        from engforge.problem import compiled
        from engforge.problem import Scope

        for name in ("compile", "sys_solver_constraints", "refresh_procedures", "_named_at_call"):
            self.assertTrue(callable(getattr(compiled, name, None)), name)
            self.assertFalse(hasattr(Scope, name), name)
        for name in ("ref_attrs", "signals", "all_comps_and_vars", "problem_opt_vars"):
            self.assertIsInstance(vars(compiled.Plan).get(name), property, name)
            self.assertFalse(hasattr(Scope, name), name)

    def test_every_pass_goes_through_the_settle(self):
        """every pass of signals and procedures is the settle module's (`settle.propagate`, a check
        or a settle pass `settle._another_pass`), called through the module, where the oracle and
        the tests count them: nothing in the problem package takes them (or `bring_to`, or scipy's
        solvers) by name, and the passes of a solve, a march and a Jacobian counted by a patch of
        the module are those their code ran"""
        import ast
        import sys
        from unittest import mock

        from engforge.problem import settle
        from engforge.test.test_evaluate import Leaf, Pushed, TankC, TwoTanks

        here = pathlib.Path(settle.__file__).parent
        sources = list(here.glob("*.py"))
        for path in sources:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    module, names = node.module or "", {a.name for a in node.names}
                    if module.split(".")[-1] == "settle":
                        self.assertFalse(names & {"propagate", "_another_pass"}, path.name)
                    if module.split(".")[-1] == "kernel":
                        self.assertNotIn("bring_to", names, path.name)
                    self.assertFalse(module.startswith("scipy.optimize"), path.name)
        for name in ("propagate", "_another_pass"):
            original = getattr(settle, name)
            counted, ran = [0], [0]

            def counting(*a, original=original, **k):
                counted[0] += 1
                return original(*a, **k)

            def profile(frame, event, arg, code=original.__code__):
                if event == "call" and frame.f_code is code:
                    ran[0] += 1

            with mock.patch.object(settle, name, counting):
                sys.setprofile(profile)
                try:
                    Pushed(leaf=Leaf()).solve()()
                    TwoTanks(t1=TankC(q=1.0), t2=TankC(q=2.0)).simulate(dt=0.1, duration=0.5)()
                    Pushed(leaf=Leaf()).jacobian()
                finally:
                    sys.setprofile(None)
            self.assertGreater(counted[0], 0, name)
            self.assertEqual(counted[0], ran[0], name)

    def test_the_two_primitives_and_the_step_are_the_kernels(self):
        """an x reaches the model one way (`kernel.bring_to(run, ...)`) and a step runs its code,
        its children and its loop body one way (`kernel._step(run)`): functions of the run, not
        methods of it"""
        from engforge.problem import kernel
        from engforge.problem import Scope

        for name in ("bring_to", "_step", "_after_child", "_check_pending", "write_point"):
            self.assertTrue(callable(getattr(kernel, name, None)), name)
            self.assertFalse(hasattr(Scope, name), name)

    def test_the_points_the_solve_and_the_march_are_the_drivers(self):
        """a problem's points, the solve and the march are the drivers module's functions (a
        problem's points take the problem, the solve and the march the run), not methods"""
        from engforge.problem import drivers
        from engforge.problem import Problem, Scope

        for name in ("_points", "_run_points", "_eval_point", "_solve_point", "_march"):
            self.assertTrue(callable(getattr(drivers, name, None)), name)
            self.assertNotIn(name, vars(Problem))
        for name in ("solve_min", "handle_solution", "_evaluator", "integrate", "integral_rate", "is_nested"):
            self.assertTrue(callable(getattr(drivers, name, None)), name)
            self.assertFalse(hasattr(Scope, name), name)

    def test_the_graph_is_the_problem_packages(self):
        """the graph a problem is mapped on is the problem package's module `graph`, the one the engine
        uses; no module of another name serves it"""
        import importlib
        import sys

        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("engforge.problem_graph")

        from engforge.problem.graph import graph

        self.assertNotIn("engforge.problem_graph", sys.modules)
        for module in (configuration, scope, kernel, compiled, settle, drivers, problem):
            self.assertIs(module.graph, graph, module.__name__)

    def test_the_repeat_scope_is_steppings(self):
        """stepping a problem in its block (``while p.next():``) is the stepping module's: functions of the
        problem and the loop's own names, defined there; `Problem` and the problem module define none"""
        from engforge.problem import stepping

        self.assert_moved(stepping, STEPPING_METHODS, STEPPING_NAMES)

    def test_what_a_problem_checks_is_the_checks(self):
        """what a problem checks of its children, its expressions, `dt`, transients and the inputs a
        reverting child put back is the checks module's, defined there; `Problem` and the problem module
        define none"""
        from engforge.problem import checks

        self.assert_moved(checks, CHECKS_METHODS, CHECKS_NAMES)

    def assert_moved(self, module, methods, names):
        for name in methods:
            fn = getattr(module, name, None)
            self.assertTrue(inspect.isfunction(fn), name)
            self.assertEqual(fn.__module__, module.__name__, name)
            self.assertNotIn(name, vars(Problem), name)
            self.assertNotIn(name, vars(problem), name)
        for name in names:
            self.assertIn(name, vars(module), name)
            value = vars(module)[name]
            if inspect.isfunction(value) or inspect.isclass(value):
                self.assertEqual(value.__module__, module.__name__, name)
            # (the problem module may import a name it calls: the same object, not one of its own)
            self.assertIs(vars(problem).get(name, value), value, name)

    def test_the_state_space_mixin_is_not_the_cores(self):
        """the state-space mixin is the engforge-3dyn package's (`engforge_3dyn.DynamicsMixin`): no module
        of the core is named for it and none holds a name for it"""
        import importlib
        import sys

        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("engforge.dynamics")
        self.assertNotIn("engforge.dynamics", sys.modules)
        self.assertFalse(hasattr(engforge, "DynamicsMixin"))
        for name in sorted(MODULES):
            module = importlib.import_module(f"engforge.{name}")
            self.assertFalse(hasattr(module, "DynamicsMixin"), name)

    def test_a_run_and_a_block_are_one_class(self):
        """a scope opened with no run open (or `root=True`) is a run; one opened inside a run is a
        block of it: both are `Scope`, told apart by `is_root`; the engine exports `Scope`"""
        from engforge.problem import Scope
        from engforge.problem.graph import graph
        from engforge.test.test_evaluate import Leaf, Pushed

        s = Pushed(leaf=Leaf())
        with Scope(s, {}) as run:
            block = Scope(s, {})
            self.assertTrue(run.is_root)
            self.assertFalse(block.is_root)
            self.assertIs(block.root, run)
            self.assertIs(type(block), type(run))
        self.assertEqual(graph.active, [])
        self.assertIs(engforge.Scope, Scope)
        for owner in (engforge,) + PACKAGE:
            self.assertFalse(hasattr(owner, "ProblemExec"))
        self.assertFalse(hasattr(Scope, "cls_is_active"))

    def test_a_run_knows_its_verb_and_a_scope_takes_no_label_or_row_option(self):
        """a problem's run knows its problem's verb (what a level name said); a scope takes no
        level name and records no row as it closes (`level_name=`, `save_on_exit=`: refused)"""
        from engforge.problem import IllegalArgument, Scope
        from engforge.test.test_evaluate import Leaf, Pushed

        s = Pushed(leaf=Leaf())
        for verb in ("eval", "solve"):
            with getattr(s, verb)() as pb:
                self.assertEqual(pb._open.verb, verb)
        for name in ("level_name", "save_on_exit"):
            self.assertNotIn(name, options.ROOT_OPTIONS)
            self.assertFalse(hasattr(Scope, name), name)
            with self.assertRaises(IllegalArgument):
                Scope(s, {}, **{name: True})

    def test_a_runs_options_are_named_once_and_their_defaults_are_the_scopes(self):
        """the options a run takes are names (`options.RUN_OPTIONS`): what a run reads when one is not
        given is `Scope`'s (a second table of defaults said success_thresh was 10 where a run read
        1e6); a block takes none of them but how it closes"""
        from engforge.problem import Scope
        from engforge.test.test_evaluate import Leaf, Pushed

        self.assertIsInstance(options.RUN_OPTIONS, frozenset)
        self.assertFalse(hasattr(options, "dflt_parse_kw"))
        self.assertFalse(hasattr(options, "transfer_kw"))
        self.assertLessEqual({"revert", "on_fail"}, options.RUN_OPTIONS)
        with Scope(Pushed(leaf=Leaf()), {}) as run:
            self.assertEqual(run.success_thresh, Scope.success_thresh)

    def test_no_view_nothing_reads(self):
        """a run's and a plan's views are read by the engine: those nothing read went"""
        from engforge.problem import Scope
        from engforge.problem.compiled import Plan

        for name in (
            "signal_inst", "problem_input", "signals_source", "signals_target",
            "integrator_rate_refs", "all_variables", "all_components",
        ):
            self.assertFalse(hasattr(Plan, name), name)
        for name in ("set_ref_values", "is_active"):
            self.assertFalse(hasattr(Scope, name), name)

    def test_a_result_has_these_public_names(self):
        self.assertEqual(
            public(Result),
            {
                "add_exporter", "dataframe", "end_state", "end_time", "id", "new_case", "numeric_rows",
                "outcome", "record", "save", "units", "verb",
            },
        )

    def test_the_graph_keeps_no_map_of_its_own_the_rows_are_the_map(self):
        from engforge import access

        from engforge.problem.graph import graph

        for name in ("map", "observe", "report", "inspection", "observe_read", "_map_facts", "_map_problem"):
            self.assertFalse(hasattr(ProblemGraph, name), name)
        self.assertFalse(hasattr(graph, "_observations"))
        self.assertFalse(hasattr(graph.schema(ProblemGraph), "_inspected"))
        self.assertTrue(issubclass(access.MapWarning, UserWarning))

    def test_a_context_names_its_root(self):
        from engforge.problem import Scope

        self.assertNotIn("__getattr__", vars(Scope))  # (no state of the root served by a name)
        for name in ("sesh", "get_sesh", "inst_sesh"):
            self.assertFalse(hasattr(Scope, name), name)
        self.assertNotIsInstance(vars(Scope).get("root"), property)  # (a plain attribute)
        for name, fn in vars(Scope).items():
            if inspect.isfunction(fn):
                self.assertNotIn("sesh", inspect.signature(fn).parameters, name)

    def test_the_engine_keeps_no_problem_on_its_classes(self):
        from engforge.problem import Scope
        from engforge.problem.graph import graph

        for name in ("session", "_root_stack", "problems_dict", "level_number", "class_cache"):
            self.assertFalse(hasattr(Scope, name), name)
        self.assertEqual(graph.active, [])  # (the roots open now, innermost last: none)

    def test_a_block_closes_as_its_revert_says_no_exit_is_an_exception(self):
        for name in ("ProblemExit", "ProblemExitAtLevel"):
            for module in PACKAGE:
                self.assertFalse(hasattr(module, name), name)
        for name in ("exit_to_level", "exit_with_state", "exit_and_revert"):
            self.assertFalse(hasattr(scope.Scope, name), name)

    def test_a_model_object_keeps_no_store_of_the_engines(self):
        from engforge.problem import Scope
        from engforge.problem.graph import graph
        from engforge.test.test_verbs import Plant, Sizer

        p = Plant(sizer=Sizer())
        with Scope(p, {}, root=True):
            graph.ref(p, "d")  # (a problem holds it: its reference is kept, by the graph)
            self.assertNotIn("_problem_refs", vars(p))
        p.solve(combos="outer")()
        self.assertNotIn("_problem_input_names", vars(Plant))

    def test_the_settle_is_governed_by_these_constants(self):
        from engforge.problem import settle

        names = {n for n in vars(settle) if n.startswith(("SETTLE_", "DITHER_")) or n == "MAX_PASSES"}
        self.assertEqual(names, {"MAX_PASSES", "SETTLE_PASSES"})
        # (a loop rests, or comes within the tolerance a verb states: every verb takes it)
        self.assertIn("settle_tol", options.ROOT_OPTIONS)
        self.assertIn("settle_tol", options.VERB_OPTIONS["eval"])

    def test_the_engine_has_no_switch_but_its_checks(self):
        def switches(module) -> set:
            return {n for n, v in vars(module).items() if n.isupper() and isinstance(v, bool)}

        # (CACHE_AUDIT: the cache audit; VERIFY_JIT: a kept binding compared with one bound again.
        # A label is read wherever its runs ran: no switch chooses how)
        found = set().union(*(switches(m) for m in (configuration, properties) + PACKAGE))
        self.assertEqual(found, {"CACHE_AUDIT", "VERIFY_JIT"})

    def test_a_component_keeps_no_table_of_its_values_and_no_save_flag(self):
        from engforge.problem import Scope
        from engforge.tabulation import TabulationMixin

        for name in (
            "always_save_data",
            "_always_save_data",
            "system_properties",
            "system_properties_labels",
            "system_properties_types",
            "system_properties_description",
            "pre_compile",
        ):
            self.assertNotIn(name, vars(TabulationMixin), name)
        self.assertFalse(hasattr(Scope, "tree_always_save"))

    def test_the_result_a_problem_returns_is_the_one_record_of_a_run(self):
        from engforge.components import SolveableInterface
        from engforge.problem import Scope
        from engforge.tabulation import TabulationMixin

        for name in ("dataframe", "data_dict", "last_result", "last_context", "attr_raw_keys"):
            self.assertNotIn(name, vars(TabulationMixin), name)
        for name in ("last_context", "_last_context"):
            self.assertFalse(hasattr(SolveableInterface, name), name)
        for name in ("dataframe", "numeric_data"):
            self.assertFalse(hasattr(Scope, name), name)
        self.assertFalse(any(hasattr(m, "_BOOKKEEPING") for m in PACKAGE))
        self.assertNotIn("dataframe", configuration.PROTECTED_NAMES)

    def test_the_engine_keeps_no_table_of_removed_options_and_no_tally_option(self):
        from engforge.access import ArrangementMap
        from engforge.problem import Scope
        from engforge.problem.graph import ProblemGraph, graph

        self.assertFalse(hasattr(options, "REMOVED_OPTIONS"))
        self.assertFalse(hasattr(options, "refuse_removed_options"))
        self.assertNotIn("tally", options.RUN_OPTIONS)
        self.assertFalse(hasattr(Scope, "tally"))
        self.assertFalse(hasattr(graph, "tally_generation"))
        self.assertFalse(hasattr(ProblemGraph, "_tallied_row"))
        self.assertNotIn("tally", inspect.signature(ArrangementMap).parameters)
        self.assertNotIn("tally", inspect.signature(ProblemGraph.access_rows).parameters)

    def test_a_verb_takes_these_options(self):
        every = {"inputs", "combos", "revert", "after", "on_fail", "settle_tol", "name", "lift"}
        solves = {"vars", "obj", "kind", "zeros", "config"}
        self.assertEqual(set(options.VERB_OPTIONS["eval"]), every)
        self.assertEqual(set(options.VERB_OPTIONS["solve"]), every | solves | {"steady"})
        self.assertEqual(set(options.VERB_OPTIONS["search"]), every | solves)
        self.assertEqual(
            set(options.VERB_OPTIONS["simulate"]),
            every | {"dt", "duration", "max_dt", "integrator", "run_solver", "config"},
        )
        self.assertEqual(options.RESERVED, options.OPTIONS - {"name"})
        for verb in ("eval", "solve", "search", "simulate"):
            self.assertNotIn("observe", inspect.signature(getattr(SolverMixin, verb)).parameters, verb)
        self.assertNotIn("observe", inspect.signature(Problem.__init__).parameters)
        for gone in ("SELECTION_OPTIONS", "SOLVER_ONLY"):
            self.assertFalse(hasattr(options, gone), gone)

    def test_a_row_holds_every_value(self):
        self.assertNotIn("save_mode", options.ROOT_OPTIONS)
        self.assertFalse(any(hasattr(m, "save_modes") for m in PACKAGE))
        for name in ("record_sparse", "dense_rows", "dense_dataframe"):
            self.assertFalse(hasattr(Case, name), name)
        self.assertEqual(list(inspect.signature(Case.record).parameters), ["self", "row", "index"])


if __name__ == "__main__":
    unittest.main()
