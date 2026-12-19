"""The core's surface: the modules it is made of, and the public names of a problem, of a system's
problem interface and of a result. A module or a name is listed here before it is added."""

import inspect
import pathlib
import unittest

import engforge
from engforge import configuration, problem_context
from engforge.problem_context import Problem
from engforge.problem_graph import ProblemGraph
from engforge.results import Case, Result
from engforge.solver import SolverMixin

MODULES = {
    "_testing_components",
    "attr_dynamics",
    "attr_signals",
    "attr_slots",
    "attr_solver",
    "attributes",
    "audit",
    "binding",
    "common",
    "component_collections",
    "components",
    "configuration",
    "dims",
    "dynamics",
    "engforge_attributes",
    "env_var",
    "expressions",
    "fields",
    "inputs",
    "inspection",
    "logging",
    "observation",
    "problem_context",
    "problem_graph",
    "properties",
    "results",
    "run_config",
    "solveable",
    "solver",
    "solver_utils",
    "system",
    "system_reference",
    "tabulation",
    "typing",
    "units",
    "xdsm",
}


def public(cls) -> set:
    """the public names a class defines itself"""
    return {name for name in vars(cls) if not name.startswith("_")}


class TestCoreSurface(unittest.TestCase):
    def test_the_core_is_these_modules(self):
        here = pathlib.Path(engforge.__file__).parent
        self.assertEqual({p.stem for p in here.glob("*.py")} - {"__init__"}, MODULES)

    def test_plots_analysis_and_reporters_are_not_the_cores(self):
        from engforge.engforge_attributes import AttributedBaseMixin
        from engforge.problem_graph import graph
        from engforge.system import System

        for name in ("Plot", "Trace", "Analysis", "save_all_figures_to_pdf"):
            self.assertFalse(hasattr(engforge, name), name)
        self.assertNotIn("PlottingMixin", [c.__name__ for c in System.__mro__])
        for name in ("plot_attributes", "trace_attributes"):
            self.assertFalse(hasattr(AttributedBaseMixin, name), name)
        schema = graph.schema(System)
        for name in ("plots", "traces"):
            self.assertFalse(hasattr(schema, name), name)

    def test_a_problem_has_these_public_names(self):
        self.assertEqual(public(Problem), {"eval", "jacobian", "name", "result", "search", "simulate", "solve"})

    def test_a_system_runs_problems_through_these_names(self):
        self.assertEqual(
            public(SolverMixin),
            {"eval", "execute", "jacobian", "search", "simulate", "solve", "solver"},
        )

    def test_a_result_has_these_public_names(self):
        self.assertEqual(
            public(Result), {"add_exporter", "dataframe", "map", "new_case", "numeric_rows", "save", "units"}
        )

    def test_the_map_is_asked_for_by_root_problem_and_stance(self):
        self.assertEqual(list(inspect.signature(ProblemGraph.map).parameters), ["self", "root", "problem", "stance"])

    def test_the_settle_is_governed_by_these_constants(self):
        names = {n for n in vars(problem_context) if n.startswith(("SETTLE_", "DITHER_")) or n == "MAX_PASSES"}
        self.assertEqual(
            names,
            {"MAX_PASSES", "SETTLE_PASSES", "SETTLE_STALL", "SETTLE_BLOWUP", "SETTLE_PERIOD", "SETTLE_JOINT", "DITHER_REL"},
        )

    def test_the_engine_has_no_switch_but_its_checks(self):
        def switches(module) -> set:
            return {n for n, v in vars(module).items() if n.isupper() and isinstance(v, bool)}

        # (CACHE_AUDIT: the cache audit; VERIFY_JIT: a kept binding compared with one bound again)
        self.assertEqual(switches(problem_context) | switches(configuration), {"CACHE_AUDIT", "VERIFY_JIT"})

    def test_a_component_keeps_no_table_of_its_values_and_no_save_flag(self):
        from engforge.problem_context import ProblemExec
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
        self.assertFalse(hasattr(ProblemExec, "tree_always_save"))

    def test_the_result_a_problem_returns_is_the_one_record_of_a_run(self):
        from engforge.components import SolveableInterface
        from engforge.problem_context import ProblemExec
        from engforge.tabulation import TabulationMixin

        for name in ("dataframe", "data_dict", "last_result", "last_context", "attr_raw_keys"):
            self.assertNotIn(name, vars(TabulationMixin), name)
        for name in ("last_context", "_last_context"):
            self.assertFalse(hasattr(SolveableInterface, name), name)
        for name in ("dataframe", "numeric_data"):
            self.assertFalse(hasattr(ProblemExec, name), name)
        self.assertFalse(hasattr(problem_context, "_BOOKKEEPING"))
        self.assertNotIn("dataframe", configuration.PROTECTED_NAMES)

    def test_a_verb_takes_these_options(self):
        self.assertEqual(set(problem_context.VERB_OPTIONS["eval"]), {"carry", "sequence", "inputs", "observe"})
        self.assertEqual(
            set(problem_context.SELECTION_OPTIONS),
            {"combos", "ign_combos", "only_combos", "activate", "deactivate", "only_active"},
        )
        self.assertEqual(
            set(problem_context.SOLVER_ONLY),
            {
                "slv_vars", "add_vars", "dxdt", "weights", "both_match", "vars", "obj", "kind", "zeros",
                "scope", "config", "run_config", "min_kw", "opt_fail", "success_thresh",
            },
        )

    def test_a_row_holds_every_value(self):
        self.assertNotIn("save_mode", problem_context.ROOT_OPTIONS)
        self.assertFalse(hasattr(problem_context, "save_modes"))
        for name in ("record_sparse", "dense_rows", "dense_dataframe"):
            self.assertFalse(hasattr(Case, name), name)
        self.assertEqual(list(inspect.signature(Case.record).parameters), ["self", "row", "index"])


if __name__ == "__main__":
    unittest.main()
