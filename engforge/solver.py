"""solver defines a SolverMixin for use by System.

Additionally the Solver attribute is defined to add complex behavior to a system as well as add constraints and transient integration.

### The verbs
- `eval(**inputs)`: per point, set the inputs, run signals and procedures, record a row. No solver.
- `solve(**inputs)`: per point, set the inputs, solve the selected unknowns, apply the answer, record
  a row.
- `search(**inputs)`: as `solve`, with differential evolution over the unknowns' bounds.
- `simulate(dt, endtime, **inputs)` (GlobalDynamics): one transient per point.

Each takes `revert=` (put back every field the verb changed when it ends) and `carry=` (each point
starts from what the previous one left, or from the state the verb started with). Defaults: eval
reverts and carries, solve and search keep and carry, simulate reverts and does not carry.

### Every evaluation of a problem:
1. pre execute: apply the pre/both signals, then run the pre procedures (`@Solver.procedure`)
2. read the residuals / objectives the solver asked for
3. post execute (at the answer, before a row is recorded): apply the post/both signals, then run
   the post procedures
4. on exit the problem context reverts or keeps the state per its `revert` option
"""

import attrs
import uuid
import numpy
from contextlib import contextmanager
import copy
import datetime

# from engforge.dynamics import DynamicsMixin
from engforge.properties import *
from engforge.solveable import SolveableMixin
from engforge.system_reference import *
import pprint
import itertools, collections
import inspect

from engforge.solver_utils import *
from engforge.problem_context import *
from engforge.attr_solver import Solver, SolverInstance
import sys


class SolverLog(LoggingMixin):
    pass


log = SolverLog()

#: default tolerance of a solve called inside another problem (see `SolverMixin.solve`); tighter
#: (1e-12) makes SLSQP stall near the root on the residual-sum objective
NESTED_SOLVE_TOL = 1e-10

#: options that say which declarations exist (signals, procedures, ...): every verb takes them
SELECTION_OPTIONS = ("combos", "ign_combos", "only_combos", "activate", "deactivate", "only_active")
#: options that select or configure a solver: `eval` does not solve and refuses them
SOLVER_OPTIONS = tuple(k for k in slv_dflt_options if k not in SELECTION_OPTIONS) + (
    "scope",
    "config",
    "run_config",
    "min_kw",
    "opt_fail",
    "success_thresh",
)


# add to any SolvableMixin to allow solver use from its namespace
class SolverMixin(SolveableMixin):
    """A base class inherited by solveable items providing the ability to solve itself"""

    # TODO: implement constraint equality solver as root

    # Configuration Information
    @property
    def solved(self):
        if self.last_context is None:
            return False
        elif self.last_context.data:
            return True
        return False

    # Replaces Tabulation Method
    @solver_cached
    def data_dict(self):
        """records properties from the entire system, via system references cache"""
        out = collections.OrderedDict()
        sref = self.system_references()
        for k, v in sref["attributes"].items():
            val = v.value()
            if isinstance(val, TABLE_TYPES):
                out[k] = val
            else:
                out[k] = numpy.nan
        for k, v in sref["properties"].items():
            val = v.value()
            if isinstance(val, TABLE_TYPES):
                out[k] = val
            else:
                out[k] = numpy.nan
        return out

    # Official Solver Interface
    def solver_vars(self, check_dynamics=True, addable=None, **kwargs):
        """applies the default combo filter, and your keyword arguments to the collect_solver_refs to test the ref / vars creations

        parses `add_vars` in kwargs to append to the collected solver vars
        :param add_vars: can be a str, a list or a dictionary of variables: solver_instance kwargs. If a str or list the variable will be added with positive only constraints. If a dictionary is chosen, it can have keys as parameters, and itself have a subdictionary with keys: min / max, where each respective value is placed in the constraints list, which may be a callable(sys,prob) or numeric. If nothing is specified the default is min=0,max=None, ie positive only.
        """
        from engforge.solver import combo_filter

        out = self.collect_solver_refs(
            check_atr_f=combo_filter,
            check_kw=kwargs,
            check_dynamics=check_dynamics,
        )

        base_const = {"min": 0, "max": None}  # positive only

        # get add_vars and add to attributes
        if addable and (addvar := kwargs.get("add_vars", [])):
            matches = []
            if addvar:
                # handle csv, listify string
                if isinstance(addvar, str):
                    addvar = [a.strip() for a in addvar.split(",")]

                # handle dictionary
                added = set(())
                avars = list(addable["attributes"].keys())
                for av in addvar:  # list/dict-keys
                    matches = set(fnmatch.filter(avars, av))
                    # Lookup Constraints if input is a dictionary
                    if isinstance(addvar, dict) and isinstance(addvar[av], dict):
                        const = base_const.copy()
                        const.update(addvar[av])
                    elif isinstance(addvar, dict):
                        raise ValueError(
                            f"dictionary must have a subdictionary for {av}"
                        )
                    else:
                        const = base_const.copy()

                    # for each match we add the variable
                    for mtch in matches:
                        if mtch in added:
                            continue  # add only once
                        else:
                            added.add(mtch)

                        if self.log_level < 5:
                            self.msg(f"adding {mtch} to solver vars")
                        # add constraint values and type/instance
                        ref = addable["attributes"][mtch].copy()
                        mtch_type = Solver.declare_var(mtch)  # type
                        # bounds
                        mtch_type.constraints[0]["value"] = const["min"]
                        mtch_type.constraints[1]["value"] = const["max"]
                        # instance
                        mtch_inst = SolverInstance(mtch_type, self)
                        # attach (the tables exist only when a class declares an unknown)
                        out["attrs"].setdefault("solver.var", {})[mtch] = ref
                        out["type"].setdefault("solver", {})[mtch] = mtch_inst

        return out

    # Verbs: eval, solve, search (here) and simulate (GlobalDynamics). Each is its own problem: called
    # inside another problem (e.g. from a procedure) it gets its own selection and Result, and what it
    # keeps belongs to the enclosing problem.
    def eval(self, inputs=None, *, revert=True, carry=True, sequence=None, **kwargs) -> "Result":
        """set the inputs, run the signals and procedures and record a row, once per point of the
        input matrix. No solver.

        :param inputs: the input matrix, ``{field: value | [values]}``; flat keywords work too
        :param revert: put back every field the verb changed when it ends (default True)
        :param carry: each point starts from what the previous point left (default True); else from
            the state the verb started with
        :param sequence: override rows crossed innermost
        :param kwargs: inputs, the selection (``combos``, ``ign_combos``, ``only_combos``,
            ``activate``, ``deactivate``: which signals and procedures are on), ``save_mode``.
            A solver option raises: use `solve`.
        """
        given = list(kwargs) + list(inputs or {})
        bad = sorted(k for k in given if k in SOLVER_OPTIONS)
        if bad:
            raise IllegalArgument(f"eval does not solve: {bad} configure a solver, use solve()")
        return self._verb("eval", self._eval_point, inputs, revert, carry, sequence, kwargs)

    def solve(
        self, inputs=None, *, revert=False, carry=True, scope=None, config=None, sequence=None, **kwargs
    ) -> "Result":
        """solve the selected problem at each point of the input matrix, apply the answer and record
        a row. The answer stays on the system (``revert=False``).

        :param inputs: the input matrix, ``{field: value | [values]}``; flat keywords work too
        :param revert: put back every field the verb changed when it ends (default False)
        :param carry: each point starts from what the previous point left, its answer the next
            point's start (default True); else from the state the verb started with
        :param scope: selection options as a dict (``combos``, ``slv_vars``, ``activate``, ...)
        :param config: a ``RunConfig`` (or dict) of optimizer settings (``method``/``tol``/``options``)
        :param sequence: override rows crossed innermost
        :param kwargs: inputs and selection options (``combos``, ``slv_vars``, ``add_vars``,
            ``only_*``, ``ign_*``, ``activate``, ``deactivate``, ``weights``, ``dxdt``,
            ``save_mode``, ``opt_fail``, ...)

        Inside another problem the default tolerance is ``NESTED_SOLVE_TOL``: the outer solver
        differentiates through this answer, and scipy's default stops an inner solve before a
        finite-difference step can move it.
        """
        from engforge.run_config import RunConfig

        if scope:
            assert isinstance(scope, dict), "scope must be a dict of selection options"
            kwargs = {**scope, **kwargs}
        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        if ProblemExec.is_nested():
            cfg = RunConfig.from_dict(config)
            if cfg.tol is None and cfg.method != "differential_evolution":
                config = RunConfig(method=cfg.method, tol=NESTED_SOLVE_TOL, options=cfg.options)
        if config is not None:
            kwargs["run_config"] = config
        return self._verb("solve", self._solve_point, inputs, revert, carry, sequence, kwargs)

    def search(self, inputs=None, *, config=None, **kwargs) -> "Result":
        """global optimization of the selected problem (scipy differential evolution over the
        unknowns' bounds, polished locally); otherwise as `solve` (the answer stays by default).

        Every unknown needs a min and a max (``add_var_constraint``). ``config.options`` go to
        `scipy.optimize.differential_evolution` (``maxiter``, ``popsize``, ``seed``, ...).
        """
        from engforge.run_config import RunConfig

        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        cfg = RunConfig.from_dict(config)
        cfg = RunConfig(method="differential_evolution", tol=cfg.tol, options=cfg.options)
        return self.solve(inputs, config=cfg, **kwargs)

    def _verb(self, name, point, inputs, revert, carry, sequence, kwargs):
        """open the verb's problem and run `point` once per point of its input matrix"""
        merged = {}
        if inputs:
            assert isinstance(inputs, dict), "inputs must be a dict of field->value(s)"
            merged.update(inputs)
        merged.update(kwargs)
        merged.setdefault("opt_fail", False)  # a failed point records its row and the verb goes on
        with ProblemExec(self, merged, level_name=name, root=True, revert=revert):
            # the problem removed its options from `merged`: what is left is the input matrix
            return self._iterate_input_matrix(
                point, revert=revert, carry=carry, sequence=sequence, **merged
            )

    def _eval_point(self, pbx, final):
        """a point of `eval`: its inputs are written and the system brought up to date"""
        pbx.save_data()

    def _solve_point(self, pbx, final):
        """a point of `solve`: `execute` (by default `solver`) solves it and records its row"""
        out = self.execute()
        if not pbx.active_case.rows:  # an execute() that records nothing still gives a row
            pbx.save_data()
        if self.log_level >= 20:
            sys.stdout.write(".")
        return out

    def execute(self, **kw):
        """Solves the system's system of constraints and integrates transients if any exist

        Override this function for custom solving functions, and call `solver` to use default solver functionality.

        :returns: the result of this function is returned from solver()
        """
        # steady state
        dflt = dict()  # obj=None, cons=True, X0=None, dXdt=0)
        dflt.update(kw)
        return self.solver(**dflt)


    # TODO: code options for transient integration
    def solver(self, save_on_exit=True, **kw):
        """
        runs the system solver using the current system state and modifying it. This is the default solver for the system, and it is recommended to add additional options or methods via the execute method.

        :param obj: the objective function to minimize, by default will minimize the sum of the squares of the residuals. Objective function should be a function(system,Xs,Xt) where Xs is the system state and Xt is the system transient state. The objective function will be argmin(X)|(1+custom_objective)*residual_RSS when `add_obj` is True in kw otherwise argmin(X)|custom_objective with constraints on the system as balances instead of first objective being included.
        :param cons: the constraints to be used in the solver, by default will use the system's constraints will be enabled when True. If a dictionary is passed the solver will use the dictionary as the constraints in addition to system constraints. These can be individually disabled by key=None in the dictionary.

        :param X0: the initial guess for the solver, by default will use the current system state. If a dictionary is passed the solver will use the dictionary as the initial guess in addition to the system state.
        :param dXdt: can be 0 to indicate steady-state, or None to not run the transient constraints. Otherwise a partial dictionary of vars for the dynamics rates can be given, those not given will be assumed steady state or 0.

        :param kw: additional options for the solver, such as the solver_option, or the solver method options. Described below
        :param combos: a csv str or list of combos to include, including wildcards. the default means all combos will be run unless ign_combos or only combos alters behavior. The initial selection of combos is made by matching any case with the full name of the combo, or a parial name with a wildcard(s) in the combo name Ignore and only combos will further filter the selection. Wildcards / queries per fnmatch
        :param ign_combos: a list of combo vars to ignore.
        :param only_combos: a list of combo vars to include exclusively.
        :param add_var: a csv str or variables to include, including wildcards. the default means all combos will be run unless ign_combos or only combos alters behavior. The initial selection of combos is made by matching any case with the full name of the combo, or a parial name with a wildcard(s) in the combo name Ignore and only combos will further filter the selection. Wildcards / queries per fnmatch
        :param ign_var: a list of combo vars to ignore.
        :param only_var: a list of combo vars to include exclusively.
        :param add_obj: a flag to add the objective to the system constraints, by default will add the objective to the system constraints. If False the objective will be the only constraint.
        :param only_active: default True, will only look at active variables objectives and constraints
        :param activate: default None, a list of solver vars to activate
        :param deactivate: default None, a list of solver vars to deactivate (if not activated above)
        """

        # to your liking sir
        opts = {}  # TODO: add defaults
        opts.update(kw)  # your custom args!

        # use problem execution context
        self.debug(f"starting solver: {opts}")

        # this should be the outer context
        with ProblemExec(self, opts, level_name="sys_slvr", save_on_exit=save_on_exit) as pbx:
            # Use Solver Context to Solve (the answer is applied by solve_min)
            out = pbx.solve_min(**opts)
            has_ans = "ans" in out
            # depending on the solver success, failure or no solution, we can exit the solver
            if has_ans and out["ans"] and out["ans"].success:
                # this is where you want to be! <<<
                pbx.exit_to_level("sys_slvr", False)

            elif has_ans and out["ans"] is None:
                # deterministic input based case for updates / signals
                self.debug(f"exiting solver with no solution {out}")
                pbx.exit_with_state()

            else:
                # handle failure options
                if pbx.opt_fail:
                    # if log.log_level < 15:
                    pbx.warning(
                        f"Optimization Failed: {pbx.sys_refs} | {pbx.constraints}"
                    )

                    # if log.log_level < 5:
                    pbx.debug(f"{pbx.__dict__}")

                    ve = f"Solver failed to converge: {out['ans']}"
                    raise ValueError(ve)

                if pbx.fail_revert:
                    pbx.exit_and_revert()
                else:
                    pbx.exit_with_state()
            # close context

        # return output
        return out
