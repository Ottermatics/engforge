"""solver defines a SolverMixin for use by System.

Additionally the Solver attribute is defined to add complex behavior to a system as well as add constraints and transient integration.

### The verbs
A verb builds a `Problem` (engforge.problem_context) and runs nothing: ``pb = system.solve(...)``.
Calling the problem runs it and returns its `Result` (``system.solve(...)()``); ``with pb as p:``
opens it, runs the block once inside it and runs the points when the block is left.

- `eval(**inputs)`: per point, set the inputs, run signals and procedures, record a row. No solver.
- `solve(**inputs)`: per point, set the inputs, solve the selected unknowns, apply the answer, record
  a row.
- `search(**inputs)`: as `solve`, with differential evolution over the unknowns' bounds.
- `simulate(dt, endtime, **inputs)`: one transient per point.

Each takes `revert=` (put back every field the run changed when it ends) and `carry=` (each point
starts from what the previous one left, or from the state the run started with). Defaults: eval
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

#: options that select or configure a solver: `eval` does not solve and refuses them (the names are
#: kept with the problem: problem_context.SELECTION_OPTIONS, SOLVER_ONLY)
SOLVER_OPTIONS = SOLVER_ONLY


def _out_of_budget(problem, answer) -> bool:
    """a search that used up its iterations or evaluations without converging. Its best point is
    kept (reported as not converged): it is the best of everything the search tried, unlike the
    last iterate of a solve that failed. Not when that point breaks a limit."""
    config = getattr(problem.sesh, "_run_config", None)
    return (
        getattr(config, "method", None) == "differential_evolution"
        and answer is not None
        and not answer.success
        and not getattr(answer, "maxcv", 0.0) > 0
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
        """the values of every recorded name of the system, as a row would hold them"""
        from engforge.binding import bind_records

        out = collections.OrderedDict()
        sref = bind_records(self)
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

    # Verbs: eval, solve, search and simulate. Each builds a `Problem` and runs
    # nothing; the problem is called, stepped or opened. Run inside another problem (e.g. from a procedure)
    # it has its own selection and Result, and what it keeps belongs to the enclosing problem.
    def eval(
        self, inputs=None, *, revert=True, carry=True, sequence=None, lift=None, observe=None, **kwargs
    ) -> "Problem":
        """build the problem that sets the inputs, runs the signals and procedures and records a
        row, once per point of the input matrix. No solver. Call it to run it: ``s.eval(x=1)()``.

        :param inputs: the input matrix, ``{field: value | [values]}``; flat keywords work too
        :param revert: put back every field the run changed when it ends (default True)
        :param carry: each point starts from what the previous point left (default True); else from
            the state the run started with
        :param sequence: override rows crossed innermost
        :param observe: observe each run (every verb takes it): the `Result` holds what was written
            and read, by which code (``result.observation``), and its map (``result.map``)
        :param kwargs: inputs, the selection (``combos``, ``ign_combos``, ``only_combos``,
            ``activate``, ``deactivate``: which signals and procedures are on), ``save_mode``.
            A solver option raises: use `solve`.
        """
        given = [k for k in list(kwargs) + list(inputs or {}) if k in SOLVER_OPTIONS]
        # (a field or a slot named like a solve's own option, scope or config, is an input)
        own = set(attrs.fields_dict(type(self))) | set(self.slots_attributes()) if given else ()
        bad = sorted(k for k in given if k in ROOT_OPTIONS or k not in own)
        shadowed = [k for k in bad if k in own]
        if shadowed:
            raise IllegalArgument(
                f"{shadowed}: {type(self).__name__} has fields of these names, but every verb takes "
                "them as options of the solve: such a field cannot be an input"
            )
        if bad:
            raise IllegalArgument(f"eval does not solve: {bad} configure a solver, use solve()")
        return Problem(
            self, "eval", inputs, kwargs, revert=revert, carry=carry, sequence=sequence, lift=lift,
            observe=observe,
        )

    def solve(
        self, inputs=None, *, revert=False, carry=True, scope=None, config=None, sequence=None, lift=None,
        observe=None, **kwargs
    ) -> "Problem":
        """build the problem that solves the selection at each point of the input matrix, applies
        the answer and records a row. Call it to run it: ``s.solve()()``. The answer stays on the
        system (``revert=False``).

        :param inputs: the input matrix, ``{field: value | [values]}``; flat keywords work too
        :param revert: put back every field the run changed when it ends (default False)
        :param carry: each point starts from what the previous point left, its answer the next
            point's start (default True); else from the state the run started with
        :param scope: selection options as a dict (``combos``, ``slv_vars``, ``activate``, ...)
        :param config: a ``RunConfig`` (or dict) of optimizer settings (``method``/``tol``/``options``)
        :param sequence: override rows crossed innermost
        :param kwargs: inputs and selection options (``combos``, ``slv_vars``, ``add_vars``,
            ``only_*``, ``ign_*``, ``activate``, ``deactivate``, ``weights``, ``dxdt``,
            ``save_mode``, ``opt_fail``, ...)

        The problem can be named at the call, by path: ``vars="control.kp,control.ki"`` (the
        unknowns), ``obj="quality"`` with ``kind="min" | "max"`` (the objective), ``zeros="gap"``
        (equations: each path equal to zero). A problem named this way has only what is named,
        plus what a ``combos=`` given with it selects. A named unknown is the one declared on that
        field, with every bound declared on it; a field no declaration names is an unknown
        without bounds.

        Run inside another problem its default tolerance is ``NESTED_SOLVE_TOL``: the outer solver
        differentiates through this answer, and scipy's default stops an inner solve before a
        finite-difference step can move it.
        """
        if scope:
            assert isinstance(scope, dict), "scope must be a dict of selection options"
            kwargs = {**scope, **kwargs}
        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        if config is not None:
            kwargs["run_config"] = config
        return Problem(
            self, "solve", inputs, kwargs, revert=revert, carry=carry, sequence=sequence, lift=lift,
            observe=observe,
        )

    def search(self, inputs=None, *, config=None, **kwargs) -> "Problem":
        """build the problem that optimizes the selection globally (scipy differential evolution
        over the unknowns' bounds, polished locally); otherwise as `solve` (the answer stays by
        default). Call it to run it: ``s.search()()``.

        Every unknown needs a min and a max (``add_var_constraint``). ``config.options`` go to
        `scipy.optimize.differential_evolution` (``maxiter``, ``popsize``, ``seed``, ...).
        """
        from engforge.run_config import RunConfig

        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        cfg = RunConfig.from_dict(config)
        cfg = RunConfig(method="differential_evolution", tol=cfg.tol, options=cfg.options)
        problem = self.solve(inputs, config=cfg, **kwargs)
        problem.verb = "search"
        return problem

    def simulate(
        self,
        dt,
        endtime=None,
        inputs=None,
        *,
        time=None,
        revert=True,
        carry=False,
        run_solver=False,
        min_kw=None,
        sequence=None,
        lift=None,
        integrator=None,
        observe=None,
        **kwargs,
    ) -> "Problem":
        """build the problem that marches the integrated states from the time the system reads
        to ``endtime``, or for ``time`` (a duration), once per point of the input matrix, with a
        row at every ``dt`` and at the end. Call it to run it: ``s.simulate(dt, endtime)()``
        returns a `Result`: one Case per point, its rows the time series
        (``result.cases[i].dataframe``; ``result.dataframe`` is every point).

        Inputs work like `solve`: scalar values set the starting state, lists sweep (one transient
        per point), and the selection options (``combos``, ...) pick the integrators and solver
        declarations. ``run_solver=True`` solves the problem's unknowns at every rate evaluation.
        Run inside another problem (e.g. from a procedure) it is its own problem.

        :param revert: put back every field, and the time, when the run ends (default True);
            ``revert=False`` keeps the last transient's state and the time it ended at, so a second
            simulate continues from there (and a system it holds reads that time too)
        :param carry: each transient starts from the state and the time the previous one ended at
            (default False: each starts from the state and the time the run started at). With
            ``endtime=`` a carried sweep's second transient would start at that end time: give
            ``time=`` instead
        :param integrator: the scipy stepper to march with: None (RK45), a method name such as
            ``"Radau"`` or ``"BDF"`` (stiff), or a dict ``{"method", "rtol", "atol", "max_step"}``.
            An unknown method is refused here, when the problem is built
        """
        if (endtime is None) == (time is None):
            raise IllegalArgument(
                "simulate takes the end time (endtime=) or the duration (time=): one of the two"
            )
        from engforge.problem_context import resolve_integrator

        resolve_integrator(integrator)  # reject an unknown stepper now, when the problem is built
        return Problem(
            self,
            "simulate",
            inputs,
            kwargs,
            revert=revert,
            carry=carry,
            sequence=sequence,
            lift=lift,
            observe=observe,
            args={"dt": dt, "endtime": endtime, "time": time, "integrator": integrator},
            dxdt=True,
            run_solver=run_solver,
            min_kw=min_kw,
        )

    def jacobian(self, of=None, wrt=None, step=None, **selection):
        """the Jacobian (`Problem.jacobian`) of the problem ``solve(**selection)`` builds: `of`
        against `wrt` at the system's state now, on an evaluation of its own. It changes nothing."""
        return self.solve(**selection).jacobian(of=of, wrt=wrt, step=step)

    def card(self, stance="pessimistic", nudges=True, **selection):
        """the card (`Problem.card`) of the problem ``solve(**selection)`` builds: ``print(
        system.card(combos="design"))``. It changes nothing."""
        return self.solve(**selection).card(stance=stance, nudges=nudges)

    def execute(self, **kw):
        """Solves the system's system of constraints and integrates transients if any exist. A point
        of a `solve` problem calls it.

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

                if pbx.fail_revert and not _out_of_budget(pbx, out["ans"]):
                    pbx.exit_and_revert()
                else:
                    pbx.exit_with_state()
            # close context

        # return output
        return out
