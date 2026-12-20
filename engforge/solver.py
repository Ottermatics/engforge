"""solver defines a SolverMixin for use by System.

Additionally the Solver attribute is defined to add complex behavior to a system as well as add constraints and transient integration.

### The verbs
A verb builds a `Problem` (engforge.problem) and runs nothing: ``pb = system.solve(...)``.
Calling the problem runs it and returns its `Result` (``system.solve(...)()``); ``with pb as p:``
opens it, runs the block once inside it and runs the points when the block is left.

- `eval(**inputs)`: per point, set the inputs, run signals and procedures, record a row. No solver.
- `solve(**inputs)`: per point, set the inputs, solve the selected unknowns, apply the answer, record
  a row.
- `search(**inputs)`: as `solve`, with differential evolution over the unknowns' bounds.
- `simulate(dt, endtime, **inputs)`: one transient per point (no `dt`: 100 equal intervals).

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
import math
import numbers
import uuid
import numpy
from contextlib import contextmanager
import copy
import datetime

from engforge.properties import *
from engforge.solveable import SolveableMixin
from engforge.system_reference import *
import pprint
import itertools, collections
import inspect

from engforge.solver_utils import *
from engforge.solver_utils import check_search_options
from engforge.problem.drivers import resolve_integrator
from engforge.problem.options import IllegalArgument, ROOT_OPTIONS, SOLVER_ONLY
from engforge.problem.problem import Problem
from engforge.attr_solver import Solver, SolverInstance
import sys


class SolverLog(LoggingMixin):
    pass


log = SolverLog()

#: options that select or configure a solver: `eval` does not solve and refuses them (the names are
#: kept with the problem's options: problem.options.SELECTION_OPTIONS, SOLVER_ONLY)
SOLVER_OPTIONS = SOLVER_ONLY


# add to any SolvableMixin to allow solver use from its namespace
class SolverMixin(SolveableMixin):
    """A base class inherited by solveable items providing the ability to solve itself"""

    # TODO: implement constraint equality solver as root

    # Verbs: eval, solve, search and simulate. Each builds a `Problem` and runs
    # nothing; the problem is called, stepped or opened. Run inside another problem (e.g. from a procedure)
    # it has its own selection and Result, and what it keeps belongs to the enclosing problem.
    def eval(
        self, inputs=None, *, revert=True, carry=True, sequence=None, lift=None, name=None, **kwargs
    ) -> "Problem":
        """build the problem that sets the inputs, runs the signals and procedures and records a
        row, once per point of the input matrix. No solver. Call it to run it: ``s.eval(x=1)()``.

        :param inputs: the input matrix, ``{field: value | [values]}``; flat keywords work too (the
            field ``name`` is given here: ``name=`` names the problem)
        :param revert: put back every field the run changed when it ends (default True)
        :param carry: each point starts from what the previous point left (default True); else from
            the state the run started with
        :param sequence: override rows crossed innermost
        :param name: names the problem where a problem's step runs it (a child laid out on it, or a
            problem its loop body runs): that problem's expressions read its values by this name
        :param kwargs: inputs, the selection (``combos``, ``ign_combos``, ``only_combos``,
            ``activate``, ``deactivate``: which signals and procedures are on).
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
            name=name,
        )

    def solve(
        self, inputs=None, *, revert=False, carry=True, scope=None, config=None, sequence=None, lift=None,
        name=None, **kwargs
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
        :param kwargs: inputs and selection options (``combos``, ``ign_combos``, ``only_combos``,
            ``slv_vars``, ``add_vars``, ``only_active``, ``activate``, ``deactivate``, ``weights``,
            ``dxdt``, ``opt_fail``, ...)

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
        from engforge.run_config import RunConfig

        if scope:
            assert isinstance(scope, dict), "scope must be a dict of selection options"
            kwargs = {**scope, **kwargs}
        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        if config is not None:
            RunConfig.from_dict(config)  # (its settings checked as it is built)
            kwargs["run_config"] = config
        if "min_kw" in kwargs and "min_kw" not in attrs.fields_dict(type(self)):
            raise IllegalArgument(
                f"min_kw={kwargs['min_kw']!r}: the optimizer of a solve or a search is set with config= "
                f"(config={{'method': ..., 'tol': ..., 'options': {{...}}}}); min_kw= sets the solves a "
                f"simulate makes at its rates (simulate(..., run_solver=True, min_kw=...))"
            )
        return Problem(
            self, "solve", inputs, kwargs, revert=revert, carry=carry, sequence=sequence, lift=lift,
            name=name,
        )

    def search(self, inputs=None, *, config=None, **kwargs) -> "Problem":
        """build the problem that optimizes the selection globally (scipy differential evolution
        over the unknowns' bounds, polished locally); otherwise as `solve` (the answer stays by
        default). Call it to run it: ``s.search()()``.

        Every unknown needs a min and a max (``add_var_constraint``). ``config.options`` go to
        `scipy.optimize.differential_evolution` (``maxiter``, ``popsize``, ``seed``, ...); its first
        population is given by the unknowns' paths, ``config={"options": {"init": {"x": [...],
        "y": [...]}}}`` (at least five points), and evaluated as given.
        """
        from engforge.run_config import RunConfig

        if config is None:
            config = kwargs.pop("run_config", None)  # the same settings by the problem's name
        cfg = RunConfig.from_dict(config)
        if cfg.method not in (None, "differential_evolution"):
            raise IllegalArgument(
                f"search(config={{'method': {cfg.method!r}}}): a search is scipy's differential evolution "
                f"over the unknowns' bounds; a method of scipy.optimize.minimize is a solve's: "
                f"solve(config={{'method': {cfg.method!r}}})"
            )
        check_search_options(cfg.options)  # (named as it is built)
        cfg = RunConfig(method="differential_evolution", tol=cfg.tol, options=cfg.options)
        problem = self.solve(inputs, config=cfg, **kwargs)
        problem.verb = "search"
        return problem

    def simulate(
        self,
        dt=None,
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
        name=None,
        **kwargs,
    ) -> "Problem":
        """build the problem that marches the integrated states from the time the system reads
        to ``endtime``, or for ``time`` (a duration), once per point of the input matrix, with a
        row at every ``dt`` and at the end (no ``dt``: the start and 100 equal intervals of the
        march, 101 rows). Call it to run it: ``s.simulate(dt, endtime)()``
        returns a `Result`: one Case per point, its rows the time series
        (``result.cases[i].dataframe``; ``result.dataframe`` is every point).

        Inputs work like `solve`: scalar values set the starting state, lists sweep (one transient
        per point), and the selection options (``combos``, ...) pick the integrators and solver
        declarations. ``run_solver=True`` solves the problem's unknowns at every rate evaluation.
        Run inside another problem (e.g. from a procedure) it is its own problem.

        :param dt: the output spacing (one positive time), and the ``dt`` the rate hooks of
            state-space components are handed. None (not given): the duration over 100
            (`OUTPUT_INTERVALS`). The values a transient ends with do not depend on it (the
            stepper's steps are its own, at most ``integrator={"max_step": ...}``, 0.01 by default)
            unless code at an output time (step code, a post signal or procedure) changes a field
            the rates read, or, within the solver's tolerance, with ``run_solver=True`` (each solve
            starts from the last one)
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
        if dt is not None and (isinstance(dt, bool) or not isinstance(dt, numbers.Real) or not (dt > 0 and math.isfinite(dt))):
            raise IllegalArgument(
                f"dt={dt!r}: dt is one positive time, the spacing of the output times (inputs sweep as "
                f"lists; a sweep of spacings is one simulate each: for dt in (...): "
                f"system.simulate(dt=dt, ...)())"
            )
        if "max_step_dt" in kwargs and "max_step_dt" not in attrs.fields_dict(type(self)):
            step = kwargs["max_step_dt"]
            raise IllegalArgument(
                f"max_step_dt={step!r}: the integrator's step limit is given as integrator={{'max_step': "
                f"{step!r}}} (with 'method', 'rtol', 'atol' as wanted; 0.01 by default)"
            )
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
            name=name,
            args={"dt": dt, "endtime": endtime, "time": time, "integrator": integrator},
            dxdt=True,
            run_solver=run_solver,
            min_kw=min_kw,
        )

    def jacobian(self, of=None, wrt=None, step=None, **selection):
        """the Jacobian (`Problem.jacobian`) of the problem ``solve(**selection)`` builds: `of`
        against `wrt` at the system's state now, on an evaluation of its own. It changes nothing."""
        ### FIXME: jacobean is only valid at one point? What does selection mean if its a iter map input (N-D)
        return self.solve(**selection).jacobian(of=of, wrt=wrt, step=step)
