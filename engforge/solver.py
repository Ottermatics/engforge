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
- `simulate(dt, duration, **inputs)`: one transient per point, a row every `dt` (no `dt`: 100 equal
  intervals; ``dt="adaptive"``: a row at each step the stepper's tolerances allow).

Every verb takes its inputs as keywords or ``inputs=`` (a dict of factors, or a list of dicts: the
rows), ``tags=`` (the selection), ``revert=`` (put back every field the run changed when it ends;
defaults: eval and simulate put back, solve and search keep), ``after=`` (start from the end state of
another problem's run), ``on_fail=`` (what a failure does), ``settle_tol=``, ``name=`` and ``lift=``.
Each point starts from the state the problem started at; a solve or a search starts its unknowns
from the previous point's answer.

### Every evaluation of a problem:
1. pre execute: apply the pre/both signals, then run the pre procedures (`@Solver.procedure`)
2. read the residuals / objectives the solver asked for
3. post execute (at the answer, before a row is recorded): apply the post/both signals, then run
   the post procedures
4. on exit the problem context reverts or keeps the state per its `revert` option
"""

from engforge.properties import *
from engforge.solveable import SolveableMixin
from engforge.system_reference import *

from engforge.solver_utils import *
from engforge.solver_utils import check_search_options
from engforge.problem.options import IllegalArgument
from engforge.problem.problem import Problem


class SolverLog(LoggingMixin):
    pass


log = SolverLog()


# add to any SolvableMixin to allow solver use from its namespace
class SolverMixin(SolveableMixin):
    """A base class inherited by solveable items providing the ability to solve itself"""

    # Verbs: eval, solve, search and simulate. Each builds a `Problem` and runs
    # nothing; the problem is called, stepped or opened. Run inside another problem (e.g. from a procedure)
    # it has its own selection and Result, and what it keeps belongs to the enclosing problem.
    def eval(self, inputs=None, **kwargs) -> "Problem":
        """build the problem that sets the inputs, runs the signals and procedures and records a
        row, once per point of the input matrix. No solver. Call it to run it: ``s.eval(x=1)()``.

        :param inputs: the input matrix, ``{field: value | [values]}``, or the rows, ``[{field:
            value}, ...]``; flat keywords work too (the field ``name`` is given here: ``name=``
            names the problem)
        :param kwargs: inputs, and the options every verb takes: ``tags=`` (which signals and
            procedures are on), ``revert=`` (put back every field the run changed when it ends;
            default True), ``after=``, ``on_fail=``, ``settle_tol=``, ``name=`` (names the problem
            where a problem's step runs it: that problem's expressions read its values by this
            name), ``lift=``. A solver option raises: use `solve`.
        """
        return Problem(self, "eval", inputs, kwargs)

    def solve(self, inputs=None, **kwargs) -> "Problem":
        """build the problem that solves the selection at each point of the input matrix, applies
        the answer and records a row. Call it to run it: ``s.solve()()``. The answer stays on the
        system (``revert=False``).

        :param inputs: the input matrix, ``{field: value | [values]}``, or the rows; flat keywords
            work too
        :param kwargs: inputs, the options every verb takes (``tags=``, ``revert=``, ``after=``,
            ``on_fail=``, ...), ``config=`` (the optimizer's settings: ``method``, ``tol``,
            ``options``, ``success_thresh``) and ``steady=`` (True: every state an unknown and every
            rate an equation equal to 0; a dict ``{state path: rate}`` holds those rates at the
            values given and the rest at 0)

        The problem can be named at the call, by path: ``vars="control.kp,control.ki"`` (the
        unknowns; a pattern names the declared unknowns it matches, and a dict ``{path: {"min":
        .., "max": ..}}`` bounds a field no declaration names), ``obj="quality"`` with
        ``kind="min" | "max"`` (the objective), ``zeros="gap"`` (equations: each path equal to
        zero). A problem named this way has only what is named, plus what a ``tags=`` given
        with it selects. A named unknown is the one declared on that field, with every bound
        declared on it; a field no declaration names is an unknown without bounds.

        Run inside another problem its default tolerance is ``NESTED_SOLVE_TOL``: the outer solver
        differentiates through this answer, and scipy's default stops an inner solve before a
        finite-difference step can move it.
        """
        return Problem(self, "solve", inputs, kwargs)

    def search(self, inputs=None, **kwargs) -> "Problem":
        """build the problem that optimizes the selection globally (scipy differential evolution
        over the unknowns' bounds, polished locally); otherwise as `solve` (the answer stays by
        default; no ``steady=``). Call it to run it: ``s.search()()``.

        Every unknown needs a min and a max, each a number (``Solver.declare_var("x", min=0.0, max=1.0)``
        or ``vars={"x": {"min": 0.0, "max": 1.0}}``). ``config["options"]`` go to
        `scipy.optimize.differential_evolution` (``maxiter``, ``popsize``, ``seed``, ...); its first
        population is given by the unknowns' paths, ``config={"options": {"init": {"x": [...],
        "y": [...]}}}`` (at least five points), and evaluated as given.
        """
        from engforge.run_config import RunConfig

        if "config" in kwargs:
            cfg = RunConfig.from_dict(kwargs["config"])
            if cfg.method not in (None, "differential_evolution"):
                raise IllegalArgument(
                    f"search(config={{'method': {cfg.method!r}}}): a search is scipy's differential evolution "
                    f"over the unknowns' bounds; a method of scipy.optimize.minimize is a solve's: "
                    f"solve(config={{'method': {cfg.method!r}}})"
                )
            check_search_options(cfg.options)  # (named as it is built)
        return Problem(self, "search", inputs, kwargs)

    def simulate(self, dt=None, duration=None, inputs=None, **kwargs) -> "Problem":
        """build the problem that marches the integrated states for ``duration`` from the time the
        system reads (or from the end of ``after=``), once per point of the input matrix, recording
        a row at each output time, which ``dt`` says. Call it to run it: ``s.simulate(dt,
        duration)()`` returns a `Result`: one Case per point, its rows the time series
        (``result.cases[i].dataframe``; ``result.dataframe`` is every point).

        Inputs work like `solve`: scalar values set the starting state, lists sweep (one transient
        per point, each from the state and the time the problem started at), and ``tags=`` picks
        the integrators and solver declarations. ``run_solver=True`` solves the problem's unknowns
        at every rate evaluation, with the settings ``config=`` gives. Run inside another problem
        (e.g. from a procedure) it is its own problem.

        :param dt: how the march advances. One positive time: a row every ``dt`` and at the end,
            the stepper's steps each at most 0.01 (`MAX_STEP_DT`), and the ``dt`` the rate hooks of
            state-space components are handed. None (not given): the same with the duration over
            100 (`OUTPUT_INTERVALS`), 101 rows. The values a transient ends with do not depend on
            either unless code at an output time (step code, a post signal or procedure) changes a
            field the rates read, or, within the solver's tolerance, with ``run_solver=True`` (each
            solve starts from the last one). ``"adaptive"``: the steps the stepper's tolerances
            allow (rtol 1e-6, atol 1e-9 unless ``integrator=`` gives others), each at most
            ``max_dt`` where it is given, and a row at the start and at each step the stepper
            accepts; code at an output time is refused (its rows come where the stepper puts them),
            and the rate hooks are handed the length of the step the march last accepted
        :param duration: how long the march runs, from where it starts
        :param kwargs: inputs, the options every verb takes (``revert=``: put back every field, and
            the time, when the run ends, default True; ``revert=False`` keeps the last transient's
            state and the time it ended at, so a second simulate continues from there),
            ``max_dt=`` (the longest step of ``dt="adaptive"``; refused with another dt),
            ``integrator=`` (the stepper's method and its tolerances: None (RK45), a method name
            such as ``"Radau"`` or ``"BDF"``, or a dict ``{"method", "rtol", "atol", ...}``; an
            unknown method or key is refused when the problem is built), ``run_solver=``,
            ``config=``
        """
        return Problem(self, "simulate", inputs, kwargs, args={"dt": dt, "duration": duration})

    def jacobian(self, of=None, wrt=None, step=None, **selection):
        """the Jacobian (`Problem.jacobian`) of the problem ``solve(**selection)`` builds: `of`
        against `wrt` at the system's state now, on an evaluation of its own. It changes nothing."""
        return self.solve(**selection).jacobian(of=of, wrt=wrt, step=step)
