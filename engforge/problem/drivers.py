"""The drivers: the loops that run a problem. A problem's points, one per point of its input matrix, each
in a block of its own (`_points`; a point of each verb: `_eval_point`, `_solve_point`, `_march`); the solve
of a point (`solve_min`: a root solver for a square set of equations, within the limits of its unknowns; a
gradient-free search for one unknown and a smooth objective; scipy's minimizer otherwise; the evaluator it
hands them; the answer, `handle_solution`); the march of a transient (`integrate`: scipy's stepper over the
state, the rates at each state, `integral_rate`; a row at each output time). The solve and the march are
functions of the run, the points of the problem."""

import collections
import math
import numbers
from collections.abc import Mapping
import threading

import numpy as np
import pandas as pd
import scipy.optimize as sciopt
from scipy.integrate import BDF, DOP853, LSODA, RK23, RK45, Radau

from engforge import configuration
from engforge.access import warn_user
from engforge.binding import declared
from engforge.expressions import STRATEGIES
from engforge.problem import checks, compiled, kernel, settle
from engforge.problem.checks import _marching_children
from engforge.limits import read, SIDES
from engforge.problem.compiled import Layout, _rate_plan
from engforge.problem.options import IllegalArgument, ProblemWarning, RunError
from engforge.problem.scope import Scope, _feasible
from engforge.problem.settle import _running_procedures
from engforge.problem.graph import graph
from engforge.results import Result
from engforge.solver_utils import handle_normalize, run_minimizer
from engforge.system_reference import Ref


#: scipy ODE steppers a march may use: simulate(integrator="Radau"), or a dict with "method"
_INTEGRATORS = {
    "RK45": RK45,
    "RK23": RK23,
    "DOP853": DOP853,
    "Radau": Radau,
    "BDF": BDF,
    "LSODA": LSODA,
}


#: stepper options a dict integrator may carry besides "method": the method's tolerances and options
#: (how long a step may be is the march's, `march_stepper`); scipy's OdeSolver only WARNS on an
#: unknown kwarg, so a typo like "rtl" is rejected here (at build) instead of silently using a default
_STEPPER_OPTS = frozenset(
    {
        "rtol",
        "atol",
        "first_step",
        "min_step",
        "jac",
        "jac_sparsity",
        "vectorized",
        "lband",
        "uband",
    }
)


#: ``simulate(dt="adaptive")``: the march steps by its stepper's tolerances, a row at each step it accepts
ADAPTIVE = "adaptive"

#: the tolerances of a march given ``dt="adaptive"``, where its integrator gives none
ADAPTIVE_TOL = {"rtol": 1e-6, "atol": 1e-9}


def is_adaptive(dt) -> bool:
    """`dt` is ``"adaptive"``: the march steps by its stepper's tolerances"""
    return isinstance(dt, str) and dt == ADAPTIVE


def _spells_adaptive(value) -> bool:
    """`value` is the word ``"adaptive"`` in any case, with or without spaces around it: given where
    it is not the dt of a march, it is refused naming ``dt="adaptive"``"""
    return isinstance(value, str) and value.strip().lower() == ADAPTIVE


def _shown_time(value) -> str:
    """`value` as a call that works writes it: its repr where it is one positive, finite time, else
    ``...``"""
    return repr(value) if _a_time(value) else "..."


def resolve_integrator(integrator=None):
    """the scipy stepper class and the options of its method for a march: `integrator` is None
    (RK45), a method name, or a dict ``{"method": ..., "rtol": ..., "atol": ..., ...}`` of the method's
    tolerances and options (`_STEPPER_OPTS`). How the march advances is its `dt` and `max_dt`
    (`march_stepper`): ``"adaptive"`` (in any case) is refused naming ``dt="adaptive"``, a
    ``"max_step"`` or ``"max_dt"`` key naming ``max_dt=``, a ``"dt"`` key naming simulate's ``dt=``.
    Raises `IllegalArgument` on an unknown method or option, so `simulate` refuses it when the
    problem is built rather than at the first step of the march."""
    opts = {}
    method = "RK45"
    if integrator is None:
        method = "RK45"
    elif isinstance(integrator, str):
        method = integrator
    elif isinstance(integrator, Mapping):
        opts = dict(integrator)
        method = opts.pop("method", "RK45")
        limit = next((key for key in ("max_step", "max_dt") if key in opts), None)
        if limit is not None:
            raise IllegalArgument(
                f"integrator={integrator!r}: integrator= is the stepper's method and its tolerances; "
                f"the longest step is max_dt=, one positive time, of a march stepped by its tolerances: "
                f'system.simulate(dt="adaptive", duration=..., max_dt={_shown_time(opts[limit])}) (a '
                f"march given a float dt, or none, steps at most {MAX_STEP_DT})"
            )
        if "dt" in opts:
            raise IllegalArgument(
                f"integrator={integrator!r}: integrator= is the stepper's method and its tolerances; how "
                f"a march advances is its dt: system.simulate(dt={_shown_time(opts['dt'])}, duration=...), a "
                f'row every dt, or system.simulate(dt="adaptive", duration=...), a row at each step the '
                f"tolerances allow"
            )
        bad = set(opts) - _STEPPER_OPTS
        if bad:
            raise IllegalArgument(
                f"integrator options {sorted(bad)} are not stepper options; use any of "
                f"{', '.join(sorted(_STEPPER_OPTS))} (with 'method')"
            )
    else:
        raise IllegalArgument(
            f"integrator= takes a method name or a dict of stepper options, got {integrator!r}"
        )
    if _spells_adaptive(method):
        raise IllegalArgument(
            f"integrator={integrator!r}: integrator= is the stepper's method and its tolerances; a march "
            f'stepped by its tolerances, a row at each step, is dt="adaptive": '
            f'system.simulate(dt="adaptive", duration=...)'
        )
    try:
        cls = _INTEGRATORS[method]
    except (KeyError, TypeError):
        raise IllegalArgument(
            f"unknown integrator {method!r}: choose one of {', '.join(_INTEGRATORS)} "
            f"(or a dict with 'method')"
        ) from None
    return cls, opts


def march_stepper(dt=None, integrator=None, max_dt=None):
    """the scipy stepper class of a march and its options: the method and its tolerances, which
    `integrator` gives (`resolve_integrator`), and how long a step may be, which `dt` says. Given a float
    dt, or none, each step is at most `MAX_STEP_DT`; given ``dt="adaptive"``, the steps are as long as
    the tolerances allow (`ADAPTIVE_TOL` where the integrator gives none), each at most `max_dt` where
    it is given."""
    cls, opts = resolve_integrator(integrator)
    if not is_adaptive(dt):
        return cls, {"max_step": MAX_STEP_DT, **opts}
    opts = {**ADAPTIVE_TOL, **opts}
    if max_dt is not None:
        opts["max_step"] = max_dt
    return cls, opts


#: the optimizer's settings of the solves a transient makes at its rates (``run_solver=True``), where
#: its equations are not solved as a root; the problem's ``config=`` goes before them
STEP_SOLVE_DEFAULTS = {"tol": 1e-10, "method": "SLSQP", "options": {"maxiter": 10000}}


#: a root whose worst residual is below this is accepted as solved even if the least-squares status
#: flag is not "success" (MINPACK can report no-progress while sitting on a linear system's root);
#: a larger residual means it did not converge and the minimizer fallback runs.
ROOT_ACCEPT = 1e-7


#: of the residuals' differences at a steady state (scaled by equation and by unknown), a direction
#: seen this much less than the one seen most is one the rates do not fix: its differences are round-off
FREE_DIRECTION = 1e-6


#: default tolerance of a solve that runs inside another problem (see `Problem.__enter__`); tighter
#: (1e-12) makes SLSQP stall near the root on the residual-sum objective
NESTED_SOLVE_TOL = 1e-10


def _out_of_budget(problem, answer) -> bool:
    """a search that used up its iterations or evaluations without converging. Its best point is
    kept (reported as not converged): it is the best of everything the search tried, unlike the
    last iterate of a solve that failed. Not when that point breaks a limit."""
    config = getattr(problem.root, "_run_config", None)
    return (
        getattr(config, "method", None) == "differential_evolution"
        and answer is not None
        and not answer.success
        and not getattr(answer, "maxcv", 0.0) > 0
    )


#: a transient given no output spacing (simulate without dt) records its start and this many equal
#: intervals of its march: its dt is its duration over this
OUTPUT_INTERVALS = 100


def output_times(start, end, dt) -> np.ndarray:
    """the times a transient records a row at: every `dt` from `start` before `end`, and `end`
    (a time within round-off of `end` is `end`)"""
    n = int(np.floor((end - start) / dt + 1e-9))
    times = start + dt * np.arange(n + 1)
    times = times[times < end - 1e-9 * dt]
    return np.append(times, end)


def _within(x, lo, hi):
    """x within [lo, hi] (a None bound is none)"""
    if lo is not None and x < lo:
        return lo
    if hi is not None and x > hi:
        return hi
    return x


def is_nested() -> bool:
    """True when a problem started now runs inside another: a problem is active, or a procedure is
    running (a problem runs its procedures before it becomes the active one)."""
    return bool(graph.active) or bool(_running_procedures)


#: the longest step of the stepper of a march given a float dt, or none
MAX_STEP_DT = 0.01


def _a_time(value) -> bool:
    """`value` is one positive, finite time"""
    return (
        not isinstance(value, bool) and isinstance(value, numbers.Real) and value > 0 and math.isfinite(value)
    )


def check_march(args):
    """a simulate's ``dt``, ``duration``, ``max_dt`` and ``integrator`` (`args`), refused when the
    problem is built: the duration is a positive, finite time; dt one such time, ``"adaptive"`` or
    None; max_dt one such time, given with ``dt="adaptive"`` only; the stepper one
    `resolve_integrator` knows"""
    dt, duration, max_dt = args.get("dt"), args.get("duration"), args.get("max_dt")
    if duration is None:
        raise IllegalArgument(
            "simulate takes the duration of its march: simulate(dt, duration) or "
            "simulate(dt=..., duration=...)"
        )
    if not _a_time(duration):
        if _spells_adaptive(duration):
            raise IllegalArgument(
                f'duration={duration!r}: "adaptive" is a dt, and dt comes first: system.simulate("adaptive", '
                f'{_shown_time(dt) if dt is not None else "duration"}) or system.simulate(dt="adaptive", '
                f"duration=...)"
            )
        raise IllegalArgument(
            f"duration={duration!r}: the duration is one positive, finite time: a transient runs forward"
        )
    if dt is not None and not is_adaptive(dt) and not _a_time(dt):
        raise IllegalArgument(
            f'dt={dt!r}: dt is one positive time, the spacing of the output times, or "adaptive", a row '
            f"at each step the stepper's tolerances allow (inputs sweep as lists; a sweep of spacings "
            f"is one simulate each: for dt in (...): system.simulate(dt, duration)())"
        )
    if max_dt is not None and not is_adaptive(dt):
        given = "no dt" if dt is None else f"dt={dt!r}"
        raise IllegalArgument(
            f"max_dt={max_dt!r} is the longest step of a march stepped by its tolerances, one positive "
            f'time: system.simulate(dt="adaptive", duration=..., max_dt={_shown_time(max_dt)}). Given '
            f"{given}, a march records a row every dt (the duration over {OUTPUT_INTERVALS} without "
            f"one), each step at most {MAX_STEP_DT}"
        )
    if max_dt is not None and not _a_time(max_dt):
        raise IllegalArgument(
            f"max_dt={max_dt!r}: max_dt is one positive time, the longest step of the march (without it "
            f'the steps of dt="adaptive" have no limit)'
        )
    resolve_integrator(args.get("integrator"))


def check_states(problem):
    """a simulate whose system can hold nothing to integrate, refused when the problem is built: no
    object its system holds declares an integrator or has a state-space state, no slot it holds is
    empty (what fills it may), and no input gives a component or a value over time (a `Trace`: a
    rate given at the call)"""
    from engforge.trace import Trace

    system = problem.system
    for _, comp in graph.walk(system, members=True, empty=True):
        if comp is None or graph.schema(type(comp)).integrators or getattr(comp, "dynamic_state_vars", None):
            return
    given = [problem._inputs_of(problem._given), *(problem._sequence or ())]
    values = [v for row in given for v in row.values()]
    while values:
        value = values.pop()
        if isinstance(value, (list, tuple)):
            values.extend(value)
        elif isinstance(value, (configuration.Configuration, Trace)):
            return
    raise IllegalArgument(
        f"{type(system).__name__}.simulate: nothing to integrate: {system.identity} holds no integrated "
        f"state (an integrator, Time.integrate(...), or a state-space component's state), and no "
        f"input gives one"
    )


def integrate(run, duration=None, dt=None, integrator=None, max_dt=None):
    """march the problem's states for `duration` from the time its system reads (`graph.clock`: the
    transient marching it, else where the last transient that kept it left it, else where the
    problem it starts after ended), with scipy's stepper (RK45 unless `integrator` names another:
    `march_stepper`), and record a row at each output time. `dt` says how the march advances: a
    float, a row every `dt` from the start and at the end, each step at most `MAX_STEP_DT`
    (`_rows_every_dt`); None, the same with `dt` the duration over `OUTPUT_INTERVALS`;
    ``"adaptive"``, the steps the stepper's tolerances allow, each at most `max_dt` where it is given,
    and a row at the start and at each step it accepts (`_rows_at_steps`). An output time is a step of
    the transient (`_record_at`). A rate evaluation records nothing. Given no dt or ``"adaptive"``,
    code at the output times that the point's inputs or its pre phase put in is refused before a row,
    and code a signal or a pre procedure puts in during the march where it does (`checks._check_dt`).
    The system is left at the end time, and the end time is kept for what the transient marched
    (`graph.keep_time`): the problem around the march keeps it or puts it back with the fields.

    The stepper stops at each time of a table the problem's signals and integrators read (`_stops`:
    a `trace.Trace` a point gives) and goes on from there with a new one (`_bound`), so a step never
    spans a corner or a jump of a table; `Scope._segment` is the time the stepper started from. A
    state is held within its limits (`_at_time`, `integral_rate`).

    :param dt: a float, the output spacing, handed to the rate hooks too; None, the duration over
        `OUTPUT_INTERVALS` (100); or ``"adaptive"``
    :param integrator: the stepper's method and its tolerances: None (RK45), a method name
        (``"Radau"``, ``"BDF"``, ...) or a dict ``{"method", "rtol", "atol", ...}``
        (`resolve_integrator`)
    :param max_dt: the longest step of a march given ``dt="adaptive"`` (None: no limit)
    """
    sesh = run.root
    system = sesh.system

    # the signals and procedures go first (they may fill a slot): only then is it known what is
    # integrated
    compiled.compile(sesh)
    compiled._check_signal_writes(sesh, states=True)  # no signal overwrites a state
    # a transient marches one axis (Time, or a scalar axis such as years): its integrators may
    # not span more than one, or one march would have two clocks
    march_axes = {
        inst.class_attr.axis
        for inst in sesh.plan.integrators.values()
        if getattr(inst.class_attr, "axis", None) is not None
    }
    if len(march_axes) > 1:
        names = ", ".join(sorted(repr(a.name) for a in march_axes))
        raise IllegalArgument(
            f"a transient marches one axis; its integrators span {names}. Give each axis its "
            f"own simulate (one march per axis)."
        )
    settle.pre_execute(run)
    if sesh._problem is not None:
        # what runs at its output times, now the point's inputs and its pre phase put in what they
        # put in: code there is refused before a row (`checks._check_dt`)
        checks._check_dt(sesh._problem, sesh)
    sesh.update_dynamics()  # this transient's matrices, from its own parameters

    intl_refs = sesh.plan.integrator_var_refs  # order forms problem basis
    sesh.plan.prv_ingtegral_refs = intl_refs  # for rate function
    if run.log_level < 15:
        run.info(f"simulating {system},{sesh}| int:{intl_refs}")
    if not intl_refs:
        raise IllegalArgument(
            f"{type(system).__name__}.simulate: nothing to integrate: {system.identity} holds no "
            f"integrated state the problem asks for (tags={str(sesh.selection)!r})"
        )

    X0 = np.array([v.value(v.comp, sesh) for v in intl_refs.values()], dtype=float)
    sesh.plan._state_layout = Layout(intl_refs)  # the integrator's state vector

    # the clock: that of a transient marching the system, else the time it was left at
    start = float(graph.time(system))
    adaptive = is_adaptive(dt)
    if not adaptive and dt is not None and not (dt > 0 and math.isfinite(dt)):
        raise IllegalArgument(f"dt={dt}: the output spacing is a positive, finite time")
    if not (float(duration) > 0 and math.isfinite(float(duration))):
        raise IllegalArgument(
            f"the duration duration={duration} is not a positive, finite time: a transient runs forward"
        )
    end = start + float(duration)
    if dt is None:  # no output spacing given: the duration in equal intervals
        dt = float(duration) / OUTPUT_INTERVALS
    sesh._time = sesh._last_time = sesh._march_start = start
    sesh._dt = 0
    stepper_cls, opts = march_stepper(dt, integrator, max_dt)

    # the unknowns a solve at each rate moves: the problem's, each once (`compiled._condensed_vars`)
    Xss = sesh.plan.Xref
    Yobj = sesh.final_objectives
    stops = _stops(sesh, start, end)  # (each a stepper's end)

    sesh._tr_changes = configuration.scope_open(sesh)
    reached, done = start, 0
    sesh._clocked = True  # what it marches reads the march's clock until it ends
    try:
        if adaptive:
            reached, done = _rows_at_steps(run, stepper_cls, opts, start, end, X0, stops, Xss, Yobj)
        else:
            outputs = output_times(start, end, dt)
            reached, done = _rows_every_dt(run, stepper_cls, opts, start, end, X0, stops, Xss, Yobj, outputs, dt)
    except BaseException:
        # the state a failure leaves (kept, or put back by the point) is at the march's clock
        reached = sesh._time
        raise
    finally:
        configuration.scope_close(sesh._tr_changes)
        sesh._tr_changes = None  # closed: what it logged goes with it
        # what it marched is at `reached` now: kept with the state, or put back with it
        sesh._clocked = False
        sesh._segment = None
        graph.keep_time(sesh, reached)
    if run.log_level < 15:
        run.info(f"transient done at t={reached} ({done} output times)")
    return reached


def _rows_every_dt(run, stepper_cls, opts, start, end, X0, stops, Xss, Yobj, outputs, dt) -> tuple:
    """the march of a float dt, or none: the stepper's steps (each at most `MAX_STEP_DT`, `opts`),
    and a row at each output time (`outputs`, every `dt`), read off the dense output of the step that
    reaches it (as solve_ivp reads its t_eval). A step that changes a field (its step code, a child,
    the loop body), and a post phase that changes a field the rates read (`_record_at`), restart the
    stepper from the state the output time leaves. Returns (the time it reached, the output times it
    recorded)."""
    sesh = run.root
    reached, done = start, 0
    built = sesh.plan._structure_seen  # the structure its states and rates were read from
    rate = lambda t, x: integral_rate(sesh, t, x, dt, Xss, Yobj)
    sesh._segment = start
    stepper = stepper_cls(rate, start, X0, _bound(stops, start, end), **opts)
    last = None
    while stepper.status == "running":
        message = stepper.step()
        if stepper.status == "failed":
            run.warning(f"the transient stopped at t={stepper.t}: {message}")
            if last is not None:  # the system goes back to the last output time
                _at_time(sesh, reached, last, dt, Xss, Yobj)
            break
        # the output times this step reached, read off its dense output (as solve_ivp
        # reads its t_eval): one row each
        upto = int(np.searchsorted(outputs, stepper.t, side="right"))
        if upto > done:
            at = outputs[done:upto]
            states = stepper.dense_output()(at)
            for i, t_out in enumerate(at):
                wrote = _record_at(sesh, t_out, states[:, i], dt, Xss, Yobj)
                reached, last, done = float(t_out), states[:, i], done + 1
                if sesh._stop is not None:  # (proc.stop(): the march ends at this output time)
                    if done < len(outputs):
                        sesh._cut = True  # (it ended before its end)
                    break
                if wrote and done < len(outputs):
                    # the step changed what the rates read: the march goes on from the
                    # state it left (this stepper's later output times are dropped)
                    compiled.compile(sesh)
                    if sesh.plan._structure_seen != built:
                        # it changed what is held: the states and rates of what is held
                        # now are marched (and the unknowns solved at each rate)
                        built = sesh.plan._structure_seen
                        intl_refs = sesh.plan.integrator_var_refs
                        sesh.plan.prv_ingtegral_refs = intl_refs
                        sesh.plan._state_layout = Layout(intl_refs)
                        Xss, Yobj = sesh.plan.Xref, sesh.final_objectives
                    last = np.array(sesh.plan._state_layout.gather(), dtype=float)
                    sesh._segment = reached
                    stepper = stepper_cls(rate, reached, last, _bound(stops, reached, end), **opts)
                    break
        if sesh._stop is not None:
            break
        if stepper.status == "finished" and stepper.t < end:
            # a table's time: the march goes on from there with a new stepper
            sesh._segment = stepper.t
            stepper = stepper_cls(rate, stepper.t, stepper.y, _bound(stops, stepper.t, end), **opts)
    return reached, done


def _rows_at_steps(run, stepper_cls, opts, start, end, X0, stops, Xss, Yobj) -> tuple:
    """the march of ``dt="adaptive"``: the steps the stepper's tolerances allow (`opts`), and a row at
    the start and at each step it accepts, the last at `end`. A table's time ends a stepper's steps
    (`stops`), so a row is there too, and a new stepper goes on from it. What runs at a row runs at
    every rate evaluation too (code that runs at the output times alone is refused for such a march:
    `checks._check_dt`), so a row restarts no stepper. A state-space part's hooks are handed the
    length of the step the march last accepted: at a row, the step that ends there; while the
    stepper tries a step, the step before it (0 during the first). Returns (the time it reached, the
    rows it recorded)."""
    sesh = run.root
    accepted = [0.0]  # the length of the step the march last accepted: the dt the rate hooks are handed
    rate = lambda t, x: integral_rate(sesh, t, x, accepted[0], Xss, Yobj)
    sesh._segment = start
    stepper = stepper_cls(rate, start, X0, _bound(stops, start, end), **opts)
    _record_at(sesh, start, X0, accepted[0], Xss, Yobj)
    reached, last, done = start, X0, 1
    while stepper.status == "running":
        message = stepper.step()
        if stepper.status == "failed":
            run.warning(f"the transient stopped at t={stepper.t}: {message}")
            _at_time(sesh, reached, last, accepted[0], Xss, Yobj)  # (back to its last row's state)
            break
        accepted[0] = float(stepper.t - stepper.t_old)
        reached, last = float(stepper.t), np.array(stepper.y, dtype=float)
        _record_at(sesh, reached, last, accepted[0], Xss, Yobj)
        done += 1
        if stepper.status == "finished" and reached < end:
            # a table's time: the march goes on from there with a new stepper
            sesh._segment = reached
            stepper = stepper_cls(rate, reached, last, _bound(stops, reached, end), **opts)
    return reached, done


def _at_time(run, t, x, dt, Xss=None, Yobj=None):
    """the system at time `t` and state `x`: the clock set, the system brought to the state
    (`bring_to`: a second pass checks that the first left nothing to move; kept, in the march's
    log), each state written within its limits (`_held`: one read off the system is read where the
    state brings it), then the unknowns of this state solved (`run_solver`). Returns the limits it
    held them within."""
    sesh = run.root
    intl_refs = sesh.plan.prv_ingtegral_refs  # (kept by `integrate`)
    layout = getattr(sesh.plan, "_state_layout", None)
    if layout is None or layout.names != tuple(intl_refs):
        layout = sesh.plan._state_layout = Layout(intl_refs)  # a rate asked for outside integrate

    seen = sesh.plan._structure_seen
    run.set_time(t, dt)
    limited = _laid_rates(sesh, intl_refs)[5]
    there = any(not isinstance(v, (int, float)) for _, *both in limited for one in both for v in one)
    if there:
        with kernel.bring_to(sesh, x, layout, "integrator"):
            pass
    held = _held(sesh, limited)
    within = x
    if held:
        within = np.array(x, dtype=float)
        for i, lo, hi in held:
            within[i] = _within(within[i], lo, hi)
    if not there or any(a != b for a, b in zip(within, x)):
        with kernel.bring_to(sesh, within, layout, "integrator"):
            pass  # kept: handed to the march's log
    compiled.compile(sesh)
    if sesh.plan._structure_seen != seen:
        if [r.address for r in sesh.plan.integrator_var_refs.values()] != [r.address for r in layout.refs]:
            raise IllegalArgument(
                f"a signal or a pre procedure changed what {sesh.system.identity} holds during a "
                f"march (at t={t}): they run at every rate evaluation, and the march integrates "
                f"the states it started with. What is held changes at an output time, from step "
                f"code (@Solver.procedure(mode='each')): the march goes on from there"
            )
        if sesh._problem is not None:  # (code at its output times a signal or a pre procedure put in)
            checks._check_dt(sesh._problem, sesh)
    if sesh.dynamics_updated:
        sesh.update_dynamics()

    # the unknowns of this state are solved before the rates read them
    if run.run_solver and Xss and Yobj and run.solveable:
        ss_out = solve_min(sesh, Xss, Yobj, post=False, steps=False, defaults=STEP_SOLVE_DEFAULTS)
        if ss_out["ans"].success:
            if run.log_level <= 9:
                run.info(f'exiting solver {t} {ss_out["Xans"]} {ss_out["Xstart"]}')
        else:
            run.warning(
                f'solver failed to converge {ss_out["ans"].message} {ss_out["Xans"]} {ss_out["Xstart"]}'
            )
            if sesh.fail_revert:
                # go on integrating from the unknowns this step started with (kept)
                with kernel.bring_to(sesh, ss_out["Xstart"].values(), Layout(Xss), "solver"):
                    pass
    return held


def _laid_rates(run, intl_refs) -> tuple:
    """the march's rates laid out for the build and the states `intl_refs` (`compiled._rate_plan`),
    kept on the plan until either changes"""
    sesh = run.root
    plan = sesh.plan._rate_plan
    if plan is None or plan[0] is not intl_refs or plan[1] is not sesh.plan._sys_refs:
        plan = sesh.plan._rate_plan = _rate_plan(sesh, intl_refs)
    return plan


def _held(run, limited) -> list:
    """``[(position, min, max)]`` of each state with a limit, from its place among a march's rates
    (`limited`: `compiled._rate_plan`): the greatest min and the least max now (None: none)"""
    now = lambda limits: [read(one, run) for one in limits]
    return [(i, max(now(lows), default=None), min(now(highs), default=None)) for i, lows, highs in limited]


def integral_rate(run, t, x, dt, Xss=None, Yobj=None):
    """the rates of the integrated states at time `t` and state `x`, as the stepper asks for
    them: the system brought there (`_at_time`), then each integrator's rate and each dynamic
    component's derivative. A state at or past its min whose rate is negative, or at or past its max
    whose rate is positive, has rate 0 (its limits: `_held`). Records nothing: rows are recorded at the
    output times."""
    sesh = run.root
    intl_refs = sesh.plan.prv_ingtegral_refs
    if run.log_level < 10:
        run.info(f"sim_iter {t} {x}")

    held = _at_time(run, t, x, dt, Xss, Yobj)
    _, _, index, integrators, dynamic, _ = _laid_rates(sesh, intl_refs)
    rates = [np.nan] * len(index)

    # (mapping: the rates read and the outputs written here are the integrator's)
    mark = graph.push_mark("integrator", None, sesh.system) if graph.observing else None
    try:
        # ad hoc time integration
        for i, trdct in integrators:
            if run.log_level <= 10:
                run.info(f"updating {trdct.var}<-{trdct.rate}|{trdct.current_rate}")
            ref = trdct.rate_ref
            # (`current_rate`; a ref to a field or a property takes no arguments)
            rate = ref.value() if type(ref) is Ref and not ref.key_override else trdct.current_rate
            if i is not None:
                rates[i] = rate

        # dynamics
        for compnm, comp in dynamic:
            if not comp.dynamic_state_vars and not comp.dynamic_input_vars:
                continue  # nothing to do...

            Xds = np.array([r.value() for r in comp.Xt_ref.values()])
            Uds = np.array([r.value() for r in comp.Ut_ref.values()])
            # time updated in step
            dxdt = comp.step(t, dt, Xds, Uds, True)

            for i, (p, ref) in enumerate(comp.Xt_ref.items()):
                j = index.get((f"{compnm}." if compnm else "") + p)
                if j is not None:
                    rates[j] = dxdt[i]

        # a state at or past a limit does not go further
        for i, lo, hi in held:
            if (lo is not None and x[i] <= lo and rates[i] < 0) or (hi is not None and x[i] >= hi and rates[i] > 0):
                rates[i] = 0.0
    finally:
        if mark is not None:
            graph.pop_mark(mark)

    V_dxdt = np.array(rates)
    if any(np.isnan(V_dxdt)):
        out = dict(zip(intl_refs, rates))
        Xin = sesh.plan._state_layout.as_dict(x)
        configuration.scope_revert(getattr(sesh, "_tr_changes", None))
        sesh._time = sesh._last_time = getattr(sesh, "_march_start", sesh._time)  # with it
        nan = [name for name, rate in out.items() if rate != rate]
        raise RunError(
            f"the rates of the march went NaN at t={t}: {', '.join(repr(n) for n in nan)} at the "
            f"state {Xin} (rates {out})"
        )
    elif run.log_level <= 5:
        run.debug(f"rate {run._dt} {t:5.3f}| {x}<-{V_dxdt}")
    return V_dxdt


def _stops(run, start, end) -> list:
    """the times inside ``(start, end)`` where the march's stepper ends: the times of the tables the
    problem's signals and integrators read (a source that keeps its `trace.Trace`: `Trace.source`)"""
    plan = run.root.plan
    refs = [s.source for s in plan.signals.values()] + [i.rate_ref for i in plan.integrators.values()]
    found = set()
    for ref in refs:
        given = getattr(getattr(ref, "key", None), "trace", None)
        if given is not None:
            found.update(given.stops(start, end))
    return sorted(found)


def _bound(stops, t, end) -> float:
    """the end of the stepper that starts at `t`: the first table time after it (`stops`), else the
    march's end"""
    gap = 1e-12 * max(1.0, abs(t))
    return next((at for at in stops if at > t + gap), end)


def _record_at(run, t, x, dt, Xss=None, Yobj=None) -> bool:
    """the row of an output time: the system brought to time `t` and state `x`, its step (an
    output time is a step of the transient), then its post phase and its row. True when the
    step left a field changed, or the post phase a field the rates read (`_rates_read`): the march
    goes on from the state the output time left."""
    sesh = run.root
    kernel._begin_step(sesh)  # (an output time is a step of the march, to its row)
    held = False
    try:
        _at_time(run, t, x, dt, Xss, Yobj)
        wrote = kernel._step(sesh, final=True)
        kernel._check_pending(sesh)  # (an input a reverting child of the step put back, a rate reads)
        # a declared dynamic output is written by the rate function at an internal stage time (up to
        # a step ahead of t); recompute it from the recorded output-time state so a row's output
        # matches that row's state (the rate-evaluation value lagged it by up to one step)
        mark = graph.push_mark("integrator", None, run.root.system) if graph.observing else None
        try:
            for compnm, comp in sesh.plan.dynamic_comps.items():
                if getattr(comp, "dynamic_output_vars", None):
                    Xds = np.array([r.value() for r in comp.Xt_ref.values()])
                    Uds = np.array([r.value() for r in comp.Ut_ref.values()])
                    comp.step(t, dt, Xds, Uds, set_Y=True)
        finally:
            if mark is not None:
                graph.pop_mark(mark)
        # the post phase of this state, in a log of its own (`save_data` finds it run): what it leaves
        # changed that the rates read holds from this output time on
        post = configuration.scope_open(sesh)
        try:
            settle.post_execute(sesh)
            held = _rates_read(run, settle._changed(post))
        finally:
            configuration.scope_close(post)  # kept: the enclosing log's
        sesh.save_data()
    finally:
        kernel._end_step(sesh)
    return wrote or held


def _rates_read(run, changed) -> bool:
    """whether the march's rates read one of the fields `changed` (the addresses the post phase of an
    output time left changed): through the properties they name and the signals and procedures that
    feed them (`checks._watch`). Where that cannot be known (a rate the map cannot follow, a rate that
    is no property or field of its integrator's system, a dynamic component's derivative), they do"""
    if not changed:
        return False
    sesh = run.root
    owner = sesh._problem
    if owner is None or sesh.plan.dynamic_comps:
        return True
    if any(compiled.declared_at_call(sig) for sig in sesh.plan.signals.values()):
        return True  # (a signal declared at the call is no class's row: not followed here)
    for inst in (sesh.plan.integrators or {}).values():
        rate = getattr(getattr(inst, "class_attr", None), "rate", None)
        if not isinstance(rate, str) or "." in rate:
            return True
    watch = checks._watch(owner, sesh, marched=True)
    if watch is None or watch[1] is not None:
        return True
    return any(address in watch[0] for address in changed)


def solve_min(run, Xref=None, Yref=None, post=True, steps=True, defaults=None, **kw):
    """solve the selected problem from the current state: minimize the objectives over the
    unknowns under the problem's constraints, and leave the answer applied to the system.

    Every x the optimizer asks about is evaluated once: x is written, the system is brought up
    to date, the objective and every constraint are read, and the system is put back. The
    optimizer's objective and constraint functions all read from that one evaluation.

    :param Xref: the unknowns, name -> reference (default: the problem's)
    :param Yref: the objectives, name -> reference (default: the problem's)
    :param post: run the post phase at the answer before it is reported (a transient's rate
        evaluation runs its own, once, at its end)
    :param steps: every x evaluated and the answer are steps of the problem (`_step`): its step
        code and children run there, and the loop body of a problem being iterated (not in the
        solve of a transient's rate evaluation). The answer's step runs once, at the answer
        that is kept.
    :param defaults: the optimizer's settings where neither the call nor the problem's ``config=``
        gives them (a transient's rate evaluation gives its own). They choose no method for a set of
        equations solved as a root
    :param kw: optimizer arguments (method, tol, options, Xo, ...); ``guess``: a start for the
        unknowns it names (the previous point's answer), the others start where they are
    :return: a dictionary: Xstart, Ystart, Xans, Yobj, Ycon, success, ans
    """
    sesh = run.root
    # attaching child problems does not change graph.structure, so a cached compile
    # would skip and leave the lifted unknowns out of Xref — force the rebuild when any child
    # lifts an unknown into this solve
    kids = getattr(sesh, "_children", None) or getattr(run, "_children", None) or ()
    has_lift = any(getattr(c, "_lift_refs", None) for c in kids)
    compiled.compile(sesh, force=has_lift)  # the unknowns of the structure as it is now
    compiled._check_signal_writes(sesh)  # no signal overwrites what the solver sets
    if Xref is None:
        Xref = sesh.plan.Xref

    if Yref is None:
        Yref = sesh.final_objectives

    output = {
        "Xstart": Ref.refset_get(Xref, prob=sesh),
        "Ystart": None,  # read through the evaluation, as every candidate is
        "Xans": None,
        "success": None,
        "Yobj": None,
        "Ycon": None,
        "ans": None,
        "constraints": sesh.plan.constraints,
    }

    if len(Xref) == 0:
        # nothing moves: the solve evaluates, and its one step is the state as it is (as an
        # eval point's: its step code, children and a loop body run there)
        if steps:
            _warn_nothing_to_solve(run)
            kernel._begin_step(run)  # (to its row: `_solve_point`)
            kernel._step(run, final=True)
        output["Ystart"] = Ref.refset_get(Yref, prob=sesh)
        run.debug(f"no variables found for solver: {kw}")
        # None for `ans` will not trigger optimization failure
        return output

    # override constraints input
    kw.update(sesh.plan.constraints)

    # optimizer controls from the run config fill in unset defaults (an
    # explicit per-call kwarg still wins); empty config -> scipy defaults
    rc = getattr(sesh, "_run_config", None)
    if rc is not None:
        for ck, cv in rc.minimizer_kwargs().items():
            kw.setdefault(ck, cv)

    if len(kw["bounds"]) != len(Xref):
        raise ValueError(
            f"bounds {len(sesh.plan.constraints['bounds'])} != Xref {len(Xref)}"
        )

    if run.log_level < 10:
        run.debug(f"minimize {Xref} {Yref} {kw}")
    if run.log_level <= 15 and any(getattr(ref, "key", None) is _feasible for ref in Yref.values()):
        run.debug(f"no objective; solving for feasibility only: {list(Xref)}")

    layout = Layout(Xref)
    constraints = kw.pop("constraints")
    weights = handle_normalize(None, Xref, Yref)

    guess = kw.pop("guess", None)
    Xo = kw.pop("Xo", None)
    if Xo is None:
        Xo = layout.gather()
        if guess:  # (an unknown the previous point answered starts from that answer)
            Xo = [guess.get(name, x) for name, x in zip(layout.names, Xo)]
    elif isinstance(Xo, dict):
        Xo = [Xo[p] for p in layout.names]
    # the start is within the unknowns' bounds, as the optimizer puts it: its first step (the
    # start read) is one the optimizer asks about
    Xo = [_within(x, lo, hi) for x, (lo, hi) in zip(Xo, kw["bounds"])]
    output["Xstart"] = dict(zip(layout.names, Xo))  # the start the solve read

    start = list(Xo)
    # a square set of equations with no objective is a root-find, not a minimization — solve the
    # residual vector to zero, which reaches the root where SLSQP on the 1+r**2 objective stalls
    # (~1e-6). Where no root within the limits is found the minimizer tries.
    use_root = _use_root_solver(run, Xref, kw)
    use_nm = defaults is None and _use_objective_solver(run, Xref, constraints, kw)
    for option, value in (defaults or {}).items():
        kw.setdefault(option, value)
    stopped = False
    for attempt in (1, 2):
        evaluate = _evaluator(run, layout, Yref, weights, constraints, steps)
        sesh._evaluators = [evaluate]  # (and the root solver's: the points tried, for stop and flat)
        try:
            if output["Ystart"] is None:  # the start is a candidate: its evaluation is remembered
                output["Ystart"] = evaluate(np.asarray(Xo))[2]
            sesh._ans = None
            if use_root:
                sesh._ans = _run_root_solver(run, layout, Xo, steps, kw, evaluate)
            if sesh._ans is None or not getattr(sesh._ans, "success", False):
                if use_root and run.log_level < 20:
                    run.info("root did not converge; falling back to the minimizer")
                if use_nm:
                    # a single-unknown smooth objective, no constraints, default method — solved
                    # gradient-free (Nelder-Mead): a flat optimum is reached past the
                    # finite-difference gradient floor a gradient solver stalls on (the multipoint
                    # rotor). One unknown keeps it cheap and reliable.
                    sesh._ans = _run_objective_solver(evaluate, Xo, kw)
                else:
                    sesh._ans = run_minimizer(
                        lambda x, *a: evaluate(x)[0],
                        Xo,
                        layout.names,
                        constraints=[
                            {"type": con["type"], "fun": lambda x, *a, i=i: evaluate(x)[1][i]}
                            for i, con in enumerate(constraints)
                        ],
                        **kw,
                    )
        except StopRun:  # (proc.stop() at a candidate: no more candidates; its best is its answer)
            sesh._ans, stopped = _best_tried(sesh._evaluators), True
            sesh._cut = True  # (it ended before its end)
            if output["Ystart"] is None:
                output["Ystart"] = dict(evaluate.tried[0][1][2]) if evaluate.tried else {}
        one_pass = sesh._settled is not False  # how the evaluations were made
        # the answer goes on the system, brought up to date until settled, and is kept: it
        # belongs to the enclosing block now. Its step runs only when it is the answer kept (its step
        # is open from this write to its row: `_solve_point`)
        again = None
        if steps:
            kernel._begin_step(run)
        with kernel.bring_to(run, sesh._ans.x, layout, "solver"):
            if stopped:
                pass  # (its answer step runs below, at its best point: the loop body runs there once)
            elif attempt == 1 and one_pass and sesh._settled is False:
                # the answer needed more passes than the evaluations got: solve again from
                # it, now repeating passes at every evaluation
                again = layout.gather()
            elif attempt == 1 and one_pass and not sesh._ans.success:
                # the check made once per unknown can miss a read-ahead that shows only at
                # some x. Where the solver ended is where it would show: check the last x it
                # evaluated. If one is unsettled (that is reported) solve again from the start,
                # repeating passes at every evaluation; otherwise the failure is the model's
                if _read_ahead_at(run, layout, evaluate.recent):
                    again = start
            if again is None and steps:
                kernel._step(run, final=True)
        if again is None:
            break
        Xo = again
    output["ans"] = sesh._ans
    if not sesh._ans.success and not stopped:
        _say_at_limits(sesh, layout, sesh._ans)

    if post:
        settle.post_execute(run)  # once, at the answer that is kept
    handle_solution(sesh, sesh._ans, Xref, Yref, output)
    if steps and stopped and sesh._ans.get("all_nan"):
        _warn_all_nan(run, sesh._evaluators, Xref, Yref, sesh._ans)
    elif steps:  # (stopped or not: the points it tried)
        _warn_if_flat(run, sesh._evaluators, Xref, Yref)
    return output


class StopRun(BaseException):
    """`proc.stop()` at a candidate of a solve or a search: raised through the optimizer (past its
    own error handling: a BaseException), the solve tries no more candidates and answers at the
    best point it tried (its answer step, where the loop body runs once)"""


def _best_tried(evaluators):
    """the best point the solve's evaluations tried (`proc.stop()`), as an answer not converged
    (``stopped``): the feasible point of least objective (of least worst residual, where the solve
    roots its equations), else the point of least violation. A point whose limit is nan ranks after
    every point whose values are numbers, by the limits that are numbers and then its objective; a
    point whose objective or a residual is nan ranks after those, and of such points the first is kept.
    ``all_nan``: no point it tried gave numbers in everything; ``nan_in``: what gave nan at the answer
    (``"limits"``: the least objective of the points whose limits are not all known; ``"objective"``:
    every point's objective or a residual, the first point tried); ``nan_limits``: the indices of the
    constraints that gave nan at every point"""
    best, best_x, said = None, None, None
    always = None  # (the constraints nan at every point tried)
    for evaluate in evaluators:
        kinds = [c.get("type") for c in getattr(evaluate, "constraints", ())]
        for x, (objective, cons, ys) in getattr(evaluate, "tried", ()):
            values = [float(v) for v in cons]
            nan_at = {i for i, v in enumerate(values) if math.isnan(v)}
            always = nan_at if always is None else always & nan_at
            if objective is None:
                scores = [abs(float(v)) for v in ys.values()]
            else:
                scores = [float(objective)]
            if any(math.isnan(v) for v in scores):
                # (after every point whose objective is a number; of such points, the first is kept)
                key, values_at = (2, True, math.inf, math.inf), (math.nan, math.nan)
            else:
                violation = sum(
                    max(0.0, -v) if kind == "ineq" else abs(v)
                    for kind, v in zip(kinds, values)
                    if not math.isnan(v)
                )
                score = max(scores, default=0.0)
                key = (1 if nan_at else 0, violation > 1e-9, violation if violation > 1e-9 else 0.0, score)
                values_at = (score, math.nan if nan_at else key[2])
            if best is None or key < best:
                best, best_x, said = key, x, values_at
    if best_x is None:
        raise IllegalArgument("proc.stop() before the solve tried a point: nothing to answer with")
    nan_in = (None, "limits", "objective")[best[0]]
    if nan_in == "objective":
        message = "stopped by proc.stop(): every point it tried gave nan; the first point it tried"
    elif nan_in == "limits":
        message = "stopped by proc.stop(): every point it tried gave nan in a limit; the least objective of them"
    else:
        message = "stopped by proc.stop(): the best point it tried"
    return sciopt.OptimizeResult(
        x=np.asarray(best_x, dtype=float), fun=said[0], success=False, status=-1, maxcv=said[1],
        message=message, nit=0, stopped=True, all_nan=best[0] > 0, nan_in=nan_in,
        nan_limits=sorted(always or ()),
    )


def _warn_nothing_to_solve(run):
    """a solve or a search with no unknown: it evaluates, and that is a `ProblemWarning`, once a run, naming
    the unknowns its system declares. Not one whose call names none on purpose (``vars=""``), nor one
    whose unknowns a problem around it solves (`compiled._leave_unknowns_around` says so)"""
    sesh = run.root
    given = sesh._slv_kw.get("vars")
    if sesh._said_empty or sesh.plan._left_out or (given is not None and compiled._names_none(given)):
        return
    sesh._said_empty = True
    there = list(declared(sesh.system))
    tags = {d.path: d.tags for d in there if d.kind == "parts" and d.tags}
    missing = sesh.plan._sys_refs["missing"]

    def shown(d):
        """an unknown with why it is not there: its slot is empty, or the tags it is asked for by, its own
        and those of the slots it is in"""
        if d.path in missing:
            return f"{d.path} (its slot is empty)"
        own = [f"tag {', '.join(map(repr, d.tags))}"] if d.tags else []
        own += [f"{part}: tag {', '.join(map(repr, by))}" for part, by in tags.items() if d.path.startswith(f"{part}.")]
        return f"{d.path} ({'; '.join(own)})" if own else d.path

    unknowns = list(dict.fromkeys(shown(d) for d in there if d.kind == "unknowns"))
    if unknowns:
        more = f" and {len(unknowns) - 8} more" if len(unknowns) > 8 else ""
        why = (
            f"With tags={str(sesh.selection)!r} it has none of its system's unknowns, "
            f"{', '.join(unknowns[:8])}{more}: ask for one by its tag or its path (tags=), or name it (vars=)"
        )
    else:
        why = f"{type(sesh.system).__name__} declares no unknown (Solver.declare_var): name one with vars="
    warn_user(
        f"{sesh.system.identity}: the {sesh.verb or 'solve'} has nothing to solve, and evaluates. {why}. "
        f'vars="" says that it solves for nothing on purpose',
        ProblemWarning,
        sesh.__dict__.get("_place"),
    )


def _warn_all_nan(run, evaluators, Xref, Yref, answer):
    """a stopped solve none of whose points tried gave numbers in everything: where a limit gave nan
    at every one, it answers at the least objective of them, whether its limits are met not known;
    where the objective (or a residual) did, at the first point it tried, which is no better than the
    others. Warned once, naming what gave nan"""
    import warnings

    tried = max((len(getattr(e, "tried", ())) for e in evaluators), default=0)
    at = ", ".join(f"{n} = {v!r}" for n, v in zip(Xref, np.asarray(answer.x, dtype=float).tolist()))
    head = (
        f"{run.root.system.identity}: the {run.root.verb or 'solve'} of {', '.join(map(str, Xref))} was "
        f"stopped (proc.stop()) after {tried} points"
    )
    if answer.get("nan_in") == "limits":
        labels = getattr(run.root.plan, "_constraint_labels", None) or []
        limits = [labels[i] if i < len(labels) else f"limit {i}" for i in answer.get("nan_limits") or ()]
        what = f"its limits {', '.join(limits)}" if len(limits) > 1 else f"its limit {limits[0]}" if limits else "a limit"
        said = (
            f"{head}, and every one of them gave nan in {what}: it answers at the point of least objective "
            f"among them ({at}), not converged, whether its limits are met not known. Check where what "
            f"the limit reads is defined"
        )
    else:
        said = (
            f"{head}, and every one of them gave nan in its objective ({', '.join(Yref)}): no point is better "
            f"than another, so it answers at the first one it tried ({at}), not converged. Check where what "
            f"it reads is defined (the unknowns' bounds, its start)"
        )
    warnings.warn(said, RuntimeWarning, stacklevel=2)


def _warn_if_flat(run, evaluators, Xref, Yref):
    """a solve whose objective and constraints (residuals) took the same value, exactly, at every
    point it tried (two or more): what it reads did not change with its unknowns. Warned once per
    solve, stopped or not, naming what it reads"""
    import warnings

    tried = max((list(getattr(e, "tried", ())) for e in evaluators), key=len, default=[])
    xs = {t[0].tobytes() for t in tried}
    if len(xs) < 2:
        return
    first = tried[0][1]

    def same(a, b):
        try:
            if (a[0] is None) != (b[0] is None):
                return False
            if a[0] is not None and not np.array_equal(np.asarray(a[0]), np.asarray(b[0]), equal_nan=True):
                return False
            if not np.array_equal(np.asarray(a[1], dtype=float), np.asarray(b[1], dtype=float), equal_nan=True):
                return False
            return list(a[2]) == list(b[2]) and np.array_equal(
                np.asarray(list(a[2].values()), dtype=float),
                np.asarray(list(b[2].values()), dtype=float),
                equal_nan=True,
            )
        except (TypeError, ValueError):
            return False

    if all(same(first, t[1]) for t in tried[1:]):
        values = ", ".join(f"{k} = {v!r}" for k, v in first[2].items())
        warnings.warn(
            f"{run.root.system.identity}: the {run.root.verb or 'solve'} of {', '.join(map(str, Xref))} read one value at "
            f"every one of the {len(xs)} points it tried ({values}): what it reads ({', '.join(Yref)}) "
            f"did not change with its unknowns. Check that it reads what the step makes (a value put "
            f"back before it is read, a field the loop body does not write, a run's result by name)",
            RuntimeWarning,
            stacklevel=2,
        )


def _use_root_solver(run, Xref, kw) -> bool:
    """whether this solve is a square set of equations the engine solves as a root: no declared
    objective, as many equations as unknowns (the rates of a steady solve are equations), room between the
    bounds of each unknown, and no method or options asked for with ``config=``."""
    sesh = run.root
    if kw.get("method") is not None:
        return False
    if kw.get("options"):
        return False  # minimizer options (maxiter, ftol, …) were asked for: honor the minimizer
    if sesh.plan.problem_objs:
        return False  # a declared objective is minimized, not rooted
    if any(lo is not None and lo == hi for lo, hi in kw.get("bounds", ())):
        return False
    Yeq = sesh.problem_eq
    return bool(Yeq) and len(Yeq) == len(Xref)


class _Outside(Exception):
    """the root finder, which knows no bounds, asked for a point outside those of the unknowns"""


def _run_root_solver(run, layout, Xo, steps, kw, started):
    """solve the problem's equations as a root: ``scipy.optimize.root`` (hybr) drives the
    residual vector (the raw equation values, read through the same evaluation the minimizer
    uses — x is written, the system settled, the step run, every value read, and everything put
    back) to zero, from the problem's current state so it converges to the root near that start. The
    start itself is not evaluated again: `started` is the evaluation that read it.

    The model is asked for nothing outside the unknowns' bounds: where hybr would step out of them,
    ``scipy.optimize.least_squares`` (dogbox) takes over from the start, which keeps every point within
    and finds a root on a bound. A root that breaks another limit (an inequality) is none.

    The result's ``fun`` is reduced to the largest absolute residual (a scalar, as the answer
    handling and the success threshold expect). A residual below ``ROOT_ACCEPT`` is ACCEPTED as
    solved even when the status flag is not success — MINPACK hybrd reports "no progress" once a
    linear system's residual hits its roundoff floor, and that exact root must be used, not
    discarded for a redundant (and less accurate) minimizer fallback. Where limits leave it without a root it
    starts once more from where it ended (dogbox can stop short where an unknown has come to its bound),
    and then, in a steady solve, from there with each state at the limit its rate pushes it to: one whose
    rate is the same wherever it is rests at a limit alone, which its equation shows only from near. And
    where the rates do not fix every state (a body nothing holds rests at any place, and the root found may
    be far from the start) the answer is the steady state nearest the start (`_nearest_root`), warned of,
    naming the states. Returns None to fall back when the residual is genuinely not small.

    The engine's refusal at a candidate (`IllegalArgument`) raises at once: the minimizer would
    meet it again. Another error stops the root solve, is warned of, naming it, and the minimizer
    runs."""
    sesh = run.root
    eq_refs = sesh.problem_eq
    names = list(eq_refs)
    limits = [con for con in started.constraints if con["type"] == "ineq"]
    evaluate = _evaluator(run, layout, eq_refs, np.ones(len(names)), limits, steps, combined=False)
    first = started.seen.get(_x_key(Xo))
    if first is not None:
        read_as = {kind: [v for con, v in zip(started.constraints, first[1]) if con["type"] == kind] for kind in ("eq", "ineq")}
        evaluate.seen[_x_key(Xo)] = known = (None, tuple(read_as["ineq"]), dict(zip(names, read_as["eq"])))
        evaluate.tried.append((np.array(Xo, dtype=float), known))
    if getattr(sesh, "_evaluators", None) is not None:
        sesh._evaluators.append(evaluate)
    low = np.array([-np.inf if lo is None else lo for lo, _ in kw["bounds"]], dtype=float)
    high = np.array([np.inf if hi is None else hi for _, hi in kw["bounds"]], dtype=float)
    bounded = np.isfinite([low, high]).any()
    held = [ref.key for ref in eq_refs.values() if hasattr(ref.key, "within")]  # (states with limits, at rest)
    limited = bool(bounded or held)

    def residual(x):
        x = np.asarray(x, dtype=float)
        if bounded and ((x < low).any() or (x > high).any()):
            raise _Outside(f"{x.tolist()} is outside the bounds of the unknowns")
        ys = evaluate(x)[2]
        return np.array([float(ys[n]) for n in names], dtype=float)

    def root_from(start):
        start = np.asarray(start, dtype=float)
        try:
            res = sciopt.root(
                residual, start, method="hybr",
                options={"xtol": 1e-12},  # its default, ~1.5e-8, only reaches ~1e-8 residual
            )
        except _Outside:
            res = sciopt.least_squares(
                residual, start, bounds=(low, high), method="dogbox", x_scale="jac",
                xtol=1e-12, ftol=1e-15, gtol=1e-15, max_nfev=100,
            )
        fun = np.atleast_1d(np.asarray(res.fun, dtype=float)) if res.fun is not None else np.zeros(1)
        res.fun = float(np.max(np.abs(fun)))  # the worst residual, for the success threshold
        # trust the residual over the solver's status flag (hybr flags "no progress" while sitting
        # on the exact root of a linear system): a small residual is solved, and is used, not thrown.
        # Within limits it is the residual alone: far from a limit its equation is flat, and the flag
        # says converged where the steps are small beside x (dogbox's: at a least square, root or not)
        res.success = bool(res.fun < ROOT_ACCEPT or (res.success and not limited))
        if res.success and limits:
            res.success = all(value > -ROOT_ACCEPT for value in evaluate(np.asarray(res.x, dtype=float))[1])
        return res

    try:
        res = root_from(Xo)
        if not res.success and limited:
            res = root_from(res.x)
        if not res.success and held:
            res = root_from(_pushed_to_limits(run, layout, held, res.x))
    except IllegalArgument:
        raise  # (the engine refused: the minimizer would meet it again)
    except Exception as e:  # a system root cannot handle: fall back to the minimizer
        run.warning(f"root solve failed ({e!r}); falling back to the minimizer")
        return None
    if res.success and sesh.dynamic_rate_eq:
        free, nearest = _nearest_root(residual, res.x, Xo)
        if free:
            names = [layout.names[i] for i in free]
            at = "the answer is the steady state nearest the start"
            if nearest is None:
                at = "none was found near the start"
            run.warning(
                f"the steady state is not fixed: {', '.join(names)} can move{' together' * (len(names) > 1)} "
                f"and every rate stays as it is; {at}"
            )
            if nearest is None:
                return None
            res.x, res.fun = nearest
    return res


def _pushed_to_limits(run, layout, held, x):
    """the unknowns `x` of a steady solve with each state that has limits at the one its rate there pushes it
    to. `held`: the equations of those states (`scope._rate_within`)"""
    plan, out = run.root.plan, np.array(x, dtype=float)
    at = {compiled._quantity(plan, ref): i for i, ref in enumerate(layout.refs)}
    with kernel.bring_to(run, x, layout, "solver", revert=True):
        for equation in held:
            (state, lows, highs), rate = equation.within, equation.rate.value(equation.rate.comp, run)
            ends = [read(one, run) for one in (highs if rate > 0 else lows if rate < 0 else ())]
            if any(map(math.isfinite, ends)):
                i = at[compiled._quantity(plan, state)]
                out[i] = _within(min(ends) if rate > 0 else max(ends), *plan.constraints["bounds"][i])
    return out


def _nearest_root(residual, x, start) -> tuple:
    """``(free, nearest)`` of the equations at their root `x`: the positions of the unknowns they do not
    fix, those that move in a direction no residual sees, and the root nearest `start` along those
    directions, as ``(its x, its worst residual)`` (None: none is found there). Each unknown is moved
    alone, by the step an optimizer's differences take; what the residuals do is scaled by equation and
    by unknown, distances with it, and a direction seen less than `FREE_DIRECTION` of the one seen most
    is free. The root goes to the start along them, and back onto the equations by the same differences
    for as long as that brings it nearer. Nothing is free where a moved unknown has no residual (the
    model raises there, or gives nan)."""
    x, start = np.asarray(x, dtype=float), np.asarray(start, dtype=float)

    def at(point):
        try:
            return residual(point)
        except IllegalArgument:
            raise  # (the engine refused, as at any candidate)
        except Exception:
            return np.full(len(x), np.nan)

    here, steps = at(x), 1.5e-8 * np.maximum(1.0, np.abs(x))
    alone = np.eye(len(x)) * steps
    seen = np.column_stack([(at(x + step) - here) / step.sum() for step in alone])
    if not np.isfinite(seen).all():
        return [], None
    scale = lambda sizes: np.where(sizes > 0, sizes, 1.0)
    equations = scale(np.abs(seen).max(axis=1))
    unknowns = scale(np.abs(seen / equations[:, None]).max(axis=0))
    left, sizes, right = np.linalg.svd(seen / equations[:, None] / unknowns)
    held = sizes > FREE_DIRECTION * sizes[0]
    loose = right[~held]
    free = [i for i in range(len(x)) if (np.abs(loose[:, i]) > 0.1).any()]
    if not free:
        return [], None
    near, nearest = x + loose.T @ (loose @ (unknowns * (start - x))) / unknowns, None
    back = right[held].T / sizes[held] @ left[:, held].T
    for _ in range(20):
        off = at(near)
        worst = float(np.max(np.abs(off)))
        if not worst < (nearest[1] if nearest else np.inf):
            break
        nearest = near, worst
        near = near - back @ (off / equations) / unknowns
    return free, nearest if nearest and nearest[1] < ROOT_ACCEPT else None


def _say_at_limits(run, layout, answer):
    """add to the message of a solve that failed what the limits have to do with its answer, on the system now:
    each unknown at a bound, with the limit that is that bound, and each other limit that does not hold"""
    plan = run.root.plan
    said, held = [], plan.constraints
    for i, (name, x, ends) in enumerate(zip(layout.names, np.asarray(answer.x, dtype=float).tolist(), held["bounds"])):
        for k, end in enumerate(ends):
            if end is not None and abs(x - end) <= 1e-9 * max(1.0, abs(end)):
                by = f" ({plan._bounded_by[i, k]})" if (i, k) in plan._bounded_by else ""
                said.append(f"{name} is at its {SIDES[k]} {end:g}{by}")
    for con, name in zip(held["constraints"], held["info"]):
        past = -con["value"]() if con["type"] == "ineq" else 0.0
        if past > ROOT_ACCEPT:
            said.append(f"{name} is broken by {past:g}")
    if said:
        why = str(answer.get("message", "")).rstrip(". ")
        answer.message = f"{why}{'. ' * bool(why)}At the answer {', '.join(said)}."


def _use_objective_solver(run, Xref, constraints, kw) -> bool:
    """whether this solve is a single-unknown smooth optimization the engine solves gradient-free
    (Nelder-Mead): one unknown, no inequality/equality constraints, a real objective to
    minimize (declared, or named with ``obj=``), and no method or options asked for. Scoped to one
    unknown — there the gradient-free search is cheap and reliable."""
    sesh = run.root
    if kw.get("method") is not None or kw.get("options"):
        return False
    if len(Xref) != 1:
        return False
    if constraints:  # Nelder-Mead honors only bounds (by clipping), not constraints
        return False
    return bool(sesh.plan.problem_objs)


def _run_objective_solver(evaluate, Xo, kw):
    """minimize a single-unknown objective with gradient-free Nelder-Mead from the start. The
    finite-difference gradient of a gradient solver floors short of a flat optimum (the cubic of
    the multipoint rotor); the simplex reaches it. Bounds are honored by clipping x in the
    objective (no dependency on scipy's Nelder-Mead bound support), and a point the model cannot
    evaluate is a penalty so the simplex steps away from it instead of crashing the solve: an
    infinite value, worse than any the model gives (the simplex only compares values). A solve
    that does not converge names the first such error, and where (in the answer's ``message``).
    The engine's refusal (IllegalArgument: a loop that does not settle, an input a reverting child
    was given read at the answer) is no penalty: it stops the solve."""
    bounds = kw.get("bounds") or []
    los = np.array([-np.inf if lo is None else lo for lo, hi in bounds], dtype=float) if bounds else None
    his = np.array([np.inf if hi is None else hi for lo, hi in bounds], dtype=float) if bounds else None
    PENALTY = float("inf")
    raised = []  # (x, the error's repr) of each candidate the model raised at

    def obj(x):
        x = np.asarray(x, dtype=float)
        if los is not None:
            x = np.clip(x, los, his)
        try:
            return float(evaluate(x)[0])
        except IllegalArgument:
            raise  # (the engine refused: no penalty hides it)
        except Exception as error:
            raised.append((x.tolist(), repr(error)))  # (outside the model's domain: step away)
            return PENALTY

    x0 = np.asarray(Xo, dtype=float)
    if los is not None:
        x0 = np.clip(x0, los, his)
    budget = 400  # flat: plenty for one unknown, and a bound on the cost
    res = sciopt.minimize(
        obj, x0, method="Nelder-Mead",
        # converge on x (xatol); fatol tiny so a flat optimum does not stop it short, bounded by
        # maxfev (its default is only 200, too few to contract from the start). return_all keeps
        # the iterate trajectory so a budget-exhausted run can be told from a converged one
        options={"xatol": 1e-11, "fatol": 1e-18, "maxiter": budget, "maxfev": budget, "return_all": True},
    )
    if los is not None:
        res.x = np.clip(np.asarray(res.x, dtype=float), los, his)
    # trust the result over the status flag ONLY when the simplex converged in x: with fatol
    # below the objective's float-noise floor Nelder-Mead exhausts its budget on a flat optimum
    # and flags no-success even at the minimum. But a run that exhausted its budget while the
    # point was still MOVING (an unbounded objective with no finite optimum) must report failure,
    # not a meaningless x — so the override requires the last step to be small.
    converged_x = False
    allvecs = getattr(res, "allvecs", None)
    if allvecs is not None and len(allvecs) >= 2:
        last = np.asarray(allvecs[-1], dtype=float)
        step = float(np.max(np.abs(last - np.asarray(allvecs[-2], dtype=float))))
        converged_x = step <= 1e-6 * max(1.0, float(np.max(np.abs(last))))
    # and never at a penalty: a simplex that never left the points the model cannot evaluate
    res.success = bool((getattr(res, "success", False) or converged_x) and math.isfinite(float(res.fun)))
    if raised and not res.success:
        at, said = raised[0]
        res.message = (
            f"{res.message} The model raised at {len(raised)} of the points tried (each taken as a "
            f"penalty), first at x = {', '.join(repr(v) for v in at)}: {said}"
        )
    return res


def _read_ahead_at(run, layout, xs) -> bool:
    """after a failed solve: does one pass settle the system at the x it evaluated last? True
    when one does not (the check reports which fields moved)"""
    sesh = run.root
    for x in reversed(list(xs)):
        with kernel.bring_to(run, x, layout, "solver", revert=True):
            pass
        if sesh._settled is False:
            return True
    return False


def _x_key(x) -> bytes:
    """what an x is remembered by. Whole numbers as floats: the start given as [1] is the optimizer's [1.0]; a
    complex x (a complex-step derivative's) keeps its own"""
    x = np.asarray(x)
    return (x.astype(float) if x.dtype.kind in "biu" else x).tobytes()


def _evaluator(run, layout, Yref, weights, constraints, steps=True, combined=True):
    """``evaluate(x) -> (objective, constraint values, {objective name: value})`` for one solve.
    An x seen before in this solve is answered from memory. Otherwise x is written, the system
    is brought up to date, the step runs (`steps`: step code, children, a loop body), the
    objective and the constraints are read, and everything written is put back, so every
    evaluation starts from the state the solve started in. `evaluate.recent` holds the last
    few x evaluated.

    The objective is the weighted sum of the ``min`` objectives minus that of the ``max`` ones
    (the strategy WSUM). With `combined` False the values are read one by one (the root solver's
    residual vector): the weighted sum is not made, and the objective is None.
    """
    sesh = run.root
    # whether one pass settles this problem is checked for each unknown the first time an x
    # moves it (see _propagate_settled); a problem found unsettled stays so
    if sesh._settled is not False:
        sesh._settled = None
    sesh._verified = set()
    start = layout.gather()
    every = frozenset(range(len(layout)))

    kinds = sesh.plan.solver_inst
    terms = []
    for (name, ref), weight in zip(Yref.items(), weights):
        if name in sesh.plan._named_objs:  # named at the call, with its kind
            is_max = sesh.plan._named_objs[name] == "max"
        else:
            decl = kinds.get(name, None)
            is_max = decl is not None and getattr(decl.solver, "kind", "min") == "max"
        terms.append((name, ref, weight, is_max))
    readers = [con["value"] for con in constraints]
    combine = STRATEGIES["WSUM"]  # several objectives: their weighted sum, a max counted negative
    weighted = [weight for _, _, weight, _ in terms]
    maximized = [is_max for _, _, _, is_max in terms]
    seen = {}
    recent = collections.deque(maxlen=3)

    def evaluate(x):
        key = _x_key(x)
        out = seen.get(key)
        if out is not None:
            return out
        recent.append(np.array(x, copy=True))

        # the unknowns this x moves from where the solve started (from x alone: the system is
        # not read)
        if sesh._settled is None:
            # (compared as plain floats: a numpy scalar compares slower)
            xs = x.tolist() if hasattr(x, "tolist") else x
            moved = frozenset(i for i, (xi, x0) in enumerate(zip(xs, start)) if xi != x0)
            if sesh._verified >= every:
                sesh._settled = True
        else:
            moved = every
        if steps:
            kernel._begin_step(run)  # (a candidate is a step, from its write to its reads)
        try:
            with kernel.bring_to(run, x, layout, "solver", moved, revert=True):
                if steps:
                    kernel._step(run)
                ys = {}
                # (mapping: what the solver reads is marked its own)
                mark = graph.push_mark("solver", None, sesh.system) if graph.observing else None
                try:
                    kernel._check_transient(run)  # (a value a run of the step marched: refused)
                    kernel._check_pending(run)  # (a child's put-back input the answer reads: stop)
                    kernel._check_kept_names(run)  # (what kept problems of one name changed: refused)
                    for name, ref, _, _ in terms:
                        ys[name] = ref.value(ref.comp, run)
                    objective = combine(list(ys.values()), weighted, maximized) if combined else None
                    out = (objective, tuple(read() for read in readers), ys)
                finally:
                    if mark is not None:
                        graph.pop_mark(mark)
        finally:
            if sesh._pending:
                sesh._pending.clear()
            if steps:
                kernel._end_step(run)

        if len(seen) >= 4096:
            seen.clear()  # a long search: bound the memory, at the price of a few repeats
        seen[key] = out
        tried.append((np.array(x, dtype=float, copy=True), out))
        if len(tried) > 4096:
            del tried[: len(tried) - 4096]
        if sesh._stop is not None:
            raise StopRun()  # (proc.stop() at this candidate: the solve answers at its best)
        return out

    tried = []  # (x, what it gave), in the order evaluated
    evaluate.recent = recent
    evaluate.tried = tried
    evaluate.seen = seen
    evaluate.constraints = constraints
    return evaluate


def handle_solution(run, answer, Xref, Yref, output):
    """report the answer the optimizer returned, which `solve_min` wrote (`kernel.bring_to` at its
    x): the objective and constraint values are read off the system as it is. A failed answer is
    reported the same way before ``on_fail`` is followed (a solve that does not converge stops
    the run where it says "raise")."""
    sesh = run.root
    if run.log_level < 10:
        run.info(f"handiling solution: {answer}")
    thresh = sesh.success_thresh

    output["Xans"] = dict(zip(Xref, answer.x))
    for name, kept in sesh.plan._var_alias.items():  # (an unknown's other names)
        if kept in output["Xans"]:
            output["Xans"][name] = output["Xans"][kept]
    cons = sesh.plan.constraints
    # (an answer stopped by proc.stop() is read as any answer: its step ran at its best point, the
    # loop body there included)
    stopped = bool(answer.get("stopped", False)) if hasattr(answer, "get") else False
    kernel._check_transient(run)  # (a value a run of the step marched: refused)
    kernel._check_pending(run)  # (a child's put-back input the answer reads: stop)
    kernel._check_kept_names(run)  # (what kept problems of one name changed: refused)
    output["Yobj"] = {p: yit.value(yit.comp, run) for p, yit in Yref.items()}
    output["Ycon"] = {}
    for con, name in zip(cons["constraints"], cons["info"]):
        value = con["value"]()  # (two limits of one name, ``x.min`` under two tags: the tighter)
        output["Ycon"][name] = min(output["Ycon"][name], value) if name in output["Ycon"] else value

    de = answer.fun
    # the default threshold is on a residual: an objective's value at its optimum may be any
    # number, held to a threshold only where one is given (the verb's, or the system's own); no
    # threshold (0 or None) holds nothing, and a failed solve is a failure whatever it is
    held = bool(thresh) and (not sesh.plan.problem_objs or "success_thresh" in vars(sesh))
    if answer.success and (de < thresh if held else True):
        sesh._converged = True
        output["success"] = True

    elif answer.success:
        # out of threshold condition
        run.warning(
            f"solver didnt meet threshold: {de} <? {thresh} ! {answer.x} -> residual: {answer.fun}"
        )
        sesh._converged = False
        output["success"] = False  # only false with threshold

    elif stopped:  # (proc.stop() at a candidate: its best point, not converged)
        sesh._converged = False
        output["success"] = False
        output["stopped"] = True

    else:
        sesh._converged = False
        if run.opt_fail:
            raise RunError(f"solver didnt converge: {answer}")
        else:
            run.warning(f"solver didnt converge: {answer}")
        output["success"] = False

    return output


def _points(problem, matrix=None) -> "Result":
    """run the verb's point once per point of the input matrix, inside the open problem. Each
    point is its own context: it writes the point's inputs when it is entered and, when it
    exits, puts back what changed, so the next point starts from the state the run started with
    (a solve's unknowns start from the previous point's answer). The last point of a problem that
    keeps (``revert=False``) keeps; its block keeps the run's end state on the Result.

    The inputs: ``field: value | [values]``, comma-group keys whose rows vary jointly, dotted
    slot paths.

    :param matrix: the input matrix of this pass (a call's, checked by `_call_inputs`); the
        problem's own by default
    """
    from engforge.inputs import is_group_key, split_group_key, expand_point_factors

    root, system = problem._open, problem.system
    if threading.get_ident() != root._thread:
        raise IllegalArgument(
            f"{problem!r} is open in another thread: engforge problems are process-wide, run "
            "them from one thread (or in separate processes)"
        )
    if not graph.active or graph.active[-1] is not root:
        raise IllegalArgument(
            f"{problem!r} has another problem open inside it: only the innermost open problem "
            "runs its points. A problem opened in its block before its steps (two in one with "
            "statement) is open while they run: open it in the loop body, or before or after "
            "this block"
        )
    if root._at_points:
        raise IllegalArgument(
            f"{problem!r} is at a step of its own points: called there, it would run them again "
            f"inside that step; call it once its loop ends"
        )
    inputs = dict(matrix) if matrix is not None else dict(problem._inputs)
    # (a simulate whose output times run code, what it holds or what its inputs put in, is given their spacing)
    checks._check_dt(problem, root, inputs=inputs)
    checks._check_children(problem, root)  # what its expressions read of its children, before a step
    checks._prepare_watch(problem, root, inputs)  # what a reverting child wrote, the answer reads: watched
    # a value over time its laid-out children (or a run in its block) march: refused before a step
    checks._check_transient(problem, root, laid_out=set(_marching_children(problem)))
    revert, sequence = problem._revert, problem._sequence
    point = _POINTS[problem.verb]
    system.debug(f"running {problem.verb} of {system.identity} with input {inputs}")

    _input = system.parse_run_kwargs(**inputs)
    # split singles vs jointly-varying groups (declaration order kept)
    singles = {k: v for k, v in _input.items() if not is_group_key(k)}
    groups = [(split_group_key(k), v) for k, v in _input.items() if is_group_key(k)]
    points = list(expand_point_factors(singles, groups, sequence))

    # the points of the whole run: each point for each active item of a collection seen one
    # item at a time
    total = len(points)
    for comp in system.iterable_components.values():
        total *= len(list(comp._item_gen()))

    problem._stepped = True  # the points start: leaving the block does not run them again
    problem._points_ran = False  # until the last point of this pass is done
    root._at_points = True
    try:
        _run_points(problem, root, point, points, total, revert)
    finally:
        root._at_points = False
    if revert:  # (all it wrote is put back: watched by the problem around; a field only an input
        # wrote, at the value it held at every point, goes back to that value: nothing is lost)
        same = root.__dict__.get("_inputs_same") or ()
        root._lost.update({a: n for a, n in root._wrote.items() if a not in same})
    problem._points_ran = True
    # the run's Result (Mapping-compatible with {"output": {...}, "input_sets": {...}})
    return root.result


def _run_points(problem, root, point, points, total, revert):
    """each point of the pass in its own context (see `_points`)"""

    system = problem.system
    done = 0
    for _ in system._iterate_components():
        for icur in points:
            done += 1
            # the last point keeps where the problem keeps, and where a loop steps it: then it is
            # at its end state after the loop, until its block ends (the root puts back, `revert`)
            final = done == total and (not revert or root._stepping is not None)
            # each point gets its own Case on the run's Result
            case = root.begin_case(icur)
            block = Scope(system, {}, point=icur, revert=not final)
            if done == total:
                block._end_of = root  # (the run's end: kept on its Result as the block closes)
            root._point_keys = set(icur)  # (what this point writes: its own start, not a guess)
            stepped = problem.verb == "eval"  # (an eval's point is its step, from its write to its row)
            if stepped:
                kernel._begin_step(root)
            try:
                with block as run:
                    case.output = point(problem, run)
                    if root._stop is not None:
                        block.revert = False  # (stopped here: its end, kept or put back by the root)
                        block._end_of = root
            except Exception as error:
                # a point that fails as it starts (its inputs, its first pass) put back what
                # its start wrote; a problem told to go on (on_fail "skip" or "keep") goes on
                # to the next point, as it does past a point that fails once started
                if root.exit_on_failure:
                    raise
                root.warning(f"point {icur} failed as it started: {error!r}")
            finally:
                if stepped:
                    kernel._end_step(root)
            if root._stop is not None:  # (proc.stop(): the run ends after this point)
                if done < total:
                    root._cut = True  # (it ended before its end)
                return


def _eval_point(problem, run):
    """a point of `eval`: its inputs are written and the system brought up to date, its step
    runs (step code, children, a loop body), and its row is recorded"""
    kernel._step(run, final=True)
    run.save_data()


def _given_a_start(sesh) -> set:
    """the unknowns the inputs of this point give a start, each by any name of its quantity: one of
    the unknown's own names, or a field a signal makes one with it"""
    plan = sesh.plan
    fields, roots, names = plan._all_refs["attributes"], plan._aliases, plan._var_alias
    given = set()
    for key in sesh.__dict__.get("_point_keys") or ():
        given.add(names.get(key, key))
        ref = fields.get(key)
        if ref is not None:
            given.add(roots.get(ref.address, ref).address)
    return {name for name, ref in plan.Xref.items() if name in given or getattr(ref, "address", None) in given}


def _solve_point(problem, run):
    """a point of `solve` and `search`: a block of the point solves the problem from the state
    the point left (`solve_min`: the answer applied, settled and stepped), its unknowns from the
    previous point's answer, runs the post phase there and records the row, then closes. An
    answer, or a point with nothing to solve, is kept; a failed one is put back (a search out of
    its budget keeps its best point) or kept (``on_fail="keep"``). Where ``on_fail="raise"``, a
    failed solve stops the run (`handle_solution`); where the run goes on past an error
    (``on_fail`` "skip" or "keep"), the block puts back and goes on, and the point records the row
    of the state the block left and fails with the solve's error."""

    block = Scope(problem.system, {})
    failed = None
    sesh = run.root
    answered = sesh.__dict__.get("_answer")
    written = _given_a_start(sesh) if answered else ()
    guess = {k: v for k, v in answered.items() if k not in written} if answered else None
    try:
        with block:
            try:
                out = solve_min(run, guess=guess)
            except Exception as error:
                failed = error  # (the block puts back, and sends it on or goes on past it)
                raise
            answer = out["ans"]
            stop = run.root._stop
            if answer is None or answer.success:
                block.revert = False
            elif stop is not None and stop[0] is not None:
                block.revert = bool(stop[0])  # (stop(revert=...) says what the stopped answer leaves)
            else:
                block.revert = bool(run.fail_revert and not _out_of_budget(run, answer))
            if out.get("Xans"):
                sesh._answer = dict(out["Xans"])  # (the next point's start)
            # the post phase of the state the solve left, and its row: before a failed one is put back
            settle.post_execute(block)
            block.save_data()
        if not run.active_case.rows:  # (a row, whatever the block left)
            run.save_data()
        if failed is not None:
            raise failed  # the block went on past it: its point fails with it
    finally:
        failed = None  # (an error's traceback holds this frame: the frame lets go of the error)
        kernel._end_step(run)  # (its answer's step, to its row)
    return out


def _march(problem, run) -> pd.DataFrame:
    """a point of `simulate`: one transient, from the state the point left and the time its
    system reads. The time it ends at goes with the state: kept when the point keeps what it
    did (the last point of a run that keeps), put back when it puts it back. Rows go to the
    active Case; returns them as a dataframe."""
    case = run.root.active_case
    integrate(run, **problem._args)
    return case.dataframe


#: the point of each verb: a function of the problem and the point's block
_POINTS = {
    "eval": _eval_point,
    "solve": _solve_point,
    "search": _solve_point,
    "simulate": _march,
}
