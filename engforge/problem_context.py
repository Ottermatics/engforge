"""The ProblemExec provides a uniform set of options for managing the state of the system and its solvables, establishing the selection of combos or de/active attributes to Solvables. Once once created any further entracnces to ProblemExec will return the same instance until finally the last exit is called.

The ProblemExec class allows entrance to a its context to the same instance until finally the last exit is called. The first entrance to the context will create the instance, each subsequent entrance will return the same instance. The ProblemExec arguments are set the first time and remove keyword arguments from the input dictionary (passed as a dict ie stateful) to subsequent methods.
This isn't technically a singleton pattern, but it does provide a similar interface. Instead mutliple problem instances will be clones of the first instance, with the optional difference of input/output/event criteria. The first instance will be returned by each context entry, so for that reason it may always appear to have same instance, however each instance is unique in a recusive setting so it may record its own state and be reverted to its own state as per the options defined.

#TODO: allow update of kwargs on re-entrance

## Example:
.. code-block:: python

    #Application code (arguments passed in kw)
    with ProblemExec(sys,combos='default',slv_vars'*',**kw) as pe:
        pe._sys_refs #get the references and compiled problem
        for i in range(10):
            pe.solve_min(pe.Xref,pe.final_objectives,**other_args)
            pe.save_data()


    #A block that keeps what it changed
    with ProblemExec(sys, {}, revert=False) as pe:
        sys.x = 2.0
...

# Combos Selection
By default no arguments run will select all active items with combo="default". The `combos` argument can be used to select a specific set of combos, a outer select. From this set, the `ign_combos` and `only_combos` arguments can be used to ignore or select specific combos based on exclusion or inclusion respectively.

# Parameter Name Selection
The `slv_vars` argument can be used to select a specific set of solvables. The `add_vars` argument can be used to add a specific set of solvables to the solver.

# Active Mode Handiling
The `only_active` argument can be used to select only active items. The `activate` and `deactivate` arguments can be used to activate or deactivate specific solvables.

# Root Parameter Determination:
Any session's may access root session parameters defined in the `root_parameters` dictionary like `converged`, or `data` can be accessed by calling `session.<parm>` this eventually calls `root._<parm>` via the __getattr__ method.

# Exit Mode Handling

The ProblemExec supports the following exit mode handling vars:

- `revert`: put back every field changed inside the block when it exits. Default is True; a block
  inside another takes the enclosing problem's value unless it is given.
- `fail_revert`: put back what changed when the block exits on an error. Default is True.
- `exit_on_failure`: Whether to exit on first failure. Default is True.

These vars control the behavior of the ProblemExec when an error occurs or when no solvables are selected.

"""

# TODO: define the

from engforge import configuration
from engforge.logging import LoggingMixin
from engforge.problem_graph import TIME_KEY, WIDE, graph, is_collection, members_of
from engforge.binding import bind, bind_records, declaring, parts
from engforge.expressions import ExpressionError, STRATEGIES, Trace, parse as parse_expression
from engforge.expressions import split_top
from engforge.system_reference import Ref, RefFan
from engforge.dataframe import DataframeMixin, pandas
from engforge.solver_utils import *
from engforge.env_var import EnvVariable
import attrs
import cmath
import collections
import hashlib
import inspect
import itertools
import math
import os
import sys
import threading
import warnings
import weakref

from scipy.integrate import RK45, RK23, DOP853, Radau, BDF, LSODA
import scipy.optimize as sciopt
from greenlet import GreenletExit, getcurrent, greenlet
from collections import OrderedDict
from collections.abc import Mapping
import numpy as np
import pandas as pd
import datetime


class ProbLog(LoggingMixin):
    pass


log = ProbLog()


#: scipy ODE steppers a march may use: simulate(integrator="Radau"), or a dict with "method"
_INTEGRATORS = {
    "RK45": RK45,
    "RK23": RK23,
    "DOP853": DOP853,
    "Radau": Radau,
    "BDF": BDF,
    "LSODA": LSODA,
}

#: stepper options a dict integrator may carry besides "method"; scipy's OdeSolver only WARNS on an
#: unknown kwarg, so a typo like "rtl" is rejected here (at build) instead of silently using a default
_STEPPER_OPTS = frozenset(
    {
        "rtol",
        "atol",
        "max_step",
        "first_step",
        "min_step",
        "jac",
        "jac_sparsity",
        "vectorized",
        "lband",
        "uband",
    }
)


def resolve_integrator(integrator=None):
    """the scipy stepper class and the extra stepper options for a march. `integrator` is None
    (RK45, the default), a method name, or a dict ``{"method": ..., "rtol": ..., "atol": ...,
    "max_step": ...}``. Raises `IllegalArgument` on an unknown method, so `simulate` can reject it
    when the problem is built rather than at the first step of the march."""
    opts = {}
    method = "RK45"
    if integrator is None:
        method = "RK45"
    elif isinstance(integrator, str):
        method = integrator
    elif isinstance(integrator, Mapping):
        opts = dict(integrator)
        method = opts.pop("method", "RK45")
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
    try:
        cls = _INTEGRATORS[method]
    except (KeyError, TypeError):
        raise IllegalArgument(
            f"unknown integrator {method!r}: choose one of {', '.join(_INTEGRATORS)} "
            f"(or a dict with 'method')"
        ) from None
    return cls, opts

_ids = itertools.count(1)  # a context's _problem_id and session_id: counted, unique in the process

#: ENGFORGE_VERIFY=jit: a binding taken from the kept ones is checked against one bound again from
#: the tree, and a difference raises CompileCacheError (a check of the cache, slow)
VERIFY_JIT = "jit" in os.environ.get("ENGFORGE_VERIFY", "").replace(" ", "").split(",")
#: the bindings kept on a root; the one used least recently goes first
KEPT_BINDINGS = 8
# the options a binding does not read: a problem applies them to its own copy (`_named_at_call`)
_UNBOUND_OPTIONS = frozenset(("vars", "obj", "zeros", "kind", "weights"))


class CompileCacheError(AssertionError):
    """a binding kept for an arrangement differs from the one the tree gives (ENGFORGE_VERIFY=jit)"""

# TODO: implement add_vars feature, ie it creates a solver variable, or activates one if it doesn't exist from in system.heirarchy.format
# TODO: define the dataframe / data storage feature

min_opt = {"finite_diff_rel_step": 0.25, "maxiter": 10000}
min_kw_dflt = {
    "tol": 1e-10,
    "method": "SLSQP",
    "jac": "cs",
    "hess": "cs",
    "options": min_opt,
}


# The KW Defaults for Solver via kw_dict
# IMPORTANT:!!! these group parameter names by behavior, they are as important as the following class, add/remove variables with caution
# these choices affect how solver-items are selected and added to the solver
slv_dflt_options = dict(
    combos="default",
    ign_combos=None,
    only_combos=None,
    slv_vars="*",
    add_vars=None,
    only_active=True,
    activate=None,
    deactivate=None,
    dxdt=None,
    weights=None,
    both_match=True,
    # the unknowns, the objective and the equations named at the call, by path: each one given
    # replaces that part of what the combos select (ProblemExec._named_at_call)
    vars=None,
    obj=None,
    kind=None,  # of the objective named with obj=: "min" (default) or "max"
    zeros=None,
)
# KW Defaults for the local context (what saves state for contexts / reverts ect)
dflt_parse_kw = dict(
    revert=True,
    fail_revert=True,
    exit_on_failure=True,
    opt_fail=True,
    level_name="top",
    success_thresh=10,
    run_solver=False,
    min_kw=None,
    save_on_exit=False,
    run_config=None,
)
# can be found on session._<parm> or session.<parm>
root_defined = dict(
    last_time=0,
    time=0,
    dt=0,
    procedures=None,
    post_procedures=None,
    sys_refs=None,
    slv_kw=None,
    data=None,
    weights=None,
    dxdt=None,
    run_start=None,
    run_end=None,
    run_time=None,
    all_refs=None,
    num_refs=None,
    converged=None,
)
transfer_kw = ["system", "_dxdt"]

# options removed in 1.0: refused by name, so code written for them fails instead of running
# differently (a problem otherwise passes options it does not know on, or drops them)
REMOVED_OPTIONS = {
    "revert_last": "use revert=",
    "revert_every": "use revert= on a block, carry= on a verb",
    "pre_exec": "procedures run on every evaluation",
    "post_exec": "use @Solver.procedure(mode='post')",
    "post_callback": "use @Solver.procedure(mode='post')",
    "cb": "use @Solver.procedure(mode='post')",
    "copy_system": "a problem puts back what it changed",
    "enter_refresh": "a problem is built again when its structure changes",
    "Xnew": "write the values inside the block: it puts them back",
    "ctx_fail_new": "fail_revert= decides what an error puts back",
    "persist": "revert=False keeps what the block changed",
    "print_kw": "read the Result the run returns",
    "ign_vars": "name the unknowns to take in slv_vars= or vars=",
    "only_vars": "name the unknowns to take in slv_vars= or vars=",
    "add_obj": "it did nothing: an objective is selected by combos= or named with obj=",
    "save_mode": "a row holds every value of the system",
}

# (id(component), method name) of the procedures executing right now: a procedure that starts a
# nested problem which selects it again would recurse without end
_running_procedures = set()

root_possible = list(root_defined.keys()) + list("_" + k for k in root_defined.keys())

#: a problem asks for this many passes of its signals and procedures at most before it warns that a
#: second pass changed something (a read-ahead, or a coupled loop)
MAX_PASSES = 10

#: a coupled loop (signals feeding each other to a fixed point) is iterated up to this many passes
#: before the problem gives up — far above MAX_PASSES, since a slow contraction needs many passes.
#: A diverging or stuck loop is caught early by the window/blowup guards below, so this cap only
#: bounds a loop that is still shrinking every window, i.e. converging but very slowly.
SETTLE_PASSES = 25000

#: a converging loop sets a new smallest change as its error envelope shrinks; an under-damped
#: (complex-eigenvalue) one does so once per oscillation cycle, so the gap may rise for a run of
#: passes between troughs. Only when no pass in this WINDOW sets a new minimum is the loop stuck
#: (a non-deterministic procedure, or a genuinely diverging loop), and the problem raises. The window tolerates the inf-norm
#: oscillation of a provably-contracting spiral.
SETTLE_STALL = 256

#: and, independently, a gap that explodes past this multiple of its smallest-seen value is a
#: diverging loop — raised at once rather than after the whole window.
SETTLE_BLOWUP = 1e9

#: a root whose worst residual is below this is accepted as solved even if the least-squares status
#: flag is not "success" (MINPACK can report no-progress while sitting on a linear system's root);
#: a larger residual means it did not converge and the minimizer fallback runs.
ROOT_ACCEPT = 1e-7

#: default tolerance of a solve that runs inside another problem (see `Problem.__enter__`); tighter
#: (1e-12) makes SLSQP stall near the root on the residual-sum objective
NESTED_SOLVE_TOL = 1e-10

# logged so a revert puts them back, but not state a pass computes: the settle check skips them
_BOOKKEEPING = ("_last_context",)


def refuse_removed_options(system, options=(), mixed=()):
    """raise for an option removed in 1.0: any of `options`, and any key of `mixed` (options and
    inputs together) that is not a field or a slot of `system` (a field named `cb` is an input)"""
    removed = [k for k in options if k in REMOVED_OPTIONS]
    named = [k for k in mixed if k in REMOVED_OPTIONS]
    if named:
        own = set(attrs.fields_dict(type(system))) | set(system.slots_attributes())
        removed += [k for k in named if k not in own]
    if removed:
        raise IllegalArgument(
            "removed in engforge 1.0: "
            + "; ".join(f"{k} ({REMOVED_OPTIONS[k]})" for k in sorted(set(removed)))
        )


def _is_field(ref) -> bool:
    """a reference to an attrs field of a component (not a property, a function or a dict)"""
    return isinstance(ref, Ref) and ref.attr_type is not None and not ref.use_dict


def _leaves(target) -> list:
    """the references a signal target writes: one, or every member of a collection"""
    return list(target.leaves()) if isinstance(target, RefFan) else [target]


def _same_value(a, b) -> bool:
    """two inputs for one quantity agree (both NaN agree)"""
    try:
        return bool(a == b) or (a != a and b != b)
    except Exception:
        return a is b


class Layout:
    """a problem's state vector: its unknowns in order, each with the reference that holds it.
    The only place an x meets the model: `scatter(x)` writes the vector and `gather()` reads it,
    by position. A reference is an address (system_reference.Ref), so a new kind of unknown is a
    new kind of address here and nothing else."""

    __slots__ = ("names", "refs")

    def __init__(self, refs: dict):
        self.names = tuple(refs)
        self.refs = tuple(refs.values())

    def __len__(self):
        return len(self.names)

    def scatter(self, x):
        """write x onto the model"""
        for ref, xi in zip(self.refs, x):
            ref.set_value(xi)

    def scatter_as(self, x, kind, obj):
        """`scatter`, the writes marked while observing as `kind`'s (the solver's, the
        integrator's) on `obj`, the system of the problem writing"""
        if not graph.observing:
            return self.scatter(x)
        mark = graph.push_mark(kind, None, obj)
        try:
            return self.scatter(x)
        finally:
            graph.pop_mark(mark)

    def gather(self) -> list:
        """read the vector off the model"""
        return [ref.value() for ref in self.refs]

    def as_dict(self, x) -> dict:
        return dict(zip(self.names, x))


class LiftRef:
    """C2-lift: a lifted unknown's handle on the OUTER problem. The outer optimizer drives it, but
    ``set_value`` PARKS the value — it does not write the shared field, which several lifted children
    hold the same one of. The field is written by ``apply()`` just before the owning child runs, so
    each lifted child sees its own value. ``address`` is distinct per child (keyed by the child), so
    two lifted unknowns of one field stay two unknowns. It is the "new kind of address" a new kind of
    unknown is, and nothing else (see Layout)."""

    __slots__ = ("target", "child_id", "comp", "key", "bounds", "_parked")

    def __init__(self, target, child_id, bounds=(None, None)):
        self.target = target  # the real field Ref
        self.child_id = child_id
        self.comp = target.comp
        self.key = target.key
        self.bounds = bounds  # (min, max) from the var's declaration, for the optimizer
        self._parked = target.value()  # start from the field's current value

    def set_value(self, val):
        self._parked = val  # park; the field is written by apply(), not here

    def value(self, *args, **kw):
        return self._parked

    def apply(self):
        # write the field, just before the child runs (observed: marked as the lifted unknown's)
        mark = graph.push_mark("lift", None, self.comp) if graph.observing else None
        try:
            self.target.set_value(self._parked)
        finally:
            if mark is not None:
                graph.pop_mark(mark)

    @property
    def allow_set(self) -> bool:
        return True

    @property
    def address(self) -> tuple:
        # distinct per child AND per target: two lifted fields that share a leaf name on different
        # components (inner.ki, outer.ki) must stay two unknowns, so key on the real target's
        # address (uid, key), not the bare leaf — else `_condensed_vars` collapses one away
        return (self.child_id, self.target.address)

    def copy(self, **kw):
        return self


def _unchanged(a, b, depth=0) -> bool:
    """a field holds the same value after a pass as before it. NaN equals NaN, in a container too. A
    component built again from the same inputs (one class, every field and member the same) is the
    same value."""
    if a is b:
        return True
    if isinstance(a, configuration.Configuration) and isinstance(b, configuration.Configuration):
        return depth < 16 and _same_component(a, b, depth + 1)
    equals = getattr(a, "equals", None)
    if callable(equals) and type(a) is type(b):  # pandas, xarray: NaN in the same place is equal
        try:
            return bool(equals(b))
        except Exception:
            pass
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return _same_array(a, b, depth)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return (
            len(a) == len(b)
            and depth < 16
            and all(_unchanged(x, y, depth + 1) for x, y in zip(a, b))
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return (
            a.keys() == b.keys()
            and depth < 16
            and all(_unchanged(a[k], b[k], depth + 1) for k in a)
        )
    try:
        return bool(a == b or (a != a and b != b))  # equal, or NaN both times
    except (TypeError, ValueError):  # an array-like whose == is element by element
        try:
            return _same_array(a, b, depth)
        except Exception:
            return False


def _state_name(int_name: str, inst) -> str:
    """an integrated field's path from the system: the integrator's own path (``tank.hi``) with its
    field (``h``) in place of its name, ``tank.h``"""
    head, dot, _ = int_name.rpartition(".")
    return f"{head}.{inst.var}" if dot else inst.var


def _same_array(a, b, depth) -> bool:
    """two arrays hold the same values (NaN in the same place equal), element by element when
    they hold objects"""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except (TypeError, ValueError):  # objects or text: no NaN test for the whole array
        return depth < 16 and all(_unchanged(x, y, depth + 1) for x, y in zip(a.flat, b.flat))


def _same_component(a, b, depth) -> bool:
    if type(a) is not type(b):
        return False
    for f in attrs.fields(type(a)):
        name = f.name
        if name == "name" or name.startswith("_"):
            continue  # identity, not value
        if not _unchanged(getattr(a, name, None), getattr(b, name, None), depth):
            return False
    ma, mb = members_of(a), members_of(b)
    return len(ma) == len(mb) and all(_unchanged(x, y, depth) for x, y in zip(ma, mb))


def _close(a, b) -> bool:
    """two values differ by round-off only (element by element for arrays and lists of numbers)"""
    if a is None or b is None:
        return a is b
    try:
        return cmath.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        pass
    try:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))
    except (TypeError, ValueError):
        return False


def _declared_bounds(system, path):
    """the declared (min, max) of the solver var at `path` on `system`, for a lifted unknown the
    outer optimizer must bound (differential evolution needs both). (None, None) when the var has no
    declared bound. Read off the component's solver-var declaration for that field."""
    try:
        comp = graph.locate(system, path).comp
        field = path.rpartition(".")[2]
        lo = hi = None
        for inst in (getattr(comp, "solvers", None) or {}).values():
            slv = getattr(inst, "solver", None)
            if slv is None or getattr(slv, "slvtype", None) != "var" or getattr(slv, "var", None) != field:
                continue
            for con in getattr(inst, "constraints", ()) or ():
                if con.get("type") == "min" and isinstance(con.get("value"), (int, float)):
                    lo = con["value"]
                elif con.get("type") == "max" and isinstance(con.get("value"), (int, float)):
                    hi = con["value"]
        return (lo, hi)
    except Exception:
        return (None, None)


#: a coupled loop that has stopped contracting has settled where its values repeat exactly over a
#: whole window of passes (a cycle at the float level) -- each with a period of its own of at most
#: SETTLE_PERIOD passes, or all of them together with one of at most SETTLE_JOINT passes -- in a
#: cycle that moves each of them no further than this fraction of itself (half its period times its
#: largest change): round-off
DITHER_REL = 1e-9
SETTLE_PERIOD = 128
SETTLE_JOINT = 2048
_TINY = np.finfo(float).tiny  # (a change below the smallest normal float is no change)


def _numbers(value):
    """a field's value as an array of floats (a complex one as its real and imaginary parts), or
    None where it holds something else (None, a component, a table, text, an integer too large for
    a float)"""
    if value is None:
        return None  # (no number, whatever numpy would make of it)
    try:
        arr = np.asarray(value)
        kind = arr.dtype.kind
        if kind in "biuf":
            return arr.astype(float, copy=False)
        if kind == "O":  # (numbers as objects: a list of ints, an object array)
            arr = np.asarray(value, dtype=complex)
            kind = "c"
        if kind == "c":
            return np.stack([arr.real, arr.imag]).astype(float, copy=False)
    except Exception:  # (whatever a value's own conversion raises: not numbers)
        pass
    return None


def _field_gap(was, now) -> float:
    """the largest change of one field in a pass (element by element for numbers in an array or a
    list); ``inf`` where it holds something else, or NaN or an infinity comes or goes"""
    try:
        d = float(abs(now - was))
    except Exception:
        w, n = _numbers(was), _numbers(now)
        if w is None or n is None or w.shape != n.shape or not w.size:
            return float("inf")
        with np.errstate(all="ignore"):  # (an element that stays NaN is no change)
            same = (w == n) | (np.isnan(w) & np.isnan(n))
            d = float(np.max(np.where(same, 0.0, np.abs(n - w))))
    return float("inf") if d != d else d


def _went_non_finite(was, now) -> bool:
    """whether a change takes a number to an infinite or NaN one (element by element; an element that
    stays NaN, or the same infinity, is no change)"""
    w, n = _numbers(was), _numbers(now)
    if w is None or n is None or w.shape != n.shape:
        return False
    with np.errstate(all="ignore"):
        same = (w == n) | (np.isnan(w) & np.isnan(n))
        return bool(np.any(~same & np.isfinite(w) & ~np.isfinite(n)))


class _Envelope:
    """each value's changes over a settle: its smallest finite change (a value whose change sets a
    new smallest still contracts), and whether it has changed as a number"""

    __slots__ = ("smallest", "numeric")

    def __init__(self):
        self.smallest, self.numeric = {}, set()

    def update(self, changes) -> tuple:
        """``(shrank, diverging, blew)``: whether a value changed by less than ever before, or for the
        first time (its own change still shrinks); the name of one whose finite change exceeds
        SETTLE_BLOWUP times its smallest (a divergence; a value changing for the first time -- a chain
        read ahead, a value crossing a threshold -- sets its smallest, and is none); the name of one
        that went from a number to an infinite or NaN one after it had changed as a number (an
        overflow, or a domain left)"""
        shrank, diverging, blew = False, None, None
        for name, was, now in changes:
            gap = _field_gap(was, now)
            seen = self.smallest.get(name)
            if gap != float("inf"):
                self.numeric.add(name)
                if seen is None or gap < seen:
                    self.smallest[name] = gap
                    shrank = True
                elif gap > seen * SETTLE_BLOWUP:
                    diverging = name
            elif seen is None:
                self.smallest[name] = float("inf")  # (a first change, to or from no number)
                shrank = True
            elif name in self.numeric and _went_non_finite(was, now):
                blew = name
        return shrank, diverging, blew


class _Window:
    """the passes of a settle since a value's change last shrank: each value's largest change and
    largest size (element by element; None where a change was not one of finite numbers), the last
    states of each value (a fingerprint a pass: two of its longest periods, a whole window at
    least), and the last states of all of them together"""

    __slots__ = ("walks", "current", "history", "joint")

    def __init__(self):
        self.walks, self.current, self.history = {}, {}, {}
        self.joint = collections.deque(maxlen=max(2 * SETTLE_JOINT, SETTLE_STALL))

    def add(self, changes):
        for name, was, now in changes:
            n = _numbers(now)
            walk = self.walks.get(name, ())
            if walk is not None:
                self.walks[name] = _walk(walk, _numbers(was), n)
            self.current[name] = _fingerprint(now, n)
        for name, print_ in self.current.items():
            history = self.history.get(name)
            if history is None:
                history = self.history[name] = collections.deque(maxlen=max(2 * SETTLE_PERIOD, SETTLE_STALL))
            history.append(print_)
        self.joint.append(hash(tuple(self.current.values())))

    def verdict(self):
        """True where the values repeat exactly over a whole window up to this pass (`_period`) -- each
        with a period of its own, or all of them together (independent loops repeat together only at
        a common multiple of their periods; the values of one loop may repeat only together) -- in a
        cycle that stays within round-off of itself (`_stays_within`); None where every value changed by
        round-off only (within DITHER_REL of itself) but is not in such a cycle (yet: a creep -- the
        tail of a slow contraction, or a drift -- passes on); False otherwise"""
        for walk in self.walks.values():
            if walk is None:
                return False
            big, size = walk
            with np.errstate(all="ignore"):
                if not np.all(big <= np.fmax(DITHER_REL * size, _TINY)):
                    return False
        periods = {name: _period(history) for name, history in self.history.items()}
        if all(periods.values()) and all(_stays_within(self.walks[n], p) for n, p in periods.items()):
            return True
        joint = _period(self.joint)
        if joint and all(_stays_within(walk, joint) for walk in self.walks.values()):
            return True
        return None


def _period(history) -> int:
    """the period with which the last states (of a value, or of all of them) repeat exactly: the
    least p for which each of the last ``max(2p, SETTLE_STALL)`` states equals the one p passes
    before it, with that many kept; 0 where none. The repeat holds over a whole window: a value at
    rest for a pass, or between steps it takes once in a while, has no period."""
    h = list(history)
    n = len(h)
    for p in range(1, n // 2 + 1):
        span = max(2 * p, SETTLE_STALL)
        if span > n:
            break
        if all(h[-i] == h[-i - p] for i in range(1, span - p + 1)):
            return p
    return 0


def _stays_within(walk, period) -> bool:
    """whether a value in a cycle of `period` passes stays within round-off of itself: the furthest
    a cycle can move from any of its states, half its period times its largest change (`walk`),
    within DITHER_REL of its size (element by element)"""
    big, size = walk
    with np.errstate(all="ignore"):
        return bool(np.all(0.5 * period * big <= np.fmax(DITHER_REL * size, _TINY)))


def _walk(walk, w, n):
    """a value's walk (its largest change and largest size, element by element; ``()`` before its
    first change) with one more change from `w` to `n` (`_numbers`), or None where that is no change
    of finite numbers (an element that stays NaN, or the same infinity, is no change)"""
    if w is None or n is None or w.shape != n.shape:
        return None
    with np.errstate(all="ignore"):
        d = n - w
        if not np.all(np.isfinite(d)):
            same = (w == n) | (np.isnan(w) & np.isnan(n))
            if np.any(~np.isfinite(d) & ~same):
                return None  # (to or from inf or NaN: no round-off)
            d = np.where(same, 0.0, d)
        d = np.abs(d)
        size = np.fmax(np.abs(w), np.abs(n))
    if walk == ():
        return d, size
    return np.maximum(walk[0], d), np.fmax(walk[1], size)


def _answer_reads(address, sure, assumed) -> tuple:
    """``(what reads the field at `address` in a problem's answer, whether by a read the problem map
    follows)``, or ``(None, False)`` (`Problem._watch`'s `sure` and `assumed`): a slot is read where a
    field of the component it holds is"""
    if address in sure:
        return sure[address], True
    if address in assumed:
        return assumed[address], False
    obj = graph.instance(address[0])
    held = getattr(obj, "__dict__", {}).get(address[1]) if obj is not None else None
    if isinstance(held, configuration.Configuration):
        uid = graph.uid(held)
        names = [f.name for f in attrs.fields(type(held))]
        for reads, followed in ((sure, True), (assumed, False)):
            for name in names:
                if (uid, name) in reads:
                    return reads[(uid, name)], followed
    return None, False


def _label(entries, key) -> str:
    """the name of the field the change log `entries` logs at `key`, for a message"""
    obj, name, _old = entries[key]
    return f"{getattr(obj, 'name', type(obj).__name__)}.{name}"


def _labels(entries, changes) -> list:
    """the names of the first fields of `changes` (by where `entries` logs them), for a message"""
    return [_label(entries, key) for key, _was, _now in changes[:6]]


def _record(problem, name, entries):
    """add `entries` (address -> the name it was given by) to the record `name` of `problem`
    (`Problem._wrote`, `Problem._lost`); each time the record doubles, the entries of objects gone are
    dropped (a component made again at every step is a new address each time)"""
    if not entries:
        return
    record = problem.__dict__.setdefault(name, {})
    record.update(entries)
    limits = problem.__dict__.setdefault("_limits", {})
    if len(record) > limits.get(name, 64):
        for address in [a for a in record if graph.instance(a[0]) is None]:
            del record[address]
        limits[name] = 2 * max(32, len(record))


def _set_aside_unread(sesh):
    """the fields armed at the last step and never read (`_watch_after`): their warnings wait for the
    end of the run (`Problem._warn_armed_unread`), one a message"""
    armed, unread = sesh._armed_keys, sesh._unread
    if unread:
        for address in sorted(armed):
            if address in unread:
                sesh._never_read.setdefault(unread[address], None)
        unread.clear()
    armed.clear()


def _fingerprint(value, numbers):
    """a short stand-in for a value, equal for equal values (NaN in the same place too)"""
    if numbers is not None:
        data = np.ascontiguousarray(numbers).tobytes()
        return numbers.shape, hashlib.blake2b(data, digest_size=16).digest()
    try:
        hash(value)
        return value
    except Exception:
        return id(value)


# TODO: output options extend_dataframe=True,return_dataframe=True,condensed_dataframe=True,return_system=True,return_problem=True,return_df=True,return_data=True
# TODO: connect save_data() output to _data table.
# TODO: move dataframe mixin here, system should return a dataframe, and the problem should be able to save data to the dataframe, call this class Problem(). With default behavior it could seem like a normal dataframe is returned on problem.return(*state,exit,revert...)


# Special exception classes handled in exit
class IllegalArgument(Exception):
    """an exception to exit the problem context as specified"""

    pass


class ProblemExit(Exception):
    """an exception to exit the problem context, without error"""

    revert: bool
    prob: "ProblemExec"

    def __init__(self, prob: "ProblemExec", revert: bool = None):
        self.revert = revert
        self.prob = prob

    def __str__(self) -> str:
        return f"ProblemExit[{self.prob}|rvt={self.revert}]"


class ProblemExitAtLevel(ProblemExit):
    """an exception to exit the problem context, without error"""

    level: str

    def __init__(self, prob: "ProblemExec", level: str, revert=None):
        assert level is not None, "level must be defined"
        assert isinstance(level, str), "level must be a string"
        self.prob = prob
        self.level = level.lower()
        self.revert = revert

    def __str__(self) -> str:
        return f"ProblemExit[{self.prob}|lvl={self.level}|rvt={self.revert}]"


# TODO: develop subproblem strategy (multiple root cache problem in class cache)
# TODO: determine when components are updated, and refresh the system references accordingly.
# TODO: Map attributes/properties by component key and then autofix refs! (this is a big one), no refresh required. Min work
# TODO: component graph with pyee anything changed system to make a lazy observer system.
# TODO: plot levels to manage report output (with pdf graph publishing)
#: the selection options that name things: given as any iterable, they are a list
NAME_OPTIONS = (
    "combos",
    "ign_combos",
    "only_combos",
    "slv_vars",
    "activate",
    "deactivate",
)


def _kept_time_moved(entries) -> str:
    """what to add to a settle diagnostic when a transient kept in the pass moved the time: a
    procedure that keeps a transient marches further at every pass"""
    if not any(key[1] == TIME_KEY for key in entries):
        return ""
    return (
        " A kept transient (simulate(revert=False)) moved the time in these passes: a procedure "
        "that keeps one marches further at every pass, so what it computes changes with the pass; "
        "let the transient put itself back, or march it outside the pre phase."
    )


def output_times(start, end, dt) -> np.ndarray:
    """the times a transient records a row at: every `dt` from `start` before `end`, and `end`
    (a time within round-off of `end` is `end`)"""
    n = int(np.floor((end - start) / dt + 1e-9))
    times = start + dt * np.arange(n + 1)
    times = times[times < end - 1e-9 * dt]
    return np.append(times, end)


# Kept bindings: a problem's references (binding.bind) are bound once per arrangement of its root
# and kept on the root, so the next problem on the same arrangement and options takes them instead
# of walking and binding the tree again. What a problem makes of a binding (its unknowns, objective
# and equations, constraints) is its own and made every time.
def _frozen(value):
    """`value` as part of a key: lists and tuples as tuples, dicts and sets in one order, anything
    else with its type (True, 1 and numpy.True_ compare equal, but an option tested for True itself
    tells them apart); TypeError when it is no key"""
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    if isinstance(value, Mapping):
        return ("{}", tuple(sorted((repr(k), _frozen(v)) for k, v in value.items())))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(repr(_frozen(v)) for v in value)))
    hash(value)
    return (type(value), value)


def _arrangement(system):
    """what a binding of `system` rests on among its objects: every object it reaches by name and
    uid (an empty slot by name), the members of every collection among them (a signal into one
    fans to each member, wide or not), whether a collection is wide and the current member of one
    that is not, a state-space part's states, inputs and outputs, and which of each object's
    declarations are active; None when an object makes its references from what it computes
    (``volatile_references``)"""
    out = []
    for prefix, comp in graph.walk(system, members=True, empty=True):
        if comp is None:
            out.append((prefix, None))
            continue
        if getattr(comp, "volatile_references", False):
            return None
        out.append((prefix, graph.uid(comp)))
        if is_collection(comp):
            wide = bool(getattr(comp, "wide", True))
            key = None
            if not wide:
                key = comp.current_item if comp.current_item is not None else comp._first_item_key
            member = comp.data[key] if key is not None else None
            out.append((prefix, wide, key, None if member is None else graph.uid(member)))
        states = getattr(comp, "dynamic_state_vars", None)
        if states is not None:  # a state-space part: the lists it binds (an instance may change them)
            inputs, outputs = comp.dynamic_input_vars, comp.dynamic_output_vars
            out.append((prefix, tuple(states), tuple(inputs or ()), tuple(outputs or ())))
        for kind in ("signals", "solvers", "transients"):
            found = getattr(comp, kind, None)
            if found:
                out.append((prefix, kind, tuple(inst.is_active() for inst in found.values())))
    return tuple(out)


def _binding_key(sesh):
    """the key a binding for `sesh` is kept under on its root: the classes (their generation), the
    arrangement of its objects, the options a binding reads and whether it binds dynamics; None
    when no binding of it is kept (a problem that adds unknowns by name, `add_vars`, binds each
    time)"""
    if sesh._slv_kw.get("add_vars"):
        return None  # (bind declares the unknowns it adds anew, each time)
    arrangement = _arrangement(sesh.system)
    if arrangement is None:
        return None
    try:
        options = _frozen({k: v for k, v in sesh._slv_kw.items() if k not in _UNBOUND_OPTIONS})
    except TypeError:
        return None
    return (graph.generation, arrangement, options, bool(sesh.check_dynamics))


def _kept(system, key):
    """the binding kept on `system` under `key`, or None"""
    store = system.__dict__.get("_bindings")
    if store is None or store[0] != system.__dict__.get("_uid"):
        return None
    found = store[1].get(key)
    if found is not None:
        store[1].move_to_end(key)
    return found


def _keep(system, key, bound):
    """keep `bound` on `system` under `key`. It goes with the object; a copy is another object
    (another uid) and keeps its own (`TabulationMixin.__getstate__` leaves these out of a copy)."""
    u = graph.uid(system)
    store = system.__dict__.get("_bindings")
    if store is None or store[0] != u:
        store = system.__dict__["_bindings"] = (u, OrderedDict())
    store[1][key] = bound
    while len(store[1]) > KEPT_BINDINGS:
        store[1].popitem(last=False)


def _own(bound) -> tuple:
    """a problem's own copy of a binding: the tables a problem changes (its selection named at the
    call, the unknowns it leaves to the problems around it) are its own; the references in them are
    shared"""
    records, numbers, solver = bound
    solver = dict(solver)
    for part in ("attrs", "type", "skipped"):
        table = solver.get(part)
        if isinstance(table, dict):
            solver[part] = {k: v.copy() if isinstance(v, (dict, list)) else v for k, v in table.items()}
    if isinstance(solver.get("missing"), dict):
        solver["missing"] = dict(solver["missing"])
    return records, numbers, solver


def _binding_difference(kept, made, path=""):
    """where the binding `kept` differs from `made` (a path into the tables), or None: every table's
    names in order, a reference by its address, a declaration instance by its owner and its
    declaration's name, anything else itself"""
    from engforge.attributes import AttributeInstance

    if isinstance(kept, Ref) and isinstance(made, Ref):
        if kept.key_override or made.key_override:  # a function, made anew by each declaration
            name = lambda r: getattr(r.key, "__qualname__", r.key)
            same = kept.comp is made.comp and name(kept) == name(made)
            return None if same else f"{path}: {kept!r} != {made!r}"
        return None if kept.address == made.address else f"{path}: {kept.address} != {made.address}"
    if isinstance(kept, RefFan) and isinstance(made, RefFan):
        return _binding_difference(list(kept.refs), list(made.refs), path)
    if isinstance(kept, AttributeInstance) and isinstance(made, AttributeInstance):
        same = type(kept) is type(made) and kept.system is made.system
        same = same and getattr(kept.class_attr, "__name__", None) == getattr(made.class_attr, "__name__", None)
        return None if same else f"{path}: {kept!r} != {made!r}"
    if isinstance(kept, Mapping) and isinstance(made, Mapping):
        # (an empty table is as good as none: the declaration families a binding lists come and go
        # with the classes defined, each Signal.define one, not with the model)
        held = lambda m: [k for k, v in m.items() if not (isinstance(v, (Mapping, list, tuple)) and not v)]
        if held(kept) != held(made):
            return f"{path}: names {held(kept)} != {held(made)}"
        for k in held(kept):
            found = _binding_difference(kept[k], made[k], f"{path}.{k}")
            if found:
                return found
        return None
    if isinstance(kept, (list, tuple)) and isinstance(made, (list, tuple)):
        if len(kept) != len(made):
            return f"{path}: {len(kept)} items != {len(made)}"
        for i, (a, b) in enumerate(zip(kept, made)):
            found = _binding_difference(a, b, f"{path}[{i}]")
            if found:
                return found
        return None
    if kept is made or (type(kept) is type(made) and isinstance(kept, (str, int, float, bool)) and kept == made):
        return None
    return f"{path}: {kept!r} is not {made!r}"


def _lay_out_pre_pass(sesh) -> tuple:
    """the pass of pre signals of a build: each selected pre signal in declaration order, with the
    root its target copies when it copies a field (the root of its class, `_aliases`), else None
    (the signal reads its source and writes its target itself, `apply`)"""
    aliases = sesh._aliases
    out = []
    for sig in ((sesh._sys_refs.get("attrs") or {}).get("signal.signal") or {}).values():
        if sig.mode not in ("pre", "both"):
            continue
        root = None
        if aliases and _is_field(sig.source):
            leaves = _leaves(sig.target)
            root = aliases.get(leaves[0].address) if leaves else None
        out.append((sig, root))
    return tuple(out)


def _rate_plan(pbx, intl_refs) -> tuple:
    """a march's rates laid out once per build and set of states: (the states, the build's tables,
    each state's position by name, (position or None, integrator) in declaration order, (name,
    component) of each dynamic component)"""
    index = {p: i for i, p in enumerate(intl_refs)}
    integrators = tuple(
        (index.get(_state_name(name, trdct)), trdct) for name, trdct in pbx.integrators.items()
    )
    return (intl_refs, pbx.sesh._sys_refs, index, integrators, tuple(pbx.dynamic_comps.items()))


class ProblemExec:
    """
    Represents the execution context for a problem in the system. The ProblemExec class provides a uniform set of options for managing the state of the system and its solvables, establishing the selection of combos or de/active attributes to Solvables. Once once created any further entracnces to ProblemExec will return the same instance until finally the last exit is called.

    ## params:
    -  _problem_id: a unique id per context (root or sub); None means uninitialized.
       Rootness is `is_root` (parent is None), not the id.

    """

    # TODO: convert this to a system based cache where there is a unique problem for each system instance. On subprobem copy a system and add o dictionary.
    class_cache = None  # ProblemExec is assigned below

    # this class, wide, dont redefine it pls
    problems_dict = weakref.WeakValueDictionary()

    # stack of active roots below the current one (process-wide). `.session` is
    # the top; entering a new root pushes the previous, exiting pops it back, so
    # roots nest LIFO instead of a later root clobbering an earlier one.
    _root_stack = []

    system: "System"
    session: "ProblemExec"
    session_id = None

    # the enclosing context (None for a root); set in __init__
    parent = None

    # problem state / per level
    problem_id = None
    # what changed since this context was entered (configuration.scope_open); None unless open
    _changes = None
    # what a root owns while it is open (problem_graph.open): its scope (uid -> object, what its
    # system reaches, growing with what comes into it), its change logs (its contexts' and its
    # evaluations', innermost last), its stamps (uid -> the last write to it, or, for an object
    # whose cached values were read in it (`_cached`), to what it reaches), the objects whose
    # cached values depend on a written one (`_dependents`, uid -> uids, for one structure), its token
    _scope = None
    _logs = None
    _stamps = None
    # the unknowns, equations and objectives (name -> "min" | "max") this problem was given by name
    # at the call (_named_at_call)
    _named_vars = ()
    _named_zeros = ()
    _named_objs = {}
    _combos_given = False  # combos= was given at the call
    _opening_case = None  # the case a root opened with, until its first point takes it
    # named at the call with no combos=: of the signals and procedures tagged with combos it has
    # none (the untagged ones are in every problem)
    _only_untagged = False
    # the unknowns its selection gave that the problems around it solve: left to them (name -> the
    # problem that solves it; _leave_unknowns_around)
    _left_out = {}
    # the warnings of the problems run inside it left with no unknown, each given once: (the class
    # of their system, the unknowns left out) (_leave_unknowns_around)
    _said_left_out = frozenset()
    # passes of signals and procedures so far: the results of the problems run inside a case are
    # those of its latest pass (Case.children), not those of the refresh after a revert
    _passes = 0
    _refreshing = False
    _cached = None
    _dependents = None
    _dependents_at = None
    _token = 0
    _opened_at = 0
    # a problem that integrates or solves dynamics counts the writes to a dynamic component's
    # parameters: its matrices are rebuilt when the count moved
    _dynamic = False
    _dynamics = 0
    # does one pass of signals and procedures settle this problem: None while it is being checked,
    # then True, or False for good (see _propagate_settled); `_verified` holds the unknowns checked
    _settled = None
    _verified = ()
    # field-to-field signals make one quantity of several fields: {target address: root Ref}, the
    # root being the field no such signal writes; and {merged unknown name: the name it joined}
    _aliases = {}
    _var_alias = {}
    _bound = {}  # {target address: signal name} written from a property in the pre phase
    _pre_pass = None  # the pass of pre signals laid out by the build (`_lay_out_pre_pass`)
    _rate_plan = None  # a march's rates laid out for its build and states (`_rate_plan`)
    _armed_keys = None  # the fields armed after a reverting child (`_watch_after`), this step
    _unread = None  # those of them the map only assumes the answer reads -> the warning if never read
    _never_read = None  # the warnings of those never read at the steps before, this run
    _pending = None  # fields a child of this step put back that the answer surely reads -> what stops
    _own = None  # the addresses the problem writes itself at every point (`Problem._own_addresses`)
    _writes_checked = None  # the build (and kind) `_check_signal_writes` last passed
    entered: bool = False
    exited: bool = False

    # solution control (point to singleton/subproblem via magic getattr)
    _last_time: float = 0
    _time: float = 0
    _dt: float = 0
    #: a transient is marching what this problem holds: it reads `_time` (graph.clock). Otherwise
    #: it reads the time it was left at
    _clocked: bool = False
    _procedures: dict
    _each_procedures = {}  # the selected step code (`@Solver.procedure(mode="each")`)
    _children = ()  # the problems a problem runs at each of its steps (`pb.<verb>(...)`)
    _problem = None  # the Problem a root context was opened by (None: a context opened directly)
    _stepping = None  # a root a loop steps: a weak reference to the loop (`Steps`)
    _child_terms = None  # {child name: [(option, expression, value)]}: what obj= / zeros= read
    _dropped = None  # its loop, dropped when it could not be left: left once this is innermost
    _at_points = False  # a root whose problem runs its points now (they may be paused at a step)
    _needs_tell = False  # named at the call with nothing to solve for: its loop tells the objective
    _sys_refs: dict
    _slv_kw: dict
    _data: list
    _weights: dict
    _dxdt: float
    _run_start: float
    _run_end: float
    _run_time: float
    _converged: bool

    # Interior Context Options
    save_on_exit: bool = False
    level_name: str = None  # target this context with the level name
    level_number: int = 0  # TODO: keep track of level on the global context
    revert: bool = True  # put back what changed when the context exits
    fail_revert: bool = True
    exit_on_failure: bool = True
    opt_fail: bool = True
    success_thresh = (
        1e6  # if system has `success_thresh` it will be assigned to the context
    )
    # the input point this context writes when it is entered (a verb's point)
    _point = None
    # (write count, clock) when the post phase last ran: it runs once per state
    _posted_at = None
    run_solver: bool = (
        False  # for transient #i would love this to be=true, but there's just too much possible variation in application to make it so without some kind of control / continuity strategy. Dynamics are natural responses anyways, so solver use should be an advanced case for now (MPC/Filtering/ect later)
    )

    #FIXME: is this needed?
    def __getattr__(self, name):
        """
        This is a special method that is called when an attribute is not found in the usual places, like when interior contexts (anything not the root (session_id=True)) are created that dont have the top level's attributes. some attributes will look to the parent session
        """

        # interior contexts resolve the shared root_possible names from their
        # OWN root (parent chain), not the process-global session. `parent` has
        # a class default so this never recurses through __getattr__.
        if self.parent is not None and name in root_possible:
            root = self.root
            if name.startswith("_"):
                return getattr(root, name)
            elif name in root_defined:
                return getattr(root, "_" + name)

        if name in root_defined:  # public interface
            # self.info(f'get root fallback {name}')
            return self.__getattribute__("_" + name)

        # Default behaviour
        return self.__getattribute__(name)

    def __init__(self, system, kw_dict=None, *, point=None, **opts):
        """
        Initializes the ProblemExec.

        #TODO: exit system should abide by update / signals options

        #TODO: provide data storage options for dataframe / table storage history/ record keeping (ss vs transient data)

        #TODO: create an option to copy the system and run operations on it, and options for applying the state from the optimized copy to the original system

        :param system: The system to be executed.
        :param point: an input point ({key: value}) written onto the system when the context is
            entered, before it is brought up to date (a verb's point)
        :param kw_dict: A keyword argument dictionary to be parsed for solver options, and removed from the outer context. Changes are made to this dictionary, so they are removed automatically from the outer context, and thus no longer passed to interior vars.
        :param dxdt: The dynamics integration method. Default is None meaning that dynamic vars are not considered for minimization unless otherwise specified. Steady State can be specified by dxdt=0 all dynamic vars are considered as solver variables, with the constraint that their rate of change is zero. If a dictionary is passed then the dynamic vars are considered as solver variables, with the constraint that their rate of change is equal to the value in the dictionary, and all other unspecified rates are zero (steady).

        #### Solver Selection Options
        :param combos: The selection of combos. Default is '*' (select all).
        :param  ign_combos: The combos to be ignored.
        :param  only_combos: The combos to be selected.
        :param  slv_vars: The selection of solvables. Default is '*' (select all).
        :param  add_vars: The solvables to be added to the solver.
        :param  only_active: Whether to select only active items. Default is True.
        :param  activate: The solvables to be activated.
        :param  deactivate: The solvables to be deactivated.
        :param  revert: put back every field changed inside the context when it exits. Default
            True, inside another context too.
        :param  fail_revert: put back what changed when the context exits on an error. Default True.
        :param  exit_on_failure: Whether to exit on failure, or continue on. Default is True.
        """

        self._thread = threading.get_ident()
        self._check_thread()
        _leave_dropped()  # a loop dropped in its step is left before this one opens

        if kw_dict is None:
            # kw_dict is stateful so you can mix system & context args together, and ensure context args are removed. in the case this is unused, we'll create an empty dict to avoid errors
            kw_dict = {}
        refuse_removed_options(system, opts, kw_dict)

        # temp solver storage #TODO
        # self.solver_hist = expiringdict.ExpiringDict(100, 60)

        if self.log_level < 5:
            if hasattr(self.class_cache, "session"):
                self.debug(
                    f"subctx{self.level_number}|  keywords: {kw_dict} and misc: {opts}"
                )
            else:
                self.debug(f"context| keywords: {kw_dict} and misc: {opts}")

        # special cases for parsing
        # parse the options to change behavior of the context
        level_name = None
        if opts and "level_name" in opts:
            level_name = opts.pop("level_name").lower()
        if kw_dict and "level_name" in kw_dict:
            level_name = kw_dict.pop("level_name").lower()

        # force a NEW independent root even when another is active (multi-tree);
        # a forced root establishes its own system, so a different system is ok
        force_root = bool(opts.pop("root", False))
        if kw_dict and "root" in kw_dict:
            force_root = bool(kw_dict.pop("root")) or force_root
        # the loop that steps a root (`Steps`): known before the problem is built (_named_at_call)
        stepping = opts.pop("stepping", None)

        # solver min-args wrt defaults
        min_kw = None
        if opts and "min_kw" in opts:
            min_kw = opts.pop("min_kw")
        if kw_dict and "min_kw" in kw_dict:
            min_kw = kw_dict.pop("min_kw")

        self._min_kw_given = dict(min_kw or {})  # as given: it wins over run_config

        # Merge kwdict(stateful) and opts (current level)
        # solver vars should be static for a problem and subcontexts, however the default vars can change. Subproblems allow for the solver vars to be changed on its creation.
        opt_in, opt_out = {}, {}
        if opts:
            # these go to the context instance optoins
            opt_in = {k: v for k, v in opts.items() if k in dflt_parse_kw}
            # these go to system establishment
            opt_out = {k: v for k, v in opts.items() if k not in opt_in}

        if kw_dict is None:
            kw_dict = {}

        else:
            # these go to the context instance optoins
            kw_in = {k: v for k, v in kw_dict.items() if k in dflt_parse_kw}
            opt_in.update(kw_in)
            kw_out = {k: v for k, v in kw_dict.items() if k not in opt_in}
            # these go to system establishment
            opt_out.update(kw_out)
            # remove problem options from dict (otherwise passed along to system!)
            for k in kw_in:
                kw_dict.pop(k)

        # Define the handiling of rate integrals
        # (kw_dict wins if both given; the old elif-less chain clobbered an
        #  opts-supplied dxdt back to None, silently disabling dynamics for
        #  any caller passing dxdt as a keyword — e.g. simulate)
        dxdt = None  # by default dont consider dynamics
        if "dxdt" in opts and opts["dxdt"] is not None:
            dxdt = opts.pop("dxdt")
        if "dxdt" in kw_dict and kw_dict["dxdt"] is not None:
            dxdt = kw_dict.pop("dxdt")

        if dxdt is not None and dxdt is not False:
            if dxdt == 0:
                pass
            elif dxdt is True:
                pass
            elif isinstance(dxdt, dict):  # dxdt is a dictionary
                # provide a set of values or function to have the solver solve for
                pass
            else:
                raise IllegalArgument(f"bad dxdt value {dxdt}")

        # Check if there is an existing problem session, else create it.
        # `force_root` bypasses nesting to start an independent root (multi-tree).
        if hasattr(self.class_cache, "session") and not force_root:
            # mirror the state of session (exactly)
            copy_vals = {
                k: v
                for k, v in self.class_cache.session.__dict__.items()
                if k in dflt_parse_kw or k in transfer_kw
            }
            self.__dict__.update(copy_vals)
            self._problem_id = next(_ids)
            # the enclosing active context is this context's parent; the root is
            # the top of that chain (parent is None). Rootness is `is_root`.
            self.parent = self.class_cache.session
            self.problems_dict[self._problem_id] = self  # carry that weight
            self.session_id = next(_ids)

            # error if the system is different (it shouldn't be!)
            if self.system is not system:
                # TODO: subproblems allow different systems, but the top level should be the same
                # idea - use (system,pid) as key for problems_dict, (system,True) would be root problem. This breaks checking for `class_cache.session` though one could gather that from the root problem key`
                raise IllegalArgument(
                    f"the active problem is on {type(self.system).__name__}, not on "
                    f"{type(system).__name__}: a problem opened inside this run was left open (a "
                    f"procedure or a block that enters a problem must leave it: `with pb:`, or run "
                    f"it by calling it)"
                )

            # modify things from the input
            if level_name is None:
                # your new id
                self.level_name = "ctx_" + str(int(self._problem_id))[0:15]
            else:
                self.level_name = level_name

            # register under the resolved level_name
            self.class_cache.session._prob_levels[self.level_name] = self

            if opt_in:
                self.__dict__.update(opt_in)  # level options ASAP
            if "revert" not in opt_in:
                self.revert = True  # a block puts back what it changed unless told to keep it
            self._point = point
            if log.log_level < 5:
                self.msg(f"setting execution context with {opt_in}| {opt_out}")

        else:
            # add the prob options to the context and establish system
            self.__dict__.update(opt_in)
            self._problem_id = next(_ids)  # unique, even across roots
            self.parent = None  # root of the problem tree (rootness = is_root)
            self.problems_dict[self._problem_id] = self  # carry that weight
            self._prob_levels = {}
            self._converged = None
            self._dxdt = dxdt
            self._stepping = stepping
            # the structure epoch the references were built at (None: never built)
            self._structure_seen = None
            self.reset_data()

            # supply the level name default as top if not set
            if level_name is None:
                self.level_name = "top"
            else:
                self.level_name = level_name

            # the clock is the system's: a new problem starts at the time its system reads
            self._time = self._last_time = graph.time(system)

            self._point = point
            try:
                self.establish_system(system, kw_dict=kw_dict, **opt_out)
            except BaseException:
                self.problems_dict.pop(self._problem_id, None)  # it never started
                raise

        if log.log_level < 10:
            self.info(f"new execution context for {system}| {opts} | {self._slv_kw}")

        elif log.log_level <= 3:
            self.msg(f"new execution context for {system}| {self._slv_kw}")

    def reset_data(self):
        """reset the result storage: a Result owns the run's Cases; rows are
        recorded explicitly on the ACTIVE case (tabulation lives OUT of the
        context/object interface — see engforge/results.py)"""
        from engforge.results import Result

        self._result = Result(system=getattr(self, "_system", None))
        self._active_case = self._opening_case = self._result.new_case({})

    def begin_case(self, inputs: dict = None):
        """start a new Case (one input-matrix point) on this run's Result; all
        subsequent row recording targets it. Returns the Case.

        The first point takes the case the run opened with, when nothing recorded a row on it
        (what ran before any point, in the block of a `with`, stays with it). Every other point
        has a case of its own: a point that failed and recorded nothing keeps its case, with its
        inputs."""
        sesh = self.sesh
        prev = sesh._active_case
        if prev is not None and prev is sesh._opening_case and not prev.rows:
            sesh._opening_case = None
            if inputs:
                prev.inputs.update(inputs)
            return prev
        sesh._opening_case = None
        sesh._active_case = sesh._result.new_case(inputs or {})
        return sesh._active_case

    @property
    def result(self):
        """this run's Result (all cases)"""
        return self.sesh._result

    @property
    def active_case(self):
        return self.sesh._active_case

    @property
    def data(self):
        """the ACTIVE case's rows (legacy dict-shaped reader)"""
        return self.sesh._active_case.rows

    def establish_system(self, system, kw_dict, **kwargs):
        """caches the system references, and parses the system arguments"""
        from engforge.solver import SolverMixin
        from engforge.system import System

        self.system = system
        if hasattr(self, "_result"):
            self._result.system = system  # for dataframe column formatting

        # pass args without creating singleton (yet)
        self.session_id = next(_ids)
        self._run_start = datetime.datetime.now()
        self.name = system.name + "-" + str(self.session_id)[:8]

        if log.log_level < 5:
            self.info(f"establish {system}| {kw_dict} {kwargs}")

        assert isinstance(
            self.system, SolverMixin
        ), "only solveable interfaces are supported for execution context"
        # this problem is now the system's last (its results: `last_result`, `dataframe`); an
        # enclosing problem puts the one before back when it reverts
        configuration.log_old(system, "_last_context", system.__dict__.get("_last_context"))
        self.system._last_context = self

        held = getattr(self.system, "success_thresh", None)
        if isinstance(held, (int, float, np.integer, np.floating)) and not isinstance(held, bool):
            self.success_thresh = float(held)  # (the system's own, a numpy number too)
        # Run configuration (optimizer method/tol/options); default is empty.
        # run_config is a recognized context kwarg (dflt_parse_kw), so it is
        # already stripped from the input matrix and set on self.
        from engforge.run_config import RunConfig

        self._run_config = RunConfig.from_dict(getattr(self, "run_config", None))

        # a problem named at the call (vars=, obj=, zeros=) takes declarations only from combos given with it
        self._combos_given = "combos" in kw_dict or "combos" in kwargs
        # Extract solver vars and set them on this object, they will be distributed to any new further execution context's via monkey patch above
        in_kw = self.get_extra_kws(kwargs, slv_dflt_options, use_defaults=False)
        self._slv_kw = self.get_extra_kws(kw_dict, slv_dflt_options, rmv=True)
        self._slv_kw.update(in_kw)  # update with input!
        for name in NAME_OPTIONS:  # names given as any iterable (dict keys, an array, a generator)
            given = self._slv_kw.get(name)
            if given is not None and not isinstance(given, (str, list, tuple)):
                if hasattr(given, "__iter__") and not isinstance(given, Mapping):
                    self._slv_kw[name] = list(given)

        # the last validation: classes registered since the last problem are verified, and the
        # paths declarations take through what is held are checked against the objects that are
        # there (once per structure of the system)
        graph.verify(system)

        self.compile()

        # Get solver weights
        self._weights = self._slv_kw.get("weights", None)

        # Grab inputs and set to system
        for k, v in dflt_parse_kw.items():
            if k in self._slv_kw:
                setattr(self, k, self._slv_kw[k])

        if log.log_level < 5:
            self.msg(f"established sys context: {self} {self._slv_kw}")

    @property
    def is_root(self) -> bool:
        """True for the top of a problem tree (no enclosing context)."""
        return self.parent is None

    @property
    def root(self) -> "ProblemExec":
        """the top of this context's parent chain (self if already root)."""
        node = self
        while node.parent is not None:
            node = node.parent
        return node

    @property
    def dynamics_updated(self) -> bool:
        """True when a field of a dynamic component changed since the dynamics matrices were built"""
        sesh = self.sesh
        return getattr(sesh, "_dynamics_seen", None) != sesh._dynamics

    @property
    def tree_always_save(self):
        """True when any component in the tree has stochastic properties
        (`always_save_data`) — rows then record regardless of change tokens.
        Computed once per root; reset by `compile` (structural change)."""
        sesh = self.sesh
        tas = getattr(sesh, "_tree_always_save", None)
        if tas is None:
            sys = sesh.system
            tas = any(getattr(c, "always_save_data", False) for _, c in parts(sys))
            sesh._tree_always_save = tas
        return tas

    @property
    def sesh(self):
        """caches the property for the session"""
        if hasattr(self, "inst_sesh"):
            return self.inst_sesh
        sesh = self.get_sesh()
        return sesh

    def get_sesh(self, sesh=None):
        """resolve the owning session (root) for this context.

        Resolution follows this context's OWN parent chain (`self.root`) rather
        than the process-global `class_cache.session`, so it is correct per
        problem tree. In the single-active-tree world these are the same object;
        the parent pointer is what lets trees resolve independently."""
        out = sesh
        if not sesh:
            if self.is_root:
                out = self  # a root owns itself (even if another root is active)
            elif self.parent is not None:
                out = self.root  # interior -> its own root via the parent chain
            elif hasattr(self.class_cache, "session"):
                out = self.class_cache.session  # safety net (no parent yet)
        if out:
            self.inst_sesh = out
        return out

    # Update Methods
    def compile(self, sesh=None, force=False) -> bool:
        """build the problem's declarations and references from the tree as it is now. Does nothing
        and returns False while the structure is the one they were built from. The structure is
        every slot's component, every collection's members and its active item."""
        sesh = sesh if sesh is not None else self.sesh
        if not force and sesh._structure_seen == graph.structure:
            return False

        if self.log_level < 5:
            self.info(f"compile")

        # what the declarations name is checked against the structure as it is now
        graph.verify(sesh.system)
        seen = graph.structure  # recorded below, once the build is complete
        sesh._tree_always_save = None  # recomputed lazily

        # a declaration resolves its references when its owner is built: resolve them again so
        # they follow a component that was swapped since
        volatile = False
        for _, conf in declaring(sesh.system):
            for kind in ("signals", "solvers", "transients"):
                for inst in (getattr(conf, kind, None) or {}).values():
                    inst.compile()
            volatile = volatile or bool(getattr(conf, "volatile_references", False))
        # a component that builds its references from what it has just computed: they are
        # gathered again before every row (see gather_record_refs)
        sesh._volatile_refs = volatile

        # the references of the tree as it is now: one walk (binding.bind) per arrangement of its
        # objects and options, kept on the root for the next problem on the same (`_kept`)
        key = None if volatile else _binding_key(sesh)
        bound = _kept(sesh.system, key) if key is not None else None
        if bound is None:
            bound = bind(sesh.system, sesh._slv_kw, check_dynamics=sesh.check_dynamics)
            if key is not None:
                _keep(sesh.system, key, bound)
        elif VERIFY_JIT:
            made = bind(sesh.system, sesh._slv_kw, check_dynamics=sesh.check_dynamics)
            found = _binding_difference(tuple(bound), tuple(made), "binding")
            if found:
                raise CompileCacheError(
                    f"the binding kept for {sesh.system.identity} differs from the one its tree "
                    f"gives now, at {found}"
                )
        sesh._all_refs, sesh._num_refs, sesh._sys_refs = _own(bound)
        sesh._named_at_call(sesh=sesh)
        sesh.refresh_procedures(sesh=sesh)
        sesh.update_dynamics(sesh=sesh)

        # Problem Variable Definitions: an unknown on any name of a signal class is its root
        sesh._aliases = sesh._signal_classes(sesh=sesh)
        sesh._pre_pass = _lay_out_pre_pass(sesh)
        sesh._leave_unknowns_around(sesh=sesh)
        sesh.Xref = sesh._condensed_vars(sesh=sesh)

        # Loud naming contract: every solver unknown must exist in the refs an x is written
        # through. Naming drift between the solver alias and the records (binding.bind) would drop every
        # x write (jac=0, the solver "converges" to the start value), so fail here instead.
        _refset = sesh.all_comps_and_vars
        # a lifted unknown (C2) writes through its LiftRef.apply to a real field, not under its own
        # scoped name, so it is exempt from the records-refset check
        _missing = [
            k for k, r in sesh.Xref.items() if not isinstance(r, LiftRef) and k not in _refset
        ]
        if _missing:
            raise IllegalArgument(
                f"solver var(s) {_missing} missing from the state refset -- "
                f"X writes would be silently dropped (dead gradient). Known "
                f"settable refs: {sorted(k for k in _refset)[:20]}..."
            )

        cons = {}  # TODO: parse additional constraints
        sesh.constraints = sesh.sys_solver_constraints(cons)
        sesh._diagnose_missing_targets(sesh=sesh)
        # only now: a build that raised is tried again by the next compile
        sesh._structure_seen = seen
        return True

    def _named_at_call(self, sesh=None):
        """``vars=``, ``obj=`` and ``zeros=`` name this problem's unknowns, objective and equations
        by path. A problem named this way has only what is named, plus what a ``combos=`` given at
        the call selects (the declarations a plain call selects by default are not in it; signals
        and procedures follow the combos as always). A named part replaces that part of the
        selection.

        A named unknown is the one declared on that field, with every bound declared on it whatever
        their combos; a field no declaration names is an unknown without bounds. An objective is
        minimized (``kind="max"``: maximized); an equation is its path equal to zero."""
        from engforge.attr_solver import Solver, SolverInstance

        sesh = sesh if sesh is not None else self.sesh
        kw, system = sesh._slv_kw, sesh.system
        attrs = sesh._sys_refs["attrs"]
        types = sesh._sys_refs["type"].setdefault("solver", {})
        sesh._named_vars = sesh._named_zeros = ()
        sesh._named_objs = {}
        sesh._only_untagged = False
        sesh._needs_tell = False
        sesh._child_terms = {}
        parts = ("solver.var", "solver.obj", "solver.eq", "solver.ineq")
        if all(kw.get(option) is None for option in ("vars", "obj", "zeros")):
            if kw.get("kind") is not None:
                raise IllegalArgument(f"kind={kw['kind']!r} goes with an objective named with obj=")
            return
        if not sesh._combos_given:
            for part in parts:
                attrs[part] = {}
            # signals and procedures tagged with combos are selected by combos too: such a problem
            # has the untagged ones (physics, in every problem) and no others
            sesh._only_untagged = True
            signals = attrs.get("signal.signal") or {}
            tagged = lambda s: getattr(getattr(s, "signal", None), "tagged", False)
            for name in [n for n, s in signals.items() if tagged(s)]:
                for part in ("signal.target", "signal.source", "signal.signal"):
                    (attrs.get(part) or {}).pop(name, None)

        def names_of(option) -> list:
            given = kw.get(option)
            if given is None:
                return []
            given = given if isinstance(given, (list, tuple)) else [given]
            for name in given:
                if not isinstance(name, str) or not name:
                    raise IllegalArgument(
                        f"{option}= names fields or properties by their path, got {name!r}"
                    )
            return list(dict.fromkeys(given))

        def located(option, name):
            expr = _read_option(option, name)
            if not (expr.is_path and _is_value_of(system, name.partition(".")[0])):
                return sesh._expression_ref(option, expr)  # an expression, or a child's value
            try:
                ref = graph.locate(system, name)
            except KeyError:  # a path that names nothing, or a value of a component's step code's
                if _step_code_term(system, name) is not None:  # problems (inner.runs.y)
                    return sesh._expression_ref(option, expr)
                ref = None
            if ref is None:
                raise IllegalArgument(
                    f"{option}={name!r}: {system.classname} has no field or property at that path"
                )
            return ref

        names = names_of("vars")
        if names:
            fields = sesh._num_refs["attributes"]  # every number field the system reaches, by path
            states = sesh.integrator_var_refs  # the integrated and dynamic states, by path
            chosen = {}
            for name in names:
                inst = types.get(name)
                if name in states:
                    raise IllegalArgument(
                        f"vars={name!r} is an integrated state: its steady value is solved with "
                        f"dxdt=0, which makes every state an unknown and its rate an equation"
                    )
                if getattr(inst, "slvtype", None) == "var" and inst.var is not None:
                    chosen[name] = inst.var  # the declared unknown, selected by its combos or not
                elif name in fields:
                    types[name] = SolverInstance(Solver.declare_var(name), system)
                    chosen[name] = fields[name].copy()
                else:
                    raise IllegalArgument(
                        f"vars={name!r}: {system.classname} has no number field at that path "
                        f"(an unknown is an int or float field)"
                    )
            attrs["solver.var"] = chosen
            sesh._named_vars = tuple(chosen)

        names = names_of("obj")
        kind = names_of("kind")
        if kind and (not names or len(kind) != 1 or kind[0] not in ("min", "max")):
            raise IllegalArgument(
                f"kind={kw.get('kind')!r}: 'min' or 'max', and it goes with an objective named "
                f"with obj="
            )
        if names:
            attrs["solver.obj"] = {name: located("obj", name) for name in names}
            sesh._named_objs = dict.fromkeys(names, kind[0] if kind else "min")

        names = names_of("zeros")
        if names:
            attrs["solver.eq"] = {name: located("zeros", name) for name in names}
            sesh._named_zeros = tuple(names)

        # what is named must be a problem: an unknown, and something to solve it for (a steady
        # solve of the dynamics, dxdt=, brings its own unknowns and equations)
        if sesh._dxdt in (None, False):
            given = ", ".join(f"{o}={kw[o]!r}" for o in ("vars", "obj", "zeros") if kw.get(o))
            if not attrs.get("solver.var"):
                raise IllegalArgument(
                    f"{given} names no unknown: name them with vars=, or select them with combos="
                )
            if not any(attrs.get(part) for part in parts[1:]):
                if sesh._stepping is None:
                    raise IllegalArgument(
                        f"{given} leaves nothing to solve for: name obj= or zeros=, select them "
                        f"with combos=, or step the problem and tell it the objective at each "
                        f"step (for step in pb: step.tell(value))"
                    )
                sesh._needs_tell = True  # its loop tells it the objective at every step

    def _expression_ref(self, option, expr) -> Ref:
        """a Ref that computes the expression `expr`, given as `option` (obj=, zeros=), at a step
        of this problem: a path of the system is read off it; a child's value (``runs.quality``)
        off the rows of the problems named so that ran at the step (its case's latest pass), as
        `_child_trace` reads them. The children it names are checked when the points start
        (`Problem._check_children`)."""
        sesh = self.sesh
        system = sesh.system
        located, children = {}, {}
        for path in expr.paths:
            head, _, rest = path.partition(".")
            if _is_value_of(system, head):
                try:
                    ref = graph.locate(system, path)
                except KeyError as error:
                    term = _step_code_term(system, path)  # a value of a component's step code's
                    if term is None:  # problems (inner.runs.y)
                        raise IllegalArgument(f"{option}={expr.text!r}: {path}: {error}") from None
                    children[path] = term
                    sesh._child_terms.setdefault(term[0], []).append((option, expr.text, term[1]))
                    continue
                if ref is None:
                    raise IllegalArgument(
                        f"{option}={expr.text!r}: {path} goes through an empty slot"
                    )
                located[path] = ref
            elif not rest:
                raise IllegalArgument(_names_nothing(option, expr.text, head, system))
            else:
                children[path] = (head, rest)
                sesh._child_terms.setdefault(head, []).append((option, expr.text, rest))
        text = expr.text

        def value(sys=None, prob=None):
            case = (prob.sesh if prob is not None else sesh)._active_case

            def read(path):
                ref = located.get(path)
                if ref is not None:
                    return ref.value(ref.comp, prob)
                return _child_trace(case, *children[path])

            try:
                return expr.evaluate(read)
            except ExpressionError as error:
                raise IllegalArgument(f"{option}={text!r}: {error}") from None

        value.__name__ = text
        return Ref(system, value)

    def _signal_classes(self, sesh=None) -> dict:
        """the selected field-to-field signals of the pre phase, as classes: a target is its
        source under another name. Returns {target address: root Ref}, following each target to
        the field no such signal writes. Two signals writing one target (in either phase), or a
        ring, raise."""
        sesh = sesh if sesh is not None else self.sesh
        source, writer = {}, {}  # target address -> source Ref, and the signal that writes it
        sesh._bound = {}  # target address -> the signal that writes it from a property, pre phase
        for name, sig in sesh.signals.items():
            if sig.target is None:
                continue
            for t in _leaves(sig.target):
                if writer.get(t.address, name) != name:
                    raise IllegalArgument(
                        f"signals {writer[t.address]} and {name} both write {t} in this problem: "
                        f"one quantity has one source (select one of them with combos=, or "
                        f"remove one)"
                    )
                writer[t.address] = name
                if sig.mode in ("pre", "both") and _is_field(sig.source) and _is_field(t):
                    source[t.address] = sig.source
                elif sig.mode in ("pre", "both"):
                    sesh._bound[t.address] = name

        roots = {}
        for addr, src in source.items():
            seen = {addr}
            while src.address in source:
                if src.address in seen:
                    raise IllegalArgument(
                        f"field-to-field signals form a ring through {src}: no field of it is "
                        f"the source"
                    )
                seen.add(src.address)
                src = source[src.address]
            roots[addr] = src
        return roots

    def _check_signal_writes(self, sesh=None, states=False):
        """a signal writes a field as its one source, so when the problem solves, a field it
        writes cannot be an unknown it is not the same quantity as (a bind, or any signal after
        the answer); and when it integrates (`states`), it cannot be an integrated state: the
        solver's or the integrator's value would be overwritten. Checked once per build."""
        sesh = sesh if sesh is not None else self.sesh
        key = (sesh._structure_seen, states)
        if sesh._writes_checked == key:
            return
        unknowns = {getattr(r, "address", None): n for n, r in sesh.all_problem_vars.items()}
        for n, r in sesh.Xref.items():  # an unknown merged into its class's root is the root too
            unknowns.setdefault(r.address, n)
        states = {**sesh.integrator_vars, **sesh.dynamic_state} if states else {}
        states = {getattr(r, "address", None): n for n, r in states.items()}
        for name, sig in sesh.signals.items():
            if sig.target is None:
                continue
            same_quantity = sig.mode in ("pre", "both") and _is_field(sig.source)
            for t in _leaves(sig.target):
                if t.address in states:
                    raise IllegalArgument(
                        f"signal {name} writes {t}, the integrated state {states[t.address]}: "
                        f"its integrator is its one source"
                    )
                if t.address in unknowns and not same_quantity:
                    when = "after the answer" if sig.mode == "post" else "from a property"
                    raise IllegalArgument(
                        f"signal {name} writes the unknown {unknowns[t.address]} {when}, so the "
                        f"solver's value would not stand: declare the unknown on its source"
                    )
        sesh._writes_checked = key

    def _condensed_vars(self, sesh=None) -> dict:
        """the unknowns, each at its root: an unknown declared on a signal's target is the
        source's unknown, and names that reach one root are one unknown. The first declared keeps
        its name; `_var_alias` maps the others to it (their bounds join, `Xans` reports them)."""
        sesh = sesh if sesh is not None else self.sesh
        out, kept, sesh._var_alias = {}, {}, {}
        for name, ref in sesh.all_problem_vars.items():
            root = sesh._aliases.get(getattr(ref, "address", None), ref)
            first = kept.get(root.address)
            if first is not None:
                sesh._var_alias[name] = first
                continue
            kept[root.address] = name
            out[name] = root
        return out

    def _inputs_at_roots(self, point: dict, sesh=None) -> dict:
        """a value given for a signal's target is given for its source: they are one quantity.
        A field may be named by any path to it (a component held twice is recorded under its
        shortest one). Two values for one quantity raise, and so does a value for a field a signal
        writes from a property before every evaluation (it would be overwritten). The problem the
        point is one of keeps the fields its inputs were written to (`_wrote`: the source and the
        field named, -> the name given), for the problem around it to watch where it puts its run
        back (`_watch_after`)."""
        sesh = sesh if sesh is not None else self.sesh
        refs, out, given = sesh.all_comps_and_vars, {}, {}
        problem = sesh._problem
        wrote = problem.__dict__.setdefault("_wrote", {}) if problem is not None else None
        for key, val in point.items():
            name = key
            ref = refs.get(key) if isinstance(key, str) else None
            if ref is None and isinstance(key, str) and "." in key:
                try:
                    found = graph.locate(sesh.system, key)  # through another holder
                except KeyError:
                    found = None
                if _is_field(found):
                    ref = key = found
            root = sesh._aliases.get(ref.address) if ref is not None else None
            if wrote is not None:
                for at in (root, ref):  # (its identity and private fields are no answer's input)
                    if _is_field(at) and not at.key_override and at.key != "name" and not str(at.key).startswith("_"):
                        wrote.setdefault(at.address, name)
            for at in (ref, root):
                if at is not None and at.address in sesh._bound:
                    raise IllegalArgument(
                        f"{key} is written by signal {sesh._bound[at.address]} from a property "
                        f"before every evaluation: an input for it would be overwritten"
                    )
            addr = root.address if root is not None else getattr(ref, "address", key)
            if addr in given and not _same_value(given[addr][1], val):
                raise IllegalArgument(
                    f"inputs {given[addr][0]}={given[addr][1]} and {key}={val} name one quantity"
                )
            given[addr] = (key, val)
            out[root if root is not None else key] = val
        return out

    def gather_record_refs(self, sesh=None):
        """collect again the references rows are recorded from and inputs are written through:
        before every row when a component of the tree builds its references from what it has just
        computed (``volatile_references = True`` on its class)"""
        sesh = sesh if sesh is not None else self.sesh
        sesh._all_refs = bind_records(sesh.system)

    def _diagnose_missing_targets(self, sesh=None):
        """apply the on_missing policy of every declared unknown, equation, limit or objective
        that reaches into an empty slot. Runs each time the problem is built: "skip" is silent,
        "warn" says so once per problem, "error" raises."""
        sesh = sesh if sesh is not None else self.sesh
        missing = (sesh._sys_refs or {}).get("missing", {})
        if not missing:
            return
        errs = [name for name, policy in missing.items() if policy == "error"]
        if errs:
            raise IllegalArgument(
                f"solver var(s) {errs} target an empty slot (no component); "
                f"provide the component or declare on_missing='skip'/'warn'"
            )
        said = sesh.__dict__.setdefault("_missing_said", set())
        for name, policy in missing.items():
            if policy == "warn" and name not in said:
                said.add(name)
                self.warning(
                    f"'{name}' reaches into an empty slot: it is left out of this problem "
                    f"while the slot is empty (a var can declare on_missing='skip' to silence)"
                )

    def refresh_procedures(self, sesh=None):
        """select the procedures this problem runs: untagged ones always, tagged ones when one of
        their combos is selected (the problem graph's tags, as for every other declaration:
        `graph.takes`); each in the phase its mode names (pre, post or both)."""
        sesh = sesh if sesh is not None else self.sesh
        kw = sesh._slv_kw

        def taken(name, fn, combos):
            if combos is None:
                return True
            if sesh._only_untagged:
                return False
            owner = getattr(fn, "__self__", None)
            hit = graph.takes(kw, type(owner), name.rpartition(".")[2]) if owner else None
            return hit if hit is not None else filter_combos(name, None, kw, combos)

        selected = [
            (name, fn, mode)
            for name, (fn, combos, mode) in sesh.system.collect_procedures().items()
            if taken(name, fn, combos)
        ]
        sesh._procedures = {n: fn for n, fn, mode in selected if mode in ("pre", "both")}
        sesh._post_procedures = {n: fn for n, fn, mode in selected if mode in ("post", "both")}
        sesh._each_procedures = {n: fn for n, fn, mode in selected if mode == "each"}

    def update_dynamics(self, sesh=None):
        # apply changes to the dynamics models: build each state-space part's matrices
        sesh = sesh if sesh is not None else self.sesh
        if self.dynamic_comps:
            self.info(f"update dynamics")
            from engforge.binding import parts
            from engforge.dynamics import DynamicsMixin

            for _, conf in parts(self.system):  # the members of a wide collection too
                if isinstance(conf, DynamicsMixin) and conf.is_dynamic:
                    conf.create_dynamic_matricies()
        sesh._dynamics_seen = sesh._dynamics

    @property
    def check_dynamics(self):
        sesh = self.sesh
        return sesh._dxdt is not None and sesh._dxdt is not False

    # Context Manager Interface
    def __enter__(self):
        if self.entered:
            # TODO: enable env-var STRICT MODE to fail on things like this
            self.warning(f"context already entered!")
        elif self.log_level < 10:
            self.debug(
                f"enter context: {self.level_name} {self._dxdt} {self.dynamics_updated}"
            )

        if self._changes is not None:
            raise IllegalArgument(
                "this problem context is still open: it cannot be entered again before it exits"
            )
        # from here on this context owns what changes on the objects of its root's problem: what
        # the system reaches (its scope, which grows with what a slot write brings in)
        if self.is_root:
            self._say_if_in_a_paused_step()
            graph.open(self, self.system)
            self._dynamic = bool(self.dynamic_solve)
        self._changes = configuration.scope_open(self.root)
        try:
            return self._enter()
        except BaseException:
            # the block never started: what its entry wrote goes back (its exit will not run)
            self._release_changes(revert=True)
            self._release_dynamic()
            raise

    def _release_changes(self, revert=False, quiet=False):
        """close this context's change log: what it still holds is handed to the enclosing one, or
        put back (`revert`)"""
        entries, self._changes = self._changes, None
        if entries is not None:
            # the engine cannot tell a block left open from one that exits out of order: say so
            problem = entries.problem
            logs = problem._logs or ()
            if quiet:
                pass
            elif not any(s is entries for s in logs):
                self.warning(
                    "this problem's change log was closed by the exit of a problem opened before "
                    "it: what changed after that is not put back"
                )
            elif configuration._open_logs()[-1] is not entries:
                self.warning(
                    "problems opened inside this one are still open: their change logs close with it"
                )
            configuration.scope_close(entries, revert=revert)
        if self.is_root:
            graph.close(self)  # and any problem left open inside it

    def _release_dynamic(self):
        self._dynamic = False

    def _enter(self):
        # the point (if any) goes on, then the system is brought up to date once
        if self._point:
            if self.log_level < 3:
                self.debug(f"point: {self._point}")
            self.write_point(self._point)
        self.entered = True
        if self._point is not None:
            self._propagate_settled(self._changes)  # a verb's point: its row is a settled state
        else:
            self.pre_execute()

        sesh = self.sesh
        if sesh.dynamics_updated or (self.is_root and self.dynamic_solve):
            # a root builds its matrices from the parameters as they are when it is entered
            sesh.update_dynamics(sesh=sesh)

        # Check for existing session
        if sesh not in [None, self]:
            self.msg(f"entering existing execution context")
            if not isinstance(self, self.class_cache):
                self.warning(f"change of execution class!")
            # global level number

            self.class_cache.level_number += 1
            self.root._prob_levels[self.level_name] = self

            return self.root  # appear as top (this context's own root)

        # return New — become the active root (pushing any prior active root)
        self._activate_root()

        if self.log_level < 10:
            refs = {k: v for k, v in self.sesh._sys_refs.get("attrs", {}).items() if v}
            self.debug(
                f"creating execution context for {self.system}| {self._slv_kw}| {refs}"
            )

        return self  # return the local problem context, use self.sesh to get top values

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            try:
                if self._changes is not None:
                    # problems abandoned inside this one (opened after it, never closed): what
                    # they changed goes back first, so this one's own revert or keep has the last word
                    configuration.scope_drop_later(self._changes)
                return self._exit(exc_type, exc_value, traceback)
            except Exception as err:
                if exc_type is not None and not isinstance(exc_value, ProblemExit):
                    raise  # the error path itself failed: the error was handled already
                # leaving the block failed (its post phase, its row): the block failed
                if self.error_action(err):
                    return True
                raise
        finally:
            # whatever the exit raised, this context lets go of its log and of the session
            if self._armed_keys:
                configuration.disarm(self)
            if self.is_root:
                self._hand_result_up()
            # (a loop left early closes quietly: a problem around it may have closed it already)
            self._release_changes(quiet=isinstance(exc_value, GreenletExit))
            self._release_dynamic()
            self.clean_context()
            if type(self.problems_dict) is not dict:
                self.problems_dict.pop(self._problem_id, None)
            if "_audit_findings" in self.__dict__:  # the cache audit's stale values (engforge.audit)
                if exc_type is None:
                    from engforge.audit import raise_findings

                    raise_findings(self)
                self.__dict__.pop("_audit_findings", None)
            _leave_dropped()  # a loop dropped in its step: innermost again, its block closed

    def _exit(self, exc_type, exc_value, traceback):
        # define exit action, to handle the error here return True. Otherwise error propigates up to top level
        self.exited = True
        if self.log_level < 10:
            self.debug(f"exit action {exc_type} {exc_value}")

        if exc_type is None or isinstance(exc_value, ProblemExit):
            # the post phase (post signals, post procedures) of the state the block leaves, and its
            # row. A block that puts everything back has no such state: a root redoes the post
            # phase where it reverts to (see _revert)
            reverting = exc_value.revert if exc_type is not None else self.revert
            if self.save_on_exit or not reverting:
                self.post_execute()
            if self.save_on_exit:
                self.save_data()

        # drop this context's own level entry
        sesh = self.sesh
        if sesh is not None and self.level_name in sesh._prob_levels:
            if sesh._prob_levels.get(self.level_name) is self:
                sesh._prob_levels.pop(self.level_name)

        # Exit Scenerio (boolean return important for context manager exit handling in heirarchy)
        if isinstance(exc_value, ProblemExit):
            if self.log_level < 7:
                self.debug(f"exit action {exc_type}| {exc_value.__dict__}")

            # first things first
            if exc_value.revert:
                self._revert()

            lvl_match = False
            # Decide our exit conditon (if we should exit)
            if isinstance(exc_value, ProblemExitAtLevel):
                # should we stop?
                lvl_match = exc_value.level == self.level_name
                if lvl_match:
                    if self.log_level <= 11:
                        self.debug(f"exit at level {exc_value}")
                    ext = True
                else:
                    if self.log_level <= 5:
                        self.msg(f"exit not at level {exc_value}")
                    ext = False

                # Check if we missed a level name and its the top level, if so then we raise a real error!
                # always exit with level_name='top' at outer context
                is_session = getattr(self.class_cache, "session", None) is self
                if not ext and is_session and exc_value.level == "top":
                    if self.log_level <= 11:
                        self.debug(f"exit at top")

                    ext = True  # top override

                elif is_session and not ext:
                    raise KeyError(f"cant exit to level! {exc_value.level} not found!!")

            else:
                if self.log_level <= 18:
                    self.info(f"problem exit revert={exc_value.revert}")

                ext = True  # basic exit is one level up

            return ext

        # default exit scenerios
        elif exc_type is not None:
            ext = self.error_action(exc_value)
        else:
            ext = self.exit_action()

        return ext

    def exit_with_state(self):
        raise ProblemExit(self, revert=False)

    def exit_and_revert(self):
        raise ProblemExit(self, revert=True)

    def exit_to_level(self, level: str, revert=False):
        raise ProblemExitAtLevel(self, level=level, revert=revert)

    def exit_action(self):
        """a normal exit: put back what changed, or keep it, per `revert`"""
        if self.revert:
            if self.log_level <= 8:
                self.debug(f"revert")
            self._revert()
        return True  # continue as normal

    def _hand_result_up(self):
        """a problem run inside another that answers for its system is that problem's child: its
        Result goes under the parent's active case, among the results of the case's latest pass"""
        around = self._problems_around(sesh=self)
        parent = around[-1] if around else None
        case = getattr(parent, "_active_case", None)
        if case is not None and not parent._refreshing and getattr(self, "_result", None) is not None:
            case.add_child(self._result, parent._passes)

    def _problems_around(self, sesh=None) -> list:
        """the open problems that answer for this problem's system and opened before it, outermost
        first: the problems it runs inside (graph membership). The innermost is its parent."""
        sesh = sesh if sesh is not None else self.sesh
        probs = graph.membership.get(graph.uid(sesh.system), ())
        for at, p in enumerate(probs):
            if p is sesh:
                return list(probs[:at])
        return list(probs)

    @property
    def _moves_unknowns(self) -> bool:
        """this problem moves its unknowns: a solve or a search (a system's `solver` too), or a
        transient that solves at every rate evaluation"""
        return self.level_name in ("solve", "sys_slvr") or (
            self.level_name == "simulate" and bool(self.run_solver)
        )

    def _leave_unknowns_around(self, sesh=None):
        """a problem run inside others leaves the unknowns they solve alone, unless it names them
        (``vars=``): where an unknown is named decides what it is. An unknown is left to the
        outermost open problem, opened before this one, that holds the unknown's object and solves
        it (an unknown of its own, or a field a signal makes one quantity with one), whatever
        system this problem is on (two systems may hold one component). What the selection gave
        and such a problem solves is taken out (`_left_out`: name -> the problem that solves it);
        a solve left with no unknown evaluates, and says so once for the outermost of those
        problems, which runs it at each of its evaluations."""
        sesh = sesh if sesh is not None else self.sesh
        sesh._left_out = {}
        chosen = sesh._sys_refs["attrs"].get("solver.var") or {}
        if not chosen or not graph.open_problems:
            return
        solves = {}  # an open problem around this one -> the addresses of the unknowns it solves

        def solved_around(ref):
            comp = getattr(ref, "comp", None)
            u = comp.__dict__.get("_uid") if comp is not None else None
            for outer in graph.membership.get(u, ()) if u is not None else ():
                if outer is sesh:
                    break  # the problems after it were opened inside it
                if not outer._moves_unknowns:
                    continue
                at = solves.get(outer)
                if at is None:
                    xref = getattr(outer, "Xref", None) or {}
                    at = {getattr(r, "address", None) for r in xref.values()}
                    # and the fields its signals make one quantity with them
                    at |= {a for a, root in outer._aliases.items() if root.address in at}
                    solves[outer] = at
                if ref.address in at:
                    return outer
            return None

        for name, ref in list(chosen.items()):
            if name in sesh._named_vars or not isinstance(ref, Ref):
                continue
            root = sesh._aliases.get(ref.address)
            for one in (ref, root):
                outer = solved_around(one) if isinstance(one, Ref) else None
                if outer is not None:
                    sesh._left_out[name] = outer
                    del chosen[name]
                    break
        if sesh._left_out and not chosen and sesh._moves_unknowns:
            outer = graph.open_problems[0]  # the outermost open problem: it runs all of them
            said = (type(sesh.system), frozenset(sesh._left_out))
            if said in outer._said_left_out:
                return
            outer._said_left_out |= {said}
            who = ", ".join(
                f"{n} (the {p.level_name} on {type(p.system).__name__})"
                for n, p in sesh._left_out.items()
            )
            sesh.warning(
                f"every unknown of this {sesh.level_name} is solved by a problem around it: {who}. "
                f"It evaluates; name one with vars= to move it here"
            )

    def error_action(self, error):
        """an error left the block: put back what it changed and bring the system up to date there
        (`fail_revert`), then send the error on (`exit_on_failure`) or go on"""
        if self.log_level <= 11:
            self.debug(f" with input: {self.kwargs}")

        # a block left by a generator's close, or by a loop left early (`Steps`), is abandoned, not
        # failed: nothing to report (and when the interpreter is shutting down, logging can no
        # longer import what it needs)
        quiet = isinstance(error, (GeneratorExit, GreenletExit)) or sys.is_finalizing()
        if self.fail_revert:
            try:
                self._revert(exact=True)
            except Exception as again:
                # the error being handled is the one to raise; say that this one happened too
                if not quiet:
                    self.warning(f"putting the system back after {error!r} raised as well: {again!r}")

        # an interrupt (KeyboardInterrupt, SystemExit, a generator's close) is not a failure to go
        # on past: it is sent on whatever exit_on_failure says
        if self.exit_on_failure or not isinstance(error, Exception):
            if not quiet:
                self.error(error, f"error in execution context")
            return False  # send me up
        else:
            self.warning(f"error in execution context: {error}")

        return True  # our problem will go on

    def save_data(self, index=None, force=False, **add_data):
        """record one row on the ACTIVE case (explicit recording — the case's first row, a forced
        one, or one after a change; tabulation is owned by the Result)"""

        sesh = self.sesh
        sesh.post_execute()  # a row holds the post phase of its state (runs once per state)

        case = sesh._active_case
        # anything written anywhere since the last row counts: a nested system or a component
        # held outside a slot does not reach this system's own change token
        changed = (
            graph.stamp != getattr(sesh, "_last_saved_epoch", None)
            or sesh.tree_always_save
            # a transient row at a new time is a new row, even when no field moved
            or (sesh._dxdt is True and sesh._now() != getattr(sesh, "_last_saved_time", None))
        )
        if force or not case.rows or changed:
            # the row is read through the references of the tree as it is now
            if not sesh.compile(sesh=sesh) and sesh._volatile_refs:
                sesh.gather_record_refs(sesh=sesh)
            # (observed: a row reads every property; those reads are not the model's, what a getter
            # reads in them is)
            mark = graph.push_mark("record", None, sesh.system) if graph.observing else None
            try:
                out = sesh.output_state
            finally:
                if mark is not None:
                    graph.pop_mark(mark)
            if index is None and sesh._dxdt == True:  # integration
                index = sesh._now()

            if add_data:
                out.update(add_data)
            if sesh._dxdt == True:
                out["time"] = sesh._now()

            case.record(out, index=index)

            # dedup marker: the write count this row captured
            sesh._last_saved_epoch = graph.stamp
            sesh._last_saved_time = sesh._now()
            self.debug(f"data saved = {index}")

        elif self.log_level < 15:
            self.warning(f"no data saved, nothing changed")

    def _check_thread(self):
        """the active problem is process-wide: refuse one opened from a second thread, which
        would otherwise replace the first thread's problem mid-solve and return wrong numbers."""
        cur = getattr(self.class_cache, "session", None)
        if cur is not None and getattr(cur, "_thread", self._thread) != self._thread:
            raise IllegalArgument(
                "another thread has a problem open: engforge problems are process-wide, "
                "run them from one thread (or in separate processes)"
            )

    def _activate_root(self):
        """make this context the active root, pushing any prior active root."""
        self._check_thread()
        cc = self.class_cache
        prev = getattr(cc, "session", None)
        if prev is not None and prev is not self:
            cc._root_stack.append(prev)
        cc.session = self
        cc.level_number = 0

    def _say_if_in_a_paused_step(self):
        """a problem that opens inside the step of a problem paused in a loop, from code that is not
        that loop's (the loop is kept somewhere: a variable, or the frame of an error that is kept),
        runs on that step's state: say so, once per pause"""
        if not graph.open_problems:
            return
        inner = graph.open_problems[-1]
        loop = inner._stepping() if inner._stepping is not None else None
        if loop is None or loop._said or loop._runner is getcurrent() or _running(loop._caller):
            return
        loop._said = True
        self.warning(
            f"{self.system.identity} opens inside {loop.problem!r}, which is paused at a step of a "
            f"loop that is not running here: it runs on that step's state, what it keeps belongs to "
            f"that step (put back when the loop is left), and that problem stays open until the "
            f"loop is closed (loop.close()) or dropped. A loop is kept by a variable, or by the "
            f"frame of an error that is kept (a comprehension's, a function's given the loop)"
        )

    def _deactivate_root(self):
        """restore the previously-active root (LIFO), or clear if none left."""
        cc = self.class_cache
        cc.level_number = 0
        prev = None
        while cc._root_stack:
            prev = cc._root_stack.pop()
            if prev in graph.open_problems:
                break
            # a root closed under this one (opened in its opening pass and left open): not again
            prev._release_dynamic()
            prev = None
        if prev is not None:
            cc.session = prev
        elif hasattr(cc, "session"):
            del cc.session
        # restore the system's last_context to the now-active parent root when
        # it drives the SAME system (a nested episode — e.g. an MPC horizon —
        # overwrote `_last_context` to itself; on exit the last_context
        # reads must fall back to the parent, not the exited child's stale
        # state). A top-level exit (prev is None) leaves `_last_context` on the
        # just-finished run, preserving `system.dataframe` reads.
        if prev is not None and getattr(prev, "system", None) is self.system:
            self.system._last_context = prev

    def clean_context(self):
        cc = self.class_cache
        if self.is_root and self in cc._root_stack:
            # a root opened inside this one was never closed: drop it and what it stacked
            at = cc._root_stack.index(self)
            leaked = [cc.session] + cc._root_stack[at + 1 :]
            del cc._root_stack[at:]
            cc.session = self
            for root in leaked:
                root._release_dynamic()

        if hasattr(self.class_cache, "session") and self.class_cache.session is self:
            if self.log_level <= 8:
                self.debug(f"closing execution session")
            self._deactivate_root()
        elif hasattr(self.class_cache, "session"):
            # global level number
            self.class_cache.level_number -= 1

        # the root context records the run timing
        if self.is_root:
            self._run_end = datetime.datetime.now()
            self._run_time = self._run_end - self._run_start
            if self.log_level <= 10:
                self.debug(f"EXIT[{self.system.identity}] run time: {self._run_time}")

    # time context
    def _now(self):
        """the time of a row: the march's clock while a transient marches, else the time the system
        reads (graph.clock)"""
        sesh = self.sesh
        return sesh._time if sesh._clocked else graph.time(sesh.system)

    def set_time(self, time, dt):
        """move this problem's clock to `time`. While a transient marches it is the march's clock;
        otherwise it is the time of what the problem holds from now on (`graph.keep_time`: put back
        or kept with its fields, as the time a kept transient leaves)"""
        sesh = self.sesh
        if sesh not in graph.open_problems:
            raise IllegalArgument(
                "set_time on a problem that is not open: it sets the time of what an open problem "
                "holds (enter it first: `with pb:`)"
            )
        sesh._last_time = lt = sesh._time
        sesh._time = time
        dt_calc = time - lt
        sesh._dt = dt if dt_calc <= 0 else dt_calc
        if sesh._clocked:
            if time != lt:
                # the march's clock moved: stamp the objects it holds so a value cached on reading
                # the clock (self.time) is recomputed at the new time, as a field write would be
                graph.clock_moved(sesh)
        else:
            graph.keep_time(sesh, time)

    def integrate(self, endtime=None, dt=0.001, max_step_dt=0.01, X0=None, time=None, integrator=None, **kw):
        """march the problem's states from the time its system reads (`graph.clock`: the transient
        marching it, else where the last transient that kept it left it) to `endtime`, or for
        `time`. The engine steps scipy's RK45 (a step is at most `max_step_dt`) and records one
        row at each output time: every `dt` from the start, and the end time. An output time is a
        step of the transient (`_step`); a step that changes a field (its step code, a child, the
        loop body) restarts the stepper from the state the step leaves. A rate evaluation records
        nothing. The system is left at the end time, and the end time is kept for what the
        transient marched (`graph.keep_time`): the problem around the march keeps it or puts it
        back with the fields.

        :param X0: where this transient starts: values for states, and any other input of it (a
            field, a component for a slot). The inputs are written and the system is brought up
            to date before the states are read, so what is integrated is what is in the slots then.
        :param integrator: the scipy stepper for this march: None (RK45), a method name
            (``"Radau"``, ``"BDF"``, ...) or a dict ``{"method", "rtol", "atol", "max_step"}``
            (`resolve_integrator`)
        :param kw: extra options passed to the stepper (``rtol``, ``atol``, ``first_step``)
        """
        sesh = self.sesh
        system = sesh.system

        # the inputs that are not states go on first (they may fill a slot), then the signals and
        # procedures they feed (those may too): only then is it known what is integrated
        sesh.compile(sesh=sesh)
        sesh._check_signal_writes(sesh=sesh, states=True)  # no signal overwrites a state
        # a transient marches one axis (Time, or a scalar axis such as years): its integrators may
        # not span more than one, or one march would have two clocks
        march_axes = {
            inst.class_attr.axis
            for inst in sesh.integrators.values()
            if getattr(inst.class_attr, "axis", None) is not None
        }
        if len(march_axes) > 1:
            names = ", ".join(sorted(repr(a.name) for a in march_axes))
            raise IllegalArgument(
                f"a transient marches one axis; its integrators span {names}. Give each axis its "
                f"own simulate (one march per axis)."
            )
        given = dict(X0) if X0 else {}
        inputs = {k: v for k, v in given.items() if k not in sesh.integrator_var_refs}
        if inputs:
            self.write_point(inputs, scope="integ")
        self.pre_execute()
        sesh.update_dynamics(sesh=sesh)  # this transient's matrices, from its own parameters

        intl_refs = sesh.integrator_var_refs  # order forms problem basis
        sesh.prv_ingtegral_refs = intl_refs  # for rate function
        if self.log_level < 15:
            self.info(f"simulating {system},{sesh}| int:{intl_refs}")
        if not intl_refs:
            raise Exception(f"no transient parameters found")

        x_cur = {k: v.value(v.comp, sesh) for k, v in intl_refs.items()}
        X0 = {**x_cur, **{k: v for k, v in given.items() if k in intl_refs}}
        X0 = np.array([X0[p] for p in intl_refs], dtype=float)
        sesh._state_layout = Layout(intl_refs)  # the integrator's state vector

        # the clock: that of a transient marching the system, else the time it was left at
        start = float(graph.time(system))
        if not (dt > 0 and math.isfinite(dt)):
            raise IllegalArgument(f"dt={dt}: the output spacing is a positive, finite time")
        if endtime is None and not (float(time) > 0 and math.isfinite(float(time))):
            raise IllegalArgument(
                f"the duration time={time} is not a positive, finite time: a transient runs forward"
            )
        if endtime is not None and not math.isfinite(float(endtime)):
            raise IllegalArgument(f"endtime {endtime} is not finite")
        end = float(endtime) if endtime is not None else start + float(time)
        if not end > start:
            raise IllegalArgument(
                f"endtime {end} is not after the time the system reads, {start}: a transient runs "
                f"forward from there, and a simulate that keeps (revert=False) or the next transient "
                f"of a carried sweep (carry=True) starts where the last one ended; give a duration "
                f"(time=) to march on from there"
            )
        outputs = output_times(start, end, dt)
        sesh._time = sesh._last_time = sesh._march_start = start
        sesh._dt = 0
        stepper_cls, step_opts = resolve_integrator(integrator)

        # get the probelem variables
        Xss = sesh.problem_opt_vars
        Yobj = sesh.final_objectives

        # ONE transient sub-context for the whole march: every rate evaluation and every output
        # time reuse it
        sesh._tr_ctx = ProblemExec(system, level_name="tr_slvr", revert=False, dxdt=True)
        sesh._tr_changes = configuration.scope_open(sesh)
        reached, done = start, 0
        sesh._clocked = True  # what it marches reads the march's clock until it ends
        built = sesh._structure_seen  # the structure its states and rates were read from
        try:
            rate = lambda t, x: sesh.integral_rate(t, x, dt, Xss, Yobj)
            stepper = stepper_cls(rate, start, X0, end, **{"max_step": max_step_dt, **step_opts, **kw})
            last = None
            while stepper.status == "running":
                message = stepper.step()
                if stepper.status == "failed":
                    self.warning(f"the transient stopped at t={stepper.t}: {message}")
                    if last is not None:  # the system goes back to the last output time
                        sesh._bring_to(reached, last, dt, Xss, Yobj)
                    break
                # the output times this step reached, read off its dense output (as solve_ivp
                # reads its t_eval): one row each
                upto = int(np.searchsorted(outputs, stepper.t, side="right"))
                if upto > done:
                    at = outputs[done:upto]
                    states = stepper.dense_output()(at)
                    for i, t_out in enumerate(at):
                        wrote = sesh._record_at(t_out, states[:, i], dt, Xss, Yobj)
                        reached, last, done = float(t_out), states[:, i], done + 1
                        if wrote and done < len(outputs):
                            # the step changed what the rates read: the march goes on from the
                            # state it left (this stepper's later output times are dropped)
                            sesh.compile(sesh=sesh)
                            if sesh._structure_seen != built:
                                # it changed what is held: the states and rates of what is held
                                # now are marched (and the unknowns solved at each rate)
                                built = sesh._structure_seen
                                intl_refs = sesh.integrator_var_refs
                                sesh.prv_ingtegral_refs = intl_refs
                                sesh._state_layout = Layout(intl_refs)
                                Xss, Yobj = sesh.problem_opt_vars, sesh.final_objectives
                            last = np.array(sesh._state_layout.gather(), dtype=float)
                            stepper = stepper_cls(rate, reached, last, end, **{"max_step": max_step_dt, **step_opts, **kw})
                            break
        except BaseException:
            # the state a failure leaves (kept, or put back by the point) is at the march's clock
            reached = sesh._time
            raise
        finally:
            configuration.scope_close(sesh._tr_changes)
            sesh._tr_changes = None  # closed: what it logged goes with it
            tr = sesh._tr_ctx
            sesh._tr_ctx = None
            if tr is not None:
                if type(tr.problems_dict) is not dict:
                    tr.problems_dict.pop(tr._problem_id, None)
                if sesh._prob_levels.get("tr_slvr") is tr:
                    sesh._prob_levels.pop("tr_slvr")
            # what it marched is at `reached` now: kept with the state, or put back with it
            sesh._clocked = False
            graph.keep_time(sesh, reached)
        if self.log_level < 15:
            self.info(f"transient done at t={reached} ({done} output times)")
        return reached

    def _bring_to(self, t, x, dt, Xss=None, Yobj=None):
        """the system at time `t` and state `x`: the clock set, the state written and the system
        brought up to date (a second pass checks that the first left nothing to move), then the
        unknowns of this state solved (`run_solver`). Returns the transient's context."""
        sesh = self.sesh
        intl_refs = sesh.prv_ingtegral_refs  # cached in self.integrate()
        layout = getattr(sesh, "_state_layout", None)
        if layout is None or layout.names != tuple(intl_refs):
            layout = sesh._state_layout = Layout(intl_refs)  # a rate asked for outside integrate

        # one context for the whole integration (created in `integrate`; built here for a rate
        # asked for on its own)
        pbx = getattr(sesh, "_tr_ctx", None)
        if pbx is None:
            sesh._tr_ctx = pbx = ProblemExec(
                sesh.system, level_name="tr_slvr", revert=False, dxdt=True
            )

        seen = sesh._structure_seen
        self.set_time(t, dt)
        entries = configuration.scope_open(sesh)
        try:
            layout.scatter_as(x, "integrator", sesh.system)
            pbx._propagate_settled(entries)
        finally:
            configuration.scope_close(entries)  # kept: handed to the integration's log
        sesh.compile(sesh=sesh)
        if sesh._structure_seen != seen and [
            r.address for r in sesh.integrator_var_refs.values()
        ] != [r.address for r in layout.refs]:
            raise IllegalArgument(
                f"a signal or a pre procedure changed what {sesh.system.identity} holds during a "
                f"march (at t={t}): they run at every rate evaluation, and the march integrates "
                f"the states it started with. What is held changes at an output time, from step "
                f"code (@Solver.procedure(mode='each')): the march goes on from there"
            )
        if sesh.dynamics_updated:
            sesh.update_dynamics(sesh=sesh)

        # the unknowns of this state are solved before the rates read them
        if self.run_solver and Xss and Yobj and self.solveable:
            ss_out = pbx.solve_min(Xss, Yobj, post=False, steps=False, **self._step_minimizer_kw())
            if ss_out["ans"].success:
                if self.log_level <= 9:
                    self.info(f'exiting solver {t} {ss_out["Xans"]} {ss_out["Xstart"]}')
            else:
                self.warning(
                    f'solver failed to converge {ss_out["ans"].message} {ss_out["Xans"]} {ss_out["Xstart"]}'
                )
                if pbx.opt_fail:
                    # abort the transient; its point puts the state back
                    pbx.exit_to_level("point", pbx.fail_revert)
                elif pbx.fail_revert:
                    # go on integrating from the unknowns this step started with
                    entries = configuration.scope_open(sesh)
                    try:
                        Layout(Xss).scatter_as(ss_out["Xstart"].values(), "solver", sesh.system)
                        pbx._propagate_settled(entries)
                    finally:
                        configuration.scope_close(entries)
        return pbx

    def integral_rate(self, t, x, dt, Xss=None, Yobj=None, **kw):
        """the rates of the integrated states at time `t` and state `x`, as the stepper asks for
        them: the system brought there (`_bring_to`), then each integrator's rate and each dynamic
        component's derivative. Records nothing: rows are recorded at the output times."""
        sesh = self.sesh
        intl_refs = sesh.prv_ingtegral_refs
        if self.log_level < 10:
            self.info(f"sim_iter {t} {x}")

        pbx = self._bring_to(t, x, dt, Xss, Yobj)
        plan = sesh._rate_plan
        if plan is None or plan[0] is not intl_refs or plan[1] is not sesh._sys_refs:
            plan = sesh._rate_plan = _rate_plan(pbx, intl_refs)
        _, _, index, integrators, dynamic = plan
        rates = [np.nan] * len(index)

        # (observed, the rates read and the outputs written here are the integrator's)
        mark = graph.push_mark("integrator", None, sesh.system) if graph.observing else None
        try:
            # ad hoc time integration
            for i, trdct in integrators:
                if self.log_level <= 10:
                    self.info(f"updating {trdct.var}<-{trdct.rate}|{trdct.current_rate}")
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
        finally:
            if mark is not None:
                graph.pop_mark(mark)

        V_dxdt = np.array(rates)
        if any(np.isnan(V_dxdt)):
            out = dict(zip(intl_refs, rates))
            Xin = sesh._state_layout.as_dict(x)
            self.warning(f"solver got infeasible: {V_dxdt}|{Xin}")
            configuration.scope_revert(getattr(sesh, "_tr_changes", None))
            sesh._time = sesh._last_time = getattr(sesh, "_march_start", sesh._time)  # with it
            raise ValueError(f"infeasible! nan result {V_dxdt} {out} {Xin}")
        elif self.log_level <= 5:
            self.debug(f"rate {self._dt} {t:5.3f}| {x}<-{V_dxdt}")
        return V_dxdt

    def _record_at(self, t, x, dt, Xss=None, Yobj=None) -> bool:
        """the row of an output time: the system brought to time `t` and state `x`, its step (an
        output time is a step of the transient), then its post phase and its row. True when the
        step left a field changed: the march goes on from the state the step left."""
        pbx = self._bring_to(t, x, dt, Xss, Yobj)
        wrote = pbx._step(final=True)[1]
        # a declared dynamic output is written by the rate function at an internal stage time (up to
        # a step ahead of t); recompute it from the recorded output-time state so a row's output
        # matches that row's state (the rate-evaluation value lagged it by up to one step)
        mark = graph.push_mark("integrator", None, self.sesh.system) if graph.observing else None
        try:
            for compnm, comp in pbx.dynamic_comps.items():
                if getattr(comp, "dynamic_output_vars", None):
                    Xds = np.array([r.value() for r in comp.Xt_ref.values()])
                    Uds = np.array([r.value() for r in comp.Ut_ref.values()])
                    comp.step(t, dt, Xds, Uds, set_Y=True)
        finally:
            if mark is not None:
                graph.pop_mark(mark)
        pbx.save_data()  # (the post phase of this state first)
        return wrote

    def _step(self, final=False):
        """the step point: the step's state is settled and nothing has been read yet. The selected
        step code (`@Solver.procedure(mode="each")`, parents before children) runs, then the
        problem's children (`pb.<verb>(...)`), each from the state the step leaves; a problem that
        step code returns or yields runs there too, named by the procedure. Then, in a problem
        being iterated (``for step in pb:``), the loop body runs: the problem pauses here until
        the loop asks for the next step. A step is an eval point, each x a solve evaluates and its
        answer, each output time of a transient: never a settle pass, a rate evaluation or the
        refresh after a revert.

        What the step code and the children leave changed reaches what the signals and the pre
        procedures feed before the loop body runs, and what the body leaves changed before anything
        is read (`_settle_step`).

        :param final: the problem records the step's state (an eval point, an output time, the
            answer of a solve); else it is a candidate a solve tries and puts back
        :return: ``(told, wrote)``: the objective the loop body told (`Step.tell`), else None; and
            whether the step left a field changed
        """
        sesh = self.sesh
        # the body runs on the loop's own greenlet only (a call in the block of a `with` does not
        # pause), and the paused step keeps no reference to its loop: a loop dropped is left
        loop = sesh._stepping() if sesh._stepping is not None else None
        paused = loop is not None and loop._runner is getcurrent()
        del loop
        if sesh._armed_keys is not None:
            configuration.disarm(sesh)  # a new step: the last one's armed inputs are let go
            _set_aside_unread(sesh)
        if sesh._pending:
            sesh._pending.clear()  # (and its pending ones)
        if not (sesh._each_procedures or sesh._children or paused):
            return None, False
        entries = configuration.scope_open(sesh)
        try:
            for name, fn in list(sesh._each_procedures.items()):
                key = (id(fn.__self__), name.rsplit(".", 1)[-1])
                if key in _running_procedures:
                    raise IllegalArgument(
                        f"step code {name} started a problem that runs {name} again; tag it "
                        f"@Solver.procedure(mode='each', combos=...) with a combo the inner problem "
                        f"does not select"
                    )
                _running_procedures.add(key)
                # (observed: what the step code writes, and the problems it gives, are its)
                mark = (
                    graph.push_mark("each", name.rsplit(".", 1)[-1], fn.__self__)
                    if graph.observing
                    else None
                )
                try:
                    self._run_given(name, fn())
                finally:
                    _running_procedures.discard(key)
                    if mark is not None:
                        graph.pop_mark(mark)
            for child in sesh._children:
                mark = graph.push_mark("child", child.name, child.system) if graph.observing else None
                # lift: the child sets the fields to its lifted values as it opens (inside its own
                # observation, when it observes: they are its run's input)
                child._lifting = child._lift_refs
                child._watched = True  # (what its run puts back, this step watches)
                try:
                    child()
                    self._after_child(child)
                finally:
                    child._lifting = ()
                    child._watched = False
                    if mark is not None:
                        graph.pop_mark(mark)
            wrote = self._settle_step(entries)
        finally:
            configuration.scope_close(entries)  # kept: the enclosing log's
        told = None
        if paused:
            body = configuration.scope_open(sesh)
            try:
                step = Step(final, solves=sesh.level_name == "solve")
                # (observed: what the loop body writes and reads is its, on the loop's greenlet)
                mark = graph.push_mark("body", None, sesh.system) if graph.observing else None
                try:
                    getcurrent().parent.switch(step)  # the loop body runs; the next step resumes here
                finally:
                    if mark is not None:
                        graph.pop_mark(mark)
                told = step._told
                wrote = self._settle_step(body) or wrote
            finally:
                configuration.scope_close(body)  # kept: the enclosing log's
        return told, wrote

    def _after_child(self, child):
        """after a child of the step ran: what its run put back is watched (`_watch_after`). Where a
        step of the problem around watches this problem's own run (it runs it as a child:
        `Problem._watched`), what the child kept is the step's own and goes, with what it put back,
        to this problem's record for that step (`Problem._wrote`, `Problem._lost`)"""
        self._watch_after(child)
        owner = self.sesh._problem
        if owner is not None and owner._watched:
            if not child._revert:
                _record(owner, "_wrote", getattr(child, "_wrote", None))
            _record(owner, "_lost", getattr(child, "_lost", None))

    def _watch_after(self, child):
        """after a child of the step ran (attached, or given by the step code): each field its run
        put back an input to (`Problem._lost`: the field it or a problem in it was given, at its
        source where that is a signal's target, by its own signals; the unknowns it solved; all of
        them where it reverts, only its own reverting problems' where it keeps) that this problem's
        answer reads, and that is not this problem's own nor written by the step, is watched to the
        end of the step. A read the problem map follows is pending: when the problem reads its
        answer, it stops the run unless the step has written the field by then (`_check_pending`),
        however the answer reads it (a signal, a procedure, a cache, an expression). A read the map
        only assumes is armed (`configuration._Tripwire`): read while answering, it stops the run
        unless the step wrote the field; never read, it warns."""
        sesh = self.sesh
        owner, lost = sesh._problem, getattr(child, "_lost", None)
        if owner is None or not lost:
            return
        watch = owner._watch(sesh)
        if watch is None:
            return  # (the problem reads no answer)
        sure, assumed = watch
        own = sesh._own or ()
        written = {key for log in (sesh._logs or ()) for key in log}
        for address, path in lost.items():
            if address in own or address in written:
                continue
            reader, followed = _answer_reads(address, sure, assumed)
            if reader is None:
                continue
            stop, warn = owner._trap_messages(child, path, reader)
            if followed:
                sesh._pending.setdefault(address, stop)
                continue
            obj = graph.instance(address[0])
            if obj is not None and configuration.arm(obj, address[1], sesh, stop):
                sesh._armed_keys.add(address)
                sesh._unread[address] = warn  # (watched, if never read: it warns)
            else:
                owner._warn_once(warn)

    def _check_pending(self):
        """the problem reads its answer: a field pending since a child of this step put it back
        (`_watch_after`) stops the run, unless the step wrote it since (its open logs hold it: its
        code, the loop body, a child that keeps)"""
        sesh = self.sesh
        if not sesh._pending:
            return
        written = {key for log in (sesh._logs or ()) for key in log}
        for address, stop in sesh._pending.items():
            if address not in written:
                raise IllegalArgument(stop)

    def _settle_step(self, entries) -> bool:
        """after the step code and the children, or after the loop body: when they left a field
        changed (the log `entries`), what it feeds is brought up to date in one pass: the pre
        signals, then the pre procedures. A problem run in that pass is not a child of the case:
        its children are those of the case's own pass and of the step. True when something was
        left changed."""
        if not _left_changed(entries):
            return False  # nothing written, or all of it put back (a child that reverts)
        sesh = self.sesh
        refreshing, sesh._refreshing = sesh._refreshing, True
        try:
            sesh.compile(sesh=sesh)
            sesh.apply_pre_signals()
            sesh.run_procedures()
        finally:
            sesh._refreshing = refreshing
        return True

    def _run_given(self, name, given):
        """run what the step code `name` gave: a problem, or a list of them; a generator's yielded
        problems one by one, each Result sent back into it"""
        if given is None:
            return
        if inspect.isgenerator(given):
            sent = None
            while True:
                try:
                    problem = given.send(sent)
                except StopIteration:
                    return
                sent = self._run_child(name, problem)
        for problem in given if isinstance(given, (list, tuple)) else [given]:
            self._run_child(name, problem)

    def _run_child(self, name, problem):
        """run a problem the step code `name` gave: its Result is a child of the step's case,
        whatever system it is on (one this problem does not hold too)"""
        if not isinstance(problem, Problem):
            raise IllegalArgument(
                f"step code {name} gave {problem!r}: it returns or yields problems (a verb's: "
                f"`self.simulate(...)`), or nothing"
            )
        if problem.name is None:
            problem.name = name
        problem._watched = True  # (as an attached child's: what its run puts back, this step watches)
        try:
            result = problem()
        finally:
            problem._watched = False
        self._after_child(problem)
        sesh = self.sesh
        case = sesh._active_case
        if case is not None and all(r is not result for r in case.children):
            case.add_child(result, sesh._passes)
        return result

    def solve_min(self, Xref=None, Yref=None, output=None, post=True, steps=True, **kw):
        """solve the selected problem from the current state: minimize the objectives over the
        unknowns under the problem's constraints, and leave the answer applied to the system.

        Every x the optimizer asks about is evaluated once: x is written, the system is brought up
        to date, the objective and every constraint are read, and the system is put back. The
        optimizer's objective and constraint functions all read from that one evaluation.

        :param Xref: the unknowns, name -> reference (default: the problem's)
        :param Yref: the objectives, name -> reference (default: the problem's)
        :param output: a dictionary the results are added to
        :param post: run the post phase at the answer before it is reported (a transient's rate
            evaluation runs its own, once, at its end)
        :param steps: every x evaluated and the answer are steps of the problem (`_step`): its step
            code and children run there, and the loop body of a problem being iterated (not in the
            solve of a transient's rate evaluation). The answer's step runs once, at the answer
            that is kept.
        :param kw: optimizer arguments (method, tol, options, Xo, ...)
        :return: the output dictionary: Xstart, Ystart, Xans, Yobj, Ycon, success, ans
        """
        sesh = self.sesh
        # C2-lift: attaching child problems does not change graph.structure, so a cached compile
        # would skip and leave the lifted unknowns out of Xref — force the rebuild when any child
        # lifts an unknown into this solve
        kids = getattr(sesh, "_children", None) or getattr(self, "_children", None) or ()
        has_lift = any(getattr(c, "_lift_refs", None) for c in kids)
        sesh.compile(sesh=sesh, force=has_lift)  # the unknowns of the structure as it is now
        sesh._check_signal_writes(sesh=sesh)  # no signal overwrites what the solver sets
        if Xref is None:
            Xref = sesh.Xref

        if Yref is None:
            Yref = sesh.final_objectives

        # TODO: options for solver detail in response
        dflt = {
            "Xstart": Ref.refset_get(Xref, prob=sesh),
            "Ystart": None,  # read through the evaluation, as every candidate is
            "Xans": None,
            "success": None,
            "Yobj": None,
            "Ycon": None,
            "ans": None,
            "weights": sesh._weights,
            "constraints": sesh.constraints,
        }

        if output:
            dflt.update(output)
            output = dflt
        else:
            output = dflt

        if len(Xref) == 0:
            # nothing moves: the solve evaluates, and its one step is the state as it is (as an
            # eval point's: its step code, children and a loop body run there)
            if steps:
                self._step(final=True)
            output["Ystart"] = Ref.refset_get(Yref, prob=sesh)
            self.debug(f"no variables found for solver: {kw}")
            # None for `ans` will not trigger optimization failure
            return output

        # override constraints input
        kw.update(sesh.constraints)

        # optimizer controls from the run config fill in unset defaults (an
        # explicit per-call kwarg still wins); empty config -> scipy defaults
        rc = getattr(sesh, "_run_config", None)
        if rc is not None:
            for ck, cv in rc.minimizer_kwargs().items():
                kw.setdefault(ck, cv)

        if len(kw["bounds"]) != len(Xref):
            raise ValueError(
                f"bounds {len(sesh.constraints['bounds'])} != Xref {len(Xref)}"
            )

        if self.log_level < 10:
            self.debug(f"minimize {Xref} {Yref} {kw}")

        if sesh._weights is not None:
            kw["weights"] = sesh._weights

        layout = Layout(Xref)
        constraints = kw.pop("constraints")
        weights = handle_normalize(kw.pop("weights", None), Xref, Yref)

        Xo = kw.pop("Xo", None)
        if Xo is None:
            Xo = layout.gather()
        elif isinstance(Xo, dict):
            Xo = [Xo[p] for p in layout.names]
        # the start is within the unknowns' bounds, as the optimizer puts it: its first step (the
        # start read) is one the optimizer asks about
        Xo = [_within(x, lo, hi) for x, (lo, hi) in zip(Xo, kw["bounds"])]
        output["Xstart"] = dict(zip(layout.names, Xo))  # the start the solve read

        start = list(Xo)
        told = None
        # C2: a square set of equations with no objective and no inequality is a root-find, not a
        # minimization — solve the residual vector to zero with scipy.optimize.root, which reaches
        # the root where SLSQP on the 1+r**2 objective stalls (~1e-6). A root that does not converge
        # falls back to the minimizer, so a system root cannot handle keeps the old behavior.
        use_root = self._use_root_solver(Xref, constraints, kw)
        use_nm = self._use_objective_solver(Xref, constraints, kw)
        for attempt in (1, 2):
            evaluate = self._evaluator(layout, Yref, weights, constraints, steps)
            if output["Ystart"] is None:  # the start is a candidate: its evaluation is remembered
                output["Ystart"] = evaluate(np.asarray(Xo))[2]
            sesh._ans = None
            if use_root:
                sesh._ans = self._run_root_solver(layout, Xo, steps, kw)
            if sesh._ans is None or not getattr(sesh._ans, "success", False):
                if use_root and self.log_level < 20:
                    self.info("root did not converge; falling back to the minimizer")
                if use_nm:
                    # C2: a single-unknown smooth objective (declared with obj= or told by a loop),
                    # no constraints, default method — solved gradient-free (Nelder-Mead) in this
                    # shared path so the declared and told forms are solved IDENTICALLY, and a flat
                    # optimum is reached past the finite-difference gradient floor a gradient solver
                    # stalls on (the multipoint rotor). One unknown keeps it cheap and reliable.
                    sesh._ans = self._run_objective_solver(evaluate, Xo, kw)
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
            one_pass = sesh._settled is not False  # how the evaluations were made
            # the answer goes on the system, brought up to date until settled; its step runs only
            # when it is the answer kept
            again = None
            entries = configuration.scope_open(sesh)
            try:
                layout.scatter_as(sesh._ans.x, "solver", sesh.system)
                self._propagate_settled(entries)
                if attempt == 1 and one_pass and sesh._settled is False:
                    # the answer needed more passes than the evaluations got: solve again from
                    # it, now repeating passes at every evaluation
                    again = layout.gather()
                elif attempt == 1 and one_pass and not sesh._ans.success:
                    # the check made once per unknown can miss a read-ahead that shows only at
                    # some x. Where the solver ended is where it would show: check the last x it
                    # evaluated. If one is unsettled (that is reported) solve again from the start,
                    # repeating passes at every evaluation; otherwise the failure is the model's
                    if self._read_ahead_at(layout, evaluate.recent):
                        again = start
                if again is None and steps:
                    told = self._step(final=True)[0]
            finally:
                configuration.scope_close(entries)  # kept: it belongs to the enclosing block now
            if again is None:
                break
            Xo = again
        output["ans"] = sesh._ans

        if post:
            self.post_execute()  # once, at the answer that is kept
        sesh.handle_solution(sesh._ans, Xref, Yref, output)
        if told is not None:
            output["Yobj"] = {"told": told}  # what the loop told at the answer
        elif sesh._needs_tell:
            output["Yobj"] = {"told": float(sesh._ans.fun)}  # what was minimized, at the answer

        return output

    def _use_root_solver(self, Xref, constraints, kw) -> bool:
        """whether this solve is a square set of equations the engine solves as a root (C2): no
        declared objective, as many equations as unknowns, no inequality or box constraints, a
        steady problem (not a transient's rate solve), and no method asked for at the call (an
        explicit `method=` opts out, so the transient rate solve on SLSQP is never taken here)."""
        sesh = self.sesh
        if kw.get("method") is not None:
            return False
        if kw.get("options"):
            return False  # minimizer options (maxiter, ftol, …) were asked for: honor the minimizer
        if sesh.problem_objs:
            return False  # a declared objective is minimized, not rooted
        # a dynamic steady-state (dxdt augments the system with rate=target equations) keeps the
        # minimizer — a double-integrator with no steady state must report failure, not root to a
        # spurious point. Gate on whether rate equations are actually present, NOT on how dxdt is
        # spelled: a purely algebraic system has none even for dxdt=0, so solve() and solve(dxdt=0)
        # root the same system identically (they otherwise diverged on a multi-root system).
        if sesh.dynamic_rate_eq:
            return False
        # the equations double as scipy equality constraints; an INEQUALITY or a finite bound is
        # something root cannot honor, so those keep the (constrained) minimizer
        if any(c.get("type") == "ineq" for c in constraints):
            return False
        if any(lo is not None or hi is not None for lo, hi in kw.get("bounds", ())):
            return False
        Yeq = sesh.problem_eq
        return bool(Yeq) and len(Yeq) == len(Xref)

    def _run_root_solver(self, layout, Xo, steps, kw):
        """solve the problem's equations as a root: ``scipy.optimize.root`` (hybr) drives the
        residual vector (the raw equation values, read through the same evaluation the minimizer
        uses — x is written, the system settled, the step run, every value read, and everything put
        back) to zero, from the problem's current state so it converges to the root near that start.

        The result's ``fun`` is reduced to the largest absolute residual (a scalar, as the answer
        handling and the success threshold expect). A residual below ``ROOT_ACCEPT`` is ACCEPTED as
        solved even when the status flag is not success — MINPACK hybrd reports "no progress" once a
        linear system's residual hits its roundoff floor, and that exact root must be used, not
        discarded for a redundant (and less accurate) minimizer fallback. Returns None to fall back
        when the residual is genuinely not small."""
        sesh = self.sesh
        eq_refs = sesh.problem_eq
        names = list(eq_refs)
        evaluate = self._evaluator(layout, eq_refs, np.ones(len(names)), (), steps, combined=False)

        def residual(x):
            ys = evaluate(np.asarray(x, dtype=float))[2]
            return np.array([float(ys[n]) for n in names], dtype=float)

        options = dict(kw.get("options") or {})
        options.setdefault("xtol", 1e-12)  # hybr's default ~1.5e-8 only reaches ~1e-8 residual
        try:
            res = sciopt.root(
                residual, np.asarray(Xo, dtype=float), method="hybr",
                tol=kw.get("tol"), options=options,
            )
        except Exception as e:  # a system root cannot handle: fall back to the minimizer
            self.warning(f"root solve failed ({e}); falling back to the minimizer")
            return None
        fun = np.atleast_1d(np.asarray(res.fun, dtype=float)) if res.fun is not None else np.zeros(1)
        maxabs = float(np.max(np.abs(fun)))
        # trust the residual over the solver's status flag (hybr flags "no progress" while sitting
        # on the exact root of a linear system): a small residual is solved, and is used, not thrown
        res.success = bool(getattr(res, "success", False) or maxabs < ROOT_ACCEPT)
        res.fun = maxabs  # the worst residual, for the success threshold
        return res

    def _use_objective_solver(self, Xref, constraints, kw) -> bool:
        """whether this solve is a single-unknown smooth optimization the engine solves gradient-free
        (C2 / Nelder-Mead): one unknown, no inequality/equality constraints, a real objective to
        minimize (declared with ``obj=`` or told by a loop with ``step.tell``), and no method or
        options asked for. Scoped to one unknown — there the gradient-free search is cheap and
        reliable, and it runs in the shared solve path so the declared and told forms match."""
        sesh = self.sesh
        if kw.get("method") is not None or kw.get("options"):
            return False
        if len(Xref) != 1:
            return False
        if constraints:  # Nelder-Mead honors only bounds (by clipping), not constraints
            return False
        return bool(sesh.problem_objs) or bool(sesh._needs_tell)

    def _run_objective_solver(self, evaluate, Xo, kw):
        """minimize a single-unknown objective with gradient-free Nelder-Mead from the start. The
        finite-difference gradient of a gradient solver floors short of a flat optimum (the cubic of
        the multipoint rotor); the simplex reaches it. Bounds are honored by clipping x in the
        objective (no dependency on scipy's Nelder-Mead bound support), and a point the model cannot
        evaluate is a penalty so the simplex steps away from it instead of crashing the solve: an
        infinite value, worse than any the model gives (the simplex only compares values). The
        engine's refusal (IllegalArgument: a loop that does not settle, an input a reverting child
        was given read at the answer) is no penalty: it stops the solve."""
        bounds = kw.get("bounds") or []
        los = np.array([-np.inf if lo is None else lo for lo, hi in bounds], dtype=float) if bounds else None
        his = np.array([np.inf if hi is None else hi for lo, hi in bounds], dtype=float) if bounds else None
        PENALTY = float("inf")

        def obj(x):
            x = np.asarray(x, dtype=float)
            if los is not None:
                x = np.clip(x, los, his)
            try:
                return float(evaluate(x)[0])
            except IllegalArgument:
                raise  # (the engine refused: no penalty hides it)
            except Exception:
                return PENALTY  # a point outside the model's domain: step away, do not crash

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
        return res

    def _step_minimizer_kw(self) -> dict:
        """the optimizer settings of a transient's step solves: the engine's defaults, then the
        problem's run_config, then min_kw as given"""
        sesh = self.sesh
        kw = dict(min_kw_dflt)
        rc = getattr(sesh, "_run_config", None)
        if rc is not None:
            kw.update(rc.minimizer_kwargs())
        kw.update(getattr(sesh, "_min_kw_given", None) or {})
        return kw

    def _read_ahead_at(self, layout, xs) -> bool:
        """after a failed solve: does one pass settle the system at the x it evaluated last? True
        when one does not (the check reports which fields moved)"""
        sesh = self.sesh
        for x in reversed(list(xs)):
            entries = configuration.scope_open(sesh)
            try:
                layout.scatter_as(x, "solver", sesh.system)
                self._propagate_settled(entries)
            finally:
                configuration.scope_close(entries, revert=True)
            if sesh._settled is False:
                return True
        return False

    def _evaluator(self, layout, Yref, weights, constraints, steps=True, combined=True):
        """``evaluate(x) -> (objective, constraint values, {objective name: value})`` for one solve.
        An x seen before in this solve is answered from memory. Otherwise x is written, the system
        is brought up to date, the step runs (`steps`: step code, children, a loop body), the
        objective and the constraints are read, and everything written is put back, so every
        evaluation starts from the state the solve started in. `evaluate.recent` holds the last
        few x evaluated.

        The objective is the weighted sum of the ``min`` objectives minus that of the ``max`` ones
        (the strategy WSUM), or the value the loop body told at the step (``{"told": value}``).
        With `combined` False the values are read one by one (the root solver's residual vector):
        the weighted sum is not made, and the objective is None.
        """
        sesh = self.sesh
        # whether one pass settles this problem is checked for each unknown the first time an x
        # moves it (see _propagate_settled); a problem found unsettled stays so
        if sesh._settled is not False:
            sesh._settled = None
        sesh._verified = set()
        start = layout.gather()
        every = frozenset(range(len(layout)))

        kinds = sesh.solver_inst
        terms = []
        for (name, ref), weight in zip(Yref.items(), weights):
            if name in sesh._named_objs:  # named at the call, with its kind
                is_max = sesh._named_objs[name] == "max"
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
            # (whole numbers as floats: the start given as [1] is the optimizer's [1.0]; a complex x,
            # a complex-step derivative's, keeps its own key)
            x_key = np.asarray(x)
            key = (x_key.astype(float) if x_key.dtype.kind in "biu" else x_key).tobytes()
            out = seen.get(key)
            if out is not None:
                return out
            recent.append(np.array(x, copy=True))

            entries = configuration.scope_open(sesh)
            try:
                layout.scatter_as(x, "solver", sesh.system)
                if sesh._settled is None:
                    # (compared as plain floats: a numpy scalar compares slower)
                    xs = x.tolist() if hasattr(x, "tolist") else x
                    moved = frozenset(i for i, (xi, x0) in enumerate(zip(xs, start)) if xi != x0)
                    if sesh._verified >= every:
                        sesh._settled = True
                else:
                    moved = every
                self._propagate_settled(entries, moved)
                told = self._step()[0] if steps else None
                ys = {}
                if told is not None:
                    ys["told"] = told
                    objective = np.sum(np.array([told]))
                elif sesh._needs_tell:
                    given = {o: sesh._slv_kw.get(o) for o in ("vars", "obj", "zeros")}
                    raise IllegalArgument(
                        f"{', '.join(f'{o}={v!r}' for o, v in given.items() if v)} names no "
                        f"objective: the loop tells it one at every step (step.tell(value))"
                    )
                # (observed, what the solver reads is marked its own)
                mark = graph.push_mark("solver", None, sesh.system) if graph.observing else None
                was = configuration.answering(sesh)
                try:
                    self._check_pending()  # (a child's put-back input the answer reads: stop)
                    if told is None:
                        for name, ref, _, _ in terms:
                            ys[name] = ref.value(ref.comp, self)
                        objective = (
                            combine(list(ys.values()), weighted, maximized) if combined else None
                        )
                    out = (objective, tuple(read() for read in readers), ys)
                finally:
                    configuration.answering(was)
                    if mark is not None:
                        graph.pop_mark(mark)
            finally:
                configuration.scope_close(entries, revert=True)
                if sesh._armed_keys:
                    configuration.disarm(sesh)
                if sesh._pending:
                    sesh._pending.clear()

            if len(seen) >= 4096:
                seen.clear()  # a long search: bound the memory, at the price of a few repeats
            seen[key] = out
            return out

        evaluate.recent = recent
        return evaluate

    def propagate(self):
        """bring the system up to date with its inputs: rebuild the references if the structure
        changed, apply the pre signals, then run the procedures, parents before children"""
        sesh = self.sesh
        sesh.compile(sesh=sesh)
        sesh._passes += 1
        if graph.observing:  # (an observed run counts its passes)
            for obs in graph._observations:
                obs.passes += 1
        sesh.apply_pre_signals()
        sesh.run_procedures()

    def _propagate_settled(self, entries, moved=None):
        """bring the system up to date and make sure nothing is left to move. `entries` is the open
        change log that holds what was written since the inputs changed.

        One pass is enough when no signal or procedure reads what a later one writes. A second
        pass checks that: it must change nothing. In a solve the check is made once for each
        unknown, the first time an x moves it (`moved`: the unknowns, by position, that this x
        moved from where the solve started). With `moved=None` it is made every time: at the
        answer of a solve and at every rate evaluation of a transient.

        If the second pass does change something the problem says so once, and from then on
        repeats passes until one changes nothing, raising after `MAX_PASSES`."""
        sesh = self.sesh
        if graph.observing:  # (an observed run counts the settles those passes were made for)
            for obs in graph._observations:
                obs.settles += 1
        self.propagate()
        settled = sesh._settled
        if moved is not None:
            if settled is True:
                return
            if settled is None and not (moved - sesh._verified):
                return  # this x moves nothing that was not checked already

        changes = self._another_pass(entries, keyed=True)
        if not changes:
            if settled is None and moved is not None:
                sesh._verified |= moved
            return

        if settled is not False:
            sesh._settled = False
            self.warning(
                f"one pass of signals and procedures leaves {_labels(entries, changes)} "
                f"unsettled: a second pass changed them. Something reads what runs after it "
                f"(procedures run parents first, in definition order), or a procedure does not give "
                f"the same result when it runs again from the same inputs. Passes are repeated "
                f"until nothing changes." + _kept_time_moved(entries)
            )
        # a kept transient (simulate(revert=False)) marches the time forward every pass: it is not
        # a fixed point, and more passes only march it further, so keep the original bounded budget
        # and raise. Only a loop that does not move the clock is iterated to a fixed point below.
        if any(key[1] == TIME_KEY for key in entries):
            for _ in range(MAX_PASSES - 2):
                changes = self._another_pass(entries)
                if not changes:
                    return
            if all(_close(was, now) for name, was, now in changes):
                return  # round-off that never comes to rest exactly
            raise IllegalArgument(
                f"signals and procedures do not settle: {[c[0] for c in changes[:6]]} still change "
                f"after {MAX_PASSES} passes. A procedure must give the same result when it runs "
                f"again from the same inputs." + _kept_time_moved(entries)
            )

        # a coupled loop (signals feeding each other, a fixed point) settles geometrically: keep
        # passing while a value's own change still shrinks, up to SETTLE_PASSES, instead of giving
        # up at MAX_PASSES. Each value is judged on its own (`_Envelope`), so a loop at rest does not
        # hide one still contracting. A value whose finite change exceeds a billion times its own
        # smallest diverges (its first change -- a chain read ahead, a value crossing a threshold --
        # sets that smallest), and so does one that goes to inf or NaN after changing as a number.
        # When no value has set a smaller change of its own for a window of passes (SETTLE_STALL),
        # the window decides (`_Window.verdict`): values changing by round-off and repeating exactly
        # (a cycle at the float level: each value with a period of its own, or all of them together)
        # have settled; changing by round-off but not repeating (yet), they are passed on (the tail
        # of a slow contraction comes to rest; a drift, or a procedure that never repeats, meets
        # SETTLE_PASSES); a larger change raises. Values are told apart by where they are logged
        # (two parts of one name are two values).
        why = f"A coupled loop did not reach a fixed point in {SETTLE_PASSES} passes."
        envelope, window, stalled = _Envelope(), _Window(), 0
        envelope.update(changes)
        for _ in range(SETTLE_PASSES):
            changes = self._another_pass(entries, keyed=True)
            if not changes:
                return  # a fixed point: nothing moved (compared bit-exact by `_unchanged`)
            shrank, diverging, blew = envelope.update(changes)
            if blew is not None or diverging is not None:
                why = (
                    f"{_label(entries, blew)} went to an infinite or NaN value as it changed: a "
                    f"coupled loop must contract toward a fixed point (a value with no meaning in "
                    f"some state can be None there)."
                    if blew is not None
                    else f"The change of {_label(entries, diverging)} grew without bound: a coupled "
                    f"loop must contract toward a fixed point."
                )
                break
            if shrank:
                window, stalled = _Window(), 0  # a value's own change still shrinks: a new window
                continue
            window.add(changes)
            stalled += 1
            if stalled >= SETTLE_STALL:
                verdict = window.verdict()
                if verdict:
                    return  # round-off, each value repeating: settled
                if verdict is False:
                    why = (
                        "They are not converging — the change stopped shrinking: a procedure must "
                        "give the same result when it runs again from the same inputs, and a coupled "
                        "loop must contract toward a fixed point."
                    )
                    break
                stalled = 0  # (round-off, not all repeating yet: the window goes on)
        raise IllegalArgument(
            f"signals and procedures do not settle: {_labels(entries, changes)} still change. "
            + why
            + _kept_time_moved(entries)
        )

    def _another_pass(self, entries, keyed=False) -> list:
        """run one more pass; returns ``(field, value before, value after)`` for what it changed: the
        field by its name, or (`keyed`) by where `entries` logs it (`_label` names it). A component
        put in the tree during the pass is compared through the field that holds it (one built again
        from the same inputs is the same value), not field by field."""
        tree = entries.tree
        size = len(tree) if tree is not None else 0
        # the fields say whether a pass settles: the time a kept transient leaves is not one (a
        # procedure that keeps a transient moves it at every pass)
        before = {
            key: getattr(obj, name, None)
            for key, (obj, name, old) in entries.items()
            if key[1] != TIME_KEY
        }
        self.propagate()
        joined = ()
        if tree is not None and len(tree) > size:  # new objects are added at the end of the tree
            joined = set(itertools.islice(tree, size, None))
        changes = []
        for key, (obj, name, old) in entries.items():
            if name in _BOOKKEEPING or key[0] in joined or key[1] == TIME_KEY:
                continue
            now = getattr(obj, name, None)
            was = before.get(key, old)
            if not _unchanged(was, now):
                label = key if keyed else f"{getattr(obj, 'name', type(obj).__name__)}.{name}"
                changes.append((label, was, now))
        return changes

    def handle_solution(self, answer, Xref, Yref, output):
        """report the answer the optimizer returned and `apply_answer` wrote: the objective and
        constraint values are read off the system as it is. A failed answer is reported the same
        way before `opt_fail` is followed."""
        sesh = self.sesh
        if self.log_level < 10:
            self.info(f"handiling solution: {answer}")
        thresh = sesh.success_thresh

        output["Xans"] = dict(zip(Xref, answer.x))
        for name, kept in sesh._var_alias.items():  # an unknown merged into another by a signal
            if kept in output["Xans"]:
                output["Xans"][name] = output["Xans"][kept]
        was = configuration.answering(sesh)
        try:
            self._check_pending()  # (a child's put-back input the answer reads: stop)
            output["Yobj"] = {p: yit.value(yit.comp, self) for p, yit in Yref.items()}
            cons = sesh.constraints
            output["Ycon"] = {
                name: con["value"]() for con, name in zip(cons["constraints"], cons["info"])
            }
        finally:
            configuration.answering(was)

        de = answer.fun
        # the default threshold is on a residual: an objective's value at its optimum may be any
        # number, held to a threshold only where one is given (the verb's, or the system's own); no
        # threshold (0 or None) holds nothing, and a failed solve is a failure whatever it is
        held = bool(thresh) and (
            not (sesh.problem_objs or sesh._needs_tell) or "success_thresh" in vars(sesh)
        )
        if answer.success and (de < thresh if held else True):
            sesh.system._converged = True  # TODO: put in context
            sesh._converged = True
            output["success"] = True

        elif answer.success:
            # out of threshold condition
            self.warning(
                f"solver didnt meet threshold: {de} <? {thresh} ! {answer.x} -> residual: {answer.fun}"
            )
            sesh.system._converged = False
            sesh._converged = False
            output["success"] = False  # only false with threshold

        else:
            sesh.system._converged = False
            sesh._converged = False
            if self.opt_fail:
                raise Exception(f"solver didnt converge: {answer}")
            else:
                self.warning(f"solver didnt converge: {answer}")
            output["success"] = False

        return output

    # Solver Parsing Methods

    def pos_obj(self, ref):
        """an equation's residual as an objective, when a problem has equations and no objective:
        the strategy SS, 1 + r**2"""
        residual = STRATEGIES["SS"]

        def f(sys, prob):
            return residual(ref.value(sys, prob))

        return ref.copy(key=f)

    @property
    def final_objectives(self) -> dict:
        """returns the final objective of the system, depending on mixed objective, equalities, and constraints"""
        sesh = self.sesh
        Yobj = sesh.problem_objs
        Yeq = sesh.problem_eq
        Xss = sesh.problem_opt_vars
        if Yobj:
            return Yobj  # here is your application objective, sir

        # now make up an objective
        elif not Yobj and Yeq:
            # TODO: handle case of Yineq == None with root solver
            self.info(f"making Yobj from Yeq: {Yeq}")
            Yobj = {k: self.pos_obj(v) for k, v in Yeq.items()}

        elif not Yobj:
            # no declared objective: the solve only needs to satisfy the
            # constraints, so the objective is constant — any feasible point is
            # acceptable and the free variables are left where they are.
            if self.is_root:
                self.info(f"no objective; solving for feasibility only: {Xss}")

            def feasibility(sys, prob) -> float:
                return 1.0

            Yobj = {"smallness": Ref(sesh.system, feasibility)}
        return Yobj  # our residual based objective

    def sys_solver_constraints(self, add_con=None, combo_filter=True, **kw):
        """formatted as arguments for the solver"""
        from engforge.solver_utils import create_constraint

        sesh = self.sesh
        Xrefs = sesh.Xref

        system = sesh.system
        sys_refs = sesh._sys_refs
        all_refz = sesh.ref_attrs

        extra_kw = self.kwargs

        # TODO: move to kwarg parsing on setup
        deactivated = (
            ext_str_list(extra_kw, "deactivate", [])
            if "deactivate" in extra_kw and extra_kw["deactivate"]
            else []
        )
        activated = (
            ext_str_list(extra_kw, "activate", [])
            if "activate" in extra_kw and extra_kw["activate"]
            else []
        )

        slv_inst = sys_refs.get("type", {}).get("solver", {})
        trv_inst = {v.var: v for v in sys_refs.get("type", {}).get("time", {}).values()}
        sys_refs = sys_refs.get("attrs", {})

        if add_con is None:
            add_con = {}

        # The official definition of X var order
        Nstates = len(Xrefs)
        Xvars = list(Xrefs)  # get names of solvers + dynamics

        # constraints lookup
        bnd_list = [[None, None]] * Nstates
        con_list = []
        con_info = []  # names of constraints
        constraints = {
            "constraints": con_list,
            "bounds": bnd_list,
            "info": con_info,
        }

        if isinstance(add_con, dict):
            # Remove None Values
            nones = {k for k, v in add_con.items() if v is None}
            for ki in nones:
                constraints.pop(ki, None)
            assert all(
                [callable(v) for k, v in add_con.items()]
            ), f"all custom input for constraints must be callable with X as argument"
            constraints["constraints"].extend(
                [v for k, v in add_con.items() if v is not None]
            )

        if add_con is False:
            constraints = {}  # youre free!
            return constraints

        # Add Constraints
        ex_arg = {"con_args": (), **kw}

        # TODO: dynamic limits
        # Establish Anonymous Problem Constraint Refs
        for slvr, ref in sesh.problem_opt_vars.items():
            assert not all(
                (slvr in slv_inst, slvr in trv_inst)
            ), f"solver and integrator share parameter {slvr} "
            # an unknown merged into another (one signal class) bounds the one it joined
            xname = sesh._var_alias.get(slvr, slvr)
            if slvr in slv_inst:
                slv = slv_inst[slvr]
                slv_var = True  # mark a static varible
            elif slvr in trv_inst:
                slv = trv_inst[slvr]
                slv_var = False  # a dynamic variable
            else:
                self.warning(f"no solver instance for {slvr} ")
                continue

            slv_constraints = slv.constraints
            if log.log_level < 7:
                self.debug(f"constraints {slvr} {slv_constraints}")

            # combine the independent variables into one, but allow multiple dependent objectives for constraints/objectives
            for ctype in slv_constraints:
                cval = ctype["value"]
                kind = ctype["type"]
                var = ctype["var"]
                if log.log_level < 3:
                    self.msg(f"const: {slvr} {ctype}")

                if cval is not None and xname in Xvars:
                    # Check for combos & activation
                    combos = None
                    if "combos" in ctype:
                        combos = ctype["combos"]
                        combo_var = ctype["combo_var"]
                        active = ctype.get("active", True)
                        in_activate = (
                            any([arg_var_compare(combo_var, v) for v in activated])
                            if activated
                            else False
                        )
                        in_deactivate = (
                            any([arg_var_compare(combo_var, v) for v in deactivated])
                            if deactivated
                            else False
                        )

                        if log.log_level <= 5:
                            self.debug(f"filter combo: {ctype}=?{extra_kw}")

                        # Check active or activated
                        if not active and not activated:
                            if log.log_level < 3:
                                self.msg(f"skip con: inactive {var} {slvr} {ctype}")
                            continue

                        elif not active and not in_activate:
                            if log.log_level < 3:
                                self.msg(f"skip con: inactive {var} {slvr} {ctype}")
                            continue

                        elif active and in_deactivate:
                            if log.log_level < 3:
                                self.msg(f"skip con: deactivated {var} {slvr} ")
                            continue

                    # (an unknown named at the call keeps every bound declared on it)
                    if combos and combo_filter and slvr not in sesh._named_vars:
                        filt = filter_combos(combo_var, slv, extra_kw, combos)
                        if not filt:
                            if log.log_level < 5:
                                self.debug(
                                    f"filtering constraint={filt} {var} |{combos}"
                                )
                            continue

                    if log.log_level < 10:
                        self.debug(f"adding var constraint {var,slvr,ctype,combos}")

                    # get the index of the variable
                    x_inx = Xvars.index(xname)

                    # lookup rates for overlapping dynamic variables
                    rate_val = None
                    if sesh._dxdt is not None:
                        if isinstance(sesh._dxdt, dict) and not slv_var:
                            rate_val = sesh._dxdt.get(slvr, 0)
                        elif not slv_var:
                            rate_val = 0

                    # add the dynamic parameters when configured
                    if not slv_var and rate_val is not None:
                        # print(f'adding dynamic constraint {slvr} {rate_val}')
                        # if kind in ('min','max') and slvr in Xvars:
                        varref = Xrefs[xname]
                        # varref = slv.rate_ref
                        # Ref Case
                        ccst = ref_to_val_constraint(
                            system,
                            varref.comp,
                            system.last_context,
                            Xrefs,
                            varref,
                            kind,
                            rate_val,
                            **kw,
                        )
                        # con_list.append(ccst)
                        con_info.append(
                            f"dxdt_{varref.comp.classname}.{slvr}_{kind}_{cval}"
                        )
                        con_list.append(ccst)

                    # elif slv_var:
                    elif slv_var:
                        # establish simple bounds w/ solver
                        if (
                            kind in ("min", "max")
                            and xname in Xvars
                            and isinstance(cval, (int, float))
                        ):
                            # intersected: names merged into one unknown each bound it
                            minv, maxv = bnd_list[x_inx]
                            if kind == "min":
                                minv = cval if minv is None else max(minv, cval)
                            else:
                                maxv = cval if maxv is None else min(maxv, cval)
                            bnd_list[x_inx] = [minv, maxv]

                        # add the bias of cval to the objective function
                        elif kind in ("min", "max") and xname in Xvars:
                            varref = Xrefs[xname]
                            # Ref Case
                            ccst = ref_to_val_constraint(
                                system,
                                varref.comp,
                                system.last_context,
                                Xrefs,
                                varref,
                                kind,
                                cval,
                                **kw,
                            )
                            con_info.append(f"val_{ref.comp.classname}_{kind}_{slvr}")
                            con_list.append(ccst)

                        else:
                            self.warning(
                                f"bad constraint: {cval} {kind} {slv_var}|{slvr}"
                            )

        for x_inx, (lo, hi) in enumerate(bnd_list):
            if lo is not None and hi is not None and lo > hi:
                names = [Xvars[x_inx]] + [n for n, k in sesh._var_alias.items() if k == Xvars[x_inx]]
                raise IllegalArgument(
                    f"the bounds of the unknown {' / '.join(names)} do not overlap: min {lo} > "
                    f"max {hi}" + (" (its names are one quantity, so their bounds meet)" if len(names) > 1 else "")
                )

        # Add Constraints
        for slvr, ref in self.problem_ineq.items():
            slv = slv_inst[slvr]
            slv_constraints = slv.constraints
            parent = self.get_parent_key(slvr, look_back_num=2)  # get the parent comp
            for ctype in slv_constraints:
                cval = ctype["value"]
                kind = ctype["type"]
                if cval is not None:
                    name = f"ineq_{parent}{ref.comp.classname}.{slvr}_{kind}_{cval}"
                    if log.log_level < 5:
                        self.debug(f"filtering constraint {slvr} |{name}")
                    con_info.append(name)
                    con_list.append(
                        create_constraint(
                            system,
                            ref.comp,
                            Xrefs,
                            "ineq",
                            cval,
                            system.last_context,
                            **kw,
                        )
                    )

        for slvr, ref in self.problem_eq.items():
            parent = self.get_parent_key(slvr, look_back_num=2)  # get the parent comp
            if slvr in sesh._named_zeros:  # named at the call: its path is zero
                con_info.append(f"eq_{slvr}")
                con_list.append(
                    create_constraint(system, ref.comp, Xrefs, "eq", ref, system.last_context, **kw)
                )
            elif slvr in slv_inst and slvr in all_refz.get("solver.eq", {}):
                slv = slv_inst[slvr]
                slv_constraints = slv.constraints

                for ctype in slv_constraints:
                    cval = ctype["value"]
                    kind = ctype["type"]
                    if cval is not None:
                        name = f"eq_{parent}{ref.comp.classname}.{slvr}_{kind}_{cval}"
                        if log.log_level < 5:
                            self.debug(f"filtering constraint {slvr} |{name}")
                        # one info label per constraint (stays aligned with con_list)
                        con_info.append(name)
                        con_list.append(
                            create_constraint(
                                system,
                                ref.comp,
                                Xrefs,
                                "eq",
                                cval,
                                system.last_context,
                                **kw,
                            )
                        )
            else:
                # This must be a dynamic rate
                self.debug(f"dynamic rate eq {slvr} ")
                con_info.append(f"eq_{parent}{ref.comp.classname}.{slvr}_rate")
                con_list.append(
                    create_constraint(
                        system,
                        ref.comp,
                        Xrefs,
                        "eq",
                        ref,
                        system.last_context,
                        **kw,
                    )
                )

        # C2-lift: a lifted unknown's bounds come from its declaration (the normal per-var loop does
        # not reach a scoped lifted name); set them by position so a search (DE) has min/max on each
        for i, nm in enumerate(Xvars):
            ref = Xrefs.get(nm)
            if isinstance(ref, LiftRef):
                bnd_list[i] = list(ref.bounds)

        return constraints

    # General method to distribute input to internal components
    @classmethod
    def parse_default(self, key, defaults, input_dict, rmv=False, empty_str=True):
        """splits strings or lists and returns a list of options for the key, if nothing found returns None if fail set to True raises an exception, otherwise returns the default value"""
        if key in input_dict:
            # kwargs will no longer have key!
            if not rmv:
                option = input_dict.get(key)
            else:
                option = input_dict.pop(key)
            # print(f'removing option {key} {option}')
            if option is None:
                return option, False

            elif isinstance(option, (int, float, bool)):
                return option, False

            elif isinstance(option, str):
                if not empty_str and not option:
                    return None, False

                option = split_top(option)  # (an expression's own commas are not names')

            if isinstance(option, (list, tuple)):  # names, without the spaces around them
                option = [o.strip() if isinstance(o, str) else o for o in option]
            return option, False

        elif key in defaults:
            return defaults[key], True

        return None, None

    @classmethod
    def get_extra_kws(
        cls,
        kwargs,
        _check_keys: dict = slv_dflt_options,
        rmv=False,
        use_defaults=True,
    ):
        """extracts the combo input from the kwargs"""
        # extract combo input
        if not _check_keys:
            return {}
        _check_keys = _check_keys.copy()
        # TODO: allow extended check_keys / defaults to be passed in, now every value in check_keys has a default
        cur_in = kwargs
        output = {}
        for p, dflt in _check_keys.items():
            val, is_dflt = cls.parse_default(p, _check_keys, cur_in, rmv=rmv)
            if not is_dflt:
                output[p] = val
            elif use_defaults:
                output[p] = val
            if rmv:
                cur_in.pop(p, None)

        # copy from data
        filtr = dict(
            list(
                filter(
                    lambda kv: kv[1] is not None or kv[0] in _check_keys,
                    output.items(),
                )
            )
        )
        # print(f'got {combos} -> {comboos} from {kwargs} with {_check_keys}')
        return filtr

    # State Interfaces
    @property
    def output_state(self) -> dict:
        """the values a row records: every field, property and component of the system"""
        sesh = self.sesh
        out = Ref.refset_get(sesh.all_system_references, sys=sesh.system, prob=self)
        # Integration
        if sesh._dxdt == True:
            out["time"] = sesh._now()

        return out

    def get_ref_values(self, refs=None):
        """returns the values of the refs"""
        sesh = self.sesh
        if refs is None:
            if sesh._volatile_refs:
                sesh.gather_record_refs(sesh=sesh)  # what the components just computed
            refs = sesh.all_system_references
        return Ref.refset_get(refs, sys=self.system, prob=self)

    def values(self, keys=None):
        """live snapshot of the system's references as a plain dict — the 1.0
        state inspector that replaces the `data_dict` object surface.

        :param keys: optional glob pattern or iterable of patterns (fnmatch,
            case-insensitive) filtering the dotted ref names; default is every
            system reference. Example: ``prob.values("comp.*")``.
        """
        vals = self.get_ref_values()
        if keys is None:
            return vals
        import fnmatch

        pats = [keys] if isinstance(keys, str) else list(keys)
        return {
            k: v
            for k, v in vals.items()
            if any(fnmatch.fnmatch(k.lower(), p.lower()) for p in pats)
        }

    def set_ref_values(self, values, refs=None, scope="sref"):
        """returns the values of the refs"""
        # TODO: add checks for the refs
        if refs is None:
            sesh = self.sesh
            refs = sesh.all_comps_and_vars
        return Ref.refset_input(refs, values, scope=scope)

    def revert_to_start(self):
        """put back every field changed since this context was entered, and the time a transient
        kept for what it marched (graph.keep_time); nothing when it is not open"""
        if self._changes is not None:
            configuration.scope_revert(self._changes)

    def _revert(self, exact=False):
        """put back what changed since this context was entered, then bring the system up to date at
        those inputs: the pre phase runs once (what it writes stays, as it always has), and at a root
        the post phase, whose field writes are put back (a booking or a count is not made again for
        a state it was made for). `exact` (an error): the pre phase's writes are put back too, so
        what failed is not done again; only what is kept outside fields is refreshed. A verb's point
        leaves this to the next point or to its verb. If it raises, the fields stay put back and the
        problem says so."""
        sesh = self.sesh
        if sesh not in graph.open_problems:
            return  # closed by a problem around it, which put back what it changed
        self.revert_to_start()
        if self._point is not None:
            return
        # a problem run by this refresh is not a child of the last case: that case is done
        refreshing, sesh._refreshing = sesh._refreshing, self.is_root or sesh._refreshing
        try:
            if exact:
                self._refresh(sesh, self.pre_execute)
            else:
                self.pre_execute()  # rebuilds the references first if a component was put back
            if self.is_root:
                self._refresh(sesh, self.post_execute)
        except Exception as again:
            self.warning(
                f"bringing the system up to date after putting it back raised {again!r}: its "
                f"fields are back, what it keeps outside them may not match"
            )
        finally:
            sesh._refreshing = refreshing

    @staticmethod
    def _refresh(problem, phase):
        """run `phase` and put back every field it writes: only what is kept outside fields moves"""
        entries = configuration.scope_open(problem)
        try:
            phase()
        finally:
            configuration.scope_close(entries, revert=True)

    def write_point(self, point: dict, scope="state"):
        """write an input point onto the system. Components go in first, outermost slot first,
        and the references are rebuilt after each one, so a value given for a field of a component
        of the same point lands on that component. A key nothing answers to is warned about."""
        sesh = self.sesh
        mark = graph.push_mark("point", None, sesh.system) if graph.observing else None
        try:
            sesh.compile(sesh=sesh)  # e.g. the active item of a collection moved since the last point
            rest = dict(point)
            while rest:
                comps = sesh.all_comps
                slots = [k for k in rest if not isinstance(k, Ref) and k in comps]
                if not slots:
                    break
                key = min(slots, key=lambda k: k.count("."))
                if sesh._problem is not None and isinstance(getattr(comps[key], "address", None), tuple):
                    sesh._problem.__dict__.setdefault("_wrote", {}).setdefault(comps[key].address, key)
                comps[key].set_value(rest.pop(key))
                sesh.compile(sesh=sesh)
            if rest:
                rest = sesh._inputs_at_roots(rest, sesh=sesh)
                Ref.refset_input(sesh.all_comps_and_vars, rest, fail=False, scope=scope)
                sesh.compile(sesh=sesh)
        finally:
            if mark is not None:
                graph.pop_mark(mark)

    # System Events
    def _apply_signal(self, sig):
        """a field-to-field signal of the pre phase copies its class's root, so a chain of them
        needs no order; any other signal copies its source"""
        mark = (
            graph.push_mark(
                "signal",
                getattr(getattr(sig, "signal", None), "name", None),
                getattr(sig, "system", None),
            )
            if graph.observing
            else None
        )
        try:
            aliases = self.sesh._aliases
            if aliases and sig.mode in ("pre", "both") and _is_field(sig.source):
                leaves = _leaves(sig.target)
                root = aliases.get(leaves[0].address) if leaves else None
                if root is not None:
                    sig.target.set_value(root.value())
                    return
            sig.apply()
        finally:
            if mark is not None:
                graph.pop_mark(mark)

    def apply_pre_signals(self):
        """applies all pre signals: as the build laid them out (`_lay_out_pre_pass`); while
        observed, or logging each signal, by the loop over the signal table"""
        msg_lvl = self.log_level <= 2
        if self.log_level < 5:
            self.msg(f"applying pre signals", lvl=6)
        sesh = self.sesh
        laid = sesh._pre_pass if not msg_lvl and not graph.observing else None
        if laid is not None:
            for sig, root in laid:
                if sesh._pre_pass is not laid:  # built again during this pass: the rest as the loop
                    self._apply_signal(sig)
                elif root is not None:
                    sig.target.set_value(root.value())
                else:
                    sig.apply()
            return
        for signame, sig in sesh.signals.items():
            if sig.mode == "pre" or sig.mode == "both":
                if msg_lvl:
                    self.msg(f"applying pre signals: {signame}", lvl=3)
                self._apply_signal(sig)

    def apply_post_signals(self):
        """applies all post signals"""
        msg_lvl = self.log_level <= 2
        if self.log_level < 5:
            self.msg(f"applying post signals", lvl=6)
        for signame, sig in self.sesh.signals.items():
            if sig.mode == "post" or sig.mode == "both":
                if msg_lvl:
                    self.msg(f"applying post signals: {signame}", lvl=3)
                self._apply_signal(sig)

    def run_procedures(self, post=False):
        """run the selected procedures of the pre phase (or of the post phase) once each, parents
        before children. When one changes the structure (it puts a component in a slot), the problem
        is rebuilt, the phase's signals are applied again, and the procedures not run yet go on: the
        component now in the slot runs its own, and the one that put it there does not run again."""
        sesh = self.sesh
        done = set()
        rebuilt_by = {}  # dotted name -> how often it changed the structure in this pass
        while True:
            rebuilt = None
            for name, fn in list((sesh._post_procedures if post else sesh._procedures).items()):
                # the object and the procedure's own name on it (two procedures may share a function)
                key = (id(fn.__self__), name.rsplit(".", 1)[-1])
                if key in done:
                    continue
                done.add(key)
                if self.log_level < 10:
                    self.debug(f"procedure {name}")
                if key in _running_procedures:
                    raise IllegalArgument(
                        f"procedure {name} started a problem that runs {name} again; tag it "
                        f"@Solver.procedure(combos=...) with a combo the inner problem does not select"
                    )
                _running_procedures.add(key)
                # (observed: what it writes and reads, and the problems it runs, are its)
                mark = graph.push_mark("procedure", key[1], fn.__self__) if graph.observing else None
                try:
                    fn()
                finally:
                    _running_procedures.discard(key)
                    if mark is not None:
                        graph.pop_mark(mark)
                if sesh.compile(sesh=sesh):
                    rebuilt = name
                    break
            if rebuilt is None:
                return
            rebuilt_by[rebuilt] = rebuilt_by.get(rebuilt, 0) + 1
            if rebuilt_by[rebuilt] > MAX_PASSES:
                raise IllegalArgument(
                    f"procedure {rebuilt} put a new component in the tree {MAX_PASSES} times in one "
                    f"pass, and the new one's procedures do the same: a pass of it never ends"
                )
            if sum(rebuilt_by.values()) > 10 * MAX_PASSES:  # a tree that grows at every rebuild
                raise IllegalArgument(
                    f"procedures changed the structure {10 * MAX_PASSES} times in one pass (the last "
                    f"was {rebuilt}): each new component puts in another, a pass of them never ends"
                )
            if not post:  # the new component's inputs; post signals apply once per post phase
                sesh.apply_pre_signals()

    def pre_execute(self):
        """bring the system up to date with its inputs before anything is read (see `propagate`)"""
        if log.log_level < 5:
            self.msg(f"pre execute")
        self.propagate()

    def post_execute(self):
        """the post phase: apply the post/both signals, then run the post procedures (at the answer
        of a steady point, before every row (a transient's at its output times), and when a context
        exits that keeps). It runs once per state: again only after something changed. Each runs
        once: a post signal does not see what a post procedure writes in the same phase."""
        sesh = self.sesh
        state = (graph.stamp, sesh._time)
        if sesh._posted_at == state:
            return
        if log.log_level < 5:
            self.msg(f"post execute")
        sesh.apply_post_signals()
        sesh.run_procedures(post=True)
        sesh._posted_at = (graph.stamp, sesh._time)

    # Logging to class logger
    @property
    def identity(self):
        return f"PROB|{str(self.session_id)[0:5]}"

    @property
    def log_level(self):
        return log.log_level

    def msg(self, msg, *a, **kw):
        if log.log_level < 5:
            log.msg(
                f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
                *a,
                **kw,
            )

    def debug(self, msg, *a, **kw):
        if log.log_level <= 15:
            log.debug(
                f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
                *a,
                **kw,
            )

    def warning(self, msg, *a, **kw):
        log.warning(
            f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
            *a,
            **kw,
        )

    def info(self, msg, *a, **kw):
        log.info(
            f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
            *a,
            **kw,
        )

    def error(self, error, msg, *a, **kw):
        log.error(
            error,
            f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
            *a,
            **kw,
        )

    def critical(self, msg, *a, **kw):
        log.critical(
            f"{self.identity}|[{self.level_number}-{self.level_name}]  {msg}",
            *a,
            **kw,
        )

    # Safe Access Methods
    @property
    def ref_attrs(self):
        return self.sesh._sys_refs.get("attrs", {}).copy()

    @property
    def attr_inst(self):
        return self.sesh._sys_refs.get("type", {}).copy()

    @property
    def dynamic_comps(self):
        return self.sesh._sys_refs.get("dynamic_comps", {}).copy()

    # Instances
    @property
    def integrators(self):
        return self.attr_inst.get("time", {}).copy()

    @property
    def signal_inst(self):
        return self.attr_inst.get("signal", {}).copy()

    @property
    def solver_inst(self):
        return self.attr_inst.get("solver", {}).copy()

    @property
    def kwargs(self):
        """copy of slv_kw args"""
        return self.sesh._slv_kw.copy()

    @property
    def dynamic_state(self):
        return self.ref_attrs.get("dynamics.state", {}).copy()

    @property
    def dynamic_rate(self):
        return self.ref_attrs.get("dynamics.rate", {}).copy()

    @property
    def problem_input(self):
        return self.ref_attrs.get("dynamics.input", {}).copy()

    @property
    def integrator_vars(self):
        return self.ref_attrs.get("time.var", {}).copy()

    @property
    def integrator_rates(self):
        return self.ref_attrs.get("time.rate", {}).copy()

    # Y solver variables
    @property
    def problem_objs(self):
        return self.ref_attrs.get("solver.obj", {}).copy()

    @property
    def problem_eq(self):
        base_eq = self.ref_attrs.get("solver.eq", {}).copy()
        if self._dxdt in [True, None] or self._dxdt is False:
            return base_eq  # wysiwyg
        base_eq.update(self.dynamic_rate_eq)

        if len(base_eq) > len(self.Xref):
            self.warning(
                f"problem_eq has more items than variables {base_eq} {self.Xref}"
            )
            # TODO: in this case combine the rate_eq to prevent this error

        return base_eq

    @property
    def dynamic_rate_eq(self):
        # Add Dynamics Rate Equalities
        base_eq = {}
        if self._dxdt in [True, None] or self._dxdt is False:  # zero case
            return base_eq

        Xrefs = self.Xref
        system = self.system
        # henceforth, the rate shall be equal to somethign!
        base_eq.update(self.dynamic_rate)
        base_eq.update(self.filter_vars(self.integrator_rates))
        out = {}
        # TODO: handle callable case
        if self._dxdt is not None and (
            isinstance(self._dxdt, dict) or abs(self._dxdt) > 0
        ):
            # add in the dynamic rate constraints
            for var, varref in base_eq.items():
                if isinstance(self._dxdt, dict) and var in self._dxdt:
                    rate_val = self._dxdt.get(var, 0)  # zero default rate
                elif isinstance(self._dxdt, (int, float)):
                    rate_val = self._dxdt
                    con_ref = ref_to_val_constraint(
                        system,
                        varref.comp,
                        system.last_context,
                        Xrefs,
                        varref,
                        "min",
                        rate_val,
                        return_ref=True,
                    )
                    out[var] = con_ref
                else:
                    out[var] = varref  # zip rate
        else:
            # thou shalt be zero (no ref modifications)
            out = base_eq

        return out

    @property
    def problem_ineq(self):
        return self.ref_attrs.get("solver.ineq", {}).copy()

    @property
    def signals_source(self):
        return self.ref_attrs.get("signal.source", {}).copy()

    @property
    def signals_target(self):
        return self.ref_attrs.get("signal.target", {}).copy()

    @property
    def signals(self):
        return self.ref_attrs.get("signal.signal", {}).copy()

    # formatted output
    @property
    def is_active(self):
        """checks if the context has been entered and not exited"""
        return self.entered and not self.exited

    @classmethod
    def cls_is_active(cls):
        """checks if the cache has a session"""
        if cls.class_cache and hasattr(cls.class_cache, "session"):
            return True
        return False

    @classmethod
    def is_nested(cls) -> bool:
        """True when a problem started now runs inside another: a problem is active, or a
        procedure is running (a problem runs its procedures before it becomes the active one)."""
        return cls.cls_is_active() or bool(_running_procedures)

    @property
    def solveable(self):
        """checks the system's references to determine if its solveabl"""
        if self.sesh.problem_opt_vars:
            # TODO: expand this
            return True
        return False

    @property
    def integrator_rate_refs(self):
        """the rates of the transient state: the dynamic states' and the integrators', each under
        its state's path from the system"""
        dc = self.dynamic_state.copy()
        for int_name, intinst in self.integrators.items():
            key = _state_name(int_name, intinst)
            if key in dc:
                raise KeyError(f"conflict with integrator name {key} and dynamic state")
            dc.update({key: intinst.rate_ref})
        return dc

    @property
    def integrator_var_refs(self):
        """the transient state: the dynamic states and the integrated fields, each under its path
        from the system (two components of one class each have their own)"""
        dc = self.dynamic_state.copy()
        for int_name, intinst in self.integrators.items():
            key = _state_name(int_name, intinst)
            if key in dc:
                raise KeyError(f"conflict with integrator name {key} and dynamic state")
            dc.update({key: intinst.var_ref})
        return dc

    # Dataframe support

    @property
    def numeric_data(self):
        """numeric rows over the WHOLE run (all cases of the Result)"""
        return self.sesh._result.numeric_rows

    @property
    def dataframe(self) -> pd.DataFrame:
        """the run's combined dataframe (all cases); per-case frames live on
        `self.result.cases[i].dataframe`"""
        return pd.DataFrame(self.numeric_data)

    # TODO: expose optoin for saving all or part of the system information, for now lets default to all (saftey first, then performance :)
    def get_parent_key(self, key, look_back_num=1):
        """returns the parent key of the key"""
        if not key:
            return ""
        elif key.count(".") >= look_back_num:
            return ".".join(key.split(".")[:-look_back_num]) + "."
        return ""

    # Dynamics Interface
    def filter_vars(self, refs: list):
        """the references to attributes (a field or a property: not a function)"""
        return {
            f"{self.get_parent_key(k)}{v.key}": v
            for k, v in refs.items()
            if not v.key_override
        }

    # X solver variable refs
    @property
    def problem_opt_vars(self) -> dict:
        """solver variables"""
        return self.ref_attrs.get("solver.var", {}).copy()

    @property
    def all_problem_vars(self) -> dict:
        """solver variables + dynamics states when dynamic_solve is True + the unknowns lifted from
        this problem's children (C2-lift: each is driven by this solve and applied to its child)"""
        varx = self.ref_attrs.get("solver.var", {}).copy()
        # Add the dynamic states to be optimized (ignore if integrating)
        sesh = self.sesh
        if sesh.dynamic_solve and not sesh._dxdt is True:
            varx.update(sesh.dynamic_state)
            varx.update(self.filter_vars(sesh.integrator_vars))
        # C2-lift: a child's lift= unknowns are this solve's unknowns — one per child. Read the
        # children off THIS object (`_condensed_vars` calls this on the compiling context, whose
        # resolved `self.sesh` can be a different object), under a name stable across compiles
        # (id(child)) so the optimizer's x maps to it consistently.
        for child in (getattr(self, "_children", None) or getattr(sesh, "_children", None) or ()):
            for i, lr in enumerate(getattr(child, "_lift_refs", ()) or ()):
                varx[f"{lr.key}@{id(child)}:{i}"] = lr
        return varx

    @property
    def dynamic_solve(self) -> bool:
        """indicates if the system is dynamic"""
        sesh = self.sesh
        dxdt = sesh._dxdt

        if dxdt is None or dxdt is False:
            return False

        if dxdt is True:
            return True

        in_type = isinstance(dxdt, (dict, float, int))
        bool_type = isinstance(dxdt, bool) and dxdt == True
        if in_type or bool_type:
            return True

        return False

    @property
    def all_variables(self) -> dict:
        """returns all variables in the system"""
        return self.all_refs["attributes"]

    @property
    def all_comps(self) -> dict:
        """returns all variables in the system"""
        return self.all_refs["components"]

    @property
    def all_components(self) -> dict:
        """returns all variables in the system"""
        return self.all_refs["components"]

    @property
    def all_comps_and_vars(self) -> dict:
        sesh = self.sesh
        refs = sesh.all_refs
        attrs = refs["attributes"].copy()
        comps = refs["components"].copy()
        attrs.update(comps)
        return attrs

    @property
    def all_system_references(self) -> dict:
        sesh = self.sesh
        refs = sesh.all_refs
        out = {}
        out.update(refs["attributes"])
        out.update(refs["properties"])
        return out

    def __str__(self):
        # TODO: expand this
        return f"ProblemContext[{self.level_name:^12}][{str(self.session_id)[0:8]}-{str(self._problem_id)[0:8]}][{self.system.identity}]"


# TODO: move all system_reference concept inside problem context, remove from system/tabulation ect.
# TODO: use prob.register/change(comp,key='') to add components to the problem context, mapping subcomponents to the problem context
# TODO: make a graph of all problem dependencies and use that to determine the order of operations, and subsequent updates.


# subclass before altering please!
ProblemExec.class_cache = ProblemExec


#: what the root context of a problem takes as its options (ProblemExec.__init__ and
#: establish_system): the rest of what a verb is given is its input matrix
ROOT_OPTIONS = frozenset(slv_dflt_options) | frozenset(dflt_parse_kw) | {"level_name", "root", "min_kw", "dxdt"}
#: options that say which declarations exist (signals, procedures, ...): every verb takes them
SELECTION_OPTIONS = ("combos", "ign_combos", "only_combos", "activate", "deactivate", "only_active")
#: options that select or configure a solver: `eval` does not solve and refuses them
SOLVER_ONLY = tuple(k for k in slv_dflt_options if k not in SELECTION_OPTIONS) + (
    "scope",
    "config",
    "run_config",
    "min_kw",
    "opt_fail",
    "success_thresh",
)
#: what each verb takes besides its inputs and its root's options (an input when the system has a
#: field or a slot of that name: given in the verb's `inputs=` dict, or at a call)
_EVERY_VERB = ("carry", "sequence", "inputs", "observe")
VERB_OPTIONS = {
    "eval": _EVERY_VERB,
    "solve": _EVERY_VERB + ("scope", "config"),
    "search": _EVERY_VERB + ("scope", "config"),
    "simulate": _EVERY_VERB + ("dt", "endtime", "time", "integrator"),
}


def _left_changed(entries) -> bool:
    """a field the change log `entries` holds is at another value than its old one (the time and
    bookkeeping aside): something was written and kept. A component put in a slot is another
    value unless it is one built again from the same inputs (`_unchanged`)"""
    return any(
        not _unchanged(old, getattr(obj, name, None))
        for key, (obj, name, old) in entries.items()
        if key[1] != TIME_KEY and name not in _BOOKKEEPING
    )


def _read_option(option, text):
    """the expression `text` given as `option` (obj=, zeros=): IllegalArgument when it cannot
    be read"""
    try:
        return parse_expression(text)
    except ExpressionError as error:
        raise IllegalArgument(f"{option}={text!r}: {error}") from None


def _is_value_of(system, name) -> bool:
    """`name` is a field, a property or a slot of `system`"""
    return graph.schema(type(system)).named(name) is not None


def _names_nothing(option, text, name, system) -> str:
    return (
        f"{option}={text!r}: {name} names no field, property or slot of {type(system).__name__} "
        f"(a child problem's value is named by the child and the value: {name}.<value>)"
    )


def _step_code_term(system, path):
    """``(name, value)`` when `path` reads `value` of the problems the step code ``name`` of a
    component `system` holds gives (``inner.runs.y``: the step code ``runs`` of the component in
    the slot ``inner``), else None"""
    names = [n for n, (_, _, mode) in system.collect_procedures().items() if mode == "each"]
    for name in sorted(names, key=len, reverse=True):
        if path.startswith(name + "."):
            return name, path[len(name) + 1 :]
    return None


def _filled(rows, key) -> list:
    """the value `key` row by row, the last one carried where a row does not hold it (a sparse
    row holds what changed)"""
    out, last = [], np.nan
    for row in rows:
        last = row.get(key, last)
        out.append(last)
    return out


def _child_trace(case, name, column) -> Trace:
    """the value `column` recorded by the problems named `name` that ran in `case`'s latest
    pass: the rows of each of their cases, and the times each case recorded them at (None for a
    case that recorded no time)"""
    results = [r for r in case.children if getattr(r, "name", None) == name]
    if not results:
        raise ExpressionError(f"no problem named {name} ran at this step")
    cases, times = [], []
    for result in results:
        for c in result.cases:
            rows = [c.rows[i] for i in sorted(c.rows)]
            if rows and not any(column in row for row in rows):
                raise ExpressionError(f"{name} recorded no value {column!r}")
            try:
                cases.append(np.array(_filled(rows, column), dtype=float))
            except (TypeError, ValueError):
                raise ExpressionError(f"{name}.{column} is not a number") from None
            timed = any("time" in row for row in rows)
            times.append(np.array(_filled(rows, "time"), dtype=float) if timed else None)
    return Trace(cases, times, name)


def _own_copy(value):
    """a problem's own copy of a value it was built with: lists, dicts, other mappings, arrays and
    run configs are copied (their items too), so the caller changing theirs afterwards changes
    nothing. Components (and a collection, though it is a mapping) are not."""
    from engforge.run_config import RunConfig

    if isinstance(value, configuration.Configuration):
        return value
    if isinstance(value, list):
        return [_own_copy(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _own_copy(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, RunConfig):
        return attrs.evolve(value, options=_own_copy(value.options))
    return value


class Problem:
    """A problem a verb built: ``pb = system.solve(...)`` builds it and runs nothing. Then

    - ``pb()`` runs it: the problem opens, every point of its input matrix runs, and it closes.
      The call returns the `Result` (also ``pb.result``). Keywords are inputs that replace the ones
      the problem was built with, for that run: ``pb(theta=2.0)``.
    - ``with pb as p:`` opens it: the block runs once inside the open problem, so what it writes is
      kept or put back with the problem, and leaving the block runs the points. A call in the block
      runs them there instead, each call once more.
    - ``for step in pb:`` steps it: the problem opens and the loop body runs at each of its steps
      (`Step`), with the problem open at the step's state; leaving the loop early leaves the
      problem (`Steps`). Iterated in the block of a ``with``, it steps the points there.

    A problem holds what it was built with: its inputs are checked then, and it keeps its own copy
    of them. It can be run again: each run opens and closes on the system as it is then, and has
    its own `Result`. A problem that is built and dropped without running warns.
    """

    #: the method that runs one point of each verb
    _POINTS = {
        "eval": "_eval_point",
        "solve": "_solve_point",
        "search": "_solve_point",
        "simulate": "_march",
    }

    result = None  # the Result of its last run (of the run in progress while it is open)
    name = None  # as another problem's child: how its results are named under that one's cases
    _open = None  # its root context, while it is open
    _built_open = False  # it was built while a problem was open
    _parent = None  # the problem it is a child of (it runs this one at each of its steps)
    _running = False  # a call is opening it (a child's own `with` block only declares)
    _outcome = None  # how its last run ended: "ran" or "failed"
    _points_ran = False  # the last pass of its points went through to the end
    _loop = None  # the loop stepping it, while it opens (`Steps`, a weak reference)
    _built_at_step = False
    _used = True  # until it is built: a problem that could not be built has nothing to warn of
    _lifting = ()  # a lifted child's LiftRefs while its parent's step runs it (applied as it opens)
    _watched = False  # a step of another problem runs it, and watches what its run puts back

    def __init__(
        self, system, verb, inputs=None, given=None, *, revert, carry, sequence=None, args=None, lift=None,
        observe=None, **root
    ):
        """
        :param verb: ``eval``, ``solve``, ``search`` or ``simulate``
        :param inputs: the input matrix as a dict, ``{field: value | [values]}``
        :param given: the verb's keywords: inputs and options together (the root context the
            problem opens takes its options out, and what is left is the input matrix)
        :param revert: put back every field the run changed when it ends
        :param carry: each point starts from what the previous point left; else from the state the
            run started with
        :param sequence: override rows crossed innermost
        :param args: what a point of the verb takes (simulate: ``dt``, ``endtime``)
        :param observe: each run is observed (engforge.observation): its `Result` holds what was
            written and read and by which code (``result.observation``), and the map of it
            (``result.map``, made when first read). Observing changes no value.
        :param root: options of the root context (simulate: ``dxdt``, ``run_solver``, ``min_kw``)
        """
        merged = {}
        if inputs:
            assert isinstance(inputs, dict), "inputs must be a dict of field->value(s)"
            merged.update(inputs)
        merged.update(given or {})
        merged.setdefault("opt_fail", False)  # a failed point records its row and the run goes on
        refuse_removed_options(system, (), merged)
        self.system = system
        self.verb = verb
        if observe is not None and "observe" in self._own():
            # a model with a field named observe: the field is given in inputs=, and no value at the
            # call is read as the verb's option (a bool would quietly switch observation on instead)
            raise IllegalArgument(
                f"observe={observe!r}: {type(system).__name__} has a field named observe, so a verb "
                "cannot take observe= as its option on it: give the field in inputs={'observe': ...}"
            )
        for name, value in (("revert", revert), ("carry", carry)):
            # the verb's own keyword, never a field of that name: say so rather than read 7.0 as True
            if not isinstance(value, (bool, np.bool_)) and name in self._own():
                raise IllegalArgument(
                    f"{name}={value!r}: {name} is the verb's option (True or False); the field "
                    f"{type(system).__name__}.{name} is given in inputs={{{name!r}: ...}}, or at a "
                    "call"
                )
        self._given = _own_copy(merged)
        self._sequence = [_own_copy(row) for row in sequence] if sequence is not None else None
        # TODO(points-language): the assembly point where points=/choose=/iter=/iterfilter=
        # would be taken and the (lazy) iteration plan built. Defined in docs/IDEAS.md §10.
        self._revert, self._carry = revert, carry
        self._observe = bool(observe)
        self._observing = None  # (the observation context of the run in progress, and its Observation)
        # C2-lift: the unknown paths this problem's enclosing solve drives (as a child with lift=);
        # the LiftRefs it builds from them are kept on the child and collected by the parent's
        # all_problem_vars from `_children` at compile — there is no separate registry
        self._lift = str_list_f(lift) if lift else None
        self._lift_refs = []  # the LiftRefs this problem (as a lifted child) applies before it runs
        self._args = args or {}
        self._root = _own_copy(root)
        self._check_inputs(self._inputs_of(self._given))  # a misspelt input fails here
        self._check_expressions()  # and an expression that cannot be read
        self._children = []  # the problems it runs at each of its steps (`pb.<verb>(...)`)
        self._built_open = bool(graph.open_problems)
        # built at a step of a problem whose points run (a loop body, step code)
        self._built_at_step = self._built_open and graph.open_problems[-1]._at_points
        self._used = False

    def __repr__(self):
        state = "open" if self._is_open else self._outcome or "not run"
        return f"<{self.verb} problem of {self.system.identity}: {state}>"

    def _own(self) -> frozenset:
        """the names of the system's fields and slots: such a name is an input, unless the root
        context takes it as its option (kept on the class: its fields are fixed when it is made)"""
        cls = type(self.system)
        own = cls.__dict__.get("_problem_input_names")
        if own is None:
            own = frozenset(attrs.fields_dict(cls)) | frozenset(cls.slots_attributes())
            setattr(cls, "_problem_input_names", own)
        return own

    def __del__(self):
        if not self._used:
            hint = ""
            if self._built_at_step:
                hint = (
                    f" It was built at a step of a problem: call it there, "
                    f"system.{self.verb}(...)()."
                )
            elif self._built_open:
                hint = (
                    f" It was built while a problem was open: a verb called on that problem "
                    f"(pb.{self.verb}(...)) attaches a child it runs at each of its steps."
                )
            warnings.warn(
                f"{self!r} was never run: a verb builds a problem, and calling the problem runs "
                f"it: system.{self.verb}(...)()" + hint,
                RuntimeWarning,
                stacklevel=2,
            )

    # a verb called on a problem builds a child: the problem runs it at each of its steps
    def eval(self, *args, name=None, **kwargs) -> "Problem":
        """attach a child: an `eval` of this problem's system (its keywords are the system's
        verb's), run at each step of this problem from the step's state; `name` names its results
        under this problem's cases"""
        return self._attach(self.system.eval(*args, **kwargs), name)

    def solve(self, *args, name=None, **kwargs) -> "Problem":
        """attach a child `solve` (see `eval`)"""
        return self._attach(self.system.solve(*args, **kwargs), name)

    def search(self, *args, name=None, **kwargs) -> "Problem":
        """attach a child `search` (see `eval`)"""
        return self._attach(self.system.search(*args, **kwargs), name)

    def simulate(self, *args, name=None, **kwargs) -> "Problem":
        """attach a child `simulate` (see `eval`): it starts at the time its system reads at the
        step (the running clock of a transient around it)"""
        return self._attach(self.system.simulate(*args, **kwargs), name)

    def _attach(self, child, name):
        if self._open is not None and self._open._at_points:
            child._used = True  # (refused, not dropped unused)
            raise IllegalArgument(
                f"{self!r} is running its points: a child is laid out before they run (in the "
                f"block of a `with`), and a problem run at a step is called there "
                f"(system.{child.verb}(...)())"
            )
        if name is not None and _is_value_of(self.system, name):
            child._used = True  # (refused, not dropped unused)
            raise IllegalArgument(
                f"name={name!r} is a value of {type(self.system).__name__}: a child is named apart "
                f"from its system's values, so that an expression reads the one it names"
            )
        child.name = name if name is not None else f"{child.verb}{len(self._children)}"
        child._used, child._parent = True, self  # its parent runs it
        self._children.append(child)
        # C2-lift: a child's lift= unknowns become this (parent) problem's unknowns — one LiftRef per
        # child, so the same field lifted by several children is several unknowns of the outer solve;
        # each is applied to the field just before its child runs (`_step`)
        if child._lift:
            for path in child._lift:
                target = graph.locate(child.system, path)
                lr = LiftRef(target, id(child), bounds=_declared_bounds(child.system, path))
                child._lift_refs.append(lr)
        return child

    def _check_expressions(self):
        """obj= and zeros= as the problem is built: each is read (its grammar, its functions) and
        each path of the system it names is located. A name that is no value of the system names a
        child, and a path through a component to its step code (``inner.runs.y``) names the
        problems that step code gives: checked when the points start (a block attaches its
        children after the build)."""
        system = self.system
        for option in ("obj", "zeros"):
            given = self._given.get(option)
            if isinstance(given, str):
                given = split_top(given)
            for text in given if isinstance(given, (list, tuple)) else ():
                if not (isinstance(text, str) and text.strip()):
                    continue  # (refused by name when the problem opens)
                expr = _read_option(option, text.strip())
                for path in expr.paths:
                    head, _, rest = path.partition(".")
                    if _is_value_of(system, head):
                        try:
                            graph.locate(system, path)
                        except KeyError as error:
                            if _step_code_term(system, path) is None:
                                raise IllegalArgument(f"{option}={text!r}: {path}: {error}") from None
                    elif not rest:
                        raise IllegalArgument(_names_nothing(option, text.strip(), head, system))

    def _check_children(self, root):
        """the children the problem's expressions name (`root._child_terms`) are problems it runs
        at its steps: attached (``pb.<verb>(name=...)``) or given by its step code (named by the
        procedure). The value an expression reads of an attached child is a field or property of
        its system, or the time of a transient; one read through a component the child puts in a
        slot is checked when it is read."""
        from engforge.inputs import split_group_key

        terms = root._child_terms
        if not terms:
            return
        attached = {}
        for child in self._children:
            attached.setdefault(child.name, []).append(child)
        steps = set(root._each_procedures)
        for name, uses in terms.items():
            option, text, _ = uses[0]
            if name not in attached and name not in steps:
                raise IllegalArgument(
                    f"{option}={text!r}: {name} names no field, property or slot of "
                    f"{type(self.system).__name__}, nor a problem it runs at its steps (its "
                    f"children: {sorted(attached) or 'none'}; its step code: "
                    f"{sorted(steps) or 'none'})"
                )
            for child in attached.get(name, ()):
                given = [k for key in child._inputs_of(child._given) for k in split_group_key(key)]
                given += [k for row in child._sequence or () for k in row]
                for option, text, value in uses:
                    if value == "time" and child.verb == "simulate":
                        continue
                    try:
                        graph.locate(child.system, value)
                    except KeyError as error:
                        if any(value.startswith(k + ".") for k in given):
                            continue  # through a component the child puts in: read once it ran
                        raise IllegalArgument(
                            f"{option}={text!r}: {name}.{value}: the {child.verb} {name} records "
                            f"no such value ({error})"
                        ) from None

    def _prepare_watch(self, root, inputs):
        """a child that puts its run back (an eval's default, or ``revert=True``; attached, or given
        by the step code) leaves only its Result: the inputs it was given are gone before this
        problem reads its own state. Where this problem's answer -- the objective and equations its
        call names (``obj=``, ``zeros=``), or the objectives, equations and limits it selects by
        combos -- reads a field such a child wrote an input to, the run would answer for the field
        as it was, reported as a success: each one stands armed from the child's put-back to the end
        of the step (`ProblemExec._watch_after`), the problem map saying how sure the read is (one
        it follows; one it only assumes, which warns where it never happens). The run's own fields
        -- its unknowns and its inputs, by any name -- are never armed. A child's value read by name
        (``obj="sub.q"``) is the child's own and is no live read."""
        root._own = self._own_addresses(root, inputs)
        root._armed_keys, root._unread, root._pending, root._never_read = set(), {}, {}, {}
        # this run's record, for the problem around it: the fields written to (its inputs, as
        # `_inputs_at_roots` writes them, and its unknowns), and those put back by the end of the run
        self._wrote = {
            r.address: name
            for name, r in (getattr(root, "Xref", None) or {}).items()
            if isinstance(r, Ref) and isinstance(r.address, tuple)
        }
        self._lost, self._limits, self._warned = {}, {}, set()

    def _watch(self, root):
        """``(fields this problem's answer reads by reads the problem map follows -> what reads
        them, fields it only assumes they read -> what reads them)``, once per structure; None
        where the problem reads no answer"""
        at = (graph.generation, graph.structure)
        memo = self.__dict__.get("_watching")
        if memo is not None and memo[0] == at:
            return memo[1]
        readers = self._readers(root)
        found = None
        if readers:
            sure = self._fields_read(readers, "optimistic")
            assumed = {a: r for a, r in self._fields_read(readers, "pessimistic").items() if a not in sure}
            found = (sure, assumed)
        self._watching = (at, found)
        return found

    def _fields_read(self, readers, stance) -> dict:
        """each field the `readers` read through the map of `stance` -> the first of them"""
        import networkx as nx

        m = graph.map(self.system, problem=self, stance=stance)
        found = {}
        for node, reader in readers:
            if node in m:
                for a in nx.ancestors(m, node):
                    if m.nodes[a].get("kind") in ("field", "slot"):
                        found.setdefault(a, reader)
        return found

    @staticmethod
    def _trap_messages(child, path, reader):
        """(what stops the run, what warns) for the `path` a reverting `child` was given, read by
        `reader`"""
        name = child.name or child.verb
        head = (
            f"the {child.verb} {name!r} puts its run back, so the {path} it is given is gone before "
            f"{reader} reads it"
        )
        tail = (
            f"Pass revert=False to make {path} this problem's, or read the child's value by name "
            f"({name}.<value>)"
        )
        return (
            f"{head}: the run would answer for {path} as it was. {tail}",
            f"{head} (the problem map cannot follow a function on the way, so this read is assumed). "
            f"{tail}",
        )

    def _warn_once(self, message):
        """warn `message` once a run (a component made again at every step is one field to the
        reader)"""
        from engforge.inspection import MapWarning

        warned = self.__dict__.setdefault("_warned", set())
        if message not in warned:
            warned.add(message)
            warnings.warn(message, MapWarning, stacklevel=3)

    def _own_addresses(self, root, inputs) -> frozenset:
        """the addresses this problem writes itself, at every point, before it reads: its unknowns
        (the solver's x) and its inputs (`inputs`), and every other name of each of those quantities
        (a signal's target is its source); an input of the sequence rows is its own only where every
        row gives it, or where the first row does and each point carries on from the one before
        (``carry=True``). A child that puts one of them back puts back the problem's own value."""
        from engforge.inputs import split_group_key

        own = {r.address for r in (getattr(root, "Xref", None) or {}).values() if isinstance(r, Ref)}
        mine = [k for key in inputs for k in split_group_key(key)]
        rows = [set(row) for row in self._sequence or ()]
        if rows:
            mine += sorted(rows[0] if self._carry else set.intersection(*rows), key=str)
        for path in dict.fromkeys(mine):
            own.update(self._addresses_given(root, self.system, path))
        for value in inputs.values():  # (a component it puts in a slot: its fields are the problem's)
            for comp in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(comp, configuration.Configuration):
                    uid = graph.uid(comp)
                    own.update((uid, f.name) for f in attrs.fields(type(comp)))
        aliases = getattr(root, "_aliases", None) or {}
        own.update(t for t, source in aliases.items() if getattr(source, "address", None) in own)
        return frozenset(own)

    @staticmethod
    def _addresses_given(root, system, path) -> list:
        """the addresses an input given for `path` on `system` writes: the field it names and,
        where that is a signal's target, the source it is written to (`_inputs_at_roots`, by the
        signal classes `root` was built with)"""
        try:
            ref = graph.locate(system, path)
        except KeyError:
            return []
        if not isinstance(ref, Ref) or ref.key_override:
            return []
        out = [ref.address]
        source = (getattr(root, "_aliases", None) or {}).get(ref.address)
        if isinstance(source, Ref) and source.address != ref.address:
            out.append(source.address)
        return out

    def _warn_armed_unread(self, root):
        """a field armed after a reverting child whose read the problem map only assumes, never
        read while the problem read its answer: it warns, once a run"""
        if getattr(root, "_never_read", None) is None:
            return
        _set_aside_unread(root)  # (the last step's)
        for message in root._never_read:
            self._warn_once(message)

    def _readers(self, root) -> list:
        """``(map node, what it is)`` of what this problem reads at its answer: the objective and
        equations its call names (the nodes ``(uid, "obj=")``, ``(uid, "zeros=")``), and, for a
        solve or a search, the declared objectives, equations and limits it selects by combos (each
        declaration's node), from its references (`root`, the open context)"""
        refs = getattr(root, "_sys_refs", None) or {}
        chosen = refs.get("attrs") or {}
        types = (refs.get("type") or {}).get("solver") or {}
        u = graph.uid(self.system)
        answers = self.verb in ("solve", "search")  # (an eval or a march reads no answer)
        out = []
        for option, part, what in (
            ("obj", "solver.obj", "objective"),
            ("zeros", "solver.eq", "equation"),
            (None, "solver.ineq", "limit"),
        ):
            text = self._given.get(option) if option else None
            if text:
                out.append(((u, f"{option}="), f"{option}={text!r}"))
                continue
            if not answers:
                continue
            for scoped in chosen.get(part) or {}:
                inst = types.get(scoped)
                owner, declared = getattr(inst, "system", None), getattr(inst, "solver", None)
                if owner is None or declared is None:
                    continue
                solvers = graph.schema(type(owner)).solvers
                name = next((n for n, s in solvers.items() if s is declared), None)
                if name is not None:
                    out.append(((graph.uid(owner), name), f"the {what} {scoped!r}"))
        return out

    @property
    def _is_open(self) -> bool:
        """open while its root context is: a problem around it that closed first closed it too"""
        return self._open is not None and self._open in graph.open_problems

    @staticmethod
    def _inputs_of(given: dict) -> dict:
        return {k: v for k, v in given.items() if k not in ROOT_OPTIONS}

    def _check_inputs(self, inputs: dict, sequence=None):
        """the keys and values of an input matrix and of the sequence rows, against the system's
        fields and slots (raises AssertionError ``bad input <key>``)"""
        system = self.system
        for row in sequence if sequence is not None else self._sequence or ():
            for key, value in row.items():
                addty = system._validate_input_key(key)
                assert system._test_input_value(value, addty), f"bad sequence value {key}:{value!r}"
        system.parse_run_kwargs(**inputs)

    def _call_inputs(self, changed: dict) -> dict:
        """the input matrix of a call: the problem's, with the call's keywords replacing what they
        name. The call's keywords are inputs: an option of the problem, an input a sequence row
        sets, and a key that names part of a group the problem was built with are refused."""
        from engforge.inputs import split_group_key

        system, own = self.system, self._own()
        verb_options = VERB_OPTIONS.get(self.verb, _EVERY_VERB)
        for name in changed:
            if name in ROOT_OPTIONS and name in own:
                raise IllegalArgument(
                    f"{type(system).__name__} has a field {name!r}, but every verb takes {name}= "
                    "as an option of its problem: such a field cannot be an input"
                )
            if self.verb == "eval" and name in SOLVER_ONLY and name not in own:
                raise IllegalArgument(f"eval does not solve: {name} configures a solver")
            if name in ROOT_OPTIONS or (name in verb_options and name not in own):
                raise IllegalArgument(
                    f"{name} is an option of the problem: give it to the verb that builds it "
                    f"({type(system).__name__}.{self.verb}({name}=...)); a call takes inputs only"
                )
        rows = {key for row in self._sequence or () for key in row}
        clash = sorted(rows.intersection(m for key in changed for m in split_group_key(key)))
        if clash:
            raise IllegalArgument(
                f"{clash}: the problem's sequence rows set them, so a call cannot replace them"
            )
        inputs = self._inputs_of(self._given)
        for key in changed:
            members = set(split_group_key(key))
            for built in [b for b in inputs if members.intersection(split_group_key(b))]:
                if not members.issuperset(split_group_key(built)):
                    raise IllegalArgument(
                        f"{key!r} names part of the group {built!r} the problem was built with: "
                        f"a call replaces the whole group (give {built!r})"
                    )
                del inputs[built]
        inputs.update(changed)
        self._check_inputs(inputs)
        return inputs

    def __call__(self, **inputs) -> "Result":
        """run every point and return the `Result`.

        :param inputs: inputs that replace the ones the problem was built with, for this run. The
            options (the selection, ``revert``, ...) belong to the problem as it was built.
        """
        self._used = True  # refused or not, it was called
        matrix = self._call_inputs(inputs) if inputs else None  # (checked when it was built)
        if self._is_open:
            return self._points(matrix)
        self._running = True
        try:
            with self:
                self._points(matrix)
        finally:
            self._running = False
        return self.result

    def __iter__(self) -> "Steps":
        """step the problem: ``for step in pb:`` (see `Steps`)"""
        self._used = True
        return Steps(self)

    def _run_stepped(self, loop):
        """run the problem on the greenlet of its loop (`loop`, a weak reference to it): each of its
        steps pauses for the loop body. A problem that is open already (the block of a `with`)
        steps its points there."""
        if self._is_open:
            root = self._open
            if root._stepping is not None:
                raise IllegalArgument(
                    f"{self!r} is stepped by another loop: one loop steps a problem at a time"
                )
            root._stepping = loop
            try:
                return self._points()
            except GreenletExit:
                self._outcome = "left"  # its loop was left: its points did not run to the end
                raise
            finally:
                root._stepping = None
        self._loop = loop
        try:
            return self()
        except GreenletExit:
            self._outcome = "left"  # the loop was left: no answer
            raise
        finally:
            self._loop = None

    def __enter__(self):
        """open the problem on the system as it is now: its root context takes the selection and
        brings the system up to date. The block that follows runs inside it. A child's block (one
        a verb on its parent attached) opens nothing: it declares what the child runs at each of
        its own steps (``with pb.solve(...) as fit: fit.simulate(...)``), and its parent runs it."""
        if self._parent is not None and not self._running:
            return self
        if self._is_open:
            raise IllegalArgument(f"{self!r} cannot be opened again before it closes")
        self._used = True
        self._outcome = "failed"  # until the run ends well
        self.result = None  # this run's, once it has opened
        given = dict(self._given)
        if self.verb in ("solve", "search") and ProblemExec.is_nested():
            # the enclosing solver differentiates through this answer, and scipy's default
            # tolerance stops an inner solve before a finite-difference step can move it
            from engforge.run_config import RunConfig

            cfg = RunConfig.from_dict(given.get("run_config"))
            if cfg.tol is None and cfg.method != "differential_evolution":
                given["run_config"] = RunConfig(
                    method=cfg.method, tol=NESTED_SOLVE_TOL, options=cfg.options
                )
        if self._observe:  # observed from before the root opens: its entry writes the first point
            context = graph.observe()
            self._observing = (context, context.__enter__())
        try:
            for lr in self._lifting:  # lift: a lifted child's values, as its parent's step runs it
                lr.apply()
            root = ProblemExec(
                self.system,
                given,
                level_name="solve" if self.verb == "search" else self.verb,
                root=True,
                revert=self._revert,
                stepping=self._loop,
                **self._root,
            )
            root._children = self._children  # (one list: a child attached in the block runs too)
            root._problem = self  # (the problem it is the root of: checks the children step code gives)
            root.__enter__()
        except BaseException:
            self._end_observation(None)
            raise
        # the root took its options out of `given`: what is left is the input matrix
        self._open, self._inputs, self._stepped = root, given, False
        self.result = root.result
        self.result.name = self.name
        return self

    def _end_observation(self, result):
        """close this run's observation (when it observes) and give `result` what it saw (its map
        is made from it when first read: `Result.map`)"""
        observing, self._observing = self._observing, None
        if observing is None:
            return
        context, observation = observing
        context.__exit__(None, None, None)
        if result is not None:
            result.observation = observation

    # --- responses: the problem on an evaluation of its own -----------------
    def _alone(self):
        """a context: this problem's root opened on the system as it is now, on its own. It
        reverts (nothing it changes is kept), runs no point and records no row; the inputs it was
        built with are written first, one value each. The problem itself does not run.

        When the problem is already open (a Jacobian taken inside its own ``with`` block),
        the open root is used as it is -- its unknowns are already compiled, and each nudge reverts
        itself -- instead of opening an empty nested root that would compile no unknowns."""
        problem = self

        if problem._is_open:
            open_root = problem._open

            class _Current:
                def __enter__(self_):
                    return open_root

                def __exit__(self_, exc_type, exc, tb):
                    return False

            return _Current()

        class _Alone:
            def __enter__(self_):
                problem._used = True
                # snapshot the reachable state so the Jacobian leaves the system exactly as
                # found: a revert root keeps the signals its entry settles (its starting point),
                # but a Jacobian promises to change nothing, so that settle is put back too
                try:
                    self_.before = [(c, dict(c.__dict__)) for _, c in graph.walk(problem.system)]
                except Exception:
                    self_.before = []
                given = dict(problem._given)
                root = ProblemExec(
                    problem.system,
                    given,
                    level_name="solve" if problem.verb == "search" else problem.verb,
                    root=True,
                    revert=True,
                    **problem._root,
                )
                root.__enter__()
                self_.root = root
                try:
                    point = {}
                    for key, value in given.items():  # (the root took its options out)
                        if isinstance(value, (list, tuple, np.ndarray)):
                            if len(value) != 1:
                                raise IllegalArgument(
                                    f"{key}={value!r}: a Jacobian is taken at one state: "
                                    "give each input one value"
                                )
                            value = value[0]
                        point[key] = value
                    if point:
                        root.write_point(point)
                        root._propagate_settled(root._changes)
                except BaseException as error:
                    root.__exit__(type(error), error, error.__traceback__)
                    self_._restore()
                    raise
                return root

            def _restore(self_):
                for comp, saved in getattr(self_, "before", ()):
                    if comp.__dict__ != saved:
                        comp.__dict__.clear()
                        comp.__dict__.update(saved)

            def __exit__(self_, exc_type, exc, tb):
                self_.root.__exit__(exc_type, exc, tb)
                self_._restore()  # put back the entry settle (a Jacobian changes nothing)
                return False  # an error inside is the caller's

        return _Alone()

    def _jacobian_on(self, root, of, wrt, step, values=False):
        """the Jacobian of `jacobian` on the open root `root`; with `values`, also the inputs and
        the outputs at the state it was taken: ``(DataFrame, x0, y0)``"""
        sesh = root.sesh
        system = self.system
        outputs = {**sesh.problem_eq, **sesh.problem_ineq, **sesh.problem_objs}
        unknowns = sesh.Xref
        names = lambda given, default: list(default) if given is None else str_list_f(given)

        def located(name, table):
            if name in table:
                return table[name]
            try:
                ref = graph.locate(system, name)
            except KeyError as error:
                raise IllegalArgument(f"{name!r}: {error}") from None
            if ref is None:
                raise IllegalArgument(f"{name!r} names nothing {system.identity} holds now (an empty slot)")
            return ref

        read = lambda ref: ref.value(ref.comp, root)

        def continuous(ref, name, value):
            """a differentiable input: a float value, or an int held by a field declared ``float``
            (a continuous unknown whose current value happens to be whole); a genuinely int field
            is discrete and left out"""
            if isinstance(value, bool):
                return False
            if isinstance(value, (float, np.floating)):
                return True
            if not isinstance(value, (int, np.integer)):
                return False
            comp = getattr(ref, "comp", None)
            declared = attrs.fields_dict(type(comp)).get(name.rsplit(".", 1)[-1]) if attrs.has(type(comp)) else None
            return getattr(declared, "type", None) in (float, "float")

        skipped = {"of": [], "wrt": []}
        ins, x0 = {}, []
        for name in names(wrt, unknowns):
            ref = located(name, unknowns)
            value = read(ref)
            if continuous(ref, name, value):
                ins[name] = ref
                x0.append(float(value))
            else:
                skipped["wrt"].append(name)  # a string, a component, None, a discrete int: not real
        outs, y0 = {}, []
        for name in names(of, outputs):
            ref = located(name, outputs)
            value = read(ref)
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                outs[name] = ref
                y0.append(float(value))
            else:
                skipped["of"].append(name)
        x0 = np.array(x0, dtype=float)
        layout = Layout(ins)

        def evaluate(x):
            entries = configuration.scope_open(sesh)
            try:
                layout.scatter(x)
                root._propagate_settled(entries)
                return np.array([float(read(ref)) for ref in outs.values()], dtype=float)
            finally:
                configuration.scope_close(entries, revert=True)

        # inputs a signal (or a procedure) overwrites in the settle: nudging them does nothing, so
        # their column is silently zero -- note them rather than leave the zero unexplained. Each is
        # nudged on its own (a nudge of them all at once would hide one that copies another)
        driven = []
        names_in = list(ins)
        if len(x0):
            eps0 = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
            for i, ref in enumerate(ins.values()):
                entries = configuration.scope_open(sesh)
                try:
                    probe = x0.copy()
                    probe[i] = x0[i] + eps0[i]
                    layout.scatter(probe)
                    root._propagate_settled(entries)
                    back = read(ref)
                    if isinstance(back, (int, float, np.floating)) and not isinstance(back, bool):
                        if abs(float(back) - probe[i]) > 1e-9 * max(1.0, abs(probe[i])):
                            driven.append(names_in[i])
                finally:
                    configuration.scope_close(entries, revert=True)
        skipped["driven"] = driven

        if len(x0) and outs:
            eps = step if step is not None else np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
            J = np.asarray(sciopt.approx_fprime(x0, evaluate, eps), dtype=float).reshape(len(outs), len(x0))
        else:
            J = np.zeros((len(outs), len(x0)))
        frame = pd.DataFrame(J, index=list(outs), columns=list(ins))
        frame.attrs["skipped"] = skipped
        if values:
            return frame, x0, np.array(y0, dtype=float)
        return frame

    def jacobian(self, of=None, wrt=None, step=None) -> pd.DataFrame:
        """the responses of `of` to `wrt` at the system's state now, by forward differences
        (scipy.optimize.approx_fprime, a step relative to each input) on an evaluation of the
        problem's own: each nudge is written, the system brought up to date (signals and
        procedures, settled), `of` read, and everything put back. The problem itself does not run
        and the system is left as it was.

        :param of: outputs: names of the problem's equations, limits or objectives, or paths of
            fields and properties (default: its equations, limits and objectives)
        :param wrt: inputs: names of its unknowns, or paths of fields (default: its unknowns)
        :param step: the difference step (default ``sqrt(eps) * max(1, |x|)``)
        :return: a DataFrame, rows `of`, columns `wrt`. ``df.attrs["skipped"]`` lists the inputs
            that are not real numbers (strings, components, None) under ``"wrt"``, the outputs that
            are not numbers under ``"of"``, and the inputs a signal or procedure overwrites in the
            settle (whose column is therefore zero) under ``"driven"``
        """
        with self._alone() as root:
            return self._jacobian_on(root, of, wrt, step)

    def __exit__(self, exc_type, exc_value, traceback):
        """run the points unless a call in the block ran them or the block raised, then close:
        the root context keeps or puts back what changed since the problem opened"""
        root = self._open
        if root is None:
            return False  # not open (closed already)
        try:
            if exc_type is None and not self._stepped:
                try:
                    if not self._is_open:
                        raise IllegalArgument(
                            f"{self!r} was closed by a problem around it that closed first: its "
                            "points did not run"
                        )
                    self._points()
                except BaseException as error:
                    if not root.__exit__(type(error), error, error.__traceback__):
                        raise
                    if self._stepped and self._points_ran:  # the root went on (exit_on_failure)
                        self._outcome = "ran"
                    return False
            handled = root.__exit__(exc_type, exc_value, traceback)
            if (exc_type is None or handled) and self._stepped and self._points_ran:
                self._outcome = "ran"
            return handled
        finally:
            self._open = None
            self._end_observation(self.result)

    def _points(self, matrix=None) -> "Result":
        """run the verb's point once per point of the input matrix, inside the open problem. Each
        point is its own context: it writes the point's inputs when it is entered and, when it
        exits, keeps what changed (`carry`) or puts it back so the next point starts from the
        state the run started with. The last point of a problem that keeps (``revert=False``)
        always keeps; `final` tells the point method that it is that one.

        The inputs: ``field: value | [values]``, comma-group keys whose rows vary jointly, dotted
        slot paths.

        :param matrix: the input matrix of this pass (a call's, checked by `_call_inputs`); the
            problem's own by default
        """
        from engforge.inputs import is_group_key, split_group_key, expand_point_factors

        root, system = self._open, self.system
        if threading.get_ident() != root._thread:
            raise IllegalArgument(
                f"{self!r} is open in another thread: engforge problems are process-wide, run "
                "them from one thread (or in separate processes)"
            )
        if getattr(ProblemExec.class_cache, "session", None) is not root:
            raise IllegalArgument(
                f"{self!r} has another problem open inside it: only the innermost open problem "
                "runs its points"
            )
        if root._at_points:
            raise IllegalArgument(
                f"{self!r} is at a step of its own points: called there, it would run them again "
                f"inside that step; call it once its loop ends"
            )
        self._check_children(root)  # what its expressions read of its children, before a step
        inputs = dict(matrix) if matrix is not None else dict(self._inputs)
        self._prepare_watch(root, inputs)  # what a reverting child wrote, the answer reads: watched
        revert, carry, sequence = self._revert, self._carry, self._sequence
        point = getattr(self, self._POINTS[self.verb])
        system.debug(f"running {self.verb} of {system.identity} with input {inputs}")

        _input = system.parse_run_kwargs(**inputs)
        # split singles vs jointly-varying groups (declaration order kept)
        singles = {k: v for k, v in _input.items() if not is_group_key(k)}
        groups = [(split_group_key(k), v) for k, v in _input.items() if is_group_key(k)]
        # FIXME(points-language): materializes the whole point list; the iteration language
        # needs a LAZY stream so filter/sub_search can prune before running (expensive problems).
        # TODO(points-language): merge a points= iterable here (warn on legacy keys), and apply
        # the iteration operators. Defined in docs/IDEAS.md §10.
        points = list(expand_point_factors(singles, groups, sequence))

        # the points of the whole run: each point for each active item of a collection seen one
        # item at a time
        total = len(points)
        for comp in system.iterable_components.values():
            total *= len(list(comp._item_gen()))

        self._stepped = True  # the points start: leaving the block does not run them again
        self._points_ran = False  # until the last point of this pass is done
        root._at_points = True
        try:
            self._run_points(root, point, points, total, revert, carry)
        finally:
            root._at_points = False
            configuration.disarm(root)
        if revert:
            self._lost.update(self._wrote)  # (all it wrote is put back: watched by the problem around)
        self._points_ran = True
        self._warn_armed_unread(root)
        # the run's Result (Mapping-compatible with {"output": {...}, "input_sets": {...}})
        return root.result

    def _run_points(self, root, point, points, total, revert, carry):
        """each point of the pass in its own context (see `_points`)"""
        system = self.system
        done = 0
        # TODO(points-language): grouped iteration and iter=/iterfilter= replace this
        # collection cross; the N² lever (iterate inner within a group). docs/IDEAS.md §10.
        for itercomp in system._iterate_components():
            for icur in points:
                done += 1
                final = done == total and not revert
                # each point gets its own Case on the run's Result
                case = root.begin_case(icur)
                try:
                    with ProblemExec(
                        system, {}, level_name="point", point=icur, revert=not (carry or final)
                    ) as pbx:
                        case.output = point(pbx)
                except Exception as error:
                    # a point that fails as it starts (its inputs, its first pass) put back what
                    # its start wrote; a problem told to go on (exit_on_failure=False) goes on
                    # to the next point, as it does past a point that fails once started
                    if root.exit_on_failure:
                        raise
                    root.warning(f"point {icur} failed as it started: {error!r}")

    def _eval_point(self, pbx):
        """a point of `eval`: its inputs are written and the system brought up to date, its step
        runs (step code, children, a loop body), and its row is recorded"""
        pbx._step(final=True)
        pbx.save_data()

    def _solve_point(self, pbx):
        """a point of `solve`: the system's `execute` (by default `solver`) solves it and records
        its row"""
        out = self.system.execute()
        if not pbx.active_case.rows:  # an execute() that records nothing still gives a row
            pbx.save_data()
        if self.system.log_level >= 20:
            sys.stdout.write(".")
        return out

    def _march(self, pbx) -> pd.DataFrame:
        """a point of `simulate`: one transient, from the state the point left and the time its
        system reads. The time it ends at goes with the state: kept when the point keeps what it
        did (the problem carries it, or it is the last point of a run that keeps), put back when
        it puts it back. Rows go to the active Case; returns them as a dataframe."""
        case = pbx.sesh.active_case
        pbx.integrate(**self._args)
        return case.dataframe


class Step:
    """a step of a problem being iterated (``for step in pb:``): while the loop body runs, the
    problem is open at the step's state, after the step's code and children ran there.

    - ``step.final``: True when the problem records the step's state (an eval point, an output
      time, the answer of a solve or a search); False for a candidate a solve or a search tries
      and puts back.
    - ``step.tell(value)``: the objective of a solve or a search at this step, in place of the
      declared one. A problem named at the call with nothing to solve for (``solve(vars=...)``)
      is told its objective at every candidate.
    """

    __slots__ = ("final", "_solves", "_told")

    def __init__(self, final: bool, solves: bool):
        self.final = final
        self._solves = solves
        self._told = None

    def __repr__(self):
        return "<final step>" if self.final else "<step>"

    def tell(self, value):
        """give the solve or the search its objective at this step (minimized)"""
        if not self._solves:
            raise IllegalArgument(
                "step.tell gives a solve or a search its objective at a step: an eval or a "
                "simulate has no objective"
            )
        self._told = float(value)


class Steps:
    """the steps of a problem being iterated: ``iter(pb)``, what ``for step in pb:`` loops over.
    The problem runs on a greenlet of its own (in this thread) and pauses at each of its steps
    for the loop body, then goes on when the loop asks for the next step. Only the innermost open
    problem is stepped: a problem the body opens closes before its loop asks for another step.

    Leaving early (``break``, an error in the body, `close`, or the iterator dropped) leaves the
    problem: what the step changed is put back, then what the problem changed, and it closes with
    no answer. Loops paused inside its step are left first, innermost first. It is left when
    nothing holds it, as a generator is closed: kept by a variable or by the frame of a kept
    error, it stays at its step. `close` is refused while a problem or a block opened at its step
    (or at the step of a loop inside it) is open, and in another thread. Dropped then, it is left
    once they have closed, in its thread, and the problem says so: what changed since its step
    paused goes back.

    The code that steps it is the frame that asks for the step, past generators and iterators
    that pass its steps on (``for st in pb: yield st``).
    """

    def __init__(self, problem):
        self.problem = problem
        self._runner = None  # the greenlet the problem runs on, from the first step
        self._ended = False
        self._thread = None  # the thread it runs in
        self._caller = None  # (id, code) of the frame that asked for the step it is paused at
        self._paused_log = None  # the innermost open change log at that step
        self._said = False  # a problem opened in its step from elsewhere was told so

    def __repr__(self):
        return f"<steps of {self.problem!r}>"

    def __iter__(self):
        return self

    def __next__(self) -> Step:
        if self._ended:
            raise StopIteration
        _leave_dropped()  # (an inner loop dropped in another thread is left first)
        refusal = self._refusal()
        if refusal is not None:
            del self  # the error's traceback keeps this frame: it must not keep the loop
            raise refusal
        if self._runner is None:
            self._runner = greenlet(self.problem._run_stepped)
            self._thread = threading.get_ident()
            given = (weakref.ref(self),)
        else:
            given = ()
        runner = self._runner
        runner.parent = getcurrent()  # a step, the end and an error come back here
        try:
            got = runner.switch(*given)
        except StopIteration as error:  # the problem's own: it is an error of the loop (PEP 479)
            self._ended = True
            raise RuntimeError(f"{self.problem!r} raised StopIteration") from error
        except BaseException:
            self._ended = True
            raise
        if runner.dead:  # the problem ran to its end
            self._ended = True
            raise StopIteration
        caller = sys._getframe(1)
        while caller.f_back is not None and (
            caller.f_code.co_flags & _PASSING or caller.f_code.co_name in ("__next__", "__iter__")
        ):
            caller = caller.f_back  # a generator or an iterator passing the steps on
        self._caller = (id(caller), caller.f_code)
        del caller
        logs = configuration._open_logs()
        self._paused_log = logs[-1] if logs else None
        self._said = False
        return got

    def _refusal(self):
        """why the loop cannot ask for its next step now (an IllegalArgument), or None"""
        runner = self._runner
        if runner is None:
            return None
        if getcurrent() is runner:
            return IllegalArgument(
                f"the step code of {self.problem!r} asks its own loop for the next step: a loop "
                f"is stepped from outside its problem"
            )
        if threading.get_ident() != self._thread:
            return IllegalArgument(
                "engforge problems are process-wide: a loop is stepped in the thread that runs it"
            )
        root = self.problem._open
        if root is None or root not in graph.open_problems:
            return IllegalArgument(
                f"{self.problem!r} was closed by a problem around it that closed first: its loop "
                f"has no next step"
            )
        logs = configuration._open_logs()
        if getattr(ProblemExec.class_cache, "session", None) is not root or (
            logs and logs[-1] is not self._paused_log
        ):
            return IllegalArgument(
                f"{self.problem!r} is not the innermost open problem: a problem or a block opened "
                "at its step is still open (only the innermost open problem is stepped: leave the "
                "inner loop or block first)"
            )
        return None

    def close(self):
        """leave the problem at the step it is paused at (see the class)"""
        runner = self._runner
        if runner is None or runner.dead:
            self._ended = True
            return
        if threading.get_ident() != self._thread:
            raise IllegalArgument(
                "engforge problems are process-wide: a loop is left in the thread that runs it"
            )
        if not self._leaves_alone():
            del self, runner  # the error's traceback keeps this frame: it must not keep the loop
            raise IllegalArgument(
                "a problem or a block opened at the step this loop is paused at is still open: "
                "it closes first (leaving the loop would put back what it is working on)"
            )
        self._ended = True
        ops = graph.open_problems
        root = self.problem._open
        if root in ops:
            if root._dropped is self:
                root._dropped = None
            for inner in reversed(ops[ops.index(root) + 1 :]):
                loop = inner._stepping() if inner._stepping is not None else None
                if loop is not None and loop is not self:
                    loop.close()
        runner.parent = getcurrent()
        runner.throw()  # GreenletExit at the step: the problem unwinds, puts back and closes

    def __del__(self):
        runner = self._runner
        if runner is None or runner.dead or sys.is_finalizing():
            return
        root = self.problem._open
        if threading.get_ident() == self._thread and self._leaves_alone():
            self.close()
        elif root is not None and root in graph.open_problems:
            # leaving it now would close problems opened in its step that are running, or it is
            # another thread: it is kept on its problem, and left once that is the innermost open
            # problem again, in its thread (`_leave_dropped`)
            root._dropped = self

    def _leaves_alone(self) -> bool:
        """leaving it now closes its own problem and the loops paused inside its step, nothing
        else: every problem opened since is stepped by a loop paused inside it, none of them has
        a block open at its step, and none is running here"""
        root = self.problem._open
        ops = graph.open_problems
        if root not in ops:
            return True  # closed under it already: unwinding it puts nothing back
        here = getcurrent()
        for inner in ops[ops.index(root) :]:
            loop = self
            if inner is not root:
                loop = inner._stepping() if inner._stepping is not None else None
                if loop is None or loop._runner is here:
                    return False
            paused = loop._paused_log
            if paused is not None and any(s.seq > paused.seq for s in inner._logs or ()):
                return False  # a block opened at its step is open
        return True


#: the code of a frame that passes a loop's steps on rather than stepping it (`Steps.__next__`)
_PASSING = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
    | inspect.CO_ITERABLE_COROUTINE
)


def _leave_dropped():
    """leave the loops dropped when they could not be left: each once its problem is the innermost
    open one again and what its step opened has closed, in the thread that runs it. It says so:
    its problem stayed open all that time, and what changed since its step paused goes back"""
    ops = graph.open_problems
    while ops:
        inner = ops[-1]
        loop = inner._dropped
        if loop is None or loop._thread != threading.get_ident() or not loop._leaves_alone():
            return
        inner._dropped = None
        log.warning(
            f"the loop stepping {loop.problem!r} was dropped where it could not be left (a problem "
            f"or a block opened at its step was open, or another thread dropped it): it is left "
            f"now, and what changed since its step paused goes back"
        )
        loop.close()


def _running(caller) -> bool:
    """the frame `caller` (its id and its code) is running: on this greenlet's stack, or on the
    stack of a greenlet that switched to it (its parents)"""
    if caller is None:
        return False
    frame_id, code = caller
    frame, here = sys._getframe(1), getcurrent()
    while True:
        while frame is not None:
            if id(frame) == frame_id and frame.f_code is code:
                return True
            frame = frame.f_back
        here = here.parent
        if here is None:
            return False
        frame = here.gr_frame


def _within(x, lo, hi):
    """x within [lo, hi] (a None bound is none)"""
    if lo is not None and x < lo:
        return lo
    if hi is not None and x > hi:
        return hi
    return x
