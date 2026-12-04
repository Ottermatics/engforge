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
The `slv_vars` argument can be used to select a specific set of solvables. From this set, the `ign_vars` and `only_vars` arguments can be used to ignore or select specific solvables based on exclusion or inclusion respectively. The `add_vars` argument can be used to add a specific set of solvables to the solver.

# Active Mode Handiling
The `only_active` argument can be used to select only active items. The `activate` and `deactivate` arguments can be used to activate or deactivate specific solvables.

`add_obj` can be used to add an objective to the solver.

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
from engforge.problem_graph import graph, members_of
from engforge.system_reference import Ref, RefFan
from engforge.dataframe import DataframeMixin, pandas
from engforge.solver_utils import *
from engforge.env_var import EnvVariable
import attrs
import cmath
import collections
import itertools
import threading
import weakref

from scipy.integrate import solve_ivp
from collections import OrderedDict
import numpy as np
import pandas as pd
import datetime


class ProbLog(LoggingMixin):
    pass


log = ProbLog()

import uuid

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
    add_obj=True,
    slv_vars="*",
    add_vars=None,
    ign_vars=None,
    only_vars=None,
    only_active=True,
    activate=None,
    deactivate=None,
    dxdt=None,
    weights=None,
    both_match=True,
    obj=None,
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
    save_mode="all",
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
    minimizer_kw=None,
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
save_modes = ["vars", "nums", "all", "prob", "sparse"]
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
}

# (id(component), method name) of the procedures executing right now: a procedure that starts a
# nested problem which selects it again would recurse without end
_running_procedures = set()

root_possible = list(root_defined.keys()) + list("_" + k for k in root_defined.keys())

#: a problem asks for this many passes of its signals and procedures at most before it gives up
MAX_PASSES = 10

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

    def gather(self) -> list:
        """read the vector off the model"""
        return [ref.value() for ref in self.refs]

    def as_dict(self, x) -> dict:
        return dict(zip(self.names, x))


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
class ProblemExec:
    """
    Represents the execution context for a problem in the system. The ProblemExec class provides a uniform set of options for managing the state of the system and its solvables, establishing the selection of combos or de/active attributes to Solvables. Once once created any further entracnces to ProblemExec will return the same instance until finally the last exit is called.

    ## params:
    -  _problem_id: a unique uuid per context (root or sub); None means uninitialized.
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
    _writes_checked = None  # the build (and kind) `_check_signal_writes` last passed
    entered: bool = False
    exited: bool = False

    # solution control (point to singleton/subproblem via magic getattr)
    _last_time: float = 0
    _time: float = 0
    _dt: float = 0
    _procedures: dict
    _sys_refs: dict
    _slv_kw: dict
    _minimizer_kw: dict
    _data: list
    _weights: dict
    _dxdt: float
    _run_start: float
    _run_end: float
    _run_time: float
    _converged: bool

    # Interior Context Options
    save_on_exit: bool = False
    save_mode: str = "all"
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
        :param  add_obj: Whether to add an objective to the solver. Default is True.
        :param  slv_vars: The selection of solvables. Default is '*' (select all).
        :param  add_vars: The solvables to be added to the solver.
        :param  ign_vars: The solvables to be ignored.
        :param  only_vars: The solvables to be selected.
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

        # solver min-args wrt defaults
        min_kw = None
        if opts and "min_kw" in opts:
            min_kw = opts.pop("min_kw")
        if kw_dict and "min_kw" in kw_dict:
            min_kw = kw_dict.pop("min_kw")

        mkw = min_kw_dflt.copy()
        if min_kw is not None:
            mkw.update(min_kw)

        self._minimizer_kw = mkw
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
            self._problem_id = int(uuid.uuid4())
            # the enclosing active context is this context's parent; the root is
            # the top of that chain (parent is None). Rootness is `is_root`.
            self.parent = self.class_cache.session
            self.problems_dict[self._problem_id] = self  # carry that weight
            self.session_id = int(uuid.uuid4())

            # error if the system is different (it shouldn't be!)
            if self.system is not system:
                # TODO: subproblems allow different systems, but the top level should be the same
                # idea - use (system,pid) as key for problems_dict, (system,True) would be root problem. This breaks checking for `class_cache.session` though one could gather that from the root problem key`
                raise IllegalArgument(
                    f"somethings wrong! change of comp! {self.system} -> {system}"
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
            self._problem_id = int(uuid.uuid4())  # unique, even across roots
            self.parent = None  # root of the problem tree (rootness = is_root)
            self.problems_dict[self._problem_id] = self  # carry that weight
            self._prob_levels = {}
            self._converged = None
            self._dxdt = dxdt
            # the structure epoch the references were built at (None: never built)
            self._structure_seen = None
            self.reset_data()

            # supply the level name default as top if not set
            if level_name is None:
                self.level_name = "top"
            else:
                self.level_name = level_name

            # the clock is the system's: a new problem starts where the last one left it
            self._time = self._last_time = getattr(system, "time", 0) or 0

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
        self._active_case = self._result.new_case({})

    def begin_case(self, inputs: dict = None):
        """start a new Case (one input-matrix point) on this run's Result; all
        subsequent row recording targets it. Returns the Case."""
        sesh = self.sesh
        prev = sesh._active_case
        # REUSE a case that never recorded a row, merging the new inputs into
        # it. One matrix point is one Case, and the point's own method may open
        # its case too: simulate calls begin_case(point) and each transient
        # (`_march`) inside it calls begin_case(X0). Appending both gave 2N
        # cases, half of them empty with a None dataframe. An un-recorded case
        # holds nothing worth keeping, so collapsing is lossless, and merging
        # the inputs keeps the row provenance (matrix point + episode X0).
        if prev is not None and sesh._result.cases and prev is sesh._result.cases[-1]:
            if not prev.rows:
                if inputs:
                    prev.inputs.update(inputs)
                return prev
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
        self.session_id = int(uuid.uuid4())
        self._run_start = datetime.datetime.now()
        self.name = system.name + "-" + str(self.session_id)[:8]

        if log.log_level < 5:
            self.info(f"establish {system}| {kw_dict} {kwargs}")

        assert isinstance(
            self.system, SolverMixin
        ), "only solveable interfaces are supported for execution context"
        # this problem is now the system's last (it holds the system's clock); an enclosing problem
        # puts the one before back when it reverts
        configuration.log_old(system, "_last_context", system.__dict__.get("_last_context"))
        self.system._last_context = self

        if hasattr(self.system, "success_thresh") and isinstance(
            self.system.success_thresh, (int, float)
        ):
            self.success_thresh = self.system.success_thresh
        # Run configuration (optimizer method/tol/options); default is empty.
        # run_config is a recognized context kwarg (dflt_parse_kw), so it is
        # already stripped from the input matrix and set on self.
        from engforge.run_config import RunConfig

        self._run_config = RunConfig.from_dict(getattr(self, "run_config", None))

        # Extract solver vars and set them on this object, they will be distributed to any new further execution context's via monkey patch above
        in_kw = self.get_extra_kws(kwargs, slv_dflt_options, use_defaults=False)
        self._slv_kw = self.get_extra_kws(kw_dict, slv_dflt_options, rmv=True)
        self._slv_kw.update(in_kw)  # update with input!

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
            tas = any(
                getattr(c, "always_save_data", False) for _, c in graph.walk(sys, members=False)
            )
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

    # @classmethod
    # def cls_get_sesh(cls, sesh=None):
    #     """get the session"""
    #     out = sesh
    #     if not sesh:
    #         if hasattr(cls.class_cache, "session"):
    #             out = self.class_cache.session
    #         elif self._problem_id == True:
    #             out = self
    #     if out:
    #         self.inst_sesh = out
    #     return out

    #     @property
    #     def index(self):
    #         sesh = self.get_sesh()
    #         if not sesh._data:
    #             return 0
    #         else:
    #             return max(list(sesh._data.keys()))
    #
    #     @property
    #     def last_index(self):
    #         sesh = self.index
    #         if sesh == 0:
    #             return None
    #         else:
    #             return sesh - 1
    #
    #     @property
    #     def next_index(self):
    #         sesh = self.index
    #         if sesh == 0:
    #             return 1
    #         else:
    #             return sesh + 1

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
        for _, conf in graph.walk(sesh.system, members=False):
            for kind in ("signals", "solvers", "transients"):
                for inst in (getattr(conf, kind, None) or {}).values():
                    inst.compile()
            volatile = volatile or bool(getattr(conf, "volatile_references", False))
        # a component that builds its references from what it has just computed: they are
        # gathered again before every row (see gather_record_refs)
        sesh._volatile_refs = volatile

        sesh._num_refs = sesh.system.system_references(
            numeric_only=True,
            none_ok=True,
            only_inst=False,
            ignore_none_comp=False,
            recache=True,
        )
        sesh._sys_refs = sesh.system.solver_vars(
            check_dynamics=sesh.check_dynamics,
            addable=sesh._num_refs,
            **sesh._slv_kw,
        )
        sesh.refresh_procedures(sesh=sesh)
        sesh.update_dynamics(sesh=sesh)
        sesh.gather_record_refs(sesh=sesh)

        # Problem Variable Definitions: an unknown on any name of a signal class is its root
        sesh._aliases = sesh._signal_classes(sesh=sesh)
        sesh.Xref = sesh._condensed_vars(sesh=sesh)

        # Loud naming contract: every solver unknown must exist in the refs an x is written
        # through. Naming drift between the solver alias and system_references would drop every
        # x write (jac=0, the solver "converges" to the start value), so fail here instead.
        _refset = sesh.all_comps_and_vars
        _missing = [k for k in sesh.Xref if k not in _refset]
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
        writes from a property before every evaluation (it would be overwritten)."""
        sesh = sesh if sesh is not None else self.sesh
        refs, out, given = sesh.all_comps_and_vars, {}, {}
        for key, val in point.items():
            ref = refs.get(key) if isinstance(key, str) else None
            if ref is None and isinstance(key, str) and "." in key:
                found = sesh.system.locate_ref(key, fail=False)  # through another holder
                if _is_field(found):
                    ref = key = found
            root = sesh._aliases.get(ref.address) if ref is not None else None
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
        """collect the references rows are recorded from and inputs are written through. Done when
        the problem is built, and again before every row when a component of the tree builds its
        references from what it has just computed (``volatile_references = True`` on its class)."""
        sesh = sesh if sesh is not None else self.sesh
        system = sesh.system
        sesh._all_refs = system.system_references(
            recache=True,
            check_config=False,
            ignore_none_comp=False,
            none_ok=True,
            only_inst=False,
        )
        if sesh.save_mode == "nums":
            sesh._num_refs = system.system_references(
                numeric_only=True,
                none_ok=True,
                only_inst=False,
                ignore_none_comp=False,
                recache=True,
            )
        # `system.system_references()` and `data_dict` keep their own copy: drop it
        system.__dict__.pop("_prv_system_references", None)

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
        their combos is selected (same matching as every other declaration); each in the phase its
        mode names (pre, post or both)."""
        sesh = sesh if sesh is not None else self.sesh
        selected = [
            (name, fn, mode)
            for name, (fn, combos, mode) in sesh.system.collect_procedures().items()
            if combos is None or filter_combos(name, None, sesh._slv_kw, combos)
        ]
        sesh._procedures = {n: fn for n, fn, mode in selected if mode in ("pre", "both")}
        sesh._post_procedures = {n: fn for n, fn, mode in selected if mode in ("post", "both")}

    def update_dynamics(self, sesh=None):
        # apply changes to the dynamics models
        sesh = sesh if sesh is not None else self.sesh
        if self.dynamic_comps:
            self.info(f"update dynamics")
            self.system.setup_global_dynamics()
        sesh._dynamics_seen = sesh._dynamics

    def print_all_info(self, keys: str = None, comps: str = None):
        """
        Print all the information of each component's dictionary.
        Parameters:
        key_sch (str, optional): A pattern to match dictionary keys. Only keys matching this pattern will be included in the output.
        comps (list, optional): A list of component sys names to filter. Only information of these components will be printed.
        Returns: None (except stdout :)
        """
        from pprint import pprint

        keys = [k.strip() for k in keys.split(",")]
        comps = [c.strip() for c in (comps + ",").split(",")]  # always top level
        print(f"CONTEXT: {self}")

        mtch = lambda key, ptrns: any(
            [fnmatch.fnmatch(key.lower(), ptn.lower()) for ptn in ptrns]
        )

        # check your comps
        itrs = self.all_comps.copy()
        itrs[""] = Ref(self.system, "", True, False)

        # check your comps
        for cn, comp in itrs.items():
            if comps is not None and not mtch(cn, comps):
                continue
            if comp.value() is None:
                continue  # an empty slot

            dct = comp.value().as_dict
            if keys:  # filter keys
                dct = {k: v for k, v in dct.items() if mtch(k, keys)}
            if dct:
                print(f'INFO: {cn if cn else "<problem.system>"}')
                pprint(dct)
                print("-" * 80)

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

    def _release_changes(self, revert=False):
        """close this context's change log: what it still holds is handed to the enclosing one, or
        put back (`revert`)"""
        entries, self._changes = self._changes, None
        if entries is not None:
            # the engine cannot tell a block left open from one that exits out of order: say so
            problem = entries.problem
            logs = problem._logs or ()
            if not any(s is entries for s in logs):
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
        # the clock is state too: a block that reverts puts its problem's clock back where it was
        sesh = self.sesh
        self._clock_start = (sesh._time, sesh._last_time, getattr(sesh, "_dt", 0))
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
            self._release_changes()
            self._release_dynamic()
            self.clean_context()
            if type(self.problems_dict) is not dict:
                self.problems_dict.pop(self._problem_id, None)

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
            elif self.is_root:
                self._hand_clock_up()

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
        elif self.is_root:
            self._hand_clock_up()
        return True  # continue as normal

    def _hand_clock_up(self):
        """a problem that keeps what it did inside another problem that answers for its system
        hands that problem its clock: a kept transient goes on from where it ended"""
        stack = self.class_cache._root_stack
        outer = stack[-1] if stack and getattr(self.class_cache, "session", None) is self else None
        if outer is None or outer is self:
            return
        scope = getattr(outer, "_scope", None)
        if scope is not None and graph.uid(self.system) in scope:
            outer._time, outer._last_time = self._time, self._last_time

    def error_action(self, error):
        """an error left the block: put back what it changed and bring the system up to date there
        (`fail_revert`), then send the error on (`exit_on_failure`) or go on"""
        if self.log_level <= 11:
            self.debug(f" with input: {self.kwargs}")

        if self.fail_revert:
            try:
                self._revert(exact=True)
            except Exception as again:
                # the error being handled is the one to raise; say that this one happened too
                self.warning(f"putting the system back after {error!r} raised as well: {again!r}")

        if self.exit_on_failure:
            self.error(error, f"error in execution context")
            return False  # send me up
        else:
            self.warning(f"error in execution context: {error}")

        return True  # our problem will go on

    def save_data(self, index=None, force=False, **add_data):
        """record one row on the ACTIVE case (explicit recording — the dedup
        policy lives in Case.record; tabulation is owned by the Result)"""

        sesh = self.sesh
        sesh.post_execute()  # a row holds the post phase of its state (runs once per state)

        case = sesh._active_case
        # anything written anywhere since the last row counts: a nested system or a component
        # held outside a slot does not reach this system's own change token
        changed = (
            graph.stamp != getattr(sesh, "_last_saved_epoch", None)
            or sesh.tree_always_save
            # a transient row at a new time is a new row, even when no field moved
            or (sesh._dxdt is True and sesh._time != getattr(sesh, "_last_saved_time", None))
        )
        if force or not case.rows or changed:
            # the row is read through the references of the tree as it is now
            if not sesh.compile(sesh=sesh) and sesh._volatile_refs:
                sesh.gather_record_refs(sesh=sesh)
            out = sesh.output_state
            if index is None and sesh._dxdt == True:  # integration
                index = sesh._time

            if add_data:
                out.update(add_data)
            if sesh._dxdt == True:
                out["time"] = sesh._time

            if sesh.save_mode == "sparse":
                # delta row: only values that changed since the prior recorded
                # state of THIS case (properties diff against prior)
                case.record_sparse(out, index=index)
            else:
                case.record(out, index=index, force=True)

            # dedup marker: the write count this row captured
            sesh._last_saved_epoch = graph.stamp
            sesh._last_saved_time = sesh._time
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

    def _deactivate_root(self):
        """restore the previously-active root (LIFO), or clear if none left."""
        cc = self.class_cache
        cc.level_number = 0
        prev = None
        if cc._root_stack:
            cc.session = prev = cc._root_stack.pop()
        elif hasattr(cc, "session"):
            del cc.session
        # restore the system's last_context to the now-active parent root when
        # it drives the SAME system (a nested episode — e.g. an MPC horizon —
        # overwrote `_last_context` to itself; on exit the clock/last_context
        # reads must fall back to the parent, not the exited child's stale
        # state). A top-level exit (prev is None) leaves `_last_context` on the
        # just-finished run, preserving `system.dataframe`/`time` reads.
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
                self.debug(
                    f"EXIT[{self.system.identity}] run time: {self._run_time}",
                    lvl=5,
                )

    # time context
    def set_time(self, time, dt):
        self._last_time = lt = self._time
        self._time = time
        dt_calc = time - lt
        self._dt = dt if dt_calc <= 0 else dt_calc

    def integrate(self, endtime, dt=0.001, max_step_dt=0.01, X0=None, **kw):
        """integrate the problem's states from the current time to `endtime`.

        :param X0: where this transient starts: values for states, and any other input of it (a
            field, a component for a slot). The inputs are written and the system is brought up
            to date before the states are read, so what is integrated is what is in the slots then.
        """
        sesh = self.sesh
        system = sesh.system

        min_kw = sesh._minimizer_kw
        if min_kw is None:
            min_kw = {}

        if dt > max_step_dt:
            self.warning(f"dt {dt} > max_step_dt {max_step_dt}!")
            dt = max_step_dt

        # the inputs that are not states go on first (they may fill a slot), then the signals and
        # procedures they feed (those may too): only then is it known what is integrated
        sesh.compile(sesh=sesh)
        sesh._check_signal_writes(sesh=sesh, states=True)  # no signal overwrites a state
        given = dict(X0) if X0 else {}
        inputs = {k: v for k, v in given.items() if k not in sesh.integrator_var_refs}
        if inputs:
            self.write_point(inputs, scope="integ")
        self.pre_execute()
        sesh.update_dynamics(sesh=sesh)  # this transient's matrices, from its own parameters

        intl_refs = sesh.integrator_var_refs  # order forms problem basis
        sesh.prv_ingtegral_refs = intl_refs  # for rate function
        refs = sesh._sys_refs

        if self.log_level < 15:
            self.info(f"simulating {system},{sesh}| int:{intl_refs} | refs: {refs}")

        if not intl_refs:
            raise Exception(f"no transient parameters found")

        x_cur = {k: v.value(v.comp, sesh) for k, v in intl_refs.items()}

        if self.log_level < 10:
            self.debug(f"initial state {X0} {intl_refs}| {refs}")

        X0 = {**x_cur, **{k: v for k, v in given.items() if k in intl_refs}}

        # this will fail if X0 doesn't have solver vars!
        X0 = np.array([X0[p] for p in intl_refs])
        sesh._state_layout = Layout(intl_refs)  # the integrator's state vector
        start = sesh._time  # the problem's clock: where the last transient that kept it left it
        if not endtime > start:
            raise IllegalArgument(
                f"endtime {endtime} is not after the clock {start}: a transient runs from the "
                f"clock forward (a simulate with revert=False keeps the clock where it ended)"
            )
        # output times every dt from the clock, none past endtime (round-off included)
        Time = np.minimum(start + dt * np.arange(int(np.floor((endtime - start) / dt + 1e-9)) + 1), endtime)

        rate_kw = {"min_kw": min_kw, "dt": dt}

        # get the probelem variables
        Xss = sesh.problem_opt_vars
        Yobj = sesh.final_objectives

        # M9: ONE persistent transient sub-context for the whole integration.
        # integral_rate reuses it on every rate evaluation instead of
        # rebuilding tr_slvr/ss_slvr contexts (session copy + uuid + full-state
        # checkpoint, several times per RK45 step) — the compiled structure is
        # reused across the run.
        sesh._tr_ctx = ProblemExec(system, level_name="tr_slvr", revert=False, dxdt=True)
        sesh._tr_changes = configuration.scope_open(sesh)
        try:
            # run the simulation from the current state to the endtime
            ans = solve_ivp(
                sesh.integral_rate,
                [start, endtime],
                X0,
                method="RK45",
                t_eval=Time,
                max_step=max_step_dt,
                args=(dt, Xss, Yobj),
                **kw,
            )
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

        if self.log_level < 15:
            self.info(f"integration result: {ans.message} ({ans.t.size} steps)")

        return ans

    def integral_rate(self, t, x, dt, Xss=None, Yobj=None, **kw):
        """provides the dynamic rate of the system at time t, and state x"""
        sesh = self.sesh
        intl_refs = sesh.prv_ingtegral_refs  # cached in self.integral()
        refs = sesh._sys_refs
        system = sesh.system

        out = {p: np.nan for p in intl_refs}
        layout = getattr(sesh, "_state_layout", None)
        if layout is None or layout.names != tuple(intl_refs):
            layout = sesh._state_layout = Layout(intl_refs)  # a rate asked for outside integrate

        if self.log_level < 10:
            self.info(f"sim_iter {t} {x} {layout.as_dict(x)}")

        # one context for the whole integration (created in `integrate`; built here for a rate
        # asked for on its own)
        pbx = getattr(sesh, "_tr_ctx", None)
        if pbx is None:
            sesh._tr_ctx = pbx = ProblemExec(system, level_name="tr_slvr", revert=False, dxdt=True)

        # the rate is a function of (t, x): set both, then bring the system up to date. A second
        # pass checks that the first left nothing to move (see _propagate_settled).
        self.set_time(t, dt)
        entries = configuration.scope_open(sesh)
        try:
            layout.scatter(x)
            pbx._propagate_settled(entries)
        finally:
            configuration.scope_close(entries)  # kept: handed to the integration's log
        if sesh.dynamics_updated:
            sesh.update_dynamics(sesh=sesh)

        # the unknowns of this state are solved before the rates read them
        if self.run_solver and Xss and Yobj and self.solveable:
            ss_out = pbx.solve_min(Xss, Yobj, post=False, **self._step_minimizer_kw())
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
                        Layout(Xss).scatter(ss_out["Xstart"].values())
                        pbx._propagate_settled(entries)
                    finally:
                        configuration.scope_close(entries)

        # ad hoc time integration
        for name, trdct in pbx.integrators.items():
            if self.log_level <= 10:
                self.info(
                    f"updating {trdct.var}|{trdct.var_ref.value(self.system,self)}<-{trdct.rate}|{trdct.current_rate}|{trdct.rate_ref.value(trdct.comp,system.last_context)}"
                )

            out[_state_name(name, trdct)] = trdct.current_rate

        # dynamics
        for compnm, compdict in pbx.dynamic_comps.items():
            comp = compdict  # ["comp"]
            if not comp.dynamic_state_vars and not comp.dynamic_input_vars:
                continue  # nothing to do...

            Xds = np.array([r.value() for r in comp.Xt_ref.values()])
            Uds = np.array([r.value() for r in comp.Ut_ref.values()])
            # time updated in step
            dxdt = comp.step(t, dt, Xds, Uds, True)

            for i, (p, ref) in enumerate(comp.Xt_ref.items()):
                out[(f"{compnm}." if compnm else "") + p] = dxdt[i]

        V_dxdt = np.array([out[p] for p in intl_refs])
        if self.log_level <= 10:
            self.info(f"exiting transient {t} {V_dxdt} {layout.as_dict(x)}")

        pbx.post_execute()

        # the row of this rate evaluation: its state, its solved unknowns and its outputs
        pbx.save_data()  # TODO: check_enable/ rate_check

        if any(np.isnan(V_dxdt)):
            Xin = layout.as_dict(x)
            self.warning(f"solver got infeasible: {V_dxdt}|{Xin}")
            configuration.scope_revert(getattr(sesh, "_tr_changes", None))
            raise ValueError(f"infeasible! nan result {V_dxdt} {out} {Xin}")

        elif self.log_level <= 5:
            self.debug(f"rate {self._dt} {t:5.3f}| {x}<-{V_dxdt}")

        return V_dxdt

    def solve_min(self, Xref=None, Yref=None, output=None, post=True, **kw):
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
        :param kw: optimizer arguments (method, tol, options, Xo, ...)
        :return: the output dictionary: Xstart, Ystart, Xans, Yobj, Ycon, success, ans
        """
        sesh = self.sesh
        sesh.compile(sesh=sesh)  # the unknowns of the structure as it is now
        sesh._check_signal_writes(sesh=sesh)  # no signal overwrites what the solver sets
        if Xref is None:
            Xref = sesh.Xref

        if Yref is None:
            Yref = sesh.final_objectives

        kw.pop("thresh", None)

        # TODO: options for solver detail in response
        dflt = {
            "Xstart": Ref.refset_get(Xref, prob=sesh),
            "Ystart": Ref.refset_get(Yref, prob=sesh),
            "Xans": None,
            "success": None,
            "Xans": None,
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

        start = list(Xo)
        for attempt in (1, 2):
            evaluate = self._evaluator(layout, Yref, weights, constraints)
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
            self.apply_answer(layout, sesh._ans.x)
            if attempt == 1 and one_pass and sesh._settled is False:
                # the answer needed more passes than the evaluations got: solve again from it,
                # now repeating passes at every evaluation
                Xo = layout.gather()
                continue
            if attempt == 1 and one_pass and not sesh._ans.success:
                # the check made once per unknown can miss a read-ahead that shows only at some x.
                # Where the solver ended is where it would show: check the last x it evaluated. If
                # one is unsettled (that is reported) solve again from the start, repeating passes
                # at every evaluation; otherwise the failure is the model's
                if self._read_ahead_at(layout, evaluate.recent):
                    Xo = start
                    continue
            break
        output["ans"] = sesh._ans

        if post:
            self.post_execute()  # once, at the answer that is kept
        sesh.handle_solution(sesh._ans, Xref, Yref, output)

        return output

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
                layout.scatter(x)
                self._propagate_settled(entries)
            finally:
                configuration.scope_close(entries, revert=True)
            if sesh._settled is False:
                return True
        return False

    def _evaluator(self, layout, Yref, weights, constraints):
        """``evaluate(x) -> (objective, constraint values)`` for one solve. An x seen before in
        this solve is answered from memory. Otherwise x is written, the system is brought up to
        date, the objective and the constraints are read, and everything written is put back, so
        every evaluation starts from the state the solve started in. `evaluate.recent` holds the
        last few x evaluated.

        The objective is the weighted sum of the ``min`` objectives minus that of the ``max`` ones.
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
            decl = kinds.get(name, None)
            is_max = decl is not None and getattr(decl.solver, "kind", "min") == "max"
            terms.append((ref, weight, is_max))
        readers = [con["value"] for con in constraints]
        seen = {}
        recent = collections.deque(maxlen=3)

        def evaluate(x):
            key = np.asarray(x).tobytes()
            out = seen.get(key)
            if out is not None:
                return out
            recent.append(np.array(x, copy=True))

            entries = configuration.scope_open(sesh)
            try:
                layout.scatter(x)
                if sesh._settled is None:
                    moved = frozenset(i for i, (xi, x0) in enumerate(zip(x, start)) if xi != x0)
                    if sesh._verified >= every:
                        sesh._settled = True
                else:
                    moved = every
                self._propagate_settled(entries, moved)
                pos, neg = [], []
                for ref, weight, is_max in terms:
                    (neg if is_max else pos).append(ref.value(ref.comp, self) * weight)
                if neg:
                    objective = np.sum(np.array(pos)) - np.sum(np.array(neg))
                else:
                    objective = np.sum(np.array(pos))
                out = (objective, tuple(read() for read in readers))
            finally:
                configuration.scope_close(entries, revert=True)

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
        self.propagate()
        settled = sesh._settled
        if moved is not None:
            if settled is True:
                return
            if settled is None and not (moved - sesh._verified):
                return  # this x moves nothing that was not checked already

        changes = self._another_pass(entries)
        if not changes:
            if settled is None and moved is not None:
                sesh._verified |= moved
            return

        if settled is not False:
            sesh._settled = False
            self.warning(
                f"one pass of signals and procedures leaves {[c[0] for c in changes[:6]]} "
                f"unsettled: a second pass changed them. Something reads what runs after it "
                f"(procedures run parents first, in definition order), or a procedure does not give "
                f"the same result when it runs again from the same inputs. Passes are repeated "
                f"until nothing changes."
            )
        for _ in range(MAX_PASSES - 2):
            changes = self._another_pass(entries)
            if not changes:
                return
        if all(_close(was, now) for name, was, now in changes):
            return  # round-off that never comes to rest exactly
        raise IllegalArgument(
            f"signals and procedures do not settle: {[c[0] for c in changes[:6]]} still change "
            f"after {MAX_PASSES} passes. A procedure must give the same result when it runs again "
            f"from the same inputs."
        )

    def _another_pass(self, entries) -> list:
        """run one more pass; returns ``(field, value before, value after)`` for what it changed. A
        component put in the tree during the pass is compared through the field that holds it (one
        built again from the same inputs is the same value), not field by field."""
        tree = entries.tree
        size = len(tree) if tree is not None else 0
        before = {key: getattr(obj, name, None) for key, (obj, name, old) in entries.items()}
        self.propagate()
        joined = ()
        if tree is not None and len(tree) > size:  # new objects are added at the end of the tree
            joined = set(itertools.islice(tree, size, None))
        changes = []
        for key, (obj, name, old) in entries.items():
            if name in _BOOKKEEPING or key[0] in joined:
                continue
            now = getattr(obj, name, None)
            was = before.get(key, old)
            if not _unchanged(was, now):
                label = f"{getattr(obj, 'name', type(obj).__name__)}.{name}"
                changes.append((label, was, now))
        return changes

    def apply_answer(self, layout, x):
        """write x onto the system and bring it up to date: pre signals and procedures until
        settled. The post phase is the caller's: it runs once, at the answer that is kept."""
        sesh = self.sesh
        entries = configuration.scope_open(sesh)
        try:
            layout.scatter(x)
            self._propagate_settled(entries)
        finally:
            configuration.scope_close(entries)  # kept: it belongs to the enclosing block now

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
        output["Yobj"] = {p: yit.value(yit.comp, self) for p, yit in Yref.items()}
        cons = sesh.constraints
        output["Ycon"] = {
            name: con["value"]() for con, name in zip(cons["constraints"], cons["info"])
        }

        de = answer.fun
        if answer.success and de < thresh if thresh else True:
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
        """converts an objective to a positive value"""

        def f(sys, prob):
            return 1 + ref.value(sys, prob) ** 2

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

                    if combos and combo_filter:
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
            if slvr in slv_inst and slvr in all_refz.get("solver.eq", {}):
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

                option = option.split(",")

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
        """records the state of the system"""
        sesh = self.sesh
        # TODO: add system_properties to num_refs / all_system_refs ect.
        if "nums" == sesh.save_mode:
            # flatten the nested {attributes,properties,components} ref dict
            nums = sesh.num_refs or {}
            refs = {}
            refs.update(nums.get("attributes", {}))
            refs.update(nums.get("properties", {}))
        elif "all" == sesh.save_mode or "sparse" == sesh.save_mode:
            # sparse records the same refs as 'all'; the delta is taken at save
            refs = sesh.all_system_references
        elif "vars" == sesh.save_mode:
            refs = self.all_variable_refs
        elif "prob" == sesh.save_mode:
            # the problem variables only; objective refs are excluded because
            # evaluating a compiled objective re-enters the solver
            refs = {
                k: r
                for k, r in sesh.all_problem_vars.items()
                if getattr(r, "allow_set", True)
            }
        else:
            raise KeyError(f"unknown save mode {sesh.save_mode}, not in {save_modes}")

        out = Ref.refset_get(refs, sys=sesh.system, prob=self)
        # Integration
        if sesh._dxdt == True:
            out["time"] = sesh._time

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
        """put back every field changed since this context was entered; nothing when it is not
        open. Fields only, never the clock: integration advances time across nested context exits."""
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
        self.revert_to_start()
        sesh = self.sesh
        if getattr(self, "_clock_start", None) is not None:
            sesh._time, sesh._last_time, sesh._dt = self._clock_start
        if self._point is not None:
            return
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
        sesh.compile(sesh=sesh)  # e.g. the active item of a collection moved since the last point
        rest = dict(point)
        while rest:
            comps = sesh.all_comps
            slots = [k for k in rest if not isinstance(k, Ref) and k in comps]
            if not slots:
                break
            key = min(slots, key=lambda k: k.count("."))
            comps[key].set_value(rest.pop(key))
            sesh.compile(sesh=sesh)
        if rest:
            rest = sesh._inputs_at_roots(rest, sesh=sesh)
            Ref.refset_input(sesh.all_comps_and_vars, rest, fail=False, scope=scope)
            sesh.compile(sesh=sesh)

    # System Events
    def _apply_signal(self, sig):
        """a field-to-field signal of the pre phase copies its class's root, so a chain of them
        needs no order; any other signal copies its source"""
        aliases = self.sesh._aliases
        if aliases and sig.mode in ("pre", "both") and _is_field(sig.source):
            leaves = _leaves(sig.target)
            root = aliases.get(leaves[0].address) if leaves else None
            if root is not None:
                sig.target.set_value(root.value())
                return
        sig.apply()

    def apply_pre_signals(self):
        """applies all pre signals"""
        msg_lvl = self.log_level <= 2
        if self.log_level < 5:
            self.msg(f"applying pre signals", lvl=6)
        for signame, sig in self.sesh.signals.items():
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
                try:
                    fn()
                finally:
                    _running_procedures.discard(key)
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
        of a steady point, at the end of a transient's rate evaluation, before a row and when a
        context exits that keeps). It runs once per state: again only after something changed. Each
        runs once: a post signal does not see what a post procedure writes in the same phase."""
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
        res = pd.DataFrame(self.numeric_data)
        if not res.empty:
            from engforge.dataframe import format_columns

            format_columns(res)
        return res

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
        """selects only settable refs"""
        return {
            f"{self.get_parent_key(k)}{v.key}": v
            for k, v in refs.items()
            if v.allow_set
        }

    # X solver variable refs
    @property
    def problem_opt_vars(self) -> dict:
        """solver variables"""
        return self.ref_attrs.get("solver.var", {}).copy()

    @property
    def all_problem_vars(self) -> dict:
        """solver variables + dynamics states when dynamic_solve is True"""
        varx = self.ref_attrs.get("solver.var", {}).copy()
        # Add the dynamic states to be optimized (ignore if integrating)
        sesh = self.sesh
        if sesh.dynamic_solve and not sesh._dxdt is True:
            varx.update(sesh.dynamic_state)
            varx.update(self.filter_vars(sesh.integrator_vars))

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
    def all_variable_refs(self) -> dict:
        sesh = self.sesh
        ing = self.integrator_vars
        stt = self.dynamic_state
        vars = self.problem_opt_vars
        return {**ing, **stt, **vars}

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


class Problem(ProblemExec, DataframeMixin):
    # TODO: implement checks to ensure that problem is defined as the top level context to be returned to
    # TODO: also define return options for data/system/dataframe and indexing
    pass

    @property
    def level_name(self):
        return "top"  # fixed top output, garuntees exit to here.

    @level_name.setter
    def level_name(self, value):
        raise AttributeError(f"cannot set level_name of top level problem context")
