"""A scope: one open run of a problem on the live objects, or a block of it (`Scope`). A run owns the
change logs the graph routes writes to (put back when it closes, or handed to the run around it), its
clock, the records of what it wrote and put back for the step around it, the pause of a loop stepping
it, its options and rows, and what it compiled (`plan`). A block is a verb's point, the solve of a
solve point, or a block of code: its change log, and how it closes."""

import datetime
import sys
import threading
from collections.abc import Mapping

import numpy as np
from greenlet import GreenletExit

from engforge import configuration
from engforge.expressions import STRATEGIES
from engforge.problem import compiled, kernel, settle
from engforge.problem.compiled import Plan
from engforge.problem.options import (
    _ids,
    get_extra_kws,
    IllegalArgument,
    log,
    NAME_OPTIONS,
    refuse_removed_options,
    RUN_OPTIONS,
    slv_dflt_options,
)
from engforge.problem.graph import graph
from engforge.solver_utils import ref_to_val_constraint
from engforge.system_reference import Ref

#: what a block takes from its run as it opens: its system, and how it closes on an error (unless
#: given); every other option of the run is read on the run
_BLOCK_TAKES = ("system", "fail_revert", "exit_on_failure")


class Scope:
    """one open run on the live objects, or a block of it. A scope opened with no run open (or with
    ``root=True``) is a run (`is_root`): it owns the change logs the graph routes writes to, the clock,
    the records of what it wrote and put back, the pause of a loop that steps it, its options and its
    rows, and what it compiled (`plan`). One opened inside a run is a block of it: a verb's point, the
    solve of a solve point (`drivers._solve_point`), or a block of code. A block holds its change log,
    on the run, and how it closes (`revert`, `fail_revert`, `exit_on_failure`: the run's
    unless given; a block puts back what it changed unless told to keep it); a point's inputs
    (`point`) are written when it opens. Entered, a block gives its run: what runs inside runs on the
    problem. The run's other options are read on the run (on a block they are this class's
    defaults); the views of the problem (`problem_eq`, `all_problem_vars`, ...) answer as the run."""

    system: "System"
    session_id = None

    # the enclosing context (None for a root) and the root of the problem it is part of (itself for
    # a root); set in __init__
    parent = None
    root = None

    # problem state / per level
    problem_id = None
    # what changed since this context was entered (configuration.scope_open); None unless open
    _changes = None
    # what a root owns while it is open (graph.open): its scope (uid -> object, what its
    # system reaches, growing with what comes into it), its change logs (its contexts' and its
    # evaluations', innermost last), its token (the order problems opened in)
    _scope = None
    _logs = None
    _combos_given = False  # combos= was given at the call
    _opening_case = None  # the case a root opened with, until its first point takes it
    # the warnings of the problems run inside it left with no unknown, each given once: (the class
    # of their system, the unknowns left out) (_leave_unknowns_around)
    _said_left_out = frozenset()
    # passes of signals and procedures so far: the results of the problems run inside a case are
    # those of its latest pass (Case.children), not those of the refresh after a revert
    _passes = 0
    _refreshing = False
    _token = 0
    # a problem that integrates or solves dynamics counts the writes to a dynamic component's
    # parameters: its matrices are rebuilt when the count moved
    _dynamic = False
    _dynamics = 0
    # does one pass of signals and procedures settle this problem: None while it is being checked,
    # then True, or False for good (see _propagate_settled); `_verified` holds the unknowns checked
    _settled = None
    _verified = ()
    _pending = None  # fields a child of this step put back that the answer reads -> what stops
    _own = None  # the addresses the problem writes itself at every point (`checks._own_addresses`)
    # the run's records, for the step of the problem around that runs it (`_after_child`): the
    # fields it wrote to and those it put back (address -> the name given), and whether it marched
    _wrote = None
    _lost = None
    _marched = False
    _child_run = None  # the run of the child this run's step runs now (handed over as it prepares)
    _paused = None  # where a loop pauses this run (`_Stepping`): the log its loop body writes in
    _dXdt = None  # the rates of the state-space components it read: uid -> ((stamp, clock), rates)
    entered: bool = False
    exited: bool = False

    # the run's clock (`set_time`): the time now, the time of the step before, the step
    _last_time: float = 0
    _time: float = 0
    _dt: float = 0
    #: a transient is marching what this problem holds: it reads `_time` (graph.clock). Otherwise
    #: it reads the time it was left at
    _clocked: bool = False
    _children = ()  # the problems a problem runs at each of its steps (`pb.<verb>(...)`)
    _problem = None  # the Problem a root context was opened by (None: a context opened directly)
    _stepping = None  # a root a loop steps: a weak reference to the loop (`_Stepping`)
    _at_points = False  # a root whose problem runs its points now (they may be paused at a step)
    # `proc.stop()` ends the run after the point its loop is at: ``(revert,)``, the `revert` given to
    # stop (None: as the problem's options say); None: not stopped
    _stop = None
    _cut = False  # the stop ended the run before its end (a candidate, a point, an output time left)
    _evaluators = None  # a solve's evaluations (their points tried): `proc.stop()`, the flat warning
    # its steps (`kernel._begin_step`): the number of the latest, from 0, and whether it is open
    _step_no = None
    _at_step = False
    _record = None  # the record of every run of the problem run outermost (`engforge.results.Record`)
    record_rows = None  # the rows that record keeps (`record_rows=`, the outermost problem's option)
    tally = None  # "blocks": a function the rule refuses orders the pre pass by its tallied row
    _slv_kw: dict
    _weights: dict
    _dxdt: float
    _run_start: float
    _run_end: float
    _run_time: float
    _converged: bool

    # the verb of the problem a run runs (None: a scope opened directly, and a block)
    verb: str = None
    # Interior Context Options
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

    def _take_options(self, system, kw_dict, opts) -> tuple:
        """what a context is given: ``(kw_dict, verb, root, stepping, opt_in, opt_out, dxdt)``,
        the options of a run (`RUN_OPTIONS`) taken out of `kw_dict`, which the caller passes on
        (a stateful dict)"""
        self._thread = threading.get_ident()
        self._check_thread()

        if kw_dict is None:
            # kw_dict is stateful so you can mix system & context args together, and ensure context args are removed. in the case this is unused, we'll create an empty dict to avoid errors
            kw_dict = {}
        refuse_removed_options(system, opts, kw_dict)

        if self.log_level < 5:
            self.debug(f"context| keywords: {kw_dict} and misc: {opts}")

        # the verb of the problem a run runs (its problem opens it)
        verb = opts.pop("verb", None)

        # force a NEW independent root even when another is active (multi-tree);
        # a forced root establishes its own system, so a different system is ok
        force_root = bool(opts.pop("root", False))
        if kw_dict and "root" in kw_dict:
            force_root = bool(kw_dict.pop("root")) or force_root
        # the loop that steps a root (`_Stepping`): known before the problem is built (_named_at_call)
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
            opt_in = {k: v for k, v in opts.items() if k in RUN_OPTIONS}
            # these go to system establishment
            opt_out = {k: v for k, v in opts.items() if k not in opt_in}

        # these go to the context instance optoins
        kw_in = {k: v for k, v in kw_dict.items() if k in RUN_OPTIONS}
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
        return kw_dict, verb, force_root, stepping, opt_in, opt_out, dxdt

    def __init__(self, system, kw_dict=None, *, point=None, **opts):
        """
        Opens a run of `system`, or a block of the run open now (see the class).

        #TODO: exit system should abide by update / signals options

        #TODO: provide data storage options for dataframe / table storage history/ record keeping (ss vs transient data)

        :param system: The system to be executed.
        :param point: an input point ({key: value}) written onto the system when the context is
            entered, before it is brought up to date (a verb's point)
        :param kw_dict: A keyword argument dictionary to be parsed for solver options, and removed from the outer context. Changes are made to this dictionary, so they are removed automatically from the outer context, and thus no longer passed to interior vars.
        :param dxdt: The dynamics integration method. Default is None meaning that dynamic vars are not considered for minimization unless otherwise specified. Steady State can be specified by dxdt=0 all dynamic vars are considered as solver variables, with the constraint that their rate of change is zero. If a dictionary is passed then the dynamic vars are considered as solver variables, with the constraint that their rate of change is equal to the value in the dictionary, and all other unspecified rates are zero (steady).

        #### Solver Selection Options
        :param combos: The selection of combos. Default is 'default'.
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

        kw_dict, verb, force_root, stepping, opt_in, opt_out, dxdt = self._take_options(
            system, kw_dict, opts
        )
        # a run, or a block of the run open now
        if graph.active and not force_root:
            self._open_block(system, opt_in, opt_out, opts, point)
            return
        # add the prob options to the context and establish system
        self.__dict__.update(opt_in)
        self._problem_id = next(_ids)  # unique, even across roots
        self.parent = None  # root of the problem tree (rootness = is_root)
        self.root = self
        self._converged = None
        self._dxdt = dxdt
        self._stepping = stepping
        self.plan = Plan()  # what the run compiles: its build's products (`compiled.Plan`)
        self.reset_data()

        self.verb = verb

        # the clock is the system's: a new problem starts at the time its system reads
        self._time = self._last_time = graph.time(system)

        self._point = point
        self.establish_system(system, kw_dict=kw_dict, **opt_out)

        if log.log_level < 10:
            self.info(f"new execution context for {system}| {opts} | {self.root._slv_kw}")


    def _open_block(self, system, opt_in, opt_out, opts, point):
        """a block of the run open now: it takes the run's system and how the run closes on an
        error, unless given (`_BLOCK_TAKES`), and puts back what it changed unless told to keep it;
        every other option is the run's, read on the run. Its parent and root are the run"""
        run = graph.active[-1]
        self.__dict__.update({k: v for k, v in run.__dict__.items() if k in _BLOCK_TAKES})
        self._problem_id = next(_ids)
        # the enclosing active context is this context's parent, and its root (a block's parent is
        # a run). Rootness is `is_root`.
        self.parent = graph.active[-1]
        self.root = self.parent.root
        self.session_id = next(_ids)

        # error if the system is different (it shouldn't be!)
        if self.system is not system:
            raise IllegalArgument(
                f"the active problem is on {type(self.system).__name__}, not on "
                f"{type(system).__name__}: a problem opened inside this run was left open (a "
                f"procedure or a block that enters a problem must leave it: `with pb:`, or run "
                f"it by calling it)"
            )

        if opt_in:
            self.__dict__.update(opt_in)  # level options ASAP
        if "revert" not in opt_in:
            self.revert = True  # a block puts back what it changed unless told to keep it
        self._point = point
        if log.log_level < 5:
            self.msg(f"setting execution context with {opt_in}| {opt_out}")

        if log.log_level < 10:
            self.info(f"new execution context for {system}| {opts} | {self.root._slv_kw}")

    def reset_data(self):
        """reset the result storage: a Result owns the run's Cases; rows are
        recorded explicitly on the ACTIVE case (tabulation lives OUT of the
        context/object interface — see engforge/results.py)"""
        from engforge.results import Result

        self._result = Result(system=None)
        self._active_case = self._opening_case = self._result.new_case({})

    def begin_case(self, inputs: dict = None):
        """start a new Case (one input-matrix point) on this run's Result; all
        subsequent row recording targets it. Returns the Case.

        The first point takes the case the run opened with, when nothing recorded a row on it
        (what ran before any point, in the block of a `with`, stays with it). Every other point
        has a case of its own: a point that failed and recorded nothing keeps its case, with its
        inputs."""
        sesh = self.root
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
        return self.root._result

    @property
    def active_case(self):
        return self.root._active_case

    def establish_system(self, system, kw_dict, **kwargs):
        """caches the system references, and parses the system arguments"""
        # (here, not at the top: engforge.solver imports the problem package)
        from engforge.solver import SolverMixin

        self.system = system
        if hasattr(self, "_result"):
            self._result.system = system  # for dataframe column formatting

        self.session_id = next(_ids)
        self._run_start = datetime.datetime.now()
        self.name = system.name + "-" + str(self.session_id)[:8]

        if log.log_level < 5:
            self.info(f"establish {system}| {kw_dict} {kwargs}")

        assert isinstance(
            self.system, SolverMixin
        ), "only solveable interfaces are supported for execution context"
        held = getattr(self.system, "success_thresh", None)
        if isinstance(held, (int, float, np.integer, np.floating)) and not isinstance(held, bool):
            self.success_thresh = float(held)  # (the system's own, a numpy number too)
        # Run configuration (optimizer method/tol/options); default is empty.
        # run_config is an option of a run (`RUN_OPTIONS`), so it is already stripped from the
        # input matrix and set on self.
        from engforge.run_config import RunConfig

        self._run_config = RunConfig.from_dict(getattr(self, "run_config", None))

        # a problem named at the call (vars=, obj=, zeros=) takes declarations only from combos given with it
        self._combos_given = "combos" in kw_dict or "combos" in kwargs
        # Extract solver vars and set them on this object, they will be distributed to any new further execution context's via monkey patch above
        in_kw = get_extra_kws(kwargs, slv_dflt_options, use_defaults=False)
        self._slv_kw = get_extra_kws(kw_dict, slv_dflt_options, rmv=True)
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

        compiled.compile(self)

        # Get solver weights
        self._weights = self._slv_kw.get("weights", None)

        if log.log_level < 5:
            self.msg(f"established sys context: {self} {self._slv_kw}")

    @property
    def is_root(self) -> bool:
        """True for the top of a problem tree (no enclosing context)."""
        return self.parent is None

    @property
    def dynamics_updated(self) -> bool:
        """True when a field of a dynamic component changed since the dynamics matrices were built"""
        sesh = self.root
        return getattr(sesh, "_dynamics_seen", None) != sesh._dynamics

    def update_dynamics(self):
        # apply changes to the dynamics models: build each state-space part's matrices
        # (a state-space part: `engforge.binding.STATE_SPACE`)
        sesh = self.root
        if sesh.plan.dynamic_comps:
            self.info(f"update dynamics")
            from engforge.binding import parts

            for _, conf in parts(sesh.system):  # the members of a wide collection too
                if getattr(conf, "_state_space", False) and conf.is_dynamic:
                    conf.create_dynamic_matricies()
        sesh._dynamics_seen = sesh._dynamics

    def _rates(self, comp):
        """the time differential of the state of the state-space component `comp`, from its state
        and inputs now: kept by this run while nothing is written anywhere and the clock stands (a
        steady solve reads the rates one equation at a time). Where the run solves the steady state
        (dxdt not True) the matrices are built again from the parameters as they are, first."""
        sesh = self.root
        uid = graph.uid(comp)
        kept = sesh._dXdt.get(uid) if sesh._dXdt is not None else None
        if kept is not None and kept[0] == (graph.stamp, graph.clock(comp)):
            return kept[1]
        if sesh.dynamic_solve and comp.is_dynamic and sesh._dxdt != True:
            comp.create_dynamic_matricies()
        time, lt = graph.clock(comp)  # as `time` reads it
        dt = max(time - lt, 0)
        step = comp.step(time, dt, comp.dynamic_state, comp.dynamic_input)
        if self.log_level <= 10:
            self.debug(f"rates of {comp} {time} {lt} {dt}| {step}")
        # (keyed after it ran: what it wrote, the matrices, is part of the value)
        if sesh._dXdt is None:
            sesh._dXdt = {}
        sesh._dXdt[uid] = ((graph.stamp, graph.clock(comp)), step)
        return step

    @property
    def check_dynamics(self):
        sesh = self.root
        return sesh._dxdt is not None and sesh._dxdt is not False

    # Context Manager Interface
    def __enter__(self):
        if self.entered:
            # TODO: enable env-var STRICT MODE to fail on things like this
            self.warning(f"context already entered!")
        elif self.log_level < 10:
            self.debug(
                f"enter context: {self.root.verb} {self.root._dxdt} {self.dynamics_updated}"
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
            kernel.write_point(self, self._point)
        self.entered = True
        if self._point is not None:
            settle._propagate_settled(self, self._changes)  # a verb's point: its row is a settled state
        else:
            settle.pre_execute(self)

        sesh = self.root
        if sesh.dynamics_updated or (self.is_root and self.dynamic_solve):
            # a root builds its matrices from the parameters as they are when it is entered
            sesh.update_dynamics()

        # a block inside a problem gives the problem's root
        if sesh not in [None, self]:
            self.msg(f"entering existing execution context")
            return self.root

        # return New — become the active root (pushing any prior active root)
        self._activate_root()

        if self.log_level < 10:
            refs = {k: v for k, v in self.root.plan._sys_refs.get("attrs", {}).items() if v}
            self.debug(
                f"creating execution context for {self.system}| {self._slv_kw}| {refs}"
            )

        return self  # return the local problem context, use self.root to get top values

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            try:
                if self._changes is not None:
                    # problems abandoned inside this one (opened after it, never closed): what
                    # they changed goes back first, so this one's own revert or keep has the last word
                    configuration.scope_drop_later(self._changes)
                return self._exit(exc_type, exc_value, traceback)
            except Exception as err:
                if exc_type is not None:
                    raise  # the error path itself failed: the error was handled already
                # leaving the block failed (its post phase, its row): the block failed
                if self.error_action(err):
                    return True
                raise
        finally:
            # whatever the exit raised, this context lets go of its log and of the session
            if self.is_root:
                self._hand_result_up()
            # (a loop left early closes quietly: a problem around it may have closed it already)
            self._release_changes(quiet=isinstance(exc_value, GreenletExit))
            self._release_dynamic()
            self.clean_context()
            if "_audit_findings" in self.__dict__:  # the cache audit's stale values (engforge.audit)
                if exc_type is None:
                    from engforge.audit import raise_findings

                    raise_findings(self)
                self.__dict__.pop("_audit_findings", None)

    def _exit(self, exc_type, exc_value, traceback):
        # define exit action, to handle the error here return True. Otherwise error propigates up to top level
        self.exited = True
        if self.log_level < 10:
            self.debug(f"exit action {exc_type} {exc_value}")

        if exc_type is None:
            # the post phase (post signals, post procedures) of the state the block leaves. A block
            # that puts everything back has no such state: a root redoes the post phase where it
            # reverts to (see _revert)
            if not self.revert:
                settle.post_execute(self)

        # an error, or the block's own close (boolean return important for context manager exit
        # handling in heirarchy)
        if exc_type is not None:
            ext = self.error_action(exc_value)
        else:
            ext = self.exit_action()

        return ext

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
        around = self._problems_around()
        parent = around[-1] if around else None
        case = getattr(parent, "_active_case", None)
        if case is not None and not parent._refreshing and getattr(self, "_result", None) is not None:
            case.add_child(self._result, parent._passes)

    def _problems_around(self) -> list:
        """the open problems that answer for this problem's system and opened before it, outermost
        first: the problems it runs inside (graph membership). The innermost is its parent."""
        sesh = self.root
        probs = graph.membership.get(graph.uid(sesh.system), ())
        for at, p in enumerate(probs):
            if p is sesh:
                return list(probs[:at])
        return list(probs)

    @property
    def _moves_unknowns(self) -> bool:
        """this problem moves its unknowns: a solve or a search, or a transient that solves at
        every rate evaluation"""
        return self.verb in ("solve", "search") or (self.verb == "simulate" and bool(self.run_solver))

    def error_action(self, error):
        """an error left the block: put back what it changed and bring the system up to date there
        (`fail_revert`), then send the error on (`exit_on_failure`) or go on"""
        if self.log_level <= 11:
            self.debug(f" with input: {self.kwargs}")

        # a block left by a generator's close, or by a loop left early (`_Stepping`), is abandoned, not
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

    def save_data(self):
        """record one row of the state now on the ACTIVE case: the post phase of that state first
        (it runs once per state), then every recorded field and property (tabulation is owned by
        the Result). Every call records a row"""

        sesh = self.root
        settle.post_execute(sesh)  # a row holds the post phase of its state (runs once per state)

        case = sesh._active_case
        # the row is read through the references of the tree as it is now
        if not compiled.compile(sesh) and sesh.plan._volatile_refs:
            compiled.gather_record_refs(sesh)
        # (mapping: a row reads every property; those reads are not the model's, what a getter
        # reads in them is)
        mark = graph.push_mark("record", None, sesh.system) if graph.observing else None
        try:
            out = sesh.output_state
        finally:
            if mark is not None:
                graph.pop_mark(mark)
        index = None
        if sesh._dxdt == True:  # integration
            index = sesh._now()
            out["time"] = index

        case.record(out, index=index)
        self.debug(f"data saved = {index}")

    def _check_thread(self):
        """the active problem is process-wide: refuse one opened from a second thread, which
        would otherwise replace the first thread's problem mid-solve and return wrong numbers."""
        cur = graph.active[-1] if graph.active else None
        if cur is not None and getattr(cur, "_thread", self._thread) != self._thread:
            raise IllegalArgument(
                "another thread has a problem open: engforge problems are process-wide, "
                "run them from one thread (or in separate processes)"
            )

    def _activate_root(self):
        """this root has opened: it is the active root, the ones before it under it"""
        self._check_thread()
        active = graph.active
        if not active or active[-1] is not self:
            active.append(self)

    def _deactivate_root(self):
        """this root (the active one) closes: the one under it is active again"""
        active = graph.active
        active.pop()
        while active and active[-1] not in graph.open_problems:
            # a root closed under this one (opened in its opening pass and left open): not again
            active.pop()._release_dynamic()

    def clean_context(self):
        active = graph.active
        if self.is_root and self in active[:-1]:
            # a root opened inside this one was never closed: drop it and what it stacked
            at = active.index(self)
            leaked = active[at + 1 :]
            del active[at + 1 :]
            for root in leaked:
                root._release_dynamic()

        if active and active[-1] is self:
            if self.log_level <= 8:
                self.debug(f"closing execution session")
            self._deactivate_root()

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
        sesh = self.root
        return sesh._time if sesh._clocked else graph.time(sesh.system)

    def set_time(self, time, dt):
        """move this problem's clock to `time`. While a transient marches it is the march's clock;
        otherwise it is the time of what the problem holds from now on (`graph.keep_time`: put back
        or kept with its fields, as the time a kept transient leaves)"""
        sesh = self.root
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
                # the march's clock moved: an event (a value cached on reading the clock keeps the
                # time it was computed at, and is computed again at another)
                graph.clock_moved(sesh)
        else:
            graph.keep_time(sesh, time)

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
        sesh = self.root
        Yobj = sesh.plan.problem_objs
        Yeq = sesh.problem_eq
        Xss = sesh.plan.problem_opt_vars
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

    # State Interfaces
    @property
    def output_state(self) -> dict:
        """the values a row records: every field, property and component of the system"""
        sesh = self.root
        out = Ref.refset_get(sesh.plan.all_system_references, sys=sesh.system, prob=self)
        # Integration
        if sesh._dxdt == True:
            out["time"] = sesh._now()

        return out

    def get_ref_values(self, refs=None):
        """returns the values of the refs"""
        sesh = self.root
        if refs is None:
            if sesh.plan._volatile_refs:
                compiled.gather_record_refs(sesh)  # what the components just computed
            refs = sesh.plan.all_system_references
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
        sesh = self.root
        if sesh not in graph.open_problems:
            return  # closed by a problem around it, which put back what it changed
        self.revert_to_start()
        if self._point is not None:
            return
        # a problem run by this refresh is not a child of the last case: that case is done
        refreshing, sesh._refreshing = sesh._refreshing, self.is_root or sesh._refreshing
        try:
            if exact:
                settle._refresh(self, settle.pre_execute)
            else:
                settle.pre_execute(self)  # rebuilds the references first if a component was put back
            if self.is_root:
                settle._refresh(self, settle.post_execute)
        except Exception as again:
            self.warning(
                f"bringing the system up to date after putting it back raised {again!r}: its "
                f"fields are back, what it keeps outside them may not match"
            )
        finally:
            sesh._refreshing = refreshing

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
                f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
                *a,
                **kw,
            )

    def debug(self, msg, *a, **kw):
        if log.log_level <= 15:
            log.debug(
                f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
                *a,
                **kw,
            )

    def warning(self, msg, *a, **kw):
        log.warning(
            f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
            *a,
            **kw,
        )

    def info(self, msg, *a, **kw):
        log.info(
            f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
            *a,
            **kw,
        )

    def error(self, error, msg, *a, **kw):
        log.error(
            error,
            f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
            *a,
            **kw,
        )

    def critical(self, msg, *a, **kw):
        log.critical(
            f"{self.identity}|[{(self.root or self).verb or 'scope'}]  {msg}",
            *a,
            **kw,
        )

    @property
    def kwargs(self):
        """copy of slv_kw args"""
        return self.root._slv_kw.copy()

    @property
    def problem_eq(self):
        sesh = self.root  # (the run's: a block answers as its run)
        base_eq = sesh.plan.ref_attrs.get("solver.eq", {}).copy()
        if sesh._dxdt in [True, None] or sesh._dxdt is False:
            return base_eq  # wysiwyg
        base_eq.update(sesh.dynamic_rate_eq)

        if len(base_eq) > len(sesh.plan.Xref):
            self.warning(
                f"problem_eq has more items than variables {base_eq} {sesh.plan.Xref}"
            )
            # TODO: in this case combine the rate_eq to prevent this error

        return base_eq

    @property
    def dynamic_rate_eq(self):
        # Add Dynamics Rate Equalities
        sesh = self.root  # (the run's: a block answers as its run)
        dxdt = sesh._dxdt
        base_eq = {}
        if dxdt in [True, None] or dxdt is False:  # zero case
            return base_eq

        Xrefs = sesh.plan.Xref
        system = sesh.system
        # henceforth, the rate shall be equal to somethign!
        base_eq.update(sesh.plan.dynamic_rate)
        base_eq.update(compiled.filter_vars(sesh.plan.integrator_rates))
        out = {}
        # TODO: handle callable case
        if dxdt is not None and (isinstance(dxdt, dict) or abs(dxdt) > 0):
            # add in the dynamic rate constraints
            for var, varref in base_eq.items():
                if isinstance(dxdt, dict) and var in dxdt:
                    rate_val = dxdt.get(var, 0)  # zero default rate
                elif isinstance(dxdt, (int, float)):
                    rate_val = dxdt
                    con_ref = ref_to_val_constraint(
                        system,
                        varref.comp,
                        sesh,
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
    def solveable(self):
        """checks the system's references to determine if its solveabl"""
        if self.root.plan.problem_opt_vars:
            # TODO: expand this
            return True
        return False

    @property
    def all_problem_vars(self) -> dict:
        """solver variables + dynamics states when dynamic_solve is True + the unknowns lifted from
        this problem's children (C2-lift: each is driven by this solve and applied to its child)"""
        sesh = self.root  # (the run's: a block answers as its run)
        varx = sesh.plan.ref_attrs.get("solver.var", {}).copy()
        # Add the dynamic states to be optimized (ignore if integrating)
        if sesh.dynamic_solve and not sesh._dxdt is True:
            varx.update(sesh.plan.dynamic_state)
            varx.update(compiled.filter_vars(sesh.plan.integrator_vars))
        # C2-lift: a child's lift= unknowns are this solve's unknowns — one per child, under a
        # name stable across compiles (id(child)) so the optimizer's x maps to it consistently.
        for child in sesh._children:
            for i, lr in enumerate(getattr(child, "_lift_refs", ()) or ()):
                varx[f"{lr.key}@{id(child)}:{i}"] = lr
        return varx

    @property
    def dynamic_solve(self) -> bool:
        """indicates if the system is dynamic"""
        sesh = self.root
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

    def __str__(self):
        # TODO: expand this
        return f"Scope[{((self.root or self).verb or 'scope'):^12}][{str(self.session_id)[0:8]}-{str(self._problem_id)[0:8]}][{self.system.identity}]"
