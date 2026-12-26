"""What a verb builds: a `Problem` (``pb = system.solve(...)`` runs nothing). It is called (``pb()``:
opened, its points run, closed; the `Result` returned) or opened (``with pb as p:``: the block runs
once inside it, the points when it is left), and stepped in its block (``while p.next():``, its points
on a greenlet of their own: the `stepping` module). It holds its children (problems run at each of its
steps); what its expressions read of them and of the problems its loop body runs, and what a reverting
one put back that its answer reads, are checked by the `checks` module. The queries of its record a
refusal spells (`_queries`) are here."""

import sys
import threading
import warnings
import weakref
from collections.abc import Mapping

import attrs
import numpy as np
import pandas as pd
import scipy.optimize as sciopt
from greenlet import GreenletExit

from engforge import configuration
from engforge.expressions import BY
from engforge.problem import checks, compiled, drivers, kernel, settle, stepping
from engforge.problem.checks import _check_name, _marching_around
from engforge.problem.compiled import (
    _declared_bounds,
    _is_value_of,
    Layout,
    LiftRef,
)
from engforge.problem.options import (
    asked,
    IllegalArgument,
    on_fail_flags,
    OPTIONS,
    read_names,
    ROOT_OPTIONS,
    split_options,
    unknown_keyword,
    verb_inputs,
)
from engforge.problem.scope import Scope
from engforge.problem.stepping import _left_open_around, _Next, _paused_at_step, _with_frame
from engforge.problem.graph import graph
from engforge.results import record_rows, Record
from engforge.selection import matcher, names
from engforge.trace import check_given


#: a system class -> the names of its fields and slots (`Problem._own`; fixed when it is made)
_INPUT_NAMES = weakref.WeakKeyDictionary()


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
    - ``while p.next():`` in that block steps it (`next`): the loop body runs at each of its steps,
      with the problem open at the step's state. A problem the body runs is a result of the step,
      read by the problem's expressions by its name (``name=``). Stopping early is `stop`; leaving
      the loop while the problem is at a step (``break``, ``return``) is an error.

    A problem holds what it was built with: its inputs are checked then, and it keeps its own copy
    of them. It can be run again: each run opens and closes on the system as it is then, and has
    its own `Result`. A problem that is built and dropped without running warns.
    """

    result = None  # the Result of its last run (of the run in progress while it is open)
    # how its results are named under the cases of the problem whose step runs it (``name=``): read
    # by that problem's expressions
    name = None
    _open = None  # its root context, while it is open
    _built_open = False  # it was built while a problem was open
    _parent = None  # the problem it is a child of (it runs this one at each of its steps)
    _running = False  # a call is opening it (a child's own `with` block only declares)
    _outcome = None  # how its last run ended: "ran", "failed", "left" or "stopped"
    _points_ran = False  # the last pass of its points went through to the end
    _stepping = None  # its loop (`_Stepping`), from the first `next` until its block ends
    _step_of = None  # the run paused at a step whose loop body opened it (it is that step's result)
    _refused_step = False  # its first step was refused (`_check_opener`): its block's end runs nothing
    _opener = None  # while it is open: (the frame of the with that opened it, the thread, its line)
    _built_at_step = False
    _used = True  # until it is built: a problem that could not be built has nothing to warn of
    _lifting = ()  # a lifted child's LiftRefs while its parent's step runs it (applied as it opens)
    _watched = None  # the run whose step runs it now: it watches what this one's run puts back
    _matrix = None  # the input matrix of the call that runs it now (None: the one it was built with)

    def __init__(self, system, verb, inputs=None, given=None, *, args=None):
        """
        :param verb: ``eval``, ``solve``, ``search`` or ``simulate``
        :param inputs: the input matrix as a dict, ``{field: value | [values]}``, or the rows of
            inputs, a list of such dicts (crossed innermost with the matrix of the keywords)
        :param given: the verb's keywords: its options and its inputs (`split_options`)
        :param args: what a simulate takes positionally (``dt``, ``duration``)
        """
        options, merged = split_options(system, verb, given or {})
        read_names(options)
        asked(options)  # (what tags= cannot be is refused here)
        rows = None
        if isinstance(inputs, (list, tuple)):
            if not all(isinstance(row, Mapping) for row in inputs):
                raise IllegalArgument(
                    f"inputs={inputs!r}: the rows of inputs are dicts, one value each: "
                    "inputs=[{'x': 1.0}, {'x': 2.0, 'y': 3.0}]"
                )
            rows = list(inputs)
        elif inputs is not None:
            if not isinstance(inputs, Mapping):
                raise IllegalArgument(
                    f"inputs={inputs!r}: the input matrix is a dict ({{field: value | [values]}}), or "
                    "the rows a list of dicts"
                )
            merged = {**inputs, **merged}
        own = verb_inputs(system)
        for row in [merged] + (rows or []):
            for key in row:
                if key in OPTIONS and key not in own:
                    raise IllegalArgument(
                        f"inputs: {key} is an option of {verb}: give it to the verb "
                        f"({type(system).__name__}.{verb}({key}=...))"
                    )
                if not ("." in key or "," in key or key in own):
                    raise unknown_keyword(system, verb, key)
        revert = options.pop("revert", verb in ("eval", "simulate"))
        if not isinstance(revert, (bool, np.bool_)):
            raise IllegalArgument(f"revert={revert!r}: True (put back what the run changed) or False (keep it)")
        name = options.pop("name", None)
        lift = options.pop("lift", None)
        after = options.pop("after", None)
        on_fail_flags(options.get("on_fail"))  # (a value it does not take is refused here)
        options.setdefault("on_fail", None)
        root = {}
        if "config" in options or verb == "search":
            from engforge.run_config import RunConfig

            cfg = RunConfig.from_dict(options.get("config"))
            if verb == "search":
                cfg = attrs.evolve(cfg, method="differential_evolution")
            options["config"] = cfg
        if verb == "simulate":
            args = dict(args or {})
            args["max_dt"] = options.pop("max_dt", None)
            args["integrator"] = options.pop("integrator", None)
            drivers.check_march(args)  # (dt, the duration, max_dt and the stepper, refused as built)
            root["integrate"] = True
        if name is not None:
            _check_name(system, name)
        self.name = name
        self.system = system
        self.verb = verb
        merged.update(options)
        self._given = _own_copy(merged)
        self._sequence = [_own_copy(row) for row in rows] if rows is not None else None
        self._revert = revert
        self._after = _check_after(self, after) if after is not None else None
        # the unknown paths this problem's enclosing solve drives (as a child with lift=);
        # the LiftRefs it builds from them are kept on the child and collected by the parent's
        # all_problem_vars from `_children` at compile — there is no separate registry
        self._lift = list(names(lift)) if lift else None
        self._lift_refs = []  # the LiftRefs this problem (as a lifted child) applies before it runs
        self._args = args or {}
        self._root = root
        self._check_inputs(self._inputs_of(self._given))  # a misspelt input fails here
        if verb == "simulate":
            drivers.check_states(self)  # (a march with nothing to integrate)
        checks._check_expressions(self)  # and an expression that cannot be read
        self._children = []  # the problems it runs at each of its steps (`pb.<verb>(...)`)
        checks._check_dt(self)  # (dt="adaptive": no code at its output times, of what it holds or its inputs put in)
        self._built_open = bool(graph.open_problems)
        # built at a step of a problem whose points run (a loop body, step code)
        self._built_at_step = self._built_open and graph.open_problems[-1]._at_points
        self._used = False

    def __repr__(self):
        state = "open" if self._is_open else self._outcome or "not run"
        return f"<{self.verb} problem of {self.system.identity}: {state}>"

    def _own(self) -> frozenset:
        """the names of the system's fields and slots: such a name is an input"""
        return verb_inputs(self.system)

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
    def eval(self, *args, **kwargs) -> "Problem":
        """attach a child: an `eval` of this problem's system (its keywords are the system's
        verb's), run at each step of this problem from the step's state; ``name=`` names its
        results under this problem's cases"""
        return self._attach(self.system.eval(*args, **kwargs))

    def solve(self, *args, **kwargs) -> "Problem":
        """attach a child `solve` (see `eval`)"""
        return self._attach(self.system.solve(*args, **kwargs))

    def search(self, *args, **kwargs) -> "Problem":
        """attach a child `search` (see `eval`)"""
        return self._attach(self.system.search(*args, **kwargs))

    def simulate(self, *args, **kwargs) -> "Problem":
        """attach a child `simulate` (see `eval`): it starts at the time its system reads at the
        step (the running clock of a transient around it)"""
        return self._attach(self.system.simulate(*args, **kwargs))

    def _attach(self, child):
        if self._open is not None and self._open._at_points:
            child._used = True  # (refused, not dropped unused)
            raise IllegalArgument(
                f"{self!r} is running its points: a child is laid out before they run (in the "
                f"block of a `with`), and a problem its loop body runs is called there, named: "
                f"system.{child.verb}(..., name=...)()"
            )
        try:
            checks._check_dt(self, child=child)  # (dt="adaptive": no child at its output times)
        except IllegalArgument:
            child._used = True  # (refused, not dropped unused)
            raise
        taken = {c.name for c in self._children}
        if child.name is None:  # (a name by default: one no child has, given or by default)
            n = len(self._children)
            while f"{child.verb}{n}" in taken:
                n += 1
            child.name, child._named_by_default = f"{child.verb}{n}", True
        elif child.name in taken and any(
            c.name == child.name and c.__dict__.get("_named_by_default") for c in self._children
        ):
            child._used = True  # (refused, not dropped unused)
            raise IllegalArgument(
                f"name={child.name!r} is the name a child laid out before it was given by default: two "
                f"children of one name are read together ({child.name}.q reads both); name both"
            )
        child._used, child._parent = True, self  # its parent runs it
        self._children.append(child)
        # a child's lift= unknowns become this (parent) problem's unknowns — one LiftRef per
        # child, so the same field lifted by several children is several unknowns of the outer solve;
        # each is applied to the field just before its child runs (`_step`)
        if child._lift:
            asks = asked(child._given)
            for path in child._lift:
                target = graph.locate(child.system, path)
                lr = LiftRef(target, id(child), bounds=_declared_bounds(child.system, path, asks))
                child._lift_refs.append(lr)
        return child

    @property
    def _is_open(self) -> bool:
        """open while its root context is: a problem around it that closed first closed it too"""
        return self._open is not None and self._open in graph.open_problems

    @staticmethod
    def _inputs_of(given: dict) -> dict:
        return {k: v for k, v in given.items() if k not in ROOT_OPTIONS}

    def _check_inputs(self, inputs: dict, sequence=None):
        """the keys and values of an input matrix and of the rows of inputs, against the system's
        fields and slots; a `Trace` (a value over time) is a simulate's, given to a number field"""
        system = self.system
        rows = sequence if sequence is not None else self._sequence or ()
        check_given(system, self.verb, inputs, rows)
        for at, row in enumerate(rows):
            for key, value in row.items():
                addty = system._validate_input_key(key)
                if not system._test_input_value(value, addty):
                    raise IllegalArgument(
                        f"the rows of inputs, row {at}: {system._refused_value(key, value, addty)}"
                    )
        system.parse_run_kwargs(**inputs)

    def _call_inputs(self, changed: dict) -> dict:
        """the input matrix of a call: the problem's, with the call's keywords replacing what they
        name. The call's keywords are inputs: an option of the problem, an input a row of
        ``inputs=[...]`` sets, and a key that names part of a group the problem was built with are
        refused."""
        from engforge.inputs import split_group_key

        system, own = self.system, self._own()
        for name in changed:
            if name in OPTIONS and name not in own:
                raise IllegalArgument(
                    f"{name} is an option of the problem: give it to the verb that builds it "
                    f"({type(system).__name__}.{self.verb}({name}=...)); a call takes inputs only"
                )
            if not ("." in name or "," in name or name in own):
                raise unknown_keyword(system, self.verb, name)
        rows = {key for row in self._sequence or () for key in row}
        clash = sorted(rows.intersection(m for key in changed for m in split_group_key(key)))
        if clash:
            raise IllegalArgument(
                f"{clash}: the problem's rows of inputs set them, so a call cannot replace them"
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
        parent = self._parent
        if (
            parent is not None
            and not self._running
            and self._watched is None
            and parent._is_open
            and not parent._open._at_points
        ):
            # (the fixes that work: where the parent's expressions read it by its name, only the
            # child run at each step gives them a value; else a warm start or a run of its own too)
            terms = getattr(parent._open.plan, "_child_terms", None) or {}
            if self.name is not None and any(matcher(n)(self.name) for n in terms):
                fixes = (
                    f"Lay it out without the call (proc.{self.verb}(..., name={self.name!r})): it runs at "
                    f"each step, where the expressions read it by its name"
                )
            else:
                fixes = (
                    f"Lay it out without the call (proc.{self.verb}(..., name=...)) to run it at each "
                    f"step; for a warm start (the steps begin from the state it ends at, and do not run "
                    f"it again), run it on the system in this block and keep it "
                    f"(system.{self.verb}(..., revert=False)()); to run it on its own, run it before the "
                    f"with block (system.{self.verb}(...)())"
                )
            raise IllegalArgument(
                f"{self!r} is laid out on {parent!r}: the parent runs it at each of its steps, read by "
                f"its name. {fixes}"
            )
        if self._is_open and self._stepping is not None:
            raise IllegalArgument(
                f"{self!r} is stepped in this block: a call would run its points again, from where "
                f"the loop left the system and without the loop body (its rows would hold the body's "
                f"last values). For another run, open it again (a new with block) once this one ends"
            )
        if self._is_open:
            return drivers._points(self, matrix)
        self._running, self._matrix = True, matrix
        try:
            with self:
                drivers._points(self, matrix)
        finally:
            self._running, self._matrix = False, None
        return self.result

    def __bool__(self):
        raise IllegalArgument(
            f"{self!r} has no truth value: it is stepped in its block, "
            f"with system.{self.verb}(...) as proc: while proc.next(): ..."
        )

    def __iter__(self):
        """``for i, state in proc:`` steps the problem in its block, as ``while proc.next():`` does:
        each step it hands over is ``(i, state)`` (`Step`)"""
        step = self.next()
        while step is not None:
            yield step
            step = self.next()

    @property
    def next(self) -> "_Next":
        """``proc.next()`` steps the problem in its own block (`_next`); ``proc.next`` itself has no
        truth value (``while proc.next:``, the call forgotten, would loop at the block's state)"""
        return _Next(self)

    def stop(self, revert=None, **other):
        """end the run, a full end (in the loop body): the body goes on to the end of
        this iteration and the step finishes. An eval ends with this point (the points done are
        kept); a simulate ends at this output time. A solve or a search at a candidate tries no more
        candidates: the next `next` is its answer step at the best point it tried (``proc.final``
        True), where the body runs once, and the answer, its row and the state it keeps are that
        point's, marked not converged (``success`` False, ``stopped`` True; a solve's failed answer
        is put back unless ``on_fail="keep"``; a search out of its budget keeps its best). At the answer step
        `stop` adds nothing (the run ends after it; points left of an input matrix are not run).
        `next` then gives None and the block ends with no error. A ``break`` after `stop` at a
        solve's candidate leaves the loop before its answer step: an error, as any loop left at a
        step.

        :param revert: what state the problem leaves when its block ends: None, as its own options
            say (``revert``, ``on_fail``); True, everything it changed goes back; False, the end it
            reached is kept (a solve's best point too). It is the one option: another keyword
            (``keep=``, ``on_fail=``) is refused, naming it"""
        if other:
            name, value = next(iter(other.items()))
            raise IllegalArgument(
                f"stop({name}={value!r}): stop takes one option, revert= (None, the default: as the "
                f"problem's own options say; True: everything it changed goes back; False: the end it "
                f"reached is kept)"
            )
        stepping = self._stepping
        if stepping is None or not stepping.paused:
            raise IllegalArgument(
                f"proc.stop() stops {self!r} at a step: call it in the body of while proc.next():"
            )
        if revert is not None and not isinstance(revert, (bool, np.bool_)):
            raise IllegalArgument(f"stop(revert={revert!r}): True, False or None (the problem's own)")
        if self.verb == "simulate" and revert is False:
            around = _marching_around(self.system, before=self._open)
            if around is not None:  # (kept, its march would go on at a standing clock)
                raise IllegalArgument(checks._two_clocks(self, around).replace("keeps its march (revert=False)", "would keep its march (stop(revert=False))", 1))
        stepping.stop(revert)

    @property
    def final(self) -> bool:
        """at a step of the loop (in its body): True where the problem records the step's state (an
        eval point, an output time, the answer of a solve or a search), False at a candidate a solve
        or a search tries and puts back. Refused outside a step."""
        stepping = self._stepping
        if stepping is None or not stepping.paused:
            raise IllegalArgument(
                f"proc.final is read at a step of {self!r}: in the body of while proc.next():"
            )
        return stepping.final

    def __enter__(self):
        """open the problem on the system as it is now: its root context takes the selection and
        brings the system up to date. The block that follows runs inside it. A child's block (one
        a verb on its parent attached) opens nothing: it declares what the child runs at each of
        its own steps (``with pb.solve(...) as fit: fit.simulate(...)``), and its parent runs it.

        Opened by the loop body of a problem paused at a step, it is a result of that step (named
        by ``name=``), watched as a child is (`_hand_to_step`). Opened by the block of a problem
        before that one's steps, putting back what it does, it is refused
        (`_refuse_before_the_steps`)."""
        if self._parent is not None and not self._running:
            return self
        if self._is_open:
            raise IllegalArgument(f"{self!r} cannot be opened again before it closes")
        self._used = True
        start = _start_of(self) if self._after is not None else None
        stale = _left_open_around()
        if stale is not None:  # (an earlier problem whose with's code returned with it open: put back here)
            error = IllegalArgument(
                f"{stepping._left_open(stale, 'whose code has returned with it still open')}; {self!r} was not "
                f"run. End the problem where its block ends: a class wrapping it returns "
                f"self.p.__exit__(*exc) from its own __exit__"
            )
            stepping._put_back_refused(stale, error)
            raise error
        # the record of every run: the outermost problem's, which every problem inside it adds to
        record = next((r._record for r in graph.open_problems if r._record is not None), None)
        if self._lift and self._parent is None:
            raise IllegalArgument(
                f"lift={self._lift!r}: a lifted unknown is solved by the problem a child is laid out "
                f"on, at each of its steps; {self!r} is not laid out (proc.{self.verb}(..., "
                f"lift=...) in the block of the solve or search that lifts it, before its steps)"
            )
        if self.verb == "simulate" and not self._revert:
            around = _marching_around(self.system)
            if around is not None:  # (a kept march at an output time of a march of the same states)
                raise IllegalArgument(checks._two_clocks(self, around))
        parent_run = self._parent._open if self._parent is not None else None
        if self._watched is None and parent_run is not None and parent_run._at_points:
            raise IllegalArgument(
                f"{self!r} is a child of {self._parent!r}, which runs it at each of its steps, this "
                f"one included: called here it would run twice. It runs at each step already, read by "
                f"its name; to run it from the loop body instead, do not lay it out: a problem not "
                f"laid out, system.{self.verb}(..., name=...)() in the loop body"
            )
        if self._watched is None:  # (not a child the step runs, nor a problem step code gave)
            at_step = _paused_at_step()
            if at_step is None:
                stepping._refuse_before_the_steps(self)
            else:
                stepped = getattr(at_step, "_problem", None)
                if self.name is not None and stepped is not None and _is_value_of(stepped.system, self.name):
                    raise IllegalArgument(
                        f"name={self.name!r} is a value of {type(stepped.system).__name__}, the system "
                        f"{stepped!r} steps: its expressions read {self.name}.<value> as that value, "
                        f"not as this problem's result. Name it apart from that system's values"
                    )
                self._step_of = self._watched = at_step  # (its run is handed over as it prepares)
                at_step._child_run = None
        # the with statement that opened it (`_check_opener`, at its first step): its block ends the
        # loop. Walking up from here, the frame whose current instruction enters a with block, past
        # any code between (a class wrapping the problem, a method or a decorator of that class):
        # (that frame, the thread, its line), the frame held while the problem is open (a frame that
        # has returned is not taken for another that has its address: `_left_open_around`)
        opener = _with_frame(sys._getframe(1))
        self._refused_step = False
        self._opener = (opener, threading.get_ident(), opener.f_lineno) if opener is not None else None
        del opener
        self._outcome = "failed"  # until the run ends well
        self.result = None  # this run's, once it has opened
        given = dict(self._given)
        if self.verb in ("solve", "search") and drivers.is_nested():
            # the enclosing solver differentiates through this answer, and scipy's default
            # tolerance stops an inner solve before a finite-difference step can move it
            from engforge.run_config import RunConfig

            cfg = RunConfig.from_dict(given.get("config"))
            if cfg.tol is None and cfg.method != "differential_evolution":
                given["config"] = attrs.evolve(cfg, tol=drivers.NESTED_SOLVE_TOL)
        for lr in self._lifting:  # lift: a lifted child's values, as its parent's step runs it
            lr.apply()
        # the line that opened it (its with, or the call that ran it): where its warnings are shown
        # when no user code is on the stack
        from engforge.access import _user_frame

        user = _user_frame(sys._getframe(1))
        place = (user.f_code.co_filename, user.f_lineno, user.f_globals) if user is not None else None
        del user
        try:
            root = Scope(
                self.system,
                given,
                verb=self.verb,
                root=True,
                revert=self._revert,
                points=(self._matrix or {}, self._sequence or ()),
                **self._root,
            )
            root._children = self._children  # (one list: a child attached in the block runs too)
            root._start = start  # (the end state of `after=`, written as it opens)
            root._problem = self  # (the problem it is the root of: checks the children step code gives)
            root._place = place
            root._record = record if record is not None else Record(self, record_rows())
            root.__enter__()
        except BaseException:
            self._opener = None  # (it did not open: its with's frame is not held)
            if self._step_of is not None:  # (it did not open: no result of the step)
                self._step_of = self._watched = None
            raise
        # the root took its options out of `given`: what is left is the input matrix
        self._open, self._inputs, self._stepped = root, given, False
        self.result = root.result
        self.result.name, self.result.verb = self.name, self.verb
        self.result._record, self.result._outermost = root._record, record is None
        if record is None:  # (the run outermost: its record, made as it opened, has its id)
            self.result.id = root._record.id
        return self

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
                # but a Jacobian promises to change nothing, so that settle is put back too. What
                # cannot be recorded cannot be put back: it raises
                self_.before = [(c, dict(c.__dict__)) for _, c in graph.walk(problem.system)]
                given = dict(problem._given)
                root = Scope(
                    problem.system,
                    given,
                    verb=problem.verb,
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
                        root._write_point(point)
                        settle._propagate_settled(root, root._changes)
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
                        graph.written(comp)  # (put back past the change hook: told to the graph)

            def __exit__(self_, exc_type, exc, tb):
                self_.root.__exit__(exc_type, exc, tb)
                self_._restore()  # put back the entry settle (a Jacobian changes nothing)
                return False  # an error inside is the caller's

        return _Alone()

    def _jacobian_on(self, root, of, wrt, step):
        """the Jacobian of `jacobian` on the open root `root`"""
        sesh = root.root
        system = self.system
        # (a steady solve's equation of a state with limits is named by its rate: the rate's response)
        rates = {name: getattr(ref.key, "rate", ref) for name, ref in sesh.problem_eq.items()}
        outputs = {**rates, **sesh.plan.problem_limits, **sesh.plan.problem_objs}
        unknowns = sesh.plan.Xref
        chosen = lambda given, default: list(default) if given is None else names(given)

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
        for name in chosen(wrt, unknowns):
            ref = located(name, unknowns)
            value = read(ref)
            if continuous(ref, name, value):
                ins[name] = ref
                x0.append(float(value))
            else:
                skipped["wrt"].append(name)  # a string, a component, None, a discrete int: not real
        outs, y0 = {}, []
        for name in chosen(of, outputs):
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
            with kernel.bring_to(root, x, layout, revert=True):
                return np.array([float(read(ref)) for ref in outs.values()], dtype=float)

        # inputs a signal (or a procedure) overwrites in the settle: nudging them does nothing, so
        # their column is silently zero -- note them rather than leave the zero unexplained. Each is
        # nudged on its own (a nudge of them all at once would hide one that copies another)
        driven = []
        names_in = list(ins)
        if len(x0):
            eps0 = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
            for i, ref in enumerate(ins.values()):
                probe = x0.copy()
                probe[i] = x0[i] + eps0[i]
                with kernel.bring_to(root, probe, layout, revert=True):
                    back = read(ref)
                    if isinstance(back, (int, float, np.floating)) and not isinstance(back, bool):
                        if abs(float(back) - probe[i]) > 1e-9 * max(1.0, abs(probe[i])):
                            driven.append(names_in[i])
        skipped["driven"] = driven

        if len(x0) and outs:
            eps = step if step is not None else np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
            J = np.asarray(sciopt.approx_fprime(x0, evaluate, eps), dtype=float).reshape(len(outs), len(x0))
        else:
            J = np.zeros((len(outs), len(x0)))
        frame = pd.DataFrame(J, index=list(outs), columns=list(ins))
        frame.attrs["skipped"] = skipped
        return frame

    @property
    def map(self):
        """the access map of the problem's system as its run reads it, as a networkx graph
        (`compiled.problem_map`): a node per getter, procedure, declaration and address, named by
        path; ``reads``, ``writes`` and ``feeds`` edges (what an address influences is what it
        reaches); the blocks of its pre pass (`block`, `loop` on its contexts) and the functions the
        rule cannot follow (`refused`). The problem itself does not run, and the system is left as
        it was (a run opened alone, as `jacobian`'s)."""
        with self._alone() as root:
            return compiled.problem_map(root)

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
        """close the problem. A block that ends while its loop has the problem at a step left the
        loop (``break``, ``return``, an error in the body): the step and the points go back, then
        everything the problem changed (whatever its ``revert``), and it has no answer; with no
        error in the block that is refused (IllegalArgument, naming `stop`), once all is back. A
        problem stopped (`stop`) at the step it is at ends after it first, as its next step would
        have (no error); a solve or a search stopped at a candidate, its answer step still to come,
        was left (refused, naming the answer step). Otherwise the points run unless a call or the
        loop ran them, the block raised or its first step was refused, and the root context keeps
        or puts back what changed since the
        problem opened. A problem opened by the loop body of another is then a result of that one's
        step (`_hand_to_step`)."""
        root = self._open
        stepping, self._stepping = self._stepping, None
        at_step, self._step_of = self._step_of, None
        if root is None:
            if at_step is not None:
                self._watched = None
            return False  # not open (closed already)
        ran, ends_with = False, None
        try:
            if stepping is not None and stepping.paused and stepping.stopping and not stepping.answer_due:
                try:
                    stepping.finish()  # (stopped, then the block ended: the run ends after that step)
                except BaseException as error:
                    if exc_type is None:
                        exc_type, exc_value, traceback = type(error), error, error.__traceback__
                        ends_with = error  # (no error left the block: this one is raised here)
            if stepping is not None and stepping.paused:
                left = None
                due = stepping.answer_due  # (stopped at a candidate: its answer step was to come)
                try:
                    stepping.leave()  # (GreenletExit at the step: the step and the points go back)
                except BaseException as failed:  # (putting them back failed: the run closes on it)
                    root.fail_revert = True
                    root.__exit__(type(failed), failed, failed.__traceback__)
                    raise
                finally:
                    self._outcome = "left" if exc_type is None else "failed"
                if exc_type is None and due:
                    left = IllegalArgument(
                        f"the loop stepping {self!r} was left after proc.stop(), before its answer "
                        f"step (a break, a return, an error caught in the block): a stopped "
                        f"{self.verb} tries no more candidates, and the next proc.next() is its answer "
                        f"step at the best point it tried (proc.final True), where the loop body runs "
                        f"once; then proc.next() gives None. Let the loop go on to it (no break after "
                        f"proc.stop()). The step and everything the problem changed went back, and it "
                        f"has no answer"
                    )
                elif exc_type is None:
                    left = IllegalArgument(
                        f"the loop stepping {self!r} was left while it was at a step (a break, "
                        f"a return, an error caught in the block): a loop runs until "
                        f"proc.next() gives None, or stops with proc.stop(). The step and "
                        f"everything the problem changed went back, and it has no answer"
                    )
                root.fail_revert = True  # (everything it changed goes back)
                if exc_type is None:
                    root.__exit__(GreenletExit, GreenletExit(), None)  # (left: said by `left`)
                    if left is not None:
                        raise left
                    return False
                return root.__exit__(exc_type, exc_value, traceback)
            if exc_type is None and not self._stepped and not self._refused_step:
                try:
                    if not self._is_open:
                        raise IllegalArgument(
                            f"{self!r} was closed by a problem around it that closed first: its "
                            "points did not run"
                        )
                    drivers._points(self)
                except BaseException as error:
                    if not root.__exit__(type(error), error, error.__traceback__):
                        raise
                    if self._stepped and self._points_ran:  # the root went on (on_fail)
                        self._outcome = "ran"
                    ran = True
                    return False
            handled = root.__exit__(exc_type, exc_value, traceback)
            if (exc_type is None or handled) and self._stepped and self._points_ran:
                # (stopped: `stop` ended it before its end, a candidate, a point or an output time
                # left; a stop at its last step ends nothing early)
                self._outcome = "stopped" if root._cut else "ran"
            ran = exc_type is None or bool(handled)
            if ends_with is not None and not handled:
                raise ends_with  # (the stopped run's end raised)
            return handled
        finally:
            self._open = None
            self._opener = None  # (closed: its with's frame is not held)
            # what it marched over time and put back (it, or a run inside it) is so for every
            # problem around it: what they read of it is a run's result (`_check_transient`). What a
            # run marched and kept is the state it ended at, until a problem around it puts it back
            put_back = set(root.__dict__.get("_marched_uids") or ())
            kept = set(root.__dict__.get("_kept_uids") or ())
            if self.verb == "simulate":
                kept.update(graph.uid(c) for _, c in graph.walk(self.system))
            reverted = bool(root.revert) or self._outcome in ("failed", "left")
            if self.result is not None:
                self.result.outcome = self._outcome
                self.result._put_back = reverted  # (what the refusal of a value over time names)
                self._into_record(root)
            if reverted:
                put_back |= kept
                kept = set()
            for around in graph.open_problems:
                if put_back:
                    around.__dict__.setdefault("_marched_uids", set()).update(put_back)
                if kept:
                    around.__dict__.setdefault("_kept_uids", set()).update(kept)
            if at_step is not None:
                self._watched = None
                if ran:
                    self._hand_to_step(at_step)

    def _into_record(self, root):
        """this run ended (`root`, its run): its cases go into the record of the problem run outermost,
        keyed by its label (its name, else its verb) and by the loops it ran inside, each open problem
        at the step it is at (`kernel._loops`). A run a refresh makes (the system brought up to date
        after a revert) is none of the runs; one a procedure makes as the system settles is replaced
        by those of a later settle pass of the same step"""
        record = root._record
        if record is None:
            return
        record.ended(root._problem_id, self._outcome)
        around = graph.open_problems[-1] if graph.open_problems else None
        if around is not None and around._refreshing:
            return
        settling = around._passes if around is not None and settle._running_procedures else None
        record.add(self.result, self.name or self.verb, kernel._loops(), root._problem_id, self._outcome, settling)

    def _hand_to_step(self, run):
        """this problem, opened by the loop body of `run` at its step, ran: it is a result of the
        step. Its Result goes under the step's case, whatever its system (read by the step's
        expressions by its name), and what its run put back is watched as a child's is
        (`kernel._after_child`)."""
        sesh = run.root
        if sesh not in graph.open_problems:
            return  # (closed under it)
        case = sesh._active_case
        if case is not None and all(r is not self.result for r in case.children):
            case.add_child(self.result, sesh._passes)
        kernel._after_child(run, self)

def _several_steps(problem) -> bool:
    """`problem` runs several steps (a solve's or a search's candidates, a march's output times, an
    eval of several points): what runs inside it is keyed by its step in the record"""
    if problem.verb != "eval":
        return True
    sizes = [len(v) for v in problem._inputs_of(problem._given).values() if isinstance(v, (list, tuple, np.ndarray))]
    return any(n > 1 for n in sizes) or len(problem._sequence or ()) > 1


def _points_of(problem) -> int:
    """how many points `problem` runs: its input matrix crossed with its rows of inputs, and each
    member of a collection its system goes through one at a time"""
    from engforge.inputs import count_points, is_group_key, split_group_key

    parsed = problem.system.parse_run_kwargs(**problem._inputs_of(problem._given))
    singles = {k: v for k, v in parsed.items() if not is_group_key(k)}
    groups = [(split_group_key(k), v) for k, v in parsed.items() if is_group_key(k)]
    total = count_points(singles, groups, problem._sequence)
    for comp in problem.system.iterable_components.values():
        total *= len(list(comp._item_gen()))
    return total


def _check_after(problem, after):
    """``after=``: a problem on the same system, not laid out on another, of one point (one end)"""
    if not isinstance(after, Problem):
        raise IllegalArgument(
            f"after={after!r}: the problem whose end state this one starts from, as a verb built it "
            f"(p1 = system.simulate(...); system.simulate(..., after=p1))"
        )
    if after.system is not problem.system:
        raise IllegalArgument(
            f"after={after!r}: it is a problem of {after.system.identity}; a problem starts from the "
            f"end state of a problem of its own system, {problem.system.identity}"
        )
    if after._parent is not None:
        raise IllegalArgument(
            f"after={after!r}: it is laid out on {after._parent!r}, which runs it at each of its "
            f"steps: it has no end of its own"
        )
    n = _points_of(after)
    if n > 1:
        raise IllegalArgument(
            f"after={after!r}: it runs {n} points, each with an end of its own: a problem starts "
            f"from the end of a problem of one point"
        )
    return after


def _start_of(problem) -> tuple:
    """``(end state, end time)`` of the problem `problem` starts after: it is run first when it has
    not run (a chain of them runs in order)"""
    after = problem._after
    if after.result is None and after._outcome is None:
        after()
    result = after.result
    if result is None or after._outcome not in ("ran", "stopped"):
        raise IllegalArgument(
            f"after={after!r}: its run did not end ({after._outcome}): it has no end state to start from"
        )
    if len(result.cases) != 1:
        raise IllegalArgument(
            f"after={after!r}: it ran {len(result.cases)} points, each with an end of its own: a "
            f"problem starts from the end of a problem of one point"
        )
    if result.end_state is None:
        raise IllegalArgument(
            f"after={after!r}: its point failed, so it has no end state to start from"
        )
    return result.end_state, result.end_time


def _bracket(position, keys) -> str:
    """a bracket of a position (or None) and keys: ``[-1, mid=-1]``, ``[mid=-1]``; none: nothing"""
    items = ([position] if position is not None else []) + list(keys)
    return f"[{', '.join(items)}]" if items else ""


def _record_keys(reader, label) -> list:
    """the keys a query of the runs labelled `label` names, read from the problem of the run `reader`
    at its step: each loop below that ran them at several of its steps, at its last (``mid=-1``)"""
    record = getattr(reader, "_record", None) if reader is not None else None
    if record is None:
        return []
    from engforge.results import Refused

    chain, spec, keys = kernel._loops(upto=reader), {}, []
    ops = graph.open_problems
    for root in ops[ops.index(reader) + 1 :] if reader in ops else ():
        # (a loop below the reader still running: its steps are not all in the record yet)
        problem = root._problem
        if problem is not None and _several_steps(problem):
            name = problem.name or problem.verb
            spec[name] = ("at", -1)
            keys.append(f"{name}=-1")
    for _ in range(8):
        try:
            record.select(label, spec, chain)
            break
        except Refused as refused:
            if refused.loop is None or any(name in spec for name in refused.loop):
                break
            for name in refused.loop:
                spec[name] = ("at", -1)
                keys.append(f"{name}=-1")
    return keys


def _runs_of(case) -> tuple:
    """``({path: how many}, {path: how many})``: the runs (simulates) of the step's `case` whose march
    was put back (by them, or by a problem they ran inside), and those that kept it, by their paths
    (``runs``, ``wrap.runs``), each with how many ran"""
    put_back, kept = {}, {}

    def walk(results, path, gone, depth):
        for r in results:
            name = getattr(r, "name", None) or getattr(r, "verb", None) or "problem"
            back = gone or getattr(r, "_put_back", None) is not False
            if getattr(r, "verb", None) == "simulate":
                into = put_back if back else kept
                into[f"{path}{name}"] = (into.get(f"{path}{name}") or 0) + len(r.cases)
            elif depth < 8:
                for c in r.cases:
                    walk(c.children, f"{path}{name}.", back, depth + 1)

    walk(getattr(case, "children", None) or (), "", False, 0)
    return put_back, kept


def _marches_of(case) -> dict:
    """``{path: the uids of what it marched}`` of the runs (simulates) of the step's `case`, by their
    paths (as `_runs_of` names them)"""
    out = {}

    def walk(results, path, depth):
        for r in results:
            name = getattr(r, "name", None) or getattr(r, "verb", None) or "problem"
            if getattr(r, "verb", None) == "simulate":
                system = getattr(r, "system", None)
                if system is not None:
                    out.setdefault(f"{path}{name}", set()).update(graph.uid(c) for _, c in graph.walk(system))
            elif depth < 8:
                for c in r.cases:
                    walk(c.children, f"{path}{name}.", depth + 1)

    walk(getattr(case, "children", None) or (), "", 0)
    return out


def _by_label(runs) -> dict:
    """``{label: how many}`` of runs given by their paths (``wrap.runs``: the label ``runs``)"""
    out = {}
    for path, n in runs.items():
        label = path.rpartition(".")[2]
        out[label] = None if n is None or out.get(label, 0) is None else out.get(label, 0) + n
    return out


def _laid_out_runs(children, gone=False, keys=()) -> dict:
    """``{label: the keys that reach them}`` of the simulates laid out under `children`, at any depth,
    whose march is put back before the problem around reads its answer (they revert, or a problem
    they are laid out under does): each problem on the way that runs several steps is a key, at its
    last (``mid=-1``)"""
    out = {}
    for c in children:
        back = gone or bool(c._revert)
        if c.verb == "simulate":
            if back:
                out.setdefault(c.name, list(keys))
        else:
            below = list(keys) + ([f"{c.name}=-1"] if _several_steps(c) else [])
            for label, k in _laid_out_runs(c._children, back, below).items():
                out.setdefault(label, k)
    return out


def _laid_out_marches(children, gone=False) -> dict:
    """``{label: the uids of what they march}`` of the simulates laid out under `children`, at any
    depth, whose march is put back before the problem around reads its answer (as `_laid_out_runs`)"""
    out = {}
    for c in children:
        back = gone or bool(c._revert)
        if c.verb == "simulate":
            if back:
                out.setdefault(c.name, set()).update(graph.uid(x) for _, x in graph.walk(c.system))
        else:
            for label, uids in _laid_out_marches(c._children, back).items():
                out.setdefault(label, set()).update(uids)
    return out


def _pattern_of(labels, others) -> str:
    """one pattern that matches the labels `labels` and none of `others` (the labels of the other runs
    of the step), else None"""
    prefix = labels[0]
    for p in labels[1:]:
        while not p.startswith(prefix):
            prefix = prefix[:-1]
    if not prefix or any(n and n.startswith(prefix) and n not in labels for n in others):
        return None
    return prefix + "*"


def _queries(counts, term, others=(), keys=None) -> str:
    """how the value `term` of the runs `counts` (label -> how many ran; None: not known before they
    run) is read from the record, each spelling one that runs as written (`keys`: label -> the keys
    that reach them from the step): of one run, its end value and its mean over its last ten rows; of
    several (of one label, or of labels one pattern matches), their end values summed or averaged,
    and the mean of their means over their last ten rows"""
    keys = keys or {}
    labels = list(counts)
    if not labels:
        return ""
    if len(labels) == 1:
        reads = labels[0]
        k = keys.get(reads, [])
        if counts[reads] == 1:
            return (
                f"{reads}.{term}{_bracket('-1', k)} (its end value), MEAN({reads}.{term}{_bracket('-10:', k)}) "
                f"(its mean over its last ten rows)"
            )
    else:
        reads = _pattern_of(labels, others)
        k = list(dict.fromkeys(x for label in labels for x in keys.get(label, [])))
        if reads is None:
            listed = ", ".join(f"{p}.{term}{_bracket('-1', keys.get(p, []))}" for p in labels)
            means = ", ".join(f"{p}.{term}{_bracket('-10:', keys.get(p, []))}" for p in labels)
            return (
                f"SUM({listed}) (their end values summed), MEAN({listed}), MEAN(MEAN({means}, {BY}=run)) "
                f"(each run's mean over its last ten rows, then their mean)"
            )
    return (
        f"SUM({reads}.{term}{_bracket('-1', k)}) (the end values of the runs, summed), "
        f"MEAN({reads}.{term}{_bracket('-1', k)}), MEAN(MEAN({reads}.{term}{_bracket('-10:', k)}, {BY}=run)) "
        f"(each run's mean over its last ten rows, then their mean)"
    )


