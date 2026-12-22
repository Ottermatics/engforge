"""The kernel of a run: the two primitives, and what a step does. `bring_to` writes an x through a
layout into a change log of its own and settles the system there (the one way an x reaches the model);
`_step` runs the step code, the children and the loop body at a step. A child's records are read when
it has run (`_after_child`), what a reverting child put back is watched where the answer reads it
(`_watch_after`) and stops the run when the answer is read (`_check_pending`). An input point is
written by `write_point`. Each is a function of the run, called through this module
(`kernel.bring_to(run, ...)`)."""

import inspect

from greenlet import getcurrent

from engforge import configuration
from engforge.problem import checks, compiled, settle
from engforge.problem.checks import _path_in, _states
from engforge.problem.compiled import _is_field
from engforge.problem.options import IllegalArgument
from engforge.problem.settle import _running_procedures
from engforge.problem.graph import graph
from engforge.system_reference import Ref


def _same_value(a, b) -> bool:
    """two inputs for one quantity agree (both NaN agree)"""
    try:
        return bool(a == b) or (a != a and b != b)
    except Exception:
        return a is b


def _record(run, name, entries):
    """add `entries` (address -> the name it was given by) to the record `name` of the run `run` (a
    root: `_wrote`, `_lost`); each time the record doubles, the entries of objects gone are dropped (a
    component made again at every step is a new address each time)"""
    if not entries:
        return
    record = run.__dict__.setdefault(name, {})
    record.update(entries)
    limits = run.__dict__.setdefault("_limits", {})
    if len(record) > limits.get(name, 64):
        for address in [a for a in record if graph.instance(a[0]) is None]:
            del record[address]
        limits[name] = 2 * max(32, len(record))


def _inputs_at_roots(run, point: dict) -> dict:
    """a value given for a signal's target is given for its source: they are one quantity.
    A field may be named by any path to it (a component held twice is recorded under its
    shortest one). Two values for one quantity raise, and so does a value for a field a signal
    writes from a property before every evaluation (it would be overwritten). The problem the
    point is one of keeps the fields its inputs were written to in its run's record (`_wrote`:
    the source and the field named, -> the name given), for the problem around it to watch
    where it puts its run back (`_watch_after`). A field only an input wrote, at the value it held,
    at every point, is kept apart (`_inputs_same`): put back, it loses nothing."""
    sesh = run.root
    refs, out, given = sesh.plan.all_comps_and_vars, {}, {}
    wrote = sesh.__dict__.setdefault("_wrote", {}) if sesh._problem is not None else None
    same = sesh.__dict__.setdefault("_inputs_same", set()) if wrote is not None else None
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
        root = sesh.plan._aliases.get(ref.address) if ref is not None else None
        if wrote is not None:
            for at in (root, ref):  # (its identity and private fields are no answer's input)
                if _is_field(at) and not at.key_override and at.key != "name" and not str(at.key).startswith("_"):
                    first = at.address not in wrote
                    wrote.setdefault(at.address, name)
                    if not _same_value(getattr(at.comp, at.key, None), val):
                        same.discard(at.address)
                    elif first:
                        same.add(at.address)
        for at in (ref, root):
            if at is not None and at.address in sesh.plan._bound:
                raise IllegalArgument(
                    f"{key} is written by signal {sesh.plan._bound[at.address]} from a property "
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


def bring_to(run, x, layout, kind=None, moved=None, *, revert=False):
    """the system at `x`, for a block: ``with bring_to(run, x, layout, "solver"):``. A log of its
    own is opened on the root, `x` is written to `layout`'s references (marked while mapping as
    `kind`'s writes: the solver's, the integrator's; None: unmarked) and the system is brought
    up to date until it settles (`_propagate_settled`; `moved`: the unknowns this x moved from
    where a solve started, for the check made once per unknown). The block reads and steps
    there (`_step`); leaving it closes the log: what it holds is put back (`revert`) or kept,
    handed to the log around it. The log is the block (`configuration.ChangeLog`); a write or
    a settle that fails closes it at once, as leaving the block would.

    The one way an x reaches the model: a solve's evaluations and its answer, the check of a
    failed attempt, each state of a march, a Jacobian's columns."""
    root = run.root
    entries = configuration.scope_open(root)
    entries.revert = revert
    try:
        if kind is None:
            layout.scatter(x)
        else:
            layout.scatter_as(x, kind, root.system)
        settle._propagate_settled(run, entries, moved)
    except BaseException:
        configuration.scope_close(entries, revert)
        raise
    return entries


def _step(run, final=False):
    """the step point: the step's state is settled and nothing has been read yet. The selected
    step code (`@Solver.procedure(mode="each")`, parents before children) runs, then the
    problem's children (`pb.<verb>(...)`), each from the state the step leaves; a problem that
    step code returns or yields runs there too, named by the procedure. Then, in a problem
    stepped by its loop (``while proc.next():``), the loop body runs: the problem pauses here
    until the loop asks for the next step; a problem the body runs is a result of the step
    (`Problem._hand_to_step`). A step is an eval point, each x a solve evaluates and its
    answer, each output time of a transient: never a settle pass, a rate evaluation or the
    refresh after a revert.

    What the step code and the children leave changed reaches what the signals and the pre
    procedures feed before the loop body runs, and what the body leaves changed before anything
    is read (`_settle_step`).

    :param final: the problem records the step's state (an eval point, an output time, the
        answer of a solve); else it is a candidate a solve tries and puts back
    :return: whether the step left a field changed
    """
    sesh = run.root
    # the body runs on the loop's own greenlet only (a call in the block of a `with` does not
    # pause), and the paused step keeps no reference to its loop
    loop = sesh._stepping() if sesh._stepping is not None else None
    # (a stopped solve's answer step pauses for the body too; not once its block ended the stopped
    # run: what is left of it runs without the body)
    paused = loop is not None and loop._runner is getcurrent() and not loop.finishing
    del loop
    if sesh._pending:
        sesh._pending.clear()  # (and its pending ones)
    sesh.__dict__.pop("_kept_by_name", None)  # (the problems of this step that keep: `_after_child`)
    if not (sesh.plan._each_procedures or sesh._children or paused):
        return False
    entries = configuration.scope_open(sesh)
    try:
        for name, fn in list(sesh.plan._each_procedures.items()):
            key = (id(fn.__self__), name.rsplit(".", 1)[-1])
            if key in _running_procedures:
                raise IllegalArgument(
                    f"step code {name} started a problem that runs {name} again; tag it "
                    f"@Solver.procedure(mode='each', combos=...) with a combo the inner problem "
                    f"does not select"
                )
            _running_procedures.add(key)
            # (mapping: what the step code writes, and the problems it gives, are its)
            mark = (
                graph.push_mark("each", name.rsplit(".", 1)[-1], fn.__self__)
                if graph.observing
                else None
            )
            try:
                _run_given(run, name, fn())
            finally:
                _running_procedures.discard(key)
                if mark is not None:
                    graph.pop_mark(mark)
        for child in sesh._children:
            mark = graph.push_mark("child", child.name, child.system) if graph.observing else None
            # lift: the child sets the fields to its lifted values as it opens (they are its
            # run's input)
            child._lifting = child._lift_refs
            child._watched = sesh  # (what its run puts back, this step watches)
            sesh._child_run = None  # (handed over by the child's run as it prepares its records)
            try:
                child()
                _after_child(run, child)
            finally:
                child._lifting = ()
                child._watched = None
                if mark is not None:
                    graph.pop_mark(mark)
        wrote = settle._settle_step(run, entries)
    finally:
        configuration.scope_close(entries)  # kept: the enclosing log's
    if paused:
        body = configuration.scope_open(sesh)
        sesh._paused = body  # (the loop body writes in it)
        owner = sesh._problem
        # a solve's or a search's body: what it writes is noted whatever the value (the change log
        # holds a write only where the value changed), for `_check_body_writes`
        watched = owner is not None and owner.verb in ("solve", "search")
        handed = (final, sesh._step_no, _state_at(sesh))  # (what the loop hands over: `Step`)
        try:
            # (mapping: what the loop body writes and reads is its, on the loop's greenlet)
            mark = graph.push_mark("body", None, sesh.system) if graph.observing else None
            if watched:
                sesh._assigned = set()
                configuration._assigning += 1
            try:
                getcurrent().parent.switch(handed)  # the loop body runs; the next step resumes here
            finally:
                if mark is not None:
                    graph.pop_mark(mark)
                if watched:
                    configuration._assigning -= 1
                    assigned = sesh.__dict__.pop("_assigned", None) or set()
            # (what the body wrote: its log, and what it assigned at the value a field held, before
            # what that feeds is brought up to date)
            done = set(body) | assigned if watched else None
            wrote = settle._settle_step(run, body) or wrote
            if watched:
                _check_body_writes(sesh, done)
        finally:
            configuration.scope_close(body)  # kept: the enclosing log's
    return wrote


def _begin_step(run):
    """a step of the run begins: numbered from 0 in its run, and open (`_at_step`) until `_end_step`,
    from its write and its settle to its row: an eval point, each candidate a solve or a search
    evaluates and its answer, each output time of a march. What runs inside it is keyed by it in the
    record (`_loops`)"""
    sesh = run.root
    sesh._step_no = 0 if sesh._step_no is None else sesh._step_no + 1
    sesh._at_step = True
    record, problem = sesh._record, sesh._problem
    if record is not None and problem is not None:
        record.stepped(sesh._problem_id, problem.name or problem.verb, sesh._step_no)


def _end_step(run):
    """the step of the run ends: what runs before the next one begins is between steps"""
    run.root._at_step = False


def _loops(upto=None) -> tuple:
    """the loops a run inside the open problems runs inside: ``(run, name, step)`` of each open problem
    (its run, its name or else its verb, the step it is at, None between steps), outermost first, up to
    the root `upto` (included)"""
    out = []
    for root in graph.open_problems:
        problem = root._problem
        if problem is not None:
            out.append((root._problem_id, problem.name or problem.verb, root._step_no if root._at_step else None))
        if root is upto:
            break
    return tuple(out)


def _state_at(sesh):
    """the state of the step the loop hands over, read-only: the point's inputs, the unknowns at the
    step (a solve, a search; one its object holds no value for yet is left out) and the time (a
    march)"""
    from types import MappingProxyType

    state = dict((sesh._active_case.inputs if sesh._active_case is not None else None) or {})
    if sesh.verb in ("solve", "search"):
        for name, ref in (getattr(sesh.plan, "Xref", None) or {}).items():
            try:
                state[name] = ref.value()
            except AttributeError:
                continue  # (no value yet)
    if sesh.verb == "simulate":
        state["time"] = sesh._time
    return MappingProxyType(state)


def _after_child(run, child):
    """after a child of the step ran: what its run put back is watched (`_watch_after`). Where a
    step of the problem around watches this run (it runs this problem as a child:
    `Problem._watched`), what the child kept is the step's own and goes, with what it put back,
    to this run's record for that step (`_wrote`, `_lost`), and so does whether it marched
    (`_marched`). The child's records are its run's, handed to this run as they were prepared;
    a child whose run made none (it failed before its points and went on) has none."""
    sesh = run.root
    child_run, sesh._child_run = sesh._child_run, None
    checks._check_read_by(child, run, child_run)  # (what the step reads of it, by its name)
    if child_run is None:
        return
    _watch_after(run, child, child_run)
    if not child._revert:  # (it keeps what it did: what it wrote is the step's now)
        wrote = set(child_run._wrote or ())
        assigned = sesh.__dict__.get("_assigned")
        if assigned is not None:  # (in the loop body: a write, whatever its value)
            assigned.update(wrote)
        if child.name:  # (problems of one name, each keeping what it did: `_check_kept_names`)
            changed = frozenset(wrote | _kept_states(child, child_run))
            sesh.__dict__.setdefault("_kept_by_name", {}).setdefault(child.name, []).append(changed)
    owner = sesh._problem
    if owner is not None and owner._watched is not None:
        if not child._revert:
            _record(sesh, "_wrote", child_run._wrote)
            if sesh.__dict__.get("_inputs_same"):  # (written by a problem inside it too: not an input's alone)
                sesh._inputs_same.difference_update(child_run._wrote or ())
        _record(sesh, "_lost", child_run._lost)
        sesh._marched = sesh._marched or child_run._marched


def _watch_after(run, child, child_run):
    """after a child of the step ran (attached, or given by the step code): each field its run
    put back an input to (its run's `_lost`: the field it or a problem in it was given, at its
    source where that is a signal's target, by its own signals; the unknowns it solved; all of
    them where it reverts, only its own reverting problems' where it keeps) that is not this
    problem's own nor written by the step is discarded. Where this problem's answer reads it
    (the rows of its readers reach it, `checks._watch`), it is pending: when the problem reads
    its answer it stops the run unless the step has written the field by then
    (`_check_pending`). Where the map cannot follow a reader's row, whether it reads the field
    cannot be known: it is pending too, and the stop asks what the reader reads (``reads=``). A
    simulate that puts its run back, run at an output time of a march, is a look ahead: what it is
    given is its own, as its run is, and the march goes on at its own values."""
    sesh = run.root
    owner, lost = sesh._problem, child_run._lost
    if owner is None or not lost:
        return
    if owner.verb == "simulate" and child.verb == "simulate" and child._revert:
        return  # (a look ahead: its inputs are its own)
    # (an integrator's state moves only in a march: the child's run, or this problem's)
    watch = checks._watch(owner, sesh, marched=child_run._marched or owner.verb == "simulate")
    if watch is None:
        return  # (the problem reads no answer)
    reads, unknown = watch
    own = sesh._own or ()
    written = {key for log in (sesh._logs or ()) for key in log}
    for address, path in lost.items():
        if address in own or address in written:
            continue
        if unknown is not None:  # (whether it is read cannot be known: it stops unless written)
            sesh._pending.setdefault(address, checks._unfollowed_message(owner, child, path, *unknown[:2]))
            continue
        reader = reads.get(address)
        if reader is not None:
            sesh._pending.setdefault(address, checks._trap_message(owner, child, path, reader))


def _kept_states(child, child_run) -> set:
    """the states a problem that keeps what it did left marched: its own system's, where it is a
    simulate, and those of what a run inside it marched and kept (`_kept_uids`)"""
    uids = set(child_run.__dict__.get("_kept_uids") or ())
    if child.verb == "simulate":
        uids.update(graph.uid(c) for _, c in graph.walk(child.system))
    if not uids:
        return set()
    return {a for a in _states(child.system) if a[0] in uids}


def _check_body_writes(sesh, done):
    """after the loop body of a solve or a search at a step: the fields its answer reads that the
    body wrote (`done`: what its log holds, and what it assigned at the value a field held, itself
    or through a problem that keeps) are the same at every step. A field the body writes at some
    steps only (``if proc.final: s.total = ...``) holds, at the others, the value the step started
    from: the solve would compare those. Refused at the first step that differs from the first."""
    owner = sesh._problem
    if owner is None or owner.verb not in ("solve", "search"):
        return
    watch = checks._watch(owner, sesh)
    if watch is None:
        return
    reads = watch[0]
    mine = frozenset(a for a in done if a in reads)
    first = sesh.__dict__.get("_body_reads")
    if first is None:
        sesh._body_reads = mine
        return
    if mine == first:
        return
    some = sorted(_path_in(sesh.system, a) for a in first ^ mine)
    label = reads[next(iter(first ^ mine))]
    raise IllegalArgument(
        f"the loop body of {owner!r} wrote {', '.join(some)} at some steps and not at others: "
        f"{label} reads it, so at the steps the body did not write it, it read the value the step "
        f"started from, and the {owner.verb} compares those. Write it at every step (not only where "
        f"proc.final is True)"
    )


def _check_kept_names(run):
    """the problem reads its answer: a value that two or more problems of one name at this step
    changed, each keeping what it did, is refused where it is read plainly
    (`checks._check_kept_names`)"""
    sesh = run.root
    kept = sesh.__dict__.get("_kept_by_name")
    owner = sesh._problem
    if owner is not None and kept and any(len(each) > 1 for each in kept.values()):
        checks._check_kept_names(owner, sesh, kept)


def _check_transient(run):
    """the problem reads its answer: a value over time that a run of its steps marched and put back
    is refused (`checks._check_transient`)"""
    sesh = run.root
    owner = sesh._problem
    if owner is not None and sesh.__dict__.get("_marched_uids"):
        checks._check_transient(owner, sesh)


def _check_pending(run):
    """the problem reads its answer: a field pending since a child of this step put it back
    (`_watch_after`) stops the run, unless the step wrote it since (its open logs hold it: its
    code, the loop body, a child that keeps)"""
    sesh = run.root
    if not sesh._pending:
        return
    written = {key for log in (sesh._logs or ()) for key in log}
    for address, stop in sesh._pending.items():
        if address not in written:
            raise IllegalArgument(stop)


def _run_given(run, name, given):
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
            sent = _run_child(run, name, problem)
    problems = list(given) if isinstance(given, (list, tuple)) else [given]
    for at, problem in enumerate(problems):
        try:
            _run_child(run, name, problem)
        except BaseException:
            # (the step stops here: the problems given with it are not run, and do not warn that
            # they were never run, after the error that says why)
            for rest in problems[at + 1 :]:
                if hasattr(rest, "_used"):
                    rest._used = True
            raise


def _run_child(run, name, problem):
    """run a problem the step code `name` gave: its Result is a child of the step's case,
    whatever system it is on (one this problem does not hold too)"""
    # (here, not at the top: problem.py imports this module)
    from engforge.problem.problem import Problem

    if not isinstance(problem, Problem):
        raise IllegalArgument(
            f"step code {name} gave {problem!r}: it returns or yields problems (a verb's: "
            f"`self.simulate(...)`), or nothing"
        )
    if problem.name is None:
        problem.name = name
    problem._watched = run.root  # (as an attached child's: what its run puts back, this step watches)
    run.root._child_run = None  # (handed over by its run as it prepares its records)
    try:
        result = problem()
    finally:
        problem._watched = None
    _after_child(run, problem)
    sesh = run.root
    case = sesh._active_case
    if case is not None and all(r is not result for r in case.children):
        case.add_child(result, sesh._passes)
    return result


def write_point(run, point: dict, scope="state"):
    """write an input point onto the system. Components go in first, outermost slot first,
    and the references are rebuilt after each one, so a value given for a field of a component
    of the same point lands on that component. A key nothing answers to is warned about."""
    sesh = run.root
    mark = graph.push_mark("point", None, sesh.system) if graph.observing else None
    try:
        compiled.compile(sesh)  # e.g. the active item of a collection moved since the last point
        rest = dict(point)
        while rest:
            comps = sesh.plan.all_comps
            slots = [k for k in rest if not isinstance(k, Ref) and k in comps]
            if not slots:
                break
            key = min(slots, key=lambda k: k.count("."))
            if sesh._problem is not None and isinstance(getattr(comps[key], "address", None), tuple):
                sesh.__dict__.setdefault("_wrote", {}).setdefault(comps[key].address, key)
            comps[key].set_value(rest.pop(key))
            compiled.compile(sesh)
        if rest:
            rest = _inputs_at_roots(sesh, rest)
            Ref.refset_input(sesh.plan.all_comps_and_vars, rest, fail=False, scope=scope)
            compiled.compile(sesh)
    finally:
        if mark is not None:
            graph.pop_mark(mark)
