"""One pass of a problem's signals and procedures, and the settle rule. A pass brings the system up to
date with its inputs (`propagate`): the pre signals and the pre procedures in the order the build laid out
from their rows (`compiled._lay_out_pre_pass`: each after what feeds it, ties as declared), or in the
declared order (the signals, then the procedures, parents before children) where a row is not known.
The settle iterates a loop's members alone until a round of them changes nothing, or (``settle_tol=``)
until every change is within the tolerance (`_settle_loop`), then checks with one more pass in the
declared order (`_another_pass`): a change there repeats passes in that order, and names the row at
fault where the pass was laid out in blocks (`_row_at_fault`). A value that turns
infinite or NaN stops the run, and so does the cap. A pass with no pre signal and no pre procedure is
not checked. The post phase runs once per state (`post_execute`). Each is a function of the run, called
through this module (`settle.propagate(run)`)."""

import itertools

import attrs
import numpy as np

from engforge import configuration
from engforge.problem import compiled
from engforge.problem.compiled import _is_field, _leaves
from engforge.problem.options import IllegalArgument, log
from engforge.problem.graph import TIME_KEY, graph, members_of


# (id(component), method name) of the procedures executing right now: a procedure that starts a
# nested problem which selects it again would recurse without end
_running_procedures = set()


#: a problem asks for this many passes of its signals and procedures at most before it warns that a
#: second pass changed something (a read-ahead, or a coupled loop)
MAX_PASSES = 10


#: a coupled loop (signals and procedures feeding each other to a fixed point) is iterated up to this
#: many rounds of its members, and passes are repeated up to this many times, before the problem
#: gives up: until a round (a pass) changes nothing, or (``settle_tol=``) until every change of it is
#: within the tolerance
SETTLE_PASSES = 25000


def _row_at_fault(run, entries, changes) -> str:
    """the warning when the check (a pass in the declared order) changed what a pass laid out in
    blocks left: a row is wrong. It names each field that moved and the contexts whose rows say they
    write it, the statements (``reads=`` / ``writes=``) on their rows and those of the pass's
    procedures that state what they write, and how to find the read or write a row misses"""
    contexts = run.root.plan._pre_pass.contexts
    amap = compiled.arrangement_map(run.root.system, run.root.plan)
    rows = [compiled._row_of_step(step, obj, name, amap) for _, obj, name, step in contexts]
    moved, writers = [], []
    for key, _was, _now in changes[:6]:
        g = graph._gids.get(key)
        who = [c for c, row in zip(contexts, rows) if row is not None and g in row[1]]
        moved.append(f"{_label(entries, key)} ({', '.join(c[0] for c in who) if who else 'no row writes it'})")
        writers += [c for c in who if not any(c is w for w in writers)]
    stated, seen = [], set()
    for _, obj, name, step in writers:
        if not (step[0] == "signal" and compiled.declared_at_call(step[1])):  # (no class states it)
            stated += [s for s in _statements(obj, name, seen) if s not in stated]
    for _, obj, name, _ in contexts:  # (a procedure may write what a writer reads)
        if name in graph.schema(type(obj)).procedures:
            stated += [s for s in _statements(obj, name, seen) if "writes=" in s and s not in stated]
    return (
        f"a row is wrong: a pass laid out in blocks from the rows left {'; '.join(moved)} unsettled "
        f"(the check, one more pass in the declared order, changed them). A context whose result "
        f"moved reads what its row does not say, a context run after it writes what it reads without "
        f"its row saying so, a context writes a field another context writes, past its row, or it "
        f"does not give the same result from the same inputs"
        + (f"; stated on these rows: {', '.join(stated[:6])}" if stated else "")
        + ". Passes are repeated in the declared order until nothing changes. engforge.mapping() "
        "names a read or write outside a row (tally.disagreements())." + _kept_time_moved(entries)
    )


def _statements(obj, name, seen) -> list:
    """the statements (``reads=`` / ``writes=``) on the row of the context `name` of `obj` and on the
    rows of the properties it reads, through each, on the live objects (a slot's held subclass has
    its own getters): ``Class.name (reads=[...]; file:line)``"""
    from engforge import access

    cls = type(obj)
    if (cls, name) in seen:
        return []
    seen.add((cls, name))
    out = []
    sch = graph.schema(cls)
    if name not in sch.signals and name not in sch.solvers and name not in sch.integrators:
        _, fn, reads, writes = access._subject(cls, name)
        said = [f"reads={sorted(reads)!r}"] if reads is not None else []
        said += [f"writes={sorted(writes)!r}"] if writes is not None else []
        if said:
            out.append(f"{cls.__name__}.{name} ({', '.join(said)}; {access._def_where(fn)})")
    r = access.row_of(cls, name)
    if isinstance(r, access.Refusal):
        return out
    for path in sorted(r.reads):
        for leaf, leaf_name, kind in access._resolve(obj, path.split("."), set()):
            if kind == "property":
                out += _statements(leaf, leaf_name, seen)
    return out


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


def _as_numbers(value):
    """`value` as an array of complex numbers, or None where it is no number (None, text, an
    object, an integer beyond a float)"""
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        out = np.asarray(value)
        if out.dtype.kind not in "biufc":
            return None
        return out.astype(complex)
    except (TypeError, ValueError, OverflowError):
        return None


def _numbers_of(was, now):
    """(before, after) as arrays of numbers of one shape, or None"""
    before, after = _as_numbers(was), _as_numbers(now)
    if before is None or after is None or before.shape != after.shape or before.size == 0:
        return None
    return before, after


def _non_finite(was, now) -> bool:
    """a number (or an array of numbers) that turned infinite or NaN as it changed"""
    pair = _numbers_of(was, now)
    return pair is not None and bool(np.any(np.isfinite(pair[0]) & ~np.isfinite(pair[1])))


def _finite_change(was, now) -> bool:
    """a number (or an array of numbers) that changed from finite values to finite values"""
    pair = _numbers_of(was, now)
    return pair is not None and bool(np.all(np.isfinite(pair[0])) and np.all(np.isfinite(pair[1])))


def _change(was, now):
    """how far a value moved in a pass, measured against ``max(1, |value|)`` (the largest over an
    array's elements); None where it is no number"""
    pair = _numbers_of(was, now)
    if pair is None:
        return None
    before, after = pair
    gap = np.abs(after - before) / np.maximum(1.0, np.abs(after))
    with np.errstate(invalid="ignore"):
        out = float(np.nanmax(gap)) if np.any(np.isfinite(gap)) else float("inf")
    return out


def _label(entries, key) -> str:
    """the name of the field the change log `entries` logs at `key`, for a message"""
    obj, name, _old = entries[key]
    return f"{getattr(obj, 'name', type(obj).__name__)}.{name}"


def _labels(entries, changes) -> list:
    """the names of the first fields of `changes` (by where `entries` logs them), for a message"""
    return [_label(entries, key) for key, _was, _now in changes[:6]]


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


def _left_changed(entries) -> bool:
    """a field the change log `entries` holds is at another value than its old one (the time
    aside): something was written and kept. A component put in a slot is another
    value unless it is one built again from the same inputs (`_unchanged`)"""
    return any(
        not _unchanged(old, getattr(obj, name, None))
        for key, (obj, name, old) in entries.items()
        if key[1] != TIME_KEY
    )


def _changed(entries) -> list:
    """the addresses of the fields the change log `entries` holds at another value than their old one
    (the time aside)"""
    return [
        key
        for key, (obj, name, old) in entries.items()
        if key[1] != TIME_KEY and not _unchanged(old, getattr(obj, name, None))
    ]


def _settle_step(run, entries) -> bool:
    """after the step code and the children, or after the loop body: when they left a field
    changed (the log `entries`), what it feeds is brought up to date in one pass (`_pass`). A
    problem run in that pass is not a child of the case: its children are those of the case's own
    pass and of the step. True when something was left changed."""
    if not _left_changed(entries):
        return False  # nothing written, or all of it put back (a child that reverts)
    sesh = run.root
    refreshing, sesh._refreshing = sesh._refreshing, True
    try:
        compiled.compile(sesh)
        _pass(run)
    finally:
        sesh._refreshing = refreshing
    return True


def propagate(run, settle=False, declared=False):
    """bring the system up to date with its inputs: rebuild the references if the structure
    changed, then one pass of the pre signals and the pre procedures (`_pass`, whose stop it
    returns)."""
    sesh = run.root
    compiled.compile(sesh)
    sesh._passes += 1
    return _pass(run, settle, declared)


def _pass(run, settle=False, declared=False):
    """one pass of the pre signals and the pre procedures. Laid out in blocks from their rows
    (`compiled._lay_out_pre_pass`), each context runs once in the blocks' order; with `settle`, a
    loop's members iterate to rest (`_settle_loop`) before the blocks after it run. In the declared
    order (the signals as declared, then the procedures, parents before children) where a row is
    not known, or when asked (`declared`). Returns "rebuilt" when a procedure changed the structure
    (the rest of the pass went on as declared), "within" when a loop stopped within ``settle_tol=``
    rather than at rest, else None."""
    sesh = run.root
    laid = sesh.plan._pre_pass
    if declared or laid.order is None:
        apply_pre_signals(sesh)
        run_procedures(sesh)
        return None
    done = set()  # the procedures run in this pass (a structure change: the rest goes on as declared)
    if not settle or not laid.loops:
        return "rebuilt" if _steps(run, laid.order, done) else None
    stop = None
    for block in laid.blocks:
        if block.loop:
            found = _settle_loop(run, block, done)
            if found == "rebuilt":
                return found
            stop = stop or found
        elif _steps(run, block.steps, done):
            return "rebuilt"
    return stop


def _steps(run, steps, done) -> bool:
    """run `steps` of a pass laid out in blocks, once each. When a procedure changes the structure,
    the rest of the pass goes on as declared (the pre signals again, then the procedures not run
    yet), as `run_procedures` does; True then."""
    sesh = run.root
    observing = graph.observing
    for step in steps:
        if step[0] == "signal":
            if observing:
                _signal(run, step[1], step[2])
            elif step[2] is not None:
                step[1].target.set_value(step[2].value())
            else:
                step[1].apply()
            continue
        _, name, fn = step
        done.add((id(fn.__self__), name.rsplit(".", 1)[-1]))
        _procedure(run, name, fn)
        if compiled.compile(sesh):
            apply_pre_signals(sesh)
            run_procedures(sesh, done=done)
            return True
    return False


def _loop_round(run, block, done) -> bool:
    """one round of a loop's members, in declared order (`_steps`)"""
    return _steps(run, block.steps, done)


def _settle_loop(run, block, done):
    """iterate a loop's members until a round of them changes nothing (compared bit-exact by
    `_unchanged`), or, with ``settle_tol=`` stated, until every change of a round is within it: the
    strict rule of the settle, on the fields the loop's members write. A member that turns infinite
    or NaN after changing as a finite number stops the run, and so does one that was a finite number
    when the rounds began and rests at infinity or NaN (it left its domain), and the cap
    (`SETTLE_PASSES` rounds), naming the values still moving. Returns None at rest, "within" within
    the tolerance, "rebuilt" when the structure changed (the rest of the pass went on as declared)."""
    fields = block.fields
    tol = getattr(run.root, "settle_tol", None)
    label = lambda i: f"{getattr(fields[i][0], 'name', type(fields[i][0]).__name__)}.{fields[i][1]}"
    numeric = set()  # the fields that changed as numbers (finite to finite) in these rounds
    changes, start = [], None
    for _ in range(SETTLE_PASSES + 1):
        before = [getattr(obj, name, None) for obj, name in fields]
        if start is None:
            start = before
        if _loop_round(run, block, done):
            return "rebuilt"
        changes = []
        for i, ((obj, name), was) in enumerate(zip(fields, before)):
            now = getattr(obj, name, None)
            if not _unchanged(was, now):
                changes.append((i, was, now))
        if not changes:
            # (a first change to inf or NaN is kept; one that then rests there, NaN in and NaN out,
            # has no fixed point where it began)
            gone = next((i for i, was in enumerate(start) if _non_finite(was, before[i])), None)
            if gone is not None:
                raise IllegalArgument(
                    f"signals and procedures do not settle: {label(gone)} went to an infinite or NaN "
                    f"value in the loop of {_members(block)} and rests there. A loop must come to "
                    f"rest at a fixed point (a value with no meaning in some state can be None "
                    f"there; a bound or a floor keeps a model off a branch with no physical meaning)."
                )
            return None  # at rest
        blew = next((i for i, was, now in changes if i in numeric and _non_finite(was, now)), None)
        numeric.update(i for i, was, now in changes if _finite_change(was, now))
        if blew is not None:
            raise IllegalArgument(
                f"signals and procedures do not settle: {label(blew)} went to an infinite or NaN "
                f"value as it changed in the loop of {_members(block)}. A loop must come to rest at "
                f"a fixed point (a value with no meaning in some state can be None there)."
            )
        if tol is not None and _within(changes, tol):
            return "within"
    moving = []
    for i, was, now in changes[:6]:
        gap = _change(was, now)
        moving.append(f"{label(i)} by up to {gap:.3g}" if gap is not None else label(i))
    raise IllegalArgument(
        f"signals and procedures do not settle: after {SETTLE_PASSES} rounds of the loop of "
        f"{_members(block)}, {', '.join(moving)} still change (relative to max(1, |value|)). A "
        f"procedure must give the same result when it runs again from the same inputs, and a loop "
        f"must come to rest at a fixed point; a loop that ends in round-off settles where the verb "
        f"states the change it accepts (settle_tol=)."
    )


def _members(block) -> str:
    """the names of a block's members, for a message"""
    out = []
    for step in block.steps:
        if step[0] == "signal":
            out.append(f"{type(step[1].system).__name__}.{step[1].signal.name}")
        else:
            out.append(f"{type(step[2].__self__).__name__}.{step[1].rsplit('.', 1)[-1]}")
    return ", ".join(out)


def _within(changes, tol) -> bool:
    """every change of `changes` (``(key, before, after)``) is a number's, within `tol` (`_change`)"""
    return all((gap := _change(was, now)) is not None and gap <= tol for _key, was, now in changes)


def _propagate_settled(run, entries, moved=None):
    """bring the system up to date and make sure nothing is left to move. `entries` is the open
    change log that holds what was written since the inputs changed.

    One pass is enough when it runs each context after what feeds it: the pass laid out in blocks
    from the rows does, a loop's members iterated to rest in it (`propagate(settle=True)`). A
    second pass, in the declared order, checks that: it must change nothing. Where the pass was laid
    out in blocks and ``settle_tol=`` is stated, a check whose every change is within it is
    confirmed by one more pass in the declared order, which must be within it too. In a solve the
    check is made once for each unknown, the first time an x moves it (`moved`: the unknowns, by
    position, that this x moved from where the solve started). With `moved=None` it is made every
    time: at the answer of a solve and at every rate evaluation of a transient. A pass with no pre
    signal and no pre procedure is not checked.

    If the check does change something the problem says so once: what one pass in the declared order
    left (a pass in that order, or one whose structure changed), the row at fault (a pass in blocks:
    `_row_at_fault`), or nothing (a loop stopped within the tolerance: one more round can move by
    more, and nothing is wrong). From then on every
    settle of the run repeats passes in the declared order until one changes nothing, or, with
    ``settle_tol=`` stated, until every change of a pass is within it (relative to ``max(1,
    |value|)``); a number that turns infinite or NaN as it changes raises at once, and so does the
    cap (`SETTLE_PASSES`; a kept transient, which moves the clock at every pass, `MAX_PASSES`)."""
    sesh = run.root
    stop = propagate(run, settle=True)
    laid = sesh.plan._pre_pass
    if not laid.steps:
        return  # a pass that runs nothing: a check of it can change nothing
    settled = sesh._settled
    if moved is not None:
        if settled is True:
            return
        if settled is None and not (moved - sesh._verified):
            return  # this x moves nothing that was not checked already

    tol = getattr(sesh, "settle_tol", None)
    changes = _another_pass(run, entries, keyed=True)
    if changes and tol is not None and laid.order is not None and _within(changes, tol):
        # (a value the declared order runs before an input this check moved within the tolerance
        # is measured by the next pass in that order)
        changes = _another_pass(run, entries, keyed=True)
        if _within(changes, tol):
            changes = []
    if not changes:
        if settled is None and moved is not None:
            sesh._verified |= moved
        return

    if settled is not False:
        sesh._settled = False  # (from here every settle of this run is checked and repeated)
        if laid.order is None or stop == "rebuilt":
            run.warning(
                f"one pass of signals and procedures leaves {_labels(entries, changes)} "
                f"unsettled: a second pass changed them. Something reads what runs after it "
                f"(procedures run parents first, in definition order), or a procedure does not give "
                f"the same result when it runs again from the same inputs. Passes are repeated "
                f"until nothing changes." + _kept_time_moved(entries)
            )
        elif stop != "within":
            run.warning(_row_at_fault(run, entries, changes))
    # a pass that changes nothing is a fixed point; with settle_tol= stated, a pass whose every
    # change is within it ends the settle too. A kept transient (simulate(revert=False)) marches
    # the time forward every pass: it is no fixed point and keeps a short bound (MAX_PASSES).
    # The engine accepts nothing else: a number that turns infinite or NaN as it changes stops
    # the run at once, and the cap stops it with the values still moving and by how much.
    cap = MAX_PASSES - 2 if any(key[1] == TIME_KEY for key in entries) else SETTLE_PASSES
    numeric = set()  # the values that changed as numbers in this settle (finite to finite)
    for n in range(cap + 1):
        if n:  # (the pass above is the first)
            changes = _another_pass(run, entries, keyed=True)
            if not changes:
                return  # at rest: nothing moved (compared bit-exact by `_unchanged`)
        # (a first change to inf or NaN, a read-ahead's, is a value of its own: kept)
        blew = next((key for key, was, now in changes if key in numeric and _non_finite(was, now)), None)
        numeric.update(key for key, was, now in changes if _finite_change(was, now))
        if blew is not None:
            raise IllegalArgument(
                f"signals and procedures do not settle: {_label(entries, blew)} went to an "
                f"infinite or NaN value as it changed. A loop must come to rest at a fixed point "
                f"(a value with no meaning in some state can be None there)." + _kept_time_moved(entries)
            )
        if tol is not None and _within(changes, tol):
            return  # within the tolerance stated
    moving = []
    for key, was, now in changes[:6]:
        gap = _change(was, now)
        moving.append(f"{_label(entries, key)} by up to {gap:.3g}" if gap is not None else _label(entries, key))
    raise IllegalArgument(
        f"signals and procedures do not settle: after {cap} passes {', '.join(moving)} still "
        f"change (relative to max(1, |value|)). A procedure must give the same result when it "
        f"runs again from the same inputs, and a loop must come to rest at a fixed point; a "
        f"loop that ends in round-off settles where the verb states the change it accepts "
        f"(settle_tol=)." + _kept_time_moved(entries)
    )


def _another_pass(run, entries, keyed=False) -> list:
    """run one more pass, in the declared order; returns ``(field, value before, value after)`` for
    what it changed: the field by its name, or (`keyed`) by where `entries` logs it (`_label` names
    it). A component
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
    propagate(run, declared=True)
    joined = ()
    if tree is not None and len(tree) > size:  # new objects are added at the end of the tree
        joined = set(itertools.islice(tree, size, None))
    changes = []
    for key, (obj, name, old) in entries.items():
        if key[0] in joined or key[1] == TIME_KEY:
            continue
        now = getattr(obj, name, None)
        was = before.get(key, old)
        if not _unchanged(was, now):
            label = key if keyed else f"{getattr(obj, 'name', type(obj).__name__)}.{name}"
            changes.append((label, was, now))
    return changes


# System Events
def _apply_signal(run, sig):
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
        aliases = run.root.plan._aliases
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


def _signal(run, sig, root):
    """a pre signal as the build laid it out: a field-to-field one copies `root`, the root of its
    class; any other copies its source (in its own context while mapping)"""
    mark = (
        graph.push_mark("signal", getattr(getattr(sig, "signal", None), "name", None), sig.system)
        if graph.observing
        else None
    )
    try:
        if root is not None:
            sig.target.set_value(root.value())
        else:
            sig.apply()
    finally:
        if mark is not None:
            graph.pop_mark(mark)


def apply_pre_signals(run):
    """applies all pre signals in declaration order, as the build laid them out
    (`_lay_out_pre_pass`): a field-to-field signal copies its class's root (each in its own context
    while mapping)"""
    msg_lvl = run.log_level <= 2
    if run.log_level < 5:
        run.msg(f"applying pre signals", lvl=6)
    sesh = run.root
    laid = sesh.plan._pre_pass
    observing = graph.observing
    for sig, root in laid.signals:
        if msg_lvl:
            run.msg(f"applying pre signals: {getattr(getattr(sig, 'signal', None), 'name', sig)}", lvl=3)
        if sesh.plan._pre_pass is not laid:  # built again during this pass: the rest as the loop
            _apply_signal(run, sig)
        elif observing:
            _signal(run, sig, root)
        elif root is not None:
            sig.target.set_value(root.value())
        else:
            sig.apply()


def apply_post_signals(run):
    """applies all post signals"""
    msg_lvl = run.log_level <= 2
    if run.log_level < 5:
        run.msg(f"applying post signals", lvl=6)
    for signame, sig in run.root.plan.signals.items():
        if sig.mode == "post" or sig.mode == "both":
            if msg_lvl:
                run.msg(f"applying post signals: {signame}", lvl=3)
            _apply_signal(run, sig)


def _procedure(run, name, fn):
    """run the procedure `fn` (`name`, its dotted name from the system) once"""
    # the object and the procedure's own name on it (two procedures may share a function)
    key = (id(fn.__self__), name.rsplit(".", 1)[-1])
    if run.log_level < 10:
        run.debug(f"procedure {name}")
    if key in _running_procedures:
        raise IllegalArgument(
            f"procedure {name} started a problem that runs {name} again; tag it "
            f"@Solver.procedure(combos=...) with a combo the inner problem does not select"
        )
    _running_procedures.add(key)
    # (mapping: what it writes and reads, and the problems it runs, are its)
    mark = graph.push_mark("procedure", key[1], fn.__self__) if graph.observing else None
    try:
        fn()
    finally:
        _running_procedures.discard(key)
        if mark is not None:
            graph.pop_mark(mark)


def run_procedures(run, post=False, done=None):
    """run the selected procedures of the pre phase (or of the post phase) once each, parents
    before children (but those in `done`, run already in this pass). When one changes the structure
    (it puts a component in a slot), the problem is rebuilt, the phase's signals are applied again,
    and the procedures not run yet go on: the component now in the slot runs its own, and the one
    that put it there does not run again."""
    sesh = run.root
    done = set() if done is None else done
    rebuilt_by = {}  # dotted name -> how often it changed the structure in this pass
    while True:
        rebuilt = None
        for name, fn in list((sesh.plan._post_procedures if post else sesh.plan._procedures).items()):
            key = (id(fn.__self__), name.rsplit(".", 1)[-1])
            if key in done:
                continue
            done.add(key)
            _procedure(run, name, fn)
            if compiled.compile(sesh):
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
            apply_pre_signals(sesh)


def pre_execute(run):
    """bring the system up to date with its inputs before anything is read (see `propagate`)"""
    if log.log_level < 5:
        run.msg(f"pre execute")
    propagate(run)


def post_execute(run):
    """the post phase: apply the post/both signals, then run the post procedures (at the answer
    of a steady point, before every row (a transient's at its output times), and when a context
    exits that keeps). It runs once per state: again only after something changed. Each runs
    once: a post signal does not see what a post procedure writes in the same phase."""
    sesh = run.root
    state = (graph.stamp, sesh._time)
    if sesh._posted_at == state:
        return
    if log.log_level < 5:
        run.msg(f"post execute")
    apply_post_signals(sesh)
    run_procedures(sesh, post=True)
    sesh._posted_at = (graph.stamp, sesh._time)


def _refresh(run, phase):
    """run `phase` (a function of the run: `pre_execute`, `post_execute`) and put back every field it
    writes: only what is kept outside fields moves"""
    entries = configuration.scope_open(run.root)
    try:
        phase(run)
    finally:
        configuration.scope_close(entries, revert=True)
