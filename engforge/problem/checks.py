"""What a problem checks: that what its ``tags=`` ask for is there (`_check_tags`), the names its
expressions read of its children and of the problems its loop
body runs (`_check_expressions`, `_check_children`, `_check_read_by`), the spacing of its output times
(`_check_dt`), a value over time a child marched (`_check_transient`), what kept problems of one name
changed (`_check_kept_names`), and what a reverting child put back that its answer reads (`_prepare_watch`,
`_watch`). The problem's own functions take it first and are called through this module
(``checks._watch(problem, ...)``)."""

import keyword
import re

import attrs

from engforge import configuration
from engforge.binding import Declared, declared, declared_by, excluded, left_out, parts, slot_out, unmatched
from engforge.expressions import split_top
from engforge.problem.compiled import (
    _declared_named, _is_value_of, _names_nothing, _read_option, _step_code_term, arrangement_map,
)
from engforge.problem.graph import graph
from engforge.problem.options import asked, IllegalArgument
from engforge.results import RECORD_KEYS
from engforge.selection import matcher, names, nearest, own_tags
from engforge.system_reference import Ref


def _components_given(system, matrices, rows=()) -> list:
    """``(path, component)`` of each component the input matrices `matrices` and the rows of inputs `rows`
    put in, each once, by the path of its input"""
    from engforge.inputs import is_group_key, split_group_key

    given = [pair for row in rows for pair in row.items()]
    for inputs in matrices:
        for key, values in system.parse_run_kwargs(**inputs).items():
            if is_group_key(key):
                given += [pair for row in values for pair in zip(split_group_key(key), row)]
            else:
                given += [(key, value) for value in values]
    found = {(key, id(v)): (key, v) for key, v in given if isinstance(v, configuration.Configuration)}
    return list(found.values())


def _check_tags(run, matrices=(), rows=()):
    """each entry of the ``tags=`` of a run as it opens names something: of what its system declares and
    holds, or of a component its inputs put in (`_components_given`). One that names nothing is refused
    before anything runs"""
    left = run.plan._sys_refs["unmatched"]
    if left:
        _refuse_unmatched(run.system, run.selection, left, _components_given(run.system, matrices, rows))


def _refuse_unmatched(system, selection, left, given=()):
    """refuse the first of the entries `left` of `selection` that names nothing of the components `given`
    either (``(path, component)``), with the nearest there is and the tags there are"""
    brought = [
        d
        for path, comp in given
        for d in (Declared(path, "parts", own_tags(comp.tag), owner=comp), *declared(comp, under=f"{path}."))
    ]
    if brought:
        still = unmatched(selection, brought)
        left = [entry for entry in left if entry in still]
    if not left:
        return
    there = [*declared(system), *brought]
    entry = left[0].lstrip("!")
    tags = sorted({tag for d in there for tag in d.tags})
    says = f"tags={str(selection)!r}: {left[0]!r} names nothing {type(system).__name__} has"
    by_field = next((d.path for d in there if d.name == entry), None)
    near = nearest(entry, [*tags, *(d.path for d in there)])
    if by_field is not None:  # (the name of an unknown's or a state's declaration)
        says += f": {entry} declares {by_field!r}, and is asked for by that path"
    elif any(d.path == entry and d.of is not None for d in there):
        what = next(d.of.path for d in there if d.path == entry)
        says += f" to ask for: that limit goes with {what}, and is left out by {'!' + entry!r}"
    elif near is not None:
        says += f": did you mean {near!r}?"
    raise IllegalArgument(f"{says} (its tags: {', '.join(tags) or 'none'}; what has no tag needs no asking)")


def _check_expressions(problem):
    """obj= and zeros= as the problem is built: an entry names what the system declares
    (`compiled._declared_named`), or is an expression: read (its grammar, its functions), each path
    of the system it names located. A name that is no value of the system names a
    child, and a path through a component to its step code (``inner.runs.y``) names the
    problems that step code gives: checked when the points start (a block attaches its
    children after the build)."""
    system = problem.system
    left = excluded(system, asked(problem._given))
    for option in ("obj", "zeros"):
        for text in _entries(problem, option):
            if "*" in text and _declared_named(system, option, text, left) is not None:
                continue
            expr = _read_option(option, text)
            for path in expr.paths:
                head, _, rest = path.partition(".")
                if _is_value_of(system, head):
                    try:
                        ref = graph.locate(system, path)
                        if ref is not None and ref.key in graph.schema(type(ref.comp)).slots:
                            raise IllegalArgument(
                                f"{option}={text!r}: {path} is a component, not a value: name a value of "
                                f"it ({path}.<value>)"
                            )
                    except KeyError as error:
                        if _step_code_term(system, path) is None and _declared_named(system, option, text, left) is None:
                            raise IllegalArgument(f"{option}={text!r}: {path}: {error}") from None
                elif not rest and _declared_named(system, option, text, left) is None:
                    raise IllegalArgument(_names_nothing(option, text, head, system))


def _entries(problem, option) -> list:
    """the entries given to `option` (obj=, zeros=), each a text (what is none is refused by name when the
    problem opens)"""
    given = problem._given.get(option)
    given = split_top(given) if isinstance(given, str) else given
    given = given if isinstance(given, (list, tuple)) else ()
    return [text.strip() for text in given if isinstance(text, str) and text.strip()]


def _expressions(problem, option) -> list:
    """the expressions among the entries of `option` (obj=, zeros=), read"""
    if option not in ("obj", "zeros"):
        return []
    left = excluded(problem.system, asked(problem._given))
    texts = [t for t in _entries(problem, option) if _declared_named(problem.system, option, t, left) is None]
    return [_read_option(option, text) for text in texts]


def _check_children(problem, root):
    """the labels the problem's expressions read (`root.plan._child_terms`) are of runs made at its
    steps: problems laid out on it, or inside those, at any depth (``pb.<verb>(name=...)``: a label
    is read wherever its runs ran), given by step code (named by the procedure), or, where a loop
    steps it, run by its loop body (named with ``name=``: checked when they are read, at each
    step). The value an expression reads of a laid-out problem is a field or property of its
    system, or the time of a transient; one read through a component it puts in a slot is checked
    when it is read. A label with a ``*`` in it is a pattern. A laid-out problem's own value that
    reads a state its runs march over time and put back is refused, naming the query of those
    runs in the record (`_refuse_transient_through`)."""
    # (here, not at the top: problem.py imports this module)
    from engforge.problem.problem import _bracket, _laid_out_marches, _laid_out_runs, _several_steps

    from engforge.inputs import split_group_key

    terms = root.plan._child_terms
    if not terms:
        return
    laid = _laid_out(problem._children)
    steps = set(root.plan._each_procedures) | {n for c in laid for n in _each_names(c.system)}
    for name, uses in terms.items():
        option, text, column = uses[0]
        matches = matcher(name)
        found = [c for c in laid if matches(c.name)]
        if not found and not any(matches(n) for n in steps):
            if root._stepping is not None or steps:
                # (its loop body may run it, or its step code may give it by a name of its own:
                # read at each step, where what ran is known)
                continue
            what = (
                f"{name} matches no name of" if "*" in name
                else f"{name} names no field, property or slot of {type(problem.system).__name__}, nor"
            )
            raise IllegalArgument(
                f"{option}={text!r}: {what} a problem it runs at its steps (laid out: "
                f"{sorted({c.name for c in laid}) or 'none'}; its step code: {sorted(steps) or 'none'}); "
                f"a problem its loop body runs is named with name= (while proc.next(): "
                f"system.simulate(..., name={name.replace('*', '') or 'runs'!r})())"
            )
        for child in found:
            given = [k for key in child._inputs_of(child._given) for k in split_group_key(key)]
            given += [k for row in child._sequence or () for k in row]
            inner = {c.name for c in _laid_out(child._children)} | set(_each_names(child.system))
            for option, text, value in uses:
                if value == "time" and child.verb == "simulate":
                    continue
                head, _, rest = value.partition(".")
                if _is_value_of(child.system, head) and _marching_children(child):
                    # (a value its runs march and put back: no value of its own; the runs are
                    # inside it, so where it runs several steps it is a key of theirs)
                    below = [f"{child.name}=-1"] if _several_steps(child) else []
                    _refuse_transient_through(
                        child, option, text, value,
                        _laid_out_runs(child._children, gone=bool(child._revert), keys=below),
                        others=sorted(inner),
                        marches=_laid_out_marches(child._children, gone=bool(child._revert)),
                    )
                try:
                    graph.locate(child.system, value)
                except KeyError as error:
                    if any(value.startswith(k + ".") for k in given):
                        continue  # through a component the child puts in: read once it ran
                    if rest and any(matcher(head)(n) for n in inner):
                        keys = _bracket(None, [f"{child.name}=-1"] if _several_steps(child) else [])
                        raise IllegalArgument(
                            f"{option}={text!r}: {name}.{value}: the {child.verb} {child.name} records no "
                            f"value {value}; {head} labels runs it makes, and every run is in the record by "
                            f"its own label, wherever it ran: {head}.{rest}{keys}"
                        ) from None
                    raise IllegalArgument(
                        f"{option}={text!r}: {name}.{value}: the {child.verb} {child.name} records "
                        f"no such value ({error})"
                    ) from None

def _check_dt(problem, root=None, stepped=False, child=None, inputs=None):
    """a simulate whose output times run code (its selected step code, its post signals and post
    procedures, those of a component an input puts in, its laid-out children, its loop body:
    `stepped`) runs that code as often as its output times come: it is given a float dt, their
    spacing. A signal or a procedure of both phases runs at every rate evaluation too, and is no
    such code.

    It is refused as early as the code is known, naming ``dt=`` where it is given no dt and a float dt
    where it is given ``dt="adaptive"`` (an output time at each step the stepper accepts): when its
    points start (`root`, its run, with `inputs`, the run's input matrix: what the system holds and
    what the components its inputs put in bring), at its first step (`stepped`), and once a point's
    inputs are written, as its march starts and where the march changes what is held (`root` alone:
    what the run's plan selected, the code a signal or a pre procedure put in among it). Given
    ``dt="adaptive"`` also as it is built (no `root`: `_selected_code`) and as a child is laid out on
    it (`child`). A simulate given no dt and no code at its output times keeps its default (its
    duration over 100)."""
    from engforge.problem.drivers import is_adaptive

    if problem.verb != "simulate":
        return
    dt = problem._args.get("dt")
    adaptive = is_adaptive(dt)
    if dt is not None and not adaptive:
        return
    if root is None and not adaptive:
        return  # (no dt: refused when its points start, by what its run selects)
    if child is not None:
        what = [f"its child ({child.name or child.verb})"]
    else:
        what = _code_at_output_times(problem, root, stepped, inputs)
    if not what:
        return
    if adaptive:
        raise IllegalArgument(
            f"{problem!r} runs code at each of its output times ({'; '.join(what)}): dt=\"adaptive\" "
            f"puts an output time at each step the stepper accepts, so how often that code runs would "
            f"be the stepper's choice. Give it a float dt, the spacing of its output times: "
            f"system.simulate(dt=0.1, duration=...)"
        )
    raise IllegalArgument(
        f"{problem!r} runs code at each of its output times ({'; '.join(what)}): give it dt=, the "
        f"spacing of its output times, which says how often that code runs: "
        f"system.simulate(dt, duration) (a simulate with no code at its output times records "
        f"its duration over 100 when it is given no dt)"
    )


def _code_at_output_times(problem, root=None, stepped=False, inputs=None) -> list:
    """what a simulate runs at each of its output times, as a refusal names it: its selected step
    code, post signals and post procedures, its laid-out children, and its loop body (`stepped`).
    The code: before it opens (no `root`), what its selection takes of its system as it is and of
    the components the inputs it is built with put in (`_selected_code`); when its points start
    (`root` with `inputs`, the run's input matrix), what the run's plan selected but for the parts
    the inputs replace, and what the run's selection takes of the components they put in; once a
    point's inputs are written (`root` alone), what the run's plan selected"""
    if root is None:
        found = _selected_code(problem)
    else:
        found = _planned_code(root.plan, _replaced(problem, inputs) if inputs is not None else ())
        if inputs is not None:
            _given_code(problem, inputs, root.selection, found)
    steps, posted, post = (sorted(names.values()) for names in found)
    what = []
    if steps:
        what.append(f"its step code ({', '.join(steps)})")
    if posted:
        what.append(f"its post signals ({', '.join(posted)})")
    if post:
        what.append(f"its post procedures ({', '.join(post)})")
    if problem._children:
        what.append(f"its children ({', '.join(c.name for c in problem._children)})")
    if stepped:
        what.append("its loop body")
    return what


def _selected_code(problem) -> tuple:
    """``(step code, post signals, post procedures)``, each ``{path: name}``: what a problem asks for
    before it opens, of its system as it is but for the parts the inputs it is built with replace
    (`_replaced`), and of the components those inputs put in (`_given_code`)"""
    selection = asked(problem._given)
    inputs = problem._inputs_of(problem._given)
    found = _code_of(problem.system, "", selection, _replaced(problem, inputs))
    _given_code(problem, inputs, selection, found)
    return found


def _code_of(obj, prefix, selection, replaced=(), found=None) -> tuple:
    """``(step code, post signals, post procedures)``, each ``{path: name}``, added to `found`: what a
    problem that asks for `selection` has of what `obj` and what it holds declare, each under its path in
    the problem (`obj`'s is `prefix`), but for the parts it leaves out and those under a path in
    `replaced`: read off the declarations, as a run's build has it (`binding.bind`)"""
    steps, posted, post = found if found is not None else ({}, {}, {})
    out = left_out(obj, selection, prefix)
    for sub, comp in parts(obj):
        at = prefix + sub
        if at[:-1] in out or _under(at[:-1], replaced):
            continue
        for one in declared_by(at, comp):
            if one.kind not in ("signals", "procedures"):
                continue
            if not selection.takes(one.path, one.tags, one.kind, one.active):
                continue
            if one.kind == "procedures":
                if one.inst in ("each", "post"):
                    (steps if one.inst == "each" else post)[one.path] = one.path[len(at) :]
            elif one.inst.mode == "post" and None not in one.inst.as_ref_dict().values():
                posted[one.path] = one.inst.signal.name
    return steps, posted, post


def _planned_code(plan, replaced=()) -> tuple:
    """``(step code, post signals, post procedures)``, each ``{path: name}``: what a run's plan
    selected, but for the parts under a path in `replaced`"""
    kept = lambda path: not _under(path.rpartition(".")[0], replaced)
    pre = getattr(plan, "_procedures", None) or {}
    steps = {n: n.rsplit(".", 1)[-1] for n in (getattr(plan, "_each_procedures", None) or ()) if kept(n)}
    posted = {
        name: getattr(getattr(s, "signal", None), "name", None) or name
        for name, s in (getattr(plan, "signals", None) or {}).items()
        if getattr(s, "mode", None) == "post" and kept(name)
    }
    post = {
        n: n.rsplit(".", 1)[-1] for n in (getattr(plan, "_post_procedures", None) or ()) if n not in pre and kept(n)
    }
    return steps, posted, post


def _replaced(problem, inputs) -> set:
    """the paths every point of a run writes, by the input matrix `inputs` (a group's key names each
    of its inputs) or by every row of the problem's rows of inputs: what the system holds there is
    replaced"""
    from engforge.inputs import is_group_key, split_group_key

    paths = {k for key in inputs for k in (split_group_key(key) if is_group_key(key) else [key])}
    if problem._sequence:
        paths |= set.intersection(*(set(row) for row in problem._sequence))
    return paths


def _given_code(problem, inputs, selection, found):
    """the code at the output times (`_code_of`, of what `selection` asks for) of each component the
    input matrix `inputs` or a row of the problem's rows of inputs puts in, under the path of its
    input, added to `found`; one put in a slot the problem leaves out runs nothing"""
    system = problem.system
    for path, comp in _components_given(system, [inputs], problem._sequence or ()):
        if not slot_out(system, selection, path, comp):
            _code_of(comp, f"{path}.", selection, found=found)


def _under(path, paths) -> bool:
    """`path` is one of `paths` or inside one (a dotted path below it)"""
    return any(path == p or path.startswith(p + ".") for p in paths)

def _prepare_watch(problem, root, inputs):
    """a child that puts its run back (an eval's default, or ``revert=True``; attached, or given
    by the step code) leaves only its Result: the inputs it was given are gone before this
    problem reads its own state. Where this problem's answer -- the objective and equations its
    call names (``obj=``, ``zeros=``), or the objectives, equations and limits it selects by
    tags -- reads a field such a child wrote an input to (its readers' access rows,
    `_watch`), the run would answer for the field as it was, reported as a success: the field is
    pending from the child's put-back (`kernel._watch_after`), and reading the answer stops
    the run unless the step wrote it by then. The run's own fields -- its unknowns and its
    inputs, by any name -- are never pending. A child's value read by name (``obj="sub.q"``) is
    the child's own and is no live read."""
    root._own = _own_addresses(problem, root, inputs)
    root._pending = {}
    # this run's record, for the problem around it: the fields written to (its inputs, as
    # `_inputs_at_roots` writes them, and its unknowns where it moves them: a solve, a search,
    # a simulate that solves at its rates; an eval and a march write none of the system's), and
    # those put back by the end of the run
    root._wrote = {
        r.address: name
        for name, r in (getattr(root.plan, "Xref", None) or {}).items()
        if isinstance(r, Ref) and isinstance(r.address, tuple)
    } if root._moves_unknowns else {}
    root._lost, root._limits = {}, {}
    root._marched = problem.verb == "simulate"
    if problem._watched is not None:
        problem._watched._child_run = root  # (its records, read by that step when it has run)

def _watch(problem, root, marched=False, every=False):
    """``(the addresses this problem's answer reads -> what reads them, None or (the reader whose
    row the map cannot follow, its Refusal))``, from the rows of its readers on the run's
    arrangement map (`compiled.arrangement_map`; an expression's resolved on the live objects),
    and through the selected signals and procedures of the
    pre phase, and the integrators where a march runs (`marched`): what feeds a field the answer
    reads is read too. With `every`, through the selected signals and procedures of every phase
    (post signals, post procedures, step code: what the transient rule follows, a field any of
    them writes from a state holding a value over time). Code the map cannot follow is not known
    only where it may feed what the answer reads (`_close`). Once per structure; None where the
    problem reads no answer."""
    from engforge.access import Refusal, expression_addresses

    at = (graph.generation, graph.structure)
    memo = problem.__dict__.setdefault("_watching", {})
    hit = memo.get((marched, every))
    if hit is not None and hit[0] == at:
        return hit[1]
    readers = _readers(problem, root)
    found = None
    if readers:
        amap = arrangement_map(problem.system, root.plan)
        reads, unknown = {}, None
        for label, kind, what in readers:
            if kind == "addr":
                reads.setdefault(what, label)
                continue
            got = expression_addresses(problem.system, what) if kind == "call" else _reads(amap, *what)
            if isinstance(got, Refusal):
                unknown = unknown or (label, got, None)
                continue
            _note(reads, got, label)
        fed = _close(reads, _feeders(root.plan, problem.system, every, marched), amap)
        found = (reads, unknown or fed)
    memo[(marched, every)] = (at, found)
    return found

def _check_transient(problem, root, laid_out=()):
    """a problem that does not march holds no value over time of its own. Where a run inside it
    marched a state (its block before the steps, its step code, its loop body: `root`'s
    ``_marched_uids``; or its laid-out children that march: `laid_out`, their names), that run
    put the state back before the problem reads its answer: a declaration of this problem that
    reads the state, or a value that reads it (a property, a rate), reads where the step started
    at every step. Refused, naming the query that reads it from the run (``runs.quality``). Its
    own fields (its unknowns, its inputs) are its own. A problem run inside a march reads the
    march's state at its time: only the states a run inside this problem marched and put back
    are checked, so a state the march around marches and no run inside it did is read as it is,
    and one a run inside it put back is refused there as anywhere (inside a march of the same
    system too: it holds the march's value, not the run's). Where the map cannot follow a
    reader, whether it reads a state is not known: refused asking what it reads (``reads=``)."""
    if problem.verb == "simulate":
        return
    marched = set(root.__dict__.get("_marched_uids") or ())
    for child in problem._children:
        if child.name in laid_out:
            marched.update(graph.uid(c) for _, c in graph.walk(child.system))
    if not marched:
        return
    at = (graph.generation, graph.structure, frozenset(marched))
    memo = problem.__dict__.get("_transient_seen")
    if memo is not None and memo[0] == at:
        if memo[1] is not None:
            raise IllegalArgument(memo[1])
        return
    said = None
    states = {a: p for a, p in _states(problem.system).items() if a[0] in marched}
    watch = _watch(problem, root, every=True) if states else None
    if watch is not None:
        reads, unknown = watch
        own = root._own or ()
        hit = next(((a, label) for a, label in reads.items() if a in states and a not in own), None)
        if hit is not None:
            said = _transient_message(problem, root, hit[1], states[hit[0]], laid_out)
        elif unknown is not None:
            label, refusal, address = unknown
            if address is not None:  # (code that writes what a declaration reads)
                declared = reads[address]
                terms = [_term_reading(problem, declared, address) or _path_in(problem.system, address)]
            else:  # (code whose writes are not known: what each declaration reads of the system)
                declared = next(iter(reads.values()), None)
                terms = _system_terms(problem, declared) if declared is not None else []
            if terms and declared != label:
                said = (
                    f"{declared}: {', '.join(terms)} may read a state a run inside this {problem.verb} marched "
                    f"and put back: {label} may write {'it' if len(terms) == 1 else 'them'}, and the map "
                    f"cannot follow {label} ({_cannot_follow(refusal)}). State what it reads and writes: "
                    f"{refusal.hint}"
                )
            else:
                said = (
                    f"{label} may read a state a run inside this {problem.verb} marched and put back, and "
                    f"the map cannot follow it ({_cannot_follow(refusal)}). State what it reads and "
                    f"writes: {refusal.hint}"
                )
    problem.__dict__["_transient_seen"] = (at, said)
    if said is not None:
        raise IllegalArgument(said)

def _transient_message(problem, root, label, state, laid_out) -> str:
    """the refusal of `label`'s read of the marched `state` (`_check_transient`): the path of the
    declaration that reads it (`_transient_term`), the runs that marched it and put it back by
    their paths (laid out: `laid_out` says they march; run at the step: its case's results, and
    those inside its other problems), apart from runs that kept their march, and the queries that
    read them (`_queries`), each of which runs when followed. Making the state the problem's own
    (an input, an unknown) is not offered: here a run of the step marches it, and the problem would
    read the value it gives the state, not the run's"""
    # (here, not at the top: problem.py imports this module)
    from engforge.problem.problem import _by_label, _laid_out_runs, _queries, _record_keys, _runs_of

    term = _transient_term(problem, root, label, state)
    case = root.__dict__.get("_active_case")
    put_back, kept = (_by_label(runs) for runs in _runs_of(case))
    keys = {run: _record_keys(root, run) for run in list(put_back) + list(kept)}
    for run, k in _laid_out_runs(problem._children).items() if laid_out else ():
        put_back.setdefault(run, None)
        keys.setdefault(run, k)
    others = {getattr(r, "name", None) for r in getattr(case, "children", ())} | {c.name for c in problem._children}
    verb = problem.verb
    if put_back:
        who = f"its runs ({', '.join(put_back)}) marched {state} and put it back"
    else:
        who = f"a run inside it marched {state} and put it back"
    if kept:
        holds = f"it holds where {' and '.join(kept)} ended ({'it' if len(kept) == 1 else 'they'} kept {'its' if len(kept) == 1 else 'their'} march): no value of {', '.join(put_back) or 'the runs that put it back'}"
    else:
        holds = "it holds where the step started, the same at every step"
    name_it = "" if put_back or kept else " (a run is labelled on its verb: system.simulate(..., name='runs')())"
    reads = _queries(put_back or ({} if kept else {"runs": None}), term, others, keys)
    text = (
        f"{label}: {term} is evaluated over time (it reads the integrated state {state}), and this "
        f"{verb} does not march: {who}, so where this {verb} reads it, {holds}. A value over time "
        f"is a result of a run, read from the record by the run's label{name_it}"
    )
    if reads:
        text += f": {reads}"
    if kept:
        text += f"{'; the run that kept it' if len(kept) == 1 else '; the runs that kept it'}: {_queries(kept, term, others, keys)}"
    return text

def _transient_term(problem, root, label, state) -> str:
    """the path in the declaration `label` that reads the marched `state`: through the properties
    it names, else through what the selected signals and procedures feed it (``copy_post``, a field
    a post signal copies from it); else the state's own path"""
    option = label.partition("=")[0]
    if option not in ("obj", "zeros"):
        return state
    own = root._own or ()
    paths = _system_terms(problem, label)
    for path in paths:
        if isinstance(_state_read(problem.system, path, own), str):
            return path
    for path in paths:
        if isinstance(_state_fed(problem.system, root.plan, path, own), str):
            return path
    return state

def _check_kept_names(problem, root, kept):
    """the step ran two or more problems of one name that keep what they did (a solve keeps its
    answer by default; `kept`: name -> what each wrote and kept, `kernel._after_child`): each
    started from what the one before left, so where they changed one value, read plainly it is
    what the last of them left, not a value of each. Refused where this problem's answer reads
    such a value (directly, or through what its rows reach: `_watch`), naming the read by that
    name (``SUM(inner.cost)``). Problems of other names (a warm start: ``coarse``, then ``fine``
    from where it ended) and a single kept problem are read as they left the system. Where the
    map cannot follow a reader, nothing is said here."""
    if problem.verb not in ("solve", "search"):
        return
    many = {}  # address -> the name of the problems that changed it, two or more of them
    for name, each in kept.items():
        if len(each) > 1:
            counts = {}
            for changed in each:
                for a in changed:
                    counts[a] = counts.get(a, 0) + 1
            many.update((a, name) for a, n in counts.items() if n > 1 and a not in many)
    if not many:
        return
    watch = _watch(problem, root, every=True)
    if watch is None:
        return
    hit = next(((a, label) for a, label in watch[0].items() if a in many), None)
    if hit is None:
        return
    address, label = hit
    name, field = many[address], _path_in(problem.system, address)
    term = _term_reading(problem, label, address) or field
    what = f"{term}, which" if term == field else f"{term} reads {field}, which"
    raise IllegalArgument(
        f"{label}: {what} the {len(kept[name])} problems named {name} that this step ran changed: "
        f"each keeps what it did, so read plainly it is what the last of them left, not a value "
        f"of each. Read the value of each by their name: SUM({name}.{term}) (all of them), "
        f"MEAN({name}.{term}); or name them apart where each is meant to start from where the "
        f"one before ended"
    )

def _system_terms(problem, label) -> list:
    """the paths of the system the declaration `label` (``obj='...'``) names, in its order"""
    out = [
        path
        for expr in _expressions(problem, label.partition("=")[0])
        for path in expr.paths
        if _is_value_of(problem.system, path.partition(".")[0])
    ]
    return list(dict.fromkeys(out))

def _term_reading(problem, label, address):
    """the path in the declaration `label` (``obj='...'``) that reads `address` (through the
    properties it names), or None"""
    from engforge.access import Refusal, expression_addresses

    for path in _system_terms(problem, label):
        got = expression_addresses(problem.system, path)
        if not isinstance(got, Refusal) and any(graph.address(g) == address for g in got):
            return path
    return None

def _trap_message(problem, child, path, reader):
    """what stops the run: the `path` a reverting `child` was given, read by `reader`. A march's
    readers are its rates: no value read by name can stand for them. There a reverting eval or
    solve is told to keep its run (revert=False); a simulate is not, since kept it would march
    the state on at the march's output time (`_two_clocks`): the input is written in the
    loop body, or kept by an eval"""
    name = child.name or child.verb
    if problem.verb == "simulate" and child.verb == "simulate":
        fix = (
            f"To give the march {path} from this output time on, write it in the loop body "
            f"(system.{path} = ...) or keep an eval (system.eval({path}=..., revert=False)()): a "
            f"simulate that kept its run here would march the state on while the march's clock "
            f"stands at the output time"
        )
    else:
        by_name = "" if problem.verb == "simulate" else f", or read the child's value by name ({name}.<value>)"
        fix = f"Pass revert=False to make {path} this problem's{by_name}"
    return (
        f"the {child.verb} {name!r} puts its run back, so the {path} it is given is gone before "
        f"{reader} reads it: the run would answer for {path} as it was. {fix}"
    )

def _unfollowed_message(problem, child, path, reader, refusal):
    """what stops the run: the `path` a reverting `child` was given, where the map cannot follow
    `reader` (its `refusal`) to know whether it reads it"""
    name = child.name or child.verb
    if problem.verb == "simulate" and child.verb == "simulate":
        fixes = (
            f"or give the march {path} in the loop body (system.{path} = ...) or by an eval that keeps it "
            f"(system.eval({path}=..., revert=False)())"
        )
    elif problem.verb == "simulate":  # (a march's readers are its rates: nothing to read by name)
        fixes = f"or pass revert=False to make {path} this problem's"
    else:
        fixes = (
            f"pass revert=False to make {path} this problem's, or read the child's value by name "
            f"({name}.<value>)"
        )
    return (
        f"the {child.verb} {name!r} puts its run back, so the {path} it is given is gone before "
        f"this problem reads its answer, and the map cannot follow {reader} ({_cannot_follow(refusal)}). "
        f"State what it reads and writes ({refusal.hint}), {fixes}"
    )

def _two_clocks(problem, around) -> str:
    """the refusal of this simulate keeping its march (``revert=False``) at an output time of the
    march `around` (an open root, marching) of the same states: the state would move on with it
    while that march's clock stands at the output time"""
    mine = _states(problem.system)
    shared = sorted(p for a, p in mine.items() if a[0] in (around._scope or ()))
    given = next(iter(problem._inputs_of(problem._given)), None) or "<a field>"
    march = around._problem
    march = repr(march) if march is not None else "the march around it"
    return (
        f"{problem!r} keeps its march (revert=False) at an output time of {march}, which marches the "
        f"same states ({', '.join(shared)}): kept, it would move them on while that march's clock "
        f"stands at its output time (two clocks on one state). To change what the march's rates read "
        f"from this output time on, write it in the loop body (system.{given} = ...) or keep an eval "
        f"(system.eval({given}=..., revert=False)()); to look ahead from this output time, let the "
        f"simulate put its run back (its default); to march on after the march, run it after the with "
        f"block (system.simulate(..., revert=False)())"
    )

def _own_addresses(problem, root, inputs) -> frozenset:
    """the addresses this problem writes itself, at every point, before it reads: its unknowns
    (the solver's x) and its inputs (`inputs`), and every other name of each of those quantities
    (a signal's target is its source); an input of the rows of inputs (``inputs=[...]``) is its
    own only where every row gives it. A child that puts one of them back puts back the problem's
    own value. A
    simulate's own are its inputs and its states: it solves for none of the system's unknowns,
    unless it solves at its rates (``run_solver=True``)."""
    from engforge.inputs import split_group_key

    own = set()
    if problem.verb != "simulate" or root._moves_unknowns:
        own.update(r.address for r in (getattr(root.plan, "Xref", None) or {}).values() if isinstance(r, Ref))
    if problem.verb == "simulate":
        own.update(_states(problem.system))
    mine = [k for key in inputs for k in split_group_key(key)]
    rows = [set(row) for row in problem._sequence or ()]
    if rows:
        mine += sorted(set.intersection(*rows), key=str)
    for path in dict.fromkeys(mine):
        own.update(_addresses_given(root, problem.system, path))
    for value in inputs.values():  # (a component it puts in a slot: its fields are the problem's)
        for comp in value if isinstance(value, (list, tuple)) else (value,):
            if isinstance(comp, configuration.Configuration):
                uid = graph.uid(comp)
                own.update((uid, f.name) for f in attrs.fields(type(comp)))
    aliases = getattr(root.plan, "_aliases", None) or {}
    own.update(t for t, source in aliases.items() if getattr(source, "address", None) in own)
    return frozenset(own)

def _readers(problem, root) -> list:
    """``(what it is, kind, what)`` of what this problem reads at its answer, from its references
    (`root`, the open context): each expression its call names as its objective or an equation (kind
    ``call``: its text), and, for a solve or a search, each declared objective, equation and limit it
    has (kind ``decl``: ``(the object declaring it, its name)``); a march, its rates and its states' limits"""
    refs = getattr(root.plan, "_sys_refs", None) or {}
    chosen = refs.get("attrs") or {}
    types = (refs.get("type") or {}).get("solver") or {}
    answers = problem.verb in ("solve", "search")  # (an eval reads no answer)
    out = []

    def read_by_limits(plan):
        """the sides read as the problem goes (a number is none)"""
        for one in plan.limits:
            if not isinstance(one.limit, (int, float)) or one.of is None:
                own = one.giver.name.rpartition(".")[2]  # (its name in the class that declares it)
                out.append((f"the limit {one.name!r}", "decl", (one.giver.owner, own)))

    if problem.verb == "simulate":  # (a march reads its rates from each state on)
        for inst in (getattr(root.plan, "integrators", None) or {}).values():
            owner = getattr(inst, "system", None)
            rate = getattr(getattr(inst, "class_attr", None), "rate", None)
            if owner is None or not isinstance(rate, str) or "." in rate:
                continue
            label = f"the rate {rate!r} of the march"
            if rate in graph.schema(type(owner)).properties:
                out.append((label, "decl", (owner, rate)))
            elif isinstance(getattr(owner, "__dict__", None), dict):  # (a field: it is what is read)
                out.append((label, "addr", (graph.uid(owner), rate)))
        read_by_limits(root.plan)
        return out
    for option, part, what, texts in (
        ("obj", "solver.obj", "objective", root.plan._named_objs),
        ("zeros", "solver.eq", "equation", root.plan._named_zeros),
    ):
        for scoped in chosen.get(part) or {}:
            if scoped in texts:
                out.append((f"{option}={scoped!r}", "call", scoped))
                continue
            if not answers:
                continue
            inst = types.get(scoped)
            owner, declared = getattr(inst, "system", None), getattr(inst, "solver", None)
            if owner is None or declared is None:
                continue
            solvers = graph.schema(type(owner)).solvers
            name = next((n for n, s in solvers.items() if s is declared), None)
            if name is not None:
                out.append((f"the {what} {scoped!r}", "decl", (owner, name)))
    if answers:
        read_by_limits(root.plan)
    return out

def _check_read_by(problem, run, child_run=None):
    """the problems whose steps ran this one read its values by its label: the one whose step
    (`run`) ran it, and each up the chain of the problems whose steps ran that one (a label is
    read wherever its run ran). Refused where one reads this one's own value that a run of its
    steps marched over time and put back (`_refuse_transient_through`, naming the query of those
    runs in the record), once that run is known (`child_run`: this one's records, and its plan,
    which says what its signals and procedures feed). A value of a run this one ran is that run's
    own, checked as that one ends"""
    if problem.verb == "simulate" or child_run is None or not child_run.__dict__.get("_marched_uids"):
        return
    if problem.name is None:
        return
    reader, through = run, None
    for _ in range(8):  # (the problems whose steps ran this one, innermost first)
        if reader is None:
            return
        terms = getattr(reader.root.plan, "_child_terms", None) or {}
        for name, uses in terms.items():
            if not matcher(name)(problem.name):
                continue
            for option, text, value in uses:
                if not _is_value_of(problem.system, value.partition(".")[0]):
                    continue  # (no value of its system: the read says it records none)
                if through is None:
                    through = _through(problem)
                _refuse_transient_through(
                    problem, option, text, value, through[0], getattr(child_run, "plan", None),
                    others=through[1], reader=reader.root, marches=through[3],
                )
        owner = getattr(reader.root, "_problem", None)
        if owner is None:
            return
        reader = owner._watched  # (the run whose step runs that one, while it runs)

def _through(problem) -> tuple:
    """``(the paths of the runs below this problem whose march is put back before the problem
    around reads it, the names of the problems it ran, those and its own children's and step
    code's names, {each of those paths: the uids of what it marched})``, from its Result: what a
    value read through it names"""
    # (here, not at the top: problem.py imports this module)
    from engforge.problem.problem import _marches_of, _runs_of

    runs, others, marches = {}, set(), {}
    for case in getattr(problem.result, "cases", ()):
        put_back, kept = _runs_of(case)
        marched = _marches_of(case)
        for path in list(put_back) + (list(kept) if problem._revert else []):
            runs.setdefault(path, None)  # (a run it put back with itself: put back too)
            marches.setdefault(path, set()).update(marched.get(path, ()))
        others.update(getattr(r, "name", None) for r in case.children)
    others.discard(None)
    mine = others | {c.name for c in problem._children} | set(_each_names(problem.system))
    return list(runs), others, mine, marches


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
    source = (getattr(root.plan, "_aliases", None) or {}).get(ref.address)
    if isinstance(source, Ref) and source.address != ref.address:
        out.append(source.address)
    return out


def _check_name(system, name):
    """``name=`` names a problem: one name an expression can read it by (``runs.q``), apart from the
    values of its system. The system's own field ``name`` is an input (``inputs={"name": ...}``)."""
    field = f"the system's field name is given in inputs={{'name': {name!r}}}"
    if not isinstance(name, str):
        raise IllegalArgument(
            f"name={name!r}: a problem's name is a text, the name an expression reads its results by "
            f"(runs.q); {field}"
        )
    if not name.isidentifier() or keyword.iskeyword(name):
        indices = (
            "; the step a run ran at is a key of it in the record, read as sims.q[outer=-1]: a label may "
            "carry numbers of your own, f\"sims_{i}\""
            if re.search(r"[{}\-]", name) else ""
        )
        raise IllegalArgument(
            f"name={name!r}: a problem's name is one name an expression can read it by (runs.q): "
            f"letters, digits and _, not a dotted path or a pattern (run_* is read, not given){indices}"
        )
    if name in RECORD_KEYS:
        raise IllegalArgument(
            f"name={name!r} is a key of the record of the runs ({', '.join(sorted(RECORD_KEYS))}: "
            f"runs.q[case=0], runs.time): name the problem otherwise"
        )
    if _is_value_of(system, name):
        kind = graph.schema(type(system)).named(name).kind
        given = f" (the {kind} is an input: inputs={{{name!r}: ...}})" if kind != "property" else ""
        raise IllegalArgument(
            f"name={name!r} is a value of {type(system).__name__}: a problem is named apart from its "
            f"system's values, so that an expression reads the one it names{given}"
        )


def _path_in(system, address) -> str:
    """the path of the field at `address` (uid, name) from `system` (its name where `system` does not
    reach it)"""
    for prefix, comp in graph.walk(system):
        if graph.uid(comp) == address[0]:
            return prefix + str(address[1])
    return str(address[1])


def _marching_around(system, before=None):
    """the open problem marching now (its clock runs: an output time of its march is its step) that
    holds a state `system` reaches, else None; `before`: only the problems opened before that root"""
    states = {a[0] for a in _states(system)}
    if not states:
        return None
    ops = graph.open_problems
    upto = ops.index(before) if before in ops else len(ops)
    for root in reversed(ops[:upto]):
        if root._clocked and states.intersection(root._scope or ()):
            return root
    return None


def _each_names(system) -> list:
    """the names of the step code (`@Solver.procedure(mode="each")`) of `system`"""
    return [n for n, (_, _, mode) in system.collect_procedures().items() if mode == "each"]


def _laid_out(children) -> list:
    """every problem laid out under `children`, at any depth"""
    out = []
    for child in children:
        out.append(child)
        out.extend(_laid_out(child._children))
    return out


def _marching_children(problem) -> list:
    """the names of the problems laid out under `problem` whose march is put back before `problem`
    reads its answer: a simulate that puts back (its default), or a problem under which one does, or
    which puts back a march laid out under it (named by the child of `problem` they are under)"""
    if problem.verb == "simulate":
        return []  # (it marches itself: its values are its run's)
    names = [
        c.name
        for c in problem._children
        if (c.verb == "simulate" and c._revert)
        or (c.verb != "simulate" and (_marching_children(c) or (c._revert and _marches(c))))
    ]
    return list(dict.fromkeys(names))


def _marches(problem) -> bool:
    """`problem` or a problem laid out under it marches (kept or put back)"""
    return problem.verb == "simulate" or any(_marches(c) for c in problem._children)


def _states(system) -> dict:
    """``{address: path}`` of the states `system` reaches: each integrator's integrated field and each
    dynamic component's state (what a march moves over time)"""
    out = {}
    for prefix, comp in graph.walk(system):
        for trn in graph.schema(type(comp)).integrators.values():
            try:
                ref = graph.locate(comp, trn.var)
            except KeyError:
                continue
            if isinstance(getattr(ref, "address", None), tuple):
                out[ref.address] = prefix + trn.var
        for name in getattr(comp, "dynamic_state_vars", None) or ():
            out[(graph.uid(comp), name)] = prefix + name
    return out


def _note(reads, gids, label) -> bool:
    """add the addresses of `gids` to `reads` (address -> what reads it) as read by `label`: whether
    one was new"""
    grew = False
    for g in gids:
        address = graph.address(g)
        if address is not None and address not in reads:
            reads[address] = label
            grew = True
    return grew


def _feeders(plan, system, every, marched) -> list:
    """``(what it is, its owner, its name, of the pre phase)`` of the code of `plan` (a run's) that may
    feed what a problem reads: the selected signals and procedures of the pre phase; with `every`,
    those of every phase too (post signals, post procedures, step code); and the integrators of
    `system` where a march runs (`marched`)"""
    feeders = []
    for sig in (getattr(plan, "signals", None) or {}).values():
        decl, owner = getattr(sig, "signal", None), getattr(sig, "system", None)
        pre = sig.mode in ("pre", "both")
        if decl is not None and owner is not None and (every or pre):
            feeders.append((f"the signal {decl.name!r}", owner, decl.name, pre))
    procedures = dict(getattr(plan, "_procedures", None) or {})
    for name, fn in procedures.items():
        feeders.append((f"the procedure {name!r}", fn.__self__, name.rsplit(".", 1)[-1], True))
    if every:  # (and the post phase's, and the step code)
        for kind in ("_post_procedures", "_each_procedures"):
            for name, fn in (getattr(plan, kind, None) or {}).items():
                if name not in procedures:
                    procedures[name] = fn
                    feeders.append((f"the procedure {name!r}", fn.__self__, name.rsplit(".", 1)[-1], False))
    for _, comp in graph.walk(system) if marched else ():  # (from its rate)
        for name in graph.schema(type(comp)).integrators:
            feeders.append((f"the integrator {name!r}", comp, name, True))
    return feeders


def _reads(amap, owner, name):
    """what `name` of `owner` reads through every property, from the arrangement map `amap`; resolved
    alone (`addresses`) for an object outside it"""
    from engforge.access import addresses

    try:
        return amap.reads(owner, name)
    except KeyError:
        return addresses(owner, name)


def _close(reads, feeders, amap):
    """grow `reads` (address -> what reads it) through `feeders` (`_feeders`, their rows from the
    arrangement map `amap`) to the fixed point: what feeds an address read is read too. Returns
    ``(the feeder's label, its Refusal, the address read it writes or None)`` for the first of the
    pre phase the map cannot follow that may feed what is read (one whose writes reach it, or whose
    writes are not known, where anything is read), else
    None. Code of the other phases the map cannot follow is not followed (step code that reads a
    table to give its runs is no reader), and nothing feeds a problem that reads no address of the
    system"""
    from engforge.access import Refusal, written

    fed, unfollowed = [], []
    for label, owner, name, pre in feeders:
        try:
            r = _reads(amap, owner, name)
            try:
                w = amap.writes(owner, name)
            except KeyError:
                w = written(owner, name)
        except KeyError:
            continue
        if not isinstance(w, Refusal):
            w = {graph.address(g) for g in w}
        if isinstance(r, Refusal) or isinstance(w, Refusal):
            if pre:
                unfollowed.append((label, r if isinstance(r, Refusal) else w, None if isinstance(w, Refusal) else w))
            continue
        fed.append((r, w))
    grew = True
    while grew:  # (what feeds what is read, to the fixed point)
        grew = False
        for r, w in fed:
            hit = next((reads[a] for a in w if a in reads), None)
            if hit is not None and _note(reads, r, hit):
                grew = True
    for label, refusal, writes in unfollowed:
        if writes is None and reads:
            return (label, refusal, None)
        hit = next((a for a in writes or () if a in reads), None)
        if hit is not None:
            return (label, refusal, hit)
    return None


def _state_read(system, text, own=(), marched=None):
    """the path of the first state `system` reaches that the expression `text` reads (through every
    property it names), not one of `own` (addresses), and, where `marched` is given (the uids of what
    runs marched), one of those; None when it reads none; the access map's `Refusal` where it cannot
    follow a property it reads"""
    from engforge.access import Refusal, expression_addresses

    states = {a: p for a, p in _states(system).items() if marched is None or a[0] in marched}
    if not states:
        return None
    got = expression_addresses(system, text)
    if isinstance(got, Refusal):
        return got
    for g in got:
        a = graph.address(g)
        if a in states and a not in own:
            return states[a]
    return None


def _state_fed(system, plan, text, own=(), marched=None):
    """the path of the first state `system` reaches, not one of `own` (and, where `marched` is given,
    one of what runs marched), that the expression `text` reads through every property it names and
    every selected signal and procedure of `plan` (a run's, every phase) that feeds what it reads (a
    field a post signal copies from a state); the `Refusal` of what the map cannot follow and may feed
    it; None when it reads none"""
    from engforge.access import Refusal, expression_addresses

    states = {a: p for a, p in _states(system).items() if marched is None or a[0] in marched}
    if not states:
        return None
    got = expression_addresses(system, text)
    if isinstance(got, Refusal):
        return got
    reads = {}
    _note(reads, got, text)
    unknown = _close(reads, _feeders(plan, system, True, False), arrangement_map(system, plan))
    for a in reads:
        if a in states and a not in own:
            return states[a]
    return unknown[1] if unknown is not None else None


def _given_addresses(problem) -> frozenset:
    """the addresses `problem` sets itself, by what it was built with: its unknowns named with
    ``vars=`` and its inputs (a steady solve, ``steady=``, sets every state)"""
    from engforge.inputs import split_group_key

    system, out = problem.system, set()
    if problem._given.get("steady") not in (None, False):
        return frozenset(_states(system))
    paths = [k for key in problem._inputs_of(problem._given) for k in split_group_key(key)]
    paths += [name for name in names(problem._given.get("vars")) if "*" not in name]
    for path in paths:
        try:
            ref = graph.locate(system, path)
        except KeyError:
            continue
        if isinstance(getattr(ref, "address", None), tuple):
            out.add(ref.address)
    return frozenset(out)


def _cannot_follow(refusal) -> str:
    """why the access map cannot follow a function, and where (its `Refusal` without the fix, which a
    message says once)"""
    from engforge.access import REASONS

    return f"{REASONS.get(refusal.reason, refusal.reason)} ({refusal.where})"


def _refuse_transient_through(
    child, option, text, value, runs, plan=None, others=(), reader=None, marches=None
):
    """a problem reads `child.value` (by its `option`, `text`): refused where `value` reads a state
    that `child` does not march itself but the runs below it (`runs`: their paths, ``inner.runs``, or
    ``{label: keys}`` of runs laid out) march over time and put back (`marches`: each run's path or
    label -> the uids of what it marched; a state none of them marched is read as it is). At
    `child`'s answer that state holds where `child` started: the value is its runs', read from the
    record by their label (only the runs that marched that state; runs of several labels, by the
    pattern that matches them and none of the others), with a key for each loop below that ran them
    at several of its steps (`reader`: the run of the problem that reads, whose record says so). What
    `value` reads is followed through the properties it names, and, once `child` ran (`plan`, its
    run's), through its selected signals and procedures of every phase (a field a post signal copies
    from a state)."""
    # (here, not at the top: problem.py imports this module)
    from engforge.problem.problem import _queries, _record_keys

    if child.verb == "simulate":
        return
    own = _given_addresses(child)
    marched = frozenset().union(*marches.values()) if marches is not None else None
    if plan is not None:
        found = _state_fed(child.system, plan, value, own, marched)
    else:
        found = _state_read(child.system, value, own, marched)
    if found is None:
        return
    if marches is not None and isinstance(found, str):  # (the runs that marched the state it reads)
        state = next((a[0] for a, p in _states(child.system).items() if p == found), None)
        if isinstance(runs, dict):
            left = {label: k for label, k in runs.items() if state in marches.get(label, ())}
            others = sorted(set(others) | {label for label in runs if label not in left})
        else:
            left = [p for p in runs if state in marches.get(p, ())]
            others = sorted(set(others) | {p.rpartition(".")[2] for p in runs if p not in left})
        runs = left or runs
    at = child.name
    if isinstance(runs, dict):  # (laid out: the keys that reach them, known from what is laid out)
        keys = dict(runs)
    else:
        labels = list(dict.fromkeys(p.rpartition(".")[2] for p in runs))
        keys = {label: _record_keys(reader, label) for label in labels}
    if not keys:
        keys = {"runs": []}
    reads = _queries(dict.fromkeys(keys, None), value, others, keys)
    if not isinstance(found, str):  # (the map cannot follow it: whether it reads a state is unknown)
        raise IllegalArgument(
            f"{option}={text!r}: {at}.{value} may read a state that {at}'s runs march and put back, and "
            f"the map cannot follow it ({_cannot_follow(found)}). State what it reads and writes "
            f"({found.hint}), or read the runs in the record by their label: {reads}"
        )
    raise IllegalArgument(
        f"{option}={text!r}: {at}.{value} is evaluated over time (it reads the state {found}), and the "
        f"{child.verb} {at} does not march: its runs ({', '.join(keys)}) march {found} and put it back, "
        f"so at {at}'s answer it holds where {at} started. Read it from those runs, in the record by "
        f"their label: {reads}"
    )
