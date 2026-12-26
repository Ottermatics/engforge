"""What a run compiles, and how, in two parts: the binding of an arrangement of the tree (the references
of its parts and its selection: `binding.bind`), kept on its system for every run on that arrangement
(`_kept`, `_keep`, `VERIFY_JIT`), and the plan of one run (`Plan`, `run.plan`), built by `compile` (a
function of the run) from the binding and what the run is given. Its pre pass is laid out at every
build from the rows of its contexts (`_lay_out_pre_pass`, `PrePass`, `Block`): each context after
every context that writes what it reads, a loop's members together. Also the layout an x is written
through (`Layout`, `LiftRef`)."""

import os
import re
from collections import OrderedDict
from collections.abc import Mapping
from typing import NamedTuple

from engforge import access
from engforge.binding import bind, bind_records, declared, Declared, excluded, has_side, parts, sides_of
from engforge.expressions import FUNCTIONS, ExpressionError, parse as parse_expression
from engforge.limits import SIDES, locate, margin, refuse_comparison, shown
from engforge.problem.options import asked, IllegalArgument
from engforge.problem.graph import graph, is_collection, WIDE
from engforge.selection import matcher
from engforge.system_reference import Ref, RefFan


#: ENGFORGE_VERIFY=jit: a binding taken from the kept ones is checked against one bound again from
#: the tree, and a difference raises CompileCacheError (a check of the cache, slow)
VERIFY_JIT = "jit" in os.environ.get("ENGFORGE_VERIFY", "").replace(" ", "").split(",")


#: the bindings kept on a root; the one used least recently goes first
KEPT_BINDINGS = 8

#: the layouts of pre passes kept for a build of the same classes in the same arrangement with the same
#: steps (`_lay_out_pre_pass`); the oldest goes first
KEPT_LAYOUTS = 64
_LAID = {}
_UNSEEN = object()


class CompileCacheError(AssertionError):
    """a binding kept for an arrangement differs from the one the tree gives (ENGFORGE_VERIFY=jit)"""


def _is_field(ref) -> bool:
    """a reference to an attrs field of a component (not a property, a function or a dict)"""
    return isinstance(ref, Ref) and ref.attr_type is not None and not ref.use_dict


def _leaves(target) -> list:
    """the references a signal target writes: one, or every member of a collection"""
    return list(target.leaves()) if isinstance(target, RefFan) else [target]


class Layout:
    """a problem's state vector: its unknowns in order, each with the reference that holds it.
    The only place an x meets the model: `scatter(x)` writes the vector (inside
    `kernel.bring_to`, which settles the system there) and `gather()` reads it, by
    position. A reference is an address (system_reference.Ref), so a new kind of unknown is a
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
        """`scatter`, the writes marked while mapping as `kind`'s (the solver's, the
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
    """a lifted unknown's handle on the OUTER problem. The outer optimizer drives it, but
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
        # write the field, just before the child runs (mapping: marked as the lifted unknown's)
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


def _state_name(int_name: str, inst) -> str:
    """an integrated field's path from the system: the integrator's own path (``tank.hi``) with its
    field (``h``) in place of its name, ``tank.h``"""
    head, dot, _ = int_name.rpartition(".")
    return f"{head}.{inst.var}" if dot else inst.var


def _declared_bounds(system, path, selection):
    """the declared (min, max) of the unknown at `path` on `system`, for a lifted unknown the outer
    optimizer must bound (differential evolution needs both): those it gives, as an unknown named at the
    call has them, and those declared on it that its child asks for (`selection`); None where there is
    none. One that is no number is refused, and a path that names nothing raises (`graph.locate`)."""
    address = graph.locate(system, path).address
    found = {side: [] for side in SIDES}
    for one in declared(system):
        if one.of is None or one.of.kind == "states":
            continue
        gives = one.of.kind == "unknowns"
        of = one.inst.var if gives else one.inst.what
        if getattr(of, "address", None) != address or not has_side(one, selection, named=gives):
            continue
        limit = one.inst.limits[one.side]
        if limit is not None:
            _number_to_lift(path, one.path, limit)
            found[one.side].append(limit)
    return max(found["min"], default=None), min(found["max"], default=None)


def _number_to_lift(path, name, limit):
    """refuse the limit `name` of the unknown a child lifts at `path` where it is no number"""
    if not isinstance(limit, (int, float)):
        raise IllegalArgument(
            f"lift={path!r}: its limit {name} is read as the solve goes ({_shown_limit(limit)}), and the "
            f"solve around takes numbers for the limits of an unknown it drives for a problem inside it. "
            f"Leave that limit out (tags='!{name}'), or solve for {path} in that problem"
        )


def _shown_limit(limit) -> str:
    """what a side reads, in words: a path or an expression, else a function"""
    if not isinstance(limit, Ref):
        return shown(limit)
    if not limit.key_override:
        return repr(limit.key)
    return repr(limit.key.__name__) if hasattr(limit.key, "refs") else "a function"


# Kept bindings: a problem's references (binding.bind) are bound once per arrangement of its root
# and what it asks for, and kept on the root, so the next problem on the same takes them instead
# of walking and binding the tree again. What a problem makes of a binding (its unknowns, objective
# and equations, constraints) is its own and made every time.


def _arrangement(system):
    """what a binding of `system` rests on among its objects: every object it reaches by name, uid
    and tag (an empty slot by name), the members of every collection among them (a signal into one
    fans to each member, wide or not), whether a collection is wide and the current member of one
    that is not, a state-space part's states, inputs and outputs, and which of each object's
    declarations are active; last, every other slot or member that holds one of the objects, by its
    path and the object's uid (a declaration's path through it reaches that object). None when an
    object makes its references from what it computes (``volatile_references``)"""
    out, others = [], []
    for prefix, comp in graph.walk(system, members=True, empty=True, others=others):
        if comp is None:
            out.append((prefix, None))
            continue
        if getattr(comp, "volatile_references", False):
            return None
        out.append((prefix, graph.uid(comp), comp.tag))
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
    if others:
        out.append(("", "others", tuple((path, graph.uid(comp)) for path, comp in others)))
    return tuple(out)


def _binding_key(sesh, selection):
    """the key a binding for `sesh`, asking for `selection`, is kept under on its root: the classes and the
    expression functions (the generation of each: a reference to an expression holds the functions it
    calls), the arrangement of its objects, the selection and whether it binds dynamics; None when no
    binding of it is kept"""
    arrangement = _arrangement(sesh.system)
    if arrangement is None:
        return None
    return ((graph.generation, FUNCTIONS.generation), arrangement, selection.key, bool(sesh.check_dynamics))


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
    """keep `bound` on `system` under `key`, with the layouts of the pre passes built on it and its
    arrangement map (`_lay_out_pre_pass`, `arrangement_map`: id(binding) -> [binding, {steps:
    layout}, map]), in place of one kept there since it was looked up (by a problem model code opened
    during the build). It goes with the object (its
    references hold the objects: kept anywhere else, it would keep them alive); a copy is another
    object (another uid) and keeps its own (`TabulationMixin.__getstate__` leaves these out of a
    copy)."""
    u = graph.uid(system)
    store = system.__dict__.get("_bindings")
    if store is None or store[0] != u:
        store = system.__dict__["_bindings"] = (u, OrderedDict(), {})
    store[2].pop(id(store[1].pop(key, None)), None)
    store[1][key] = bound
    while len(store[1]) > KEPT_BINDINGS:
        store[2].pop(id(store[1].popitem(last=False)[1]), None)


def _own(bound) -> tuple:
    """a problem's own copy of a binding: the tables a problem changes (its selection named at the
    call, the unknowns it leaves to the problems around it) are its own; the references in them are
    shared"""
    records, numbers, solver = bound
    solver = dict(solver)
    for part in ("attrs", "type"):
        solver[part] = {k: v.copy() for k, v in solver[part].items()}
    for part in ("limits", "missing"):
        solver[part] = dict(solver[part])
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
    plain = (str, int, float, bool, frozenset)
    if kept is made or (type(kept) is type(made) and isinstance(kept, plain) and kept == made):
        return None
    return f"{path}: {kept!r} is not {made!r}"


class Block:
    """a block of a pass laid out from the rows (`access.blocks`): its steps in declared order, each
    ``("signal", signal, root)`` or ``("procedure", name, bound method)``; whether it is a loop; and,
    for a loop, the fields its members write ``(object, name)``, which a round of them must leave as
    they were for the loop to be at rest"""

    __slots__ = ("steps", "loop", "fields")

    def __init__(self, steps, loop, fields=()):
        self.steps, self.loop, self.fields = steps, loop, fields


class PrePass:
    """the pre pass of a build (`_lay_out_pre_pass`). `signals`: each selected pre signal in
    declaration order, with the root its target copies when it copies a field (the root of its
    class, `_aliases`), else None (the signal reads its source and writes its target, `apply`).
    `steps`: the pre signals and the pre procedures in the declared order (the signals as declared,
    then the procedures, parents before children), each ``("signal", signal, root)`` or
    ``("procedure", name, bound method)``. `order`: the steps in the order of their blocks, or None
    where a row is not known (the pass runs as declared); `loops`: whether a block is a loop.
    Made when first read: `blocks`, the steps laid out in blocks (`Block`), None where a row is not
    known; `contexts`, each step as ``(label, owner, name, step)``, to name the row at fault when the
    check finds the blocks' order wrong."""

    __slots__ = ("signals", "steps", "order", "loops", "_laid", "_blocks")

    def __init__(self, signals, steps, laid, order, loops):
        self.signals, self.steps, self._laid, self.order, self.loops = signals, steps, laid, order, loops
        self._blocks = None

    @property
    def blocks(self):
        if self._laid is None:
            return None
        if self._blocks is None:
            out = []
            for members, loop in self._laid:
                fields = ()
                if loop:  # what a round of its members must leave as it was
                    at = {}
                    for i in members:
                        for f in _fields_of(self.steps[i]):
                            at.setdefault((id(f[0]), f[1]), f)
                    fields = tuple(at.values())
                out.append(Block(tuple(self.steps[i] for i in members), loop, fields))
            self._blocks = tuple(out)
        return self._blocks

    @property
    def contexts(self):
        out = []
        for step in self.steps:
            obj, name = _context_of(step)
            out.append((f"{type(obj).__name__}.{name}", obj, name, step))
        return tuple(out)


def _context_of(step):
    """``(owner, name)`` of a step of the pass: a signal's system and declaration, a procedure's object
    and its own name"""
    if step[0] == "signal":
        return step[1].system, step[1].signal.name
    return step[2].__self__, step[1].rsplit(".", 1)[-1]


def _fields_of(step):
    """the fields ``(object, name)`` a step writes now: a signal's targets, a procedure's row's writes"""
    if step[0] == "signal":
        return [(t.comp, t.key) for t in _leaves(step[1].target)]
    obj, name = _context_of(step)
    writes = access.written(obj, name)
    if isinstance(writes, access.Refusal):
        return []
    return [(graph.instance(u), n) for u, n in map(graph.address, sorted(writes))]


def _layout_key(sesh, key, steps):
    """what a layout rests on, for a build whose binding is kept under `key` (`_binding_key`): the
    classes of the objects in the arrangement, each with the position its uid first came at, the
    other slots and members that hold one, each with its object's position (which paths reach one
    object), and the steps (each signal by its name, its owner's position and the position of the
    root it copies, each procedure by its name); None where an object of a step is not in the
    arrangement"""
    first = {}
    shape = []
    for entry in key[1]:
        if type(entry[1]) is int:  # (path, uid, tag): the steps say what a tag leaves out
            obj = graph.instance(entry[1])
            shape.append((entry[0], type(obj), first.setdefault(entry[1], len(first))))
        elif len(entry) == 4 and isinstance(entry[1], bool) and isinstance(entry[3], int):  # a member
            obj = graph.instance(entry[3])
            shape.append((entry[0], entry[1], entry[2], type(obj), first.setdefault(entry[3], len(first))))
        elif entry[1] == "others":  # (last: each of their objects has its position)
            shape.append(tuple((path, first[u]) for path, u in entry[2]))
        else:
            shape.append(entry)
    names = []
    for step in steps:
        if step[0] == "procedure":
            names.append(step[1])
            continue
        sig, root = step[1], step[2]
        owner = first.get(sig.system.__dict__.get("_uid"))
        if owner is None:
            return None
        at = None
        if root is not None:
            at = first.get(root.comp.__dict__.get("_uid"))
            if at is None:
                return None
            at = (at, root.key)
        names.append((sig.signal.name, owner, at))
    return (key[0], tuple(shape), tuple(names))


def _row_of_step(step, obj, name, amap):
    """``(reads, writes)``, the addresses a step of the pass reads and writes on the live objects (the
    run's arrangement map, `amap`), or None where its row is not known: the rule refuses it (or a
    property on its reach), it runs a problem (what that writes is in no row: a verb on its reach as
    the live objects have it, or a stated row whose source may run one), or a path goes through a
    component held in a field that is no slot (it can be held anew with no structure event). A
    signal's row is read off its references, which are what it reads and writes until the next
    build: its targets; the root it copies (a field-to-field signal), the reach of the property it
    copies on the object holding it (None where its source is no getter of the arrangement), or, for a
    function (a source given at the call), the reach of the references it keeps (`refs`: an
    expression's; None where it keeps none: what it reads is not known)."""
    if step[0] == "signal":
        sig, root = step[1], step[2]
        writes = frozenset(graph.gid(t.comp, t.key) for t in _leaves(sig.target))
        if root is not None:
            return frozenset((graph.gid(root.comp, root.key),)), writes
        if sig.source.key_override:
            reads = _reach_of(getattr(sig.source.key, "refs", None), amap)
            return None if reads is None else (reads, writes)
        obj, name = sig.source.comp, sig.source.key
    try:
        reads = amap.reads(obj, name)
    except KeyError:  # (a source that is no getter of the arrangement: a dict's item)
        return None
    if isinstance(reads, access.Refusal) or amap.unsteady(obj, name) or amap.opens(obj, name):
        return None
    if step[0] == "signal":
        return reads, writes
    writes = amap.writes(obj, name)
    return None if isinstance(writes, access.Refusal) else (reads, writes)


def _reach_of(refs, amap):
    """the addresses the references `refs` read on the live objects (the run's arrangement map,
    `amap`): a field's own, a property's reach; None where `refs` is None or a reach is not known
    (as for a step's own row: `_row_of_step`)"""
    if refs is None:
        return None
    reads = set()
    for ref in refs:
        if _is_field(ref):
            reads.add(graph.gid(ref.comp, ref.key))
            continue
        try:
            reach = amap.reads(ref.comp, ref.key)
        except KeyError:
            return None
        if isinstance(reach, access.Refusal):
            return None
        if amap.unsteady(ref.comp, ref.key) or amap.opens(ref.comp, ref.key):
            return None
        reads |= reach
    return frozenset(reads)


def declared_at_call(inst) -> bool:
    """the declaration instance `inst` was declared for a run at its call (a simulate's point gives
    it: `trace.Trace.declare`), not by a class: no class holds its declaration"""
    return not hasattr(inst.class_attr, "config_cls")


def arrangement_map(system, plan):
    """the access map of `system` (`access.ArrangementMap`), kept with the binding a run's `plan`
    was built on for it (`plan._kept`: the same objects held the same way); else made for the
    call"""
    held, key, bound = plan._kept
    store = system.__dict__.get("_bindings") if held is system and key is not None else None
    mine = store[2].get(id(bound)) if store is not None else None
    if mine is not None and mine[0] is bound and mine[2] is not None:
        return mine[2]
    amap = access.ArrangementMap(system)
    if store is not None:
        if mine is None or mine[0] is not bound:
            mine = store[2][id(bound)] = [bound, {}, None]
        mine[2] = amap
    return amap


def _lay_out_pre_pass(sesh, key=None, bound=None) -> PrePass:
    """the pre pass of a build: the selected pre signals in declaration order (`PrePass.signals`),
    and the signals and the pre procedures laid out in blocks from their rows (`access.blocks`): a
    context after every context that writes what it reads, a loop's members together, ties in the
    declared order (the signals as declared, then the procedures, parents before children; a
    procedure once, however many names reach its object). The blocks are kept per class arrangement
    (`_layout_key`, `_LAID`) where the build's binding is kept under `key`: a build of the same
    classes held the same way resolves no row; and with the binding `bound` kept under `key` (the
    same objects held the same way), per steps. A pass with a signal declared at the call
    (`declared_at_call`: its row is its source's, no class's) is laid out for its build and not
    kept."""
    aliases = sesh.plan._aliases
    signals = []
    for sig in ((sesh.plan._sys_refs.get("attrs") or {}).get("signal.signal") or {}).values():
        if sig.mode not in ("pre", "both"):
            continue
        root = None
        if aliases and _is_field(sig.source):
            leaves = _leaves(sig.target)
            root = aliases.get(leaves[0].address) if leaves else None
        signals.append((sig, root))
    steps = [("signal", sig, root) for sig, root in signals]
    once = set()
    for name, fn in sesh.plan._procedures.items():
        own = (id(fn.__self__), name.rsplit(".", 1)[-1])
        if own not in once:
            once.add(own)
            steps.append(("procedure", name, fn))
    steps = tuple(steps)
    sign = mine = None
    if any(declared_at_call(sig) for sig, _ in signals):
        key = None  # (laid out for this build)
    if key is not None:  # (the layouts kept with the binding: `_keep`)
        sign = tuple(s[1] if s[0] == "procedure" else id(s[1]) for s in steps)
        mine = sesh.system.__dict__["_bindings"][2].get(id(bound))
        found = mine[1].get(sign) if mine is not None and mine[0] is bound else None
        if found is not None:
            laid, flat, loops = found
            order = None if laid is None else steps if flat is None else tuple(steps[i] for i in flat)
            return PrePass(tuple(signals), steps, laid, order, loops)
    kept = _layout_key(sesh, key, steps) if key is not None and steps else None
    found = _LAID.get(kept, _UNSEEN) if kept is not None else _UNSEEN
    if found is _UNSEEN:
        amap = arrangement_map(sesh.system, sesh.plan) if steps else None
        laid = access.blocks([_row_of_step(step, *_context_of(step), amap) for step in steps])
        flat = None
        if laid is not None:
            flat = tuple(i for members, _ in laid for i in members)
            flat = None if flat == tuple(range(len(steps))) else flat  # (None: the declared order)
        found = (laid, flat, laid is not None and any(loop for _, loop in laid))
        if kept is not None:
            _LAID[kept] = found
            while len(_LAID) > KEPT_LAYOUTS:
                _LAID.pop(next(iter(_LAID)))
    if key is not None:
        mine = sesh.system.__dict__["_bindings"][2].get(id(bound))
        if mine is None or mine[0] is not bound:
            mine = sesh.system.__dict__["_bindings"][2][id(bound)] = [bound, {}, None]
        mine[1][sign] = found
    laid, flat, loops = found
    order = None if laid is None else steps if flat is None else tuple(steps[i] for i in flat)
    return PrePass(tuple(signals), steps, laid, order, loops)


def problem_map(run):
    """the access map of a run's system as a networkx graph (`Problem.map`), from its arrangement map
    (`arrangement_map`) and its pre pass. A node per context (a getter, procedure or declaration of
    one of its objects) and per address, each named by its path (``"comp.x"``; the system's own by
    its name): a getter's node is its property's address. Edges, `kind`: ``reads`` (an address ->
    what reads it with its own row), ``writes`` (a context -> what it writes), ``feeds`` (a context
    of the pre pass -> one that reads what it writes); what an address influences is what it reaches.
    A node has its `kind` (field, slot, property, signal, procedure, unknown...) and `cls` (its
    object's class); a function the rule cannot follow has its `refused` reason; a context of a pre
    pass laid out in blocks has its `block` (the place of its block in the pass's order) and `loop`."""
    import networkx as nx
    from engforge.problem.graph import MEMBERS

    amap = arrangement_map(run.system, run.plan)
    paths = graph.paths(run.system)
    M = nx.DiGraph()

    def label(obj, name):
        at = paths.get(id(obj))
        return f"{at}.{name}" if at else name

    def address(g):
        u, name = graph.address(g)
        obj = graph.instance(u)
        node = label(obj, name)
        if node not in M:
            try:
                kind = "members" if name == MEMBERS else access._link(type(obj), name)[0]
            except access._Refused:
                kind = "unknown"
            M.add_node(node, kind=kind, cls=type(obj).__name__)
        return node

    for obj, name in amap.contexts:
        node = label(obj, name)
        decl = graph.G.nodes.get(("decl", type(obj), name))
        M.add_node(node, kind=decl["kind"] if decl is not None else "property", cls=type(obj).__name__)
        direct = amap.direct(obj, name)
        if isinstance(direct, access.Refusal):
            M.nodes[node]["refused"] = direct.reason
            continue
        for g in direct:
            read = address(g)
            if read != node:
                M.add_edge(read, node, kind="reads")
        for g in amap.writes(obj, name):
            M.add_edge(node, address(g), kind="writes")
    pre = run.plan._pre_pass
    if pre is not None:
        names = [label(*_context_of(step)) for step in pre.steps]
        for name, step in zip(names, pre.steps):
            if name in M:
                continue
            # a signal declared at the call (no class declares it): a node of its own, with what its
            # row reads (where it is known) and what it writes
            M.add_node(name, kind=step[0], cls=type(_context_of(step)[0]).__name__)
            row = _row_of_step(step, *_context_of(step), amap)
            for g in row[0] if row is not None else ():
                M.add_edge(address(g), name, kind="reads")
            for obj, field in _fields_of(step):
                M.add_edge(name, address(graph.gid(obj, field)), kind="writes")
    if pre is not None and pre._laid is not None:
        for k, (members, loop) in enumerate(pre._laid):
            for i in members:
                M.nodes[names[i]]["block"], M.nodes[names[i]]["loop"] = k, loop
        rows = [_row_of_step(step, *_context_of(step), amap) for step in pre.steps]
        for i, ri in enumerate(rows):
            for j, rj in enumerate(rows):
                if ri and rj and i != j and ri[1] & rj[0]:
                    M.add_edge(names[i], names[j], kind="feeds")
    return M


def _rate_plan(run, intl_refs) -> tuple:
    """a march's rates laid out once per build and set of states: (the states, the build's tables,
    each state's position by name, (position or None, integrator) in declaration order, (name,
    component) of each dynamic component, (position, its mins, its maxes) of each state with a limit the
    problem has (`limits_of`), each a number or the reference that reads it)"""
    plan = run.root.plan
    index = {p: i for i, p in enumerate(intl_refs)}
    integrators = [(index.get(_state_name(name, inst)), inst) for name, inst in plan.integrators.items()]
    limited = [(i, *found) for i, found in enumerate(limits_on(plan, intl_refs.values())) if found]
    return (
        intl_refs, plan._sys_refs, index, tuple(integrators), tuple(plan.dynamic_comps.items()), tuple(limited)
    )


class Held(NamedTuple):
    """a side of a limit a problem has (`limits_of`)"""

    name: str  #: ``x.min``, ``strong.max``
    side: str  #: ``min`` or ``max``
    what: object  #: the reference of what is limited
    limit: object  #: a number, or the reference that reads it
    of: object  #: the address of the quantity it is of (`_quantity`), None where that is no field
    giver: Declared  #: what gives it: an unknown, a state or a limit

    @property
    def said(self) -> str:
        """what it is, as a message names it"""
        if self.giver.kind != "limits":
            return f"the {self.side} of {self.giver.path}"
        decl = self.giver.inst.solver
        return f"{self.name} ({shown(decl.what)} {'>=' if self.side == 'min' else '<='} {shown(decl.limits[self.side])})"


def _quantity(plan, ref):
    """the address of the quantity `ref` is a name of: the field no signal of the problem writes, for the
    fields its field-to-field signals make one (`_signal_classes`)"""
    return plan._aliases.get(ref.address, ref).address


def limits_on(plan, refs) -> list:
    """``(its mins, its maxes)`` of the field each of `refs` is, among the limits a problem has (`Plan.limits`),
    each a number or the reference that reads it; None where it has none"""
    held = {}
    for one in plan.limits:
        if one.of is not None:
            held.setdefault(one.of, {side: [] for side in SIDES})[one.side].append(one.limit)
    found = [held.get(_quantity(plan, ref)) for ref in refs]
    return [sides and (tuple(sides["min"]), tuple(sides["max"])) for sides in found]


def limits_of(run) -> tuple:
    """the sides of limits the problem has (`Held`, `binding.has_side`): those its unknowns and its states
    give, then those declared on their own. One that goes through an empty slot is out, among what the
    problem says is missing"""
    sesh = run.root
    plan, refs = sesh.plan, sesh.plan._sys_refs
    out = []

    def hold(side, what, field):
        limit = side.inst.limits[side.side]
        if limit is None or what is None:
            refs["missing"][side.path] = "warn"
        else:
            out.append(Held(side.path, side.side, what, limit, _quantity(plan, what) if field else None, side.of))

    at_call = {"unknowns": plan._named_vars, "states": sesh._point_traces or ()}
    for path, ref in {**plan.problem_opt_vars, **plan.integrator_var_refs}.items():
        for side in refs["limits"].get(path, ()):
            if has_side(side, sesh.selection, named=path in at_call[side.of.kind]):
                hold(side, ref, True)
    declared_so = {side.path: side for sides in refs["limits"].values() for side in sides if side.of.kind == "limits"}
    for name in plan.problem_limits:
        what = declared_so[name].inst.what
        hold(declared_so[name], what, _is_field(what))
    return tuple(out)


def _read_option(option, text):
    """the expression `text` given as `option` (obj=, zeros=): IllegalArgument when it cannot
    be read"""
    try:
        read = parse_expression(text)
        if read.compares:
            refuse_comparison(text, f"{option}={text!r}")
    except ExpressionError as error:
        raise IllegalArgument(f"{option}={text!r}: {error}") from None
    except ValueError as error:
        raise IllegalArgument(str(error)) from None
    return read


def _is_value_of(system, name) -> bool:
    """`name` is a field, a property or a slot of `system`"""
    return graph.schema(type(system)).named(name) is not None


def _names_nothing(option, text, name, system) -> str:
    return (
        f"{option}={text!r}: {name} names no field, property or slot of {type(system).__name__} "
        f"(a run's value is named by its label and the value: {name}.<value>)"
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


def _with_key(text, path, key) -> str:
    """`text` with the key `key` (``inner=-1``) in the bracket right after each `path` in it"""
    rx = re.compile(rf"(?<![\w.*]){re.escape(path)}(\[([^\[\]]*)\])?")

    def put(m):
        inside = m.group(2)
        return f"{path}[{inside}, {key}]" if inside is not None else f"{path}[{key}]"

    return rx.sub(put, text)


def _record_column(root, path, label, column, keys, text):
    """the column `column` of the runs labelled `label` (a pattern: every label it matches) in the
    record of the problem run outermost, at the steps `keys` say, by default the step of `root` and of
    each problem around it: a `Column`. A refusal names a spelling that reads them (`text`: the
    expression as written; `path`: the column in it)"""
    from engforge.problem.kernel import _loops
    from engforge.results import Refused

    record = root._record
    if record is None:
        raise ExpressionError(f"{path}: no run is recorded here: a run's record is made by the problem that runs it")
    try:
        return record.column(label, column, keys, _loops(upto=root))
    except Refused as refused:
        if refused.loop is not None:
            last = _with_key(text, path, ", ".join(f"{name}=-1" for name in refused.loop))
            every = _with_key(text, path, ", ".join(f"{name}=:" for name in refused.loop))
            raise ExpressionError(
                f"{path}: {refused.why}: say which: {last} (its last step), {every} (every one)"
            ) from None
        raise ExpressionError(f"{path}: {refused.why}") from None


def get_parent_key(key, look_back_num=1):
    """returns the parent key of the key"""
    if not key:
        return ""
    elif key.count(".") >= look_back_num:
        return ".".join(key.split(".")[:-look_back_num]) + "."
    return ""


class Plan:
    """what a run compiles from its system and its options, kept on the run (`run.plan`): the
    references of the system's parts (`_all_refs`, `_num_refs`, `_sys_refs`, `_volatile_refs`), what
    its selection takes (the procedures, the step code, the aliases of the field-to-field signals), its
    unknowns (`Xref`) and constraints, the pass of its pre signals, a march's rates and state layout.
    A product is absent until the build makes it, except those set here, which a run reads before
    its first build. The views of what it built read the products only."""

    def __init__(self):
        self._structure_seen = None  # the structure epoch the references were built at (None: never)
        # the unknowns, equations and objectives (name -> "min" | "max") the problem was given by name
        # at the call (_named_at_call)
        self._named_vars = ()
        self._named_zeros = ()
        self._named_objs = {}
        # {name: [(option, expression, value)]}: what obj= / zeros= read of the problems it runs at its
        # steps (its children, its step code's, its loop body's)
        self._child_terms = None
        # the unknowns its selection gave that the problems around it solve: left to them (name -> the
        # problem that solves it; _leave_unknowns_around)
        self._left_out = {}
        self._each_procedures = {}  # the selected step code (`@Solver.procedure(mode="each")`)
        # field-to-field signals make one quantity of several fields: {target address: root Ref}, the
        # root being the field no such signal writes; and {another name of an unknown: its own}
        self._aliases = {}
        self._var_alias = {}
        self._bound = {}  # {target address: signal name} written from a property in the pre phase
        self._pre_pass = None  # the pre pass laid out by the build (`_lay_out_pre_pass`, `PrePass`)
        self._kept = (None, None, None)  # (system, key, binding) the build kept (`arrangement_map`)
        self._rate_plan = None  # a march's rates laid out for its build and states (`_rate_plan`)
        self._writes_checked = None  # the build (and kind) `_check_signal_writes` last passed
        self.limits = ()  # the sides of limits the problem has (`limits_of`, `Held`)
        self._constraint_labels = []  # what each of its constraints is, as a message names it
        self._bounded_by = {}  # (position of an unknown, 0 its min or 1 its max) -> the limit that bounds it

    # the views of what the build made: copies of the tables of its references, by kind
    @property
    def ref_attrs(self):
        return self._sys_refs.get("attrs", {}).copy()

    @property
    def attr_inst(self):
        return self._sys_refs.get("type", {}).copy()

    @property
    def dynamic_comps(self):
        return self._sys_refs.get("dynamic_comps", {}).copy()

    # Instances
    @property
    def integrators(self):
        return self.attr_inst.get("time", {}).copy()

    @property
    def solver_inst(self):
        return self.attr_inst.get("solver", {}).copy()

    @property
    def dynamic_state(self):
        return self.ref_attrs.get("dynamics.state", {}).copy()

    @property
    def dynamic_rate(self):
        return self.ref_attrs.get("dynamics.rate", {}).copy()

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
    def problem_limits(self):
        """``{its path: the reference that reads how far a value is inside it}`` of each side of the limits
        declared on their own (``strong.max``)"""
        return self.ref_attrs.get("solver.limit", {}).copy()

    @property
    def signals(self):
        return self.ref_attrs.get("signal.signal", {}).copy()

    @property
    def integrator_var_refs(self):
        """the transient state: the dynamic states and the integrated fields, each under its path
        from the system (two components of one class each have their own)"""
        out = self.dynamic_state
        out.update((_state_name(name, inst), inst.var_ref) for name, inst in self.integrators.items())
        return out

    # X solver variable refs
    @property
    def problem_opt_vars(self) -> dict:
        """solver variables"""
        return self.ref_attrs.get("solver.var", {}).copy()

    @property
    def all_comps(self) -> dict:
        """the references to the components of the system's tree, by path"""
        return self._all_refs["components"]

    @property
    def all_comps_and_vars(self) -> dict:
        refs = self._all_refs
        attrs = refs["attributes"].copy()
        comps = refs["components"].copy()
        attrs.update(comps)
        return attrs

    @property
    def all_system_references(self) -> dict:
        refs = self._all_refs
        out = {}
        out.update(refs["attributes"])
        out.update(refs["properties"])
        return out


# Update Methods
def compile(run, force=False) -> bool:
    """build the problem's declarations and references from the tree as it is now. Does nothing
    and returns False while the structure is the one they were built from. The structure is
    every slot's component, every collection's members and its active item. A build runs model code
    (a part's `internal_references`, a state-space part's `create_dynamic_matricies`), which may
    change what is held, or open a problem on another arrangement and put it back: nothing is kept
    from a build whose structure moved, and the next one builds again."""
    sesh = run.root
    if not force and sesh.plan._structure_seen == graph.structure:
        return False

    if run.log_level < 5:
        run.info(f"compile")

    # what the declarations name is checked against the structure as it is now
    graph.verify(sesh.system)
    seen = graph.structure  # recorded below, once the build is complete

    # a declaration resolves its references when its owner is built: resolve them again so
    # they follow a component that was swapped since
    volatile = False
    for _, conf in parts(sesh.system):
        for kind in ("signals", "solvers", "transients"):
            for inst in (getattr(conf, kind, None) or {}).values():
                inst.compile()
        volatile = volatile or bool(getattr(conf, "volatile_references", False))
    # a component that builds its references from what it has just computed: they are
    # gathered again before every row (see gather_record_refs)
    sesh.plan._volatile_refs = volatile

    # the references of the tree as it is now: one walk (binding.bind) per arrangement of its
    # objects and selection, kept on the root for the next problem on the same (`_kept`)
    fresh = []  # the bindings made for this build, each with its key

    def binding(selection):
        key = None if volatile else _binding_key(sesh, selection)
        bound = _kept(sesh.system, key) if key is not None else None
        if bound is None:
            bound = bind(sesh.system, selection, check_dynamics=sesh.check_dynamics)
            fresh.append((key, bound))
        elif VERIFY_JIT:
            made = bind(sesh.system, selection, check_dynamics=sesh.check_dynamics)
            # (a tree that moved while it was bound again is no measure of the kept binding)
            found = graph.structure == seen and _binding_difference(tuple(bound), tuple(made), "binding")
            if found:
                raise CompileCacheError(
                    f"the binding kept for {sesh.system.identity} differs from the one its tree "
                    f"gives now, at {found}"
                )
        return key, bound

    selection = asked(sesh._slv_kw)
    key, bound = binding(selection)
    named = _parts_named(sesh, bound.solver["out"])
    if named:  # (what a call names is in its problem, with the part that has it)
        selection = selection.bringing(part for _, part in named)
        key, bound = binding(selection)
        for text, part in named:
            if part in bound.solver["out"]:
                raise IllegalArgument(f"{text} is in the part {part}, which tags={str(selection)!r} leaves out")
    sesh.selection = selection
    sesh.plan._all_refs, sesh.plan._num_refs, sesh.plan._sys_refs = _own(bound)
    _named_at_call(sesh)
    refresh_procedures(sesh)
    sesh.update_dynamics()

    # the build has run its model code: where the structure moved under it, its references may name
    # objects the tree does not hold, so its binding and its pre pass are for this build alone
    if graph.structure != seen:
        key = None
    else:
        for its, made in fresh:
            if its is not None:
                _keep(sesh.system, its, made)

    # Problem Variable Definitions: an unknown on any name of a signal class is its root
    sesh.plan._aliases = _signal_classes(sesh)
    sesh.plan._kept = (sesh.system, key, bound)
    sesh.plan._pre_pass = _lay_out_pre_pass(sesh, key, bound)
    _leave_unknowns_around(sesh)
    _refuse_two_roles(sesh)
    sesh.plan.Xref = _condensed_vars(sesh)

    # Loud naming contract: every solver unknown must exist in the refs an x is written
    # through. Naming drift between the solver alias and the records (binding.bind) would drop every
    # x write (jac=0, the solver "converges" to the start value), so fail here instead.
    _refset = sesh.plan.all_comps_and_vars
    # a lifted unknown writes through its LiftRef.apply to a real field, not under its own
    # scoped name, so it is exempt from the records-refset check
    _missing = [
        k for k, r in sesh.plan.Xref.items() if not isinstance(r, LiftRef) and k not in _refset
    ]
    if _missing:
        raise IllegalArgument(
            f"solver var(s) {_missing} missing from the state refset -- "
            f"X writes would be silently dropped (dead gradient). Known "
            f"settable refs: {sorted(k for k in _refset)[:20]}..."
        )

    sesh.plan.limits = limits_of(sesh)
    sesh.plan.constraints = sys_solver_constraints(sesh)
    _diagnose_missing_targets(sesh)
    # only now: a build that raised is tried again by the next compile
    sesh.plan._structure_seen = seen
    return True


def _named_at_call(run):
    """``vars=``, ``obj=`` and ``zeros=`` name this problem's unknowns, objective and equations
    by path. A problem named this way has no other unknown, objective, equation or limit, but those a
    ``tags=`` given at the call asks for; its signals, states and procedures are those with no tag, and
    those such a ``tags=`` asks for. A named part replaces that part of the selection; ``vars=""`` names
    no unknown.

    A named unknown is the one declared on that field (by the path declared or the records' path),
    with every limit declared on it whatever their tags; a field no declaration names is an
    unknown without limits, or with those a dict gives (``vars={"w": {"min": 0, "max": 2}}``). A
    pattern (``*``) names every active declared unknown whose path it matches. What an exclusion of
    ``tags=`` names is not there: no pattern picks it, and naming it in full is refused.

    An entry of ``obj=`` or ``zeros=`` is the declared objective or equation of that name, those active
    that a pattern matches (`_declared_named`), or an expression of the system's paths: an objective is
    minimized (``kind="max"``: maximized; a declared one goes by its own kind), an equation is its value
    equal to zero.

    A simulate's point gives a field a value over time (`trace.Trace`, the run's `_point_traces`
    while the point is open): declared for the run (`Trace.declare`), a `Trace.input` as a signal of
    the pre phase, first in the declared order (what the point gives is its input), a `Trace.rate`
    as an integrator, after the selection's; a field an integrator of the selection marches already
    is refused."""
    from engforge.attr_solver import SolverInstance

    sesh = run.root
    kw, system = sesh._slv_kw, sesh.system
    attrs = sesh.plan._sys_refs["attrs"]
    types = sesh.plan._sys_refs["type"].setdefault("solver", {})
    sesh.plan._named_vars = sesh.plan._named_zeros = ()
    sesh.plan._named_objs = {}
    sesh.plan._child_terms = {}
    first = {}  # the signals given, by table: first in its declared order
    marched = None  # where the states marched already are (a field has one address, whatever path names it)
    for key, given in (sesh._point_traces or {}).items():
        name, inst = given.declare(sesh, key)
        family = "signal" if given.kind == "input" else "time"
        if family == "time":
            if marched is None:
                marched = {r.address for r in sesh.plan.integrator_var_refs.values()}
            state = inst.as_ref_dict()["var"].address
            if state in marched:
                raise IllegalArgument(
                    f"{key}={given!r}: {key} is a state an integrator of {type(system).__name__} marches "
                    f"already: one state, one rate"
                )
            marched.add(state)
            one = Declared(_state_name(name, inst), "states", name=name, owner=system, inst=inst)
            sesh.plan._sys_refs["limits"][one.path] = list(sides_of(one))
        tables = [(sesh.plan._sys_refs["type"].setdefault(family, {}), inst)] + [
            (attrs.setdefault(f"{family}.{part}", {}), ref) for part, ref in inst.as_ref_dict().items()
        ]
        for table, entry in tables:
            if family == "signal":
                first.setdefault(id(table), (table, {}))[1][name] = entry
            else:
                table[name] = entry
    for table, given in first.values():
        rest = dict(table)
        table.clear()
        table.update(given)
        table.update(rest)
    solved = ("solver.var", "solver.obj", "solver.eq", "solver.limit")
    if all(kw.get(option) is None for option in ("vars", "obj", "zeros")):
        if kw.get("kind") is not None:
            raise IllegalArgument(f"kind={kw['kind']!r} goes with an objective named with obj=")
        return
    if kw.get("tags") is None:
        for part in solved:
            attrs[part] = {}

    def names_of(option) -> list:
        given = kw.get(option)
        if given is None or option == "vars" and _names_none(given):
            return []
        given = list(given) if isinstance(given, Mapping) else given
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
            return _expression_ref(sesh, option, expr)  # an expression, or a child's value
        try:
            ref = graph.locate(system, name)
        except KeyError:  # a path that names nothing, or a value of a component's step code's
            if _step_code_term(system, name) is not None:  # problems (inner.runs.y)
                return _expression_ref(sesh, option, expr)
            ref = None
        if ref is None:
            raise IllegalArgument(
                f"{option}={name!r}: {type(system).__name__} has no field or property at that path"
            )
        return ref

    left = excluded(system, sesh.selection)
    names = names_of("vars")
    if kw.get("vars") is not None:
        fields = sesh.plan._num_refs["attributes"]  # every number field the system reaches, by path
        bounds = kw.get("vars") if isinstance(kw.get("vars"), Mapping) else {}
        unknowns = {
            n: i for n, i in types.items()
            if getattr(i, "slvtype", None) == "var" and i.var is not None
        }
        at = {i.var.address: n for n, i in reversed(unknowns.items())}  # field -> its first declaration
        chosen = {}
        for name in names:
            if "*" in name:  # the active declared unknowns whose paths it matches
                matches = matcher(name)
                hits = [n for n in unknowns if matches(n) and unknowns[n].is_active(False)]
                if not hits:
                    raise _matches_none(system, "vars", name, "unknown", unknowns)
                chosen.update((n, unknowns[n].var) for n in _kept_in("vars", name, hits, left))
                continue
            found = fields.get(name)
            if found is None and name not in unknowns:  # (by another path than its records')
                found = _recorded_field(system, name, fields)
            own = name if name in unknowns else at.get(found.address) if found is not None else None
            if name in bounds and own is not None:
                raise IllegalArgument(
                    f"vars={{{name!r}: {bounds[name]!r}}}: {own} is a declared unknown, with the limits it "
                    f"declares (min=, max=); a dict gives limits to a field no declaration names"
                )
            if own is not None:  # the declared unknown, whatever its tags
                chosen[own] = unknowns[_kept_in("vars", name, [own], left)[0]].var
            elif found is not None:
                types[name] = inst = SolverInstance(_unknown(system, name, bounds.get(name)), system)
                one = Declared(name, "unknowns", name=name, owner=system, inst=inst)
                sesh.plan._sys_refs["limits"][name] = list(sides_of(one))
                chosen[name] = found.copy()
            else:
                raise IllegalArgument(
                    f"vars={name!r}: {type(system).__name__} has no number field at that path "
                    f"(an unknown is an int or float field)"
                )
        attrs["solver.var"] = chosen
        sesh.plan._named_vars = tuple(chosen)

    def given_as(option, part, names) -> dict:
        """what the entries `names` of `option` name, by name: each declared one with its reference (the
        table `part`), and each expression, by its text (added to `texts`)"""
        out = {}
        for name in names:
            hits = _declared_named(system, option, name, left, types)
            if hits is None:
                out[name] = located(option, name)
                texts.append(name)
                continue
            for path in hits:
                out[path] = types[path].as_ref_dict()[part]
                if out[path] is None:
                    raise IllegalArgument(f"{option}={name!r}: {path} reaches into an empty slot")
        return out

    names = names_of("obj")
    kind = names_of("kind")
    if kind and (not names or len(kind) != 1 or kind[0] not in ("min", "max")):
        raise IllegalArgument(
            f"kind={kw.get('kind')!r}: 'min' or 'max', and it goes with an objective named "
            f"with obj="
        )
    if names:
        texts = []
        attrs["solver.obj"] = given_as("obj", "obj", names)
        if kind and not texts:
            declares = ", ".join(f"{n} ({types[n].solver.kind})" for n in attrs["solver.obj"])
            raise IllegalArgument(f"kind={kind[0]!r}: a declared objective goes by the kind it declares: {declares}")
        sesh.plan._named_objs = dict.fromkeys(texts, kind[0] if kind else "min")

    names = names_of("zeros")
    if names:
        texts = []
        attrs["solver.eq"] = given_as("zeros", "eq", names)
        sesh.plan._named_zeros = tuple(texts)

    # what is named must be a problem: an unknown, and something to solve it for (a steady solve's
    # rates are the equations of its states: they fix no other unknown)
    if sesh._dxdt is not True and not (kw.get("vars") is not None and _names_none(kw["vars"])):
        given = ", ".join(f"{o}={kw[o]!r}" for o in ("vars", "obj", "zeros") if kw.get(o))
        if not attrs.get("solver.var"):
            raise IllegalArgument(
                f"{given} names no unknown: name them with vars=, or select them with tags="
            )
        if not any(attrs.get(part) for part in solved[1:]):
            raise IllegalArgument(
                f"{given} leaves nothing to solve for: name what solves it with obj= or zeros= (a "
                f"value of the system; a field the loop body writes; a problem run at each step, "
                f"by its name: obj='SUM(runs.q[-1])'), or select them with tags="
            )


#: a path with a ``*`` for a name of it or for the start or the end of one: the pattern of ``zeros=`` and
#: ``obj=`` (a ``*`` between two names is a product)
_PATTERN = re.compile(r"(?=.*(?:(?:^|\.)\*|\*(?:\.|$)))[\w.*]+")
#: what an entry of each option names of what a system declares: its kind as a declaration has it, and in words
_DECLARES = {"obj": ("obj", "objective"), "zeros": ("eq", "equation")}


def _names_none(given) -> bool:
    """``vars=`` given as no name (``""``, an empty list): no unknown, on purpose"""
    return not isinstance(given, Mapping) and not any(n.strip() if isinstance(n, str) else True for n in given)


def _kept_in(option, name, hits, left) -> list:
    """of the declarations at the paths `hits`, which the entry `name` of `option` names, those no exclusion
    names (`left`, `binding.excluded`); refused where it leaves none"""
    kept = [path for path in hits if path not in left]
    if not kept:
        by = ", ".join(f"{path} ({left[path]})" if path != name else left[path] for path in hits)
        raise IllegalArgument(f"{option}={name!r} names what tags= leaves out: {by}")
    return kept


def _declared_named(system, option, name, left, types=None):
    """the paths of the declared objectives (``obj=``) or equations (``zeros=``) the entry `name` of
    `option` names: the one of that name, or those active that match it where it is a pattern
    (`_PATTERN`), but for those excluded (`left`, `_kept_in`). None where it is an expression (a pattern
    of a label's column, ``run_*.q``, is one). `types`: the declarations it is one of, path -> its
    instance (default: every one of `system`)"""
    kind, what = _DECLARES[option]
    if types is None:
        types = {d.path: d.inst for d in declared(system) if d.kind == f"{what}s"}
    there = [path for path, inst in types.items() if inst.solver.slvtype == kind]
    if name in there:
        return _kept_in(option, name, [name], left)
    if _PATTERN.fullmatch(name) is None:
        return None
    matches = matcher(name)
    hits = [path for path in there if matches(path) and types[path].is_active()]
    if hits:
        return _kept_in(option, name, hits, left)
    head, _, rest = name.partition(".")
    if rest and head != "*" and not _is_value_of(system, head):  # (the labels of runs, it may be)
        return None
    raise _matches_none(system, option, name, what, there)


def _matches_none(system, option, name, what, there) -> IllegalArgument:
    """the refusal of the pattern `name` of `option` that matches none of the paths `there`, the declared
    `what` (in words) of the problem: it names those it matches in the parts the problem leaves out, or
    what there is"""
    matches = matcher(name)
    out = [d.path for d in declared(system) if d.kind == f"{what}s" and d.active and matches(d.path)]
    if out:
        return IllegalArgument(
            f"{option}={name!r} matches no declared {what} but in the parts this problem leaves out "
            f"({', '.join(out[:8])}): ask for the part that has it with tags="
        )
    return IllegalArgument(
        f"{option}={name!r} matches no declared {what} of {type(system).__name__} (its declared {what}s: "
        f"{', '.join(sorted(there)) or 'none'}); a value of the system is named by its whole path"
    )


def _parts_named(sesh, out) -> list:
    """of the parts a selection leaves out (`out`, `binding.left_out`), those on the way to what the call
    names by a path (``vars=``, ``obj=``, ``zeros=``): ``(the entry as written, the part)`` of each"""
    if not out:
        return []
    system, kw = sesh.system, sesh._slv_kw
    names, found = graph.paths(system, members=WIDE), []
    for option in ("vars", "obj", "zeros"):
        given = kw.get(option) or ()
        for text in (given,) if isinstance(given, str) else given:
            if not isinstance(text, str) or "*" in text and (option == "vars" or _PATTERN.fullmatch(text)):
                continue
            for path in (text,) if option == "vars" else _read_option(option, text).paths:
                obj = system
                for name in path.split(".")[:-1]:
                    obj = dict(graph.held(obj, WIDE)).get(name)
                    if obj is None:
                        break
                    if names[id(obj)] in out:
                        found.append((f"{option}={text!r}", names[id(obj)]))
    return found


def _unknown(system, name, given):
    """the declaration of the unknown `name` of `system`, a field no declaration names, with the limit
    ``vars={name: {"min": .., "max": ..}}`` gives it (`given`; None: none): its paths start from `system`"""
    from engforge.attr_solver import Solver

    if given is None:
        return Solver.declare_var(name)
    at = f"vars={{{name!r}: {given!r}}}"
    if not isinstance(given, Mapping) or set(given) - set(SIDES):
        raise IllegalArgument(
            f"{at}: an unknown's limits are a dict of min and max: vars={{{name!r}: {{'min': 0.0, 'max': 1.0}}}}"
        )
    try:
        out = Solver.declare_var(name, **given)
        for value in out.limits.values():
            locate(system, value)
    except (TypeError, ValueError) as error:
        raise IllegalArgument(f"{at}: {error}") from None
    except KeyError as error:
        raise IllegalArgument(f"{at}: {error.args[0]}") from None
    return out


def _expression_ref(run, option, expr) -> Ref:
    """a Ref that computes the expression `expr`, given as `option` (obj=, zeros=), at a step
    of this problem: a path of the system is read off it; ``time``, where the system has no value
    of that name, is the clock it reads (``system.time``); a label's column (``runs.quality``)
    off the record of the runs, the runs so labelled at the step by default (`_record_column`). The
    labels it names are checked when the points start (`checks._check_children`). Its function
    keeps the references of the system's paths it reads (`refs`)."""
    sesh = run.root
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
                sesh.plan._child_terms.setdefault(term[0], []).append((option, expr.text, term[1]))
                continue
            if ref is None:
                raise IllegalArgument(
                    f"{option}={expr.text!r}: {path} goes through an empty slot"
                )
            located[path] = ref
        elif path == "time":
            continue  # (the clock)
        elif not rest:
            raise IllegalArgument(_names_nothing(option, expr.text, head, system))
        else:
            children[path] = (head, rest)
            sesh.plan._child_terms.setdefault(head, []).append((option, expr.text, rest))
    text = expr.text

    def value(sys=None, prob=None):
        root = prob.root if prob is not None else sesh

        def read(path, keys=None):
            ref = located.get(path)
            if ref is not None:
                return ref.value(ref.comp, prob)
            if path == "time" and path not in children:
                return system.time
            label, column = children[path]
            return _record_column(root, path, label, column, keys or {}, text)

        said = root.__dict__.get("_said_multi")  # (the multi-valued warnings given in this run)
        if said is None:
            said = root._said_multi = set()
        try:
            return expr.evaluate(read, said, root.__dict__.get("_place"))
        except ExpressionError as error:
            raise IllegalArgument(f"{option}={text!r}: {error}") from None

    value.__name__ = text
    value.refs = tuple(located.values())
    return Ref(system, value)


def _signal_classes(run) -> dict:
    """the selected field-to-field signals of the pre phase, as classes: a target is its
    source under another name. Returns {target address: root Ref}, following each target to
    the field no such signal writes. Two signals writing one target (in either phase), or a
    ring, raise."""
    sesh = run.root
    source, writer = {}, {}  # target address -> source Ref, and the signal that writes it
    sesh.plan._bound = {}  # target address -> the signal that writes it from a property, pre phase
    for name, sig in sesh.plan.signals.items():
        if sig.target is None:
            continue
        for t in _leaves(sig.target):
            if writer.get(t.address, name) != name:
                raise IllegalArgument(
                    f"signals {writer[t.address]} and {name} both write {t} in this problem: "
                    f"one quantity has one source (select one of them with tags=, or "
                    f"remove one)"
                )
            writer[t.address] = name
            if sig.mode in ("pre", "both") and _is_field(sig.source) and _is_field(t):
                source[t.address] = sig.source
            elif sig.mode in ("pre", "both"):
                sesh.plan._bound[t.address] = name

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


def _check_signal_writes(run, states=False):
    """a signal writes a field as its one source, so when the problem solves, a field it
    writes cannot be an unknown it is not the same quantity as (a bind, or any signal after
    the answer); and when it integrates (`states`), it cannot be an integrated state: the
    solver's or the integrator's value would be overwritten. Checked once per build."""
    sesh = run.root
    key = (sesh.plan._structure_seen, states)
    if sesh.plan._writes_checked == key:
        return
    unknowns = {getattr(r, "address", None): n for n, r in sesh.all_problem_vars.items()}
    for n, r in sesh.plan.Xref.items():  # an unknown merged into its class's root is the root too
        unknowns.setdefault(r.address, n)
    states = {**sesh.plan.integrator_vars, **sesh.plan.dynamic_state} if states else {}
    states = {getattr(r, "address", None): n for n, r in states.items()}
    for name, sig in sesh.plan.signals.items():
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
    sesh.plan._writes_checked = key


def _recorded_field(system, name, fields):
    """the records' reference of the number field the path `name` reaches, where they have it under
    another path (its object is held by more than one slot); None where `name` reaches none"""
    try:
        address = getattr(graph.locate(system, name), "address", None)
    except KeyError:
        return None
    if address is None:
        return None
    return next((ref for ref in fields.values() if ref.address == address), None)


def _condensed_vars(run) -> dict:
    """the unknowns, each at its root: an unknown declared on a signal's target is the
    source's unknown, and names that reach one root are one unknown. It goes by the first declared,
    or by the path the records have for that field where they have it under another (its object is
    reached by a shorter path than the declaration's); `_var_alias` maps every other name to it
    (their bounds join, `Xans` reports them)."""
    sesh = run.root
    out, kept, sesh.plan._var_alias = {}, {}, {}
    fields, recorded = sesh.plan._all_refs["attributes"], None
    for name, ref in sesh.all_problem_vars.items():
        root = sesh.plan._aliases.get(getattr(ref, "address", None), ref)
        first = kept.get(root.address)
        if first is None:
            first = name
            if name not in fields and not isinstance(ref, LiftRef):
                if recorded is None:
                    recorded = {r.address: path for path, r in reversed(fields.items())}
                first = recorded.get(ref.address, name)
            kept[root.address] = first
            out[first] = root
        if name != first:
            sesh.plan._var_alias[name] = first
    return out


def gather_record_refs(run):
    """collect again the references rows are recorded from and inputs are written through:
    before every row when a component of the tree builds its references from what it has just
    computed (``volatile_references = True`` on its class)"""
    sesh = run.root
    sesh.plan._all_refs = bind_records(sesh.system)


def _diagnose_missing_targets(run):
    """apply the on_missing policy of every declared unknown, equation, limit or objective
    that reaches into an empty slot. Runs each time the problem is built: "skip" is silent,
    "warn" says so once per problem, "error" raises."""
    sesh = run.root
    missing = (sesh.plan._sys_refs or {}).get("missing", {})
    if not missing:
        return
    errs = [name for name, policy in missing.items() if policy == "error"]
    if errs:
        raise IllegalArgument(
            f"solver var(s) {errs} target an empty slot (no component); "
            f"provide the component or declare on_missing='skip'/'warn'"
        )
    said = sesh.plan.__dict__.setdefault("_missing_said", set())
    for name, policy in missing.items():
        if policy == "warn" and name not in said:
            said.add(name)
            run.warning(
                f"'{name}' reaches into an empty slot: it is left out of this problem "
                f"while the slot is empty (a var can declare on_missing='skip' to silence)"
            )


def refresh_procedures(run):
    """the procedures the problem has (`binding.bind`), as the methods of the objects now, each in the phase
    its mode names (pre, post or both; each: its step code)"""
    plan = run.root.plan
    taken = [(name, getattr(obj, own), mode) for name, (obj, own, mode) in plan._sys_refs["procedures"].items()]
    plan._procedures = {n: fn for n, fn, mode in taken if mode in ("pre", "both")}
    plan._post_procedures = {n: fn for n, fn, mode in taken if mode in ("post", "both")}
    plan._each_procedures = {n: fn for n, fn, mode in taken if mode == "each"}


def _leave_unknowns_around(run):
    """a problem run inside others leaves the unknowns they solve alone, unless it names them
    (``vars=``): where an unknown is named decides what it is. An unknown is left to the
    outermost open problem, opened before this one, that holds the unknown's object and solves
    it (an unknown of its own, or a field a signal makes one quantity with one), whatever
    system this problem is on (two systems may hold one component). What the selection gave
    and such a problem solves is taken out (`_left_out`: name -> the problem that solves it);
    a solve left with no unknown evaluates, and says so once for the outermost of those
    problems, which runs it at each of its evaluations."""
    sesh = run.root
    sesh.plan._left_out = {}
    chosen = sesh.plan._sys_refs["attrs"].get("solver.var") or {}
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
                xref = getattr(outer.plan, "Xref", None) or {}
                at = {getattr(r, "address", None) for r in xref.values()}
                # and the fields its signals make one quantity with them
                at |= {a for a, root in outer.plan._aliases.items() if root.address in at}
                solves[outer] = at
            if ref.address in at:
                return outer
        return None

    for name, ref in list(chosen.items()):
        if name in sesh.plan._named_vars or not isinstance(ref, Ref):
            continue
        root = sesh.plan._aliases.get(ref.address)
        for one in (ref, root):
            outer = solved_around(one) if isinstance(one, Ref) else None
            if outer is not None:
                sesh.plan._left_out[name] = outer
                del chosen[name]
                break
    if sesh.plan._left_out and not chosen and sesh._moves_unknowns:
        outer = graph.open_problems[0]  # the outermost open problem: it runs all of them
        said = (type(sesh.system), frozenset(sesh.plan._left_out))
        if said in outer._said_left_out:
            return
        outer._said_left_out |= {said}
        who = ", ".join(
            f"{n} (the {p.verb} on {type(p.system).__name__})"
            for n, p in sesh.plan._left_out.items()
        )
        sesh.warning(
            f"every unknown of this {sesh.verb} is solved by a problem around it: {who}. "
            f"It evaluates; name one with vars= to move it here"
        )


def _refuse_two_roles(run):
    """a field may be an unknown and a state: a solve moves it (from the value a march would start from),
    a march's rate moves it. A steady solve makes every state an unknown and its rate an equation, and
    a march with ``run_solver=True`` solves at each of its steps: there one quantity (a field, by any
    of the names its signals give it) would be moved twice, and is refused"""
    sesh = run.root
    plan, system = sesh.plan, sesh.system
    marches = sesh._dxdt is True
    if not (sesh.run_solver if marches else sesh.dynamic_solve):
        return

    def quantity(ref):
        return plan._aliases.get(ref.address, ref).address

    states = {quantity(ref): name for name, ref in plan.integrator_var_refs.items()}
    for name, ref in plan.problem_opt_vars.items():
        state = states.get(quantity(ref))
        if state is None:
            continue
        names = {(d.kind, d.path): d.name for d in declared(system)}
        unknown, rate = names.get(("unknowns", name)), names.get(("states", state))
        what = f"a state ({rate})" if rate else "a state"
        what = what if name == state else f"one quantity with {state}, {what}"
        if name in plan._named_vars:
            raise IllegalArgument(
                f"vars={name!r}: {name} is {what}, and steady= makes every state an unknown: leave {name} "
                f"out of vars="
            )
        does = (
            "run_solver=True would solve for it while its rate marches it: "
            if marches
            else "steady= makes every state an unknown and its rate an equation: leave out steady= (what is "
            "declared is solved), or "
        )
        raise IllegalArgument(
            f"{type(system).__name__}.{sesh.verb}: {name} is an unknown ({unknown}) and {what}, and {does}"
            f"give {unknown} and what it is solved for a tag (tag='balance'), to ask for them where they "
            f"are wanted"
        )


def _constraint(kind, value) -> dict:
    """one constraint of a problem: ``{"type": "eq" | "ineq", "value": f}``, where ``f()`` reads it off the
    system as it is now (an equation: zero; a limit: how far inside it). The problem reads them together
    with its objective, once per x (`drivers.solve_min`)"""
    return {"type": kind, "value": value}


def sys_solver_constraints(run) -> dict:
    """the problem as its solver is given it: ``bounds``, each unknown's ``[min, max]`` in the order of
    `Plan.Xref` (the numbers among the limits of it: the tightest holds); ``constraints`` (`_constraint`),
    the other limits and the equations; ``info``, their names"""
    sesh = run.root
    plan = sesh.plan
    unknowns = list(plan.Xref)
    # an unknown lifted from a child is bounded as it declares, and as this problem limits its field
    bounds = [list(ref.bounds) if isinstance(ref, LiftRef) else [None, None] for ref in plan.Xref.values()]
    gave = plan._bounded_by = {}
    at = {}  # the address of a quantity -> the positions of the unknowns it is
    for i, ref in enumerate(plan.Xref.values()):
        at.setdefault(ref.target.address if isinstance(ref, LiftRef) else ref.address, []).append(i)

    cons, names = [], []
    # what each constraint is, as a message names it (`drivers._warn_all_nan`)
    labels = plan._constraint_labels = []

    def add(kind, name, label, value):
        cons.append(_constraint(kind, value))
        names.append(name)
        labels.append(label)

    def bound(i, one):
        side, tightest = SIDES.index(one.side), max if one.side == "min" else min
        have = bounds[i][side]
        if have is None or tightest(have, one.limit) != have:
            bounds[i][side], gave[i, side] = one.limit, one.name

    for one in plan.limits:
        moved = at.get(one.of, ()) if one.of is not None else ()
        if one.giver.kind != "limits" and not moved:
            continue  # (of an unknown a problem around solves, of a state no solve moves)
        if moved and isinstance(one.limit, (int, float)):
            for i in moved:
                bound(i, one)
            continue
        what = one.what
        for i in moved:
            ref = plan.Xref[unknowns[i]]
            if isinstance(ref, LiftRef):
                _number_to_lift(unknowns[i].partition("@")[0], one.name, one.limit)
            what = ref
        inside = margin(what, one.side, one.limit)
        add("ineq", one.name, one.said, lambda inside=inside: inside(None, sesh))

    for i, (low, high) in enumerate(bounds):
        if low is not None and high is not None and low > high:
            also = [n for n, first in plan._var_alias.items() if first == unknowns[i]]
            by = [f" ({gave[i, k]})" if (i, k) in gave else "" for k in (0, 1)]
            raise IllegalArgument(
                f"the bounds of the unknown {' / '.join([unknowns[i], *also])} do not overlap: min {low}{by[0]} > "
                f"max {high}{by[1]}" + (" (its names are one quantity, so their bounds meet)" if also else "")
            )

    chosen = plan.ref_attrs.get("solver.eq", {})
    for name, ref in run.problem_eq.items():
        label, inst = f"the rate of {name}", plan.solver_inst.get(name)
        if name in plan._named_zeros:  # named at the call: its value is zero
            label = f"{name} = 0"
        elif inst is not None and name in chosen:
            ref, label = inst.const_f, f"{name} ({inst.solver.lhs} = {inst.solver.rhs})"
        add("eq", name, label, lambda ref=ref: ref.value(ref.comp, sesh))
    return {"constraints": cons, "bounds": bounds, "info": names}
