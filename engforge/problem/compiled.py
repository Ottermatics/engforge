"""What a run compiles, and how, in two parts: the binding of an arrangement of the tree (the references
of its parts and its selection: `binding.bind`), kept on its system for every run on that arrangement
(`_kept`, `_keep`, `VERIFY_JIT`), and the plan of one run (`Plan`, `run.plan`), built by `compile` (a
function of the run) from the binding and what the run is given. Its pre pass is laid out at every
build from the rows of its contexts (`_lay_out_pre_pass`, `PrePass`, `Block`): each context after
every context that writes what it reads, a loop's members together. Also the layout an x is written
through (`Layout`, `LiftRef`)."""

import os
import fnmatch
import re
from collections import OrderedDict
from collections.abc import Mapping

from engforge import access
from engforge.binding import bind, bind_records, parts
from engforge.expressions import FUNCTIONS, ExpressionError, parse as parse_expression
from engforge.problem.options import IllegalArgument, log
from engforge.problem.graph import graph, is_collection
from engforge.solver_utils import (
    create_constraint,
    filter_combos,
    left_out,
    named_by,
    named_in_full,
    procedure_taken,
    ref_to_val_constraint,
    str_list_f,
)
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


# the options a binding does not read: a problem applies them to its own copy (`_named_at_call`)
_UNBOUND_OPTIONS = frozenset(("vars", "obj", "zeros", "kind"))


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


def _declared_bounds(system, path):
    """the declared (min, max) of the solver var at `path` on `system`, for a lifted unknown the
    outer optimizer must bound (differential evolution needs both). (None, None) when the var has no
    declared bound. Read off the component's solver-var declaration for that field; a path that
    names nothing raises (`graph.locate`)."""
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
    if others:
        out.append(("", "others", tuple((path, graph.uid(comp)) for path, comp in others)))
    return tuple(out)


def _binding_key(sesh):
    """the key a binding for `sesh` is kept under on its root: the classes and the expression functions
    (the generation of each: a reference to an expression holds the functions it calls), the
    arrangement of its objects, the options a binding reads and whether it binds dynamics; None when
    no binding of it is kept"""
    arrangement = _arrangement(sesh.system)
    if arrangement is None:
        return None
    try:
        options = _frozen({k: v for k, v in sesh._slv_kw.items() if k not in _UNBOUND_OPTIONS})
    except TypeError:
        return None
    return ((graph.generation, FUNCTIONS.generation), arrangement, options, bool(sesh.check_dynamics))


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
        if len(entry) == 2 and isinstance(entry[1], int):  # (path, uid)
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
    component) of each dynamic component, (position, integrator, its mins, its maxes) of each
    integrator with a limit the problem takes (`_limits`))"""
    plan = run.root.plan
    index = {p: i for i, p in enumerate(intl_refs)}
    integrators = tuple(
        (index.get(_state_name(name, trdct)), trdct) for name, trdct in plan.integrators.items()
    )
    limited = []
    for i, inst in integrators:
        lows, highs = _limits(run, inst)
        if i is not None and (lows or highs):
            limited.append((i, inst, lows, highs))
    return (
        intl_refs, plan._sys_refs, index, integrators, tuple(plan.dynamic_comps.items()), tuple(limited)
    )


def _limits(run, inst) -> tuple:
    """``(mins, maxes)``: the limits of the integrator `inst` (its ``add_var_constraint``; each a
    number or a function of its system) the problem takes, as it takes an unknown's bounds
    (`_taken_bound`); one declared at the call keeps every one"""
    lows, highs = [], []
    named = declared_at_call(inst)
    for con in getattr(inst.class_attr, "constraints", None) or ():
        if con.get("value") is not None and _taken_bound(run, con, inst, named):
            (lows if con["type"] == "min" else highs).append(con["value"])
    return tuple(lows), tuple(highs)


def _taken_bound(run, con, inst, named) -> bool:
    """whether the problem takes the bound `con` (a constraint ``add_var_constraint`` declares on
    `inst`, an unknown or an integrator): an exclusion of ``combos=`` (``!x``) that matches its
    declaration's name or one of its combos leaves it out; an inactive one is taken where ``combos=``
    names it in full; otherwise one of its combos is selected, or ``combos=`` names it (`named`: the
    declaration was named at the call, and keeps every bound)"""
    if "combos" not in con:
        return True
    combos, name, extra_kw = con["combos"], con["combo_var"], run.kwargs
    tags = [t for t in str_list_f(combos or []) if isinstance(t, str)]
    if left_out(name, tags, extra_kw):
        return False
    if not con.get("active", True) and not named_in_full(name, extra_kw):
        return False
    if combos and not named:
        return bool(filter_combos(name, inst, extra_kw, combos) or named_by(name, extra_kw))
    return True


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


def _named(name) -> "callable":
    """whether a problem's name is `name`, or matches it where it has a ``*`` in it (any part of a
    name: ``run_*``, ``*sims*``, ``*`` every name)"""
    from engforge.results import _matcher

    return _matcher(name)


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
        # named at the call with no combos=: of the signals and procedures tagged with combos it has
        # none (the untagged ones are in every problem)
        self._only_untagged = False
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
        self._constraint_labels = []  # what each of its constraints is, as a message names it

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
    def problem_ineq(self):
        return self.ref_attrs.get("solver.ineq", {}).copy()

    @property
    def signals(self):
        return self.ref_attrs.get("signal.signal", {}).copy()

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
    # objects and options, kept on the root for the next problem on the same (`_kept`)
    key = None if volatile else _binding_key(sesh)
    bound = _kept(sesh.system, key) if key is not None else None
    fresh = bound is None
    if fresh:
        bound = bind(sesh.system, sesh._slv_kw, check_dynamics=sesh.check_dynamics)
    elif VERIFY_JIT:
        made = bind(sesh.system, sesh._slv_kw, check_dynamics=sesh.check_dynamics)
        # (a tree that moved while it was bound again is no measure of the kept binding)
        found = graph.structure == seen and _binding_difference(tuple(bound), tuple(made), "binding")
        if found:
            raise CompileCacheError(
                f"the binding kept for {sesh.system.identity} differs from the one its tree "
                f"gives now, at {found}"
            )
    sesh.plan._all_refs, sesh.plan._num_refs, sesh.plan._sys_refs = _own(bound)
    _named_at_call(sesh)
    refresh_procedures(sesh)
    sesh.update_dynamics()

    # the build has run its model code: where the structure moved under it, its references may name
    # objects the tree does not hold, so its binding and its pre pass are for this build alone
    if graph.structure != seen:
        key = None
    elif fresh and key is not None:
        _keep(sesh.system, key, bound)

    # Problem Variable Definitions: an unknown on any name of a signal class is its root
    sesh.plan._aliases = _signal_classes(sesh)
    sesh.plan._kept = (sesh.system, key, bound)
    sesh.plan._pre_pass = _lay_out_pre_pass(sesh, key, bound)
    _leave_unknowns_around(sesh)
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

    sesh.plan.constraints = sys_solver_constraints(sesh)
    _diagnose_missing_targets(sesh)
    # only now: a build that raised is tried again by the next compile
    sesh.plan._structure_seen = seen
    return True


def _named_at_call(run):
    """``vars=``, ``obj=`` and ``zeros=`` name this problem's unknowns, objective and equations
    by path. A problem named this way has only what is named, plus what a ``combos=`` given at
    the call selects (the declarations a plain call selects by default are not in it; signals
    and procedures follow the combos as always). A named part replaces that part of the
    selection.

    A named unknown is the one declared on that field (by the path declared or the records' path),
    with every bound declared on it whatever their combos; a field no declaration names is an
    unknown without bounds, or with those a dict gives (``vars={"w": {"min": 0, "max": 2}}``). A
    pattern (``*``) names every active declared unknown whose path it matches. An objective is
    minimized (``kind="max"``: maximized); an equation is its path equal to zero.

    A simulate's point gives a field a value over time (`trace.Trace`, the run's `_point_traces`
    while the point is open): declared for the run (`Trace.declare`), a `Trace.input` as a signal of
    the pre phase, first in the declared order (what the point gives is its input), a `Trace.rate`
    as an integrator, after the selection's; a field an integrator of the selection marches already
    is refused."""
    from engforge.attr_solver import Solver, SolverInstance

    sesh = run.root
    kw, system = sesh._slv_kw, sesh.system
    attrs = sesh.plan._sys_refs["attrs"]
    types = sesh.plan._sys_refs["type"].setdefault("solver", {})
    sesh.plan._named_vars = sesh.plan._named_zeros = ()
    sesh.plan._named_objs = {}
    sesh.plan._only_untagged = False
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
    parts =("solver.var", "solver.obj", "solver.eq", "solver.ineq")
    if all(kw.get(option) is None for option in ("vars", "obj", "zeros")):
        if kw.get("kind") is not None:
            raise IllegalArgument(f"kind={kw['kind']!r} goes with an objective named with obj=")
        return
    if not sesh._combos_given:
        for part in parts:
            attrs[part] = {}
        # signals and procedures tagged with combos are selected by combos too: such a problem
        # has the untagged ones (physics, in every problem) and no others
        sesh.plan._only_untagged = True
        signals = attrs.get("signal.signal") or {}
        tagged = lambda s: getattr(getattr(s, "signal", None), "tagged", False)
        for name in [n for n, s in signals.items() if tagged(s)]:
            for part in ("signal.target", "signal.source", "signal.signal"):
                (attrs.get(part) or {}).pop(name, None)

    def names_of(option) -> list:
        given = kw.get(option)
        if given is None:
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
                f"{option}={name!r}: {system.classname} has no field or property at that path"
            )
        return ref

    names = names_of("vars")
    if names:
        fields = sesh.plan._num_refs["attributes"]  # every number field the system reaches, by path
        states = sesh.plan.integrator_var_refs  # the integrated and dynamic states, by path
        bounds = kw.get("vars") if isinstance(kw.get("vars"), Mapping) else {}
        declared = {
            n: i for n, i in types.items()
            if getattr(i, "slvtype", None) == "var" and i.var is not None
        }
        at = {i.var.address: n for n, i in reversed(declared.items())}  # field -> its first declaration
        chosen = {}
        for name in names:
            if "*" in name:  # the active declared unknowns whose paths it matches
                hits = [n for n in declared if fnmatch.fnmatch(n, name) and declared[n].is_active(False)]
                if not hits:
                    raise IllegalArgument(
                        f"vars={name!r} matches no declared unknown of {system.classname} (its "
                        f"declared unknowns: {', '.join(sorted(declared)) or 'none'})"
                    )
                for n in hits:
                    chosen[n] = declared[n].var
                continue
            if name in states:
                raise IllegalArgument(
                    f"vars={name!r} is an integrated state: its steady value is solved with "
                    f"steady=True, which makes every state an unknown and its rate an equation"
                )
            found = fields.get(name)
            if found is None and name not in declared:  # (by another path than its records')
                found = _recorded_field(system, name, fields)
            own = name if name in declared else at.get(found.address) if found is not None else None
            if name in bounds and own is not None:
                raise IllegalArgument(
                    f"vars={{{name!r}: {bounds[name]!r}}}: {own} is a declared unknown, with the "
                    f"bounds declared on it (add_var_constraint); a dict gives bounds to a field no "
                    f"declaration names"
                )
            if own is not None:
                chosen[own] = declared[own].var  # the declared unknown, selected by its combos or not
            elif found is not None:
                declare = Solver.declare_var(name)
                if name in bounds:
                    _bound(declare, name, bounds[name])
                types[name] = SolverInstance(declare, system)
                chosen[name] = found.copy()
            else:
                raise IllegalArgument(
                    f"vars={name!r}: {system.classname} has no number field at that path "
                    f"(an unknown is an int or float field)"
                )
        attrs["solver.var"] = chosen
        sesh.plan._named_vars = tuple(chosen)

    names = names_of("obj")
    kind = names_of("kind")
    if kind and (not names or len(kind) != 1 or kind[0] not in ("min", "max")):
        raise IllegalArgument(
            f"kind={kw.get('kind')!r}: 'min' or 'max', and it goes with an objective named "
            f"with obj="
        )
    if names:
        attrs["solver.obj"] = {name: located("obj", name) for name in names}
        sesh.plan._named_objs = dict.fromkeys(names, kind[0] if kind else "min")

    names = names_of("zeros")
    if names:
        attrs["solver.eq"] = {name: located("zeros", name) for name in names}
        sesh.plan._named_zeros = tuple(names)

    # what is named must be a problem: an unknown, and something to solve it for (a steady
    # solve of the dynamics, steady=, brings its own unknowns and equations)
    if sesh._dxdt in (None, False):
        given = ", ".join(f"{o}={kw[o]!r}" for o in ("vars", "obj", "zeros") if kw.get(o))
        if not attrs.get("solver.var"):
            raise IllegalArgument(
                f"{given} names no unknown: name them with vars=, or select them with combos="
            )
        if not any(attrs.get(part) for part in parts[1:]):
            raise IllegalArgument(
                f"{given} leaves nothing to solve for: name what solves it with obj= or zeros= (a "
                f"value of the system; a field the loop body writes; a problem run at each step, "
                f"by its name: obj='SUM(runs.q[-1])'), or select them with combos="
            )


def _bound(declare, name, given):
    """the bounds ``vars={name: {"min": .., "max": ..}}`` gives the unknown `declare` (a missing
    one is no bound)"""
    if not isinstance(given, Mapping) or set(given) - {"min", "max"}:
        raise IllegalArgument(
            f"vars={{{name!r}: {given!r}}}: an unknown's bounds are a dict of min and max: "
            f"vars={{{name!r}: {{'min': 0.0, 'max': 1.0}}}}"
        )
    for at, kind in ((0, "min"), (1, "max")):
        value = given.get(kind)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise IllegalArgument(f"vars={{{name!r}: {given!r}}}: its {kind} is a number")
        declare.constraints[at]["value"] = value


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
                    f"one quantity has one source (select one of them with combos=, or "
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
    """select the procedures this problem runs: untagged ones always, tagged ones when one of
    their combos is selected (the problem graph's tags, as for every other declaration:
    `graph.takes`) or ``combos=`` names them, none that an exclusion (``!x``) names; each in the
    phase its mode names (pre, post or both)."""
    sesh = run.root
    kw = sesh._slv_kw

    def taken(name, fn, combos):
        if combos is not None and sesh.plan._only_untagged:
            return False
        owner = getattr(fn, "__self__", None)
        hit = graph.takes(kw, type(owner), name.rpartition(".")[2]) if owner and combos else None
        return procedure_taken(name, combos, kw, hit)

    selected = [
        (name, fn, mode)
        for name, (fn, combos, mode) in sesh.system.collect_procedures().items()
        if taken(name, fn, combos)
    ]
    sesh.plan._procedures = {n: fn for n, fn, mode in selected if mode in ("pre", "both")}
    sesh.plan._post_procedures = {n: fn for n, fn, mode in selected if mode in ("post", "both")}
    sesh.plan._each_procedures = {n: fn for n, fn, mode in selected if mode == "each"}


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


def sys_solver_constraints(run):
    """formatted as arguments for the solver"""
    sesh = run.root
    Xrefs = sesh.plan.Xref

    system = sesh.system
    sys_refs = sesh.plan._sys_refs
    all_refz = sesh.plan.ref_attrs

    extra_kw = run.kwargs

    slv_inst = sys_refs.get("type", {}).get("solver", {})
    trv_inst = {v.var: v for v in sys_refs.get("type", {}).get("time", {}).values()}
    sys_refs = sys_refs.get("attrs", {})

    # The official definition of X var order
    Nstates = len(Xrefs)
    Xvars = list(Xrefs)  # get names of solvers + dynamics

    # constraints lookup
    bnd_list = [[None, None]] * Nstates
    con_list = []
    con_info = []  # names of constraints
    # what each constraint of con_list is, as a message names it (`drivers._warn_all_nan`)
    labels = sesh.plan._constraint_labels = []
    constraints = {
        "constraints": con_list,
        "bounds": bnd_list,
        "info": con_info,
    }

    # Establish Anonymous Problem Constraint Refs
    for slvr, ref in sesh.plan.problem_opt_vars.items():
        assert not all(
            (slvr in slv_inst, slvr in trv_inst)
        ), f"solver and integrator share parameter {slvr} "
        # an unknown merged into another (one signal class) bounds the one it joined
        xname = sesh.plan._var_alias.get(slvr, slvr)
        if slvr in slv_inst:
            slv = slv_inst[slvr]
        else:
            run.warning(f"no solver instance for {slvr} ")
            continue

        slv_constraints = slv.constraints
        if log.log_level < 7:
            run.debug(f"constraints {slvr} {slv_constraints}")

        # combine the independent variables into one, but allow multiple dependent objectives for constraints/objectives
        for ctype in slv_constraints:
            cval = ctype["value"]
            kind = ctype["type"]
            var = ctype["var"]
            if log.log_level < 3:
                run.msg(f"const: {slvr} {ctype}")

            if cval is not None and xname in Xvars:
                # its combos, its name and its active flag (an unknown named at the call keeps
                # every bound declared on it)
                if not _taken_bound(run, ctype, slv, slvr in sesh.plan._named_vars):
                    if log.log_level < 5:
                        run.debug(f"skip con: not taken {var} {slvr} {ctype}={extra_kw}")
                    continue

                if log.log_level < 10:
                    run.debug(f"adding var constraint {var,slvr,ctype}")

                # get the index of the variable
                x_inx = Xvars.index(xname)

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
                        run,
                        Xrefs,
                        varref,
                        kind,
                        cval,
                    )
                    con_info.append(f"val_{ref.comp.classname}_{kind}_{slvr}")
                    con_list.append(ccst)
                    labels.append(f"the {kind} of {slvr}")

                else:
                    run.warning(
                        f"bad constraint: {cval} {kind} {slvr}"
                    )

    for x_inx, (lo, hi) in enumerate(bnd_list):
        if lo is not None and hi is not None and lo > hi:
            names = [Xvars[x_inx]] + [n for n, k in sesh.plan._var_alias.items() if k == Xvars[x_inx]]
            raise IllegalArgument(
                f"the bounds of the unknown {' / '.join(names)} do not overlap: min {lo} > "
                f"max {hi}" + (" (its names are one quantity, so their bounds meet)" if len(names) > 1 else "")
            )

    # Add Constraints
    for slvr, ref in sesh.plan.problem_ineq.items():
        slv = slv_inst[slvr]
        slv_constraints = slv.constraints
        parent = get_parent_key(slvr, look_back_num=2)  # get the parent comp
        for ctype in slv_constraints:
            cval = ctype["value"]
            kind = ctype["type"]
            if cval is not None:
                name = f"ineq_{parent}{ref.comp.classname}.{slvr}_{kind}_{cval}"
                if log.log_level < 5:
                    run.debug(f"filtering constraint {slvr} |{name}")
                con_info.append(name)
                con_list.append(
                    create_constraint(
                        system,
                        ref.comp,
                        Xrefs,
                        "ineq",
                        cval,
                        run,
                    )
                )
                decl = getattr(slv, "solver", None)
                labels.append(f"{slvr} ({getattr(decl, 'lhs', '?')} >= {getattr(decl, 'rhs', '?')})")

    for slvr, ref in run.problem_eq.items():
        parent = get_parent_key(slvr, look_back_num=2)  # get the parent comp
        if slvr in sesh.plan._named_zeros:  # named at the call: its path is zero
            con_info.append(f"eq_{slvr}")
            con_list.append(
                create_constraint(system, ref.comp, Xrefs, "eq", ref, run)
            )
            labels.append(f"{slvr} = 0")
        elif slvr in slv_inst and slvr in all_refz.get("solver.eq", {}):
            slv = slv_inst[slvr]
            slv_constraints = slv.constraints

            for ctype in slv_constraints:
                cval = ctype["value"]
                kind = ctype["type"]
                if cval is not None:
                    name = f"eq_{parent}{ref.comp.classname}.{slvr}_{kind}_{cval}"
                    if log.log_level < 5:
                        run.debug(f"filtering constraint {slvr} |{name}")
                    # one info label per constraint (stays aligned with con_list)
                    con_info.append(name)
                    con_list.append(
                        create_constraint(
                            system,
                            ref.comp,
                            Xrefs,
                            "eq",
                            cval,
                            run,
                        )
                    )
                    decl = getattr(slv, "solver", None)
                    labels.append(f"{slvr} ({getattr(decl, 'lhs', '?')} = {getattr(decl, 'rhs', '?')})")
        else:
            # This must be a dynamic rate
            run.debug(f"dynamic rate eq {slvr} ")
            con_info.append(f"eq_{parent}{ref.comp.classname}.{slvr}_rate")
            con_list.append(
                create_constraint(
                    system,
                    ref.comp,
                    Xrefs,
                    "eq",
                    ref,
                    run,
                )
            )
            labels.append(f"the rate of {slvr}")

    # a lifted unknown's bounds come from its declaration (the normal per-var loop does
    # not reach a scoped lifted name); set them by position so a search (DE) has min/max on each
    for i, nm in enumerate(Xvars):
        ref = Xrefs.get(nm)
        if isinstance(ref, LiftRef):
            bnd_list[i] = list(ref.bounds)

    return constraints
