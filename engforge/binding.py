"""A problem's references: ONE walk of what its system answers for (`parts`: what it
reaches through its slots, and the members of its wide collections, each once under its name)
gives

- `records`: ``{"attributes", "properties", "components"}``, by dotted key, what a row records and
  what inputs are written through (each object reports its own with `internal_references`, the hook
  a component overrides to report what it has just computed);
- `numbers`: the same with the number fields only (unknowns named by path);
- `solver`: what the problem has of what those objects declare (`Declared`: `declared`), by its
  ``tags=`` (`selection.Selection`), as its plan reads it (`_Tables`), the dynamics of the tree
  among them.

The references are the graph's (`graph.ref`, `graph.locate`): one per attribute while an open
problem holds the object, kept on it only that long. Nothing is cached on the objects otherwise."""

from typing import NamedTuple

from engforge.problem.graph import WIDE, graph
from engforge.selection import DEFAULT, KINDS, Selection, names_it, own_tags
from engforge.system_reference import Ref

#: the attribute names a sub-component's records leave out
SKIPPED_NAMES = (
    "index",
    "dynamic_input_vars",
    "dynamic_state_vars",
    "dynamic_output_vars",
)
#: the tables of the dynamics (each empty when nothing of the kind is in the tree)
DYNAMICS = ("dynamics.state", "dynamics.input", "dynamics.rate", "dynamics.output")
#: a state-space part: an object whose class sets ``_state_space = True`` (as the engforge-control
#: package's `engforge_control.DynamicsMixin` does). A problem reads these of it and nothing else: whether
#: it has states (`is_dynamic`); the field names of its states, inputs and outputs (three lists); the
#: values of its states and inputs (two arrays); `create_dynamic_matricies()`, which builds its matrices
#: from its parameters; `step(t, dt, X, U, set_Y)`, the time differential of the state X under the
#: inputs U (and, with set_Y, its outputs written); and a `Ref` per state, input, output and rate (dicts
#: by name; a rate's reads ``problem.root._rates(part)``, the run's rates of the part).
STATE_SPACE = (
    "_state_space",
    "is_dynamic",
    "dynamic_state_vars",
    "dynamic_input_vars",
    "dynamic_output_vars",
    "dynamic_state",
    "dynamic_input",
    "create_dynamic_matricies",
    "step",
    "Xt_ref",
    "Ut_ref",
    "Yt_ref",
    "dXtdt_ref",
)


class Binding(NamedTuple):
    records: dict
    numbers: dict
    solver: dict


def parts(system, empty=False, others=None):
    """``(dotted prefix, object)`` for every object a problem on `system` answers for: what it
    reaches through its slots, and the members of its wide collections with what they hold (a
    member is part of the problem like a component a slot holds), each once under its name
    (`graph.paths`). A one-at-a-time collection's members are not walked: the collection reports
    its current member itself. With
    `empty`, an empty slot is yielded as ``(prefix, None)``; `others` takes the rest of what holds
    each (`graph.paths`). Two objects under one name (a
    collection's slot and a member with that key, or a member's slot and a member whose key holds
    a dot), or an empty slot and a member, raise IllegalArgument."""
    named = {}  # prefix -> what is there (None: an empty slot)
    for prefix, obj in graph.walk(system, members=WIDE, empty=empty, others=others):
        other = named.setdefault(prefix, obj)
        if other is not obj:
            _two_under_one_name(named, prefix, other, obj)
        yield prefix, obj


def _two_under_one_name(named, prefix, first, second):
    """two objects, or an empty slot and an object, under one name: refused, each named by how it
    is held (the slot or the member of what holds it, read off the graph's instance edges, and the
    holder by its name in the walk, `named`)"""
    # (here, not at the top: the problem package imports this module)
    from engforge.problem.options import IllegalArgument

    key = prefix[:-1]
    where = {id(obj): at[:-1] for at, obj in named.items() if obj is not None}

    def held(obj):
        if obj is None:  # an empty slot: the last part of the name is the slot's
            holder, _, slot = key.rpartition(".")
            return f"the empty slot {slot!r} of {holder or 'the system'!r}"
        for h, _, (kind, name) in graph.G.in_edges(graph.uid(obj), keys=True):
            holder = where.get(id(graph.instance(h)))
            if holder is not None and (f"{holder}.{name}" if holder else str(name)) == key:
                what = "slot" if kind == "holds" else "member"
                return f"the {what} {name!r} of {holder or 'the system'!r} (a {type(obj).__name__})"
        return f"a {type(obj).__name__}"

    raise IllegalArgument(
        f"{key!r} names {held(first)} and {held(second)}: rename one, since their fields, rows "
        f"and declarations would share the name"
    )


class Declared(NamedTuple):
    """one thing a system has that a problem asks for by name: something declared, a side of the limit it
    gives, or a part"""

    path: str  #: its name in the problem: an unknown's and a state's is its field's path, a part's its
    #: own, any other's the path of its declaration; a side's is that of what gives it with ``.min`` or ``.max``
    kind: str  #: one of `selection.KINDS`
    tags: tuple = ()
    active: bool = True
    name: str = ""  #: the path of the declaration itself (a part's: empty)
    owner: object = None  #: the object that declares it (a part: what is there, None in an empty slot)
    inst: object = None  #: the instance of the declaration (a procedure's: its mode)
    side: str = None  #: of a side: ``min`` or ``max``
    of: "Declared" = None  #: and what gives it: an unknown, a state or a limit

    @property
    def called(self) -> tuple:
        """what an entry of ``tags=`` names it by, as `Selection.asks` and `Selection.leaves` take it"""
        return ((self if self.of is None else self.of).path, self.tags, self.kind, self.side)


_SOLVED = {"var": "unknowns", "eq": "equations", "limit": "limits", "obj": "objectives"}


def sides_of(one):
    """the sides of the limit that `one` gives (`Declared`: an unknown, a state or a limit), each named by its
    path and the side; those of a limit carry its tags"""
    tags = one.tags if one.kind == "limits" else ()
    for side in one.inst.class_attr.limits:
        yield Declared(f"{one.path}.{side}", "limits", tags, one.active, one.name, one.owner, one.inst, side, one)


def declared_by(prefix, obj):
    """what `obj`, the object at the dotted prefix `prefix`, declares (`Declared`): its signals, what it
    solves for and its integrators, each side of a limit after what gives it, and its procedures"""

    for name, inst in (getattr(obj, "signals", None) or {}).items():
        at = f"{prefix}{name}"
        yield Declared(at, "signals", inst.tags, inst.is_active(), at, obj, inst)
    for name, inst in (getattr(obj, "solvers", None) or {}).items():
        decl, at = inst.solver, f"{prefix}{name}"
        path = f"{prefix}{decl.var}" if decl.slvtype == "var" else at
        one = Declared(path, _SOLVED[decl.slvtype], inst.tags, inst.is_active(), at, obj, inst)
        yield one
        yield from sides_of(one)
    for name, inst in (getattr(obj, "transients", None) or {}).items():
        at = f"{prefix}{name}"
        one = Declared(f"{prefix}{inst.var}", "states", inst.tags, inst.is_active(), at, obj, inst)
        yield one
        yield from sides_of(one)
    procedures = getattr(type(obj), "procedures_classdef", None)
    for name, (tags, mode) in (procedures() if procedures is not None else {}).items():
        at = f"{prefix}{name}"
        yield Declared(at, "procedures", tags, True, at, obj, mode)


def declared(system, under=""):
    """everything `system` has that a problem asks for by name (`Declared`), in the order of its walk
    (`parts`): each part, an empty slot's too, then what it declares; last each other slot or member
    that holds one of the parts. `under`: what goes before each name (``"pump."``: a component an input
    puts in the slot `pump`)"""
    at, others = {}, []

    def part(path, obj):
        holder, _, name = path.rpartition(".")
        return Declared(under + path, "parts", _part_tags(at.get(holder), name, obj), owner=obj)

    for prefix, obj in parts(system, empty=True, others=others):
        at[prefix[:-1]] = obj
        if prefix:
            yield part(prefix[:-1], obj)
        if obj is not None:
            yield from declared_by(under + prefix, obj)
            if getattr(obj, "_state_space", False) and obj.is_dynamic:
                for name in obj.dynamic_state_vars:
                    yield Declared(f"{under}{prefix}{name}", "states", owner=obj)
    for path, obj in others:
        yield part(path, obj)


def _part_tags(holder, name, part) -> tuple:
    """the tags of the component `part` (None: an empty slot) where the object `holder` holds it by `name`: the
    slot's (a member of a collection has none) and its own"""
    slot = graph.schema(type(holder)).slot_tags.get(name, ()) if holder is not None else ()
    if part is None or not part.tag:
        return slot
    return (*slot, *(tag for tag in own_tags(part.tag) if tag not in slot))


def left_out(system, selection, prefix="") -> frozenset:
    """the parts of `system` a problem that asks for `selection` leaves out, by their names in the walk
    (after `prefix`): those no slot or collection that is in the problem holds by a name the problem has
    (`Selection.holds`), but for those the call names something in (`Selection.brought`)"""
    names = graph.paths(system, members=WIDE)
    inside, todo = {id(system)}, [system]
    while todo:
        holder = todo.pop()
        at = names[id(holder)]
        at = f"{prefix}{at}." if at else prefix
        for name, obj in graph.held(holder, WIDE):
            if id(obj) in inside:
                continue
            path, tags = f"{at}{name}", _part_tags(holder, name, obj)
            brought = prefix + names[id(obj)] in selection.brought and not selection.leaves(path, tags, "parts")
            if brought or selection.holds(path, tags):
                inside.add(id(obj))
                todo.append(obj)
    return frozenset(prefix + path for i, path in names.items() if i not in inside)


def excluded(system, selection) -> dict:
    """what an exclusion of `selection` names of what `system` has: ``{its path: the exclusion}``. A field
    two declarations name is excluded where each of them is"""
    if not selection.leave:
        return {}
    out, kept = {}, set()
    for one in declared(system):
        by = selection.leaves(*one.called)
        if by is None:
            kept.add(one.path)
        else:
            out.setdefault(one.path, by)
    return {path: by for path, by in out.items() if path not in kept}


def slot_out(system, selection, path, given) -> bool:
    """whether a problem on `system` that asks for `selection` leaves out the component `given` where an
    input puts it in the slot at `path`"""
    names = {prefix[:-1]: obj for prefix, obj in parts(system)}
    holder, _, name = path.rpartition(".")
    if holder not in names:
        return False
    return holder in left_out(system, selection) or not selection.holds(path, _part_tags(names[holder], name, given))


def unmatched(selection, there) -> tuple:
    """the entries of `selection` that name none of `there` (`Declared`), as they were written (an exclusion
    with its ``!``). ``default``, a kind and ``*`` are always there to ask for; a side of the limit an unknown
    or a state gives goes with it, and is there to leave out only"""
    known = (DEFAULT, "*", *KINDS)
    wanted = [(e, e) for e in selection.take if e not in known]
    wanted += [(f"!{e}", e) for e in selection.leave if e not in known]
    if not wanted:
        return ()
    there = list(there)
    asked = [d for d in there if d.of is None or d.of.kind == "limits"]
    return tuple(
        written
        for written, e in wanted
        if not any(names_it(e, *d.called) for d in (there if written != e else asked))
    )


def has_side(side, selection, named=False) -> bool:
    """whether a problem that asks for `selection` has `side` (`sides_of`): where no exclusion names it, with
    what gives it (`Selection.takes`; `named`: its call gives that, an unknown it names or a state it gives a
    rate); a side of a limit also where an entry names that side (``strong.max``)"""
    one = side.of
    if selection.leaves(*side.called):
        return False
    if named or selection.takes(one.path, one.tags, one.kind, one.active):
        return True
    if one.kind != "limits":
        return False
    return selection.asks(*side.called) if one.active else side.path in selection.take


def bind(system, selection=None, *, check_dynamics=True, records=True) -> Binding:
    """the references of a problem on `system` that asks for `selection` (a `selection.Selection`; None: a
    plain call's): ONE walk of its parts (`parts`), empty slots included. A part it leaves out (`left_out`)
    is recorded as every other. Without `records` only what is declared is taken (a drawing of the
    problem): no component is asked for its references, so nothing it computes to report them runs."""
    selection = selection if selection is not None else Selection()
    records = {"attributes": {}, "properties": {}, "components": {}} if records else None
    numbers = {"attributes": {}, "properties": {}, "components": {}} if records is not None else None
    out = left_out(system, selection)
    tables = _Tables(selection)
    at = {}  # dotted key -> the object there
    for prefix, comp in parts(system, empty=True):
        key = prefix[:-1]
        if records is not None and key:
            holder = _slot_holder(at, key)
            if holder is not None:  # the reference that fills the slot (an empty slot has one too)
                ref = graph.ref(holder, key.rpartition(".")[2])
                records["components"][key] = ref
                numbers["components"][key] = ref
        if comp is None:
            continue
        at[key] = comp
        if records is not None:
            _add(records, key, comp.internal_references(recache=True, numeric_only=False))
            _add(numbers, key, comp.internal_references(recache=True, numeric_only=True))
        if key in out:
            continue
        tables.add(prefix, comp)
        if check_dynamics and getattr(comp, "_state_space", False) and comp.is_dynamic:
            tables.add_dynamics(prefix, comp)
    left = unmatched(selection, declared(system))
    return Binding(records, numbers, {**tables.finish(), "out": out, "unmatched": left})


def _slot_holder(at, key):
    """the object whose slot the part at `key` fills, or None (a member is not in a slot)"""
    parent, _, name = key.rpartition(".")
    holder = at.get(parent)
    if holder is not None and name in graph.schema(type(holder)).slots:
        return holder
    return None


def bind_records(system, numeric=False) -> dict:
    """the records (or the numbers) alone: what a component that reports what it has just computed
    (`volatile_references`) needs again before each row"""
    out = {"attributes": {}, "properties": {}, "components": {}}
    at = {}
    for prefix, comp in parts(system, empty=True):
        key = prefix[:-1]
        if key:
            holder = _slot_holder(at, key)
            if holder is not None:
                out["components"][key] = graph.ref(holder, key.rpartition(".")[2])
        if comp is None:
            continue
        at[key] = comp
        _add(out, key, comp.internal_references(recache=True, numeric_only=numeric))
    return out


def _add(table, key, own):
    """an object's own references into the table, under its key (the system's under bare names; a
    sub-component leaves out SKIPPED_NAMES)"""
    attributes, properties = table["attributes"], table["properties"]
    if not key:
        attributes.update(own["attributes"])
        properties.update(own["properties"])
        return
    for name, ref in own["attributes"].items():
        if name not in SKIPPED_NAMES:
            attributes[f"{key}.{name}"] = ref
    for name, ref in own["properties"].items():
        properties[f"{key}.{name}"] = ref


class _Tables:
    """what a problem that asks for `selection` has of what each part that is in it declares, as its plan
    reads it (`finish`):

    - ``attrs``: the references of what it has, by table (``solver.var`` ...), each under its name;
    - ``type``: the declarations' instances: every signal, unknown, equation, limit and objective
      declared, whether it has it or not (one named at the call need not be asked for), and the
      integrators it has;
    - ``limits``: the sides of what each unknown, state and limit gives, by the path of that (`Declared`),
      whether it has them or not (`has_side` says);
    - ``procedures``: ``{name: (object, method name, mode)}`` of those it runs;
    - ``missing``: what it has that reaches into an empty slot, with its ``on_missing`` policy;
    - ``dynamic_comps``: the state-space parts it has."""

    def __init__(self, selection):
        self.selection = selection
        ends = ("signal.target", "signal.source", "signal.signal", "time.var", "time.rate")
        solved = (f"solver.{end}" for end in _SOLVED)
        self.attrs = {table: {} for table in (*solved, *ends, *DYNAMICS)}
        self.types = {"solver": {}, "signal": {}, "time": {}}
        self.limits, self.procedures, self.missing, self.dynamic_comps = {}, {}, {}, {}

    def add(self, prefix, comp):
        """what `comp`, the part at the dotted prefix `prefix`, declares"""
        for one in declared_by(prefix, comp):
            if one.of is not None:
                self.limits.setdefault(one.of.path, []).append(one)
                if one.of.kind == "limits" and has_side(one, self.selection):
                    self._side(one)
                continue
            has = self.selection.takes(one.path, one.tags, one.kind, one.active)
            if one.kind == "limits":
                self.types["solver"][one.path] = one.inst
            elif one.kind == "procedures":
                if has:
                    self.procedures[one.path] = (comp, one.path[len(prefix) :], one.inst)
            elif one.kind == "signals":
                self._ends("signal", one, has, typed=True)
            elif one.kind == "states":
                self._ends("time", one, has, typed=has)
            else:
                self._solved(one, has)

    def _ends(self, family, one, has, typed):
        """a signal's or an integrator's references. One with an end in an empty slot is out until the slot
        is filled (an integrator says so, as an unknown does)"""
        refs = one.inst.as_ref_dict()
        if any(ref is None for ref in refs.values()):
            if has and family == "time":
                self.missing[one.path] = "warn"
            return
        if typed:
            self.types[family][one.name] = one.inst
        if has:
            for end, ref in refs.items():
                self.attrs[f"{family}.{end}"][one.name] = ref

    def _side(self, side):
        """how far a value is inside a side of its limit, by the side's path (``strong.max``)"""
        ref = side.inst.within(side.side)
        if ref is None:  # (what is limited, or the side, is in an empty slot)
            self.missing[side.path] = "warn"
        else:
            self.attrs["solver.limit"][side.path] = ref

    def _solved(self, one, has):
        """an unknown's, an equation's or an objective's reference. Two declarations of one field are one
        unknown, that the problem has where it has either"""
        # (here, not at the top: the problem package imports this module)
        from engforge.problem.options import IllegalArgument

        kind = one.inst.solver.slvtype
        ref = one.inst.as_ref_dict()[kind]
        if ref is None:  # (it reaches into an empty slot)
            if has:
                self.missing[one.path] = getattr(one.inst.solver, "on_missing", "warn")
            return
        table = self.attrs[f"solver.{kind}"]
        prior = table.get(one.path)
        if kind == "var" and isinstance(prior, Ref) and prior.address != ref.address:
            raise IllegalArgument(
                f"solver var name collision: {one.path!r} resolves to two different targets "
                f"({prior.comp}.{prior.key} and {ref.comp}.{ref.key})"
            )
        if one.path not in self.types["solver"] or (has and prior is None):
            self.types["solver"][one.path] = one.inst
        if has and prior is None:
            table[one.path] = ref

    def add_dynamics(self, prefix, comp):
        """a state-space part's states, each with its rate, and its inputs and outputs, under its path
        (`STATE_SPACE`)"""
        rates = comp.dXtdt_ref
        for name, ref in comp.Xt_ref.items():
            if self.selection.takes(f"{prefix}{name}", (), "states"):
                self.attrs["dynamics.state"][f"{prefix}{name}"] = ref
                self.attrs["dynamics.rate"][f"{prefix}{name}"] = rates[name]
        for table, refs in (("dynamics.input", comp.Ut_ref), ("dynamics.output", comp.Yt_ref)):
            self.attrs[table].update((f"{prefix}{name}", ref) for name, ref in refs.items())
        self.dynamic_comps[prefix[:-1]] = comp

    def finish(self) -> dict:
        """the tables. A state two integrators march, or an integrator and a state-space part, is refused:
        it has one rate"""
        from engforge.problem.options import IllegalArgument

        by = {ref.address: (path, None) for path, ref in self.attrs["dynamics.state"].items()}
        for name, ref in self.attrs["time.var"].items():
            path, other = by.setdefault(ref.address, (f"{self.types['time'][name].var}", name))
            if other != name:
                also = f"the integrator {other}" if other is not None else "a state-space part"
                raise IllegalArgument(
                    f"the state {path!r} is marched by the integrator {name} and by {also}: a state has one "
                    f"rate. Give each a tag (tag=) and ask for one of them (tags=)"
                )
        return {
            "attrs": self.attrs,
            "type": self.types,
            "limits": self.limits,
            "procedures": self.procedures,
            "missing": self.missing,
            "dynamic_comps": self.dynamic_comps,
        }
