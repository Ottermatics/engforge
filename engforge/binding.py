"""A problem's references (S3 binding): ONE walk of what its system answers for (`parts`: what it
reaches through its slots, and the members of its wide collections, each once under its name)
gives

- `records`: ``{"attributes", "properties", "components"}``, by dotted key, what a row records and
  what inputs are written through (each object reports its own with `internal_references`, the hook
  a component overrides to report what it has just computed);
- `numbers`: the same with the number fields only (unknowns named by path);
- `solver`: the declarations the selection takes, ``{"comps", "attrs", "type", "skipped",
  "missing", "dynamic_comps"}``, the dynamics of the tree among them, plus ``add_vars``.

The references are the graph's (`graph.ref`, `graph.locate`): one per attribute while an open
problem holds the object, kept on it only that long. Nothing is cached on the objects otherwise."""

from typing import NamedTuple

from engforge.problem.graph import WIDE, graph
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
#: a state-space part: an object whose class sets ``_state_space = True`` (as the engforge-3dyn
#: package's `engforge_3dyn.DynamicsMixin` does). A problem reads these of it and nothing else: whether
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


def parts(system, empty=False):
    """``(dotted prefix, object)`` for every object a problem on `system` answers for: what it
    reaches through its slots, and the members of its wide collections with what they hold (C4: a
    member is part of the problem like a component a slot holds), each once under its name
    (`graph.paths`). A one-at-a-time collection's members are not walked: the collection reports
    its current member itself (a problem's own iteration replaces that mode in step I4). With
    `empty`, an empty slot is yielded as ``(prefix, None)``. Two objects under one name (a
    collection's slot and a member with that key, or a member's slot and a member whose key holds
    a dot), or an empty slot and a member, raise IllegalArgument."""
    named = {}  # prefix -> what is there (None: an empty slot)
    for prefix, obj in graph.walk(system, members=WIDE, empty=empty):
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


def declaring(system):
    """``(dotted prefix, object)`` for every object whose declarations join a problem on `system`:
    its parts (`parts`)"""
    return parts(system)


def bind(system, selection=None, *, check_dynamics=True, records=True) -> Binding:
    """the references of a problem on `system` for the options `selection` (combos, slv_vars,
    activate, ..., add_vars): ONE walk of its parts (`parts`), empty slots included. Without
    `records` only the declarations are taken (a drawing of the problem): no component is asked
    for its references, so nothing it computes to report them runs."""
    from engforge.solver_utils import combo_filter

    kw = selection if selection is not None else {}
    records = {"attributes": {}, "properties": {}, "components": {}} if records else None
    numbers = {"attributes": {}, "properties": {}, "components": {}} if records is not None else None
    declared = _Declarations(kw, combo_filter)
    dynamics = ({name: {} for name in DYNAMICS}, {}) if check_dynamics else None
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
        declared.add(prefix, comp)
        if dynamics is not None and getattr(comp, "_state_space", False) and comp.is_dynamic:
            _add_dynamics(dynamics, prefix, comp)
    solver = declared.finish(dynamics)
    if records is not None and kw.get("add_vars"):
        _add_vars(system, solver, numbers, kw["add_vars"])
    return Binding(records, numbers, solver)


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


class _Declarations:
    """the declarations of the objects of a walk that the selection takes (collect_solver_refs)"""

    def __init__(self, kw, check):
        self.kw, self.check = kw, check
        self.comps, self.attrs, self.types, self.skipped, self.missing = {}, {}, {}, {}, {}

    def add(self, key, conf):
        """the declarations of `conf`, at the dotted prefix `key` ("" for the system)"""
        from engforge.attributes import ATTR_BASE, AttributeInstance
        from engforge.engforge_attributes import AttributedBaseMixin
        from engforge.problem.options import IllegalArgument  # (the problem package imports this module)

        check, check_kw = self.check, self.kw
        attr_dict, cls_dict, skipped, missing = self.attrs, self.types, self.skipped, self.missing
        # both tables from one list of the kinds of declaration: a kind a forgotten class made can be
        # collected between two reads of the list (the list holds them weakly)
        kinds = ATTR_BASE.subclasses()
        atrs = conf.collect_inst_attributes(kinds)
        rawattr = conf.collect_inst_attributes(kinds, handle_inst=False)
        self.comps[key] = conf
        for atype, aval in atrs.items():
            ck_type = rawattr[atype]
            if atype not in cls_dict:
                cls_dict[atype] = {}
            if not (isinstance(aval, dict) and aval):
                if atype not in attr_dict or not attr_dict[atype]:
                    attr_dict[atype] = {}
                continue
            for k, pre, val in ATTR_BASE.unpack_atrs(aval, atype):
                if isinstance(val, (AttributedBaseMixin, ATTR_BASE)):
                    continue  # a component (slots)
                if val is None:
                    # a declared unknown, equation, limit or objective whose own reference
                    # resolved into an empty slot: the problem applies its on_missing policy
                    # (k == its own kind guards against the other, unused entries of an instance)
                    decl = pre.split(".")[-1]
                    slv = getattr(getattr(conf, decl, None), "solver", None)
                    kind = getattr(slv, "slvtype", None)
                    policy = getattr(slv, "on_missing", "warn")
                    if kind == "var" and k == "var":
                        missing[f"{key}{slv.var}"] = policy
                    elif kind is not None and k == kind:
                        name = f"{key}{decl}"  # an equation, limit or objective, when selected
                        taken = graph.takes(check_kw, type(conf), decl) if check else None
                        if not check or check(
                            f"{atype}.{k}", name, rawattr[atype][decl], check_kw, taken=taken
                        ):
                            missing[name] = policy
                    continue

                slv_type = None
                pre_var = pre.split(".")[-1]
                if hasattr(conf, pre_var):
                    _var = getattr(conf, pre_var)
                    if isinstance(_var, AttributeInstance):
                        slv_type = _var
                val_type = ck_type[pre_var]
                var_name = slv_type.get_alias(pre) if slv_type else pre_var
                scope_name = f"{key}{var_name}"  # the declaration's name in the problem
                cls_dict[atype][scope_name] = val_type

                pre = f"{atype}.{k}"
                if pre not in attr_dict:
                    attr_dict[pre] = {}
                if isinstance(val, Ref) and val.allow_set:
                    # a var skipped in this table is skipped by its target (not its bare name:
                    # `turb.A_t` and a root `A_t` are different targets)
                    if val.address in set(skipped.get(pre, ())):
                        continue
                # the combos the map tags it with (graph.takes); its name and activity per object
                taken = graph.takes(check_kw, type(conf), pre_var) if check else None
                if check and not check(pre, scope_name, val_type, check_kw, taken=taken):
                    skipped.setdefault(pre, [])
                    if isinstance(val, Ref) and val.allow_set:
                        skipped[pre].append(val.address)
                    else:
                        skipped[pre].append(scope_name)
                    continue
                if val:
                    if isinstance(val, Ref) and val.allow_set:
                        # two declarers may compose to one name: the same target merges, a
                        # different target is a naming conflict
                        prior = attr_dict[pre].get(scope_name)
                        if isinstance(prior, Ref) and prior.address != val.address:
                            raise IllegalArgument(
                                f"solver var name collision: {scope_name!r} resolves to two "
                                f"different targets ({prior.comp}.{prior.key} and "
                                f"{val.comp}.{val.key})"
                            )
                    attr_dict[pre].update({scope_name: val})
                elif not attr_dict[pre]:
                    attr_dict[pre] = {}

    def finish(self, dynamics) -> dict:
        """the tables, with the dynamics of the tree (`dynamics`: each dynamic component's states,
        inputs, outputs and rates under its path, and the components; None: none taken)"""
        out = {
            "comps": self.comps,
            "attrs": self.attrs,
            "type": self.types,
            "skipped": self.skipped,
            "missing": self.missing,
        }
        attr_dict, skipped, check, check_kw = self.attrs, self.skipped, self.check, self.kw
        if dynamics is None:
            for name in DYNAMICS:
                attr_dict[name] = {}
            return out
        dyn_refs, out["dynamic_comps"] = dynamics
        if not (check or any(v for v in skipped.values())):
            attr_dict.update(dyn_refs)  # nothing to check: every one of them
            return out
        for pre, refs in dyn_refs.items():
            skipped.setdefault(pre, [])
            attr_dict.setdefault(pre, {})
            for var, ref in refs.items():
                if not isinstance(ref, Ref):
                    continue
                if not ref.allow_set:  # a rate: no selection
                    attr_dict[pre][var] = ref
                    continue
                if check and isinstance(var, str) and check(pre, var, ref.comp, check_kw):
                    attr_dict[pre][var] = ref
                elif check:
                    skipped[pre].append(var)
        return out


def _add_dynamics(dynamics, prefix, conf):
    """a state-space part's state, input, output and rate references, under its path (`STATE_SPACE`)"""
    tables, comps = dynamics
    tables["dynamics.state"].update({f"{prefix}{k}": v for k, v in conf.Xt_ref.items()})
    tables["dynamics.input"].update({f"{prefix}{k}": v for k, v in conf.Ut_ref.items()})
    tables["dynamics.output"].update({f"{prefix}{k}": v for k, v in conf.Yt_ref.items()})
    tables["dynamics.rate"].update({f"{prefix}{k}": v for k, v in conf.dXtdt_ref.items()})
    comps[prefix[:-1]] = conf


def _add_vars(system, solver, numbers, addvar):
    """``add_vars``: unknowns made from number fields by name pattern (a str, a list, or a dict of
    name -> {"min": , "max": } bounds); each is positive only unless bounded otherwise"""
    import fnmatch
    from engforge.attr_solver import Solver, SolverInstance

    base = {"min": 0, "max": None}
    if isinstance(addvar, str):
        addvar = [a.strip() for a in addvar.split(",")]
    added = set()
    names = list(numbers["attributes"])
    for pattern in addvar:
        if isinstance(addvar, dict) and isinstance(addvar[pattern], dict):
            bounds = {**base, **addvar[pattern]}
        elif isinstance(addvar, dict):
            raise ValueError(f"dictionary must have a subdictionary for {pattern}")
        else:
            bounds = dict(base)
        for name in fnmatch.filter(names, pattern):
            if name in added:
                continue
            added.add(name)
            ref = numbers["attributes"][name].copy()
            declared = Solver.declare_var(name)
            declared.constraints[0]["value"] = bounds["min"]
            declared.constraints[1]["value"] = bounds["max"]
            solver["attrs"].setdefault("solver.var", {})[name] = ref
            solver["type"].setdefault("solver", {})[name] = SolverInstance(declared, system)
