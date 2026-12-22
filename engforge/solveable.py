import functools
import numpy


from engforge.engforge_attributes import AttributedBaseMixin
from engforge.configuration import Configuration
from engforge.problem.graph import graph, is_collection
from engforge.problem.graph import Missing, member_items
from engforge.properties import *
from engforge.system_reference import *
from engforge.solver_utils import *

import itertools


class SolvableLog(LoggingMixin):
    pass


log = SolvableLog()





class SolveableMixin(AttributedBaseMixin):  #'Configuration'
    """commonality for components,systems that identifies subsystems and states for solving.

    This class defines the update structure of components and systems, and the storage of internal references to the system and its components. It also provides a method to iterate over the internal components and their references.

    Importantly it defines the references to the system and its components, and the ability to set the system state from a dictionary of values across multiple objects. It also provides a method to iterate over the internal components and their references. There are several helper functions to these ends.
    """

    #: set True on a class whose `internal_references` builds references from what the component
    #: has just computed (values, not live getters): a problem then gathers the references of
    #: its tree again before every row it records
    volatile_references = False

    @property
    def time(self):
        """the time this object reads: the clock of the transient marching it (a system in a slot
        follows the transient that holds it), else the time the last transient that kept what it
        marched left it at, else 0 (`graph.clock`)"""
        return graph.time(self)


    # Procedures: methods tagged @Solver.procedure
    @classmethod
    def procedures_classdef(cls) -> dict:
        """``{name: (combos or None, mode)}`` for the methods tagged ``@Solver.procedure`` on this
        class and its bases, in definition order. What a subclass defines under the same name
        replaces the base's procedure: an attribute, or a field or a declaration (attrs takes those
        out of the class body). A procedure defined below a field of its name stays here, and the
        problem graph refuses it: on an instance the name gives the field's value."""
        key = f"_{cls.__name__}_procedures"
        cached = cls.__dict__.get(key)
        if cached is not None:
            return cached
        from engforge.attr_solver import PROCEDURE_ATTR

        out = {}
        for klass in reversed(cls.__mro__):
            own = {a.name for a in klass.__dict__.get("__attrs_attrs__", ()) if not a.inherited}
            for name in own:
                out.pop(name, None)
            for name, val in vars(klass).items():
                if callable(val) and hasattr(val, PROCEDURE_ATTR):
                    out[name] = getattr(val, PROCEDURE_ATTR)
                elif name in out:
                    del out[name]
        setattr(cls, key, out)
        return out

    def collect_procedures(self) -> dict:
        """``{dotted name: (bound method, combos or None, mode)}`` for every procedure in this
        component's tree: parents before their children, each component's procedures in definition
        order."""
        from engforge.binding import parts

        out = {}
        for pre, comp in parts(self):  # the members of a wide collection too
            if not isinstance(comp, SolveableMixin):
                continue
            for name, (combos, mode) in type(comp).procedures_classdef().items():
                out[pre + name] = (getattr(comp, name), combos, mode)
        return out

    # internals caching
    # instance attributes

    @functools.cached_property
    def signals(self):
        """this is just a record of signals from this solvable"""
        return {k: getattr(self, k) for k in self.signals_attributes()}

    @functools.cached_property
    def solvers(self):
        """this is just a record of any solvable attribute. dont use this to get the attribute, use another strategy"""
        return {k: getattr(self, k) for k in self.solvers_attributes()}

    @functools.cached_property
    def transients(self):
        """this is just a record of any transient attribute. dont use this to get the transient, use another strategy"""
        return {k: getattr(self, k) for k in self.transients_attributes()}

    @property
    def iterable_components(self) -> dict:
        """the collections in this object's slots that a verb goes through one member at a time
        (not `wide`): the slots the problem graph lists for the class, read as they are now."""
        out = {}
        for name in graph.schema(type(self)).slots:
            held = getattr(self, name, None)
            if is_collection(held) and not held.wide:
                out[name] = held
        return out

    def internal_references(self, recache=False, numeric_only=False) -> dict:
        """the references to this object's own fields and properties, by name: what a problem's
        rows record of it (binding.bind). A component overrides it to report more, such as
        references to what it has just computed (``volatile_references = True``)."""
        return self._gather_references(numeric_only=numeric_only)

    def _gather_references(self, numeric_only=False) -> dict:
        out = {}
        out["attributes"] = at = {}
        out["properties"] = pr = {}

        for key in self.system_properties_classdef():
            pr[key] = graph.ref(self, key)

        if numeric_only:
            for key in self.numeric_fields():
                at[key] = graph.ref(self, key)
        else:
            for key in self.input_fields((list, tuple, dict)):
                at[key] = graph.ref(self, key)

        return out

    def _iterate_components(self):
        """sets the current component for each product combination of iterable_components"""

        components = self.iterable_components

        if not components:
            yield  # enter once
        else:

            def _gen(gen, compkey):
                for itemkey, item in gen:
                    yield compkey, itemkey

            iter_vals = {
                cn: _gen(comp._item_gen(), cn) for cn, comp in components.items()
            }

            for out in itertools.product(*list(iter_vals.values())):
                for ck, ikey in out:
                    components[ck].current_item = ikey
                yield out


    # IO Functions
    def _validate_input_key(self, k):
        """validate ONE run-input key (plain field, slot, or dotted path) and
        return the extra accepted types for its values (slot classes)."""
        from engforge.problem.options import IllegalArgument

        if "." not in k:
            inpossible = set.union(
                set(self.input_fields()), set(self.slots_attributes())
            )
            if k not in inpossible:
                raise IllegalArgument(
                    f"{k}=: {type(self).__name__} has no field or slot {k!r}, and {k} is no option "
                    f"of the verb"
                )
        elif k.split(".")[0] not in self.slots_attributes():
            slots = ", ".join(self.slots_attributes()) or "none"
            raise IllegalArgument(
                f"{k}=: {k.split('.')[0]!r} is no slot of {type(self).__name__}: a dotted input goes "
                f"through slots (its slots: {slots})"
            )
        else:
            # a path names a field or a slot of what this object holds now, as an input is written
            # there; one that names nothing is refused
            found = self._input_path(k)
            if isinstance(found, str):
                raise IllegalArgument(f"{k}=: {found}")
            if found is None:  # through an empty slot the classes decide
                named = graph.resolve(type(self), k)
            else:
                named = graph.schema(type(found[0])).named(found[1])
            kind = getattr(named, "kind", None)  # (an Unknown has none)
            if kind == "property":
                raise IllegalArgument(
                    f"{k}=: {k.rpartition('.')[2]!r} is a property, computed: an input is a field "
                    f"or a slot"
                )
            if kind == "slot" and found is not None:
                return [named.attr]  # a slot of what it holds now takes the class it accepts
        subslot = self.check_ref_slot_type(k)
        return subslot if subslot is not None else []

    def _input_path(self, path):
        """what the dotted input `path` names on this object as it is now, walked along what it
        holds as an input is written there: a slot by its name (a collection's own slots before
        its members), a member by its key (the longest first: a key may hold dots), and a
        collection seen one member at a time along the member it shows, whose fields a problem
        reports under the collection's path. ``(object, name)`` of the field, property or slot it
        ends on, else why no input is written there (a str): what the classes say where none of
        them can have the rest. None through an empty slot it reaches along slots: the classes
        decide."""
        obj, at, rest = self, "", path
        member = False  # the walk went into a member
        seen = None  # the first collection seen one member at a time whose member the walk is in
        shows = shown = None  # the member it shows, and why a path cannot go past its fields
        two = lambda hint: (
            f"{seen!r} and {at!r} are each seen one member at a time, and a path goes through at "
            f"most one collection seen one member at a time unless it gives each member's key: "
            f"{hint!r}"
        )
        while True:
            head, _, tail = rest.partition(".")
            sch = graph.schema(type(obj))
            named = sch.named(head)
            if named is not None and not tail:
                if shown and (obj is not shows or named.kind == "slot"):
                    return shown
                return obj, head
            if named is not None and named.kind == "slot":
                if obj.__dict__.get(head) is not None:
                    obj, at, rest = obj.__dict__[head], f"{at}.{head}" if at else head, tail
                    continue
            elif is_collection(obj):
                items = [(str(k), m) for k, m in member_items(obj)]
                key = max((k for k, _ in items if rest.startswith(k + ".")), key=len, default=None)
                if key is not None:  # a member by its key
                    if not obj.wide:
                        if shown:
                            return two(f"{at}.{rest}")
                        seen = seen or at
                    obj, at, rest = dict(items)[key], f"{at}.{key}", rest[len(key) + 1 :]
                    member = True
                    continue
                if named is None:  # the path names an attribute of the members
                    current = obj.current if items and not obj.wide else None
                    cls = type(current) if current is not None else obj.component_type
                    held = graph.schema(cls) if isinstance(cls, type) else None
                    if held is not None and held.named(head) is None:
                        # no member has it: a member's key that is not there, else what it lacks
                        parts = rest.split(".")
                        for i in range(1, len(parts)):
                            if held.named(parts[i]) is not None:
                                gone = ".".join(parts[:i])
                                return shown or f"the member {gone!r} of {at!r} is not there"
                        return held.missing(parts[-1]).reason
                    if obj.wide:
                        last = rest.rpartition(".")[2]
                        return (
                            f"it names {last!r} on every member of {at!r}, and an input names one "
                            f"field: give the member's key"
                        )
                    if not items:
                        return shown or f"the collection {at!r} has no members"
                    key = next(k for k, m in items if m is current)
                    hint = f"{at}.{key}.{rest}"
                    if seen:
                        return two(hint)
                    seen, shows = at, current
                    shown = (
                        f"{at!r} is seen one member at a time: an input names a field of the "
                        f"member it shows, and its slots by the member's key: {hint!r}"
                    )
                    obj, at, member = current, f"{at}.{key}", True
                    continue
            # it stops: what no object of the classes can have, else what this object lacks now
            out = graph.resolve(type(obj), rest)
            if isinstance(out, Missing):
                return out.reason
            if not member:
                # an empty slot reached along slots (the system's own, or a slot of what it holds
                # there): another input of the same point may fill it, so what the slots accept
                # decides (graph.resolve), as before the walk. A member's is refused.
                return None
            return shown or f"the slot {head!r} of {at!r} is empty"

    @staticmethod
    def _test_input_value(v, addty):
        """a value an input takes: a number, text, None, a component for a slot, or a `Trace` (a
        simulate's: the problem checked its verb and its field)"""
        from engforge.trace import Trace

        return isinstance(v, (int, float, str, Trace, *addty)) or v is None

    @staticmethod
    def _refused_value(k, v, addty) -> str:
        """what the refusal of the value `v` for the input `k` says: what it was given and what it
        takes; for a slot (`addty` holds the class it takes), that class"""
        takes = [t for t in addty if isinstance(t, type) and issubclass(t, Configuration)]
        if not takes:
            return (
                f"{k} was given {v!r}: an input takes a number, a text, None or a value over time "
                f"(a Trace); a slot takes a component"
            )
        owner, _, name = k.rpartition(".")
        of = f" of {owner!r}" if owner else ""
        return f"the slot {name!r}{of} takes a {takes[0].__name__}, not a {type(v).__name__}"

    def parse_run_kwargs(self, **kwargs):
        """ensures correct input for simulation.

        Keys may be plain fields, dotted paths, or comma-joined GROUPS
        (``"a,comp.b": [(1,2),(3,4)]``) whose rows vary jointly (zipped) and
        cross the other inputs — a partial factorial, not a full outer product.

        :returns: dict of {key: list-of-values} for plain keys and
                  {group_key: list-of-row-tuples} for group keys.
        """
        from engforge.inputs import (
            is_group_key,
            split_group_key,
            normalize_group_rows,
        )
        from engforge.problem.options import IllegalArgument

        _input = {}
        seen_subkeys = set()

        for k, v in kwargs.items():
            if is_group_key(k):
                subkeys = split_group_key(k)
                dupes = seen_subkeys.intersection(subkeys)
                if dupes:
                    raise IllegalArgument(
                        f"{k!r}: {', '.join(repr(d) for d in sorted(dupes))} given in another group "
                        f"or as an input of its own too: each input is given once"
                    )
                seen_subkeys.update(subkeys)

                addtys = [self._validate_input_key(sk) for sk in subkeys]
                rows = normalize_group_rows(k, subkeys, v)
                for i, row in enumerate(rows):
                    for sk, addty, vi in zip(subkeys, addtys, row):
                        if not self._test_input_value(vi, addty):
                            raise IllegalArgument(
                                f"the group {k!r}, row {i}: {self._refused_value(sk, vi, addty)}"
                            )
                _input[k] = rows
                continue

            if k in seen_subkeys:
                raise IllegalArgument(f"{k!r}: given in a group too: each input is given once")
            seen_subkeys.add(k)
            addty = self._validate_input_key(k)

            # Ensure Its a List
            if isinstance(v, numpy.ndarray):
                v = v.tolist()

            if not isinstance(v, list):
                v = [v]
            for vi in v:
                if not self._test_input_value(vi, addty):
                    raise IllegalArgument(self._refused_value(k, vi, addty))

            _input[k] = v

        return _input

