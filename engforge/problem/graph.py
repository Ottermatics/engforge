"""The problem graph: the map of the problem space.

`graph.G` is a `networkx.MultiDiGraph`. It maps every @forge class (``register``), the attributes
and declarations on it, the combos the declarations are tagged with, and every instance
and what holds it. It validates the relationships between components: every path a declaration
names becomes a ``names`` edge to the attribute it reaches, through the classes the slots accept.
It routes events to the problems an instance is part of. It owns no logs or references, and one
value per object only: the time a transient that kept what it marched (or a problem's set_time)
left it at (`times`, kept or put back through the problems' change logs). Problems own the state of
their run.

Nodes (``kind``):
  class        the class                  @forge registers it
  field / property / slot   ("attr", class, name)   the class's own attributes
  signal / unknown / equation / limit / objective / integrator / procedure
               ("decl", class, name)      a declaration on the class
  combo        ("combo", name)            "*" is every problem (an untagged signal or procedure)
  axis         ("axis", name)             what a getter or procedure reading the clock reads
  instance     its uid: an int, counted   a forge object, when it is built (``add``); a uid is
                                          never given to another object in the process

Addresses: the field, property or slot `name` of an instance is ``(uid, name)``: a Ref's
``address``, and what a cached value is registered as reading (``keep``); ``gid`` numbers each
address (an int, counted) while its instance lives, and ``address`` gives a gid's address back.

Edges (key): inherits (class -> base), has (class -> attribute), accepts (slot -> class),
member_type (collection class -> class), declares (class -> declaration), tagged (declaration ->
combo, exactly as a selection matches it), and the names edges, keyed (role, path), the role one of
"signal target", "signal source", "unknown", "lhs", "rhs", "objective", "integrated state",
"rate". Every path a declaration names is a names edge to the attribute it reaches; when what it
reaches depends on what an instance holds (a slot typed by a base class, a collection whose
members' class is given per instance), to the slot it goes through, with the rest of the path as
`rest`. Edge data: `path`, `rest` ("" when the classes decide the path to the end), `fan` (it
runs through a collection: it names that attribute on every member), `kind` (read or write) and
`source` ("declared"). The access edges are the static map: what a getter reads and what a
procedure reads and writes (its row, engforge.access), keyed ("reads", path) and ("writes", path)
from the getter's property node or the procedure's declaration node, drawn the same way (a read of
the clock: to
``("axis", "time")``), with `source` "rule" (read off its source) or "stated" (``reads=`` /
``writes=``). They are drawn when a problem first holds the class (``verify(root)``); a function
the rule cannot follow carries its `refused` (an access.Refusal) on its node and draws none. An
instance has its ``instance_of`` edge to its class,
``("holds", slot)`` edges to the components its slots hold and ``("member", key)`` edges to a
collection's members: a component may have any number of holders.

Events: a write (``written``) moves the event stamp, forgets the cached values registered as
reading it (``keep``), and is routed by the membership index to the open problems that contain the
object: the innermost logs the old value (configuration.log_old), and every one counts a write to a
dynamic component's parameter. A change of what an object holds (``restructured``) moves its edges
and the structure epoch, and every open problem that contains the holder grows with what it reaches
now. A problem registers its scope when it opens (``open``) and lets go when it closes (``close``);
the scope and the change logs are the problem's.

@forge adds the class node (``register``); its attributes, declarations and names edges are mapped
when the class is verified: when a problem first needs it, or on ``graph.verify()``. The registry
holds the latest class of each name (module and qualified name): a class defined again, by a
notebook cell or a function run again, replaces the one before, which stays in the map, marked
superseded, while a class in the map still accepts or names it.

Validation: a declaration's paths are checked against what an object
holds when it is built (``check_declaration``) and when a problem starts (``verify(root)``, which
also warns once for each class whose getters or procedures the access rule cannot follow); the
class findings (``graph.verify()``) are a static lint of what no object of a class can satisfy as
the registered classes stand.
"""

from collections import namedtuple
import fnmatch
import itertools
import numbers
import types
import typing
import weakref

import attrs
import networkx as nx

from engforge.properties import properties_of

#: the code running while mapping (`ProblemGraph.push_mark`): its `kind`; its `name` (the model's
#: code: its name; the engine's: None, or a child problem's name); the object it runs on (the
#: model's: its object; the engine's: the system of its problem, the component of a lifted unknown,
#: or None for a put-back); and the mark that was innermost when it started (`parent`)
Mark = namedtuple("Mark", "kind name obj parent")

#: what a path names when the classes decide it: kind is "field", "property" or "slot"; `fan`
#: when it runs through a collection (it names that attribute on every member); `name` is the
#: attribute's name on `owner`
Named = namedtuple("Named", "kind owner attr fan name", defaults=(False, None))
#: no class can have what the path names
Missing = namedtuple("Missing", "reason")
#: a write whose old value is not logged (graph.written)
_NOT_LOGGED = object()
#: the name of a collection's address of which members it holds (a value read through it reads it)
MEMBERS = "<members>"
#: the sources of the static map's edges (a tally's edges are "tallied")
_STATIC = ("rule", "stated", "declared")
#: the class attribute a class's ClassSchema is kept in: it lives as long as the class does
SCHEMA_ATTR = "_problem_graph_schema"
#: what the path names depends on what an instance holds
Unknown = namedtuple("Unknown", "reason")
#: whether a declaration reads or writes what each role of its paths names (the names edges' kind)
_ROLE_KIND = {
    "signal target": "write", "signal source": "read", "unknown": "write", "lhs": "read",
    "rhs": "read", "objective": "read", "integrated state": "write", "rate": "read",
}
_WRITES_PROPERTY = "names a property; a procedure writes fields and slots"


def _reads_clock(path) -> bool:
    """a stated read of the time axis: ``time`` (or ``comp.time``: the clock its component reads)"""
    return path.rpartition(".")[2] == "time"


class SchemaError(Exception):
    """declarations that cannot work, one line each, naming the class and the declaration"""


_ComponentIter = None  # engforge.component_collections imports this module: resolved on first use
_Configuration = None


def _configuration():
    """engforge.configuration.Configuration (which imports this module)"""
    global _Configuration
    if _Configuration is None:
        from engforge.configuration import Configuration as _Configuration
    return _Configuration


def is_collection(obj) -> bool:
    """a ComponentDict / ComponentIterator, class or instance: its members hold the attributes"""
    global _ComponentIter
    if _ComponentIter is None:
        from engforge.component_collections import ComponentIter as _ComponentIter
    if isinstance(obj, type):
        return issubclass(obj, _ComponentIter)
    return isinstance(obj, _ComponentIter)


#: `members` of held / paths / walk: the members of the collections a problem sees whole (`wide`),
#: not those of a collection seen one member at a time: what a problem answers for
WIDE = "wide"


def walks_members(obj, members) -> bool:
    """whether a walk with `members` (True: every collection's, WIDE: a wide collection's, False:
    none) goes into the members of `obj`"""
    if members is True:
        return True
    return members == WIDE and is_collection(obj) and bool(getattr(obj, "wide", False))


def member_items(holder):
    """``(key, member)`` for the components a collection holds, in order, keyed as its references
    name them; nothing for anything else"""
    if not is_collection(holder):
        return
    data = holder.__dict__.get("_data")
    if data is None:
        return
    Configuration = _configuration()
    items = data.items() if isinstance(data, dict) else enumerate(data)
    for key, member in items:
        if isinstance(member, Configuration):
            yield holder._item_key(key, member), member


def _names(value) -> tuple:
    """a selection option's names (a comma separated string, a list, or a set: sorted, so that the
    combo index does not depend on its order), without the spaces around them, as a tuple; None
    stays None"""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.split(",")
    if isinstance(value, (set, frozenset)):
        value = sorted(value)
    if isinstance(value, (list, tuple)):
        return tuple(v.strip() if isinstance(v, str) else v for v in value)
    return (value,)


def _selection_key(selection) -> tuple:
    """``(take, leave)`` of a problem's ``combos=``: the entries that take what they match, and those
    written ``!x`` that leave out what ``x`` matches. Exclusions alone leave them out of the default
    selection (``default``)"""
    groups = (_names(selection["combos"]) if "combos" in selection else ()) or ()
    take = tuple(g for g in groups if not (isinstance(g, str) and g.startswith("!")))
    leave = tuple(g[1:].strip() for g in groups if isinstance(g, str) and g.startswith("!"))
    if leave and not take:
        take = ("default",)
    return take, leave


def _matches(name, pattern) -> bool:
    """a combo name against a name in a selection: a pattern when it has ``*``"""
    return fnmatch.fnmatch(name, pattern) if "*" in pattern else name == pattern


#: the key under which a change log keeps the time an object had (graph.keep_time)
TIME_KEY = "<time>"
#: the time of an object no kept transient has left anywhere
NO_TIME = object()


class KeptTime:
    """the time an object was left at, as a change log keeps it: the entry
    ``(KeptTime(uid), "time", old)`` is read and put back like a field's"""

    __slots__ = ("u",)

    def __init__(self, u):
        self.u = u

    @property
    def time(self):
        return graph.times.get(self.u, NO_TIME)

    @time.setter
    def time(self, t):
        if not graph.restoring:  # a logged write, as a field's: the problems holding it learn it
            graph.log_time(self.u)
        graph.put_time(self.u, t)


def split_targets(path) -> list:
    """the targets a signal's target string names: comma separated, spaces around them dropped"""
    if not isinstance(path, str):
        return [path]
    return [part.strip() for part in path.split(",") if part.strip()]


class ByName:
    """a bound method as a declaration's path: its object and its name, the method looked up at each
    call, so one replaced on the object or its class is the one called. Two are equal where they name
    one method of one object"""

    __slots__ = ("owner", "__name__")

    def __init__(self, method):
        self.owner, self.__name__ = method.__self__, method.__name__

    def __call__(self, *args, **kw):
        return getattr(self.owner, self.__name__)(*args, **kw)

    def __eq__(self, other):
        return type(other) is ByName and other.owner is self.owner and other.__name__ == self.__name__

    def __hash__(self):
        return hash((id(self.owner), self.__name__))


def members_of(holder) -> list:
    """the components a collection holds, in order; empty for anything else"""
    return [member for _, member in member_items(holder)]


def _number_like(t) -> bool:
    """the type of a field an unknown or an integrated state can be: a real number type (not
    bool), or typing.Any (a class from Python 3.11, so such a field is an input there)"""
    if t is typing.Any:
        return True
    return isinstance(t, type) and issubclass(t, numbers.Real) and t is not bool


def member_type(cls):
    """the member class of a collection class (its component_type default), or None when the
    members' class is given per instance"""
    fld = attrs.fields_dict(cls).get("component_type") if attrs.has(cls) else None
    member = getattr(fld, "default", None)
    return member if isinstance(member, type) else None


def _paths_in(text) -> tuple:
    """the paths a declaration's string names: itself, or those of its expression"""
    from engforge.expressions import parse

    return parse(text).paths


class ClassSchema:
    """what one @forge class declares, read off the class"""

    def __init__(self, cls):
        self.cls = cls
        get = lambda name: getattr(cls, name, lambda *a, **kw: {})
        # the declaration class: a re-declared one is left in the class body as the class itself
        # (an ATTR_BASE is an attrs.Attribute: getattr(cls, "type") is the slot descriptor)
        typed = lambda name: {
            n: a if isinstance(a, type) else a.type for n, a in get(name)().items()
        }
        # name -> attrs.Attribute (input_fields also lists the classes defined in the class body)
        self.fields = {
            n: a for n, a in get("input_fields")().items() if isinstance(a, attrs.Attribute)
        }
        # name -> type of the fields that are not inputs: typed by no class (Optional[float], ...)
        self.not_inputs = {
            n: a.type
            for n, a in (attrs.fields_dict(cls) if attrs.has(cls) else {}).items()
            if not isinstance(a.type, type)
        }
        # name -> every property of the class, saved or not (its `save` says): its property table
        self.properties = dict(properties_of(cls))
        # name -> the class the slot accepts (a collection slot accepts the collection class)
        self.slots = {
            n: s.accepted[0] for n, s in get("slots_attributes")(attr_type=True).items()
        }
        self.signals = typed("signals_attributes")
        self.solvers = typed("solvers_attributes")
        self.integrators = typed("transients_attributes")
        self.procedures = dict(get("procedures_classdef")())  # name -> (combos or None, mode)
        self._by_decl = None  # declaration class -> its paths (paths_of)
        self.rows = {}  # {name: Row or Refusal}: the access map's rows (engforge.access.row_of)
        self._statements = None  # the reads= / writes= its getters and procedures state
        # what the access rule found of the class, kept with it as its rows are (engforge.access):
        # name -> what the name is on an object of it (`_link`), whether the getter reads the
        # clock (`reads_clock`), whether the stated getter or procedure may run a verb (`may_open`)
        self.links, self.clock, self.may_open = {}, {}, {}
        fields = attrs.fields_dict(cls) if attrs.has(cls) else {}
        self.field_names = frozenset(fields)  # every attrs field (the tally's reads, `mapping`)
        # a procedure that has the name of a field of the class: on an instance the name gives
        # the field's value, so the procedure never runs
        self.conflicts = [
            f"{cls.__name__}.{n}: procedure: the field {n!r} has its name, and on an instance the "
            f"name gives the field's value: rename one"
            for n in self.procedures
            if n in fields
        ]

    def named(self, name):
        """what `name` is on this class itself, or None"""
        if name in self.fields:
            return Named("field", self.cls, self.fields[name], name=name)
        if name in self.properties:
            return Named("property", self.cls, self.properties[name], name=name)
        if name in self.slots:
            return Named("slot", self.cls, self.slots[name], name=name)
        return None

    def missing(self, name, what=None) -> Missing:
        """why `name` is not a field, property or slot of this class (`what` names the object)"""
        if name in self.not_inputs:
            typ = self.not_inputs[name]
            return Missing(
                f"the field {name!r} is typed {typ!r}: only a field typed by a class is an input"
            )
        return Missing(f"{what or self.cls.__name__} has no field, property or slot {name!r}")

    def declarations(self):
        """``(declaration, role, path, wants)`` for every path a declaration names. `wants` is
        "field" (an attrs field), "number" (an int or float field), "value" (a field or a
        property) or "rate" (a field, or a property returning int or float)"""
        for _, *row in self._rows():
            yield tuple(row)

    def paths_of(self, decl) -> list:
        """the ``(declaration, role, path, wants)`` of each path the declaration class `decl` names"""
        if self._by_decl is None:
            self._by_decl = {}
            for d, *row in self._rows():
                self._by_decl.setdefault(d, []).append(tuple(row))
        return self._by_decl.get(decl, [])

    def statements(self) -> list:
        """``(name, kind, reads, writes)`` for each getter (``system_property``) and procedure that
        states what it reads or writes (``reads=`` / ``writes=``), each a tuple of paths or None"""
        if self._statements is None:
            from engforge.attr_solver import PROCEDURE_ATTR, PROCEDURE_IO_ATTR

            out = []
            for name, desc in self.properties.items():
                if getattr(desc, "reads", None):
                    out.append((name, "getter", desc.reads, None))
            for name in self.procedures:
                for klass in self.cls.__mro__:
                    fn = klass.__dict__.get(name)
                    if fn is not None and hasattr(fn, PROCEDURE_ATTR):
                        io = getattr(fn, PROCEDURE_IO_ATTR, None)
                        if io is not None:
                            out.append((name, "procedure", io[0], io[1]))
                        break
            self._statements = out
        return self._statements

    def _rows(self):
        for name, sig in self.signals.items():
            # one signal may write several targets: "comp.W,turb.W" (one value, every target);
            # a target that names none ("," or " ") is a row as it is, and refused
            for target in split_targets(sig.target) or [sig.target]:
                yield sig, name, "signal target", target, "field"
            yield sig, name, "signal source", sig.source, "value"
        for name, slv in self.solvers.items():
            if slv.slvtype == "var":
                yield slv, name, "unknown", slv.var, "number"
            elif slv.slvtype in ("eq", "ineq"):
                for side in ("lhs", "rhs"):
                    path = getattr(slv, side, None)
                    if isinstance(path, str):  # a number or a function needs no lookup
                        for one in _paths_in(path):
                            yield slv, name, side, one, "value"
            elif slv.slvtype == "obj" and isinstance(slv.obj, str):
                for one in _paths_in(slv.obj):
                    yield slv, name, "objective", one, "value"
        for name, trn in self.integrators.items():
            yield trn, name, "integrated state", trn.var, "number"
            if isinstance(trn.rate, str):
                yield trn, name, "rate", trn.rate, "rate"

    def __repr__(self):
        lines = [f"ClassSchema[{self.cls.__name__}]"]
        lines.append(f"  fields      {', '.join(self.fields)}")
        lines.append(f"  properties  {', '.join(self.properties)}")
        for n, acc in self.slots.items():
            lines.append(f"  slot        {n}: {acc.__name__}")
        for n, sig in self.signals.items():
            lines.append(f"  signal      {n}: {sig.target} <- {sig.source} ({sig.mode})")
        for decl, role, path, _ in self.declarations():
            if role in ("unknown", "lhs", "rhs", "objective", "integrated state", "rate"):
                lines.append(f"  {role:<11} {decl}: {path}")
        for n, (combos, mode) in self.procedures.items():
            lines.append(f"  procedure   {n}() ({mode})")
        return "\n".join(lines)


class ProblemGraph:
    """the schema map: every registered @forge class (`register`, called by `forge`), its schema
    (`schema`), what its declarations name (`resolve`), and the last validation of a problem's root
    (`verify`). One per process: `graph`."""

    def __init__(self):
        self.G = nx.MultiDiGraph()  # the map: see the module docstring
        self.registry = []  # every registered class, in registration order
        self.pending = []  # registered and not verified yet
        self.findings = {}  # cls -> ["Class.decl: ..."]: declarations that cannot work
        # (cls, declaration, role) -> (path, wants, reason): what the classes alone cannot decide
        self.unknowns = {}
        self.verified = False
        self.generation = 0  # moves with every class registered or forgotten
        # cls -> the classes its slots hold on the paths the classes could not settle: a subclass
        # of one of them registered or forgotten can change its verdicts, so it is verified again
        self.watch = {}
        self._forgotten = weakref.WeakSet()  # classes taken out of the registry
        self._resolved = {}  # (cls, path) -> what resolve gave, for this generation

        # the instances: {uid: weak reference}, and the uids of those collected since the last event
        self._objects = {}
        self._dead = []
        self._uids = itertools.count(1)  # an instance's uid: counted, never given again
        # the addresses: (uid, name) -> gid, gid -> (uid, name), and the gids of each uid (freed
        # with their instance); a gid is counted too, never given again
        self._gids, self._addresses, self._gids_of = {}, {}, {}
        self._gid_count = itertools.count(1)
        # routing: the open problems in the order they opened, and the problems each instance is
        # part of (innermost last). The problems own their scope and change logs.
        self.open_problems = []
        self.membership = {}
        # the roots open now that have finished opening, innermost last: the problem a context
        # opened now is part of (a root joins once its opening pass is done)
        self.active = []
        # every write anywhere and every step of a march's clock: what the engine keeps per state
        # (the post phase, a dynamic component's matrices) keys on it
        self.stamp = 0
        self.structure = 0  # every change of what an object holds
        self.restoring = False  # a change log is being put back: those writes are not logged
        # the values of cached getters (system_property(cache=True)): uid -> {name: (value, the time
        # it was computed at, or None where it reads no clock)}; an address (uid, name) -> the
        # cached values (uid, name) that read it; uid -> {name: the addresses its value is
        # registered as reading}; and uid -> {name: (structure, the addresses it read)}, what a
        # cached getter of it resolved to (engforge.access.kept_reads)
        self._kept = {}
        self._readers = {}
        self._registered = {}
        self._kept_reads = {}
        # uid -> {name: Ref}: the references the open problems holding an object share (`ref`), let
        # go when the last of them closes
        self._refs = {}
        self._verified_at = {}  # root uid -> (generation, structure) its objects were last checked at
        self._tokens = itertools.count(1)  # each problem's token, in the order problems open
        self._log_order = itertools.count(1)  # each change log's number, in the order logs open
        # the combo index: a selection's (take, leave) -> {combo: taken}
        self._selections = {}
        # uid -> the time a transient that kept what it marched left the object at (keep_time)
        self.times = {}
        # mapping (engforge.access.mapping): off and free by default. While mapping, the code
        # running pushes its mark (a procedure, a signal, a getter, the solver, ...), and a write
        # seen at the hooks, or a property read, is counted against the innermost one
        self.observing = False
        self._marks = []  # the marks of the code running, innermost last (Mark)
        self._tally = None  # the tally while mapping

    # --- instances -----------------------------------------------------------
    def add(self, obj) -> int:
        """`obj` joins the map: a node under a new uid, its instance_of edge, and edges to what it
        holds. Called when it is built, or made as a copy (`joined`)."""
        self._reap()
        u = next(self._uids)
        obj.__dict__["_uid"] = u
        cls = type(obj)
        if cls not in self.G:  # a class out of the registry (replaced by one of its name)
            self._add_class(cls)
            if cls not in self.registry:  # in the map while an instance of it is
                self.G.nodes[cls]["superseded"] = True
        self.G.add_node(u, kind="instance")
        self.G.add_edge(u, cls, key="instance_of")
        self._objects[u] = weakref.ref(obj, self._collected(u))
        self.sync(obj)
        return u

    def joined(self, obj):
        """a copy or an unpickled object got its values: it is in the map (it may be already, by what
        holds it: a part that points back), with edges to what it holds"""
        if "_uid" in obj.__dict__:
            self.sync(obj)
        else:
            self.add(obj)

    def _collected(self, u):
        def gone(ref):
            if self._objects.get(u) is ref:
                self._dead.append(u)  # reaped at the next event, never inside the collector

        return gone

    def _reap(self):
        """take the instances collected since the last event out of the map, and a class out of the
        registry with its last instance"""
        classes = set()
        while self._dead:
            u = self._dead.pop()
            self._objects.pop(u, None)
            self.times.pop(u, None)
            self._verified_at.pop(u, None)
            self._kept.pop(u, None)
            self._kept_reads.pop(u, None)
            self._refs.pop(u, None)
            for name, reads in self._registered.pop(u, {}).items():
                for address in reads:
                    keys = self._readers.get(address)
                    if keys is not None:
                        keys.discard((u, name))
            for g in self._gids_of.pop(u, ()):
                address = self._addresses.pop(g)
                self._gids.pop(address, None)
                self._readers.pop(address, None)
            if u in self.G:
                classes.update(v for _, v, k in self.G.out_edges(u, keys=True) if k == "instance_of")
                self.G.remove_node(u)
        for cls in classes:
            self._drop_unused(cls)

    def uid(self, obj) -> int:
        """the uid of `obj`, adding it to the map when it has none (or carries another's: a copy)"""
        u = obj.__dict__.get("_uid")
        if u is not None:
            ref = self._objects.get(u)
            if ref is not None and ref() is obj:
                return u
        return self.add(obj)

    def instance(self, u):
        """the object of a uid, or None when it was collected"""
        ref = self._objects.get(u)
        return ref() if ref is not None else None

    def gid(self, obj, name) -> int:
        """the gid of the address ``(uid, name)`` of `obj`: the same int while `obj` lives, and an
        int no other address is ever given"""
        u = self.uid(obj)
        g = self._gids.get((u, name))
        if g is None:
            g = self._gids[(u, name)] = next(self._gid_count)
            self._addresses[g] = (u, name)
            self._gids_of.setdefault(u, []).append(g)
        return g

    def address(self, gid):
        """the address ``(uid, name)`` a gid numbers, or None once its instance was collected"""
        self._reap()
        return self._addresses.get(gid)

    def held(self, obj, members=True):
        """``(key, component)`` for what `obj` holds now: the components in its slots, in the order
        of its class's slots, then a collection's members (`members`: True every collection's,
        WIDE a wide collection's), keyed as its references name them. Read off the object itself:
        what it holds is what its slots hold."""
        d = obj.__dict__
        for name in self.schema(type(obj)).slots:
            child = d.get(name)
            if child is not None:
                yield name, child
        if members and walks_members(obj, members):
            yield from member_items(obj)

    def sync(self, obj, slot=None, new=None) -> bool:
        """the edges from `obj` set to what it holds now (with `slot` holding `new`: a write the
        change hook sees before it is made); True when they moved"""
        u = self.uid(obj)
        want = {("holds", name): self.uid(child) for name, child in self.held(obj, members=False)}
        if slot is not None:
            want.pop(("holds", slot), None)
            if new is not None:
                want[("holds", slot)] = self.uid(new)
        for key, member in member_items(obj):
            want[("member", key)] = self.uid(member)
        G = self.G
        have = {k: v for _, v, k in G.out_edges(u, keys=True) if k != "instance_of"}
        if have == want:
            return False
        for k, v in have.items():
            if want.get(k) != v:
                G.remove_edge(u, v, key=k)
        for k, v in want.items():
            if have.get(k) != v:
                G.add_edge(u, v, key=k)
        return True

    def holders(self, obj) -> list:
        """the objects that hold `obj` now (by its edges), each once"""
        u = self.uid(obj)
        out = {}
        for h, _, k in self.G.in_edges(u, keys=True):
            if k != "instance_of" and h not in out:
                out[h] = self.instance(h)
        return [o for o in out.values() if o is not None]

    # --- events and the open problems ---------------------------------------
    def open(self, problem, root) -> dict:
        """`problem` opens on `root`: its scope is what the root reaches now (its edges synced on the
        way) and its change logs start empty"""
        self._reap()
        problem._scope = {}
        problem._logs = []
        problem._token = next(self._tokens)
        self.open_problems.append(problem)
        self._grow(problem, [root])
        return problem._scope

    def _grow(self, problem, objs):
        """add `objs` and what they reach now to the problem's scope, in the order reached. An
        object whose edges were behind what it holds (it changed behind the change hook) is a
        structure change, and a change of it, for every open problem it is part of"""
        scope, token = problem._scope, problem._token
        moved = []
        todo = list(objs)
        while todo:
            obj = todo.pop()
            u = self.uid(obj)
            if u in scope:
                continue
            scope[u] = obj
            if self.sync(obj):
                moved.append(obj)
            probs = self.membership.setdefault(u, [])
            if not probs or probs[-1]._token < token:
                probs.append(problem)
            elif problem not in probs:  # an outer problem grows into what an inner one holds
                at = next(i for i, p in enumerate(probs) if p._token > token)
                probs.insert(at, problem)
            todo.extend(child for _, child in reversed(list(self.held(obj))))
        for obj in moved:
            self._moved(obj)
            self.written(obj)  # what was cached on what reaches it is stale

    def close(self, problem):
        """`problem`, and any opened after it and left open, stop being routed to, and let go of
        their scope (emptied in place: a change log of theirs holds it)"""
        if problem not in self.open_problems:
            return
        at = self.open_problems.index(problem)
        for p in reversed(self.open_problems[at:]):
            for u, obj in p._scope.items():
                probs = self.membership.get(u)
                if probs is not None:
                    if p in probs:
                        probs.remove(p)
                    if not probs:
                        del self.membership[u]
                        # no open problem holds it now: its references go (graph.ref)
                        self._refs.pop(u, None)
            p._scope.clear()
        del self.open_problems[at:]

    # --- references -----------------------------------------------------------
    def children(self, obj) -> dict:
        """what `obj` holds, read off its edges: ``{("holds", slot) | ("member", key): child}``"""
        u = self.uid(obj)
        out = {}
        for v, keys in self.G.succ[u].items():
            if v.__class__ is not int:
                continue
            child = self.instance(v)
            if child is None:
                continue
            for key in keys:
                if key != "instance_of":
                    out[key] = child
        return out

    def resolve_key(self, obj, path):
        """``(object, name)`` that the dotted `path` names from `obj`: along the slots it holds and
        the members of its collections (a member's key may hold dots: ``cells.cell.0.T``), read off
        the edges; the last part is a field, a property or a slot of the object it ends on. None
        through an empty slot or a member that is not there, or when the last part names nothing."""
        while True:
            head, _, rest = path.partition(".")
            if not rest:
                return (obj, head) if self.schema(type(obj)).named(head) is not None else None
            kids = self.children(obj)
            child = kids.get(("holds", head))
            if child is None:
                found = None  # the longest member key the path starts with
                for (kind, key), member in kids.items():
                    key = str(key)
                    if kind == "member" and path.startswith(key + "."):
                        if found is None or len(key) > len(found[0]):
                            found = (key, member)
                if found is None:
                    return None
                child, rest = found[1], path[len(found[0]) + 1 :]
            obj, path = child, rest

    def locate(self, obj, path, members=False):
        """what a declaration's `path` names from the object that declares it, as a reference: a
        Ref (`ref`) for a field, a property or a slot; for a callable, a Ref that calls the one given
        (an object is read with the state it has when called; a bound method is read by its name on
        its object, `ByName`, where the object has it by that name). With `members` (a signal target:
        comma separated targets, `split_targets`), a path into a collection names that attribute on
        every member, as a RefFan: an empty one while the collection has no members (the path is
        checked once it has). None through an empty slot, or (without `members`) into a collection
        with no members yet; KeyError when the path names nothing."""
        from engforge.system_reference import Ref, RefFan

        if callable(path):
            named = isinstance(path, types.MethodType) and hasattr(path.__self__, path.__name__)
            return Ref(obj, ByName(path) if named else path)
        if members:
            parts = split_targets(path)
            if len(parts) > 1:  # several targets: one fan over every one of them
                fans = [self.locate(obj, part, members=True) for part in parts]
                return RefFan(obj, path, [f for f in fans if f is not None])
            path = parts[0] if parts else path  # one target, read as several are
        head, _, rest = path.partition(".")
        sch = self.schema(type(obj))
        if members and is_collection(obj) and sch.named(head) is None:
            fans = [self.locate(m, path, members=True) for m in members_of(obj)]
            return RefFan(obj, path, [f for f in fans if f is not None])
        if not rest:
            if sch.named(head) is None:
                raise KeyError(f"{type(obj).__name__} has no field, property or slot {head!r}")
            return self.ref(obj, head)
        if head not in sch.slots:
            raise KeyError(f"{type(obj).__name__} has no slot {head!r} (in {path!r})")
        child = obj.__dict__.get(head)
        if child is None:
            return None  # an empty slot
        if is_collection(child) and self.schema(type(child)).named(rest.partition(".")[0]) is None:
            if members:
                return self.locate(child, rest, members=True)
            found = self.resolve_key(child, rest)  # a member by its key
            if found is None and not members_of(child):
                return None  # a collection with no members yet
            if found is None:
                raise KeyError(f"{type(child).__name__} at {head!r} has no member for {rest!r}")
            return self.ref(*found)
        return self.locate(child, rest, members)

    def ref(self, obj, name):
        """the Ref to the field, property or slot `name` of `obj`. While an open problem holds
        `obj` it is one Ref, kept by the graph (`_refs`) until the last of those problems closes,
        and shared by the problems opened inside the outermost one (a problem builds its
        references before it opens, so that one's first build has its own); otherwise a new one
        each time, kept nowhere."""
        u = obj.__dict__.get("_uid")
        held = u is not None and u in self.membership and self.instance(u) is obj
        refs = self._refs.get(u) if held else None
        found = refs.get(name) if refs is not None else None
        if found is not None:
            return found
        sch = self.schema(type(obj))
        from engforge.system_reference import Ref

        if name in sch.properties:
            out = Ref(obj, name, True, False)
        elif name in sch.fields or name in sch.slots or hasattr(obj, name):
            # (a class may give a field a plain class value: a collection's component_type)
            out = Ref(obj, name, False, True)
        else:
            raise KeyError(f"{type(obj).__name__} has no field, property or slot {name!r}")
        if held:
            if refs is None:
                refs = self._refs[u] = {}
            refs[name] = out
        return out

    def innermost(self, obj):
        """the innermost open problem `obj` is part of, or None"""
        u = obj.__dict__.get("_uid")
        probs = self.membership.get(u) if u is not None else None
        return probs[-1] if probs else None

    # --- time ------------------------------------------------------------------
    def clock(self, obj) -> tuple:
        """``(time, last_time)`` that `obj` reads: the clock of the innermost transient marching it
        (a system in a slot follows the transient that holds it), else the time it was left at
        (`times`: by a transient that kept what it marched, or a problem's `set_time`), else 0"""
        u = obj.__dict__.get("_uid")
        if u is not None:
            for p in reversed(self.membership.get(u, ())):
                if p._clocked:
                    return p._time, p._last_time
            t = self.times.get(u, 0)
            return t, t
        return 0, 0

    def time(self, obj) -> float:
        """the time `obj` reads (`clock`)"""
        return self.clock(obj)[0]

    def keep_time(self, problem, t):
        """`problem` marched what it holds to `t` and keeps it: `t` is the time of every object of its
        scope from now on. The times they had go into its innermost open change log, like the old
        value of a field: a problem around it that puts its fields back puts their times back, and
        one that keeps them hands them on."""
        log = problem._logs[-1] if problem._logs else None
        times = self.times
        for u in problem._scope:
            if log is not None and (u, TIME_KEY) not in log:
                log[(u, TIME_KEY)] = (KeptTime(u), "time", times.get(u, NO_TIME))
            times[u] = t

    def log_time(self, u):
        """keep the time of the object `u` as it is now in the innermost open change log of the
        innermost open problem holding it, as `configuration.log_old` keeps a field's value"""
        probs = self.membership.get(u)
        logs = probs[-1]._logs if probs else None
        if logs and (u, TIME_KEY) not in logs[-1]:
            logs[-1][(u, TIME_KEY)] = (KeptTime(u), "time", self.times.get(u, NO_TIME))

    def put_time(self, u, t):
        """the time of the object `u` back to `t` (a change log put back; NO_TIME: it had none)"""
        if t is NO_TIME:
            self.times.pop(u, None)
        else:
            self.times[u] = t

    def clock_moved(self, problem):
        """the clock of `problem` (a marching transient) moved to a new time: an event (a cached
        value that reads the clock keeps the time it was computed at, and is computed again at
        another: `system_property`)"""
        self.stamp += 1

    # --- mapping (engforge.access.mapping): the marks of the code running -------------
    def push_mark(self, kind, name, obj=None) -> "Mark":
        """the code `name` of `kind` (a procedure, a signal, the solver, ...) starts on `obj`: what
        is written and read until `pop_mark` is its. Returns the mark to pop. Call while mapping
        (`observing`)."""
        marks = self._marks
        mark = Mark(kind, name, obj, marks[-1] if marks else None)
        marks.append(mark)
        if self._tally is not None:
            self._tally.opened(mark)
        return mark

    def pop_mark(self, mark):
        """the code of `mark` ended (call in a finally): it is removed by identity, wherever it is
        (a loop body runs on another greenlet, and a loop left early unwinds out of order)"""
        if self._tally is not None:
            self._tally.closed(mark)
        marks = self._marks
        if marks and marks[-1] is mark:
            marks.pop()
            return
        for i in range(len(marks) - 2, -1, -1):
            if marks[i] is mark:
                del marks[i]
                return

    def observe_write(self, instance, field):
        """a write seen at a hook while mapping, counted against the innermost mark. A put-back (a
        change log being restored, or under a ``revert`` mark) is no write of the model and is not
        counted."""
        marks = self._marks
        mark = marks[-1] if marks else None
        if self.restoring or (mark is not None and mark.kind == "revert"):
            return
        if self._tally is not None:
            self._tally.wrote(mark, instance, field)

    def keep(self, u, name, value, time, reads):
        """keep `value`, the cached getter `name` of the object `u` (its uid) computed (at the
        clock's `time`, or None where it reads no clock), until one of the addresses `reads`
        (``(uid, name)``) is written"""
        kept = self._kept.get(u)
        if kept is None:
            kept = self._kept[u] = {}
        kept[name] = (value, time)
        registered = self._registered.get(u)
        if registered is None:
            registered = self._registered[u] = {}
        old = registered.get(name)
        if old is reads:  # (resolved to the same addresses: registered already)
            return
        key, readers = (u, name), self._readers
        if old is not None:
            for address in set(old).difference(reads):
                keys = readers.get(address)
                if keys is not None:
                    keys.discard(key)
        for address in reads:
            keys = readers.get(address)
            if keys is None:
                readers[address] = {key}
            else:
                keys.add(key)
        registered[name] = reads

    def kept(self, obj, name):
        """``(value, time)`` the cached getter `name` of `obj` keeps, or None"""
        kept = self._kept.get(obj.__dict__.get("_uid"))
        return kept.get(name) if kept is not None else None

    def _forget(self, u, name):
        """the cached values that read the field `name` of the object `u` (every field of it: None)
        are not current"""
        kept, readers = self._kept, self._readers
        if name is None:
            kept.pop(u, None)
            addresses = [self._addresses[g] for g in self._gids_of.get(u, ())]
        else:
            addresses = ((u, name),)
        for address in addresses:
            for ku, kname in readers.get(address, ()):
                values = kept.get(ku)
                if values is not None:
                    values.pop(kname, None)

    def written(self, obj, name=None, old=_NOT_LOGGED):
        """a write to `obj` (to its field `name`; None: to it as a whole): the event stamp moves; a
        cached value that reads it is not current; the innermost open problem `obj` is part of logs
        `old` (the value `name` goes back to, unless a log is being put back); every open problem it
        is part of counts a write to a dynamic component's parameter"""
        self.stamp += 1
        readers = self._readers
        if readers or self._kept:
            u = obj.__dict__.get("_uid")
            if u is not None:
                if name is None:
                    self._forget(u, None)
                elif (u, name) in readers:
                    self._forget(u, name)
        if not self.membership:
            return
        u = obj.__dict__.get("_uid")
        probs = self.membership.get(u) if u is not None else None
        if not probs:
            return
        if old is not _NOT_LOGGED and not self.restoring:
            logs = probs[-1]._logs
            if logs:
                logs[-1].setdefault((u, name), (obj, name, old))
        dynamic = None
        for p in probs:
            if p._dynamic:
                if dynamic is None:
                    dynamic = bool(getattr(obj, "is_dynamic", False)) and name not in getattr(
                        obj, "dynamic_state_vars", ()
                    )
                if dynamic:
                    p._dynamics += 1

    def restructured(self, holder, slot=None, new=None, members=None):
        """what `holder` holds changed (a slot's component, a collection's members, its active
        item; `slot` and `new`: the slot write the change hook sees before it is made; `members`:
        the ``(added, removed)`` ``(key, member)`` pairs of a collection's change, when it says,
        and its other edges stand): its edges follow, and `_moved`; a cached value that reads which
        members a collection holds is not current"""
        self._reap()
        if self._readers:
            u = holder.__dict__.get("_uid")
            if u is not None:
                self._forget(u, MEMBERS)
        if members is None:
            self.sync(holder, slot, new)
            self._moved(holder, slot, new)
            return
        added, removed = members
        Configuration = _configuration()
        u, G = self.uid(holder), self.G
        for key, member in removed:
            if isinstance(member, Configuration):
                k, v = ("member", holder._item_key(key, member)), self.uid(member)
                if not G.has_edge(u, v, key=k):  # its key is not the one it was added under
                    self.sync(holder)
                    self._moved(holder)
                    return
                G.remove_edge(u, v, key=k)
        came = []
        for key, member in added:
            if isinstance(member, Configuration):  # (as member_items: only components are held)
                G.add_edge(u, self.uid(member), key=("member", holder._item_key(key, member)))
                came.append(member)
        self._moved(holder, reached=came)

    def _moved(self, holder, slot=None, new=None, reached=None):
        """what `holder` holds changed: the structure epoch moves, and every open problem `holder` is
        part of grows with what it reaches now (`reached`: what came in, when it is known; a
        problem never shrinks while it is open: it still answers for what was swapped out)"""
        self.structure += 1
        u = holder.__dict__.get("_uid")
        for p in tuple(self.membership.get(u, ())) if u is not None else ():
            if reached is None:
                reached = [child for name, child in self.held(holder) if name != slot]
                if new is not None:
                    reached.append(new)
            self._grow(p, reached)

    # --- classes -------------------------------------------------------------
    def register(self, cls):
        """a @forge class: scanned and verified lazily; the graph is unverified until then. The
        registry holds the latest class of each name (module and qualified name): a class defined
        again (a cell or a function run again) replaces the one before, whose objects in use still
        work (a problem checks the objects it holds). The classes whose verdicts the new class can
        change (it is a subclass of what their slots hold) are verified again."""
        self._reap()  # an instance collected since does not keep a replaced class in the map
        name = (cls.__module__, cls.__qualname__)
        for old in [c for c in self.registry if c is not cls and (c.__module__, c.__qualname__) == name]:
            self.forget(old)
        if cls not in self.registry:
            self.registry.append(cls)
        self._add_class(cls)
        self._requeue(cls, also=(cls,))
        self.verified = False

    def forget(self, cls):
        """take a class out of the registry (one defined again replaces it this way). Its nodes
        stay in `G`, marked superseded, while a class still in the map accepts, names or inherits
        from it, and go with the last of those. The classes whose verdicts it settled are verified
        again."""
        self._reap()
        for seq in (self.registry, self.pending):
            if cls in seq:
                seq.remove(cls)
        self.findings.pop(cls, None)
        self.watch.pop(cls, None)
        for key in [k for k in self.unknowns if k[0] is cls]:
            del self.unknowns[key]
        self._forgotten.add(cls)
        if cls in self.G:
            self.G.nodes[cls]["superseded"] = True
            self._drop_unused(cls)
        self._requeue(cls)

    def _requeue(self, changed, also=()):
        """a class registered or forgotten: verify again `also` and the classes that watch one of
        its bases; the registry changed, so what resolve gave is stale"""
        watchers = [c for c, held in self.watch.items() if issubclass(changed, held)]
        for c in (*also, *watchers):
            if c not in self.pending:
                self.pending.append(c)
        self._resolved.clear()
        self.generation += 1

    # --- the class layer of G ------------------------------------------------
    def _add_class(self, cls):
        """the class node, with an inherits edge to its nearest bases in the graph; a forgotten
        class a class in the map still accepts comes back superseded"""
        if cls in self.G:
            return
        self.G.add_node(cls, kind="class")
        if cls in self._forgotten:
            self.G.nodes[cls]["superseded"] = True

        def bases(c):
            for base in c.__bases__:
                if base in self.G:
                    yield base
                elif base is not object:
                    yield from bases(base)

        for base in dict.fromkeys(bases(cls)):
            self.G.add_edge(cls, base, key="inherits")

    def _layer(self, cls, keys=("has", "declares")) -> list:
        """the attribute and declaration nodes of `cls`"""
        return [v for _, v, k in self.G.out_edges(cls, keys=True) if k in keys]

    def _drop_unused(self, cls):
        """remove a superseded class nothing outside its own nodes refers to, then the superseded
        classes and the combos only it referred to"""
        todo = [cls]
        while todo:
            c = todo.pop()
            if isinstance(c, tuple):  # a combo: it goes when nothing is tagged with it any more
                if c[0] == "combo" and c in self.G and not self.G.in_degree(c):
                    self.G.remove_node(c)
                continue
            if c not in self.G or not self.G.nodes[c].get("superseded"):
                continue
            own = {c, *self._layer(c)}
            if any(u not in own for n in own for u in self.G.predecessors(n)):
                continue
            reached = {v for n in own for v in self.G.successors(n)} - own
            self.G.remove_nodes_from(own)
            todo += [v[1] if isinstance(v, tuple) and v[0] == "attr" else v for v in reached]

    def _map_attributes(self, cls):
        """the attribute nodes of `cls` (its fields, properties and slots) with the has, accepts
        and member_type edges; once per class"""
        G = self.G
        self._add_class(cls)
        if G.nodes[cls].get("mapped"):
            return
        G.nodes[cls]["mapped"] = True
        sch = self.schema(cls)
        for kind, table in (("field", sch.fields), ("property", sch.properties)):
            for name, attr in table.items():
                typ = getattr(attr, "return_type", None) if kind == "property" else attr.type
                G.add_node(("attr", cls, name), kind=kind, type=typ)
                G.add_edge(cls, ("attr", cls, name), key="has")
        for name, accepted in sch.slots.items():
            G.add_node(("attr", cls, name), kind="slot")
            G.add_edge(cls, ("attr", cls, name), key="has")
            self._add_class(accepted)
            G.add_edge(("attr", cls, name), accepted, key="accepts")
        member = member_type(cls) if is_collection(cls) else None
        if member is not None:
            self._add_class(member)
            G.add_edge(cls, member, key="member_type")

    def _declare(self, cls, name, kind, tags, **data):
        """a declaration node of `cls`, tagged with its combos as a selection matches them"""
        node = ("decl", cls, name)
        self.G.add_node(node, kind=kind, **data)
        self.G.add_edge(cls, node, key="declares")
        for tag in dict.fromkeys(tags):
            if ("combo", tag) not in self.G:
                self.G.add_node(("combo", tag), kind="combo")
            self.G.add_edge(node, ("combo", tag), key="tagged")

    def _map_class(self, cls):
        """the class layer of `cls`: its attribute nodes (once), and its declaration nodes made
        again with the combos they are tagged with ("*": part of every problem, an untagged signal
        or procedure). The names edges are added by `_verify_class`."""
        self._map_attributes(cls)
        old = self._layer(cls, ("declares",))
        combos = {v for n in old for v in self.G.successors(n) if isinstance(v, tuple) and v[0] == "combo"}
        self.G.remove_nodes_from(old)
        for combo in combos:
            if not self.G.in_degree(combo):
                self.G.remove_node(combo)
        sch = self.schema(cls)
        kinds = {"var": "unknown", "eq": "equation", "ineq": "limit", "obj": "objective"}
        for name, sig in sch.signals.items():
            tags = sig.combos if sig.tagged else ("*",)
            self._declare(cls, name, "signal", tags, mode=sig.mode)
        for name, slv in sch.solvers.items():
            self._declare(cls, name, kinds[slv.slvtype], slv.combos)
        for name, trn in sch.integrators.items():
            axis = getattr(trn.axis, "name", None)
            self._declare(cls, name, "integrator", trn.combos, mode=trn.mode, axis=axis)
        for name, (combos, mode) in sch.procedures.items():
            self._declare(cls, name, "procedure", combos or ("*",), mode=mode)

    # --- selection: what a problem's combos take ---------------------------------
    def combo_taken(self, selection, combo) -> bool:
        """whether a problem with the options `selection` takes what is tagged `combo`: an entry of
        its ``combos=`` matches it (a name, or a pattern with ``*``) and no exclusion (``!x``) does.
        Each combo is matched once per selection (the combo index); a selection without ``combos``
        takes none."""
        key = _selection_key(selection)
        taken = self._selections.get(key)
        if taken is None:
            if len(self._selections) > 256:  # selections are few; a long session may make more
                self._selections.clear()
            taken = self._selections[key] = {}
        hit = taken.get(combo)
        if hit is None:
            take, leave = key
            hit = taken[combo] = any(_matches(combo, g) for g in take) and not self.combo_left_out(
                selection, combo
            )
        return hit

    def combo_left_out(self, selection, combo) -> bool:
        """an exclusion of the selection (``!x``) matches the combo `combo`: what is tagged with it is
        left out, whatever else takes it (matched once per selection, in the combo index)"""
        key = _selection_key(selection)
        if not key[1]:
            return False
        taken = self._selections.get(key)
        if taken is None:
            if len(self._selections) > 256:
                self._selections.clear()
            taken = self._selections[key] = {}
        hit = taken.get(("!", combo))
        if hit is None:
            hit = taken[("!", combo)] = any(_matches(combo, g) for g in key[1])
        return hit

    def takes(self, selection, cls, name):
        """whether a problem with the options `selection` takes the declaration `name` of `cls` (an
        unknown, an equation, a signal, an integrator, a procedure ...): one of the combos it is
        tagged with in the map is taken (`combo_taken`), and "*" (an untagged signal or procedure)
        is in every problem. ``combos=None`` takes every declaration. None when the map does not
        have the declaration (a class taken out of the registry): ask the declaration itself. What
        a declaration's name selects or leaves out is `solver_utils.combo_filter`'s."""
        node = ("decl", cls, name)
        if node not in self.G:
            return None
        tags = [v[1] for v in self.G.successors(node) if isinstance(v, tuple) and v[0] == "combo"]
        if any(self.combo_left_out(selection, t) for t in tags):
            return False  # (tagged with what an exclusion names, whatever else takes it)
        if "*" in tags:
            return True
        if selection.get("combos", ()) is None:
            return True
        return any(self.combo_taken(selection, tag) for tag in tags)

    def schema(self, cls) -> ClassSchema:
        """what `cls` declares: made on first use and kept on the class itself (`SCHEMA_ATTR`),
        so it lives as long as the class does, and neither a forgotten class nor its objects in
        use scan it again"""
        sch = cls.__dict__.get(SCHEMA_ATTR)
        if sch is None:
            sch = ClassSchema(cls)
            try:
                setattr(cls, SCHEMA_ATTR, sch)
            except TypeError:  # a built-in class
                pass
        return sch

    def resolve(self, cls, path):
        """what `path` names on an instance of `cls`, read off the classes: a `Named` when the
        classes decide it, a `Missing` when no class can have it, an `Unknown` when it depends on
        what an instance holds. Kept until the registry changes."""
        key = (cls, path)
        out = self._resolved.get(key)
        if out is None:
            self._resolved[key] = Missing(f"{path!r} on {cls.__name__} leads back to itself")
            try:
                out = self._resolved[key] = self._resolve(cls, path)
            except BaseException:
                del self._resolved[key]
                raise
        return out

    def _resolve(self, cls, path):
        head, _, rest = path.partition(".")
        sch = self.schema(cls)
        if is_collection(cls) and sch.named(head) is None:
            # a path into a collection names an attribute of its members
            member = member_type(cls)
            if member is None:
                return Unknown(f"the members of {cls.__name__} have no class-level type")
            out = self._resolve_in(member, path, f"the members of {cls.__name__}")
            return out._replace(fan=True) if isinstance(out, Named) else out
        if not rest:
            return sch.named(head) or sch.missing(head)
        if head not in sch.slots:
            return Missing(f"{cls.__name__} has no slot {head!r}")
        return self._resolve_in(sch.slots[head], rest, f"slot {head!r}")

    def _resolve_in(self, held, path, where):
        """`path` on an object of class `held` (what `where` holds): decided when the class has it,
        unknown when a registered subclass has it, or may have it through what it holds in turn.
        Collection subclasses are not counted: their members would make every path unknown (and
        a collection of components held where a component goes leads back to itself)."""
        out = self.resolve(held, path)
        if not isinstance(out, Missing):
            return out
        subs = [
            s for s in self.registry if s is not held and issubclass(s, held) and not is_collection(s)
        ]
        verdicts = [(s, self.resolve(s, path)) for s in subs]
        # the subclasses by name, sorted, three named at most: a reason does not depend on the order
        # the registry holds them in (every class the process made, as it made or forgot them); a
        # name two of them share is given with its module
        for kind, says in ((Named, "is on"), (Unknown, "may be on what")):
            found = sorted(
                (s for s, verdict in verdicts if isinstance(verdict, kind)),
                key=lambda s: (s.__name__, s.__module__),
            )
            if found:
                shared = {s.__name__ for s in found if [c.__name__ for c in found].count(s.__name__) > 1}
                named = [
                    f"{s.__module__.rsplit('.', 1)[-1]}.{s.__name__}" if s.__name__ in shared else s.__name__
                    for s in found[:3]
                ]
                some = named + ([f"{len(found) - 3} more"] if len(found) > 3 else [])
                which = some[0] if len(some) == 1 else ", ".join(some[:-1]) + " and " + some[-1]
                what = "a subclass" if len(found) == 1 else "subclasses"
                tail = "" if kind is Named else (", holds" if len(found) == 1 else ", hold")
                return Unknown(f"{path!r} {says} {which}, {what} of what {where} holds{tail}")
        return out

    def _held_along(self, cls, path) -> tuple:
        """the classes the slots and collections on `path` hold, as far as the classes decide it:
        a subclass of one of them can change what the path names"""
        held = []
        parts = path.split(".")
        for i, head in enumerate(parts):
            sch = self.schema(cls)
            while is_collection(cls) and sch.named(head) is None:
                cls = member_type(cls)
                if cls is None:
                    return tuple(held)
                held.append(cls)
                sch = self.schema(cls)
            if i == len(parts) - 1 or head not in sch.slots:
                break
            cls = sch.slots[head]
            held.append(cls)
        return tuple(held)

    def _reached(self, cls, path):
        """``(owner, name, rest, fan)``: the attribute `path` names on `cls` as far as the classes
        decide it. `rest` is the part of the path past it that depends on what an instance holds
        ("" when the classes decide it to the end); `fan`, the path runs through a collection. The
        owner is None when even the first step depends on the instance (a collection's own path
        into members given per instance)."""
        owner = name = None
        fan = False
        parts = path.split(".")
        for i, head in enumerate(parts):
            sch = self.schema(cls)
            while is_collection(cls) and sch.named(head) is None:  # into members, of members...
                fan = True
                if member_type(cls) is None:
                    return owner, name, ".".join(parts[i:]), fan
                cls = member_type(cls)
                sch = self.schema(cls)
            if sch.named(head) is None:
                return owner, name, ".".join(parts[i:]), fan
            owner, name = cls, head
            if i < len(parts) - 1:
                if head not in sch.slots:  # (a path verify refuses: it goes on past a value)
                    return owner, name, ".".join(parts[i + 1 :]), fan
                cls = sch.slots[head]
        return owner, name, "", fan

    @staticmethod
    def _wrong(named, wants, role=None):
        """why `named` is not what a declaration's role wants, or None"""
        if named.fan and role != "signal target":
            return "names it on every member of a collection: only a signal target fans out"
        if wants in ("value", "rate"):
            if named.kind not in ("field", "property"):
                return f"names a {named.kind}"
            rtype = getattr(named.attr, "return_type", None)
            if wants == "rate" and named.kind == "property" and rtype not in (int, float):
                return f"is a property returning {getattr(rtype, '__name__', rtype)}; a rate is int or float"
            return None
        if named.kind != "field":
            return f"names a {named.kind}; it must be a field"
        typ = named.attr.type
        if wants == "number" and not _number_like(typ):
            return f"is a {getattr(typ, '__name__', typ)} field; it must be int or float"
        return None

    def check_declaration(self, instance, decl):
        """the paths of the declaration class `decl` (a signal, a solver declaration or an
        integrator) on `instance`, checked when the object is built (their `class_validate`)
        against the objects it holds then: a path that names nothing or the wrong kind raises
        SchemaError; a path through an empty slot or collection waits for a problem (`verify`),
        since a class defined later may complete it"""
        owner = type(instance)
        lines = []
        for name, role, path, wants in self.schema(owner).paths_of(decl):
            for out in self._resolve_on(instance, path, building=True):
                problem = out.reason if isinstance(out, Missing) else self._wrong(out, wants, role)
                if problem:
                    lines.append(f"{owner.__name__}.{name}: {role} {path!r}: {problem}")
                    break
        lines.extend(self._unit_lines(instance, self.schema(owner).paths_of(decl), building=True))
        if lines:
            raise SchemaError(f"{len(lines)} declaration(s) cannot work:\n  " + "\n  ".join(lines))

    def _declared_unit(self, named):
        """the unit the attribute `named` declares (a `units.Unit`), or None when it has none: a
        field's ``metadata["units"]``, a property's ``.units`` (``units=`` on the descriptor)."""
        attr = getattr(named, "attr", None)
        if attr is None:
            return None
        if named.kind == "field":
            text = (getattr(attr, "metadata", None) or {}).get("units")
        else:
            text = getattr(attr, "units", None)
        if not text:
            return None
        from engforge import units as U

        return U.parse(text)

    def _unit_lines(self, obj, rows, building=False):
        """unit mismatches on the declared couplings in `rows` (``(name, role, path, wants)``),
        pairing the ends of each declaration by role: a signal's source against each target, an
        equation's single-path sides, and an integrator's state against ``[rate]·[axis unit]``.
        Checked only where BOTH ends declare a unit, so an un-annotated model is never touched
        (inert by default). A multi-path equation or objective side is left unchecked here (its
        ``+``/``*`` structure is not known from the paths alone). Units compare after the
        SI derived units are expanded and nothing converts, so a scale difference (``mm`` vs ``m``)
        is a difference that names both ends."""
        from engforge import units as U

        cls = type(obj)
        sch = self.schema(cls)

        def unit_of(path):
            for out in self._resolve_on(obj, path, building=building):
                if isinstance(out, Named):
                    return self._declared_unit(out)
            return None

        grouped = {}
        for name, role, path, wants in rows:
            grouped.setdefault(name, {}).setdefault(role, []).append(path)

        lines = []
        for name, roles in grouped.items():
            src, tgts = roles.get("signal source"), roles.get("signal target")
            if src and tgts:
                su = unit_of(src[0])
                if su is not None:
                    for tp in tgts:
                        tu = unit_of(tp)
                        if tu is not None and not U.same(su, tu):
                            lines.append(
                                f"{cls.__name__}.{name}: signal source {src[0]!r} [{su}] and "
                                f"target {tp!r} [{tu}] have different units"
                            )
            lhs, rhs = roles.get("lhs"), roles.get("rhs")
            if lhs and rhs and len(lhs) == 1 and len(rhs) == 1:
                lu, ru = unit_of(lhs[0]), unit_of(rhs[0])
                if lu is not None and ru is not None and not U.same(lu, ru):
                    lines.append(
                        f"{cls.__name__}.{name}: {lhs[0]!r} [{lu}] and {rhs[0]!r} [{ru}] have "
                        f"different units"
                    )
            state, rate = roles.get("integrated state"), roles.get("rate")
            if state and rate:
                vu, ru = unit_of(state[0]), unit_of(rate[0])
                trn = sch.integrators.get(name)
                au = getattr(getattr(trn, "axis", None), "units", None)
                if vu is not None and ru is not None and au:
                    want = ru * au
                    if not U.same(vu, want):
                        lines.append(
                            f"{cls.__name__}.{name}: integrated state {state[0]!r} [{vu}] does not "
                            f"match rate {rate[0]!r} [{ru}] over [{au}] = [{want}]"
                        )
        return lines

    def _outcomes(self, cls):
        """``(declaration, role, path, wants, outcome, problem)`` for every path the declarations of
        `cls` name, read off the classes; `problem` says why the path cannot work, or is None"""
        for decl, role, path, wants in self.schema(cls).declarations():
            out = self.resolve(cls, path)
            if isinstance(out, Missing):
                problem = out.reason
            elif isinstance(out, Named):
                problem = self._wrong(out, wants, role)
            else:
                problem = None  # decided by what an instance holds
            yield decl, role, path, wants, out, problem

    def _verify_class(self, cls):
        """map the class and check every path its declarations name: each is a names edge from the
        declaration, keyed by its role, to the attribute it names, or to the slot it goes through
        when that depends on what an instance holds. The class's findings are what no object of
        it can satisfy as the registered classes stand (`graph.verify()` reports them); a problem
        checks the objects it holds (`_check_on`)."""
        if cls in self.G:  # (its declaration nodes are made again: their access edges are drawn again)
            self.G.nodes[cls].pop("access", None)
            self.G.nodes[cls].pop("rows", None)
        found = list(self.schema(cls).conflicts)
        watched = set()  # what the slots on unsettled paths hold: their subclasses can settle them
        for key in [k for k in self.unknowns if k[0] is cls]:
            del self.unknowns[key]
        self._map_class(cls)
        for decl, role, path, wants, out, problem in self._outcomes(cls):
            if not isinstance(out, Named):
                watched.update(self._held_along(cls, path))
            if problem:
                found.append(f"{cls.__name__}.{decl}: {role} {path!r}: {problem}")
                continue
            if isinstance(out, Unknown):
                self.unknowns[(cls, decl, role)] = (path, wants, out.reason)
            owner, name, rest, fan = self._reached(cls, path)
            target = cls if owner is None else ("attr", owner, name)
            if owner is not None:
                self._map_attributes(owner)
            self.G.add_edge(
                ("decl", cls, decl), target, key=(role, path), path=path, rest=rest, fan=fan,
                kind=_ROLE_KIND[role], source="declared",
            )
        for name, _, reads, writes in self.schema(cls).statements():
            for role, paths in (("reads", reads), ("writes", writes)):
                for path in paths or ():
                    out = self.resolve(cls, path)
                    if isinstance(out, Missing) and role == "reads" and _reads_clock(path):
                        continue  # a read of the time axis (the clock)
                    if isinstance(out, Missing):
                        found.append(f"{cls.__name__}.{name}: {role} {path!r}: {out.reason}")
                    elif role == "writes" and isinstance(out, Named) and out.kind == "property":
                        found.append(f"{cls.__name__}.{name}: writes {path!r}: {_WRITES_PROPERTY}")
                    elif not isinstance(out, Named):
                        watched.update(self._held_along(cls, path))
        if found:
            self.findings[cls] = found
        else:
            self.findings.pop(cls, None)
        if watched:
            self.watch[cls] = tuple(watched)
        else:
            self.watch.pop(cls, None)

    def _map_access(self, cls):
        """the access edges of `cls` (the module docstring): for each getter and procedure, its
        row's paths, each to what the classes decide it reaches; once per class"""
        from engforge.access import Refusal, _subject, contexts_of, may_open, row_of

        G = self.G
        self._map_attributes(cls)
        if G.nodes[cls].get("access"):
            return
        G.nodes[cls]["access"] = True
        sch = self.schema(cls)
        for name in contexts_of(cls):
            if name in sch.signals or name in sch.solvers or name in sch.integrators:
                continue  # (a declaration's paths are its names edges)
            node = ("decl", cls, name) if name in sch.procedures else ("attr", cls, name)
            if node not in G:
                continue
            row = row_of(cls, name)
            if isinstance(row, Refusal):
                G.nodes[node]["refused"] = row
                continue
            G.nodes[node]["opens"] = row.opens or may_open(cls, name)  # (it runs a child problem)
            _, _, reads, writes = _subject(cls, name)
            for key, kind, paths, stated in (
                ("reads", "read", row.reads, reads),
                ("writes", "write", row.writes, writes),
            ):
                source = "rule" if stated is None else "stated"
                for path in paths:
                    target, rest, fan = self._access_target(cls, kind, path)
                    G.add_edge(
                        node, target, key=(key, path), path=path, rest=rest, fan=fan, kind=kind, source=source
                    )

    def access_rows(self, cls) -> dict:
        """``{name: (reads, writes, opens)}`` of each getter, procedure and declaration of `cls` as the
        graph holds it: the paths of its node's edges of the static map (its access edges, or a
        declaration's names edges), and whether it runs a child problem; its `Refusal` where the rule
        cannot follow it. The class is verified first where it is pending
        or its declarations have no nodes (a class defined again is not pending, and its nodes may be
        gone), and its access edges drawn; a function the class layer has no node for gives the
        rule's row (`row_of`). Kept on the class node (`rows`) until the class is verified again."""
        from engforge.access import Refusal, contexts_of, may_open, row_of

        G, sch = self.G, self.schema(cls)
        if cls in G and cls not in self.pending:
            kept = G.nodes[cls].get("rows")
            if kept is not None:
                return kept
        declared = (*sch.signals, *sch.solvers, *sch.integrators, *sch.procedures)
        if cls in self.pending or any(("decl", cls, name) not in G for name in declared):
            if cls in self.pending:
                self.pending.remove(cls)
            self._verify_class(cls)
        self._map_access(cls)
        out = {}
        for name in contexts_of(cls):
            node = ("decl" if name in declared else "attr", cls, name)
            if node not in G:
                row = row_of(cls, name)
                if not isinstance(row, Refusal):
                    row = (row.reads, row.writes, row.opens or may_open(cls, name))
                out[name] = row
                continue
            data = G.nodes[node]
            if "refused" in data:
                out[name] = data["refused"]
                continue
            reads, writes = set(), set()
            for _, _, edge in G.out_edges(node, data=True):
                if edge.get("source") in _STATIC and edge.get("kind") in ("read", "write"):
                    (reads if edge["kind"] == "read" else writes).add(edge["path"])
            out[name] = (frozenset(reads), frozenset(writes), bool(data.get("opens")))
        G.nodes[cls]["rows"] = out
        return out

    def _access_target(self, cls, kind, path):
        """``(target, rest, fan)`` of an access edge of `path` on `cls`: what the classes decide it
        reaches (``("axis", "time")`` for a read of the clock)"""
        if kind == "read" and _reads_clock(path):
            self.G.add_node(("axis", "time"), kind="axis")
            return ("axis", "time"), "", False
        owner, attr, rest, fan = self._reached(cls, path)
        if owner is None:
            return cls, rest, fan
        self._map_attributes(owner)
        return ("attr", owner, attr), rest, fan

    def function_node(self, cls, name, getter):
        """the node of the getter (its property's) or the procedure, signal or step code (its
        declaration's) `name` of `cls`; None where the class layer has none"""
        if getter:
            self._map_attributes(cls)
            node = ("attr", cls, name)
        else:
            node = ("decl", cls, name)
        return node if node in self.G else None

    def access_edge(self, node, cls, kind, path) -> dict:
        """the data of the edge of `path` (`kind`: read or write) out of the function `node` of
        `cls`: its access edge, or a declaration's names edge with that path; one the tally draws
        (``source="tallied"``) where there is none"""
        key = "reads" if kind == "read" else "writes"
        target, rest, fan = self._access_target(cls, kind, path)
        found = self.G.get_edge_data(node, target, (key, path))
        if found is not None:
            return found
        for data in (self.G.get_edge_data(node, target) or {}).values():
            if data.get("path") == path and data.get("kind") == kind:
                return data
        self.G.add_edge(
            node, target, key=(key, path), path=path, rest=rest, fan=fan, kind=kind, source="tallied"
        )
        return self.G.edges[node, target, (key, path)]

    # --- a problem's root ----------------------------------------------------
    def paths(self, root, members=True, others=None) -> dict:
        """``{id: dotted path}`` of `root` and what it reaches through its slots (and, with
        `members`, the members of its collections, by their key: `held`), each under its shortest
        path: breadth first, slots in order. This is the one naming rule: a component reached by
        several paths (two holders, slots that point back) goes by this one. `others` (a list)
        takes the rest of what holds them, as ``(dotted path, component)``: each other slot or
        member that holds one."""
        out, frontier = {id(root): ""}, [(root, "")]
        while frontier:
            reached = []
            for obj, path in frontier:
                for key, child in self.held(obj, members):
                    at = f"{path}.{key}" if path else f"{key}"
                    if id(child) not in out:
                        out[id(child)] = at
                        reached.append((child, at))
                    elif others is not None:
                        others.append((at, child))
            frontier = reached
        return out

    def walk(self, root, members=True, empty=False, others=None):
        """yield (dotted_prefix, component) over the root and what it reaches, depth first, each
        component once, under its name in `paths` (`others`: as there). With `empty`, an empty slot
        is yielded in its place as (dotted_prefix, None)."""
        names = self.paths(root, members, others)

        def rec(comp, path):
            yield (f"{path}." if path else ""), comp
            pre = f"{path}." if path else ""
            if empty:
                d = comp.__dict__
                for name in self.schema(type(comp)).slots:
                    child = d.get(name)
                    if child is None:
                        yield f"{pre}{name}.", None
                    elif names.get(id(child)) == pre + name:
                        yield from rec(child, pre + name)
                if members and walks_members(comp, members):
                    for key, child in member_items(comp):
                        if names.get(id(child)) == f"{pre}{key}":
                            yield from rec(child, f"{pre}{key}")
                return
            for key, child in self.held(comp, members):
                sub = f"{pre}{key}"
                if names.get(id(child)) == sub:
                    yield from rec(child, sub)

        yield from rec(root, "")

    def _resolve_on(self, obj, path, fan=False, held=False, building=False) -> list:
        """what `path` names on the object `obj`, through the components its slots hold: like
        `resolve`, one outcome per object it ends on (every member of a collection). Where a slot
        on the way is empty or a collection has no members, the classes decide (`resolve` from
        what the slot accepts), except while the object is being built (`building`): then nothing
        is checked there, since a class defined later may complete the path. `held`: `obj` is held
        by the object whose declaration it is."""
        head, _, rest = path.partition(".")
        sch = self.schema(type(obj))
        if is_collection(obj) and sch.named(head) is None:
            # a path into a collection names an attribute of every member
            members = members_of(obj)
            if not members:
                return [] if building else self._unsettled(self.resolve(type(obj), path), fan)
            return [o for m in members for o in self._resolve_on(m, path, True, True, building)]
        what = lambda: f"the {type(obj).__name__} there" if held else type(obj).__name__
        if not rest:
            named = sch.named(head)
            if named is None:
                return [sch.missing(head, what())]
            return [named._replace(fan=True) if fan else named]
        if head not in sch.slots:
            return [Missing(f"{what()} has no slot {head!r}")]
        child = getattr(obj, head, None)
        if child is None:
            if building:
                return []  # a class defined later may complete it: checked when a problem runs
            out = self._resolve_in(sch.slots[head], rest, f"slot {head!r}")
            if isinstance(out, Missing):
                return [Missing(f"the slot {head!r} is empty, and {out.reason}")]
            return self._unsettled(out, fan)
        if not isinstance(child, _configuration()):
            # (while an object is built its slots are set before their validators run)
            accepted = sch.slots[head].__name__
            return [Missing(f"the slot {head!r} holds {child!r}, not a component: it accepts {accepted}")]
        return self._resolve_on(child, rest, fan, True, building)

    @staticmethod
    def _unsettled(out, fan) -> list:
        """the classes' verdict where no object is there to check: refused when no class can have
        it, checked for its kind when they decide it, passed when it depends on a later object"""
        if isinstance(out, Unknown):
            return []
        return [out._replace(fan=True) if fan and isinstance(out, Named) else out]

    def _check_on(self, obj) -> list:
        """the declarations of the object's class checked against what it holds: every path, through
        the objects in its slots and every member of its collections, and every procedure a field
        shadows. What a problem relies on: a held object that has what a path names is never
        refused for what its class's base lacks."""
        cls, lines = type(obj), []
        sch = self.schema(cls)
        for decl, role, path, wants in sch.declarations():
            for out in self._resolve_on(obj, path):
                problem = out.reason if isinstance(out, Missing) else self._wrong(out, wants, role)
                if problem:
                    lines.append(f"{cls.__name__}.{decl}: {role} {path!r}: {problem}")
                    break
        return lines + self._unit_lines(obj, sch.declarations()) + self._statement_lines(obj) + sch.conflicts

    def _statement_lines(self, obj) -> list:
        """the paths the getters and procedures of the object's class state they read and write
        (``reads=`` / ``writes=``) checked against what it holds: one that names nothing, or a stated
        write of a property, is refused. A path may fan out over a collection's members."""
        cls = type(obj)
        lines = []
        for name, _, reads, writes in self.schema(cls).statements():
            for role, paths in (("reads", reads), ("writes", writes)):
                for path in paths or ():
                    for out in self._resolve_on(obj, path):
                        if isinstance(out, Missing):
                            if role == "reads" and _reads_clock(path):
                                continue  # a read of the time axis (the clock)
                            problem = out.reason
                        elif role == "writes" and out.kind == "property":
                            problem = _WRITES_PROPERTY
                        else:
                            continue
                        lines.append(f"{cls.__name__}.{name}: {role} {path!r}: {problem}")
                        break
        return lines

    def verify(self, root=None):
        """verify the classes registered since the last call (their class layer and findings).
        With a root (a problem's system), check every object it reaches against what it holds,
        once per structure of the root, and warn once for each class whose getters or procedures
        the access rule cannot follow (engforge.access.alert). Without a root, report every class's
        findings: what no object of it can satisfy as the registered classes stand. Raises one
        SchemaError listing them; otherwise the graph is verified until another class is
        registered."""
        while self.pending:
            self._verify_class(self.pending.pop(0))
        if root is None:
            lines = [line for found in self.findings.values() for line in found]
        else:
            u = self.uid(root)
            at = (self.generation, self.structure)
            lines = []
            if self._verified_at.get(u) != at:
                from engforge.access import alert

                for _, obj in self.walk(root):
                    lines += self._check_on(obj)
                    alert(type(obj))
                    self._map_access(type(obj))
                if not lines:
                    self._verified_at[u] = at
        if lines:
            lines = list(dict.fromkeys(lines))
            raise SchemaError(
                f"{len(lines)} declaration(s) cannot work:\n  " + "\n  ".join(lines)
            )
        self.verified = not (self.pending or self.findings or self.unknowns)

    def __repr__(self):
        return (
            f"ProblemGraph({len(self.registry)} classes, {len(self.pending)} pending, "
            f"{sum(map(len, self.findings.values()))} invalid, {len(self.unknowns)} unknown, "
            f"verified={self.verified})"
        )


#: the problem graph of this process
graph = ProblemGraph()
