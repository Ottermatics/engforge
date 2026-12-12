"""The problem graph: the map of the problem space (docs/ENGFORGE_1.0.md, Part XI).

`graph.G` is a `networkx.MultiDiGraph`. It maps every @forge class (``register``), the attributes
and declarations on it, the combos the declarations are tagged with, and (from S2) every instance
and what holds it. It validates the relationships between components: every path a declaration
names becomes a ``names`` edge to the attribute it reaches, through the classes the slots accept.
It routes events to the problems an instance is part of. It owns no logs or references, and one
value per object only: the time a transient that kept what it marched (or a problem's set_time)
left it at (`times`, kept or put back through the problems' change logs). Problems own the state of
their run.

Nodes (``kind``):
  class        the class                  @forge registers it
  field / property / slot   ("attr", class, name)   the class's own attributes
  signal / unknown / equation / limit / objective / integrator / procedure / plot / trace
               ("decl", class, name)      a declaration on the class
  combo        ("combo", name)            "*" is every problem (an untagged signal or procedure)
  instance     a uuid4 integer            a forge object, when it is built (``add``)

Edges (key): inherits (class -> base), has (class -> attribute), accepts (slot -> class),
member_type (collection class -> class), declares (class -> declaration), tagged (declaration ->
combo, exactly as a selection matches it), and the names edges, keyed by the role of the path:
"signal target", "signal source", "unknown", "lhs", "rhs", "objective", "integrated state",
"rate". Every path a declaration names is a names edge to the attribute it reaches; when what it
reaches depends on what an instance holds (a slot typed by a base class, a collection whose
members' class is given per instance), to the slot it goes through, with the rest of the path as
`rest`. Edge data: `path`, `rest` ("" when the classes decide the path to the end), `fan` (it
runs through a collection: it names that attribute on every member). Procedures name nothing:
their reads and writes are not inferred. An instance has its ``instance_of`` edge to its class,
``("holds", slot)`` edges to the components its slots hold and ``("member", key)`` edges to a
collection's members: a component may have any number of holders.

Events: a write (``written``) moves the event stamp and is routed by the membership index to the
open problems that contain the object: the innermost logs the old value (configuration.log_old),
every one stamps the object and the objects whose values cached in it depend on it (a cached value
depends on what its object reaches, ``reach``). A change of what an object holds
(``restructured``) moves its edges and the structure epoch, and every open problem that contains
the holder grows with what it reaches now. A problem registers its scope when it opens (``open``)
and lets go when it closes (``close``); the scope, the change logs, the stamps and what it cached
are the problem's.

@forge adds the class node (``register``); its attributes, declarations and names edges are mapped
when the class is verified: when a problem first needs it, or on ``graph.verify()``. The registry
holds the latest class of each name (module and qualified name): a class defined again, by a
notebook cell or a function run again, replaces the one before, which stays in the map, marked
superseded, while a class in the map still accepts or names it.

Validation (docs/ENGFORGE_1.0.md, XI.8): a declaration's paths are checked against what an object
holds when it is built (``check_declaration``) and when a problem starts (``verify(root)``); the
class findings (``graph.verify()``) are a static lint of what no object of a class can satisfy as
the registered classes stand.
"""

from collections import namedtuple
import contextlib
import copy
import fnmatch
import itertools
import numbers
import typing
import uuid
import weakref

import attrs
import networkx as nx

#: what a path names when the classes decide it: kind is "field", "property" or "slot"; `fan`
#: when it runs through a collection (it names that attribute on every member); `name` is the
#: attribute's name on `owner`
Named = namedtuple("Named", "kind owner attr fan name", defaults=(False, None))
#: no class can have what the path names
Missing = namedtuple("Missing", "reason")
#: a write whose old value is not logged (graph.written)
_NOT_LOGGED = object()
#: where a problem keeps its cached objects grouped by what they reach (in its `_dependents`)
_GROUPS = object()
#: the class attribute a class's ClassSchema is kept in: it lives as long as the class does
SCHEMA_ATTR = "_problem_graph_schema"
#: what the path names depends on what an instance holds
Unknown = namedtuple("Unknown", "reason")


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


def owns(cls, name) -> bool:
    """`name` is a field, property or slot of the class itself (not of a collection's members)"""
    return (
        name in cls.input_fields()
        or name in cls.system_properties_classdef()
        or name in cls.slots_attributes()
    )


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
    """(combos, ign_combos, only_combos) of a problem's options: what its combos take"""
    groups = _names(selection["combos"]) if "combos" in selection else ()
    return (groups or (), _names(selection.get("ign_combos")), _names(selection.get("only_combos")))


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
        self.properties = dict(get("system_properties_classdef")())  # name -> system_property
        # name -> the class the slot accepts (a collection slot accepts the collection class)
        self.slots = {
            n: s.accepted[0] for n, s in get("slots_attributes")(attr_type=True).items()
        }
        self.signals = typed("signals_attributes")
        self.solvers = typed("solvers_attributes")
        self.integrators = typed("transients_attributes")
        self.procedures = dict(get("procedures_classdef")())  # name -> (combos or None, mode)
        self.plots = typed("plot_attributes")
        self.traces = typed("trace_attributes")
        self._by_decl = None  # declaration class -> its paths (paths_of)
        # a procedure that has the name of a field of the class: on an instance the name gives
        # the field's value, so the procedure never runs
        fields = attrs.fields_dict(cls) if attrs.has(cls) else {}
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
        """the ``(declaration, role, path, wants)`` of the declaration class `decl` (one class may
        be the declaration of several names)"""
        if self._by_decl is None:
            self._by_decl = {}
            for d, *row in self._rows():
                self._by_decl.setdefault(d, []).append(tuple(row))
        return self._by_decl.get(decl, [])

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
    (`schema`), what its declarations name (`resolve`), the names a root reaches (`map`), and the
    last validation of a problem's root (`verify`). One per process: `graph`."""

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
        # routing: the open problems in the order they opened, and the problems each instance is
        # part of (innermost last). The problems own their scope, change logs and stamps.
        self.open_problems = []
        self.membership = {}
        self.stamp = 0  # every write anywhere: a value cached outside a problem is current while it stands
        self.structure = 0  # every change of what an object holds
        self.restoring = False  # a change log is being put back: those writes are not logged
        self._reach = {}  # uid -> frozenset of the uids it reaches (itself included), for one structure
        self._reach_at = -1
        self._verified_at = {}  # root uid -> (generation, structure) its objects were last checked at
        self._tokens = itertools.count(1)  # each problem's token, in the order problems open
        self._log_order = itertools.count(1)  # each change log's number, in the order logs open
        # the combo index: a selection's (combos, ign_combos, only_combos) -> {combo: taken}
        self._selections = {}
        # uid -> the time a transient that kept what it marched left the object at (keep_time)
        self.times = {}
        # observation (the write-spine, Phase C): off and free by default. Inside
        # `with graph.observe() as records:` a write seen at the hooks is attributed to the
        # innermost mark (whose code is running: a procedure, a signal, the solver, ...).
        self.observing = False
        self._marks = []
        self._records = None

    # --- instances -----------------------------------------------------------
    def add(self, obj) -> int:
        """`obj` joins the map: a node under a new uid, its instance_of edge, and edges to what it
        holds. Called when it is built; a copy or an unpickled object is added on first use."""
        self._reap()
        u = uuid.uuid4().int
        obj.__dict__["_uid"] = u
        cls = type(obj)
        if cls not in self.G:  # a class out of the registry (replaced, or a plain subclass)
            self._add_class(cls)
            if cls not in self.registry:  # in the map while an instance of it is
                self.G.nodes[cls]["superseded"] = True
        self.G.add_node(u, kind="instance")
        self.G.add_edge(u, cls, key="instance_of")
        self._objects[u] = weakref.ref(obj, self._collected(u))
        self.sync(obj)
        return u

    def _collected(self, u):
        def gone(ref):
            if self._objects.get(u) is ref:
                self._dead.append(u)  # reaped at the next event, never inside the collector

        return gone

    def _reap(self):
        """take the instances collected since the last event out of the map, and a class out of the
        registry with its last instance"""
        classes = set()
        if self._dead:
            self._reach.clear()  # (it holds their uids)
        while self._dead:
            u = self._dead.pop()
            self._objects.pop(u, None)
            self.times.pop(u, None)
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

    def reach(self, u) -> frozenset:
        """the uids of what the instance `u` reaches through its holds and member edges, `u`
        included: what a value cached on it depends on. Kept for one structure; the objects that
        reach each other (cells that hold their neighbours) share one set."""
        if self._reach_at != self.structure:
            self._reach.clear()
            self._reach_at = self.structure
        out = self._reach.get(u)
        if out is None:
            self._find_reach(u)
            out = self._reach[u]
        return out

    def _find_reach(self, root):
        """`reach` of `root` and of everything it reaches that has none yet: the strongly connected
        components of the instance edges (Tarjan, without recursion), each a set of its own and of
        what the components below it reach"""
        memo, succ = self._reach, self.G.succ
        below = lambda v: [w for w in succ[v] if w.__class__ is int] if v in succ else []
        index, low, stack, on = {}, {}, [], set()
        calls = [(root, None)]
        while calls:
            v, todo = calls[-1]
            if todo is None:
                index[v] = low[v] = len(index)
                stack.append(v)
                on.add(v)
                todo = iter(below(v))
                calls[-1] = (v, todo)
            for w in todo:
                if w in memo:
                    continue
                if w not in index:
                    calls.append((w, None))
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            else:
                calls.pop()
                if calls:
                    up = calls[-1][0]
                    low[up] = min(low[up], low[v])
                if low[v] == index[v]:  # v heads a component: everything below it is done
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    out = set(comp)
                    for w in comp:
                        for x in below(w):
                            if x not in out:
                                out |= memo[x]
                    out = frozenset(out)
                    for w in comp:
                        memo[w] = out

    # --- events and the open problems ---------------------------------------
    def open(self, problem, root) -> dict:
        """`problem` opens on `root`: its scope is what the root reaches now (its edges synced on the
        way), its change logs start empty, its stamps start at the event stamp, and no value cached
        in it has been read yet"""
        self._reap()
        problem._scope = {}
        problem._logs = []
        problem._stamps = {}
        problem._cached = set()
        problem._dependents = {}
        problem._dependents_at = None
        problem._opened_at = self.stamp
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
        their scope, stamps and cached-value index (emptied in place: a change log of theirs holds
        the scope)"""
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
                        obj.__dict__.pop("_problem_refs", None)
            for kept in (p._scope, p._stamps, p._cached, p._dependents):
                kept.clear()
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
        Ref (`ref`) for a field, a property or a slot; for a callable, a Ref that calls it. With
        `members` (a signal target: comma separated targets, `split_targets`), a path into a
        collection names that attribute on every member, as a RefFan: an empty one while the
        collection has no members (the path is checked once it has). None through an empty slot,
        or (without `members`) into a collection with no members yet; KeyError when the path names
        nothing."""
        from engforge.system_reference import Ref, RefFan

        if callable(path):
            return Ref(obj, copy.copy(path))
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
        `obj` it is one Ref, kept on the object (`_problem_refs`) until the last of those problems
        closes, and shared by the problems opened inside the outermost one (a problem builds its
        references before it opens, so that one's first build has its own); otherwise a new one
        each time, kept nowhere."""
        u = obj.__dict__.get("_uid")
        held = u is not None and u in self.membership
        refs = obj.__dict__.get("_problem_refs") if held else None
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
                refs = obj.__dict__["_problem_refs"] = {}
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
        """the clock of `problem` (a marching transient) moved to a new time: stamp every object it
        holds, and the cached objects that reach them, in every open problem that holds them, so a
        value cached on reading the clock (`self.time`) is recomputed at the new time — exactly as a
        field write would be through `written`. The clock is not a field and does not pass through
        `written`; without this a cached getter reading `self.time` keeps the time of its first
        evaluation (the reproduced stale read). Stamping the dependents too (as `written` does)
        catches a cached reader in an enclosing problem that reaches into the marched subtree."""
        self.stamp += 1
        stamp = self.stamp
        for u in problem._scope:
            for p in self.membership.get(u, ()):
                p._stamps[u] = stamp
                if p._cached:
                    for c in self._dependents_of(p, u):
                        p._stamps[c] = stamp

    # --- observation (the write-spine, Phase C) ------------------------------
    @contextlib.contextmanager
    def observe(self):
        """turn observation on for the block and yield the list of writes seen: each
        ``(mark, instance, field, changed)`` — `mark` is the innermost code running (a procedure, a
        signal, ...) or None, `field` is the attribute written (None for an object-level
        `mark_changed`), and `changed` says whether the value actually changed. Off and free
        otherwise (the hooks only record while a block is active). Not re-entrant across threads."""
        prev = (self.observing, self._records, self._marks)
        records = []
        self.observing, self._records, self._marks = True, records, []
        try:
            yield records
        finally:
            self.observing, self._records, self._marks = prev

    def push_mark(self, kind, name, obj=None):
        """note that the code of `name` (a `kind`: procedure, signal, ...) is now running; its
        writes are attributed to it until `pop_mark`. Call only while observing."""
        self._marks.append((kind, name, obj))

    def pop_mark(self):
        """the innermost mark's code ended (call in a finally, so an error unwinds it)"""
        if self._marks:
            self._marks.pop()

    def observe_write(self, instance, field, changed):
        """a write seen at a hook, recorded against the innermost mark. A write made while a change
        log is being put back (`restoring`) is a revert, not a real write, and is excluded. Call
        only while observing."""
        if self._records is None or self.restoring:
            return
        mark = self._marks[-1] if self._marks else None
        self._records.append((mark, instance, field, changed))

    def version(self, obj) -> tuple:
        """what a value cached on `obj` is current for: the object itself (a copy carries the
        values cached on the original, never their validity) and, while a problem holds it, the
        writes to it and to what it reaches, as the outermost open problem that holds it stamps
        them (from the first time it is asked there, that problem stamps `obj` at every write to
        what it reaches; a write in a problem nested in it is stamped there too, so a value cached
        before a nested problem stays current through it while nothing it reaches is written);
        outside every problem, every write anywhere"""
        u = obj.__dict__.get("_uid")
        probs = self.membership.get(u) if u is not None else None
        if probs:
            p = probs[0]
            if u not in p._cached:
                p._cached.add(u)
                p._dependents.clear()
            return (p._token, u, p._stamps.get(u, p._opened_at))
        return (0, u, self.stamp)

    def _dependents_of(self, problem, u) -> tuple:
        """the objects whose values cached in `problem` depend on the instance `u`: those of its
        cached objects that reach it now (kept until the structure or what it caches changes).
        The cached objects are grouped by what they reach: cells that reach each other are one
        test."""
        deps = problem._dependents
        if problem._dependents_at != self.structure:
            deps.clear()
            problem._dependents_at = self.structure
        out = deps.get(u)
        if out is None:
            groups = deps.get(_GROUPS)
            if groups is None:
                by_reach = {}
                for c in problem._cached:
                    by_reach.setdefault(self.reach(c), []).append(c)
                groups = deps[_GROUPS] = [(r, tuple(cs)) for r, cs in by_reach.items()]
            hit = [cs for r, cs in groups if u in r]
            out = deps[u] = hit[0] if len(hit) == 1 else tuple(c for cs in hit for c in cs)
        return out

    def written(self, obj, name=None, old=_NOT_LOGGED):
        """a write to `obj`: the event stamp moves; the innermost open problem `obj` is part of logs
        `old` (the value `name` goes back to, unless a log is being put back); every open problem it
        is part of stamps it and the objects whose cached values depend on it, and counts a write to
        a dynamic component's parameter"""
        self.stamp += 1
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
        stamp = self.stamp
        dynamic = None
        for p in probs:
            stamps = p._stamps
            stamps[u] = stamp
            if p._cached:
                for c in self._dependents_of(p, u):
                    stamps[c] = stamp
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
        and its other edges stand): its edges follow, and `_moved`"""
        self._reap()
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
        for name in sch.plots:
            self._declare(cls, name, "plot", ())
        for name in sch.traces:
            self._declare(cls, name, "trace", ())

    # --- selection: what a problem's combos take ---------------------------------
    def combo_taken(self, selection, combo) -> bool:
        """whether a problem with the options `selection` takes what is tagged `combo`: its
        ``combos=`` names it (a name, or a pattern with ``*``), ``only_combos=`` (when given) names
        it too, and ``ign_combos=`` does not. Each combo is matched once per selection (the combo
        index); a selection without ``combos`` takes none."""
        key = _selection_key(selection)
        taken = self._selections.get(key)
        if taken is None:
            if len(self._selections) > 256:  # selections are few; a long session may make more
                self._selections.clear()
            taken = self._selections[key] = {}
        hit = taken.get(combo)
        if hit is None:
            groups, ign, only = key
            hit = taken[combo] = (
                any(_matches(combo, g) for g in groups)
                and not (only and not any(_matches(combo, g) for g in only))
                and not (ign and any(_matches(combo, g) for g in ign))
            )
        return hit

    def takes(self, selection, cls, name):
        """whether a problem with the options `selection` takes the declaration `name` of `cls` (an
        unknown, an equation, a signal, an integrator, a procedure ...): one of the combos it is
        tagged with in the map is taken (`combo_taken`), and "*" (an untagged signal or procedure)
        is in every problem. ``combos=None`` takes every declaration. None when the map does not
        have the declaration (a class taken out of the registry): ask the declaration itself."""
        node = ("decl", cls, name)
        if node not in self.G:
            return None
        tags = [v[1] for v in self.G.successors(node) if isinstance(v, tuple) and v[0] == "combo"]
        if "*" in tags:
            return True
        if selection.get("combos", ()) is None:
            return selection.get("both_match", True) is True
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
        for sub, verdict in verdicts:
            if isinstance(verdict, Named):
                return Unknown(f"{path!r} is on {sub.__name__}, a subclass of what {where} holds")
        for sub, verdict in verdicts:
            if isinstance(verdict, Unknown):
                return Unknown(f"{path!r} may be on what {sub.__name__}, a subclass of what {where} holds, holds")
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
        ``+``/``*`` structure is not known from the paths alone — a seam). Units compare after the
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
            self.G.add_edge(("decl", cls, decl), target, key=role, path=path, rest=rest, fan=fan)
        if found:
            self.findings[cls] = found
        else:
            self.findings.pop(cls, None)
        if watched:
            self.watch[cls] = tuple(watched)
        else:
            self.watch.pop(cls, None)

    # --- a problem's root ----------------------------------------------------
    def paths(self, root, members=True) -> dict:
        """``{id: dotted path}`` of `root` and what it reaches through its slots (and, with
        `members`, the members of its collections, by their key: `held`), each under its shortest
        path: breadth first, slots in order. This is the one naming rule: a component reached by
        several paths (two holders, slots that point back) goes by this one."""
        out, frontier = {id(root): ""}, [(root, "")]
        while frontier:
            reached = []
            for obj, path in frontier:
                for key, child in self.held(obj, members):
                    if id(child) not in out:
                        out[id(child)] = f"{path}.{key}" if path else f"{key}"
                        reached.append((child, out[id(child)]))
            frontier = reached
        return out

    def walk(self, root, members=True, empty=False):
        """yield (dotted_prefix, component) over the root and what it reaches, depth first, each
        component once, under its name in `paths`. With `empty`, an empty slot is yielded in its
        place as (dotted_prefix, None)."""
        names = self.paths(root, members)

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

    def map(self, root) -> dict:
        """dotted name -> kind ("field" or "property") of everything `root` reaches: the
        per-class names stitched along the instance tree"""
        from engforge.binding import SKIPPED_NAMES as skipa_attr_names  # what a record leaves out

        nodes = {}
        for prefix, comp in self.walk(root):
            sch = self.schema(type(comp))
            for nm in (set(sch.properties) | set(sch.fields)) - set(skipa_attr_names):
                nodes[f"{prefix}{nm}"] = "property" if nm in sch.properties else "field"
        return nodes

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
        return lines + self._unit_lines(obj, sch.declarations()) + sch.conflicts

    def verify(self, root=None):
        """verify the classes registered since the last call (their class layer and findings).
        With a root (a problem's system), check every object it reaches against what it holds,
        once per structure of the root. Without a root, report every class's findings: what no
        object of it can satisfy as the registered classes stand. Raises one SchemaError listing
        them; otherwise the graph is verified until another class is registered."""
        while self.pending:
            self._verify_class(self.pending.pop(0))
        if root is None:
            lines = [line for found in self.findings.values() for line in found]
        else:
            u = self.uid(root)
            at = (self.generation, self.structure)
            lines = []
            if self._verified_at.get(u) != at:
                for _, obj in self.walk(root):
                    lines += self._check_on(obj)
                if not lines:
                    self._verified_at[u] = at
        if lines:
            lines = list(dict.fromkeys(lines))
            raise SchemaError(
                f"{len(lines)} declaration(s) cannot work:\n  " + "\n  ".join(lines)
            )
        self.verified = not (self.pending or self.findings or self.unknowns)

    def report(self, root=None) -> str:
        """a readable summary: the classes and what is unverified, or what a root reaches"""
        if root is not None:
            nodes = self.map(root)
            nf = sum(1 for k in nodes.values() if k == "field")
            return (
                f"ProblemGraph[{getattr(root, 'classname', root)}]: "
                f"{nf} fields, {len(nodes) - nf} properties"
            )
        lines = [repr(self)]
        for found in self.findings.values():
            lines += [f"  invalid: {line}" for line in found]
        for (cls, decl, role), (path, _, reason) in self.unknowns.items():
            lines.append(f"  unknown: {cls.__name__}.{decl}: {role} {path!r}: {reason}")
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"ProblemGraph({len(self.registry)} classes, {len(self.pending)} pending, "
            f"{sum(map(len, self.findings.values()))} invalid, {len(self.unknowns)} unknown, "
            f"verified={self.verified})"
        )


#: the problem graph of this process
graph = ProblemGraph()
