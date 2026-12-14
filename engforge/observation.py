"""Observation: what one run wrote and read, and which code did it (the problem map's run facts,
design 5.4).

Inside ``with graph.observe() as obs:``, or a verb run with ``observe=True``, every field write the
change hook sees is recorded against the innermost `Mark`: the code running. A mark is pushed where
code runs and removed by identity when it ends (a loop body runs on another greenlet, and a loop left
early unwinds out of order):

- the model's code: a procedure (``procedure``), step code (``each``), a signal (``signal``), a
  getter (``getter``); named by its object and its name;
- the engine: the solver's writes (``solver``), the integrator's (``integrator``), an input point
  (``point``), a lifted unknown (``lift``), a child problem (``child``), the loop body of a problem
  being iterated (``body``), a row being recorded (``record``); named by the system of the problem;
- a put-back (``revert``): its writes are not recorded.

A mark keeps the mark it was pushed inside (`Mark.parent`), so the writes of a solve run by a
procedure are the solver's, charged to that procedure.

While any observation is open the read of every engforge property descriptor is swapped for one that
marks (`swap_reads`): a property read under a mark is recorded against that mark, and the getter
runs under a mark of its own, so a getter entered under another getter is a property -> property
read and a getter that writes a field is seen as the writer. The engine's own getters (its
registries, System.run_id) are not the model's and are not recorded. A marked read uses exactly the
frames a plain one does (see `_marking`), so a chain of getters reaches as deep observed as not.
Off, nothing is swapped: the read path is the descriptor's own and the write path pays one bool
check.

`observed_map` turns an observation into a `networkx.MultiDiGraph` for a root (`Result.map`). An
observation holds every record of its run (and the objects in them) for as long as it is kept:
observe a run of the size you mean to read.
"""

import collections
import functools
import sys
from time import perf_counter

import networkx as nx

from engforge.properties import engforge_prop, system_property

#: the code running: its `kind`, its `name` (None for the engine's), the object it runs on (for the
#: engine's, the system of its problem) and the mark that was innermost when it started (`parent`)
Mark = collections.namedtuple("Mark", "kind name obj parent")

#: the model's code: named by its object and its name
CODE = frozenset({"procedure", "each", "signal", "getter"})
#: the marks an engine writer is named inside: the model's code, a child problem, a loop body
CONTEXT = CODE | {"child", "body"}
#: the property reads under these marks are not recorded: a row reads every property, and a
#: put-back is not a read of the model
_UNREAD = frozenset({"record", "revert"})


def engine_code(fn) -> bool:
    """`fn` is the engine's own (engforge's library: not a model, nor a test's model)"""
    mod = getattr(fn, "__module__", "") or ""
    return mod.startswith("engforge.") and not mod.startswith(("engforge.test", "engforge._testing"))


class Observation(list):
    """the writes one observed run saw, in order: ``(mark, obj, field, changed)``, `field` None for
    an object-level write (`mark_changed`), `changed` whether the value moved (a same-value write is
    seen too); its `reads`, ``(mark, obj, name)``: the property `name` of `obj` read while `mark`
    was innermost; its `calls`, ``(obj, name, value, seconds, start, end, cache)``: every getter
    read, what it gave and how long it took, from tick `start` to tick `end`, and for a cached
    getter whether it was the ``"first"`` compute, a ``"hit"`` or a ``"recompute"`` (None for a
    plain one); `passes`, the passes of signals and procedures run. For the profile, `ticks` holds
    the tick of each write and `putbacks` the values put back, ``(tick, obj, field)``: not writes of
    the model, but values that changed."""

    __slots__ = ("reads", "calls", "passes", "settles", "ticks", "putbacks", "clock")

    def __init__(self):
        super().__init__()
        self.reads = []
        self.calls = []
        self.passes = 0
        self.settles = 0  # the times the system was brought up to date (each needs a pass or more)
        self.ticks = []
        self.putbacks = []
        self.clock = 0

    def __repr__(self):
        return f"Observation({len(self)} writes, {len(self.reads)} reads, {len(self.calls)} getter calls)"


# --- the read swap -------------------------------------------------------------
#: descriptor class -> its own __get__, while the reads are swapped
_swapped = {}
#: how far the recursion limit is still one-per-read too high (a read that ended at the very limit
#: could not lower it; the next read out does)
_owed = 0
#: id(descriptor) -> it is one of the engine's own getters, while the reads are swapped
_engine_reads = {}
#: the reads that only call the getter (``return self.fget(obj)``): marked by calling it directly,
#: so a marking read is no frame deeper than a plain one
_PLAIN = (engforge_prop.__dict__["__get__"], system_property.__dict__["__get__"])


def _descriptor_classes() -> list:
    """engforge_prop and every subclass of it defined now (a downstream property type too)"""
    seen, todo = [], [engforge_prop]
    while todo:
        cls = todo.pop()
        if cls not in seen:
            seen.append(cls)
            todo.extend(cls.__subclasses__())
    return seen


def _marking(get):
    """the read `get` of a descriptor class, marked: the read is recorded against the innermost
    mark, and the getter runs under a mark of its own.

    Frame for frame what the plain read uses, so a chain of marked reads reaches exactly as deep as
    a plain one and fails where it fails: the marking is done here with no Python call deeper than
    the getter's own (graph.push_mark and observe_read are inlined); a plain read calls the getter
    itself; any other calls the original read, one frame deeper, with the recursion limit one
    higher for that call."""
    from engforge.problem_graph import graph  # (problem_graph imports this module)

    plain = get in _PLAIN
    new_mark = tuple.__new__

    @functools.wraps(get)
    def __get__(self, obj, objtype=None):
        global _owed
        if obj is None:
            return get(self, obj, objtype)
        fget = getattr(self, "fget", None)
        if plain and fget is None:
            raise AttributeError("unreadable attribute")
        engine = _engine_reads.get(id(self))
        if engine is None:  # (engine_code, inline; kept apart from the descriptor)
            mod = getattr(fget, "__module__", "") or ""
            engine = mod.startswith("engforge.") and not mod.startswith(("engforge.test", "engforge._testing"))
            _engine_reads[id(self)] = engine
        marks, mark = graph._marks, None
        if not engine:
            name = getattr(self, "gname", None)
            top = marks[-1] if marks else None
            # (a subclass's read calling its base's is one read)
            if not (top is not None and top[0] == "getter" and top[2] is obj and top[1] == name):
                observations = graph._observations
                if top is not None and top[0] not in _UNREAD and not graph.restoring:
                    record = (top, obj, name)
                    for obs in observations:
                        obs.reads.append(record)
                mark = new_mark(Mark, ("getter", name, obj, top))
                marks.append(mark)
                # the call, for the profile: when it falls among the writes, its cache state
                starts = [obs.clock for obs in observations]
                cache = None
                try:  # (a probe: what the read itself does is not changed by it)
                    private = getattr(self, "private_var", None)  # (a cached getter)
                    if private is not None:
                        if not hasattr(obj, private):
                            cache = "first"
                        else:
                            token = getattr(self, "token_var", None)
                            stale = token is not None and (
                                getattr(obj, token, None) != graph.version(obj)
                                or getattr(obj, "always_save_data", False)
                            )
                            cache = "recompute" if stale else "hit"
                except Exception:
                    cache = None
                began = perf_counter()
        try:
            if plain:
                value = fget(obj)
            else:
                sys.setrecursionlimit(sys.getrecursionlimit() + 1)  # this wrapper's own frame
                try:
                    value = get(self, obj, objtype)
                finally:
                    try:
                        sys.setrecursionlimit(sys.getrecursionlimit() - 1 - _owed)
                        _owed = 0
                    except RecursionError:  # at the very limit: the next read out lowers it
                        _owed += 1
            if mark is not None:
                took = perf_counter() - began
                for obs, start in zip(observations, starts):
                    obs.calls.append((obj, name, value, took, start, obs.clock, cache))
            return value
        finally:
            if mark is not None:
                if marks and marks[-1] is mark:
                    marks.pop()
                else:
                    graph.pop_mark(mark)

    return __get__


def _swap_class(cls):
    own = cls.__dict__.get("__get__")
    if own is not None and cls not in _swapped:
        _swapped[cls] = own
        cls.__get__ = _marking(own)


def swap_reads(on: bool):
    """swap the read of every descriptor class that defines its own for a marking one (`on`), or put
    each back. A class that inherits its read is marked through its base; a class defined while the
    reads are swapped is swapped as it is made (engforge_prop.__init_subclass__)."""
    global _owed
    if on:
        for cls in _descriptor_classes():
            _swap_class(cls)
        return
    while _swapped:
        cls, own = _swapped.popitem()
        cls.__get__ = own
    _engine_reads.clear()
    if _owed:
        sys.setrecursionlimit(sys.getrecursionlimit() - _owed)
        _owed = 0


def class_made(cls):
    """a descriptor class made while the reads are swapped is swapped too"""
    if _swapped:
        _swap_class(cls)


# --- the map of an observation --------------------------------------------------
def observed_map(root, observation) -> nx.MultiDiGraph:
    """what `observation` saw, as a map of `root` (the system of the problem that observed).

    Nodes are keyed ``(uid, name)``, as the graph keys everything, with the dotted `path` and the
    `kind` as data: an attribute written or read (``field``, ``slot``, ``property``, ``attribute``),
    an object written as a whole (``object``, name None), and the code that wrote or read (a
    procedure, step code, a signal; a getter is its property's node). The engine's writers are
    ``<kind>`` of the system of their problem, named also by the code they ran inside
    (``<solver in inner_solve>``: the solve a procedure ran), so two levels never share a node. An
    object `root` does not reach is named by its class; one the graph does not know is keyed by its
    id, and the graph is not touched. Edges, each with ``source="observed"``:

    - code -> attribute ``("write", "observed")``: `writes`, and how many `changed` the value;
    - property -> code ``("read", "observed")``: `reads`;
    - code -> the code it ran inside ``("within", "observed")``: a solve run by a procedure.
    """
    from engforge.problem_graph import graph
    from engforge.configuration import Configuration

    paths = graph.paths(root)
    m = nx.MultiDiGraph()

    def key(obj):
        """the object's uid when the graph knows it, else its id (nothing is added to the graph)"""
        if obj is None:
            return None
        u = (getattr(obj, "__dict__", None) or {}).get("_uid")
        if u is not None and graph.instance(u) is obj:
            return u
        return ("object", id(obj))

    def where(obj) -> str:
        path = paths.get(id(obj))
        return path if path is not None else f"<{type(obj).__name__}>"

    def attribute(obj, name):
        node = (key(obj), name)
        if node not in m:
            path = where(obj)
            if name is None:
                kind = "object"
                path = path or f"<{type(obj).__name__}>"  # the root, written as a whole
            else:
                if isinstance(obj, Configuration):
                    sch = graph.schema(type(obj))
                    kind = (
                        "slot" if name in sch.slots
                        else "property" if name in sch.properties
                        else "field" if name in sch.fields
                        else "attribute"
                    )
                else:  # an object of no model: its own property, or an attribute
                    prop = isinstance(getattr(type(obj), name, None), engforge_prop)
                    kind = "property" if prop else "attribute"
                path = f"{path}.{name}" if path else name
            m.add_node(node, path=path, kind=kind)
        return node

    def context(mark):
        """the nearest mark `mark` ran inside that names an engine writer"""
        mark = mark.parent
        while mark is not None and mark.kind not in CONTEXT:
            mark = mark.parent
        return mark

    def code(mark):
        if mark.kind == "getter":
            return attribute(mark.obj, mark.name)
        if mark.kind in CODE:
            label = mark.name
        else:
            label = f"<{mark.kind}>" if mark.name is None else f"<{mark.kind} {mark.name}>"
            inside = context(mark)
            if inside is not None:
                label = f"{label[:-1]} in {m.nodes[code(inside)]['path']}>"
        node = (key(mark.obj), label)
        if node not in m:
            base = where(mark.obj) if mark.obj is not None else ""
            m.add_node(node, path=f"{base}.{label}" if base else label, kind=mark.kind)
        return node

    def unmarked():
        node = (None, "<unmarked>")
        if node not in m:
            m.add_node(node, path="<unmarked>", kind="unmarked")
        return node

    walked = set()  # the marks whose `within` edges are in

    def chain(mark):
        """the code node of `mark`; the ``within`` edges up the marks it ran inside go in once (a
        getter's own is its read edge)"""
        node = inner_node = code(mark)
        inner = mark
        while inner.parent is not None and id(inner) not in walked:
            walked.add(id(inner))
            outer = code(inner.parent)
            key_ = ("within", "observed")
            if inner.kind != "getter" and outer != inner_node and not m.has_edge(inner_node, outer, key=key_):
                m.add_edge(inner_node, outer, key=key_, kind="within", source="observed")
            inner, inner_node = inner.parent, outer
        return node

    def bump(u, v, edge, kind, **counts):
        if m.has_edge(u, v, key=edge):
            data = m.edges[u, v, edge]
            for k, n in counts.items():
                data[k] += n
        else:
            m.add_edge(u, v, key=edge, kind=kind, source="observed", **counts)

    for mark, obj, name, changed in observation:
        writer = chain(mark) if mark is not None else unmarked()
        target = attribute(obj, name)
        bump(writer, target, ("write", "observed"), "write", writes=1, changed=int(bool(changed)))
    for mark, obj, name in observation.reads:
        bump(attribute(obj, name), chain(mark), ("read", "observed"), "read", reads=1)
    return m
