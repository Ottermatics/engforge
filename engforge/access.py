"""The access map's rows: what a getter reads, and what a procedure reads and writes, as attribute
paths of its object (``"a"``, ``"comp.x"``), read off the function's source by a small default-deny
rule.

- A use of the object (``self``) must be the root of an attribute chain (``self.comp.x``). Each
  link must be what the classes hold: a slot, or a field typed by a component class, followed to
  the class it holds; at the end a field of a number or text type, a property (``system_property``,
  whose own row is its own), a class constant, or the clock (``time``).
- A getter only reads. A procedure reads, and writes fields of a number or text type.
- A call of the object's own method is followed (its row joins the caller's), on the concrete class:
  an override is followed where it leads. A verb (``self.eval(...)``) opens a child problem: a
  known shape. The engine's neutral methods (logging, ``identity``) read nothing.
- Anything else refuses the function, with the reason (`REASONS`) and the line. A statement on the
  decorator is the row in place of what the rule reads: ``reads=`` on a getter (``"*"``: it reads
  anything, a `Refusal` nothing warns of), ``reads=`` and
  ``writes=`` on a procedure (with one of the two stated, the rule must follow the source for the
  other).

Rows are syntax (paths), made once per class and name and kept with the class's schema; they are
resolved on live objects where a consumer needs them. `reach` takes a row through the rows of the
properties it reads; `addresses` resolves that on an object into the graph's ids of what it reads
(which component a slot holds is read too); `ArrangementMap` resolves the rows the problem graph
holds for every context under a root at once, into the reads `R`, the writes `W` and the influence
`Rstar` (what each reads through every property); `blocks` lays a pass's contexts out from their
rows (strong components of "writes what the other reads", each after what feeds it); `may_open`
says whether a stated getter or procedure may run a child problem (its source scanned for a verb).
A class whose
getters or procedures the rule refuses (and nothing states) warns once, at the first problem on one of
its objects (`alert`); the problem graph draws the rows as the static map (the access edges of its
class layer). Mapping mode (`mapping`) counts what each opening of a getter, procedure, step code or
signal reads and writes into the one tally (`tally`), kept on the same edges for the life of the
process."""

import ast
import contextlib
import enum
import heapq
import inspect
import textwrap
import types
import warnings
import weakref
from dataclasses import dataclass
from time import perf_counter

import attrs
import numpy as np
import scipy.sparse as sparse

from engforge.properties import ANYTHING

#: why the rule refuses a function
REASONS = {
    "no-source": "its source cannot be read, or the code that runs is a wrapper's",
    "own-read": "its property class reads the object in a __get__ of its own and does not say what (also_reads)",
    "closure": "a nested function or lambda uses the object",
    "global": "it declares a global or nonlocal name",
    "computed": "it reaches the object by name or through its storage (getattr, vars, __dict__, super)",
    "module-state": "it reads a module-level value that can change (a table, an object)",
    "escape": "the object itself, or one of its methods, is handed on, kept or returned",
    "private": "it reads a name kept outside the fields (_name)",
    "unknown-call": "it calls something the rule cannot follow",
    "method-call": "it calls a method of something the object holds",
    "component": "a path ends at a component, which can then be used any way",
    "container": "a path ends at a field that is no number or text, which can change in place",
    "unknown-name": "a path names no field, slot, property or constant of the class",
    "property-value": "a path goes on through a property's value",
    "in-place": "it stores an item into what a path reaches",
    "alias": "a local name bound to what a path reaches is changed in place",
    "getter-writes": "a getter writes (a getter reads; a procedure writes)",
    "writes-constant": "it writes a name the class holds as a constant (state outside the fields)",
    "writes-clock": "it writes the clock",
    "writes-property": "it writes a property",
    "anything": 'it says it reads anything (reads="*")',
}

#: field types whose values cannot change in place
SCALARS = (int, float, complex, bool, str)
#: builtins that reach an object's attributes by name, or its storage
_COMPUTED = frozenset(
    {"getattr", "setattr", "hasattr", "delattr", "vars", "dir", "eval", "exec", "globals", "locals", "super", "__import__"}
)
#: the engine's verbs: a call opens a child problem
VERBS = frozenset({"eval", "solve", "search", "simulate"})
#: the engine's own names that read and write nothing of the model
NEUTRAL = frozenset(
    {"msg", "debug", "info", "warning", "error", "critical", "identity", "classname",
     "log_level", "logger", "message_with_identiy", "extract_message"}
)
#: methods that change their value in place
_MUTATORS = frozenset(
    {"append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "popitem", "sort",
     "reverse", "add", "discard", "fill", "put", "resize", "itemset", "appendleft", "extendleft",
     "popleft", "rotate", "__setitem__", "__delitem__", "__iadd__", "__imul__"}
)


@dataclass(frozen=True)
class Row:
    """what a getter or procedure reads and writes (paths of its object); `opens`: it runs a verb"""

    reads: frozenset = frozenset()
    writes: frozenset = frozenset()
    opens: bool = False


@dataclass(frozen=True)
class Refusal:
    """the rule cannot follow the function: why (a key of `REASONS`), where (``file:line``), and
    the decorator that states its row"""

    reason: str
    where: str
    hint: str

    def __str__(self):
        return f"{REASONS[self.reason]} ({self.where}); state it with {self.hint}"


class _Refused(Exception):
    def __init__(self, reason, where):
        self.reason, self.where = reason, where


_the_graph = None
#: the name a class keeps its schema under (`engforge.problem.graph.SCHEMA_ATTR`), bound with the graph
_SCHEMA_ATTR = None


def _graph():
    global _the_graph, _SCHEMA_ATTR
    if _the_graph is None:
        from engforge.problem.graph import graph as _the_graph, SCHEMA_ATTR as _SCHEMA_ATTR
    return _the_graph


def _schema(cls):
    """the class's schema (`ProblemGraph.schema`), read where the class keeps it"""
    sch = cls.__dict__.get(_SCHEMA_ATTR)
    return sch if sch is not None else _graph().schema(cls)


def _engine(owner) -> bool:
    """`owner` (a class or a function) is the engine's own, not a model's"""
    return _engine_name(getattr(owner, "__module__", "") or "")


def _scalar_type(typ) -> bool:
    if isinstance(typ, str):
        return typ in ("int", "float", "complex", "bool", "str")
    return isinstance(typ, type) and issubclass(typ, SCALARS)


def _plain(value) -> bool:
    """a module-level value that cannot change what a function reads"""
    if isinstance(value, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type, enum.Enum)):
        return True
    if value is None or isinstance(value, (int, float, complex, bool, str, bytes)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_plain(v) for v in value)
    # a numpy ufunc and the like: called, never changed
    return callable(value) and not isinstance(value, (dict, list, set))


def _found(cls, name):
    """``(value, owner)``: `name` as the classes of `cls` hold it, or ``(None, None)``"""
    for klass in cls.__mro__:
        if name in klass.__dict__:
            return klass.__dict__[name], klass
    return None, None


def _link(cls, name):
    """what `name` is on an object of `cls`: ``(kind, info)``, kind one of slot (info: the class it
    accepts), collection, field (info: its attrs attribute), property, clock, neutral, verb, method
    (info: the function), call (a callable the rule cannot follow), constant, unknown. Kept with
    the class's schema (`ClassSchema.links`: a class is what it is when it is made)."""
    sch = cls.__dict__.get(_SCHEMA_ATTR)  # (`_schema`, inline: the rule's most frequent call)
    links = (sch if sch is not None else _graph().schema(cls)).links
    found = links.get(name)
    if found is None:
        try:
            found = links[name] = _find_link(cls, name)
        except _Refused as no:
            # (not `no` itself: its traceback holds the frames it came through, and the run in them)
            found = links[name] = _Refused(no.reason, None)
    if isinstance(found, _Refused):
        raise _Refused(found.reason, None)
    return found


def _find_link(cls, name):
    from engforge.problem.graph import is_collection
    from engforge.properties import engforge_prop

    graph = _graph()
    if name.startswith("__") and name.endswith("__"):
        raise _Refused("computed", None)
    if name.startswith("_"):
        raise _Refused("private", None)
    sch = graph.schema(cls)
    if name in sch.slots:
        held = sch.slots[name]
        return ("collection" if is_collection(held) else "slot"), held
    fields = attrs.fields_dict(cls) if attrs.has(cls) else {}
    if name in fields:
        return "field", fields[name]
    value, owner = _found(cls, name)
    if owner is None:
        return "unknown", None
    engine = _engine(owner)
    if engine and name in NEUTRAL:
        return "neutral", None
    if engine and name in VERBS:
        return "verb", None
    if engine and name == "time":
        return "clock", None
    if isinstance(value, engforge_prop):
        return "property", value
    if isinstance(value, types.FunctionType):
        return ("call" if engine or hasattr(value, "__wrapped__") else "method"), value
    if isinstance(value, (property, staticmethod, classmethod)) or hasattr(value, "__get__") or callable(value):
        return ("call" if callable(value) else "unknown"), value
    if _plain(value) and not isinstance(value, type):
        return "constant", value
    return "unknown", value


def _walk(cls, chain):
    """follow `chain` (link names) from `cls`: ``(kind, cls_of_the_leaf, info)`` of its last link"""
    for i, name in enumerate(chain):
        kind, info = _link(cls, name)
        last = i == len(chain) - 1
        if last:
            return kind, cls, info
        if kind == "slot":
            cls = info
            continue
        if kind == "field" and isinstance(info.type, type) and _is_forge(info.type):
            cls = info.type  # a component held in a field that is no slot
            continue
        if kind == "property" or kind == "clock":
            raise _Refused("property-value", None)
        if kind == "collection":
            raise _Refused("component", None)
        if kind == "field":
            raise _Refused("container", None)
        raise _Refused("unknown-name", None)


def _is_forge(typ) -> bool:
    from engforge.configuration import Configuration

    return isinstance(typ, type) and issubclass(typ, Configuration)


class _Reader:
    """one pass of the rule over `fn` read as a method of `cls` (a getter's or a procedure's)"""

    def __init__(self, cls, getter, seen, memo=None):
        self.cls, self.getter, self.seen = cls, getter, seen
        self.memo = {} if memo is None else memo  # method -> what reading it found, for this row
        self.reads, self.writes, self.opens = set(), set(), False

    def where(self, node):
        line = self.start + getattr(node, "lineno", 1) - 1
        return f"{self.file}:{line}"

    def refuse(self, reason, node):
        raise _Refused(reason, self.where(node))

    def read(self, fn):
        if hasattr(fn, "__wrapped__"):
            raise _Refused("no-source", _def_where(inspect.unwrap(fn)))
        try:
            lines, self.start = inspect.getsourcelines(fn)
            tree = ast.parse(textwrap.dedent("".join(lines)))
        except Exception:  # (no source to read, or none that parses)
            raise _Refused("no-source", _def_where(fn))
        self.file = inspect.getsourcefile(fn) or "?"
        f = tree.body[0] if tree.body else None
        # the source must be the code that runs: a file edited after its class was made holds other
        # code at that line, or none
        if (
            not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
            or not f.args.args
            or f.name != getattr(fn, "__name__", None)
        ):
            raise _Refused("no-source", _def_where(fn))
        self.me = f.args.args[0].arg
        parent = {}
        for node in ast.walk(f):
            for child in ast.iter_child_nodes(node):
                parent[child] = node
        self.parent = parent
        self.scope(f, getattr(fn, "__globals__", {}))
        aliases = set()
        for node in ast.walk(f):
            if isinstance(node, ast.Name) and node.id == self.me:
                self.use(node, aliases)
        self.changed_in_place(f, aliases)
        return self

    def scope(self, f, module):
        """what the function reaches outside its object: globals, closures, names by reflection"""
        names = [n for n in ast.walk(f) if isinstance(n, ast.Name)]
        for node in ast.walk(f):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                self.refuse("global", node)
            if node is not f and isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if any(isinstance(m, ast.Name) and m.id == self.me for m in ast.walk(node)):
                    self.refuse("closure", node)
        local = {a.arg for a in f.args.args + f.args.kwonlyargs + f.args.posonlyargs}
        local |= {a.arg for a in (f.args.vararg, f.args.kwarg) if a is not None}
        local |= {n.id for n in names if isinstance(n.ctx, (ast.Store, ast.Del))}
        for node in ast.walk(f):  # names bound by comprehensions, handlers, imports, nested defs
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not f:
                local.add(node.name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                local |= {(a.asname or a.name).split(".")[0] for a in node.names}
            elif isinstance(node, ast.Lambda):
                local |= {a.arg for a in node.args.args + node.args.kwonlyargs}
        for n in names:
            if not isinstance(n.ctx, ast.Load) or n.id in local or n.id == self.me:
                continue
            if n.id in _COMPUTED:
                self.refuse("computed", n)
            if n.id in module and not _plain(module[n.id]):
                self.refuse("module-state", n)

    def use(self, node, aliases):
        """one use of the object: the root of an attribute chain"""
        up = self.parent.get(node)
        if not (isinstance(up, ast.Attribute) and up.value is node) or not isinstance(node.ctx, ast.Load):
            self.refuse("escape", node)
        top, chain = up, [up.attr]
        while isinstance(self.parent.get(top), ast.Attribute) and self.parent[top].value is top:
            top = self.parent[top]
            chain.append(top.attr)
        above = self.parent.get(top)
        path = ".".join(chain)
        try:
            if isinstance(above, ast.Call) and above.func is top:
                return self.call(chain, above)
            kind, owner, info = _walk(self.cls, chain)
        except _Refused as no:  # (a followed method's refusal keeps its own line)
            raise _Refused(no.reason, no.where or self.where(top))
        if kind == "neutral":
            return
        store = isinstance(top.ctx, (ast.Store, ast.Del))
        if isinstance(above, ast.Subscript) and above.value is top and isinstance(above.ctx, (ast.Store, ast.Del)):
            self.refuse("in-place", top)
        if kind in ("slot", "collection"):
            self.refuse("component", top)
        if kind == "field" and not _scalar_type(info.type):
            self.refuse("component" if _is_forge(info.type) else "container", top)
        if kind in ("unknown", "verb"):
            self.refuse("unknown-name", top)
        if kind in ("method", "call"):
            self.refuse("escape", top)  # a method of the object handed on
        if store:
            if self.getter:
                self.refuse("getter-writes", top)
            if isinstance(top.ctx, ast.Del):
                self.refuse("in-place", top)
            if kind == "constant":
                self.refuse("writes-constant", top)
            if kind == "clock":
                self.refuse("writes-clock", top)
            if kind == "property":
                self.refuse("writes-property", top)
            self.writes.add(path)
            if isinstance(above, ast.AugAssign) and above.target is top:
                self.reads.add(path)
            return
        self.reads.add(path)
        self.bind(top, aliases)

    def bind(self, node, aliases):
        """the local names a value read off the object is bound to (they may hold an array)"""
        child, up = node, self.parent.get(node)
        while isinstance(up, (ast.Subscript, ast.BoolOp, ast.IfExp, ast.Tuple, ast.List, ast.Starred)):
            child, up = up, self.parent.get(up)
        targets = []
        if isinstance(up, ast.Assign) and up.value is child:
            targets = up.targets
        elif isinstance(up, (ast.AnnAssign, ast.NamedExpr)) and up.value is child:
            targets = [up.target]
        elif isinstance(up, (ast.For, ast.comprehension)) and up.iter is child:
            targets = [up.target]
        elif isinstance(up, ast.withitem) and up.context_expr is child and up.optional_vars is not None:
            targets = [up.optional_vars]
        for t in targets:
            aliases |= _bound(t)

    def changed_in_place(self, f, aliases):
        """refuse a local alias of a value read off the object that is then changed in place: an
        item or attribute stored into, a mutating method called, or an augmented assignment to it
        (``w += 1.0`` changes an array in place, whatever the field's annotation says)"""
        grew = True
        while grew:  # b = a, where a is an alias
            grew = False
            for node in ast.walk(f):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                    new = set().union(*(_bound(t) for t in node.targets)) - aliases
                    if new:
                        aliases |= new
                        grew = True
        for node in ast.walk(f):
            if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if isinstance(node.value, ast.Name) and node.value.id in aliases:
                    self.refuse("alias", node)
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id in aliases:
                self.refuse("alias", node)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                base = node.func.value
                if isinstance(base, ast.Name) and base.id in aliases and node.func.attr in _MUTATORS:
                    self.refuse("alias", node)

    def call(self, chain, node):
        """a call of ``self.<chain>(...)``: the object's own method, a verb, or refused"""
        if len(chain) > 1:
            try:
                kind = _walk(self.cls, chain)[0]
            except _Refused:
                kind = None
            if kind == "verb":  # a child problem on a component the object holds (in that slot)
                self.reads.add(".".join(chain[:-1]))
                self.opens = True
                return
            raise _Refused("method-call", None)
        kind, info = _link(self.cls, chain[0])
        if kind == "neutral":
            return
        if kind == "verb":
            self.opens = True
            return
        if kind == "method":
            if info in self.seen:
                return  # a cycle of calls: its reads are being collected
            inner = self.memo.get(info)
            if inner is None:  # (each method once for the row, however many times it is called)
                inner = self.memo[info] = _Reader(self.cls, self.getter, self.seen | {info}, self.memo).read(info)
            self.reads |= inner.reads
            self.writes |= inner.writes
            self.opens |= inner.opens
            return
        if kind == "call" and isinstance(info, types.FunctionType) and hasattr(info, "__wrapped__"):
            raise _Refused("no-source", _def_where(info))
        raise _Refused("unknown-call", None)


def _bound(target) -> set:
    """the local names an assignment target binds (a store into an attribute or an item binds none)"""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound(t) for t in target.elts)) if target.elts else set()
    if isinstance(target, ast.Starred):
        return _bound(target.value)
    return set()


def _def_where(fn) -> str:
    code = getattr(fn, "__code__", None)
    if code is None:
        return "?"
    return f"{code.co_filename}:{code.co_firstlineno}"


def _hint(getter: bool) -> str:
    return "@system_property(reads=[...])" if getter else "@Solver.procedure(reads=[...], writes=[...])"


def _own_read(prop):
    """the paths a property's class reads of the object in a ``__get__`` of its own (`also_reads`,
    stated on the property, or on its class where, or below where, the ``__get__`` is): ``()`` for
    the engine's own; None where a class that has one does not say"""
    if "also_reads" in vars(prop):
        return prop.also_reads
    for klass in type(prop).__mro__:
        if _engine(klass) or "also_reads" in klass.__dict__:
            return klass.also_reads
        if "__get__" in klass.__dict__:
            return None


def _subject(cls, name):
    """``(getter, function, stated reads, stated writes)`` of the getter or procedure `name`"""
    from engforge.attr_solver import PROCEDURE_ATTR, PROCEDURE_IO_ATTR
    from engforge.properties import engforge_prop

    value, owner = _found(cls, name)
    if isinstance(value, engforge_prop):
        return True, value.fget, getattr(value, "reads", None), None
    fn = getattr(value, "__func__", value)
    if hasattr(fn, PROCEDURE_ATTR):  # a function, or the callable a class-based decorator made
        io = getattr(fn, PROCEDURE_IO_ATTR, None) or (None, None)
        return False, fn, io[0], io[1]
    raise KeyError(f"{cls.__name__}.{name} is no getter or procedure")


def row_of(cls, name):
    """the `Row` of the getter, procedure or declaration `name` of `cls` (a `Refusal` when the rule
    cannot follow a getter or procedure and nothing is stated); KeyError for any other name. Made
    once per class and name."""
    rows = _graph().schema(cls).rows
    out = rows.get(name)
    if out is None:
        out = rows[name] = _make(cls, name)
    return out


#: what each role a declaration names a path in does with it (`ClassSchema._rows`)
_DECLARED = {
    "signal source": "reads",
    "signal target": "writes",
    "unknown": "writes",
    "lhs": "reads",
    "rhs": "reads",
    "objective": "reads",
    "limited": "reads",
    "min": "reads",
    "max": "reads",
    "rate": "reads",
    "integrated state": "writes",
}


def _declared(sch, name):
    """the row of the declaration `name`: a signal reads its source and writes its targets; an
    unknown is written by the solve; an equation, a limit or an objective reads its paths; an
    integrator reads its rate and writes its state; each reads what the sides of its limit do"""
    out = {"reads": set(), "writes": set()}
    for decl, dname, role, path, kind in sch._rows():
        if dname == name and isinstance(path, str) and path.strip():
            out[_DECLARED[role]].add(path)
    return Row(frozenset(out["reads"]), frozenset(out["writes"]))


def _make(cls, name):
    sch = _graph().schema(cls)
    if name in sch.signals or name in sch.solvers or name in sch.integrators:
        return _declared(sch, name)
    getter, fn, reads, writes = _subject(cls, name)
    also = _own_read(_found(cls, name)[0]) if getter else ()
    if also is None and reads is None:
        return Refusal("own-read", _def_where(fn), _hint(getter))
    if reads == ANYTHING:  # (what needs to know what it reads takes it to be everything)
        return Refusal("anything", _def_where(fn), _hint(getter))
    stated = (frozenset(reads) if reads is not None else None, frozenset(writes) if writes is not None else None)
    if stated[0] is not None and (getter or stated[1] is not None):
        return Row(stated[0] | frozenset(also or ()), frozenset() if getter else stated[1])
    try:
        found = _Reader(cls, getter, frozenset({fn})).read(fn)
    except _Refused as no:
        return Refusal(no.reason, no.where or _def_where(fn), _hint(getter))
    return Row(
        stated[0] if stated[0] is not None else frozenset(found.reads) | frozenset(also),
        stated[1] if stated[1] is not None else frozenset(found.writes),
        found.opens,
    )


def reach(cls, name, _seen=None):
    """the paths the getter or procedure `name` of `cls` reads, with the paths of every property it
    reads (the reach of its row), or the `Refusal` of the first row on the way the rule cannot
    follow"""
    seen = set() if _seen is None else _seen
    r = row_of(cls, name)
    if isinstance(r, Refusal):
        return r
    out = set(r.reads)
    for path in r.reads:
        chain = path.split(".")
        try:
            kind, owner, info = _walk(cls, chain)
        except _Refused:
            continue
        if kind != "property" or (owner, chain[-1]) in seen:
            continue
        seen.add((owner, chain[-1]))
        inner = reach(owner, chain[-1], seen)
        if isinstance(inner, Refusal):
            return inner
        prefix = ".".join(chain[:-1])
        out |= {f"{prefix}.{p}" if prefix else p for p in inner}
    return out


_COLLECTIONS = None


def _collections():
    """(is_collection, member_items, MEMBERS) of the graph, bound once"""
    global _COLLECTIONS
    from engforge.problem.graph import MEMBERS, is_collection, member_items

    _COLLECTIONS = (is_collection, member_items, MEMBERS)
    return _COLLECTIONS


def reads_clock(cls, name) -> bool:
    """the getter `name` of `cls` reads the clock (``time``), itself or through a property (kept
    with the class's schema)"""
    clock = _schema(cls).clock
    out = clock.get(name)
    if out is None:
        r = reach(cls, name)
        out = clock[name] = isinstance(r, set) and "time" in r
    return out


def _resolve(obj, chain, reads, leaves=None, unsteady=None) -> list:
    """add to `reads` the gid of each link of `chain` on `obj` (which component a slot holds is
    read too; through a collection, which members it holds, and each member's path: a fan, unless
    the link names a member) and return the leaves reached, ``[(object, name, kind)]``: none where
    a link holds nothing, at the clock, or at a constant of the live object's class (neither has an
    address). `unsteady` (a one-item list) is set where a path goes through a component held in a
    field that is no slot: that link changes with no structure event."""
    graph = _graph()
    is_collection, member_items, MEMBERS = _COLLECTIONS or _collections()
    out = [] if leaves is None else leaves
    cur = obj
    for i, name in enumerate(chain):
        kind, info = _link(type(cur), name)
        if kind == "unknown" and is_collection(cur):
            reads.add(graph.gid(cur, MEMBERS))
            members = dict(member_items(cur))
            if name in members:  # a member named by its key
                cur = members[name]
                continue
            for member in members.values():  # every member
                _resolve(member, chain[i:], reads, out, unsteady)
            return out
        if kind in ("clock", "constant", "neutral"):
            return out
        reads.add(graph.gid(cur, name))
        if i == len(chain) - 1:
            out.append((cur, name, kind))
            return out
        if kind == "field" and unsteady is not None:
            unsteady[0] = True
        cur = cur.__dict__.get(name)
        if cur is None:
            return out
    return out


def addresses(obj, name, _seen=None, _unsteady=None, *, through=True, _opens=None):
    """the gids the getter, procedure or declaration `name` of `obj` reads now: every link of each
    path of its row, and through each property it reads, what that property reads (its reach on
    the live objects); the `Refusal` of the first row on the way the rule cannot follow. With
    ``through=False``, its own row's links only (a property it reads is read; what that reads,
    not). `_opens` (a one-item list) is set where a row on that reach, on the live objects, runs a
    verb, or is stated and may run one (`may_open`)."""
    r = row_of(type(obj), name)
    if isinstance(r, Refusal):
        return r
    if _opens is not None and not _opens[0] and (r.opens or may_open(type(obj), name)):
        _opens[0] = True
    seen = {(id(obj), name)} if _seen is None else _seen
    out = set()
    for path in r.writes:  # which component holds a field written is read
        chain = path.split(".")
        if len(chain) > 1:
            _resolve(obj, chain[:-1], out, None, _unsteady)
    for path in r.reads:
        for leaf, leaf_name, kind in _resolve(obj, path.split("."), out, None, _unsteady):
            if not through or kind != "property" or (id(leaf), leaf_name) in seen:
                continue
            seen.add((id(leaf), leaf_name))
            inner = addresses(leaf, leaf_name, seen, _unsteady, _opens=_opens)
            if isinstance(inner, Refusal):
                return inner
            out |= inner
    return frozenset(out)


def may_open(cls, name) -> bool:
    """a getter or procedure whose row is stated may run a child problem: a statement says what it
    reads and writes, not whether it runs a verb, so its source is scanned for one: a verb called on
    the object, on what it holds or on a local name, the object (or a component it holds) handed to
    a call, an own method that does (followed), or no source to read. False for a row the rule read
    itself (its `opens` says). Kept with the class's schema."""
    kept = _schema(cls).may_open
    found = kept.get(name)
    if found is None:
        try:
            getter, fn, reads, writes = _subject(cls, name)
        except KeyError:
            found = False
        else:
            found = (reads is not None or writes is not None) and _scan_opens(cls, fn, set())
        kept[name] = found
    return found


def _scan_opens(cls, fn, seen) -> bool:
    if fn in seen:
        return False
    seen.add(fn)
    try:
        lines, _ = inspect.getsourcelines(inspect.unwrap(fn))
        f = ast.parse(textwrap.dedent("".join(lines))).body[0]
        me = f.args.args[0].arg
    except Exception:
        return True  # (no source to read)
    names = getattr(fn, "__globals__", {})
    for node in ast.walk(f):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if func.attr in VERBS and isinstance(root, ast.Name) and (root.id == me or root.id not in names):
                return True
            if isinstance(func.value, ast.Name) and func.value.id == me:  # an own method: followed
                value, _owner = _found(cls, func.attr)
                inner = getattr(value, "__func__", value)
                if isinstance(inner, types.FunctionType) and _scan_opens(cls, inner, seen):
                    return True
        for arg in list(node.args) + [k.value for k in node.keywords]:
            if isinstance(arg, ast.Name) and arg.id == me:
                return True  # the object handed on
            chain = []
            while isinstance(arg, ast.Attribute):
                chain.append(arg.attr)
                arg = arg.value
            if chain and isinstance(arg, ast.Name) and arg.id == me:
                try:
                    kind = _walk(cls, chain[::-1])[0]
                except _Refused:
                    kind = None
                if kind in (None, "slot", "collection"):
                    return True  # a component it holds handed on
    return False


def expression_addresses(system, text):
    """the gids an expression named at a call (``obj=``, ``zeros=``; a list of them, or one text
    of several) reads on `system` now, through each property it names (its reach); the `Refusal` of
    the first one the rule cannot follow. A name that is no attribute of the system (a child
    problem's value read by name: ``runs.q``) is the child's, no live read."""
    from engforge.expressions import parse, split_top

    is_collection = (_COLLECTIONS or _collections())[0]
    items = list(text) if isinstance(text, (list, tuple)) else split_top(text)
    out = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            continue
        try:
            paths = parse(item.strip()).paths
        except Exception:
            continue
        for path in paths:
            chain = path.split(".")
            try:
                kind = _link(type(system), chain[0])[0]
            except _Refused:
                continue
            if kind == "unknown" and not is_collection(system):
                continue  # (a child's value by name)
            for leaf, name, kind in _resolve(system, chain, out):
                if kind == "property":
                    inner = addresses(leaf, name)
                    if isinstance(inner, Refusal):
                        return inner
                    out |= inner
    return frozenset(out)


def kept_reads(obj, name, u=None):
    """what the cached getter `name` of `obj` reads now, as addresses ``(uid, name)`` (the
    `Refusal` where the map cannot follow it): kept per object and name while what the objects
    hold stands (`graph.structure`), unless a path goes through a component held in a field that is
    no slot (resolved at every call)"""
    graph = _graph()
    if u is None:
        u = graph.uid(obj)
    memo = graph._kept_reads.get(u)
    entry = memo.get(name) if memo is not None else None
    if entry is not None and entry[0] == graph.structure:
        return entry[1]
    unsteady = [False]
    reads = addresses(obj, name, None, unsteady)
    if isinstance(reads, Refusal):
        return reads
    at = graph._addresses
    pairs = tuple(at[g] for g in reads)
    if not unsteady[0]:
        if memo is None:
            memo = graph._kept_reads[u] = {}
        memo[name] = (graph.structure, pairs)
    return pairs


def written(obj, name):
    """the gids the procedure or declaration `name` of `obj` writes now"""
    r = row_of(type(obj), name)
    if isinstance(r, Refusal):
        return r
    out = set()
    for path in r.writes:
        for leaf, leaf_name, kind in _resolve(obj, path.split("."), set()):
            out.add(_graph().gid(leaf, leaf_name))
    return frozenset(out)


def contexts_of(cls) -> list:
    """the names of `cls` that open a context with a row: its getters (not the engine's own: they
    read what a problem did, not the model), its procedures and its declarations"""
    from engforge.properties import engforge_prop

    sch = _graph().schema(cls)
    found = sch.__dict__.get("_contexts")
    if found is not None:
        return list(found)
    names, seen = [], set()
    for klass in cls.__mro__:
        for name, value in vars(klass).items():
            if name in seen:
                continue
            seen.add(name)
            if isinstance(value, engforge_prop) and not _engine(klass):
                names.append(name)
    names += [n for n in sch.procedures if n not in names]
    names += [n for n in (*sch.signals, *sch.solvers, *sch.integrators) if n not in names]
    sch._contexts = tuple(names)  # (kept with the class's schema: a class is what it is when made)
    return names


class MapWarning(UserWarning):
    """the rule cannot follow getters or procedures of a class: one warning for the class, at the
    first problem on one of its objects (`alert`)"""


#: the classes `alert` has warned of (once each)
_ALERTED = weakref.WeakSet()


def alert(cls) -> list:
    """one MapWarning naming each getter and procedure of `cls` the rule cannot follow and nothing
    states (``reads=`` / ``writes=``): its reason, where, and the decorator that states it. Once per
    class: a problem's start (`ProblemGraph.verify`) calls it for the classes the problem holds.
    Such a function runs as written; cached (``cache=True``) its first read raises, and where an
    answer reads it while a reverting child's input is pending the run stops. Returns the lines."""
    if cls in _ALERTED:
        return []
    sch = _graph().schema(cls)
    lines = []
    for name in contexts_of(cls):
        if name in sch.signals or name in sch.solvers or name in sch.integrators:
            continue  # (a declaration's row is what it declares)
        r = row_of(cls, name)
        if isinstance(r, Refusal) and r.reason != "anything":
            kind = "getter" if _subject(cls, name)[0] else "procedure"
            lines.append(f"{cls.__name__}.{name} ({kind}): {r}")
    if lines:
        warnings.warn(
            f"the access map cannot follow {len(lines)} function(s) of {cls.__name__}:\n  "
            + "\n  ".join(lines),
            MapWarning,
            stacklevel=_user_level(),
        )
    _ALERTED.add(cls)  # (once given: a filter that makes it an error has it raised again)
    return lines


def _user_level() -> int:
    """the `stacklevel` that names, for a warning given by the function calling this one, the first
    frame outside the engine: the user's call"""
    import sys

    frame, level = sys._getframe(2), 2
    while frame is not None and _engine_name(frame.f_globals.get("__name__", "")):
        frame, level = frame.f_back, level + 1
    return level


def _user_frame(frame):
    """the first frame from `frame` outward that is outside the engine: the user's code (None: this
    stack holds none, as on the greenlet a solver runs on)"""
    while frame is not None and _engine_name(frame.f_globals.get("__name__", "")):
        frame = frame.f_back
    return frame


def warn_user(message, category, place=None):
    """a warning shown at the user's line: the first frame outside the engine, or, where this stack holds
    none (a solver reads its objective on a greenlet of its own), `place`, the line that opened the run
    (`Problem.__enter__`: its file, its line, its module's globals)"""
    import sys

    if place is not None and _user_frame(sys._getframe(1)) is None:
        filename, lineno, module_globals = place
        warnings.warn_explicit(
            message,
            category,
            filename,
            lineno,
            module=module_globals.get("__name__"),
            module_globals=module_globals,
        )
        return
    warnings.warn(message, category, stacklevel=_user_level())


def blocks(rows):
    """the blocks of a pass, from the rows of its contexts: `rows` is ``[(reads, writes)]`` (sets of
    addresses) in the pass's declared order, None where a row is not known. A context feeds another
    when it writes what the other reads (a writer's column of ``W`` meets a reader's row of ``R``); a
    block is a strong component of "feeds": a loop when it holds more than one context, or one that
    feeds itself (it reads what it writes). Returns the blocks as ``((members, in declared order),
    loop)``, each after every block that feeds it and, where nothing orders two, in declared order
    (the first member's). None, and the pass keeps its declared order, when a row is not known, or
    when two contexts write one address (which value a reader between them sees, and which one
    stands, is then the declared order's). As matrices: W and R over the addresses the rows
    name (an address's column of W holds its one writer); F = W R^T (i feeds j); its strong
    components dense up to `DENSE_CONTEXTS` contexts (the closure of F by squaring: i and j in one
    where each reaches the other), by scipy's csgraph above."""
    if any(r is None for r in rows):
        return None
    n = len(rows)
    if not n:
        return ()
    col, wi, wa, ri, ra = {}, [], [], [], []
    for i, (reads, writes) in enumerate(rows):
        for a in writes:
            wi.append(i)
            wa.append(col.setdefault(a, len(col)))
        for a in reads:
            ri.append(i)
            ra.append(col.setdefault(a, len(col)))
    writer = np.full(len(col), -1, dtype=np.int64)
    if wa:
        wa = np.asarray(wa, dtype=np.int64)
        if (np.bincount(wa, minlength=len(col)) > 1).any():
            return None
        writer[wa] = wi
    src = writer[np.asarray(ra, dtype=np.int64)]
    dst = np.asarray(ri, dtype=np.int64)
    src, dst = src[src >= 0], dst[src >= 0]
    if (src < dst).all():
        # (whatever a context reads is written before it, never by itself: the declared order is
        # the blocks' order, each context alone)
        return tuple(((i,), False) for i in range(n))
    feeds_self = set(src[src == dst].tolist())
    if n <= DENSE_CONTEXTS:
        C = np.eye(n, dtype=bool)
        C[src, dst] = True
        while True:
            Cf = C.astype(np.float32)
            nxt = C | ((Cf @ Cf) > 0)
            if (nxt == C).all():
                break
            C = nxt
        first = (C & C.T).argmax(axis=1)  # each context's component, by its first member
    else:
        from scipy.sparse.csgraph import connected_components

        F = sparse.csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
        k, labels = connected_components(F, directed=True, connection="strong")
        mins = np.full(k, n, dtype=np.int64)
        np.minimum.at(mins, labels, np.arange(n))
        first = mins[labels]
    members = {}
    for v, f in enumerate(first.tolist()):
        members.setdefault(f, []).append(v)
    # each block: the blocks it feeds, and how many blocks feed it
    into, waiting = {f: set() for f in members}, dict.fromkeys(members, 0)
    for a, b in set(zip(first[src].tolist(), first[dst].tolist())):
        if a != b:
            into[a].add(b)
            waiting[b] += 1
    ready = [f for f in members if not waiting[f]]
    heapq.heapify(ready)
    out = []
    while ready:
        f = heapq.heappop(ready)
        m = members[f]
        out.append((tuple(m), len(m) > 1 or m[0] in feeds_self))
        for b in into[f]:
            waiting[b] -= 1
            if not waiting[b]:
                heapq.heappush(ready, b)
    return tuple(out)


#: up to this many contexts a pass's strong components are found dense, by scipy's csgraph above
DENSE_CONTEXTS = 300


#: up to this many addresses an arrangement's influence is computed dense, sparse above
DENSE_ADDRESSES = 500
#: from this many objects of a class its rows are resolved for all of them at once (numpy); fewer,
#: each alone (Python is faster for a handful)
VECTOR_MIN = 8
#: a link's kind in an arrangement's resolution: no address (the path ends), an address, a fan over
#: a collection's members, or a link the rule refuses to name (both resolved for the context alone)
_NONE, _ADDRESS, _FAN, _ODD = 0, 1, 2, 3
#: what a link holds where it leaves the arrangement (resolved for the context alone)
_OUTSIDE = -3


class ArrangementMap:
    """the access map of the objects under a root (an arrangement), from the rows the problem graph
    holds (`ProblemGraph.access_rows`): each context, a getter, procedure or declaration of one of
    the objects (`contexts`), with what it reads directly (`R`) and writes (`W`), and a getter's
    property address (`O`), over the graph ids of what the rows reach (`addresses`).

    The paths of one class's rows are resolved for all its objects at once where it has
    `VECTOR_MIN` objects or more: each object has a position, and each link a path follows is an
    array from an object's position to the position of what it holds. The contexts of a class with
    fewer objects, and a context whose path fans into a collection's members or leaves the
    arrangement through a component held in a field that is no slot, are resolved one at a time
    (the paths of the row the graph gave, as `addresses` and `written` resolve them).

    The influence `Rstar` = R (I - G)^-1, with G = O^T R (what each property's getter reads), is
    what each context reads through every property. It is computed by products to the fixpoint,
    dense up to `DENSE_ADDRESSES` addresses and sparse above.

    A context reads a `Refusal` where the rule refuses it, or where its influence reaches a
    property whose getter the rule refuses (`ProblemGraph.access_rows`). Its `unsteady` and
    `opens` flags are its row's, carried through its influence: a path through a component held in
    a field that is no slot; a child problem run."""

    def __init__(self, root):
        graph = _graph()
        is_collection = (_COLLECTIONS or _collections())[0]
        comps, pos = [], {}
        for _, comp in graph.walk(root):
            if id(comp) not in pos:
                pos[id(comp)] = len(comps)
                comps.append(comp)
        classes = list(dict.fromkeys(type(c) for c in comps))
        cid = {c: k for k, c in enumerate(classes)}
        cls_of = np.array([cid[type(c)] for c in comps], dtype=np.int64)
        rows = {cls: graph.access_rows(cls) for cls in classes}
        names, inner = {}, set()
        for table in rows.values():
            for row in table.values():
                if isinstance(row, Refusal):
                    continue
                for path in (*row[0], *row[1]):
                    chain = path.split(".")
                    for link in chain:
                        names.setdefault(link, len(names))
                    inner.update(chain[:-1])
        nn = max(len(names), 1)
        name_of = {j: n for n, j in names.items()}
        kind = np.zeros((len(classes), nn), dtype=np.int8)
        field_ = np.zeros((len(classes), nn), dtype=bool)
        for k, cls in enumerate(classes):
            for name, j in names.items():
                try:
                    found = _link(cls, name)[0]
                except _Refused:
                    kind[k, j] = _ODD
                    continue
                if found in ("clock", "constant", "neutral"):
                    kind[k, j] = _NONE
                elif found == "unknown" and is_collection(cls):
                    kind[k, j] = _FAN
                else:
                    kind[k, j] = _ADDRESS
                    field_[k, j] = found == "field"
        held = {}
        for name in inner:
            arr = np.full(len(comps), -1, dtype=np.int64)
            for i, comp in enumerate(comps):
                v = comp.__dict__.get(name)
                if v is not None:
                    arr[i] = pos.get(id(v), _OUTSIDE)
            held[names[name]] = arr

        # each context: its row's paths resolved for every object of its class at once
        self.contexts, getter, refused, opens, own_rows = [], [], {}, [], []
        reads, writes, alone, unsteady = ([], []), ([], []), set(), set()
        for k, cls in enumerate(classes):
            inst = np.flatnonzero(cls_of == k)
            sch = graph.schema(cls)
            for name, row in rows[cls].items():
                base = len(self.contexts)
                self.contexts.extend((comps[i], name) for i in inst)
                own_rows.extend([row] * len(inst))
                ix = np.arange(base, base + len(inst))
                decl = (
                    name in sch.signals or name in sch.solvers or name in sch.integrators
                    or name in sch.procedures
                )
                getter.extend([not decl] * len(inst))
                if isinstance(row, Refusal):
                    refused.update((int(i), row) for i in ix)
                    opens.extend([False] * len(inst))
                    continue
                opens.extend([row[2]] * len(inst))
                if len(inst) < VECTOR_MIN:
                    alone.update(ix.tolist())
                    continue
                for path in row[0]:
                    _gather(
                        path.split("."), inst, ix, names, nn, kind, field_, held, cls_of, reads, None, alone,
                        unsteady,
                    )
                for path in row[1]:
                    _gather(
                        path.split("."), inst, ix, names, nn, kind, field_, held, cls_of, reads, writes, alone,
                        unsteady,
                    )

        # addresses as graph ids; the contexts resolved alone, and the properties no context gives
        def gids_of(pair):
            r = np.concatenate(pair[0]) if pair[0] else np.zeros(0, dtype=np.int64)
            c = np.concatenate(pair[1]) if pair[1] else np.zeros(0, dtype=np.int64)
            keep = ~np.isin(r, list(alone)) if alone else np.ones(len(r), dtype=bool)
            r, c = r[keep], c[keep]
            codes, at = np.unique(c, return_inverse=True)
            ids = [graph.gid(comps[x // nn], name_of[x % nn]) for x in codes.tolist()]
            ids = np.array(ids, dtype=np.int64)
            return r, ids[at] if len(codes) else c

        rr, rg = gids_of(reads)
        wr, wg = gids_of(writes)
        extra_r, extra_w = [], []
        for i in sorted(alone):  # (the paths of the row the graph gave, resolved on its object)
            obj, (reads_, writes_, _) = self.contexts[i][0], own_rows[i]
            u, got, wrote = [False], set(), set()
            for path in writes_:  # which component holds a field written is read
                chain = path.split(".")
                if len(chain) > 1:
                    _resolve(obj, chain[:-1], got, None, u)
            for path in reads_:
                _resolve(obj, path.split("."), got, None, u)
            for path in writes_:
                for leaf, leaf_name, _ in _resolve(obj, path.split("."), set()):
                    wrote.add(graph.gid(leaf, leaf_name))
            unsteady.discard(i)
            if u[0]:
                unsteady.add(i)
            extra_r += [(i, g) for g in got]
            extra_w += [(i, g) for g in wrote]
        out_rows = [i for i, g in enumerate(getter) if g and i not in refused]
        out_gids = {i: graph.gid(*self.contexts[i]) for i, g in enumerate(getter) if g}
        rows_r = list(zip(rr.tolist(), rg.tolist())) + extra_r
        read_gids = {g for _, g in rows_r}
        given = set(out_gids.values())
        # a property no context gives: (its gid, its reach on the live objects, unsteady, opens)
        pseudo = []
        props = {n for cls in classes for n in graph.schema(cls).properties}
        uids = {c.__dict__.get("_uid") for c in comps}
        for g in sorted(read_gids - given):
            u_, name = graph.address(g)
            if name not in props and u_ in uids:
                continue  # (a field or slot of an object of the arrangement)
            obj = graph.instance(u_)
            try:
                if obj is None or _link(type(obj), name)[0] != "property":
                    continue
            except _Refused:
                continue
            u, o = [False], [False]
            pseudo.append((g, addresses(obj, name, None, u, _opens=o), u[0], o[0]))
        n_ctx = len(self.contexts)
        for k, (g, got, u, o) in enumerate(pseudo):
            if not isinstance(got, Refusal):
                rows_r += [(n_ctx + k, x) for x in got]
        rows_w = list(zip(wr.tolist(), wg.tolist())) + extra_w

        # the axis, the matrices, the influence: dense bool arrays up to DENSE_ADDRESSES addresses,
        # sparse above
        axis = {g for _, g in rows_r} | {g for _, g in rows_w} | given | {p[0] for p in pseudo}
        axis = np.array(sorted(axis), dtype=np.int64)
        n_rows, n_a = n_ctx + len(pseudo), len(axis)
        outs = [(i, out_gids[i]) for i in out_rows] + [
            (n_ctx + k, p[0]) for k, p in enumerate(pseudo) if not isinstance(p[1], Refusal)
        ]

        def cells(pairs):
            if not pairs:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
            r, g = np.array(pairs, dtype=np.int64).T
            return r, np.searchsorted(axis, g)

        self._dense = n_a <= DENSE_ADDRESSES
        if self._dense:

            def matrix(pairs, n):
                m = np.zeros((n, n_a), dtype=bool)
                m[cells(pairs)] = True
                return m

            R, O = matrix(rows_r, n_rows), matrix(outs, n_rows)
            G = (O.T.astype(np.float32) @ R.astype(np.float32)) > 0
            S = R
            while True:
                nxt = S | ((S.astype(np.float32) @ G) > 0)
                if (nxt == S).all():
                    break
                S = nxt
        else:

            def matrix(pairs, n):
                r, c = cells(pairs)
                m = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n_a))
                m.sum_duplicates()
                m.data[:] = 1.0
                return m

            R, O = matrix(rows_r, n_rows), matrix(outs, n_rows)
            G = (O.T @ R).tocsr()
            S = R.copy()
            while True:
                nxt = S + S @ G
                nxt.data[:] = 1.0
                if nxt.nnz == S.nnz:
                    break
                S = nxt
        self.addresses, self._axis = axis.tolist(), axis
        self.R, self.W, self.O, self.Rstar = R[:n_ctx], matrix(rows_w, n_ctx), O[:n_ctx], S[:n_ctx]
        self.index = {(id(o), n): i for i, (o, n) in enumerate(self.contexts)}

        # the flags through the influence: the property of a getter the rule refuses (its Refusal),
        # one that is unsteady, one that runs a child problem
        refusal_at, flag_u, flag_o = {}, [], []
        given_by = [(out_gids[i], refused.get(i), i in unsteady, opens[i]) for i in out_gids]
        for g, got, u, o in given_by + pseudo:
            j = int(np.searchsorted(axis, g))
            if isinstance(got, Refusal):
                refusal_at[j] = got
            if u:
                flag_u.append(j)
            if o:
                flag_o.append(j)

        def hits(cols):
            sub = self.Rstar[:, cols]
            return sub if self._dense else sub.toarray() > 0

        own = np.zeros(n_ctx, dtype=bool)
        own[sorted(unsteady)] = True
        self._unsteady = own | (hits(flag_u).any(axis=1) if flag_u else False)
        self._opens = np.array(opens, dtype=bool) | (hits(flag_o).any(axis=1) if flag_o else False)
        self._own_refusal, self._refused = refused, dict(refused)  # (own: the rule refuses its row)
        if refusal_at:
            cols = sorted(refusal_at)
            sub = hits(cols)
            first = sub.argmax(axis=1)
            for i in np.flatnonzero(sub.any(axis=1)).tolist():
                self._refused.setdefault(i, refusal_at[cols[first[i]]])

    def _at(self, obj, name):
        i = self.index.get((id(obj), name))
        if i is None:
            raise KeyError(f"{type(obj).__name__}.{name} is no context of the arrangement")
        return i

    def _row(self, m, i) -> frozenset:
        if self._dense:
            return frozenset(self._axis[np.flatnonzero(m[i])].tolist())
        return frozenset(self._axis[m.indices[m.indptr[i] : m.indptr[i + 1]]].tolist())

    def reads(self, obj, name):
        """the graph ids the context `name` of `obj` reads through every property (its row of
        `Rstar`), or its `Refusal`"""
        i = self._at(obj, name)
        return self._refused[i] if i in self._refused else self._row(self.Rstar, i)

    def writes(self, obj, name):
        """the graph ids the context `name` of `obj` writes (its row of `W`), or its `Refusal` where
        the rule refuses its own row"""
        i = self._at(obj, name)
        return self._own_refusal[i] if i in self._own_refusal else self._row(self.W, i)

    def direct(self, obj, name):
        """the graph ids the context `name` of `obj` reads with its own row (its row of `R`), or its
        `Refusal` where the rule refuses its own row"""
        i = self._at(obj, name)
        return self._own_refusal[i] if i in self._own_refusal else self._row(self.R, i)

    @property
    def refused(self) -> dict:
        """``{(object, name): Refusal}``: the contexts whose influence the rule cannot follow"""
        out = _Keyed()
        for i, r in self._refused.items():
            out[self.contexts[i]] = r
        return out

    def _column(self, m, gid, skip) -> list:
        j = int(np.searchsorted(self._axis, gid))
        if j >= len(self._axis) or self._axis[j] != gid:
            return []
        rows = np.flatnonzero(m[:, j]) if self._dense else m.tocsc()[:, j].nonzero()[0]
        return [self.contexts[i] for i in rows.tolist() if i not in skip]

    def readers(self, gid) -> list:
        """the contexts whose influence reads the address `gid` (a column of `Rstar`)"""
        return self._column(self.Rstar, gid, self._refused)

    def writers(self, gid) -> list:
        """the contexts that write the address `gid` (a column of `W`)"""
        return self._column(self.W, gid, self._own_refusal)

    def unsteady(self, obj, name) -> bool:
        """a path of its influence goes through a component held in a field that is no slot"""
        return bool(self._unsteady[self._at(obj, name)])

    def opens(self, obj, name) -> bool:
        """it, or a getter on its influence, runs a child problem"""
        return bool(self._opens[self._at(obj, name)])


def _gather(chain, cur, ix, names, nn, kind, field_, held, cls_of, reads, writes, alone, unsteady):
    """resolve `chain` from the objects at the positions `cur`, for the contexts `ix`: the address
    code (position * names + name) of each link into `reads` (contexts, codes), the last link's into
    `writes` where given; a context whose path fans or leaves the arrangement into `alone`; one whose
    path follows a component held in a field that is no slot into `unsteady`"""
    last = len(chain) - 1
    for li, link in enumerate(chain):
        j = names[link]
        k = kind[cls_of[cur], j]
        odd = k >= _FAN
        if odd.any():
            alone.update(ix[odd].tolist())
        has = k == _ADDRESS
        cur, ix = cur[has], ix[has]  # (no address: the path ends there)
        if not len(cur):
            return
        codes = cur * nn + j
        if writes is not None and li == last:
            writes[0].append(ix)
            writes[1].append(codes)
            return
        reads[0].append(ix)
        reads[1].append(codes)
        if li == last:
            return
        f = field_[cls_of[cur], j]
        if f.any():
            unsteady.update(ix[f].tolist())
        nxt = held[j][cur]
        out = nxt == _OUTSIDE
        if out.any():
            alone.update(ix[out].tolist())
        ok = nxt >= 0
        cur, ix = nxt[ok], ix[ok]
        if not len(cur):
            return


class _Keyed(dict):
    """a dict keyed ``(object, name)`` by the object's identity (a collection compares by its
    members): set, looked up (``[]``, ``in``, ``get``) and listed by ``(object, name)``"""

    def __setitem__(self, key, value):
        super().__setitem__((_Id(key[0]), key[1]), value)

    def __getitem__(self, key):
        return super().__getitem__((_Id(key[0]), key[1]))

    def __contains__(self, key):
        return super().__contains__((_Id(key[0]), key[1]))

    def get(self, key, default=None):
        return super().get((_Id(key[0]), key[1]), default)

    def keys(self):
        return list(self)

    def items(self):
        return [((k[0].obj, k[1]), v) for k, v in super().items()]

    def __iter__(self):
        return iter([(k[0].obj, k[1]) for k in super().keys()])


class _Id:
    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Id) and other.obj is self.obj


# --- mapping mode: the tally ---------------------------------------------------
#: the tally of the mapping in progress (None: not mapping)
_active = None
#: the contexts the tally counts: the model's code
_COUNTED = frozenset({"getter", "procedure", "each", "signal"})
#: refusals whose reads the tally does not see: a module's value, a name kept outside the fields
_UNSEEN = frozenset({"module-state", "global", "private"})
#: the property classes whose read is swapped while mapping: class -> its own read
_swapped = {}


@dataclass
class Learned:
    """what the openings of one getter or procedure did: `reads` and `writes` by path of its object,
    each the probability that an opening accessed it (its edge's hits over the openings); `calls`, and
    the `total` and `own` seconds (own: outside the contexts it opened)"""

    openings: int = 0
    reads: dict = None
    writes: dict = None
    calls: int = 0
    total: float = 0.0
    own: float = 0.0

    def __post_init__(self):
        self.reads = {} if self.reads is None else self.reads
        self.writes = {} if self.writes is None else self.writes


class _Opening:
    """one opening of a context: its counts, the paths of the objects it reached, its clock"""

    __slots__ = ("mark", "prefix", "reads", "writes", "began", "inner", "paths")

    def __init__(self, mark):
        self.mark = mark
        self.prefix = {id(mark.obj): ""}  # id(object) -> its path from the context's object
        self.reads, self.writes = {}, {}
        self.began, self.inner, self.paths = perf_counter(), 0.0, None

    def path(self, obj, name):
        pre = self.prefix.get(id(obj))
        if pre is None:  # a member of a collection, or reached by a reference
            if self.paths is None:
                self.paths = _member_paths(self.mark.obj)
            pre = self.paths.get(id(obj))
            if pre is None:
                return f"<{type(obj).__name__}>.{name}"
        return pre + name


class Tally:
    """mapping mode's record, kept in the problem graph for the life of the process: each opening of
    a getter, procedure, step code or signal adds one to its node's `openings` (with its calls and
    total and own seconds), and one to the `hits` of the edge of each path it read or wrote (the
    static map's edge, a declaration's names edge, or one the tally draws, ``source="tallied"``).
    Every mapping block adds to the same counts. It tells what a function's openings did (`row`),
    the reads outside a known row (`disagreements`) and the statement a refused one needs
    (`suggest`); `clear` empties it."""

    def __init__(self):
        self._open = {}  # id(mark) -> _Opening
        self._busy = False

    # (events: the graph's marks, a field read, a write, a property read)
    def opened(self, mark):
        if mark.kind in _COUNTED and mark.obj is not None:
            self._open[id(mark)] = _Opening(mark)

    def closed(self, mark):
        op = self._open.pop(id(mark), None)
        if op is None:
            return
        took = perf_counter() - op.began
        graph, cls = _graph(), type(mark.obj)
        node = graph.function_node(cls, mark.name, mark.kind == "getter")
        if node is not None:
            data = graph.G.nodes[node]
            data["openings"] = data.get("openings", 0) + 1
            data["total"] = data.get("total", 0.0) + took
            data["own"] = data.get("own", 0.0) + took - op.inner
            for kind, counts in (("read", op.reads), ("write", op.writes)):
                for path in counts:
                    if not path.startswith("<"):  # (an object it does not reach: no state of its own)
                        edge = graph.access_edge(node, cls, kind, path)
                        edge["hits"] = edge.get("hits", 0) + 1
        parent = mark.parent
        while parent is not None:  # the time is the enclosing context's, not its own
            outer = self._open.get(id(parent))
            if outer is not None:
                outer.inner += took
                break
            parent = parent.parent

    def _top(self):
        marks = _graph()._marks
        return self._open.get(id(marks[-1])) if marks else None

    def read(self, obj, name, value):
        op = self._top()
        if op is None or self._busy:
            return
        self._busy = True
        try:
            path = op.path(obj, name)
            op.reads[path] = op.reads.get(path, 0) + 1
            if value is not None and _is_forge(type(value)) and id(value) not in op.prefix:
                op.prefix[id(value)] = path + "."
        finally:
            self._busy = False

    def wrote(self, mark, obj, field):
        op = self._open.get(id(mark)) if mark is not None else None
        if op is None or field is None or self._busy:
            return
        self._busy = True
        try:
            path = op.path(obj, field)
            op.writes[path] = op.writes.get(path, 0) + 1
        finally:
            self._busy = False

    # (what it tells)
    def _counted(self):
        """the function nodes with openings: ``[(node, its data)]``"""
        return [
            (n, d) for n, d in _graph().G.nodes(data=True)
            if d.get("openings") and isinstance(n, tuple) and n[0] in ("attr", "decl")
        ]

    @property
    def rows(self) -> dict:
        """``{(class, name): Learned}`` of every function that ran while mapping"""
        return {(n[1], n[2]): self.row(n[1], n[2]) for n, _ in self._counted()}

    def row(self, cls, name) -> Learned:
        """what the openings of `name` of `cls` did (KeyError: it never ran while mapping)"""
        G = _graph().G
        for node in (("attr", cls, name), ("decl", cls, name)):
            if node in G and G.nodes[node].get("openings"):
                break
        else:
            raise KeyError((cls, name))
        data = G.nodes[node]
        n, reads, writes = data["openings"], {}, {}
        for _, _, edge in G.out_edges(node, data=True):
            if edge.get("hits"):
                (reads if edge["kind"] == "read" else writes)[edge["path"]] = edge["hits"] / n
        return Learned(n, reads, writes, n, data["total"], data["own"])

    def clear(self):
        """empty the tally: every function's counts, and the edges only the tally drew (the static
        map stays)"""
        G = _graph().G
        for _, data in G.nodes(data=True):
            for name in ("openings", "total", "own"):
                data.pop(name, None)
        drawn = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d.get("source") == "tallied"]
        G.remove_edges_from(drawn)
        for _, _, data in G.edges(data=True):
            data.pop("hits", None)

    def disagreements(self) -> dict:
        """``{(class, name): paths}``: what a getter or procedure with a known row read or wrote
        while mapping that its row does not reach (an empty dict: none). An object the context
        does not reach (``<Class>.name``: one its code made, or the system of a problem it runs)
        is no state of its object and is left out."""
        out = {}
        for node, _ in self._counted():
            cls, name = node[1], node[2]
            learned = self.row(cls, name)
            try:
                r = row_of(cls, name)
            except KeyError:
                continue
            known = reach(cls, name) if isinstance(r, Row) else r
            if isinstance(known, Refusal):
                continue
            known = set(known) | set(r.writes)
            inside = lambda p: p in known or any(q.startswith(p + ".") for q in known)
            outside = {p for p in learned.reads if not inside(p)}
            outside |= {p for p in learned.writes if p not in r.writes}
            if outside:
                out[(cls, name)] = outside
        return out

    def suggest(self, cls, name) -> str:
        """the decorator that states what `name` of `cls` read and wrote while mapping. A ValueError
        where the tally cannot see everything it reads: the object's storage (``__dict__``,
        ``vars``), a name kept outside the fields (``_name``), or a module's value"""
        learned = self.row(cls, name)
        reads = sorted(p for p, m in learned.reads.items() if m > 0)
        hidden = [p for p in reads if p.rpartition(".")[2].startswith("_")]
        r = row_of(cls, name)
        if hidden or (isinstance(r, Refusal) and r.reason in _UNSEEN):
            what = f"it read {', '.join(hidden)}" if hidden else REASONS[r.reason]
            raise ValueError(
                f"{cls.__name__}.{name}: the tally cannot see all it reads ({what}): state what "
                f"it reads by hand"
            )
        if _subject(cls, name)[0]:
            return f"@system_property(reads={reads!r})"
        writes = sorted(p for p, m in learned.writes.items() if m > 0)
        return f"@Solver.procedure(reads={reads!r}, writes={writes!r})"


#: the tally: one for the process, its counts in the problem graph
tally = Tally()


def _member_paths(root) -> dict:
    """``{id(object): prefix}`` for what `root` holds, a member of a collection under the
    collection's own path (``legs.coarse`` is ``legs``): the form a declaration fans with
    (``Signal.define("legs.dP", ...)``)"""
    from engforge.problem.graph import is_collection, member_items

    graph = _graph()
    out, todo = {id(root): ""}, [(root, "")]
    while todo:
        comp, pre = todo.pop()
        d = comp.__dict__
        for name in graph.schema(type(comp)).slots:
            child = d.get(name)
            if child is not None and id(child) not in out:
                out[id(child)] = f"{pre}{name}."
                todo.append((child, out[id(child)]))
        if is_collection(comp):
            for key, member in member_items(comp):
                if id(member) not in out:
                    out[id(member)] = pre
                    todo.append((member, pre))
    return out


def _model_frame() -> bool:
    """the code reading (the first frame above the tally's own) is a model's, not the engine's"""
    import sys

    frame = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    return frame is not None and not _engine_name(frame.f_globals.get("__name__", ""))


def _engine_name(mod) -> bool:
    return mod.startswith("engforge.") and not mod.startswith("engforge.test")


def _fields(cls) -> frozenset:
    """the names of the attrs fields of `cls` (kept with the class's schema)"""
    return _schema(cls).field_names


def _tallied_getattribute(self, name):
    """a model object's attribute read while mapping: a field read is counted against the context
    running"""
    value = object.__getattribute__(self, name)
    if name[0] != "_":
        tally = _active
        if tally is not None and name in _fields(type(self)) and _model_frame():
            tally.read(self, name, value)
    elif name == "__dict__" or name[1:2] != "_":
        # its storage, or a name kept outside the fields: counted, so that suggest() can say what
        # it cannot see
        tally = _active
        if tally is not None and _model_frame():
            tally.read(self, name, None)
    return value


def _hit(prop, obj) -> bool:
    """the cached getter `prop` would give its kept value (its code does not run)"""
    graph = _graph()
    entry = graph.kept(obj, prop.gname)
    return entry is not None and (entry[1] is None or entry[1] == graph.time(obj))


def _tallying(get):
    """the read `get` of a property class, while mapping: the reader's context reads the property,
    and the getter runs as a context of its own (not on a cached getter's hit)"""

    def __get__(self, obj, objtype=None):
        tally, fget = _active, getattr(self, "fget", None)
        if obj is None or tally is None or fget is None or _engine(fget):
            return get(self, obj, objtype)
        name = self.gname
        graph = _graph()
        top = graph._marks[-1] if graph._marks else None
        if top is not None and top.kind == "getter" and top.obj is obj and top.name == name:
            return get(self, obj, objtype)  # (a property class's read that calls its base's)
        if _model_frame():  # (a read by the engine is not the context's)
            tally.read(obj, name, None)
        if getattr(self, "cache", False) and _hit(self, obj):
            return get(self, obj, objtype)
        mark = graph.push_mark("getter", name, obj)
        try:
            return get(self, obj, objtype)
        finally:
            graph.pop_mark(mark)

    return __get__


def class_made(cls):
    """a property class made while mapping (`engforge_prop.__init_subclass__`): its own read is
    swapped for the rest of the block too"""
    own = cls.__dict__.get("__get__")
    if _active is not None and own is not None and cls not in _swapped:
        _swapped[cls] = own
        cls.__get__ = _tallying(own)


@contextlib.contextmanager
def mapping():
    """mapping mode for the block: every getter, procedure, step code and signal that runs is a
    context, and what each opening reads (a field through ``__getattribute__``, put on the model
    classes for the block only; a property) and writes is counted against it, in the one tally
    (`tally`), which it yields. Ordinary runs observe nothing: outside the block no hook is left.
    Does not nest."""
    global _active
    from engforge import configuration
    from engforge.configuration import Configuration
    from engforge.properties import engforge_prop

    graph = _graph()
    if _active is not None:
        raise RuntimeError("mapping does not open inside another mapping")
    todo = [engforge_prop]
    while todo:  # engforge_prop and every subclass with a read of its own
        cls = todo.pop()
        todo.extend(cls.__subclasses__())
        own = cls.__dict__.get("__get__")
        if own is not None and cls not in _swapped:
            _swapped[cls] = own
    try:
        for cls, own in _swapped.items():
            cls.__get__ = _tallying(own)
        Configuration.__getattribute__ = _tallied_getattribute
        graph._tally = _active = tally
        graph.observing = configuration._observing = True
        yield tally
    finally:
        graph.observing = configuration._observing = False
        graph._marks = []
        graph._tally = _active = None
        tally._open.clear()  # (openings an error left: not counted)
        tally._busy = False
        if "__getattribute__" in Configuration.__dict__:
            del Configuration.__getattribute__
        for cls, own in _swapped.items():
            cls.__get__ = own
        _swapped.clear()
