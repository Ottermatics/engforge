"""Source inspection: what a getter or a procedure reads, writes and calls on its own
object, read off its source with `ast` -- evidence for the problem map, never an authority.

The narrow rule: a function is understood (covered) where every use of its object, and of every
value taken from it, is one the rule knows:

- ``self.a`` loaded or stored, and chains through the components in its slots (``self.comp.b``):
  a read or a write of that path;
- a value read off a field or a property used as a value: in arithmetic and comparisons, passed
  to a function known not to change its arguments (builtins, ``math``, numpy but its in-place
  functions), a method of it known not to change it (``self.table.get(k)``), one attribute read off
  it (``self.arr.shape``): a read of the field;
- a call to another method or plain property of the same object (``self.helper()``,
  ``self.area``): an edge to that function, inspected on its own; the caller is covered only if what
  it calls is (`inspect_class` folds the facts of a cycle of calls together).

Every value taken from the object -- a component, the value of a field, what a method of it gives,
an item of it -- is followed through every binding (assignment, tuple unpacking, ``:=``, ``or`` /
``and``, a loop's target, ``with ... as``, ``match``) to where it is used. Anything else is flagged,
never guessed. A flag has its reason `code`, the file and line that caused it and what is there:

    alias         a component reached through a local value, or an attribute of a taken value
    iteration     a loop over members                  (for c in self.cells: c.x)
    computed      the object read by name or storage   (getattr(self, n), vars(self), self.__dict__)
    escape        the object, a component or a bound method handed on  (f(self), x = self)
    slot-call     a method or plain property of a held component       (self.comp.method())
    unknown-call  a call the rule cannot follow        (self.simulate(...), a decorated helper)
    closure       a nested function using the object   (lambda: self.a)
    super         super()
    in-place      a value held by the object changed in place, or state kept outside fields
                  (self.arr[0] = 1, lst = self.lst; lst += [1], self.d.get(k).append(x), a container
                  handed to a function, self._cache, a class attribute, mark_changed(), a global)
    no-source     no source, a lambda, a wrapped function, or source that does not match the code

Nothing here imports or runs model code: the classes are read through their attrs fields, the
problem graph's schema and their __dict__ along the MRO; callees through the function's globals.
"""

import ast
import builtins
import collections
import copy as _copy
import dataclasses
import enum
import functools
import importlib
import inspect
import math
import sys
import textwrap
import types
import warnings
import weakref

import attrs
import networkx as nx
import numpy as np

from engforge.observation import engine_code as _engine_function

#: what a function was read to do: `reads` and `writes` (paths from its object: "a", "comp.b"),
#: `calls` (the methods, plain properties and cached getters of its object it calls, each inspected
#: on its own) and `flags` (why it is not covered; empty when it is)
Facts = collections.namedtuple("Facts", "reads writes calls flags")
#: why a function is not covered: its `code` (one of FLAGS), the `file` and `line` of what caused it,
#: and a `detail` saying what is there
Flag = collections.namedtuple("Flag", "code file line detail")

FLAGS = (
    "alias", "iteration", "computed", "escape", "slot-call", "unknown-call", "closure", "super",
    "in-place", "no-source",
)

NO_FACTS = Facts(frozenset(), frozenset(), frozenset(), ())


class MapWarning(UserWarning):
    """a class has functions the problem map cannot follow (one warning per class, at its first
    inspection)"""


#: builtins that reach an object's attributes by name or its storage
_COMPUTED = frozenset({"getattr", "setattr", "hasattr", "delattr", "vars", "dir", "eval", "exec"})
#: builtins that read only what a component is, not what it holds
_STRUCTURE = frozenset({isinstance, issubclass, len, id, bool, type, hash, callable})
#: methods that change their value in place (lists, dicts, sets, arrays, deques)
_MUTATORS = frozenset({
    "append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "popitem", "sort",
    "reverse", "add", "discard", "fill", "put", "resize", "itemset", "setfield", "partition",
    "byteswap", "appendleft", "extendleft", "popleft", "rotate", "intersection_update",
    "difference_update", "symmetric_difference_update", "__setitem__", "__delitem__", "__iadd__",
    "__imul__", "__ior__", "__iand__", "__isub__",
})
#: methods known not to change their value (what they give is followed as a taken value)
_PURE_METHODS = frozenset({
    "get", "keys", "values", "items", "copy", "count", "index", "find", "rfind", "startswith",
    "endswith", "lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit", "join", "format",
    "replace", "encode", "decode", "isdigit", "isalpha", "isnumeric", "tolist", "tobytes", "astype",
    "reshape", "view", "ravel", "flatten", "transpose", "squeeze", "item", "sum", "mean", "max", "min",
    "std", "var", "prod", "any", "all", "argmax", "argmin", "cumsum", "cumprod", "dot", "round",
    "nonzero", "conjugate", "union", "intersection", "difference", "symmetric_difference",
    "issubset", "issuperset", "isdisjoint", "is_integer", "hex", "real", "imag",
})
#: builtins that do not change their arguments
_PURE_BUILTINS = frozenset({
    len, sum, min, max, abs, float, int, round, bool, str, repr, format, hash, id, sorted, list,
    tuple, dict, set, frozenset, any, all, enumerate, zip, range, isinstance, issubclass, iter,
    reversed, map, filter, divmod, pow, type, callable, complex, print, ord, chr, bin, hex, oct,
    _copy.copy, _copy.deepcopy,
})
#: what calls give that is no value taken from the object (numbers, strings)
_SCALAR_CALLS = frozenset({len, float, int, bool, abs, round, str, repr, hash, id, isinstance,
                           issubclass, callable, ord, chr, hex, bin, oct, format, complex})
#: numpy's functions that change an argument in place
_NUMPY_INPLACE = frozenset(
    f for f in (getattr(np, n, None) for n in ("copyto", "put", "place", "putmask", "fill_diagonal",
                                                  "put_along_axis"))
    if f is not None
) | frozenset({np.random.shuffle})
#: the engine's own methods and properties that read and write nothing of the model
_NEUTRAL = frozenset({
    "msg", "debug", "info", "warning", "error", "critical", "identity", "classname", "displayname",
    "log_level", "logger", "message_with_identiy", "extract_message",
})
#: the engine's verbs: they run a problem, whose reads and writes are its own
_VERBS = frozenset({"eval", "solve", "search", "simulate", "jacobian"})
#: field types whose values cannot change in place
_IMMUTABLE = (int, float, complex, bool, str, bytes, type(None))
#: field types that are a known data container (an attribute read off one, like ``.shape``, is a
#: plain read; an opaque field -- ``object``, ``Any`` -- is not, so its attributes are an alias)
_DATA_CONTAINERS = (list, dict, tuple, set, frozenset, bytearray, np.ndarray)
#: attributes/items a data value answers from itself (a read, not a method that could change it)
_DATA_ATTRS = frozenset({
    "shape", "size", "ndim", "dtype", "T", "real", "imag", "flat", "nbytes", "itemsize", "strides",
    "data", "base", "flags", "names", "start", "stop", "step", "numerator", "denominator",
})
#: builtins that eval/reach the object or its storage by name (flagged whatever their arguments)
_REFLECT = frozenset({"eval", "exec", "locals", "globals", "vars"})
#: attributes that are the object's storage or class
_DUNDER_COMPUTED = frozenset({"__dict__", "__class__", "__slots__", "__getattribute__", "__setattr__", "__getattr__"})
#: how far a value is taken from the object (the larger, the more it can change the model); ``opaque``
#: is a value of unknown type (an attribute of it is an alias, not a known data read)
_RANK = {None: 0, "scalar": 1, "unknown": 2, "container": 3, "opaque": 3, "component": 4}


def _graph():
    from engforge.problem_graph import graph

    return graph


def _is_engine(owner) -> bool:
    """`owner` is a class of the engforge library itself (not a model, nor a test's model)"""
    mod = getattr(owner, "__module__", "") or ""
    return mod.startswith("engforge.") and not mod.startswith(("engforge.test", "engforge._testing"))


def _is_component_type(typ) -> bool:
    from engforge.configuration import Configuration

    return isinstance(typ, type) and issubclass(typ, Configuration)


def _immutable(typ) -> bool:
    return isinstance(typ, type) and issubclass(typ, _IMMUTABLE)


def _immutable_value(value) -> bool:
    """a class attribute's value that cannot change: a number, a string, a tuple or frozenset of
    such (None is not: it marks state set at run time)"""
    if value is None:
        return False
    if isinstance(value, _IMMUTABLE):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_immutable_value(v) for v in value)
    return False


def _annotated(cls, name) -> bool:
    """`name` is annotated on `cls` or a base (a declared attribute that is no field: state)"""
    return any(name in (k.__dict__.get("__annotations__") or {}) for k in cls.__mro__)


#: the arithmetic dunders a component may run when it is an operand of a BinOp
_BINOP_DUNDERS = frozenset(
    f"__{op}__" for op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul",
                           "and", "or", "xor", "lshift", "rshift")
) | frozenset(
    f"__r{op}__" for op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul",
                            "and", "or", "xor", "lshift", "rshift")
)


def _defines(cls, names) -> bool:
    """`cls`, or a registered subclass of it (a slot accepts subclasses), defines one of the dunder
    `names` itself (not inherited from ``object``). None (an unknown class) is taken as defining it,
    so the protocol is flagged when the class is not known."""
    if cls is None:
        return True
    classes = [cls] + [
        s for s in _graph().registry if isinstance(s, type) and issubclass(s, cls) and s is not cls
    ]
    for klass in classes:
        for base in klass.__mro__:
            if base is object:
                break
            if any(name in base.__dict__ for name in names):
                return True
    return False


def _max(kinds):
    best = None
    for k in kinds:
        if _RANK.get(k, 0) > _RANK.get(best, 0):
            best = k
    return best


def _taken(kind):
    """the kind of a value read off (an item or an attribute of) a value of `kind`"""
    if kind in ("component", "container", "opaque", "unknown"):
        return "unknown"
    return kind if kind == "scalar" else None


def _unwrap_type(typ):
    """the inner type of ``Optional[T]`` / ``Union[T, None]`` / ``Annotated[T, ...]``, else `typ`
    (so a component held in an optional or annotated field is seen as the component)"""
    import typing

    if getattr(typ, "__metadata__", None) is not None:  # Annotated[T, ...]
        args = typing.get_args(typ)
        return args[0] if args else typ
    if typing.get_origin(typ) is typing.Union:
        rest = [a for a in typing.get_args(typ) if a is not type(None)]
        return rest[0] if len(rest) == 1 else typ
    return typ


def _field_value_kind(ftype) -> str:
    """the kind of the value a field of type `ftype` holds: ``component`` (a Configuration, even in
    an optional/annotated field), ``scalar`` (a number or string), ``container`` (a known data
    container: list, dict, tuple, set, array), or ``opaque`` (``object``, ``Any``, or a type the
    rule does not know -- an attribute read off it is an alias, not a plain read)"""
    if _is_component_type(_unwrap_type(ftype)):
        return "component"
    if _immutable(ftype):
        return "scalar"
    if isinstance(ftype, type) and issubclass(ftype, _DATA_CONTAINERS):
        return "container"
    import typing

    if ftype is object or ftype is typing.Any:
        return "opaque"
    return "container"  # a typing generic (List[float], Dict[...]): a data container by default


def _classify(cls, name):
    """what `name` is on an object of `cls`: ``(kind, info)`` with kind one of field, slot,
    collection, property, getter (an engforge cached property not recorded), plain (a plain
    property), method, static, clock (``time``: the time axis), engine, neutral, declaration,
    constant (a class attribute: info is its value), computed, unknown (a decorated helper or a
    descriptor of its own), instance (nothing of the class: kept on the object outside its fields)"""
    from engforge.problem_graph import is_collection
    from engforge.properties import engforge_prop

    if name in _DUNDER_COMPUTED:
        return "computed", None
    sch = _graph().schema(cls)
    fields = attrs.fields_dict(cls) if attrs.has(cls) else {}
    if name in sch.slots:
        held = sch.slots[name]
        return ("collection" if is_collection(held) else "slot"), held
    if name in sch.properties:
        return "property", sch.properties[name]
    if name in (sch.signals.keys() | sch.solvers.keys() | sch.integrators.keys()):
        return "declaration", None
    if name in fields:
        return "field", fields[name]
    for klass in cls.__mro__:
        if name in klass.__dict__:
            obj, owner = klass.__dict__[name], klass
            break
    else:
        return "instance", None
    engine = _is_engine(owner)
    if name in _NEUTRAL and engine:
        return "neutral", None
    if name == "time" and engine:
        return "clock", None  # the time axis: the clock of the march, or where it left the object
    if isinstance(obj, engforge_prop):
        return ("engine" if engine else "getter"), obj
    if isinstance(obj, property):
        return ("engine" if engine else "plain"), obj
    if isinstance(obj, staticmethod):
        return "static", obj
    if isinstance(obj, classmethod):
        return ("engine" if engine else "classmethod"), obj
    if isinstance(obj, types.FunctionType):
        return ("engine" if engine else "method"), obj
    if isinstance(obj, type):
        return "constant", obj  # a class held as an attribute (read only)
    if callable(obj) or hasattr(obj, "__get__"):
        return "engine" if engine else "unknown", obj  # a decorated helper, a descriptor of its own
    return "constant", obj


def _held(held, name):
    """what `name` is on what a slot typed `held` may hold: the class itself, or a registered
    subclass of it (a slot accepts subclasses). ``(kind, info, via)``: `via` is "subclass" when only
    a subclass has it; a method or plain property only a subclass has is ``subclass-code``"""
    kind, info = _classify(held, name)
    if kind not in ("instance", "constant"):
        return kind, info, None
    found = {}
    for sub in _graph().registry:
        if sub is not held and isinstance(sub, type) and issubclass(sub, held):
            k, i = _classify(sub, name)
            if k not in ("instance", "constant"):
                found.setdefault(k, i)
    if not found:
        return kind, info, None
    for k in ("field", "property", "slot", "collection"):
        if k in found and set(found) <= {"field", "property", "slot", "collection"}:
            return k, found[k], "subclass"
    return "subclass-code", None, "subclass"


def _resolve(cls, parts):
    """the attribute chain `parts` of an object of `cls`, through the components in its slots:
    ``(kind, path, info, rest, via)`` where `path` is the part the classes decide and `rest` what
    follows on the value there"""
    path = []
    past_slot = False
    for i, part in enumerate(parts):
        if past_slot:
            kind, info, via = _held(cls, part)
        else:
            (kind, info), via = _classify(cls, part), None
        path.append(part)
        rest = parts[i + 1:]
        if kind == "slot" and rest:
            cls, past_slot = info, True
            continue
        return kind, path, info, rest, via
    return "slot", path, cls, [], None


def _chain(node):
    """``(root name, [attr, ...])`` of an attribute chain (``self.a.b`` -> ("self", ["a", "b"]))"""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return node.id, parts[::-1]
    return None, None


def _root_name(node):
    """the name an attribute / item / call chain starts from (``x.a[0].b`` -> "x"), or None"""
    while True:
        if isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Name):
            return node.id
        else:
            return None


def _code_names(code) -> set:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _code_names(const)
    return names


def _matches(node, code) -> bool:
    """the parsed def is the code that runs: every attribute it names is in the code's names, and
    every name of the code is in the source (nested code objects included, so the check does not
    depend on how a Python version compiles comprehensions)"""
    attrs_named, identifiers = set(), set()
    for stmt in node.body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Attribute):
                attrs_named.add(n.attr)
                identifiers.add(n.attr)
            elif isinstance(n, ast.Name):
                identifiers.add(n.id)
            elif isinstance(n, ast.alias):
                identifiers.add(n.name)
                identifiers.update(n.name.split("."))
                if n.asname:
                    identifiers.add(n.asname)
            elif isinstance(n, ast.ImportFrom) and n.module:
                identifiers.add(n.module)
                identifiers.update(n.module.split("."))
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                identifiers.update(n.names)
    names = _code_names(code)
    return attrs_named <= names and names <= identifiers


def _source(fn):
    """``(def node, file, first line)`` of `fn`, or the `no-source` Flag"""
    code = getattr(fn, "__code__", None)
    file = getattr(code, "co_filename", None) if code is not None else None
    line = getattr(code, "co_firstlineno", 0) if code is not None else 0
    if code is None:
        return Flag("no-source", file, line, f"{fn!r} is not a Python function")
    if fn.__name__ == "<lambda>":
        return Flag("no-source", file, line, "a lambda: its source is not a statement of its own")
    if getattr(fn, "__wrapped__", None) is not None:
        return Flag("no-source", file, line, "a wrapped function: the code that runs is its wrapper's")
    try:
        lines, start = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError, IndentationError) as error:
        return Flag("no-source", file, line, f"no source to read ({type(error).__name__})")
    node = tree.body[0] if tree.body else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != fn.__name__:
        return Flag("no-source", file, line, "the source found is not this function's definition")
    if not _matches(node, code):
        return Flag(
            "no-source", file, start,
            "the source does not match the running code (edited since it was imported?)",
        )
    return node, file, start


def inspect_function(fn, cls) -> Facts:
    """the facts of `fn` (a getter's function or a procedure of `cls`) by the narrow rule, read off
    its source; flagged `no-source` when there is none or it does not match the running code"""
    got = _source(fn)
    if isinstance(got, Flag):
        return Facts(frozenset(), frozenset(), frozenset(), (got,))
    node, file, start = got
    return _Reader(node, cls, file, start, fn).facts()


_MISSING = object()


class _ResolveConstAttr(ast.NodeTransformer):
    """rewrite ``getattr(self, "const")`` / ``hasattr(self, "const")`` to ``self.const`` so a
    constant attribute name is read as that attribute, not flagged as reaching storage by name
    (``getattr(self, name)`` with a computed name stays flagged)"""

    def __init__(self, me):
        self.me = me

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if (
            isinstance(f, ast.Name)
            and f.id in ("getattr", "hasattr")
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == self.me
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value.isidentifier()
        ):
            attr = ast.Attribute(value=node.args[0], attr=node.args[1].value, ctx=ast.Load())
            return ast.copy_location(attr, node)
        return node


class _Reader:
    """one function's facts (see the module): the kinds of the values taken from the object, bound
    to a fixed point, then every use of one checked"""

    def __init__(self, node, cls, file, start, fn):
        self.node, self.cls, self.file, self.start = node, cls, file, start
        self.scope = getattr(fn, "__globals__", {}) or {}
        code = fn.__code__
        self.local_names = set(code.co_varnames) | set(code.co_cellvars)
        self.outer_names = set(code.co_freevars)  # (a closure's: state outside the object)
        args = node.args.posonlyargs + node.args.args
        self.me = args[0].arg if args else None
        if self.me is not None:
            node = self.node = _ResolveConstAttr(self.me).visit(node)
            ast.fix_missing_locations(node)
        self.parent = {}
        for n in ast.walk(node):
            for child in ast.iter_child_nodes(n):
                self.parent[child] = n
        self.reads, self.writes, self.calls, self.flags = set(), set(), set(), []
        self.taint = {}  # a local name -> the kind of value it holds
        self.origin = {}  # a local name bound straight to a field -> that field's path
        self.kinds = {}  # node -> its kind (for the taint of one round)
        self.inner = set()  # the nodes inside a chain from the object (its root and prefixes)
        self.outermost = []  # the outermost nodes of the chains from the object
        self.field_nodes = set()  # chain nodes that are the value of a field (no rest)
        self.node_class = {}  # a chain node holding a component -> that component's class
        counts = collections.Counter(
            m.id for m in ast.walk(node) if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store)
        )
        self.single = {name for name, c in counts.items() if c == 1}  # names bound exactly once
        self.memo_params = set()  # a parameter with a mutable default: state kept across calls
        pos = node.args.posonlyargs + node.args.args
        defs = node.args.defaults
        _mut = (ast.List, ast.Dict, ast.Set, ast.Call, ast.ListComp, ast.DictComp, ast.SetComp)
        for arg, d in zip(pos[len(pos) - len(defs):], defs):
            if isinstance(d, _mut):
                self.memo_params.add(arg.arg)
        for arg, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if d is not None and isinstance(d, _mut):
                self.memo_params.add(arg.arg)

    def flag(self, code, n, detail):
        self.flags.append(Flag(code, self.file, self.start + getattr(n, "lineno", 1) - 1, detail))

    def text(self, n) -> str:
        try:
            return ast.unparse(n)
        except Exception:  # (ast.unparse is 3.9+; a fallback for odd nodes)
            return type(n).__name__

    def facts(self) -> Facts:
        if self.me is None:
            return Facts(frozenset(), frozenset(), frozenset(), (Flag(
                "no-source", self.file, self.start,
                "no named first parameter (a wrapper without functools.wraps, or an *args helper): "
                "the object the code touches is not visible",
            ),))
        for n in ast.walk(self.node):
            if isinstance(n, ast.Attribute):
                root, parts = _chain(n)
                if root == self.me and parts:
                    p = self.parent.get(n)
                    if not (isinstance(p, ast.Attribute) and p.value is n):
                        self.outermost.append(n)
                        m = n.value
                        while isinstance(m, ast.Attribute):
                            self.inner.add(m)
                            m = m.value
        self.closures()
        self.bind_all()
        for n in self.outermost:
            self.attribute(n)
        for n in ast.walk(self.node):
            if isinstance(n, ast.Name):
                self.name(n)
        self.uses()
        self.captured()
        self.globals_changed()
        self.reflective()
        flags = sorted(set(self.flags), key=lambda f: (f.line, f.code, f.detail))
        return Facts(frozenset(self.reads), frozenset(self.writes), frozenset(self.calls), tuple(flags))

    # --- kinds of values ---------------------------------------------------------
    def kind_of(self, e):
        k = self.kinds.get(e, _MISSING)
        if k is _MISSING:
            k = self.kinds[e] = self._kind(e)
        return k

    def _kind(self, e):
        if isinstance(e, ast.Name):
            return "self" if e.id == self.me else self.taint.get(e.id)
        if isinstance(e, ast.Attribute):
            root, parts = _chain(e)
            if root == self.me and parts:
                return self.chain_kind(parts)
            base = self.kind_of(e.value)
            return "unknown" if base == "self" else _taken(base)
        if isinstance(e, ast.Subscript):
            base = self.kind_of(e.value)
            return "unknown" if base == "self" else _taken(base)
        if isinstance(e, ast.Call):
            f = e.func
            if isinstance(f, ast.Attribute):
                base = self.kind_of(f.value)
                if base == "self" or _RANK.get(base, 0) >= _RANK["unknown"]:
                    return "unknown"  # what a method of the object, or of a value taken from it, gives
            callee = self.callee(f)
            args = list(e.args) + [kw.value for kw in e.keywords]
            if any(_RANK.get(self.kind_of(a), 0) >= _RANK["unknown"] or self.kind_of(a) == "self" for a in args):
                return None if callee in _SCALAR_CALLS else "unknown"
            return None
        if isinstance(e, ast.BoolOp):
            return _max(self.kind_of(v) for v in e.values)
        if isinstance(e, ast.IfExp):
            return _max((self.kind_of(e.body), self.kind_of(e.orelse)))
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return "unknown" if any(_RANK.get(self.kind_of(x), 0) >= _RANK["unknown"] for x in e.elts) else None
        if isinstance(e, ast.Dict):
            items = [x for x in list(e.keys) + list(e.values) if x is not None]
            return "unknown" if any(_RANK.get(self.kind_of(x), 0) >= _RANK["unknown"] for x in items) else None
        if isinstance(e, (ast.NamedExpr, ast.Starred)):
            return self.kind_of(e.value)
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return "unknown" if _RANK.get(self.kind_of(e.elt), 0) >= _RANK["unknown"] else None
        if isinstance(e, ast.DictComp):
            parts = (self.kind_of(e.key), self.kind_of(e.value))
            return "unknown" if any(_RANK.get(k, 0) >= _RANK["unknown"] for k in parts) else None
        return None  # arithmetic, a comparison, a constant, a string: a new value

    def chain_kind(self, parts):
        kind, path, info, rest, via = _resolve(self.cls, parts)
        if kind == "field":
            base = _field_value_kind(getattr(info, "type", None))
        elif kind in ("slot", "collection"):
            base = "component"
        elif kind in ("property", "clock"):
            base = "scalar"
        elif kind == "constant":
            base = "scalar" if _immutable_value(info) else "container"
        elif kind == "neutral":
            base = None
        else:
            base = "unknown"
        for _ in rest:
            base = _taken(base)
        return base

    def callee(self, f):
        """the object a call names, through the function's globals and the builtins, or None"""
        root, parts = _chain(f) if isinstance(f, ast.Attribute) else (getattr(f, "id", None), [])
        if root is None or root == self.me or root in self.local_names or root in self.outer_names:
            return None
        obj = self.scope.get(root, getattr(builtins, root, None))
        for part in parts:
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    def pure_call(self, call) -> bool:
        """the call is known not to change its arguments"""
        callee = self.callee(call.func)
        if callee is None or any(kw.arg == "out" for kw in call.keywords):
            return False
        if callee is print and any(kw.arg == "file" for kw in call.keywords):
            return False  # print(..., file=x) writes into x
        try:
            if callee in _NUMPY_INPLACE:
                return False
        except TypeError:  # (an unhashable callee)
            return False
        # a higher-order call runs a callable we hand it (map, sorted key=, np.apply_along_axis):
        # pure only when every such callable is itself known pure (a lambda or local is not)
        if self._applies_callable(callee):
            if not all(self._arg_is_pure_callable(a) for a in self._callable_args(call, callee)):
                return False
        try:
            if callee in _PURE_BUILTINS:
                return True
        except TypeError:
            return False
        if isinstance(callee, np.ufunc):
            return len(call.args) <= callee.nin  # (an output given by position is written)
        owner = getattr(callee, "__self__", None)
        if owner is math or (getattr(callee, "__module__", None) or "") == "math":
            return True
        is_ufunc_method = isinstance(owner, np.ufunc)
        if is_ufunc_method and getattr(callee, "__name__", "") == "at":
            return False  # ufunc.at writes in place
        mod = getattr(callee, "__module__", None) or ""
        if is_ufunc_method or mod == "numpy" or mod.startswith("numpy."):
            return not self._writes_out(call, callee)
        return False

    def _applies_callable(self, callee) -> bool:
        """`callee` runs a callable argument we give it"""
        try:
            if callee in (map, filter, sorted, min, max):
                return True
        except TypeError:
            return False
        mod = getattr(callee, "__module__", "") or ""
        return (mod == "numpy" or mod.startswith("numpy.")) and getattr(callee, "__name__", "") in (
            "apply_along_axis", "apply_over_axes", "vectorize", "frompyfunc", "piecewise"
        )

    def _callable_args(self, call, callee) -> list:
        """the argument expressions of `call` that `callee` will invoke as callables"""
        try:
            if callee in (map, filter):
                return call.args[:1]
            if callee in (sorted, min, max):
                return [kw.value for kw in call.keywords if kw.arg == "key"]
        except TypeError:
            return []
        name = getattr(callee, "__name__", "")
        if name == "piecewise":
            return call.args[2:3]
        return call.args[:1]  # apply_along_axis / apply_over_axes / vectorize / frompyfunc

    def _arg_is_pure_callable(self, arg) -> bool:
        if isinstance(arg, ast.Lambda):
            return False  # a lambda body we would have to follow: treated as not pure
        if not isinstance(arg, (ast.Name, ast.Attribute)):
            return False
        callee = self.callee(arg)
        if callee is None:
            return False
        try:
            if callee in _PURE_BUILTINS:
                return True
        except TypeError:
            return False
        mod = getattr(callee, "__module__", None) or ""
        return mod in ("math", "builtins") or mod == "numpy" or mod.startswith("numpy.")

    def _writes_out(self, call, callee) -> bool:
        """a numpy call writes a taken value through its `out`: given by position (a signature says
        where, else a taken array after a non-array positional is taken as the output buffer)"""
        try:
            params = list(inspect.signature(callee).parameters)
        except (ValueError, TypeError):
            params = None
        if params is not None and "out" in params:
            return len(call.args) > params.index("out")
        seen_other = False
        for a in call.args:
            taken = self.kind_of(a) == "self" or _RANK.get(self.kind_of(a), 0) >= _RANK["unknown"]
            if taken and seen_other:
                return True
            if not taken:
                seen_other = True
        return False

    # --- bindings ------------------------------------------------------------
    def bind_all(self):
        changed = True
        while changed:
            changed = False
            self.kinds.clear()
            for n in ast.walk(self.node):
                if isinstance(n, ast.Assign):
                    for target in n.targets:
                        changed = self.bind(target, n.value) or changed
                elif isinstance(n, ast.AnnAssign) and n.value is not None:
                    changed = self.bind(n.target, n.value) or changed
                # (an augmented assignment keeps what its name held: `total += v` holds a number
                # still; `lst += [1]` on a name bound to a field's list changes that list: `uses`)
                elif isinstance(n, ast.NamedExpr):
                    changed = self.bind(n.target, n.value) or changed
                elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                    changed = self.bind_kind(n.target, self.element_kind(n.iter)) or changed
                elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                    changed = self.bind(n.optional_vars, n.context_expr) or changed
                elif type(n).__name__ == "Match":  # (3.10+): names a pattern binds hold items of the subject
                    k = _taken(self.kind_of(n.subject))
                    for m in ast.walk(n):
                        name = getattr(m, "name", None) if type(m).__name__ in ("MatchAs", "MatchStar") else None
                        rest = getattr(m, "rest", None) if type(m).__name__ == "MatchMapping" else None
                        for nm in (name, rest):
                            if nm and _RANK.get(k, 0) > _RANK.get(self.taint.get(nm), 0):
                                self.taint[nm] = k
                                changed = True

    def bind(self, target, value) -> bool:
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) and len(
            target.elts
        ) == len(value.elts) and not any(isinstance(x, ast.Starred) for x in target.elts + value.elts):
            changed = False
            for t, v in zip(target.elts, value.elts):
                changed = self.bind(t, v) or changed
            return changed
        k = self.kind_of(value)
        if k == "self":
            return False  # (the object itself bound to a name: `name` flags it)
        if isinstance(target, ast.Name) and isinstance(value, ast.Attribute) and value in self.field_nodes_of(value):
            self.origin.setdefault(target.id, self.field_path(value))
        if isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            k = _taken(k) if not isinstance(target, ast.Starred) else k
        return self.bind_kind(target, k)

    def field_nodes_of(self, value):
        """`value` (a chain from the object) as a set when it is a field's value (no rest)"""
        root, parts = _chain(value)
        if root != self.me or not parts:
            return ()
        kind, path, info, rest, via = _resolve(self.cls, parts)
        return (value,) if kind == "field" and not rest else ()

    def field_path(self, value) -> str:
        return ".".join(_resolve(self.cls, _chain(value)[1])[1])

    def bind_kind(self, target, k) -> bool:
        if k is None or k == "self":
            return False
        changed = False
        for m in ast.walk(target):
            if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                if _RANK.get(k, 0) > _RANK.get(self.taint.get(m.id), 0):
                    self.taint[m.id] = k
                    changed = True
        return changed

    def element_kind(self, it):
        """the kind of what a loop over `it` binds"""
        if isinstance(it, (ast.Tuple, ast.List, ast.Set)):
            return _max(self.kind_of(e) for e in it.elts)  # the elements themselves
        if isinstance(it, ast.Call):
            f = it.func
            if isinstance(f, ast.Attribute) and f.attr in ("values", "items", "keys"):
                base = self.kind_of(f.value)
                if _RANK.get(base, 0) >= _RANK["unknown"]:
                    return "component" if base == "component" else "unknown"
            callee = self.callee(f)
            if callee in (enumerate, zip, reversed, sorted, iter, list, tuple, set, filter, map):
                found = _max(self.element_kind(a) for a in it.args)
                return "unknown" if found == "scalar" else found
        k = self.kind_of(it)
        if k == "component":
            return "component"  # the members of a collection
        return "unknown" if _RANK.get(k, 0) >= _RANK["unknown"] else None

    # --- the passes ------------------------------------------------------------
    def closures(self):
        for n in ast.walk(self.node):
            if n is not self.node and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                if any(isinstance(m, ast.Name) and m.id == self.me for m in ast.walk(n)):
                    what = "lambda" if isinstance(n, ast.Lambda) else f"{type(n).__name__} {n.name}"
                    self.flag("closure", n, f"a nested {what} uses {self.me}")

    def attribute(self, n):
        """an outermost chain from the object: what it names is read or written, and the value
        there is checked where it is used"""
        parts = _chain(n)[1]
        kind, path, info, rest, via = _resolve(self.cls, parts)
        dotted = ".".join(path)
        prefix = n
        for _ in rest:
            prefix = prefix.value  # the node whose chain is `path`
        ctx = prefix.ctx if prefix is n else ast.Load()
        p = self.parent.get(prefix)
        called = isinstance(p, ast.Call) and p.func is prefix
        here = f"{self.me}.{'.'.join(path)}"
        on_self = len(path) == 1
        value = None  # the kind of the value at `path` when it is used (then checked where it is)

        if kind == "computed":
            self.flag("computed", prefix, f"{here}: the object's storage or class")
            return
        if kind == "field":
            ftype = getattr(info, "type", None)
            if isinstance(ctx, ast.Store):
                self.writes.add(dotted)
                if isinstance(p, ast.AugAssign):
                    self.reads.add(dotted)
                return
            if isinstance(ctx, ast.Del):
                self.flag("in-place", prefix, f"del {here}")
                return
            if called:
                self.flag("unknown-call", prefix, f"{here}() calls the value the field {dotted} holds")
                return
            self.reads.add(dotted)
            self.field_nodes.add(prefix)
            value = _field_value_kind(ftype)
            if value == "component":
                self.flag("alias", prefix, f"{here}: a component held in a field, not a slot")
                return
            if value == "opaque" and rest:
                self.flag("alias", prefix, f"{here}.{'.'.join(rest)}: an attribute of a value held in a field of unknown type")
                return
        elif kind in ("slot", "collection"):
            if kind == "collection" and rest:
                self.flag("iteration", prefix, f"{here}.{'.'.join(rest)} reaches the members of a collection")
                return
            if isinstance(ctx, ast.Store):
                self.writes.add(dotted)
                return
            if isinstance(ctx, ast.Del):
                self.flag("in-place", prefix, f"del {here}")
                return
            if called:
                self.flag("unknown-call", prefix, f"{here}() calls a component")
                return
            self.reads.add(dotted)  # what is held there (its structure)
            value = "component"
            if isinstance(info, type):
                self.node_class[prefix] = info
        elif kind == "property":
            if isinstance(ctx, (ast.Store, ast.Del)):
                self.flag("unknown-call", prefix, f"{here} = ...: the property's setter runs")
                return
            if called:
                self.flag("unknown-call", prefix, f"{here}() calls the value of a property")
                return
            self.reads.add(dotted)
            value = "scalar"
        elif kind in ("getter", "plain"):
            if not on_self:
                self.flag("slot-call", prefix, f"{here}: a plain property of a held component")
                return
            if isinstance(ctx, (ast.Store, ast.Del)):
                self.flag("unknown-call", prefix, f"{here} = ...: the property's setter runs")
                return
            self.calls.add(path[0])
            value = "unknown"  # what it gives (followed where it is used)
        elif kind == "method":
            if not on_self:
                self.flag("slot-call", prefix, f"{here}(): a method of a held component")
            elif called:
                self.calls.add(path[0])  # (what it gives is checked as the call's value)
            else:
                self.flag("escape", prefix, f"{here}, a bound method, is handed on")
            return
        elif kind == "classmethod":
            if called:
                self.flag("unknown-call", prefix, f"{here}(): a classmethod (class state), not followed")
            else:
                self.flag("escape", prefix, f"{here}, a bound classmethod, is handed on")
            return
        elif kind == "subclass-code":
            self.flag("slot-call", prefix, f"{here}: a method or plain property only a subclass of the slot's class has")
            return
        elif kind == "clock":
            if isinstance(ctx, ast.Load) and not called:
                self.reads.add(dotted)  # a read of the time axis
                value = "scalar"
            else:
                self.flag("unknown-call", prefix, f"{here}: the clock is set by the problem, not the model")
                return
        elif kind == "engine":
            last = path[-1]
            if last == "mark_changed":
                self.flag("in-place", prefix, f"{here}(): state kept outside fields")
            elif last in _VERBS:
                self.flag("unknown-call", prefix, f"{here}(...) runs a problem: what it reads and writes is that problem's")
            else:
                self.flag("unknown-call", prefix, f"{here}: an engforge method or property")
            return
        elif kind == "unknown":
            self.flag("unknown-call", prefix, f"{here}: not a plain function (a decorated or cached helper?)")
            return
        elif kind == "constant":
            if isinstance(ctx, (ast.Store, ast.Del)):
                self.flag("in-place", prefix, f"writes {here}: a class attribute shadowed on the object, state kept outside fields")
                return
            state = info is None or not _immutable_value(info) or _annotated(self.cls, path[-1])
            if state:
                what = "a class held as a class attribute" if isinstance(info, type) else "a class attribute that is state kept outside fields"
                self.flag("in-place", prefix, f"reads {here}: {what}")
                return
            if len(path) > 1:
                self.reads.add(".".join(path[:-1]))  # which component the slot holds decides the constant
            value = "scalar"
        elif kind == "instance":
            if not on_self:
                verb = "writes" if isinstance(ctx, (ast.Store, ast.Del)) else "reads"
                self.flag("in-place", prefix, f"{verb} {here}: no field of what the slot holds (state kept outside fields)")
            else:
                verb = "writes" if isinstance(ctx, (ast.Store, ast.Del)) else "reads"
                self.flag("in-place", prefix, f"{verb} {here}: state kept outside fields")
            return
        elif kind == "declaration":
            if called or rest:
                self.flag("unknown-call", prefix, f"{here}: a declaration's own attributes")
            return
        else:  # static, neutral: nothing of the model
            if kind == "static" and called:
                pass  # (what it gives is checked as the call's value)
            return
        if value is not None:
            self.use(prefix, value)  # where the value at `path` goes
            m = prefix
            while m is not n:  # and every value read further off it
                m = self.parent[m]
                self.use(m, self.kind_of(m))

    def _protocol_dunders(self, e, p):
        """the dunder methods a component runs when it is the value `e` in the context `p`, or None
        when `p` is not a protocol that runs the component's own code"""
        if isinstance(p, ast.BinOp):
            return _BINOP_DUNDERS
        if isinstance(p, ast.UnaryOp):
            return ("__neg__", "__pos__", "__invert__", "__abs__")
        if isinstance(p, ast.Compare) and not all(isinstance(op, (ast.Is, ast.IsNot)) for op in p.ops):
            return ("__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__", "__contains__")
        if (isinstance(p, (ast.If, ast.While, ast.Assert)) and getattr(p, "test", None) is e) or (
            isinstance(p, ast.IfExp) and p.test is e
        ) or isinstance(p, ast.BoolOp):
            return ("__bool__", "__len__")
        if isinstance(p, ast.withitem) and p.context_expr is e:
            return ("__enter__", "__exit__")
        if isinstance(p, (ast.For, ast.AsyncFor, ast.comprehension)) and p.iter is e:
            return ("__iter__", "__getitem__")
        return None

    def captured(self):
        """a nested function or lambda that captures a value taken from the object (not just `self`,
        which `closures` covers): it may change that value where the rule cannot follow"""
        for n in ast.walk(self.node):
            if n is self.node or not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            inner = {a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs}
            if n.args.vararg:
                inner.add(n.args.vararg.arg)
            if n.args.kwarg:
                inner.add(n.args.kwarg.arg)
            for m in ast.walk(n):
                if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                    inner.add(m.id)
            for m in ast.walk(n):
                if (
                    isinstance(m, ast.Name)
                    and isinstance(m.ctx, ast.Load)
                    and m.id not in inner
                    and _RANK.get(self.taint.get(m.id), 0) >= _RANK["unknown"]
                ):
                    what = "lambda" if isinstance(n, ast.Lambda) else f"{type(n).__name__} {n.name}"
                    self.flag("closure", n, f"a nested {what} captures {m.id}, a value taken from {self.me}")
                    break

    def name(self, n):
        if n.id == "super" and isinstance(self.parent.get(n), ast.Call):
            self.flag("super", n, "super()")
            return
        if n.id == self.me and isinstance(n.ctx, (ast.Store, ast.Del)):
            self.flag("escape", n, f"the object's name {self.me} is rebound; what follows is not {self.me}")
            return
        if n.id != self.me or not isinstance(n.ctx, ast.Load):
            return
        p = self.parent.get(n)
        if isinstance(p, ast.Attribute) and p.value is n:
            return  # a chain rooted here: `attribute`
        if isinstance(p, ast.Compare) and all(isinstance(op, (ast.Is, ast.IsNot)) for op in p.ops):
            return  # an identity test (`self is None`): nothing it holds
        if isinstance(p, ast.Call) and isinstance(p.func, ast.Name):
            fid = p.func.id
            if fid in ("setattr", "delattr") and len(p.args) >= 2 and p.args[0] is n and isinstance(
                p.args[1], ast.Constant
            ) and isinstance(p.args[1].value, str) and p.args[1].value.isidentifier():
                self._const_write(n, fid, p.args[1].value)
                return
            if fid in _COMPUTED and (not p.args or p.args[0] is n):
                self.flag("computed", n, f"{fid}({self.me}, ...)")
                return
            if fid in ("isinstance", "issubclass", "id") and p.args and p.args[0] is n:
                return  # what class it is, or its identity: nothing it holds
            if fid == "type" and p.args and p.args[0] is n:
                self.flag("computed", n, f"type({self.me})")
                return
            if fid == "super":
                self.flag("super", n, f"super(..., {self.me})")
                return
        self.flag("escape", n, f"{self.me} itself is handed on")

    def _const_write(self, n, fid, attr):
        """``setattr(self, "const", ...)`` / ``delattr`` with a literal name: a write of that path,
        or in-place when the name is not a field or slot"""
        kind, path, info, rest, via = _resolve(self.cls, [attr])
        dotted = ".".join(path)
        if kind in ("field", "slot", "collection"):
            self.writes.add(dotted)
        else:
            self.flag("in-place", n, f"{fid}({self.me}, {attr!r}, ...): {kind} is not a field")

    def uses(self):
        """every value taken from the object that is not a chain from it (a local name holding
        one, an item of it, what a call gives) checked where it is used"""
        for n in ast.walk(self.node):
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                if _RANK.get(self.taint.get(n.target.id), 0) >= _RANK["unknown"]:
                    self.flag("in-place", n, f"{n.target.id} op= ...: {n.target.id} holds a value taken from {self.me}, changed in place")
                continue
            if not isinstance(n, ast.expr) or n in self.inner or n in self.outermost:
                continue
            if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript, ast.Starred)) and isinstance(
                getattr(n, "ctx", None), (ast.Store, ast.Del)
            ):
                continue  # a target: what is written into is checked through its value
            if isinstance(n, ast.Name) and n.id == self.me:
                continue
            k = self.kind_of(n)
            if _RANK.get(k, 0) >= _RANK["scalar"]:
                self.use(n, k)

    def use(self, e, k):
        """the value `e`, of kind `k`, where it is used (its parent)"""
        if k is None:
            return
        p = self.parent.get(e)
        if isinstance(p, ast.Call) and p.func is e:
            if isinstance(e, ast.Attribute):
                return  # a method call: judged where the attribute was read off its value
            if _RANK.get(k, 0) >= _RANK["unknown"]:
                self.flag("unknown-call", p, f"{self.text(e)}(...): a value taken from {self.me} is called")
            return  # (a scalar made into a call target changes nothing)
        if isinstance(p, ast.Subscript) and p.value is e:
            if isinstance(p.ctx, (ast.Store, ast.Del)):
                self.flag("in-place", p, f"{self.text(p)}: changes a value held by {self.me} in place")
            elif k == "component" and _defines(self.node_class.get(e), ("__getitem__", "__class_getitem__")):
                self.flag("slot-call", p, f"{self.text(p)}: the component's __getitem__ runs")
            return  # (an item read: a value of its own)
        if isinstance(p, ast.AugAssign):
            if p.target is e and _RANK.get(k, 0) >= _RANK["unknown"]:
                self.flag("in-place", p, f"{self.text(e)} op= ...: may change a value held by {self.me} in place")
            return  # (the value side: a new value made from it, as an operator's)
        if k == "scalar":
            # the annotation says a number or string (immutable), but a store or a mutator through
            # the value says the annotation is wrong: a float-typed field holding an array
            if isinstance(p, ast.Attribute) and p.value is e:
                gp = self.parent.get(p)
                if isinstance(p.ctx, (ast.Store, ast.Del)):
                    self.flag("in-place", p, f"{self.text(p)}: written through {self.me}'s value, which its type says cannot change")
                elif isinstance(gp, ast.Call) and gp.func is p and p.attr in _MUTATORS:
                    self.flag("in-place", gp, f"{self.text(p)}(): changes {self.me}'s value, which its type says cannot change")
            return  # a number or a string: whatever else it is used for changes nothing
        if k == "component":
            dunders = self._protocol_dunders(e, p)
            if dunders is not None and _defines(self.node_class.get(e), dunders):
                self.flag("slot-call", p, f"{self.text(e)} in a {type(p).__name__}: the component's own code runs")
                return
        if isinstance(p, ast.Attribute) and p.value is e:
            gp = self.parent.get(p)
            if isinstance(p.ctx, (ast.Store, ast.Del)):
                code = "alias" if k == "component" else "in-place"
                self.flag(code, p, f"{self.text(p)}: written through a value taken from {self.me}")
            elif isinstance(gp, ast.Call) and gp.func is p:
                if p.attr in _MUTATORS:
                    self.flag("in-place", gp, f"{self.text(p)}(): changes a value held by {self.me}")
                elif k == "component":
                    self.flag("slot-call", gp, f"{self.text(p)}(): a method of a component")
                elif p.attr not in _PURE_METHODS:
                    self.flag("unknown-call", gp, f"{self.text(p)}(): a method that may change the value")
            elif p.attr in _MUTATORS:
                self.flag("in-place", p, f"{self.text(p)}: a mutating method of a value held by {self.me}, taken and handed on")
            elif k == "component":
                self.flag("alias", p, f"{self.text(p)}: a component reached through a value, not a path")
            elif e in self.field_nodes:
                pass  # an attribute of the value a field holds: a read of the field (recorded)
            elif isinstance(e, ast.Name) and e.id in self.origin and e.id in self.single:
                self.reads.add(self.origin[e.id])  # (a name bound once, straight to that field)
            else:
                self.flag("alias", p, f"{self.text(p)}: an attribute of a value taken from {self.me}")
            return
        if isinstance(e, ast.Starred) or (isinstance(p, ast.Starred) and isinstance(self.parent.get(p), ast.Call)):
            # unpacked into a call (f(*self.t)): the elements are passed, not the container, so a
            # container is only read; a component handed out this way still escapes
            if k == "component":
                self.flag("escape", self.parent.get(p) or p, f"{self.text(e)}: unpacked into a call, handing a component out")
            return
        if isinstance(p, ast.keyword):
            p = self.parent.get(p)
            if not isinstance(p, ast.Call):
                return
        if isinstance(p, ast.Call) and e is not p.func:
            callee = self.callee(p.func)
            if k == "component":
                try:
                    if callee in _STRUCTURE:
                        return
                except TypeError:
                    pass
                self.flag("escape", p, f"{self.text(e)}, a component, is handed to {self.text(p.func)}()")
            elif not self.pure_call(p):
                self.flag("in-place", p, f"{self.text(e)} is handed to {self.text(p.func)}(), which may change it")
            return
        if isinstance(p, (ast.Compare, ast.BinOp, ast.UnaryOp, ast.FormattedValue, ast.JoinedStr)):
            return  # compared, or a new value made from it
        if isinstance(p, (ast.If, ast.While, ast.Assert)) and p.test is e:
            return
        if isinstance(p, ast.IfExp) and p.test is e:
            return
        if isinstance(p, (ast.BoolOp, ast.IfExp, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.NamedExpr,
                          ast.Starred, ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp,
                          ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.Expr)):
            return  # it flows on: the enclosing value is checked where that is used
        if isinstance(p, (ast.Assign, ast.AnnAssign, ast.withitem, ast.For, ast.AsyncFor, ast.comprehension)):
            return  # bound or looped over: the names carry it
        if isinstance(p, (ast.Subscript, ast.Slice, ast.Index if hasattr(ast, "Index") else ast.Slice)):
            return  # used as an index
        if isinstance(p, (ast.Raise, ast.keyword)):
            return
        self.flag("escape", p, f"{self.text(e)}: a value taken from {self.me}, used where its effect is not known")

    def reflective(self):
        """``eval`` / ``exec`` / ``locals`` / ``globals`` / ``vars`` reach the object and its state
        by name, so the rule cannot follow what they read or write (flagged whatever the arguments:
        the object may be named in a string)"""
        for n in ast.walk(self.node):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in _REFLECT
                and n.func.id not in self.local_names
                and n.func.id not in self.outer_names
                and self.scope.get(n.func.id, getattr(builtins, n.func.id, None)) is getattr(builtins, n.func.id, None)
            ):
                self.flag("computed", n, f"{n.func.id}(...): reaches the object and its state by name")

    def globals_changed(self):
        """a global, or a closure's variable, changed in place: state outside the model"""
        for n in ast.walk(self.node):
            if isinstance(n, (ast.Global, ast.Nonlocal)):
                self.flag("in-place", n, f"{type(n).__name__.lower()} {', '.join(n.names)}: state outside the model")
                continue
            target = None
            if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
                target = n
            elif isinstance(n, ast.AugAssign):
                target = n.target
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS:
                target = n.func.value
            if target is None:
                continue
            root = _root_name(target)
            if root in self.memo_params:
                self.flag("in-place", n, f"{self.text(n)}: a mutable default argument ({root}) kept across calls")
                continue
            if root is None or root == self.me or root in self.local_names:
                continue
            if root in self.outer_names or root in self.scope or hasattr(builtins, root):
                self.flag("in-place", n, f"{self.text(n)}: changes state outside the model ({root})")


# --- a class: its getters and procedures, with what they call folded in ----------
#TODO: - investigate inspection definition as part of a networkx graph that can be added
def inspect_class(cls) -> dict:
    """``{name: (kind, Facts)}`` for every getter (``system_property``, cached) and procedure of
    `cls`: each function's own facts with the facts of the methods, plain properties and cached
    getters of the object it calls folded in, so a function is covered (no flags) only when it and
    everything it calls is; the functions of a cycle of calls share their facts. The engine's own
    getters (System.converged, run_id: what the problem did, not the model) are left out."""
    from engforge.attr_solver import PROCEDURE_ATTR

    sch = _graph().schema(cls)
    roots = {}
    for name, desc in sch.properties.items():
        fget = getattr(desc, "fget", None)
        if fget is not None and _engine_function(fget):
            continue
        roots[name] = ("getter", fget)
    for name in sch.procedures:
        fn = next(
            (k.__dict__[name] for k in cls.__mro__ if hasattr(k.__dict__.get(name), PROCEDURE_ATTR)), None
        )
        if fn is None or _engine_function(fn):
            continue
        roots[name] = ("procedure", fn)

    own = {}  # name -> its own Facts (a helper as much as a getter or a procedure)

    def read(name, fn):
        if fn is None:
            return Facts(frozenset(), frozenset(), frozenset(), (Flag("no-source", None, 0, f"{name} has no function to read"),))
        return inspect_function(fn, cls)

    todo = list(roots.items())
    while todo:
        name, (kind, fn) = todo.pop()
        if name in own:
            continue
        own[name] = read(name, fn)
        for callee in own[name].calls:
            if callee not in own:
                k, info = _classify(cls, callee)
                target = getattr(info, "fget", None) if k in ("getter", "plain") else info
                todo.append((callee, ("helper", target)))
    calls = nx.DiGraph()
    calls.add_nodes_from(own)
    for name, facts in own.items():
        calls.add_edges_from((name, c) for c in facts.calls if c in own)
    cycles = nx.condensation(calls)
    folded = {}  # the condensed node -> (reads, writes, [(member, flag)])
    for scc in reversed(list(nx.topological_sort(cycles))):
        members = sorted(cycles.nodes[scc]["members"])
        reads, writes, flags = set(), set(), []
        for member in members:
            reads |= own[member].reads
            writes |= own[member].writes
            flags += [(member, f) for f in own[member].flags]
        for succ in cycles.successors(scc):
            r, w, fl = folded[succ]
            reads |= r
            writes |= w
            flags += fl
        folded[scc] = (reads, writes, flags)
    of = cycles.graph["mapping"]
    out = {}
    for name, (kind, fn) in roots.items():
        reads, writes, flags = folded[of[name]]
        notes = []
        for member, f in flags:
            notes.append(f if member == name else f._replace(detail=f"via {member}: {f.detail}"))
        notes = sorted(set(notes), key=lambda f: (f.line, f.code, f.detail))
        out[name] = (kind, Facts(frozenset(reads), frozenset(writes), own[name].calls, tuple(notes)))
    return out


_MODULE_STATE = weakref.WeakKeyDictionary()  # class -> {function name: the module state it reads}
_PLAIN_GLOBALS = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)


def _plain_global(value) -> bool:
    """a module-level value no write of the model can change under a reader: a module, a function
    (numpy's ufuncs and dispatchers too), a class, an immutable value, an enum member, a frozen
    dataclass of plain values"""
    if isinstance(value, _PLAIN_GLOBALS) or _immutable_value(value) or isinstance(value, enum.Enum):
        return True
    if dataclasses.is_dataclass(value) and value.__dataclass_params__.frozen:
        return all(_plain_global(getattr(value, f.name, None)) for f in dataclasses.fields(value))
    return callable(value) and not isinstance(value, np.vectorize) and (
        isinstance(value, np.ufunc) or type(value).__module__.split(".")[0] == "numpy"
    )


#: builtins that look a module's namespace up by name: a read through them is a read of its state
_LOOKUPS = frozenset(("globals", "vars", "locals", "eval", "exec", "__import__"))


def _state_of_value(value, name, seen, scope, owner=None) -> list:
    """what a value a function reaches (named `name`) reads or is of a module's state: a function's
    own module state (a helper, a static or class method, the function a numpy vectorize or a
    partial wraps: followed where it is the reader's module's own, a library's being code), the
    object a bound method belongs to, or the value itself where it is not plain. `owner`: the class
    a class method was read off (its ``cls``)."""
    if isinstance(value, (types.ModuleType, type)):
        return []  # (an attribute read off it is followed where it is read)
    if isinstance(value, staticmethod):
        value = value.__func__
    elif isinstance(value, classmethod):
        value = value.__func__
    out = []
    while isinstance(value, functools.partial):
        for held in (*value.args, *value.keywords.values()):
            out += _state_of_value(held, f"{name}'s argument", seen, scope)
        value = value.func
    if isinstance(value, np.vectorize):
        value = value.pyfunc
    if any(value is f for f in _LOOKUP_FUNCTIONS):
        return out + [f"{name}()"]  # (a namespace looked up by name: `globals()["TABLE"]`)
    if isinstance(value, types.FunctionType):
        if value.__globals__ is scope:
            out += _module_state_of(value, seen, owner)
        return out
    if isinstance(value, (types.MethodType, types.BuiltinMethodType)):
        bound = getattr(value, "__self__", None)
        if bound is not None and not isinstance(bound, (types.ModuleType, type)) and not _plain_global(bound):
            out.append(name)  # (a method of a table or an object: `TABLE.get`)
        func = getattr(value, "__func__", None)
        if isinstance(func, types.FunctionType) and func.__globals__ is scope:
            out += _module_state_of(func, seen, bound if isinstance(bound, type) else None)
        return out
    return out if _plain_global(value) else out + [name]


_LOOKUP_FUNCTIONS = tuple(getattr(builtins, n) for n in _LOOKUPS) + (
    importlib.import_module,  # (a module named at run time: `import_module(__name__).TABLE`)
    sys._getframe,  # (a frame's namespaces: `sys._getframe(0).f_globals["TABLE"]`)
)


def _module_state_of(fn, seen=None, owner=None) -> list:
    """the module-level values `fn` reads that can change outside the model (a table, a registry, an
    object): a global name, an attribute of a module or class it names (a class method's ``cls``
    names its class, `owner`), or of a module it imports, holding anything but a module, a
    function, a class or a plain value; a namespace looked up by name (``globals()``, ``vars``);
    what its closure cells and default arguments hold; through the functions nested in it, and the
    helpers, static and class methods and vectorized functions it reaches, too"""
    import dis

    seen = set() if seen is None else seen
    if id(fn) in seen:
        return []
    seen.add(id(fn))
    found = []
    code = getattr(fn, "__code__", None)
    scope = getattr(fn, "__globals__", None) or {}
    for cell, name in zip(getattr(fn, "__closure__", None) or (), getattr(code, "co_freevars", ())):
        try:
            found += _state_of_value(cell.cell_contents, name, seen, scope)
        except ValueError:  # (an empty cell)
            pass
    for value in getattr(fn, "__defaults__", None) or ():
        found += _state_of_value(value, f"{getattr(fn, '__name__', 'a function')}'s default", seen, scope)
    for name, value in (getattr(fn, "__kwdefaults__", None) or {}).items():
        found += _state_of_value(value, name, seen, scope)
    first = code.co_varnames[0] if owner is not None and code is not None and code.co_argcount else None
    codes = [code]
    while codes:
        code = codes.pop()
        if code is None:
            continue
        codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
        held = None  # (the module or class a global names, its name): an attribute read off it follows
        imported, local = None, {}  # (a module an import inside the function binds to a local name)
        prev = pending = None  # (`getattr(Holder, "TABLE")`: the getattr, then the holder)
        for ins in dis.get_instructions(code):
            op, before, prev = ins.opname, prev, ins
            if pending is not None and op == "LOAD_CONST" and isinstance(ins.argval, str):
                if isinstance(pending, tuple):  # (the attribute a getattr names by a constant)
                    raw = inspect.getattr_static(pending[0], ins.argval, _MISSING)
                    if raw is not _MISSING:
                        found += _state_of_value(raw, f"{pending[1]}.{ins.argval}", seen, scope)
                pending = held = None
                continue
            if op in ("LOAD_GLOBAL", "LOAD_NAME"):
                name = ins.argval
                value = scope.get(name, _MISSING) if name in scope else getattr(builtins, name, _MISSING)
                pending = (
                    "getattr" if value is getattr else
                    (value, name) if pending == "getattr" and isinstance(value, (types.ModuleType, type))
                    else None
                )
                held = None
                if value is _MISSING:
                    continue
                if isinstance(value, (types.ModuleType, type)):
                    held = (value, name)
                found += _state_of_value(value, name, seen, scope)
                continue
            pending = None
            if op.startswith("LOAD_FAST") or op == "LOAD_DEREF":
                name = ins.argval
                outer = name == first and (code is fn.__code__ or name in code.co_freevars)
                held = (owner, owner.__name__) if outer else local.get(name)
            elif held is not None and op in ("LOAD_ATTR", "LOAD_METHOD"):
                name = f"{held[1]}.{ins.argval}"
                raw = inspect.getattr_static(held[0], ins.argval, _MISSING)
                cls_of = held[0] if isinstance(raw, classmethod) and isinstance(held[0], type) else None
                held = None
                if raw is _MISSING:
                    continue
                if isinstance(raw, (types.ModuleType, type)):
                    held = (raw, name)  # (a chain: `holder.sub.TABLE`)
                found += _state_of_value(raw, name, seen, scope, cls_of)
            elif op == "IMPORT_NAME":
                # (with no names imported from it, `import a.b` binds the package `a`)
                listed = before is not None and before.opname == "LOAD_CONST" and before.argval
                imported = sys.modules.get(ins.argval if listed else ins.argval.split(".")[0])
                held = None
            elif op == "IMPORT_FROM" and imported is not None:
                name = f"{imported.__name__}.{ins.argval}"
                value = inspect.getattr_static(imported, ins.argval, _MISSING)
                imported = value if isinstance(value, types.ModuleType) else None
                if value is not _MISSING:
                    found += _state_of_value(value, name, seen, scope)
            elif op in ("STORE_FAST", "STORE_DEREF") and imported is not None:
                local[ins.argval] = (imported, ins.argval)
                imported = held = None
            else:
                held = None
    return sorted(set(found))


def module_state(cls, name) -> tuple:
    """the module-level values the getter or procedure `name` of `cls` reads that can change outside
    the model, through the methods and plain properties of its object it calls: a read the problem
    map does not see (the change hook sees no write of them). Empty where there is none."""
    table = _MODULE_STATE.get(cls)
    if table is None:
        table = _MODULE_STATE[cls] = {}
    found = table.get(name)
    if found is None:
        table[name] = ()  # (a cycle of calls: counted once)
        out = set()
        kind, info = _classify(cls, name)
        fn = getattr(info, "fget", None) if kind in ("getter", "plain", "property") else info
        if isinstance(fn, staticmethod):
            fn = fn.__func__
        seen = set()
        while isinstance(fn, functools.partial):  # (a getter made by functools.partial)
            for held in (*fn.args, *fn.keywords.values()):
                out.update(_state_of_value(held, f"{name}'s argument", seen, {}))
            fn = fn.func
        calls = ()
        if isinstance(fn, types.FunctionType):
            out.update(_module_state_of(fn, seen))
            try:  # (a decorator's wrapper: the function it wraps, in its own module)
                inner = inspect.unwrap(fn)
            except ValueError:
                inner = fn
            if inner is not fn and isinstance(inner, types.FunctionType):
                out.update(_module_state_of(inner, seen))
            facts = _graph().inspection(cls).get(name)
            calls = facts[1].calls if facts else inspect_function(fn, cls).calls
        for callee in calls:
            out.update(module_state(cls, callee))
        found = table[name] = tuple(sorted(out))
    return found


def stated(cls, name, kind):
    """``(reads, writes)`` the author stated for the getter or procedure `name` of `cls`
    (``reads=`` / ``writes=``), each a tuple of paths or None"""
    from engforge.attr_solver import PROCEDURE_IO_ATTR

    if kind == "getter":
        desc = _graph().schema(cls).properties.get(name)
        return getattr(desc, "reads", None), None
    for klass in cls.__mro__:
        fn = klass.__dict__.get(name)
        if fn is not None and callable(fn):
            io = getattr(fn, PROCEDURE_IO_ATTR, None)
            return io if io is not None else (None, None)
    return None, None


def decorator_for(kind) -> str:
    """the decorator that states what a flagged function of `kind` touches"""
    if kind == "getter":
        return "@system_property(reads=[...])"
    return "@Solver.procedure(reads=[...], writes=[...])"


def alert(cls, inspected):
    """one MapWarning listing the flagged functions of `cls` nobody stated (``reads=`` /
    ``writes=``), each with its reasons, where, and the decorator that resolves it. Returns the
    lines (empty when there is nothing to say)."""
    lines = []
    for name, (kind, facts) in inspected.items():
        if not facts.flags:
            continue
        reads, writes = stated(cls, name, kind)
        if reads is not None or writes is not None:
            continue  # specified: the statement completes it (and is checked against the run)
        first = facts.flags[0]
        where = f"{first.file}:{first.line}" if first.file else "?"
        codes = ", ".join(dict.fromkeys(f.code for f in facts.flags))
        lines.append(
            f"{cls.__name__}.{name} ({kind}): {codes} at {where}: {first.detail} -> state it with "
            f"{decorator_for(kind)}"
        )
    if lines:
        warnings.warn(
            f"the problem map cannot follow {len(lines)} function(s) of {cls.__name__} (each is "
            "assumed to read everything it can reach until stated):\n  " + "\n  ".join(lines),
            MapWarning,
            stacklevel=3,
        )
    return lines
