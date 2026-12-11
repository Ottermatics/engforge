"""Expressions: the values a problem combines, written in its definition strings.

Kevin (2026-12-04): "a pluggable strategy ... in our problem definition strings, ie
RSS(p1,p2,p3+p4,config.y)". An expression is a Python expression over a fixed grammar, parsed and
never run by Python:

- numbers, and paths: ``config.y`` names a field or a property of the problem's system (through
  its slots), read as the system is at the step;
- a child's values: ``runs.quality`` names the value ``quality`` that the problems named ``runs``
  recorded, the problems a problem runs at each of its steps (``pb.simulate(..., name="runs")``, or
  the problems the step code ``runs`` gives). A child's value is its end value, one per case (the
  case's last row); inside a row function it is the case's rows, with the times each case recorded
  them at;
- ``+ - * / **`` and unary ``-``, as numpy computes them (a negative number to a fractional power
  is nan, a division by zero inf); comparisons, ``&``, ``|`` and ``~`` make masks, and a mask in
  brackets selects: the rows of each case inside a row function (``INT(runs.dJ[runs.time >= 2])``),
  the cases outside one (``SUM(runs.x[runs.site.weight > 1])``);
- calls of registered functions, with keyword options given as numbers.

Functions are registered by what they reduce (`function`), so a user can add one:

- ``over="terms"``: every value given (numbers, the values of a child's cases) to one number:
  SUM MEAN RSS SS MAX MIN;
- ``over="rows"``: a child's rows to one value per case: INT (over time) LAST FIRST PEAK RMS AVG;
- ``over="each"``: each value: ABS SQRT EXP LOG.

Strategies make what a solver minimizes from a problem's declarations (`strategy`): WSUM, the
weighted sum of several objectives, a maximized one counted negative; SS, the objective of
equations with no objective, 1 + r**2 for each residual r.
"""

import ast
import functools
import operator
import re

import numpy as np

__all__ = [
    "ExpressionError",
    "Expression",
    "parse",
    "is_path",
    "split_top",
    "reference",
    "function",
    "strategy",
]


class ExpressionError(ValueError):
    """an expression that cannot be read (its grammar, a function not registered), or a value it
    cannot make (a child that recorded no such value, values that do not reduce to one)"""


class Function:
    """a registered expression function: `fn` and what it reduces (`over`). `runs`: a row function
    that is given the runs of adjacent rows a mask keeps (engforge's INT, AVG and RMS)"""

    __slots__ = ("name", "fn", "over", "runs")

    def __init__(self, name, fn, over, runs=False):
        self.name, self.fn, self.over, self.runs = name, fn, over, runs

    def __repr__(self):
        return f"<{self.over} function {self.name}>"


class _Registry(dict):
    """the functions by name: a change of it is seen by the expressions read after it"""

    def _changed(self):
        _parse_text.cache_clear()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._changed()

    def __delitem__(self, key):
        super().__delitem__(key)
        self._changed()

    def pop(self, *args):
        out = super().pop(*args)
        self._changed()
        return out

    def popitem(self):
        out = super().popitem()
        self._changed()
        return out

    def clear(self):
        super().clear()
        self._changed()

    def update(self, *args, **kw):
        super().update(*args, **kw)
        self._changed()

    def setdefault(self, key, default=None):
        out = super().setdefault(key, default)
        self._changed()
        return out


#: the expression functions, by name
FUNCTIONS = _Registry()
#: the strategies that make what a solver minimizes, by name
STRATEGIES = {}

_OVER = ("terms", "rows", "each")


def function(name: str, over: str = "terms"):
    """register a function the expressions can call (a decorator).

    - ``over="terms"``: ``fn(values)`` gets every value given, flat, as a float array, and returns
      one number;
    - ``over="rows"``: ``fn(values, times)`` gets one case's rows of a child's value (and the times
      they were recorded at, or None when the child is not a transient), and returns one number. A
      mask's rows are given as kept, one after the other (engforge's INT, AVG and RMS do not bridge
      the gaps a mask makes);
    - ``over="each"``: ``fn(values)`` applies to a number or an array, value by value.

    Keyword options in an expression (``CVAR(cost, alpha=0.9)``) are passed to `fn` as keywords.
    """
    return _register(name, over, False)


def _register(name, over, runs):
    if over not in _OVER:
        raise ValueError(f"over={over!r}: one of {_OVER}")
    if not (isinstance(name, str) and name.isidentifier()):
        raise ValueError(f"an expression function is named by an identifier, got {name!r}")

    def register(fn):
        FUNCTIONS[name] = Function(name, fn, over, runs)
        return fn

    return register


def strategy(name: str):
    """register a strategy (a decorator): what a solver minimizes, made from a problem's
    declarations (`WSUM`, `SS`)"""

    def register(fn):
        STRATEGIES[name] = fn
        return fn

    return register


# --- what an expression's values are ---------------------------------------------------------------
class Trace:
    """a child's value over its rows: for each case, the values in the order they were recorded,
    the times they were recorded at (None for a case that recorded no time), and, once a mask kept
    some of them, the positions of the kept rows among the case's rows (None: every row)"""

    __slots__ = ("cases", "times", "name", "kept")

    def __init__(self, cases, times, name, kept=None):
        self.cases, self.name = cases, name
        self.times = times if times is not None else [None] * len(cases)
        self.kept = kept if kept is not None else [None] * len(cases)

    def ends(self) -> np.ndarray:
        """the end value of each case: its last row"""
        if any(len(c) == 0 for c in self.cases):
            raise ExpressionError(f"a case of {self.name} recorded no row: it has no end value")
        return np.array([c[-1] for c in self.cases], dtype=float)

    def each(self, f) -> "Trace":
        return Trace([f(c) for c in self.cases], self.times, self.name, self.kept)

    def _matches(self, other) -> bool:
        if [len(c) for c in self.cases] != [len(c) for c in other.cases]:
            return False
        for mine, theirs in zip(self.times, other.times):
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.array_equal(mine, theirs):
                return False
        for mine, theirs in zip(self.kept, other.kept):
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.array_equal(mine, theirs):
                return False
        return True

    def with_cases(self, other, f) -> "Trace":
        """`f` of this trace's values and `other`'s, case by case: another trace of the same rows
        (as many, at the same times), a number, or one value per case"""
        if isinstance(other, Trace):
            if not other._matches(self):
                raise ExpressionError(
                    f"{self.name} and {other.name} have rows that do not match (cases of "
                    f"{[len(c) for c in self.cases]} and {[len(c) for c in other.cases]} rows, "
                    f"or rows at other times): their rows are combined only when they are the "
                    f"same rows"
                )
            return Trace(
                [f(a, b) for a, b in zip(self.cases, other.cases)], self.times, self.name, self.kept
            )
        if np.ndim(other) == 0:
            return Trace([f(a, other) for a in self.cases], self.times, self.name, self.kept)
        other = np.asarray(other)
        if other.shape != (len(self.cases),):
            raise ExpressionError(
                f"{self.name} has {len(self.cases)} cases, combined with {other.size} values"
            )
        return Trace([f(a, b) for a, b in zip(self.cases, other)], self.times, self.name, self.kept)

    def select(self, mask: "Trace") -> "Trace":
        """the rows the mask keeps, case by case (where they are among the case's rows kept too)"""
        if not isinstance(mask, Trace):
            raise ExpressionError(
                f"the rows of {self.name} are selected by a mask over its rows "
                f"({self.name}.time >= 2), not by one value per case"
            )
        if not mask._matches(self):
            raise ExpressionError(f"the mask has not the rows of {self.name}")
        cases, times, kept = [], [], []
        for c, t, k, m in zip(self.cases, self.times, self.kept, mask.cases):
            m = np.asarray(m, dtype=bool)
            cases.append(c[m])
            times.append(None if t is None else t[m])
            kept.append((np.arange(len(c)) if k is None else k)[m])
        return Trace(cases, times, self.name, kept)

    def runs(self, i) -> list:
        """``[(start, stop)]``: the runs of rows of case `i` that were next to each other"""
        n, k = len(self.cases[i]), self.kept[i]
        if k is None or n == 0:
            return [(0, n)] if n else []
        breaks = [j for j in range(1, n) if k[j] != k[j - 1] + 1]
        starts, stops = [0] + breaks, breaks + [n]
        return list(zip(starts, stops))


def _with(f, a, b):
    """`f` of two values: numbers and arrays as numpy combines them, a trace case by case"""
    if isinstance(a, Trace):
        return a.with_cases(b, f)
    if isinstance(b, Trace):
        return b.with_cases(a, lambda x, y: f(y, x))
    try:
        return f(a, b)
    except ValueError as error:  # arrays of different lengths: two children's cases
        raise ExpressionError(f"values that do not match: {error}") from None


def _each(f, a):
    return a.each(f) if isinstance(a, Trace) else f(a)


# --- the grammar ------------------------------------------------------------------------------------
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: np.logical_not}
_COMPARE = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}


def _path_of(node) -> str:
    """the dotted path of a name (``a.b.c``)"""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        raise ExpressionError(f"{ast.dump(node)} is not a path: a path is names joined by dots")
    parts.append(node.id)
    return ".".join(reversed(parts))


def _number(node):
    """the number a node writes (``2``, ``-1.5``), else None"""
    sign = 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        node = node.operand
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return sign * value
    return None


def _as_number(value):
    """a value of the system as numpy computes with it"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return np.float64(value)
    return value


class Expression:
    """a parsed expression: `paths` are what it reads (dotted names, in the order they appear),
    `functions` the functions it calls. `evaluate(read)` computes it, `read(path)` giving a
    number for a path of the system and a `Trace` for a child's value."""

    __slots__ = ("text", "paths", "functions", "_run")

    def __init__(self, text: str):
        self.text = text
        try:
            tree = ast.parse(text.strip(), mode="eval")
        except SyntaxError as error:
            hint = ""
            if re.search(r"\.\d", text):
                hint = " (a member's number, cells.0.T, is named only in a path by itself)"
            raise ExpressionError(f"{text!r} is not an expression: {error.msg}{hint}") from None
        paths, functions = [], set()
        self._run = self._build(tree.body, paths, functions)
        self.paths = tuple(dict.fromkeys(paths))
        self.functions = frozenset(functions)

    @classmethod
    def of_path(cls, path: str) -> "Expression":
        """the expression that is one path (its names may be a member's key: ``cells.0.T``)"""
        self = cls.__new__(cls)
        self.text, self.paths, self.functions = path, (path,), frozenset()

        def term(read, rows):
            value = _as_number(read(path))
            return value.ends() if isinstance(value, Trace) and not rows else value

        self._run = term
        return self

    @property
    def is_path(self) -> bool:
        """the whole expression is one path"""
        return not self.functions and self.paths == (self.text,)

    def __repr__(self):
        return f"Expression({self.text!r})"

    def evaluate(self, read):
        """the value: a number. A value per case that is not reduced is one number only when
        there is one case."""
        with np.errstate(all="ignore"):
            out = self._run(read, False)
        if isinstance(out, np.ndarray):
            if out.size != 1:
                raise ExpressionError(
                    f"{self.text!r} gives {out.size} values (one per case): reduce them to one "
                    f"(SUM, MEAN, MAX, MIN, RSS, SS)"
                )
            out = out.reshape(-1)[0]
        return out

    def _build(self, node, paths, functions):
        """the function ``run(read, rows)`` that computes `node`; `rows`: inside a row function,
        where a child's value is its rows"""
        if isinstance(node, ast.Constant):
            value = _number(node)
            if value is None:
                raise ExpressionError(f"{node.value!r}: an expression's constants are numbers")
            value = float(value)
            return lambda read, rows: value

        if isinstance(node, (ast.Name, ast.Attribute)):
            path = _path_of(node)
            paths.append(path)

            def term(read, rows):
                value = _as_number(read(path))
                if isinstance(value, Trace) and not rows:
                    return value.ends()
                return value

            return term

        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            f = _BINARY[type(node.op)]
            left = self._build(node.left, paths, functions)
            right = self._build(node.right, paths, functions)
            return lambda read, rows: _with(f, left(read, rows), right(read, rows))

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            f = _UNARY[type(node.op)]
            operand = self._build(node.operand, paths, functions)
            return lambda read, rows: _each(f, operand(read, rows))

        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            sides = [self._build(n, paths, functions) for n in [node.left] + node.comparators]
            ops = [_COMPARE[type(op)] for op in node.ops]

            def compare(read, rows):
                values = [side(read, rows) for side in sides]
                out = None
                for f, a, b in zip(ops, values, values[1:]):
                    one = _with(f, a, b)
                    out = one if out is None else _with(np.logical_and, out, one)
                return out

            return compare

        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                raise ExpressionError("brackets hold a mask (runs.x[runs.time >= 2]), not a slice")
            value = self._build(node.value, paths, functions)
            mask = self._build(node.slice, paths, functions)

            def select(read, rows):
                v, m = value(read, rows), mask(read, rows)
                if isinstance(v, Trace):
                    return v.select(m)
                if isinstance(m, Trace) or np.ndim(v) == 0:
                    raise ExpressionError(
                        "a mask selects a child's cases (one condition per case) or, inside a row "
                        "function, its rows"
                    )
                m = np.asarray(m, dtype=bool)
                if m.shape != np.shape(v):
                    raise ExpressionError(f"a mask of {m.size} values selects from {np.size(v)}")
                return np.asarray(v)[m]

            return select

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExpressionError("a call names a registered function: SUM(...), INT(...)")
            name = node.func.id
            fn = FUNCTIONS.get(name)
            if fn is None:
                raise ExpressionError(
                    f"{name} is not a function of the expressions ({', '.join(sorted(FUNCTIONS))}; "
                    f"engforge.expressions.function registers one)"
                )
            functions.add(name)
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise ExpressionError(f"{name}(*...): the values are given one by one")
            args = [self._build(a, paths, functions) for a in node.args]
            options = {}
            for kw in node.keywords:
                number = _number(kw.value) if kw.arg is not None else None
                if number is None:
                    raise ExpressionError(f"{name}: an option is a name given a number (alpha=0.9)")
                options[kw.arg] = number
            if not args:
                raise ExpressionError(f"{name}() is given no value")
            return self._call(fn, args, options)

        if isinstance(node, ast.BoolOp):
            raise ExpressionError("masks are joined with & and |, not and / or")
        raise ExpressionError(f"{type(node).__name__} is not part of an expression's grammar")

    @staticmethod
    def _call(fn, args, options):
        name, f = fn.name, fn.fn
        if fn.over == "terms":

            def terms(read, rows):
                values = [a(read, False) for a in args]
                flat = np.concatenate([np.atleast_1d(np.asarray(v, dtype=float)) for v in values])
                try:
                    return f(flat, **options)
                except ExpressionError as error:
                    raise ExpressionError(f"{name}: {error}") from None
                except (TypeError, ValueError) as error:
                    raise ExpressionError(f"{name}: {error}") from None

            return terms

        if fn.over == "rows":
            if len(args) != 1:
                raise ExpressionError(f"{name} reduces the rows of one child's value")
            (arg,) = args

            def over_rows(read, rows):
                trace = arg(read, True)
                if not isinstance(trace, Trace):
                    raise ExpressionError(
                        f"{name} reduces a child's rows: its value names no child (runs.x)"
                    )
                out = []
                for i, (values, t) in enumerate(zip(trace.cases, trace.times)):
                    values = np.asarray(values, dtype=float)
                    try:
                        if fn.runs:
                            out.append(f(values, t, trace.runs(i), **options))
                        else:
                            out.append(f(values, t, **options))
                    except (ExpressionError, TypeError, ValueError, IndexError) as error:
                        raise ExpressionError(f"{name} of {trace.name}: {error}") from None
                return np.array(out, dtype=float)

            return over_rows

        (arg,) = args if len(args) == 1 else (None,)
        if arg is None:
            raise ExpressionError(f"{name} applies to one value")

        def each(v):
            try:
                return f(v, **options)
            except (TypeError, ValueError) as error:
                raise ExpressionError(f"{name}: {error}") from None

        return lambda read, rows: _each(each, arg(read, rows))


_PATH = re.compile(r"[A-Za-z_]\w*(?:\.\w+)*")


def is_path(text) -> bool:
    """`text` is one path (``a.b.c``, ``cells.0.T``), not an expression"""
    return isinstance(text, str) and _PATH.fullmatch(text.strip()) is not None


def parse(text: str) -> Expression:
    """the expression `text` (ExpressionError when it cannot be read)"""
    if not isinstance(text, str):
        raise ExpressionError(f"an expression is a string, got {text!r}")
    return _parse_text(text)


@functools.lru_cache(maxsize=1024)
def _parse_text(text: str) -> Expression:
    if is_path(text):
        return Expression.of_path(text.strip())
    return Expression(text)


def reference(obj, text: str):
    """a Ref that computes the expression `text` on `obj` (a declaration's): each of its paths
    located from `obj` (a field or a property, through its slots: `graph.locate`). None while one
    of them goes through an empty slot; KeyError when one names nothing. The Ref's function keeps
    the references it reads (`refs`)."""
    from engforge.problem_graph import graph
    from engforge.system_reference import Ref

    expr = parse(text)
    refs = {}
    for path in expr.paths:
        ref = graph.locate(obj, path)
        if ref is None:
            return None
        refs[path] = ref

    def value(sys=None, prob=None):
        return expr.evaluate(lambda path: refs[path].value(refs[path].comp, prob))

    value.__name__ = expr.text
    value.refs = tuple(refs.values())
    return Ref(obj, value)


def split_top(text: str) -> list:
    """`text` split at its commas outside brackets: names given in one string (``"a,b"``) are
    several, an expression's own commas (``"RSS(a, b)"``) are not"""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


# --- the functions and strategies engforge registers ------------------------------------------------
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _of_some(name, f):
    """`f` of the values, refused for no value"""

    def reduce(values):
        if values.size == 0:
            raise ExpressionError(f"{name} of no value")
        return f(values)

    return reduce


function("SUM")(lambda values: np.sum(values))
function("MEAN")(_of_some("MEAN", np.mean))
function("RSS")(lambda values: np.sqrt(np.sum(np.square(values))))
function("SS")(lambda values: np.sum(np.square(values)))
function("MAX")(_of_some("MAX", np.max))
function("MIN")(_of_some("MIN", np.min))


def _integral_of(values, times, runs):
    """the integral over the runs of adjacent rows, and the time they span"""
    total = span = 0.0
    for start, stop in runs:
        if stop - start > 1:
            total = total + _trapezoid(values[start:stop], times[start:stop])
            span += float(times[stop - 1] - times[start])
    return total, span


@_register("INT", "rows", True)
def _integral(values, times, runs):
    """the integral over time (trapezoids between adjacent rows: not across a gap a mask makes)"""
    if times is None:
        raise ExpressionError("it integrates over time, and the child recorded no time")
    return _integral_of(values, times, runs)[0]


function("LAST", over="rows")(lambda values, times: values[-1])
function("FIRST", over="rows")(lambda values, times: values[0])
function("PEAK", over="rows")(lambda values, times: np.max(np.abs(values)))


@_register("AVG", "rows", True)
def _average(values, times, runs):
    """the time average over the adjacent rows (the mean of the rows when there is no time, or no
    two adjacent rows)"""
    if len(values) == 0:
        raise ExpressionError("no row to average")
    if times is not None:
        total, span = _integral_of(values, times, runs)
        if span > 0:
            return total / span
    return np.mean(values)


@_register("RMS", "rows", True)
def _rms(values, times, runs):
    """the root of the time average of the square (of the rows' mean square without time)"""
    if len(values) == 0:
        raise ExpressionError("no row to average")
    if times is not None:
        total, span = _integral_of(np.square(values), times, runs)
        if span > 0:
            return np.sqrt(total / span)
    return np.sqrt(np.mean(np.square(values)))


function("ABS", over="each")(np.abs)
function("SQRT", over="each")(np.sqrt)
function("EXP", over="each")(np.exp)
function("LOG", over="each")(np.log)


@strategy("WSUM")
def _weighted_sum(values, weights, maximized):
    """several objectives: the weighted sum of the minimized ones minus that of the maximized"""
    pos = [v * w for v, w, m in zip(values, weights, maximized) if not m]
    neg = [v * w for v, w, m in zip(values, weights, maximized) if m]
    if neg:
        return np.sum(np.array(pos)) - np.sum(np.array(neg))
    return np.sum(np.array(pos))


@strategy("SS")
def _residual_square(residual):
    """equations with no objective: each residual r gives 1 + r**2"""
    return 1 + residual**2
