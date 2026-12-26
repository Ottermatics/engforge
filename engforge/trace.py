"""Values given over time to a march (`simulate`). A `Trace` is given where an input value is given (a
keyword of the verb, a key of ``inputs=``), by a number field's name or path; a list of them is several
points of the input matrix, as a list of values is. It is a source of the field's value at the march's
clock, in one of three forms:

- a table, ``Trace.input(times, values)``: interpolated linearly inside its times and held at its end
  values outside them; ``step=True`` holds each value until the next time. The march's stepper stops
  at each of its times inside the march, so a step never spans a corner or a jump;
- a function of the clock, ``Trace.input(lambda t: ...)``, or of the clock and the system,
  ``Trace.input(lambda t, system: ...)``: told apart by its positional parameters, one or two;
- an expression of the expression language over the system's paths (``"0.2*pump.flow + 0.1*time"``),
  ``time`` being the clock, read as ``obj=`` reads one.

What the point that gives it declares for its run (`declare`, called by the build:
`compiled._named_at_call`): ``Trace.input`` is a signal of the pre phase writing the field from the
Trace (the signal `Signal.define` makes); ``Trace.rate`` an integrator of the field at the Trace's rate
(the integrator `Time.integrate` makes), which holds it within ``min=`` and ``max=`` (`engforge.limits`)."""

import inspect
from types import MappingProxyType

import numpy as np

from engforge.expressions import ExpressionError, parse
from engforge.limits import locate, sides
from engforge.problem.options import IllegalArgument

#: the forms, as a refusal names them
FORMS = (
    "Trace.{kind}(times, values) (a table), Trace.{kind}(lambda t: ...) (a function of the clock), "
    "Trace.{kind}(lambda t, system: ...) (a function of the clock and the system) or "
    "Trace.{kind}('<expression>') (an expression over the system's paths, time being the clock)"
)

_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


class Trace:
    """a value given over time to a march: `input` (the field's value at each time) or `rate` (the rate
    the field marches by), from a table, a function or an expression (see the module). Made by
    `Trace.input` and `Trace.rate`; it holds its own copy of a table, which it does not change."""

    __slots__ = ("kind", "times", "values", "step", "fn", "takes_system", "expression", "limits")

    def __init__(
        self, kind, times=None, values=None, step=False, fn=None, takes_system=False, expression=None,
        limits=MappingProxyType({}),
    ):
        self.kind = kind
        self.times, self.values, self.step = times, values, step
        self.fn, self.takes_system = fn, takes_system
        self.expression = expression
        self.limits = limits

    @classmethod
    def input(cls, given, values=None, *, step=False) -> "Trace":
        """the field's value at each time of the march: a table ``(times, values)`` (``step=True``:
        each value held until the next time), a function ``(t)`` or ``(t, system)``, or an
        expression"""
        return cls._made("input", given, values, step)

    @classmethod
    def rate(cls, given, values=None, *, step=False, min=None, max=None) -> "Trace":
        """the rate the field marches by (the field is a state of the march, from its value as the
        march starts): a table, a function ``(t)`` or ``(t, system)``, or an expression. ``min=`` and
        ``max=`` hold the field within them, each a number, a path or an expression over the system's
        paths, or a function ``(system, problem)`` (`engforge.limits`)"""
        made = cls._made("rate", given, values, step)
        try:
            made.limits = sides(f"Trace.rate({given!r})", min=min, max=max)
        except (TypeError, ValueError) as error:
            raise IllegalArgument(str(error)) from None
        return made

    @classmethod
    def _made(cls, kind, given, values, step):
        if not isinstance(step, (bool, np.bool_)):
            raise IllegalArgument(f"Trace.{kind}(..., step={step!r}): step is True or False")
        if values is not None:
            if isinstance(given, str) or callable(given):
                raise IllegalArgument(
                    f"Trace.{kind}({given!r}, {values!r}): values go with a table's times; a function "
                    f"or an expression is given alone: {FORMS.format(kind=kind)}"
                )
            times, values = _table(kind, given, values)
            return cls(kind, times=times, values=values, step=bool(step))
        if step:
            raise IllegalArgument(
                f"Trace.{kind}({given!r}, step=True): step is a table's (each value held until the "
                f"next time): Trace.{kind}(times, values, step=True)"
            )
        if isinstance(given, str):
            try:
                expression = parse(given)
            except ExpressionError as error:
                raise IllegalArgument(f"Trace.{kind}({given!r}): {error}") from None
            return cls(kind, expression=expression)
        if callable(given):
            return cls(kind, fn=given, takes_system=_takes_system(kind, given))
        raise IllegalArgument(f"Trace.{kind}({given!r}): a Trace is {FORMS.format(kind=kind)}")

    def __repr__(self):
        if self.times is not None:
            return f"Trace.{self.kind}({len(self.times)} times{', step' if self.step else ''})"
        if self.expression is not None:
            return f"Trace.{self.kind}({self.expression.text!r})"
        return f"Trace.{self.kind}({getattr(self.fn, '__name__', self.fn)!r})"

    def stops(self, start, end) -> list:
        """the table's times inside ``(start, end)``: where the march's steppers end"""
        if self.times is None:
            return []
        gap = 1e-12 * max(1.0, abs(start), abs(end))
        return [float(t) for t in self.times if start + gap < t < end - gap]

    def source(self, run, key):
        """this Trace as a source on the run's system, given to its field `key`: the function a
        ``Ref`` on the system calls (``source(system, problem)``, both unused), giving the value at
        the clock the system reads (``system.time``). A table's is interpolated; a step table's, in a
        march between its steps (a rate evaluation), is the value held from where the march's stepper
        started (`Scope._segment`): a step that ends on one of its times reads the value before it,
        a stepper that starts there the value after it. A function's is called with the clock (and
        the system). An expression's is read as ``obj=`` reads one (`compiled._expression_ref`), and
        the function keeps the references it reads (`refs`). It keeps this Trace (`trace`)."""
        from engforge.problem.compiled import _expression_ref

        sesh = run.root
        system = sesh.system
        name = f"{key}=Trace.{self.kind}"
        refs = None
        if self.expression is not None:
            read = _expression_ref(sesh, name, self.expression).key
            at, refs = read, read.refs
        elif self.times is not None:
            times, values, last = self.times, self.values, len(self.values) - 1
            if self.step:

                def at():
                    t = system.time
                    if sesh._clocked and not sesh._at_step and sesh._segment is not None:
                        t = sesh._segment
                    i = int(np.searchsorted(times, t, side="right")) - 1
                    return values[min(max(i, 0), last)]

            else:
                at = lambda: np.interp(system.time, times, values)
        elif self.takes_system:
            fn = self.fn
            at = lambda: fn(system.time, system)
        else:
            fn = self.fn
            at = lambda: fn(system.time)

        def source(sys=None, prob=None):
            out = at()
            try:
                return float(out)
            except (TypeError, ValueError):
                raise IllegalArgument(
                    f"{key}={self!r} gave {out!r} at t={system.time}: a Trace gives one number"
                ) from None

        source.__name__ = name
        source.trace = self
        if refs is not None:
            source.refs = refs
        return source

    def declare(self, run, key) -> tuple:
        """``(its name in the problem, the declaration's instance)``: this Trace given to the field
        `key` (a path from the run's system) as a declaration of the run. A `Trace.input` is a signal
        of the pre phase (`Signal.define`, untagged: in every problem) on the system, writing the
        field from this Trace (`source`), named ``<key>=Trace.input``. A `Trace.rate` is an
        integrator (`Time.integrate`) of the field on the object holding it, at this Trace's rate and
        within its limits (their paths start from the run's system), named in the problem by the field's
        path (as an integrator of that object names its state), its declaration ``<key>=Trace.rate``.
        Refused where the field is reached through an empty slot."""
        from engforge.attr_dynamics import IntegratorInstance, Time
        from engforge.attr_signals import Signal, SignalInstance
        from engforge.problem.graph import graph

        system = run.root.system
        field = graph.locate(system, key)
        if field is None:
            raise IllegalArgument(
                f"{key}={self!r}: {key} goes through an empty slot of {type(system).__name__}: a Trace "
                f"is given to a number field the system holds"
            )
        source = self.source(run, key)
        if self.kind == "input":
            decl = Signal.define(key, source)
            decl.name = f"{key}=Trace.input"
            return decl.name, SignalInstance(decl, system)
        for side, value in self.limits.items():
            try:
                locate(system, value)
            except KeyError as error:
                raise IllegalArgument(f"{key}={self!r}: {side} {value!r}: {error.args[0]}") from None
        decl = Time.integrate(field.key, source, **self.limits)
        decl.name = f"{key}=Trace.rate"
        inst = IntegratorInstance(decl, field.comp)
        inst.limits_of = system
        return key, inst


def _table(kind, times, values):
    """a table's times and values as read-only arrays of numbers, refused unless they are one number
    each, as many times as values, the times increasing"""
    try:
        t = np.array(times, dtype=float)
        v = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise IllegalArgument(
            f"Trace.{kind}(times, values): a table's times and values are numbers, got {times!r} and "
            f"{values!r}"
        ) from None
    if t.ndim != 1 or v.ndim != 1 or not len(t):
        raise IllegalArgument(
            f"Trace.{kind}(times, values): a table is one list of times and one of values, a value "
            f"each"
        )
    if len(t) != len(v):
        raise IllegalArgument(
            f"Trace.{kind}(times, values): {len(t)} times and {len(v)} values; a table gives one value "
            f"at each time"
        )
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        raise IllegalArgument(
            f"Trace.{kind}(times, values): a table's times and values are finite numbers"
        )
    if np.any(np.diff(t) <= 0):
        raise IllegalArgument(
            f"Trace.{kind}(times, values): the times are increasing, each after the one before: "
            f"{t.tolist()}"
        )
    t.setflags(write=False)
    v.setflags(write=False)
    return t, v


def _takes_system(kind, fn) -> bool:
    """whether the function `fn` takes ``(t, system)`` (two positional parameters) rather than
    ``(t)`` (one); refused otherwise, naming the two forms"""
    forms = f"Trace.{kind}(lambda t: ...) or Trace.{kind}(lambda t, system: ...)"
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):  # (no signature: a numpy function of one value is of the clock)
        if getattr(fn, "nin", None) == 1:
            return False
        raise IllegalArgument(
            f"Trace.{kind}({fn!r}): its parameters cannot be read; give {forms}"
        ) from None
    positional = [p for p in params if p.kind in _POSITIONAL]
    optional = lambda p: p.kind is p.KEYWORD_ONLY and p.default is not p.empty  # (with a default)
    left = [p for p in params if p.kind not in _POSITIONAL and not optional(p)]
    if left or len(positional) not in (1, 2) or any(p.default is not p.empty for p in positional):
        said = ", ".join(str(p) for p in params)
        raise IllegalArgument(
            f"Trace.{kind}: a function takes (t), the clock, or (t, system), the clock and the system: "
            f"{forms}; this one takes ({said})"
        )
    return len(positional) == 2


def split_point(point: dict) -> tuple:
    """``(values, traces)``: an input point's values, and its Traces by key"""
    values = {k: v for k, v in point.items() if not isinstance(v, Trace)}
    traces = {k: v for k, v in point.items() if isinstance(v, Trace)}
    return values, traces


def check_given(system, verb, inputs: dict, rows=()):
    """the Traces a problem is built with (its input matrix `inputs`, its rows of inputs `rows`): only
    `simulate` takes one, and each is given to a number field. Refused naming the fix."""
    from engforge.inputs import is_group_key, split_group_key

    found = []
    for key, value in inputs.items():
        if is_group_key(key):
            names = split_group_key(key)
            for row in value if isinstance(value, list) else [value]:
                if isinstance(row, (list, tuple)):
                    found += [(n, v) for n, v in zip(names, row) if isinstance(v, Trace)]
            continue
        for v in value if isinstance(value, (list, tuple, np.ndarray)) else [value]:
            if isinstance(v, Trace):
                found.append((key, v))
    for row in rows or ():
        found += [(k, v) for k, v in row.items() if isinstance(v, Trace)]
    for key, given in found:
        if verb != "simulate":
            raise IllegalArgument(
                f"{key}={given!r}: a Trace gives a value over time to a march: system.simulate(..., "
                f"{key}=Trace...); {verb} takes values"
            )
        if not _number_field(system, key):
            raise IllegalArgument(
                f"{key}={given!r}: a Trace is given to a number field (an int or float field) of "
                f"{type(system).__name__} or of a component it holds; {key} is none"
            )


def _number_field(system, path) -> bool:
    """`path` names an int or float field of `system` or of what it holds"""
    from engforge.problem.graph import graph

    if "." not in path:
        return path in type(system).numeric_fields()
    found = system._input_path(path)
    if isinstance(found, tuple):
        obj, name = found
        fields = getattr(type(obj), "numeric_fields", None)
        return fields is not None and name in fields()
    if found is None:  # (through an empty slot: what the classes say)
        named = graph.resolve(type(system), path)
        kind = getattr(named, "kind", None)
        return kind == "field" and getattr(named.attr, "type", None) in (int, float)
    return False
