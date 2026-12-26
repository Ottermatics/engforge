"""Limits: a value kept at or above a ``min``, at or below a ``max``.

A side is given where an unknown or a state is declared, and goes with it::

    size = Solver.declare_var("d", min=0.1, max="room")
    fill = Time.integrate("h", "dh", min=0.0, max="height")

on any value, with a tag of its own where it is there only when asked for::

    strong = Solver.limit("stress", max="allowable")
    small = Solver.limit("d", max=2.0, tag="small")

and at a call: ``vars={"d": {"min": 0.0}}``, ``Trace.rate(..., max=2.0)``.

It is a number; a path or an expression of the paths of what declares it (``"0.5*room"``); or a function
``(system, problem)`` of what declares it and the problem running. This module reads what a declaration is
given (`given`, `sides`: what cannot be one is refused where it is written), finds it on an object (`locate`)
and reads it there (`read`, `margin`). What a problem has of the limits its system declares:
`binding.has_side`; what it makes of them: `problem.compiled.limits_of`."""

import ast
import inspect
import math
import numbers
from types import MappingProxyType

from engforge.expressions import ExpressionError, is_path, parse, reference

#: the sides of a limit, in the order they are read
SIDES = ("min", "max")
#: what a side is, as a refusal says it
FORMS = "a number, a path or an expression of paths ('0.5*room'), or a function (system, problem)"


def _plain(value):
    """`value` as an int or a float where it is a number, else None"""
    if isinstance(value, numbers.Real) and not isinstance(value, bool) and type(value).__name__ != "bool_":
        return value if type(value) is int else float(value)
    return None


def _takes(fn) -> bool:
    """the function `fn` can be called with the system and the problem, by position"""
    try:
        inspect.signature(fn).bind(None, None)
    except TypeError:
        return False
    except ValueError:  # (its parameters cannot be read: a function of numpy's)
        pass
    return True


def as_declared(text):
    """how what `text` compares is declared (``a <= b``: ``Solver.limit('a', max='b')``), None where it
    is no such comparison"""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Compare):
        return None

    def shown(n):
        part = ast.get_source_segment(text.strip(), n)
        return part if _is_number(n) else repr(part)

    values, ops = [node.left, *node.comparators], [type(op) for op in node.ops]
    if ops == [ast.Eq]:
        return f"Solver.con_eq({shown(values[0])}, {shown(values[1])})"
    if all(op in (ast.Gt, ast.GtE) for op in ops):
        rising = values[::-1]
    elif all(op in (ast.Lt, ast.LtE) for op in ops):
        rising = values
    else:
        return None
    if len(rising) == 3:
        low, what, high = map(shown, rising)
        return f"Solver.limit({what}, min={low}, max={high})"
    if len(rising) != 2:
        return None
    what = values[1] if _is_number(values[0]) else values[0]
    side, other = ("max", rising[1]) if what is rising[0] else ("min", rising[0])
    return f"Solver.limit({shown(what)}, {side}={shown(other)})"


def _is_number(node) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant)


def refuse_comparison(text, at):
    """refuse a text whose value is true or false where a value is wanted (ValueError), naming how what it
    compares is declared. `at` says where it is given"""
    declared = as_declared(text)
    raise ValueError(
        f"{at}: {text!r} compares: its value is true or false, and a number is wanted"
        + (f". What it says is declared by {declared}" if declared else "")
    )


def given(value, at, name=None):
    """what a declaration is given to read, checked where it is written: a number as a plain one, a path or
    an expression as its text (one that reads nothing as its number), a function as it is. `at` names the
    declaration in a refusal and `name` what of it is given (``max``)"""
    shown = f"{at}: {name}={value!r}" if name else f"{at}: {value!r}"
    if isinstance(value, str):
        try:
            read = parse(value)
        except ExpressionError as error:
            raise ExpressionError(f"{shown}: {error}") from None
        if read.compares:
            refuse_comparison(value, shown)
        if not read.paths:
            return _plain(read.evaluate(lambda *path: None))
        return value
    number = _plain(value)
    if number is not None:
        return number
    of_a_property = getattr(getattr(value, "fget", None), "__name__", None)
    if of_a_property is not None:
        say = f"{name}={of_a_property!r}" if name else repr(of_a_property)
        raise TypeError(f"{shown}: a property is given by its name: {say}")
    if callable(value) and not isinstance(value, type):
        if not _takes(value):
            raise TypeError(
                f"{shown}: a function is called with (system, problem), what declares it and the problem "
                f"running, and this one takes {inspect.signature(value)}"
            )
        return value
    raise TypeError(f"{shown} is not {FORMS}")


def sides(at, **values) -> MappingProxyType:
    """the sides `values` gives (``min=``, ``max=``; None: none), read-only, each as `given` reads it: an
    infinite one on its open side is none. `at` names what they are given to in a refusal"""
    out = {}
    for side in SIDES:
        value = values.get(side)
        if value is None:
            continue
        value = given(value, at, side)
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value) or (value > 0) == (side == "min"):
                raise ValueError(f"{at}: {side}={value!r}: no number is at or {'above' if side == 'min' else 'below'} it")
            continue
        out[side] = value
    low, high = out.get("min"), out.get("max")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low > high:
        raise ValueError(f"{at}: nothing is between min {low!r} and max {high!r}")
    return MappingProxyType(out)


def locate(obj, value):
    """what `value` (as `given` reads it) names on `obj`, what declares it: a number as it is, else the
    reference that reads it (`system_reference.Ref`), None while a path of it goes through an empty slot;
    KeyError where one names nothing"""
    from engforge.problem.graph import graph

    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and not is_path(value):
        return reference(obj, value)
    return graph.locate(obj, value)


def read(located, problem):
    """the value now of what `locate` gave, in the problem `problem`"""
    if isinstance(located, (int, float)):
        return located
    return located.value(located.comp, problem)


def margin(what, side, limit):
    """the function (system, problem) that gives how far `what` is inside its limit on `side`, below zero
    where it is past it (`what` and `limit`: as `locate` gives them)"""
    if side == "min":
        return lambda system, problem: read(what, problem) - read(limit, problem)
    return lambda system, problem: read(limit, problem) - read(what, problem)


def shown(value) -> str:
    """a side, or what is limited, as a drawing writes it: ``f(x)`` for a function"""
    return "f(x)" if callable(value) else f"{value:g}" if isinstance(value, (int, float)) else str(value)
