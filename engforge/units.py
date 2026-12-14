"""Units of the physical basis: read a unit string, combine units, compare two units.

A unit is a product of symbols raised to integer powers: ``"kg*m/s^2"``, ``"W/(m*K)"``,
``"USD/yr"``. Symbols are opaque names (``m``, ``degC``, ``USD``), so a currency or a count works
like a metre. Two units are the same when their products are equal once the coherent SI derived
units are written out (``N``, ``Pa``, ``J``, ``W``, ``Hz``). A prefixed symbol is its own symbol:
``mm`` is not ``m``, and nothing converts between units.
"""

import re

__all__ = ["Unit", "parse", "same", "DIMENSIONLESS"]

_TOKEN = re.compile(r"\s*(?:(\*\*|[*/^()])|(-?\d+)|([^\s*/^()+\-]+))")


class Unit:
    """an immutable product of symbol powers"""

    __slots__ = ("powers",)

    def __init__(self, powers=()):
        acc = {}
        for sym, p in powers:
            acc[sym] = acc.get(sym, 0) + p
        self.powers = tuple(sorted((s, p) for s, p in acc.items() if p))

    def __mul__(self, other):
        return Unit(self.powers + parse(other).powers)

    def __truediv__(self, other):
        return Unit(self.powers + tuple((s, -p) for s, p in parse(other).powers))

    def __pow__(self, n):
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError(f"a unit is raised to an integer power, got {n!r}")
        return Unit(tuple((s, p * n) for s, p in self.powers))

    def __eq__(self, other):
        return isinstance(other, Unit) and self.powers == other.powers

    def __hash__(self):
        return hash(self.powers)

    def __repr__(self):
        return f"Unit({str(self)!r})"

    def __str__(self):
        if not self.powers:
            return "1"
        num = [s if p == 1 else f"{s}^{p}" for s, p in self.powers if p > 0]
        den = [s if p == -1 else f"{s}^{-p}" for s, p in self.powers if p < 0]
        top = "*".join(num) or "1"
        if not den:
            return top
        return f"{top}/{den[0]}" if len(den) == 1 else f"{top}/({'*'.join(den)})"

    def expanded(self) -> "Unit":
        """this unit with the SI derived units written out in base units"""
        out = []
        for s, p in self.powers:
            base = _DERIVED.get(s)
            out.extend(((bs, bp * p) for bs, bp in base.powers) if base else ((s, p),))
        return Unit(out)


DIMENSIONLESS = Unit()


def parse(text) -> Unit:
    """the unit `text` names (a `Unit` is returned as it is)"""
    if isinstance(text, Unit):
        return text
    if not isinstance(text, str):
        raise TypeError(f"a unit is a string such as 'm/s', got {text!r}")
    tokens = _tokenize(text)
    i, unit = _expr(tokens, 0, text)
    if i != len(tokens):
        raise ValueError(f"cannot read the unit {text!r}")
    return unit


def same(a, b) -> bool:
    """whether `a` and `b` are the same unit (SI derived units written out)"""
    return parse(a).expanded() == parse(b).expanded()


def _tokenize(text):
    s = text.strip()
    if not s:
        raise ValueError("an empty unit: write '1' for a value without one")
    out, i = [], 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if m is None or m.end() == i:
            raise ValueError(f"cannot read the unit {text!r}")
        op, num, sym = m.groups()
        if op:
            out.append(("op", "^" if op == "**" else op))
        elif num:
            out.append(("num", int(num)))
        else:
            out.append(("sym", sym))
        i = m.end()
    return out


def _expr(toks, i, text):
    i, unit = _term(toks, i, text)
    while i < len(toks) and toks[i] in (("op", "*"), ("op", "/")):
        op = toks[i][1]
        i, other = _term(toks, i + 1, text)
        unit = unit * other if op == "*" else unit / other
    return i, unit


def _term(toks, i, text):
    i, unit = _factor(toks, i, text)
    if i < len(toks) and toks[i] == ("op", "^"):
        if i + 1 >= len(toks) or toks[i + 1][0] != "num":
            raise ValueError(f"cannot read the unit {text!r}: a power is an integer")
        unit = unit ** toks[i + 1][1]
        i += 2
    return i, unit


def _factor(toks, i, text):
    if i >= len(toks):
        raise ValueError(f"cannot read the unit {text!r}: it ends early")
    kind, val = toks[i]
    if kind == "sym":
        return i + 1, Unit(((val, 1),))
    if kind == "num" and val == 1:
        return i + 1, DIMENSIONLESS
    if (kind, val) == ("op", "("):
        i, unit = _expr(toks, i + 1, text)
        if i >= len(toks) or toks[i] != ("op", ")"):
            raise ValueError(f"cannot read the unit {text!r}: a '(' is not closed")
        return i + 1, unit
    raise ValueError(f"cannot read the unit {text!r}")


_DERIVED = {
    "N": parse("kg*m/s^2"),
    "Pa": parse("kg/m/s^2"),
    "J": parse("kg*m^2/s^2"),
    "W": parse("kg*m^2/s^3"),
    "Hz": parse("1/s"),
}
