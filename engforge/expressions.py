"""Expressions: the values a problem combines, written in its definition strings (``obj=``, ``zeros=``,
a declaration's). An expression is a Python expression over a fixed grammar, parsed and never run by
Python:

- numbers, and paths: ``config.y`` names a field or a property of the problem's system (through its
  slots), read as the system is at the step;
- a label's column: ``sims.q`` is the value ``q`` the runs labelled ``sims`` recorded (``name="sims"``
  on the verb that ran them), every row of each run, read from the record of the runs (the runs of the
  current step by default; `engforge.results.Record`). A label pattern has a ``*`` anywhere in it
  (``*sims*``, ``sims_*``, ``*``) and reads every label it matches;
- brackets select. Rows by position, in each run, as Python counts them (``sims.q[-1]`` its last row,
  ``sims.q[-10:]`` its last ten, ``sims.q[::2]`` every other one); rows by time (``sims.q[time=5:]``
  the rows from t = 5 to the end, both ends of a window in, ``-1`` as its end the run's end:
  ``sims.q[time=5:-1]``; ``sims.q[time=5]`` the row at 5); rows by a mask (``sims.q[sims.time >= 2]``:
  a run it keeps no row of drops out); runs by key, the step of a loop named by its problem
  (``sims.q[outer=-1]``, the last step of outer; ``[outer=3]``, ``[outer=-3:]``, both ends in;
  ``[inner=:]``, every step of inner), ``case=`` and ``nth=`` (its number among the runs of its label
  there). Keys and one position or mask share a
  bracket: ``sims.q[-1, outer=-2]``;
- ``+ - * / **`` and unary ``-``, as numpy computes them (a negative number to a fractional power is
  nan, a division by zero inf); comparisons, ``&``, ``|`` and ``~`` make masks;
- calls of registered functions, with keyword options given as numbers. A function has one name
  whatever its case (``sum`` is ``SUM``).

The reduction. A reducer (``over="terms"``: SUM MEAN MAX MIN RSS SS) with no ``by=`` reduces everything
it is given to one number: every selected row of every run of each column, with the numbers and
segmented values given beside them, pooled, as pandas reduces a column (``MEAN(sims.q)`` is the mean of
every row of every run). A run reducer (``over="rows"``: INT, the integral over time) reduces each run's
selected rows along that run's own time and adds the values: an integral never crosses from one run into
the next. ``by=`` segments: the reducer gives one value per distinct value of what it names, ``run``
(each run), ``label``, ``nth``, ``case``, a loop the runs ran inside (by its steps), ``time`` (rows
grouped by their time), a value the runs record (``by=site.g``: rows grouped by that value), or several
(``by=(label, time)``): a segmented value. An enclosing reducer reduces a segmented value's values with
whatever else it is given (``MEAN(MEAN(sims.q[time=5:-1], by=run))``: the mean of the run means;
``MAX(MEAN(sims.q, by=run))``: the largest run mean), or, with a ``by=`` of its own, regroups them by
names they carry. A segmented value with a number acts on each value; two act value by value where they
have the same names and segments; a column with one, each row with the value of its segment. A reducer or
INT with no ``by=`` given rows of several runs, several rows in one of them, warns (`MultiValuedWarning`),
naming each run's end value (``sims.q[-1]``) and ``by=run``; so does a ``by=`` value that changes within
a run. ``over="each"`` (ABS SQRT EXP LOG) applies value by value. AVG, RMS, PEAK, LAST and FIRST are no
functions: each is refused, naming the spelling of what it would read (``AVG(x)`` is ``MEAN(x)``;
``PEAK(x)`` is ``MAX(ABS(x))``; ``RMS(x)`` is ``SQRT(MEAN(x**2))``; ``LAST(x)`` is ``x[-1]``,
``FIRST(x)`` is ``x[0]``). An expression's value is one number: a column of one run with one row is that
row, a segmented value of one segment that value; anything more is refused, naming the end value
(``sims.q[-1]``) and the reducers.

Strategies make what a solver minimizes from a problem's declarations (`strategy`): WSUM, the weighted
sum of several objectives, a maximized one counted negative; SS, the objective of equations with no
objective, 1 + r**2 for each residual r.
"""

import ast
import functools
import operator
import re
import sys
import warnings

import numpy as np

__all__ = [
    "ExpressionError",
    "MultiValuedWarning",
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
    cannot make (a label that recorded no such value, values that do not reduce to one)"""


class MultiValuedWarning(UserWarning):
    """a reducer with no ``by=`` pooled rows of several runs, several rows in one of them, into one value;
    or a ``by=`` value changes within a run, splitting it. Given once per run of a problem and expression"""


#: the keyword a reducer is segmented by (``MEAN(sims.q, by=run)``)
BY = "by"


class Function:
    """a registered expression function: `fn` and what it reduces (`over`). `runs`: a run reducer that
    is given the runs of adjacent rows a mask keeps (engforge's INT)"""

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

    - ``over="terms"``: a reducer. ``fn(values)`` gets the values it reduces, flat, as a float array,
      and returns one number: every selected row of every run of the columns it is given, with the
      values given beside them; with ``by=``, those of each segment (one value per segment);
    - ``over="rows"``: a run reducer. ``fn(values, times)`` gets one run's selected rows of a column
      (and the times they were recorded at, or None for a run that records no time) and returns one
      number; over several runs its values add (an integral over each run's time adds up); with
      ``by=``, those of the runs' rows in each segment add;
    - ``over="each"``: ``fn(values)`` applies to a number or an array, value by value.

    Keyword options in an expression (``CVAR(cost, alpha=0.9)``) are passed to `fn` as keywords;
    ``by=`` (`BY`) is a reducer's segmentation, not an option of `fn`.
    """
    return _register(name, over, False)


def _register(name, over, runs):
    if over not in _OVER:
        raise ValueError(f"over={over!r}: one of {_OVER}")
    if not (isinstance(name, str) and name.isidentifier()):
        raise ValueError(f"an expression function is named by an identifier, got {name!r}")

    def register(fn):
        # one function per name, whatever its case (``sum`` is ``SUM``): kept under its upper case
        FUNCTIONS[name.upper()] = Function(name.upper(), fn, over, runs)
        return fn

    return register


def strategy(name: str):
    """register a strategy (a decorator): what a solver minimizes, made from a problem's
    declarations (`WSUM`, `SS`)"""

    def register(fn):
        STRATEGIES[name] = fn
        return fn

    return register


def _squared(arg):
    return f"{arg}**2" if _COLUMN_TEXT.fullmatch(arg) else f"({arg})**2"


def _row(arg, at):
    return f"{arg}[{at}]" if _COLUMN_TEXT.fullmatch(arg) else f"({arg})[{at}]"


#: a column written as a path with its brackets (``runs.q``, ``sims_*.q[time=5:]``)
_COLUMN_TEXT = re.compile(r"[A-Za-z_*][\w*]*(?:\.\w+)*(?:\[[^\[\]]*\])*")

#: names that are no functions, each with the spelling of what it would read
_NO_FUNCTION = {
    "AVG": lambda a: f"the mean is MEAN: MEAN({a})",
    "RMS": lambda a: f"the root mean square is SQRT(MEAN({_squared(a)}))",
    "PEAK": lambda a: f"the largest magnitude is MAX(ABS({a}))",
    "LAST": lambda a: f"the last row is a position: {_row(a, '-1')}",
    "FIRST": lambda a: f"the first row is a position: {_row(a, '0')}",
}


# --- what an expression's values are ---------------------------------------------------------------
class Trace:
    """a column of runs: for each run (one case of one call of a verb), its rows in the order they
    were recorded, the times they were recorded at (None for a run that records no time), once a
    selection kept some of them, the positions of the kept rows among the run's rows (None: every
    row; two kept rows are next to each other where their positions are), the label of each run
    (`whose`), the call each is a case of (`of`: equal for the cases of one call, the points of its
    input matrix), an identity per run (`ids`), the block of the record each run is (`blocks`: its keys
    and the other values it recorded, which ``by=`` segments by; None for a column not read from the
    record) and the positions of the selected rows among that block's rows (`at`: None, every row)"""

    __slots__ = ("cases", "times", "name", "kept", "whose", "of", "ids", "blocks", "at")

    def __init__(self, cases, times, name, kept=None, whose=None, of=None, ids=None, blocks=None, at=None):
        self.cases, self.name = cases, name
        self.times = times if times is not None else [None] * len(cases)
        self.kept = kept if kept is not None else [None] * len(cases)
        self.whose = whose if whose is not None else [name] * len(cases)
        self.of = of if of is not None else list(range(len(cases)))
        self.ids = tuple(ids) if ids is not None else tuple(range(len(cases)))
        self.blocks = blocks
        self.at = at if at is not None else [None] * len(cases)

    def counted(self) -> str:
        """its runs, counted as a message says them: ``2 runs of runs``, ``2 cases of runs (the
        points of its input matrix)``, ``3 cases of 2 runs of run_*``"""
        return _counted(len(self.cases), len(set(self.of)), self.name)

    def _like(self, cases, times=None, kept=None, at=None) -> "Trace":
        """a column of the same runs with other rows"""
        return Trace(
            cases, self.times if times is None else times, self.name, self.kept if kept is None else kept,
            self.whose, self.of, self.ids, self.blocks, self.at if at is None else at,
        )

    def _positions(self, i) -> np.ndarray:
        """the positions of run `i`'s selected rows among its block's rows"""
        at = self.at[i]
        return np.arange(len(self.cases[i])) if at is None else np.asarray(at)

    def each(self, f) -> "Trace":
        return self._like([f(c) for c in self.cases])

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
        """`f` of this column's rows and `other`, run by run: another column of the same rows (as
        many, at the same times), a segmented value (each row with the value of its segment), or a
        number"""
        if isinstance(other, Trace):
            if not other._matches(self):
                raise ExpressionError(
                    f"{self.name} and {other.name} have rows that do not match (runs of "
                    f"{[len(c) for c in self.cases]} and {[len(c) for c in other.cases]} rows, "
                    f"or rows at other times): their rows are combined only when they are the "
                    f"same rows"
                )
            return self._like([f(a, b) for a, b in zip(self.cases, other.cases)])
        if isinstance(other, Segmented):
            return self._like([f(a, b) for a, b in zip(self.cases, other.on_rows(self))])
        if np.ndim(other) == 0:
            return self._like([f(a, other) for a in self.cases])
        other = np.asarray(other)
        if other.shape != (len(self.cases),):
            raise ExpressionError(
                f"{self.name} has {len(self.cases)} runs, combined with {other.size} values"
            )
        return self._like([f(a, b) for a, b in zip(self.cases, other)])

    def select(self, mask) -> "Trace":
        """the rows a mask over the same rows keeps, run by run (where they are among the run's rows
        kept too), or a segmented mask (each row by the value of its segment); a run a mask keeps no
        row of is left with none, and drops out of what reduces it"""
        if isinstance(mask, Segmented):
            mask = self._like(mask.on_rows(self))
        if not isinstance(mask, Trace):
            raise ExpressionError(
                f"the rows of {self.name} are selected by a mask over its rows ({self.name}.time >= 2), "
                f"not by one value"
            )
        if not mask._matches(self):
            raise ExpressionError(f"the mask has not the rows of {self.name}")
        cases, times, kept, at = [], [], [], []
        for i, (c, t, k, m) in enumerate(zip(self.cases, self.times, self.kept, mask.cases)):
            m = np.asarray(m, dtype=bool)
            cases.append(np.asarray(c)[m])
            times.append(None if t is None else t[m])
            kept.append((np.arange(len(c)) if k is None else k)[m])
            at.append(self._positions(i)[m])
        return self._like(cases, times, kept, at)

    def position(self, at, text) -> "Trace":
        """the rows of each run at the positions `at` (an int: that row; a slice: those rows), as
        Python counts them (``-1`` the last). A run where none is selected is refused (`text`). The
        rows a slice with a step selects are next to each other where the rows between them were
        (``[::2]``: every other row, integrated over its own times)."""
        cases, times, kept, rows_at = [], [], [], []
        for i, (c, t, k) in enumerate(zip(self.cases, self.times, self.kept)):
            n = len(c)
            if isinstance(at, int):
                if not -n <= at < n:
                    raise ExpressionError(
                        f"{text}: a run of {self.name} has {n} rows, so it has no row [{at}]"
                    )
                pick = slice(at, at + 1 or None)
            else:
                pick = at
            got = np.asarray(c)[pick]
            if len(got) == 0:
                raise ExpressionError(f"{text} selects no row of a run of {self.name} (it has {n} rows)")
            cases.append(got)
            times.append(None if t is None else np.asarray(t)[pick])
            where = np.arange(n) if k is None else np.asarray(k)
            if isinstance(pick, slice) and pick.step not in (None, 1):
                kept.append(_stepped(where, np.arange(n)[pick]))
            else:
                kept.append(where[pick])
            rows_at.append(self._positions(i)[pick])
        return self._like(cases, times, kept, rows_at)

    def window(self, lo, hi, text) -> "Trace":
        """the rows of each run recorded at lo <= t <= hi (None: no bound), within round-off of
        either end (an output time 3 * 0.1 is 0.30000000000000004). A run that records no time, or
        has no row in the window, is refused (`text`), naming its times"""
        cases, times, kept, at = [], [], [], []
        column = text.partition("[")[0]
        for i, (c, t, k) in enumerate(zip(self.cases, self.times, self.kept)):
            if t is None:
                raise ExpressionError(
                    f"{text}: time= selects the rows of a run by the time they were recorded at, and "
                    f"{self.name} records no time (an eval's point, a solve's answer): select its rows "
                    f"by position, {column}[-1] (the last), {column}[-10:]"
                )
            t = np.asarray(t, dtype=float)
            tol = _round_off(t)
            keep = np.ones(len(t), dtype=bool)
            if lo is not None:
                keep &= t >= lo - tol
            if hi is not None:
                keep &= t <= hi + tol
            if not keep.any():
                span = f"from {t[0]!r} to {t[-1]!r}" if len(t) else "no row"
                raise ExpressionError(f"{text}: a run of {self.name} has no row in it (its rows run {span})")
            cases.append(np.asarray(c)[keep])
            times.append(t[keep])
            kept.append((np.arange(len(c)) if k is None else np.asarray(k))[keep])
            at.append(self._positions(i)[keep])
        return self._like(cases, times, kept, at)

    def at_time(self, when, text) -> "Trace":
        """the row of each run recorded at `when` (within round-off)"""
        out = self.window(when, when, text)
        return out

    def per_run(self, f) -> tuple:
        """``(values, runs)``: `f(i, rows, times)` of each run that has a row, and the runs `i` they are
        of (a run a mask kept no row of drops out)"""
        values, keep = [], []
        for i, (c, t) in enumerate(zip(self.cases, self.times)):
            if len(c) == 0:
                continue
            values.append(f(i, np.asarray(c, dtype=float), t))
            keep.append(i)
        return np.array(values, dtype=float), keep

    def rows(self) -> np.ndarray:
        """every row of every run, one after the other"""
        if not self.cases:
            return np.zeros(0)
        return np.concatenate([np.asarray(c, dtype=float).reshape(-1) for c in self.cases])

    def runs(self, i) -> list:
        """``[(start, stop)]``: the runs of rows of run `i` that were next to each other"""
        n, k = len(self.cases[i]), self.kept[i]
        if k is None or n == 0:
            return [(0, n)] if n else []
        breaks = [j for j in range(1, n) if k[j] != k[j - 1] + 1]
        starts, stops = [0] + breaks, breaks + [n]
        return list(zip(starts, stops))


class Segmented:
    """a reducer's values by the segments ``by=`` made (``MEAN(sims.q, by=run)``): one value per
    segment (`values`), the names it was segmented by (`by`), the names each segment carries with their
    values (`keys`, a dict per segment: the names of `by`; segmented by run, also the run's label, nth,
    case and the step of each loop it ran inside), the column it was made from (`name`) and the call
    that made it as written (`text`)"""

    __slots__ = ("values", "by", "keys", "name", "text")

    def __init__(self, values, by, keys, name, text):
        self.values, self.by = np.asarray(values, dtype=float), tuple(by)
        self.keys, self.name, self.text = list(keys), name, text

    def counted(self) -> str:
        n = len(self.values)
        if self.by == ("run",):
            return f"{_runs(n)} of {self.name} ({BY}=run)"
        return f"{n} segment{'' if n == 1 else 's'} of {self.name} ({BY}={_by_text(self.by)})"

    def _key(self, j, by=None) -> tuple:
        return tuple(self.keys[j][n] for n in by or self.by)

    def _other(self, other) -> np.ndarray:
        """the values of the segmented value `other` in the order of these segments: refused unless
        it has the same names and the same segments"""
        index = {}
        if set(other.by) == set(self.by):
            index = {other._key(j, self.by): j for j in range(len(other.values))}
        mine = [self._key(j) for j in range(len(self.values))]
        if set(other.by) != set(self.by) or len(index) != len(mine) or any(k not in index for k in mine):
            raise ExpressionError(
                f"{self.text} and {other.text} combine value by value where they carry the same names and "
                f"the same segments: one value for each of {self.counted()}, one for each of {other.counted()}"
            )
        return other.values[[index[k] for k in mine]]

    def with_values(self, other, f) -> "Segmented":
        """`f` of these values and `other` (a segmented value of the same segments, or a number)"""
        if isinstance(other, Segmented):
            other = self._other(other)
        elif np.ndim(other) != 0:
            raise ExpressionError(f"one value for each of {self.counted()} is combined with {np.size(other)} values")
        return Segmented(f(self.values, other), self.by, self.keys, self.name, self.text)

    def each(self, f) -> "Segmented":
        return Segmented(f(self.values), self.by, self.keys, self.name, self.text)

    def select(self, mask) -> "Segmented":
        if not isinstance(mask, Segmented):
            raise ExpressionError(f"the values of {self.text} are selected by a mask of one value per segment of the same segments")
        keep = np.asarray(self._other(mask), dtype=bool)
        return Segmented(
            self.values[keep], self.by, [k for k, y in zip(self.keys, keep) if y], self.name, self.text
        )

    def on_rows(self, trace) -> list:
        """for each run of the column `trace`, the value of the segment each of its rows is in"""
        index = {self._key(j): self.values[j] for j in range(len(self.values))}
        out = []
        for i, keys in enumerate(_grouped(trace, self.by, self.text)):
            if keys is None:
                out.append(np.zeros(0))
                continue
            try:
                if isinstance(keys, tuple):
                    out.append(np.full(len(trace.cases[i]), index[keys]))
                else:
                    out.append(np.array([index[k] for k in keys], dtype=float))
            except KeyError:
                raise ExpressionError(
                    f"{trace.name} is combined with {self.text}, one value for each of {self.counted()}: a "
                    f"row of {trace.name} is in none of its segments"
                ) from None
        return out


def _by_text(by) -> str:
    return by[0] if len(by) == 1 else f"({', '.join(by)})"


def _runs(n) -> str:
    return f"{n} run" if n == 1 else f"{n} runs"


#: what ``by=`` names, said where it names nothing
_BY_FIX = (
    f"{BY}= names what the values are segmented by: {BY}=run (each run), {BY}=label, {BY}=nth, {BY}=case, "
    f"{BY}=<a loop's name> (its steps), {BY}=time, {BY}=<a value the runs record> ({BY}=site.g), or several: "
    f"{BY}=(label, time)"
)


def _by_names(node, text) -> tuple:
    """the names a ``by=`` gives (``by=run``, ``by=site.g``, ``by=(label, time)``)"""
    items = node.elts if isinstance(node, ast.Tuple) else [node]
    names = []
    for item in items:
        if not isinstance(item, (ast.Name, ast.Attribute)):
            raise ExpressionError(f"{text}: {_BY_FIX}")
        try:
            names.append(_path_of(item))
        except ExpressionError:
            raise ExpressionError(f"{text}: {_BY_FIX}") from None
    if not names or len(set(names)) != len(names):
        raise ExpressionError(f"{text}: each name once: {_BY_FIX}")
    return tuple(names)


def _kinds(trace, by, text) -> dict:
    """what each name of `by` segments the rows of `trace` by: ``key`` (one value per run: run, label,
    nth, case, the step of a loop it ran inside), ``time``, or ``value`` (a value the runs record)"""
    blocks = trace.blocks
    loops = sorted({n for b in blocks or () for _, n, _ in b.loops})
    out = {}
    for name in by:
        if name == "run" and "run" in loops:
            raise ExpressionError(
                f"{text}: {BY}=run segments by each run, and the runs of {trace.name} ran inside a loop "
                f"named run: give that problem another name (name= on its verb) to segment by its steps "
                f"too"
            )
        if name in ("run", "label"):
            out[name] = "key"
        elif name in ("nth", "case"):
            if blocks is None:
                raise ExpressionError(
                    f"{text}: {BY}={name}: {trace.name} is not read from the record of the runs, which "
                    f"keys each run by its {name}"
                )
            out[name] = "key"
        elif name == "time":
            out[name] = "time"
        elif name in loops:
            if any(b.column(name) is not None for b in blocks):
                raise ExpressionError(
                    f"{text}: {BY}={name} names both a loop the runs of {trace.name} ran inside and a value "
                    f"they record: give that problem another name (name= on its verb)"
                )
            outside = sum(1 for b in blocks if all(n != name for _, n, _ in b.loops))
            if outside:
                raise ExpressionError(
                    f"{text}: {BY}={name} segments by the steps of the loop {name}, and {_runs(outside)} of "
                    f"{trace.name} ran outside it"
                )
            out[name] = "key"
        elif blocks is not None and blocks and all(b.column(name) is not None for b in blocks):
            out[name] = "value"
        else:
            recorded = sorted({k for b in blocks or () for k in b.names})
            said = (
                f" (the runs of {trace.name} ran inside {', '.join(loops) or 'no loop'} and recorded "
                f"{', '.join(recorded[:12])}{', ...' if len(recorded) > 12 else ''})"
                if blocks
                else ""
            )
            raise ExpressionError(f"{text}: {BY}={name} names no key, loop or recorded value{said}: {_BY_FIX}")
    return out


def _row_keys(trace, i, by, kinds, text):
    """the segment of run `i`'s rows: one key (every row of it in one segment) or a key per row"""
    whole, rows = [], []
    for name in by:
        kind = kinds[name]
        if kind == "key":
            if name == "run":
                value = (trace.whose[i], trace.ids[i])
            elif name == "label":
                value = trace.whose[i]
            elif name in ("nth", "case"):
                value = getattr(trace.blocks[i], name)
            else:
                value = next(step for _, n, step in trace.blocks[i].loops if n == name)
            whole.append(value)
            rows.append(None)
            continue
        if kind == "time":
            values = trace.times[i]
            if values is None:
                raise ExpressionError(
                    f"{text}: {BY}=time segments rows by their time, and a run of {trace.name} records no "
                    f"time (an eval's point, a solve's answer)"
                )
        else:
            values = trace.blocks[i].column(name)[trace._positions(i)]
        whole.append(None)
        rows.append(np.asarray(values).tolist())
    if all(r is None for r in rows):
        return tuple(whole)
    return [
        tuple(w if r is None else r[j] for w, r in zip(whole, rows)) for j in range(len(trace.cases[i]))
    ]


def _grouped(trace, by, text, read=None) -> list:
    """the segment of the rows of each run of `trace`: one key, a key per row, or None for a run with
    no row. Where `read` is the evaluation's, a recorded value of `by` that changes within a run warns"""
    kinds = _kinds(trace, by, text)
    out, split = [], {n: 0 for n in by if kinds[n] == "value"}
    for i, rows in enumerate(trace.cases):
        if not len(rows):
            out.append(None)
            continue
        keys = _row_keys(trace, i, by, kinds, text)
        out.append(keys)
        if split and isinstance(keys, list):
            for name in split:
                j = by.index(name)
                if len({k[j] for k in keys}) > 1:
                    split[name] += 1
    if read is not None:
        runs = sum(1 for keys in out if keys is not None)
        for name, n in split.items():
            if n:
                _warn(
                    read, ("split", name), text,
                    f"{text}: {name} changes within a run: {BY}={name} splits {_runs(n)} of {trace.name} (of "
                    f"{runs}) into several segments each. {BY}=run keeps each run whole; {BY}=time segments the "
                    f"rows by their time",
                )
    return out


def _carried(trace, i, by, key) -> dict:
    """the names a segment of run `i` carries, with their values: those of `by`; segmented by run, also
    the run's label, nth, case and the step of each loop it ran inside"""
    out = dict(zip(by, key))
    if "run" in by:
        out.setdefault("label", trace.whose[i])
        if trace.blocks is not None:
            block = trace.blocks[i]
            out.setdefault("nth", block.nth)
            out.setdefault("case", block.case)
            for _, name, step in block.loops:
                out.setdefault(name, step)
    return out


def _warn(read, kind, text, message):
    """a `MultiValuedWarning`, once per call `text` and `kind` in the warnings `read` has given (the run's)"""
    said = getattr(read, "said", None)
    key = (getattr(read, "text", None), kind, text)
    if said is not None:
        if key in said:
            return
        said.add(key)
    from engforge.access import _user_frame, _user_level

    place = getattr(read, "place", None)
    if place is not None and _user_frame(sys._getframe(1)) is None:
        # no user code on this stack (a solver reads its objective on a greenlet of its own): the
        # warning names the line that opened the run
        filename, lineno, module_globals = place
        warnings.warn_explicit(
            message,
            MultiValuedWarning,
            filename,
            lineno,
            module=module_globals.get("__name__"),
            module_globals=module_globals,
        )
        return
    warnings.warn(message, MultiValuedWarning, stacklevel=_user_level())


def _counted(n, calls, name) -> str:
    if calls == n:
        return f"{n} runs of {name}"
    if calls == 1:
        return f"{n} cases of {name} (the points of its input matrix)"
    return f"{n} cases of {calls} runs of {name}"


def _round_off(t) -> float:
    """how close two recorded times are taken as one: a part in 1e9 of the run's clock"""
    return 1e-9 * max(1.0, float(np.max(np.abs(t)))) if len(t) else 0.0


def _stepped(where, picked) -> np.ndarray:
    """the positions of the rows a slice with a step picked (`picked`: their places among rows at the
    positions `where`), numbered so that two picked rows are next to each other where every row
    between them was (``[::2]`` of adjacent rows: adjacent)"""
    out = np.zeros(len(picked), dtype=int)
    for i in range(1, len(picked)):
        lo, hi = sorted((int(picked[i - 1]), int(picked[i])))
        out[i] = out[i - 1] + (1 if where[hi] - where[lo] == hi - lo else 2)
    return out


def _with(f, a, b):
    """`f` of two values: numbers and arrays as numpy combines them, a column run by run, segmented
    values value by value"""
    if isinstance(a, Trace):
        return a.with_cases(b, f)
    if isinstance(b, Trace):
        return b.with_cases(a, lambda x, y: f(y, x))
    if isinstance(a, Segmented):
        return a.with_values(b, f)
    if isinstance(b, Segmented):
        return b.with_values(a, lambda x, y: f(y, x))
    try:
        return f(a, b)
    except ValueError as error:  # arrays of different lengths
        raise ExpressionError(f"values that do not match: {error}") from None


def _each(f, a):
    return a.each(f) if isinstance(a, (Trace, Segmented)) else f(a)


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


#: a label pattern's ``*`` while the text is parsed (a letter Python takes in a name)
_STAR = "ǂ"
#: a bracket's keys while the text is parsed: ``[ǁ0]``, ``[ǁ0, -1]`` (a letter Python takes in a name)
_KEYS = "ǁ"
#: a label pattern: a name with a ``*`` anywhere in it, or ``*`` alone, before the dot of its column
#: (``*sims*.q``, ``sims_*.q``, ``*.q``). A product is written apart from a label (``w * runs.q``; a
#: number or a bracket before the ``*`` is a product too: ``2*runs.q``, ``(w)*runs.q``)
_GLOB = re.compile(r"(?<![\w)\].ǂǁ])((?:[A-Za-z_]\w*)?\*[\w*]*)(?=\.[A-Za-z_])")
#: a key in a bracket: ``name=spec`` (not ``==``)
_KEY_ITEM = re.compile(r"\s*([A-Za-z_]\w*)\s*=(?!=)(.*)$", re.S)
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_SPEC = re.compile(rf"\s*(?P<lo>{_NUM})?\s*(?P<colon>:)?\s*(?P<hi>{_NUM})?\s*$")


def _shown(text: str) -> str:
    """`text` as it was written (a pattern's ``*`` back)"""
    return text.replace(_STAR, "*")


def _closing(text, at):
    """the position of the bracket that closes the one opened at `at`, else None"""
    depth = 0
    for i in range(at, len(text)):
        if text[i] in "([":
            depth += 1
        elif text[i] in ")]":
            depth -= 1
            if depth == 0:
                return i
    return None


def _key(name, spec, column="runs.q"):
    """``(kind, ...)`` of the key `name` given `spec` in a bracket after `column`: ``("at", v)`` or
    ``("range", lo, hi)`` (None: open). A loop's step, ``case`` and ``nth`` are whole numbers, negative
    ones counted from the end; ``time`` is a time, ``-1`` as a window's end the run's end"""
    m = _SPEC.match(spec)
    fix = (
        "time=a:b selects the rows recorded at a <= t <= b (time=5: from 5 to the end; -1 as the end "
        "is the run's end, time=5:-1), time=t the row at t"
        if name == "time"
        else f"a key is a whole number ({name}=3; {name}=-1, the last), a range of them ({name}=-3:, "
        f"{name}=0:4, both ends in) or every one ({name}=:)"
    )
    if m is None or (m.group("lo") is None and m.group("colon") is None):
        raise ExpressionError(f"[{name}={spec.strip()}]: {fix}")
    values = []
    for part in ("lo", "hi"):
        given = m.group(part)
        if given is None:
            values.append(None)
            continue
        number = float(given)
        if name != "time":
            if number != int(number) or not re.fullmatch(r"[-+]?\d+", given.strip()):
                raise ExpressionError(f"[{name}={spec.strip()}]: {fix}")
            number = int(number)
        values.append(number)
    lo, hi = values
    if name == "time":
        if (lo is not None and lo < 0) or (hi is not None and hi < 0 and (hi != -1 or not m.group("colon"))):
            raise ExpressionError(
                f"{column}[time={spec.strip()}]: a time is no less than 0 (-1 as a window's end is the "
                f"run's end: {column}[time=5:-1]); rows from the end are selected by position: "
                f"{column}[-1] (the last), {column}[-10:] (the last ten)"
            )
        if m.group("colon") and hi == -1:
            hi = None
    if m.group("colon"):
        return ("range", lo, hi)
    return ("at", lo)


def _keys_out(text):
    """`text` with each bracket's keys taken out (``[ǁN]``, ``[ǁN, <position or mask>]``), and the keys
    of each bracket: ``[({name: spec}, the keys as written)]``"""
    keys = []

    def scan(s):
        out, i = [], 0
        while i < len(s):
            if s[i] != "[":
                out.append(s[i])
                i += 1
                continue
            j = _closing(s, i)
            if j is None:
                out.append(s[i:])
                break
            named, written, rest = {}, [], []
            before = re.search(r"[\w.*]+$", "".join(out))
            column = before.group(0) if before else "runs.q"
            for item in split_top(s[i + 1 : j]):
                m = _KEY_ITEM.match(item)
                if m is None:
                    rest.append(item)
                    continue
                name, spec = m.group(1), m.group(2)
                if name in named:
                    raise ExpressionError(f"[{s[i + 1 : j]}] gives {name}= twice")
                named[name] = _key(name, spec, column)
                written.append(f"{name}={spec.strip()}")
            if named:
                keys.append((named, ", ".join(written)))
                inner = f"{_KEYS}{len(keys) - 1}" + "".join(f", {scan(r)}" for r in rest)
            else:
                inner = scan(s[i + 1 : j])
            out.append(f"[{inner}]")
            i = j + 1
        return "".join(out)

    return scan(text), keys


def _star(m) -> str:
    token = m.group(1)
    if "**" in token:
        raise ExpressionError(
            f"{token}: a pattern's * matches any part of a label (sims_*, *sims*, *): ** is no more "
            f"than *, write {re.sub(r'[*]+', '*', token)}"
        )
    return token.replace("*", _STAR)


def _hint(text) -> str:
    """what a text that is no expression may have meant"""
    found = re.search(r"([A-Za-z_]\w*)\.([\w]*\*[\w*]*)\.([A-Za-z_]\w*)", text)
    if found:
        loop, label, column = found.groups()
        return (
            f" (a label pattern stands first, before its column: {label}.{column}; the problem the runs "
            f"ran in is a key of theirs: {label}.{column}[{loop}=-1], its last step)"
        )
    if re.search(r"[A-Za-z_]\w*-\d", text):
        return (
            " (a label is one name of letters, digits and _; the step a run ran at is a key of it: "
            "sims_*.q[outer=-1], the runs of outer's last step)"
        )
    if re.search(r"\.\d", text):
        return " (a member's number, cells.0.T, is named only in a path by itself)"
    if "{" in text:
        return (
            " (a label is read as it was given; the step it ran at is a key: sims.q[outer=-1], the "
            "last step of outer)"
        )
    if "*" in text:
        return (
            " (a label pattern has a * anywhere in it, before its column: sims_*.q, *sims*.q; a product "
            "is written apart: w * runs.q)"
        )
    return ""


def _path_of(node) -> str:
    """the dotted path of a name (``a.b.c``; ``run_*.q``: the labels a pattern matches)"""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        raise ExpressionError(f"{ast.dump(node)} is not a path: a path is names joined by dots")
    parts.append(node.id)
    return _shown(".".join(reversed(parts)))


def _position(node):
    """the positions a subscript gives in numbers (``[-1]``: an int; ``[-10:]``, ``[a:b:c]``: a
    slice), else None (a mask)"""
    if isinstance(node, ast.Slice):
        parts = []
        for part in (node.lower, node.upper, node.step):
            if part is None:
                parts.append(None)
                continue
            number = _number(part)
            if number is None or number != int(number):
                raise ExpressionError(
                    "a slice's bounds are whole numbers (runs.q[-10:], the last ten rows); a window of "
                    "time is a key (runs.q[time=2:]); a mask selects by a condition (runs.q[runs.q > 2])"
                )
            parts.append(int(number))
        if parts[2] == 0:
            raise ExpressionError("a slice's step is not zero")
        return slice(*parts)
    number = _number(node)
    if number is not None:
        if number != int(number):
            raise ExpressionError(
                f"[{number}]: a row is named by a whole number ([-1]: the last); a row by its time is "
                f"a key ([time={number}])"
            )
        return int(number)
    return None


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


def _flat(values) -> np.ndarray:
    parts = [np.atleast_1d(np.asarray(v, dtype=float)).reshape(-1) for v in values]
    return np.concatenate(parts) if parts else np.zeros(0)


class Expression:
    """a parsed expression: `paths` are what it reads (dotted names, in the order they appear),
    `functions` the functions it calls. `evaluate(read)` computes it, `read(path)` giving a number
    for a path of the system and a `Trace` for a label's column (``read(path, keys)`` where a bracket
    gives the column keys that select its runs: a loop's step, ``case``, ``nth``)."""

    __slots__ = ("text", "paths", "functions", "_run", "_keys")

    def __init__(self, text: str):
        self.text = text
        source, self._keys = _keys_out(text.strip())
        source = _GLOB.sub(_star, source)
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as error:
            raise ExpressionError(f"{text!r} is not an expression: {error.msg}{_hint(text)}") from None
        paths, functions = [], set()
        self._run = self._build(tree.body, paths, functions)
        self.paths = tuple(dict.fromkeys(paths))
        self.functions = frozenset(functions)

    @classmethod
    def of_path(cls, path: str) -> "Expression":
        """the expression that is one path (its names may be a member's key: ``cells.0.T``)"""
        self = cls.__new__(cls)
        self.text, self.paths, self.functions, self._keys = path, (path,), frozenset(), []
        self._run = lambda read: _as_number(read(path))
        return self

    @property
    def is_path(self) -> bool:
        """the whole expression is one path"""
        return not self.functions and self.paths == (self.text,)

    def __repr__(self):
        return f"Expression({self.text!r})"

    def _show(self, text) -> str:
        """`text` of a node as it was written: a pattern's ``*``, and a bracket's keys"""
        text = _shown(text)
        for n in range(len(self._keys) - 1, -1, -1):
            text = text.replace(f"{_KEYS}{n}", self._keys[n][1])
        return text

    def evaluate(self, read, said=None, place=None):
        """the value: one number. A column of one run with one row is that row, a segmented value of
        one segment that value; anything more is refused, naming the end value and the reducers.
        `said`: the multi-valued warnings given so far (a set kept for the run of a problem: each is
        given once in it; None, once in this evaluation). `place`: where a warning is shown when no
        user code is on the stack (the file, line and module globals of the line that opened the run)."""
        columns = set()

        def reading(path, *keys):
            value = read(path, *keys)
            if isinstance(value, Trace):
                columns.add(path)
            return value

        reading.said = set() if said is None else said
        reading.text = self.text
        reading.place = place
        with np.errstate(all="ignore"):
            out = self._run(reading)
        if isinstance(out, Trace):
            rows = [len(c) for c in out.cases]
            if len(rows) == 1 and rows[0] == 1:
                return np.float64(out.cases[0][0])
            raise ExpressionError(self._not_one(out, rows, columns))
        if isinstance(out, Segmented):
            if len(out.values) == 1:
                return out.values[0]
            text = _shown(self.text)
            if not len(out.values):
                raise ExpressionError(f"{text!r} gives no value: no run it reads has a row")
            raise ExpressionError(
                f"{text!r} gives one value for each of {out.counted()}: one number is wanted: "
                f"MEAN({text}), MAX({text}), MIN({text}), SUM({text})"
            )
        if isinstance(out, np.ndarray):
            if out.size != 1:
                raise ExpressionError(
                    f"{self.text!r} gives {out.size} values: reduce them to one (SUM, MEAN, MAX, MIN, RSS, SS)"
                )
            out = out.reshape(-1)[0]
        return out

    def _not_one(self, out, rows, columns) -> str:
        """the refusal of a column as the whole value (`rows`: each run's count)"""
        text = _shown(self.text)
        end = text
        for path in sorted(columns, key=len, reverse=True):  # (each column read whole: its end value)
            end = re.sub(rf"(?<![\w.*]){re.escape(path)}(?![\w.\[])", f"{path}[-1]", end)
        if len(rows) == 1:
            ends = f"its end value is {end}" if end != text else "select one row"
            return (
                f"{text!r} gives {rows[0]} rows of one run of {out.name}: one value is wanted: {ends}; or "
                f"reduce its rows: MEAN({text}), MAX({text}), MIN({text}), SUM({text}), INT({text}) (over time)"
            )
        ends = f" (their end values: SUM({end}), MEAN({end}))" if end != text else ""
        return (
            f"{text!r} gives a value for each of {out.counted()}: say how they combine: SUM({text}), "
            f"MEAN({text}), MAX({text}), MIN({text}){ends}"
        )

    def _build(self, node, paths, functions):
        """the function ``run(read)`` that computes `node`"""
        if isinstance(node, ast.Constant):
            value = _number(node)
            if value is None:
                raise ExpressionError(f"{node.value!r}: an expression's constants are numbers")
            value = float(value)
            return lambda read: value

        if isinstance(node, (ast.Name, ast.Attribute)):
            path = _path_of(node)
            if _KEYS in path:
                raise ExpressionError(f"{self.text!r}: keys (name=...) stand in the brackets after a label's column")
            paths.append(path)
            return lambda read: _as_number(read(path))

        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            f = _BINARY[type(node.op)]
            left = self._build(node.left, paths, functions)
            right = self._build(node.right, paths, functions)
            return lambda read: _with(f, left(read), right(read))

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            f = _UNARY[type(node.op)]
            operand = self._build(node.operand, paths, functions)
            return lambda read: _each(f, operand(read))

        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            sides = [self._build(n, paths, functions) for n in [node.left] + node.comparators]
            ops = [_COMPARE[type(op)] for op in node.ops]

            def compare(read):
                values = [side(read) for side in sides]
                out = None
                for f, a, b in zip(ops, values, values[1:]):
                    one = _with(f, a, b)
                    out = one if out is None else _with(np.logical_and, out, one)
                return out

            return compare

        if isinstance(node, ast.Subscript):
            return self._subscript(node, paths, functions)

        if isinstance(node, ast.Call):
            return self._call(node, paths, functions)

        if isinstance(node, ast.BoolOp):
            raise ExpressionError("masks are joined with & and |, not and / or")
        raise ExpressionError(f"{type(node).__name__} is not part of an expression's grammar")

    def _subscript(self, node, paths, functions):
        """a bracket: its keys (the runs, read with the column; a window of time) and one position or
        mask (the rows of each run)"""
        inside = node.slice.value if isinstance(node.slice, getattr(ast, "Index", ())) else node.slice
        text = self._show(ast.unparse(node)) if hasattr(ast, "unparse") else self.text
        keys, item = {}, inside
        if isinstance(inside, ast.Name) and inside.id.startswith(_KEYS):
            keys, item = self._keys[int(inside.id[1:])][0], None
        elif isinstance(inside, ast.Tuple):
            marks = [e for e in inside.elts if isinstance(e, ast.Name) and e.id.startswith(_KEYS)]
            rest = [e for e in inside.elts if not (isinstance(e, ast.Name) and e.id.startswith(_KEYS))]
            if len(marks) != 1 or len(rest) > 1:
                raise ExpressionError(
                    f"{text}: a bracket holds one position, slice or mask, and keys name=... "
                    f"(runs.q[-1, outer=-2])"
                )
            keys, item = self._keys[int(marks[0].id[1:])][0], (rest[0] if rest else None)
        run_keys = {k: v for k, v in keys.items() if k != "time"}
        when = keys.get("time")
        if run_keys:
            if not isinstance(node.value, (ast.Name, ast.Attribute)):
                raise ExpressionError(
                    f"{text}: keys select the runs of a label, in the bracket right after its column "
                    f"(runs.q[outer=-1])"
                )
            path = _path_of(node.value)
            paths.append(path)

            def base(read):
                value = _as_number(read(path, run_keys))
                if not isinstance(value, Trace):
                    raise ExpressionError(
                        f"{text}: {path} is a value of the system: keys select the runs of a label "
                        f"(runs.q[outer=-1])"
                    )
                return value

        else:
            base = self._build(node.value, paths, functions)
        at = _position(item) if item is not None else None
        mask = self._build(item, paths, functions) if item is not None and at is None else None

        def select(read):
            value = base(read)
            if when is not None:
                if not isinstance(value, Trace):
                    raise ExpressionError(f"{text}: time= selects the rows of a label's column (runs.q[time=2:])")
                value = value.window(when[1], when[2], text) if when[0] == "range" else value.at_time(when[1], text)
            if at is not None:
                if not isinstance(value, Trace):
                    raise ExpressionError(
                        f"{text}: brackets with numbers select rows of a label's column (runs.q[-1], "
                        f"runs.q[-10:])"
                    )
                value = value.position(at, text)
            elif mask is not None:
                m = mask(read)
                if isinstance(value, (Trace, Segmented)):
                    value = value.select(m)
                else:
                    if isinstance(m, (Trace, Segmented)) or np.ndim(value) == 0:
                        raise ExpressionError(
                            f"{text}: a mask selects the rows of a label's column (runs.q[runs.q > 2])"
                        )
                    m = np.asarray(m, dtype=bool)
                    if m.shape != np.shape(value):
                        raise ExpressionError(f"a mask of {m.size} values selects from {np.size(value)}")
                    value = np.asarray(value)[m]
            return value

        return select

    def _call(self, node, paths, functions):
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("a call names a registered function: SUM(...), INT(...)")
        name = node.func.id
        fn = FUNCTIONS.get(name.upper())  # (one function per name, whatever its case)
        arg_text = self._show(", ".join(ast.unparse(a) for a in node.args)) if hasattr(ast, "unparse") else ""
        if fn is None and name.upper() in _NO_FUNCTION:
            raise ExpressionError(
                f"{name}({arg_text}): there is no function {name.upper()}: {_NO_FUNCTION[name.upper()](arg_text)}"
            )
        if fn is None:
            raise ExpressionError(
                f"{name} is not a function of the expressions ({', '.join(sorted(FUNCTIONS))}; "
                f"engforge.expressions.function registers one)"
            )
        name = fn.name
        functions.add(name)
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise ExpressionError(f"{name}(*...): the values are given one by one")
        args = [self._build(a, paths, functions) for a in node.args]
        text = self._show(ast.unparse(node)) if hasattr(ast, "unparse") else name
        options, by, given = {}, None, []
        for kw in node.keywords:
            if kw.arg == BY and fn.over in ("terms", "rows"):  # (a reducer's segments)
                by = _by_names(kw.value, text)
                continue
            number = _number(kw.value) if kw.arg is not None else None
            if number is None:
                raise ExpressionError(f"{name}: an option is a name given a number (alpha=0.9)")
            options[kw.arg] = number
            given.append(self._show(ast.unparse(kw)) if hasattr(ast, "unparse") else f"{kw.arg}={number}")
        if not args:
            raise ExpressionError(f"{name}() is given no value")
        if fn.over in ("terms", "rows"):
            # (the call as written but for by=: what the warning names a spelling of)
            written = Written(name, [self._show(ast.unparse(a)) if hasattr(ast, "unparse") else "" for a in node.args], given)
        if fn.over == "terms":
            return _reducer(fn, args, options, by, text, written)
        if fn.over == "rows":
            if by is not None and "time" in by:
                raise ExpressionError(
                    f"{text}: one time in each segment leaves nothing to integrate: one integral per run is "
                    f"{written.by('run')}"
                )
            return _run_reducer(fn, args, options, by, text, written)
        if len(args) != 1:
            raise ExpressionError(f"{name} applies to one value")
        (arg,) = args

        def each(v):
            try:
                return fn.fn(v, **options)
            except (TypeError, ValueError) as error:
                raise ExpressionError(f"{name}: {error}") from None

        return lambda read: _each(each, arg(read))


class Written:
    """a reducer's call as written but for its ``by=``: its name, its arguments' texts and its other
    options'; what the multi-valued warning spells its fixes from"""

    __slots__ = ("name", "args", "options")

    def __init__(self, name, args, options):
        self.name, self.args, self.options = name, list(args), list(options)

    def by(self, names) -> str:
        """the call with ``by=names``"""
        return f"{self.name}({', '.join(self.args + self.options + [f'{BY}={names}'])})"

    def ends(self, values) -> str:
        """the call with each column it is given (`values`: what each argument gave) at its end value"""
        args = [_row(a, "-1") if isinstance(v, Trace) else a for a, v in zip(self.args, values)]
        return f"{self.name}({', '.join(args + self.options)})"


def _pooled(columns) -> tuple:
    """``(runs, rows, most)``: the runs of `columns` that have a row, counted as a message says them
    (``2 runs of sims``, ``2 cases of sims (the points of its input matrix)``), how many, their rows, and
    the most rows of one"""
    runs, calls = {}, set()
    for c in columns:
        for i, rows in enumerate(c.cases):
            if len(rows):
                key = (c.whose[i], c.ids[i])
                runs[key] = runs.get(key, 0) + len(rows)
                calls.add((c.whose[i], c.of[i]))
    said = _counted(len(runs), len(calls), _labels(columns))
    return said, len(runs), sum(runs.values()), max(runs.values(), default=0)


def _labels(values) -> str:
    return ", ".join(dict.fromkeys(v.name for v in values if isinstance(v, (Trace, Segmented))))


def _put(groups, key, carried, part):
    """`part` into the segment `key` of `groups` (made, with the names `carried()` gives, where new)"""
    entry = groups.get(key)
    if entry is None:
        entry = groups[key] = (carried(), [])
    entry[1].append(part)


def _rows_by_key(keys) -> dict:
    """the positions of the rows of each key, keys in the order they first appear"""
    out = {}
    for j, k in enumerate(keys):
        out.setdefault(k, []).append(j)
    return out


def _reducer(fn, args, options, by, text, written):
    """a reducer's call. With no `by`, everything it is given (every selected row of every run of each
    column, the numbers and segmented values beside them) to one number, warning where that pools rows
    of several runs, several rows in one; with `by`, the values of each segment to one value (a number
    given beside joins each segment): a `Segmented`"""
    name, f = fn.name, fn.fn

    def reduce(values):
        try:
            return f(values, **options)
        except ExpressionError as error:
            raise ExpressionError(f"{name}: {error}") from None
        except (TypeError, ValueError) as error:
            raise ExpressionError(f"{name}: {error}") from None

    def pooled(read, values):
        columns = [v for v in values if isinstance(v, Trace)]
        if columns:
            said, runs, rows, most = _pooled(columns)
            if runs > 1 and most > 1:
                each = written.by("run")
                _warn(
                    read, "pooled", text,
                    f"{text} pools {rows} rows of {said} into one value "
                    f"(multi-valued: several rows in a run): each run's end value is {written.ends(values)}; "
                    f"one value per run is {each} (an enclosing reducer reduces those: MEAN({each}))",
                )
        return reduce(_flat([
            v.rows() if isinstance(v, Trace) else v.values if isinstance(v, Segmented) else v for v in values
        ]))

    def run(read):
        values = [a(read) for a in args]
        if by is None:
            return pooled(read, values)
        groups, numbers = {}, []
        for v in values:
            if isinstance(v, Trace):
                for i, keys in enumerate(_grouped(v, by, text, read)):
                    if keys is None:
                        continue
                    rows = np.asarray(v.cases[i], dtype=float).reshape(-1)
                    if isinstance(keys, tuple):
                        _put(groups, keys, lambda: _carried(v, i, by, keys), rows)
                        continue
                    for k, at in _rows_by_key(keys).items():
                        _put(groups, k, lambda: _carried(v, i, by, k), rows[at])
            elif isinstance(v, Segmented):
                missing = [n for n in by if v.keys and n not in v.keys[0]]
                if missing:
                    raise ExpressionError(
                        f"{text}: {BY}={_by_text(by)} regroups the values of {v.text} by names they carry, and "
                        f"they carry {', '.join(v.keys[0])}: not {', '.join(missing)}"
                    )
                for j, x in enumerate(v.values):
                    k = v._key(j, by)
                    _put(groups, k, lambda: dict(v.keys[j]) if "run" in by else dict(zip(by, k)), np.atleast_1d(x))
            else:
                numbers.append(v)
        if not any(isinstance(v, (Trace, Segmented)) for v in values):
            raise ExpressionError(
                f"{text}: {BY}= segments the rows of a label's column or the values of a segmented value, "
                f"and it is given numbers only"
            )
        rest = _flat(numbers)
        out = [reduce(np.concatenate(parts + [rest])) for _, parts in groups.values()]
        return Segmented(out, by, [carried for carried, _ in groups.values()], _labels(values), text)

    return run


def _run_reducer(fn, args, options, by, text, written):
    """a run reducer's call (INT): each run's selected rows of one column to one value, along that run's
    own time. With no `by`, the values of several runs add (warning where that is several rows of
    several runs); with `by`, those of the runs' rows in each segment: a `Segmented`"""
    name, f = fn.name, fn.fn
    if len(args) != 1:
        raise ExpressionError(f"{name} reduces the rows of one column, within each run ({name}(runs.q))")
    (arg,) = args

    def one(i, rows, times, trace):
        try:
            if fn.runs:
                return f(rows, times, trace.runs(i), **options)
            return f(rows, times, **options)
        except (ExpressionError, TypeError, ValueError, IndexError) as error:
            raise ExpressionError(f"{name} of {trace.name}: {error}") from None

    def total(values):
        return values[0] if len(values) == 1 else np.sum(values)

    def run(read):
        trace = arg(read)
        if not isinstance(trace, Trace):
            what = f"one value for each of {trace.counted()}" if isinstance(trace, Segmented) else "a number"
            raise ExpressionError(
                f"{text}: {name} reduces the rows of a label's column within each run ({name}(runs.q)), "
                f"and it is given {what}"
            )
        if by is None:
            values, kept = trace.per_run(lambda i, rows, times: one(i, rows, times, trace))
            if not len(values):
                raise ExpressionError(f"{text}: no run of {trace.name} has a row to reduce")
            if len(values) > 1 and max(len(trace.cases[i]) for i in kept) > 1:
                each = written.by("run")
                said = _counted(len(values), len({trace.of[i] for i in kept}), trace.name)
                _warn(
                    read, "pooled", text,
                    f"{text} adds the values of {said} "
                    f"({sum(len(trace.cases[i]) for i in kept)} rows), each along its own time (multi-valued: "
                    f"several rows in a run): one value per run is {each} (an enclosing reducer reduces "
                    f"those: MEAN({each}))",
                )
            return total(values)
        groups = {}
        for i, keys in enumerate(_grouped(trace, by, text, read)):
            if keys is None:
                continue
            n = len(trace.cases[i])
            if isinstance(keys, tuple):
                _put(groups, keys, lambda: _carried(trace, i, by, keys), (i, np.ones(n, dtype=bool)))
                continue
            for k, at in _rows_by_key(keys).items():
                mask = np.zeros(n, dtype=bool)
                mask[at] = True
                _put(groups, k, lambda: _carried(trace, i, by, k), (i, mask))
        out = []
        for _, members in groups.values():
            masks = [np.zeros(len(c), dtype=bool) for c in trace.cases]
            for i, mask in members:
                masks[i] = mask
            part = trace.select(trace._like(masks))
            values, _ = part.per_run(lambda i, rows, times: one(i, rows, times, part))
            out.append(total(values))
        return Segmented(out, by, [carried for carried, _ in groups.values()], trace.name, text)

    return run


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
    from engforge.problem.graph import graph
    from engforge.system_reference import Ref

    expr = parse(text)
    refs = {}
    for path in expr.paths:
        ref = graph.locate(obj, path)
        if ref is None:
            return None
        refs[path] = ref

    def value(sys=None, prob=None):
        return expr.evaluate(lambda path, *keys: refs[path].value(refs[path].comp, prob))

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
    """the integral over the runs of adjacent rows, and the time they span (rows given in falling
    time, a slice ``[::-2]``'s, span the same time forward)"""
    total = span = 0.0
    for start, stop in runs:
        if stop - start > 1:
            part = _trapezoid(values[start:stop], times[start:stop])
            spanned = float(times[stop - 1] - times[start])
            if spanned < 0:
                part, spanned = -part, -spanned
            total = total + part
            span += spanned
    return total, span


@_register("INT", "rows", True)
def _integral(values, times, runs):
    """the integral over time (trapezoids between adjacent rows: not across a gap a mask makes)"""
    if times is None:
        raise ExpressionError("it integrates over time, and the run recorded no time")
    return _integral_of(values, times, runs)[0]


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
