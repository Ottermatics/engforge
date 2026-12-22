"""What runs leave: a `Result` holds the cases of one run (a `Case` per point of its input matrix: its
inputs, its rows, its solver output, the Results of the problems run inside it), and the `Record` of a
problem run outermost holds every run inside it, block by block (a `Block` per case of each run), keyed
by its label and by the steps of the loops it ran inside. Rows are recorded explicitly, on the active
case (`Case.record`). A `Result` is a Mapping, so ``result["output"][i]`` and
``result["input_sets"][i]`` read a case's output and inputs; ``result.record`` is the record as one
DataFrame, on the Result of the outermost run."""

import collections
import re
import uuid
import warnings
from collections.abc import Mapping

import numpy as np
import pandas

from engforge.env_var import EnvVariable


class Case:
    """one point of the input matrix: its inputs, rows, and solver output. `children` are the
    Results of the problems run inside it (a nested solve in a procedure, a problem run in a step):
    those of its latest pass of signals and procedures, which at a solve's answer is the answer's (a
    transient's: its last output time's; every run is in the record, `Record`)"""

    __slots__ = ("inputs", "rows", "output", "children", "_index", "_children_at")

    def __init__(self, inputs: dict = None):
        self.inputs = dict(inputs) if inputs else {}
        self.rows = {}
        self.output = None
        self.children = []
        self._children_at = None
        self._index = 0

    def add_child(self, result, at):
        """the Result of a problem run inside this case during pass `at`: a later pass replaces
        the earlier pass's children"""
        if at != self._children_at:
            self.children = []
            self._children_at = at
        self.children.append(result)

    def record(self, row: dict, index=None):
        """record one row: under `index` (an output time), else the next count"""
        if index is None:
            index = self._index
            self._index += 1
        row = dict(row)
        row["index"] = index
        self.rows[index] = row

    @property
    def numeric_rows(self) -> list:
        keep = lambda kv: not isinstance(kv[1], (list, dict, tuple))
        return [
            dict(filter(keep, r.items()))
            for _, r in sorted(self.rows.items(), key=lambda kv: kv[0])
        ]

    @property
    def dataframe(self) -> "pandas.DataFrame":
        return pandas.DataFrame(self.numeric_rows)

    def __repr__(self):
        return f"Case({len(self.rows)} rows, inputs={list(self.inputs)})"


class ResultExporter:
    """Base for an optional Result exporter / store / serializer.

    Downstream optional installs (e.g. ``engforge-data``) subclass this and
    implement :meth:`export`; subclassing alone registers the class in
    :meth:`subclasses`. Core ships NO concrete exporters, so a Result with
    nothing attached is inert — :meth:`Result.save` is a no-op. This keeps the
    results surface dependency-free: core never imports sqlalchemy/etc.
    """

    name = "result-exporter"

    def check_config(self) -> bool:
        """return True if this exporter is usable (deps present, configured)."""
        return True

    def export(self, result: "Result"):
        """persist/serialize the result; override in a subclass."""
        raise NotImplementedError

    @classmethod
    def subclasses(cls, out=None) -> set:
        """every registered exporter subclass (recursively)."""
        if out is None:
            out = set()
        for scls in cls.__subclasses__():
            out.add(scls)
            scls.subclasses(out)
        return out


class Result(Mapping):
    """the cases of one run; Mapping-compatible with the
    {"output": {i: ...}, "input_sets": {i: ...}} return shape"""

    #: the verb of the problem it is the result of (``simulate``, ...)
    verb = None
    #: how that problem's run ended: "ran", "stopped" (``proc.stop()``), "left" (its loop left at a
    #: step) or "failed"; None while it runs
    outcome = None
    #: that problem put back what it did when it ended (its ``revert``, or it failed or was left)
    _put_back = None
    #: the record of the runs of the problem run outermost (`Record`), and whether this run is that one
    _record = None
    _outermost = False
    #: the state its run ended at, before anything was put back: ``{(uid, field): (object, field,
    #: value)}`` for every field the run changed, and the time the system read then (None: its last
    #: point did not end). A problem built with ``after=`` starts there
    end_state = None
    end_time = None
    #: the id of the record of a problem run outermost, on that run's Result: a uuid4 string made
    #: when the run opens, the key ``record`` of every row of its record (records made in several
    #: processes merge by it). None on the Result of a run inside another (that run is in the record
    #: of the outermost, under its id)
    id = None

    def __init__(self, system=None):
        self.system = system
        #: the name of the problem it is the result of, when that problem is another's child
        #: (``pb.simulate(..., name="runs")``, or the step code that gave it)
        self.name = None
        self.cases: list = []
        self.exporters: list = []  # attached ResultExporter instances (optional)

    def new_case(self, inputs: dict = None) -> Case:
        case = Case(inputs)
        self.cases.append(case)
        return case

    # --- optional export seam -------------------------------------------------
    def add_exporter(self, exporter: "ResultExporter") -> "Result":
        """attach an exporter instance; returns self for chaining."""
        self.exporters.append(exporter)
        return self

    def save(self) -> list:
        """run every attached exporter defensively. No-op when none attached;
        one exporter failing never breaks the others or the run. Returns each
        successful exporter's return."""
        out = []
        for ex in self.exporters:
            try:
                if ex.check_config():
                    out.append(ex.export(self))
            except Exception as e:  # keep results.py dependency-light
                import logging as _logging

                _logging.getLogger("engforge").warning(
                    f"result exporter {getattr(ex, 'name', ex)!r} failed: {e}"
                )
        return out

    # --- dataframe over all cases --------------------------------------------
    @property
    def numeric_rows(self) -> list:
        out = []
        for c in self.cases:
            out.extend(c.numeric_rows)
        return out

    @property
    def units(self) -> dict:
        """``{recorded column: its unit string}`` for the columns whose field or property declares a
        unit (``field(units=)`` / ``@system_property(units=)``), read through what the system holds.
        A column with no declared unit is absent; an un-annotated model gives ``{}``. Computed once
        per result (the system's structure does not change after the run)."""
        cached = self.__dict__.get("_units")
        if cached is not None:
            return cached
        out = {}
        system = self.system
        if system is None:
            return out
        from engforge.problem.graph import graph

        for prefix, comp in graph.walk(system):
            sch = graph.schema(type(comp))
            for name, attr in sch.fields.items():
                u = (getattr(attr, "metadata", None) or {}).get("units")
                if u:
                    out[prefix + name] = u
            for name, attr in sch.properties.items():
                if not attr.save:
                    continue  # (no column)
                u = getattr(attr, "units", None)
                if u:
                    out[prefix + name] = u
        self.__dict__["_units"] = out
        return out

    @property
    def dataframe(self) -> "pandas.DataFrame":
        """every case's rows; a column has the name its field or property was recorded under. The
        declared units ride along in ``df.attrs["units"]`` (no CSV change)."""
        df = pandas.DataFrame(self.numeric_rows)
        units = self.units
        cols = {c: units[c] for c in df.columns if c in units}
        if cols:
            df.attrs["units"] = cols
        return df

    @property
    def record(self) -> "pandas.DataFrame":
        """every run of this run, and of the problems run inside it at any depth, as one DataFrame:
        its index the record's id (``record``, this Result's `id`), the keys of each run (``label``,
        the step of each loop it ran inside, named by that loop's problem, ``nth``, ``case``,
        ``outcome``) and of each row (``row``, its place in its run); its columns the values
        recorded (``time`` among them). Built when it is read. On the Result of the problem run
        outermost: a run inside another is in that one's record"""
        record = self._record
        if record is None or not self._outermost:
            from engforge.problem.options import IllegalArgument

            if record is None:
                raise IllegalArgument(
                    f"{self!r} has no record: a run's record is made by the problem that runs it "
                    f"(system.solve(...)(), with ... as proc)"
                )
            raise IllegalArgument(
                f"{self!r} is of a run inside {record.owner}: every run inside it is in the record of "
                f"that one, the problem run outermost: its Result's record (proc.result.record)"
            )
        return record.dataframe()

    # --- the mapping ------------------------------------------------------------
    _keys = ("output", "input_sets")

    def __getitem__(self, key):
        if key == "output":
            return {i: c.output for i, c in enumerate(self.cases)}
        if key == "input_sets":
            return {i: c.inputs for i, c in enumerate(self.cases)}
        raise KeyError(key)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def __repr__(self):
        return f"Result({len(self.cases)} cases)"


# --- the record -------------------------------------------------------------------------------------
#: the rows a record keeps (the setting ``FORGE_RECORD_ROWS``): past it the oldest runs' rows are
#: dropped
RECORD_ROWS = EnvVariable("FORGE_RECORD_ROWS", type_conv=int, default=1_000_000, obscure=False, dontovrride=True)


def record_rows() -> int:
    """the rows the record of the runs keeps (`RECORD_ROWS`): a whole number above 0"""
    from engforge.problem.options import IllegalArgument

    rows = RECORD_ROWS.secret
    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or rows <= 0:
        raise IllegalArgument(
            f"FORGE_RECORD_ROWS={rows!r}: the number of rows the record of the runs keeps, a whole "
            f"number above 0 (past it the oldest runs' rows are dropped)"
        )
    return int(rows)

#: names that are keys of the record: a problem is not named so
RECORD_KEYS = frozenset(("record", "label", "nth", "case", "outcome", "row", "time"))


#: the values a row's column holds as a number
_NUMBERS = (int, float, bool, np.number, np.bool_)


def _filled(rows, key) -> list:
    """the value `key` row by row, the last one carried where a row does not hold it (a sparse
    row holds what changed)"""
    out, last = [], np.nan
    for row in rows:
        last = row.get(key, last)
        out.append(last)
    return out


class Block:
    """one case of one run in the record: its `label` (the name the run was given, else its verb), the
    `loops` it ran inside (``(run, name, step)`` of each, outermost first; the step None where that
    loop was between steps), `nth` (its number among the runs of its label there), `case` (its point in
    its run's input matrix), `outcome`, the call it is a case of (`call`), its `n` rows: the numbers as
    one array (`numbers`, its columns named by `index`, shared by the cases of one run), anything else
    as `objects` (None once dropped past the record's cap)"""

    __slots__ = (
        "label", "loops", "nth", "case", "outcome", "call", "numbers", "index", "objects", "n", "serial",
    )

    def __init__(self, label, loops, nth, case, outcome, call, rows, serial):
        self.label, self.loops, self.nth, self.case = label, loops, nth, case
        self.outcome, self.call, self.serial = outcome, call, serial
        self.numbers, self.index, self.objects, self.n = rows

    @property
    def held(self) -> bool:
        """it holds its rows (not dropped past the record's cap)"""
        return self.numbers is not None

    def drop(self):
        self.numbers = self.objects = None

    def column(self, name):
        """the rows of the column `name` (floats, or objects), or None where it recorded none"""
        if self.numbers is None:
            return None
        at = self.index.get(name)
        return self.numbers[:, at] if at is not None else self.objects.get(name)

    @property
    def names(self) -> list:
        return list(self.index) + list(self.objects or ())

    @property
    def times(self):
        """the times its rows were recorded at, or None (a run that records no time)"""
        return self.column("time")

    @staticmethod
    def rows_of(cases) -> list:
        """``[(numbers, index, objects, rows)]`` of each case's rows: the numbers as floats, anything else
        as objects. Where every row of every case holds the same columns, the numbers of all of them are
        one array, each case's a view of its part, one index shared; else each case's own, a value a row
        does not hold the last one held"""
        rows = [[case.rows[k] for k in sorted(case.rows)] for case in cases]
        every = [row for part in rows for row in part]
        if every and all(row.keys() == every[0].keys() for row in every):
            first = every[0]
            names = [k for k, v in first.items() if k != "index" and not isinstance(v, (list, dict, tuple))]
            numbers = [k for k in names if first[k] is None or isinstance(first[k], _NUMBERS)]
            try:
                matrix = np.array([[row[k] for k in numbers] for row in every], dtype=float)
            except (TypeError, ValueError, OverflowError):
                matrix = None
            if matrix is not None:
                index = {k: i for i, k in enumerate(numbers)}
                others = [k for k in names if k not in index]
                out, at = [], 0
                for part in rows:
                    n = len(part)
                    objects = {k: np.array([row[k] for row in part], dtype=object) for k in others}
                    out.append((matrix[at : at + n], index, objects, n))
                    at += n
                return out
        return [Block._own_rows(part) for part in rows]

    @staticmethod
    def _own_rows(rows) -> tuple:
        names = dict.fromkeys(
            k for row in rows for k, v in row.items() if k != "index" and not isinstance(v, (list, dict, tuple))
        )
        numbers, objects = {}, {}
        for name in names:
            values = _filled(rows, name)
            try:
                numbers[name] = np.array(values, dtype=float)
            except (TypeError, ValueError, OverflowError):
                objects[name] = np.array(values, dtype=object)
        index = {k: i for i, k in enumerate(numbers)}
        matrix = np.column_stack(list(numbers.values())) if numbers else np.zeros((len(rows), 0))
        return matrix, index, objects, len(rows)

    def __repr__(self):
        steps = ", ".join(f"{n}={s}" for _, n, s in self.loops)
        return f"<block {self.label} [{steps}] nth {self.nth} case {self.case}: {self.n} rows, {self.outcome}>"


class Refused(Exception):
    """a selection of the record that reads no runs as asked: `why` says what, `loop` the loops below whose
    runs span several of their steps (where naming them is the fix), `steps` how many"""

    def __init__(self, why, loop=None, steps=0, column=None):
        super().__init__(why)
        self.why, self.loop, self.steps, self.column = why, loop, steps, column


def _matcher(label):
    """whether a label is `label`, or matches it where it has a ``*`` (any part of a label)"""
    if "*" not in label:
        return lambda name: name == label
    rx = re.compile("^" + ".*".join(re.escape(p) for p in label.split("*")) + "$", re.S)
    return lambda name: bool(name) and rx.match(name) is not None


def _resolve(spec, last):
    """the steps ``spec`` names of a loop whose last step is `last` (negative ones counted from the
    end, ranges with both ends in): a set, or None for every one"""
    def at(v):
        return v if v >= 0 else (last + 1 + v if last is not None else None)

    if spec[0] == "at":
        v = at(spec[1])
        return {v} if v is not None else set()
    lo, hi = spec[1], spec[2]
    if lo is None and hi is None:
        return None
    lo = 0 if lo is None else at(lo)
    hi = last if hi is None else at(hi)
    if lo is None or hi is None:
        return set()
    return set(range(lo, hi + 1))


class Record:
    """every run of the problem run outermost (its `owner`), under its `id` (a uuid4 string), block by
    block (a `Block` per case of each run, `blocks` in the order recorded), the steps of the loops they
    ran inside (`loops`: run -> [its name, its last step, its outcome]), and the rows it keeps (`rows`,
    at most `cap`: past it the oldest blocks' rows are dropped, once warned). Within one step a run of a
    later settle pass replaces those of an earlier one (`add`)."""

    def __init__(self, owner, cap=1_000_000):
        self.owner = owner
        self.cap = cap
        self.id = str(uuid.uuid4())  # (made as the run opens: its record is made then)
        self.blocks = {}  # serial -> Block, in the order recorded
        self.loops = {}  # run -> [name, last step, outcome]
        self.rows = 0
        self._held = collections.deque()  # the serials of the blocks that hold rows, oldest first
        self._groups = {}  # loops -> (the pass procedures made their runs at, {serial: block})
        self._runs = {}  # (loops, label) -> the runs numbered there so far
        self._under = {}  # each prefix of a block's loops -> {serial: block}: the runs inside those loops
        self._serial = 0
        self._warned = False
        self._view = None  # (the serial and the rows when it was built, the DataFrame)

    # --- feeding it -------------------------------------------------------------------------------
    def stepped(self, run, name, step):
        """the loop `run` (named `name`) begins its step `step`"""
        entry = self.loops.get(run)
        if entry is None:
            self.loops[run] = [name, step, None]
        else:
            entry[1] = step

    def ended(self, run, outcome):
        """the loop `run` ended so"""
        entry = self.loops.get(run)
        if entry is not None:
            entry[2] = outcome

    def add(self, result, label, loops, call, outcome, settling=None):
        """the cases of the run `result` (labelled `label`, its call `call`), run inside `loops`: a block
        each. `settling`: the settle pass of the innermost loop it ran in, where a procedure ran it (as
        the system settles): the runs procedures made inside the same loops during an earlier pass are
        dropped (a later pass of the same step replaces them, as a case keeps its latest pass's)"""
        group = None
        if settling is not None:
            group = self._groups.get(loops)
            if group is not None and group[0] != settling:
                for serial in list(group[1]):
                    self._forget(serial)
                group = None
            if group is None:
                group = self._groups[loops] = (settling, {})
        runs = self._runs.get((loops, label), 0)
        self._runs[(loops, label)] = runs + 1
        for case_at, rows in enumerate(Block.rows_of(result.cases)):
            self._serial += 1
            block = Block(label, loops, runs, case_at, outcome, call, rows, self._serial)
            self.blocks[block.serial] = block
            for k in range(len(loops) + 1):
                self._under.setdefault(loops[:k], {})[block.serial] = block
            if group is not None:
                group[1][block.serial] = block
            self._held.append(block.serial)
            self.rows += block.n
        self._cap()

    def _forget(self, serial):
        block = self.blocks.pop(serial, None)
        if block is not None:
            for k in range(len(block.loops) + 1):
                self._under.get(block.loops[:k], {}).pop(serial, None)
        if block is not None and block.held:
            self.rows -= block.n

    def _cap(self):
        """past the cap, the oldest blocks' rows are dropped (their keys stay)"""
        if self.cap is None or self.rows <= self.cap:
            return
        if not self._warned:
            self._warned = True
            warnings.warn(
                f"the record of {self.owner} holds more than FORGE_RECORD_ROWS={self.cap} rows: the oldest "
                f"runs' rows are dropped (their keys stay); set FORGE_RECORD_ROWS larger to keep more",
                RuntimeWarning,
                stacklevel=4,
            )
        while self.rows > self.cap and self._held:
            serial = self._held.popleft()
            block = self.blocks.get(serial)
            if block is None or not block.held:
                continue
            self.rows -= block.n
            block.drop()

    # --- reading it ---------------------------------------------------------------------------------
    def labels_at(self, chain) -> list:
        """the labels of the runs inside the loops `chain` (at any depth below)"""
        return list(dict.fromkeys(b.label for b in self._under.get(chain, {}).values()))

    def select(self, label, keys, chain) -> list:
        """the blocks of the runs labelled `label` (a pattern: every label it matches) that `keys` select
        (a loop's step by its name, ``case``, ``nth``: ``("at", v)`` or ``("range", lo, hi)``), the steps of
        the loops of `chain` (``(run, name, step)`` of the problem reading and of each around it) by
        default: a key naming one of them replaces its default and those of the loops inside it. A loop
        below them whose selected runs span several of its steps, not named in `keys`, is refused, as
        are runs that were left or failed, or ran inside a loop run that was"""
        matches = _matcher(label)
        named = {k: v for k, v in keys.items() if k not in ("case", "nth")}
        j = next((i for i, (_, name, _) in enumerate(chain) if name in named), len(chain))
        fixed = chain[:j]
        found = [b for b in self._under.get(fixed, {}).values() if matches(b.label)]
        for name, spec in named.items():
            if found and not any(n == name for b in found for _, n, _ in b.loops[j:]):
                inside = sorted({n for b in found for _, n, _ in b.loops} | {n for _, n, _ in chain})
                raise Refused(
                    f"{name}= names no loop the runs of {label} ran inside (they ran inside: "
                    f"{', '.join(inside) or 'none'}): a key is the name of a loop's problem, its name= "
                    f"or else its verb"
                )
            kept = []
            for b in found:
                at = [(run, step) for run, n, step in b.loops[j:] if n == name]
                if len(at) > 1:
                    raise Refused(
                        f"two loops on the way to the runs of {b.label} are named {name}: name each problem "
                        f"apart (name= on its verb) to say which"
                    )
                if not at:
                    continue
                run, step = at[0]
                steps = _resolve(spec, (self.loops.get(run) or [None, None])[1])
                if steps is None or step in steps:
                    kept.append(b)
            found = kept
        if "case" in keys:  # (counted in each call: its points)
            last = {}
            for b in found:
                last[b.call] = max(last.get(b.call, 0), b.case)
            found = [b for b in found if _within(b.case, keys["case"], last[b.call])]
        if "nth" in keys:  # (counted among the runs of a label in one place)
            last = {}
            for b in found:
                last[(b.loops, b.label)] = max(last.get((b.loops, b.label), 0), b.nth)
            found = [b for b in found if _within(b.nth, keys["nth"], last[(b.loops, b.label)])]
        # a loop below whose selected runs span several of its steps: which is meant
        spans = {}
        for b in found:
            for run, name, step in b.loops[j:]:
                if name not in named:
                    spans.setdefault((run, name), set()).add(step)
        several = {}
        for (run, name), steps in spans.items():
            if len(steps) > 1:
                several[name] = max(several.get(name, 0), len(steps))
        if several:
            loops = list(several)
            said = " and ".join(f"{n} steps of {name}" for name, n in several.items())
            outside = [b for b in found if not any(n in several for _, n, _ in b.loops[j:])]
            beside = (
                f"; runs of {label} ran outside {' and '.join(loops)} too, which a key of "
                f"{'it' if len(loops) == 1 else 'them'} leaves out: name them apart (name=) to read both"
                if outside else ""
            )
            raise Refused(
                f"{label} ran at {said}, below this step{beside}", loop=loops, steps=max(several.values())
            )
        for b in found:
            for run, name, _ in b.loops:
                outcome = (self.loops.get(run) or [None, None, None])[2]
                if outcome in ("left", "failed"):
                    raise Refused(_not_ended_inside(b, name, outcome))
            if b.outcome in ("left", "failed"):
                raise Refused(_not_ended(b))
        return found

    def column(self, label, column, keys, chain, text=None):
        """the `Column` of `column` of the blocks `select` gives (`text`: the column as written)"""
        from engforge.expressions import Column

        found = self.select(label, keys, chain)
        if not found:
            raise Refused(self._nothing(label, keys, chain), column=column)
        cases, times, whose, of, ids = [], [], [], [], []
        for b in found:
            if not b.held:
                raise Refused(
                    f"the rows of {b.label} (nth {b.nth}, case {b.case}{_at(b)}) were dropped past the cap of the "
                    f"record, FORGE_RECORD_ROWS={self.cap}: set FORGE_RECORD_ROWS larger to keep them"
                )
            if b.n == 0:
                raise Refused(
                    f"the run {b.label} (case {b.case}{_at(b)}) recorded no row (a point that failed as it "
                    f"started): it has no value {column!r}", column=column,
                )
            values = b.column(column)
            if values is None:
                head, _, rest = column.partition(".")
                below = ""
                if rest and any(_matcher(head)(x.label) for x in self.blocks.values()):
                    below = (
                        f"; {head} labels runs of its own, in the record by their label wherever they ran: "
                        f"{column} (a key names the loop they ran in where it ran several steps: "
                        f"{column}[{b.label}=-1])"
                    )
                recorded = sorted(b.names)
                raise Refused(
                    f"{b.label} recorded no value {column!r} (it recorded {', '.join(recorded[:12])}"
                    f"{', ...' if len(recorded) > 12 else ''}){below}", column=column,
                )
            if values.dtype == object:
                raise Refused(f"{b.label}.{column} is not a number", column=column)
            cases.append(values)
            times.append(b.times)
            whose.append(b.label)
            of.append(b.call)
            ids.append(b.serial)
        return Column(cases, times, label, whose=whose, of=of, ids=ids, blocks=found)

    def _nothing(self, label, keys, chain) -> str:
        """what ran where the selection found no run of `label`"""
        ran = self.labels_at(chain)
        named = ", ".join(f"{k}={_spec(v)}" for k, v in keys.items())
        what = f"no run whose label matches {label}" if "*" in label else f"no run labelled {label}"
        where = f" at the steps {named} say" if named else " at this step"
        text = f"{what} ran{where} (it ran: {', '.join(ran) or 'nothing'})"
        for name in [k for k in keys if k not in ("case", "nth")]:  # (the steps each named loop has)
            lasts = sorted({entry[1] for entry in self.loops.values() if entry[0] == name and entry[1] is not None})
            if lasts:
                text += f"; {name} has steps 0 to {lasts[-1]}" + (" in its last run" if len(lasts) > 1 else "")
        verbs = [v for v in ("simulate", "solve", "search", "eval") if v in ran]
        if verbs and "*" not in label:  # (runs given no name are labelled by their verb)
            text += (
                f"; a run is labelled by the name its verb is given, else by its verb: "
                f"system.{verbs[0]}(..., name={label!r})()"
            )
        if chain and not named:  # (the steps of the reading problem where it ran)
            k, (run, name, _) = len(chain) - 1, chain[-1]
            matches = _matcher(label)
            steps = sorted({b.loops[k][2] for b in self.blocks.values()
                            if matches(b.label) and len(b.loops) > k and b.loops[k][0] == run
                            and b.loops[k][2] is not None})
            if steps:
                text += f"; it ran at steps {', '.join(map(str, steps))} of {name}: {label}.<value>[{name}={steps[-1]}]"
        return text

    # --- the view -----------------------------------------------------------------------------------
    def dataframe(self) -> "pandas.DataFrame":
        """the blocks that hold rows as one DataFrame, its index ``record, label, <loops>, nth, case,
        outcome, row`` (``record`` its `id`; a loop a block did not run inside: NaN), its columns the
        values recorded"""
        version = (self._serial, self.rows, len(self.blocks))
        if self._view is not None and self._view[0] == version:
            return self._view[1]
        blocks = [b for b in self.blocks.values() if b.held]
        levels, depth = {}, {}
        named = []
        for b in blocks:
            seen = {}
            names = []
            for at, (_, name, _) in enumerate(b.loops):
                seen[name] = seen.get(name, 0) + 1
                level = name if seen[name] == 1 else f"{name}.{seen[name]}"
                names.append(level)
                levels.setdefault(level, len(levels))
                depth[level] = min(depth.get(level, at), at)
            named.append(names)
        order = sorted(levels, key=lambda n: (depth[n], levels[n]))
        sizes = np.array([b.n for b in blocks], dtype=int)
        total = int(sizes.sum())
        index = {
            "record": np.full(total, self.id, dtype=object),
            "label": np.repeat(np.array([b.label for b in blocks], dtype=object), sizes),
        }
        for level in order:
            steps = []
            for b, names in zip(blocks, named):
                step = next((s for (_, _, s), n in zip(b.loops, names) if n == level), None)
                steps.append(np.nan if step is None else step)
            index[level] = np.repeat(np.array(steps, dtype=float), sizes) if any(
                s is np.nan or isinstance(s, float) for s in steps
            ) else np.repeat(np.array(steps, dtype=int), sizes)
        index["nth"] = np.repeat(np.array([b.nth for b in blocks], dtype=int), sizes)
        index["case"] = np.repeat(np.array([b.case for b in blocks], dtype=int), sizes)
        index["outcome"] = np.repeat(np.array([b.outcome for b in blocks], dtype=object), sizes)
        index["row"] = np.concatenate([np.arange(n) for n in sizes]) if blocks else np.zeros(0, dtype=int)
        columns = {}
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if blocks else []
        for b, start in zip(blocks, starts):
            for name in b.names:
                values = b.column(name)
                out = columns.get(name)
                if out is None:
                    out = columns[name] = np.full(total, np.nan, dtype=float if values.dtype != object else object)
                elif values.dtype == object and out.dtype != object:
                    out = columns[name] = out.astype(object)
                out[start : start + b.n] = values
        frame = pandas.DataFrame(
            columns, index=pandas.MultiIndex.from_arrays(list(index.values()), names=list(index))
        )
        self._view = (version, frame)
        return frame


def _within(value, spec, last) -> bool:
    steps = _resolve(spec, last)
    return steps is None or value in steps


def _spec(spec) -> str:
    if spec[0] == "at":
        return str(spec[1])
    lo, hi = spec[1], spec[2]
    return f"{'' if lo is None else lo}:{'' if hi is None else hi}"


def _at(block) -> str:
    steps = ", ".join(f"{n} {s}" for _, n, s in block.loops if s is not None)
    return f", at {steps}" if steps else ""


def _not_ended(block) -> str:
    how = {
        "left": "was left at a step (a break or an error caught in the loop body)",
        "failed": "failed (its error was caught in the loop body)",
    }[block.outcome]
    return (
        f"the run {block.label}{_at(block)} {how}, with {block.n} rows: it did not reach its end, and a "
        f"run is read where it ended. Let it run to its end, or end it early with proc.stop() in its "
        f"loop body (a stopped run is read where it stopped)"
    )


def _not_ended_inside(block, name, outcome) -> str:
    how = "was left at a step (a break or an error caught in its loop body)" if outcome == "left" else (
        "failed (its error was caught)"
    )
    return (
        f"the run {block.label}{_at(block)} ran inside {name}, and {name} {how}: what ran inside it went "
        f"back with it. Let {name} run to its end, or end it early with proc.stop() in its loop body"
    )
