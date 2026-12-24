"""Pure input-matrix expansion for the verbs (`eval`, `solve`, `search`, `simulate`).

Three input forms ride the one kwargs channel:

  * plain keys       ``x=[1,2]``                      -> product factors (as always)
  * GROUP keys       ``"a,b": [(1,2),(3,4)]``         -> comma-joined subkeys whose
                     rows vary JOINTLY (zipped) and cross the other factors —
                     a partial factorial, not a complete outer product
  * rows, ``inputs=[{...},{...}]``                    -> row-dict group, crossed
                     innermost, overriding on key collision

This module is stdlib only, but for the error it refuses a shape with
(`engforge.problem.IllegalArgument`, imported where it is raised): the
engforge-specific validation (field/slot existence, value types) stays in
``SolveableMixin.parse_run_kwargs``; the CLI/JSON input-set loaders below are
skins over these functions.

JSON input-set files (``load_input_sets``) come in two shapes:

  * flat        ``{"a": [1,2], "comp.y": 3.0, "kp,ki": [[2,1],[8,4]]}``
                — the whole document is the inputs dict
  * sectioned   ``{"inputs": {...}, "settings": {...}, "sequence": [{...}]}``
                — settings are run/solver kwargs (tags, revert, ...)
                  and sequence is the innermost override-row list

JSON has no tuples, so group rows arrive as lists-of-lists — exactly what
``normalize_group_rows`` already accepts.
"""

import itertools
import json

__all__ = [
    "is_group_key",
    "split_group_key",
    "normalize_group_rows",
    "expand_point_factors",
    "count_points",
    "load_input_sets",
    "parse_cli_value",
    "parse_set_overrides",
]


def is_group_key(key: str) -> bool:
    """a run-kwarg key containing a comma declares a jointly-varying group"""
    return isinstance(key, str) and "," in key


def _refused(message):
    """the error a shape given wrong is refused with"""
    from engforge.problem.options import IllegalArgument

    return IllegalArgument(message)


def split_group_key(key: str) -> list:
    """split ``"a, comp.b"`` into subkeys (each may be dotted); an empty subkey and a subkey
    named twice are refused"""
    subkeys = [k.strip() for k in key.split(",")]
    if not all(subkeys):
        raise _refused(
            f"{key!r}: a group's key names its inputs joined by commas ('a,comp.b'); it names an "
            f"empty one"
        )
    twice = sorted({k for k in subkeys if subkeys.count(k) > 1})
    if twice:
        raise _refused(f"{key!r}: a group's key names each input once; it names {', '.join(twice)} twice")
    return subkeys


def normalize_group_rows(key: str, subkeys: list, rows) -> list:
    """coerce & check a group's value into a list of tuples of len(subkeys).

    Accepts a list of rows (tuple/list each); a single tuple row is promoted to
    a one-row list for symmetry with scalar->``[scalar]`` coercion.
    """
    if isinstance(rows, tuple) and not any(isinstance(r, (list, tuple)) for r in rows):
        rows = [rows]  # single row given bare
    names = ", ".join(subkeys)
    if not isinstance(rows, list):
        raise _refused(
            f"{key}={rows!r}: a group takes a list of rows, each a tuple of one value for each of "
            f"{names}"
        )
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise _refused(
                f"{key}: row {i} is {row!r}: a row is a tuple of one value for each of {names}"
            )
        if len(row) != len(subkeys):
            raise _refused(
                f"{key}: row {i} {row!r} has {len(row)} value{'s' if len(row) != 1 else ''}: a row "
                f"has one for each of {names} ({len(subkeys)})"
            )
        out.append(tuple(row))
    if not out:
        raise _refused(f"{key}=[]: a group takes at least one row")
    return out


def expand_point_factors(singles: dict, groups: list, sequence: list = None):
    """yield merged point dicts: product over factors — singles first (kwargs
    insertion order), then groups in declaration order; the last factor varies fastest and
    ``sequence`` rows are the innermost factor, OVERRIDING colliding keys
    (what ``Problem._points`` runs).

    :param singles: {key: [values]} — each key one factor (insertion order)
    :param groups:  [(subkeys, rows)] — each group ONE factor of zipped rows
    :param sequence: list of override dicts (or None/[] -> one empty row)
    """
    factors = []
    for k, vals in singles.items():
        factors.append([{k: v} for v in vals])
    for subkeys, rows in groups:
        factors.append([dict(zip(subkeys, row)) for row in rows])

    seq = sequence if sequence else [{}]

    for chosen in itertools.product(*factors):
        base = {}
        for d in chosen:
            base.update(d)
        for row in seq:
            icur = base.copy()
            if row:
                icur.update(**row)
            yield icur


def count_points(singles: dict, groups: list, sequence: list = None) -> int:
    """number of points :func:`expand_point_factors` will yield"""
    n = 1
    for vals in singles.values():
        n *= len(vals)
    for _, rows in groups:
        n *= len(rows)
    n *= max(len(sequence), 1) if sequence else 1
    return n


# --- JSON / CLI input-set loading --------------------------------------------

#: the recognized top-level sections of a sectioned input-set document
RESERVED_SECTIONS = ("inputs", "settings", "sequence")


def load_input_sets(path: str) -> dict:
    """load a JSON input-set file into ``{"inputs", "settings", "sequence"}``.

    A flat document is promoted to the inputs dict; a sectioned document may
    ONLY contain the reserved sections (an unknown top-level key next to
    ``inputs`` is almost certainly a typo'd section — fail loudly).

    Keys are NOT validated here — field/slot existence and value types are
    checked by ``parse_run_kwargs`` when the point matrix is parsed, so errors
    carry the system's context.
    """
    with open(path) as fp:
        doc = json.load(fp)
    if not isinstance(doc, dict):
        raise _refused(f"{path}: an input-set file holds a JSON object, not a {type(doc).__name__}")

    if any(k in doc for k in RESERVED_SECTIONS):
        unknown = [k for k in doc if k not in RESERVED_SECTIONS]
        if unknown:
            raise _refused(
                f"{path}: unknown top-level section(s) {unknown}: a sectioned input-set holds only "
                f"{', '.join(RESERVED_SECTIONS)}"
            )
        inputs = doc.get("inputs", {}) or {}
        settings = doc.get("settings", {}) or {}
        sequence = doc.get("sequence", None)
    else:
        inputs, settings, sequence = doc, {}, None

    for section, value in (("inputs", inputs), ("settings", settings)):
        if not isinstance(value, dict):
            raise _refused(f"{path}: {section!r} is an object (a JSON dict), not {value!r}")
    if sequence is not None and not (
        isinstance(sequence, list) and all(isinstance(r, dict) for r in sequence)
    ):
        raise _refused(f"{path}: 'sequence' is a list of objects (JSON dicts), not {sequence!r}")

    return {"inputs": inputs, "settings": settings, "sequence": sequence}


def parse_cli_value(text: str):
    """parse one CLI value: JSON first (numbers, lists, booleans, null,
    quoted strings), bare string as the fallback"""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def parse_set_overrides(pairs: list) -> dict:
    """parse repeatable ``--set KEY=VALUE`` arguments into an inputs dict;
    values go through :func:`parse_cli_value` (``--set a=[1,2]`` sweeps)"""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not (sep and key):
            raise _refused(f"--set {pair!r}: --set takes KEY=VALUE")
        out[key] = parse_cli_value(value)
    return out
