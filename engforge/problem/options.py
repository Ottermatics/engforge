"""The options a problem's run and a verb take: the defaults of each, the options of each verb and
the names a field cannot take (`RESERVED`), how a verb's keywords split into its options and its
inputs (`split_options`), how options are read out of what a verb is given (`get_extra_kws`), what
its ``tags=`` ask for (`asked`), what `on_fail=` makes a run do (`ON_FAIL`), the errors a problem
raises (`IllegalArgument`: it refuses what it is given; `RunError`: its run failed), the warning of a
run that may not be what was meant (`ProblemWarning`), and the problem log."""

import itertools
from collections.abc import Mapping

from engforge.expressions import split_top
from engforge.logging import LoggingMixin
from engforge.selection import DEFAULT, Selection, nearest


class ProbLog(LoggingMixin):
    pass


log = ProbLog()


_ids = itertools.count(1)  # a run's _problem_id and session_id: counted, unique in the process


class IllegalArgument(Exception):
    """a problem cannot run as it is given: an option, an input or a state it refuses"""


class RunError(Exception):
    """a run that failed: a solve that did not converge where the run is told to raise
    (``on_fail="raise"``), a march whose rates went NaN"""


class ProblemWarning(UserWarning):
    """a problem runs as it is given, and that may not be what was meant: a solve with nothing to solve"""


#: the selection and the formulation a run reads (`Scope.establish_system`), with their defaults.
#: ``tags`` is what the problem asks for of what its system declares (`asked`; None: not given).
#: ``vars``, ``obj``, ``kind`` and ``zeros`` name the problem at the call: each one given replaces
#: that part of what the tags select (compiled._named_at_call)
slv_dflt_options = dict(
    tags=None,
    vars=None,
    obj=None,
    kind=None,  # of the objective named with obj=: "min" (default) or "max"
    zeros=None,
)
#: the options of a run (a `Scope`): what it puts back, what a failure does, how it settles, the
#: optimizer's settings and whether a march solves its unknowns at its rates. Where one is not
#: given a run reads `Scope`'s class attribute of that name (None where it has none)
RUN_OPTIONS = frozenset(("revert", "on_fail", "settle_tol", "config", "run_solver"))


#: what the root context of a problem takes as its options (Scope.__init__ and
#: establish_system): the rest of what a verb is given is its input matrix
ROOT_OPTIONS = frozenset(slv_dflt_options) | RUN_OPTIONS | {"steady"}
#: options that name things: their names may be given as any iterable (`read_names`)
NAME_OPTIONS = ("tags", "vars")
#: the options of each verb. Every keyword of a verb that is none of them is an input: a field or a
#: slot of the system (or a dotted path into it)
_EVERY_VERB = ("inputs", "tags", "revert", "after", "on_fail", "settle_tol", "name", "lift")
_SOLVES = ("vars", "obj", "kind", "zeros", "config")
VERB_OPTIONS = {
    "eval": _EVERY_VERB,
    "solve": _EVERY_VERB + _SOLVES + ("steady",),
    "search": _EVERY_VERB + _SOLVES,
    "simulate": _EVERY_VERB + ("dt", "duration", "max_dt", "integrator", "run_solver", "config"),
}
#: every option of a verb
OPTIONS = frozenset(o for taken in VERB_OPTIONS.values() for o in taken)
#: the names no field or slot of a forge class takes (`forge` refuses them): each is an option of a
#: verb. ``name`` is not among them: a field ``name`` is the object's identity, and ``name=`` at a
#: verb names the problem
RESERVED = OPTIONS - {"name"}

#: what ``on_fail=`` makes a run do: ``(fail_revert, exit_on_failure, opt_fail)``, the run's flags
#: (an error puts back what its block changed; an error stops the run; a solve that does not
#: converge stops the run). None: an error stops the run, a solve that does not converge is
#: recorded (success False), put back, and the run goes on. "raise": either stops the run, put back.
#: "skip": either is recorded, the point put back, and the run goes on. "keep": either is recorded,
#: the point's state kept, and the run goes on
ON_FAIL = {
    None: (True, True, False),
    "raise": (True, True, True),
    "skip": (True, False, False),
    "keep": (False, False, False),
}


def on_fail_flags(value) -> tuple:
    """``(fail_revert, exit_on_failure, opt_fail)`` for ``on_fail=value``; another value is refused"""
    try:
        return ON_FAIL[value]
    except (KeyError, TypeError):
        raise IllegalArgument(
            f"on_fail={value!r}: None (an error raises; a solve that does not converge is recorded and "
            f"put back, and the run goes on), 'raise' (either stops the run), 'skip' (either is "
            f"recorded, the point put back, and the run goes on) or 'keep' (either is recorded, the "
            f"point's state kept, and the run goes on)"
        ) from None


def read_names(options):
    """the names in `options` (`NAME_OPTIONS`) given as an iterable that is no text, list, tuple or
    mapping (dict keys, a set, an array, a generator) as a list, in place: they are read more than once"""
    for option in NAME_OPTIONS:
        given = options.get(option)
        if given is None or isinstance(given, (str, list, tuple, Mapping)) or not hasattr(given, "__iter__"):
            continue
        options[option] = sorted(given) if isinstance(given, (set, frozenset)) else list(given)


def asked(options) -> Selection:
    """what a problem given `options` asks for of what its system declares: its ``tags=``. Without them
    ``default``, or, where the call names its unknowns, objective or equations, nothing by a tag (what is
    named, and what has no tag)"""
    given = options.get("tags")
    if given is None:
        named = any(options.get(option) is not None for option in ("vars", "obj", "zeros"))
        given = () if named else DEFAULT
    try:
        return Selection(given)
    except TypeError as error:
        raise IllegalArgument(f"tags={given!r}: {error}") from None


def split_options(system, verb, kwargs) -> tuple:
    """``(options, inputs)``: the keywords `kwargs` of `verb` split into the verb's options and its
    inputs. An option of another verb is refused, naming the verbs that take it; a keyword that is
    no option and no field or slot of `system` (a dotted path is an input, checked as one) is
    refused, naming it."""
    own = verb_inputs(system)
    options, inputs = {}, {}
    taken = VERB_OPTIONS[verb]
    for key, value in kwargs.items():
        if key in taken:
            options[key] = value
        elif key in OPTIONS:
            others = [v for v, names in VERB_OPTIONS.items() if key in names]
            does = "does not solve" if verb == "eval" else f"takes no {key}="
            raise IllegalArgument(
                f"{key}=: {verb} {does}; {key}= is an option of {' and '.join(others)}"
            )
        elif "." in key or "," in key or key in own:
            inputs[key] = value
        else:
            raise unknown_keyword(system, verb, key)
    return options, inputs


def unknown_keyword(system, verb, key) -> IllegalArgument:
    """the refusal of the keyword `key` at `verb`: no option of it, and no field or slot of `system`; the
    option or the field nearest to it is named"""
    close = nearest(key, [*VERB_OPTIONS[verb], *sorted(verb_inputs(system))])
    near = f": did you mean {close}=?" if close else ""
    return IllegalArgument(
        f"{key}=: {type(system).__name__} has no field or slot {key!r}, and {key} is no option of "
        f"{verb}{near} (its options: {', '.join(VERB_OPTIONS[verb])})"
    )


def verb_inputs(system) -> frozenset:
    """the names of `system`'s fields and slots: what a verb takes as an input by name (its own tag says
    nothing in its problems)"""
    import attrs

    return (frozenset(attrs.fields_dict(type(system))) | frozenset(system.slots_attributes())) - {"tag"}


def parse_default(key, defaults, input_dict, rmv=False):
    """``(option, False)``: the option given for `key` in `input_dict` (popped with `rmv`), a string
    split into names; else ``(the default, True)`` where `defaults` has one; else ``(None, None)``"""
    if key in input_dict:
        if not rmv:
            option = input_dict.get(key)
        else:
            option = input_dict.pop(key)
        if option is None:
            return option, False

        elif isinstance(option, (int, float, bool)):
            return option, False

        elif isinstance(option, str):
            option = split_top(option)  # (an expression's own commas are not names')

        if isinstance(option, (list, tuple)):  # names, without the spaces around them
            option = [o.strip() if isinstance(o, str) else o for o in option]
        return option, False

    elif key in defaults:
        return defaults[key], True

    return None, None


def get_extra_kws(
    kwargs,
    _check_keys: dict = slv_dflt_options,
    rmv=False,
    use_defaults=True,
):
    """extracts the tag input from the kwargs"""
    _check_keys = _check_keys.copy()
    cur_in = kwargs
    output = {}
    for p, dflt in _check_keys.items():
        val, is_dflt = parse_default(p, _check_keys, cur_in, rmv=rmv)
        if not is_dflt:
            output[p] = val
        elif use_defaults:
            output[p] = val
        if rmv:
            cur_in.pop(p, None)
    return output
