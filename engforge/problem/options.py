"""The options a problem's run and a verb take: the defaults of each, the options removed in 1.0
(refused by name), how options are read out of what a verb is given (`get_extra_kws`), the error a
problem raises (`IllegalArgument`), and the problem log."""

import itertools

import attrs

from engforge.expressions import split_top
from engforge.logging import LoggingMixin


class ProbLog(LoggingMixin):
    pass


log = ProbLog()


_ids = itertools.count(1)  # a run's _problem_id and session_id: counted, unique in the process


class IllegalArgument(Exception):
    """a problem cannot run as it is given: an option, an input or a state it refuses"""


# The KW Defaults for Solver via kw_dict
# IMPORTANT:!!! these group parameter names by behavior, they are as important as the following class, add/remove variables with caution
# these choices affect how solver-items are selected and added to the solver
slv_dflt_options = dict(
    combos="default",
    ign_combos=None,
    only_combos=None,
    slv_vars="*",
    add_vars=None,
    only_active=True,
    activate=None,
    deactivate=None,
    dxdt=None,
    weights=None,
    both_match=True,
    # the unknowns, the objective and the equations named at the call, by path: each one given
    # replaces that part of what the combos select (compiled._named_at_call)
    vars=None,
    obj=None,
    kind=None,  # of the objective named with obj=: "min" (default) or "max"
    zeros=None,
)
#: the options of a run (a `Scope`): how it closes, fails and settles, and what its solver is given.
#: Where one is not given a run reads `Scope`'s class attribute of that name (None where it has none)
RUN_OPTIONS = frozenset(
    (
        "revert",
        "fail_revert",
        "exit_on_failure",
        "opt_fail",
        "success_thresh",
        "run_solver",
        "min_kw",
        "run_config",
        "settle_tol",
        "record_rows",
        "tally",
    )
)

# options removed in 1.0: refused by name, so code written for them fails instead of running
# differently (a problem otherwise passes options it does not know on, or drops them)
REMOVED_OPTIONS = {
    "revert_last": "use revert=",
    "revert_every": "use revert= on a block, carry= on a verb",
    "pre_exec": "procedures run on every evaluation",
    "post_exec": "use @Solver.procedure(mode='post')",
    "post_callback": "use @Solver.procedure(mode='post')",
    "cb": "use @Solver.procedure(mode='post')",
    "copy_system": "a problem puts back what it changed",
    "enter_refresh": "a problem is built again when its structure changes",
    "Xnew": "write the values inside the block: it puts them back",
    "ctx_fail_new": "fail_revert= decides what an error puts back",
    "persist": "revert=False keeps what the block changed",
    "print_kw": "read the Result the run returns",
    "ign_vars": "name the unknowns to take in slv_vars= or vars=",
    "only_vars": "name the unknowns to take in slv_vars= or vars=",
    "add_obj": "it did nothing: an objective is selected by combos= or named with obj=",
    "save_mode": "a row holds every value of the system",
    "observe": "map a run with engforge.mapping()",
    "level_name": "a problem's run is named by its problem's verb",
    "save_on_exit": "a block records no row as it closes: call save_data() in it",
}


def refuse_removed_options(system, options=(), mixed=()):
    """raise for an option removed in 1.0: any of `options`, and any key of `mixed` (options and
    inputs together) that is not a field or a slot of `system` (a field named `cb` is an input)"""
    removed = [k for k in options if k in REMOVED_OPTIONS]
    named = [k for k in mixed if k in REMOVED_OPTIONS]
    if named:
        own = set(attrs.fields_dict(type(system))) | set(system.slots_attributes())
        removed += [k for k in named if k not in own]
    if removed:
        raise IllegalArgument(
            "removed in engforge 1.0: "
            + "; ".join(f"{k} ({REMOVED_OPTIONS[k]})" for k in sorted(set(removed)))
        )


#: what the root context of a problem takes as its options (Scope.__init__ and
#: establish_system): the rest of what a verb is given is its input matrix
ROOT_OPTIONS = frozenset(slv_dflt_options) | RUN_OPTIONS | {"root", "min_kw", "dxdt"}
#: options that say which declarations exist (signals, procedures, ...): every verb takes them
SELECTION_OPTIONS = ("combos", "ign_combos", "only_combos", "activate", "deactivate", "only_active")
#: options that select or configure a solver: `eval` does not solve and refuses them
SOLVER_ONLY = tuple(k for k in slv_dflt_options if k not in SELECTION_OPTIONS) + (
    "scope",
    "config",
    "run_config",
    "min_kw",
    "opt_fail",
    "success_thresh",
)
#: options that name things: their names may be given as any iterable (dict keys, an array, a
#: generator), read as a list by `establish_system`
NAME_OPTIONS = (
    "combos",
    "ign_combos",
    "only_combos",
    "slv_vars",
    "activate",
    "deactivate",
)
#: what each verb takes besides its inputs and its root's options (an input when the system has a
#: field or a slot of that name: given in the verb's `inputs=` dict, or at a call)
_EVERY_VERB = ("carry", "sequence", "inputs")
VERB_OPTIONS = {
    "eval": _EVERY_VERB,
    "solve": _EVERY_VERB + ("scope", "config"),
    "search": _EVERY_VERB + ("scope", "config"),
    "simulate": _EVERY_VERB + ("dt", "endtime", "time", "integrator"),
}


def parse_default(key, defaults, input_dict, rmv=False, empty_str=True):
    """``(option, False)``: the option given for `key` in `input_dict` (popped with `rmv`), a string
    split into names; else ``(the default, True)`` where `defaults` has one; else ``(None, None)``"""
    if key in input_dict:
        # kwargs will no longer have key!
        if not rmv:
            option = input_dict.get(key)
        else:
            option = input_dict.pop(key)
        if option is None:
            return option, False

        elif isinstance(option, (int, float, bool)):
            return option, False

        elif isinstance(option, str):
            if not empty_str and not option:
                return None, False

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
    """extracts the combo input from the kwargs"""
    # extract combo input
    if not _check_keys:
        return {}
    _check_keys = _check_keys.copy()
    # TODO: allow extended check_keys / defaults to be passed in, now every value in check_keys has a default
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

    # copy from data
    filtr = dict(
        list(
            filter(
                lambda kv: kv[1] is not None or kv[0] in _check_keys,
                output.items(),
            )
        )
    )
    return filtr
