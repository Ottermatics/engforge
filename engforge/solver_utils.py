from engforge.system_reference import *
from engforge.logging import LoggingMixin

# from engforge.execution_context import *
import inspect

import numpy as np
import scipy.optimize as sciopt
import fnmatch


class SolverUtilLog(LoggingMixin):
    pass


log = SolverUtilLog()


# Constraints of a problem. Each is ``{"type": "eq" | "ineq", "value": f}`` where ``f()`` reads
# the constraint off the system as it is now. The problem evaluates them together with its
# objective, once per x (drivers.solve_min).
def ref_to_val_constraint(
    system,
    comp,
    ctx,
    Xrefs,
    var_ref,
    kind,
    val,
):
    """takes a var reference and a value and returns a function that can be used as a constraint for min/max cases. The function will be a function of the comp and the info dictionary. The function will return the difference between the var value and the value."""
    p = var_ref
    if isinstance(val, Ref):
        if kind == "min":
            fun = lambda comp, prob: p.value(comp, prob) - val.value(comp, prob)
        else:
            fun = lambda comp, prob: val.value(comp, prob) - p.value(comp, prob)
        fun.__name__ = f"REF{val.comp}.{kind}.{p.key}"
        ref = Ref(val.comp, fun)

    # Function Case
    elif callable(val):
        if kind == "min":
            fun = lambda comp, prob: p.value(comp, prob) - val(comp, prob)
        else:
            fun = lambda comp, prob: val(comp, prob) - p.value(comp, prob)
        fun.__name__ = f"REF.{kind}.{val.__name__}"
        ref = Ref(p.comp, fun)  # comp shouldn't matter

    elif isinstance(val, (int, float)):
        if kind == "min":
            fun = lambda comp, prob: p.value(comp, prob) - val
        else:
            fun = lambda comp, prob: val - p.value(comp, prob)
        fun.__name__ = f"REF.{kind}.{val}"
        ref = Ref(p.comp, fun)  # comp shouldn't matter
    else:
        raise ValueError(f"bad constraint value: {val}")

    return create_constraint(system, comp, Xrefs, "ineq", ref, ctx)


def create_constraint(system, comp, Xref, contype: str, ref, prob):
    """one constraint of a problem from the reference `ref` that computes it: ``value()`` is
    ``ref.value(comp, prob)`` read off the system as it is now"""
    assert contype in (
        "eq",
        "ineq",
    ), f"bad constraint type: {contype}"

    if comp.log_level < 5:
        comp.debug(f"create constraint {contype} {ref}")

    def value():
        return ref.value(comp, prob)

    value.__name__ = f"const_{contype}_{ref.comp.classname}_{ref.key}"
    return {"type": contype, "value": value}


def run_minimizer(objective, Xo, vars, constraints=(), **kw):
    """hand a problem already written as functions of x to scipy: `scipy.optimize.minimize`, or
    differential evolution over the bounds when ``method="differential_evolution"``

    :param objective: f(x) to minimize
    :param Xo: the starting x, in the order of `vars`
    :param vars: the names of the unknowns
    :param constraints: scipy constraint dicts, ``{"type": "eq" | "ineq", "fun": g(x)}``
    """
    kw.pop("info", None)  # the constraint names travel with the problem's constraints
    if kw.get("method") == "differential_evolution":
        return global_search(objective, Xo, vars, constraints=constraints, **kw)
    return sciopt.minimize(objective, Xo, constraints=constraints, **kw)


def global_search(Fc, Xo, vars, bounds=None, constraints=(), tol=None, options=None, **kw):
    """`scipy.optimize.differential_evolution` over the problem's bounds, seeded with the current
    state (a member of its first population) and polished locally. Its options are differential
    evolution's own, refused by name where it takes no such keyword; a first population given by the
    unknowns' paths (`_population`) is evaluated as given, the current state not put in it. The
    engine's SLSQP-style constraint dicts become NonlinearConstraints.
    """
    bounds = bounds or [[None, None]] * len(vars)
    open_ = [v for v, (lo, hi) in zip(vars, bounds) if lo is None or hi is None]
    if open_:
        raise ValueError(f"search needs a min and a max on every unknown; missing on {open_}")
    cons = [
        sciopt.NonlinearConstraint(c["fun"], 0.0, 0.0 if c["type"] == "eq" else np.inf)
        for c in constraints or ()
    ]
    opts = dict(options or {})
    check_search_options(opts)
    if tol is not None:
        opts.setdefault("tol", tol)
    lo, hi = np.array(bounds, dtype=float).T
    x0 = np.clip(np.asarray(Xo, dtype=float), lo, hi)
    if opts.get("init") is not None and not isinstance(opts["init"], str):
        opts["init"], x0 = _population(opts["init"], vars), None  # (the population as given)
    return sciopt.differential_evolution(
        Fc, bounds=bounds, x0=x0, constraints=cons or (), **opts
    )


def check_search_options(options):
    """refuse an option of a search that differential evolution takes no keyword for, naming the ones it
    takes (``seed`` and ``rng`` are one: scipy takes either)"""
    from scipy.optimize import differential_evolution

    from engforge.problem.options import IllegalArgument

    takes = set(inspect.signature(differential_evolution).parameters) | {"seed", "rng"}
    takes -= {"func", "bounds", "args", "constraints", "x0"}
    bad = sorted(set(options or ()) - takes)
    if bad:
        raise IllegalArgument(
            f"config options {', '.join(map(repr, bad))}: differential evolution takes no such option; it "
            f"takes {', '.join(sorted(takes))}"
        )


def _population(init, names) -> np.ndarray:
    """a first population of a search given by the unknowns' paths, ``{name: [values]}``, as the array
    differential evolution takes (a row per member, the unknowns in the order of `names`). Anything
    else (a positional array, whose columns would be the unknowns by an order of the engine's) is
    refused, naming that spelling"""
    from collections.abc import Mapping

    from engforge.problem.options import IllegalArgument

    spelled = "config={'options': {'init': {" + ", ".join(f"{n!r}: [...]" for n in names) + "}}}"
    if not isinstance(init, Mapping):
        raise IllegalArgument(
            f"init: a first population is given by the unknowns' paths, a list of values for each: "
            f"{spelled} (or a method of differential evolution's own, 'latinhypercube', 'sobol', "
            f"'halton', 'random')"
        )
    extra = [str(k) for k in init if k not in names]
    missing = [n for n in names if n not in init]
    if extra or missing:
        said = [f"{', '.join(extra)} names no unknown of the search"] if extra else []
        said += [f"no values for {', '.join(missing)}"] if missing else []
        raise IllegalArgument(f"init: {'; '.join(said)}. Its unknowns: {', '.join(names)}: {spelled}")
    columns = [np.asarray(init[n], dtype=float).ravel() for n in names]
    sizes = sorted({len(c) for c in columns})
    if len(sizes) > 1 or sizes[0] < 5:
        raise IllegalArgument(
            f"init: a value for each member of the population, the same number for each unknown and at "
            f"least 5 (differential evolution's least): "
            f"{', '.join(f'{n} {len(c)}' for n, c in zip(names, columns))}"
        )
    return np.column_stack(columns)


def handle_normalize(norm, Xref, Yref):
    """return the Y-objective weight vector (X-normalization is not applied)."""
    if norm is None or isinstance(norm, (list, tuple, np.ndarray)):
        return np.ones(len(Yref))
    elif isinstance(norm, (dict)):
        return np.array([norm[p] if p in norm else 1 for p in Yref])
    return np.ones(len(Yref))


# Parsing Utilities
def arg_var_compare(var, seq):
    if "*" in seq:
        return fnmatch.fnmatch(var, seq)
    else:
        return var == seq


def str_list_f(out: list, sep=","):
    """a comma separated string, or a list, of names (combos, variables) as a list of the names
    without the spaces around them; anything else as it is"""
    if isinstance(out, str):
        out = out.split(sep)
    if isinstance(out, (list, tuple)):
        return [o.strip() if isinstance(o, str) else o for o in out]
    return out


def ext_str_list(extra_kw, key, default=None):
    if key in extra_kw:
        out = extra_kw[key]
        return str_list_f(out)
    else:
        out = default
    return out


def _named(name, entries) -> bool:
    """an entry of `entries` is `name`, or a pattern (``*``) that matches it"""
    return isinstance(name, str) and any(isinstance(e, str) and arg_var_compare(name, e) for e in entries)


def _tags(inst) -> list:
    """the combos a declaration is tagged with (an untagged signal: ``*``, in every problem)"""
    from engforge.attr_signals import SignalInstance

    if isinstance(inst, SignalInstance) and not inst.signal.tagged:
        return ["*"]
    return [t for t in str_list_f(getattr(inst, "combos", None) or []) if isinstance(t, str)]


def left_out(name, tags, extra_kw) -> bool:
    """an exclusion of ``combos=`` (``!x``) matches the name `name` or one of the `tags`"""
    from engforge.problem.graph import _matches, _selection_key

    leave = _selection_key(extra_kw or {})[1]
    if not leave:
        return False
    return _named(name, leave) or any(_matches(t, g) for t in tags for g in leave)


def named_in_full(name, extra_kw) -> bool:
    """an entry of ``combos=`` is `name` itself (no pattern): what takes an inactive declaration"""
    from engforge.problem.graph import _selection_key

    return name in _selection_key(extra_kw or {})[0]


def named_by(name, extra_kw) -> bool:
    """an entry of ``combos=`` is `name`, or a pattern that matches it"""
    from engforge.problem.graph import _selection_key

    return _named(name, _selection_key(extra_kw or {})[0])


def switched_off(var_name, solver_inst, extra_kw) -> bool:
    """whether the options `extra_kw` switch the declaration `solver_inst` (`var_name`: its name in
    the problem) off: an exclusion of ``combos=`` (``!x``) matches its name or one of its tags, or
    it is declared ``active=False`` and no entry is its name in full"""
    if left_out(var_name, _tags(solver_inst), extra_kw):
        return True
    return not solver_inst.is_active(False) and not named_in_full(var_name, extra_kw)


def combo_filter(attr_name, var_name, solver_inst, extra_kw, combos=None, taken=None) -> bool:
    """whether a problem with the options `extra_kw` takes the declaration `solver_inst` under the
    name `var_name` (its path in the problem): an exclusion of ``combos=`` (``!x``) that matches its
    name or one of its tags leaves it out; otherwise an active declaration is taken where an entry
    matches one of its tags (`taken`, when the problem graph answered it: ``graph.takes``) or its
    name, and an inactive one (``active=False``) only where an entry is its name, in full"""
    from engforge.attr_solver import SolverInstance
    from engforge.attr_dynamics import IntegratorInstance
    from engforge.attr_signals import SignalInstance

    if extra_kw is None:
        extra_kw = {}
    if not isinstance(solver_inst, (SolverInstance, IntegratorInstance, SignalInstance)):
        return not left_out(var_name, [], extra_kw)  # (a state-space part's states: no tags)
    if switched_off(var_name, solver_inst, extra_kw):
        return False
    if not solver_inst.is_active(False):
        return True  # (named in full)
    outc = taken if taken is not None else filter_combos(var_name, solver_inst, extra_kw, combos)
    fin = bool(outc) or named_by(var_name, extra_kw)
    if not fin:
        log.debug(f"filter: {var_name:>20} {attr_name:>15}| not taken")
    return fin


def procedure_taken(name, combos, extra_kw, taken=None) -> bool:
    """whether a problem with the options `extra_kw` runs the procedure `name` (its dotted name)
    tagged with `combos` (None: untagged, in every problem): left out by an exclusion that matches
    its name or a tag, else taken by a tag (`taken`, when the problem graph answered it) or by its
    name"""
    tags = ["*"] if combos is None else [t for t in str_list_f(combos) if isinstance(t, str)]
    if left_out(name, tags, extra_kw):
        return False
    if combos is None:
        return True
    hit = taken if taken is not None else filter_combos(name, None, extra_kw, combos)
    return bool(hit) or named_by(name, extra_kw)


# filters return true for items they want to remove
def filter_combos(var, inst, extra_kw=None, combos_in=None):
    from engforge.attr_solver import SolverInstance
    from engforge.attr_dynamics import IntegratorInstance
    from engforge.attr_signals import SignalInstance

    # not considered

    if log.log_level <= 2:
        log.info(f"checking combos: {var} {inst} {extra_kw} {combos_in}")

    # an untagged signal is physics, part of every problem (like an untagged procedure)
    if isinstance(inst, SignalInstance) and not inst.signal.tagged:
        return True

    # gather combos either given or not
    if combos_in is None and not isinstance(
        inst, (SolverInstance, IntegratorInstance, SignalInstance)
    ):
        return True
    elif combos_in:
        combos = combos_in
    else:
        combos = str_list_f(getattr(inst, "combos", "default"))

    # parse extra kwargs
    groups = ext_str_list(extra_kw, "combos", "")
    if groups is None:
        return True  # (combos=None: every declaration)

    if not combos:
        log.info(f"no combos for {var} {combos} {groups}")
        return None  # no combos to filter to match, its permanent

    # taken when one of its combos is and an exclusion names none (the problem graph's combo index)
    from engforge.problem.graph import graph

    if any(graph.combo_left_out(extra_kw, combo) for combo in combos):
        return False
    return any(graph.combo_taken(extra_kw, combo) for combo in combos)
