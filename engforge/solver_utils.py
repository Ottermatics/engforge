from engforge.system_reference import *
from engforge.logging import LoggingMixin

# from engforge.execution_context import *
import inspect

import numpy as np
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
    contype="ineq",
    return_ref=False,
    *args,
    **kwargs,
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

    if return_ref:
        return ref

    return create_constraint(system, comp, Xrefs, contype, ref, ctx, *args, **kwargs)


def create_constraint(system, comp, Xref, contype: str, ref, prob, *args, **kwargs):
    """one constraint of a problem from the reference `ref` that computes it: ``value()`` is
    ``ref.value(comp, prob)`` read off the system as it is now"""
    assert contype in (
        "eq",
        "ineq",
    ), f"bad constraint type: {contype}"

    if comp.log_level < 5:
        comp.debug(f"create constraint {contype} {ref} {args} {kwargs}")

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


def combo_filter(attr_name, var_name, solver_inst, extra_kw, combos=None, taken=None) -> bool:
    """whether a problem with the options `extra_kw` takes the declaration `solver_inst` under the
    name `var_name`: it is active (or activated), its combos are taken (`taken`, when the problem
    graph answered it: ``graph.takes``), and its name passes ``slv_vars``"""
    from engforge.attr_signals import SignalInstance

    # TODO: allow solver_inst to be None for dyn-classes
    # proceed to filter active items if vars / combos inputs is '*' select all, otherwise discard if not active
    # corresponds to problem.options.slv_dflt_options
    if extra_kw is None:
        extra_kw = {}

    outa = True
    if extra_kw.get("only_active", True):
        outa = filt_active(var_name, solver_inst, extra_kw=extra_kw, dflt=False)
        if not outa:
            log.msg(
                f"filt not active: {var_name:>10} {attr_name:>15}| C:{False}\tV:{False}\tA:{False}\tO:{False}"
            )
            return False

    both_match = extra_kw.get("both_match", True)
    # Otherwise look at the combo filter, its its false return that
    outc = taken if taken is not None else filter_combos(var_name, solver_inst, extra_kw, combos)
    if isinstance(solver_inst, SignalInstance):
        # combos (and deactivate=, above) say which signals exist; slv_vars chooses unknowns
        return bool(outc)
    outp = None

    # if the combo filter didn't explicitly fail, check the var filter
    if (outc and both_match) or (not outc and not both_match):
        outp = filter_vals(var_name, solver_inst, extra_kw)
        if log.log_level <= 2:
            log.msg(f"both match? {var_name:>20}| {outp} {outc}")

        if both_match:
            outr = all((outp, outc))
        else:
            outr = any((outp, outc))
    else:
        if log.log_level <= 2:
            log.msg(f"initial match: {var_name:>20}| {outc}")
        outr = outc

    fin = bool(outr) and outa

    if not fin:
        log.debug(
            f"filter: {var_name:>20} {attr_name:>15}| C:{outc}\tV:{outp}\tA:{outa}\tO:{fin}"
        )
    elif fin:
        log.debug(
            f"filter: {var_name:>20} {attr_name:>15}| C:{outc}\tV:{outp}\tA:{outa}\tO:{fin}| {combos}"
        )

    return fin


# filters return true for items they want to remove
def filter_combos(var, inst, extra_kw=None, combos_in=None):
    from engforge.attr_solver import SolverInstance
    from engforge.attr_dynamics import IntegratorInstance
    from engforge.attr_signals import SignalInstance

    # not considered

    if log.log_level <= 2:
        log.info(f"checking combos: {var} {inst} {extra_kw} {combos_in}")

    # an untagged signal is physics, part of every problem (like an untagged procedure);
    # deactivate= still drops it by name (filt_active)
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
    bm = extra_kw.get("both_match", True)
    if groups is None:
        return bm if bm is True else None

    if not combos:
        log.info(f"no combos for {var} {combos} {groups}")
        return None  # no combos to filter to match, its permanent

    # taken when one of its combos is (the problem graph's combo index)
    from engforge.problem.graph import graph

    return any(graph.combo_taken(extra_kw, combo) for combo in combos)


def filter_vals(var, inst, extra_kw=None):
    from engforge.attr_solver import SolverInstance
    from engforge.attr_dynamics import IntegratorInstance
    from engforge.attr_signals import SignalInstance

    groups = ext_str_list(extra_kw, "slv_vars", "")
    if groups is None:
        return True  # no var filter!

    if log.log_level <= 2:
        log.info(f"checking vals: {var} {inst} {extra_kw}")

    # vars not considered (a state-space part's states are: `engforge.binding.STATE_SPACE`)
    if not (
        isinstance(inst, (SolverInstance, IntegratorInstance, SignalInstance))
        or getattr(inst, "_state_space", False)
    ):
        return True

    # check values, and filters
    initial_match = [grp for grp in groups if arg_var_compare(var, grp)]
    if log.log_level < 2:
        log.msg(f"initial match: {var} in {initial_match}")

    if not any(initial_match):
        if log.log_level < 3:
            log.msg(f"skip {var}: nothing")
        return False
    return True


def filt_active(var, inst, extra_kw=None, dflt=False):
    from engforge.attr_solver import SolverInstance
    from engforge.attr_dynamics import IntegratorInstance
    from engforge.attr_signals import SignalInstance

    # not considered
    if not isinstance(inst, (SolverInstance, IntegratorInstance, SignalInstance)):
        return True

    activate = ext_str_list(extra_kw, "activate", [])
    deactivate = ext_str_list(extra_kw, "deactivate", [])

    act = inst.is_active(dflt)  # default is inclusion boolean

    # check for possibilities of activation
    if not act and not activate:
        if log.log_level < 3:
            log.msg(f"skip {var}: not active")
        return False  # shortcut
    if activate and any(arg_var_compare(var, grp) for grp in activate):
        if log.log_level < 3:
            log.msg(f"{var} activated!")
        return True
    if deactivate and any(arg_var_compare(var, grp) for grp in deactivate):
        if log.log_level < 3:
            log.msg(f"{var} deactivated!")
        return False
    log.msg(f"{var} is active={act}!")
    return act
