from engforge.logging import LoggingMixin

import inspect

import numpy as np
import scipy.optimize as sciopt


class SolverUtilLog(LoggingMixin):
    pass


log = SolverUtilLog()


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
        raise ValueError(
            f"search needs a min and a max on every unknown, each a number (a path, an expression or a "
            f"function is read at each x and bounds no search); missing on {open_}"
        )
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

