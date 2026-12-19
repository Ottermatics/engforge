"""The cache audit: with ``ENGFORGE_CACHE_AUDIT=1`` (read when engforge
is imported) or `audit(True)`, every hit of a cached getter (``@system_property(cache=True)``) also
recomputes the value and compares it with the one the cache served.

- The recompute runs in a scope that is put back (inside a problem) and the cache's token is taken
  again, so a getter that writes behaves the same with the switch on; a recompute that wrote is
  the finding "getter writes".
- NaN equals NaN.
- A stale value inside a problem is collected on that problem and raised (`CacheAuditError`) when
  it ends, because an error inside a getter while a row is recorded is swallowed; outside any
  problem it is raised at once.
- It is a hook on a cached getter's hit (``engforge.properties._audit_hit``): a property's read is
  not swapped, and a getter that caches nothing is not touched. Off, a hit costs what it costs.
"""

import numpy as np


class CacheAuditError(AssertionError):
    """a cached getter served a value its recompute does not give (or a recompute wrote)"""


def auditing() -> bool:
    """the audit is on"""
    from engforge import properties

    return properties._audit_hit is not None


def audit(on: bool):
    """turn the audit of a cached getter's hits on or off"""
    from engforge import properties

    properties._audit_hit = _check_hit if on else None


def _same(a, b, depth=0) -> bool:
    """two values a getter gave are the same: NaN equals NaN, in a container too; a pandas object
    by its `equals`, an array element by element"""
    if a is b:
        return True
    if depth > 32:
        return False
    equals = getattr(a, "equals", None)
    if callable(equals) and type(a) is type(b):  # pandas: NaN in the same place is equal
        try:
            return bool(equals(b))
        except Exception:
            return False
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(a, b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and type(a) is type(b):
        return len(a) == len(b) and all(_same(x, y, depth + 1) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], depth + 1) for k in a)
    try:
        if bool(a == b):
            return True
    except Exception:
        return False
    try:
        if a != a and b != b:  # NaN and NaN
            return True
    except Exception:
        return False
    # a value whose type compares by identity (a function, or a freshly built object like an
    # interp1d) can never equal a distinct recompute, so the audit cannot judge it and does not
    # flag it (a scalar -- int, float, str -- defines __eq__, so it is still compared above)
    if type(a) is type(b) and (callable(a) or type(a).__eq__ is object.__eq__):
        return True
    return False


def _check_hit(prop, instance, value):
    """a hit of the cached getter `prop` on `instance`, which served `value`: recompute it where
    nothing is kept and compare"""
    # (resolved here: the audit may be switched on while engforge is still importing)
    from engforge.problem_graph import graph
    from engforge import configuration

    u = instance.__dict__.get("_uid")
    probs = graph.membership.get(u) if u is not None else None
    problem = probs[-1] if probs else None
    stamp = graph.stamp
    if problem is not None:
        entries = configuration.scope_open(problem)
        try:
            fresh = prop.fget(instance)
            wrote = graph.stamp != stamp
        finally:
            configuration.scope_close(entries, revert=True)
    else:
        # outside a problem there is no change log (a write is logged only for a member of an
        # open problem), so the recompute's writes are snapshotted and put back by hand
        try:
            snap = [(c, dict(c.__dict__)) for _, c in graph.walk(instance)]
        except Exception:
            snap = [(instance, dict(instance.__dict__))]
        fresh = prop.fget(instance)
        wrote = graph.stamp != stamp
        if wrote:
            for comp, saved in snap:
                comp.__dict__.clear()
                comp.__dict__.update(saved)
    setattr(instance, prop.token_var, graph.version(instance))  # the audit did not stale it
    findings = []
    if not _same(value, fresh):
        findings.append(
            f"{instance.identity}.{prop.gname}: the cache served {value!r}, its recompute gives "
            f"{fresh!r} (what it reads changed and the cache was not told)"
        )
    if wrote and getattr(prop, "_audit_said_writes", None) is not instance:
        prop._audit_said_writes = instance  # (once per getter and object in a row)
        findings.append(f"{instance.identity}.{prop.gname}: getter writes (its recompute wrote a field)")
    if findings:
        mismatch = [f for f in findings if "getter writes" not in f]
        if problem is None:
            raise CacheAuditError("\n".join(findings))  # at once: mismatch and/or a write
        else:
            problem.__dict__.setdefault("_audit_findings", []).extend(mismatch)


def raise_findings(problem):
    """raise what the audit collected on `problem` as it ends (and forget it)"""
    found = problem.__dict__.pop("_audit_findings", None)
    if found:
        lines = list(dict.fromkeys(found))
        raise CacheAuditError(f"{len(lines)} stale cached value(s):\n  " + "\n  ".join(lines))
