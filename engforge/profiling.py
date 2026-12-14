"""The profile of an observed run (design 5.10): what its getters cost, and what caching would have
done under each rule. Advisory: nothing here changes how anything is cached.

- per getter: calls, seconds, and for a cached getter its first computes, hits and recomputes;
- per rule, every getter treated as cached: ``today`` (a value is current while nothing the
  getter's object reaches is written: the engine's rule), ``pessimistic`` and ``optimistic`` (while
  nothing the getter depends on in the map of that stance is written): how many calls it would
  have recomputed, how many values it would hold, and how many times it would have served a value
  that differs from the one the call computed (``wrong``);
- the settle passes run; the cost of a cache hit measured in the run, and the getters cheaper
  than a hit (caching them costs more than it saves).

Times are taken under observation and include the marks.
"""

import bisect
import collections

import networkx as nx
import pandas as pd

RULES = ("today", "pessimistic", "optimistic")


def _same(a, b) -> bool:
    try:
        return bool(a == b) or (a != a and b != b)
    except Exception:
        return a is b


class Profile:
    """`getters` (DataFrame by getter path: calls, seconds, mean, first, hits, recomputes), `rules`
    (DataFrame by rule: recomputes, held, wrong), `passes` run, `needed` (the passes the dependency
    order needs: one per settle where it is a chain; None where the map finds a loop, which is
    iterated), `hit_cost` (seconds, or None) and `cheaper_than_a_hit` (getter paths); ``str(profile)``
    prints them"""

    def __init__(self, getters, rules, passes, needed, hit_cost, cheaper):
        self.getters, self.rules, self.passes, self.needed = getters, rules, passes, needed
        self.hit_cost, self.cheaper_than_a_hit = hit_cost, cheaper

    def __repr__(self):
        return f"<profile: {len(self.getters)} getters, {self.passes} passes>"

    def __str__(self):
        needed = "iterated (a loop)" if self.needed is None else f"{self.needed} needed by the order (a chain)"
        lines = [f"passes run   {self.passes}; {needed}"]
        if self.hit_cost is not None:
            lines.append(f"cache hit    {self.hit_cost * 1e6:.2f} us measured")
        if self.cheaper_than_a_hit:
            lines.append("cheaper than a hit: " + ", ".join(self.cheaper_than_a_hit))
        lines.append(self.rules.to_string())
        lines.append(self.getters.to_string())
        return "\n".join(lines)


def make_profile(result) -> Profile:
    """the profile of an observed `result` (``observe=True``): see the module"""
    from engforge.problem_graph import graph

    obs = result.observation
    system = result.system
    paths = graph.paths(system)

    def label(obj, name):
        prefix = paths.get(id(obj))
        prefix = f"<{type(obj).__name__}>" if prefix is None else prefix
        return f"{prefix}.{name}" if prefix else name

    # per getter
    rows = collections.OrderedDict()
    for obj, name, value, took, start, end, cache in obs.calls:
        row = rows.setdefault(label(obj, name), {"calls": 0, "seconds": 0.0, "first": 0, "hits": 0, "recomputes": 0})
        row["calls"] += 1
        row["seconds"] += took
        if cache == "first":
            row["first"] += 1
        elif cache == "hit":
            row["hits"] += 1
        elif cache == "recompute":
            row["recomputes"] += 1
    getters = pd.DataFrame.from_dict(rows, orient="index") if rows else pd.DataFrame(
        columns=["calls", "seconds", "first", "hits", "recomputes"]
    )
    if len(getters):
        getters.insert(2, "mean", getters["seconds"] / getters["calls"])

    # the values that changed, by tick: the writes, and the put-backs (no writes of the model, but
    # a cache must see them)
    key_of = lambda obj: (getattr(obj, "__dict__", None) or {}).get("_uid", ("object", id(obj)))
    changed = [(t, key_of(o), f) for t, (m, o, f, ch) in zip(obs.ticks, obs) if ch]
    changed += [(t, key_of(o), f) for t, o, f in obs.putbacks]
    changed.sort(key=lambda c: c[0])

    def positions(depends):
        """the ticks of the changed values `depends(uid, field)` admits, sorted"""
        return [t for t, u, f in changed if depends(u, f)]

    maps = {
        "pessimistic": graph.map(system, stance="pessimistic"),
        "optimistic": graph.map(system, stance="optimistic"),
    }
    ancestors = {}

    def map_deps(stance, u, name):
        m = maps[stance]
        node = (u, name)
        if node not in m:
            return frozenset()
        cached = ancestors.get((stance, node))
        if cached is None:
            cached = ancestors[(stance, node)] = frozenset(
                a for a in nx.ancestors(m, node) if m.nodes[a].get("kind") in ("field", "slot")
            )
        return cached

    by_getter = collections.defaultdict(list)
    for call in obs.calls:
        by_getter[(id(call[0]), call[1])].append(call)

    totals = {rule: {"recomputes": 0, "held": 0, "wrong": 0} for rule in RULES}
    for (_, name), calls in by_getter.items():
        obj = calls[0][0]
        u = key_of(obj)
        reach = graph.reach(u) if not isinstance(u, tuple) else frozenset({u})
        rules = {
            "today": lambda wu, wf, reach=reach: wu in reach,
            "pessimistic": (lambda deps: lambda wu, wf: (wu, wf) in deps or (wf is None and any(d[0] == wu for d in deps)))(
                map_deps("pessimistic", u, name)
            ),
            "optimistic": (lambda deps: lambda wu, wf: (wu, wf) in deps or (wf is None and any(d[0] == wu for d in deps)))(
                map_deps("optimistic", u, name)
            ),
        }
        calls = sorted(calls, key=lambda c: c[4])
        for rule, depends in rules.items():
            hits = positions(depends)
            held, held_at = None, None
            for _, _, value, _, start, end, _ in calls:
                if held_at is not None:
                    j = bisect.bisect_right(hits, held_at)  # a change after the value was held,
                    stale = j < len(hits) and hits[j] <= start  # before this call began
                    if not stale:
                        if not _same(held[0], value):
                            totals[rule]["wrong"] += 1
                        continue
                totals[rule]["recomputes"] += 1
                held, held_at = (value,), end
            totals[rule]["held"] += 1
    rules = pd.DataFrame.from_dict(totals, orient="index")[["recomputes", "held", "wrong"]]

    hit_times = [c[3] for c in obs.calls if c[6] == "hit"]
    hit_cost = sum(hit_times) / len(hit_times) if hit_times else None
    cheaper = []
    if hit_cost is not None:
        computed = collections.defaultdict(list)
        for obj, name, value, took, start, end, cache in obs.calls:
            if cache != "hit":
                computed[label(obj, name)].append(took)
        cheaper = sorted(g for g, ts in computed.items() if ts and sum(ts) / len(ts) < hit_cost)
    from engforge.card import loops

    needed = None if loops(maps["optimistic"]) else obs.settles
    return Profile(getters, rules, obs.passes, needed, hit_cost, cheaper)
