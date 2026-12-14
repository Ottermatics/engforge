"""The problem card (design 5.6-5.9): one observed evaluation of a problem plus the nudges of its
unknowns, read as its structure and its findings. Advisory: nothing here changes the system.

- `responses`: the response pattern of a Jacobian (an entry counts when its relative effect
  exceeds 100x the settle tolerance).
- `structure`: degrees of freedom, structural rank (a maximum matching, nodes inserted in sorted
  order so the result is the same in every process) and the smallest dependent blocks in the order
  they can be solved (the matched graph condensed).
- `loops`: the strongly connected parts of the map's dependency order (what is read -> the code ->
  what it writes), from the evidence only (no assumed edge), with an integrator's rate -> state edge
  cut: a loop is iterated or torn, a chain settles in one pass.
- `Card`: what `Problem.card()` returns; ``str(card)`` is the printed card.
"""

import collections

import networkx as nx
import numpy as np

#: what the settle accepts as round-off (problem_context._close: rel_tol 1e-9)
SETTLE_TOL = 1e-9
#: a Jacobian entry is a response when its relative effect exceeds this
RESPONSE_TOL = 100 * SETTLE_TOL
#: the map's node kinds a propagation loop can run through
_LOOP_KINDS = frozenset({"field", "slot", "property", "signal", "procedure", "each", "integrator"})
#: the map's node kinds whose writes are a writer's (the engine's own are not listed)
_WRITERS = frozenset({"signal", "procedure", "each", "property", "unknown", "integrator"})


def responses(jac, x0=None, y0=None):
    """the response pattern of `jac` (a DataFrame, rows outputs, columns inputs): True where the
    relative effect ``|J| * max(1, |x|) / max(1, |y|)`` exceeds RESPONSE_TOL"""
    J = np.abs(jac.to_numpy(dtype=float))
    xs = np.maximum(1.0, np.abs(np.asarray(x0, dtype=float))) if x0 is not None else np.ones(J.shape[1])
    ys = np.maximum(1.0, np.abs(np.asarray(y0, dtype=float))) if y0 is not None else np.ones(J.shape[0])
    rel = J * xs[None, :] / ys[:, None]
    return _frame(jac, rel > RESPONSE_TOL)


def _frame(like, values):
    import pandas as pd

    return pd.DataFrame(values, index=list(like.index), columns=list(like.columns))


def colors(pattern) -> int:
    """how many groups of unknowns can be differenced together (no two in a group move the same
    output): a greedy coloring of the response pattern's columns, in their order"""
    groups = []
    for column in pattern.columns:
        rows = set(pattern.index[pattern[column].to_numpy(dtype=bool)])
        for group in groups:
            if not group & rows:
                group |= rows
                break
        else:
            groups.append(set(rows))
    return len(groups)


def structure(pattern, equations, unknowns):
    """``(rank, blocks, unmatched equations, unmatched unknowns)`` of the incidence `pattern`
    (DataFrame of bool, rows the equations, columns the unknowns). A block is ``(equations,
    unknowns)``, each sorted; blocks are in the order they can be solved."""
    B = nx.Graph()
    eqs = [("e", e) for e in sorted(equations)]
    uns = [("u", u) for u in sorted(unknowns)]
    B.add_nodes_from(eqs)
    B.add_nodes_from(uns)
    for e in sorted(equations):
        for u in sorted(unknowns):
            if e in pattern.index and u in pattern.columns and bool(pattern.loc[e, u]):
                B.add_edge(("e", e), ("u", u))
    matching = nx.bipartite.hopcroft_karp_matching(B, top_nodes=eqs) if eqs and uns else {}
    matched = [e for e in eqs if e in matching]
    D = nx.DiGraph()
    D.add_nodes_from(matched)
    for e2 in matched:
        for u in sorted(B.neighbors(e2)):
            e1 = matching.get(u)
            if e1 is not None and e1 != e2:
                D.add_edge(e1, e2)  # e2 reads the unknown e1 is solved for: e1 comes first
    blocks = []
    if matched:
        C = nx.condensation(D)
        first = lambda scc: min(C.nodes[scc]["members"])
        for scc in nx.lexicographical_topological_sort(C, key=first):
            members = sorted(C.nodes[scc]["members"])
            blocks.append((tuple(e[1] for e in members), tuple(sorted(matching[e][1] for e in members))))
    free_eqs = [e[1] for e in eqs if e not in matching]
    free_uns = [u[1] for u in uns if u not in matching]
    return len(matched), blocks, free_eqs, free_uns


def loops(m, keep=None):
    """the propagation loops of the map `m`: its strongly connected parts over the evidence (no
    assumed edge) among attributes, signals, procedures and integrators, with each integrator's
    write of its state cut (the march closes that loop, not the settle). `keep(node)`: the code a
    problem selected (a loop through code it does not run is not its loop). Each is a sorted tuple
    of dotted paths; the list is sorted."""
    D = nx.DiGraph()
    kind = lambda n: m.nodes[n].get("kind")
    for a, b, (k, source) in sorted(m.edges(keys=True), key=lambda e: (str(e[0]), str(e[1]), e[2])):
        if source == "assumed" or k not in ("read", "write"):
            continue
        if kind(a) not in _LOOP_KINDS or kind(b) not in _LOOP_KINDS:
            continue
        if k == "write" and kind(a) == "integrator":
            continue  # the rate -> state edge of an integrator
        if keep is not None and not (keep(a) and keep(b)):
            continue
        D.add_edge(m.nodes[a]["path"], m.nodes[b]["path"])
    out = []
    for part in nx.strongly_connected_components(D):
        if len(part) > 1 or any(D.has_edge(n, n) for n in part):
            out.append(tuple(sorted(part)))
    return sorted(out)


def writers(m, keep=None) -> dict:
    """``{field path: sorted writer paths}`` from the map's write edges that are evidence (declared,
    stated, read in the source, observed), the engine's own writers aside; `keep(writer, field)`:
    the writers a problem selected"""
    out = collections.defaultdict(set)
    for a, b, (k, source) in m.edges(keys=True):
        if k != "write" or source == "assumed":
            continue
        if m.nodes[a].get("kind") not in _WRITERS:
            continue
        if m.nodes[b].get("kind") not in ("field", "slot"):
            continue
        if keep is not None and not keep(a, b):
            continue
        out[m.nodes[b]["path"]].add(m.nodes[a]["path"])
    return {path: sorted(ws) for path, ws in sorted(out.items())}


def _selection(sesh) -> dict:
    """what the open problem `sesh` compiled: its signals, unknowns (by field), integrators and
    procedures, by dotted path"""
    procedures = set(sesh._procedures or ()) | set(sesh._post_procedures or ()) | set(sesh._each_procedures or ())
    return {
        "signal": set(sesh.signals),
        "unknown": set(sesh.Xref),
        "integrator": set(sesh.integrators),
        "procedure": procedures,
        "each": procedures,
    }


def _selected(m, chosen):
    """``(keep_node, keep_writer)`` for the map `m` and the problem's selection `chosen`"""

    def node(n):
        kind = m.nodes[n].get("kind")
        if kind in ("signal", "integrator", "procedure", "each"):
            return m.nodes[n]["path"] in chosen[kind]
        return True

    def writer(a, b):
        if m.nodes[a].get("kind") == "unknown":
            return m.nodes[b]["path"] in chosen["unknown"]  # (an unknown is named by its field)
        return node(a)

    return node, writer


def _same(a, b) -> bool:
    try:
        return bool(a == b) or (a != a and b != b)
    except Exception:
        return a is b


def _call(fget, obj):
    """a getter's value read alone (no cache), or the error it raised"""
    try:
        return fget(obj)
    except Exception as error:  # (a getter that cannot be read at a nudge is a difference too)
        return error


def _numeric_fields(graph, system) -> list:
    """``(object, field, path)`` for every real-number field the system reaches (float or int, not
    bool): a getter that reads one and does not state it moves when that field is nudged"""
    import attrs

    out = []
    for prefix, comp in graph.walk(system):
        sch = graph.schema(type(comp))
        for name in (attrs.fields_dict(type(comp)) if attrs.has(type(comp)) else {}):
            if name in sch.slots:
                continue
            value = comp.__dict__.get(name, getattr(comp, name, None))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append((comp, name, prefix + name))
    return out


def _unit_coverage(graph, system) -> tuple:
    """``(checked, total)``: the declared couplings (a signal's source and each target, an
    equation's single-path sides, an integrator's state and rate) whose two ends both declare a
    unit, of all of them"""
    from engforge.problem_graph import Named

    def unit_of(obj, path):
        for out in graph._resolve_on(obj, path):
            if isinstance(out, Named):
                return graph._declared_unit(out)
        return None

    checked = total = 0
    for _, comp in graph.walk(system):
        grouped = {}
        for name, role, path, wants in graph.schema(type(comp)).declarations():
            grouped.setdefault(name, {}).setdefault(role, []).append(path)
        for roles in grouped.values():
            pairs = []
            for t in roles.get("signal target", ()):
                pairs += [(p, t) for p in roles.get("signal source", ())[:1]]
            lhs, rhs = roles.get("lhs"), roles.get("rhs")
            if lhs and rhs and len(lhs) == 1 and len(rhs) == 1:
                pairs.append((lhs[0], rhs[0]))
            if roles.get("integrated state") and roles.get("rate"):
                pairs.append((roles["integrated state"][0], roles["rate"][0]))
            for a, b in pairs:
                total += 1
                if unit_of(comp, a) is not None and unit_of(comp, b) is not None:
                    checked += 1
    return checked, total


def make_card(problem, stance="pessimistic", nudges=True) -> "Card":
    """the card of `problem` (see `Card`): one observed evaluation and the nudges of its unknowns
    on an evaluation of its own (`Problem._alone`: nothing it changes is kept, no point runs, no row
    is recorded), the statements checked, then the map of what was seen"""
    from engforge import configuration
    from engforge.problem_graph import graph
    from engforge.inspection import stated

    system = problem.system
    options = {k: v for k, v in sorted(problem._given.items()) if k in _TITLE_OPTIONS}
    card = Card(f"{type(system).__name__}   {problem.verb}({', '.join(f'{k}={v!r}' for k, v in options.items())})")
    card.problem = problem
    statuses = {}
    with problem._alone() as root:
        sesh = root.sesh
        card.unknowns = list(sesh.Xref)  # the solver's unknowns (aliases merged, states of a dxdt solve)
        card.equations = list(sesh.problem_eq)
        card.limits = list(sesh.problem_ineq)
        card.objectives = list(sesh.problem_objs)
        card.dof = len(card.unknowns) - len(card.equations)
        chosen = _selection(sesh)
        with graph.observe() as seen:
            entries = configuration.scope_open(sesh)
            try:
                root._propagate_settled(entries)
                one_pass = sesh._settled is not False
                for refs in (sesh.problem_eq, sesh.problem_ineq, sesh.problem_objs):
                    for ref in refs.values():
                        ref.value(ref.comp, root)
                sesh.output_state  # every property, as a row reads them
            finally:
                configuration.scope_close(entries, revert=True)
        card.observation = seen
        if nudges and card.unknowns and (card.equations or card.limits or card.objectives):
            jac, x0, y0 = problem._jacobian_on(root, None, None, None, values=True)
            card.jacobian = jac
            card.incidence = responses(jac, x0, y0)
            card.colors = colors(card.incidence)
            rows = [r for r in card.equations if r in card.incidence.index]
            card.rank, card.blocks, free_eqs, free_uns = structure(card.incidence.loc[rows], rows, list(jac.columns))
            for u in jac.columns:
                if not card.incidence[u].any():
                    card.findings.append(f"nothing responds to the unknown {u}")
            for e in card.incidence.index:
                if not card.incidence.loc[e].any():
                    card.findings.append(f"no unknown moves {e}")
            if card.rank < min(len(rows), len(jac.columns)):
                card.findings.append(f"the problem is structurally singular: rank {card.rank} of {min(len(rows), len(jac.columns))}")
            if free_uns and rows:
                card.findings.append(f"no equation is left for {', '.join(free_uns)}")
            if free_eqs:
                card.findings.append(f"no unknown is left for {', '.join(free_eqs)}")
        _check_statements(card, root, system, seen, statuses)
    if card.dof > 0 and not card.objectives:
        card.findings.append(
            f"{card.dof} more unknown{'s' if card.dof != 1 else ''} than equations and no objective: "
            f"the problem is underdetermined"
        )
    elif card.dof < 0:
        card.findings.append(f"{-card.dof} more equations than unknowns: the problem is overdetermined")
    card.map = m = graph.map(system, problem=card, stance=stance)
    keep_node, keep_writer = _selected(m, chosen)
    card.loops = loops(m, keep_node)
    card.writers = writers(m, keep_writer)
    paths = lambda kind: {d["path"] for _, d in m.nodes(data=True) if d.get("kind") == kind}
    for path, ws in card.writers.items():
        if len(ws) > 1:
            card.findings.append(f"{path} is written by {' and '.join(ws)}")
    signal_targets = collections.defaultdict(list)
    for a, b, (k, source) in m.edges(keys=True):
        if k == "write" and m.nodes[a].get("kind") == "signal":
            signal_targets[m.nodes[b]["path"]].append(m.nodes[a]["path"])
    for u in card.unknowns:
        for sig in sorted(set(signal_targets.get(u, ()))):
            card.findings.append(f"the unknown {u} is overwritten by the signal {sig}")
    for mark, obj, fld, changed in seen:
        if mark is not None and mark.kind == "getter" and fld is not None:
            line = f"the getter {_path_of(m, obj, mark.name)} writes {_path_of(m, obj, fld)}"
            if line not in card.findings:
                card.findings.append(line)
    for lp in card.loops:
        card.findings.append(f"a loop: {' -> '.join(lp)}: no order settles it in one pass; it is iterated (or torn)")
    if not one_pass and not card.loops:
        card.findings.append(
            "propagation needed more than one pass, and the passes form a chain: the declaration order "
            "reads something before it is written (an order would settle it in one pass)"
        )
    for _, comp in graph.walk(system):
        cls = type(comp)
        for name, (kind, facts) in sorted(graph.inspection(cls).items()):
            label = f"{cls.__name__}.{name}"
            if label in card.functions:
                continue
            reads, writes = stated(cls, name, kind)
            if label in statuses:
                card.functions[label] = statuses[label]
            elif reads is not None or writes is not None:
                card.functions[label] = "specified, unconfirmed"
            elif facts.flags:
                card.functions[label] = f"flagged ({', '.join(dict.fromkeys(f.code for f in facts.flags))})"
            else:
                card.functions[label] = "covered"
    card.functions = dict(sorted(card.functions.items()))
    card.units = _unit_coverage(graph, system)
    flagged_unseen = sorted(n for n, s in card.functions.items() if "in-place" in s or "no-source" in s)
    card.unseen = ["state outside fields, in-place changes and C code are not seen",
                   "an engine write of an unchanged value is not seen"]
    if flagged_unseen:
        card.unseen.append("functions keeping state outside fields: " + ", ".join(flagged_unseen))
    return card


#: the options of a problem shown in its card's title
_TITLE_OPTIONS = frozenset({"combos", "ign_combos", "only_combos", "dxdt", "vars", "obj", "zeros"})


def _path_of(m, obj, name) -> str:
    from engforge.problem_graph import graph

    u = (getattr(obj, "__dict__", None) or {}).get("_uid")
    node = (u, name)
    return m.nodes[node]["path"] if node in m else f"{type(obj).__name__}.{name}"


def _check_statements(card, root, system, seen, statuses):
    """the statements of the getters and procedures the system reaches, checked (design 5.7): a
    getter's ``reads=`` by calling it alone with each float field the root reaches outside them
    nudged (a changed value is a finding); a procedure's ``writes=`` against what the observed
    evaluation saw it write (a write outside is a finding; a stated write never seen is listed). A
    procedure's ``reads=`` stays unconfirmed (its check would run the procedure once per field)."""
    from engforge import configuration
    from engforge.problem_graph import graph

    wrote = collections.defaultdict(set)  # (id(component), procedure) -> {(id(obj), field)}
    for mark, obj, fld, changed in seen:
        if mark is not None and mark.kind in ("procedure", "each") and fld is not None:
            wrote[(id(mark.obj), mark.name)].add((id(obj), fld, obj))
    numeric = None
    for prefix, comp in graph.walk(system):
        cls = type(comp)
        sch = graph.schema(cls)
        for name, kind, reads, writes in sch.statements():
            label = f"{cls.__name__}.{name}"
            parts, contradicted = set(), False
            if kind == "getter" and reads:
                if numeric is None:
                    numeric = _numeric_fields(graph, system)
                inside = {(id(o), n) for p in reads for o, n in graph._targets(comp, p)}
                fget = sch.properties[name].fget
                base = _call(fget, comp)
                moved = []
                for obj, fld, path in numeric:
                    if (id(obj), fld) in inside:
                        continue
                    entries = configuration.scope_open(root.sesh)
                    try:
                        value = getattr(obj, fld)
                        setattr(obj, fld, value + max(abs(value), 1.0) * 1e-6)
                        after = _call(fget, comp)
                    finally:
                        configuration.scope_close(entries, revert=True)
                    if not _same(base, after):
                        moved.append(path)
                for path in moved:
                    card.findings.append(f"{label} reads {path}, outside its reads= (a nudge of {path} moved it)")
                # cross-check against the source: a path the inspector provably reads, outside
                # reads=, is a contradiction the nudge may miss (an int, a branch, inf: not nudged)
                inspected = graph.inspection(cls).get(name)
                static = inspected[1].reads if inspected else frozenset()
                stated_set = set(reads)
                covered_by = lambda r: any(
                    r == s or r.startswith(s + ".") or s.startswith(r + ".") for s in stated_set
                )
                static_extra = sorted(r for r in static if not covered_by(r) and r not in moved)
                for path in static_extra:
                    card.findings.append(f"{label} reads {path}, outside its reads= (the source reads it)")
                if moved or static_extra:
                    contradicted = True
                else:
                    parts.add("reads")
            if kind == "procedure" and writes is not None:
                stated_at = {}
                for p in writes:
                    for o, n in graph._targets(comp, p):
                        stated_at[(id(o), n)] = p
                done = wrote.get((id(comp), name), set())
                outside = sorted(
                    {_path_of_obj(system, obj, fld) for oid, fld, obj in done if (oid, fld) not in stated_at}
                )
                for path in outside:
                    card.findings.append(f"{label} writes {path}, outside its writes=")
                for key, p in sorted(stated_at.items(), key=lambda kv: kv[1]):
                    if not any((oid, fld) == key for oid, fld, _ in done):
                        card.findings.append(f"{label} states it writes {p}, never seen")
                if outside:
                    contradicted = True
                else:
                    parts.add("writes")
            stated_parts = ({"reads"} if reads else set()) | ({"writes"} if writes is not None else set())
            if kind == "procedure":
                stated_parts.discard("reads")  # (unchecked: stays unconfirmed)
            if parts:
                card.confirmed.setdefault((graph.uid(comp), name), set()).update(parts)
            if contradicted:
                status = "specified, contradicted"
            elif stated_parts and parts >= stated_parts and not (kind == "procedure" and reads):
                status = "specified, confirmed"
            else:
                status = "specified, unconfirmed"
            if statuses.get(label) != "specified, contradicted":
                statuses[label] = status


def _path_of_obj(system, obj, name) -> str:
    from engforge.problem_graph import graph

    prefix = graph.paths(system).get(id(obj))
    if prefix is None:
        return f"{type(obj).__name__}.{name}"
    return f"{prefix}.{name}" if prefix else name


class Card:
    """a problem's card (``Problem.card()``): its parts, structure and findings.

    - `unknowns`, `equations`, `limits`, `objectives`: names, in the problem's order
    - `dof`: unknowns - equations; `rank`: the structural rank (None without nudges)
    - `incidence`: the response pattern (DataFrame of bool: equations, limits and objectives x
      unknowns; None without nudges); `jacobian`: the differences it was read from
    - `blocks`: ``[(equations, unknowns)]`` in the order they can be solved
    - `loops`: the propagation loops (`loops`)
    - `writers`: ``{field: writers}``; `functions`: ``{"Class.name": status}``
    - `findings`: plain sentences; `map`: the map it was read from; `observation`: what the observed
      evaluation saw; `confirmed`: ``{(uid, name): {"reads", "writes"}}``, the statements checked
      and found true (`graph.map(..., problem=card)` honours them)
    """

    def __init__(self, title):
        self.title = title
        self.unknowns, self.equations, self.limits, self.objectives = [], [], [], []
        self.dof = 0
        self.rank = None
        self.incidence = self.jacobian = None
        self.colors = None  # the groups of unknowns the response pattern lets be differenced together
        self.blocks, self.loops, self.findings = [], [], []
        self.writers, self.functions = {}, {}
        self.units = (0, 0)
        self.unseen = []
        self.map = self.observation = None
        self.confirmed = {}
        self.problem = None

    @property
    def _given(self):
        return getattr(self.problem, "_given", None) or {}

    def __repr__(self):
        return f"<card of {self.title}>"

    def __str__(self):
        n_u, n_e = len(self.unknowns), len(self.equations)
        rank = "-" if self.rank is None else self.rank
        lines = [f"{self.title}   {n_u} unknowns, {n_e} equations, DOF {self.dof}, rank {rank}"]
        lines.append(f"unknowns   {', '.join(self.unknowns) or 'none'}")
        lines.append(f"equations  {', '.join(self.equations) or 'none'}")
        if self.limits:
            lines.append(f"limits     {', '.join(self.limits)}")
        if self.objectives:
            lines.append(f"objective  {', '.join(self.objectives)}")
        if self.incidence is not None and len(self.incidence.columns) and len(self.incidence.index):
            cols = list(self.incidence.columns)
            width = max(len(r) for r in self.incidence.index) + 2
            lines.append(" " * (width + 2) + "  ".join(cols))
            for row in self.incidence.index:
                marks = "  ".join(("x" if self.incidence.loc[row, c] else ".").center(len(c)) for c in cols)
                lines.append(f"  {row:<{width}}{marks}")
        for i, (eqs, uns) in enumerate(self.blocks, 1):
            lines.append(f"block {i}    {', '.join(eqs)} <- {', '.join(uns)}")
        if self.colors is not None:
            lines.append(
                f"derivatives {len(self.unknowns) + 1} evaluations taken; the response pattern needs "
                f"{self.colors + 1}"
            )
        lines.append(f"loops      {'; '.join(' -> '.join(lp) for lp in self.loops) or 'none'}")
        if self.writers:
            ws = [f"{path}: {', '.join(w)}" for path, w in self.writers.items()]
            lines.append("writers    " + ("\n           ".join(ws)))
        else:
            lines.append("writers    none")
        if self.functions:
            fs = [f"{name}: {status}" for name, status in self.functions.items()]
            lines.append("functions  " + ("\n           ".join(fs)))
        checked, total = self.units
        lines.append(f"units      {checked} of {total} declared couplings checked (a unit declared on both ends)")
        if self.unseen:
            lines.append("unseen     " + "; ".join(self.unseen))
        lines.append("findings   " + ("\n           ".join(self.findings) if self.findings else "none"))
        return "\n".join(lines)
