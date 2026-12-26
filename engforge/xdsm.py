"""An XDSM of a system's problem, written from its declarations: an XDSMjs JSON document.

XDSM (the eXtended Design Structure Matrix of Lambe and Martins) draws a problem: the driver, the
functions it evaluates, and what passes between them. XDSMjs renders it in a browser from a JSON
document with four keys: ``nodes``, ``edges``, ``workflow`` and ``optpb``.

The diagram is read from the declarations the selection picks, the same ones `solve` would pick for
the same keywords. No problem is built, so no getter, signal or procedure runs and nothing on the
system changes. What a getter reads and what a procedure writes are not declared: those edges are
drawn with ``map=True``, from the access rows (`engforge.access`).

    engforge                                          XDSM
    an objective selected (solve, search)             node "optimization"
    equations only (solve, simulate)                  node "mda"
    a list among the inputs (a sweep), rows           node "doe" around the driver
    a component owning a declaration end              node "function"
    a selected procedure                              node "function"
    an unknown                                        edge driver -> its owner
    a signal                                          edge source owner -> target owner
    an equation, limit or objective                   edge its owner -> driver
"""

import json
from collections.abc import Mapping

import attrs
import numpy as np

from engforge.limits import SIDES, shown

__all__ = ["xdsm"]


def xdsm(system, path=None, map=False, **selection) -> dict:
    """the XDSMjs document of `system`'s problem for `selection`: the keywords `solve` takes
    (``tags=``, ``vars=``, ``steady=``, ..., ``inputs=`` (a dict, or the rows) and inputs, where a
    list or an array sweeps). Written as JSON to `path` when given.

    With ``map=True`` the diagram also draws what the access rows say and the declarations do not
    (`engforge.access`): what each selected procedure reads and writes, and what a getter or an
    integrator reads of another component, each by its own row (a property it reads is drawn by its
    name). A getter or a procedure the rule cannot follow draws nothing."""
    from engforge.problem.options import get_extra_kws, OPTIONS, VERB_OPTIONS
    from engforge.problem.options import slv_dflt_options, unknown_keyword, verb_inputs
    from engforge.problem.graph import graph
    from engforge.binding import bind, parts
    from engforge.problem.checks import _components_given, _refuse_unmatched
    from engforge.selection import Selection

    if map is not None and not isinstance(map, bool):
        # not the option: an input of a model with a field named map (as the verbs take it)
        own = set(attrs.fields_dict(type(system))) if attrs.has(type(system)) else set()
        if "map" not in own:
            raise TypeError(f"map={map!r}: map=True draws what the access rows say")
        selection = {**selection, "map": map}
        map = False
    graph.verify(system)  # what the declarations name, as a problem on it would check

    # merged as solve merges them: inputs= (a dict; a list is the rows), then the keywords
    given = selection.get("inputs")
    rows = list(given) if isinstance(given, (list, tuple)) else []
    merged = dict(given) if isinstance(given, Mapping) else {}
    merged.update({k: v for k, v in selection.items() if k != "inputs"})
    options = {k: v for k, v in merged.items() if k in slv_dflt_options}
    inputs = {k: v for k, v in merged.items() if k not in OPTIONS}
    # what a verb would refuse, the diagram refuses too
    taken = set(VERB_OPTIONS["solve"])
    own = verb_inputs(system)
    for key in merged:
        if key in OPTIONS and key not in taken:
            raise unknown_keyword(system, "solve", key)
        if key not in OPTIONS and not ("." in key or "," in key or key in own):
            raise unknown_keyword(system, "solve", key)
    system.parse_run_kwargs(**inputs)
    for row in rows:
        for key in row:
            system._validate_input_key(key)

    swept = [k for k, v in inputs.items() if isinstance(v, (list, np.ndarray)) and len(v) > 1]
    for row in rows:
        swept += [k for k in row if k not in swept]

    slv_kw = get_extra_kws(dict(options), slv_dflt_options)
    # the declarations follow the components in the slots now, as a problem's build makes them
    for _, conf in parts(system):
        for kind in ("signals", "solvers", "transients"):
            for inst in (getattr(conf, kind, None) or {}).values():
                inst.compile()
    dynamics = merged.get("steady") not in (None, False)
    asks = Selection(slv_kw["tags"])
    refs = bind(system, asks, check_dynamics=dynamics, records=False).solver
    if refs["unmatched"]:
        _refuse_unmatched(system, asks, refs["unmatched"], _components_given(system, [inputs], rows))
    doc = _document(system, refs, asks, swept, map)

    if path is not None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
    return doc


def _document(system, refs, asks, swept, map=False) -> dict:
    paths = {}  # id(component) -> its path in the tree ("" for the system)
    from engforge.binding import has_side, parts

    for prefix, conf in parts(system):
        paths.setdefault(id(conf), prefix[:-1])

    def owner(ref):
        return paths.get(id(getattr(ref, "comp", None)))

    attrs = refs.get("attrs", {})
    decl = refs.get("type", {}).get("solver", {})
    pick = lambda kind: {n: decl[n] for n in attrs.get(kind, {}) if n in decl}
    unknowns, equations, objectives = pick("solver.var"), pick("solver.eq"), pick("solver.obj")
    sides = [s for around in refs["limits"].values() for s in around if s.of.kind != "states" and has_side(s, asks)]
    limits = [s for s in sides if s.of.kind == "limits" and s.path in attrs.get("solver.limit", {})]
    bounds = [s for s in sides if s.of.path in unknowns and s.of.kind == "unknowns"]

    driver = "opt" if objectives else "solver"
    drivers = [{"id": driver, "name": "Optimizer" if objectives else "Solver",
                "type": "optimization" if objectives else "mda"}]
    if swept:
        drivers.insert(0, {"id": "doe", "name": "DOE", "type": "doe"})

    owners = []  # paths of the components on the diagram, in the order they are met
    edges = {}  # (from, to) -> names

    def node(path):
        if path is None:
            return None
        if path not in owners:
            owners.append(path)
        return _node_id(path)

    def edge(a, b, name):
        if a is not None and b is not None:
            names = edges.setdefault((a, b), [])
            if name not in names:
                names.append(name)

    def reads(ref):
        """what `ref` reads: the references of an expression (`RSS(p1, cfg.y)`), else itself"""
        return getattr(getattr(ref, "key", None), "refs", None) or (ref,)

    for inst in unknowns.values():
        edge(driver, node(owner(inst.var)), inst.var.key)
    for name, inst in equations.items():
        for side in (inst.lhs, inst.rhs):
            for ref in reads(side):
                edge(node(owner(ref)), driver, name)
    for one in limits:
        for side in (one.inst.what, one.inst.limits[one.side]):
            for ref in reads(side):
                edge(node(owner(ref)), driver, one.of.path)
    for one in bounds:  # (what an unknown limits is the driver's own)
        for ref in reads(one.inst.limits[one.side]):
            edge(node(owner(ref)), driver, one.path)
    for name, inst in objectives.items():
        for ref in reads(inst.obj_ref):
            edge(node(owner(ref)), driver, name)
    for sig in attrs.get("signal.signal", {}).values():
        src, tgt = getattr(sig, "source", None), getattr(sig, "target", None)
        if src is not None and tgt is not None:
            edge(node(owner(src)), node(owner(tgt)), tgt.key)
    if swept:
        edge("doe", driver, ", ".join(swept))
    procedures = list(refs["procedures"])
    if map:
        _row_edges(system, paths, procedures, node, edge)

    owners.sort(key=lambda p: (p.count(".") + (p != ""), p))  # the system, then by depth
    functions = [{"id": _node_id(p), "name": p or system.classname, "type": "function"} for p in owners]
    functions += [{"id": _proc_id(n), "name": f"{n}()", "type": "function"} for n in procedures]

    loop = [f["id"] for f in functions]
    workflow = [driver, loop]
    if swept:
        workflow = ["doe", workflow]
    return {
        "nodes": drivers + functions,
        "edges": [{"from": a, "to": b, "name": ", ".join(ns)} for (a, b), ns in edges.items()],
        "workflow": workflow,
        "optpb": _optpb(unknowns, equations, limits, objectives, bounds),
    }


def _row_edges(system, paths, procedures, node, edge):
    """what the access rows say and the declarations do not draw: a selected procedure's own reads
    and writes, a getter's and an integrator's own reads (a property it reads is drawn by its name),
    from or to the component that holds the attribute (`paths`: id(component) -> its path). An edge
    inside one component is not drawn, nor anything of a function the rule cannot follow. The rows
    are the system's arrangement map's (`access.ArrangementMap`): each one's own (`direct`)."""
    from engforge.access import ArrangementMap, Refusal, contexts_of
    from engforge.problem.graph import graph

    selected = set(procedures)
    amap = ArrangementMap(system)
    for _, comp in graph.walk(system):
        where = paths.get(id(comp))
        if where is None:
            continue
        sch = graph.schema(type(comp))
        for name in contexts_of(type(comp)):
            procedure = name in sch.procedures
            full = f"{where}.{name}" if where and procedure else name
            if procedure and full not in selected:
                continue
            if not procedure and name not in sch.properties and name not in sch.integrators:
                continue  # signals, equations, unknowns: drawn from the declarations
            direct = amap.direct(comp, name)
            if isinstance(direct, Refusal):
                continue
            code = (lambda: _proc_id(full)) if procedure else (lambda: node(where))
            for gids, reads in ((direct, True), (amap.writes(comp, name), False)):
                for g in gids:
                    address = graph.address(g)
                    obj = graph.instance(address[0]) if address is not None else None
                    if obj is None or graph.schema(type(obj)).named(address[1]) is None:
                        continue  # (which members a collection holds is no attribute)
                    held = paths.get(id(obj))
                    if held is None or (held == where and not procedure):
                        continue
                    if reads:
                        edge(node(held), code(), address[1])
                    else:
                        edge(code(), node(held), address[1])


# a python name has no "-": a path written with it is one id, and only one
def _node_id(path: str) -> str:
    return "c_" + path.replace(".", "-") if path else "system"


def _proc_id(name: str) -> str:
    return "p_" + name.replace(".", "-")


def _optpb(unknowns, equations, limits, objectives, bounds) -> str:
    """the problem in words: what is minimized or maximized, over what, subject to what (`bounds`, `limits`:
    the sides it has of the limits its unknowns give, and of those declared on their own)"""

    def within(what, sides) -> str:
        """`what` between its `sides`: ``0.1 <= d <= room``; two of one side one after the other"""
        given = {side: [shown(s.inst.class_attr.limits[side]) for s in sides if s.side == side] for side in SIDES}
        numbers = {side: [v for v in given[side] if _is_text_number(v)] for side in SIDES}
        for side, tightest in zip(SIDES, (max, min)):  # (of several numbers, the one that holds)
            if len(numbers[side]) > 1:
                keep = tightest(numbers[side], key=float)
                given[side] = [keep, *(v for v in given[side] if v not in numbers[side])]
        return "".join([*(f"{v} <= " for v in given["min"]), what, *(f" <= {v}" for v in given["max"])])

    lines = [f"{getattr(inst.solver, 'kind', 'min')} {shown(inst.solver.obj)}" for inst in objectives.values()]
    over = [within(name, [s for s in bounds if s.of.path == name]) for name in unknowns]
    lines.append("over " + (", ".join(over) if over else "nothing"))
    for name, inst in equations.items():
        lines.append(f"{name}: {shown(inst.solver.lhs)} = {shown(inst.solver.rhs)}")
    for name in dict.fromkeys(s.of.path for s in limits):
        sides = [s for s in limits if s.of.path == name]
        lines.append(f"{name}: {within(shown(sides[0].inst.solver.what), sides)}")
    lines.append(f"unknowns - equations = {len(unknowns) - len(equations)}")
    return "\n".join(lines)


def _is_text_number(text) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
