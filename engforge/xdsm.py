"""An XDSM of a system's problem, written from its declarations: an XDSMjs JSON document.

XDSM (the eXtended Design Structure Matrix of Lambe and Martins) draws a problem: the driver, the
functions it evaluates, and what passes between them. XDSMjs renders it in a browser from a JSON
document with four keys: ``nodes``, ``edges``, ``workflow`` and ``optpb``.

The diagram is read from the declarations the selection picks, the same ones `solve` would pick for
the same keywords. No problem is built, so no getter, signal or procedure runs and nothing on the
system changes. What a getter reads and what a procedure writes are not declared: those edges are
not drawn.

    engforge                                          XDSM
    an objective selected (solve, search)             node "optimization"
    equations only (solve, simulate)                  node "mda"
    a list among the inputs (a sweep), sequence=      node "doe" around the driver
    a component owning a declaration end              node "function"
    a selected procedure                              node "function"
    an unknown                                        edge driver -> its owner
    a signal                                          edge source owner -> target owner
    an equation, limit or objective                   edge its owner -> driver
"""

import json

import attrs
import numpy as np

__all__ = ["xdsm"]

# keywords a verb takes that are not inputs and do not change the selection
_NOT_INPUTS = (
    "config", "run_config", "min_kw", "sequence", "scope", "inputs", "revert", "carry", "observe"
)


def xdsm(system, path=None, map=None, **selection) -> dict:
    """the XDSMjs document of `system`'s problem for `selection`: the keywords `solve` takes
    (``combos=``, ``slv_vars=``, ..., ``scope=``, ``inputs=``, ``sequence=`` and inputs, where a
    list or an array sweeps). Written as JSON to `path` when given.

    With `map` (``graph.map(system, ...)``) the diagram also draws what the declarations do not
    say: what each selected procedure reads and writes, what a getter reads of another component,
    and an integrator's rate read from another component. Assumed edges are not drawn."""
    from engforge.problem_context import ProblemExec, slv_dflt_options, dflt_parse_kw
    from engforge.problem_context import refuse_removed_options
    from engforge.problem_graph import graph
    from engforge.binding import bind, declaring
    from engforge.solver_utils import filter_combos

    if map is not None and not hasattr(map, "edges"):
        # not a map: an input of a model with a field named map (as the verbs take it)
        own = set(attrs.fields_dict(type(system))) if attrs.has(type(system)) else set()
        if "map" not in own:
            raise TypeError(f"map={map!r}: xdsm draws a map made by graph.map(system, ...)")
        selection = {**selection, "map": map}
        map = None
    graph.verify(system)  # what the declarations name, as a problem on it would check

    # merged as solve merges them: inputs=, then scope=, then the keywords
    merged = dict(selection.get("inputs") or {})
    merged.update(selection.get("scope") or {})
    merged.update({k: v for k, v in selection.items() if k not in ("inputs", "scope")})
    options = {k: v for k, v in merged.items() if k in slv_dflt_options}
    inputs = {
        k: v
        for k, v in merged.items()
        if k not in slv_dflt_options and k not in dflt_parse_kw and k not in _NOT_INPUTS
    }
    # what a verb would refuse, the diagram refuses too
    refuse_removed_options(system, (), merged)
    system.parse_run_kwargs(**inputs)
    for row in selection.get("sequence") or []:
        for key in row:
            system._validate_input_key(key)

    swept = [k for k, v in inputs.items() if isinstance(v, (list, np.ndarray)) and len(v) > 1]
    for row in selection.get("sequence") or []:
        swept += [k for k in row if k not in swept]

    slv_kw = ProblemExec.get_extra_kws(dict(options), slv_dflt_options)
    dxdt = slv_kw.get("dxdt")
    # the declarations follow the components in the slots now, as a problem's build makes them
    for _, conf in declaring(system):
        for kind in ("signals", "solvers", "transients"):
            for inst in (getattr(conf, kind, None) or {}).values():
                inst.compile()
    dynamics = dxdt is not None and dxdt is not False
    refs = bind(system, slv_kw, check_dynamics=dynamics, records=False).solver
    procedures = [
        name
        for name, (fn, combos, mode) in system.collect_procedures().items()
        if combos is None or filter_combos(name, None, slv_kw, combos)
    ]
    doc = _document(system, refs, procedures, swept, map)

    if path is not None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
    return doc


def _document(system, refs, procedures, swept, map=None) -> dict:
    paths = {}  # id(component) -> its path in the tree ("" for the system)
    from engforge.problem_graph import graph

    from engforge.binding import parts

    for prefix, conf in parts(system):
        paths.setdefault(id(conf), prefix[:-1])

    def owner(ref):
        return paths.get(id(getattr(ref, "comp", None)))

    attrs = refs.get("attrs", {})
    decl = refs.get("type", {}).get("solver", {})
    pick = lambda kind: {n: decl[n] for n in attrs.get(kind, {}) if n in decl}
    unknowns, equations = pick("solver.var"), pick("solver.eq")
    limits, objectives = pick("solver.ineq"), pick("solver.obj")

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
    for name, inst in list(equations.items()) + list(limits.items()):
        for side in (inst.lhs, getattr(inst, "rhs", None)):
            for ref in reads(side):
                edge(node(owner(ref)), driver, name)
    for name, inst in objectives.items():
        for ref in reads(inst.obj_ref):
            edge(node(owner(ref)), driver, name)
    for sig in attrs.get("signal.signal", {}).values():
        src, tgt = getattr(sig, "source", None), getattr(sig, "target", None)
        if src is not None and tgt is not None:
            edge(node(owner(src)), node(owner(tgt)), tgt.key)
    if swept:
        edge("doe", driver, ", ".join(swept))
    procedures = list(dict.fromkeys(procedures))
    if map is not None:
        _map_edges(map, procedures, node, edge)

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
        "optpb": _optpb(unknowns, equations, limits, objectives),
    }


def _map_edges(m, procedures, node, edge):
    """the map's read and write edges the declarations do not draw: a selected procedure's, a
    getter's and an integrator's, from or to the component that holds the attribute (an edge inside
    one component is not drawn, nor an assumed one)"""
    owner = lambda path: path.rpartition(".")[0]  # the component of an attribute's dotted path
    selected = set(procedures)
    for a, b, (kind, source), data in m.edges(keys=True, data=True):
        if kind not in ("read", "write") or source == "assumed":
            continue
        attr, code = (a, b) if kind == "read" else (b, a)
        if m.nodes[attr].get("kind") not in ("field", "slot", "property"):
            continue
        what, where = m.nodes[code].get("kind"), m.nodes[code]["path"]
        if what == "procedure":
            if where not in selected:
                continue
            fn = _proc_id(where)
        elif what in ("property", "integrator"):
            fn = node(owner(where))
        else:
            continue  # signals, equations, unknowns: drawn from the declarations
        held = node(owner(m.nodes[attr]["path"]))
        if held == fn:
            continue
        name = m.nodes[attr]["path"].rpartition(".")[2]
        if kind == "read":
            edge(held, fn, name)
        else:
            edge(fn, held, name)


# a python name has no "-": a path written with it is one id, and only one
def _node_id(path: str) -> str:
    return "c_" + path.replace(".", "-") if path else "system"


def _proc_id(name: str) -> str:
    return "p_" + name.replace(".", "-")


def _bound(inst, kind):
    for con in getattr(inst.solver, "constraints", None) or []:
        if con.get("type") == kind and con.get("value") is not None:
            value = con["value"]
            return "f(x)" if callable(value) else f"{value:g}"
    return None


def _optpb(unknowns, equations, limits, objectives) -> str:
    """the problem in words: what is minimized or maximized, over what, subject to what"""
    lines = [f"{getattr(inst.solver, 'kind', 'min')} {inst.solver.obj}" for inst in objectives.values()]
    over = []
    for name, inst in unknowns.items():
        lo, hi = _bound(inst, "min"), _bound(inst, "max")
        over.append(f"{lo + ' <= ' if lo else ''}{name}{' <= ' + hi if hi else ''}")
    lines.append("over " + (", ".join(over) if over else "nothing"))
    for name, inst in equations.items():
        lines.append(f"{name}: {inst.solver.lhs} = {inst.solver.rhs}")
    for name, inst in limits.items():
        lines.append(f"{name}: {inst.solver.lhs} >= {inst.solver.rhs}")
    lines.append(f"unknowns - equations = {len(unknowns) - len(equations)}")
    return "\n".join(lines)
