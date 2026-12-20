# engforge 1.0 — Design Document

> **Status (2026-12-14).** Landed: immediate mode (the objects hold the state; a problem owns what
> it changed and undoes it exactly on revert) and the verbs `eval` / `solve` / `search` / `simulate`,
> each with `revert=` and `carry=` (see [GUIDE.md](GUIDE.md)); a verb builds a problem, which is
> called, stepped or opened (XI.10), with child problems, step code and expressions; the coupled-loop
> settle, the root solver, the gradient-free one-unknown solve and `lift=`. The ready board of Part
> VIII is 11 of 11. The problem graph is used, each use checking itself: small-int uids and addresses
> in the graph, references bound once per arrangement and kept on the system, the engine's own writes
> of plain fields, the pre signals laid out once per build, a march's rates by position, the stop on a reverting child's input read at the answer
> (by the access rows since 2026-12-17; a reader they cannot follow stops and asks for `reads=`). Not built:
> positional undo logs and routes, block solves, folding, coloured differences,
> mock and batch evaluation. Not adopted: the static function scanner, state snapshots, the event
> bus. The idea ledger is [IDEAS.md](IDEAS.md).
>
> **Consolidation (from 2026-12-16).** The core is being cut back to what a solve needs. Removed so
> far: the reliability tiers, the probes on a stand-in self, the problem card, the profile, the
> opt-in settling order of the pre signals, the engine's switches, four verb options nobody passed,
> names nothing used, the cached-property family, `stochastic=`, `always_save_data` and the row
> dedup, the save modes, the system's second result surface (`system.dataframe`, `data_dict`,
> `last_result`, `last_context`, `solved`), plots, `Analysis` and the reporters (for
> engforge-data), and the advisory map with what fed it: `graph.map` with its stances and report,
> observed runs (`observe=`, `Result.observation`, `Result.map`) and the source inspector
> (IDEAS.md, section 11). The property is `@system_property(cache=, save=)`; the
> Result a verb's problem returns is the one record of a run. Built: the access map's rows
> (`engforge.access`: a default-deny rule over each getter's and procedure's source, statements,
> declared rows, the sparse reads and writes of a root, mapping mode), and its first consumer: a
> cached getter is kept until something its row reads is written (the per-problem stamps and
> `graph.version` are gone; a getter the map cannot follow cannot be cached); and its second: the
> reverting-child stop reads the rows of the answer's readers (the tripwire descriptors are gone).
> The settle is strict: a loop has settled when a pass changes nothing, or within a tolerance the
> verb states (`settle_tol=`); the acceptance of round-off cycles is gone. The XDSM draws the rows
> (`map=True`), and a class whose functions the rule cannot follow warns once, at its first problem.

*The unified design for engforge 1.0. Parts I–IV are the drawing-board foundation: the update
cycles our problem classes require, what the current system executes, the measured gap, and the
minimal engine changes — expressed through existing engforge idioms (decorator marking + combos,
interface overrides, argument-passed bindings). Parts V–VII record what has already landed or been
measured; Part VIII is the test strategy. Part IX is the compiled-graph engine design that
implements it all. Everything is a Component; the declaration API stays
Component / Slot / Signal / Solver / Time / @system_property.*

*Evidence: every coverage claim below carries either a `file:line` mechanic or a probe number
from `sandbox/cycles/run_probes.py` (P-A … P-H).*

**Part index**

| part | what it is | status |
|---|---|---|
| I | the problem classes and their update cycles | design |
| II | what engforge executes today (verified) | measurement |
| III | coverage matrix (probe-backed) | measurement |
| IV | minimal engine changes, through the levers | design |
| **V** | **Landed: explicit State & Result** — the staging of Part IX | **shipped code** |
| **VI** | **Parallel problem contexts** | **analysis only — no code landed** |
| **VII** | **The ref space: where the DAG meets the solver matrix** | **measurement + prototype; 4 cache fixes landed** |
| VIII | test & evaluation strategy | design |
| IX | the compiled-graph engine design | design |
| **X** | **worst-case stress tests & core purpose** — MPC-in-transient, CFD/FEA black boxes | **critical analysis** |
| **XI** | **graph-first organization** — the graph maps and routes, problems own state | **the direction (2026-12)** |

*Companion: [`SCALING.md`](SCALING.md) — parallel execution (measured feasibility, Ray mapping,
executor seam), the size problem, and the cloud commercial analysis.*

---

# PART I — The problem classes and their update cycles

## I.1 The cycle alphabet

Every target problem class is a nesting of eight primitive cycle elements:

| element | meaning |
|---|---|
| EVAL | one pass through a value DAG (properties) |
| SWEEP | ordered one-pass over parts (components/stations/cells) |
| ITERATE | repeat to a fixed point (‖Δ‖ < tol) — Gauss-Seidel/Jacobi |
| SOLVE | residual block → linear algebra → update, to tol (Newton/direct) |
| MAP | independent evaluation over set members (parallelizable) |
| REDUCE | aggregate member results into parent values |
| MARCH | time/space stepping (each step contains one of the above) |
| OPTIMIZE | driver loop over design vars |

## I.2 Class 1 — feed-forward design study (hinge fit, airfilter)

```
for X in input_sets:                       # MAP (outer product / cases)
    set_inputs(system, X)
    for node in topo_order(value_dag):     # EVAL — order from dependencies
        node.value = f(node.deps)
    record_row()
# optional driver:
while not converged:                       # OPTIMIZE
    f, g = EVAL(X);  X = step(X, grad)
```
No inner iteration. Correctness = evaluation order; cost = one DAG pass per point.

## I.3 Class 2 — balanced network (jet engine, pipe nets, drivetrain)

```
u = guess(flows, speeds, PRs)              # the balance unknowns
while norm(r) > tol:                       # SOLVE (Newton, bounded)
    for comp in flow_order(components):    # SWEEP along the flow topology
        comp.out = comp.compute(comp.in(u))
    r = residuals(u)                       # continuity, energy, shaft power = 0
    J = dr/du                              # small, sparse
    u = u + solve(J, -r)
# design mode:    u = {W, FAR, PR_turbine}
# off-design:     u = {W, FAR, N_mech}     # SAME residuals, different unknown partition
```

**The multi-domain requirement (flagship case).** A real engine model integrates several domains
with flexible solving: top-level design/off-design performance runs on **component maps**, while
each component (compressor / turbine / fan) also carries its own **internal blade-geometry
analysis** and **structural analysis**. All domains are defined upfront in the classes — that's
the expected legwork — and **combos is the segmentation tool** that selects which domain/fidelity
solves in a given run:

```python
run(combos='cycle,design')      # map-based design point
run(combos='cycle,offdesign')   # same residuals, different unknowns  (probe P-E: works TODAY)
run(combos='blade')             # blade geometry analysis on the same components
run(combos='struct')            # structural checks
```

## I.4 Class 3 — coupled disciplines, fixed point (platform↔turbine, aero↔structure)

```
while not opt_converged:                   # OPTIMIZE over design d
    while norm(delta) > tol:               # ITERATE (Gauss-Seidel MDA)
        a = A.compute(d, b)
        b = B.compute(d, a)
    f, g = objectives(a, b)                # gradients valid ONLY at a consistent (a,b)
    d = step(d, g)
# alternative (IDF): lift (a,b) to the solver with residuals a-A(d,b)=0, b-B(d,a)=0
```
The inner loop must converge **every** outer evaluation, or the gradients lie.

## I.5 Class 4 — continuum mesh (FEA/CFD)

```
# steady implicit:
while norm(R) > tol:                       # SOLVE (Newton / linear)
    for cell in cells:                     # MAP (parallel) over members
        local = gather(u, neighbors[cell]) #   sparse stencil read
        R[cell], Jrow = cell.residual(local)
    J = assemble_sparse(Jrows)
    u = u + sparse_solve(J, -R)
# matrix-free variant:  ITERATE sweeps of local cell updates until norm(du) < tol
# transient:            MARCH t: each step = one SOLVE (implicit) or one sweep (explicit)
```
Signatures: locality (stencil), sparse structure, N ≫ 1e3, assembly = gather/scatter.

## I.6 Class 5 — sets × sites / multipoint design

```
while not opt_converged:                   # OPTIMIZE over SHARED design d
    for site in sites:                     # MAP (independent → parallel)
        y[site] = evaluate(system, d, site)
    F = reduce(weights, y)                 # REDUCE: weighted sum / worst-case
    d = step(d, grad(F))
# "run at one site" = the same cycle, MAP over one site
# coupled arrays (wakes): the MAP becomes an ordered SWEEP or a SOLVE
```

## I.7 Class 6 — stochastic optimization (random upstream output)

```
while not opt_converged:                   # OPTIMIZE over design d
    for s in range(n_samples):             # MAP over random draws (seeded)
        w = draw(dist, seed=base_seed + s) # CRN: SAME seeds every outer iteration
        y[s] = evaluate(system, d, w)
    F = statistic(y)                       # REDUCE: mean / quantile / CVaR
    d = step(d, grad(F))                   # valid only because seeds are common
```
Disciplines: common random numbers (else FD gradients are noise — probe P-F), sample size vs
tolerance, statistics as first-class outputs. Hook today: `@system_property(stochastic=True)`.

## I.8 Class 7 — closed-loop modeling on a real data timeseries

```
# replay / correlation:
for t, row in timeseries:                  # MARCH driven by RECORDED data
    set_measured_inputs(system, row)
    step(system, dt)
    err[t] = outputs(system) - row.measured_outputs
report(err)
# parameter estimation (system ID):
while not fit_converged:                   # OPTIMIZE over params p
    E = replay(timeseries, p)              # the whole MARCH is one objective eval
    p = step(p, grad(sum(E^2)))
```
Precedents in-repo: `test_dynamics` ω-fit; client rig-correlation data (Triton
`test_analysis/data_cache` + `testpoints`). Probe P-G demonstrates both halves today.

---

# PART II — What engforge executes today (verified)

```
run(**kw):
    for X in product(input_lists) x narrow_iter_frames:   # MAP — independent points only
        enter ProblemExec                                  # re-walks/recaches ALL refs
        apply_signals(declaration_order)                   # ┐ sweeps with NO dependency
        run_update_refs(declaration_order, one_level)      # ┘ sort and NO tol contract
        minimize(SLSQP, vars=all_selected, cons=all)       # the ONLY iterative construct
            # per objective/constraint eval: re-enter context; set x; sweep again;
            # lazily EVAL touched props.  con_eq -> minimize(1 + r^2) fallback
        post_signals(); save_row(); revert()

simulate(): MARCH via solve_ivp over name-concatenated per-component states
    # per step: one sweep + per-component block-diagonal rates (no cross-component
    # residual incidence); runs on a COPY and returns the dataframe
reduce:    parent @system_property over wide-collection refs
```

In alphabet terms: `MAP_product( SWEEP_decl ∘ OPTIMIZE_flat( EVAL_lazy ) )` + a separate
`MARCH( SWEEP )`.

Topology facts (each verified by execution or probe):
- Ownership is a tree; the lazy property DAG is correct per-read.
- All cross-component flow lives in declaration-ordered sweeps. **Measured (P-D): `update()` is
  called 6× per `run()` (12 after two runs) — there is no execution-count contract, so
  non-idempotent updates (accumulators, cost tallies) are broken by design; and under strong
  coupling the answer is declaration-order dependent (swap two class-body lines → results differ
  by 0.80, mirrored: (8.62, 9.19) vs (9.19, 8.62), both far from the true (20, 20)).**
- **Accidental iteration (new finding, P-B): `mode="both"` signals re-apply at every nested
  context entry, so one `run()` performs ~8 unplanned Gauss-Seidel sweeps.** Weak couplings
  therefore converge *by accident*; a strong coupling (ρ=0.9025) retains error 12.14 after a run
  and creeps across re-runs (4.35 → 1.56 → 0.56) — convergence with no tolerance contract.
  Reaching 1e-10 needs 232 controlled GS iterations (the ITERATE engforge lacks).
- Solver declarations resolve **downward through slots only** (P-A: a child residual referencing
  `parent.turb.torque` → `AssertionError: invalid parent`): couplings must be declared at a
  common ancestor.
- Collection members are tabulation-only: their `declare_var`/`con_eq`/updates are silently
  ignored (P-C: solver saw `['plain.x']` only; member fields untouched at 3.0). *(Until S3,
  2026-12-04: a wide collection's members' declarations join the problem since C4.)*
- `con_eq` has no Newton: residuals become a `1+r²` objective under flat SLSQP. On a small clean
  2×2 balance that works well (P-A: converged in 4 iterations / 13 evals, residual 1.2e-9,
  matching hand-Newton's answer) — the weakness is robustness/scaling and the missing
  flow-ordered sweep, not the small case.

---

# PART III — Coverage matrix (probe-backed)

| class | covered? | evidence for | evidence against |
|---|---|---|---|
| 1 feed-forward | **native** | the entire current feature set | sweep order is declaration luck (P-D); 6× redundant update calls per run (P-D) |
| 2 balanced network | **partial+** | flat SLSQP solved the 2×2 balance exactly (P-A: 4 it/13 evals, r=1.2e-9); **design/off-design unknown re-partition WORKS TODAY via combos** (P-E: `combos='design'` → PR=4.0 with Nmech untouched; `combos='offdesign'` → Nmech=6.0 with PR untouched) | downward-only declarations (P-A assertion); no Newton on residual blocks (robustness at scale unproven); no flow-ordered sweep |
| 3 coupled fixed point | **accidental only** | ~8 unplanned sweeps per run converge weak couplings (P-B) | no ITERATE contract: strong coupling leaves err 12.14, creeps across re-runs, no tolerance, order-dependent (P-B, P-D) |
| 4 continuum mesh | **not covered** | — | members invisible to solver (P-C); no neighbor refs; no assembly; per-object Python dispatch at N |
| 5 sets/multipoint | **partial** | MAP via input product & narrow iter; REDUCE via wide refs | member solver content ignored (P-C); no member coupling; no shared-design cross-point objective in one solve |
| 6 stochastic opt | **partial** | `stochastic=True` + list-sweep MC exist | no CRN: same design, 5 runs → 5 objectives (spread ~0.12); FD "gradients" spanned **109** vs true −2.0; hand-seeded CRN recovers −2.0256 exactly ×5 (P-F) — the gap is seed plumbing + statistics-REDUCE, not math |
| 7 closed-loop on data | **partial (all user code)** | replay RMSE 2e-5 at true params; system-ID recovered (k,c)=(9.9996, 0.5999) from (10, 0.6) in 86 evals (P-G) | measured-input injection = hand-written interpolation inside `update_state_constants` + `nonlinear=True` to defeat matrix caching; error accumulation and staleness are user code |

---

# PART IV — Minimal engine changes, through the levers

## IV.1 The levers (all existing idioms)

| lever | precedent | role |
|---|---|---|
| L1 decorator marking + **combos** selection | `@system_property`, `@cost_property(category=,mode=)`; `combo_filter`/`filter_vals` | methods become cycle participants, activated by `run(combos=…)` — **combos is the house segmentation tool for types of analysis**. Solver-scoped naming: **`@Solver.residual(combos=…)`** (method-local residual, consistent with `Solver.con_eq`), `@Solver.update(combos=…, before=/after=…)` for ordered sweep participation |
| L2 interface overrides | `update()`, `create_state_matrix()`, `_solver_override` | a component owns its block's inner solve (the `_solver_override` pattern generalized to SCC blocks); collection-level gather/assembly overrides |
| L3 args → collection fields | `run(base=[None, MetalBase()])` | member addressing via the input channel: broadcast `cells.T0=5`, per-member arrays, member sweeps; site sets `sites.current=[s1,s2,s3]` |
| L4 args → normal fields | `run(x=5, **{'comp.x': […]})` | the universal mutation channel — unchanged |

## IV.2 The changes

| # | change (engine-level) | unlocks | status |
|---|---|---|---|
| C1 | SWEEP in value-graph topological order with a **declared execution contract** (exactly-once per phase, or iterate-to-tol) — replaces declaration order and the accidental re-sweeps | correctness for 1–3; prereq for all | probe-proven need (P-B/P-D) |
| C2 | detect coupling cycles → ITERATE/SOLVE the block to tolerance inside each outer eval (SCC → GS/Aitken or Newton); `con_eq` blocks get real Newton | class 3; robustness for 2 | P-B shows 232-iteration ITERATE need; P-A shows Newton parity |
| C3 | generalized ref reach for existing string refs (sibling/parent/member) — resolver-only; largely obviated where `@Solver.residual` methods make deps visible by tracing | declare couplings where they live | P-A shows today's block |
| C4 | collection members become full problem citizens (vars/residuals/updates collected; parent set; copy fixed) | class 5; doorway to 4 | P-C proves the gap |
| C5 | **indexed peer Slots + member-block assembly**: a Slot may hold multiple indexed references to same-type components in N dimensions — structured sugar `i,j,k ±` for square cells (`self.nbr[+1,0,0].T`), index lists for unstructured; or **fixed-arity node slots** (a cube element holding 8 shared Node components — classic element↔node incidence). Peer slots are references, not owners (single-parent rule relaxed). Stencil properties (`dTdx = (nbr[+i].T − nbr[−i].T)/(nbr[+i].x − nbr[−i].x)`) read through them; identical-form members evaluate as one vectorized block whose Jacobian sparsity IS the slot-index pattern | class 4 | design (P-H shows the stencil Jacobian rows symbolically) |
| C6 | ~~unknown re-partition~~ — **covered today** by combo-selected vars over shared residuals | class 2 design/off-design | **P-E: done, no change needed** |
| C7 | cross-point aggregate: MAP subproblems sharing declared vars + statistics/weights REDUCE objective inside one problem; seeded-draw MAP for stochastic (CRN owned by the engine) | class 5 multipoint; class 6 | P-F quantifies the CRN requirement |
| C8 | measured-input channel for MARCH (timeseries → inputs per step) + error-accumulation hooks | class 7 ergonomics | P-G shows the contortion that works today |

Model code is unchanged by C1–C3 (same declarations, better engine); C4–C5 upgrade the existing
collection/Slot primitives; C7–C8 are assembly/plumbing. **No new user-facing classes.**

---

# PART V — Landed: explicit State & Result (the staging of Part IX)

*Implemented this pass. Model code is unchanged; what moved is WHERE mutable state and
result rows live.*

**Why.** A `sim_matrix` bug chase produced four stacked patches (row-slicing, data-owner
scopes, an owner stack, a time-restore) — all symptoms of one disease: **state scattered
across live objects + a recursive context singleton, and rows accumulating implicitly as a
side effect of property evaluation.** Every nested scope had to mutate-then-restore shared
state, and every restore path was a new bug surface.

**What landed.**

| structure | file | owns |
|---|---|---|
| `SystemState` | `engforge/state.py` | the typed snapshot: `capture / apply / updated / copy / diff`, plus the episode clock. **Backs `x_start` with a `SystemState`** — `set_checkpoint` (`problem_context.py:1886-1892`) builds `self.x_state = SystemState.capture(self)` and keeps `x_start = self.x_state.values` as an explicitly labelled legacy dict view; `record_state` (`:1787`) and `temp_state` (`:449, :479, :1793, :1912`) remain as readers. `apply(restore_time=)` separates *solver revert* (fields only — `revert_to_start` passes `restore_time=False`) from *episode restore* (fields + clock). |
| `Case` / `Result` | `engforge/results.py` | one input-point's inputs/rows/output; the run's cases. Recording is an explicit `case.record(...)` with the dedup policy (`force or not rows or changed`) moved out of the context. `Result` is a `Mapping`, so `run()["output"][i]` / `["input_sets"][i]` are unchanged. |

- `ProblemExec` keeps **no run-level row store**: `begin_case()` starts a point, `save_data`
  records on the active case, `numeric_data/dataframe` read the Result. Precisely: the row
  *store* is gone, but the `_data: list` class annotation survives (`problem_context.py:237`)
  along with `data=None` in `root_defined` (`:139`), and **`ProblemExec.data` now returns the
  ACTIVE case's rows** (`:529-532`), not the run's. `.data` (active case) and `.numeric_data`
  (whole run, `:2208-2211`) are one letter apart in name and very different in scope — a reader
  using `.data` to get the whole run gets one case.
- `simulate()` is now an **episode**: captures a `SystemState`, owns its `Case`, restores state
  *and* clock on exit. Transient cases keyed by time can no longer collide — the four patches
  are deleted, not kept.
- `system.last_result` exposes the Result; `system.dataframe` stays as the combined view.
  `simulate()` evaluates on a COPY, so its context never attaches to the original — it hands the
  Result back explicitly via `_last_result`, which `TabulationMixin.last_result`
  (`tabulation.py:104-121`) prefers, so "where did my rows go" has one answer regardless of
  entry point. (Verified: `Result(1 cases)` after a bare `simulate()`.) `TabulationMixin.dataframe`
  (`:84-102`) is now a three-level fallback shim — `last_context.dataframe` → `_patch_dataframe`
  → empty frame.

**Also landed with the input layer** (`engforge/inputs.py`, pure stdlib, no engforge imports):

- grouped matrix inputs — `"a,comp.b": [(1,2),(3,4)]`, joint (zipped) rows crossing the other
  factors. Verified partial factorial: `run(**{"kp,ki":[(2,1),(8,4)], "x":[1,2,3]})` → **6 cases,
  not 12**; dotted subkeys work (`{"x,comp.y":[(1,10),(2,20)]}` → 2 cases).
- `sequence=` validated; crossed innermost, overriding on key collision.
- `is_group_key` / `split_group_key` / `normalize_group_rows` / `expand_point_factors` /
  `count_points` — the last being the dry-run point count before an expensive sweep.
- **JSON input sets**: `load_input_sets(path)` accepts a flat document (the whole object is the
  inputs dict) or a sectioned one restricted to `RESERVED_SECTIONS = ('inputs','settings','sequence')`
  — an unknown top-level key next to `inputs` fails loudly rather than being silently dropped.
  `parse_cli_value` (JSON first, bare string fallback) and `parse_set_overrides` back the CLI.
- genuine bug fixes: `dxdt` clobber, `integrate` X0 merge, `sim_matrix` copy_system, and a typed
  `ComponentIterator.append` (the raw `UserList.append` bypassed both the type check and the
  reference-cache reset).

**Also landed: the change-event bus** (`engforge/events.py`) — the first concrete piece of
**M8 (§9, incremental recompute)**. §9's first bullet asks for attrs `on_setattr`
(`property_changed`) to be "repointed from the global boolean to the graph → eager dirty push";
the bus is that repointing, minus the graph that does not exist yet. Writes now *emit* instead of
only setting `_anything_changed`, so the dirty-push consumer can be added without touching the
DSL again.

| event | payload | emitted from |
|---|---|---|
| `VALUE_CHANGED` | `(instance, name, old, new)` | `configuration.property_changed` (`:199-213`) |
| `SLOT_CHANGED` | `(instance, name, old, new)` | same, when either side `isinstance Configuration` |
| `COLLECTION_CHANGED` | `(collection, key, item)` | `ComponentIter.__setitem__` (`component_collections.py:78-87`), `ComponentIterator.append` (`:219-230`) |

`bus` is a process-wide `pyee.EventEmitter`; emitters guard on `has_listeners`, so there is
**zero cost with no listeners**. `watch(event, fn)` is a context manager, so listeners are scoped
and unhooked on exit (verified: `has_listeners` back to `False` after the block). The one consumer
today is `ProblemExec._on_structural_change` → `comp_changed` → `min_refresh`.

Two entry conditions the 1.0 graph layer must respect (both measured):

1. **`VALUE_CHANGED`/`SLOT_CHANGED` do not fire on every write.** `property_changed`
   short-circuits (`configuration.py:164-168`) when there is **no active `ProblemExec` session**
   *and* `instance._anything_changed` is already `True` — and a freshly constructed system has
   that flag set. So a naive `with watch(VALUE_CHANGED, fn): s.x = 5` outside a run sees nothing;
   clearing the flag first yields `[('x', 1.0, 5.0)]`, and inside `run(x=[1.0,2.0])` the same
   watch sees 2 events. This is exactly the "tree-global boolean" §9 is replacing, now visible
   as an event-delivery gap rather than only a caching one.
2. **`SLOT_CHANGED` has an identity guard** (`configuration.py:210-211`, `if value is not cur`)
   that `VALUE_CHANGED` does not: re-assigning the *same* component is deliberately silent,
   because `is_different` is `True` for every non-scalar assignment and that case dominates call
   volume. `COLLECTION_CHANGED` is emitted from the collection methods directly and is **not**
   gated by `_anything_changed` at all.

**Also landed: two new `save_mode` values.** `save_modes = ["vars","nums","all","prob","sparse"]`
(`problem_context.py:150`; default `"all"`, `:124`), dispatched in `ProblemExec.output_state`
(`:1795-1827`).

| mode | ref set | measured on a 3-point sweep, 1 slot, 1 solver var |
|---|---|---|
| `vars` | the run's variable refs | `(3, 2)` |
| `nums` | numeric attributes + properties (str fields dropped) | `(3, 8)` |
| `all` | every system reference (default) | `(3, 10)` |
| `prob` | **new** — only the solver's problem vars. Objective refs (`Yref`) are deliberately **excluded**: a compiled objective is a control-flow wrapper, and calling one outside the solver loop re-enters the solver and raises `ProblemExitAtLevel`. Previously declared-but-`NotImplementedError`. | `(3, 2)` |
| `sparse` | **new** — same ref set as `all`, but each row stores only the **delta** vs the case's prior row (`Case.record_sparse`); `dense_rows`/`dense_dataframe` forward-fill them | `(3, 10)` — single-row cases cannot compress |

`sparse` pays off on transients, which is where the row counts live. Measured on a 2012-row
spring-mass simulation (`dt=0.02`, `endtime=4`, same model both runs):

| mode | rows | stored values | `dataframe` | NaN holes |
|---|---|---|---|---|
| `all` | 2012 | 46276 | (2012, 23) | 4024 |
| `sparse` | 2012 | **19323** | (2012, 23) | 26955 |
| `sparse` → `dense_dataframe` | 2012 | — | (2012, 23) | **4024** |

**58% fewer stored values for the same frame**, and the round trip is faithful: `dense_dataframe`'s
NaN count matches `all`'s exactly, and the integrated states agree to 0.0 (`x`, `v`). Only `time`
(1.1e-3) and the time-dependent `Fext` (0.011) differ, an artifact of the two runs being
independent rather than of sparsity. This directly serves §9's "row-save dedup is restated over
the tabulated node set" and is the storage shape a u-vector tabulation (§15.2) will want.

**Also landed: a shell entry point.** `Analysis.cli(args=None)` (`analysis.py:81-164`) is an
argparse front end — `--input-json PATH`, repeatable `--set KEY=VALUE` (JSON-parsed),
`--save-mode {vars,nums,all,prob,sparse}`, `--no-plots`, `--list-inputs`. Precedence is
file → `--set` → `sequence`, verified end to end: a sectioned file of
`{"x":[1,2], "kp,ki":[[2,1],[8,4]], "comp.y":5.0}` + `sequence:[{"x":9}]` under
`--set "x=[3,4]"` yields `Result(4 cases)` with every `input_set` carrying `x=9` — `--set`
replaced the file's `x`, then the `sequence` row overrode it. `--list-inputs` prints fields and
slots and returns `None`. `Analysis.run()` now **returns** the Result (it previously returned
nothing), matching §15.5's "`Analysis.run()` returns the same type".

Note `engforge/__init__.py` exports **none** of the new names — `Result`, `Case`, `SystemState`,
`events`, and the `inputs` helpers are imported from their modules. 1.0 should decide this
deliberately rather than by omission.

**Toolbox decoupling completed:** core carries no `CostModel`/`Economics` knowledge — the slot
auto-override, the collection veto, and `_cost_update` are deleted. Toolboxes declare intent
explicitly (`Slot.define(X, none_ok=True, default_ok=False)`) and hook the update phase by
overriding `update()` on their own classes (engforge-econ does exactly this).

**Verification.** `conda run -n pace python -m unittest discover -s engforge/test -p "test_*.py"`
→ **`Ran 129 tests ... OK`**. (This paragraph previously claimed 92; the suite has grown with the
work below.) Four test files landed with this pass:

| file | tests | covers |
|---|---|---|
| `engforge/test/test_input_groups.py` | 15 | group-key parsing, zipped rows, partial-factorial point counts, `sequence` precedence |
| `engforge/test/test_state_results.py` | 18 | `SystemState` capture/apply/updated/copy/diff; `Case`/`Result` ownership, dedup, sparse round trip |
| `engforge/test/test_events.py` | 12 | the three events, `watch()` scoping, emission entry conditions |
| `engforge/test/test_cli_inputs.py` | 14 | `load_input_sets` both shapes, section validation, `--set` parsing and precedence |

**Also landed: one `Case` per sweep point** (this section previously recorded the 2N-case
defect as unfixed; it is fixed, and `examples/transient_control.py` — which crashed on it —
now runs end to end and reports `ran 4 transients (2 gain-sets x 2 profiles — not 8)`).
**Two** layers open a case per point — `solveable.py:402` (`session.begin_case(icur)` per
input point) and `dynamics.py:640` (`pbx.begin_case(...)` per episode) — so a sweep of N
points used to emit **2N** cases, with `input_sets` duplicated and half of
`result["output"]` as `None`. The fix is in case ownership rather than another patch, per
this part's thesis: `begin_case` (`problem_context.py:500-518`) **collapses** a trailing
case that never recorded a row and merges the new inputs into it, so the matrix point's
case and the episode's case are the same `Case` (an un-recorded case holds nothing worth
keeping, so collapsing is lossless, and merging the inputs keeps the row provenance —
matrix point + episode `X0`). Measured on the README's two-damping spring-mass sweep:

```
sim_matrix(dt=0.01, endtime=2, u=[0.0, 0.1], ...) -> Result(2 cases)
  input_sets  {0:{'u':0.0}, 1:{'u':0.1}}
  output      [DataFrame, DataFrame]
  rows/case   [1012, 1012]
  dataframe   (2024, 23)                                             # 2 x 1012
```

## V.N — Landed since: run input, naming authority, per-root resolution

A second pass landed the 1.0 run-input layer, the solver naming fix, an audit-driven cleanup, and
the first structural step of the per-root Problem (Part IX M-numbers in parens). Full suite green
throughout (151 core, 17 econ, 1 thermo, 7 examples).

**Run input (one structure for code + JSON/CLI).**
- `engforge/run_config.py` — `RunConfig(method, tol, options)`, a serializable (dict round-trip,
  YAML/JSON-safe) optimizer-settings object. It reaches scipy via `solve_min` (`setdefault`, so an
  explicit per-call kwarg still wins); empty default = scipy's own behavior. This gives the former
  dead `min_kw_dflt` a real, user-controllable home on the steady-state path.
- **Structured `run()`** — `run(inputs=, scope=, config=, sequence=, **shorthand)`, matching the
  JSON `{inputs, settings, sequence}` shape; the flat shorthand still routes into the right bucket.
  This makes the **state (inputs) vs settings (everything else)** split structural.

**One naming authority (the dotted-var bug).** `SolverInstance.get_alias` now returns the declared
var string, so a dotted slot var (`declare_var('comp.x')`) composes to the canonical dotted ref name
and actually solves — previously it keyed the leaf (`'x'`), mismatched the writeback space, and the
solver silently reported success at the start value. Leaf declarations are byte-identical.
`declare_var(on_missing='warn'|'error'|'skip')` handles a var whose target slot is empty, applied
once per problem at establishment.

**Audit cleanup (dead forks removed).** `_solver_override` (never set True; dead branch),
`SOLVER_OPTIONS` (no readers), the `Yref`/`sys_solver_objectives` dead store, the unused `norm_x`
X-normalization, and ~219 lines of commented-out root/Jacobian solver were deleted. Known bugs
fixed: the `con_info` double-append that mislabeled `Ycon`, the dead run-timing branch, and the
`_prob_levels` strong-ref leak. Deferred with evidence: `_anything_changed_` removal waits for the
Stage-4 dirty-set (three live cache consumers + cross-repo API); the var/bound combo-default
divergence needs the two combo forks merged (a naive fix regressed slider-crank).

**Per-root Problem — multi-root coexistence (toward the Part IX engine).** Each context carries an
explicit `parent` (the enclosing context; `None` for a root) with `is_root` and a `root` property
that walks the chain. Session resolution (`get_sesh`, `__getattr__` for the ~20 shared
`root_possible` names) follows the context's **own** parent chain to its root, not the process-global
`class_cache.session`. The active-root tracking is now a LIFO **stack**: entering a root pushes the
previous active root and exiting pops it back, so a later root no longer clobbers an earlier one, and
`problems_dict` is keyed by a unique id per context (no more `[True]` eviction). `run(root=True)` /
`ProblemExec(..., root=True)` forces an **independent new root** even while another is active — a
different system is allowed, since a forced root establishes its own. Verified (`test_problem_roots`):
two different-system roots A and B coexist in nested `with` blocks, each resolves to itself, A is
suspended on the stack while B is active, and B's exit restores A. This is the two-Pareto-front
capability.

The **routing principle** (ratified): a child branches from the root's `SystemState` as captured at
`run()` entry, overlays only its own inputs, and derives its own scope — the shared thing across the
tree is *state, not config*, the right model for differential/nonlinear systems.

**Remaining (2c):** a child still inherits the root's `_slv_kw` and does not yet build its own
problem definition, so per-child re-scoping (different combos per child) is the next increment; the
resolution/lifecycle groundwork for it is in place.

**Owned graph + cycle detection (Part IX M2/M4/M10 seed) — landed, report-only.** `engforge/problem/graph.py`
(`ProblemGraph`) builds the dependency DAG over a system's fields and properties, keyed by the dotted ref
name. Edges come from a static bytecode scan of each `@system_property` getter (the `self.<attr>` /
`self.<comp>.<attr>` read chains, 3.12 method-form aware) — an over-approximation, so a reported
"no cycle" is trustworthy. **Strongly-connected components of size > 1 are algebraic update cycles**,
`layers()` gives the feed-forward topological order, and `report()` prints both. Exposed as
`Problem.graph`; `run(cycle_check='warn'|'error')` applies the policy once at establishment (default
off → report-only, zero solve-behavior change). This is the direct answer to "check for update
cycles" — the core 1.0 convergence concern. Verified (`test_graph_cycles`): a feed-forward model
reports none with `comp.twoy` ordered before `s`; a model whose two properties read each other is
flagged as one SCC and `cycle_check='error'` raises on it. Enforcement (layer-ordered
execution replacing declaration order; stochastic-node poisoning; structure-key plan cache) is
Part IX M4/M8, deferred — it changes execution order and must be measured against the examples.

**ProblemState — the per-root state object (Part IX M8 seed) — landed, additive.** `engforge/state.py`
adds `ProblemState`, owned by each root (`Problem.state`): it holds the start checkpoint (a
`SystemState`) and, while its root is active, an **event-driven dirty set** of the
`(component, attr)` pairs changed since the last `clear()` — fed by `VALUE_CHANGED` on the bus,
subscribed at root enter and removed at teardown alongside the structural-event listeners. This is
the explicit, per-tree answer to "what changed" that will replace the tree-walking
`System.anything_changed` (a full recursive walk per read, load-bearing for `solver_cached`). It is
additive for now — it *records* changes; it does not yet gate caching. Removing `_anything_changed_`
still waits for this to drive the cache-invalidation path AND for lockstep migration of
engforge-econ / -structures / -thermo, which read/write the public `anything_changed` API (audit
#iii). Verified (`test_problem_state`): a value write marks its attr dirty, the checkpoint is a
`SystemState`, and the listener is removed when the root exits.

### 1.0 ALPHA PASS — LANDED (2026-10)

The four behavior-changing stages and both Part X worst-case validation examples landed in
priority order, each gated on the full suite. **Green throughout: 183 core, 17 econ, 1 thermo,
9 examples.** Cross-repo migration was lockstep (no shim).

- **Stage 4 (complete) — retired the tree-walk `anything_changed`.** Monotonic change tokens
  (`Configuration._change_token` / `_subtree_token`; `mark_changed()` bumps self + ancestors,
  O(depth) write / O(1) read) replace the flag. `cached_system_property` / `solver_cached` compare
  a per-property token; run-gating uses `SolveableMixin.tree_changed`; `save_data` dedups on
  `_last_saved_token`. Deleted `System._anything_changed`/`mark_all_comps_changed`,
  `TabulationMixin.anything_changed`, the `_anything_changed_` flag. **Writable clock:**
  `_deactivate_root` restores `system._last_context` to the active parent root, so `system.time`
  reads the active root's clock (nested-episode clock isolation — the MPC prerequisite). Lockstep:
  econ `costs.py` → `mark_changed()`, thermo `fluid_material.py` → token compare, structures
  `structure.py` → `mark_changed()` + `save_data(force=True)`.
- **Stage 6 (partly RETIRED) — persistent transients.** Kept: the transient inner solve is a
  single persistent `tr_slvr` context reused per rate eval (was rebuilt per RHS call),
  bit-equivalent. Removed (2026-11-30): the `@system_property(depends=, opaque=)` escape hatch —
  it only fed the report-only graph.
  **REMOVED — the `capture_state`/`apply_state` hooks and `SystemState.opaque`.** They let a
  component snapshot data it holds outside its fields, but only `SystemState.capture`/`apply` ever
  consulted them: `diff()` could not see the data, `updated()` shared it between branches,
  `copy_config_at_state()` dropped it, and restoring it did not invalidate cached properties. No
  toolbox used them — the two that hold data outside fields (`engforge-structures`: the FEA model;
  `engforge-econ`: cost tallies) recompute it from fields and call `mark_changed()`. That is the
  rule now: **state is fields; anything else a component keeps is a cache it re-derives or keys on
  its inputs.**
  **REMOVED — `SolveableMixin.solve_locally` + `SolverMixin.local_solve`** (and the subtree prune in
  `collect_solver_refs`): "local solve" re-rooted a fresh `ProblemExec` + `solve_min` at least twice
  per parent residual evaluation, cached nothing, and ignored the parent's scope — an inner iterative
  solve, which makes the outer residual noisy at the inner tolerance and so corrupts the gradient the
  outer solve estimates (the steady solve is scipy 2-point finite differences — §VII.1, §15.11 — not
  complex step). It had no consumer anywhere (core examples, sandbox, thermo, structures, econ all
  grep-clean). Its replacement is one solve narrowed by selection. **Selection closure** — the
  selected unknowns expanded to whole coincidence classes and whole matched blocks, unselected blocks
  frozen and reported — is the planned form and is **NOT implemented**: today `slv_vars` name-filters
  residuals and signals too, so naming only an unknown drops the residual that closes it (pinned in
  `test_local_solve.py`).
- **Stage 3b — update collection recurses the whole subtree** (grandchildren now participate).
  The dependency graph stays an opt-in diagnostic: `cycle_check` is off by default
  (`'warn'`/`'error'` on request). The BlockPlan structural planner, graph-layer update ordering and
  the 2026-11 `engforge.problems` kernel were removed 2026-11-30 (archived in `sandbox/attempt1/`).
- **Stage 5 (partial) — `values()` + `format_columns` untangle landed.** `ProblemExec.values(keys=...)`
  is the 1.0 live-state inspector (replaces the `data_dict` object surface); `format_columns` became a
  pure helper (no system callback) and was removed on 2026-12-04: it only lower-cased column names,
  so a run's frame and a case's frame disagreed on them (a column now has its recorded name). The hard-DROP of `data_dict` + system-object `dataframe` is
  **deferred** — pure API churn, wide blast radius (plotting, CSV, econ's 22 keyed asserts +
  `internal_references`, structures `beam_dataframe`), no capability gain. Best done as a focused
  follow-up at commit time.
- **Worst-case examples (both CUT — see the rescope).** `examples/aeroelastic_blackbox.py` and
  `examples/mpc_transient.py` were written to anchor Part X and are cut by the 1.0 corpus audit
  (the two files are still on disk, untracked, until the deletion is signed off):
  - *aeroelastic_blackbox* contained **no black box** — both "external solvers" were ~10-line
    in-file relaxations converging to the closed form, every coupling went through one `update()`
    with 3 cross-component writes (the deprecated pattern), and its assertions duplicated
    `test_properties_cache` and `test_graph_cycles.TestOpaqueDepends` (plus the hook tests, removed
    with the hooks). The declared-dependency seam is tested directly and remains supported. The real black-box
    anchor is the `engforge-structures`/PyNite integration, which is also the trigger for any
    opaque-node gradient policy.
  - *mpc_transient* used engforge only as a `simulate()` subroutine: scipy `minimize_scalar` called
    directly, 20 hand-stitched episodes with the state carried in a Python variable and re-injected
    via `X0`, clock restarting each episode — no native nesting at all. `examples/transient_control.py`
    is the native closed-loop pattern (controller as a Component, one transient, `simulate` sweep).
    MPC returns when trajectory decision variables exist (Part X names that axis unbuilt).

**Not committed yet** (standing per-action-permission rule): the working tree holds all of the above.
`NEXT_STEPS_2026-10-18.md` is ready to delete once this pass is committed.

### What remains (behavior-changing / cross-repo — focused work per stage) [SUPERSEDED — see "1.0 ALPHA PASS — LANDED" above]

The additive per-root foundation is complete and green (165 core, 17 econ, 1 thermo, 7 examples).
The static part of the graph is now computed at **startup**: `TabulationMixin.cls_property_dependencies`
scans each `@system_property` getter's read-chains once per class (in `pre_compile`) and caches them
on the class, so `ProblemGraph` (renamed from the earlier `RefGraph`; `engforge/problem/graph.py`)
assembles the per-problem graph by stitching those cached chains along the instance tree — no
bytecode scanning per run.

**2c — per-child re-scoping: DONE (via `root=True`).** A re-scoping child is a nested root on the
same system with its own combo selection: it checkpoints the system's current state and derives its
own `Xref`/scope, and the outer scope is restored on exit. Verified (`test_problem_roots`): under an
active `combos='design'` context (`Xref={A}`), a nested `ProblemExec(sys, {'combos':'offdesign'},
root=True)` has `Xref={N}` — the routing principle (child branches state, derives own scope) realized
with no new concept.

The remaining stages each change runtime behavior or break an API and so are landed separately,
each measured against the full suite + examples:
- **3b** — layer-ordered execution (the graph's `layers()` drives `update`/signal order, replacing
  declaration order) + stochastic-node poisoning + a structure-key plan cache; changes evaluation
  order, so it is gated on example-by-example equivalence.
- **4 (completion)** — route `anything_changed`/`solver_cached` invalidation through the
  `ProblemState` dirty set and retire `_anything_changed_`, in lockstep with the toolboxes.
- **5** — hard-drop the `data_dict`/`dataframe` object surface (audit) with the econ keyed-assert
  migration to the `Result` path.
- **6** — subproblem hierarchy: a self-solving subsystem as an opaque `Y=F(X)` node, and transient
  inner solves re-entered against a compiled plan instead of recompiled per step.

---

# PART VI — Parallel problem contexts (analysis)

> **This part is ANALYSIS ONLY. No code from it has landed.** Nothing in `engforge/` was changed
> by this investigation; the repo is untouched. Part V above is the shipped record — this part
> is a measured answer to "can two `ProblemExec`s run at once, and do we want them to?" The
> experiment scripts are `e1_state_tree.py`, `e2_two_sessions.py`, `e3_threads.py`, `e3b_race.py`,
> `e3c_runrace.py`, `e4_copies.py`, `e5_pickle.py`, `e6_pareto.py`, `e7_groups.py`,
> `e8_threadlocal.py`, `e8b_tlmeta.py`, `e9_alias_rate.py`, `e10_timing.py` (sandbox/scratch, not
> shipped). The suite is green throughout (`Ran 129 tests ... OK`).

**Motivating case:** two Pareto fronts over one drivetrain (a light motor and a heavy one), each
swept over gear ratio and duty cycle.

## VI.1 What works today: one context, a tree of states

`SystemState` (Part V) is already a persistent-tree node, which is the parallelism primitive we
actually needed. `capture` reads every settable ref through the session, `updated(point)` returns
a **new** node (verified: `root.values is leaf.values` → `False`), and `apply` writes back through
`Ref.refset_input`. So branching and restoring is explicit and cheap:

```python
with ProblemExec(sys, {}, level_name="top") as px:
    root = SystemState.capture(px)              # 6 refs: a, b, comp, comp.name, comp.y, name
    for name, cfg in fronts.items():
        branch = root.updated(cfg)              # this front's root — a NEW node
        px.begin_case({"front": name})          # explicit row ownership (V)
        for gear in gears:
            for duty in duties:
                branch.updated({"gear": gear, "duty": duty}).apply(px)
                px.save_data(force=True)
        branch.apply(px)                        # restore the branch root
    root.apply(px)                              # restore everything
```

Measured: depth-2 branching round-trips **exactly** — `root.diff(after) == {}`, with `a, b, comp.y`
back to `2.0, 3.0, 1.0` and the derived `s` back to `312.0`. Slot components are *in* the state
(key `comp` holds the instance), so after `s.comp = Inner(y=99.0)` an `apply` restored the
**original object** (`s.comp is orig` → `True`, `y` back to `1.0`).

Both routes to the two-front problem were run and agree. One context with one `begin_case` per
front gave 2 cases × 8 rows = 16 combined rows; two *sequential* contexts over two
`copy_config_at_state()` duplicates gave 8 rows each. **The Pareto fronts were identical** —
light `[(1.0, 0.25, 12.5, 7.25) … (4.0, 0.75, 150.0, 24.75)]`, heavy
`[… (4.0, 0.75, 1200.0, 59.75)]`. Wall time for both fronts: **~5 ms**. There is no correctness
motive for parallelism here, only a throughput one, and throughput is not the bottleneck.

## VI.2 Why simultaneous contexts cannot work today

`ProblemExec.class_cache = ProblemExec` (`problem_context.py:2346`) and `__enter__` does
`self.class_cache.session = self` (`:837`). The session is therefore a **plain class attribute on
a module-level class** — not a `threading.local`, not a `ContextVar`. Grepping the module for
`threading.local`, `contextvars`, `ContextVar`, `threading.Lock`, `import threading` returns
**zero hits for all five**. `'session' in ProblemExec.__dict__` is `False` before enter, `True`
inside, `False` after — and a second thread reads the first thread's session (verified directly).

Two failure paths, both observed:

- **Guarded path.** Opening a context on a *different* instance while a session exists raises from
  `__init__:436-438` — `IllegalArgument: somethings wrong! change of comp!`. Nesting on the *same*
  instance does not create a second session at all: `__enter__:834` returns
  `self.class_cache.session`, so `with ProblemExec(A, level_name="child") as px` hands back the
  **top** object (`px is outer_sesh` → `True`), sharing one `Result`. **Levels are bookkeeping,
  not isolation.**
- **Unguarded path.** The guard only fires if a session exists *at construction time*. Construct
  two contexts first, then enter both: both are top-level (`_problem_id is True`, `:462`) and the
  second **silently clobbers** the class attribute. The first context's `__exit__` then does not
  clear it — `clean_context` (`:1067-1073`) only deletes when `session is self` — so the session
  **leaks past exit** and a later unrelated `C.run()` raises `IllegalArgument`. Worse, `inst_sesh`
  is cached lazily by `get_sesh` (`:600`, reached on the first `.sesh`), so each context keeps resolving `.sesh` to itself and the
  divergence is invisible from the inside.

Threads hit both paths at random. 20 barrier-synchronized trials, two threads, two instances:
**16 × `IllegalArgument`**, **3 × `AttributeError: type object 'ProblemExec' has no attribute
'session'`** (from `exit_action`), **1 × no exception but aliased state** — **0 / 20 clean**.
Concurrent `System.run()`, 15 trials: every trial had exactly one thread raise `IllegalArgument`.
The exact tally moves between reruns (the original pass measured 19/1 and 9-of-15); what is stable
is that the clean rate is zero and that *one* of the outcomes is silent corruption rather than an
exception. That is the dangerous one — it passes in dev and fails in CI.

## VI.3 Are duplicate entities required? Yes.

State lives in live attrs objects; `SystemState` is a snapshot *of* them, not a store the context
reads through. So two explorations of one instance alias each other. With sessions already isolated
(thread-local prototype) and a 1 ms window between set and read:

| entities | corrupt reads (per thread, 300 reads) |
|---|---|
| one shared instance | **298 / 300** and **298 / 300** |
| `copy_config_at_state()` duplicates | **0 / 300** and **0 / 300** |

An earlier shared-instance trial showed T1 writing `a=10.0` and reading back `a=20.0, s=30.0` —
wrong numbers, **no exception**. **Session isolation without entity duplication converts loud
failures into silent ones**, which is strictly worse. The invariant to document alongside any
isolation work is *one entity graph per context*.

*(2026-12-03: `copy_config_at_state()` was deleted in S1 of Part XI. Nothing called it, and
`parent`, which it kept, goes in S2. Read the rest of this paragraph as the record of that
measurement.)* The copy mechanism to use is `copy_config_at_state()` (`configuration.py:433`, recursive
`attrs.evolve` with an identity map): `B.comp is A.comp` → `False`, mutations do not leak either
direction, and `B.comp.parent is B` → `True`. **Avoid `clone()`** (`system.py:114`,
`copy.deepcopy`): `TabulationMixin.__getstate__` (`tabulation.py:53-58`) pops `parent`, so the
clone and its components end up with **no `parent` attribute at all**
(`hasattr(C.comp,'parent')` → `False`). It still runs, which makes it a landmine rather than an
error. `copy_system=True` inside a context works and leaves the original untouched.

## VI.4 Three options, ranked

**(i) Sequential state tree — available today, zero change.** Already correct and exact (VI.1).
Cost: nothing. Breaks: nothing. The honest answer at current problem sizes.

**(ii) Thread-local `session` + duplicated entities.** Prototyped. A naive
`class_cache = threading.local()` breaks exactly one line — `:827
isinstance(self, self.class_cache)` → `TypeError: isinstance() arg 2 must be a type`. Routing
`session` through a metaclass-backed thread-local **class** keeps `isinstance` legal, and then:
**25 / 25** concurrent `run()` trials exactly correct, 4 threads × 4 copies all correct. Fallout: a
cosmetic `change of execution class!` warning (`:828`), and `level_number` must stay shared because
instances read `self.level_number` for log formatting. Real cost: ~15 lines in core plus a
documented invariant. **This is the right eventual fix** — it changes a storage class, not a
concept.

**(iii) Process-pool fan-out.** Pickle decides it. On **this probe's model** — a plain
`System` with two fields and one slot, *no solver attributes* — a **fresh** system pickles
(534 B), and `SystemState` (434 B; 165 B numeric-only), `Case` (394 B),
`Result(system=None)` (607 B) and `dataframe` (1055 B) all pickle. But **after a run**,
`pickle.dumps(system)` fails — `AttributeError: Can't get local object
'Ref.setup_calls.<locals>.<lambda>'` — via `_last_context`; same failure for `Result` with
`system` attached and for `ProblemExec`.

That "fresh system pickles" result does **not** generalize, and the generalization would be
the dangerous read: a system carrying `Solver` attributes does not pickle at **all**, not
even freshly constructed, because `Solver.declare_var` generates a class per variable that
does not exist at module scope for the unpickler to find (`PicklingError: Can't pickle
<class 'engforge.attributes.Solver_var_<var>_<hash>'>`). Since every system worth fanning
out has solver attributes, the conclusion is the stronger one either way: children must
*build* their own system from a spec and return plain data. (Byte counts above are from one
probe run and are not stable — instance names are auto-generated at random length.) That works (`spawn` Pool
verified end to end). The problem is economics: 4 jobs × 144 points cost **0.70–1.15 s sequential
vs 5.8–6.8 s** in `Pool(4)` — a **0.12–0.17× "speedup"** — because the spawn+import floor is
**~4.8–6.5 s** while one job is **0.14–0.16 s**. (Ranges are across reruns on one macOS machine
with a trivial model; the floor is roughly fixed, so the crossover depends entirely on real model
cost.) Only worth it once a single job runs for seconds.

## VI.5 Judged against the project's rules

| rule | verdict |
|---|---|
| **Everything is a Component** | None of the options add a user-facing class. (ii) changes where `session` is stored; (iii) is a deployment topology. Neutral-to-good. |
| **Concept parsimony** | (i) adds **zero** concepts — `SystemState` already does the work, which is the strongest argument for it. (ii) adds one invariant ("one entity graph per context") and no vocabulary. (iii) adds a spec/serialization boundary, a real new concept, and should be resisted until forced. |
| **Combos as segmentation** | Decisive. Two Pareto fronts are two *segments of one analysis*, and combos + the grouped matrix key are the house tools for exactly that. Reaching for threads to express segmentation would duplicate a mechanism that already exists. |
| **Explicit over implicit** | The current `class_cache.session` singleton is the *most implicit* thing in the execution path — an invisible global whose clobbering is silent (VI.2). (ii) is therefore a parsimony *win*, not just a concurrency feature: it makes "which session am I in" answerable. The state tree (i) is explicit by construction (`capture`/`apply`/`begin_case`). |

Consistent with §15.2 (flat `u` can't carry revert alone) and §15.13 (selection can be
structural): per-context isolation is a **storage** question, which is what makes (ii) small.

## VI.6 Recommendation for the two-front case

**Don't parallelize.** Make it **one run** and segment the frame — the grouped matrix key
(Part V) already expresses "two fronts" exactly. Verified: 16 cases, 16 rows, 8 per front,
numerically identical to both the state-tree and two-copy answers:

```python
res = drive.run(**{
    "motor.mass,motor.kv": [(0.5, 100.0), (4.0, 100.0)],   # the two fronts, joint
    "gear": [1., 2., 3., 4.],
    "duty": [0.25, 0.75],
})
df = res.dataframe                      # run() returns the Result (Part V)

light = df[df["motor.mass"] == 0.5]     # 8 rows
heavy = df[df["motor.mass"] == 4.0]     # 8 rows
```

Escalation ladder: reach for the explicit `SystemState` tree (VI.1) only when fronts need
*different sweep grids*; adopt thread-local sessions (option ii) when wall time actually hurts,
and only together with per-context duplicates (`copy_config_at_state()` is deleted, see above);
fan out to processes only when one
front's run takes seconds, not milliseconds.

## VI.7 What was NOT verified

Thread-safety of the **solver** under option (ii) — the prototype exercised `run`/`eval`/`sys_slvr`,
not scipy `minimize` paths, transients (`dxdt=True`), signals, `ComponentIterator`, or the new pyee
bus (whose `bus` is **also process-wide**, so listeners are a second shared global with the same
class of problem). Whether `attrs.evolve`-based copies preserve dynamics state
(`setup_global_dynamics`), plot attributes, or `Analysis` report wiring. Whether `problems_dict`
(a `WeakValueDictionary`, `:217`) misbehaves under concurrent mutation. Whether the `clone()`
`parent` drop breaks something not exercised here. Timings are one machine, one trivial model.

---

# PART VII — The ref space: where the DAG meets the solver matrix (measured)

> **Status: measurement + git-ignored prototype. Four property/caching bug-fixes landed in core
> with tests (`test_properties_cache.py`).** This part answers one design question — *every component
> is a black box `Y = F(X)` from its state X to its properties Y; where does the "solver matrix" live,
> and can we bring the refs into one space the DAG operates on?* Everything below was run, not
> asserted. Prototypes: `sandbox/ref_space.py`, `sandbox/dp_eval.py`, `sandbox/viz_space.py` (all
> git-ignored, `.gitignore:27`). Measurement harness: background workflow `wf_1e8290be-d7b` plus a
> determinism-classifier pass.

## VII.1 The gap, stated plainly: the solver matrix is not a matrix

`refmin_solve` (`solver_utils.py:219-264`) hands scipy `vars = list(Xref.keys())` — an *ordered dict
of keys* — and calls `sciopt.minimize(Fc, Xo, **kw)` with **no `jac=`, no `hess=`, no sparsity**
(captured at the call: the only kwargs reaching scipy on the steady-state path are
`['bounds','constraints']`). scipy therefore finite-differences everything itself: one-sided 2-point,
step `h ≈ 1.49e-8·max(1,|x|)` (verified empirically — `h=1.49e-8` for `|x|≤1`, `2.73e-7` for `x=18.3`).
No code anywhere computes a Jacobian (`calcJacobean` is commented out, `solver_utils.py:568-613`; the
standing TODO is `:258`). And x-normalization is dead: `norm_x = handle_normalize(...)` is assigned at
`:246` and **never read again** (`inspect.getsource(...).count('norm_x') == 1`), so a variable of SI
magnitude 1e-6 silently gets a **1.5% perturbation reported as a derivative**.

So the refs never enter a space. They are ordered keys into a black-box closure. Meanwhile the
inspected DAG lived in a separate `sandbox/problem_map.py` pass with its *own* node identity, built
from class inspection rather than the live session. That disconnect is exactly what "we were bringing
the refs into a space (or so I thought)" names. VII builds the connection.

## VII.2 The model: `Y = F(X)`, measured

Per component, state X (settable fields + solver unknowns) maps to properties Y through
`@system_property` bodies, composed across slots, collections, and `Signal`/`update()` broadcasts.
The empirical oracle (`SystemState.capture` → perturb one x → re-read every property → bit-exact
diff → `SystemState.apply` restore, verified exact) gives the true dependency matrix `D[y][x]` and its
magnitudes (= the measured Jacobian). Caveats found by perturbation, not assumed:

- **Signals create dependencies no property body contains.** `update()` writes sibling fields
  (`for b in self.branches.data.values(): b.dP = self.dP`) — a cross-component edge invisible to any
  reading of `fget` alone. Perturbation reveals it; a static body scan does not.
- **`run_id` / `converged` read solver *history*, not X** (`system.py:77-95`). They are not `F(X)` and
  must never enter a cached Y. At rest both read `None`; during a run they are history-dependent by
  design.
- **`cache_dXdt` writes the dynamics matrices onto `self` from inside a property read** — a real
  state-in-a-getter smell, flagged for the M8 memoizer to eventually subsume.
- Across **105 properties / 23 classes** (test components + the four examples), **user model math is
  100% deterministic**; every flagged property is framework-inherited.

## VII.3 The bridge: one graph, node identity = the session's dotted ref name

`sandbox/ref_space.py:build_space(ctx)` takes a live `ProblemExec` and returns one `networkx.DiGraph`
whose nodes are keyed by `sesh.all_refs['attributes'] | ['properties']` — the same flattening
`all_system_references` does, one naming authority. Edges come from a **hybrid**: `@system_property`
descriptor-stack tracing for property→property, the perturbation oracle for field→property and
field→field (i.e. `update()`/signals). Roles come from the solver's own ref sets, never re-inspected:
`solver_x ← all_problem_vars`, `residual/inequality ← problem_eq/problem_ineq`, `objective ← Yref`.
**The solver matrix is then the induced submatrix**: predicted Jacobian sparsity = "can this Xref node
reach this residual row in the graph."

Predicted sparsity vs measured finite-difference, in the solver's own `Xref`/`Yref` order:

| model / partition | solver TP/FP/**FN** | full-D TP/FP/**FN** |
|---|---|---|
| CubeSystem `[combos=*, signals OFF]` | 20/0/**0** | 110/0/**0** |
| CubeSystem `[combos=*, signals ON]` | 100/24/**0** | 107/0/**0** |
| SpringMass `@ v=2,a=1,t=0` | 2/0/**0** | 30/3/**0** |
| SpringMass `@ t=0.7` | 2/0/**0** | 33/0/**0** |
| Spool `[combos=DESIGN]` | 2/0/**0** | 36/0/**0** |
| Spool `[combos=OFFDESIGN]` | 4/0/**0** | 36/0/**0** |
| Spool `[combos=design,offdesign]` | 6/0/**0** | 36/0/**0** |
| Manifold `[combos=balance]` | 4/0/**0** | 22/0/**0** |

**Zero false negatives across all 8 configs.** (False *positives* on CubeSystem-signals-on are safe —
they over-cover; a few `wrap_f` function-valued declarations are unnameable and reported, not guessed.)
The combos result is the important one: selecting `DESIGN` vs `OFFDESIGN` on the same Spool gives
**different X nodes (hardware `A_t,S_t` vs operating `N,W`) with the same two residual nodes** — read
from the live session, confirming combos is the segmentation lever (Part IV) with nothing new added.

A defect surfaced building the join: the naive bridge `get_parent_key(decl)+ref.key` points a
cross-component constraint (`x_lim = con_ineq("x","comp.x")`) at the *system's* `x` instead of
`comp.x`. **Any RefSpace must resolve a solver term through `ref.comp`, not the declaration's parent
key.** Caught by predicted-vs-measured, fixed in the prototype.

## VII.4 Inspection: static vs value-callback, and the sound hybrid rule

Two methods, each incomplete alone; the union is complete on the models tested:

- **Static bytecode** (`dis`) is the skeleton, **not a superset**: it over-approximates branches (safe)
  but under-approximates loops, helper calls, and `getattr` (unsafe — misses real edges).
- **Value-callback tracing** is path-exact, **therefore unsound by construction** for any cache that
  outlives a branch flip: its map is valid only under the guard conjunction it was recorded on.

The sound hybrid (what the M2/M3 engine must assume): static skeleton + traced confirmation, with an
explicit **unknown → depends-on-everything fallback** that is **transitive** (poison the forward
closure). A foreign C/ufunc call silently converts a dependency into a constant — force the dep set to
static and void any affine claim. **The residual is `update() ∘ fget`, not `fget`** — trace from the
solver's entry with `update()` inside the traced region, or every sibling-shared unknown is invisible.
**Invalidation must precede `update()`** — no dependency map fixes the wrong order.

## VII.5 Dynamic programming: real in eval-counts, break-even in today's wall clock

`sandbox/dp_eval.py` memoizes evaluation over the DAG and, for one finite-difference probe that
perturbs one x, recomputes only that x's reachable cone. Jacobian agreement with the naive full
re-evaluation is **bit-exact (max |Δ| = 0.0, no tolerance needed)** — and the harness has teeth: three
deliberately-crippled variants produce provably-wrong Jacobians (stale-cache corrupts a field;
non-transitive poison → 1/14 cells wrong; no fallback → 2/14 wrong).

Speedup, counted `fget` calls (the honest metric; `cse` = memoize-within-one-sweep, needs no graph):

| model | naive | cse | dp | dp/naive | dp/cse |
|---|---|---|---|---|---|
| CubeSystem | 246 | 126 | 68 | 3.62× | 1.85× |
| Spool design | 26 | 12 | 4 | **6.50×** | 3.00× |
| Spool offdesign | 26 | 12 | 14 | 1.86× | **0.86×** |
| Manifold N=3 → N=100 | 30→612 | 14→208 | 9→106 | 3.3→**5.8×** | 1.56→1.96× |

DP removes **35–52% of a whole solve's property evaluations** and the advantage **grows with N**
(saturates ~2× over CSE, bounded by the densest column). Spool-offdesign is the honest counter-case:
DP is *worse* than CSE there (0.86×) because `update()` writes `comp.N` then reads `comp.PR`, which DP
correctly recomputes and CSE serves stale. **But wall clock is break-even today** (DP 0.74–1.03×):
the properties are too cheap (bare `fget` median 0.056–0.122 µs) and `pre_execute()`/`update()`'s
attrs-broadcast is ~91% of a probe — a floor DP cannot touch. Measured **crossover ≈ 0.5–1 µs per
property**; above 1 µs DP wins 1.4–2.2× wall-clock, above 10 µs 3.6–3.8×, converging on the count
ratio. Graph build is 0.25–2.95 ms, amortized per *class*.

**Invalidation is event-driven, not statically mapped.** `engforge/events.py` (Part V) already emits
`VALUE_CHANGED` on every attrs write, so the evaluator *observes* `update()`'s sibling writes rather
than trying to predict them — `dP=36.5` on Manifold emits the write plus three broadcasts, and
"invalidate before `update()`" is satisfied for free. Measured unsound modes to respect in core:
mid-solve collection mutation needs `min_refresh` (the `COLLECTION_CHANGED` hook); the clock
(`self.time`) and `last_context` readers have no graph node and must stay never-cached.

## VII.6 Property/caching defects fixed in core (landed)

The determinism pass found four latent bugs by execution; all are fixed with tests
(`engforge/test/test_properties_cache.py`, 7 tests):

1. **`stochastic=True` was dead code.** `Configuration.pre_compile` (a no-op) shadowed
   `TabulationMixin.pre_compile` in the MRO of both `System` and `Component`, and that Tabulation hook
   is the flag's *only* consumer. Fixed with `configuration.run_pre_compile(acls)` running **every
   distinct `pre_compile` hook in the MRO** (deduped by function identity), at both `forge` call sites.
2. **`cached_system_property` crashed on first access** — `gname` was set only by
   `engforge_prop.__init__`, never by the `system_property` family, so `private_var` raised
   `AttributeError`. Fixed by setting `self.gname = fget.__name__` in both `__init__` and `__call__`.
3. **The aliases lied**: `cached_sys_prop`/`cached_system_prop` pointed at the *uncached*
   `system_property`. Repointed at `cached_system_property`.
4. **Class-level access crashed** — `solver_cached`/`instance_cached`/`class_cache` asserted on a
   `None` instance. Fixed with an `if instance is None: return self` guard.

A regression from (1) was root-caused and removed: the old `pre_compile` also assigned
`cls._anything_changed = True`, which on the subclass **clobbered `System`'s aggregating
`_anything_changed` property** and silently killed transient row recording (every row after the first
deduped away — surfaced as `test_dynamics_spaces` recording 1 row instead of 1000). The class default
already provides the flag, so the assignment is gone. The stale `test_tabulation.test_dataframe`
assertion (which vacuously compared a `solver_cached` dict to itself) now honors the live `stochastic`
contract. Full suite: **136 green**; econ 17, thermo 1.

**Determinism policy (recommended, concept-parsimonious).** Honor the existing `stochastic=` kwarg as
the declaration lever — no new ontology. Default: undeclared + statically suspicious ⇒ treated as
stochastic (sound-by-default; FPs cost only performance). A stochastic node is an **always-dirty
source that poisons its descendant cone** through the ref DAG. CRN-freezing = promote the seed to an
explicit X field (probe-F's existing pattern: seeded FD recovered −2.0256 ×5 identical vs a 212-wide
noise span unseeded). Statefulness is a third verdict surfaced as a warning, never a cache policy.

## VII.7 Visualization

`sandbox/viz_space.py` renders the ref space from a live session: per-model PNGs (`viz_cube.png`,
`viz_cube_signals.png`, `viz_spool_design.png`, `viz_spool_offdesign.png`) in a custom multipartite
layout where column = measured dependency depth, with free fields (grey squares), solver unknowns
(blue diamonds), properties (circles), residuals (orange triangles), objectives (aqua hexagons), and
the aqua-dashed `update()`/signal broadcast edges that exist in no property body. Each model also
emits an ASCII sparsity matrix (Y rows × X cols, terminal-readable) and a `.mmd` mermaid export. The
drawn graph's reachability equals the raw measured oracle exactly on all four models.

## VII.8 What it would take to land in core (tied to Part IX, no new concepts)

This is the staging of Part IX's existing milestones, not a new design:

- **M2 (graph extraction, §4)** — promote `ref_space.build_space` into `engforge/core/`: the hybrid
  static-skeleton + oracle, node identity = dotted ref name, roles from the solver's ref sets. The
  `ref.comp` resolution fix (VII.3) is a prerequisite.
- **M3 (value tracer, §5)** — the path-exact tracer with stored guards; the hybrid rule in VII.4 is its
  soundness contract.
- **M6 (derivatives, §7)** — hand scipy the predicted sparsity + semi-analytic Jacobian instead of
  letting it finite-difference blind; this is where the eval-count win becomes a real-model speedup.
- **M8 (incremental recompute, §9)** — the DP layer: dirty-push memoization driven by `events.py`
  (already landed, Part V), with transitive stochastic poisoning and the `COLLECTION_CHANGED →
  min_refresh` invalidation hook.

Combos still segment (design vs offdesign is one graph, two X partitions); everything stays a
component; the two structures this needs — the event bus and `SystemState` — already exist.

---

# PART VIII — The 1.0 Ready suite (the readiness indicator)

*Kevin, 2026-12-03: "Lets add the '1.0 Ready Examples' with 'goal' interfaces. Explain what changed
and what isn't ready yet. These will be our readiness indicator ala extreme testing."*

Each example in `examples/ready/` is written the way finished engforge is used:
- declarations sit where the physics lives, and the verbs do all the solving;
- there are no hand-written net-residual properties, no copy of a child's field on its parent, no
  closed-form physics where an integrator belongs, and no procedure that runs a nested solve;
- the file holds no answer key.

Its header says what changed from today's interface and what is not ready yet, quoting what was
observed when it was run.

Its test in `engforge/test/ready/` checks it against an answer computed independently: a closed
form, a bracketed root of a reduced equation, or numpy RK4. The test is an expected failure until
the engine can do it. An expected failure that starts passing turns the run red until its marker is
removed. `python -m engforge.test.ready.board` prints the board.

| example | problem | needs (2026-12-05, after I3) |
|---|---|---|
| `hinge_pin` | 1: a feed-forward study (eval over a matrix) and a driver (solve per load) | ready |
| `spool` | 2: one set of balances, two unknown partitions; the shaft's flow broadcast by one signal to both machines | **partly**: the design since S3 (several targets, one value); off-design C2 |
| `pipe_network` | 2: a network whose legs declare their own unknowns and equations | **ready** (S3, C4: members' declarations) |
| `fixed_point` | 3: two disciplines coupled by two signals, converged inside an outer solve | C1 (signal loops to tolerance), C2 |
| `conduction_rod` | 4: cells holding their neighbours, each declaring its own unknown and balance | **ready** (S3, C4: members' declarations; its several holders came with S2) |
| `multipoint` | 5: one design over several sites, an eval per site, summed | an optimizer that holds d to 1e-8 (C2, or a tolerance): since I3 it stops 8.1e-8 from it for three sites, up to 7.4e-7 for one |
| `stochastic` | 6: common random numbers, the draws as inputs of nested evals | **ready** (I1, I3: `SUM(draws.y)`) |
| `system_id` | 7: fit (k, c) to a recorded trace, a simulate inside a solve | **ready** (I1, I3: `march.err`) |
| `control_gains` | Kevin's example: global gains (a search around the simulates) or a schedule (a solve around each) | **partly** (I1, I3: the global gains and the schedule are ready; the kp-global / ki-scheduled search runs three nested solves at every candidate, about 40 minutes, so its test runs with ENGFORGE_SLOW=1, and it does not meet that test yet; lift, C2) |
| `kitchen` | a solve around a solve around a simulate (verbs.py's Kitchen, without the closed form) | **ready** (I1, I3: the equations go to the nested solves as constraints, held to 4e-9; C2 was expected for 1e-8) |
| `lcoe` | an after-solve calculation in a post procedure | ready |

The board's needs map onto the plan: S3 is its step (S2 landed without turning an example ready;
S3's binding with C4 turned pipe_network and conduction_rod ready, 4 of 11, and spool's design,
2026-12-04; the board says "partly" for a module with some tests passing). The nested problems are
steps I1 (a verb on an open problem lays out a nested problem) and I3 (the outer objective and
equations read them by name) of the 12-04 plan (XI.10). Since I1 the five lay out their nested
problems, and since I3 their objectives and equations name them (`SUM(runs.control_quality)`,
`ten.late_miss`, `SUM(sites.score)`, `march.err`, `SUM(draws.y)`): system_id, stochastic and
kitchen are ready, multipoint waits on its optimizer's accuracy (see the table). C1/C2
(dependency-ordered signal passes iterated to tolerance, a root solver for square equation sets,
lift) follow.

**Update 2026-12-10 — C1/C2 landed; the board is 11 of 11 (the 1.0 acceptance bar).** The "needs"
column above is superseded: **C1** iterates a coupled signal loop to a fixed point (contraction, not
a fixed pass cap) → `fixed_point` ready; **C2-root** solves a square equation set with
`scipy.optimize.root` → `spool` off-design and every square balance to machine precision (and
`fixed_point`'s 1-unknown design, so it needed only C1); **C2-tol** solves a single-unknown
unconstrained smooth objective gradient-free (Nelder-Mead) → `multipoint`; **C2-lift** promotes a
child's unknown into the enclosing solve (`lift="control.ki"`) → `control_gains`' kp-global /
ki-scheduled case runs as one search instead of three nested solves per candidate. The one mode NOT
built is `couple` (a coupling signal taken as an equation rather than iterated); `fixed_point`
iterates instead. Gated on Python 3.9–3.12, all uncommitted. The method is chosen from the problem's
shape; see `docs/GUIDE.md` "How a solve is solved".

**The reference problems behind the classes** (answers now in the tests): 2×2 spool balance with
design/off-design partitions (2); two-discipline fixed point at ρ = 0.9025, fixed point (20, 20)
(3); 1-D conduction vs the linear profile (4); a 3-site weighted design with a hand-computed optimum
(5); a noisy quadratic, CRN-recoverable (6); a recorded spring-mass trace, recovering
(k, c) = (10, 0.6) (7). Part VIII's earlier "hinge fit" had no recorded definition; `hinge_pin`
stands in for class 1.

**Candidate definition/extraction approaches under evaluation** (measured head-to-head, P-H):
- (a) **plain Python + value tracer** (baseline): zero user-code constraints; exact dependency
  sets always; exact Jacobian rows for affine terms only (P-H: r2 row {N: 1.1, W: 0.4} exact;
  nonlinear r1 → FD/CS). Branch guards recorded.
- (b) **opt-in symbolic (sympy) definitions**: incidence, coupled-block (SCC) identification, and
  the exact Jacobian fall out *by construction* (P-H: J = [[4N+1/2, 7/10], [11/10, 2/5]], Newton
  6 iterations to the exact root; symbolic stencil rows ±1/(x_p−x_m)). Costs: branches require
  `Piecewise`, sympy-only math, two-world friction. Positioning: **top-down component DSL +
  automatic DAG/cycle/solver identification is ModelingToolkit.jl's territory and empty in
  Python** — symbolic and tracing are the two routes; evaluation decides the mix (expected:
  tracer default, symbolic opt-in per property/residual).
- (c) **decorator-marked methods + combos** (`@Solver.residual(combos=…)`) for cycle
  participation — the house idiom.

**Metrics**: correctness vs reference; convergence robustness (iterations, failure rate under
scaling/perturbation); wall-time at N; model LOC; concept count added.
**Gate**: nothing enters core without reference-problem numbers. The harness is the ready suite
above (the probe harness `sandbox/cycles/run_probes.py`, P-A…P-H, no longer exists).

---

# PART IX — The compiled-graph engine design

> **Read Part XI first.** The organization engforge is built around is the graph-first one of
> Part XI: a networkx map of classes, instances, declarations and combos that validates and routes,
> with problems owning state. The compiled execution engine below (an immutable Plan, a flat u
> vector, BlockPlan-driven per-block solvers) is not the direction; its analysis stands as reference.

*The engine that implements Parts I–VIII: everything below compiles the declarations into one
problem graph (R(u)=0), which is precisely what delivers C1 (topological order), C2 (SCC blocks
with real solvers), C4/C5 (members and peer slots as graph nodes), and C7 (point-mapped
subproblems). Sections retain their original numbering.*

## 1. Why 1.0

engforge 0.x has one root defect, already diagnosed in the codebase's own TODO
(`solveable.py:636`): **there is no owned problem graph**. Everything recursive is re-derived
from live tree walks with string keys, every time:

- `ProblemExec.__enter__` rebuilds the full reference table with `recache=True`
  (`problem_context.py:631-665`, `full_update` hardcoded True at `:211`) — and a context is
  entered on **every objective and constraint evaluation** (`solver_utils.py:65,200`).
- Signals and updates run in **declaration order** with no dependency graph
  (`problem_context.py:1811-1833`); grandchild `update()` is never collected (`solveable.py:135`).
- Caching gates on one **tree-global boolean** whose read is itself a tree walk (`system.py:126`).
- The whole model flattens into **one scipy SLSQP problem** with
  `finite_diff_rel_step=0.25` (`problem_context.py:79`) — a 25% secant, not a derivative,
  chosen to average over nested-loop noise.
- Mistyped dotted keys are silently dropped (`refset_input(..., fail=False)`,
  `problem_context.py:1780/1791/1797`).

The symptoms — fragile recursive argument handling, surprising signal behavior, slow sweeps,
optimizer wandering — all trace to this. 1.0 keeps what is genuinely differentiated (the attrs
DSL, automatic tabulation, run-time var/combo selection, integrated plotting/reporting/data) and
replaces the execution core with a **compiled problem graph** and a **true hierarchical solver**.

**Research base** for this design: Hwang & Martins, *MAUD*, ACM TOMS 44(4) 2018; Gray et al.,
*OpenMDAO*, SMO 2019 + theory manual; Modelica/ModelingToolkit structural compilation
(matching → SCC/BLT → tearing → Dulmage–Mendelsohn); salsa/Adapton incremental computation;
pyomo `incidence_analysis`; SparseConnectivityTracer.jl. Full citations in §17.

## 2. Architecture overview

```
           attrs DSL (unchanged surface)
  forge / Slot / Signal / Solver / Time / @system_property
                      │  class-decoration + first bind
                      ▼
        ┌─────────── COMPILE ────────────┐
        │ extraction: declared ∪ static  │   M2, M3
        │ (dis/AST) ∪ value-tracer probe │
        │ alias-eliminate signals        │   M4 P2
        │ implicit core: match (HK)      │   M4 P5
        │ Dulmage–Mendelsohn diagnostics │   M4 P6
        │ Tarjan SCC → BLT ordering      │   M4 P7
        │ tearing / solver assignment /  │   M4 P8-P10
        │ coloring                       │
        └──────────── ▼ ────────────────┘
              immutable Plan  (typed steps, printable, cached by structure key)
                      │
        ┌──────────── RUN ───────────────┐
        │ flat u vector + views          │   MAUD §4.4
        │ dirty-push + memoized topo     │   M8 (the DP layer)
        │ eval; per-block solvers        │   M5
        │ (GS sweep / Newton / LU)       │
        │ semi-analytic derivatives via  │   M6 (UDE)
        │ UDE → analytic jac to driver   │
        └──────────── ▼ ────────────────┘
       tabulation = row slices of u (+ shadow)   →  pandas / plots / datastores
```

One sentence: **attrs ergonomics on the outside, `R(u) = 0` on the inside** — exactly the split
OpenMDAO describes for its own implicit transformation, but with the dependency graph *inferred*
from user code instead of hand-declared, which is engforge's structural advantage (properties are
transparent Python on typed attrs classes; OpenMDAO's `compute()` is an opaque black box).

## 3. Foundation: everything is a residual (MAUD)

MAUD concatenates all quantities into one vector `u = (x, y, f)` and gives every variable a
defining residual (Hwang & Martins Eqs. 8–13):

- inputs: `r = x − x*` (running the model at a value *is* a residual — this is what makes
  `df/dx` a block of `(∂R/∂u)⁻¹`)
- explicit states: `r = y − Y(...)`
- implicit states: `r = −𝓡(...)`
- outputs: `r = f − F(...)`

### The engforge mapping (M1)

| engforge construct | residual row | notes |
|---|---|---|
| plain attrs field | `x − x*` | auto-IVC; no special parameter concept |
| `Solver.declare_var` | `x − x*`, `x*` owned by the driver | design variable |
| `@system_property` | `y − F(...)` | explicit; Jacobian row `−∂F` |
| `Signal.define(tgt, src)` | `tgt − src` | a **connection/alias**, not an imperative copy |
| `Solver.con_eq` | user residual | implicit |
| `con_ineq` / objectives | driver-level rows | carried separately, not in `R` |
| `Time` / dynamics | `ẋ − f(x,u)`; A,B,C,D are exact Jacobian blocks | `dynamics.py` already has them |
| callable bounds (`add_var_constraint(lambda s,p: …)`) | `bound` node kind | re-evaluated per outer iteration; see risk §15.8 |
| overridden `update()`/`post_update()` | update node with declared/harvested write set | see risk §15.9 |

Two consequences:
1. **Signals stop being imperative.** A feed-forward chain is satisfied by one topologically
   ordered sweep (same cost as today's copy, now correct by construction and differentiable).
   A signal cycle is detected and becomes a fixed-point block — not a silent mis-ordering.
2. **Properties are pre-causalized** (one output, non-invertible Python), so bipartite
   **matching applies only to the implicit core** — `con_eq` + declared vars + genuine cycles:
   tens of nodes, not thousands. This is the decisive simplification vs a Modelica compiler and
   what makes a pure-Python implementation comfortable.

### Derivatives: the Unified Derivative Equations

All total derivatives come from one linear system and its transpose (MAUD Eq. 33):

```
(∂R/∂u) (du/dr) = I        forward — cost ∝ #selected design vars
(∂R/∂u)ᵀ (du/dr)ᵀ = I      reverse — cost ∝ #selected objectives+constraints
```

Chain rule, direct method, and adjoint are special cases. Users (and the framework's own
extraction) supply only **partials**; totals are one factorized linear solve. Run-time var/combo
selection = choosing **seed vectors**, not re-flattening the problem — only structural changes
recompile (see §9).

## 4. Graph extraction (M2) — hybrid, tracing-first, auditable

| layer | mechanism | role |
|---|---|---|
| **L0 declared** | Slot/Signal/Solver/Time declarations; `@system_property(depends=[...], depends_extra=[...], opaque=True, trace=False)` | ground truth where present; escape hatch |
| **L1 static** | `dis.get_instructions(fget.__code__)` scan for `LOAD_FAST self; LOAD_ATTR…` chains (recurse into `co_consts`); AST pass with beniget def-use for aliasing + helper-method closure; resolve dotted chains against **declared Slot types** | all-branch structural superset; works without source; `getattr`/`vars`/`__dict__` on self ⇒ escalate |
| **L2 value-tracer probe** | see M3 below | exact deps per path + guards + affine rows + units |

Edges = L0 ∪ L1 ∪ L2 with **per-edge provenance**; `problem.explain_graph()` prints every
property's dep-set with its source (declared/static/traced/probed) and flags disagreements —
static-only edge = dead code or unprobed branch; traced-only edge = dynamism the static pass
missed. `verify_graph` mode re-traces every k-th solve out-of-band (default on in tests).

Prior art: nbsafety/ipyflow (dynamic+static hybrid for notebook lineage; dynamic slicing beat
static by 54–66% on real sessions), param/Traits (declaration-only — rejected: 40 hand-maintained
dep lists kills the DSL), OpenMDAO (no inference — forced by opaque components; the moment they
could introspect, with JAX-traceable components in 3.37+, they shipped auto-AD).

## 5. The value tracer (M3) — "refs → linear algebra", made sound

During the probe (never in solves), fields return `Tracer(primal, deps, affine)` — a number type
with dunder arithmetic. Deps ride on **values**, so helper methods, local aliases
(`c = self.box`), and intermediates are captured for free.

- `+ − * /` and numpy ufuncs merge dep sets and compose **affine forms** `(const, {ref: coeff})`.
- **Branch guards recorded**: `__gt__`/`__lt__`/`__bool__` record the comparison's input deps as
  a *guard edge* before returning the primal bool. Per-path tracing stays sound: any input change
  that could flip a branch flows through a recorded guard, which triggers re-trace. Guards also
  tell the compiler which nodes have state-dependent structure.
- **Strict mode** (`trace="global"`): no primal, comparisons raise ⇒ branch-free evaluation ⇒
  recorded structure valid for **all** inputs (SCT.jl's global tracer). For
  sparsity-critical nodes.
- Any nonlinear op (`**`, `sin`, tracer×tracer, …) degrades the output to `NONLINEAR` while
  keeping exact deps.

**Payoff**: affine properties — mass/cost/area/power rollups, moment sums, signal chains — yield
**exact A/B/C/D rows with zero FD and zero AD**, feeding `dynamics.py`'s state-space machinery
directly. One probe pass yields four artifacts: dep edges, guard edges, affine rows, inferred
pint units (§8). ~300 lines; precedent: Pyomo `generate_standard_repn`, CasADi `which_depends` —
but on plain Python floats with zero user-code constraints. Guard-region validity and probe
construction caveats: risks §15.1, §15.10.

Rejected as the *primary* representation: CasADi/sympy/cvxpy (truth-value wall on `if`,
`if_else` Jacobian NaN-poisoning — casadi #1805/#1792, DCP restrictions) and mandatory JAX
(control-flow/mutation constraints, heavy dep). JAX stays as an opt-in exact tier (§7).

## 6. Structural compile pipeline (M4) and hierarchical solver (M5)

### Compile (once per structure key; cached, printable, diffable)

```
P0  name resolution        dotted ids → frozen accessor table (Refs built ONCE)
P1  dependency DAG         from §4
P2  alias elimination      collapse Signal chains (union-find) — the one Modelica
                           symbolic pass worth keeping; kills plumbing-only SCCs
P3  cycle check            explicit-part cycles → fixed-point blocks (not errors)
P4  implicit core          equations F = con_eq + dxdt residuals + P3 loops;
                           unknowns X = declared vars + loop vars + dynamic states;
                           incidence by reverse reachability on the DAG
P5  matching               nx.bipartite.hopcroft_karp_matching  (O(E√V))
P6  Dulmage–Mendelsohn     ALWAYS — the error-message engine (see below)
P7  SCC → BLT              nx.condensation → nx.lexicographical_topological_sort
                           (deterministic; never trust SCC yield order)
P8  tearing                per block > ~8 vars; greedy Cellier-style; verified with
                           is_directed_acyclic_graph; monolithic fallback always kept
P9  solver assignment      table below
P10 Jacobian coloring      scipy.optimize._numdiff.group_columns per block
P11 emit Plan              immutable typed steps + ASCII BLT dump + relevance
                           bitsets + per-block fallback ladder
```

Compile cost is matching-dominated, effectively linear in incidence nonzeros. The only NP-hard
step (optimal tearing) is approximated greedily and **verified** in linear time.

### Dulmage–Mendelsohn as the diagnostics layer (P6)

| symptom | DM signature | message |
|---|---|---|
| two `con_eq` fighting over one var | overconstrained rows | "constraints X, Y both determine `box.lo`; drop one" |
| var nothing depends on | unmatched/underconstrained col | "`fan.rpm` influences no objective or constraint" |
| square but singular | structural rank < n | "structurally singular: eqs {…} ↔ vars {…}" |
| healthy design problem | square + n−m free cols | "DOF = 3: {…} — the optimizer's search space" |

Port the `RowPartition`/`ColPartition` shape from `pyomo.contrib.incidence_analysis`
(~150 lines of networkx). The underdetermined part *is* the design freedom; the overdetermined
part is where residual-minimization objectives belong. Degeneracy policy in 1.0:
`strict_structure=False` (warn + witnesses; drop zero-incidence trivial rows with a warning
naming the declaration site) — see risk §15.4.

### Per-block solver assignment (P9)

| block | solver |
|---|---|
| 1×1 explicit | direct evaluation (no solve) |
| 1×1 residual | `brentq` if bracketed, else Newton/secant |
| k×k linear (affine rows!) | assemble, `splu`, cache factorization |
| k×k nonlinear, small | dense Newton (+ bounds line search) |
| torn nonlinear | Newton on t ≪ k tears, forward-substitution sweep |
| weak coupling (signal loops) | fixed-point + Aitken/Wegstein |
| objective + inequalities | driver (SLSQP/trust-constr/IPOPT) **at this level**, converged model inside |

Every node implements MAUD's five-method interface (`apply_nonlinear / solve_nonlinear /
apply_linear / solve_linear / linearize`), so solvers compose by recursion and a preconditioner
is just another `solve_linear`. **Default linear solver = assembled sparse LU** — OpenMDAO's
measured 1.5–2 orders of magnitude lesson against matrix-free recursion in Python. Block GS vs
Jacobi is transfer placement (MAUD Algs. 2 vs 3); Jacobi groups mark parallel/vectorization
opportunities (combo sweeps = independent replicas = one seeded solve for all, via coloring).

Solver assignment is **automatic from structure** (MAUD and OpenMDAO both make you choose by
hand — this is where engforge exceeds them), overridable per node:
`Slot.define(..., nonlinear_solver=..., linear_solver=...)`. Per-block MDF-vs-IDF policy:
nested solve vs lifting tear variables to driver equality constraints.

## 7. Derivatives (M6 — revised per adversarial review)

1. **Affine rows** from the tracer — exact *within their guard region* (risk §15.1), free.
2. **Default: colored sparse FD** with per-variable `ref`-derived steps
   (`scipy.optimize._numdiff.approx_derivative(sparsity=(structure, groups))`) — never 0.25.
3. **Complex step: opt-in and hard-gated.** CS silently returns **zero** through `abs()` — and
   the existing fixtures use `abs()` everywhere (`volume = abs(x*y*z)` etc.). Gate at compile:
   probe with a complex seed, assert `Im(out) ≠ 0` per known dep; opcode-blacklist
   `abs/max/min/np.clip/floor/comparisons`. Demoted rows fall back to FD, recorded in
   `explain_graph()`.
4. **Opt-in `jax=True`** per property/component: register Component as a pytree
   (`KeyPath` ≅ dotted Ref keys) → Jacobians keyed by Ref path. OpenMDAO 3.37+/3.40 precedent.
5. Assemble sparse `∂R/∂u`, factorize once in `linearize` (`splu` gives the transpose solve
   free → forward and reverse cost the same), totals via UDE, mode chosen by `n_dv` vs `n_out`.
   Hand the driver an **analytic `jac`** (SLSQP has no `jac_sparsity` — we compute, it consumes).
6. **`check_partials` with an independent oracle**: real central FD with a step-size sweep
   (Richardson) — never CS-verified-by-CS.

## 8. Scaling & units (M7)

Because `R(u)` concatenates metres, pascals, and ratios, `‖r‖` is dimensionally meaningless
without scaling — this is a **correctness requirement for the convergence test**, not a tuning
nicety (the MAUD paper itself is silent on scaling; OpenMDAO's practice layer is the answer).

- Per variable: `ref / ref0 / res_ref` (defaults: numeric bounds → `ref0=lo, ref=hi`; else
  `|default|`; `res_ref = ref`). `scaled_u = (u − ref0)/(ref − ref0)`, `scaled_r = r/res_ref`.
- **Invariant**: user code, tabulation, and the driver's reported values always see *physical*
  values; solver iteration, norms, and transfers always see *scaled* values.
- One affine `(scaler, adder)` pipeline implements **both** scaling and unit conversion
  (OpenMDAO's design). Driver-level scaler/adder stays a separate, non-interacting layer.
- Tolerance ladder defaults: `tol_nl=1e-10 ≪ tol_lin=1e-8 ≪ tol_opt=1e-6`, warned if misordered.

**Units (pint)**: `field(..., metadata={"units": "kg"})` — units are class metadata; instance
values stay plain floats (pint Quantity arithmetic is ~40× float: 8.24 µs vs 214 ns — it must
never enter the hot loop). At compile, pint computes `(factor, offset)` per edge (affine units
like °C need both) and raises `DimensionalityError` **at graph build with the dotted path**.
At boundaries (construction, `run(**kw)`, IO), attrs converters accept `Quantity` or float.
The §5 probe **infers every property's units for free** — automatic correct units in reports,
and dimensional bugs in property code caught at compile. Single
`pint.get_application_registry()`; units serialized as strings; plain-float DataFrames with a
units sidecar (pint-pandas stays opt-in).

## 9. Incremental recompute (M8 — the dynamic-programming layer, revised)

- **Write events**: attrs `on_setattr` (`property_changed`) repointed from the global boolean to
  the graph → eager dirty push to transitive dependents only. **Half of this landed** — see
  Part V: `engforge/events.py` makes writes, slot swaps, and collection mutations *emit*
  (`VALUE_CHANGED` / `SLOT_CHANGED` / `COLLECTION_CHANGED`) on a `pyee` bus, so the dirty-push
  consumer can be added without touching the DSL again. Two delivery caveats recorded there are
  binding on this section: emission is still **gated by `_anything_changed`** outside an active
  session (the very boolean this bullet replaces), and `SLOT_CHANGED` carries an identity guard.
  Both must be lifted when the graph becomes the subscriber, or the dirty push will miss writes.
- **Memoized topological evaluation**: dirty nodes recompute once, in order; clean subtrees never
  run (Excel-recalc semantics).
- **Tolerance backdating** (salsa's early cutoff with float semantics): recomputed value within
  `(atol, rtol)` of cache ⇒ dirtiness does not propagate.
- **Two explicit cache modes** — the critical revision: `NORMAL` (backdating on) vs `PROBE`
  (backdating OFF). Derivative evaluation, `check_partials`, and tracing run in PROBE — otherwise
  an FD step of 1e-6 whose downstream effect is 1e-9 gets backdated and the Jacobian is
  silently biased to zero.
- **Volatile nodes**: `stochastic=True` properties are never memoized and poison memoization
  downstream; row-save dedup is restated over the tabulated node set.
- **Warm starts**: implicit blocks are atomic nodes — previous solution is the initial guess,
  LU factorization reused while valid (Shamanskii).
- **Selection semantics**: pure var/objective selection = relevance pruning
  (`nx.ancestors(selected objectives) ∩ nx.descendants(selected vars)`), **no recompile**.
  But combos that add/remove residual rows, `add_vars` fabrication, activate/deactivate, and
  collection cardinality are **structural** → the Plan cache is keyed by a **structure key**
  (LRU of compiled plans), so structural selection is a cheap cached recompile, never a stale
  plan. Pre-run check: every selected constraint reachable from some selected var.

## 10. Transients (M9)

Phase 1: **integrator-as-component** — `solve_nonlinear` runs `solve_ivp`; the BLT plan compiles
once and is reused every step; for LTI blocks the one-step map Jacobian is exact. `dxdt=0`
becomes Newton on rate residuals with the A-matrix as Jacobian seed — replacing today's
fabricated `1+r²` objective and the constant-`1` "smallness" dummy (`problem_context.py:1330`).
Phase 2 (when per-timestep constraints are needed): time-expanded group — each step a child
system, block-bidiagonal coupled group; no architectural change required.

## 11. Inspector (M10) — budgeted WITH the compiler

OpenMDAO's lesson: the compiled model is unreadable from the script; the N2 diagram exists
because of that, and it shipped ~16 CLI subcommands to make the graph legible. For 1.0:

- `print(problem.plan)` — typed steps + ASCII BLT matrix (à la OpenModelica `bltmatrixdump`).
- `problem.explain_graph()` — per-edge provenance + static/traced disagreements.
- DM diagnosis inside every structural error; **every error attributed to the declaration site**
  (attrs field / `Signal.define` call) — possible because the graph derives from declarations.
- N2-equivalent connection matrix + solver tree (static HTML/SVG; no server).

## 12. Module layout (`engforge/core/`)

```
engforge/core/
  graph.py       # extraction (L0/L1/L2), alias elim, SCC/BLT, DM, structure key
  tracer.py      # value tracer: deps, guards, affine forms, unit inference
  plan.py        # immutable evaluation plan: typed steps, printer, cache
  vectors.py     # flat u/r/du/dr + views; scaled/unscaled contexts; shadow map
  system.py      # the five-method System ABC; Component/Group binding
  nlsolvers.py   # RunOnce, NLBlockGS(+Aitken), NLBlockJacobi, Newton(+LS)
  lnsolvers.py   # DirectLU (default), LinearBlockGS/Jacobi, ScipyKrylov (later)
  derivatives.py # UDE driver: seeds, fwd/rev, totals; coloring
  partials.py    # affine / FD / gated-CS / jax tiers; check_partials
  scaling.py     # ref/ref0/res_ref + (factor, offset) unit edges
  incremental.py # dirty propagation, NORMAL/PROBE modes, backdating, volatile
  diagnose.py    # Dulmage–Mendelsohn, explain_graph, plan dump, N2 export
  driver.py      # optimizer layer over design vars (SLSQP/trust-constr; IPOPT optional)
```

The existing DSL modules (`configuration.py`, `attr_*.py`, `properties.py`) become the
**declaration front-end** emitting a `ProblemSpec` into `graph.py`. Users never see `u`, `r`,
or `∂R/∂u` unless they ask.

### Module disposition (every current module)

| module | 1.0 disposition |
|---|---|
| configuration, attributes, engforge_attributes, attr_slots/signals/solver/dynamics, properties, components, system, component_collections, typing, logging, patterns, common, env_var, locations | **core** (DSL front-end; collections become replicated subsystems §15.3) |
| system_reference (Ref) | **core** — compiled accessor over `u`; public `Ref` export kept |
| solveable, solver, solver_utils, problem_context | **superseded** by core/ — selection algebra (`combo_filter`, `filter_vals`) ports verbatim as a graph query; ProblemExec exit/checkpoint protocol vocabulary kept, re-based on vector+shadow checkpoints |
| tabulation, dataframe | **core**, re-based on u-slices ∪ shadow (declared dtypes preserved) |
| attr_plotting, analysis, reporting | **core** (product feature); Plot/Trace get graph-node handles → compile-time validation |
| datastores/* | **DONE — extracted to `engforge-data`** (removed from core, with the database/google/cloud/distributed extras; re-attaches through the `Result`/`ResultExporter` seam, see `test_result_exporter.py`) |
| dynamics | **core** — A,B,C,D become exact Jacobian blocks; integrator-as-component |
| eng/costs | → **engforge-econ** |
| eng/fluid_material, thermodynamics, pipes | → **engforge-thermo** |
| eng/structure, structure_beams, geometry, solid_materials | → **engforge-structures** |
| eng/prediction | deferred (`engforge-surrogate` later; zero engforge imports) |
| _testing_components | split: dependency-free `engforge/testing/fixtures.py` + domain fixtures move out (§15.7) |

### Dependencies

Core: `attrs, numpy (≥2 ok after typing.py fixes), scipy, pandas, matplotlib, seaborn, pint,
networkx (now load-bearing), pyee (graph events)`.
**`pyee` is no longer forward-looking** — it is a declared dependency *today*
(`pyproject.toml:41`, `requirements.txt:64`) and the change-event bus ships now
(`engforge/events.py`, Part V). What remains future is the graph that *consumes* the events.
Dropped: `deepdiff` (hash methods reimplemented on hashlib — public API kept), `randomname`
(→ deterministic `f"{cls}-{n}"`), `networkx-query`, `methodtools`, `arrow`, `tabulate`,
`jupyter`, `black` (dev extra), slack-webhook `requests`.
Two one-line unpin blockers in `typing.py`: `numpy.string_` (line 13) and
`pandas.set_option("use_inf_as_na", True)` (line 8).

## 13. The engforge-&lt;domain&gt; repo family

One repo per current segmentation, each a **sibling folder of engforge** at
`…/Ottermatics Dropbox/Ottermatics/modules/`:

| repo | contents | heavy deps | tests |
|---|---|---|---|
| `engforge-econ` | costs.py (CostModel, Economics, cost_property) | — | test_costs.py (21) + Econ/Fan/Motor fixtures |
| `engforge-thermo` | fluid_material, thermodynamics, pipes | CoolProp, fluids | test_pipes.py + thermo fixtures |
| `engforge-structures` | structure, structure_beams, geometry, solid_materials | PyniteFEA, sectionproperties, shapely, sklearn | _pre_test_structures.py + structure tests |

Direction of dependency is absolute: toolboxes depend on engforge, never the reverse.

### Shared repo template (identical across all three)

```
engforge-<domain>/
  pyproject.toml          # depends on engforge>=<core release>; own numpy/dep policy
  README.md
  engforge_<domain>/      # package (import engforge_econ / …)
    __init__.py
    ...modules...
    test/                 # the tests it takes with it
  .github/workflows/
    build.yml             # same shape as engforge's: format + test matrix
    integration.yml       # tests against BOTH released core (pip engforge==X)
                          # AND core@main (pip git+…engforge@main) — catches
                          # core API drift before a core release does
  .pre-commit-config.yaml # same hooks as core
```

- **Same structure, same test/CI conventions in all three** — one template, cloned.
- `integration.yml` is the contract check: a core change that breaks a toolbox surfaces in the
  toolbox's own CI (scheduled + on-dispatch), and core's release workflow can call the three
  integration workflows before publishing (`workflow_call`).
- Per-repo dependency policy: **engforge-structures moves to numpy ≥2 and current
  sectionproperties immediately** (this dissolves the `[all]`-on-py3.12 blocker permanently).
- A meta-extra (`engforge[toolboxes]`) restores one-line install parity with today's
  `engforge[all]`.
- Dropbox caveat applies to all new repos: verify staging after `git add` before committing;
  never create a branch whose upstream tracks `origin/main`.

### Extraction prerequisite (shippable on 0.x — the toolbox track can run in parallel)

The entire core→eng coupling is three isinstance hooks: `attr_slots.py:86-90` (CostModel slot
policy), `solveable.py:154/174-176` (Economics/CostModel update injection),
`component_collections.py:29-31` (CostModel wide-mode requirement). Replace with:
(a) a **slot-policy hook** on the declaration object, (b) a **registrable update-phase node**.
Plus the dependency-free core fixtures (§15.7). Ship as core 0.4; the three repos can then be
scaffolded against 0.4 while the 1.0 engine is built.

## 14. Compatibility

**Kept as spec** (tests ported): selection algebra and its exact selection-set assertions;
dataframe column naming (`comp.aux`, wide/narrow collection shapes); save-dedup rules
(restated over tabulated nodes); SS↔transient consistency (`test_damping`, 0.01); ω accuracy
(`test_sim`); rate residuals ≈ 0 (`test_dynamics_spaces`); the full ProblemExec exit-protocol
matrix (10 tests); deep-scoping component-solver resolution; performance budgets
(1 s SS / 10 s transient — 1.0 targets 10–100× under).

**Deliberate changes** (tests rewritten, migration-noted):

| change | rationale |
|---|---|
| keep-solution default (revert on request); sweeps still evaluate each point from the per-run checkpoint | revert-by-default is already the minority usage in the suite; sweep independence preserved (§15.6) |
| signal ordering declaration → topological | correctness; `pre`/`post` keywords kept as sugar |
| `test_problem` SLSQP constraint-count assertions → plan-summary assertions | internal SLSQP list shape no longer exists |
| `run()` returns a `Problem` (strict Mapping over reserved keys; `["output"][0]` works; dataframe via `.dataframe`) — **LANDED as `engforge.results.Result`** (Part V): same contract, different class name. 1.0's `Problem` supersedes it. Partly outstanding: §15.5's `Problem(ran=False, reason=…)` for the non-run paths — the skipped-run path now returns the (empty) `Result` rather than `None` so callers need no type check (`solveable.py:427-436`, verified), but it carries **no `ran`/`reason` field**, and the already-solved path still raises a bare `Exception` (`:437-438`). | §15.5 — a column named `output` exists in real models |
| context `assertIs` → same-root/distinct-scope; `last_context` always = session root | concurrent sibling scopes require it; keeps `system.dataframe`/`converged`/`run_id` stable |

## 15. Risk register (from the adversarial review — 3 independent critics, 15 confirmed findings)

1. **Affine rows are exact only per guard region.** Compile each recorded guard into a cheap
   float predicate over `u`-slices, evaluated each iteration; a flip invalidates the affine row
   and re-traces. At switching surfaces (Coulomb friction), fall back to FD. Never advertise
   affine rows as globally exact.
2. **Flat float `u` can't carry revert/tabulation alone.** Two-tier checkpoint: numeric vector +
   copy-on-write shadow map for str/bool/object fields and slot bindings. DataFrames assemble
   from u-slices ∪ shadow with declared dtypes.
3. **Collections are runtime-cardinality.** ComponentDict/Iter = replicated subsystems; item
   subgraph compiled once, instantiated N×; cardinality in the structure key; narrow mode =
   iteration frames rebinding the accessor base; mutation emits an invalidation event.
4. **DM strictness would break existing degenerate-but-passing models** (placeholder `return 0`
   constraints exist in the suite). Trivial zero-incidence rows dropped with a warning naming the
   declaration site; `strict_structure=False` in 1.0, fatal in 1.1.
5. **`Problem.__getitem__` must not be column-like** — `output` is a real variable name in
   real models; reserved-key Mapping only; `run()`'s None/raise paths become
   `Problem(ran=False, reason=…)`; `Analysis.run()` returns the same type.
6. **Sweep-state semantics**: per-point independence is sacred; keep-solution applies to the
   final state of a run, never between sweep points.
7. **Fixture split**: core behavioral tests currently pin cost-model objective names
   (`cost_slv`) — a dependency-free `SliderCrankCore` (mass-proxy objective) replaces it; the
   affected assertions are restated; Econ/material fixtures move to engforge-econ.
8. **Callable/state-dependent bounds** (`lambda s,p: s.Ro`): a `bound` node kind with its own
   incidence, re-evaluated per outer iteration; `ref/ref0` from numeric bounds only; probe box =
   numeric bounds ∩ default·[1−δ, 1+δ]; callables are opaque → require `depends=`.
9. **`update()` write sets are unknowable statically**: harvested by a write-recording probe or
   declared `@update(writes=[…])`; undeclared update = conservative barrier node, loudly
   reported in `explain_graph()`.
10. **Probe on a fresh instance from `input_as_dict`, never `deepcopy`** — live systems hold
    figures, weakrefs, emitters, contexts. `verify_graph` runs out-of-band only.
11. **Complex step is a silent-zero trap through `abs()`** — opt-in + hard gate + independent
    FD oracle (§7). The default derivative method is colored FD, not CS.
12. **Backdating must be mode-split** (NORMAL vs PROBE) or FD Jacobians are biased to zero (§9).
13. **Selection can be structural** — structure-key LRU plan cache, not a singleton plan (§9).
14. **Runtime declaration mutation** (`sig.signal.mode = "post"` on a class object) bypasses any
    event channel — freeze declarations after bind; mutations must go through an invalidating API.
15. **Module disposition must be total** — nine previously-unlisted modules are core; public
    exports `EnvVariable`, `Ref`, and the 7 deepdiff-hash methods survive (reimplemented).

## 16. Phasing & gates

| phase | deliverable | gate |
|---|---|---|
| **Doc** (this) | `docs/ENGFORGE_1.0.md` | review/approval |
| **0 — spike** | standalone prototype of extraction + compile + BLT + incremental + Newton core (~1k lines), run on hinge-fit + SpringMass | identical solutions to 0.3.x within tolerance; plan printouts show expected structure (hinge: pure feed-forward + driver; SpringMass: one 2×2 SCC); timing documented |
| **1 — core engine** | `engforge/core/` per §12 | unit tests on graph/solvers/derivatives; `check_partials` green with independent oracle |
| **2 — DSL binding** | forge → ProblemSpec; selection algebra, ProblemExec protocol, tabulation ported | behavioral suite green (kept-as-spec set); accuracy tests; perf budgets beaten 10× |
| **3 — product features** | plotting/reporting/analysis on graph handles; datastores fixes; pint layer; inspector | plot validation at compile; dimensional golden tests; explain_graph/plan dump shipped |
| **T (parallel) — toolboxes** | T1: cut 3 hooks + fixtures → core 0.4. T2: scaffold the three sibling repos from the shared template (code+tests+CI+integration workflows). T3: meta-extra + `engforge.eng.*` deprecation shims | each repo installs + tests green against core 0.4; integration workflows green against core@main |
| **4 — convergence** | re-base toolboxes on core 1.0; remove shims | `pip install engforge` has no eng/db deps; all four repos green |

## 17. References

- Hwang & Martins, *A computational architecture for coupling heterogeneous numerical models and
  computing coupled derivatives*, ACM TOMS 44(4), 2018 — the MAUD paper.
  https://websites.umich.edu/~mdolaboratory/pdf/Hwang2018a.pdf
- Gray, Hwang, Martins, Moore, Naylor, *OpenMDAO: an open-source framework for multidisciplinary
  design, analysis, and optimization*, SMO 59, 2019. https://openmdao.org/pubs/openmdao_overview_2019.pdf
- Martins & Hwang, *Review and Unification of Methods for Computing Derivatives*, AIAA J 2013.
- Martins & Ning, *Engineering Design Optimization*, CUP 2022, chs. 6 & 13. https://mdobook.github.io
- OpenMDAO theory manual: total derivatives, scaling, setup stack, solver API.
  https://openmdao.org/newdocs/versions/latest/theory_manual/
- Ma et al., *ModelingToolkit: A Composable Graph Transformation System*, arXiv:2103.05244.
- Parker, Nicholson, Siirola, Biegler, *Applications of the Dulmage–Mendelsohn decomposition for
  debugging nonlinear optimization problems*, Comput. Chem. Eng. 178, 2023.
- Pyomo `incidence_analysis` (matching/triangularize/DM reference implementation).
- Gebremedhin, Manne, Pothen, *What Color Is Your Jacobian?*, SIAM Review 47(4), 2005.
- Hill & Schäfer, *Sparser, Better, Faster, Stronger* (SparseConnectivityTracer), arXiv:2501.17737.
- salsa (red-green incremental), Adapton, Mokhov et al. *Build Systems à la Carte*, ICFP 2018.
- Macke et al., *Fine-Grained Lineage for Safer Notebook Interactions* (nbsafety), PVLDB 2021.
- pint performance notes: https://pint.readthedocs.io/en/stable/advanced/performance.html
- Cellier & Kofman, *Continuous System Simulation*, Springer 2006 (tearing, causalization).
- Baharev, Schichl, Neumaier, *Tearing systems of nonlinear equations I/II*.

---

# PART X — Worst-case stress tests & the core purpose (critical analysis)

*What is this framework actually FOR, and do the hardest problems validate or break the redesign?
Two worst cases, traced honestly through the architecture — one nested (MPC on a transient with its
own optimal control), one opaque (a component wrapping a CFD/FEA solve, e.g. aeroelasticity). The
point is not to cheerlead the design; it is to find where "everything is a Component, Y=F(X)" strains
and to name the few primitives that would carry it across.*

## X.1 The core purpose, sharpened

engforge's value is **orchestration of coupled solves over Y=F(X) nodes** — composition, selection
(combos), state/episode management, and tabulated results around the solve — NOT being a CFD/FEA/ODE
engine itself. The sharpest statement of the 1.0 north star: *a node may be a closed-form property, a
child Problem with its own plan, or an opaque black box — and the framework schedules, couples,
differentiates, and records them uniformly.* Every hard case below is a test of that sentence. The
recurring discipline: **wrap, don't reimplement**, and keep the escape hatches that make wrapping
possible few, explicit, and bounded — so the common pure-Y=F(X) case never pays for them.

## X.2 Worst case A — MPC on a transient with internal optimal control

The shape is a four-deep cycle-alphabet composition: **MARCH** the real plant in time; at each
control interval **SOLVE** the controller's optimal-control problem; whose every objective evaluation
**MARCH**es an internal prediction model over a horizon; which may itself **SOLVE** per step. So
`MARCH( SOLVE( MARCH( … ) ) )`.

**What the redesign already fits.** The per-root Problem tree is the natural spine: the plant is a
root; the MPC is a child Problem with its *own* objective (tracking cost) and its *own* unknowns
(the control trajectory); the horizon prediction is an isolated **episode** (`SystemState`
capture→evolve→apply) that must not mutate the plant. The ratified routing principle — *a child
branches from the root's state at entry, overlays only its own inputs, derives its own scope* — is
exactly the MPC-from-current-plant-state semantics. The prediction model is usually a *different*
(reduced/linear) system, which `root=True` + a distinct system already supports (two trees,
Part V.N). Combos re-scope the controller vs the plant with no new concept.

**Where it strains — the real gaps.**
- **Horizon as a decision variable.** The input matrix and `Xref` are *point*-based; MPC optimizes a
  control *trajectory* (N steps). This is the time-expanded group of Part IX §10 — not yet built.
  Without it the horizon has to be faked as N replicated scalar vars, which the naming authority can
  express but the solver has no trajectory-aware structure for. **Addition needed: trajectory /
  time-expanded decision vectors as a first-class axis.**
- **Clock isolation is a hard prerequisite, and currently a no-op.** `SystemState.apply(restore_time=
  True)` only restores `sesh._time`; the system-clock write is a placeholder pending Stage 4's
  writable clock. MPC *requires* the inner horizon clock to advance independently and the plant clock
  to restore exactly — so **Stage 4 (ProblemState owns the clock) is a blocking dependency**, not a
  nicety.
- **Cost.** Each controller objective eval is an entire transient. The per-eval context storm
  (Stage 2b) and recompile-per-timestep (Stage 6/M9) would make this quadratically wasteful; the
  **persistent compiled plan + warm starts** (structure-key cache, M4/M8, seeded from the prior
  solve) is what turns "re-solve every control step" from intractable to routine. Derivatives through
  a trajectory by finite difference are O(N·horizon) sims — adjoint/sensitivity (far-future M6) is
  the only real answer at scale; until then MPC is feasible only for small horizons.

**Verdict:** the architecture *shape* is right (nested Problems + episodes + per-tree state), but MPC
exposes two concrete must-haves it does not yet have: a trajectory decision axis and real clock
isolation. Both are already on the roadmap (§10, Stage 4) — MPC is the forcing function that makes
them non-optional rather than nice-to-have.

## X.3 Worst case B — a black-box component wrapping CFD/FEA (aeroelasticity)

A component whose properties (lift, deflection, stress) are produced by an expensive internal/external
field solve, not a closed-form expression; aeroelasticity couples an aero black box and a structural
black box in a fixed point (deflection ↔ load).

**What the redesign already fits.** This *is* Stage 6's "subsystem as an opaque Y=F(X) node": the
component solves internally and exposes only aggregate properties; the parent sees a black box. The
aero↔structure fixed point is a cycle — and the owned graph's SCC detection (Part VII / Stage 3a,
*landed*) is precisely the tool that finds it and flags whether a solver covers it. The graph's
"unknown → depends on everything" fallback already makes an unscannable body *sound* (over-covered,
never under-covered).

**Where it strains — the real gaps, and the single biggest removal.**
- **Dependency declaration for opaque bodies.** A static bytecode scan cannot see inside an external
  CFD call, so the node collapses to "depends on everything" — sound but sparsity-destroying, which
  defeats the whole graph. **Addition needed:** `@system_property(depends=[...], opaque=True)` so a
  black box declares its true inputs (`lift` depends on `{aoa, mach, mesh}`), restoring a sparse,
  correct graph. `@system_property` has no such option today.
- **State that lives outside engforge.** A CFD solver owns a mesh, a solution field, convergence
  history — state not in engforge fields. engforge's revert/episode model assumes it can snapshot and
  restore *all* state through refs; an external black box breaks that assumption outright. **Addition
  needed:** opaque-state checkpoint hooks (`capture_state()` / `apply_state()` the component can
  override) so `SystemState`/`ProblemState` delegate the part they cannot see — or a contract that
  the wrapper is pure-per-eval (re-init from inputs). Without this, episodes and revert silently
  corrupt external solver state. *(Outcome: the hooks were built, found no consumer, and were
  removed. The pure-per-eval contract is the rule — see Part V, Stage 6.)*
- **Per-ref dirty invalidation is a prerequisite, not an optimization.** A CFD eval costs minutes;
  the class-coarse `anything_changed` re-runs it on *any* change anywhere in the tree — catastrophic.
  The black box is the case that makes **Stage 4's per-ref dirty-set replacing the tree-walk flag the
  most important *removal* in the plan**: the CFD must re-run only when its own declared inputs are
  dirty.
- **Field outputs.** CFD/FEA produce arrays/meshes; `@system_property` and tabulation assume scalar
  (int/float/str) outputs. Carrying vector/array-valued refs is a genuine gap (the "continuum/cells"
  direction deliberately deferred). Aggregate scalars (total lift, max stress) fit today; full field
  coupling does not.
- **Derivatives through the box.** Shape-optimizing against a CFD objective needs a Jacobian the
  framework cannot autodiff. **Addition needed:** a hook for a node to *provide* its derivative
  (adjoint from the solver, analytic from a reduced model), generalizing M6's `check_partials`; else
  accept finite-difference cost.

**Verdict:** the graph + opaque-node model accommodates the black box *if and only if* four bounded
escape hatches exist — declare-deps, declare-state-capture, provide-derivatives, and (for fields)
vector refs — and the dirty-set removal lands. Reimplementing CFD/FEA as engforge continuum cells is
the wrong path (rejected earlier, correctly); the win is orchestration *around* the solver.

## X.4 Consolidated: additions / removals / reorganizations these demand

**Add (as few, explicit, bounded primitives — escape hatches, not a new ontology):**
1. `@system_property(depends=[...], opaque=True)` — declared dependencies for unscannable bodies
   (both cases). The highest-leverage single addition.
2. ~~Opaque-state checkpoint hooks (`capture_state`/`apply_state`) — delegate the state the framework
   cannot snapshot (black box).~~ *Built, unused, removed: a wrapper's outputs are a function of
   its fields.*
3. Component-provided derivatives — a node supplies its Jacobian (CFD adjoint, reduced-model analytic)
   instead of FD (both cases, at scale).
4. Trajectory / time-expanded decision variables — optimize over a control horizon, not a point (MPC).
5. Persistent compiled plan + warm starts (structure-key cache, M4/M8) — reuse across per-step /
   per-eval re-solves (both cases; the difference between intractable and routine).
6. Array/vector-valued refs — field outputs (black box; the deferred continuum direction).

**Remove (these actively block the hard cases):**
1. The tree-walk `anything_changed` → per-ref dirty-set (Stage 4). *The* blocker for expensive black
   boxes.
2. The per-eval context storm → Ref-direct hot path (Stage 2b). Death when an eval is a CFD run or a
   horizon sim.
3. Recompile-per-timestep in transients → persistent plan (Stage 6/M9). MPC cannot afford it.
4. The scalar-only tabulation assumption → vector refs. Blocks field outputs.

**Reorganize:**
1. **A node may itself be a Problem.** Formalize "opaque node owns a child Problem with its own
   compiled plan" — the MPC controller and the CFD wrapper are the same pattern (a Problem inside a
   node), generalizing Stage 6 beyond mere self-solve.
2. **The graph is the coupling spine, not a report.** Promote 3a (report-only, landed) to the
   execution substrate (3b/M4/M5): SCC → block solver for the aero↔structure fixed point; layers →
   evaluation order.

## X.5 Honest caveats — the purity tension

Every escape hatch above is a crack in the "pure Y=F(X) refs" ideal: external state is not a field,
field outputs are not scalars, an opaque F is not scannable, a trajectory is not a point. The
redesign *can* carry these, but the discipline is existential: keep the hatches **narrow and
declarative** (declare your deps, declare how to checkpoint, provide your Jacobian) so the 95% pure
case never pays, and the black box is a bounded, explicit exception — not a license for every
component to go opaque. The failure mode to avoid is the hatches metastasizing until "Y=F(X)" is a
fiction and the framework is an untyped callback soup. The test for any future addition here: *does it
stay an opt-in boundary primitive, or does it leak complexity into the common case?* If the latter,
it does not belong. These two worst cases are worth building for precisely because, done with that
discipline, a framework that can *schedule and differentiate coupled black-box and self-solving nodes
uniformly* is something essentially no open Python tool offers — that is the high-impact prize, and
also the reason to be ruthless about scope.

---

# PART XI — Graph-first organization (the direction, 2026-12)

*Kevin's direction after the December review. It replaces Part IX's compiled execution engine as
the organizing idea: the problem graph is a networkx map that validates and routes, and problems own
the state. Build order and status are tracked in the plan; this part is the design.*

## XI.1 Who owns what

| who | owns |
|---|---|
| the problem graph | the **map**: classes, attributes, declarations, combos, instances and how they hold each other; the validation of every inter-component path; the **routing** of events; which open problems each instance is part of |
| a problem | the **state** of its run: its scope, its change log (what to revert), cache validity, the references it uses, its virtual references, its time (simulation only). All of it is cleaned when it closes: immediate mode |
| an instance | its own values (immediate mode), and `_problem_refs` while a problem uses it |
| a component's code | its own fields, properties and declarations. Introspecting another component is the graph's work, never the component's |

## XI.2 Nodes and edges

`engforge/problem/graph.py`: `graph.G` is a `networkx.MultiDiGraph`.

| node | key | made by |
|---|---|---|
| class | the class | `@forge` registers it |
| attribute | (class, name) | the class's attrs fields, `@system_property`s and slots |
| declaration | (class, name) | Signal (targets split on commas), Solver var / eq / ineq / obj, Time, procedure, Plot, Trace |
| combo | name, and `*` for every problem | the declarations' tags |
| instance | a uuid4 integer | construction |

| edge | from → to | meaning |
|---|---|---|
| inherits | class → base | subclass scans |
| has | class → attribute | fields, properties, slots |
| accepts | slot attribute → class | what a slot may hold |
| member_type | collection class → class | a collection's `component_type` |
| declares | class → declaration | what a class declares |
| names (role) | declaration → attribute | each path a declaration names: **the inter-component validation**. When what a path names depends on what an instance holds (a slot typed by a base class, a collection whose members' class is given per instance), the edge goes to the slot it passes through, with the rest of the path as `rest`. Procedures get none: their I/O is not inferred |
| tagged | declaration → combo | the combo index: a selection is its combos' in-edges |
| instance_of | instance → class | membership by class |
| holds (slot) | instance → instance | parent → child, with any number of parents: a mesh element held by its six neighbours |
| member (item key) | collection → instance | collection membership |

References are not nodes. Beside `G` the graph keeps indexes: instances by class, declarations by
combo, the open problems each instance is part of, ancestors and names per structure epoch, and one
event stamp. networkx is touched when the structure changes and when a problem binds, never on a
value write.

## XI.3 Events: references drive them, the graph routes them

| event | driver | the graph | each problem the instance is part of |
|---|---|---|---|
| value write | `Ref.set_value`; the attrs hook for direct writes | stamps, routes | the innermost logs the old value; all stamp the object and its ancestors |
| slot write | the slot's reference, or the hook | moves the `holds` edge, routes | grows its scope with the newcomer, rebinds, the innermost logs the old component |
| membership change | the collection's container | updates `member` edges, routes | as a slot write |
| construction | the instance | adds the node and its edges | — |

Events are direct calls into the one graph: there is no listener registry.

## XI.4 References per problem

There may be very many instances, so references are only made for what a problem uses. They live
on the instance while a problem uses it (`_problem_refs`); the problems opened inside the outermost
one that holds an instance share them, as do that problem's own rebuilds, and they go when the last
of those problems closes. (A problem builds its references before it opens: the outermost one's
first build has references of its own.) A key such as `"sub.part.x"` is resolved by
the graph along the `holds` / `member` edge keys to (instance, name), so any path to an object finds
the same reference, and a row uses the shortest one.

## XI.5 Signals in a problem: one virtual value

A signal, or a class of field-to-field signals, is one **virtual reference** owned by the problem.
It has one value, starting at the source's; each pre pass sets it from the source, and setting it
writes every target. Every target key (and the source key of a field-to-field class) names it. When
a problem's unknown is a variable of an active signal, the virtual reference is the entry in the x
array, so the solver moves one value and every target follows. Targets may be comma-separated:
`Signal.define("comp.W,turb.W", "W")`.

## XI.6 Time

*(Superseded by S4, 2026-12-04, option B of the 12-04 plan: a transient that keeps what it marched
leaves its end time on the graph for those objects, kept or put back with their fields; an object
reads the time through the graph, `graph.clock`. See "S4, 2026-12-04: time" in XI.10. What this
section said before:)* Time exists only in a problem opened by `simulate`: it starts at the
transient's t0, the integrator advances it, rows record it. `eval`, `solve` and `search` have none,
and nothing is left on an object when a simulation closes. Open question: how a system reads the
time during a simulation (a lookup through the graph, a delegated virtual reference declared by the
class, or an argument).

## XI.7 Lifecycle, and nested problems whose slots change

1. A problem opens on a root: its scope is what the root reaches, registered with the graph.
2. It binds: the graph resolves the selected declarations of the scope's classes; the problem makes
   the references it lacks, its key index and its virtual references.
3. It runs: writes go through references (or the hook) to the graph, which routes them.
4. A slot changes inside a nested problem (P2 on `R.sub`, inside P1 on `R`, sets `R.sub.part`): the
   graph moves the edge and routes the event to P2 and P1. Both grow their scope with the new part,
   both rebind; P2 logs the old part, which a revert puts back through the same event, and a keep
   hands to P1. The old part stays in both scopes until they close, so its writes are put back too.
5. It closes: revert or hand on the log, unregister the scope, drop references no open problem
   still uses, drop virtual references and time. Nothing of the problem remains on the objects.

## XI.8 Validation (S1, 2026-12-03)

The paths a declaration names (signal target and source, unknown, equation and limit sides,
objective, integrated state and rate) are checked in three places:

| when | against | outcome |
|---|---|---|
| an object is built | what it holds then (`check_declaration`, from each declaration's `class_validate`: signals, solver declarations, integrators) | a path that names nothing or the wrong kind raises a `SchemaError` naming the class, declaration, role and path; a path through an empty slot or collection waits for a problem, since a class defined later may complete it |
| a problem starts | every object its root reaches, against what each holds (`verify(root)`, once per structure) | the same; a held object of a @forge class that has what a path names is never refused for what its slot's class lacks. Through an empty slot or collection the classes decide: what no registered class can complete is refused by name |
| on request | the classes alone, as the registered classes stand (`graph.verify()`) | the class findings: a static lint, never what a problem relies on |

The registry holds the latest class of each name (module and qualified name): a class defined
again, by a notebook cell or a function run again, replaces the one before. Objects of the replaced
class still work, since problems check objects. The replaced class stays in `G`, marked
superseded, while a class in the map still accepts or names it, or an instance of it lives (S2).
The lint sees only the registered classes: two different classes one factory makes under one name
are linted as one.

A class's verdicts are verified again only when a class that can change them is registered or
forgotten, a subclass of what the slots on its unsettled paths hold (`graph.watch`). What `resolve`
gives is kept until the registry changes, and collection classes are not counted as the subclasses
that may complete a path. A class's schema is kept on the class itself, for as long as the class
lives.

A plain (not @forge) subclass of a @forge class shows its own properties but not the fields and
slots it inherits, to the graph and to the references alike. Decorate subclasses with @forge.

Combo and variable names in declarations and selections are names without the spaces around them:
`combos="flow, design"` is selected by `combos="design"`.

## XI.8b The instance graph and events (S2, 2026-12-03)

**What the graph holds.**
- Every forge object is a node of `G` when it is built (`graph.add`, before `__pre_init__`): a uuid4
  integer, its `instance_of` edge, and `("holds", slot)` / `("member", key)` edges to what it holds.
- One object may have any number of holders: a cell held by its collection and by both neighbours
  has three in-edges.
- `graph.uid(obj)` gives a copy, a deepcopy or an unpickled object its own node (`__getstate__`
  drops `_uid`).
- Objects are held weakly. A collected object leaves `G` at the next event, and a replaced class
  leaves with its last instance.
- What an object holds is read off its own slots (`graph.held`). The edges are kept by events and
  re-synced from the slots when a problem opens; edges that moved then (a change made behind the
  hook) count as a structure change.

**Events, routed.** `graph.membership` maps each uid to the open problems it is part of, innermost
last.
- **A field write** (the attrs hook, `record_change` → `graph.written`) moves the event stamp
  (`graph.stamp`). The innermost problem logs the old value. Every problem stamps the object and
  the objects whose values cached in it depend on it (below), and a dynamic problem counts a write
  to a dynamic component's parameter.
- **A change of what an object holds** (a slot write, a collection's members, its active item, its
  `wide` setting) moves its edges and the structure epoch (`graph.structure`). Every open problem
  that contains the holder grows with what it reaches now.
- **The hook runs before the value is stored**, so a slot write passes the incoming component to the
  graph.
- **A collection's members live in a container that reports every change**, including
  `coll.data[k] = c`. A collection keeps one container for its life: setting `data` puts new
  members in it, an in-place operator on `data` changes it, `copy()` is a shallow copy with a
  container of its own. The membership it had is logged (copied only when a problem keeps it), and
  a revert puts it back into the same container. A change by key or at the end of a list (append,
  extend, a keyed set, delete or pop) moves only its own edges; the others are diffed. This
  replaces the per-point `check_membership` poll. `wide` is logged and put back like a field.

**Problems own their state.** A root `ProblemExec` owns, while it is open:
- its scope (uid → object, from a live walk when it opens, growing while it is open);
- its change logs (its contexts' and its evaluations', ordered across problems by when they opened);
- its stamps and its token, and its dynamics count;
- the objects whose cached values were read in it (`_cached`), and for each written object, which
  of them reach it (`_dependents`, kept for one structure).

`graph.open` and `graph.close` register and unregister it; `close` empties its scope, stamps and
cached-value index in place, so what the problem made and dropped is collected unless the system's
last problem still references it (its compiled references stay until the next problem; S3 makes
references per problem). After any verb, `graph.open_problems` and `graph.membership` are empty.

**A cached value** (`cached_system_property`, `solver_cached`) is current while
`graph.version(obj)` stands. The version names the object: a copy keeps the values cached on the
original, never their validity. While a problem holds the object, the version counts the writes to
it and to what it reaches, as stamped by the outermost open problem that holds it.
- What an object reaches is map information: `graph.reach(u)`, kept for one structure. Objects that
  reach each other (cells that hold their neighbours) share one set; a subtree many objects hold is
  worked out once.
- The first time a value cached on `obj` is read in a problem, the problem adds `obj` to what it
  caches. A write stamps the written object and those cached objects whose reach contains it,
  worked out once per written object and structure. A write costs the number of cached objects
  above it, not the number of objects that hold it (as `Domain` did before S2).
- A write inside a nested problem is stamped in the problems around it too, so a value cached
  before a nested problem stays current through it while nothing it reaches is written.
- Outside every problem, any write ends it, and a value cached in one top-level verb is computed
  again in the next: validity belongs to the problem.

**Removed:** `Domain`, `_change_token`, `_subtree_token`, `parent`, `check_membership`,
`internal_components`, `internal_configurations`, `go_through_configurations`, `comp_references`,
`graph.logs`, `graph.writes`, `graph.dynamics`. The per-object logger leak is fixed too: each
object's logger is kept off logging's registry, so an unreferenced object is collected.

**Changed for model code:**
- A component reads `time` and `last_context` from the innermost open problem it is part of. Outside
  problems, only a system that was the system of a problem has a last one: a component reads time 0
  and no dataframe.
- A model that read `self.parent` holds what it needs in its own slot (`test_structure.Leaning`
  holds the gauge the rig holds).
- econ calls `internal_components()` (25 of its 26 tests error), and thermo's fluid state
  (`fluid_material.py:109`) reads `_subtree_token`, so it raises AttributeError (its one test does
  not reach it). Both are left for the downstream redesign; the replacement is `graph.version(obj)`.

**Measured (Python 3.11, before → after):**
- one field write: outside a problem 1.45 → 1.14 µs, inside one 2.38 → 2.20 µs;
- the timing problems: design 7.5 → 6.7 ms, network 9.4 → 8.4 ms, nested 41.9 → 38.0 ms, with the
  same answers and evaluation counts;
- the reference and solver-variable names of 139 models (examples, ready examples, the core tests'
  systems): identical. The one difference is a bare `ComponentIter`, which fails to build either way.

**Review, round 1 (two critics on a frozen copy, against the tree before S2) and fixes.** No
regression in change logs, reverts or nested problems. Fixed, each with a test in
`test_instance_graph.py` that fails on the reviewed copy:
- a write in a problem stamped every holder above it: cells that hold their neighbours made each
  write cost the whole row (N = 800: 1300 µs a write, before S2 2.8). Now 2.3 µs; an eval of 20
  points whose procedure writes 400 cells, 1.00 → 0.108 s (before S2 0.118);
- a cached value went stale after a holder change made behind the hook (the stamp index kept the old
  holders);
- `copy.copy` of a collection raised `KeyError: 'data'`;
- a revert installed a new member container, so a held `coll.data` reference was cut off;
- appending members one at a time re-diffed every member edge: 8000 appends 64 s → 0.10 s (before
  S2 9.4 s, quadratic too);
- `wide` set in a reverting block was not put back (also before S2).

**Review, round 2 (round 1's fixes, against the S2 copy round 1 reviewed and the tree before
S2).** Both critics stopped on a network error before reporting; their 41 scripts were run on all
three trees and every difference read. Fixed, with tests that fail on round 1's fixes:
- a copy carried the validity of the values cached on the original: changed before it joined a
  problem, it returned the original's value (also on the S2 copy; not before S2). The version
  names the object now;
- a holder change found when a problem opened did not reach a value cached in a problem around it
  until the next write (the S2 copy and the tree before S2: not even then): it counts as a change
  of the holder now;
- round 1's index walked what each cached object reaches in every root problem: 400 members with a
  cached value, all holding one 200-object subtree, took 385 ms a single-point eval (the S2 copy
  72 ms). What an object reaches is now kept per structure by the graph, a subtree worked out once;
- with an `_item_key` that formats the key, an equal key (1 and 1.0) left a wrong edge: a change
  whose removed member has no edge under its key re-reads the collection;
- an in-place operator on `data` (`coll.data *= 2`, `|=`, `coll *= 2`) and `ComponentDict.copy()`
  installed a new container while the old one still reported as the collection's, so the edges
  went wrong (the S2 copy cut the old one off): one container for life;
- a revert of `wide` (round 1's fix) or of a membership change (also on the S2 copy) lost the
  member a one-at-a-time collection was on;
- a closed simulate kept its transient change log, and the scope through it.

Also changed in round 2: a value cached before a nested problem stays current through it (versions
from the outermost problem). A nested verb's repro recomputes its cached values 17 times (the S2
copy and round 1's fixes 28, before S2 16). Random interleavings of nested problems (root and not,
kept, put back, failing), writes, slot and member changes and cached reads, each read checked
against a fresh computation: 0 of 400 and 0 of 300 seeds fail on the final code (before S2: 192 of
200 and 100 of 100 fail).

**Measured after round 2** (Python 3.11, one tree at a time on a quiet machine; the S2 copy and the
tree before S2 in brackets):
- one field write: outside a problem 1.24 µs (1.25, 1.48), inside one 2.11 µs (2.58, 2.52);
- the timing problems: design 7.1 ms (6.8, 7.5), network 8.9 ms (9.6, 10.1), nested 43.3 ms
  (45.7, 45.5), with the same answers and evaluation counts;
- a row of 800 cells that hold their neighbours: a write in a problem 2.4 µs (1455, 3.2); with every
  cell's cached value read, a write and the reads 60 µs a cell (46, 405);
- 8000 members appended one at a time: 0.10 s (78.6 s, 10.6 s);
- an eval of 20 points writing 400 such cells: 0.37 s (0.33, 1.41); a verb run inside a procedure
  of another, its inner eval over them: 126 ms (133, 408);
- 400 members with a cached value holding one 200-object subtree, a single-point eval: 78 ms (72,
  73; a garbage collection doubles some evals on every tree);
- a fresh top-level eval: building its references dominates on every tree (800 members: about
  250 ms profiled, which S3 replaces); opening the problem's scope adds about 8 ms;
- the names of 144 models: identical; the core suite: 450 tests on Python 3.9–3.12.

Limits, measured and left:
- a member added through the plain `dict` or `list` methods (past the container) while a problem is
  open is seen when the next problem opens, or at a slot write of its holder or a collection change
  other than append, extend or a keyed set, delete or pop. The S2 copy saw it at the collection's
  next change; before S2 it was not seen;
- an `_item_key` that reads a member's fields: after the field changes, the member's edge keeps its
  old key until the collection is read again in full (its ends stay right);
- a value cached in one top-level verb is computed again in the next: three evals that write
  nothing it reaches compute it 6 times (before S2, once);
- the system's last problem keeps its compiled references, and through them what they reach,
  until the next problem;
- re-running a notebook cell that redefines classes keeps each superseded class in `G` (attrs'
  generated `__init__` holds the module's globals, which hold the previous instance; it was kept
  alive before S2 too); an inner root left open, roots that exit out of order, and a held system's
  clock after a nested verb behave as before S2.

## XI.9 Nested problems: problems, systems and verbs (Kevin, 2026-12-03)

*2026-12-04: the spelling question at the end of this section is settled by XI.10 (a verb builds a
problem and runs nothing, so the block opens as written). "The interface" and the semantics below
are the 12-03 proposal; steps I1 and I3 restate them (child problems, their values read by name).*

Kevin's example:

```python
SYS.search(vars=ki,kp, obj=control_quality) as pb1:
    for condition in SYS.ENV.CONDITIONS:
           pb1.simulate(time=100,combos=sine_input)
```

"Nested problem would be the COMPOSITIONAL choice to include parent or child vars in a solve. This
should not be on by default. In the above example ki,kp would be a global value for the control. If
kp,ki were included in a solve around simulate for control quality you'd get a schedule. This is an
interface question about problem/system/verb interface."

**The rule.** A var belongs to the problem that names it, and where it is named decides what it is.
Named by the search around the per-condition simulates, (kp, ki) is one global pair. Named by a
solve around each condition's simulate, it is a schedule. A nested problem never moves the vars of
the problems around it, and a problem never moves the vars its nested problems solve, unless they
are named there. That inclusion is the compositional choice, never the default.

**The interface.** A verb on a system runs a problem, as today. Opened as a block, it lays out
nested problems instead: inside `with SYS.search(...) as pb1:`, `pb1.simulate(...)` is a nested
problem of `pb1`. Verbs on a problem are the same verbs as on a system.

**Semantics (proposed; measured below on today's engine, outside it):**
1. The block runs once. Each nested verb call records its inputs, its selection and the state the
   block had at that point (the writes made in the block before it, which the open problem's
   change log holds). It returns a handle, not a result.
2. Leaving the block runs the verb. Every evaluation (each candidate the optimizer tries) sets the
   problem's vars and runs every nested problem in order, each from its recorded state.
3. The problem's objective and equations are read at the end of each `eval` or `simulate` laid out
   directly in its block, from that nested problem's last row (its state at its end, before it
   puts anything back), and summed. A nested `solve` or `search` in the block keeps its answer
   for what follows it in the same evaluation; it does not add to the outer objective itself.
4. The block's own problem owns only its vars and objective. Each nested verb selects its own
   signals and procedures (`combos="sine_input"` in the example).
5. At the outer verb's answer the nested problems run once more, so what they keep (a nested
   solve's answer) is the answer's, and each handle's `result` holds that run. What the outer
   verb keeps (solve and search keep their answer) stays. Each evaluation starts from the block's
   state.
6. A var named at the call (`vars="control.kp"`) is the unknown declared on that field when there
   is one, with every bound declared on it whatever their combos; a field named with no
   declaration is an unknown without bounds (a search needs bounds).
7. Python in the block runs once, when the block lays the program out. Logic that branches on a
   nested problem's result cannot live in the block.

**Measured.** A spike (scratchpad `nest/spike.py`: scipy drives the outer problem directly over
today's verbs) ran the example on a PI loop tracking a pure sine of amplitude 1 about 0 over three
conditions. That is an earlier plant than `examples/ready/control_gains.py`, whose optimum is
interior (kp 6.294, ki 0.395):
- The block laid out 3 nested simulates. 36 outer evaluations ran 108 transients in 103 s. Today a
  10 s transient takes about 1.2 s, because rows are recorded at every rate evaluation.
- It found kp = 11.07, ki = 0, with summed quality 2.23267, the optimum (an accurate integrator,
  DOP853, gives 2.232669; a numpy RK4 with 4 steps per output step gave 2.23273).
- A solve around each condition's simulate gave each condition its own gains, each better there
  than the global pair: 1.4553 vs 1.4673, 0.6609 vs 0.6760, 0.0842 vs 0.0893.
- A verb can see that it is the head of a `with` statement: the caller's next instruction is
  `SETUP_WITH` (3.9, 3.10) or `BEFORE_WITH` (3.11, 3.12). The check found the block, and ran the
  verb at once for a plain call, a call inside an expression, and a call assigned first (which is
  not detected), on 3.9.5, 3.10.11, 3.11.13 and 3.12.16 (scratchpad `nest/with_detect.py`).

**Open decisions:**
- **Spelling.** Python evaluates `SYS.search(...)` before it enters the block. Today the search
  therefore runs at once with no nested problems, and `with` fails on the Result. Two ways out:
  - the verb checks the caller's next instruction, as measured above, so Kevin's spelling works
    as written;
  - a block gets its own entry point.
- **Reduce.** How a block combines its nested values: sum (proposed), mean, weights, or one
  equation per nested call.
- **Inclusion.** How an explicit inclusion across levels is written (proposed: naming the var in
  the nested verb's `vars=`; `control_gains.kp_global_ki_scheduled` names kp in the search and ki
  in a solve around each condition).
- **Reading a nested answer.** The examples read a nested solve's answer from its handle's
  `result` after the block (rule 5); a spelling of its own may be wanted.

Builds on S2 (the problem's change log records the block's state for each nested call) and S3 (vars
bound per problem, and the enclosing problems' vars left out of a nested selection). The ready
examples `control_gains`, `kitchen`, `multipoint`, `stochastic` and `system_id` are written this
way (Part VIII).

## XI.10 The problem is the solving space: verbs build problems (Kevin, 2026-12-04)

Kevin: "Each verb should return a problem, then you open, iterate, or execute it." "This might put
our 'optimization logic' on the problem vs the system which is good. The system should still have a
callable interface, but perhaps the problem is the central 'solving' space."

A verb builds a problem and runs nothing. That settles XI.9's spelling question:
`with SYS.search(...) as pb1:` is valid Python as written, with no reading of the caller's bytecode
and no second entry point.

| operation | written | what happens |
|---|---|---|
| execute | `pb()` | opens, runs every point, closes; returns the `Result` (also `pb.result`). `pb(theta=2.0)` runs again with that input changed |
| open | `with pb as p:` | opens; the block runs once inside the open problem; leaving it runs the points, unless a call in the block ran them |
| iterate | `for step in pb:` | opens; the loop body runs at each step with the problem open at the step's state; `step.tell` gives a solve its objective there; leaving early puts back and closes (I2) |

**P1, landed 2026-12-04.**
- `Problem` (`engforge/problem_context.py`) holds what the verb was given and runs it. The loop
  over the input matrix and the point of each verb moved onto it (`_points`, `_eval_point`,
  `_solve_point`, `_march`) from `SolverMixin._verb`, `SolveableMixin._iterate_input_matrix` and
  `GlobalDynamics._march`. `eval`, `solve`, `search` and `simulate` on the system build one.
- Each run opens a root context on the system as it is then and has its own `Result`. A solve
  takes the nested tolerance when it runs inside another problem, wherever it was built.
- A call takes inputs only; the options belong to the problem as it was built.
- While problems are open inside one another, only the innermost runs its points (it raises
  otherwise: the points of an outer problem would open inside the inner one).
- A problem that is built and dropped without running warns (`RuntimeWarning`) when its last
  reference goes, the way Python warns of a coroutine never awaited: for a bare `SYS.solve()`
  (which solves nothing) that is the statement itself. Like the coroutine's, the warning cannot
  stop a script, even under `-W error` (it is raised from `__del__`).
- The 304 verb calls that ran at the call gained `()` (302 in the tests and examples, by a
  script over their syntax trees; `Analysis.run` and one test that takes the verbs as bound
  methods by hand). No assertion of an existing test changed; besides the `()`, the ready
  examples' "Not ready yet" notes, their tests' `NEEDS` strings and marker comments, and four
  docstring lines say what is observed now.
- `class Problem(ProblemExec, DataframeMixin)`, an unused stub with its level fixed to "top", was
  replaced by this class.
- Differences from before P1, on purpose: with `exit_on_failure=False` a point that raises as it
  starts (its inputs, its first pass) is skipped and the run goes on, as it already did past a
  point that raises once started, and the call returns the `Result` (before, the run stopped there
  and the verb returned None); so a keeping run keeps its last good point and a reverting one
  closes like any run (brought up to date where it was put back) instead of by the exact revert of
  an error. A failed point keeps its own case (before, the next point took it over). `simulate`,
  like `eval` and `solve`, takes its inputs as a dict (before, anything `dict()` takes). A block
  abandoned by a generator's close puts the system back without logging an error (at interpreter
  exit that logging printed a traceback). A misspelt input fails when the problem is built, so it
  opens nothing and the system's `last_result` stays the previous run's; a misspelt path through a
  slot (`part.lod`) fails too (before, it ran and the input was dropped). A problem abandoned
  inside another (left open when the problem around it closes) has what it changed put back
  (before, its changes stayed, owned by no problem; `test_change_hook` pinned that and was changed).
- Review, round 1 (two critics on the frozen copy, then fixes, each with a test): a call refused
  in a block made leaving the block run nothing; a problem closed under it by an outer one stayed
  "open"; an input a `sequence=` row sets was silently overridden at a call; later changes to the
  caller's lists leaked into a built problem; options at a call gave "bad input"; a misspelt input
  failed only at the run; a run that failed as it opened kept the previous run's `Result`; `repr`
  said "ran" for a failed run. Round 2 (one critic on the fixed copy, then fixes, each with a test):
  an inner problem abandoned when an outer one closed first kept its block's writes (since S2); a
  `repr` of such a problem silenced its exit's error; a group key passed a sequence clash; a
  `RunConfig`, `min_kw` and mapping rows were kept by reference; a misspelt path through a slot ran
  and was dropped (before P1 too); a field named like a verb keyword was silently the option at the
  verb; a call that failed in a block said "ran"; a failed point's case was taken over by the next;
  hints named options the verb does not take; a call key overlapping a built group gave an
  assertion about duplicates.

Not in P1:
- verbs on a problem (`pb1.simulate(...)`: a child problem, step I1) and iteration (I2);
- `System.execute` (the per-point hook) and `System.solver` stay on the system until `each`
  methods replace the hook (I1).

**S3a, 2026-12-04: a problem inside another.** Kevin's rule of XI.9 ("a nested problem never moves
the vars of the problems around it ... unless they are named there") in the engine:
- The problems around a problem are the open problems that answer for its system and opened before
  it, outermost first (graph membership: `ProblemExec._problems_around`). The innermost is its
  parent, whatever was opened in between on another system.
- Its selection leaves out the unknowns that those of them which solve (a solve, a search, a
  system's `solver`, a transient with `run_solver=True`) are solving, by address and through
  signal classes, unless it names them with `vars=` (`_leave_unknowns_around`; `_left_out` says
  which, and to whom). Measured: a nested default solve inside a solve whose unknown is also
  default-tagged moved that unknown; through a procedure the outer solve then took 226 evaluations
  instead of 4 (s3/nested_selection_today.py), and run from a loop body it ended at 0.659910
  reported as success (exact 1.581977).
- A kept transient hands its end time to its parent (before: to the problem opened just before it,
  and only if that one answered for the system; a block on another system in between lost it).
- Its `Result` goes under the parent's active case: `case.children` holds the results of the
  case's latest pass of signals and procedures, which at a solve's answer is the answer's.
- A problem named at the call (`vars=`, `obj=`, `zeros=`) with no `combos=` has none of the signals
  and procedures tagged with combos, only the untagged ones (N0's rule, extended: "a problem named
  at the call has only what is named, plus what a combos= given with it selects"). Before, such a
  problem turned on every tagged signal through the default combo, so `control_gains`' search,
  whose model has two tagged setpoints writing one field, raised as it opened.

**S3 binding, 2026-12-04: a problem's references from the graph** (`engforge/binding.py`).
- `graph.resolve_key(obj, path)` follows the slots an object holds and the members of its
  collections (a member's key may hold dots: `cells.cell.0.T`) to `(object, name)`;
  `graph.locate(obj, path, members=)` is what a declaration's path names, as a reference (a
  `RefFan` into a collection's members for a signal target, a callable's `Ref`, None through an
  empty slot). Every declaration compiles through it; `locate_ref` is deleted (it agreed with
  `graph.locate` on every declaration path of the buildable test systems before it went: 365 paths
  of 135 systems on the tree of that day).
- `graph.ref(obj, name)`: one reference per attribute while an open problem holds the object, kept
  on it (`_problem_refs`) until the last of them closes (`graph.close` drops it); outside every
  problem a new one each time, kept nowhere. A problem builds its references before it opens, so
  its first build has its own; its rebuilds, and every problem opened inside it, share. Copies
  carry none (`__getstate__`).
- `bind(system, selection)`: ONE walk of the problem's parts (`binding.parts`, since the review;
  before it, three) gives the records (what a row reads and inputs are written through), the numbers,
  the declarations the selection takes and the dynamics: it replaces `system_references` (called
  twice per build), `collect_solver_refs`, `collect_dynamic_refs` and `solver_vars`, all deleted,
  with the per-object caches `_prv_internal_references` and `_prv_system_references` (a deep copy's
  cached references wrote the ORIGINAL object, measured by the design review).
  `internal_references` stays as the per-class hook a component overrides to report more (econ's
  costs, `volatile_references`); it is asked twice per object (the records and the numbers).
  `bind(..., records=False)` takes the declarations only (a drawing asks no component for its
  references): the XDSM uses it; plotting and `data_dict` take the records alone (`bind_records`).
- Equivalence: the tables of 670 problems (every buildable system of the test suite on the tree of
  that day, five selections) dumped before and after are the same except bookkeeping (a skipped rate
  recorded by name: a property's reference is no longer marked settable, so `filter_vars` now tells
  a function by `key_override`) and two cases the old code crashed on (an empty one-at-a-time
  collection). Time: the three timing problems take the same time within the noise (best of three
  alternating rounds, before S3 / S3 / with the review's fixes: design 7.9 / 7.5 / 7.6 ms, network
  10.3 / 10.0 / 10.1 ms, nested 52.2 / 50.7 / 50.3 ms; the same nfev and answers). The rounds
  differed by up to 9% (design 7.6 / 7.6 / 8.3 ms on one tree), and the second review re-measured
  spreads of 4-35% between rounds. The 3-5% gain claimed before the review did not hold above that
  noise.
- C4: a wide collection's members are parts of the problem like components a slot holds
  (`binding.parts`: `graph.walk(..., members=WIDE)`): their declarations (unknowns, equations,
  limits, objectives, signals, integrated states), what they hold, their state-space dynamics and
  their procedures, under their path, recompiled with the rest; each object once, under its
  shortest path (breadth first, a holder's slots before its members). A one-at-a-time collection's
  members bring none (until I4's `iter=`). pipe_network and conduction_rod are ready (the rod to
  1e-9 against the straight line).
- Several targets (XI.5): a signal's target may name several fields, comma separated, one value
  written to each (`Signal.define("comp.W,turb.W", "W")`). Each target is checked when an instance
  is built and is its own row of the class schema (`engforge.problem.graph.split_targets`); `graph.locate`
  gives one `RefFan` over them, so an unknown on the source moves every target. Before, such a
  signal was refused when built. spool's design holds to 1e-9; its off-design sweep stops 1.2e-6
  from the root (C2).
- The combo index (S3f): which declarations a problem takes is read off the graph. Each
  declaration node is tagged with its combos (`tagged` edges, "*" for an untagged signal or
  procedure); `graph.takes(selection, cls, name)` reads them, and `graph.combo_taken(selection,
  combo)` matches each combo once per selection (`combos=` names or `*` patterns, `only_combos=`,
  `ign_combos=`). The binding and the procedure selection ask the graph; an unknown's bounds keep
  their own combos (not graph nodes) and are matched by the same `combo_taken`. Activity
  (`activate=`, `deactivate=`) and `slv_vars=` stay per object and per name. Equivalence: the
  tables, procedures and bounds of 1370 problems (137 systems, ten selections including `ign_` and
  `only_combos`, `combos=None` and a pattern) are the same before and after; the graph answered all
  4778 of their queries. Not done as a separate change: "ProblemExec slimmed" (no content was ever
  given to it); the solving logic moves onto the problem in I1/I2, where ProblemExec shrinks.
- Decided by me, for Kevin to confirm: a narrow collection's current member brings no
  declarations. (Members' procedures stayed the owner's until the review showed a component that
  solves in a slot failing as a member: they run now.)

**The S3 review, 2026-12-04** (two critics on a frozen copy; 15 findings, all answered):
- A nested solve on a system the outer problem does not hold, sharing a component with it, still
  moved the outer's unknown (0.6599 where the answer is 1.582: the defect S3a set out to remove).
  An unknown is now left to the outermost open problem around that holds the unknown's own object
  and solves it (`_leave_unknowns_around`), whatever system the nested problem is on; a nested solve
  left with no unknown says so (a warning naming each unknown and who solves it).
- A wide member's held components, its state-space dynamics and its procedures were not part of the
  problem (a declared equation dropped with success reported; a member's states frozen through a
  simulate; a component that solves in a slot failing as a member). Fixed by one walk of the
  problem's parts (above). test_comp_iter's wide system records 3 rows where it recorded 1: its
  members' stochastic properties now make every save record a row, as a component's in a slot did.
- A collection's slot and a member with one name: refused now by name (it named object addresses).
- An input by a member's path (`legs.q.K`, a row column and a `vars=` path) was refused; one through
  a wide collection to every member (`legs.K`) was accepted and not written. The first is written to
  the member (`graph.resolve_key` first), the second refused.
- One signal target with spaces or a trailing comma raised a bare KeyError at build (the schema
  stripped it, `graph.locate` did not); it is read as several are.
- Claims corrected: "one walk" (it was three: now one), the timing claim (re-measured, above), the
  counts of the equivalence runs (the tree of that day), XI.4 and `graph.ref` (the outermost
  problem's first build has its own references), `graph.locate` (an empty collection gives an empty
  fan), the GUIDE's "Problems nest" and members paragraphs, two example headers.
- Pre-existing, found on the way: a problem left open on a part of the system (abandoned) kept
  being routed to after the outer problem dropped its change logs, so the outer's own exact
  revert and refresh wrote that part unlogged (a procedure's output stayed at the refreshed
  value). `scope_drop_later` now closes the abandoned problems in the graph too
  (test_change_hook, `test_a_problem_left_open_on_a_part_lets_the_outer_put_back_its_refresh`).

**S4, 2026-12-04: time** (option B of the 12-04 plan, its default: time is kept with the state).
- The graph keeps the time a transient that kept what it marched left each object at
  (`graph.times`, by uid; `graph.keep_time`, `graph.clock`, `graph.time`). An object reads the
  clock of the transient marching it (a problem with `_clocked`: `set_time` moved its clock), else
  that kept time, else 0. `DynamicsMixin.time` and the dynamic components' step read it there;
  `_last_context` is no longer read for time.
- The kept time is written like a field: its old value goes into the innermost open change log of
  the transient's problem, so the point, the block or the solver's trial evaluation around it puts
  it back with the fields, or hands it on. `_hand_clock_up`, `_clock_start` and `_march`'s clock
  juggling are gone. The plan's measured defect (two kept legs inside a candidate: the clock was not
  put back, so the second candidate's first leg was refused, or with durations started late) is a
  test now (`test_time.TestKeptLegsInACandidate`, at the level of the candidate's change log; a
  solve's start read, outside the candidates, goes through the evaluation in I1).
- A held system reads the time its holder's kept transient left it at (it read 0).
- `simulate(dt, time=...)`: a duration beside the absolute `endtime=` (one of the two). A carrying
  sweep carries the time with the state: each transient starts where and when the previous one
  ended (it started at the run's start time with the previous end state). test_verbs'
  test_simulate_with_carry now gives `time=1.0`.
- The march is the engine's loop: scipy's `RK45` stepped directly, one row at each output time
  (every `dt` from the start, and the end), the states read off each step's interpolant as
  `solve_ivp(t_eval=...)` reads them (bit for bit, `test_time`). A rate evaluation records nothing
  and runs no post phase; the post phase runs with each row. `dt` is the output spacing and is no
  longer clamped to `max_step_dt` (the step bound). Measured: a 10 s march at dt 0.01 records 1001
  rows (5012 before) in 423 ms (544); at dt 0.1, 101 rows (5012) in 323 ms (541); the spring 2 s,
  201 rows (1012) in 118 ms (176); same end states. Tests whose numbers changed with the rows:
  test_pins (501 rows, now 21 at dt 0.05), test_evaluate's two failed-step tests (rows at the three
  output times; the post phase once per row plus the revert's refresh, never at a rejected answer).
- This loop over output times is the seam for I2 (iterating a simulate's output times; a body that
  writes restarts the stepper there).

**The S4 review, 2026-12-05** (two critics on the frozen tree with the S3 review's fixes, the combo
index and S4; 26 findings):
- The kept time's change-log entry crashed the settle check (it read every entry as a field): a pre
  procedure that keeps a transient raised TypeError. The entry is now `(KeptTime(uid), "time",
  old)`, read and put back like a field's, and the settle check compares fields only (a procedure
  that keeps a transient moves the time at every pass; its fields say whether it settles). The
  plan's case (two kept legs in a procedure, h(1) = 1) now reaches the solver: h0 = e
  (`test_time.TestTimeInTheSettleCheck`); a procedure that marches further at each pass is
  refused with the "do not settle" diagnostic, as before S4.
- `set_time` made its problem the clock of what it held for its whole life: kept legs inside it did
  not move the time (leg 2 marched from 5.0 again), and a sub-block that put back switched it off.
  Now a problem has a running clock only while a transient marches (`_clocked`); `set_time` outside
  a march sets the time of what the problem holds (`graph.keep_time`), put back or kept with its
  fields (`test_time.TestSetTime`; test_problem_roots' clock test unchanged).
- A failed march that keeps its state keeps the time of that state (the clock where it failed; a
  rate that gives nan puts the state and the time back to the start). Before, the time stayed at
  the start with the failure's state.
- The refusals name a carried sweep given an end time (give a duration, `time=`) and a duration
  that is not positive.
- Stated now: a post signal or procedure runs at the output times, so a rate that reads what it
  writes sees a value held for `dt` (the result depends on `dt`: h(1) = 0.652 at dt 0.1, 0.635 at
  0.01, 0.633 before S4, 0.632 exact, measured on a feedback model; no test or example model does
  this); with `run_solver`, an output time solves the unknowns of its state, so an output spacing
  below the step adds solves (dt 0.001 over 1 s: 1.56 s, 0.60 s before S4; dt 0.01: 0.62 s, 0.59 s); a problem that holds
  only part of what a kept transient marched puts back only that part's time (two systems sharing
  a component: the other system keeps the time its transient left it at, as before S4);
  `integrate`'s stepper options are not given by `simulate` (its step bound is 0.01).
- The nested/members/inputs findings of this review (implemented by an agent from my specification,
  each test failing first; reviewed line by line):
  - a nested solve did not leave an outer unknown that reaches it through a signal (the outer
    solves x, a signal makes pump.q one quantity with it): the outer raised "do not settle". The
    addresses an outer problem solves now include those its signals make one with its unknowns;
  - the nested warning was said at each of the outer solve's evaluations (28 times): once per outer
    problem now;
  - the refusal of two components under one name mislabeled a member's slot against a member whose
    key holds a dot; it says how each is held now, and refuses an empty slot and a member of its
    name too;
  - a member's slot takes a component as an input (`segs.e.valve`), and a refused input names what
    is missing on the object ("the member 'zz' of 'segs' is not there", "the slot 'valve' of
    'segs.e' is empty") where it named the member's class;
  - an input through a one-at-a-time collection into a wide one (`cells.segs.x`) was accepted and
    written nowhere: refused now, as one through the wide collection is;
  - a signal target of separators only (',') raised a bare KeyError at the first problem: refused
    when built (SchemaError naming the declaration);
  - combos given as a set raised TypeError: read as a list.
- Pre-existing, found by the first review's diagnosis: a root that a procedure opened in its
  problem's opening pass and left open was stacked under that problem, and became the active
  session again when the problem closed (`ProblemExec.cls_is_active()` stayed True after the
  run). A root that is no longer open is not made active again (`_deactivate_root`;
  test_change_hook).
- Documents corrected: the GUIDE's verb table (simulate's default does not carry), the post phase
  (with each row), members' procedures (they run), the transient costs in control_gains and the
  ready tests (a 10 s transient: 0.62 s and 51 rows, 1.27 s and 5012 before S4; system_id's 0.73 s
  and 201 rows, 1.30 s), spool's tolerances (N and W to 1e-9, PR to 1e-8), the timing noise, the
  graph's docstring (it keeps one value per object: the time it was left at), XI.6.

**The verification round, 2026-12-05** (two critics on the fixed tree: every fix of the S4 review
checked, and around each; 18 findings, all low but one):
- The time a log puts back while a later log is open (`revert_to_start` by hand inside a block) was
  not logged as a field's is, so the later block put back its state and not its time: the time's
  put-back is a logged write now (`graph.log_time`).
- `set_time` on a problem not yet entered raised a bare TypeError: refused by name.
- A row outside a march (a `dxdt` block) recorded the problem's clock after a block inside it put
  that time back: rows outside a march record the time the system reads (`_now`).
- `dt` of 0, below 0 or not finite, and a duration or an end time that is not finite, are refused by
  name (a division by zero, one silent row, an overflow before).
- A problem a procedure left open in a point made the next point fail with "somethings wrong! change
  of comp!": the refusal says a problem opened inside the run was left open.
- `exit_on_failure=False` went on past a KeyboardInterrupt: an interrupt is sent on.
- The nested warning was said once per middle problem with three levels (11 times in one solve): once
  per outermost open problem now.
- Selection names given as dict keys or an array raised TypeError, and a generator selected nothing:
  read as a list when the problem is built.
- A procedure that keeps a transient in the pre phase: the diagnostics now say a kept transient moved
  the time between passes. (Its passes are I1's: the passes before the candidates move the time on,
  so the candidates start at one time, not the solve's; a time-forced model does not settle.)
- The ledger's run_solver cost was measured under tracemalloc: corrected above.
- Input paths (implemented by an agent from my specification, each test failing first; reviewed):
  an input key is now read by one walk along the instance, as the input is written
  (`SolveableMixin._input_path`): a collection's own slots before its members, members by key, a
  one-at-a-time collection along the member it shows. So an input through a one-at-a-time
  collection's own slot into a wide one, through two one-at-a-time collections, or through one with
  no members, was accepted and written nowhere: refused now, each naming the spelling that is
  written (`'bays.b.segs.q.x'`); the refusals through collections name the reason, and a component
  of the wrong class for a slot names the class the slot takes. A slot of the member a
  one-at-a-time collection shows (`segs.valve`) is refused, naming the member-key spelling:
  nothing writes it (rows report that member's fields, not its slots). An input through an empty
  slot reached along slots stays accepted (another input of the same point may fill it).


**I1, 2026-12-05: the step point** (the 12-04 plan's I1; tests first: `test_steps.py`).
- `ProblemExec._step`: where a step's state is settled and before anything is read, it runs the
  selected step code (`@Solver.procedure(mode="each")`, parents first) and then the problem's
  children. A step is an eval point (`_eval_point`), each distinct x a solve evaluates
  (`_evaluator`) and its answer (`apply_answer`), each output time of a transient (`_record_at`).
  Never a settle pass, a rate evaluation, the refresh after a revert, or the solve of a
  transient's rate evaluation (`solve_min(steps=False)`). Measured: in a solve, step code runs
  (distinct candidates) + 1 times; in an eval, once per point; in a transient, once per output time.
  What the step writes reaches the pre signals (they are applied again when it wrote).
- Children: `Problem.eval/solve/search/simulate` build a child on the same system and attach it;
  the problem's root runs each at every step, from the step's state (`Problem._children`, one list
  with the root's). A child is named (`name=`, else `simulate0` ...); its Result carries the name
  (`Result.name`) and goes under the case by membership (S3a's `Case.children`, the latest pass's).
  A child's own `with` block runs nothing: it declares the child's children (control_gains'
  `with pb1.solve(...) as fit: fit.simulate(...)`). Children never warn as never run.
- Step code may return a problem or a list, or yield problems (each yielded one's Result is sent
  back); they run at that step, named by the procedure. Step code that starts a problem running it
  again is refused, as a procedure is.
- The start read goes through the evaluation: `Ystart` is the evaluation at x0 (remembered, so the
  optimizer's own x0 is not run again), so what the start's step code, children or a callable
  objective change is put back (a callable objective that keeps a transient saw the times {0, 0.5}
  before; {0} now). The evaluation's memory keys whole numbers as floats and keeps a complex x
  (a step solve's complex-step derivative) apart.
- A problem built while another was open and never run says, in its warning, that a verb called
  on the open problem attaches a child.
- `System.execute` / `System.solver` stay: the system keeps its callable interface (Kevin 12-04).
  "ProblemExec slimmed" (S3's item, never specified) is not done here.
- Board: stochastic is partly ready (two of its three tests: the same draws give the identical
  answer; with no load the answer is the deterministic design). control_gains, kitchen,
  multipoint and system_id now lay out and run their children; each still reads its objective or
  equation off the system, not over the children (I3), so their numbers are wrong: kitchen's room
  3.3 C off and system_id's k 4.0 N/m off (absolute), multipoint's rotor 11% off for three sites
  and up to 137% for one (v = 6 m/s), and control_gains' search
  runs every candidate's simulates on a flat objective (about 2.5 minutes, in the suite too).


**I2, 2026-12-05: stepping a problem** (the 12-04 plan's I2; tests first: `test_iterate.py`).
- `for step in pb:` (`Problem.__iter__` gives a `Steps`): the problem runs on a greenlet of its own
  (same thread) and pauses at each of its steps, after the step code and the children and before
  the objective and the equations are read; the loop body runs there, with the problem open at the
  step's state. The solver is not rewritten: scipy's loop pauses inside its own objective call.
  `step.final` is true where the problem records the state (an eval point, an output time, the kept
  answer); `step.tell(value)` replaces a solve's or a search's objective at that step, and the output
  names it `told` (`Ystart`; `Yobj` when the answer's step tells). `tell` in an eval or a simulate
  raises.
- A problem named at the call with nothing to solve for (`solve(vars="q")`) is accepted when a loop
  steps it, and every candidate must be told (a step that is not raises); not stepped, it raises as
  before, and the message now names stepping. The root learns it is stepped when it is built
  (`ProblemExec(stepping=...)`), before `_named_at_call` runs.
- Measured (`test_iterate`, `scratchpad/s8/attack_i2.py`): the loop and the step-code form give
  the same answer bit for bit, for SLSQP (q = 0.7909883480454131 both) and for differential
  evolution (q = 0.7909883481868318 both, out of budget: 24 candidates and the answer); an eval
  steps through its points and a transient through its output times; nested loops give their pairs
  in order; `list(pb)` works; a loop inside step code works. The review re-measured the loop
  against step code for L-BFGS-B, TNC, Nelder-Mead, Powell, COBYLA and trust-constr too, on
  Python 3.9 to 3.12, and under `sys.settrace` and cProfile: bit for bit.
- `step` is a token of the step (`final`, `tell`), not the open problem the plan's section 3.3
  names: the open problem is the loop's own `pb`.
- Leaving early: `break`, an error or an interrupt in the body, `close()`, or the iterator dropped
  throws GreenletExit at the paused step. The problem unwinds as for an error (quietly: no error
  logged), puts back what it changed and closes with no answer; at a prompt it says `left`, and it
  can be run again. Loops paused inside its step are left first, innermost first (found through
  `graph.open_problems` and each stepped root's weak reference to its loop). The paused step keeps
  no reference to its loop: it did in the first version, so a `break` could not drop the loop and
  the problem stayed open (`_step` takes a flag now). 50 abandoned loops leave nothing open and say
  nothing.
- Only the innermost open problem is stepped: `next()` on a loop while a problem opened in its
  step is still open raises `IllegalArgument`, and the loop stays usable (closed, or stepped once
  the inner one closes). `zip()` over two loops raises for that reason.
- A problem stepped in the block of its own `with` steps its points there, as a call there runs
  them.
- The answer's step runs once, at the answer that is kept. Before, a solve made again from its
  answer (unsettled, or a read-ahead found after a failure) ran its step code and children at the
  discarded answer too, and the second solve started from what they kept. `apply_answer` is folded
  into `solve_min` for that.
- An output time whose step changes a field (step code, a child that keeps, the loop body) restarts
  the transient's stepper from the state the step leaves; the stepper's later output times are
  dropped. The change is read off the step's change log by value: a child that puts back what it
  changed does not restart the march. A switch of q from 1 to 0 at t = 0.5: h(1) =
  (1 - e^-0.5) e^-0.5 to 1.3e-15; with the stepper left running (the tree before I2, the switch by
  step code) 1.2e-3 off.
- greenlet is a core dependency (`pyproject.toml`, `requirements.txt`, CLAUDE.md); 3.2.4 is in the
  four test environments (venv39 has no SSL: its wheel was fetched with the eng env's pip and
  installed offline).


**The I1 + I2 review, 2026-12-05** (two critics on `frozen/i2`, workflow wf_75dfb9e1-c9e:
`critics/i2-a` behavior, 12 scripts; `critics/i2-b` claims and code, 10 scripts; 36 findings, 20
after merging the two; each fixed with a test first, `test_steps.TestStepReview` and
`test_iterate.TestReview`, or documented as below).
- Leaving a loop. A loop is left when nothing holds it any more, as a generator is closed. Kept by a
  variable, or by the frame of a kept error (a comprehension's or a generator expression's, a
  function's that was given the loop; IPython keeps the last error), it stays at its step, and a
  problem run meanwhile runs inside that step, on its state: wrong numbers that look right. Python
  says nothing when such a loop is abandoned, and closing it on a guess would break stepping by
  hand (a notebook that steps a loop cell by cell is the same shape). So the engine says it: a
  problem that opens inside a paused loop's step from code that is not that loop's warns once per
  pause, naming the problem and `loop.close()` (the loop records the frame that asked for the step,
  by id and code object). The refusal raised by `next()` no longer keeps the loop it refuses (its
  frame dropped the loop before raising).
- A loop dropped while a problem opened in its step is running (a garbage collection inside that
  problem), or dropped in another thread, was left there and then: the first closed the running
  problem under it (one row of three, fields not put back, a solve reporting failure), the second
  raised greenlet's ValueError and left the problem open until greenlet killed the runner at a
  random later switch. Now such a loop is kept on its problem's root and left once that problem is
  the innermost open one again, in its thread: when the problems inside it close, when a context
  opens, or when a loop asks for a step.
- A loop whose problem a problem around it closed (a block left while the loop was paused) wrote to
  the system when it was dropped later (its refresh ran with nothing open to log it, booking a post
  procedure again): a context whose problem is no longer open puts nothing back, and a loop left
  says nothing about logs a problem around it closed. Asking it for a step says its problem was
  closed by a problem around it.
- Refused now, each by `IllegalArgument`: a second loop over a problem a loop steps (it took the
  first loop's place, and the first skipped its remaining steps); calling a problem at its own step
  (the paused point lost its row); a verb on a problem whose points run (from a loop body it
  attached a child at every step: 0, 1, 2, 3 copies); `next()` while a block opened at the step is
  still open (only problems were checked: the step closed under the block and undid its write);
  `next()` from the problem's own step code or from another thread (greenlet's ValueError before).
  A problem built at a step and never run says to call it (it said to attach it). A `StopIteration`
  raised inside the problem ends the loop with a `RuntimeError` (the loop ended quietly, as if
  done, with everything put back). A loop left early in its problem's own `with` says `left`.
- Found in I1's step point, fixed: a solve with no unknown of its own (all left to a problem around
  it) ran no step, so its step code, children and a loop body never ran (an outer solve reading
  what they compute reported success at its start): it evaluates now, with one final step. The
  start read ran the step at a start outside the unknowns' bounds (step code computing a square
  root raised; scipy clips the start): the start is within the bounds, as the optimizer takes it.
  A step's writes reached the signals they feed but not the pre procedures (a row held y = 2q of
  the old q): one pass of signals and procedures runs after a step that wrote (not counted as a
  pass, so the step's children stay the case's latest). A component put in a slot at an output
  time was never marched (the restart read the old layout): the march recompiles and marches what
  is held.
- `Yobj` of a problem named with nothing to solve for, when the loop did not tell at the answer:
  what the solver minimized there (`{"told": ans.fun}`), not the feasibility placeholder.
- Documented, not changed: a field written at an output time restarts the stepper whether or not
  the rates read it (measured below); a value only recorded belongs to the post phase.
- Corrected in the documents: the SLSQP and differential-evolution answers (the ledger quoted the
  second as the first), 24 candidates and the answer, the error with the stepper left running
  (1.2e-3, not 1e-2), the board numbers' units, the GUIDE's loop example (dt), the names that the
  stepped form excuses, the block form of a vars-only problem, a call in a stepped block's body
  (refused now), and `step` is a token, not the open problem the plan names.
- Measured after the fixes (`critics/i2-a/a06_march_cost.py` on the fixed tree, 10 s march of
  h' = q - h): plain 1.05 s at dt 0.001 (0.42 s at dt 0.01); step code that only reads 1.08 s
  (0.42 s); step code or a loop body that writes a field at every output time 5.8 s (0.65 s): each
  such step restarts the stepper. The critics' scripts, rerun on the fixed tree: every finding
  above passes; what still fails is by design: loops kept by a kept error (A), "A was collected
  during B" (the dropped loop now waits until B closes), a problem left in its own thread (not the
  dropping one), the restart cost, a vars-only problem stepped in its own `with`, and checks that
  call what is refused now.


**I3, 2026-12-05: expressions** (the 12-04 plan's I3, Kevin's item 1 of 12-04: "a pluggable
strategy ... in our problem definition strings, ie RSS(p1,p2,p3+p4,config.y)"; tests first:
`test_expressions.py`).
- `engforge/expressions.py`: an expression is parsed with Python's `ast` against a fixed grammar
  (numbers; paths; `+ - * / **`, unary `-`; comparisons, `& | ~`; a mask in brackets; calls of
  registered functions with keyword options given as numbers) and never run by Python. A string
  that is one path (`cells.0.T` too) is a path, as before.
- The functions are registered by what they reduce (`function(name, over=)`): over the values
  given, SUM MEAN RSS SS MAX MIN; over a child's rows, INT (trapezoids over time) LAST FIRST PEAK
  RMS AVG; value by value, ABS SQRT EXP LOG. Today's two ways of combining a problem's declarations
  are registered strategies, looked up by name in the evaluator: WSUM (several objectives: their
  weighted sum, a maximized one counted negative) and SS (equations with no objective: 1 + r² each).
  Their arithmetic is the one they replace: the timing problems give the same answers and
  evaluation counts.
- A path names a field or property of the problem's system (in a declaration, of the object that
  declares it). A child's value, `runs.quality`, is what the problems named `runs` recorded (laid
  out with `pb.<verb>(..., name="runs")`, several sharing the name, or given by the step code
  `runs`): read from their rows at each step (the case's latest pass), the end value of each case,
  or each case's rows inside a row function. A mask selects rows inside a row function and cases
  outside one. An objective or an equation is one number: a child's values not reduced are one
  only for one case; otherwise the error names the functions that reduce them.
- Where: `obj=` and `zeros=` at the call (several in one string split at the commas outside
  brackets: `parse_default` uses `split_top`), and the strings of `Solver.objective`, `con_eq`,
  `con_ineq` (paths of the declaring object; the class schema lists each path of an expression, so
  the build-time validation sees them; the XDSM draws an expression's edges from the components it
  reads since the verification round below: before, from the declaring object).
- Checked: the grammar and the functions when a problem is built (a declaration's where it is
  declared); the system's paths when the problem is built (a declaration's when its object is
  built); the children named when the points start, before any step (a block attaches them after
  the build), and the value read of a child laid out is a field or property of its system or a
  transient's time. A child named like a value of its system is refused when attached. (The plan's
  section 4b said "a recorded value of the child's system": what is checked before a step is that
  its system has the field or property; whether the child records it is found when it is read.)
- Measured (`test_expressions`, 24 tests, 36 after the verification round;
  `scratchpad/s9/probe_values.py`): `SUM(runs.quality)`
  over two laid-out simulates gives the same kp bit for bit as a loop that tells the hand-written
  sum (kp = 3.2912037098086855); the step code `runs` giving the same simulates gives it too: the
  loop, the `with` and the embedded form of one problem give the same answer bit for bit (the I2
  row's measure, whose `with` form needed I3). The plan's measure on control_gains' model
  (kp 1.918366 against the reference 1.918364) is replaced by this test on the Lag model and by
  control_gains' own global-gains test (ready below);
  `INT(runs.dJ[runs.time >= 0.45])` equals `numpy.trapz` over the masked rows (0.04620327256252268
  both); RSS of four paths and a slot's field is least at x = 15/8.5 (1.764707 for 1.7647059).
- Board, with the ready examples spelled with expressions (`SUM(runs.control_quality)`,
  `ten.late_miss` / `five.early_miss`, `SUM(sites.score)`, `march.err`, `SUM(draws.y)`):
  system_id ready (k 4.0e-4 relative, c 9.2e-4 absolute, 1.5e-3 relative; 33 s), stochastic
  ready, kitchen ready at 1e-8
  (room 3.4e-9 relative, k 1.4e-9: the equations go to the solver as constraints, so the nested
  solves hold them to a root; the plan expected C2 for this), control_gains' global gains and
  schedule ready (148 s and 67 s). Not ready: multipoint, the optimizer stops 8.1e-8 from d for
  three sites and up to 7.4e-7 for one (the test holds 1e-8); control_gains' kp-global /
  ki-scheduled search, which runs three nested solves at every candidate: it failed its test after
  42 minutes (measured before the review's fixes), so it keeps its expected-failure marker and runs
  only with ENGFORGE_SLOW=1 (`_ready.SLOW`); the board says a test it did not run is not run, and
  counts the module partly ready. Why it fails (`scratchpad/s11/kpki_diag.out`, 2217 s): kp
  6.056568 against the reference's 6.069690, the total 1.04e-6 above the optimum where the test
  holds 1e-6, and every ki optimal at that kp to 1e-15 .. 1.4e-10: the outer search's accuracy
  through the nested solves, which lifting the inner solves into the outer one (C2) addresses.
- Not built, in the idea ledger: a path that fans out through a collection (`SUM(legs.w)`), a bare
  child name as its objective, the sample functions (E STD VAR CVAR QUANTILE WMEAN), NORM, LSE, the
  vector strategies (PARETO LEX EPS CHEB) and a strategy chosen on the verb, expressions in signal
  sources, children's values in declarations, a member's number inside an expression.


**I4 redirect, 2026-12-09 (Kevin):** define a *points iteration language*, do not develop it; make
sure the interface and problem assembly can support it. Answering the two I4 interface questions he
chose `points=` as the primary spelling (merge the legacy input syntax best-effort, warn when
legacy keys are present) and `choose=` for a discrete choice. He asked for the lay of the land, not
a build: *verbs control, iterators provide "next"*; the language lives at problem assembly, before
the verb runs; placement decides schedule (outer) vs group (child); the one assembly decision is
**yielded point (iterator) vs optimized choice (verb)**. The language — `outer` / `inner` /
`filter` / `map`, grouped iteration (the N² lever), `sub_search`, `points=`, `choose=` — is defined
in `docs/IDEAS.md` §10, with `#TODO` in the code where the later integration plugs in
(`inputs.expand_point_factors`, `Problem._points` / `_run_points` / `__init__`) and `#FIXME` where
the migration changes code (the collection's stored `wide=False` mode → the problem input `iter=` /
`iterfilter=`, in `solveable` and `component_collections`). Nothing here is developed.


**The I3 verification round, 2026-12-05** (two critics on `frozen/i3`, workflow wf_f15907db-459:
`critics/i3-a` behavior, 12 scripts; `critics/i3-b` claims and code, 10 scripts; 27 findings, 21
after merging the two; each fixed with a test first, `test_expressions.TestReviewOfI3`,
`test_steps.TestStepReviewOfI3` and `test_iterate.TestReviewOfI3`, or documented as below).
- Row functions under a mask with a gap (INT, AVG, RMS) integrated across the gap: they integrate
  and average over runs of adjacent kept rows (`Trace.kept`, `Trace.runs`). Children sharing a name
  with one untimed case made every case untimed (a simulate's AVG became a mean of its rows): each
  case keeps its own times. Two children's rows were combined by position, only their counts
  compared: they combine only when they are the same rows (as many, at the same times, the same
  ones kept).
- Arithmetic: `**` of a negative system value gave a complex number (Python's float power) that a
  solve was handed: every value is numpy's (NaN; a division by zero is inf). Reductions of nothing:
  MEAN gave NaN while MAX and MIN raised, and SUM over a case with no row gave NaN: MEAN, MAX and
  MIN of no value raise, SUM, SS and RSS give 0, and a case with no row has no end value.
- Options were refused when negative and accepted when strings, and an each-function's TypeError
  escaped: options are numbers, negative ones too; a string is refused when read; every function's
  error is an ExpressionError, as is `parse` of what is not a string; a member's number inside an
  expression says how to name the member. A function removed from `FUNCTIONS` stayed usable through
  parse's cache: the registry clears the cache on any change (an `Expression` already read keeps the
  functions it was read with).
- The loop body saw what step code wrote without what it feeds (the pass after a step ran after
  the body): the step settles before the body and again after it. That pass ran whenever anything
  was written, a child's put-back writes too (2.50 runs of the pre procedure per evaluation for
  1.44 without): it runs when a field is left changed, by value (1.44 now), and a problem a pre
  procedure runs in it is no longer booked a second time among the case's children.
- A pre procedure that put a component in a slot during a march (high): the old component kept
  being integrated and the new one never was. Refused now (`IllegalArgument`, naming step code):
  procedures and signals run at every rate evaluation, between output times; what is held changes
  at an output time, from step code, where the march goes on with what is held.
- Problems that step code gives on a system the problem does not hold were not the case's
  children, so no name read them: they are. A component's step code gave children named
  `inner.runs` that no expression could name: `inner.runs.y` reads them. The check made when the
  points start refused a value the child reads through the component it puts in its slot
  (`ev.spot.extra`): such a value is checked when it is read.
- Loops: a `close()` refused in another thread marked the loop ended, and its remaining steps were
  lost: the refusal changes nothing. `close()`, or a drop, inside a raw block opened at the loop's
  step closed the problem under the block, whose later writes stayed: `close()` is refused there,
  and a drop waits until the block closes (`_leave_dropped` runs at every context's exit). A loop
  wrapped by a generator or an iterator class (a progress bar) warned at every step: the code that
  steps it is found past such frames. A dropped loop left later puts back what was written on its
  objects meanwhile (its problem was open): it says so when it is left.
- `Xstart` reported the start before it was moved into the bounds: it reports the start read. The
  XDSM drew an expression objective's edge from the declaring object: it draws one from each
  component the expression reads, for both sides of an equation too.
- Documents: system_id's c error (9.2e-4 absolute, 1.5e-3 relative), the deviations from the
  plan's section 4b check and its kp measure, CLAUDE.md (a declaration reads its object's paths,
  children are named at the call), the GUIDE's mask example (the rows at t >= 2: from exactly
  t = 2 only when a row is there), the test count.
- Documented, not changed: a loop kept by the error of a comprehension in the function that opens
  the problem (Python 3.12 runs comprehensions in their function's frame), or of a generator
  expression that stepped the loop, is not warned of (the wrapper fix takes a generator's consumer
  as the loop's code); children that put a component in their system's slot and back at every
  step make the parent rebuild its references at every evaluation (13 rebuilds in 11 evaluations,
  against 1 without: the structure counter moves with the put-back); masks compare the recorded
  float times (0.7000000000000001 > 0.7).
- The critics' scripts, rerun on the fixed tree (copies in `scratchpad/s13/critics_r3`, adjusted
  where they called what is gone, `parse.cache_clear`, or what is refused now): every finding
  above passes, on Python 3.9 and 3.12 too for the two the claims critic reran there. What still
  fails is by design: the gap rule (the hand references bridge the gap), the march swap refused, a
  NaN objective for `p1 ** 1.5` at a negative p1 (numpy's), the dropped loop putting back a later
  write (said now), the generator expression's kept error, the rebuild count; and two checks whose
  references are off: an AVG over a kept span taken as 0.4 where the time 0.7000000000000001 makes
  it 0.5, and an `Expression` held across a new registration expected to call the new function.

# PART XII — The final integration: the problem map, units and the time axis (2026-12-10 to 12-12)

After the ready board reached 11 of 11 (Part XI.10), Kevin opened the last step of 1.0 (2026-12-10):
build the advisory problem map ("the most important item, last opportunity for this release") and
units, designed together with the axis object and the state-space split ("this has to all be
considered at once"). The design was written once, attacked by two critics, answered by Kevin's
calls of 12-11, and built phase by phase: A surface → S state-space split → G dynamics → B units →
C observation → D inspection and the map → E responses and the card → F audit and profile → H.

## XII.1 Kevin's calls (12-10, 12-11)

- The map is fully built; units are fully built (a built-in algebra, no pint); frames and the
  coordinate `dim=` are a seam. **Time only for 1.0**: `Dim`, `Time`, scalar march axes and
  integrators that carry their axis; spatial axes and `dim=` on a field or a property wait for
  frames ("a property rarely returns x in global coordinates").
- Mapping: "focus on strong core mapping, but solve failing edge cases with decorators where
  possible, alert otherwise; we can accept some edge-case failures for now but we must have reason":
  best effort with high confidence, `reads=` / `writes=` as the manual gap-fillers, every function
  the map cannot follow alerted with its reason.
- State-space split now: `time` and `simulate` in the core, `DynamicsMixin` opt-in, `GlobalDynamics`
  removed. Any axis carries integrators, one per march. numpy 2 later. Downstream repos are
  evidence, each with a migration plan (`MIGRATION_1.0.md`), not constraints.

## XII.2 The rules that make a map safe

attempt1's scanner died not of low coverage but because its map was authoritative while silently
wrong (68 of 254 shapes). The map returns under four rules:

1. Nothing inferred, observed or assumed drives a solve. Only a declaration can.
2. Covered means a short list of shapes the reader knows, each function judged alone; the rest is
   flagged with a reason, never guessed.
3. Everything stated or read from source is checked against what runs: writes at the hook, property
   reads by marks, a getter's stated reads by nudging (the card).
4. A statement does not narrow the pessimistic view until it is confirmed in the run at hand.

## XII.3 What was built

- **Surface and dynamics**: `field(units=)`, `system_property(units=, reads=)`, the cache
  decorators' `reads=`, `Solver.procedure(reads=, writes=)`; `Dim.define_axis`, `Time` as the time
  axis (`Time.integrate` unchanged at its 46 sites); the state-space split; `simulate(integrator=)`
  over scipy's steppers; a cached getter reading the clock recomputed when the clock moves (the
  reproduced stale read); one axis per march.
- **Units**: `engforge/units.py`; checks on declared couplings where both ends declare a unit
  (signals, single-path equations, `[state] = [rate]·[axis]`); `Result.units`.
- **Observation** (`engforge/observation.py`): marks pushed where code runs and removed by identity
  (greenlet-safe): procedures, step code, signals, getters, the loop body, and the engine's writes
  (solver, integrator, point, lift, child, record); put-backs excluded. The two write hooks record
  every field write, same-value ones included; the property descriptors' reads are swapped for
  marking ones while observing, frame for frame what a plain read uses. `observe=True` on every verb
  → `Result.observation`, `Result.map`, `Result.profile`.
- **Inspection** (`engforge/inspection.py`): a conservative taint analysis over `ast`. Every value
  taken from the object is followed through every binding to its uses; anything not understood is
  flagged (`alias`, `iteration`, `computed`, `escape`, `slot-call`, `unknown-call`, `closure`,
  `super`, `in-place`, `no-source`), alerted once per class with the decorator that resolves it.
  Callees are resolved through the function's globals; call cycles fold per strongly connected part.
- **The map**: the class layer of `graph.G` holds declared, stated and inspected facts;
  `graph.map(root, problem=None, stance=...)` derives the networkx map of a root with its sources,
  the pessimistic stance's assumed edges going through two hub nodes so it stays linear.
- **Responses and the card** (`engforge/card.py`): `Problem.jacobian` on an evaluation of its own;
  `Problem.card` with degrees of freedom, structural rank, blocks in order, the colors the response
  pattern needs, loops, writers, function statuses, statement checks and findings.
- **Audit and profile** (`engforge/audit.py`, `engforge/profiling.py`): `ENGFORGE_CACHE_AUDIT=1`;
  the profile's replay of every getter call under the engine's rule and the map's two stances.

## XII.4 What was measured

- Inertness: with nothing asked for, the full suite, the ready board and the timing problems give the
  same answers on Python 3.9–3.12 (and 9 ready examples bit-identical plain, premapped and observed);
  a field write costs about 15 ns more (one module flag), a property read nothing.
- Inspection covers 73 % of 560 getter and procedure definitions across the tests, examples, econ and
  thermo (examples 88 %, thermo 79 %, econ 50 %: its cost tree walk and thermo's CoolProp state are
  genuine flags).
- The full suite run with the cache audit on found no stale cache.

## XII.5 Reviews

Each phase was attacked on a frozen copy by two bounded critics; every finding was fixed with a test
or documented. The rounds that changed the design:

- Phase C (observation): engine bookkeeping reads recorded as the model's; writer nodes of two solve
  levels merged; the map built on foreign objects mutating the graph; a child's lift written outside
  its own observation; and the one high finding: the marking read added a frame per level, so a deep
  getter chain failed earlier observed than plain. Fixed to exact depth parity (p497 / p497 plain
  and observed; cached p331 / p331).
- Phase D (the map): 24 of 45 adversarial shapes came back covered with wrong facts (an `or`-alias,
  subclass-only names past a base-typed slot, in-place changes through nested items and aliases,
  class state, typed-float item stores) — the reader was rewritten as the taint analysis above, and
  all 45 shapes are now right (`test_inspection_shapes`). The pessimistic stance's quadratic edges
  (155,360 at 160 members) became linear (1,609).
- The deep-nesting case left by the C2-lift review (Part XI.10) was not an engine bug: a child that
  reverts leaves only its `Result`, so a grandchild's input is gone before its parent reads (every
  middle child ran at the input's default, which equalled the first condition). Keeping the child, or
  reading its value by name, is right (`test_steps.TestChildConditions`, GUIDE).
