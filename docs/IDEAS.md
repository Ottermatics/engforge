# engforge ideas ledger

What is in engforge 1.0, what is designed for later and what was dropped, with the reason and the
measurement behind each. Written 2026-12-02 from the 1.0 planning sessions. Numbers marked *measured*
were run on the 1.0 branch before the core rework, on Python 3.11.

The 1.0 core rework is referred to by phase:

| phase | what it does |
|---|---|
| P1 | a problem logs the fields it changes and undoes exactly those; one change hook |
| P2 | declarations are built once per problem and follow slot swaps |
| P3 | one evaluation per distinct x; the recorded row is the answer |
| P4 | the verbs `eval` / `solve` / `search` / `simulate` with `revert` and `carry`; procedure modes |
| P5 | removals and documentation |
| P6 | XDSM file export |

Sections 1 to 9 define the topics. Section 10 is the ledger: what landed, what is in the core, what is
shelved and what would bring it back, and what was dropped.

## 1. Recaching: interaction sites, exceptions, options

**Writes.** One place sees every field write with its old and new value: the attrs hook
`property_changed` (`engforge/configuration.py:168`). `Ref.set_value`, signals and the solver all
write through it. attrs does not run it during `__init__` (measured). Three other write sites exist:
collection membership (`engforge/component_collections.py:75,216`), the clock
(`Scope.set_time`, `engforge/problem/scope.py`), and an explicit `mark_changed()` for state kept outside fields.

**Reads.** Nothing sees a read. A field read is a dict lookup (20 ns measured), and a getter body is
arbitrary Python. Reads can only be learned by inspecting getter bytecode, by nudging inputs and
watching outputs, or by tracing one evaluation. So yes for writes, and after P1 the callback is
exact. No for reads: inspection covers the simple shapes and was wrong on 68 of 254 adversarial ones
when we tried to make it complete.

**What is cached today**

| cache | where | valid while |
|---|---|---|
| `@system_property(cache=True)` (the 2026-12-16 surface; before it `cached_system_property` and `solver_cached`) | on the graph by object (`graph._kept`), read by `system_property.__get__` | no address its row reaches has been written (registered when computed: `engforge.access`, 2026-12-17); a value that reads the clock, at the time it was computed. Before 12-17: nothing its object reached had been written (`graph.version`) |
| a value computed once per object: `functools.cached_property` (before 12-16 `instance_cached`) | the class | forever (never invalidated) |
| component and ref tables `_prv_*` | `engforge/solveable.py:136-192,566-615` | until asked with `recache=True` |
| the problem's refs, constraints, procedures | a run's `plan` (`engforge/problem/compiled.py`) | built when a run opens and when the structure changes |
| refs inside declarations | `engforge/attr_signals.py:31`, `engforge/attr_solver.py:61` | forever |
| dynamics matrices | `engforge/dynamics.py:228-275` | the session flag |
| row de-duplication | removed 2026-12-16: every `save_data` records a row | — |
| model-level, hand-rolled | thermo `fluid_material.py:103` (CoolProp state), structures `quad_info` | their own rule |

**Exceptions: where the write site does not tell the truth**

| exception | status after the 1.0 core |
|---|---|
| In-place change of a field's value (`self.a[0] = 1`, `self.items.append(x)`) | not seen, and not undone either: the log holds the old object, which is the changed one (today's snapshots have the same hole). The designed answer is item broadcast (section 3); plain arrays become read-only (section 5) so the write raises. |
| Attributes that are not fields (`self._costs = ...`, a bare annotation without `field()`) | not seen; call `mark_changed()` |
| `object.__setattr__`, `__dict__` writes | not seen, by definition |
| `Options(...)` fields | fixed in P1 |
| Components attached after construction, collection members | fixed in P1 |
| A `System` held in a slot has no `parent` | tokens still stop there; the engine's own checks use the global counter, so rows and compiles are right. Documented. |
| Collection mutators other than `__setitem__` / `append` | caught once per point in P2 |
| Declarations bound to a swapped-out component | fixed in P2 |
| Dynamics flag cleared by an unrelated write | fixed in P1 |
| A cached getter that reads outside its own subtree: `self.parent`, a back-reference, the clock, an external solver's results | since 2026-12-17 the getter's row decides: a component held in a typed field is followed, the clock is kept with the value, and anything the rule cannot follow (a back-reference that is no field, an external solver's state) cannot be cached without `reads=` (an error at its first read). Real cases: structures `Beam.von_mises_stress_l` reads `self.structure.frame`; the rates of a state-space component (once `cache_dXdt`) are kept by the run that reads them, while nothing is written and the clock stands. |
| Stochastic properties | always recomputed, by design |

**Options, with the recommendation**

| | option | evidence | verdict |
|---|---|---|---|
| R1 | Build declarations once, rebuild on a structure change | 1.9–3.0× measured | P2 |
| R2 | Remember evaluations by x within one solve | 26 calls → 6 evaluations | P3 |
| R3 | Keep per-instance tokens, with the write site made sound | the fixes above | P1 |
| R4 | Audit switch (`ENGFORGE_CACHE_AUDIT=1`): every cache hit also recomputes and compares, raises on a mismatch naming the property, counts hits and misses | about 40 lines; turns every exception above into a test failure | first after the core |
| R5 | Key each cached getter on exactly the objects it reads, from bytecode inspection, accepting only a whitelist of simple shapes; everything else stays on R3 | removes 35–52% of property evaluations in the earlier prototype, but wall clock was 0.74–1.03× because getters cost 0.06–0.12 µs; it pays above about 1 µs per getter | **built 2026-12-17** from the source (`engforge.access`, a default-deny rule), not bytecode; a getter outside the rule cannot be cached (decision 5), so R3 is gone. Measured: a hit 365 ns (was 673 outside a problem, 945 in one), a recompute after a write it reads 4.2 µs (was 2.8) |
| R6 | Push dirtiness through a full dependency graph | needs complete read and write maps | shelved behind R5 |
| R7 | Trace reads at run time | exact for one path, unsound across a branch unless re-traced on every recompute | shelved |

What each getter, procedure and declaration reads and writes is its access row
(`engforge.access`); mapping mode (`engforge.mapping()`) checks the rows against what each one read
and wrote, counted, and nudging an unknown shows which outputs respond. The problem card (section
4; built 2026-12-12, removed 2026-12-16) printed the observed map that came before the rows.

## 2. Ref addresses and the problem's state vector

**Today.** A ref's address is a path resolved to `(object, field)`. The engine finds refs by name on
every evaluation: it builds a `{name: value}` dict from x (`engforge/solver_utils.py:61,198`), then
copies two ref dicts and builds a key set to write it (then `engforge/problem_context.py:2555`,
`engforge/system_reference.py:28`). Measured on the Spool (17 refs in the tree): writing a 2-unknown
x by name costs 6 µs more than writing it by position, and that part grows with the tree.

**The design.** A ref has an *address*: where its value lives. A problem's *state vector* is an
ordered list of addresses, resolved once when the problem is built: its unknowns, its integrator
states, later its recorded columns. `gather()` returns the vector and `scatter(x)` writes it, by
position. The engine works on the vector; only the addresses know where the values are. To move the
state you change the address.

| address | the value lives in | status |
|---|---|---|
| field | `object.name` (today's path key) | today |
| dict item, function | a dict entry, a callable | today (`engforge/system_reference.py:162-242`) |
| item | a position in a container that a field holds, `object.name[i]` (array position on a key) | designed. The write has to be seen, so it needs read-only arrays (section 5) or item broadcast (section 3). It gives array unknowns. |
| cell | a row and column of a 2-D array the problem holds | designed |

**A problem-held array.** With cell addresses the problem owns a table whose columns are its state
vector and whose rows are states: the current one, trial points, sweep points, the perturbations of a
Jacobian, the recorded rows. Holding alternates is free.

**The one limit.** Model getters read `self.x` from the object (20 ns). Turning fields into views of
an outside array costs 123–198 ns on every read (measured). So an alternate state is *evaluated* by
putting it on the objects: one row with `scatter`, or all rows at once as columns. The second was
measured on the Spool: 1,000 points in 0.22 ms against 51 ms one at a time, equal to 2e-16, and a
getter that is not elementwise fails loudly (`math.sqrt`, an `if` on a value, Python `max`). The
objects stay the only authority while the model runs, so there is no second representation to keep in
step.

**In the 1.0 core (P3):** `Layout` is the state vector with positional `gather` and `scatter`, and
`Ref` gets a write accessor beside its read accessor plus an `address` identity. Two places compare
ref identities (`engforge/solveable.py:746,776`) and constraint labels use `ref.comp`
(`compiled.sys_solver_constraints`, `engforge/problem/compiled.py`); with those on `address`, a new kind is a pair of
accessors and an identity. Item and cell addresses are not built.

## 3. Item broadcast for container fields (designed, not built)

**The gap.** The hook sees `obj.items = value`. It does not see `obj.items.append(x)`,
`obj.table[k] = v` or `obj.u[3] = 1.0`. Such a change moves no token and a revert cannot undo it.

**The interface.** A container that a field holds implements `ItemBroadcast`:
- It has one owner, `(object, field)`. The owner binds it at construction, on assignment, and after
  a copy or an unpickle. A container already bound to another owner is copied first. The binding
  itself is never copied or pickled.
- Before its first in-place change inside a problem, it gives the problem's log a copy of its
  contents.
- After every change it calls the same sink as a field write, with the key that changed (tokens and
  counters; the structure counter when its items are components).
- Restore puts the contents back in place and puts the container back on the field.
- Only the container the field holds reports. A list inside a list is not tracked.

**Implementers.** `BroadcastList`, `BroadcastDict`, `BroadcastArray` (an ndarray subclass).
`ComponentDict` and `ComponentIterator` do this today for membership through `__setitem__` and
`append` only; they become the first two full implementers.

**Prototype and an attack on it, measured:**
- A list and an array changed in place are logged once per problem and undone exactly, including
  writes through a view of the array.
- The attack changed the design in three places. Restore must also put the container back: an
  in-place change followed by assigning a new container left the new one on the field. A copy of an
  array must not report, only a view: with every derived array reporting, six of ten operations were
  wrong (`copy`, `astype`, fancy indexing, `np.sort`, `flatten`, `u * 2`); with views only, none.
  And the binding must be dropped on copy: a deep copy rebuilds a list through `append`, which fired
  on a half-built owner, and a copied or pickled array comes back unbound.
- Lists and dicts can be made airtight, but only by wrapping every mutator: a dict subclass does not
  route `update`, `setdefault` or `|=` through `__setitem__`.
- An array cannot be made airtight. Seen: index assignment, in-place operators, `out=`, writes
  through its views. Closable with overrides: `fill`, `sort`, `put`, `partition`, `np.put`,
  `np.place`, `np.putmask`, `np.copyto`. Never seen: `.flat`, a plain `np.asarray(u)` view, the
  buffer protocol, compiled code.
- Cost: an element write is 0.9 µs (1.3 µs inside a problem) against 0.08 µs. A numpy call on the
  array inside a getter costs about 2 µs more (`u * 2`: 3.5 against 1.5 µs; a slice: 1.4 against
  0.2 µs).

**How it fits.**
- It is opt-in by type: `u: BroadcastArray = field(...)`. A plain `np.ndarray` field gets the
  read-only copy of section 5, which is airtight and costs nothing. That stays the default for arrays.
- An item address (section 2) writes through the container, so the write is seen and undone.

**In the 1.0 core:** nothing is built. P1 keeps the logging and token code in one function so a
container can call it.

## 4. XDSM export (P6), and the introspection that is shelved

**It is a file-format export.** XDSM is a diagram of a problem. XDSMjs renders a JSON file
(`nodes`, `edges`, `workflow`, `optpb`) in a browser, and pyXDSM writes TikZ. P6 is one function,
`system.xdsm(path, combos=...)`, that writes that JSON from the built problem. It reads declarations
only and does not run the model. The JSON is plain text, so it can be read and diffed and a test can pin
it.

| engforge | XDSM |
|---|---|
| `solve` / `search` with an objective | node `optimization` |
| `solve` with equations only; `simulate` | node `mda` |
| a verb over an input list | node `doe` around it |
| each component that owns an unknown, an equation, a limit, an objective or a signal end | node `function` |
| each selected procedure | node `function` |
| an unknown | edge driver → its owner |
| a signal | edge source owner → target owner, named by the target field |
| an equation, limit or objective | edge its owner → driver |
| the engine's order: driver, components, procedures, loop | `workflow` |
| unknowns with bounds, equations, limits, objective, unknowns minus equations | `optpb` text |

**What a declared-only diagram lacks.** What a getter reads and what a procedure writes are not
declared. So there is no edge from a component into the equations that read it, and a verb started
inside a procedure is not expanded. The access rows give those edges (`map=True`); the verb stays
unexpanded.

**Built in the final integration (2026-12-12):** the map (`graph.map`), observed runs,
`System.jacobian()` and `xdsm(map=)` (see the GUIDE, "The access map" and "Responses"; the design
in ENGFORGE_1.0.md, Part XII). The problem card built with them was removed on 2026-12-16, and the
map, observed runs and the source inspection on 2026-12-17 (section 11, D): the access rows replace
them, and `xdsm(map=True)` draws the rows. The prototype that preceded them:

**The problem card (built, then removed).** One observed evaluation gives which fields each signal
and procedure wrote, which equation responds to which unknown, the degrees of freedom, the structural
rank and the smallest dependent blocks. From that: findings in plain sentences (an unknown nothing
responds to, an equation no unknown moves, two writers of one field, an unknown a signal overwrites,
propagation that needs a second pass), the missing XDSM edges, and a `System.jacobian()` service. A
prototype of the response pattern on `examples/design_offdesign.py` (the patterns and the degrees of
freedom are measured; the block counts are read off the patterns):

```
Spool  combos='design'              DOF 0   two 1×1 blocks
                 turb.A_t  turb.S_t
   r_flow           x         .
   r_shaft          .         x
Spool  combos='offdesign'           DOF 0   one 2×2 block
                 comp.N    comp.W
   r_flow           x         x
   r_shaft          x         x
Spool  combos='design,offdesign'    DOF +2  (4 unknowns, 2 equations: the case SLSQP reports as success)
```

## 5. Arrays and gradients

**Today, measured.** An ndarray field constructs, is a settable ref, and lands in rows as an object.
An in-place write is invisible. `run(u=np.ones(3))` raises. `declare_var` on an array is accepted and
scipy then raises `'x0' must only have one dimension`. `@system_property -> np.ndarray` is refused at
class creation. `Time.integrate` refuses an array. Under the class-level hook, attrs converters and validators do not run on assignment.

**A1. Array-safe writes:**
- Assigning to a plain array field stores a float copy marked read-only. An in-place write then
  raises; you change the array by assigning a new one. Defaults are frozen at construction. scipy
  mutates the x arrays it hands out (6 of 22 in one run), which is why the copy is needed. A field
  typed `BroadcastArray` (section 3) allows element writes instead.
- The change test is by value: identity, then shape and dtype, then elementwise.
- An ndarray given to a verb for an array field is one point; a list of arrays sweeps. An ndarray
  given for a scalar field stays a sweep, as today (`engforge/solveable.py:471`).
- Arrays never enter the scalar row. They are kept per row beside it; `Result.array(name)` stacks
  them (points × shape). `@system_property -> np.ndarray` is allowed and recorded the same way.

**A2. Array unknowns, equations and states:**
- `Solver.declare_var("u")` on an array field adds `u.size` unknowns: the state vector gives it a
  slice, through item addresses (section 2). Bounds are a scalar or an array of the same shape.
- `Solver.con_eq("r", 0)` on an array property adds `r.size` equations. scipy's SLSQP accepts a
  vector constraint with a matrix Jacobian (checked on scipy 1.13, 1.15, 1.17). The objective must be
  scalar, checked when the problem is built.
- `Time.integrate("T", "dTdt")` on arrays packs them into the integrator's state vector.
- Degrees of freedom count sizes. Small arrays get `name[i]` columns, fixed per run.

**A3. Gradients:** a `System.jacobian(of=, wrt=)` service by finite differences through the solver's
own `evaluate` (built 2026-12-12: GUIDE, "Responses"). With a problem-held array it costs one batched
pass instead of n + 1. A component supplying its own partials is in the ledger.

**A4. Operations** on array fields are plain numpy inside getters (`np.gradient`, `np.trapz`,
`A @ x`). engforge does not wrap numpy. It adds arrays as state (A1), as unknowns and residuals (A2),
derivatives of outputs with respect to them (A3), and the sparsity of array residuals (section 6).

**Extensible** means: the state vector (unknown → slice of x) and its twin for equations are the only
places that know shapes. A new kind of unknown (an array, a member vector, a control trajectory) is
one more address there.

## 6. Blocks, sparsity and coloring, JAX

- **Blocks** (the smallest dependent groups): the problem card (section 4, removed) reported them from the observed
  pattern, with degrees of freedom and structural rank. Using them to drive the solve (each block in
  order, with a root solver instead of the `1 + r²` objective) is shelved. The old BlockPlan was right
  as a diagnostic and never drove a solve.
- **Sparsity and coloring:** perturb together the unknowns that share no equation, so a Jacobian
  costs colors + 1 evaluations instead of n + 1. In the matrix attempt this cut residual evaluations
  50–100× on banded systems of 100–500 unknowns. On today's examples (n ≤ 4) it gains nothing: scipy
  made 58 calls at 16 distinct x and P3 already removes the repeats. Two cautions from a design review: a
  dense objective row cancels the coloring, so color the equations and take the objective gradient
  separately (for the `1 + r²` objective it is `2·Jᵀr`, free); and a pattern from a few points can
  miss an entry (`max(z, 0)`), so compare against a full Jacobian at every exit and re-run dense on a
  mismatch. Trigger: the first model with 8 or more unknowns and sparse coupling. OpenMDAO does the
  same for total derivatives (`declare_coloring`, pattern from repeated random evaluations).
- **Where a 10× comes from here:** P2 and P3 give 7–10× on today's problems by removing overhead.
  Coloring and batch evaluation are what give it on large ones.
- **JAX:** it needs a pure function from x to residuals. Immediate mode evaluates by writing live
  objects through a hook, signals and procedures, which JAX cannot trace; the stand-in attempt failed
  on exactly this. OpenMDAO can do it because a component declares its inputs and outputs and opts in.
  The route here is the same opt-in per component: it supplies partials for its own outputs, written
  by hand or with `jax.jacfwd` on a pure function it owns, and the engine chains them. Shelved until
  a component has an expensive gradient worth supplying.

## 7. Continuum operations (defined, not built)

A domain, fields on it, and operators.

- **Domains:** `Grid` (structured: shape and spacing or coordinates), `Mesh` (points and cells, from
  meshio / PyNite / sectionproperties), `Graph` (nodes and edges; the thermo pipe network already
  uses networkx).
- **Fields:** arrays on the points or cells, held as array fields (A1) on the component that owns the
  domain.
- **Operators**, each a function of arrays that also returns its sparse matrix, so the Jacobian
  pattern is known without probing:
  - `slope(f, axis)` and `grad(f)`: central differences inside, one-sided at the edges on a Grid;
    least squares per cell on a Mesh.
  - `div(F)`, `curl(F)` (a scalar in 2-D, a vector in 3-D), `laplacian(f)`.
  - `sub(f, region)`: the field restricted to a slice, a mask or a named boundary, with the matching
    sub-domain. ("sub" is read here as restriction to a region.)
  - `sample(f, points)`: interpolation at arbitrary points or along a line; `integrate(f, region)`.
  - `refine(domain, indicator)`: a finer Grid or an h-refined Mesh plus `transfer(f, old, new)`.
    Refinement changes array sizes, so it is a structure change and problems recompile.
  - Boundary conditions are equations: `sub(T, "left") - 300 = 0`.
- **In the system:** a PDE residual is an array equation (A2), a transient field is an array state,
  the operators' matrices feed section 6.
- **Where it lives:** a sibling toolbox on numpy and scipy, not core.
- **Why it waits:** no repo has any spatial operator today; FEA is wrapped (PyNite), and wrapping
  stays the rule for CFD and FEA. Trigger: a field that has to be solved together with the system
  (1-D or 2-D conduction, the pipe network as declared residuals).
- **Scale:** one object per cell does not reach N ≫ 1,000. The answer to "extracted state inside the
  class hierarchy" is a collection whose members are views on arrays the collection owns
  (`cells.T` is the array, `cells[i].T` reads element i). The state stays on the objects.

## 8. Units and conversion (U1–U3 built 2026-12-12; U4 defined, not built)

U1–U3 are built with exact matching and no dependency (`engforge/units.py`: SI derived units
expanded, nothing converted): the metadata, `Result.units` and `df.attrs["units"]`, and the checks
on declared couplings where both ends declare a unit, including an integrator's state against its
rate times the axis unit. A multi-path `+`/`-` expression side is not checked (its operator structure
is not known from its paths). U4 (pint conversion at the edges) remains a seam.

- **U1 metadata:** `field(default=18.0, units="m")` and `@system_property(units="Pa")`. Values stay
  plain floats in the declared unit, with no run-time cost. `engforge.field` becomes a thin wrapper
  over `attrs.field`.
- **U2 results:** `Result.units` maps each column to its unit; the CSV reporter writes a units row.
- **U3 checks when a problem is built:** a signal whose two ends declare different units is an error
  naming both paths; with pint installed, convertible units are accepted and dimensions are checked
  for integrators and equations.
- **U4 conversion at the edges** (pint, optional extra): a `Quantity` given to a verb, the
  constructor or an assignment is converted once to the field's unit, inside the hook. A signal
  between compatible units gets a factor and offset applied in `SignalInstance.apply`
  (`engforge/attr_signals.py:36`). Temperature differences need delta units. `Result.to({...})`
  converts columns.
- **Measured or known costs:** pint arithmetic is about 40× a float operation, so it never enters the
  loop. pint has no currency, so econ defines its own. Converters do not run on assignment under the
  class hook, so conversion has to live in the hook.
- **Found while surveying:** thermo uses 288, 293 and 273.15-based standard temperatures in different
  files and two standard pressures; `Pin` is commented as °C and holds Pa; pipes hard-codes 9.81.
- U1–U3 with exact-match checks need no dependency and are additive. U4 follows. Inferring units from
  getters is shelved with equation tracing.

## 9. Black-box learning (defined, not built)

- **What:** an expensive procedure (FEA, CFD, a nested solve) gets a learned stand-in. Every real run
  is recorded; a surrogate is fitted; inside the observed domain it predicts with an error estimate;
  predictions are audited against real runs on a schedule; outside the observed hull it refuses and
  runs the real thing.
- **What it maps:** the problem's unknowns and inputs → the fields the procedure wrote. Both sides
  are known exactly without any read inference: the problem knows what it varies, and the write log
  knows what the procedure wrote.
- **Uses:** gradients from the stand-in with values from the truth at accepted iterates; error
  statistics per output; a report of where the model has been evaluated.
- **Prior art:** `engforge_structures/prediction.py` (records, running statistics,
  `check_out_of_domain`, `train_compare`, `observe_and_predict`).
- **Trigger:** a procedure costing 100 ms or more inside a solve. A toolbox, not core.

## 10. Points iteration language (defined, not built)

Kevin's I4 direction (2026-12-09): define this; do not develop it. Make sure the interface and the
problem assembly can support it. The seam is marked in the code (`#TODO` where the later
integration goes, `#FIXME` where the migration changes code).

### The lay of the land (how points are assembled today)

A verb builds a `Problem` (`engforge/problem/problem.py`); the problem's points are built **eagerly**:
`drivers._points` runs `points = list(expand_point_factors(singles, groups, sequence))`
(`inputs.py`). `expand_point_factors` is the whole algebra today: plain keys **cross** (the outer
product, `itertools.product`), a comma-group `"a,b": [(1,2),(3,4)]` **zips** (an inner, joint
factor), and `sequence=[{...}]` overrides innermost. A collection that is not `wide` adds one more
cross: `drivers._run_points` wraps the point loop in `for itercomp in system._iterate_components()`
(`solveable.py`), which sets each such collection's stored `current_item` one member at a time.

Two things are worth separating, because they are what the language rests on:

- **Verbs control; iterators provide "next" (Kevin's framing).** The verb (`eval` / `solve` /
  `search` / `simulate`) is the control: it drives the solving and the step protocol at each point.
  An iterator only yields the next point. They are orthogonal, and they meet at one place: a problem
  is assembled as **verb + selection + a stream of points**, and the stream is fixed *before* the
  verb runs. So the iteration language lives at problem assembly, not inside the verbs.
- **Placement decides meaning (unchanged from the plan).** Points on the **outer** problem are a
  schedule — one problem per point. Points on a **child** are a group the parent reduces
  (`SUM(runs.quality)`). The iteration language refines *which* points, at either level.

### The language (defined)

- **`points=`** — the primary spelling: any iterable of point-dicts, consumed **lazily**. The legacy
  input syntax (plain keys, comma-groups, `sequence=`) still works; `points=` and the legacy keys
  found are **merged best-effort, with a warning** when legacy keys are present (a migration aid,
  deliberately chatty).
- **Operators over the point stream**, each a lazy transform that returns another stream, so they
  compose and nothing is materialized until the run consumes it:
  - `outer(a, b, …)` — the cartesian product (today's cross).
  - `inner(a, b, …)` — zip (today's comma-group).
  - `filter(pred)` — drop points a predicate rejects **before they run** (the main win for
    expensive problems: prune the case list, do not run and discard).
  - `map(fn)` — derive, rename or augment a point.
  - **grouped iteration** — iterate the inner options *within* a group instead of crossing whole
    groups. The N² point Kevin raised: three components each with their own option set — iterating
    *inner* (N = the options within a group) is far smaller than *groups × inner* crossed. This is
    the lever for large, expensive problems.
  - `sub_search(…)` — optimize a subgroup of the choices (a nested `search` over a slice of the
    choice space) to refine which cases are worth running. It is itself a problem a verb builds, so
    the language reuses the verb/problem machinery recursively (the tie-in with the verb/solver
    language).
- **`choose={slot: [...]}`** — a discrete choice (which member, which part) exposed as a `search`
  unknown that writes the chosen member into the slot. The low-level seam is an integer field
  searched over integers (scipy `differential_evolution`'s `integrality`, present 1.13–1.17);
  `choose=` is the friendly surface that maps the integer to the member. Kevin: "choose is a good
  solution to our problem language."

### Where the boundary sits (nesting, verbs, choices — "where it matters")

The one assembly decision the language forces is **yielded point vs optimized choice**:

- A **yielded point** is the iterator's job: the stream produces it, the verb runs it, the next
  point is independent. Exhaustive selection (`eval` over `outer`/`filter`/a generator) is this.
- An **optimized choice** is the verb's job: `choose=` / a discrete unknown is driven *by the
  solver*, inside one problem, not yielded as separate points. Heuristic selection (`search` over a
  choice) is this.

So the same selection space can be assembled two ways, and placement + this boundary decide the
cost: iterate-and-prune (cheap per case, exponential in the worst case, tamed by `filter` and
grouped iteration) versus search-the-choice (one problem, scipy drives the integer). `sub_search`
is the bridge — an iterator step that *runs a search* to decide the next points. Lifting a child's
choice into the outer solve (plan §7) is the same boundary seen from the verb side.

### The seam (confirmed, marked in code — not built)

The assembly already separates *building the points* from *running them*, so an iterator plan slots
in at `drivers._points` without touching the verbs. The markers:

- `inputs.expand_point_factors` — `#TODO`: the operators (`outer`/`inner`/`filter`/`map`,
  grouped iteration, `sub_search`) compose here; the result is a lazy stream, not a list.
- `drivers._points` — `#FIXME`: `list(expand_point_factors(...))` becomes a lazy iterator;
  `#TODO`: take `points=` / `choose=` / `iter=` / `iterfilter=` and build the iteration plan.
- `drivers._run_points` — `#TODO`: grouped iteration and `iter=` / `iterfilter=` replace the
  collection cross.
- `Problem.__init__` — `#TODO`: the assembly point where the iteration plan is taken and checked.
- `solveable.iterable_components` / `_iterate_components`, `component_collections.wide` — `#FIXME`:
  the collection's **stored** `wide=False` one-at-a-time mode migrates to the problem input
  `iter=` / `iterfilter=` (the mode becomes a property of the problem, not of the collection).

Not built: everything in this section. What is done is the definition and the seam markers.

## 10b. Seams of the final integration (defined, not built)

What the final integration (ENGFORGE_1.0.md, Part XII) leaves ready, and what it stops short of.
Since the consolidation (2026-12-16, decision 1) the access rows decide when a cached value is
reused; every other use of the map that could change a solved value stays off, and only a
declaration drives a solve.

- **Frames.** `Coord` (an ordered triad of axes with a right-hand check) and `DimFrame` (a `Coord`,
  a parent and a pose); a frame owns its axis objects, as a beam would own its arc-length axis.
  Helpers build a frame from three points or from an axis and an up direction; the pose is an object
  on an object-typed field, its three solver scalars an increment about the current orientation.
  `dim=` on a field or a property (a value declared as a coordinate along an axis, in the axis's
  unit) belongs here: a property rarely returns a global coordinate, so it waits for frames. Ready:
  `Dim`, `Time`, scalar march axes and integrators that carry their axis.
- **Retract**: a state address that maps an increment onto its stored value (in `Layout`), applied
  after a step too; shared by orientation, the native integrator and the state-space mixin.
- **Marching sugar**: `simulate(over=X, span=...)`, a recorded column named by the axis, nested axes.
- **Uses of the map that change a solve**: derivative sparsity and coloring, a block-by-block solve, skipping the settle check (in a march, the check once per
  moved set a solve already makes: about 18% of a rate evaluation measured), tearing a loop
  (`couple=`), a post-solve root check. Each opt-in per problem and audited.
- **A statement checked on request**: a getter's `reads=` can be checked by nudging each field
  outside it; a procedure's would run it once per field.
- **Aggregated observation**: built 2026-12-17 as mapping mode (`engforge.mapping()`): counts per
  context and path, the mean per opening, where an observed run kept every record.
- **The learning library** (section 9): the map supplies the inputs of a black box; the surrogate
  returns the read edges the source cannot show (C code, helpers).
- **Operator sparsity** (continuum operators return their matrices); **matrices from the Jacobian**
  for the state-space mixin; **unit conversion at the edges** with pint (U4); **axis calculus**
  (`slope(f, axis)` taking a `Dim`).
- **numpy 2**: one name in `engforge/typing.py` and the `np.trapz` fallback, then the pins.

## 10c. Points the loop body adds (shelved 2026-12-19)

**What it would be.** The body of a stepped solve or search asks, at a candidate, for a point of its
own to be evaluated: `proc.add({"x": 2.0, "y": 1.0})`, by the unknowns' paths (as a search's first
population is given). Refused at an eval, a simulate, an answer step, after `proc.stop()`, and for a
path that is no unknown. The point is a step of its own, after the step it was asked at and before
the optimizer's next point: the next `next()` hands it over, the body runs there as at any
candidate, its runs are in the record keyed by that step, and its objective and limits are read as a
candidate's.

**Three ways it could act**, each including the one before:

1. a step of its own, evaluated and kept: in the record, and among the points `stop()`'s best is
   chosen from;
2. also a restart of the optimizer from it (a solve: `scipy.optimize.minimize`'s methods take a start
   and run their own iterates, so no outside point enters a run under way: a new run from the point);
3. also a member of a running search's population: `differential_evolution` takes a first population
   and a start and nothing after; its solver class
   (`scipy.optimize._differentialevolution.DifferentialEvolutionSolver`, not public, scipy 1.13 to
   1.17 in the matrix) holds a population that could take the point in place of its worst member
   between generations.

**Why it is shelved.** Kevin, 12-19: "Hmm shelve this, its not a conventional mechnism in
optimization, add an idea to cover this". What it needs is already open to the body: a solve started
from the point (`s.solve(vars=..., x=2.0)`) and a search's first population
(`config={"options": {"init": {...}}}`).

**Where the design is**: `agents/kn/design.md` section RB.2 (decision K-R22) in the engforge gate
folder.

**Waiting for**: a model whose optimizer stalls where the body knows a better point than any it is
given, and that a restart or a first population cannot serve.

## 10d. One time series: `Trace` in and out (defined, not built)

**What it would be.** A trace is a time series, and one class serves both ways: the column of runs a
problem records (`expressions.Column`, read by the expression language) and the value over time given
to a march (`engforge.Trace`: a table, a function of the clock, an expression). The data is the
record's own shape: a dataframe with a `time` column and a column per field path; "the dataframe data
is the record of what was in the model". No `(times, values)` form of its own.

**The ways to use it** (Kevin, 12-21: "we want to provide flexible ways to use this time series"):
- replay: a recorded run given back as an input, `Trace.input(res.dataframe, "x")`;
- flexible input: a column of a record (or a whole record, its columns by field path) given where a
  value is given, `simulate(x_meas=bench["x"])`, with no wrapper;
- operators on traces (arithmetic, selection by time) that give a trace;
- a march stops only where a table jumps (`step=True`), not at every time of a linear table (199
  restarts made system_id's fit 10% slower).

**First use**: system_id's recording as the dataframe a march of the true rig records, given to the
fit's march, in place of the `Recording` component and its tuples.

**Waiting for**: the core's 1.0 work; Kevin, 12-21: "This trace / timeseries input is a sideshow".

## 10e. Configuration warnings from the static map (defined, not built)

**What it would be.** The static map (the access edges and rows on the graph's class layer) checks a
model for configurations that run but are poor, and warns as the class is built or the problem
starts: a signal whose source no one writes, an unknown no equation or objective reads, an equation
that reads no unknown, a loop of signals with no damping a block can see, a cached getter whose row
the rule refuses, a slot whose class nothing reads. Errors stay errors at the earliest point they are
known (class build, then the problem's build, then the run's start); these are the warnings.

**Where**: possibly the audit suite (`engforge.audit`), run on demand or in tests.

**Waiting for**: the core's 1.0 work (Kevin, 12-21: "A task / idea for later").

## 10f. Parallel problems (Ray) and a shared state-key store (Redis) (defined, not built)

**What it would be.**
- **Ray, coarse-grained, opt-in per problem:** the independent points of a problem (each point
  starts from the problem's start state), a differential-evolution population (scipy's `workers=`
  takes a map), sites and samples, each run on a worker with its own copy of the system and the
  problem ("problems as data"), its record sent back and merged by `Result.id`. Logging (with the
  Slack webhook) and `EnvVariable` serve the workers. It pays where a point is heavy (a march, an FEA
  call, a nested search); a process pool on light points ran at 0.12-0.17x (the ledger's rejected
  "process pool by default"), and a Ray task costs about a millisecond.
- **Redis as the shared store of the state-key cache** (`cache="state"`, a child run remembered by the
  state key of what it reads): a value costing 100 ms or more computed on one worker is found by every
  worker. Not the live state: a property read is about 0.2 us and an evaluation about 50 us, a Redis
  round trip 0.1-1 ms.

**Waiting for**: the state-key cache in memory first (the speed work's (b) and (c)), then a model
whose points are heavy enough (control_gains, stochastic, multipoint). Kevin, 12-21: "Another speedup
option would be using ray python to parrellize problems."

## 10g. Plot packages from the command line, with an automatic default chart (defined, not built)

**What it would be.** A command that runs or loads a problem and draws its record, with a chart chosen
from the shape of what was recorded when none is named:

```
engforge plot examples.ready.kitchen:Cup --verb simulate --inputs runs.json          # auto
engforge plot result.parquet --kind timeseries --select "runs.h[time=5:-1]"
engforge plot examples.balanced_network:Network --kind brain --out network.html
```

**The charts** (each a function over a `Result` or a problem; nothing new in the core):
- **brain**: the problem's map (`Problem.map`, a networkx graph of contexts and values, its edges
  reads / writes / feeds) drawn as a network: getters, procedures and signals as nodes, what each reads
  and writes as edges, the settle's blocks and loops grouped and coloured, the functions the access
  rule refuses marked, each value node showing its value at the answer (and, after a solve, how far the
  solver moved it).
- **timeseries**: every recorded column over `time`, one panel per selected path, runs overlaid or
  faceted by their keys (`label`, `nth`, `case`, the loops' steps).
- **sweep**: a recorded value against the input the points varied (a line for one input, a surface or
  small multiples for two).
- **xdsm**: the existing XDSM document, drawn.

**Auto mode** picks by the record's shape: rows with time (a march) give the timeseries; several
points without time give the sweep; one point, or a solve, gives the brain chart with its values.

**Plot packages**: a chart is found by name through an entry-point group (`engforge.plots`), so a
package adds its own (a pipe network's schematic, a Pareto front, a structure's deflected shape) with
no change to the command. Selection uses the expression language's selection rules (paths, patterns,
`[time=5:-1]`), the same text a problem's objective uses.

**Where**: engforge-data, which already receives the plotting, `Analysis` and the command line taken
out of the core; the core gives the data only: the `Result` and its DataFrame view, `Problem.map`,
`xdsm`, and the input-set loaders (`engforge.inputs`). Ties to section 10d (one time-series class in
and out, resampling a record), from which the timeseries chart would read.

**Waiting for**: engforge-data's port to the 1.0 core (Kevin, 12-22: "Would be cool to have the
default analysis chart for the CLI be a brain chart, or a timeseries chart in an auto mode. Lets flesh
ou the idea for plot packages from the command line. Keep in ideas").

## 10h. A run's messages kept in its record (defined, not built)

**What it would be.** What a run says (its warnings, its refusals, its log lines at or above a level)
is kept in its `Result`, in the record's own hierarchy (record id, label, the loops' steps, case, row),
beside its rows, instead of only passing through the logger. A run's messages are then read the way
its values are (by its keys), survive the run, travel with the record (merged across processes by
`Result.id`), and no longer depend on the log level a reference had when it was made (the compiled
plan's stated limit: log text follows an arrangement's first build).

**Waiting for**: the compiled plan kept per arrangement (it makes the log-level limit visible). Kevin,
12-22: "instead of keeping logs from prior builds, the result should have some kind of storage
heirarchy right?"

## 10i. A refused late write rebuilds with a warning (defined, not built)

**What it would be.** Today a write made after a class is built (a declaration class written, a
template class's setting changed, a declaration forged into a second class, a bound added to an
unknown) is refused loudly. The alternative: accept the write, drop every kept plan and binding that
rests on it (a memory refresh), warn naming what was dropped, and build again.

**Waiting for**: a model that needs to change its declarations at run time. Kevin, 12-22: "maybe we
can auto reload / delete memory refresh or something and start again with a warning but lets keep it
simple right now".

## 11. The ledger

**A. Landed and staying**

| idea | why we had it |
|---|---|
| Toolboxes out of core (econ, thermo, structures, data) | core carried cost and database knowledge and their dependencies |
| `Result` / `Case` own the rows, one Case per point | rows piled up as a side effect in a dict keyed by time; transients overwrote each other |
| Input matrix: grouped keys, `sequence=`, JSON and CLI input sets, `count_points` | partial factorials and file-driven runs |
| `RunConfig(method, tol, options)` | optimizer settings had no home |
| One naming authority for unknowns, `on_missing` | a dotted unknown "succeeded" at its start value |
| Independent nested problems (`root=True`) | this is what lets verbs nest |
| Change tokens instead of a tree walk | made sound at the write site in P1 |
| One context per integration | it was rebuilt on every rate evaluation |
| Cache decorator fixes | a dead stochastic flag, a crash on first access, aliases that pointed at the uncached version |
| Procedures as tagged methods | `update()` ran 2 + 2 + 3N times per solve, in declaration order |

**B. In the 1.0 core:** the problem-owned change log (P1); one sound change hook and sink (P1);
declarations built once and following slot swaps (P2); one evaluation per x, with the row equal to
the answer (P3); the state vector `Layout` and ref write accessors as the seam for addresses (P3);
`eval` / `solve` / `search` / `simulate` with `revert` and `carry` (P4); procedure modes and no
callbacks (P4); the XDSM file export (P6). From the final integration (2026-12-12): units U1–U3;
the time axis as an object (`Dim`, `Time`, scalar march axes) and the integrator choice; the
state-space mixin as an opt-in; `reads=` / `writes=` statements checked when a problem starts;
`System.jacobian()`; the cache audit switch. From
the map's use (2026-12-14): small-int uids and the graph's addresses (`graph.gid`, `Ref.address`);
references bound once per arrangement and kept on the system; the engine's own writes of plain
fields; the pre-signal pass laid out per build; a march's rates by position; the stop on a reverting child's input read at the answer. From
the consolidation (2026-12-16/17): the access map's rows (a default-deny rule, statements, declared
rows, the sparse reads and writes of a root) and mapping mode; cached values kept until something
their row reads is written; the reverting-child stop on the rows; the strict settle; `xdsm(map=True)`
drawn from the rows.

**C. Shelved, with what would bring it back**

| idea | why we had it | what we tried or know | waiting for |
|---|---|---|---|
| Cache audit switch | make stale caches loud | **built 2026-12-12** (`ENGFORGE_CACHE_AUDIT=1`; the suite run with it on found no stale cache) | — |
| Array-safe writes (A1) | arrays as fields half-work today | behaviors measured in section 5 | next; it changes what assigning an array means, so before anyone relies on mutation |
| Item-broadcast containers | in-place changes of lists, dicts and arrays are neither seen nor undone | prototyped and attacked (section 3): lists and dicts can be airtight, arrays cannot; 0.9 µs per element write. The P4 review measured both gaps: a member a procedure adds to a collection is not put back (a `carry=False` sweep's second row read 13 where 3 is right), and `self.acc += x` on an array is neither refused by the settle check nor put back (the row depended on the number of passes) | with A1; the sink is ready after P1 |
| Item addresses; array unknowns, equations, states (A2); set refs over a collection | trajectories, fields, member vectors | specified; ten blockers listed in the archived note | the first model with a vector unknown |
| A problem-held array (cell addresses): alternates, batch evaluation, rows as the result table | many points in one pass; fewer lookups | 1,000 points in 0.22 ms against 51 ms on the Spool, exact | after A1 |
| Observed XDSM edges, `System.jacobian()` | introspection and validation | **built 2026-12-12** (section 4; GUIDE "Responses"); the observed edges gave way to the access rows on 2026-12-17 (`xdsm(map=True)`), and the problem card built with them is in D | — |
| Units metadata and checks; pint conversion | dimensional bugs, reports with units | **U1–U3 built 2026-12-12** (exact match, no conversion); pint conversion not built | U4: a model that mixes unit systems |
| Colored sparse Jacobian | fewer evaluations per gradient | 50–100× on banded systems in the matrix attempt; nothing at n ≤ 4 | a model with ≥ 8 unknowns and sparse coupling |
| Block-by-block solve; a real root solve instead of `1 + r²`; per-block solver choice | use the structure; robustness | BlockPlan never drove a solve; the spike's root strategy needed four fallbacks | a model of ≥ 2 blocks that the flat solve cannot do |
| Post-solve root check (`accept_root`) | scipy reports success on wrong answers | written in the matrix attempt: it rejects a rootless residual scaled by 1e-8, a near-singular coupling and a rank-deficient system | the first false success in a real model; it sits on the Jacobian service |
| Scaling (`ref`, `ref0`, residual scale) | a 1e-6 variable gets a 1.5% finite-difference step; a square set of equations in Pa and in m: `scipy.optimize.root` gives up after 64 evaluations or more, and takes 14 to 28 once each equation is divided by its size | not built: the minimizer finds the root where `root` does not | the first badly scaled model; comes with units |
| Steps past a limit in a steady solve (the model at the limit, the solver beyond it: Robinson's normal map) | half the evaluations: 19 for 37 on 400 random networks, 24 for 47 with a valve solved beside them | measured (`sandbox/steady_limits/`), not built: it misses 1 in 80 of those with a valve, which the way built finds | a steady solve at its limits whose evaluation is expensive |
| A steady state where a rate jumps (a body on a floor: its acceleration is -g above the floor and 0 on it) | contact, stops and switches | a steady solve follows the rates to where they are 0, and a jump gives nothing to follow: it fails, saying so. A march gets there | the first model with contact; a limit on the state (`min=`) with a rate that does not jump is found today |
| Exact derivatives: JAX, dual numbers, complex step, component-supplied partials, derivatives through a nested solve | finite-difference noise through nested solves (6e-8 floor against a 1.5e-8 step) | none built; complex step returns zero through `abs()` | a component with an expensive gradient worth supplying |
| Dirty-push evaluation, early cut-off | recompute only what changed, ahead of the read | the dependency-keyed cache itself is built (2026-12-17, section 1 R5); pushing and cut-off are not | a getter expensive enough that recomputing at its read is the cost |
| Compiled graph engine (flat vector, plan, everything as a residual, plan cache) | the OpenMDAO / Modelica-style compile | never reached the code as a whole; its pieces are the scanner, the matrix and BlockPlan | not coming back as an engine; pieces return one at a time through the real path |
| Value tracer, exact affine rows, equation synthesis, symbols and LaTeX, unit inference | exact structure and readable equations | a stand-in `self` matched 659 of 659 reads at 6–20× the cost per read; it breaks on helpers, collections and branches. Probes on a stand-in were built 2026-12-14 and removed 2026-12-16 (D) | a consumer of the affine rows (folding a block) |
| Collections as full problem members (member unknowns and equations, indexed signals) | rocket stages, branch networks | member declarations are ignored today; a procedure fans out instead (`balanced_network`). Members' own procedures do not run either (P4 review: rows recorded their defaults, and nothing says so) | a model that needs per-member unknowns; arrives as set refs |
| Continuum toolbox; array-backed collections | field problems solved with the system | section 7 | A2 and the sparse path |
| Parallel points (processes, Ray), actors for heavy components, a content-addressed result cache | wall time on sweeps and on FEA / CFD | about 3 ms per task, 1.8–4.4 s warm-up per process, pays above about 300 ms per point; a pool on light points ran at 0.12–0.17× | a point costing ≥ 300 ms. `carry=False` gives the independent points it needs. |
| Thread-local sessions | simultaneous problems | prototype: 25 of 25 correct with copied systems | when threads are wanted; a second thread is refused loudly today |
| Stochastic design: common random numbers, engine-owned draws, statistics as the objective | unseeded finite differences are noise (spread 109 against a true −2.0; seeded −2.0256 five times) | since I3 the draws are children summed by an expression (`SUM(draws.y)`, examples/ready/stochastic.py, ready); hand seeding | engine-owned draws and the sample functions below; batch evaluation over draws |
| Multipoint design (one design, many sites) | multi-site problems | since I3 the sites are children summed by an expression (`SUM(sites.score)`, examples/ready/multipoint.py: 8e-8 from the optimum) | set refs, batch evaluation |
| Trajectory unknowns, MPC, time-expanded problems | optimize a control sequence | the MPC example was cut: it hand-stitched episodes | A2 |
| Dynamics rework: outputs as properties, a linearize service, implicit integrators, sample-time actions, measured inputs | stiff systems, sampled control, system identification | five engine bugs noted while building the spike; the stale-matrix one is fixed in P1 | the first stiff or sampled model |
| Selector grammar (`@group`, `-item`), `groups=`, `Solver.group` | readable selection; the combos traps | built only inside the dropped kernel | after the verbs have been used; the XDSM export shows what a selection kept |
| Expressions beyond I3 (Kevin's item 1, 12-04: "a pluggable strategy ... RSS(p1,p2,p3+p4,config.y)") | one language for every value the API names | I3 built the grammar, the registry (`function`, `strategy`), paths of the system, children's values by name (end value per case, rows inside INT LAST FIRST PEAK RMS AVG, masks), the functions SUM MEAN RSS SS MAX MIN ABS SQRT EXP LOG, and today's two strategies registered (WSUM, SS). Not built: a path through a collection that fans out (`SUM(legs.w)`); a bare child name as its objective (`RSS(p1, p2)` over child problems); the sample functions E STD VAR CVAR QUANTILE WMEAN, NORM, LSE; the vector strategies PARETO LEX EPS CHEB and a residual strategy chosen on the verb (RSS MAX L1); expressions in signal sources; children's values in declarations; a member's number inside an expression (`cells.0.T` works only as a whole path) | each with its first model; a strategy chosen on the verb when a second one is registered |
| Selecting an unknown brings its equation | `slv_vars` filters every declaration kind by name | not built | the XDSM export's unknown and equation counts make the trap visible first |
| Signals ordered by dependency | chains mis-order silently | **built**: the pre pass is laid out in blocks from the access map's rows (`compiled._lay_out_pre_pass`, `access.blocks`): each signal or procedure after what feeds it, a loop's members iterated alone, a full pass in the declared order as the check, the row at fault named. An opt-in before it (a settling order from the inspector's reads, tried on the first settle that needed it) was removed because a loop hidden behind a module's table moved a fixed point by 23 ulp and one that woke mid-solve fooled the trial; the blocks answer both: a read of a module's table is one the rule refuses, so that pass keeps the declared order, and the rows are the source's (every branch) at each build, not learned from a trial, with the check made as often as before. A loop with two fixed points can rest at the other one (it starts from what feeds it) | statements for the passes that keep the declared order (thermo, econ) |
| Declarations that reach a sibling or a parent | declare a coupling where it lives | raises today; declare at the common parent | a model that cannot |
| Black-box learning | section 9 | prior art in structures | a procedure ≥ 100 ms inside a solve |
| Points the loop body adds (`proc.add({...})`, section 10c) | a body that knows a better point than the optimizer's next | designed, not built: a step of its own, a restart from it, or a member of a running search's population (through scipy's non-public solver class) | a model a restart or a first population cannot serve |
| Continuing an inner solve from the last accepted iterate | cheaper nested solves | 56 ms against 49 ms restarting and 41 ms today on the nested test | an inner solve expensive enough that restarts dominate |
| Rows recorded at Runge-Kutta stages | (how transients record today) | unchanged | a complaint |
| Dependency slimming, numpy ≥ 2, repo template and CI, the business track | packaging and scale | not engine work | separate |

**D. Dropped**

| idea | why we had it | why it is gone |
|---|---|---|
| Static function scanner (7.8k lines) | know every function's reads and writes from its bytecode | 68 of 254 adversarial shapes were mapped complete but wrong, and a wrong map is a silent wrong number; 17 of 76 tests failed on Python 3.9 / 3.10 |
| Ask/tell kernel, worker thread, `on(system)` verbs, `with` / `for` / `def` spellings, the `map` noun, Plan and Universe (about 10k lines) | programs that yield problems | never wired into `run()`; each adversarial round found wrong numbers reported as success (12, 19, 17, 6, 3) |
| State-matrix engine with a stand-in `self` | sparse Jacobians, vectorized sweeps | right to 1e-15 and fast where it applied, but the stand-in must answer every attribute access exactly like the object; collections, procedure writes, `None` fields and branching getters were unsupported. Its wins return through the problem-held array. |
| Extracted state as a second authority (per problem, or a global store) | a matrix as the authority | two representations of one state. The useful part returns as addresses into a problem-held array (section 2), where the objects stay the authority while the model runs. |
| `SystemState` / `ProblemState` snapshots | explicit state objects | they copy every settable ref at every context entry; the problem only needs what it changed |
| Event bus | change notifications | its one engine use was a flag; 0.37 µs per write with nobody listening; replaced by a counter. Item-level notification returns as item broadcast (section 3), into the same sink. |
| Static dependency graph, cycle check, graph-ordered updates, the BlockPlan gate | ordering and structural errors before a solve | false cycles could raise; the scan cannot see aliases, `getattr`, method calls or parent chains |
| `depends=` / `opaque=`, `capture_state` / `apply_state` | hand-declared dependencies, opaque-state checkpoints | built, never used, removed |
| Local solve with a subtree prune | a component that solves itself | at least two re-roots per parent evaluation, noisy outer gradients, no users |
| `update()` / `post_update()` hooks, and the guard that refused them | per-evaluation code | procedures replace the hooks; the guard was not asked for |
| `run` as a solver verb; run callbacks, `cb=`, `post_callback`, `Analysis.post_process`, `pre_exec` / `post_exec` | | `solve` replaces `run`; procedures with `mode=` replace the hooks |
| Role decorators (`@objective`, `@constraint`), derived parameters | | roles are selections; rejected in the third draft |
| The problem card (`pb.card()`) and the profile (`res.profile`) | one page of a problem's structure and findings; what each caching rule would have recomputed | built 2026-12-12, removed 2026-12-16: reports that nothing in the engine consumed and no example used. `System.jacobian()` stays |
| Reliability tiers and the table of defaults (`engforge.reliability`) | defaults tied to how far the map can be trusted | built 2026-12-14, removed 2026-12-16: the tests decide what is on by default, not a coded confidence; the switches it fed are plain constants |
| The property family (`cached_system_property`, `solver_cached`, `instance_cached`, `cache_prop`, four aliases), `stochastic=` and `always_save_data` | a cached kind per use; rows recorded for values that change with no write | removed 2026-12-16: `@system_property(cache=, save=)` is the one property, `functools.cached_property` the compute-once value. A random draw is a value like any other; every `save_data` records a row |
| Save modes (`vars`, `nums`, `prob`, `sparse`) | a row holding less: the unknowns only, the numbers only, deltas (58% fewer stored values on a 2,012-row transient) | removed 2026-12-16 (decision 4): a row holds every value of the system; `save_mode=` is refused by name |
| The system's second result surface (`system.dataframe`, `data_dict`, `last_result`, `last_context`, `solved`, the constants / variants split) | results read off the system after a run | removed 2026-12-17 (decision 4): the Result a verb's problem returns is the one record of a run; `converged` and `run_id` read the open problem |
| Plots, `Analysis` and the reporters in the core (`Plot.define`, `Trace.define`, `Analysis`, the CSV / Excel / plot reporters, `patterns`, `locations`) | figures and reports declared on a model and run with it | taken out of the core 2026-12-17 (decision 4) for engforge-data, as functions over a Result; the core keeps no plot declaration |
| Verb options `print_kw`, `ign_vars`, `only_vars`, `add_obj` | printing after each point; filters of the unknowns; an objective flag | removed 2026-12-16: no caller in the core, its examples, its tests or the four domain repos passed them, and `add_obj` had no reader. Each is refused by name |
| The settle's acceptance of round-off (an envelope per value, windows of 256 passes, periods per value and of all values together, a growth stop, nine constants) | a loop ending in a cycle of its last bits settled without being told | removed 2026-12-17 (decision 2): rounds 3 to 10 each broke the previous rule. A loop rests, or comes within the `settle_tol=` its verb states; a number turning inf or NaN after changing stops the run |
| The problem map (`graph.map` with its sources and stances, `graph.report`), observed runs (`observe=`, `graph.observe()`, `Result.observation`, `Result.map`) and the source inspector (`engforge.inspection`) | which values each piece of a model reads and writes, how that is known, and what a run did | removed 2026-12-17: one fact kept in six stores, the map built again at every call, and nothing left to read it once the cache and the reverting-child stop read the access rows. The rows (`engforge.access`), mapping mode and `xdsm(map=True)` replace them; `observe=` is refused by name |
| Engine switches (`ENGINE_WRITES`, `COMPILED_PASS`, `SETTLE_ORDER`) | a second code path kept beside each new one | removed 2026-12-16: one path each. `ENGFORGE_VERIFY=jit` stays: it is a check of the kept bindings, not a path |
| Probes on a stand-in `self` (`engforge.probing`) | a getter's reads, gradient and linearity without touching the object | built 2026-12-14, removed 2026-12-16: inert by design, yet four critic rounds each found a way a probe touched real state, and nothing in the engine used what it found |
| Bounded Nelder-Mead and Powell as fallbacks | derivative-free fallbacks | reported success 7e-2 away from the optimum. (Nelder-Mead is the solve of one unknown with no constraint, on a clipped domain: GUIDE "How a solve is solved") |
| Rewriting CFD / FEA as engforge cells | | wrap, do not reimplement |
| CasADi, sympy, cvxpy or mandatory JAX as the model representation | exact structure | no truth value for `if`, heavy dependencies |
| Hand-declared dependency lists | | forty hand-kept lists would end the declaration style |
| A bug-compatible alias layer over a new kernel | keep the old tests green | exact compatibility was impossible |
| A process pool by default | | 0.12–0.17× on light points |
| Examples `aeroelastic_blackbox`, `mpc_transient`, `state_variations` | | no black box in it; hand-stitched episodes; built on `SystemState` and events |
