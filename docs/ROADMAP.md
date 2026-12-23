# engforge roadmap

The state-access, caching and execution strategy of engforge: what it is, what is optimal, what is
easy, and where it is going. Organized by horizon — **now** (the 1.0 critical path), **next**
(designed, not committed) and **research** (the optimal end-state and its seams) — with a historical
appendix.

Every number names its source and the tree or date it was measured on (dates are 2026). `sandbox/`,
`docs/` and `engforge/` are in this repository. Three records are **outside this repository**, on the
author's machine, and a reader elsewhere cannot follow them: the *gate* (`C:/Users/Sup/engforge-gate`: gate logs, probes, the timing
harness), the *ledger* (`C:/Users/Sup/.claude/plans/hey-we-were-in-foamy-meadow.md`, cited by section)
and the *record* (`C:/Users/Sup/.claude/plans/engforge-1.0-record-and-remaining-work.md`). Trees before
the current one have since been rewritten, so across trees a figure shows **direction, not size**.
Code line numbers are the current tree (engforge_1.0, 74a9111); measured numbers name the tree they
were taken on, most at 794807b.

## At a glance

Two diagrams of this document: the critical path to 1.0 (section 4), and the performance and state
work by horizon (sections 5 to 7), where an arrow means "builds on". Green is done, amber in progress,
grey to do, blue next (designed), dashed violet research. A hosted copy with the measurements beside
each step: <https://claude.ai/artifact/6iBbZSXnbdWDXmwwVq3Yui> (private: it opens only for people it
is shared with).

```mermaid
flowchart TB
  subgraph CORE["Core, committed"]
    direction LR
    c1["Dead-code removals"]:::done
    c2["Options cut: 37 to 18"]:::done
    c3["Trace inputs, integrator limits"]:::done
    c4["Loud failures: model layer, run engine"]:::done
    c5["March dt: a float or adaptive"]:::done
  end
  fix["Correctness closeout"]:::act
  subgraph DOWN["Downstream conversions"]
    direction LR
    e1["econ"]:::todo --> e2["data"]:::todo --> e3["thermo"]:::todo --> e4["structures"]:::todo
  end
  docs["Docs and release candidate"]:::todo
  tag(["engforge 1.0"]):::todo
  CORE --> fix --> DOWN --> docs --> tag
  classDef done fill:#d6efdf,stroke:#2e8b57,color:#113322
  classDef act fill:#ffe8b5,stroke:#c48600,color:#483100
  classDef todo fill:#e9edf2,stroke:#8491a3,color:#1c2632
```

```mermaid
flowchart LR
  d1["References bound once per arrangement"]:::done --> n1["Compiled plan kept per arrangement"]:::next --> n2["Generated evaluation paths, tiered by hotness"]:::next --> n3["Grouped access, upstream first"]:::next --> r1["Array state storage"]:::res --> r2["C state, multi-state evaluation"]:::res
  n1 --> r8["Weakref-held global references"]:::res
  n2 --> r4["Compiled marches"]:::res
  n2 --> r3["Rule-gated JIT of getters"]:::res
  r1 --> r3
  n3 --> r7["Locality ordering of state"]:::res
  r1 --> r10["Batch evaluation over points"]:::res
  d3["Cache invalidated by what a getter reads"]:::done --> n4["State-key memo"]:::next --> n5["Hotcache: memory and disk"]:::next --> r5["Ray and Redis shared cache"]:::res
  n4 --> r9["Prediction for large black boxes"]:::res
  n7["Parallel problems, local processes"]:::next --> r5
  n7 --> r11["Free-threaded parallel points"]:::res
  n6["Measured when-to-cache rule"]:::next --> r6["Learned when-to-cache model"]:::res
  classDef done fill:#d6efdf,stroke:#2e8b57,color:#113322
  classDef next fill:#d9e7fb,stroke:#3b72c0,color:#0f294d
  classDef res fill:#e8e1f6,stroke:#7a5ebf,color:#2b1c51,stroke-dasharray:4 3
```

## 1. The trade and the four rules

engforge is built for **accuracy** and for **ease and clarity of definition**, and it pays for both
with **performance** and with **complex state management** inside the engine.

- **Accuracy.** No silent wrong number within stated limits: where the engine cannot know something it
  refuses or stops and names the fix; what it infers from the access map either checks itself or stays
  off. A wrong guess may cost time, never a value.
- **Ease and clarity.** A model is plain Python classes (fields, properties, slots, signals, solver
  and time declarations). A verb builds a problem — a value you call, step or open. A run logs every
  change it makes and puts it back by default; `solve` and `search` keep their answer; `revert=` says
  either way.
- **The price.** Every evaluation goes through the engine's protocol: unknowns written through
  references and logged for put-back, signals and procedures settled and checked, the answer read back,
  each point's row recorded. On cheap models this machinery is most of the cost — a repeated spool
  solve takes 1.41 ms where scipy driving the same getters with no engine takes 55 us
  (`sandbox/speed/study.md`, "The headline table"; 794807b, 12-21).

**Rules for every performance change:**
1. Answers stay bit-identical (the oracle), or the change is opt-in and its moved numbers are listed.
2. Anything inferred checks itself, or is opt-in: a wrong inference costs passes, never a value.
3. Timings are compared by an interleaved A/B in both orders; rounds have varied by 0.3-6.6%
   (ledger C.10; `engforge-gate/agents/k5/build/notes_F.md`, item 6).
4. No second engine, and no new concept where an existing one serves.

## 2. The thesis: the event model is the spine

Every value moves through two events, and state access, caching, invalidation and lifetime all hang
off them.

- **`graph.written(obj, name)`** (`engforge/problem/graph.py:909`): a field was written. The event
  stamp moves (`self.stamp += 1`); any cached value whose row reaches that address is forgotten
  (`_forget` over `_readers`, graph.py:894); the innermost open problem holding the object logs the old
  value for put-back; every open problem counts a write to a dynamic component's parameter.
- **`graph.restructured(...)`** (`engforge/problem/graph.py:943`): a component-instance change — a
  slot's component, a collection's members, its active item. Its edges follow, a cached value that
  reads which members a collection holds is forgotten, and `_moved` bumps the structure epoch
  (`self.structure += 1`, graph.py:980), which every problem around the holder grows to include.

The two stamps are the whole clock of the system. `graph.stamp` says *a value changed*; `graph.structure`
says *the shape changed*. A cached getter is valid while no address it read has been stamped; a compiled
plan, a bound set of references and a grouped-access function are valid while the structure has not
moved. So the design principle for everything below is: **rebuild per structure change, not per
evaluation.** Grouped access is rebuilt when a component instance changes, not on every call; references
are ordered upstream-first (the access map's topological order, `engforge/access.py`) so a value is warm
before its readers read it.

### 2.1 Prior art

engforge's cache is **demand-driven incremental computation with eager, dependency-map-based
invalidation** — a known lineage. Salsa, the Rust framework under rust-analyzer, is the same
memoized-query model but validates *lazily*: a write bumps a global revision and a red/green check at
read time decides what actually changed; engforge invalidates *eagerly* at the write through a
precomputed `(object, field)` -> dependents map (`graph._readers`) and recomputes lazily at the read
([Salsa book](https://salsa-rs.github.io/salsa/)). Adapton's demanded dependence graph
([PLDI 2014](https://people.mpi-sws.org/~hammer/adapton-pldi2014.pdf)) and Acar's self-adjusting
computation ([thesis](https://www.csd.cmu.edu/sites/default/files/phd-thesis/CMU-CS-05-129.pdf)) are
the same idea at finer grain (replaying a recorded trace); engforge recomputes a whole getter on
demand, coarser but far simpler for live Python objects. "Build Systems à la Carte"
([ICFP 2018](https://www.microsoft.com/en-us/research/uploads/prod/2018/03/build-systems-a-la-carte.pdf))
names the two parts: a **scheduler** (engforge's upstream-first topological warming) and a
**rebuilder** (engforge's cache keyed by reads, a verifying trace). The literature points at two cheap
upgrades engforge does not have yet — **early cutoff** (on recompute, if the value is unchanged, do not
stamp its readers) and **durability tiers** for inputs known to change rarely.

The closest comparable framework is **OpenMDAO** (NASA;
[framework paper, SMO 2019](https://doi.org/10.1007/s00158-019-02211-z)). Its `setup()` /
`final_setup()` is compile-once with checks up front — the analogue of building a problem before you
call it, but static (its vectors freeze at `final_setup`) where engforge is immediate-mode and live
([setup stack](https://openmdao.org/docs/latest/theory_manual/setup_stack.html)). Its relevance graph,
which skips work on variables that cannot affect an output, is the analogue of the access map;
OpenMDAO's is boolean reachability per seed, engforge's `Rstar` a quantitative influence, which is
richer for the when-to-cache decision
([relevance API](https://openmdao.org/docs/latest/_srcdocs/packages/utils/relevance.html)). Its N2
diagram — a three-pane hierarchy, connection matrix and solver pane, with lower-triangle entries
marking feedback — is a proven template for drawing engforge's own access-map read/write matrices
([N2](https://openmdao.org/docs/latest/features/model_visualization/n2_details/n2_details.html)). It
parallelizes with MPI, PETSc-backed distributed vectors, parallel groups and derivative coloring
([MPI theory](https://openmdao.org/docs/latest/theory_manual/mpi.html)): the mature but heavyweight
target, where engforge's near-term parallel is independent problem evaluations (§5.6).

## 3. The state-access and caching layers as they are

This is the heart of "optimal vs easy". Every claim is grounded in code.

### 3.1 Access: how a value is reached

- **References.** A `Ref` (`engforge/system_reference.py:100`) is an object and a name with a resolved
  accessor; `Ref.value` reads it (:233), `Ref.set_value` writes it through the change hook (:239). A
  problem's references come from one walk of the system, `binding.bind` (`engforge/binding.py:103`),
  made **once per arrangement** of objects and options and kept on the system
  (`system.__dict__["_bindings"]`, up to 8, least-recently-used dropped first: `KEPT_BINDINGS = 8`,
  `engforge/problem/compiled.py:38`; `_keep`:257). A fresh object binds; the same object solved again
  reuses the binding. *Optimal* would resolve each accessor once per arrangement and never again;
  *easy* is what exists — the binding is kept, but `bind` still asks every component for
  `internal_references` twice per build (`binding.py:128-129`, once with and once without
  `numeric_only`) and the plan around it is rebuilt at every open (§4, §5.1).
- **The access map** (`engforge/access.py`). Per class arrangement, addresses and links resolve to
  int arrays (gids), and the read, write and output matrices come by gathers over each class's
  instances; the influence `Rstar = R (I - G)^-1` (access.py:978) is computed by products to the
  fixpoint, dense below `DENSE_ADDRESSES` (access.py:953) and sparse above. One map is shared by three
  consumers: the settle's blocks (`access.blocks`:868), the discarded-input check, and the XDSM
  export. *Optimal* is one numpy map per class arrangement that answers every structural question by
  matrix algebra; *easy* was four Python resolutions of the same rows — the map is the optimal form,
  built once (0.27-0.74 ms on the ready models against 13-190 us for the Python it replaced, and 33 vs
  38 ms at rod n = 1,000; `sandbox/access_map/BUILD.md`; 12-20).
- **The event sink and routing.** Every write reaches one sink, `graph.written`; `membership` maps an
  object's uid to the open problems holding it, so a write is logged to and counted by exactly those
  problems (graph.py:923-941). A same-value write costs 0.68 us, a write inside a problem 1.9 us, and
  `graph.written` alone 0.36 us (`sandbox/review/review_B.md`, "Inefficiencies"; 12-20). This sink is
  sound and cheap; it is not on any list to change.

### 3.2 Caching tiers today

| tier | where it lives | valid while | cost |
|---|---|---|---|
| `system_property(cache=True)` | on the graph by object uid, `graph._kept[uid][name] = (value, time)` (graph.py:861); registered against the addresses its getter read (`graph._registered` / `graph._readers`, from `access.kept_reads` memoized by `graph.structure`, access.py:752) | no address its row reaches has been written (`graph.written` forgets it); clock-aware (a value that reads the clock is re-kept at another time) | a hit ~0.33 us (a plain property's cost); a miss after a read field is written ~4.5 us (`review_B.md`; 12-20) |
| `save=False` | the value is kept out of recorded rows but is a full property of the class (`properties_of`) | — | — |
| `functools.cached_property` | the class | forever (never invalidated) | once per object |
| kept bindings | the system (`_bindings`, LRU 8) | the arrangement stands | one bind saved |
| compiled plan kept per arrangement | designed, not built (§5.1) | the arrangement stands | — |
| `cache="state"` | designed, not built (§5.2) | the state key repeats | — |

A cached getter is engforge's core cache (`system_property.__get__`, properties.py:316): on a hit it
reads `graph._kept`, checks the clock stamp, and returns; on a miss `set_cache` (properties.py:333)
resolves `kept_reads`, **refuses** a getter whose reads the map cannot follow (a `TypeError` asking for
`reads=`), and keeps the value registered against those addresses. This is demand-driven recomputation
with event-driven invalidation: *optimal*, and already built. What is *easy* and still open is above
it (which values are worth caching at all, §5.3) and below it (the state-key memo for a value that
repeats a whole state, §5.2). Early cutoff (§2.1) is the one optimal upgrade the cache itself lacks:
when a recomputed value equals the old one, its readers need not be stamped stale.

**The ownership split, kept on purpose.** Cached values live on the graph keyed by uid; references live
on the system. A dropped system is collected with its parts, and the graph's per-object stores reap with
it (`_reap`, graph.py:498). A `Ref` holds its object strongly, so a kept arrangement pins its objects
until the arrangement is dropped. The studied *optimal* end-state is weakref-held global references and
state in the graph (§6), so the registry never pins an object alive; the lesson that forced it was a
per-root verdict table that grew one entry per root ever started until `_reap` was taught to pop it
(`sandbox/robust/notes_R1.md`, item 6; 12-21).

## 4. Horizon NOW — the 1.0 critical path

Approved, committed or on the near-term closeout. These are correctness-and-clarity changes that pay
measured costs for accuracy, or cheap wins; the big performance levers are in §5.

| item | what it is | measured case | answers |
|---|---|---|---|
| dead-code removals | the reliability tiers, probes, card, profile, observation, inspection and the engine's second code paths (an advisory layer of ~3,483 lines no example used); removal as its own change set | first solves A/B -4.6 / -2.1 / -12.9% (ledger C.10; 12-17) | oracle bit-identical |
| options cut | verb options with no reader removed and refused by name (`print_kw`, `ign_vars`, `only_vars`, `add_obj`); the save modes removed (a row holds every value) | — | refused by name |
| `Trace` | one time-series class as a march input and as a recorded column (`engforge/trace.py`), with saturating-integrator limits | a march's rate +1.4% / +1.9%, +1.0% after an early return where nothing is limited (`sandbox/trace/ab_trace2*.out`, ledger C.10; 12-20) | listed change |
| `run_id` removal | the id read off the open problem; `Result.id` made once at the outermost open | — | — |
| model-layer trust fixes | slots validated on assignment; `save=False` getters in the class schema, map and XDSM; `cache=True` with a stated non-scalar read refused; the graph singleton bounded (a leak of one verdict per root: 300 roots left 302 entries, now 0) | object builds `Part()` 248.9 to 31.9 us, `Host()` 496.7 to 67.8 us (`sandbox/robust/notes_R1.md`; 12-21) | oracle bit-identical |
| run-engine loud-failure fixes | a `RunError` class; swallowed exceptions on the solve/march paths narrowed; a failed solve names the first model error; a traceback logged once | — | oracle bit-identical |
| march `dt` | `dt` is the one argument: a float (a row every `dt`, steps capped at 0.01), omitted (duration/100), or `"adaptive"` (scipy's tolerances, no step cap, `max_dt=` to cap, a row per accepted step) | control_gains 10 s march 466.2 to 61.3 ms with steps up to 0.1, rows within 8.4e-8; a growth model 619 rate evaluations to 31 (`sandbox/dt/notes.md`, `engforge/test/test_integrators.py`) | opt-in: numbers move, the default stays capped |
| core correctness closeout | the wrong-number paths named by review, refused or fixed: a field named like a run option taken as the option, `weights=` ignored unless a dict of objective names, `dxdt={...}` answered wrongly, a cache trusting an annotation a value lies about | each demonstrated by a probe (`sandbox/review/review_A.md` D1-D3; `review_B.md` Design 6) | refused or fixed, tested |
| downstream conversions | econ, data, thermo and structures ported to the 1.0 core | — | their own suites |
| docs, RC, 1.0 tag | the guide and migration notes; a release candidate run of the gate board and the oracle; the tag | — | — |

The accuracy costs paid here are accepted on purpose: the strict settle raised fixed_point's board
time from 0.2 to 0.6 s (`engforge-gate/gate/k3*_full/m_board.txt`; 12-17, single runs), and cache
registration made a miss after a read field is written 2,830 to 4,170 ns (ledger C.10; 12-17).

## 5. Horizon NEXT — designed, not committed

The near-term performance work. Each is designed and measured in a prototype; none is in the engine.
Grouped access is the one **bridge** from the approved compiled-plan work to the research vision.

### 5.1 The compiled plan kept per arrangement (layer: compile)

**Compile the root once, hold its sub-problems, and run every check at the start.** A problem opened on
a kept arrangement still runs a full build at every open: `compile` (compiled.py:924) re-runs
`graph.verify` (:936) and every declaration's `compile()` even with the binding kept, because only the
binding is cached, not the plan around it. The design keeps the whole assembled plan beside the binding
— each declaration's references per arrangement (layer 1), the selection's procedures, signal classes
and laid-out pre pass (layer 2), the constraints (A2), and the plans built inside an open run, its
children's included (A3) — so a repeat build skips verify and `compile()`
(`sandbox/compiled_plan/design.md`).

- *Case.* A full compile is 473 of 1,405 us (34%) of a repeated spool solve, 44-54% of a Jacobian call
  and 48% of a multipoint candidate (`sandbox/speed/study.md`, "Where a call goes"; 794807b). The
  design saves 25.9% on a repeated spool solve, 12.7% on the network, 45.1% / 33.1% on a Jacobian at
  n = 3 / 10, 22.3% on multipoint and 6.9% on the nested Plant (`design.md`, "In short"; minimum over 6
  interleaved rounds).
- *Optimal vs easy.* Optimal keeps the plan whole and takes it under a key with no rebuild; easy keeps
  only the binding (today). A system built once and dropped gains nothing and pays the bookkeeping
  (spool fresh -1.8%), so builds with no key stay unkept.
- *Seam.* A built declaration class is never written (a `SchemaError` names the fix); nothing is kept
  from a build whose structure moved. Verified bit-identical on the oracle; the verify leg compared
  66,399 builds with 0 differences (`design.md`, "Correctness"). Its own change set, tests first.

### 5.2 The state-key memo, `cache="state"` (layer: caching)

A computation run again from a state it has run from returns its earlier result, keyed by the values it
reads (where the access map follows all of them), plus the clock. Two forms:

- **Expensive getters.** Most getters cost 0.1-2 us, less than a state key, so this is opt-in for the
  few that cost more. Stochastic's `Noisy.xi` (22.4 us, 99.5% of reads at a state already seen) would
  save about 305 ms of 3.11 s (9.8%); system_id's `x_meas` about 23%, once stated with `reads=`
  (`study.md`, "Getters and a state cache"; 794807b). *Easy*: the memo keyed by read values; *optimal*:
  the learner of §6 deciding which getters earn it.
- **Child runs.** A child run remembered by the state key of what it reads: hits are Plant 33%, kitchen
  19.8%, four models 0.9-2.1% (`study.md`, "The child memo"). Every measured hit is a re-run inside one
  solve, so this is scoped to one solve first; a cross-run store adds nothing on today's models.

### 5.3 The hotcache and the cost x hit-rate heuristic (layers: caching, decision)

- **The hotcache** (layer: caching). A local two-tier cache for values worth keeping across runs: an
  in-memory tier (an LRU/timed dictionary) over an on-disk tier (a timed/LRU disk cache). It is the
  obvious building block before any distributed store, and its pieces are off-the-shelf
  (`cachetools`/`expiringdict` in memory, `diskcache` on disk). *Seam*: a cache behind the state-key
  memo (§5.2), keyed the same way. `diskcache` reports single-process reads at a 12.2 us median against
  44.1 us for redis (its own benchmarks), so the disk tier is viable for reads before any server
  ([diskcache](http://www.grantjenks.com/docs/diskcache/cache-benchmarks.html),
  [cachetools](https://cachetools.readthedocs.io/en/latest/),
  [expiringdict](https://github.com/mailgun/expiringdict)).
- **The cost x hit-rate heuristic with per-function timing** (layer: decision). The easy "when to
  cache": measure each getter's and procedure's time and memory and its observed hit rate, and cache
  where cost x hit-rate beats the key's cost. The prior prototype showed why the decision matters —
  keying a cache on exactly what each getter reads removed 35-52% of property evaluations but ran at
  0.74-1.03x wall clock, because getters cost 0.06-0.12 us; it pays only above about 1 us per getter
  (`docs/IDEAS.md` §1, R5). *Seam*: per-function timing hooks, run in a mode or by random sampling
  until a model is learned (§6). The generated-path prototype sets the ceiling: a solve evaluation -37%,
  a rate -51%, paying back after 27-33 evaluations (`study.md`; 794807b). The baseline a heuristic
  should beat before a learner is tried is a cost- and size-aware admission/eviction policy — W-TinyLFU
  (the policy behind Caffeine) and GreedyDual-Size — which the literature shows learned policies beat
  only in narrow regimes ([TinyLFU](https://arxiv.org/abs/1512.00727),
  [GreedyDual-Size](https://www.usenix.org/legacy/publications/library/proceedings/usits97/full_papers/cao/cao_html/cao.html)).

### 5.4 Grouped access and caching — the bridge (layer: access)

One function per set of references reads every value a step reads at fixed positions, and one writes an
x back, instead of a `Ref.value()` / `set_value()` call per value (A4 of the compiled-plan design). It
is the bridge because it is rebuilt at a component-instance change (a structure move), kept with the
plan (§5.1), and it is the near-term form of the matrix/array state storage of §6.

- *Case.* A recorded row costs -69% / -73% / -61% (spool / 30-leg pipe / balanced network), an x write
  -41%, an evaluation's equations -47% / -61%; the two tanks march +6.5%, a 30-leg pipe eval +7.1%, a
  30-branch network eval +10.3% (`design.md` §2.11; one run). Grouped functions cost about 1 us per
  value to build, against 6-9 us (reader) and ~275 us (writer) per value for generated straight-line
  code, so they pay from the first use where generated code pays only after many.
- *Optimal vs easy.* A Python list at fixed positions keeps each value's type (an int stays an int) and
  is cheap to build; a numpy vector is the research form (§6) and needs array-safe state. Kept with the
  plan the grouped functions are built once; made anew per inner solve (the Plant, -3.6%) they lose.

### 5.5 Upstream-first reference ordering (layers: access, caching)

Order the references and the settle so an upstream value is warm before a downstream reader reads it —
the access map's topological order already drives the settle's blocks (`access.blocks`). Ordering the
grouped reads and the cached getters the same way turns a cold read into a hit without a second pass. It
is the ordering that makes §5.2-§5.4 compound: a value cached upstream is read warm downstream in the
same evaluation. *Seam*: the topological order the access map already computes; no new structure.

### 5.6 Parallel problems, opt-in (layer: lifetime/execution)

Independent points, a differential-evolution population (scipy's `workers=`), sites and samples run on
workers with their own copies of the system and problem; records merge by `Result.id`. Local processes
first, then Ray. *Case* (direction, not size: a pre-1.0 tree): points of 0.5 s or more ran 2.7-3.6x
faster on 4-8 workers, while light points lost; a task cost ~3 ms and a worker warmed up in 1.8-4.4 s
(`docs/SCALING.md` §2; 10-19). Today control_gains' child marches take about 363 ms and system_id's
about 403 ms (`study.md`). *Seam*: one executor behind the per-point loop; re-measure task cost and
warm-up on today's tree; decide how a parallel solve point starts (points chained point-to-point can
converge differently).

## 6. Horizon RESEARCH — the optimal end-state and its seams

Where state access and caching go when the near-term work is in. Each names its layer, its case and its
seam or trigger. These are the vision, not committed builds.

- **Distributed caching: Ray object store + Redis** (layer: caching). A value costing 100 ms or more
  computed on one worker is found by every worker, local and remote, with **separate keyspaces and data
  for state versus property values**. Not the live state: a property read is ~0.3 us against a Redis round trip of 0.1-1 ms
  (`docs/IDEAS.md` §10f, unmeasured; the eng environment has no Redis). Ray's object store holds an
  immutable system snapshot read zero-copy by every worker on a node, so a copy `ray.put` once serves a
  whole sweep; but a Ray task costs ~0.47 ms (from the source), so points ship in batches per task, not
  one per task ([Ray objects](https://docs.ray.io/en/latest/ray-core/objects/serialization.html),
  [task overhead](https://docs.ray.io/en/latest/ray-core/tips-for-first-time.html)). A black box that
  keeps a mesh or solution warm is a Ray actor, the documented construct for a stateful worker
  ([actors](https://docs.ray.io/en/latest/ray-core/actors.html)). **The sharpening**: a Redis-backed
  cache should use server-assisted client-side caching (tracking), where the server *pushes* an
  invalidation when a tracked key changes — exactly `graph.written` forgetting a reader — so
  invalidation is pushed, not polled (RESP3 push, `BCAST` prefixes:
  [client-side caching](https://redis.io/docs/latest/develop/reference/client-side-caching/)). Split
  state and property keys by **prefix** (`state:` / `prop:`), Cluster-safe where logical databases are
  not, with `allkeys-lru`/`lfu` eviction for properties and `volatile-ttl` for state, over a Unix socket
  (~30 us vs ~200 us for loopback TCP, from the source) with pipelining (5-10x, from the source)
  ([eviction](https://redis.io/docs/latest/develop/reference/eviction/),
  [latency](https://redis.io/docs/latest/operate/oss_and_stack/management/optimization/latency/)).
  *Seam*: the state-key memo in memory first (§5.2); time a round trip before a store.
- **Matrix/array state storage in problems** (layers: access, lifetime). A problem owns a table whose
  columns are its state vector and whose rows are states (the current one, trial points, sweep points,
  a Jacobian's perturbations). Grouped access (§5.4) in its numpy form. *Case*: 1,000 points evaluated
  as columns in 0.22 ms against 51 ms one at a time on the spool, equal to 2e-16; the rod's 200x200
  Jacobian 1.934 vs 350.1 ms (`docs/IDEAS.md` §2; `engforge-gate/review/rod_jacobian.txt`). *Seam*:
  array-safe writes (read-only arrays or item broadcast) so a write is still seen; the objects stay the
  only authority while the model runs.
- **Topological / locality ordering** (layer: access). Lay the state out so a group of reads and writes
  hits together. The idea floated KD-tree / oct-tree organization; the real structure is the dependency
  graph, so the fitting tools are the access map's topological order (already derived from `Rstar`) and
  graph reordering — reverse Cuthill-McKee to cluster co-accessed values near each other, nested
  dissection / METIS to group a tightly coupled block. Space-filling curves (Morton, Hilbert) and
  KD/oct-trees are for geometric data and fit engforge only where the state has a real spatial embedding
  (a mesh's or field's coordinates)
  ([RCM](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.reverse_cuthill_mckee.html),
  [Z-order](https://en.wikipedia.org/wiki/Z-order_curve)). *Trigger*: a model large enough that
  reference layout, not count, sets the cost.
- **A C / structured state representation** (layers: lifetime, compile). Defer state out of attrs into a
  compact struct, with a classmethod state-operation API so a state can be read and written without an
  instance — enabling async and multi-state evaluation. *Case*: a field read is 20 ns on the object but
  123-198 ns through a view of an outside array (`docs/IDEAS.md` §2), so an alternate state is still
  *evaluated* by putting it on the objects. *Seam*: the state vector and its grouped functions (§5.4)
  are where shapes already live; a struct-of-arrays form feeds batch evaluation — preferred over a numpy
  record array, whose layout numpy's own docs warn has poor cache behavior. A `msgspec.Struct` creates
  about 4x faster than an attrs instance and a mypyc- or Cython-compiled class runs 1.5-5x faster (both
  from the source), and free-threaded CPython (PEP 703, an experimental 3.13+ build) is the enabler for
  true in-process parallel multi-state evaluation, with the caveat that C extensions can re-enable the
  GIL ([msgspec](https://jcristharif.com/msgspec/benchmarks.html),
  [mypyc](https://mypyc.readthedocs.io/en/latest/introduction.html),
  [PEP 703](https://peps.python.org/pep-0703/)). The warning stands: a second authority for state (a
  flat vector engine) gave wrong numbers before (§8).
- **The learned when-to-cache model** (layer: decision). A model trained on observed history — memory
  and time against evaluation count and state-object count — that chooses when to cache and which
  reference type to use, by incremental fitting (sklearn's `partial_fit`) or fuzzy logic. The **fuzzy /
  model cache chooser** is the same layer: it decides both *whether* a value is cached and *which* tier
  holds it. *Seam*: the cost x hit-rate heuristic and its per-function timing (§5.3) are the training
  signal; a strong non-learned baseline — W-TinyLFU and cost-aware GreedyDual-Size (§5.3) — must be
  beaten first, since learned policies (LeCaR, LRB) win only in narrow regimes (a small cache versus the
  working set, CDN traffic), not in general, and add real overhead. The practical learner is incremental
  fitting on observed history, sklearn's `partial_fit` on an `SGDRegressor`
  ([LeCaR](https://www.usenix.org/conference/hotstorage18/presentation/vietri),
  [sklearn SGD](https://scikit-learn.org/stable/modules/sgd.html)).
- **Weakref-held global references and state in the graph** (layer: lifetime). Keep the central registry
  of references and state weakly, so an entry vanishes when its object is collected and the registry
  never pins an object alive. This is the studied optimal for the ownership split of §3.2: a
  `WeakValueDictionary` drops its entry the moment the referent is collected, so the registry tracks live
  objects without pinning them and the leak that forced `_reap` to pop a per-root table cannot recur; a
  slotted state object must list `'__weakref__'` in `__slots__` to be weak-referenceable
  ([weakref](https://docs.python.org/3/library/weakref.html)). *Trigger*: a long session or notebook
  where the per-class and per-root stores would otherwise grow.
- **Prediction: a learned stand-in for a large black box** (layer: decision/learning). An expensive
  procedure (FEA, CFD, a nested solve) gets a surrogate fitted from the problem's unknowns and inputs to
  the fields it wrote, both known exactly; inside the observed domain it answers with an error estimate,
  outside it the real one runs and joins the record. *Trigger*: a procedure of 100 ms or more inside a
  solve (`docs/IDEAS.md` §9); prior art in `engforge_structures/prediction.py`, which tests its domain
  with an unseeded draw (against rule 2) and must be reworked.
- **State identity and key schemes** (layers: caching, lifetime). engforge keys state in three places,
  and random versus ordered is a different answer in each (measured study: `sandbox/keys/study.md`).
  *In process* (now): a component's counted integer uid and each `(uid, field)`'s dense gid already
  index numpy arrays and can be laid out upstream-first, so keep them **ordered and dense** — the key is
  the array offset and a random id buys nothing, while the write sink still looks a reader up by the
  `(uid, name)` tuple. *Across processes* (research): a per-process counter is not stable and Python's
  `str` hash is salted per process, so a shared key must be **deterministic** — a structural key (the
  root-relative path the graph already gives, plus the class) with a content hash of the state it reads,
  composed as a **Merkle tree** over the component subtree so a write rehashes only the O(depth) path to
  the root, with canonical float bytes (fold `-0.0`, normalize NaN, fixed byte order) and keyed blake2b
  for a shared identity or xxhash for in-process speed. Such a key is effectively random, which spreads
  load in a sharded store (avoiding the hot partitions monotonic keys cause in DynamoDB / Bigtable /
  Spanner) but costs B-tree insert locality in the local SQLite-backed `diskcache`; on Redis Cluster a
  hash tag `{system_id}` co-locates one system's keys for pipelined reads and local invalidation
  ([RFC 9562](https://www.rfc-editor.org/rfc/rfc9562.html),
  [Redis Cluster](https://redis.io/docs/latest/operate/oss_and_stack/reference/cluster-spec/),
  [Spanner keys](https://cloud.google.com/spanner/docs/schema-design)). *Records*: `Result.id` is a
  uuid4 today; a time-ordered id (UUIDv7 or ULID) sorts and merges records across parallel workers and
  gives k-sorted insert locality, so it is the better record id unless records ever become a sharded
  store's partition key ([ULID](https://github.com/ulid/spec)).

## 7. Runtime and JIT approaches

A thread that cuts across the horizons: compiling hot work just in time, at two levels — engforge's own
just-in-time compile of a problem (next), and language- and runtime-level compilation (research). Both
are weighed against the same breakdown: an evaluation runs at 8-51x its raw floor (`study.md`, "The
headline table"; 794807b), the write path is 31-63% of it (`study.md`, "Where an evaluation goes"), a
full compile runs at every open (16-54% of a cheap call), and a march pays 18.9 us a rate against a
2.3 us floor (`sandbox/speed/p4_march.out`).

### 7.1 engforge's own JIT (horizon: next)

Compile or recompile a problem's structure when it is needed, keyed by the two stamps (§2): the plan is
rebuilt only when `graph.structure` moves, never per evaluation.

- **The compiled plan kept per arrangement** (§5.1) is the first tier: build the plan once, hold it and
  its sub-problems, and skip verify and `compile()` on a repeat open.
- **Generated straight-line evaluation paths** are the second tier. A measured prototype
  (`sandbox/speed/gen_proto.py`) generates a solve's evaluation and a march's rate once per arrangement
  as straight-line Python from the engine's own structures — every object and function a closure value,
  so no user text enters the source. It keeps the engine's write, change log and check pass and raises a
  fallback when the structure moves. It matched the engine bit for bit (5 x on the spool, 4 (t, x) on
  the tanks, the whole state after each call): a spool evaluation -37% keeping the engine's write, -62%
  with the write path resolved; a two-tanks rate -51% / -65% (`study.md`, "A problem compiled into
  generated straight-line functions"; 794807b).
- **Tiering by hotness.** Generation costs 0.3-1 ms and pays back after about 27-33 evaluations, so the
  engine interprets first (its own path) and generates once an arrangement is hot — a 7-evaluation solve
  needs the code kept across opens (§5.1), a 614-rate march repays it in one call — exactly how a JIT
  tiers up.
- **Bit-identity.** By construction: the generated path keeps the engine's write, log and structure
  test and hands the evaluation back to the engine on any move, so it is opt-in and checked bit for bit
  against the Python path. Measured study: `sandbox/runtime/study.md`.

### 7.2 Language- and runtime-level compilation (horizon: research)

Verified against primary sources on 2026-12-22. Each is weighed for what it speeds, its constraints and
whether it can stay bit-identical; a measured study on engforge's own hot paths lands at
`sandbox/runtime/study.md`.

- **The specializing interpreter is a free, semantics-preserving win** and the case for keeping engforge
  on a modern CPython: PEP 659 (final, 3.11) quickens hot bytecodes with inline caches and no language
  change, so it speeds the interpreter-bound write path at no cost and bit-identically
  ([PEP 659](https://peps.python.org/pep-0659/)). **Do not plan around an in-tree CPython JIT**: the
  copy-and-patch JIT (PEP 744) is experimental and opt-in, and the Steering Council paused it in 2026
  with PEP 836 withdrawn, so it is slated to leave CPython main
  ([PEP 744](https://peps.python.org/pep-0744/),
  [SC announcement](https://discuss.python.org/t/an-announcement-from-the-steering-council-regarding-the-jit-project/107638)).
- **Two supported parallelism routes** for independent problem evaluations (§5.6), each keeping a
  point's answer bit-identical: free-threaded CPython (PEP 703 final; PEP 779 officially supported in
  3.14) gives true in-process threads at a single-thread penalty of ~5-10% (from the source) and needs
  free-threaded C-extension wheels; subinterpreters (PEP 734, `concurrent.interpreters` and
  `InterpreterPoolExecutor` in 3.14) give isolation without separate processes but still pickle a task's
  args and results ([PEP 779](https://peps.python.org/pep-0779/),
  [PEP 734](https://peps.python.org/pep-0734/)).
- **A cheaper mapping mode.** `sys.monitoring` (PEP 669, 3.12) is near-zero when an event is inactive, a
  better base than monkeypatching `__getattribute__`; the honest cost is that observing reads and writes
  means instruction-level monitoring (decoding `LOAD_ATTR` / `STORE_ATTR`), which is not free once
  enabled ([PEP 669](https://peps.python.org/pep-0669/)).
- **Compiling the numeric leaves, not the mutation machinery.** PyPy's tracing JIT reports ~3.2x on pure
  Python (from the source) but scipy / C-extension compatibility is the binding constraint and must be
  proven ([PyPy](https://www.pypy.org/)). Numba compiles numeric array/scalar code, not arbitrary
  objects, and its `@cfunc` yields a compiled rate for a stepper that stays in C — `numbalsoda` or
  `diffrax`, since `scipy.solve_ivp` does not accept a `LowLevelCallable`
  ([Numba cfunc](https://numba.readthedocs.io/en/stable/user/cfunc.html),
  [numbalsoda](https://github.com/Nicholaswogan/numbalsoda)). JAX needs a pure `x -> residual`, which
  live mutation, signals and procedures violate, so it is opt-in per pure component at most
  ([JAX gotchas](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)). These numeric
  paths are a different arithmetic, so each is opt-in and checked against the engine (not bit-identical
  in general, as the batch path already shows).
- **Compiling the engine itself** (mypyc, Cython; the pydantic-core Rust precedent, 1.5-5x from the
  source) fits the hot, stable write sink and change log — the same operations, so bit-identical — but a
  compiled extension type has a fixed C layout, which makes monkeypatching and the `__getattribute__`
  mapping hook much harder, so the dynamic machinery stays plain Python
  ([mypyc](https://mypyc.readthedocs.io/en/latest/introduction.html),
  [Cython](https://cython.readthedocs.io/en/latest/src/quickstart/overview.html)).
- **A getter transpiled from its access row.** The access map makes one thing possible the others
  cannot: a getter whose row the default-deny rule fully follows reads only known scalar fields, so it
  could be transpiled to an array-indexed compiled function (Numba), opt-in and checked against the
  Python getter for bit-identity — the compiled form of §7.1's generated paths, at getter grain.

## 8. Not on the roadmap

- **A model's live state in an external store** (Redis, Ray's object store). Every read would pay a
  round trip of 0.1 ms or more against 0.05 us for a field and 0.30 us for a property in process
  (`review_B.md`; 12-20), and a spool evaluation reads 7 getters in 43.7 us. A second authority for
  state read 2-4x slower behind a block before and needed every model rewritten (record row 129).
- **A process pool or Ray by default.** Seven of the gate board's eleven models take 0.6 s or less; a
  repeated spool solve (1.41 ms) or an eval (279 us) costs less than the ~3 ms a task took to
  serialize before a worker's 1.8-4.4 s warm-up, and a fresh spawn pool on a trivial model ran at
  0.12-0.17x (`docs/SCALING.md`; `docs/ENGFORGE_1.0.md` Part VI.4; pre-1.0). Points run apart also
  start their unknowns differently, which rule 1 forbids by default.
- **A second engine** — a flat state vector as the authority, a compiled graph engine beside the real
  one, JAX, CasADi or sympy as the model. Past attempts never reached the real path or gave wrong
  numbers reported as success: a static scanner mapped 68 of 254 adversarial shapes complete but wrong,
  an ask/tell kernel's adversarial rounds found 12, 19, 17, 6 and 3 wrong numbers, and JAX and CasADi
  have no truth value for `if` (`docs/IDEAS.md` §11, "Dropped"; record 4.7, 4.10). The generated paths
  of the compiled-plan work are not a second engine: they keep the engine's write and log and hand back
  to its path.

## 9. Idea map (horizon x layer)

Every forward-looking idea, placed once. Layers: access, caching, decision, lifetime, compile.

| idea | horizon | layer | section |
|---|---|---|---|
| Compiled plan kept per arrangement (compile root + sub-problems + checks up front) | Next | compile | 5.1 |
| Grouped access and caching (the bridge) | Next | access | 5.4 |
| Upstream-first reference ordering (warm before read) | Next | access + caching | 5.5 |
| State-key memo (`cache="state"`) | Next | caching | 5.2 |
| Hotcache: in-memory (`cachetools`/`expiringdict`) + on-disk (`diskcache`) | Next | caching | 5.3 |
| Cost x hit-rate heuristic + per-function perf/mem hooks (modes or sampling) | Next | decision | 5.3 |
| Parallel problems (local processes, then Ray) | Next | lifetime | 5.6 |
| Distributed caching: Ray object store + Redis (separate state / property keys) | Research | caching | 6 |
| Grouped access with matrix/array state storage | Research | access + lifetime | 6 |
| Topological / locality ordering (KD/oct-tree framing) | Research | access | 6 |
| Learned when-to-cache: sklearn on history | Research | decision | 6 |
| Fuzzy / model cache chooser (when + which ref type) | Research | decision | 6 |
| C state structure / defer state from attrs / classmethod state-op API / async multi-state | Research | lifetime + compile | 6 |
| Weakrefs to state objects | Research | lifetime | 6 |
| References / state in the graph (global refs) | Research | lifetime | 6 |
| Prediction: learned surrogate for a large black box | Research | decision | 6 |
| Generated straight-line evaluation paths (JIT, hotness-tiered) | Next | compile | 7.1 |
| Specializing interpreter / modern CPython (free; no in-tree PEP 744 JIT) | Now | runtime | 7.2 |
| Free-threading / subinterpreters for parallel points | Research | lifetime | 7.2 |
| `sys.monitoring` for a cheaper mapping mode | Research | access | 7.2 |
| Compiled numeric leaves (Numba, numbalsoda / diffrax, JAX) | Research | compile | 7.2 |
| Compiled engine core (mypyc / Cython) | Research | compile | 7.2 |
| Getter transpiled from its access row | Research | compile | 7.2 |
| State identity and key schemes (dense ints; content/Merkle hash; UUIDv7 records) | Now + Research | caching + lifetime | 6 |

## 10. Appendix — the historical record

The performance and consolidation work from 2026-12-02 to 2026-12-22, with each item's measured
before/after and whether answers stayed bit-identical. Chronological; measured on trees since rewritten
(direction, not size, across trees).

**Earlier foundations (12-02 to 12-10).** One change hook, declarations built once per problem, one
evaluation per distinct x: the gate's timing problems 51.0 / 104.5 / 416.8 to 5.6 / 7.9 / 41.4 ms;
fuzzing found 0 differences in 3,000 programs (`engforge-gate/gate/p0_before`, `p3c`; record 2.1). The
instance graph routing each write to the open problems holding the object: 8,000 members appended one at
a time 10.6 to 0.10 s; 0 of 400 random interleavings wrong (192 of 200 before)
(`docs/ENGFORGE_1.0.md`). A march recording rows only at its output times: 10 s at dt 0.01 gave 1,001
rows (5,012 before) in 423 ms, states bit for bit `solve_ivp(t_eval=...)`. Square steady systems to
`scipy.optimize.root`: 6.6 / 9.1 / 40.7 to 4.9 / 7.0 / 25.2 ms, moved on purpose to machine precision
(nested d 8.999999957 to 9.000000000).

**References bound once per arrangement (12-13/14).** Every open used to walk the whole system (compile
57.5% of a first fresh solve; the nested Plant bound 19 times a solve). With the binding kept: repeated
solves design -44%, network -31%, nested -21%, multipoint -49%, stochastic -25% (ledger 0.10); oracle
bit-identical, the verify leg rebuilding each kept binding.

**The write path: engine writes, passes laid out once, fused calls (12-14).** Reading and writing state
was 58-61% of an evaluation. With the kept bindings: repeated solves -52 / -44 / -28% (design 3,099 to
~1,505 us); a rate evaluation 91.9 to 71.0 us (`engforge-gate/review/rate_ab.txt`). Oracle
bit-identical; adversarial reviews found wrong-number paths in the first versions, each fixed with a
regression test and gated again (ledger 0.10).

**Cached getters invalidated by what they read (12-16/17).** Accuracy first: a sibling in a plain field
went stale inside an open problem (16.0 where 17.0 is right). Fixed; a hit in a problem 945 to 370 ns,
outside one 673 to 365 ns (ledger C.10). Of 799 hits recomputed under the suite, none was stale.

**The settle in blocks, laid out once per class arrangement (12-19).** A blind settle repeats whole
passes (fixed_point 333 an evaluation). In blocks: fixed_point 7,968 passes to 42 plus 7,958 loop
rounds, kitchen 597,366 to 298,859 (ledger C.10). Plain mode stayed bit-identical; of 33 block cases
29-30 were, two are pinned by tests as listed changes (Bistable rests at a = -1.2992; Ringing stops at
NaN).

**The access map in numpy, once per class arrangement (12-19/20).** Four places resolved the same rows.
One map: 0.27-0.74 ms on the ready models against 13-190 us for the Python resolution, 33 vs 38 ms at
rod n = 1,000; solves ~2% slower, inside the spread (`sandbox/access_map/BUILD.md`). Pass counts and
every settle mode bit-identical (ledger C.10).

**Cheap object builds (12-20/21).** The random default name read its word lists once and the logger is
made only when a message passes the level: `Part()` 248.9 to 31.9 us, `Host()` 496.7 to 67.8 us
(`sandbox/robust/notes_R1.md`); oracle bit-identical.

**Removals and small wins (12-14 to 12-17).** The reliability tiers, probes, card, profile, the
settling-order trial, the engine's second code paths, and the advisory layer (3,483 lines, no example
used): first solves A/B -4.6 / -2.1 / -12.9%, oracle bit-identical (ledger C.10). Cuts that cannot
change a bit (the logger checks its level; the evaluator skips the weighted sum): first solves -3.4 /
-5.8 / -7.0%, nfev identical (`engforge-gate/final/ab.txt`).

**The long view.** The gate's timing problems went from 51.0 / 104.5 / 416.8 ms (12-02) to 4.9 / 6.7 /
23.2 ms (12-14) and 3.8 / 4.6 / 15.9 ms (12-21) (`engforge-gate/gate/p0_before/perf.txt`, `sw.log`,
`R2_live.log`). The board of 11 model tests went from 762.7 s (12-14) to 267.5 s (12-21), though
control_gains dropped one of three conditions on 12-19; the other ten went from 66.7 to 43.8 s. Single
runs, and gates on the same engine differ by 14-22%: direction only.

## 11. Sources (external research)

External claims cited above are linked inline at the point they are used; this is a consolidated index.
Every external number is marked "from the source" where it appears and is never engforge's own
measurement. Verified 2026-12-22.

- Incremental / self-adjusting computation: [Salsa](https://salsa-rs.github.io/salsa/),
  [Adapton (PLDI 2014)](https://people.mpi-sws.org/~hammer/adapton-pldi2014.pdf),
  [Build Systems à la Carte (ICFP 2018)](https://www.microsoft.com/en-us/research/uploads/prod/2018/03/build-systems-a-la-carte.pdf),
  [Acar, self-adjusting computation](https://www.csd.cmu.edu/sites/default/files/phd-thesis/CMU-CS-05-129.pdf).
- OpenMDAO: [framework paper (SMO 2019)](https://doi.org/10.1007/s00158-019-02211-z),
  [setup stack](https://openmdao.org/docs/latest/theory_manual/setup_stack.html),
  [relevance](https://openmdao.org/docs/latest/_srcdocs/packages/utils/relevance.html),
  [N2](https://openmdao.org/docs/latest/features/model_visualization/n2_details/n2_details.html),
  [MPI theory](https://openmdao.org/docs/latest/theory_manual/mpi.html).
- Cache policy: [TinyLFU](https://arxiv.org/abs/1512.00727),
  [GreedyDual-Size](https://www.usenix.org/legacy/publications/library/proceedings/usits97/full_papers/cao/cao_html/cao.html),
  [LeCaR](https://www.usenix.org/conference/hotstorage18/presentation/vietri),
  [LRB (NSDI 2020)](https://www.cs.princeton.edu/~wlloyd/papers/lrb-nsdi20.pdf),
  [sklearn SGD](https://scikit-learn.org/stable/modules/sgd.html).
- Locality ordering: [reverse Cuthill-McKee](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.reverse_cuthill_mckee.html),
  [METIS](https://svn.alcf.anl.gov/repos/libs/METIS/manual/manual.pdf),
  [Z-order curve](https://en.wikipedia.org/wiki/Z-order_curve),
  [cache-oblivious search trees](https://www.cs.au.dk/~gerth/papers/soda02.pdf).
- Ray: [objects](https://docs.ray.io/en/latest/ray-core/objects.html),
  [zero-copy serialization](https://docs.ray.io/en/latest/ray-core/objects/serialization.html),
  [task overhead](https://docs.ray.io/en/latest/ray-core/tips-for-first-time.html),
  [actors](https://docs.ray.io/en/latest/ray-core/actors.html).
- Redis: [client-side caching / tracking](https://redis.io/docs/latest/develop/reference/client-side-caching/),
  [eviction](https://redis.io/docs/latest/develop/reference/eviction/),
  [latency](https://redis.io/docs/latest/operate/oss_and_stack/management/optimization/latency/),
  [pipelining](https://redis.io/docs/latest/develop/using-commands/pipelining/),
  [cluster spec](https://redis.io/docs/latest/operate/oss_and_stack/reference/cluster-spec/).
- Local cache libraries: [diskcache](http://www.grantjenks.com/docs/diskcache/cache-benchmarks.html),
  [cachetools](https://cachetools.readthedocs.io/en/latest/),
  [expiringdict](https://github.com/mailgun/expiringdict).
- State representation: [msgspec](https://jcristharif.com/msgspec/benchmarks.html),
  [mypyc](https://mypyc.readthedocs.io/en/latest/introduction.html),
  [Cython](https://cython.readthedocs.io/en/latest/src/quickstart/overview.html),
  [numpy structured arrays](https://numpy.org/doc/stable/user/basics.rec.html),
  [weakref](https://docs.python.org/3/library/weakref.html).
- Runtime / JIT (status 2026-12-22): [PEP 659](https://peps.python.org/pep-0659/),
  [PEP 744](https://peps.python.org/pep-0744/),
  [Steering Council JIT announcement](https://discuss.python.org/t/an-announcement-from-the-steering-council-regarding-the-jit-project/107638),
  [PEP 703](https://peps.python.org/pep-0703/), [PEP 779](https://peps.python.org/pep-0779/),
  [PEP 734](https://peps.python.org/pep-0734/), [PEP 669](https://peps.python.org/pep-0669/),
  [free-threading HOWTO](https://docs.python.org/3/howto/free-threading-python.html),
  [PyPy](https://www.pypy.org/), [Numba cfunc](https://numba.readthedocs.io/en/stable/user/cfunc.html),
  [numbalsoda](https://github.com/Nicholaswogan/numbalsoda), [diffrax](https://docs.kidger.site/diffrax/),
  [JAX gotchas](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html),
  [pydantic](https://pydantic.dev/docs/validation/latest/get-started/why/).
- Key schemes: [RFC 9562 (UUIDv4/v7)](https://www.rfc-editor.org/rfc/rfc9562.html),
  [RFC 6962 (Merkle trees)](https://www.rfc-editor.org/rfc/rfc6962), [ULID](https://github.com/ulid/spec),
  [KSUID](https://github.com/segmentio/ksuid), [SQLite rowid](https://www.sqlite.org/rowidtable.html),
  [DynamoDB partition keys](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/bp-partition-key-uniform-load.html),
  [Bigtable schema](https://cloud.google.com/bigtable/docs/schema-design),
  [Spanner schema](https://cloud.google.com/spanner/docs/schema-design),
  [hashlib BLAKE2](https://docs.python.org/3/library/hashlib.html), [xxHash](https://xxhash.com/),
  [IEEE-754 (Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html),
  [hash-consing](https://usr.lmf.cnrs.fr/~jcf/ftp/publis/hash-consing2.pdf).
