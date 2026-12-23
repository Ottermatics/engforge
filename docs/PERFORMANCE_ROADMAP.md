# engforge performance roadmap

The case for engforge's performance work: what is done and what it bought, where each item stands,
and what comes next. Every number names its source and the tree or date measured (dates are 2026).

**In short.** The work so far cut the engine's own cost with answers unchanged (repeated cheap solves
-25 to -51%, kept bindings and the write path together, a rate evaluation 92 to 71 us, object builds
about 8x), fixed a stale cached value, and paid measured costs for accuracy (section 1). What remains
is mostly a full compile at every problem opened (16-54% of a cheap call) and the evaluation itself
(12x its raw floor on the spool and network, 6-51x across the measured paths whose evaluation runs no
child or step solve; mostly the write path). The largest single lever, the march step cap, moves
numbers, so the default keeps it and `dt="adaptive"` lifts it where a model asks (4.9, 5.8).

**Sources.** `sandbox/`, `docs/` and `engforge/` are in this repository. Three local records are not:
`engforge-gate/` (`C:/Users/Sup/engforge-gate`: gate logs, probes, the timing harness), "ledger"
(`C:/Users/Sup/.claude/plans/hey-we-were-in-foamy-meadow.md`, by section, lines as of 12-21) and
"record" (`C:/Users/Sup/.claude/plans/engforge-1.0-record-and-remaining-work.md`). Trees before 12-21
have since been rewritten, so across trees the figures show direction, not size. The *timing
problems* (`engforge-gate/ci/perf.py`: spool design, balanced network, nested Plant) take the best of 5
with a fresh system built in each timed call, one run per gate. The *oracle* (18 cases, 33 in the
settle modes; 16 cases for the bit-identity claims dated 12-14) holds full-precision answers, each
solver call's nfev, nit and njev, and a hash of every (x, f) and (t, y, dy) handed to scipy;
*bit-identical* means all of it equal. The *verify leg* reruns the suite with the cache audit on (each
cached hit recomputed and compared) and `ENGFORGE_VERIFY=jit` (each kept binding checked against a
fresh one).

## 1. What engforge trades for what

engforge is built for **accuracy** and for **ease and clarity of definition**, and it pays for both
with **performance** and with **complex state management** inside the engine.

- **Accuracy.** No silent wrong number, within stated limits (a list or array changed in place, a
  component held in a list or dict, state kept outside fields, an optimizer's false success): where
  the engine cannot know something it refuses or stops, naming the fix; what it infers from the access
  map either checks itself or stays off. A wrong guess may cost time, never a value.
- **Ease and clarity of definition.** A model is plain Python classes (fields, properties, slots,
  signals, solver and time declarations). A verb builds a problem, a value you call, step or open. A
  run logs every change it makes; `eval` and `simulate` put it back by default, `solve` and `search`
  keep their answer, and `revert=` says either way.
- **The price.** Every evaluation goes through the engine's protocol: the unknowns written through
  references and logged for put-back, the signals and procedures settled and checked, the answer read
  back through references; each point's row recorded. Problems open, compile and close around that.
  This state machinery makes the put-back exact and nesting safe, and on cheap models it is most of the
  cost: a repeated spool solve takes 1.41 ms, scipy driving the same getters with no engine 55 us
  (`sandbox/speed/p1_cheap_solve.out`; 794807b, 12-21).

**Rules for every performance change.**
1. Answers stay bit-identical (the oracle), or the change is opt-in and its moved numbers are listed.
2. Anything inferred checks itself, or is opt-in: a wrong inference costs passes, never a value.
3. Timings are compared by an interleaved A/B in both orders; in one A/B the rounds varied by 2.0-6.6%
   (ledger C.10, lines 2247-2248; 12-19), in others by 0.3-4.6%
   (`engforge-gate/agents/k5/build/notes_F.md`, item 6).
4. No second engine, and no new concept where an existing one serves.

**What accuracy has cost, measured**, accepted on purpose: the strict settle, gated with the
discarded-input check on the rows, raised fixed_point's board time from 0.2 to 0.6 s
(`engforge-gate/gate/k3a_full/` to `k3c_full/m_board.txt`; 12-17, single runs); cache registration
(4.3) made a miss after a read field is written 2,830 to 4,170 ns (ledger C.10, lines 923-927; 12-17);
the Trace rework with saturating integrator limits cost a march's rate +1.4% (old tree first) and
+1.9% (new tree first) (`sandbox/trace/ab_trace2.out`, `ab_trace2_swapped.out`; 12-20), and +1.0%
after the limit check returns at once where nothing is limited (ledger C.10, line 2407; no saved
output); a class value overriding an inherited field is copied per instance, a 1000x1000 array 0.28 ms
shared to 1.97 ms and 8 MB each (ledger C.10, line 1561; 12-17).

## 2. Status at a glance

| item | status | the case, with its headline number | next step |
|---|---|---|---|
| 4.1 references bound once per arrangement | done | repeated solves -44 / -31 / -21% (design / network / nested); multipoint 961 walks a solve to 4 | keep the whole compiled plan too (5.1) |
| 4.2 engine writes, passes laid out once, fused calls | done | with 4.1, repeated solves -52 / -44 / -28% (design 3,099 to about 1,505 us), its own share about -14 / -19 / -9% (computed); a rate evaluation 91.9 to 71.0 us (the 12-14 build's net) | generated paths (5.2) |
| 4.3 cached getters invalidated by what they read | done | a stale value (16.0 for 17.0) fixed; a hit in a problem 945 to 370 ns | `cache="state"` (5.4) |
| 4.4 the settle in blocks, laid out once per class arrangement | done, two listed changes | fixed_point 7,968 passes to 42 passes and 7,958 loop rounds (board unchanged, 0.6 s); kitchen 597,366 to 298,859 passes (board 11.5 to 9.8 s, single runs) | structure-aware solving (5.8) |
| 4.5 access map in numpy, once per class arrangement | done | one map shared by three consumers; 0.27-0.74 ms a map on the ready models (13-190 us before), 33 against 38 ms at rod n = 1,000; solves about 2% slower | derivative sparsity (5.8) |
| 4.6 cheap object builds | done | `Part()` 248.9 to 31.9 us | none |
| 4.7 removals and small wins | done | first solves -4.6 / -2.1 / -12.9% and -3.4 / -5.8 / -7.0% | none |
| 4.8 earlier foundations | done | timing problems 51.0 / 104.5 / 416.8 to 4.9 / 7.0 / 25.2 ms (12-02 to 12-10) | none |
| 4.9 `dt="adaptive"` | built, opt-in | a 10 s control_gains march 466.2 to 61.3 ms with steps up to 0.1, rows within 8.4e-8; with no step limit 344 rates where the cap takes 6,014 | none: the default stays capped (5.8) |
| 5.1 compiled plan kept per arrangement | designed | compile is 473 of 1,405 us (34%) of a repeated spool solve, as on 12-14; multipoint 381 compiles, 47.8 of 99.2 ms | build it, tests first |
| 5.2 generated evaluation paths | prototyped and measured, not built | bit for bit; a spool evaluation -37%, a tanks rate -51% | build in the drivers after 5.1 |
| 5.3 small fixes | designed | a Jacobian at n = 10: 10 of 21 evaluations (34% of the call) only find driven inputs | one change set each |
| 5.4 child runs remembered by state | designed | hits: Plant 33%, kitchen 19.8%, four models 0.9-2.1% | scope it to one solve |
| 5.4 `cache="state"` | designed | stochastic's `xi`: about 305 ms of 3.11 s (9.8%) | opt-in after 5.2 |
| 5.4 procedures replayed | idea | not measured | measure how often they repeat |
| 5.4 a shared store (Redis) | defined, not built | round trip not measured; no hits across runs on the ready models | measure a local round trip |
| 5.5 parallel problems | defined, not built | 2.7-3.6x on 4-8 workers for points of 0.5 s or more (pre-1.0 tree) | re-measure on today's tree |
| 5.6 prediction for large black boxes | defined, not built | nested runs of 0.1-0.4 s meet its trigger; no surrogate fitted | the seam, after 5.4 and 5.5 |
| 5.7 batch evaluation | designed | raw probes 2-111x from 10 points; the rod's Jacobian 1.9 against 350 ms | the go/no-go slice |
| 5.8 the march's check once per moved set | measured 12-14, deferred | -18% of a rate evaluation, same J and x | a decision; opt-in only (the record recommends it stay off) |
| 5.8 structure-aware solving | deferred, trigger met | the 200-cell rod takes nfev 415 = 2n+15 | colour the rod |

Counts: 8 done, 1 built but not default, 1 prototyped, 5 designed, 3 defined but not built, 2 deferred,
1 idea. *Defined, not built* is `docs/IDEAS.md`'s term; *deferred* is the record's (section 4).

## 3. Where the time goes

From the speed study in `sandbox/speed/` (`study.md`, "The headline table"; 794807b, 12-21; serial
runs, min over n), which refreshes this section when its scripts are rerun. A *marginal evaluation* is
one more evaluation inside the open problem; the *raw floor* runs the same getters with no engine.

| path | per call | evaluations | marginal evaluation | raw floor | where it goes | source (794807b, 12-21) |
|---|---|---|---|---|---|---|
| spool design (2 equations, 2 unknowns, `scipy.optimize.root` hybr), one system | 1.41 ms (fresh 2.99) | 7 | 43.7 us | 3.6 us | a full compile of 473 us (fresh 1,913), 34% of the call (28.5% traced) | `p1_cheap_solve.out` |
| balanced network, one system | 2.38 ms (fresh 3.82) | 27 | 46.4 us | 4.0 us | compile 381 us | `p1_cheap_solve.out` |
| `Two.eval()()`: open, evaluate, close | 279 us (fresh 452) | 1 | - | 0.30 us (the read) | open, close and build 58%, compile 18% (traced shares) | `p2356.out` |
| `Problem.jacobian`, n = 3 / 10 | 1.39 / 1.84 ms | 7 / 21 (2n+1) | 35.2 / 62.0 us | 4.8 / 5.3 us | n evaluations only find driven inputs; compile 748 / 815 us, 54 / 44% of the call | `p2356.out` |
| multipoint, one site (a child eval per candidate) | 99.2 ms | 95 | 949 us | 1.7 us | 381 full compiles, 47.8 ms | `p2356.out` |
| two tanks march, 1 s at dt 0.01 | 30.1 ms | 614 rates | 18.9 us | 2.3 us | of 18.5 ms fixed: RK45 about 8 ms (from its floor); the rest, about 10 ms, is the march loop, the 101 rows, points and compile (derived) | `p4_march.out` |
| nested Plant | 17.0 ms | 18 child solves | 943 us a child | - | children 86%; 19 compiles, 3.4 ms | `p7_child_ab.out` |
| kitchen | 9.95 s | 288,704 rates | 16.9 us a rate | 1.9 us | the step cap: hand-written marches at the same cap take 5.0 s | `p7_child_ab.out` |
| control_gains, small search | 35.2 s | 577,344 rates | 40.5 us a rate | 6.9 us | in a rate: getters 20%, scatter 19%, settle check 16% | `p7_child_c.out` |

The write path dominates an evaluation: on the spool the evaluator's own work is 26%, the settle 24%,
the change log 17%, writing x through references 14% and the model's getters 12% (study.md, "Where an
evaluation goes"). A full compile runs at every open even with the binding kept: 77-815 us (1.7-1.9 ms
fresh), 16-54% of a cheap call (study.md, "Where a call goes", "Reading (a)"). The step cap sets the
marches' cost (5.8).

**The long view.** The gate's timing problems went from 51.0 / 104.5 / 416.8 ms (12-02) to 4.9 / 6.7 /
23.2 ms (12-14) and 3.8 / 4.6 / 15.9 ms (12-21) (`engforge-gate/gate/p0_before/perf.txt`, `sw.log`,
`R2_live.log`). The board of 11 model tests went from 762.7 s (12-14) to 267.5 s (12-21), but
control_gains (84-91% of it) dropped one of three conditions on 12-19 (ledger C.10, line 2399); the
other ten, unchanged but for spelling, went from 66.7 to 43.8 s (-34%; sums computed here). These are
single runs, and gates on the same engine differ by 14-22% (`k5n_full` against `k5n_live`, 12-19):
direction only.

## 4. Done

### 4.1 References bound once per arrangement
A problem's references come from one walk of the system (`binding.bind`), made once per arrangement of
objects and options and kept on the system, 8 at most (docs/GUIDE.md, "What a solve costs"). **Case:**
every open used to walk the whole system: compile was 57.5% of a first solve on a fresh object (3,420
us), and the nested Plant bound 19 times a solve (ledger 0.2, row 2; 12-13); a kept binding serves the
same object solved again (a fresh object still binds). **Bought:** with the same object solved again,
design -44%, network -31%, nested -21%, multipoint -49%, stochastic -25% (ledger 0.10, lines
2951-2957; 12-14); multipoint's walks per solve 961 to 4, passes and scipy calls unchanged
(`engforge-gate/review/workloads_*.txt`, line 14). **Answers:** oracle bit-identical; the verify leg
rebuilds each kept binding and compares. Listed change: inner problems share the outer references.

### 4.2 The write path: engine writes, passes laid out once, fused calls
Built on 12-14: `configuration.engine_write` writes a plain field straight into `__dict__`, keeping
every write's bookkeeping (docs/GUIDE.md, "What a solve costs"); a change log closes without sorting;
the pre pass and a march's rates are laid out once per build; later that day, the fused calls (a
plain-to-plain write goes straight to `graph.written`). **Case:** reading and writing state was 58-61%
of an evaluation (ledger 0.2, row 3; 12-13). **Bought:** measured only together with the kept bindings
(4.1), on a tree built after them and before the fused calls, against `frozen/sw` (the tree the 12-14
build started from, after the small wins of 4.7): repeated solves -52 / -44 / -28% (design 3,099 to
about 1,505 us), transients -25 / -24 / -15% (control_gains 10 s simulate, kitchen, system_id march)
(ledger 0.10, lines 2962-2975). The write path's own share is then about -14 / -19 / -9% (computed
from the two ratios, assuming the same baseline; not measured). The 12-14 build's net, from `sw` to
`r9b` with the fused calls: repeated solves -51 / -43 / -25% (3.19 / 4.64 / 23.9 to 1.58 / 2.63 / 18.0
ms; ledger 0.11.2, row 2), and a rate evaluation 91.9 to 71.0 us (`engforge-gate/review/rate_ab.txt`),
which the ledger credits to the laid-out pre pass, the rate plan and the fused calls (0.11.4, item 2).
**Answers:** oracle bit-identical. Adversarial reviews after the gates found wrong-number paths in the
first versions; each was fixed with a regression test and gated again (ledger 0.10, lines 2992-3009,
3052-3055).

### 4.3 Cached getters invalidated by what they read
A `@system_property(cache=True)` value is registered against the addresses its access row reaches and
forgotten when one is written; a getter the rule cannot follow raises a `TypeError` asking for `reads=`
(docs/GUIDE.md, "What a solve costs"). **Case:** accuracy first: a sibling held in a plain field went
stale inside an open problem (16.0 where 17.0 is right), while any write to the object threw the value
away (ledger C.3.3; 12-16). **Bought:** the stale value fixed; a hit in a problem 945 to 370 ns, outside
one 673 to 365 ns (ledger C.10, lines 923-924; 12-17); outside a problem 0.33 us on 12-20, against 0.30
us for a plain property (`sandbox/review/probes/B_timing.out`). **Answers:** none of 799 hits
recomputed under the suite was stale (ledger C.3.3), though the suite runs only 18 cached getters, 7
of them with a known row.

### 4.4 The settle in blocks, laid out once per class arrangement
The pre pass runs in blocks from the access rows (`access.blocks`): what feeds a loop runs once in
order, only a loop's members iterate, and the check pass stays in the declared order, naming a row at
fault. A pass with no step is not checked. The layout is kept per class arrangement. **Case:** a blind
settle repeats whole passes: fixed_point took 333 an evaluation (ledger 0.2, row 5; 12-13).
**Bought:** fixed_point 7,968 passes to 42 plus 7,958 loop rounds; a branchy case nfev 1,240 to 5;
kitchen 597,366 passes to 298,859, its checks of empty passes gone (ledger C.10, lines 2241-2244;
12-19); a march with an empty pass -13.0% a rate, solves +0.5 to +2.0% (lines 2247-2248). On the board
(single runs) fixed_point stayed at 0.6 s and kitchen went from 11.5 to 9.8 s
(`engforge-gate/gate/kn10_full.log`, `k5n_full.log`). Kept, the layout costs a slot-swapping design
+1.5% over six rounds (+3.2% over three), inside the spread, against +18.7% laid out at every build
(`engforge-gate/agents/k5/build/notes_F.md`, item 6; 12-19).
**Answers:** skipping an empty check is exact; the blocks are not bit-identical in general. Plain mode
stayed bit-identical; of 33 block cases 29-30 were, 1-2 were within tolerance, and two listed changes
are pinned by tests: Bistable rests at a = -1.2992 (0.663 in declared order), and Ringing stops at NaN
instead of at the pass cap. Like the root solver (4.8), it moved numbers by default, as listed changes.

### 4.5 The access map, once per class arrangement, in numpy
`access.ArrangementMap` resolves addresses and links as int arrays, and the read, write and output
matrices by gathers over each class's instances; the influence R* = R(I-G)^-1 comes by products to the
fixpoint. The blocks, the discarded-input check and the XDSM read it. **Case:** four places resolved
the same rows (0.33-1.2 ms per root on the ready models, 18.7 ms on the rod at n = 200), and numpy
resolves 4.9-6.7x faster from 800 contexts but 0.2-0.4x on small models (`sandbox/access_map/README.md`
4.2, 4.7; 12-19). **Bought:** one map, 0.27-0.74 ms on the ready models against 13-190 us for the
Python resolution it replaces, and 33 against 38 ms at rod n = 1,000; solves about 2% slower in both
orders, inside the spread (`sandbox/access_map/BUILD.md`; 12-20). **Answers:** pass counts and every
settle mode bit-identical (ledger C.10, line 2403). Its case is one shared map, and scale.

### 4.6 Cheap object builds
The random default name reads its word lists once, and a logger is made only when a message passes the
level. **Case:** each object paid 193 us for its name (76% of a 254 us build) and 21 us for its logger
(`sandbox/review/review_B.md`; 12-20). **Bought:** `Part()` 248.9 to 31.9 us, `Host()` 496.7 to 67.8 us
(`sandbox/robust/notes_R1.md`; 12-21); the timing problems, which build in every call, 4.6 / 5.8 /
17.5 to 4.1 / 4.6 / 16.6 ms (`engforge-gate/gate/trace_live.log` to `R1_live.log`; single runs, which
also span the Trace rework, the layout-key fix, the `run_id` removal and the model layer's other
fixes); oracle bit-identical.

### 4.7 Removals and small wins
Removed on 12-16/17: the reliability tiers, probes, card and profile, the settling-order trial, the
engine's switches with the second path behind each, and three cached decorators (now
`system_property(cache=, save=)`). The first four belonged to an advisory layer (with observation and
inspection, removed later: 3,483 lines) that no example used, with one consumer on by default (ledger
C.2, row 6); that consumer built 576 maps in one multipoint solve (ledger 0.11.2, row 7). First
solves, A/B: -4.6 / -2.1 / -12.9%, oracle bit-identical (ledger C.10, lines 745-755; 12-17). On
12-14, cuts that cannot change a bit (the logger checks its level before formatting; the root solver's
evaluator skips the weighted sum; the moved set compares plain floats) took first solves -3.4 / -5.8 /
-7.0%, with full-precision answers and nfev identical (`engforge-gate/final/ab.txt`; ledger, "Small
wins").

### 4.8 Earlier foundations

| what | bought | answers | source |
|---|---|---|---|
| one change hook; declarations built once per problem; one evaluation per distinct x (12-02) | timing problems 51.0 / 104.5 / 416.8 to 5.6 / 7.9 / 41.4 ms | fuzzing found 0 differences in 3,000 programs; one evaluation per x moved the nested Plant in the 9th digit | `engforge-gate/gate/p0_before`, `p3c`; record 2.1, row 9 |
| the instance graph routes each write to the open problems holding the object (12-04) | 8,000 members appended one at a time 10.6 to 0.10 s; an eval writing 400 neighbour-holding cells 1.41 to 0.37 s | random interleavings: 0 of 400 and 0 of 300 wrong (192 of 200 and 100 of 100 before) | `docs/ENGFORGE_1.0.md`, lines 2022-2036 |
| a march records rows only at its output times (12-04) | 10 s at dt 0.01: 1,001 rows (5,012 before) in 423 ms (544) | states bit for bit `solve_ivp(t_eval=...)` | `docs/ENGFORGE_1.0.md`, lines 2341-2347 |
| square steady systems go to `scipy.optimize.root` (12-10) | 6.6 / 9.1 / 40.7 to 4.9 / 7.0 / 25.2 ms | moved on purpose, to machine precision: nested d 8.999999957 to 9.000000000 | `engforge-gate/gate/c1`, `c2root`; ledger 13 |

### 4.9 `dt="adaptive"` (built, opt-in)
`dt` is the one argument for how a march advances. `simulate(dt=0.1, ...)`, or `dt` omitted (a row every
duration/100), keeps the default: a row every `dt`, every step capped at 0.01. `simulate("adaptive",
...)` steps by the method's tolerances (rtol 1e-6, atol 1e-9 unless `integrator=` gives others) with no
step limit, `max_dt=` capping it where given, and records a row at each step the solver accepts; code
that runs at output times is refused under it, naming a float `dt` (docs/GUIDE.md, "How a march
advances"). It is opt-in because it changes numbers, and the default stays capped because problem
scales vary widely (5.8). The table below was measured with the first form of the option, which capped
steps at 0.1 (`sandbox/adaptive/probe.out`; 12-20; one run per setting; rows relative to each column's
largest value); with no limit the step counts fall further (5.8; the tests' growth model, 619 rate
evaluations to 31, `engforge/test/test_integrators.py`).

| march | capped (default) | adaptive, steps up to 0.1 | rows differ by at most |
|---|---|---|---|
| control_gains nominal, 10 s | 6,014 rates, 466.2 ms | 632 rates, 61.3 ms | 8.4e-8 |
| kitchen, 10 min | 6,008, 279.5 ms | 608, 42.9 ms | 1.8e-14 |
| system_id, 10 s | 6,014, 521.0 ms | 980, 121.1 ms | 6.8e-5 |

## 5. Next

### 5.1 Compiled problems, part 1: the whole compiled plan kept per arrangement (designed)
Keep the whole assembled plan (unknowns, constraints, aliases, the laid-out pass, equation and record
references) beside the kept binding, so a problem opened on a kept arrangement skips `graph.verify`,
each declaration's `compile()` and the rebuild; a template per class shape would cover a fresh
object's first solve. **Case:** the full compile at every open is 473 of 1,405 us (34%) of a repeated
spool solve, the share it had on 12-14 (530 us, 33%; ledger 0.11.3), 44-54% of a Jacobian call and
48% of a multipoint call (each by a timer around `compile`; section 3); on 12-14 this work was bounded
at -33% of a repeated spool solve and -21% of a child run (ledger 0.11.4, item 2). It pays on cheap,
repeated and nested problems, not on a march (198 us of 30.1 ms). Answers are unchanged by
construction; builds with no key (volatile references, signals declared at the call) stay unkept.
**Next:** its own change set, tests first, the verify leg comparing kept and rebuilt plans, an A/B.

### 5.2 Compiled problems, part 2: generated straight-line evaluation paths (prototyped and measured, not built)
A measured prototype (`sandbox/speed/gen_proto.py`), nothing in the engine yet. A solve's evaluation
and a march's rate are generated once per arrangement as straight-line Python from the engine's own
structures; every object, name and function is a closure value, so no user text enters the source. The
code keeps the engine's write, change log, check pass and structure test, and raises a fallback when
the structure moves (the engine would have to take the evaluation over; the prototype only raises).
**Case:** it matched the engine bit for bit, in residuals, rates and the whole state after each call
(5 x, 4 (t, x); `gen_proto.out`; 794807b):

| one evaluation | engine | generated, the engine's write | write path resolved per arrangement | raw floor | generation |
|---|---|---|---|---|---|
| spool design | 43.3 us | 27.3 us (-37%; 31.3 with the check every call) | 16.6 us (-62%) | 5.7 us | 0.5-1.0 ms |
| two tanks rate | 19.5 us | 9.6 us (-51%) | 6.8 us (-65%) | 2.3 us | 0.33 ms |

Generation pays back after 27-33 evaluations (computed), so a 7-evaluation solve needs the code kept
across opens (5.1), while a 614-rate march repays it in one call. The share of the call removed is
8-13% on the spool and 20-26% on the two tanks (measured ratios), and an estimated 10-40% on the
network, searches, kitchen and control_gains (study.md, "Reading (a)"). **Blocks:** the prototype has
no procedure, settle loop or child; resolving the write path holds only while no problem opens around
or inside, the arrangement stands and mapping is off, so the engine must own and drop the generator.
**Next:** after 5.1, build both in `drivers._evaluator` and `integral_rate` over the engine's write,
then resolve the write path per arrangement.

### 5.3 Small fixes on the way (designed; each its own change set, tests first)

| fix | the case | change |
|---|---|---|
| a Jacobian in n+1 evaluations | `Problem.jacobian` nudges each input once to find the inputs a signal overwrites, then differences: 2n+1 evaluations, 34% of the call at n = 10 (study.md); J already equals the floor's bit for bit | read each input back inside the forward difference, or keep the driven set with the plan (5.1) |
| a cheaper open and close | `Root().eval()()` (two fields, an unknown, an equation) cost 376 us on 12-20: establishing the system 58% (compiling alone 36%), `get_extra_kws`, run twice, about 15 us an open (19% under cProfile), declarations compiled again despite a kept binding about 10%, the arrangement key 7%, constraints assembled for an eval 5% (`sandbox/review/review_A.md`, "Inefficiencies" item 4; `probes/A_extra_kws.out`). The review estimates the two skips at roughly a quarter of an open, unmeasured | skip `sys_solver_constraints` for an eval and `inst.compile()` on a kept binding, or fold both into 5.1 |
| expression reads | an expression read costs 6.7 us for one path (22x `Ref.value`), 10.3 us for `'a + part.x * b'`, of which `np.errstate` is 3.9 us: about 7-10 us x k per evaluation for k such declarations (`review_B.md`; 12-20) | read a one-path Ref directly; `np.errstate` once per solver loop; the closure built once |
| step-solve settings | a `run_solver=True` march takes 490 ms for 602 rates, 57% in scipy (study.md); SLSQP is handed `hess="cs"` and warns at every solve, 1,750 warnings a time unit (`review_A.md`, item 2) | drop `hess` from `STEP_SOLVE_DEFAULTS`; check the oracle for moved numbers |

### 5.4 The state-key memo
A computation run again from a state it has run from returns its earlier result, keyed by the values
it reads where the access map follows all of them, plus the clock, inputs, lifted values and the read
sets of the runs inside it; where the map cannot follow a reader, no memo. In memory first.

**Child runs (designed).** Hits (study.md, "The child memo"; `memo_plant_kitchen.out`, `memo_rest.out`;
794807b): nested Plant 6 of 18 (about 25-30% of the call), kitchen 19 of 96 (about 20%), control_gains
2 of 96 and system_id 1 of 52 (about 2%), multipoint and stochastic under 1%, all re-runs inside one
solve. One object's state key costs 0.4-2.3 us for 5-50 fields, and a hit 55 ns (ledger C.9, C.3.7;
12-16), against child runs of 0.4 ms to 0.4 s; a child's read set held 3-24 addresses in the memo
study. The risk is an incomplete key: a first read key took 7 of the kitchen's 8 fits for repeats (the
full key: 1), and the map cannot follow system_id's `x_meas`. **Next:** scope it to one solve (a
hook at `Problem.__call__`, a run that can be replayed), with an A/B on the kitchen and the Plant.

**`cache="state"` (designed).** Most getters cost 0.1-2 us, less than a key. Stochastic's `Noisy.xi`
(22.4 us; 99.5% of reads at a state already seen) would save about 305 ms of 3.11 s (9.8%; today's
`cache=True` gets half), and system_id's `Recording.x_meas` about 23% (an estimate) once it is stated
with `reads=` (study.md, "Getters and a state cache"). **Next:** opt-in after 5.2, tested on `xi`.

**Procedures replayed (idea).** A procedure's writes, kept by the key of what it read. How often one
repeats a state is not measured, and the structures FEA keeps its results outside fields, where a
replay cannot reach (engforge-structures `MIGRATION_1.0.md`). **Next:** measure repeat rates.

**A shared store (defined, not built: `docs/IDEAS.md` 10f).** It pays when hit rate x compute time >
(1 + miss rate) x round trip. No round trip is measured here; `docs/IDEAS.md` 10f quotes 0.1-1 ms
(unmeasured); the eng environment has no Redis. Computed: a kitchen child (104.8 ms a child run,
`sandbox/speed/p7_child_ab.out`, summary; 19.8% hits) saves about 20.7 ms a lookup, a stochastic child
(about 0.42 ms, from `memo_rest.out`: about 45.5 ms per 107 runs of a seed; 0.9% hits) about 4 us.
Every measured hit is in one solve, so a store shared across runs adds none on the ready models.
**Next:** time a round trip first; build it after 5.5.

### 5.5 Parallel problems, opt-in (defined, not built)
Defined in `docs/IDEAS.md` 10f. Independent points, a differential-evolution population (scipy's
`workers=`), sites and samples run on workers with their own copies of the system and problem; records
would merge by `Result.id` (the id is built; merging is not). Local processes first, then Ray.
**Case:** on the pre-1.0 tree (`docs/SCALING.md` section 2, 10-19, marked
historical), a task cost about 3 ms and round-tripped bit-identically with cloudpickle, a worker took
1.8-4.4 s to warm up, and points of 0.5 s or more ran 2.7-3.6x faster on 4-8 workers while light ones
lost. Today control_gains' child marches take about 363 ms and system_id's 403 ms (computed from
`memo_rest.out`). **Blocks:** a solve's unknowns start from the previous point's answer, so points run
apart can converge differently (10-19: 2 of 32, drift up to 1.8e-3); scipy's differential evolution
with `workers` other than 1 switches to `updating="deferred"`; the 0.3 s rule predates today's engine.
**Next:** re-measure task cost, warm-up and first compile on control_gains' search; decide how a
parallel solve point starts; then a local process pool behind one seam, Ray after it.

### 5.6 Prediction: a learned stand-in for a large black box, opt-in (defined, not built)
Defined in `docs/IDEAS.md` section 9, not built. Real runs are recorded, and a surrogate is fitted from
the problem's unknowns and inputs to the fields the black box wrote (the write log), both known
exactly. Inside the observed domain, where its running error is small, it answers with an error
estimate; outside, the real one runs and joins the record. It is audited against real runs (on a
schedule in IDEAS 9; every reported answer, as proposed here); the learning lives in its own package.
**Case:** the memo answers only seen states (0.9-2.1% of child runs on four of six models). The
trigger, a procedure of 100 ms or more inside a solve, is met today by nested runs (kitchen children
about 105 ms, `sandbox/speed/p7_child_ab.out`), not black boxes. **Blocks:** the prior art
(`engforge_structures/prediction.py`) tests its domain with an unseeded random draw, against rule 2;
engforge-structures does not run on 1.0 yet.
**Next:** after 5.4 and 5.5, the seam (a black box's inputs, writes, recorded runs); first, the FEA.

### 5.7 Batch evaluation, the points axis (designed)
Many points through one evaluation for array-safe models, the log and put-back paid once per batch;
opt-in, with the per-point loop as the fallback. **Case:** raw probes on 12-14
(`engforge-gate/review/probe_speed_today.out`, beside a gate: ratios hold, times are noisy), with the
log and put-back but no scatter, settle, check or rows: per point 83 / 8.8 / 0.96 / 0.18 us at 1 / 10 /
100 / 1,000 points, 2-111x faster than a raw loop (16-20 us) from 10 to 1,000 points and about 5x
slower at one point; the engine's own evaluation 73-78 us from 10 points (112 us at one). The rod's
200 x 200 Jacobian took 1.934 against 350.1 ms, identical (`engforge-gate/review/rod_jacobian.txt`);
12 stacked control_gains members 2.95 us a member-evaluation against 79.6 in the engine, within
2.7e-16 relative (`stacked_march.txt`). Per point it is bit-identical except `**` and libm calls (1 in
1,000 off by 1.1e-16); all 36 ready getters were exact with the unknowns batched, but with int fields
`Noisy.xi` came out silently wrong (`engforge-gate/statearch/probe.md`). It pays on sweeps,
populations, Jacobians and stacked marches of array-safe models. **Blocks:** whether the full protocol
keeps the gain; array-safe writes and the slice's bar are open decisions. **Next:** the go/no-go slice:
a Jacobian's columns in one pass and an eval sweep, under `np.errstate(all="raise")` with a spot-check.

### 5.8 Fewer evaluations
**Adaptive steps as the default (decided: no; opt-in with `dt="adaptive"`).** On the raw floor, the kitchen's
10 min march takes 6,008 rates (70.7 ms) at the cap and 38 (0.7 ms) at the adaptive tolerances with no
step limit, and control_gains' 10 s march 6,014 (103.5 ms) and 344 (7.5 ms)
(`sandbox/speed/floors_extra.out`; 794807b). The study rates the cap a bigger lever on march-heavy
models than 5.1, 5.2 and 5.4 together. Its cost also grows with the time unit: a time constant of 100
over 200 units took 120,014 evaluations (3.62 s) capped, 164 (9.9 ms, error 1e-7) uncapped at rtol 1e-8
(`sandbox/review/review_A.md`, item 1; 12-20). Against making it the default: numbers move (system_id's
rows by up to 6.8e-5), and any fixed limit ties cost to a model's time unit while problem scales vary
widely. **Decided:** the default stays a row every `dt` with steps capped at 0.01; `dt="adaptive"` is the
opt-in, with no step limit unless `max_dt=` gives one and a row at each accepted step.

**The march's check once per moved set (measured 12-14, deferred; a decision).** The check pass is 16%
of a control_gains rate (6.31 of 40.5 us; `p7_child_c.out`); checking once per moved set measured -18%
of a rate evaluation on 12-14, with the same J and x (ledger 0.10, lines 3100-3102). It assumes a
settled pass stays settled while the same set moves, so under rule 2 it is opt-in only; the record
defers it (row 131) and recommends it stay off. **Next:** if taken, opt-in, with an A/B on
control_gains and system_id.

**Structure-aware solving (deferred, trigger met; opt-in).** A coupled block solved together, or folded
where it is linear; finite differences coloured by the sparsity the access map shows (colours + 1
evaluations, not n + 1). The record defers the coloured Jacobian with its trigger met (row 168), and
`docs/IDEAS.md` (sections 6 and 11.C) shelves the block solve and the colouring; the ledger designs
them as one post-1.0 item (ledger 0.4). The blocks leave a loop's own rounds (7,958 on fixed_point).
On 12-14 `design_for` took 85.2 ms and the 200-cell rod 750 ms at nfev 415 = 2n+15 (ledger 0.11.2,
row 5), against a target of 10 ms or less for `design_for` (ledger 0.2, row 5); the rod meets the
colouring trigger of 8 or more unknowns with sparse coupling (`docs/IDEAS.md` section 6). The earlier
matrix attempt cut residual evaluations 50-100x on banded systems of 100-500 unknowns and gained
nothing at n <= 4 (`docs/IDEAS.md` section 6). None of it is bit-identical, so each piece carries a
residual backstop or a dense-Jacobian check. **Next:** colour the rod from R*, checked against a dense
Jacobian at start and exit.

## 6. Not on the roadmap

- **A model's live state in an external store** (Redis, Ray's object store): every read would pay a
  round trip of 0.1 ms or more as quoted (unmeasured), against 0.05 us for a field and 0.30 us for a
  property in process (`review_B.md`; 12-20), and a spool evaluation reads 7 getters in 43.7 us. A
  second authority for state failed before: the state-matrix engine read 2-4x slower behind a block
  and needed every model rewritten (record row 129).
- **A process pool or Ray by default:** seven of the board's eleven models take 0.6 s or less
  (`engforge-gate/gate/R2_live.log`), and a repeated spool solve (1.41 ms) or an eval (279 us) costs
  less than the 3 ms a task took to serialize on the 10-19 tree, before a worker's 1.8-4.4 s warm-up. A
  fresh spawn pool on a trivial model ran at 0.12-0.17x (`docs/ENGFORGE_1.0.md` Part VI.4; pre-1.0,
  macOS). Points run apart also start their unknowns differently, which rule 1 forbids by default.
- **A second engine** (a flat state vector as the authority, a compiled graph engine beside the real
  one, JAX, CasADi or sympy as the model): past attempts never reached the real path or gave wrong
  numbers reported as success. A static scanner mapped 68 of 254 adversarial shapes complete but wrong,
  and an ask/tell kernel's adversarial rounds found 12, 19, 17, 6 and 3 wrong numbers; JAX and CasADi
  have no truth value for `if` (`docs/IDEAS.md` section 11, "Dropped"; record 4.7, 4.10). The paths
  of 5.2 are not a second engine: they keep the engine's write and log and would hand back to its
  path.
