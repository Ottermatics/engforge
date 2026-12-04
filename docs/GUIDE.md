# EngForge Guide — running models

This guide covers the mechanics of running a model: the verbs and what they leave on the system,
procedures, the input matrix, what a verb returns, how rows are recorded, a diagram of the problem,
and the command-line entry point. For the concepts and a hello-world, see the [README](../README.md); for runnable walkthroughs,
the [examples](../examples) folder; for the ideas designed but not built yet, [IDEAS.md](IDEAS.md).

## The verbs

Every verb is a method on a `System` and returns a `Result`. What the system holds afterwards is
yours to choose on each call: `revert=` says what stays when the verb ends, `carry=` says where each
point of an input matrix starts. The table gives the defaults.

| verb | at each point | between points (`carry`) | after the verb (`revert`) |
|---|---|---|---|
| `eval(**inputs)` | set the inputs, run the signals and procedures, record a row. No solver. | carries | fields put back |
| `solve(**inputs)` | set the inputs, solve the selected unknowns, apply the answer, record a row | carries (warm start) | **answer stays** |
| `search(**inputs)` | as `solve`, with differential evolution over the unknowns' bounds | carries | **answer stays** |
| `simulate(dt, endtime, **inputs)` | one transient per point | each transient starts from the same state | fields and clock put back |

- **`revert=True`**: every field written during the verb goes back to its value before the verb:
  inputs, unknowns, signal targets, fields a procedure wrote, swapped slots, the clock. The system is
  then brought up to date once at those inputs, so state kept outside fields matches: the pre phase
  runs, then the post phase, whose field writes are put back (a booking or a count is not made again
  for a state it was made for). If that raises, the fields stay put back and a warning says so. Not
  put back yet: members a procedure adds to or removes from a collection, and a change made in place
  (`self.arr[0] = 1`, `self.items.append(x)`); see item broadcast in [IDEAS.md](IDEAS.md).
- **`revert=False`**: nothing is put back. `simulate(revert=False)` keeps the clock too, so a second
  `simulate` continues from there; an `endtime` at or before the clock raises.
- **`carry=True`**: each point starts from what the previous point left (a solve warm-starts from the
  previous answer). **`carry=False`**: each point starts from the state the verb started with; if the
  verb keeps, the last point is what stays. The clock never carries: every transient of a sweep
  covers the same time span.
- **A failed point** records its row (`converged` is false), the system returns to where that point
  started, and the verb goes on to the next point. In a transient (`run_solver=True`) a step whose
  solve fails goes on from the unknowns it started with. `opt_fail=True` raises instead.
- **A verb that raises** (`opt_fail=True`, an error in a procedure, a refused procedure) puts back
  everything it changed, whatever `revert` says: its fields are exactly as before it, and only what
  is kept outside fields is brought up to date, so what failed is not done again.

```python
s.solve(x=[1, 2, 3])                          # each point warm-starts from the last; the last answer stays
s.solve(x=[1, 2, 3], revert=True)             # the same rows; the system is put back
s.eval(x=[1, 2, 3], carry=False)              # each point from the starting state, then put back
s.simulate(dt=0.1, endtime=10, revert=False)  # keep the state and the clock ...
s.simulate(dt=0.1, endtime=20, revert=False)  # ... and continue from t = 10
```

`solve`, `search` and `simulate` take the selection options (`combos=`, `slv_vars=`, `add_vars=`,
`only_*`, `ign_*`, `activate=`, `deactivate=`, `weights=`, `dxdt=`), `save_mode=`, `inputs=`,
`sequence=`, and optimizer settings as `config=` (a `RunConfig` of `method` / `tol` / `options`).
`eval` takes the selection of what exists (`combos=`, `ign_combos=`, `only_combos=`, `activate=`,
`deactivate=`: which signals and procedures are on), `save_mode=`, `inputs=` and `sequence=`; a
solver option raises `IllegalArgument`.

`search` needs a min and a max on every unknown (`add_var_constraint`); `config.options` go to
`scipy.optimize.differential_evolution` (`seed`, `maxiter`, `popsize`, …).

**Verbs nest.** Each verb is its own problem: called while another problem is running (from a
procedure), it gets its own selection and `Result`, and the outer problem resumes when it returns.
What it keeps on the outer problem's system (the system, the components in its slots, their
collections' members) belongs to the outer problem: when that problem reverts, or its solver rolls
back a trial evaluation, those changes go with it. A problem answers only for its own system: what a
verb keeps on an unrelated object stays. A `solve` called inside another problem defaults to
`tol=1e-10`, because the outer solver differentiates through its answer.

**A raw block** follows the same rule: `with ProblemExec(system, {...}, revert=False): ...` keeps
what the block changed, and the default puts it back, inside another block too.

**One clock per problem.** While a problem runs, every object it answers for reads the problem's
clock (`self.time`), a system in a slot included. A transient kept inside it
(`simulate(revert=False)` in a block) hands the problem its clock, so the next one goes on from
there; if the problem reverts, the clock goes back with everything else. Outside a problem a system
reads the clock of the last problem it was the system of; a component that is not a system reads 0.

## Procedures

A procedure is a method tagged `@Solver.procedure`. Use it for what a declaration cannot say: a
fan-out over a collection, a call into an external program, or a nested problem.

```python
@forge
class Plant(System):
    sizer: Sizer = Slot.define(Sizer)
    d: float = field(default=2.0)
    dv = Solver.declare_var("d", combos="outer")
    gap_eq = Solver.con_eq("gap", 0.0, combos="outer")

    @Solver.procedure(combos="outer")
    def size(self):
        self.sizer.load = self.d
        self.sizer.solve(combos="inner")      # a nested problem

    @system_property
    def gap(self) -> float:
        return self.sizer.x - 3.0

Plant(sizer=Sizer()).solve(combos="outer")    # d -> 9 when the sizer solves x**2 = load
```

- **When it runs** is its `mode`. `mode="pre"` (the default) runs with the pre signals every time
  the system is brought up to date: when a problem is entered, at every x the solver evaluates, at
  the answer, at every rate evaluation of a transient, after a revert. `mode="post"` runs with the
  post signals once the state is final: at the answer of a steady point, before its row is
  recorded, and at the end of every rate evaluation of a transient, so each row holds what it wrote.
  The post signals are applied once, before the post procedures: a post signal does not see what a
  post procedure writes in the same phase. The post phase runs once per state, so a post procedure
  or a post signal may book or count (`self.total += ...`). `mode="both"` runs in both phases.
- An untagged procedure runs in every problem; `@Solver.procedure(combos="design")` runs only
  when that combo is selected.
- Procedures run parents before children, and in definition order within a class, each once per
  pass. A procedure may put a component in a slot: that component runs its own procedures in the
  same pass (a component whose procedure keeps putting a new copy of itself in the tree is refused:
  that pass would never end). The members of a collection do not run theirs (a procedure on the
  owner fans out to them).
- Pre procedures take only `self` and run many times per solve, so they must give the same result
  when they run again from the same inputs. The engine checks it: a second pass of signals and
  procedures must change nothing. If it does, the engine warns once, naming the fields, and repeats
  passes until nothing changes (after ten it raises). The check sees fields only: keep what a
  procedure computes in fields, or compute it when it is read; a plain attribute (any `_name` is
  one) is not checked. When a solve fails, the last x it tried are checked too, so a read-ahead that
  shows only there is reported and the solve is made again repeating passes.
- A procedure that starts a problem selecting it again is refused (`IllegalArgument`): tag it with
  a combo the inner problem does not select.
- `update()` is an ordinary method: the engine never calls it. Tag it `@Solver.procedure` to run it
  on every evaluation.

## Signals

`Signal.define(target, source, mode="pre")` copies `source` onto `target` in the pre phase (every
evaluation), the post phase, or both.

- **Which are on.** A signal without `combos=` is part of every problem, like an untagged procedure.
  With `combos=` it is on when one of them is selected, and in the default problem.
  `deactivate="name"` (dotted for a signal declared below: `"sub.name"`) drops either kind;
  `slv_vars` never adds or drops a signal.
- **One quantity.** A pre (or both) signal from a field to a field makes the target its source
  under another name: an unknown declared on any name of it is one unknown (bounds of every name
  intersected, `Xans` reports every name), and an input given for any name is written to the source.
  A chain of them needs no order.
- **One source.** A field has at most one signal writing it, in either phase. A signal that writes
  a field the solver sets (an unknown, from a property or after the answer), an integrated state
  while a transient integrates it, or a field given as an input while it is written from a property,
  raises `IllegalArgument` naming both.
- **Into a collection.** A target through a collection names that field on every member, members
  added later included: `Signal.define("branches.dP", "dP")` gives every branch the header pressure
  (`examples/balanced_network.py`). Only a target fans out.

## The input matrix

Every verb takes an input matrix. Inputs can sweep:

- **Plain keys cross as an outer product:** `solve(x=[1, 2, 3], y=[1, 2])` → 6 points.
- **A comma key groups subkeys that vary jointly** (rows are zipped, not crossed), then crosses the
  remaining factors — a *partial* factorial:

  ```python
  res = system.solve(**{"kp,ki": [(2, 1), (8, 4)], "x": [1, 2, 3]})
  len(res.cases)   # 6 — two tuned gain-sets × three x-values, NOT 12
  ```

  Subkeys may be dotted, tying a system field to a component field:

  ```python
  system.eval(**{"x,comp.y": [(1, 10), (2, 20)]})   # 2 points: (1,10) and (2,20)
  ```

- **A `sequence=[{...}, {...}]`** channel is crossed innermost and overrides on key collision.

The expansion is pure stdlib in `engforge/inputs.py`; `count_points(...)` is the dry run before an
expensive sweep.

## What a verb returns

Every verb returns a `Result` (`engforge.results.Result`) — the explicit owner of its rows:

```python
res = system.solve(x=[1, 2, 3])

res.cases                 # list[Case], one per input point
res.cases[0].dataframe    # just that point's rows
res.dataframe             # the whole run, combined
```

`Result` is also a `Mapping` over two reserved keys so the legacy shape keeps working:

```python
res["output"][0]          # the solver output of input-point 0
res["input_sets"][0]      # -> {'x': 1}
```

`Result.__getitem__` is deliberately **not** column-like (`res["x"]` raises `KeyError`, because
`output` is a legitimate variable name in real models) — reach for `res.dataframe["x"]`.

## `save_mode` — what each row holds

Every verb takes `save_mode=` to choose what each recorded row captures:

| mode | records |
|---|---|
| `vars` | the run's variable refs only |
| `nums` | numeric attributes + properties |
| `all` | every system reference (default) |
| `prob` | only the solver's problem variables (objective refs excluded) |
| `sparse` | the same refs as `all`, but each row stores only the **delta** vs the prior row |

`sparse` pays off on transients. Read sparse rows back through `case.dense_rows` /
`case.dense_dataframe`, which forward-fill the deltas.

## Transients

`simulate(dt, endtime, **inputs)` marches every integrated state from the system's clock to
`endtime`, once per point of the input matrix, and returns a `Result`: one `Case` per point whose
rows are the time series (`res.cases[i].dataframe`; `res.dataframe` combines them). Scalar inputs
set the starting state; lists sweep. By default the system is put back (fields and clock) when the
verb ends; `revert=False` keeps the last transient's state and clock. `run_solver=True` solves the
problem's unknowns at every rate evaluation.

Make a variable a dynamic state with `Time.integrate(var, rate)`.

## A diagram of the problem (XDSM)

`system.xdsm(path=None, **selection)` returns the XDSM of the problem a selection builds, as an
[XDSMjs](https://github.com/OneraHub/XDSMjs) document (`nodes`, `edges`, `workflow`, `optpb`), and
writes it as JSON to `path` when given. It is read from the declarations: nothing runs.

```python
spool.xdsm("design.json", combos="design")      # the solver drives turb.A_t, turb.S_t
spool.xdsm("offdesign.json", combos="offdesign")  # the same model, driving comp.N, comp.W
```

An objective makes the driver an optimizer, equations alone a solver; a list among the inputs draws
the sweep around it. Each component that owns an unknown, an equation, a limit, an objective or a
signal end is a function, and so is each selected procedure. What a getter reads and what a
procedure writes are not declared, so those edges are not drawn.

## Command line

`Analysis.cli()` is an argparse entry point — put it at the bottom of an analysis script:

```python
if __name__ == "__main__":
    MyAnalysis(system=MySystem()).cli()
```

`--verb` picks the verb (`eval`, `solve` (default), `search`, `simulate`; `simulate` takes
`--set dt=.. --set endtime=..`) and `--keep` keeps what the run changed on the system (by default it
is put back). `--input-json` accepts a flat document (`{"x": [1, 2], "kp,ki": [[2, 1], [8, 4]]}`) or
a sectioned one (`{"inputs": {...}, "settings": {...}, "sequence": [...]}`). Precedence: file →
`--set KEY=VALUE` (JSON-parsed, repeatable) → `sequence`. `--list-inputs` prints the system's fields
and slots.

## Reporting

`Analysis` wraps a top-level system and saves data for each interval through table and plot reporters
(CSV, Excel, and disk-stored plots). `Analysis.run(verb="solve", revert=True, **inputs)` runs the
verb, then makes the plots and hands the results to the reporters. See
[`examples/air_filter.py`](../examples/air_filter.py) for a reporter setup.

## Imports

The newer names import from their modules:

```python
from engforge.results import Result, Case
from engforge.inputs import count_points
from engforge.run_config import RunConfig
```
