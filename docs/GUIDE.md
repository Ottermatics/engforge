# EngForge Guide — running models

This guide covers the mechanics of running a model: the verbs, the problems they build and what a
run leaves on the system, expressions, procedures, the input matrix, what a run returns, how rows
are recorded, transients and their axes, units, the access map, responses, the cache
audit, a diagram of the problem, and input-set files. For the concepts and a hello-world, see the [README](../README.md); for runnable walkthroughs,
the [examples](../examples) folder; for the ideas designed but not built yet, [IDEAS.md](IDEAS.md).

## The verbs

Every verb is a method on a `System` and builds a problem. Nothing runs until the problem is called,
stepped or opened; calling it runs every point of its input matrix and returns a `Result`.

```python
res = s.solve(x=[1, 2, 3])()      # build the problem and run it
design = s.solve(combos="design") # or keep the problem ...
design()                          # ... run it,
s.turb.eff = 0.9
design()                          # run it again from the system as it is now,
design(theta=2.0)                 # and with an input changed for that run
```

What the system holds after a run is yours to choose when the problem is built: `revert=` says what
stays when the run ends, `carry=` says where each point of an input matrix starts. The table gives
the defaults.

| verb | at each point | between points (`carry`) | after the run (`revert`) |
|---|---|---|---|
| `eval(**inputs)` | set the inputs, run the signals and procedures, record a row. No solver. | carries | fields put back |
| `solve(**inputs)` | set the inputs, solve the selected unknowns, apply the answer, record a row | carries (warm start) | **answer stays** |
| `search(**inputs)` | as `solve`, with differential evolution over the unknowns' bounds | carries | **answer stays** |
| `simulate(dt, endtime, **inputs)` | one transient per point, a row every `dt` (no `dt`: 100 equal intervals) and at the end | each transient starts from the state and the time the run started with | fields and time put back |

- **`revert=True`**: every field written during the run goes back to its value before the run:
  inputs, unknowns, signal targets, fields a procedure wrote, swapped slots, the time. The system is
  then brought up to date once at those inputs, so state kept outside fields matches: the pre phase
  runs, then the post phase, whose field writes are put back (a booking or a count is not made again
  for a state it was made for). If that raises, the fields stay put back and a warning says so. Not
  put back: members a procedure adds to or removes from a collection, and a change made in place
  (`self.arr[0] = 1`, `self.items.append(x)`); see item broadcast in [IDEAS.md](IDEAS.md).
- **`revert=False`**: nothing is put back. `simulate(revert=False)` keeps the time it ended at too,
  so a second `simulate` continues from there; an `endtime` at or before that time raises.
- **`carry=True`**: each point starts from what the previous point left (a solve warm-starts from the
  previous answer; a transient starts at the time the previous one ended, so give it a duration,
  `time=`). **`carry=False`**: each point starts from the state and the time the run started with;
  if the problem keeps, the last point is what stays.
- **A failed point** records its row (`converged` is false), the system returns to where that point
  started, and the run goes on to the next point. In a transient (`run_solver=True`) a step whose
  solve fails goes on from the unknowns it started with. `opt_fail=True` raises instead.
- **A run that raises** (`opt_fail=True`, an error in a procedure, a refused procedure) puts back
  everything it changed, whatever `revert` says: its fields are exactly as before it, and only what
  is kept outside fields is brought up to date, so what failed is not done again.
  `exit_on_failure=False` goes on instead: a point that raises is put back, records no row (its
  case is still there, with its inputs: `res.cases[i]` is point `i`), and the run goes on to the
  next point.
- **A problem abandoned inside another** (opened in a generator, or by hand, and still open when
  the problem around it closes) never finished: what it changed is put back, as for a problem that
  raised, and leaving its block later raises `IllegalArgument`.

```python
s.solve(x=[1, 2, 3])()                          # each point warm-starts from the last; the last answer stays
s.solve(x=[1, 2, 3], revert=True)()             # the same rows; the system is put back
s.eval(x=[1, 2, 3], carry=False)()              # each point from the starting state, then put back
s.simulate(dt=0.1, endtime=10, revert=False)()  # keep the state and the clock ...
s.simulate(dt=0.1, endtime=20, revert=False)()  # ... and continue from t = 10
```

**A problem is called, stepped or opened.**

- **`pb()`** opens the problem, runs every point and closes it. It returns the `Result`, which is
  also `pb.result`. Each call is a run of its own: it starts from the system as it is then and has
  its own `Result`. Keywords are inputs that replace the ones the problem was built with, for that
  run; the options (the selection, `revert=`, `carry=`, ...) belong to the problem as it was built,
  and one given at a call raises `IllegalArgument`, as does an input a `sequence=` row sets.
- **A problem holds what it was built with.** Its inputs are checked when it is built
  (`s.eval(lod=3)` raises there when the system has no field `lod`; so does a path through a slot
  that names nothing, `s.eval(**{"part.lod": 3})`), and it keeps its own copy of the lists, rows,
  dicts and `RunConfig` it was given: changing them afterwards changes nothing.
- **A call replaces inputs.** A key that names part of a group the problem was built with
  (`pb(a=5)` for a built `"a,b"`) raises; a group that covers a built input replaces it.
- **A field named like an option.** A field named like one of a verb's own keywords (`carry`,
  `sequence`, `inputs`, `scope`, `config`, `dt`, `endtime`) is given in the verb's
  `inputs=` dict, or at a call. A field named like an option of the solve (`kind`, `weights`,
  `combos`, ...) cannot be an input: every verb takes the name as the option, and says so.
- **`with pb as p:`** opens the problem and runs the block once inside it. What the block writes is
  part of the problem: it is where the points start, and it is kept or put back with them. Leaving
  the block runs the points. A call in the block (`p()`) runs them there instead, each call once
  more, into the same `Result`. An error in the block puts back what the block changed, and no
  point runs.

  ```python
  with s.eval(x=[1, 2, 3]) as p:    # eval puts back what changed
      s.gain = 4.0                  # the three points run with this gain
  p.result.dataframe                # three rows; s.gain is back
  ```

- **`for step in pb:`** steps the problem: it opens, and the loop body runs at each of its steps
  (see "A problem's steps" below), with the problem open at the step's state. `step.final` is true
  where the problem records the state (an eval point, an output time, the answer of a solve or a
  search) and false for a candidate, which is put back. `step.tell(value)` gives a solve or a search
  its objective at that step, in place of the declared one (it is minimized), so a problem named
  only by its unknowns is solved against what the loop computes:

  ```python
  for step in s.search(vars="control.kp,control.ki"):
      worst = 0.0
      for c in s.env.conditions:                        # your Python, at every candidate
          r = s.simulate(site=c, endtime=10.0, dt=0.2)()
          worst = max(worst, r.dataframe["quality"].iloc[-1])
      step.tell(worst)
  ```

  The solver is not rewritten: it pauses at each step (on a greenlet, in the same thread), so the
  loop and the same computation as step code give the same answer bit for bit. A told solve
  reports its objective as `told` (`Ystart`, and `Yobj`: what the answer's step told, else what the
  solver minimized there).
  - **Leaving early** (`break`, an error in the body, `close()` on the loop, or the loop dropped)
    leaves the problem: it puts back what it changed and closes with no answer (at a prompt:
    `left`). A loop is left when nothing holds it any more, as a generator is closed: a loop kept
    in a variable (`it = iter(pb)`), or by the frame of an error that is kept (a comprehension's,
    a function's that was given the loop; IPython keeps the last error), stays at its step until it
    is closed or dropped, and a problem run meanwhile runs inside that step, on its state (the
    engine says so when it opens from code other than the loop's; a generator or an iterator
    that passes the steps on, `for st in pb: yield st` or a progress bar, is the loop's code). It
    cannot always tell: a loop kept by the error of a comprehension in the function that opens the
    problem (Python 3.12 runs a comprehension in its function's frame), or of a generator
    expression that stepped the loop, is not said.
  - **`close()` is refused** while a problem or a block opened at the loop's step is still open
    (leaving the loop would put back what that one is working on), and in another thread; the
    loop stays as it was. A loop dropped then, or dropped in another thread, is left once those
    have closed, in its own thread, and the engine says so: its problem stayed open until then,
    so what was written on its objects meanwhile goes back with it.
  - **Loops nest;** only the innermost open problem is stepped: asking an outer loop for its next
    step while a problem or a block opened in its step is still open raises `IllegalArgument`,
    and the outer loop stays usable. One loop steps a problem at a time. At its own step a problem
    is not called again (`pb()`) and is given no child (`pb.simulate(...)`): a problem run there is
    called (`s.simulate(...)()`). A loop is stepped in its own thread and from outside its problem
    (not from its step code).
  - `step.tell` in an eval or a simulate raises `IllegalArgument`, as does a loop that does not
    tell a problem named with no objective at a candidate; a `StopIteration` raised inside the
    problem ends the loop with a `RuntimeError`, as in a generator.
  - A problem stepped in the block of its own `with` steps its points there; a problem named with
    nothing to solve for is stepped directly (`for step in s.solve(vars=...)`), not in its `with`,
    which opens it before the loop is known.
- **A problem that is built and never run warns** (`RuntimeWarning: <solve problem of ...: not
  run> was never run`) when its last reference goes, as Python warns of a coroutine never awaited:
  for a bare `s.solve()`, which solves nothing, that is the statement itself; for a problem kept in
  a function's variable, the line that called the function; at the end of a script, no line. Like
  the coroutine's, the warning cannot stop the script, even with warnings made errors.
- At a prompt a problem shows what it is: `not run`, `open`, `ran`, `failed` (its opening or its
  last run raised), or `left` (its loop was left early).
- While problems are open inside one another, only the innermost runs its points.

`solve`, `search` and `simulate` take the selection options (`combos=`, `ign_combos=`,
`only_combos=`, `slv_vars=`, `add_vars=`, `activate=`, `deactivate=`, `weights=`, `dxdt=`),
`inputs=` and `sequence=`; `solve` and `search` take optimizer settings as `config=` (a `RunConfig` of `method` /
`tol` / `options`).
`eval` takes the selection of what exists (`combos=`, `ign_combos=`, `only_combos=`, `activate=`,
`deactivate=`: which signals and procedures are on), `inputs=` and `sequence=`; a
solver option raises `IllegalArgument`.

`search` needs a min and a max on every unknown (`add_var_constraint`); `config.options` go to
`scipy.optimize.differential_evolution` (`seed`, `maxiter`, `popsize`, …). A search that uses up
its iterations or evaluations keeps its best point and reports `success` false; when that point
breaks a limit it is put back, like any failed point.

**Naming the problem at the call.** `solve` and `search` take the problem by path:

```python
s.solve(vars="control.kp,control.ki", obj="quality")()     # unknowns and an objective to minimize
s.solve(vars="d", obj="score", kind="max")()                # ... or to maximize
s.solve(vars="room", zeros="late_miss")()                   # an equation: late_miss = 0
s.solve(vars="x", combos="design")()                        # the named unknown, the rest by combo
s.solve(vars="x", obj="RSS(p1, p2, p3 + p4, cfg.y)")()      # an objective written as an expression
```

`obj=` and `zeros=` take expressions as well as paths (see "Expressions" below); names given in one
string are split at the commas outside brackets (`obj="RSS(a, b), c"` is two objectives).

- A problem named this way has only what is named, plus what a `combos=` given with it selects.
  The declarations a plain `solve()` selects by default are not in it, nor are the signals and
  procedures tagged with combos: it has the untagged ones, which are in every problem, and those
  the `combos=` given with it selects.
- A named unknown is the one declared on that field and keeps every bound declared on it, whatever
  their combos. A field no declaration names is an unknown without bounds.
- Names that leave no unknown raise `IllegalArgument`, and so do names that leave nothing to solve
  it for, unless a loop steps the problem directly and tells it its objective (`step.tell`); so
  does a path that is not on the system, and an integrated state (its steady value is solved with
  `dxdt=0`).
- `slv_vars=` is not this: it filters every selected declaration by name (unknowns, objectives,
  equations and limits alike).

**How a solve is solved.** The engine chooses the method from the problem's shape — no `method=` or
`config` needed:
- **A square set of equations with no objective** (as many `con_eq` / `zeros=` as unknowns, no
  inequality and no finite bound) is a root-find: `scipy.optimize.root` drives the residual vector to
  zero, reaching the root where a least-squares objective stalls near it
  (`examples/ready/spool.py` off-design, `examples/ready/fixed_point.py`).
- **A single-unknown smooth objective with no constraints** is solved gradient-free (Nelder-Mead),
  which reaches a flat optimum that a finite-difference gradient floors short of
  (`examples/ready/multipoint.py`). It is a *local* search from the state the solve opens from: on a
  multi-modal objective it finds the nearest optimum, not the global one, and started on a flat
  plateau it stays there — give a `search` (differential evolution) when the global optimum is
  wanted. A run that exhausts its budget without converging (an objective with no finite optimum)
  reports failure, not a point. A candidate the model cannot evaluate (its getter raises) is
  stepped away from, never taken as the answer; the start is evaluated first, so a start the model
  cannot evaluate raises the model's error, and the engine's own refusal (`IllegalArgument`) stops
  the solve.
- **Otherwise** — an objective with constraints, several unknowns, or an explicit `method=` — it is
  a constrained minimization (SLSQP); `search` is differential evolution over the bounds.

A root that does not converge falls back to the minimizer. A system with more than one root, or a
local optimizer with more than one optimum, reaches the one nearest the state the solve opens from,
so a warm start or a physical initial guess selects the branch. A solve with an objective succeeds
where its solver converges, whatever the objective's value there; it is held to a threshold only
where one is given (`success_thresh=` on the verb, or a `success_thresh` of the system's): the
value minimized must end below it (for `kind="max"`, the objective's negative). A threshold of 0 or
None is none, and a solve that does not converge fails whatever its threshold.

**Problems nest.** A problem run while another is open (from a procedure, or in the block of a
`with`) has its own selection and `Result`, and the outer problem resumes when it returns.
- It leaves alone the unknowns the problems around it solve: an unknown on an object that an open
  problem around it holds and solves is that problem's, whatever system the inner problem is on (two
  systems may hold one component). It moves one only when it names it (`vars=`): where an unknown is
  named decides whose it is. A nested solve left with no unknown evaluates, and says so.
- Its `Result` goes under the outer problem's current case: `case.children`, from the latest pass
  of that case (at a solve's answer, the answer's pass).
- What it keeps on the outer problem's system (the system, the components in its slots, their
  collections' members) belongs to the outer problem: when that problem reverts, or its solver rolls
  back a trial evaluation, those changes go with it. A problem answers only for its own system: what
  a run keeps on an unrelated object stays.
- A `solve` run inside another problem defaults to `tol=1e-10`, because the outer solver
  differentiates through its answer.

**A problem's steps, and its children.** A problem's step is where its state is settled and
nothing has been read yet: each eval point, each x a solve or a search evaluates and its answer
(the answer that is kept: a solve made again from its answer has one answer step), each output
time of a transient. Three things run there, in this order, once per step, and never in a settle
pass, a rate evaluation or the refresh after a revert:
- step code, `@Solver.procedure(mode="each")` (see Procedures). It may return a problem (or a
  list) or yield problems: its problem runs them there, named by the procedure, and sends each
  yielded one's `Result` back into the generator. They may be on any system, one the problem does
  not hold too: each is a child of the step's case. A component's step code names its problems by
  its path (`inner.runs`: the step code `runs` of the component in the slot `inner`);
- the problem's children. A verb called on an open problem builds a child and attaches it:

  ```python
  with s.search(vars="control.kp,control.ki", obj="quality") as pb:
      for c in s.env.conditions:
          pb.simulate(site=c, endtime=10.0, dt=0.2, name="runs")   # laid out, not run here
  ```

  The block runs once and lays out; leaving it runs the search, and every candidate (and the
  answer) runs each child from the state the step leaves. The objective reads the children by their
  name (`obj="SUM(runs.quality)"`, see "Expressions"). A child's own `with` block runs nothing:
  it lays out the child's children (`with pb.solve(...) as fit: fit.simulate(...)`). A child's
  `Result` goes under the problem's current case (`case.children`), named by `name=` (else the
  verb and its place, `simulate0`); `child.result` is its last run. A verb called on the system
  inside the block builds a free problem that nobody runs: it warns, and says to call the verb on
  the open problem.

  A child that reverts (an `eval`, by default) leaves only its `Result`: the inputs it was given
  are put back when it ends, so they are gone before its parent reads anything. To have a child set
  the condition its parent evaluates at, keep it (`pb.eval(c=3.0, name="sub", revert=False)`: what
  it keeps belongs to the step), or read the child's own value by name (`obj="sub.q"`: the value the
  child recorded at its condition). A field a child of the step (attached, or given by the step
  code) put back -- an input it was given (at its source where that is a signal's target, by the
  child's own signals), a component it put in a slot, an unknown it solved, and the same of the
  problems within it -- that the problem's objective, equations or limits read, by their rows (the
  access map: directly, through a property, an expression, a component in a slot, through the
  selected signals and pre procedures that feed what they read, and, where the child or the problem
  marches, through the integrators), is watched to the end of the step:
  the problem stops with `IllegalArgument` when it reads its answer, naming the child, the field and
  both ways out. Where the map cannot follow one of those readers, or what feeds them, whether it
  reads the field cannot be known: the run stops the same way, and the message names the reader and
  asks what it reads (`reads=`). A child that keeps puts back only what reverting problems within it
  put back. The problem's own fields are never watched: its unknowns and its inputs, by
  any of their names, and the fields of a component it puts in a slot; a sequence row's input is its
  own only where every row gives it, or where the first row does and each point carries on from the
  one before (`carry=True`). A value the step itself writes to the field (its code, the loop body, a
  child that keeps), before the child or after it, is its own; writing the value the field already
  holds is no write, and the run stops. A problem the step code runs itself, rather than giving it,
  is not watched, nor is a field only an unknown's bound reads.

  **Lifting a child's unknown** (`lift="path"` on the child verb) makes that unknown the enclosing
  solve's, not the child's: the solve carries one value per child and applies it to the field just
  before that child runs, so one search over `vars=` plus a value per child replaces a solve nested
  inside every candidate — the kp-global / ki-scheduled case of `examples/ready/control_gains.py`
  lifts `control.ki` on each condition's simulate, turning three nested solves per candidate into one
  search over `(kp, ki per condition)`. The child does not solve the lifted unknown; its bounds come
  from the field's declaration. (This is composition by *lifting*; plain nesting and the `over`
  reduction over named children are the other ways a problem composes its children.)
- the loop body, when the problem is stepped (`for step in pb:`).

Then the objective and the equations are read. What the step code and the children leave changed
reaches what the signals and the pre procedures feed (one pass) before the loop body runs, and what
the body leaves changed before anything is read; what they put back (a child that reverts) costs
no pass, and a problem a pre procedure runs in that pass is not one of the case's children. What a
step changes is the step's: a candidate's is put back
with it, an eval point's is in its row, and an output time's holds from that time on: a step that
changes a field (step code, a child that keeps, the loop body) restarts the transient's stepper
from the state it leaves, and a component it puts in a slot is marched from there. A signal or a
pre procedure that changes what is held during a march raises `IllegalArgument`: they run at every
rate evaluation, between output times, so what is held changes at an output time, from step code. A field written
at an output time restarts the stepper whether or not the rates read it (a 10 s march at dt 0.001
whose step code writes a log field at every output time takes 5.8 s, against 1.05 s; at dt 0.01,
0.65 s against 0.42 s): a value that is only recorded belongs to the post phase. A solve reads its start values the way it reads every
candidate's: through the evaluation, at the start within the unknowns' bounds (as the optimizer
takes it; `Xstart` reports that start), so what step code, children or a callable objective change
there is put back with it.
A solve with no unknown of its own (all left to a problem around it) evaluates: its one step is
the state as it is, as an eval point's.

**A raw block** follows the same rule: `with ProblemExec(system, {...}, revert=False): ...` keeps
what the block changed, and the default puts it back, inside another block too.

**Time goes with the state.** While a transient marches, every object it holds reads its clock
(`self.time`), a system in a slot included. A transient that keeps what it marched
(`simulate(revert=False)`) leaves every object it marched at the time it ended: they read that time
from then on, and the next transient starts there. That time is kept or put back exactly as the
fields are: a block, a sweep's point or a solver's trial evaluation that puts its fields back puts
the time back, and one that keeps them keeps it. A problem's `set_time(t, dt)` outside a
transient sets the time of what it holds the same way. An object no kept transient has marched
reads 0 (a copy too). A problem that holds only part of what a kept transient marched puts back
only that part's time: the rest keeps the time the transient left it at.

## Expressions

An expression writes a value a problem combines, in its definition strings:

```python
s.solve(vars="x", obj="RSS(p1, p2, p3 + p4, cfg.y)")()      # paths of the system

with s.search(vars="control.kp,control.ki", obj="SUM(runs.quality)") as pb:
    for c in s.env.conditions:
        pb.simulate(site=c, endtime=10.0, dt=0.2, name="runs")   # the children named runs

total = Solver.con_eq("SUM(a.w, b.w)", "pump.w")                # a declaration
```

- **A path** (`cfg.y`) is a field or a property of the problem's system, through its slots, read as
  the system is at the step. In a declaration, a path is read from the object that declares it.
- **A child's value** (`runs.quality`) is what the problems named `runs` recorded: the children
  laid out on the problem (`pb.<verb>(..., name="runs")`; several may share a name) or the problems
  the step code `runs` gives. It is read from their rows at each step: by default the end value of
  each case (its last row), so `runs.quality` holds one value per case of every child named `runs`.
  Inside a row function it is each case's rows. Each case keeps its own times (a transient's rows
  have times, an eval's none), so children of different verbs may share a name. A child is named
  apart from its system's values: `name=` that is a field, a property or a slot of the system
  raises.
- **Operators:** `+ - * / **` and unary `-`; comparisons, `&`, `|` and `~` make masks (bracket each
  comparison joined with `&`: `(a > 1) & (b < 2)`). Arithmetic is numpy's for every value: a negative
  number to a fractional power is NaN and a division by zero is inf, without an error (as `SQRT` of
  a negative number is NaN). A mask in brackets selects the rows of each case inside a row
  function, and the cases outside one:

  ```python
  "INT(runs.dJ[runs.time >= 2])"             # the integral of dJ over the rows at t >= 2, per case
  "SUM(runs.quality[runs.site.weight > 1])"  # the end values of the cases that weigh more than 1
  ```

  Row functions integrate and average over runs of adjacent rows: a gap a mask makes is not
  bridged (`INT(runs.x[(runs.time < 1) | (runs.time > 3)])` is the integral over the rows before 1
  plus the one over the rows after 3), and a run spans the time from its first row to its last.
  Times are the recorded floats (an output time 7 × 0.1 is 0.7000000000000001, which is > 0.7): a
  bound between output times selects what it says. The rows of two children combine only when
  they are the same rows (as many, at the same times, the same ones kept): `INT(ca.x - cb.x)` of
  children recorded at other times raises.

- **Functions,** registered by what they reduce:

  | over | functions | what they give |
  |---|---|---|
  | values | `SUM MEAN RSS SS MAX MIN` | one number from every value given: numbers, and a child's values per case. Of no value (a mask that keeps none), `SUM`, `SS` and `RSS` give 0, and `MEAN`, `MAX`, `MIN` raise |
  | rows | `INT LAST FIRST PEAK RMS AVG` | one value per case from its rows: `INT` integrates over time (trapezoids; a transient's), `PEAK` is the largest magnitude, `AVG` and `RMS` are time averages (the rows' means without time) |
  | each value | `ABS SQRT EXP LOG` | the value, value by value |

  `engforge.expressions.function(name, over="terms" | "rows" | "each")` registers your own; keyword
  options in an expression (`f(x, alpha=0.9)`) are numbers (negative ones too) passed to it: a
  string is refused when the expression is read, and an option the function does not take when it
  is evaluated. Registering a name again, or removing it from `FUNCTIONS`, applies to what is read
  from then on: a problem reads its expressions when it is built and when it opens, and an
  `Expression` you hold keeps the functions it was read with.
- **The value** of an objective or an equation is one number: a child's values that are not reduced
  are one number only when there is one case (`zeros="ten.late_miss"` reads the one simulate named
  `ten`); with several, a `SUM`, `MEAN`, `MAX` ... says how they combine. A case that recorded no
  row has no end value: reading it raises.
- **Checked:** an expression's grammar and its functions when the problem is built (a declaration's
  where it is declared), and the paths of the system it names then (a declaration's when its object
  is built); the children it names when the points start, before any step runs (a block attaches
  them after the build), and the value it reads of a child laid out is a field or a property its
  system has, or a transient's time. A value read through a component the child puts in a slot
  (`ev.spot.extra`, with `spot=` given to the child) is checked when it is read, as is whether the
  child records the value.
- **In a declaration** an expression reads the declaring object's paths: a child's value is named
  at the call (`obj=`, `zeros=`).
- **Strategies:** how a problem's declarations become what its solver minimizes is registered by
  name too: `WSUM`, several objectives' weighted sum with a maximized one counted negative, and
  `SS`, equations with no objective, each residual r giving 1 + r².
- A string that is one path (names joined by dots: identifiers, and a member's number,
  `cells.0.T`) is that path; anything else is read as an expression (`p1-p2` is a
  subtraction). So a member whose key is neither an identifier nor a number (`pump-1`) cannot be
  named in a declaration's or an option's string.
- Not part of the grammar: Python's own calls, attributes of a call, strings, slices, `and`/`or`.
  An expression is parsed (Python's `ast`), never run by Python.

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
        self.sizer.solve(combos="inner")()    # a nested problem

    @system_property
    def gap(self) -> float:
        return self.sizer.x - 3.0

Plant(sizer=Sizer()).solve(combos="outer")()  # d -> 9 when the sizer solves x**2 = load
```

- **When it runs** is its `mode`. `mode="pre"` (the default) runs with the pre signals every time
  the system is brought up to date: when a problem is entered, at every x the solver evaluates, at
  the answer, at every rate evaluation of a transient, after a revert. `mode="post"` runs with the
  post signals once the state is final: at the answer of a steady point and before every row, so
  each row holds what it wrote. A transient's rows are at its output times: a post signal or a post
  procedure there runs once per output time, and what it writes holds until the next one (a rate
  that reads it sees it change every `dt`: feed a rate from the pre phase).
  The post signals are applied once, before the post procedures: a post signal does not see what a
  post procedure writes in the same phase. The post phase runs once per state, so a post procedure
  or a post signal may book or count (`self.total += ...`). `mode="both"` runs in both phases.
  `mode="each"` is step code: it runs once per step of its problem (see "A problem's steps").
- An untagged procedure runs in every problem; `@Solver.procedure(combos="design")` runs only
  when that combo is selected.
- Procedures run parents before children, and in definition order within a class, each once per
  pass. A procedure may put a component in a slot: that component runs its own procedures in the
  same pass (a component whose procedure keeps putting a new copy of itself in the tree is refused:
  that pass would never end). The members of a wide collection run theirs, as components in slots
  do (a procedure on the owner that also does a member's work does it twice); the members of a
  one-at-a-time collection do not.
- Pre procedures take only `self` and run many times per solve, so they must give the same result
  when they run again from the same inputs. The engine checks it: a second pass of signals and
  procedures must change nothing. If it does, the engine warns once, naming the fields, and repeats
  passes. A **coupled loop** — signals feeding each other toward a fixed point (`examples/ready/
  fixed_point.py`) — is iterated until a pass changes nothing (compared exactly), up to 25,000
  passes. The engine accepts nothing short of that unless the verb states a tolerance:
  `settle_tol=1e-9` ends the settle at a pass whose every change is within it, measured against
  `max(1, |value|)` (element by element for an array, by its modulus for a complex value). A loop
  that ends in a cycle of its last bits (an under-damped loop, a value computed through a much
  larger one) therefore needs a tolerance; the stop at the cap names the values still moving and by
  how much, which is the tolerance to state. A number that turns infinite or NaN after changing as
  a number in the settle (a loop that overflows, or leaves a function's domain) stops the run at
  once: a value with no meaning in some state is better None there; a value that is infinite or
  NaN by design from its first change (a read-ahead) is kept as it is. A kept transient, which
  marches the clock at every pass, is no fixed point: it has 10 passes. The check sees the fields
  of the components the system holds in its slots and collections, by assignment: keep what a
  procedure computes in fields, or compute it when it is read; a plain attribute (any `_name` is
  one), a component kept in a list or a dict, and an array or a list changed in place
  (`self.x += dx`: assign `self.x = self.x + dx`) are not checked.
  When a solve fails, the last x it tried are checked too, so a read-ahead that shows only there is
  reported and the solve is made again repeating passes.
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
- **The order they run in.** The pre signals run in the order they are declared, and a chain
  declared out of order settles over the passes that follow.
- **One source.** A field has at most one signal writing it, in either phase. A signal that writes
  a field the solver sets (an unknown, from a property or after the answer), an integrated state
  while a transient integrates it, or a field given as an input while it is written from a property,
  raises `IllegalArgument` naming both.
- **Into a collection.** A target through a collection names that field on every member, members
  added later included: `Signal.define("branches.dP", "dP")` gives every branch the header pressure
  (`examples/balanced_network.py`). Only a target fans out.
- **Several targets.** A target may name several fields, comma separated: one value, written to
  each. `Signal.define("comp.W,turb.W", "W")` passes the shaft's flow to both machines
  (`examples/ready/spool.py`), and an unknown on `W` moves both. Each target is checked when the
  system is built.

**The members of a collection** (a wide one: every member in the row) are parts of a problem like
any component a slot holds, under their path (`legs.coarse.w`; a `ComponentIterator`'s member is
`cells.cell.0`): their unknowns, equations, limits, objectives, signals, integrated states and
state-space dynamics, what they hold in their own slots, and their procedures. Adding a member adds
its unknown and its equation (`examples/ready/pipe_network.py`, `examples/ready/conduction_rod.py`),
and an input named by a member's path (`legs.coarse.K`) is written to that member. A component
reached two ways goes by its shortest path, once (breadth first, a holder's slots before its
members); a collection's slot and a member with the same name are refused, by name. A path to a
field of every member of a wide collection (`legs.K`) is a signal target only, not an input. A
one-at-a-time collection (`wide=False`) brings to the row its own fields and its current member's
fields and properties, under the collection's path (`cells.v`: the current member's `v`), and no
declarations. An input follows the same paths: it names one field, so a path to every member of a
wide collection is refused, and a path goes through at most one one-at-a-time collection unless it
gives each member's key (`bays.b.segs.q.x`).

## The input matrix

Every verb takes an input matrix. Inputs can sweep:

- **Plain keys cross as an outer product:** `solve(x=[1, 2, 3], y=[1, 2])` → 6 points.
- **A comma key groups subkeys that vary jointly** (rows are zipped, not crossed), then crosses the
  remaining factors — a *partial* factorial:

  ```python
  res = system.solve(**{"kp,ki": [(2, 1), (8, 4)], "x": [1, 2, 3]})()
  len(res.cases)   # 6 — two tuned gain-sets × three x-values, NOT 12
  ```

  Subkeys may be dotted, tying a system field to a component field:

  ```python
  system.eval(**{"x,comp.y": [(1, 10), (2, 20)]})()   # 2 points: (1,10) and (2,20)
  ```

- **A `sequence=[{...}, {...}]`** channel is crossed innermost and overrides on key collision.

The expansion is pure stdlib in `engforge/inputs.py`; `count_points(...)` is the dry run before an
expensive sweep.

## What a run returns

Calling a problem returns a `Result` (`engforge.results.Result`) — the explicit owner of its rows
(a problem opened with `with` has it as `p.result`):

```python
res = system.solve(x=[1, 2, 3])()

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

A column has the name its field or property was recorded under, with its path through the slots:
`T`, `leg.dP`. A row holds every field, property and component value of the system.

## Transients

`simulate(dt, endtime, **inputs)()` marches every integrated state from the time the system reads
to `endtime` (or for a duration: `simulate(dt, time=10.0)`), once per point of the input matrix,
and returns a `Result`: one `Case` per point whose rows are the time series
(`res.cases[i].dataframe`; `res.dataframe` combines them). A row is recorded at every `dt` from the
start and at the end, each at exactly that time: the engine steps scipy's RK45 (a step is at most
`max_step_dt`, 0.01 by default) and reads the states at the output times off each step's
interpolant, as `solve_ivp(t_eval=...)` does. Without `dt` (`simulate(time=10.0)`) the rows are the
start and 100 equal intervals of the march (101 rows): `dt` is the duration over 100, and it is the
`dt` the rate hooks of state-space components are handed. The values a transient ends with (what
`runs.x` reads of a child) do not depend on `dt`, since the stepper's steps are its own, unless
step code changes a field at an output time (or with `run_solver=True`, whose solves start from the
last one: within the solver's tolerance); a row function (`INT`, `AVG`, `RMS`, `PEAK`) reads the
rows, so how finely it sees the series does. Give `dt` when the output times matter.
Scalar inputs set the starting state; lists sweep.
By default the system is put back (fields and time) when the run ends; `revert=False` keeps the
last transient's state and the time it ended at. `run_solver=True` solves the problem's unknowns at
every rate evaluation, and at every output time for its row: an output spacing well below the step
(`dt` < `max_step_dt`, 0.01) adds a solve per row. An output time is a step of the transient: step
code, children and a loop body run there, and when they change a field the stepper restarts from
the state they leave (an input that steps at t = 5 is written at the output time 5; a component
put in a slot there is marched from there on).

Make a variable a dynamic state with `Time.integrate(var, rate)`.

**The integrator.** `simulate(..., integrator=)` picks scipy's stepper: None is RK45; a name
(`"RK23"`, `"DOP853"`, `"Radau"`, `"BDF"`, `"LSODA"` — the last three for stiff models) or a dict
`{"method": ..., "rtol": ..., "atol": ..., "max_step": ...}`. An unknown name or key is refused
when the problem is built.

**Axes.** `Time` is the axis a transient marches: `Dim.define_axis("time", units="s")`. An
integrator declared on another scalar axis (`Years = Dim.define_axis("years", units="yr")`;
`Years.integrate("capital", "growth")`) is marched the same way; one simulate marches one axis, and
integrators spanning two are refused.

**State-space components.** A component whose dynamics are matrices takes `DynamicsMixin`:
`class Plant(Component, DynamicsMixin)`. A class that lists dynamic variables without the mixin is
refused when it is made. It names its fields in three lists, each checked to be a field of the class
when an object is made:

| list | the vector | its size |
|---|---|---|
| `dynamic_state_vars` | the state X, integrated | n |
| `dynamic_input_vars` | the input U, read | m |
| `dynamic_output_vars` | the output Y, written | p |

The matrices come from methods it overrides; each defaults to zeros of its shape:

| method | matrix | shape |
|---|---|---|
| `create_state_matrix` | A | n × n |
| `create_input_matrix` | B | n × m |
| `create_output_matrix` | C | p × n |
| `create_feedthrough_matrix` | D | p × m |
| `create_state_constants` | F | n |
| `create_output_constants` | K | p |

```python
@forge
class Mass(Component, DynamicsMixin):
    x: float = field(default=0.0)       # position
    v: float = field(default=0.0)       # speed
    f: float = field(default=0.0)       # the force on it (an input)
    a: float = field(default=0.0)       # its acceleration (an output)
    m: float = field(default=2.0)
    dynamic_state_vars = ["x", "v"]
    dynamic_input_vars = ["f"]
    dynamic_output_vars = ["a"]

    def create_state_matrix(self, **kw):
        return np.array([[0.0, 1.0], [0.0, 0.0]])

    def create_input_matrix(self, **kw):
        return np.array([[0.0], [1.0 / self.m]])

    def create_feedthrough_matrix(self, **kw):
        return np.array([[1.0 / self.m]])
```

The matrices are built when a problem holding the component opens, and built again before the next
rate whenever a field of the component other than its states was written (a parameter changed). In
a `simulate`, each rate reads X and U off the fields and gives dX/dt = A X + B U + F for the states,
integrated with the system's other integrators; Y = C X + D U + K is written to the output fields at
each output time, from the state at that time.

With `nonlinear = True` (a class attribute) the matrices change with the state: before each rate,
`update_state(t, A, X)`, `update_input(t, B, X, U)`, `update_output_matrix(t, C, X)`,
`update_feedthrough(t, D, X, U)`, `update_state_constants(t, F, X)` and
`update_output_constants(t, K, X)` are called with the built matrix and return the one to use (each
returns it unchanged by default). With `nonlinear = False` (the default) the built matrices are used
as they are.

## Units

`field(units="m")` and `@system_property(units="m/s")` declare the unit of a value. The engine
checks the couplings its declarations make where *both* ends declare a unit, when an object is built
and when a problem starts: a signal's source and each target, an equation's two sides when each is a
single path, and an integrator's state against its rate times the axis unit (`[x] = [v]·[s]`). A
mismatch is a `SchemaError` naming both ends and their units; nothing converts (`mm` against `m`
is a mismatch). A value with no unit declared is never checked.

```python
x: float = field(default=0.0, units="m")
v: float = field(default=0.0, units="m/s")
move = Time.integrate("x", "v")            # checked: [m] = [m/s]·[s]
```

`result.units` maps each recorded column to the unit declared on it, and `result.dataframe` carries
that mapping in `df.attrs["units"]`.

## The access map

The access map says what each getter, procedure and declaration reads and writes. A cached getter
is kept until something its row reads is written ("What a solve costs"), and a problem whose answer
reads an input a reverting child put back stops (see "The verbs", children); nothing else in a run
depends on it.

**Rows.** `engforge.access.row_of(cls, name)` gives what a getter reads, and what a procedure reads
and writes, as paths of its object, read off its source by a small rule: each use of `self` starts an
attribute chain whose links are slots, or fields typed by a component class, and whose end is a field
of a number or text type, a property, a class constant or the clock (`time`); a call of the object's own method is followed (on the concrete
class: an override is followed where it leads); a verb call opens a child problem; the engine's
logging and `identity` read nothing; a getter writes nothing. A declaration's row is what it names: a
signal reads its source and writes its targets, an unknown is written by the solve, an equation, an
objective and an integrator's rate are read. Anything else is refused (a `Refusal`: its reason, the
line, and the decorator that states the row), for example `component` (a path ends at a component),
`container` (at a list, dict or array field), `method-call`, `computed`, `getter-writes`.
`reach(cls, name)` takes a row through the rows of the properties it reads. `addresses(obj, name)`
resolves it on live objects into the graph's ids (which component a slot holds is read too), and
`AccessMap(root)` holds the reads `R` and the writes `W` of every getter, procedure and declaration
under `root` as sparse matrices (`readers(gid)`, `writers(gid)`; the refused ones in `refused`).

**Statements.** A statement on the decorator is the row, in place of what the rule reads off the
source: `reads=` on a getter, `reads=` and `writes=` on a procedure (with one of the two stated, the
rule must follow the source for the other):

```python
@system_property(reads=["a", "comp.x"])     # a getter the rule cannot follow
def odd(self) -> float: ...

@Solver.procedure(reads=["a"], writes=["b"])
def stash(self): ...
```

A stated path that names nothing, or a stated write of a property, is refused when a problem
starts; a path may fan out over a collection's members, and `reads=["time"]` states a read of the
clock.

**Functions the rule cannot follow.** The first problem (or diagram) on an object of a class whose
getters or procedures the rule refuses, and nothing states, warns once for the class
(`engforge.access.MapWarning`), at the call that started it: each such function with its reason,
where it is, and the decorator that states its row. It runs as written. Cached, its first read
raises; read by a problem's answer while an input a reverting child was given is pending, it stops
the run and asks for `reads=`. Where a filter turns warnings into errors, every such start raises
until the functions are stated or the warning is filtered.

**Mapping mode.** `with engforge.mapping() as tally:` runs the block with every getter, procedure, step
code and signal counted as a context: what the model's own code reads (a field, through
`__getattribute__` put on the model classes for the block only; a property) and writes, as the mean
count per opening, with its calls and its total and own time: `tally.row(cls, name)`. A write of the
value a field already holds counts; a copy the engine skips because the value is already there, and
a put-back, do not. `tally.disagreements()` lists what a context with a known row read or wrote
outside it, and `tally.suggest(cls, name)` writes the statement a refused one needs, where the tally
sees all it reads: it refuses one that read the object's storage (`__dict__`, `vars`) or a name kept
outside the fields, or that reads a module's value. A member of a collection is counted under the
collection's path (`legs.dP`). A mapped run computes the same values, though a chain of getters
reaches less than half as deep before Python's recursion limit; it is slow (a field read costs about
twenty times what it does otherwise), and outside the block nothing is left. It does not nest.

## Responses

`pb.jacobian(of=None, wrt=None, step=None)` (and `system.jacobian(of=, wrt=, **selection)`)
differences `of` against `wrt` at the system's state now, by `scipy.optimize.approx_fprime` with a
step relative to each input, on an evaluation of its own: each nudge is written, the system brought
up to date, `of` read and everything put back; the problem itself does not run. By default `of` is
the problem's equations, limits and objective and `wrt` its unknowns. It returns a DataFrame (rows
`of`, columns `wrt`); `df.attrs["skipped"]` lists, under `wrt`, the inputs that are not real numbers
(a string, a component; an int held by a field declared `float` is still differenced), under `of`
the outputs that are not numbers, and under `driven` the inputs a signal or procedure overwrites in
the settle, whose column is therefore zero. Taken inside the problem's own `with` block, it reads
the open problem's unknowns.

## The cache audit

`ENGFORGE_CACHE_AUDIT=1` (read when engforge is imported; `engforge.audit.audit(True)` turns it on
in a session) makes every cache hit of a `@system_property(cache=True)` getter recompute its value in a scope that is put back and compare: a value the cache served stale is a
`CacheAuditError`, raised when the problem ends (at once outside a problem). NaN equals NaN; a
getter that writes behaves the same with the audit on. Off, a hit costs what it costs.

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
signal end is a function, and so is each selected procedure; an objective or an equation written
as an expression is drawn from each component whose value it reads. What a getter reads and what
a procedure writes are not declared: `map=True` draws them from the access rows (see "The access
map"): what each selected procedure reads and writes, and what a getter or an integrator reads of
another component, each by its own row (a property it reads is drawn by its name); a function the
rule cannot follow draws nothing.

## What a solve costs

A solve's work is the model's own (its getters and procedures) and the engine's around it. The
engine's part, in the order it is paid:

- **Building the problem.** Its references (what it records, its unknowns, equations, signals,
  integrators) come from one walk of what the system holds (`binding.bind`), made once per
  arrangement of its objects (which component is in which slot, which members a collection has) and
  its options, and kept on the system: a solve made again, a nested problem made again at every
  outer evaluation, or a slot swapped back, takes the kept one. A system keeps 8 and lets the one
  used least recently go. A component with `volatile_references = True` is walked every time.
- **Each evaluation.** The unknowns are written to their fields, the pre signals run in one pass,
  then the pre procedures, and a second pass checks that nothing moves. In a
  solve the second pass is made the first time an x moves each unknown, and again at the answer; at
  a rate evaluation of a transient it is made every time. The objective and the constraints are
  read, and everything written is put back. An x seen before in the same solve is answered from
  memory.
- **Writes.** A plain field (one with no validator or converter of its own, no slot, deciding no
  structure) is written by the engine straight to the object, with the bookkeeping a write has
  anywhere: an unchanged value is no write, the first old value is kept for the put-back, and every
  open problem holding the object is told.
- **Cached getters.** A `@system_property(cache=True)` getter is kept until something its row
  reads is written: a field it reads, the slot it reads a component through, which members a
  collection it fans over holds, or what a property it reads reads (the rows: "The access map").
  A value that reads the clock is computed again at another time. A write to anything else keeps
  it, inside a problem or not, and a hit costs about what a plain getter's read does. A getter
  whose row the rule cannot follow cannot be cached: its first read raises a `TypeError` that
  names the line and asks for `reads=` (a statement may fan over a collection: `reads=["legs.dP"]`).
  A list or an array changed in place is no write, and a value kept on an object or a module
  outside its fields is not followed. Any other getter is computed at every read.

## Input-set files

`engforge.inputs.load_input_sets(path)` reads a JSON file of inputs into a dict with `inputs`,
`settings` and `sequence`. A flat document (`{"x": [1, 2], "kp,ki": [[2, 1], [8, 4]]}`) is the
inputs; a sectioned one (`{"inputs": {...}, "settings": {...}, "sequence": [...]}`) may hold only
those three sections. `parse_set_overrides(["x=[3]", "mode=fast"])` reads `KEY=VALUE` strings, each
value JSON-parsed (a bare string otherwise). A verb takes them as it takes any inputs:
`system.solve(**sets["inputs"], **sets["settings"])()`, with a `sequence` section as `sequence=`.

## Imports

The newer names import from their modules:

```python
from engforge.results import Result, Case
from engforge.inputs import count_points
from engforge.run_config import RunConfig
from engforge.dims import Dim
from engforge.problem_graph import graph
from engforge.access import row_of, AccessMap, MapWarning
from engforge.audit import audit, CacheAuditError
```
