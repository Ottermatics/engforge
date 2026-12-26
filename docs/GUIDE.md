# EngForge Guide — running models

This guide covers the mechanics of running a model: the verbs, the problems they build and what a
run leaves on the system, expressions, procedures, the input matrix, what a run returns, how rows
are recorded, transients and their axes, units, the access map, responses, the cache
audit, a diagram of the problem, and input-set files. For the concepts and a hello-world, see the [README](../README.md); for runnable walkthroughs,
the [examples](../examples) folder; for the ideas designed but not built yet, [IDEAS.md](IDEAS.md).

## The model in this guide

The examples of this guide are one script: each uses what the ones before it made. They run on a heated
room with a thermostat, and the places it can stand in.

```python
from engforge import Component, Signal, Slot, Solver, System, Time, Trace, field, forge
from engforge.component_collections import ComponentIterator
from engforge.properties import system_property


@forge
class Heater(Component):
    size: float = field(default=1.0)  # kW
    duty: float = field(default=0.5)  # the part of it that is on, 0 to 1

    @system_property
    def heat(self) -> float:
        return self.size * self.duty


@forge
class Control(Component):
    kp: float = field(default=0.2)  # duty per degree below the target

    gain = Solver.declare_var("kp", min=0.0, max=5.0, tag="tune")


@forge
class Site(Component):
    outside: float = field(default=0.0)  # degrees
    days: float = field(default=1.0)  # how often it is like this


@forge
class Sites(ComponentIterator):
    component_type: type = field(default=Site)


@forge
class Room(System):
    """a heated room, dT/dt = (heat - loss) / mass, in hours, kW and degrees"""

    heater: Heater = Slot.define(Heater)
    control: Control = Slot.define(Control)
    site: Site = Slot.define(Site)  # where it stands
    sites: Sites = Slot.define_iterator(Sites, wide=True)  # where it can stand

    T: float = field(default=15.0)
    target: float = field(default=20.0)
    wall: float = field(default=0.1)  # m of insulation
    mass: float = field(default=0.1)  # kWh per degree
    J: float = field(default=0.0)  # discomfort and fuel, added up over time

    # with no tag, always there: the room is as warm as its heat covers
    settle = Solver.declare_var("T")
    balance = Solver.con_eq("heater.heat", "loss")
    warming = Time.integrate("T", "dT")
    counting = Time.integrate("J", "dJ")

    # with a tag, there when it is asked for: the heater that holds the target, and the thermostat
    size = Solver.declare_var("heater.size", tag="design")
    hold = Solver.con_eq("T", "target", tag="design")
    thermostat = Signal.define("heater.duty", "demand", tag="controlled")

    @system_property
    def loss(self) -> float:
        return 0.0032 / self.wall * (self.T - self.site.outside)

    @system_property
    def dT(self) -> float:
        return (self.heater.heat - self.loss) / self.mass

    @system_property
    def dJ(self) -> float:
        return (self.T - self.target) ** 2 + 20 * self.heater.heat**2

    @system_property
    def demand(self) -> float:
        return min(max(self.control.kp * (self.target - self.T), 0.0), 1.0)

    @system_property
    def quality(self) -> float:  # over the year: lower is better
        return self.site.days * self.J

    @system_property
    def cost(self) -> float:  # of the wall and of the heat it loses, over the year
        return 100 * self.wall + 30 * self.loss


def room():
    """a room as it is by default, and two places to stand in"""
    sites = Sites()
    sites.extend([Site(name="mild", outside=8.0, days=200.0), Site(name="cold", outside=-5.0, days=60.0)])
    return Room(heater=Heater(), control=Control(), site=Site(), sites=sites)


s = room()
```

A comment `# -> value` is what the line gives.

## The verbs

Every verb is a method on a `System` and builds a problem. Nothing runs until the problem is called
or opened (and stepped in its block); calling it runs every point of its input matrix and returns a
`Result`.

```python
res = s.solve(wall=[0.10, 0.12, 0.14])()    # build the problem and run it: three walls
res.dataframe["T"].tolist()                 # -> [15.625, 18.75, 21.875]

design = s.solve(tags="design")             # or keep the problem ...
design()                                    # ... run it,
s.heater.duty = 0.8
design()                                    # run it again from the system as it is now,
design(target=22.0)                         # and with an input changed for that run
s.heater.size                               # -> 0.6286
```

What the system holds after a run is yours to choose when the problem is built: `revert=` says what
stays when the run ends. Each point of an input matrix starts from the state (and the time) the run
started at; a solve or a search starts its unknowns from the previous point's answer, as a starting
guess. The table gives the defaults.

| verb | at each point | where a point starts | after the run (`revert`) |
|---|---|---|---|
| `eval(**inputs)` | set the inputs, run the signals and procedures, record a row. No solver. | the run's start | fields put back |
| `solve(**inputs)` | set the inputs, solve the problem's unknowns, apply the answer, record a row | the run's start; the unknowns from the last answer | **answer stays** |
| `search(**inputs)` | as `solve`, with differential evolution over the unknowns' bounds | as `solve` | **answer stays** |
| `simulate(dt, duration, **inputs)` | one transient per point, a row every `dt` (no `dt`: 100 equal intervals; `"adaptive"`: each step the stepper accepts) and at the end | the run's start, state and time | fields and time put back |

Every verb takes: its inputs as keywords or `inputs=` (a dict of factors, or a list of dicts: the
rows), `tags=` (what it asks for), `revert=`, `after=`, `on_fail=`, `settle_tol=`, `name=` and `lift=`.
`solve` and `search` take `vars=`, `obj=`, `kind=`, `zeros=` and `config=`; `solve` takes `steady=`.
`simulate` takes `dt`, `duration`, `max_dt=`, `integrator=`, `run_solver=` and `config=`. These names are the
verbs' own: a field or a slot named like one of them is refused when its class is built, naming it
(the field `name` is the object's identity; `name=` at a verb names the problem). A keyword that is
no option and no field or slot of the system raises `IllegalArgument`, naming it and the verb.

- **`revert=True`**: every field written during the run goes back to its value before the run:
  inputs, unknowns, signal targets, fields a procedure wrote, swapped slots, the time. The system is
  then brought up to date once at those inputs, so state kept outside fields matches: the pre phase
  runs, then the post phase, whose field writes are put back (a booking or a count is not made again
  for a state it was made for). If that raises, the fields stay put back and a warning says so. Not
  put back: members a procedure adds to or removes from a collection, and a change made in place
  (`self.arr[0] = 1`, `self.items.append(x)`); see item broadcast in [IDEAS.md](IDEAS.md).
- **`revert=False`**: nothing is put back. `simulate(revert=False)` keeps the time it ended at too,
  so a second `simulate` continues from there (its `duration` counts from that time).
- **Each point** starts from the state and the time the run started with; if the problem keeps, the
  last point is what stays. A solve's unknowns start from the previous point's answer (an input the
  point gives an unknown is its start).
- **`after=p`**: the problem starts from the end state of the problem `p`'s run: the values of every
  field `p`'s run changed, as they were when it ended (before anything was put back,
  `p.result.end_state`), and its end time (`p.result.end_time`), written in this problem's own
  change log as it opens (its `revert` puts them back). `p` runs first if it has not run, so a
  chain runs in order (`p3 = s.simulate(0.5, 5, after=p2)`: `p1`, `p2`, then `p3`, each with its
  own rows, their times continuing). `p` of several points is refused (each has its own end).
- **`on_fail=`** says what a failure does. None (the default): an error raises; a solve that does not
  converge records its row (`converged` is false), the system returns to where that point started,
  and the run goes on. `"raise"`: either stops the run. `"skip"`: either is recorded, the point put
  back, and the run goes on (a point that raises records no row; its case is still there, with its
  inputs: `res.cases[i]` is point `i`). `"keep"`: either is recorded, the point's state kept, and
  the run goes on. In a transient (`run_solver=True`) a step whose solve fails goes on from the
  unknowns it started with, unless the failure is kept.
- **A run that raises** (`on_fail="raise"` and a solve that does not converge, an error in a
  procedure or in a getter a row records, a refused procedure) puts back everything it changed,
  whatever `revert` says: its fields are exactly as before it, and only what is kept outside fields
  is brought up to date, so what failed is not done again. A run that failed raises
  `engforge.problem.RunError` (a solve that does not converge where told to raise, a march whose
  rates went NaN); a refusal of what a problem is given (an option, an input value, a group, a
  simulate with nothing to integrate) raises `IllegalArgument` when the problem is built (a call's
  inputs, at the call), under `python -O` too. A failure's traceback is logged once, by the first problem it leaves.
- **A problem abandoned inside another** (opened in a generator, or by hand, and still open when
  the problem around it closes) never finished: what it changed is put back, as for a problem that
  raised, and leaving its block later raises `IllegalArgument`.

```python
s = room()
s.solve(wall=[0.10, 0.12, 0.14])()                 # each point's unknowns start from the last answer; the last stays
s.solve(wall=[0.10, 0.12, 0.14], revert=True)()    # the same rows; the system is put back
s.eval(wall=[0.10, 0.12, 0.14])()                  # each point from the starting state, then put back
s.simulate(0.1, 2, revert=False)()                 # keep the state and the clock ...
s.simulate(0.1, 2, revert=False)()                 # ... and continue from t = 2 to 4
warm = s.simulate(0.1, 2)                          # or: a problem whose end another starts from
res = s.simulate(0.1, 2, after=warm)()             # warm goes from t = 4 to 6, and this one on; both put back
res.dataframe["time"].iloc[-1]                     # -> 8.0
```

**A problem is called, or opened and stepped in its block.**

- **`pb()`** opens the problem, runs every point and closes it. It returns the `Result`, which is
  also `pb.result`. Each call is a run of its own: it starts from the system as it is then and has
  its own `Result`. Keywords are inputs that replace the ones the problem was built with, for that
  run; the options (`tags=`, `revert=`, `after=`, ...) belong to the problem as it was built,
  and one given at a call raises `IllegalArgument`, as does an input a row of `inputs=[...]` sets.
- **A problem holds what it was built with.** Its inputs are checked when it is built
  (`s.eval(lod=3)` raises there when the system has no field `lod`; so does a path through a slot
  that names nothing, `s.eval(**{"part.lod": 3})`), and it keeps its own copy of the lists, rows,
  dicts and `RunConfig` it was given: changing them afterwards changes nothing.
- **A call replaces inputs.** A key that names part of a group the problem was built with
  (`pb(a=5)` for a built `"a,b"`) raises; a group that covers a built input replaces it.
- **`with pb as p:`** opens the problem and runs the block once inside it. What the block writes is
  part of the problem: it is where the points start, and it is kept or put back with them. Leaving
  the block runs the points. A call in the block (`p()`) runs them there instead, each call once
  more, into the same `Result`. An error in the block puts back what the block changed, and no
  point runs. A problem the block runs before the points, on the problem's system, runs once there:
  one that keeps what it does (`revert=False`; a solve's default) sets where the points start (a
  warm start); one that puts it back (an eval's and a simulate's default) would reach nothing, and
  is refused, naming the loop, a child and `revert=False`. A child laid out on the problem is not
  called in its block (`p.simulate(...)()` raises, naming the spelling without the call, and, where
  the problem's expressions do not read the child by its name, the warm start, `revert=False`, and a
  run of its own before the block).

  ```python
  with s.eval(wall=[0.10, 0.12, 0.14]) as p:    # eval puts back what changed
      s.heater.duty = 1.0                       # the three points run with this duty
  p.result.dataframe["heater.duty"].tolist()    # -> [1.0, 1.0, 1.0]
  s.heater.duty                                 # -> 0.5
  ```

- **`while p.next():`** in the block steps the problem: the loop body runs at each of its steps (see
  "A problem's steps" below), with the problem open at the step's state. `p.next()` returns the step,
  `(i, state)`: `i` its number, from 0 in the run (what runs at it is keyed by it in the record),
  `state` its point's inputs, the unknowns at the step (a solve, a search) and the time (a march),
  read-only; None when the problem has none left. It is then at its end state (a solve's or a
  search's answer, the last point, the end time reached, whatever its `revert`; a solve's answer
  that failed is put back already, unless `on_fail="keep"`), open until the block ends, which keeps
  it or puts it back as `revert` says. `for i, state in p:` is the same loop. `p.final`, read at a
  step, is true where the problem records the state (an eval point, an output time, the answer of a
  solve or a search) and false for a candidate, which is put back.

  ```python
  s = room()
  with s.solve(vars="control.kp", obj="SUM(runs.quality[-1])") as p:
      for i, state in p:
          for place in s.sites:               # your Python, at every candidate
              s.simulate("adaptive", 2, site=place, tags="controlled", name="runs")()
  s.control.kp                                # -> 0.35
  ```

  A problem the body runs is a result of the step: its declarations read it by its label (`name=`,
  on any verb), however many of them and whatever its system (see "Expressions": the record of the
  runs). A value computed in Python is written
  to a field the declarations name (`s.worst = w`, with `obj="worst"`): what the body writes is the
  step's, put back with a candidate, kept at the answer, recorded in a point's row. A field a solve's
  or a search's answer reads is written by the body at every step or at none: written at some steps
  only (`if p.final: s.worst = w`), it would hold the step's start value at the others, and that
  raises `IllegalArgument`. A write counts whatever its value (the value the field already holds
  too), the body's own or that of a problem it runs that keeps what it did. An attribute that is no
  field (`s.extra = w` where the class declares no `extra`) is plain Python: it is not recorded in
  the rows and not put back. Python in the body reads the system as the step has it: after a run
  that puts back what it did (a simulate's default), the start state (`s.total = s.quality` right
  after `s.simulate(...)()` reads the quality the step started with). That is not checked: read the
  run's result by its label (`obj="SUM(runs.quality[-1])"`, or the `Result` the call returns), or
  keep the run (`revert=False`). The solver is not rewritten: it pauses at each step (on a greenlet, in
  the same thread), so the loop and the same computation laid out as children or as step code give
  the same answer bit for bit.
  - **Stopping early** is `p.stop()`, in the body. The body goes on to the end of this iteration
    and the step finishes. An eval ends with this point (the points done are kept, this one
    included); a simulate ends at this output time. A solve or a search at a candidate tries no
    more candidates: the next `p.next()` is its answer step at the best point it tried (`p.final`
    true), where the body runs once, and the answer, its row and the state it keeps are that
    point's, reported not converged (`success` false, `stopped` true; a solve's failed answer goes
    back unless `on_fail="keep"`, and a search out of its budget keeps its best). `p.stop()` at the answer
    step adds nothing. Then `p.next()` returns None, and points of the input matrix after the one
    stopped at are not run. `p.stop(revert=True)` puts back everything the problem changed;
    `p.stop(revert=False)` keeps the end it reached; another keyword raises, naming `revert=`. A
    stopped run is read by its name like any run, where it stopped (a stopped nested solve at its
    answer, as a nested solve that did not converge). The best point is the feasible point of least
    objective, else the point of least violation; a point whose limit is NaN ranks after every point
    of numbers (among such points, by the limits that are numbers, then the objective), and a point
    whose objective is NaN after those. Where no point tried gave numbers in everything a warning
    names what gave NaN: a limit (the answer step is at the least objective among the points tried,
    whether its limits are met not known) or the objective (the answer step is at the first point
    tried). A stopped solve or search whose objective and limits
    took one value at every point it tried warns, as one not stopped does.
  - **Leaving the loop another way** while the problem is at a step (`break`, `return`, an error
    caught inside the block) is an error: when the block ends, the step and everything the problem
    changed go back, then `IllegalArgument` is raised, naming `p.stop()`. Nothing can tell it
    earlier: code after a `break` runs at the step it left (what it writes goes back with it, a
    problem it runs runs inside the step), and `p.next()` there resumes the loop. An error raised
    out of the block puts back the same way and is the error raised. A `break` after `p.stop()` at
    an eval point, an output time or a solve's answer step is no error. After `p.stop()` at a solve's
    or a search's candidate its answer step is still to come: a `break` there leaves the loop, and
    the error names the answer step.
  - **In its block only:** `p.next()` on a problem that is not open (no `with`, or after its block),
    on a child (its parent runs it at each of its steps), after it returned None (a problem is
    stepped once in its block; `p()` there raises too: open it again for another run), and after a
    call ran its points in the block raises `IllegalArgument`. The first `p.next()` checks that the
    `with` statement that opened the problem runs below it: a helper function, a progress bar
    wrapping `iter(p.next, None)`, a notebook cell, and a class whose `__enter__` opens the problem
    (itself, through a method or a decorator of its own, at any depth of wrapping; one that takes the
    first step in its `__enter__` or the last ones in its `__exit__`) step it. Refused, naming the
    fix: a `with` run by a generator or a coroutine (a contextmanager or a fixture that yields the
    open problem, a cell with an `await`, an `async def`), and a problem no `with` opened (an
    `ExitStack`, `__enter__` called by hand). The later steps are not checked. A problem left open
    past its block (a class wrapping it whose `__exit__` does not end it) is caught when another
    problem opens once the code that ran its `with` has returned, whether or not its loop ran: the
    new problem is refused, naming the one left open, which is put back. Until that code returns it
    is not caught: a problem opened after the block in the same function runs inside the one left
    open (one that puts back what it does is refused as run before its steps), and a later block
    that steps a problem left open (a wrapper that hands the open problem back on a second entry)
    steps it. A refused problem is put back and closed where it is refused, so nothing is left
    open, and the block's end then runs nothing. `while p:` and `while p.next:` raise too:
    neither has a truth value. A wrapper over `iter(p.next, None)` that asks for the next step
    before it hands over the one it has (one that reads ahead, as `more_itertools.mark_ends` does)
    runs the body a step late: the first step's body never runs, and one runs after `p.next()` gave
    None. That is not checked; step through a wrapper that hands each step over before asking for
    the next (tqdm's does).
  - **Loops nest;** only the innermost open problem is stepped: asking an outer problem for its next
    step, or stopping it, while a problem or a block opened in its step is still open raises
    `IllegalArgument`, naming the inner problem (where its loop has ended or the code of its `with`
    has returned, a class wrapping it whose `__exit__` does not end it). At its own step a problem is not called again (`p()`), is given no child
    (`p.simulate(...)`), and its laid-out children are not called (it runs them there already): a
    problem run there is its own (`s.simulate(..., name=...)()`). A loop is stepped in its own
    thread and from outside its problem (not from its step code). A `StopIteration` raised inside
    the problem is a `RuntimeError` of the loop.
- **A problem that is built and never run warns** (`RuntimeWarning: <solve problem of ...: not
  run> was never run`) when its last reference goes, as Python warns of a coroutine never awaited:
  for a bare `s.solve()`, which solves nothing, that is the statement itself; for a problem kept in
  a function's variable, the line that called the function; at the end of a script, no line. Like
  the coroutine's, the warning cannot stop the script, even with warnings made errors.
- At a prompt a problem shows what it is: `not run`, `open`, `ran`, `failed` (its opening or its
  last run raised), `left` (its loop was left at a step), or `stopped` (`p.stop()` ended it before
  its end: a candidate, a point or an output time left). Its `Result.outcome` says the same.
- While problems are open inside one another, only the innermost runs its points.

**Tags say what a problem has.** What a system declares (unknowns and their limits, equations,
objectives, signals, integrated states, procedures) and the parts it holds may each carry a tag, or
several (`tag="design"`, `tag="design,trim"`). One rule holds for all of them: **what has no tag is
always there; what has one is there when the problem asks for it**, with `tags=`, on every verb.

```python
s = room()
s.tags                    # -> {"design": ["heater.size", "hold"], "controlled": ["thermostat"], "tune": ["control.kp"]}

s.solve()()                              # what has no tag: T, for the heat to cover the loss
s.T                                      # -> 15.625
s.solve(tags="design")()                 # and what is tagged "design": the size, for T to be the target
s.T, s.heater.size                       # -> (20.0, 1.28)

s.simulate(0.1, 2, tags="controlled")()      # a march with the thermostat
s.simulate(0.1, 2, tags="controlled,!J")()   # ... that does not add up J
```

| an entry of `tags=` | names |
|---|---|
| `design` | everything with that tag |
| `control.tune` | everything with that tag inside the part `control` |
| `heater.size` | one thing, by its path: an unknown or a state by its field; an equation, a limit, an objective, a signal or a procedure by its name; a part by its slot |
| `strong.max` | one side of the limit declared as `strong` (`*.max`: every max) |
| `!control.kp.max` | leaves out a side that goes with an unknown or a state |
| `signals` | every one of a kind: `unknowns`, `limits`, `equations`, `objectives`, `signals`, `states`, `procedures`, `parts` |
| `control.*`, `th*` | a pattern of any of these: a `*` is any text |
| `!entry` | leaves out what `entry` names, whatever else asks for it; a part with everything in it |

- A call without `tags=` asks for `default`; `tags=""` asks for nothing (what has no tag). Exclusions
  alone are taken from what a plain call has (`tags="!heater"`).
- An entry that names nothing the system has, with what the call puts in its slots, raises
  `IllegalArgument` before anything runs, with the nearest name there is.
- The `min=` and `max=` given to an unknown or a state go with it, wherever it is; a `Solver.limit` is a
  declaration of its own, with its own tag. All those that are there hold.
- What is declared `active=False` is there only where an entry is its path in full (no pattern:
  `tags="*"` turns none on).
- A field may be declared an unknown under two tags, each with limits of its own, and a state may have
  two rates, each with a tag; a problem that asks for both rates of one state is refused.
- **The tag of a part** covers what the part declares: a problem that does not ask for it has none of
  the part's unknowns, equations, signals, states and procedures (its values are recorded all the same),
  and the tags of what the part declares count only where the part is there. An entry that names
  something in the part by the part's name brings it (`heater.design`, `heater.*`).
- A part has the tag of its slot, whatever the slot holds (`heater = Slot.define(Heater, tag="winter")`),
  and its own, wherever it is held (`Heater(tag="winter")`: one member of a collection, or a component an
  input puts in). Where both have one, asking for either brings it.
- A component's own tag is a field of it, `tag`: it can be written (`s.heater.tag = ""` is no tag), by a
  procedure too, and swept by its path (`s.solve(**{"heater.tag": ["", "off"]})` runs with the part and
  without it). A class gives one to its objects by a plain value in its body (`tag = "winter"`), and
  declares nothing else by that name. It is no column of a row, and says nothing in the component's own
  problems.
- A tag is a plain name: one with a dot, a `*` or a `!`, or that is the name of a kind, is refused where
  it is given.

A solve left with no unknown evaluates, and says so with a `ProblemWarning` that names the unknowns it
could have asked for; `vars=""` says that it solves for nothing on purpose.

**A limit** keeps a value at or above a `min`, at or below a `max`. It is given with an unknown or a
state and goes with it, or declared by itself on any value:

```python
Solver.declare_var("kp", min=0.0, max=5.0)         # with an unknown
Time.integrate("h", "dh", min=0.0, max="height")   # with a state
Solver.limit("stress", max="allowable")            # on any value
Solver.limit("flow / area", min=0.5, max=2.0)      # ... or an expression of them
Solver.limit("kp", max=1.0, tag="gentle")          # one more on the unknown, asked for by its tag
```

- A side is a number, a path or an expression of the paths of what declares it (`max="0.5*room"`), or a
  function `(system, problem)` of it and the problem running. Anything else is refused where it is
  written, and so is a text that compares: `Solver.limit("stress <= allowable")` names
  `Solver.limit('stress', max='allowable')`.
- On a field the problem moves (an unknown, by any name its signals give it) a number is a bound given to
  the optimizer, and of several the tightest holds; any other side is an inequality, read at each x. On any
  other value every side is an inequality. A march holds a state within all the limits it has (see
  "Limits of a state") and, unless it solves (`run_solver=True`), reads no other.
- Each side goes by the name of what gives it: `kp.max` of the unknown `kp`, `strong.max` of the limit
  declared as `strong`.
- `vars={"wall": {"min": 0.01, "max": "0.5*depth"}}` gives a field that no declaration names its limits at
  the call.

**A declaration is written in the class body that declares it**, and belongs to that class, under one
name. Once the class is built, these raise `SchemaError`, naming the declaration and what to do: a write
of one of its attributes, the same declaration in the body of a second class, and a write of a setting
every declaration inherits (`Solver.on_missing = "error"`). A variant is a declaration of its own, with a
tag; a limit that changes names what it follows (`max="allowable"`).

**A class is forged, once, before an object of it is made**, a subclass that only changes a default
too (`Light = forge(type("Light", (Gas,), {"constant": 4124.2}))` makes one in a line). A base class
is forged where it writes a declaration, a `field` or a value for an inherited field
(`@forge class Shared(Configuration)`), and holds what its declarations name, as every class is
checked on its own (`graph.verify()`); one that only adds methods and properties need not be. What
would be lost raises `TypeError` instead: an object of a class that is not forged where it is made,
such a base where the forged class is defined, and a second `forge` of one class.

`solve` and `search` take the optimizer's settings as `config=` (a dict or a `RunConfig` of `method`,
`tol`, `options` and `success_thresh`); `simulate(run_solver=True)` takes the settings of its solves
the same way. `eval` given a solver option raises `IllegalArgument`, naming the verb that takes it.

`search` needs a min and a max on every unknown, each a number; `config.options` go to
`scipy.optimize.differential_evolution` (`seed`, `maxiter`, `popsize`, …). A search that uses up
its iterations or evaluations keeps its best point and reports `success` false; when that point
breaks a limit it is put back, like any failed point.

**The optimizer's inputs.** Where it starts, and how it searches, each said one way:
- **The start** is the unknowns as the point has them: given as inputs (`s.solve(vars="x,y",
  obj="f", x=4.0, y=3.0)`), else as the system holds them. A list is several starts, a point of the
  input matrix each, each solved from its own (`x=[4.0, -4.0]`: two answers, a row each). A search
  starts there too (its first step), its start a member of its first population.
- **A search's first population** is given by the unknowns' paths, a value per member for each (at
  least five): `config={"options": {"init": {"x": [...], "y": [...]}}}`; it is evaluated as given (the
  start is not put in it). A positional array is refused, naming that spelling; differential
  evolution's own methods (`"latinhypercube"`, `"sobol"`, `"halton"`, `"random"`) are taken as they are.
- **The settings** are `config=` alone: a solve's `method` (any of `scipy.optimize.minimize`'s), its
  `tol`, the method's own `options` passed through (budgets such as `maxiter`, a `seed`, a
  `popsize`), and `success_thresh`. A key that is no setting of the run is refused, naming it inside
  `options`; an option differential evolution does not take is refused, naming those it takes; a
  `method` given to a search is refused, naming `solve(config={"method": ...})`.

**Naming the problem at the call.** `solve` and `search` take the problem by path:

```python
s = room()
s.solve(vars="wall", zeros="loss - 0.4")()                         # an unknown, and an equation: loss - 0.4 = 0
s.wall                                                             # -> 0.12
s.solve(vars="T,heater.size", zeros="balance,hold")()              # declared ones, by their names ...
s.solve(vars="T,*.size", zeros="bal*,hold")()                      # ... or by patterns of them
s.solve(vars="T", tags="design")()                                 # the unknown named, the rest by tag

s = room()
limits = {"wall": {"min": 0.01, "max": 1.0}}                       # an unknown with limits
s.solve(vars=limits, obj="cost")()                                 # an objective to minimize ...
s.solve(vars=limits, obj="-cost", kind="max")()                    # ... or to maximize
s.wall                                                             # -> 0.12
s.solve(vars=limits, obj="RSS(loss - 0.4, 10*(wall - 0.2))")()     # an objective written as an expression
```

`obj=` and `zeros=` take expressions as well as paths (see "Expressions" below); names given in one
string are split at the commas outside brackets (`obj="RSS(a, b), c"` is two objectives).

- A problem named this way has no other unknown, equation, objective or limit; a `tags=` given with it
  adds those it asks for (a named part replaces that part: `vars=` the unknowns, `obj=` the
  objectives, `zeros=` the equations). Its signals, states and procedures are those with no tag, and
  those the `tags=` asks for.
- An entry of `zeros=` or `obj=` is the declared equation or objective of that name
  (`zeros="turb.balance"`), a pattern of declared ones, or an expression. In a pattern the `*` stands
  for a name or for the start or the end of one (`pipes.*.balance`, `*.balance`, `bal*`); a `*` between
  two names is a product. A declared objective goes by its own kind, minimized or maximized.
- A pattern names the active declared ones of the parts that are there, and one that matches none is
  refused. A path in full names its one thing whatever its tags, and brings the part that has it. What
  `tags=` leaves out (`!entry`) is not there to be named: refused.
- A named unknown is the one declared on that field, with the limits it was given there (`tags="!x.max"`
  leaves one out; a `Solver.limit` on it is there where the `tags=` ask for it); a field is named by any
  path that reaches it (its object held by two slots: either one). A field no declaration names is an
  unknown without limits, or with those a dict gives (`vars={"w": {"min": 0.0, "max": 2.0}}`; a declared
  unknown given limits is refused).
- Names that leave no unknown raise `IllegalArgument`, and so do names that leave nothing to solve
  it for (name an `obj=` or `zeros=`: a value of the system, a field the loop body writes, or a
  problem run at each step by its label, `obj="SUM(runs.q[-1])"`); so does a path that is not on the
  system.

**A steady solve.** `solve(steady=True)` makes every state the problem has (integrated fields and
state-space states) an unknown and every rate an equation equal to 0; `steady={"x": 1.0}` holds the rate
of the state `x` at 1.0 (an equation) and the others at 0. A key that is no state is refused, and so is
one rate held at two values (two states of one rate). An integrated state goes by its field's path
(`tank.h`), its equation by its rate's (`tank.dh`; a rate given as a function, by the function's name;
where another equation has that name, with its state's after it, `tank.dh (tank.top)`). A state with
limits is where a march would come to rest: where its rate is 0 within them, or at a limit its rate
pushes it past (`tank.dh` is that push still). A rate held at a value is held at it, limits or not.

**An unknown that is a state.** A field may be both. A solve without `steady=` moves it as any unknown:
it finds the value a march starts from. A simulate marches it by its rate.

```python
s = room()
with s.solve(vars="T", zeros="runs.T[-1] - 16") as pb:    # T now, for it to be 16 two hours on
    pb.simulate(0.1, 2, name="runs")
s.T                                                       # -> 16.3
```

A problem that would move it twice is refused as it opens: a steady solve, whose unknowns the states
are already, and a simulate with `run_solver=True`. Give the declared unknown and what it is solved for a
tag, and ask for them in the solves they are for.

**How a solve is solved.** The engine chooses the method from the problem's shape — no `method=` or
`config` needed:
- **A square set of equations with no objective** (as many `con_eq` / `zeros=` as unknowns) is a
  root-find: `scipy.optimize.root` drives the residual vector to zero, reaching the root where a
  least-squares objective stalls near it (`examples/ready/spool.py` off-design,
  `examples/ready/fixed_point.py`). It asks the model for nothing outside the bounds of the unknowns:
  where `root` would leave them, `scipy.optimize.least_squares` looks within them, a root on a bound
  included. A root that breaks another limit is none. The rates of a steady solve are such equations, and
  so are the ones a march solves at its rates (`run_solver=True`).
- **A single-unknown smooth objective with no constraints** is solved gradient-free (Nelder-Mead),
  which reaches a flat optimum that a finite-difference gradient floors short of
  (`examples/ready/multipoint.py`). It is a *local* search from the state the solve opens from: on a
  multi-modal objective it finds the nearest optimum, not the global one, and started on a flat
  plateau it stays there — give a `search` (differential evolution) when the global optimum is
  wanted. A run that exhausts its budget without converging (an objective with no finite optimum)
  reports failure, not a point. A candidate the model cannot evaluate (its getter raises) is
  stepped away from, never taken as the answer, and a solve that does not converge names the first
  such error and where in its answer's message; the start is evaluated first, so a start the model
  cannot evaluate raises the model's error, and the engine's own refusal (`IllegalArgument`) stops
  the solve.
- **Otherwise** — an objective with constraints, several unknowns, or an explicit `method=` — it is
  a constrained minimization (SLSQP); `search` is differential evolution over the bounds.

A root that does not converge falls back to the minimizer, and so does a root solve the model raises
in (warned, naming the error); the engine's refusal (`IllegalArgument`) there raises at once. A solve that
does not converge says in its answer's message which unknowns ended at a bound, by the name of the limit
(`wall is at its max 1 (wall.max)`), and which limits are broken there, and by how much. A
system with more than one root, or a local optimizer with more than one optimum, reaches the one
nearest the state the solve opens from,
so a warm start or a physical initial guess selects the branch. A steady solve whose rates are 0 at
places side by side (a body nothing holds is at rest anywhere; so is a distance that is only counted)
answers with the one nearest that state, and warns, naming the states that can move: where something
else decides them (a mass that is conserved), the model has to say it. A solve with an objective succeeds
where its solver converges, whatever the objective's value there; it is held to a threshold only
where one is given (`config={"success_thresh": ...}`, or a `success_thresh` of the system's): the
value minimized must end below it (for `kind="max"`, the objective's negative). A threshold of 0 or
None is none, and a solve that does not converge fails whatever its threshold. A solve or a search
whose objective and constraints took exactly one value at every one of two or more points it tried
warns once (`RuntimeWarning`), naming what it reads: what it reads did not change with its unknowns
(a value put back before it is read, a field the loop body does not write).

**Problems nest.** A problem run while another is open (from a procedure, or in the block of a
`with`) has its own `tags=` and `Result`, and the outer problem resumes when it returns.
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
  list) or yield problems: its problem runs them there, each read by the name it was given
  (`name=`), else by the procedure's, and sends each yielded one's `Result` back into the
  generator. They may be on any system, one the problem does
  not hold too: each is a child of the step's case. A component's step code names its problems by
  its path (`inner.runs`: the step code `runs` of the component in the slot `inner`);
- the problem's children. A verb called on an open problem builds a child and attaches it:

  ```python
  s = room()
  with s.solve(vars="control.kp", obj="SUM(runs.quality[-1])") as pb:
      for place in s.sites:                   # laid out, not run here
          pb.simulate("adaptive", 2, site=place, tags="controlled", name="runs")
  s.control.kp                                # -> 0.35
  ```

  The block runs once and lays out; leaving it runs the solve, and every candidate (and the
  answer) runs each child from the state the step leaves. The objective reads the children by their
  label (`obj="SUM(runs.quality[-1])"`, see "Expressions"). A child's own `with` block runs nothing:
  it lays out the child's children (`with pb.solve(...) as fit: fit.simulate(...)`). A child's
  `Result` goes under the problem's current case (`case.children`), named by `name=` (else the
  verb and its place, `simulate0`); `child.result` is its last run. A verb called on the system
  inside the block builds a free problem that nobody runs: it warns, and says to call the verb on
  the open problem.

  A child that reverts (an `eval`, by default) leaves only its `Result`: the inputs it was given
  are put back when it ends, so they are gone before its parent reads anything. To have a child set
  the condition its parent evaluates at, keep it (`pb.eval(c=3.0, name="sub", revert=False)`: what
  it keeps belongs to the step), or read the child's own value by its label (`obj="sub.q"`: the value
  the child recorded at its condition). In a simulate's body only keeping applies, by an eval or a
  solve: what a march reads is its rates, which no value read by name stands for. A simulate there
  does not keep: kept, it would march the state on while the march's clock stands at the output
  time (two clocks on one state), and that raises, naming what works: the input written in the loop
  body (`s.q = 2.0`) or kept by an eval (`s.eval(q=2.0, revert=False)()`), a look ahead that puts
  its run back, a run after the march's block. An input a child was given at the value the
  field held, at every point, loses nothing when it is put back, and is not watched. A field a child
  of the step (attached, given by the step code, or run by the loop body) put back -- an input it
  was given (at its source where that is a signal's target, by the child's own signals), a
  component it put in a slot, an unknown it solved, and the same of the
  problems within it -- that the problem's objective, equations or limits read, by their rows (the
  access map: directly, through a property, an expression, a component in a slot, through the
  selected signals and pre procedures that feed what they read, and, where the child or the problem
  marches, through the integrators), is watched to the end of the step:
  the problem stops with `IllegalArgument` when it reads its answer, naming the child, the field and
  both ways out. Where the map cannot follow one of those readers, or what feeds them, whether it
  reads the field cannot be known: the run stops the same way, and the message names the reader and
  asks what it reads (`reads=`). A child that keeps puts back only what reverting problems within it
  put back. The problem's own fields are never watched: its unknowns (a simulate solves for none of
  the system's unless `run_solver=True`: its own are its inputs and its states) and its inputs, by
  any of their names, and the fields of a component it puts in a slot; an input of the rows of
  `inputs=[...]` is its own only where every row gives it. A value the step itself writes to the
  field (its code, the loop body, a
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
- the loop body, when the problem is stepped (`while p.next():`). A problem it runs is a result of
  the step: its `Result` goes under the step's case whatever its system, and into the record, keyed
  by its label (`name=`) and the step; it is watched as a child is.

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

**A raw block** follows the same rule: `with Scope(system, {...}, revert=False): ...` keeps
what the block changed, and the default puts it back, inside another block too. Entered, a block
gives its run (`with Scope(system, {}) as run:`): the problem's options and what it compiled are read
there. The block object itself holds only how it closes (`revert`, and what an error does: `on_fail`).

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
s = room()
s.solve(vars="wall", zeros="SUM(heater.heat, 0.1) - loss")()       # paths of the system

with s.solve(vars="heater.size", zeros="MEAN(runs.T[-1]) - 16") as pb:
    for place in s.sites:
        pb.simulate("adaptive", 2, site=place, name="runs")        # the runs labelled runs

spare = Solver.limit("heater.size", min="MAX(loss, 0.5)")          # a declaration
```

- **A path** (`heater.size`) is a field or a property of the problem's system, through its slots, read as
  the system is at the step. In a declaration, a path is read from the object that declares it.
- **The record of the runs.** Every run (one call of a verb: a simulate, an eval, a solve, a search)
  made inside a problem run outermost is kept in that problem's record, a block for each point of the
  run's input matrix, its rows keyed by: its label (the `name=` given on its verb, else the verb); the
  step of each loop it ran inside, named by that loop's problem (its name, else its verb): a solve's
  or a search's candidate and its answer, an eval's point, a simulate's output time, numbered from 0
  in each run of the loop; its number among the runs of its label at that step (`nth`); its point
  (`case`); its outcome (`ran`, `stopped`, `left`, `failed`). A label is plain (`name="sims"`) or
  built with numbers of your own (`name=f"sims_{i}_{k}"`): the steps are recorded either way, so a
  plain label in a loop body never meets itself at another step. The record is kept for the life of
  the run of the outermost problem; the setting `FORGE_RECORD_ROWS` (an environment variable) caps the
  rows it keeps (1,000,000 by default): past it the oldest runs' rows are dropped, with one warning
  naming the cap, and a read
  that reaches them raises, naming it. See "What a run returns" for the record as one DataFrame.
- **A label's column** (`runs.quality`) is the value `quality` the runs labelled `runs` recorded: every
  row of each run (a transient's rows at its output times; an eval point's row; a solve's answer).
  By default, the runs of the current step: the step of the problem whose expression it is, and of
  each problem around it. A run is read by its label wherever it ran: laid out on the problem
  (`pb.simulate(..., name="runs")`), given by step code (named by the procedure, else by the name it
  was given), run by the loop body, or run inside any of those. A label is named apart from its
  system's values (`name=` that is a field, a property or a slot of the system raises), and from the
  record's keys (`record`, `label`, `nth`, `case`, `outcome`, `row`, `time`); a name that is no single name
  (`runs.a`, a list) raises.
- **A pattern** has a `*` anywhere in a label: `run_*.quality` reads every label that starts with
  `run_`, `*sims*.q` every label that holds `sims`, `*.q` every label. `**` raises, naming `*`. A
  product is written apart from a label: `w * runs.q` (`w*runs.q` reads the labels the pattern `w*runs`
  matches; a number or a bracket before the `*` is a product too: `2*runs.q`, `(w)*runs.q`).
- **Brackets select.** Rows by position, in each run, as Python counts them: `runs.q[-1]` its last row
  (the value it ended with), `runs.q[0]` its first, `runs.q[-10:]` its last ten, `runs.q[::2]` every
  other one. Rows by time: `runs.q[time=5:]` the rows recorded at t >= 5, `runs.q[time=2:4]` those at
  2 <= t <= 4 (both ends in; a time within round-off of an end is at it: an output time 3 × 0.1 is
  0.30000000000000004, in a window that ends at 0.3), `-1` as a window's end the run's end
  (`runs.q[time=5:-1]` is `runs.q[time=5:]`), `runs.q[time=5]` the row at 5. A run with no row in the
  window, a negative time otherwise (naming the positions), and a time of a run that records no time
  (an eval's point: naming its positions) raise. A mask selects the rows where it holds
  (`runs.q[runs.q > 2]`); a run it keeps no row of drops out of what reduces it. Runs by key: the step
  of a loop, by its problem's name: `runs.q[outer=-1]` the runs of outer's last step, `outer=3` of its
  step 3, `outer=-3:` of its last three (a range has both ends in), `outer=:` of every one; negative
  numbers count from the end (the step a loop is at, while it runs); `case=` and `nth=` the same way.
  Keys and one position or mask share a bracket: `runs.q[-1, outer=-2]`. A key of a loop the problem
  runs inside, or of the problem itself, replaces its current step; the loops inside it are then
  loops below.
- **A loop below.** Where the runs of a label ran inside a loop below the step (a nested solve's
  candidates, an eval's points, a simulate's output times) at several of its steps, the read says
  which: it raises, naming `runs.q[-1, inner=-1]` (its last step: a solve's answer) and
  `runs.q[-1, inner=:]` (every one). So a problem a simulate's loop body ran at each output time is
  read by the simulate's key: `SUM(look.m[-1, sim=:])` adds the value each one ended with, at every
  output time. A key that names no loop the runs ran inside raises, naming those they did; one that
  names two loops on the way to them (two problems of one name) raises, naming `name=` on a verb.
- **What ran.** A label no run of the step has raises, naming what ran there (and the steps of the
  problem where the label ran); one no problem laid out on the problem (at any depth), no step code
  and no loop body can supply raises when the points start. A run that was left at a step (a `break`,
  an error caught) or failed with its error caught has no value: reading it raises, and so does
  reading a run that ran inside a loop run that was left or failed. A run stopped with `p.stop()`
  ended where it stopped, and is read there like any run. A run that recorded no row raises.
- **The reduction.** The runs a column reads are a table: a row per output time (or per point), `time`
  a column of it, each run's rows its own. A reducer (`SUM MEAN MAX MIN RSS SS`) reduces everything it
  is given to one number, as pandas reduces a column: every selected row of every run of each column,
  with the numbers and values given beside them. `MEAN(runs.q)` is the mean of every row of every run;
  `MAX(runs.q, 0.05)` the largest row, or 0.05. `MEAN` over rows is their plain mean (a time average is
  `INT(runs.q[time=a:b]) / (b - a)`). `INT` integrates each run's selected rows along that run's own
  time and adds the integrals: an integral never crosses from one run into the next (trapezoids between
  adjacent rows; a gap a mask makes is not bridged; a run spans the time from its first row to its
  last); over a run that records no time it raises. Positions, time windows and masks select rows
  within each run, so `SUM(runs.q[-1])` adds each run's end value.
- **`by=` segments.** Every reducer, `INT` too, takes `by=<name>` or `by=(<name>, <name>)` and gives one
  value per distinct value of what it names: `run` (each run), `label`, `nth`, `case`, the name of a
  loop the runs ran inside (its steps: `by=outer`), `time` (rows grouped by their time), or a value the
  runs record (`by=site.g`: rows grouped by that value). The result is a segmented value; an enclosing
  reducer reduces its values with whatever else it is given:
  `MEAN(MEAN(runs.q[time=5:-1], by=run))` is the mean of the run means, `MAX(MEAN(runs.q, by=run))`
  the worst run's mean, `MAX(MEAN(runs.q, by=run), 0.05)` the largest run mean or 0.05,
  `MEAN(INT(runs.q, by=run))` the mean of the runs' integrals. An enclosing reducer with a `by=` of its
  own regroups the segments by names they carry (a segment by run carries its run's label, nth, case
  and loops' steps: `MEAN(MEAN(runs.q, by=run), by=label)`, each label's mean of run means); a name they
  do not carry raises, naming those they do. A number given beside a reducer with `by=` joins each
  segment (`MAX(runs.q, 0.05, by=run)`). `INT(runs.q, by=time)` raises (one time per segment leaves
  nothing to integrate), naming `by=run`. `by=run` always means each run: where a loop is named `run`
  too, it raises (a problem named `run` that is no loop, a laid-out simulate, is only a label). A name
  that is no key, loop or recorded value raises, naming the loops and the values the runs have.
- **Arithmetic on segmented values.** With a number it acts on each value (`MEAN(runs.q, by=run) * 2`);
  two segmented values act value by value where they carry the same names and segments
  (`MAX(runs.q, by=run) - MIN(runs.q, by=run)`), and raise otherwise, naming both; a column with one
  takes each row with its segment's value (`SUM(runs.q - MEAN(runs.q, by=run))`: each run's rows less
  its own mean; `runs.q[runs.q > MEAN(runs.q, by=run)]`).
- **The multi-valued warning** (`engforge.expressions.MultiValuedWarning`, a `UserWarning`, given once
  per run of a problem and expression). A reducer or `INT` with no `by=` whose columns hold rows of more
  than one run, more than one row in one of them, warns: it says what it pooled and names, in your
  expression, each run's end value and one value per run: `SUM(runs.h)` over two marches names
  `SUM(runs.h[-1])` and `SUM(runs.h, by=run)`. One run of many rows, or many runs of one row each
  (`SUM(runs.h[-1])`), does not warn. A `by=` value that changes within a run (its rows fall in more
  than one segment) warns, naming the value and how many runs it splits; `by=time` splits runs by
  design and does not.
- **AVG, RMS, PEAK, LAST and FIRST are no functions**: each raises, naming its spelling: `AVG(x)` is
  `MEAN(x)`, `RMS(x)` is `SQRT(MEAN(x**2))`, `PEAK(x)` is `MAX(ABS(x))`, `LAST(x)` is `x[-1]`,
  `FIRST(x)` is `x[0]`.
- **The value** of an objective, an equation or a limit is one number: a column of one run with one
  row is that row (`sub.q`, an eval's), and so is the end value of one run (`ten.late_miss[-1]`). A
  column of a run with several rows, as the whole value, raises, naming its end value
  (`ten.late_miss[-1]`) and the reducers; several runs' values raise, naming SUM, MEAN, MAX and MIN. A
  segmented value of more than one segment raises, naming the reducers written around it
  (`MEAN(MEAN(runs.q, by=run))`, `MAX(MEAN(runs.q, by=run))`).
- **A value over time is a result.** A state a transient integrates (and every property or rate
  that reads it, and a field a signal or a procedure of any phase writes from it) is marched by a
  run and put back when the run ends. A solve, a search or an eval in which a run marched it and
  put it back (a child, its step code, its loop body, its block) does not hold it: its objective or
  equations reading it plainly (`obj="quality"` where `quality = w * J`; a field a post signal
  copies `h` into) raise when the points start (where a laid-out child marches) or at the first
  read, naming the queries that read the runs from the record: one run's `runs.quality[-1]`,
  `MEAN(runs.quality[-10:])`; several of one label, `SUM(runs.quality[-1])`, `MEAN(runs.quality[-1])`;
  several labels, the pattern that matches them, `SUM(run_*.quality[-1])`; with a key for each loop
  below that ran them at several of its steps (`runs.quality[-1, inner=-1]`). So at any depth: a
  value of a problem that does not march (`SUM(inner.J)`, where the eval `inner` ran the runs, inside
  `mid`) raises, naming the runs' query. Where a run that kept its march ran after the ones that put
  it back, the error names both. The problem's own unknowns and inputs are its own (`x=0.5` given
  to the solve; a steady solve, `steady=True`); a state a run kept (`revert=False`) is read as it is, at
  that run's end (a warm start: see Transients); and a problem inside a march reads at its time a
  state the march marches and no run inside the problem put back. In a problem whose runs marched,
  where the map cannot follow code that may feed what a declaration reads (a pre procedure that
  reads a module-level table and writes a field the declaration reads), the run raises, naming the
  term that may read a marched state and the code, and asking what that code reads and writes
  (`reads=`, `writes=`); code whose writes reach nothing the declaration reads is not asked about.
- **Problems of one name that each keep what they did** (a solve keeps its answer): a value two or
  more of them changed, read plainly, is what the last of them left, and raises where the answer
  reads it, naming the read by their label (`SUM(inner.cost)`, `MEAN(inner.cost)`); problems named
  apart (`coarse`, then `fine` from where it ended) are read as they left the system.
- **Operators:** `+ - * / **` and unary `-`; comparisons, `&`, `|` and `~` make masks (bracket each
  comparison joined with `&`: `(a > 1) & (b < 2)`). Arithmetic is numpy's for every value: a negative
  number to a fractional power is NaN and a division by zero is inf, without an error (as `SQRT` of
  a negative number is NaN). The rows of two labels combine only when they are the same rows (as
  many, at the same times, the same ones kept): `INT(ca.x - cb.x)` of runs recorded at other times
  raises. A mask of two time windows is `runs.x[(runs.time < 1) | (runs.time > 3)]`; its integral is
  the one over the rows before 1 plus the one over the rows after 3.

- **Functions,** registered by what they reduce:

  | over | functions | what they give |
  |---|---|---|
  | values (reducers) | `SUM MEAN RSS SS MAX MIN` | every selected row of every run of the columns given, with the values given beside them, to one number; with `by=`, one value per segment. Of no value (a mask that keeps none), `SUM`, `SS` and `RSS` give 0, and `MEAN`, `MAX`, `MIN` raise |
  | rows (run reducers) | `INT` | a column's selected rows to one value within each run (`INT` integrates over time); several runs' values add; with `by=`, one value per segment |
  | each value | `ABS SQRT EXP LOG` | the value, value by value |

  A function's name is one name whatever its case (`sum` is `SUM`).
  `engforge.expressions.function(name, over="terms" | "rows" | "each")` registers your own; keyword
  options in an expression (`f(x, alpha=0.9)`) are numbers (negative ones too) passed to it: a
  string is refused when the expression is read, and an option the function does not take when it
  is evaluated. A reducer's `by=` is its segmentation, not an option passed to it. Registering a name again, or removing it from `FUNCTIONS`, applies to what is read
  from then on: a problem reads its expressions when it is built and when it opens, and an
  `Expression` you hold keeps the functions it was read with.
- **Checked:** an expression's grammar and its functions when the problem is built (a declaration's
  where it is declared), and the paths of the system it names then (a declaration's when its object
  is built); the labels it reads when the points start, before any step runs (a block attaches its
  children after the build): a label laid out on the problem or inside its children, at any depth,
  given by step code, or (where a loop steps it) run by the loop body, and the value it reads of a
  laid-out run is a field or a property its system has, or a transient's time. A value read through
  a component the child puts in a slot (`ev.spot.extra`, with `spot=` given to the child) is checked
  when it is read, as is whether the run recorded the value. A nested path (`inner.runs.q`) reads a
  value `runs.q` of inner's rows: inner records none, and the error says `runs` is a label of its own.
- **In a declaration** an expression reads the declaring object's paths: a run's value is named
  at the call (`obj=`, `zeros=`).
- **Strategies:** how a problem's declarations become what its solver minimizes is registered by
  name too: `WSUM`, several objectives' weighted sum with a maximized one counted negative, and
  `SS`, equations with no objective, each residual r giving 1 + r².
- A string that is one path (names joined by dots: identifiers, and a member's number,
  `cells.0.T`) is that path; anything else is read as an expression (`p1-p2` is a
  subtraction). So a member whose key is neither an identifier nor a number (`pump-1`) cannot be
  named in a declaration's or an option's string.
- Not part of the grammar: Python's own calls, attributes of a call, strings, `and`/`or`.
  An expression is parsed (Python's `ast`), never run by Python; the keys in its brackets are read
  before Python parses the rest.

## Procedures

A procedure is a method tagged `@Solver.procedure`. Use it for what a declaration cannot say: a
fan-out over a collection, a call into an external program, or a nested problem.

```python
@forge
class Sizer(System):
    load: float = field(default=4.0)
    x: float = field(default=1.0)
    grow = Solver.declare_var("x", tag="inner")
    carry = Solver.con_eq("square", "load", tag="inner")

    @system_property
    def square(self) -> float:
        return self.x**2


@forge
class Plant(System):
    sizer: Sizer = Slot.define(Sizer)
    d: float = field(default=2.0)
    dv = Solver.declare_var("d", tag="outer")
    gap_eq = Solver.con_eq("gap", 0.0, tag="outer")

    @Solver.procedure(tag="outer")
    def size(self):
        self.sizer.load = self.d
        self.sizer.solve(tags="inner")()    # a nested problem

    @system_property
    def gap(self) -> float:
        return self.sizer.x - 3.0


plant = Plant(sizer=Sizer())
plant.solve(tags="outer")()
plant.d                                     # -> 9.0
```

- **When it runs** is its `mode`. `mode="pre"` (the default) runs with the pre signals every time
  the system is brought up to date: when a problem is entered, at every x the solver evaluates, at
  the answer, at every rate evaluation of a transient, after a revert. `mode="post"` runs with the
  post signals once the state is final: at the answer of a steady point and before every row, so
  each row holds what it wrote. A transient's rows are at its output times: a post signal or a post
  procedure there runs once per output time, and what it writes holds until the next one (a rate
  that reads it sees it change every `dt`, from the output time on: the march goes on from there,
  as after step code; feed a rate from the pre phase for a value that follows the state), so such a
  simulate is given `dt` (see "Transients").
  The post signals are applied once, before the post procedures: a post signal does not see what a
  post procedure writes in the same phase. The post phase runs once per state, so a post procedure
  or a post signal may book or count (`self.total += ...`). `mode="both"` runs in both phases.
  `mode="each"` is step code: it runs once per step of its problem (see "A problem's steps").
- A procedure with no tag runs in every problem; `@Solver.procedure(tag="design")` runs where that
  tag is asked for.
- The pre signals and the pre procedures run in an order their rows give (what each reads and
  writes: the access map's rows, `engforge.access`, resolved on the objects the system holds when
  its problem is built): each after every signal or procedure that writes what it reads, each once
  per pass; where no row orders two, as declared: the signals in declaration order, then the
  procedures, parents before children and in definition order within a class. A pass keeps the
  declared order where one of them has a row the rule cannot follow (the class warning names it and
  the statement it needs), runs a problem (itself, through a getter it reads, or as a stated
  function whose source may), reads through a component held in a field that is no slot, or where
  two of them write one field. A procedure may put a component in a slot: that component runs its
  own procedures in the same pass, the rest of that pass as declared (a component whose procedure
  keeps putting a new copy of itself in the tree is refused: that pass would never end). The members
  of a wide collection run theirs, as components in slots do (a procedure on the owner that also
  does a member's work does it twice); the members of a one-at-a-time collection do not.
- Pre procedures take only `self` and run many times per solve, so they must give the same result
  when they run again from the same inputs. The engine checks it: a second pass of signals and
  procedures, in the declared order, must change nothing (where the pass ran in the rows' order and
  the verb states `settle_tol=`, a check whose every change is within it is confirmed by one more
  such pass). If it does, the engine warns once and repeats passes in the declared order. Where the
  pass ran in the rows' order the warning says a row is wrong and names, for each field that moved,
  the signals and procedures whose rows write it, the statements (`reads=`, `writes=`) on their rows
  as the objects held have them, and the causes it cannot tell apart from one pass (a read a row
  leaves out, a write a row leaves out, a field another one writes past its row, a procedure that
  does not repeat itself); `engforge.mapping()` names the exact read or write outside a row
  (`tally.disagreements()`). Where the pass ran in the declared order it names the fields that one
  pass left unsettled. A pass with no pre signal and no pre procedure runs nothing and is not
  checked. A **coupled loop** — signals and procedures feeding each other toward a fixed point
  (`examples/ready/fixed_point.py`) — is a block of the pass: its members alone iterate, in their
  declared order, until a round of them changes nothing (compared exactly), up to 25,000 rounds,
  and what it feeds runs once it rests (passes repeated in the declared order stop at 25,000 too).
  The engine accepts nothing short of that unless the verb states a tolerance: `settle_tol=1e-9`
  ends a loop's rounds, and the passes, at one whose every change is within it, measured against
  `max(1, |value|)` (element by element for an array, by its modulus for a complex value). A loop
  that ends in a cycle of its last bits (an under-damped loop, a value computed through a much
  larger one) therefore needs a tolerance; the stop at the cap names the values still moving and by
  how much, which is the tolerance to state. A settle starts a loop from what feeds it: what the
  loop reads from outside it runs first, then its members iterate from the values they hold. A loop
  with more than one fixed point rests at the one that start leads to; a bound or a floor on a value
  (clipped to where it has a physical meaning) keeps a model off a branch with none. A number that
  turns infinite or NaN after changing as a number in the settle (a loop that overflows, or leaves a
  function's domain) stops the run at once, and so does a member of a loop that was a number when
  its rounds began and rests at infinity or NaN (it left its domain): a value with no meaning in
  some state is better None there; a value that is infinite or NaN from its first change (a value a
  loop feeds, computed once the loop rests, or a read-ahead's) is kept as it is. A kept transient, which
  marches the clock at every pass, is no fixed point: it has 10 passes. The check sees the fields
  of the components the system holds in its slots and collections, by assignment: keep what a
  procedure computes in fields, or compute it when it is read; a plain attribute (any `_name` is
  one), a component kept in a list or a dict, and an array or a list changed in place
  (`self.x += dx`: assign `self.x = self.x + dx`) are not checked.
  When a solve fails, the last x it tried are checked too, so a read-ahead that shows only there is
  reported and the solve is made again repeating passes.
- A procedure that starts a problem selecting it again is refused (`IllegalArgument`): tag it with
  a tag the inner problem does not select.
- `update()` is an ordinary method: the engine never calls it. Tag it `@Solver.procedure` to run it
  on every evaluation.

## Signals

`Signal.define(target, source, mode="pre")` copies `source` onto `target` in the pre phase (every
evaluation), the post phase, or both.

- **Which are on.** One with no tag, always; one with a tag, where it is asked for, as every
  declaration. `tags="!name"` (dotted for a signal declared below: `"!sub.name"`) drops either; `vars=`
  never adds or drops a signal.
- **One quantity.** A pre (or both) signal from a field to a field makes the target its source
  under another name: an unknown declared on any name of it is one unknown (bounds of every name
  intersected, `Xans` reports every name), in a solve and in a march that solves
  (`run_solver=True`), and an input given for any name is written to the source: where it is an
  unknown, that is the point's start. A chain of them needs no order.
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
members), and so does an unknown declared through another one (`tags=` names it by the declared
path, `Xans` reports it by both); a collection's slot and a member with the same name are refused, by
name. A path to a field of every member of a wide collection (`legs.K`) is a signal target only, not
an input. A one-at-a-time collection (`wide=False`) brings to the row its own fields and its current
member's fields and properties, under the collection's path (`cells.v`: the current member's `v`),
and no declarations. An input follows the same paths: it names one field, so a path to every member
of a wide collection is refused, and a path goes through at most one one-at-a-time collection unless
it gives each member's key (`bays.b.segs.q.x`).

## The input matrix

Every verb takes an input matrix. Inputs can sweep:

- **Plain keys cross as an outer product:** `solve(x=[1, 2, 3], y=[1, 2])` → 6 points.
- **A comma key groups subkeys that vary jointly** (rows are zipped, not crossed), then crosses the
  remaining factors — a *partial* factorial:

  ```python
  s = room()
  res = s.eval(**{"target,control.kp": [(20, 0.2), (18, 0.4)], "wall": [0.10, 0.12, 0.14]})()
  len(res.cases)    # -> 6
  ```

  Subkeys may be dotted, tying a system field to a component field:

  ```python
  res = s.eval(**{"T,site.outside": [(15, -5), (20, 5)]})()    # 2 points: (15, -5) and (20, 5)
  res.dataframe["loss"].tolist()                               # -> [0.64, 0.48]
  ```

- **Rows, `inputs=[{...}, {...}]`**, are crossed innermost and override on key collision.

The expansion is pure stdlib in `engforge/inputs.py`; `count_points(...)` is the dry run before an
expensive sweep.

## What a run returns

Calling a problem returns a `Result` (`engforge.results.Result`) — the explicit owner of its rows
(a problem opened with `with` has it as `p.result`):

```python
res = s.solve(wall=[0.10, 0.12, 0.14])()

res.cases                 # list[Case], one per input point
res.cases[0].dataframe    # just that point's rows
res.dataframe             # the whole run, combined
```

`Result` is also a `Mapping` over two reserved keys, each by input point:

```python
res["output"][0]["success"]    # -> True
res["input_sets"][0]           # -> {'wall': 0.1}
```

A point's solver output says whether it converged (`success`), where the solve started and ended
(`Xstart`, `Xans`: the unknowns by path), its objective or its residuals (`Yobj`) and every equation
and limit it held (`Ycon`), each by the name it is declared by: `turb.balance` (left side less right),
`tank.dh` (a rate of a steady solve: 0 where its state is at rest), `strong.max` (a side of the limit
`strong`), `x.min` (of the unknown `x`). A limit's value is how far it is from being broken, negative where
it is.

`Result.__getitem__` is deliberately **not** column-like (`res["x"]` raises `KeyError`, because
`output` is a legitimate variable name in real models) — reach for `res.dataframe["x"]`.

A column has the name its field or property was recorded under, with its path through the slots:
`T`, `leg.dP`. A row holds every field, property and component value of the system.

**The record.** The `Result` of a problem run outermost holds every run made inside it, at any
depth (see "Expressions": the record of the runs), as one DataFrame, `res.record`: its index the
record's id, `record` (`res.id`, a uuid4 string made when the run opens, so that records made in
several processes merge), the keys of each run, `label`, the step of each loop it ran inside (a level
per loop, named by its problem; a loop a run did not run inside is NaN), `nth`, `case`, `outcome`,
and of each row, `row` (its place in its run); its columns the values recorded (`time` among them). It is built when it is read, never
while the problem runs; the expressions read the runs themselves. Segmenting is pandas':

```python
s = room()
with s.solve(vars="heater.size", zeros="MEAN(sims.T[-1]) - 16", name="outer") as p:
    for i, state in p:
        for place in s.sites:
            s.simulate("adaptive", 2, site=place, name="sims")()
df = p.result.record
df.xs("sims", level="label")                                   # every run labelled sims
df.xs(3, level="outer")                                        # every run of outer's step 3
ends = df.groupby(level=["label", "outer", "nth", "case"])["T"].last()    # each run's end value
ends.xs(i, level="outer").mean()                               # -> 16.0
```

The `Result` of a run made inside another is that run's own; its `record` raises, naming the
outermost problem's, and its `id` is None (its rows are in the outermost record, under that id).

## Transients

`simulate(dt, duration, **inputs)()` marches every integrated state the problem has (see "Tags") for `duration` from the time the system reads (or from the end of `after=`), once per
point of the input matrix, and returns a `Result`: one `Case` per point whose rows are the time
series (`res.cases[i].dataframe`; `res.dataframe` combines them). Scalar inputs set the starting
state; lists sweep.

**How a march advances: `dt`.** The engine steps scipy's stepper (RK45, or the method `integrator=`
names) and records a row at each output time. `dt` says where those are and how long a step may be:

| `dt` | the rows | the steps |
|---|---|---|
| a float, `simulate(0.1, 10)` | every `dt` from the start, and the end | each at most 0.01 |
| none, `simulate(duration=10)` | the start and 100 equal intervals (101 rows): `dt` is the duration over 100 | each at most 0.01 |
| `"adaptive"`, `simulate("adaptive", 10)` | the start and each step the stepper accepts, the last at the end | as long as the tolerances allow (`rtol=1e-6`, `atol=1e-9` unless `integrator=` gives others), each at most `max_dt=` where it is given |

With a float `dt` (or none) each row is read at exactly its time off the interpolant of the step that
reaches it, as `solve_ivp(t_eval=...)` does, so the values a transient ends with (what `runs.x[-1]` reads of a
run) do not depend on `dt`, unless code at an output time (step code, a post signal, a post procedure)
changes a field the rates read (or with `run_solver=True`, whose solves start from the last one: within
the solver's tolerance); a reduction of its rows (`INT(runs.x)`, `MEAN(runs.x)`, `MAX(runs.x)`) reads
the rows, so how finely it sees the series does. `"adaptive"` marches a smooth model in far fewer
steps, its rows where the stepper puts them. `dt` and `max_dt` are each one positive time (a list is
refused: a sweep of spacings is one simulate per `dt`); `max_dt` with a float `dt` or none is refused,
naming `dt="adaptive"`. The rate hooks of a state-space part are handed `dt` (the float, or the
duration over 100); under `"adaptive"`, the length of the step the march last accepted: at a row, the
step that ends there; while the stepper tries a step, the step before it (0 during the first).

A simulate that runs code at each output time (its step code, its post signals and post
procedures, those of a component an input puts in a slot, a child laid out on it, a loop body
stepping it) runs that code as often as its output times come, so it is given a float `dt`. It
raises as early as the code is known, naming `dt=` when it is given no `dt` and a float `dt` when it
is given `"adaptive"`: when its points start (what it holds, and what the components its inputs put
in bring, those given at the call too), at its first step (a loop body), and when its march starts
or goes on (a component a signal or a pre procedure puts in); given `"adaptive"`, also when the
problem is built (what it holds then, and what the inputs it is built with put in) and when a child
is laid out on it. A part an input replaces brings none of its code. A signal or a procedure of both
phases (`mode="both"`) runs at every rate evaluation too, and is no such code.
By default the system is put back (fields and time) when the run ends; `revert=False` keeps the
last transient's state and the time it ended at. `run_solver=True` solves the problem's unknowns at
every rate evaluation, and at every output time for its row: an output spacing well below the step
(a float `dt` below 0.01) adds a solve per row. An output time is a step of the
transient: step code, children and a loop body run there, and when they change a field the stepper
restarts from the state they leave (an input that steps at t = 5 is written at the output time 5; a
component put in a slot there is marched from there on); so does the post phase there, when it
changes a field the rates read (a post signal holding `u = h` every `dt` gives the hold's values
whatever steps the stepper takes).

**Warm starts: what a run keeps.** What state a run leaves is said by these options, each once:
- `revert=` (every verb): put back what the run changed when it ends (eval and simulate, by
  default), or keep it (solve and search keep their answer, by default; `simulate(revert=False)`
  keeps the end state and the time it ended at, and the next transient starts there).
- `after=p` (every verb): start from the end state and the end time of the problem `p`'s run.
- `on_fail=` (every verb): a point that fails (a solve that did not converge) is put back (the
  default), or kept (`on_fail="keep"`).
- `p.stop(revert=)`: what a run stopped early leaves (None, the default: as the options above say).

Two ways to use them, both right where they are meant:
- **Many transients from one start** (reverting): run the warm-up once and keep it, then the
  transients, each putting back what it did, so each starts from the warm state:

  ```python
  s = room()
  with s.solve(vars="heater.size", zeros="MEAN(runs.T[-1]) - 16") as p:
      s.simulate(0.5, 1, revert=False)()          # the warm start, kept: t = 1
      while p.next():
          for place in s.sites:
              s.simulate(0.25, 0.5, site=place, name="runs")()  # each from t = 1 and its state, put back
  ```

  The warm start runs once, in the block before the steps (a run there that puts back is refused:
  it would reach nothing). Every step's transients start at its end, time and state.
- **Chaining** (kept): a transient that keeps, then another that goes on from its end:

  ```python
  s.simulate(0.25, 0.5, revert=False, name="leg1")()
  s.simulate(0.25, 0.5, revert=False, name="leg2")()   # from leg1's end: time and state go on
  s.time                                               # -> 2.0
  ```

  in a loop body, in step code (yielded one after the other), or in the block before the steps.
  `duration=` counts from where a transient starts. Outside a problem, `after=` chains problems
  without keeping anything on the system (`leg2 = s.simulate(0.25, 0.5, after=leg1)`).

A problem that does not march reads a kept state as it is (its end); the transients it runs that
put back are read by their labels (see "A value over time is a result", in Expressions).

Make a variable a dynamic state with `Time.integrate(var, rate)`: `rate` is the path of a field or
of a number property, or a function `(system, problem)` of what declares it and the open problem.

**Limits of a state.** The `min=` and `max=` of an integrator
(`fill = Time.integrate("h", "dh", min=0.0, max="height")`), and a `Solver.limit` on its field, hold the
state within them: where the state is at or past its min and its rate is negative, or at or past its
max and its rate is positive, the rate is 0, and the march writes the state into its field within
its limits, each read where the state is. A steady solve finds where that comes to rest. `tags="!h.min"`
leaves this one out, `tags="!limits"` every one.

**Values over time (`Trace`).** A simulate takes a value over time where it takes an input value (a
keyword, a key of `inputs=`), by a number field's name or path:

```python
s = room()
t, night = [0, 1, 2], [20, 16, 20]                                           # hours, degrees
s.simulate(0.1, 2, target=Trace.input(t, night))()                           # a table: times, values
s.simulate(0.1, 2, target=Trace.input(t, night, step=True))()                # each held until the next time
s.simulate(0.1, 2, target=Trace.input(lambda t: 20 - 2 * t))()               # a function of the clock
s.simulate(0.1, 2, target=Trace.input("20 - 2*time"))()                      # an expression
s.simulate(0.1, 2, target=Trace.input("T + 1 - 0.1*time"))()                 # ... reading the system
s.simulate(0.1, 2, target=Trace.input(lambda t, s: s.T + 1 - 0.1 * t))()     # a function of (t, system)
s.simulate(0.1, 2, target=Trace.rate("0.5*loss"))()                          # the field marches by this rate
s.simulate(0.1, 2, target=Trace.rate("1.0", min=0, max=21))()                # ... held within its limits
s.simulate(0.1, 2, target=[Trace.input(t, night), Trace.input(t, [18, 18, 18])])()    # two profiles: two points
```

The times are the march's clock (with `after=p` it goes on from `p`'s end). A table is interpolated
linearly inside its times and held at its end values outside them; `step=True` holds each value until
the next time. The stepper stops at each of a table's times inside the march and goes on from there
with a new one, so a step never spans a corner or a jump (with `dt="adaptive"` each such time is a row).
A function takes `(t)` or `(t, system)`: one positional parameter or two, read from its signature
(another is refused, naming the two). An
expression is the expression language over the system's paths, `time` being the clock, read as
`obj=` reads one. A Trace is a declaration of the run while its point is open: a `Trace.input` is a
signal of the pre phase (named `<field>=Trace.input`, a node of `pb.map`) whose source is the Trace,
first in the declared order; its row is what an expression reads (the blocks run it after what writes
that; one of the clock alone reads nothing of the system; a function's row is not known, and the pass
keeps the declared order). A `Trace.rate` is an integrator of the field at the Trace's rate (`min=` /
`max=` its limits, whose paths are the system's), a state of the march from the field's value as the march
starts. The rows record
the field, and the run puts it back as any input. `eval`, `solve` and `search` refuse a Trace, naming
`simulate`; a Trace on a field that is no number is refused, and the rules of signals and integrators
hold: a field another signal writes, a Trace.input on a state, a Trace.rate on a field an integrator
marches already (by whatever path names it) are refused.

**The integrator.** `simulate(..., integrator=)` is the stepper's method and its tolerances: None is
RK45; a name (`"RK23"`, `"DOP853"`, `"Radau"`, `"BDF"`, `"LSODA"` — the last three for stiff models);
or a dict `{"method": ..., "rtol": ..., "atol": ..., "first_step": ..., "min_step": ..., "jac": ...}`.
How long a step may be is `dt`'s (above): `integrator="adaptive"` and a `"max_step"` key are refused,
naming `dt="adaptive"` and `max_dt=`. An unknown name or key is refused when the problem is built.

**Axes.** `Time` is the axis a transient marches: `Dim.define_axis("time", units="s")`. An
integrator declared on another scalar axis (`Years = Dim.define_axis("years", units="yr")`;
`Years.integrate("capital", "growth")`) is marched the same way; one simulate marches one axis, and
integrators spanning two are refused.

**State-space components.** A component whose dynamics are matrices (A/B/C/D) inherits the mixin of the
engforge-control package, `engforge_control.DynamicsMixin`, whose README describes it. The core marches and solves
such a part through the attributes `engforge.binding.STATE_SPACE` names, and refuses a class that lists
dynamic state variables without being one when it is made.

## Units

`field(units="m")` and `@system_property(units="m/s")` declare the unit of a value. The engine
checks the couplings its declarations make where *both* ends declare a unit, when an object is built
and when a problem starts: a signal's source and each target, an equation's two sides when each is a
single path, and an integrator's state against its rate times the axis unit (`[x] = [v]·[s]`). A
mismatch is a `SchemaError` naming both ends and their units; nothing converts (`mm` against `m`
is a mismatch). A value with no unit declared is never checked.

```python
@forge
class Cart(System):
    x: float = field(default=0.0, units="m")
    v: float = field(default=1.0, units="m/s")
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
resolves it on live objects into the graph's ids (which component a slot holds is read too).
`ArrangementMap(root)` resolves the rows the graph holds for every getter, procedure and declaration
under `root` at once (the objects of a class together, with numpy): what each reads with its own row
(`R`, `direct(obj, name)`), writes (`W`, `writes(obj, name)`) and reads through every property it
reads (its influence, `Rstar` = R (I - G)^-1, where G says what each property's getter reads:
`reads(obj, name)`); `readers(gid)`, `writers(gid)`, and the contexts whose influence the rule cannot
follow in `refused`. A problem keeps one with each binding it keeps (the same objects held the same
way): the layout of its pre pass and the check of what a reverting child put back read it.

**Statements.** A statement on the decorator is the row, in place of what the rule reads off the
source: `reads=` on a getter, `reads=` and `writes=` on a procedure (with one of the two stated, the
rule must follow the source for the other):

```python
@forge
class Odd(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)

    @system_property(reads=["a"])              # a getter the rule cannot follow
    def odd(self) -> float:
        return 2 * getattr(self, "a")

    @Solver.procedure(reads=["a"], writes=["b"])
    def stash(self):
        setattr(self, "b", getattr(self, "a"))
```

A stated path that names nothing, or a stated write of a property, is refused when a problem
starts; a path may fan out over a collection's members, and `reads=["time"]` states a read of the
clock.

`reads="*"` on a getter says that it reads anything (a table, a mesh, whatever the object holds).
Nothing warns of it then. What needs to know what it reads takes it to be everything: the pass that
runs it keeps its declared order, an answer that reads it reads every input a child put back, and
cached, its value is computed again after any write, on any object.

A property class with a `__get__` of its own (a subclass of `system_property` that scales or looks up
what its getter returns) states what that reads of the object besides its getter's reads, as paths
on the class: `also_reads = ("n",)`. They are part of the row of every property made with it; a class
that does not say is not followed.

**Functions the rule cannot follow.** The first problem (or diagram) on an object of a class whose
getters or procedures the rule refuses, and nothing states, warns once for the class
(`engforge.access.MapWarning`), at the call that started it: each such function with its reason,
where it is, and the decorator that states its row. It runs as written. Cached, its first read
raises; read by a problem's answer while an input a reverting child was given is pending, it stops
the run and asks for `reads=`. Where a filter turns warnings into errors, every such start raises
until the functions are stated or the warning is filtered.

**In the graph.** The first problem on an object of a class draws the class's rows into the problem
graph (`engforge.problem.graph.graph.G`), as the static map: from each getter's property node
`("attr", cls, name)` and each procedure's declaration node `("decl", cls, name)`, an edge keyed
`("reads", path)` or `("writes", path)` to the attribute each path names (or to the first link the
classes cannot decide, with the rest of the path as `rest`; a read of the clock to `("axis",
"time")`), with `source` "rule" or "stated". A refused function carries its `Refusal` on its node
(`refused`) and draws no edge. A declaration's paths are its names edges, keyed `(role, path)`
(`source` "declared").

**Mapping mode.** `with engforge.mapping() as tally:` runs the block with every getter, procedure, step
code and signal counted as a context: what the model's own code reads (a field, through
`__getattribute__` put on the model classes for the block only; a property) and writes. There is one
tally (`engforge.access.tally`, what the block yields), kept in the problem graph for the life of the
process: each opening adds one to its function node's `openings` and one to the `hits` of the edge of
each path it accessed (its static edge, or one the tally draws, `source` "tallied"), and every mapping
block adds to the same counts. `tally.row(cls, name)` gives each path as the probability that an
opening accessed it, with the calls and the total and own time; `tally.clear()` empties it. A write of the
value a field already holds counts; a copy the engine skips because the value is already there, and
a put-back, do not. `tally.disagreements()` lists what a context with a known row read or wrote
outside it, and `tally.suggest(cls, name)` writes the statement a refused one needs, where the tally
sees all it reads: it refuses one that read the object's storage (`__dict__`, `vars`) or a name kept
outside the fields, or that reads a module's value. A member of a collection is counted under the
collection's path (`legs.dP`). A mapped run computes the same values, though a chain of getters
reaches less than half as deep before Python's recursion limit; it is slow (a field read costs about
twenty times what it does otherwise), and outside the block nothing is left. It does not nest.

The tally is a tool for writing models: nothing a run does reads it. A cached getter, the blocks of
a pass and the check of what a reverting child put back read the rows the rule or a statement gives.

**The problem's map.** `pb.map` is the access map of the problem's system as its run reads it, as a
networkx graph, with the problem not run and the system left as it was: a node per getter, procedure,
declaration and address, named by its path (`"comp.x"`; a getter's node is its property);
edges `reads` (an address to what reads it with its own row), `writes` and `feeds` (a signal or
procedure of the pre pass to one that reads what it writes), each with its `kind`. What an address
influences is what it reaches (`networkx.descendants(pb.map, "comp.x")`). Each context of a pre pass
laid out in blocks has its `block` (the place of its block in the pass's order) and `loop`; a
function the rule cannot follow has its `refused` reason.

## Responses

`pb.jacobian(of=None, wrt=None, step=None)` (and `system.jacobian(of=, wrt=, **selection)`)
differences `of` against `wrt` at the system's state now, by `scipy.optimize.approx_fprime` with a
step relative to each input, on an evaluation of its own: each nudge is written, the system brought
up to date, `of` read and everything put back; the problem itself does not run. By default `of` is
the problem's equations (of a steady solve, the rates as they are, whatever limits their states have),
limits and objective and `wrt` its unknowns. It returns a DataFrame (rows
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
s.xdsm("settled.json")                    # the solver drives T
s.xdsm("design.json", tags="design")      # the same model, driving T and heater.size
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
- **Each evaluation.** The unknowns are written to their fields, the pre signals and the pre
  procedures run in one pass, in the order their rows give (a loop's members iterated to rest), and a
  second pass, in the declared order, checks that nothing moves. In a
  solve the second pass is made the first time an x moves each unknown, and again at the answer; at
  a rate evaluation of a transient it is made every time; a pass with no pre signal and no pre
  procedure is not checked. The order is laid out when the problem is built and kept for a build of
  the same classes held the same way. The objective and the constraints are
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
  names the line and asks for `reads=` (a statement may fan over a collection: `reads=["legs.dP"]`;
  with `reads="*"` the value is kept until anything at all is written).
  A list or an array changed in place is no write, and a value kept on an object or a module
  outside its fields is not followed. Any other getter is computed at every read.

## Input-set files

`engforge.inputs.load_input_sets(path)` reads a JSON file of inputs into a dict with `inputs`,
`settings` and `sequence`. A flat document (`{"x": [1, 2], "kp,ki": [[2, 1], [8, 4]]}`) is the
inputs; a sectioned one (`{"inputs": {...}, "settings": {...}, "sequence": [...]}`) may hold only
those three sections. `parse_set_overrides(["x=[3]", "mode=fast"])` reads `KEY=VALUE` strings, each
value JSON-parsed (a bare string otherwise). A verb takes them as it takes any inputs:
`system.solve(**sets["inputs"], **sets["settings"])()`, with a `sequence` section as the rows,
`inputs=sets["sequence"]`.

## Imports

The newer names import from their modules:

```python
from engforge.results import Result, Case
from engforge.inputs import count_points
from engforge.run_config import RunConfig
from engforge.dims import Dim
from engforge.problem.graph import graph
from engforge.access import row_of, ArrangementMap, MapWarning
from engforge.audit import audit, CacheAuditError
```
