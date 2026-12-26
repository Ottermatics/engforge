# The engforge ecosystem

The core solves problems: it knows components, how they connect, what is unknown, and how to solve, search and
march them. Everything that belongs to one field of engineering, or to one way of running and keeping results,
lives in a package of its own that depends on the core. The core depends on none of them.

This document says which packages there are, which should come next, what each one needs from the core and from
the others, and the first problems each should solve. A first problem is always one whose right answer is known
exactly, so a package starts small and correct.

```mermaid
graph TD
    core[engforge: the core]
    econ --> core
    thermo --> core
    structures --> core
    structures --> econ
    structures -.-> vec
    data --> core
    control --> core
    vec --> core
    kin --> vec
    electronics --> core
    learn --> core
    scaling --> core
    linux -.-> scaling
```

Dotted: useful, not required.

## 1. The packages

| package | what it is for | needs | state |
|---|---|---|---|
| `engforge-econ` | costs, terms, levelized cost | core | converted to 1.0, 93 tests |
| `engforge-thermo` | fluids, cycles, pipe networks | core, CoolProp, fluids | converted, 102 tests |
| `engforge-structures` | beams, frames, plates, sections | core, econ, Pynite, sectionproperties | converted, 132 tests |
| `engforge-data` | keeping runs and finding them again | core, pyarrow, fsspec, SQLAlchemy | to be rebuilt, section 6 |
| `engforge-control` | state space: linearize, modes, responses | core | the state-space parts, 28 tests; the rest is new |
| `engforge-vec` | vectors, rotations, frames, mass properties | numpy, SciPy, a little core | new |
| `engforge-kin` | mechanisms: positions, velocities, accelerations | vec | new |
| `engforge-electronics` | DC, AC and transient circuits, active parts included | core | new, tried (section 3) |
| `engforge-learn` | a learned stand-in for an expensive calculation | core, scikit-learn | new, starts from structures' prediction |
| `engforge-scaling` | running a problem's points elsewhere: processes, Ray | core, cloudpickle, Ray | new, interface in section 5 |
| `engforge-linux` | setting a machine up to run all this: a laptop, a server, a container, a Ray worker | no code of the others; `scaling` says what a worker needs | new, starts from the core's old install files |

**`control`, `vec` and `kin` are three packages.** State space has no 3D in it: a circuit or a heating system wants it
as much as an aircraft does, so it is a package of its own. `vec` and `kin` are new code.

## 2. What each package takes from the core

This is the public surface a package may rely on. Anything else in the core can change without notice.

| package | declares with | also uses |
|---|---|---|
| econ | `Component`, `system_property` (subclassed as `cost_property`), `Slot`, `Signal`, `Time.integrate`, `Solver` | the graph: walk what a system holds; `pre_compile`; `ComponentIter` |
| thermo | `Component`, `System`, `Slot`, `Signal`, `Solver`, `field`, `ComponentDict` | the graph's stamp, to keep fluid states |
| structures | `System`, `Component`, `Slot`, `ComponentDict`, `system_property`, `EnvVariable` | the graph's stamp, to keep an analysis |
| data | `ResultExporter`, `EnvVariable`, `LoggingMixin` | `Result`: its rows, units, id and outcome |
| control | the state-space names a problem reads (`binding.STATE_SPACE`), `Configuration`, `Ref` | `Problem.jacobian` to linearize |
| vec | `Component`, `field` | nothing: the maths is plain functions of arrays |
| kin | `Component`, `Solver`, `Slot`, `Signal` | vec's frames |
| electronics | `Component`, `System`, `Solver`, `Slot`, `ComponentDict`, `Time.integrate` | marches that solve |
| learn | `system_property` (subclassed) | what a property reads, for its inputs; a `Result`'s rows, to train on |
| scaling | nothing | the runner (section 5) |

Between packages there are two dependencies only: structures takes `CostModel` and `cost_property` from econ, and
kin takes frames from vec. Structures has fewer than 100 lines of vector code (rotation of a beam, parallel axis,
centre of mass) that vec should own; it then becomes vec's first user.

## 3. First versions

Each starts with a small set of problems and refuses the rest.

### control
- **In:** the state-space parts there are today; linearizing a problem about a point; modes; step and frequency
  response.
- **Checked against:** a second-order system (frequency, damping, overshoot `exp(-pi z / sqrt(1 - z^2))`), an RC
  corner, the closed-form regulator of a double integrator.
- **Later:** python-control (BSD) for design tools; observers.

### vec
- **In:** points, rotations, frames placed in frames, mass properties: combine, move, turn, principal axes.
- **Checked against:** solids with a closed form, round trips through a chain of frames, SciPy's `Rotation`.
- **Out:** collision, meshes, CAD.

### kin
- **In:** planar mechanisms first. The joint angles are unknowns and closing the loop is the equation, which is
  what the core solves well. Velocities and accelerations follow from one linear solve each. No forces.
- **Checked against:** slider-crank and four-bar (closed forms), a two-link arm, the inverse problem of a Stewart
  platform.
- **Starts from:** `SliderCrank` and `FourBar`, two test models of the core.

### electronics
- **In:** resistors, capacitors, inductors, sources, diodes, bipolar and MOS transistors, op-amps. An operating
  point is `solve()`, a transient is `simulate()`, AC is one linear solve about the operating point.
- **Out:** SPICE model files, RF, digital logic, layout.
- **Tried** in 200 lines on the core (`sandbox/ecosystem/p3_circuit.py`):

  | circuit | compared with | difference | time |
  |---|---|---|---|
  | divider; op-amp, gain 100,000 | closed form | none | 6-23 ms |
  | diode behind a resistor | Lambert W | 2e-15 | 10 ms |
  | transistor stage, operating point | independent root finder | 1e-16 | 23 ms |
  | transistor stage, gain at 10 kHz | closed form | none | 0.03 ms |
  | RC corner: gain and phase | closed form | none | 0.03 ms |
  | rectifier: sine, diode, 100 uF, 1 k, two cycles | independent stiff integration | 1e-5 V of 8.8 V | 1.3 s |

- **Needs from the core:** the root finder in marches that solve and in steady solves. The current core uses an
  optimizer there: a transient of such a circuit comes out wrong, and an operating point is off by 5e-8. The table is
  measured with both repaired; the repairs pass all 1,604 tests.
- **Licences:** PySpice, InSpice and spicelib are GPL, so they are never imported. The simulator ngspice can serve as
  an outside reference for tests.

### learn
- **In:** one expensive number learned from runs: inputs with ranges, samples spread by a low-discrepancy sequence,
  a Gaussian process, its error measured on runs it has not seen. Outside its ranges it refuses, or calls the real
  calculation.
- **Checked against:** functions with known values (Branin, Hartmann), beam formulas.
- **Starts from:** structures' `PredictionMixin`. A whole structure is predicted within 1-2% there and saves an
  analysis of 3 to 150 ms. For a single section the exact stress takes 25 us, so learning it does not pay.

### scaling
- **In:** the runner of section 5 on a pool of processes, then the same on Ray.
- **Checked against:** the same problem run here, bit for bit.

### linux
- **In:** one description of a machine that runs engforge (Python, the packages, their versions, the settings
  `EnvVariable` reads), and from it: a script for a laptop or a server, WSL included, a container image, the
  environment of a Ray worker.
- **Checked against:** a clean container: it installs the released packages and runs their tests.
- **Starts from:** the install files that stood in the core (`sandbox/linux/`).

## 4. How a package changes what the core does

`@forge` and the running of a problem are open in these places today:

| to add | do this | used by |
|---|---|---|
| a kind of property | subclass `system_property` | econ's `cost_property` |
| a kind of declaration | subclass `ATTR_BASE`; forge collects every kind there is | |
| code that runs for every class made from a base | give the base a `pre_compile`; forge calls each one on the way up | econ, structures |
| a part whose states are matrices | give it the names in `binding.STATE_SPACE` | control |
| a function in expressions (`obj="NAME(x)"`) | `@engforge.expressions.function("NAME")` | |
| a place results go | subclass `ResultExporter` | data |
| a setting from the environment | `EnvVariable` | all |

Three places are missing. All would be slots on the graph, with today's behaviour as the default:

| slot | what fills it | for |
|---|---|---|
| `graph.runner` | runs the points of a problem | scaling |
| `graph.recorder` | is told when a run opens and when it ends | data |
| `graph.keeper` | holds values kept by `cache=True` | a shared cache, later |

A package fills a slot for a block of code, or for the whole process from the environment, so the same model file
runs on a laptop and in the cloud:

```python
with graph.using(runner=scaling.Pool(8), recorder=data.Store("s3://bucket/runs", "postgresql://...")):
    plant.solve(tags="offdesign", **{"turb.theta": thetas})()
```
```
ENGFORGE_RUNNER=engforge_scaling:ray      ENGFORGE_RECORDER=engforge_data:store
```

**What Ray needs from `@forge`** turned out to be one thing: a declaration must have a name another process can
find. Today its class has a random name, and a system sent elsewhere cannot be rebuilt. Naming it by where it is
written (`Plant.inflow`) solves it, for every package at once, so it belongs in the core and needs no hook. A hook
"call me for every forged class" is easy to add; nothing needs it yet.

## 5. The runner

One point of a problem is one job. The core makes the jobs and puts the rows together; the package only moves them.

```python
class Job(NamedTuple):
    system: System    # as the problem found it
    verb: str         # eval, solve, search, simulate
    options: dict     # what the verb was given, without its inputs
    point: dict       # this point's inputs

def run_job(job) -> dict:         # the core's: what a worker calls. The point as a problem of its own; plain rows
    ...

class Runner:                     # the package's
    def map(self, jobs):          # the rows of each job, in the order of the jobs
        ...
```

It can work this way because the points of a problem are independent in 1.0: each starts from the state and the
time the problem started at.

- Only the outermost problem's points are sent. What runs inside a point runs where the point runs.
- A point that fails comes back as its error, and `on_fail=` decides, as it does here.
- A problem that keeps its last state (`revert=False`) runs its last point here. A loop body is your code in this
  process, so such a problem runs here.
- The model's classes must be in a module both sides can import. A class typed into a notebook cannot be sent.

**Tried** on a pool of 8 processes (`sandbox/ecosystem/p4_runner.py`), 48 points, one job 3 kB:

| | a point costs | here | 8 workers | rows |
|---|---|---|---|---|
| `eval` | 2 ms | 0.10 s | 0.05 s | the same bit for bit |
| `eval` | 10 ms | 0.49 s | 0.12 s | the same bit for bit |
| `eval` | 100 ms | 4.8 s | 0.67 s | the same bit for bit |
| `solve` | 250 ms | 12.2 s | 2.4 s | within 4e-16 |

- It pays from about 2 ms a point, once the workers have started (2 s, once).
- `solve` rows are not identical, and can differ more where a problem has several solutions: here each point's
  search starts from the answer before it, elsewhere from the state the problem started at.

## 6. Keeping runs

One system replaces the two in `engforge-data`. It has two halves, because rows and questions about runs want
different homes:

| half | what is in it | where it can be | through |
|---|---|---|---|
| rows | one Parquet file for each run, with its units | a folder, `s3://`, any address fsspec knows | pandas, pyarrow, fsspec |
| index | which runs there are, what they were given, what they answered | SQLite, Postgres, any address SQLAlchemy knows | SQLAlchemy 2 |

**The changing columns stay out of the database.** Every model has its own columns, and a Parquet file carries its
own list of them. The database has three tables whose columns never change:

| table | a row for each | columns |
|---|---|---|
| `runs` | run | id, time, system, verb, outcome, key, address of the rows; inputs, answer and units as small JSON |
| `parts` | part of the system a run used | run, path, key |
| `states` | distinct key | class, attribute values, keys of what it holds |

**The key** is your composite key. For each part it is a uuid made from its class, its attributes and the keys of
what it holds, so the system's key covers everything below it. It does three jobs:
- two runs of the same design have the same key;
- "which runs used this turbine?" is one lookup, whatever plant the turbine was in;
- computed again from what is stored, it shows whether a record was changed, and in which part.

**Tried** with 22 runs of two models (`sandbox/data/d1_store.py`). The same code ran on all four pairs, S3 being a
local stand-in:

| rows, index | read back exactly | save a run | load a run | find runs by an answer | one question over all files |
|---|---|---|---|---|---|
| folder, SQLite | 22 of 22 | 15 ms | 3 ms | 3 ms | 93 ms |
| S3, SQLite | 22 of 22 | 28 ms | 28 ms | 3 ms | 918 ms |
| folder, Postgres | 22 of 22 | 7 ms | 3 ms | 4 ms | 74 ms |
| S3, Postgres | 22 of 22 | 20 ms | 30 ms | 3 ms | 932 ms |

In each, the 20 runs that shared a turbine kept its attributes once, and an edited attribute was found.

- Questions across runs use DuckDB on the files, if it is installed (Python 3.11 or newer). Thousands of small files
  get slow over S3: a job that joins old runs into one file comes later, and so does a Delta table.
- Whether run ids should be random or in order of time is being studied; it changes one line.
- **Needs from the core:** `graph.recorder` told when a run opens, since the key is of the state the run started
  from; and answers that name an equation by its declaration (today by a memory address).

Two more levels fit under the same key later: kept values shared between processes, and a folder of expensive
results on one machine.

## 7. Rules for a package

- It depends on the core and on the packages named above, never on a package that depends on it.
- Its first tests compare with closed forms or an independent solution, and each states the tolerance.
- Every block of its README runs in its tests.
- What two packages need moves into the core. What one needs stays with it.
- Python 3.9 to 3.12, unless a dependency says otherwise (structures starts at 3.10). MIT licence; nothing GPL is
  imported.

**The core's pin `numpy<2` holds packages back.** It keeps out Pynite 2.1 and newer, pyarrow 26 and newer, and the
current xarray, zarr, OpenMDAO and jax. The pin can go: with numpy 2.4 and pandas 3.1
the core passes 1,601 of its 1,604 tests, and the three that fail use a function numpy removed, or a number's old
text, in the test itself.

## 8. Later

Small packages with an exact answer to check against, in no order:

| candidate | first problem | checked against | builds on |
|---|---|---|---|
| batteries | discharge at constant current | equivalent-circuit closed form | electronics |
| motors | torque and speed of a DC motor | closed form | electronics, control |
| wind and propellers | blade element momentum | Betz limit, 16/27 | thermo's air |
| heat transfer | fins, walls, exchangers | closed forms, NTU tables | thermo |
| orbits | two bodies | Kepler's equation | vec |
| materials | one library with sources | the tables it cites | structures, thermo |

## 9. Order

1. **data**, because 1.0 needs a way to keep a run.
2. **control**: first commit, then linearizing and modes.
3. **vec**, with structures as its first user, then **kin**.
4. **electronics**, which the trial shows is small.
5. **scaling** and **learn**, when a model costs enough to need them; **linux** with scaling, when the first run leaves
   the laptop.
