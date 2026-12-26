# EngForge - Claude Development Guide

## Overview
EngForge is a sophisticated engineering systems framework that provides tabulation, analysis, and solver capabilities for complex engineering problems. It's built on a component-system architecture with dynamic programming optimizations.

## Core Architecture

### Key Design Patterns

1. **Component-System Architecture**: The framework uses a hierarchical design where:
   - `Component`: Basic building blocks that encapsulate engineering calculations and properties
   - `System`: Orchestrates multiple components, manages data flow, and provides solver capabilities
   - Both inherit from `SolveableInterface` which provides tabulation, configuration, and solving capabilities

2. **Configuration-Based Design**: Uses the `@forge` decorator (similar to `@attrs.define`) to automatically configure classes with:
   - Attribute validation and transformation 
   - Property change tracking
   - Signal and slot management
   - Automatic name generation

3. **Properties**: `@system_property` makes a method a value of its object:
   - computed at every read and recorded in every row (return annotation int, float or str);
   - `cache=True`: kept until something it reads is written (its row in `engforge.access`; a
     getter the map cannot follow needs `reads=`);
   - `save=False`: any value, kept out of rows. A value computed once per object is a
     `functools.cached_property`.

4. **Signal-Slot Pattern**: Data flow between components is managed via:
   - `Signal.define(target, source, mode)`: Defines data flow connections
   - `Slot.define(ComponentType)`: Defines component mounting points
   - Supports pre/post execution modes and control signals

### Core Classes and Concepts

#### Configuration (`engforge/configuration.py`)
- `@forge` decorator: Main class decorator that configures all EngForge classes
- `Configuration`: Base class providing attribute management and property change callbacks
- Automatic name generation using randomized technical terms
- Property change tracking with `property_changed` callback

#### Component (`engforge/components.py`) 
- `SolveableInterface`: Common base providing tabulation, configuration, and solving
- `Component`: Basic building block with evaluation and caching capabilities
- State-space (A/B/C/D) models are the `engforge-control` package's (`engforge_control.DynamicsMixin`); the core
  reads a state-space part through the attributes `engforge.binding.STATE_SPACE` names

#### System (`engforge/system.py`)
- `System`: Orchestrates components and manages solver execution
- Inherits from `SolverMixin` and `SolveableInterface`
- Manages component slots and signal routing
- Provides solver execution with constraint handling

#### Solver Framework (`engforge/solver.py`, `engforge/attr_solver.py`)
- Verbs on `System`: `eval()` (inputs, signals, procedures, a row; no solver), `solve()`,
  `search()` (global optimization), `simulate()` (transients, `problem/drivers.py`). A verb BUILDS a
  problem and runs nothing: `s.solve(...)()` runs it and returns the Result; `with s.solve(...) as
  pb:` opens it (the points run when the block is left); `while pb.next():` (or `for i, state in
  pb:`) in that block steps it (the loop body runs at each step; `next()` returns the step `(i,
  state)`, None when none is left; `pb.final`; `pb.stop(revert=None)` ends the run: an eval with
  this point, a simulate at this output time, a solve or a search tries no more candidates and its
  next step is the answer at the best one tried, where the body runs once; leaving the loop at a step
  any other way is an error; the first `next()` checks that the `with` statement that opened the
  problem runs below it, run by no generator or coroutine, and a problem left open past its block (a
  wrapper whose `__exit__` does not end it) is refused and put back when another problem opens once
  the code of that `with` has returned; a problem the body runs is a result of the step, read by its
  label, `name=`). Every run inside the problem run outermost is in that one's record (`results.Record`;
  `result.record`, one DataFrame), keyed by its label and the step of each loop it ran inside. `dt`
  says how a march advances (`drivers.march_stepper`): a float, a row every `dt`, steps of at most
  0.01 (none: the duration over 100); `"adaptive"`, the steps scipy's tolerances allow (`max_dt=` their
  limit), a row at each. A simulate whose output times run code (step code, a laid-out child, a loop
  body) is given a float `dt`. A solve, search or eval holds no value over time: a declaration reading a state a run
  inside it marched and put back raises, at any depth of the problems it ran, naming the query of the
  runs in the record (`runs.quality[-1]`, `runs.quality[-1, mid=-1]`); a state a run kept is read as it is (a warm start),
  and a simulate that keeps its march inside a march of the same states raises. Each takes
  `revert=` (what stays
  afterwards; eval and simulate put the system back, solve and search keep the answer) and
  `after=` (start from the end state of another problem's run); each point starts from the run's start (a
  solve's unknowns from the previous answer). Each run opens a run of its own
  (a `Scope`) and a block per input point, so a verb run from a procedure nests; a verb called on an open problem (`pb.simulate(...)`) attaches a child the
  problem runs at each of its steps. The table is in `docs/GUIDE.md`. A simulate takes a value over
  time where it takes an input value (`engforge.trace.Trace`, a table `(times, values)`, a function of
  `(t)` or `(t, system)`, or an expression with `time` the clock): its point declares it for the run
  (`compiled._named_at_call`), `Trace.input` as a pre signal writing the field, `Trace.rate` as an
  integrator of it (`min=` / `max=` its limits); the other verbs refuse one.
- Declarations: `Solver.declare_var(var, min=, max=)`, `Solver.con_eq(lhs, rhs)`,
  `Solver.limit(value, min=, max=)`, `Solver.objective(value, kind=)`,
  `Time.integrate(var, rate, min=, max=)`. A side of a limit (`engforge/limits.py`) is a number, a path or
  an expression of paths, or a function `(system, problem)`; what a problem makes of its limits is
  `compiled.limits_of`: a bound or an inequality of a solve, what a march holds a state within
  (`drivers._held`). What a problem has of the declarations, and of
  the signals, integrators, procedures and parts (by the tag of the slot and the component's own field
  `tag`), is one rule (`engforge/selection.py`): what has no
  tag (`tag=`) is always there, what has one where the call asks for it (`tags=`: tags, paths, kinds,
  patterns with `*`, `!x` leaves out); an entry that names nothing is refused. The options of each verb are in `engforge/problem/options.py`
  (`VERB_OPTIONS`); no field or slot takes their names (`RESERVED`).
- Expressions (`engforge/expressions.py`): an objective, an equation's side or `obj=` / `zeros=`
  may be an expression (`"RSS(p1, p2, cfg.y)"`): paths of the system (of the declaring object, in
  a declaration). At the call, `obj=` / `zeros=` may also read the runs in the record by their label
  (`"SUM(runs.quality[-1])"` for `pb.simulate(..., name="runs")`, the step code `runs`, or a run the
  loop body labels so, wherever it ran; a component's step code by its slot's path): a label's column
  is every row of each run, by default those of the current step; a pattern has a `*` anywhere in a
  label (`run_*`, `*sims*`; no `**`); brackets select rows by position (`[-1]` the end value,
  `[-10:]`), by time (`[time=5:]`, both ends in; `-1` as its end the run's end) or by a mask, and
  runs by key: a loop's step by its name (`[outer=-1]`, `[inner=:]`), `case=`, `nth=`; a loop below
  that ran the runs at several of its steps is named, else it raises naming both. The reduction: SUM
  MEAN MAX MIN RSS SS with no `by=` reduce everything they are given (every selected row of every run,
  and the values beside) to one number, as pandas reduces a column; INT integrates each run along its
  own time and adds the integrals; `by=` segments (`run`, `label`, `nth`, `case`, a loop's name,
  `time`, a recorded value, or a tuple of them): one value per segment, which an enclosing reducer
  reduces (`MEAN(MEAN(x[time=5:-1], by=run))`, the mean of run means); a segmented value as a whole
  value raises; with no `by=` over rows of several runs, several in one, a reducer warns
  (`MultiValuedWarning`, once per run of a problem and expression) naming `x[-1]` and `by=run`; AVG
  RMS PEAK LAST FIRST raise, naming their spelling. A run left or failed is refused when read; a
  stopped one is read where it stopped. Parsed
  with `ast` against a fixed grammar, never run; arithmetic is numpy's. Functions and the
  strategies that combine declarations (WSUM, SS) are registered (`function`, `strategy`).
- `@Solver.procedure(tag=None, mode="pre"|"post"|"both"|"each")`: a method the problem runs
  with the pre signals on every evaluation, or with the post signals at the answer and before every
  row (a transient's at its output times), or (`each`: step code) once per step of the problem
  (each eval point, each x a solve evaluates and its answer, each output time). The pre signals and
  pre procedures run in the order their access-map rows give (a loop's members iterated alone; the
  declared order where a row is not known). Procedures must settle: a second pass of signals and
  procedures, in the declared order, must change nothing. `update()` is an ordinary method the engine
  never calls.
- One engine, the iteration control in `engforge/problem/`: a verb builds a `Problem` (`problem.py`);
  a `Scope` (`scope.py`) runs it on the live objects and owns what it changed (a change log, undone
  exactly on revert); `compiled.py` builds a run's references and selection (its `plan`, with the
  pre pass laid out in blocks from the rows), `settle.py` brings the system up to date (one pass,
  the settle rule), `kernel.py` writes an x
  (`bring_to`) and runs a step, `drivers.py` runs the points, the solve and the march, `stepping.py`
  steps a problem in its block (`while p.next():`), `checks.py` holds what a problem checks of its
  children, its expressions, `dt`, transients and the inputs a reverting child put back, `options.py`
  holds the options, and `graph.py` is the graph the classes, the objects and the open problems are
  mapped on (`graph`); `solver_utils.run_minimizer` / `global_search` call scipy.

#### Attributes System (`engforge/attributes.py`, `engforge/attr_*.py`)
- `ATTR_BASE`: Base attribute system with dependency tracking
- `Time`: Time integration attributes for dynamics
- `Signal`: Data flow attributes
- `Slot`: Component mounting attributes  
- All attributes support instance-level customization and caching

### Properties

```python
@system_property
def calculated_value(self) -> float:
    """computed at every read, recorded in every row"""
    return self.input_a * self.input_b

@system_property(cache=True)
def expensive_value(self) -> float:
    """kept until something it reads (`input_a`) is written"""
    return expensive_calculation(self.input_a)

@system_property(cache=True, save=False)
def table(self) -> dict:
    """any value, kept out of rows"""
    return build_table(self.input_a)
```

The keywords (`cache`, `save`, `units`, `reads`, `label`, `desc`) are given by name.

### Data Flow and Tabulation

The framework provides comprehensive data capture through:

1. **System References** (`engforge/system_reference.py`): Lightweight references to nested attributes
2. **TabulationMixin** (`engforge/tabulation.py`): the properties a row records of an object
3. **Result** (`engforge/results.py`): what a verb's problem returns, one case per input point, each
   with its rows (`result.dataframe`, `result.cases[i].dataframe`) -- the one record of a run

All component attributes and saved system properties are recorded in every row.

## Engineering Domain Libraries — NOT IN THIS REPO

There is no `engforge/eng/*`. Core engforge is the
problem-response engine (declarations, solver, dynamics, results) and carries no
domain physics and no heavy domain dependencies.

The domains live in sibling repos, each depending on engforge:

| Domain | Package | What it holds |
|---|---|---|
| Fluids / thermo | `engforge-thermo` | `FluidMaterial`, CoolProp materials, compressor/turbine/HX/pump, pipe networks |
| Structures | `engforge-structures` | beam/FEA (PyNite), section + geometric properties, solid materials |
| Economics | `engforge-econ` | time value of money, cost categorization/breakdown |
| Data / reporting sinks | `engforge-data` | database, google sheets/drive, cloud, distributed; plots and reports |
| State-space models | `engforge-control` | `DynamicsMixin` (A/B/C/D matrices), its models, tests and `transient_control` example |

When a task mentions domain physics, work in that sibling repo (they are separate
working directories). Do NOT re-add domain code or its deps here.

## Testing Framework

The project uses Python's built-in `unittest` framework:

### Test Structure
- Tests located in `engforge/test/` directory
- Import tests in `test_modules.py` verify all modules load correctly
- Domain-specific tests for components, solver, dynamics, etc.

### Running Tests
```bash
# Install package in development mode
pip install -e .

# Run all tests
python -m unittest discover -s engforge/test -p "test_*.py" -v

# Run specific test module
python -m unittest engforge.test.test_modules -v
```

### Test Dependencies
The full test suite requires all optional dependencies. Core functionality can be tested with:
- `attrs>=23.2.0` - Core attribute system
- `numpy>=1.24.3` - Numerical computations  
- `scipy` - Solver algorithms
- `pandas` - Data handling

## Examples and Usage Patterns

### Air Filter Example
Located in `examples/air_filter.py`, demonstrates:
- Component definition with `@forge` decorator
- System assembly with slots and signals
- Solver configuration for flow balancing

### Spring-Mass-Damper Example  
Shows dynamic system analysis with:
- Time integration using `Time.integrate()`
- Solver constraints and variable handling
- Multi-parameter studies: one `simulate()` transient per swept input

## Development Guidelines

### Code Quality Focus
- **Only modify non-scientific code**: Algorithmic and engineering calculations should not be altered
- **Follow existing patterns**: Use `@forge`, inherit from appropriate base classes
- **Maintain property caching**: Ensure expensive calculations are properly cached
- **Preserve signal-slot architecture**: Data flow should use defined patterns

### Build-Test-Fix Process
The project uses a comprehensive CI/CD pipeline that can be validated locally:

#### Local Validation Steps
1. **Create clean test environment:**
   ```bash
   cd /tmp && python -m venv test_engforge_env
   source test_engforge_env/bin/activate
   pip install --upgrade pip
   ```

2. **Install package and dependencies:**
   ```bash
   cd <project_root>
   source /tmp/test_engforge_env/bin/activate
   pip install -e .                    # Core dependencies only
   pip install -e .[all]               # All optional dependencies
   pip install -e .[database]          # Database functionality only
   pip install -e .[google,cloud]      # Specific optional groups
   ```

3. **Test version extraction (CI compatibility):**
   ```bash
   python -c "
   try:
       import tomllib
   except ImportError:
       import tomli as tomllib
   with open('pyproject.toml', 'rb') as f:
       print('✅ Version:', tomllib.load(f)['project']['version'])
   "
   ```

4. **Run tests:**
   ```bash
   python -m unittest discover -s engforge/test -p "test_*.py" -v
   ```

5. **Check code formatting:**
   ```bash
   black --check --verbose ./engforge
   ```

#### Common Issues and Solutions
- **tomllib ImportError**: Fixed with `tomli>=1.2.0;python_version<'3.11'` dependency
- **Black formatting**: All files should pass formatting checks; use `black ./engforge` to auto-format

#### Optional Dependencies
Core deps are deliberately minimal (attrs, numpy, scipy, pandas,
networkx, greenlet, randomname, termcolor). greenlet runs the points of a problem
stepped in its block (`while pb.next():`) so it can pause at each step. There is **no auto-installation** and no
`engforge.datastores`: storage sinks are `engforge-data`'s.

**Extras in this repo:**
- **`[docs]`**: sphinx toolchain
- **`[dev]`**: black, wheel, sphinx basics
- **`[all]`**: the two above — this repo only. It intentionally does NOT name
  the downstream siblings (they depend on engforge; naming them breaks CI when
  they aren't published).

```bash
pip install -e .[all]                 # dev install, everything local
pip install engforge-thermo           # domain packages, installed directly
```

### Key Files to Understand
1. `configuration.py` - Core class configuration system
2. `components.py` - Component base classes  
3. `system.py` - System orchestration
4. `properties.py` - Property and caching decorators
5. `attributes.py` - Attribute system foundation

### Common Patterns
```python
@forge  # Always use this decorator
class MyComponent(Component):
    # Use attrs.field for inputs
    input_value: float = attrs.field(default=1.0)
    
    # Use system_property for calculated outputs
    @system_property 
    def output_value(self) -> float:
        return self.input_value * 2.0

@forge
class MySystem(System):
    # Define component slots
    comp: MyComponent = Slot.define(MyComponent)
    
    # Define data flow (target, source)
    set_input = Signal.define('comp.input_value', 'external_param')

    # Define the problem: an unknown and a residual driven to zero
    ctrl = Solver.declare_var('control_variable')
    balance = Solver.con_eq('residual_property', 0.0)

    # Code a declaration cannot say: runs on every evaluation
    @Solver.procedure
    def broadcast(self):
        ...

MySystem(comp=MyComponent()).solve()()   # build the problem, run it, keep the answer
```

The framework emphasizes declarative configuration over imperative programming, extensive use of caching for performance, and clear separation between data flow definition and execution.