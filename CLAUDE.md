# EngForge - Claude Development Guide

## Overview
EngForge is a sophisticated engineering systems framework that provides tabulation, analysis, and solver capabilities for complex engineering problems. It's built on a component-system architecture with dynamic programming optimizations and integrated reporting.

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

3. **Cached Property System**: Implements dynamic programming through cached properties:
   - `@system_property`: Basic cached properties
   - `@cached_system_property`: Only recalculates when dependencies change
   - Properties automatically track dependencies and invalidate when inputs change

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
- `DynamicsMixin`: Provides time-based integration capabilities

#### System (`engforge/system.py`)
- `System`: Orchestrates components, manages solver execution, provides plotting
- Inherits from `SolverMixin`, `SolveableInterface`, `PlottingMixin`, `GlobalDynamics`
- Manages component slots and signal routing
- Provides solver execution with constraint handling

#### Solver Framework (`engforge/solver.py`, `engforge/attr_solver.py`)
- Verbs on `System`: `eval()` (inputs, signals, procedures, a row; no solver), `solve()`,
  `search()` (global optimization), `simulate()` (transients, `dynamics.py`). A verb BUILDS a
  problem and runs nothing: `s.solve(...)()` runs it and returns the Result; `with s.solve(...) as
  pb:` opens it (the points run when the block is left); `for step in s.solve(...):` steps it (the
  loop body runs at each step; `step.final`; `step.tell(value)` gives a solve its objective
  there). Each takes `revert=` (what stays
  afterwards; eval and simulate put the system back, solve and search keep the answer) and
  `carry=` (where each point starts; steady verbs carry, simulate does not). Each run opens its own
  problem (`ProblemExec(..., root=True)`) and one context per input point, so a verb run from a
  procedure nests; a verb called on an open problem (`pb.simulate(...)`) attaches a child the
  problem runs at each of its steps. `run` is gone; the table is in `docs/GUIDE.md`.
- Declarations: `Solver.declare_var`, `Solver.constraint_equality` / `con_eq`,
  `Solver.constraint_inequality` / `con_ineq`, `Solver.objective`, selected by `combos=`.
- Expressions (`engforge/expressions.py`): an objective, an equation's side or `obj=` / `zeros=`
  may be an expression (`"RSS(p1, p2, cfg.y)"`): paths of the system (of the declaring object, in
  a declaration). At the call, `obj=` / `zeros=` may also read child problems' values by name
  (`"SUM(runs.quality)"` for `pb.simulate(..., name="runs")` or the step code `runs`; a
  component's step code by its path, `inner.runs`): the end value of each case, or its rows inside
  INT / AVG / RMS / PEAK / FIRST / LAST (over runs of adjacent rows), masks in brackets. Parsed
  with `ast` against a fixed grammar, never run; arithmetic is numpy's. Functions and the
  strategies that combine declarations (WSUM, SS) are registered (`function`, `strategy`).
- `@Solver.procedure(combos=None, mode="pre"|"post"|"both"|"each")`: a method the problem runs
  with the pre signals on every evaluation, or with the post signals at the answer and before every
  row (a transient's at its output times), or (`each`: step code) once per step of the problem
  (each eval point, each x a solve evaluates and its answer, each output time). Procedures must
  settle: a second pass of signals and procedures must change nothing. `update()` is an ordinary
  method the engine never calls.
- One engine: `ProblemExec` (`problem_context.py`) owns what it changed (a change log, undone
  exactly on revert); `solver_utils.run_minimizer` / `global_search` call scipy.

#### Attributes System (`engforge/attributes.py`, `engforge/attr_*.py`)
- `ATTR_BASE`: Base attribute system with dependency tracking
- `Time`: Time integration attributes for dynamics
- `Signal`: Data flow attributes
- `Slot`: Component mounting attributes  
- `Plot`/`Trace`: Plotting and visualization attributes
- All attributes support instance-level customization and caching

### Property and Caching System

The framework implements sophisticated caching through several property decorators:

```python
@system_property
def calculated_value(self) -> float:
    """Basic cached property"""
    return expensive_calculation()

@cached_system_property  
def dynamic_value(self) -> float:
    """Only recalculates when dependencies change"""
    return self.input_a * self.input_b
```

Properties automatically:
- Cache results until dependencies change
- Track inter-property dependencies
- Support type validation and conversion
- Integrate with the solver system for constraint handling

### Data Flow and Tabulation

The framework provides comprehensive data capture through:

1. **System References** (`engforge/system_reference.py`): Lightweight references to nested attributes
2. **DataframeMixin** (`engforge/dataframe.py`): Automatic pandas DataFrame generation
3. **TabulationMixin** (`engforge/tabulation.py`): Data collection and organization

All component attributes and system properties are automatically captured into structured DataFrames suitable for analysis and reporting.

## Engineering Domain Libraries — NOT IN THIS REPO

`engforge/eng/*` was **removed** in the 1.0 split. Core engforge is the
problem-response engine (declarations, solver, dynamics, results) and carries no
domain physics and no heavy domain dependencies.

The domains live in sibling repos, each depending on engforge:

| Domain | Package | What moved there |
|---|---|---|
| Fluids / thermo | `engforge-thermo` | `FluidMaterial`, CoolProp materials, compressor/turbine/HX/pump, pipe networks |
| Structures | `engforge-structures` | beam/FEA (PyNite), section + geometric properties, solid materials |
| Economics | `engforge-econ` | time value of money, cost categorization/breakdown |
| Data / reporting sinks | `engforge-data` | database, google sheets/drive, cloud, distributed |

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
- `matplotlib>=3.8.1` - Plotting
- `pandas` - Data handling

## Examples and Usage Patterns

### Air Filter Analysis Example
Located in `examples/air_filter.py`, demonstrates:
- Component definition with `@forge` decorator
- System assembly with slots and signals
- Solver configuration for flow balancing
- Plotting integration and data analysis

### Spring-Mass-Damper Example  
Shows dynamic system analysis with:
- Time integration using `Time.integrate()`
- Solver constraints and variable handling
- Multi-parameter studies: one `simulate()` transient per swept input

### Analysis and Reporting
The `Analysis` class provides:
- System wrapping: `Analysis.run(verb="solve", revert=True, **inputs)` runs a verb, then plots and reports
- Multiple reporter integration (CSV, Excel, plots)
- Automated data collection and storage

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
- **matplotlib/seaborn missing**: plotting is the `[viz]` extra and is imported
  lazily — core must import without it. Tests that need a figure skip themselves.
- **Black formatting**: All files should pass formatting checks; use `black ./engforge` to auto-format

#### Optional Dependencies
Core deps are deliberately minimal (attrs, numpy, scipy, pandas,
deepdiff, networkx, greenlet, randomname, termcolor, pyee). greenlet runs a problem
being iterated (`for step in pb:`) so it can pause at each step. There is **no auto-installation** and no
`engforge.datastores` — storage sinks moved to `engforge-data`.

**Extras in this repo:**
- **`[viz]`**: matplotlib + seaborn (Plot/Trace, DiskPlotReporter)
- **`[docs]`**: sphinx toolchain
- **`[dev]`**: black, wheel, sphinx basics
- **`[all]`**: the three above — this repo only. It intentionally does NOT name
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