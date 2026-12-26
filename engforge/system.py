"""A System is a Configuration that orchestrates dataflow between components and solves its problems: equations, objectives and limits over its unknowns, and transients.

Component or other subsystems are added to a System class with `Slots`:
    ```
    class CustomSystem(System):
        slot_name = Slot.define(Component,ComponentSubclass,System)
    ```

Component's data flow is established via `SignalS` that are defined:
    ```
    class CustomSystem(System):
        signal_name = Signal.define(source_attr_or_property, target_attr)
    ```
    - source_attr: can reference a locally defined slot attribute (a la attr's fields) or any locally defined slot system property
    - target_attr: must be a locally defined slot attribute or system attribute.

A system calculates its state when one of its verbs runs (`eval`, `solve`, `search`, `simulate`). A run brings the system up to date before anything is read (`settle.pre_execute`: the pre signals, then the pre procedures) and runs the post phase at each state it records (`settle.post_execute`).
"""

from engforge.properties import *
from engforge.logging import LoggingMixin
from engforge.configuration import forge
from engforge.components import SolveableInterface
from engforge.problem.graph import graph
from engforge.solver import SolverMixin

import copy


# make a module logger
class SystemsLog(LoggingMixin):
    pass


log = SystemsLog()


# NOTE: solver must come before solvable interface since it overrides certain methods
@forge
class System(SolverMixin, SolveableInterface):
    """A system defines SlotS for Components, and data flow between them using SignalS

    The system records all attribues to its subcomponents (binding.bind) with scoped keys to references to set or get attributes, as well as observe system properties. These are cached upon first access in an instance.

    The table is made up of these system references, allowing low overhead recording of systems with many variables.

    A system that is itself a state-space model (A/B/C/D matrices) also inherits engforge-control's
    `engforge_control.DynamicsMixin`.
    """

    # Properties! (of the innermost open problem holding the system; None outside every problem)
    @system_property
    def converged(self) -> int:
        problem = graph.innermost(self)
        return None if problem is None else problem._converged

    def clone(self):
        """returns a clone of this system, often used to iterate the system without affecting the input values at the last convergence step."""
        return copy.deepcopy(self)

    def xdsm(self, path=None, **selection) -> dict:
        """the XDSM of this system's problem for `selection` (``tags=``, ``vars=``, ... and
        inputs, where a list draws the sweep), as an XDSMjs JSON document written to `path` when
        given. Read from the declarations: nothing runs. See `engforge.xdsm`."""
        from engforge.xdsm import xdsm

        return xdsm(self, path, **selection)

    @property
    def tags(self) -> dict:
        """what a problem can ask for by a tag (``tags=``): ``{tag: [paths]}`` of what this system declares
        and holds now that carries it, an unknown and a state by their field, a limit's sides by the limit
        (`engforge.selection`)"""
        from engforge.binding import declared

        found = {}
        for one in declared(self):
            for tag in one.tags if one.side is None else ():
                found.setdefault(tag, {})[one.path] = None
        return {tag: list(found[tag]) for tag in sorted(found)}

    @property
    def identity(self):
        return f"{self.name}"

