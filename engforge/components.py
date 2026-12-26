from engforge.tabulation import TabulationMixin
from engforge.configuration import forge, Configuration
from engforge.solver import SolveableMixin


@forge
class SolveableInterface(Configuration, TabulationMixin, SolveableMixin):
    """common base betwewn solvable and system"""


# NOTE: components / systems not interchangable, systems are like components but are have solver capabilities
@forge
class Component(SolveableInterface):
    """Component is an Evaluatable configuration with tabulation, and solvable functionality. A
    state-space model (A/B/C/D matrices) also inherits engforge-control's `engforge_control.DynamicsMixin`."""

    pass
