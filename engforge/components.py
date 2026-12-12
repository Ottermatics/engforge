from contextlib import contextmanager
import attr
import typing

# from engforge.logging import LoggingMixin, log
from engforge.tabulation import TabulationMixin, system_property
from engforge.configuration import forge, Configuration
from engforge.problem_graph import graph
from engforge.solver import SolveableMixin


import os, sys
import inspect

# import pathlib
import random


@forge
class SolveableInterface(Configuration, TabulationMixin, SolveableMixin):
    """common base betwewn solvable and system"""

    _last_context: "ProblemExec"

    @property
    def last_context(self):
        """the last problem this object was the system of, else the innermost open problem it is
        part of (None outside problems)"""
        own = self.__dict__.get("_last_context")
        if own is not None:
            return own
        return graph.innermost(self)


# NOTE: components / systems not interchangable, systems are like components but are have solver capabilities
# TODO: justify separation of components and systems, and not making system a subclass of component. Otherwise make system a subclass of component
@forge
class Component(SolveableInterface):
    """Component is an Evaluatable configuration with tabulation, and solvable functionality. A
    state-space model (A/B/C/D matrices) also inherits `engforge.dynamics.DynamicsMixin`."""

    pass
