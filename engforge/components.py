from contextlib import contextmanager
import attr
import typing

# from engforge.logging import LoggingMixin, log
from engforge.tabulation import TabulationMixin, system_property
from engforge.configuration import forge, Configuration
from engforge.solver import SolveableMixin
from engforge.properties import class_cache
from engforge.dynamics import DynamicsMixin


import os, sys
import inspect

# import pathlib
import random


@forge
class SolveableInterface(Configuration, TabulationMixin, SolveableMixin):
    """common base betwewn solvable and system"""

    parent: typing.Union["Component", "System"] = attr.ib(default=None)
    _last_context: "ProblemExec"

    @property
    def last_context(self):
        """the problem this object is the system of, else its owner's CURRENT one.

        Never cached from the owner: a nested problem (its own root) replaces the owner's
        context and restores it on exit, and a child must read whichever is active."""
        own = self.__dict__.get("_last_context")
        if own is not None:
            return own
        parent = getattr(self, "parent", None)
        return parent.last_context if parent is not None else None


# NOTE: components / systems not interchangable, systems are like components but are have solver capabilities
# TODO: justify separation of components and systems, and not making system a subclass of component. Otherwise make system a subclass of component
@forge
class Component(SolveableInterface, DynamicsMixin):
    """Component is an Evaluatable configuration with tabulation, and solvable functionality"""

    pass
