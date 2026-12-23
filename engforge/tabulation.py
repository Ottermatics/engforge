"""Tabulation: what a row records of an object -- the properties its class saves
(``system_properties_classdef``, of its property table `properties_of`) -- and what a copy of it
leaves behind (``__getstate__``)."""

from engforge.problem.graph import graph
from engforge.solveable import SolveableMixin
from engforge.logging import LoggingMixin
from engforge.typing import *
from engforge.properties import *


class TableLog(LoggingMixin):
    pass


log = TableLog()


def shallow(obj):
    """refuse a shallow copy of `obj` where it holds declarations (a signal, an unknown, an equation,
    an integrator): each is bound to `obj`, so a copy would read and solve `obj`'s parts"""
    from engforge.attributes import AttributeInstance

    if any(isinstance(v, AttributeInstance) for v in obj.__dict__.values()):
        way = "clone() (copy.deepcopy)" if callable(getattr(obj, "clone", None)) else "copy.deepcopy"
        raise TypeError(
            f"copy.copy of {type(obj).__name__}: its declarations (signals, unknowns, equations, "
            f"integrators) are bound to it, so the copy would solve the original's parts; use "
            f"{way}, which makes them anew"
        )


class TabulationMixin(SolveableMixin):
    """In which we define a class that can enable tabulation"""

    def __copy__(self):
        """a shallow copy: its values and the same components in its slots. Refused where the object
        declares signals, unknowns, equations or integrators (`shallow`)"""
        shallow(self)
        new = type(self).__new__(type(self))
        new.__setstate__(self.__getstate__())
        return new

    def __getstate__(self):
        """remove references and storage of properties, be sure to call super if overwriting this function in your subclass"""
        vs = super().__getstate__()
        vs.pop("_uid", None)  # a copy (System.clone, deepcopy, pickle) is another node of the graph
        vs.pop("_bindings", None)  # the bindings kept for its problems: a copy binds its own

        return vs

    def __setstate__(self, state):
        """a copy, or an unpickled object, takes its values and joins the problem graph, with edges to
        what it holds"""
        self.__dict__.update(state)
        graph.joined(self)

    @classmethod
    def system_properties_classdef(cls, recache=False):
        """the properties a row records (``save=True``), by name: the saved part of the class's
        property table (`properties_of`; ``recache=True`` makes the table again)"""
        return {name: prop for name, prop in properties_of(cls, recache).items() if prop.save}
