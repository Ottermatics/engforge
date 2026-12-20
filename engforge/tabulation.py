"""Tabulation: what a row records of an object -- the properties its class saves
(``system_properties_classdef``) -- and what a copy of it leaves behind (``__getstate__``)."""

import attr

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
        new.__dict__.update(self.__getstate__())
        return new

    def __getstate__(self):
        """remove references and storage of properties, be sure to call super if overwriting this function in your subclass"""
        vs = super().__getstate__()
        vs.pop("_system_properties_def", None)
        vs.pop("_uid", None)  # a copy (System.clone, deepcopy, pickle) is another node of the graph
        vs.pop("_bindings", None)  # the bindings kept for its problems: a copy binds its own

        return vs

    @classmethod
    def cls_all_attrs_fields(cls):
        return attr.fields_dict(cls)

    @property
    def system_properties_def(self):
        """the system properties of this object's class (a class lookup)"""
        return self.__class__.system_properties_classdef()

    @classmethod
    def system_properties_classdef(cls, recache=False):
        """the properties a row records (``save=True``), by name: the class's own and those it
        inherits"""
        from engforge.tabulation import TabulationMixin

        cls_key = f"_{cls.__name__}_system_properties"
        # Use a cache for deep recursion
        if not recache and hasattr(cls, cls_key):
            res = getattr(cls, cls_key)
            if res is not None:
                return res

        # otherwise make the cache
        __system_properties = {}
        for k, obj in cls.__dict__.items():
            if isinstance(obj, system_property) and obj.save:
                __system_properties[k] = obj

        #
        mrl = cls.mro()
        inx_comp = mrl.index(TabulationMixin)

        # Ensures everything is includes Tabulation Functionality
        mrvs = mrl[1:inx_comp]

        for mrv in mrvs:
            # Remove anything not in the user code
            log.msg(f"adding system properties from {mrv.__name__}")
            if (
                issubclass(mrv, TabulationMixin)
                # and "engforge" not in mrv.__module__
            ):
                for k, obj in mrv.__dict__.items():
                    if k not in __system_properties and isinstance(
                        obj, system_property
                    ):  # Precedent
                        # Assumes our instance has assumed this table property
                        prop = getattr(cls, k, None)
                        if prop and isinstance(prop, system_property) and prop.save:
                            __system_properties[k] = prop
                            if log.log_level <= 3:
                                log.msg(f"adding system property {mrv.__name__}.{k}")

        setattr(cls, cls_key, __system_properties)

        return __system_properties

    @property
    def system_id(self) -> str:
        """returns an instance unique id based on id(self)"""
        idd = id(self)
        return f"{self.classname}.{idd}"
