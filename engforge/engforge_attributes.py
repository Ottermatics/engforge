from engforge.attributes import ATTR_BASE
from engforge.attr_dynamics import Integrator
from engforge.attr_solver import Solver
from engforge.attr_signals import Signal
from engforge.attr_slots import Slot
from engforge.logging import LoggingMixin
from engforge.typing import *

import typing


import attr, attrs

from attrs import Attribute


class EngAttr(LoggingMixin):
    pass


log = EngAttr()


class AttributedBaseMixin(LoggingMixin):
    """A mixin that adds the ability to configure all engforge.core attributes of a class"""

    def collect_inst_attributes(self, kinds=None, **kw):
        """collects all the attributes for a system, by kind of declaration (`kinds`: the kinds to
        read, `ATTR_BASE.subclasses()` by default)"""
        out = {}
        for base_class in ATTR_BASE.subclasses() if kinds is None else kinds:
            # a template may name its table (integrators file under "time" whatever their axis)
            nm = getattr(base_class, "family", None) or base_class.__name__.lower()
            out[nm] = base_class.collect_attr_inst(self, **kw)
        return out

    @classmethod
    def _get_init_attrs_data(cls, subclass_of: type, exclude=False, attr_type=False):
        choose = issubclass
        if exclude:
            choose = lambda ty, type_set: not issubclass(ty, type_set)

        attrval = {}
        if "__attrs_attrs__" in cls.__dict__:  # Handle Attrs Class
            for k, v in attrs.fields_dict(cls).items():
                if isinstance(v.type, type) and choose(v.type, subclass_of):
                    attrval[k] = v.type if attr_type else v

        # else:  # Handle Pre-Attrs Class
        for k, v in cls.__dict__.items():
            if isinstance(v, type) and choose(v, subclass_of):
                attrval[k] = v

        return attrval

    # Attribute Methods
    @classmethod
    def _extract_type(cls, typ):
        """gathers valid types for an attribute.type"""
        from engforge.attr_slots import Slot
        from engforge.configuration import Configuration

        if not isinstance(typ, type) or typ is None:
            return list()

        if issubclass(typ, Slot):
            accept = typ.accepted
            if isinstance(accept, (tuple, list)):
                return list(accept)
            return [accept]

        elif issubclass(typ, Configuration):
            return [typ]

        elif issubclass(typ, TABLE_TYPES):
            return [typ]

    @classmethod
    def check_ref_slot_type(cls, sys_key: str) -> list:
        """recursively checks class slots for the key, and returns the slot type"""

        from engforge.configuration import Configuration

        slot_refs = cls.slot_refs()
        if sys_key in slot_refs:
            return slot_refs[sys_key]

        slts = cls.input_attrs()
        key_segs = sys_key.split(".")
        out = []
        # print(slts.keys(),sys_key)
        if "." not in sys_key and sys_key not in slts:
            pass

        elif sys_key in slts:
            # print(f'slt find {sys_key}')
            return cls._extract_type(slts[sys_key].type)
        else:
            fst = key_segs[0]
            rem = key_segs[1:]
            if fst in slts:
                sub_clss = cls._extract_type(slts[fst].type)
                out = []
                for acpt in sub_clss:
                    if isinstance(acpt, type) and issubclass(acpt, Configuration):
                        vals = acpt.check_ref_slot_type(".".join(rem))
                        # print(f'recursive find {acpt}.{rem} = {vals}')
                        if vals:
                            out.extend(vals)

                    elif isinstance(acpt, type):
                        out.append(acpt)

        slot_refs[sys_key] = out

        return out

    @classmethod
    def slot_refs(cls, recache=False):
        """returns all slot references in this configuration"""
        key = f"{cls.__name__}_prv_slot_sys_refs"
        if recache == False and hasattr(cls, key):
            return getattr(cls, key)
        o = {}
        setattr(cls, key, o)
        return o

    @classmethod
    def slots_attributes(cls, attr_type=False) -> typing.Dict[str, "Attribute"]:
        """Lists all slots attributes for class"""
        return cls._get_init_attrs_data(Slot, attr_type=attr_type)

    @classmethod
    def signals_attributes(cls) -> typing.Dict[str, "Attribute"]:
        """Lists all signals attributes for class"""
        return cls._get_init_attrs_data(Signal)

    @classmethod
    def solvers_attributes(cls) -> typing.Dict[str, "Attribute"]:
        """Lists all signals attributes for class"""
        return cls._get_init_attrs_data(Solver)

    @classmethod
    def transients_attributes(cls) -> typing.Dict[str, "Attribute"]:
        """Lists all signals attributes for class"""
        return cls._get_init_attrs_data(Integrator)

    @classmethod
    def input_attrs(cls):
        """Lists all input attributes for class"""
        return attr.fields_dict(cls)

    @classmethod
    def input_fields(cls, add_ign_types: list = None):
        """the fields that are values of the model: what is declared (`ATTR_BASE`) is none, and neither is the
        object's tag"""
        ignore_types = [
            ATTR_BASE,
            # tuple,
            # list,
            # dict,
        ]
        if add_ign_types:
            ignore_types.extend(add_ign_types)
        found = cls._get_init_attrs_data(tuple(ignore_types), exclude=True)
        return {name: field for name, field in found.items() if name != "tag"}

    @classmethod
    def numeric_fields(cls):
        """no tuples,lists, dicts, strings, or attr base types"""
        ignore_types = (
            ATTR_BASE,
            str,
            tuple,
            list,
            dict,
        )
        typ = cls._get_init_attrs_data(ignore_types, exclude=True)
        return {k: v for k, v in typ.items() if v.type in (int, float)}
