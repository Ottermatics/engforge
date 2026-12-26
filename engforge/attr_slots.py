"""This module defines the slot attrs attribute to ensure the type of component added is correct and to define behavior,defaults and argument passing behavio"""

import attrs
import uuid
from engforge.attributes import ATTR_BASE, takes_keywords
from engforge.selection import own_tags
import typing as typ
from engforge.logging import LoggingMixin

SLOT_TYPES = typ.Union["Component", "System"]
ITERATOR = typ.Union["ComponentIterator"]


class SlotLog(LoggingMixin):
    pass


log = SlotLog()


class Slot(ATTR_BASE):
    """Slot defines a way to accept different components or systems in a system"""

    # These are added on System signals_slots_handler aka attrs field_transformer
    name: str
    accepted: SLOT_TYPES
    config_cls: "System"
    attr_prefix = "Slot"
    none_ok: bool
    instance_class = None  # add the component or system on define

    dflt_kw: dict = None  # a dictionary of input in factory for custom inits
    default_ok = True  # otherwise accept class with defaults

    wide: bool  # only for component iterator
    # default_options = ATTR_BASE.default_options.copy()
    # (on_setattr: the validator runs on every assignment too, then the change hook: forge's
    # _chain_change_hook pipes the two)
    default_options = dict(
        repr=True,
        validator=None,
        cmp=None,
        hash=None,
        init=True,
        metadata=None,
        converter=None,
        kw_only=True,
        eq=None,
        order=None,
        on_setattr=attrs.setters.validate,
        inherited=False,
    )

    @classmethod
    @takes_keywords
    def define(
        cls,
        *component_or_systems: SLOT_TYPES,
        none_ok=False,
        default_ok=True,
        dflt_kw: dict = None,
        tag=None,
    ):
        """taking a component or system class as possible input valid input is later validated as an instance of that class or subclass

        :param none_ok: the slot may hold None (given at init or assigned later); otherwise None is refused
        :param default_ok: will create the slot class with no input if true
        :param dflt_kw: a dictionary of input in factory for custom inits overrides defaults_ok
        :param tag: the names a problem asks for the part by (``solve(tags="winter")``), beside those of the
            component it holds (``Heater(tag="spare")``): what it holds, with all it declares, is in a problem
            only where it asks for it. Its values are recorded all the same
        """
        from engforge.components import Component
        from engforge.component_collections import ComponentIter
        from engforge.system import System

        # Format THe Accepted Component Types
        assert (
            len(component_or_systems) == 1
        ), "only one slot allowed, try making a subclass"
        assert not any(
            [issubclass(c, ComponentIter) for c in component_or_systems]
        ), f"`ComponentIter` slot should be defined with `define_iterator` "
        assert all(
            [
                issubclass(c, Component) or issubclass(c, System)
                for c in component_or_systems
            ]
        ), "Not System Or Component Input"

        # Slot declarations are honored verbatim; callers state none_ok/default_ok
        # explicitly (e.g. Slot.define(SomeModel, none_ok=True, default_ok=False)).
        new_dict = dict(
            accepted=component_or_systems,
            none_ok=none_ok,
            default_ok=default_ok,
            dflt_kw=dflt_kw,
            tags=own_tags(tag),
            instance_class=component_or_systems[0],
            default_options=cls.default_options.copy(),
        )

        # slot
        new_name = cls.attr_prefix + "_"
        new_sig = cls._setup_cls(new_name, new_dict)
        return new_sig

    @classmethod
    @takes_keywords
    def define_iterator(
        cls,
        *component_or_systems: ITERATOR,
        none_ok: bool = False,
        default_ok: bool = True,
        wide: bool = True,
        dflt_kw: dict = None,
        tag=None,
    ):
        """taking a type of component iterator, defines an interface that can be 'wide' where all items are executed in the same row when a verb (`System.eval()`, `solve()`, ...) runs.

        Conversely if `wide` is false the system will loop over each item as if it was one of the verb's inputs. Multiple ComponentIterators with wide=False will result in a `outer join` of the items.

        :param none_ok: the slot may hold None (given at init or assigned later); otherwise None is refused
        :param default_ok: will create the slot class with no input if true
        :param dflt_kw: a dictionary of input in factory for custom inits
        :param wide: default is true, will determine if wide dataframe format, or outerproduct format when a verb is called
        :param tag: the names a problem asks for the collection by, with its members (as `define`)
        """
        from engforge.component_collections import ComponentIter

        # Format THe Accepted Component Types
        assert (
            len(component_or_systems) == 1
        ), "only one slot allowed, try making a subclass"
        assert all(
            [issubclass(c, ComponentIter) for c in component_or_systems]
        ), "Not System Or Component Input"

        new_name = f"SlotITER_{str(uuid.uuid4()).replace('-','')[0:16]}"
        new_slot = type(
            new_name,
            (Slot,),
            dict(
                # default=cls.make_factory(),
                name=new_name,
                accepted=component_or_systems,
                none_ok=none_ok,
                default_ok=default_ok,
                dflt_kw=dflt_kw,
                tags=own_tags(tag),
                wide=wide,
                instance_class=component_or_systems[0],
                default_options=cls.default_options.copy(),
            ),
        )
        new_slot.default_options["validator"] = new_slot.configure_instance
        new_slot.default_options["default"] = new_slot.make_factory()
        return new_slot

    # Create a validator function
    @classmethod
    def configure_instance(cls, instance, attribute, value):
        """the slot's validator, at ``__init__`` and on every assignment: an object of a class the
        slot accepts (or of a subclass), or None where ``none_ok=True``; anything else is refused
        (TypeError) naming the slot and what it takes"""
        from engforge.component_collections import ComponentIter

        if value is None:
            if cls.none_ok:
                return True
        elif any(isinstance(value, a) for a in cls.accepted):
            # apply wide behavior to componentiter instance
            if isinstance(value, ComponentIter) and getattr(attribute.type, "wide", True) == False:
                value.wide = False
            return True

        takes = " or ".join(a.__name__ for a in cls.accepted)
        none = " or None" if cls.none_ok else "; None only with none_ok=True"
        raise TypeError(
            f"{type(instance).__name__}.{attribute.name} is a slot: it takes a {takes} (or a "
            f"subclass){none}, got {value!r} ({type(value).__name__})"
        )

    @classmethod
    def make_factory(cls, **kwargs):
        accepted = cls.accepted
        log.debug(f"slot instance factory: {cls} {accepted}, {kwargs}")

        if isinstance(accepted, (tuple, list)) and len(accepted) > 0:
            accepted = accepted[0]

        log.debug(f"slot factory: {accepted},{cls.dflt_kw},{cls.default_ok}")
        if cls.dflt_kw:
            return attrs.Factory(cls.make_accepted(accepted, **cls.dflt_kw), False)
        elif cls.default_ok:
            return attrs.Factory(accepted, False)
        else:
            return None

    @classmethod
    def make_accepted(cls, accepted, **kw):
        log.debug(f"making accepted: {cls.instance_class} {kw}")
        return lambda: accepted(**kw)

    @classmethod
    def handle_instance(cls, canidate):
        """a passthrough"""
        return canidate
