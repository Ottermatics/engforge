"""define a collection of components that will propigate to its parents dataframe

When `wide` is set each component's references are reported to the system's table, otherwise only one component's references are reported, however the system will iterate over the components by calling `system.iterable_components`

Define a Iterable Component slot in a system by calling `Slot.define_iterable(...,wide=True/False)`

CostModel isonly supported in wide mode at this time.

Types:
1. ComponentList, ordered by index
2. ComponentDict, ordered by key
3. ComponentGraph,  ?#TODO:
"""

from collections import UserDict, UserList
from engforge import configuration
from engforge.components import Component
from engforge.attr_slots import Slot
from engforge.configuration import forge
from engforge.typing import *
from engforge.system_reference import Ref, system_property
from engforge.properties import *


import attrs


def check_comp_type(instance, attr, value):
    """ensures the input component type is a Component"""
    if isinstance(value, type) and issubclass(value, Component):
        return

    raise TypeError(f"Not A Component Class! {value}")


class iter_tkn:
    """ambigious type to keep track of iterable position form system reference"""

    pass


@forge
class ComponentIter(Component):
    """Iterable components are designed to eval a large selection of components either one-by-one or all at once at the system level depending on if `wide` property is set."""

    _item_refs: dict = None

    wide: bool = True

    # what holds the components
    data: iter

    # the active item's key when not wide: it decides which item's references the system sees
    current_item: iter_tkn = attr.ib(factory=lambda: None, hash=False, eq=False)
    _structural_fields = ("current_item",)

    @property
    def _first_item_key(self):
        """the key of the first member as the collection is now"""
        for key, item in self._item_gen():
            return key

    @property
    def current(self):
        """returns all data in wide format and the active key in _current_item"""
        if self.wide:
            return self.data
        else:
            if self.current_item is None:
                return self.data[self._first_item_key]
            return self.data[self.current_item]

    def _item_gen(self):
        for key, item in self.data.items():
            yield key, item

    def _check(self, member):
        assert isinstance(
            member, self.component_type
        ), f"{member} is not of type: {self.component_type}"

    def __setitem__(self, key, value):
        self._check(value)
        return self._mutating(lambda: super(ComponentIter, self).__setitem__(key, value))

    def __delitem__(self, key):
        return self._mutating(lambda: super(ComponentIter, self).__delitem__(key))

    # Membership: every change goes through `_mutating`
    @property
    def _members(self):
        """the container of the members; set (a revert puts the old one back), it is announced as
        a structure change"""
        return self.data

    @_members.setter
    def _members(self, value):
        self.data = value
        self.reset()
        configuration.structure_changed(self)
        self.mark_changed()

    def _mutating(self, change):
        """run `change` (it changes the members): an open problem keeps the membership it had (a
        revert puts it back), what holds this collection reaches the new members at once, and
        problems rebuild their references"""
        configuration.log_old(self, "_members", type(self.data)(self.data))
        before = set(map(id, configuration.members_of(self)))
        out = change()
        self.reset()
        configuration.structure_changed(self)
        for member in configuration.members_of(self):
            if id(member) not in before:
                configuration.structure_changed(self, member)
        self.mark_changed()
        return out

    def reset(self):
        # reset reference cache
        self._prv_internal_references = None
        self._item_refs = None
        self.current_item = None

    def _item_key(self, itkey, item):
        """override this to customize data access to self.data or other container name"""
        return itkey

    # TODO: way to update internal references in problem, do on update()?
    @property
    def _internal_references(self) -> dict:
        """considers wide format to return active references"""
        if self.wide:
            return self._prv_internal_references
        else:
            if self.current_item is None:
                return self._item_refs[self._first_item_key]
            return self._item_refs[self.current_item]

    def comp_references(self, **kw):
        """Returns this components global references"""
        out = {}
        out["attributes"] = at = {}
        out["properties"] = pr = {}

        for key in self.system_properties_classdef():
            pr[key] = Ref(self, key, True, False)

        for key in self.input_fields():
            at[key] = Ref(self, key, False, True)

        return out

    def internal_references(self, recache=False, numeric_only=False):
        """lists the this_name.comp_key.<attr/prop key>: Ref format to override data_dict"""

        if (
            recache == False
            and hasattr(self, "_prv_internal_references")
            and self._prv_internal_references
        ):
            return self._internal_references

        keeprefcopy = lambda d: {k: {**c} for k, c in d.items()}

        out = keeprefcopy(self.comp_references())
        at = out["attributes"]  # = at = {}
        pr = out["properties"]  # = pr = {}
        _item_refs = {}

        for itkey, item in self._item_gen():
            it_base_key = self._item_key(itkey, item)

            _item_refs[itkey] = ir = keeprefcopy(self.comp_references())
            atr = ir["attributes"]  # = atr = {}
            prr = ir["properties"]  # = prr = {}

            # set property refs
            for key in item.system_properties_classdef():
                k = f"{it_base_key}.{key}"
                rc = Ref(item, key, True, False)
                pr[k] = rc
                prr[key] = rc

            # set attr refs
            if numeric_only:
                for key in item.numeric_fields():
                    k = f"{it_base_key}.{key}"
                    ri = Ref(item, key, False, True)
                    at[k] = ri
                    atr[key] = ri

            else:
                for key in item.input_fields():
                    k = f"{it_base_key}.{key}"
                    ri = Ref(item, key, False, True)
                    at[k] = ri
                    atr[key] = ri

        # cache the references
        self._prv_internal_references = out
        self._item_refs = _item_refs
        return self._internal_references

    def __hash__(self):
        return hash(id(self))


@forge
class ComponentDict(ComponentIter, UserDict):
    """Stores components by name, and allows tabulation of them"""

    component_type: type = attrs.field(validator=check_comp_type)

    # tabulate_depth:int = attrs.field(default=1) #TODO: impement this


    # Dict Setup
    def __on_init__(self):
        UserDict.__init__(self)

    def __str__(self):
        return f"{self.__class__.__name__}[{len(self.data)}]"

    def __repr__(self) -> str:
        return str(self)

    def __ior__(self, other):
        """`|=` writes `data` directly: it goes through `_mutating` like every other change"""
        other = other.data if isinstance(other, UserDict) else other
        for member in dict(other).values():
            self._check(member)
        self._mutating(lambda: UserDict.__ior__(self, other))
        return self


@forge
class ComponentIterator(ComponentIter, UserList):
    """Stores components by name, and allows tabulation of them"""

    component_type: type = attrs.field(validator=check_comp_type)

    # Dict Setup
    def __on_init__(self):
        UserList.__init__(self)

    def _item_gen(self):
        for i, item in enumerate(self.data):
            yield i, item

    def _item_key(self, itkey, item):
        return f"{self.component_type.__name__.lower()}.{itkey}"

    # UserList changes `data` directly: every change goes through `_mutating`, members typed
    def append(self, item):
        self._check(item)
        return self._mutating(lambda: UserList.append(self, item))

    def insert(self, i, item):
        self._check(item)
        return self._mutating(lambda: UserList.insert(self, i, item))

    def extend(self, other):
        items = list(other)
        for item in items:
            self._check(item)
        return self._mutating(lambda: UserList.extend(self, items))

    def __iadd__(self, other):
        self.extend(other)
        return self

    def __setitem__(self, i, item):
        for each in item if isinstance(i, slice) else (item,):
            self._check(each)
        return self._mutating(lambda: UserList.__setitem__(self, i, item))


def _mutator(name):
    """a UserList method that changes the members, through `_mutating`"""
    method = getattr(UserList, name)

    def change(self, *args, **kw):
        return self._mutating(lambda: method(self, *args, **kw))

    change.__name__ = name
    change.__doc__ = method.__doc__
    return change


for _name in ("pop", "remove", "clear", "reverse", "sort", "__delitem__", "__imul__"):
    setattr(ComponentIterator, _name, _mutator(_name))

    # def __setitem__(self, key, value):
    #     assert isinstance(value,self.component_type)
    #     super().__setitem__(key, value)
    #     #reset reference cache
    #     self._ref_cache = None


#     #Tabulation Override
#     @property
#     def internal_references(self):
#         """lists the this_name.comp_key.<attr/prop key>: Ref format to override data_dict"""
#
#         if self._ref_cache:
#             return self._ref_cache
#
#         out = {}
#         out["attributes"] = at = {}
#         out["properties"] = pr = {}
#
#         for itkey,item in self._item_gen():
#             it_base_key = f'{itkey}'
#
#             for key in item.system_properties_classdef():
#                 k = f'{it_base_key}.{key}'
#                 pr[k] = Ref(item, key)
#
#             for key in item.input_fields():
#                 k = f'{it_base_key}.{key}'
#                 at[k] = Ref(item, key, False)
#
#         #cache the references
#         self._ref_cache = out
#         return out

#     #Tabulation Override
#     @property
#     def internal_references(self):
#         """lists the this_name.comp_key.<attr/prop key>: Ref format to override data_dict"""
#
#         if self._ref_cache:
#             return self._ref_cache
#
#         out = {}
#         out["attributes"] = at = {}
#         out["properties"] = pr = {}
#
#         for it,item in self._item_gen():
#             it_base_key = f'{self.component_type.__name__.lower()}.{it}'
#
#             for key in item.system_properties_classdef():
#                 k = f'{it_base_key}.{key}'
#                 pr[k] = Ref(item, key)
#
#             for key in item.input_fields():
#                 k = f'{it_base_key}.{key}'
#                 at[k] = Ref(item, key, False)
#
#         #cache the references
#         self._ref_cache = out
#         return out
