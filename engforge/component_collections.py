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
from engforge.problem_graph import graph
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


# The container a collection holds its members in. Every change of it is a change of the members:
# the open problem logs the membership it had (a revert puts it back) and the problem graph sees
# the new members, however the change is made (a collection method, or the container itself). A
# change that adds or takes out members by key (or at the end of a list) says which: the graph
# moves only those edges.
def _rebuild(cls, owner, items):
    return cls(owner, items)


class _MemberDict(dict):
    __slots__ = ("owner",)

    def __init__(self, owner, items=()):
        dict.__init__(self, items)
        self.owner = owner

    def _change(self, op, *args, added=None, removed=None):
        return self.owner._changing(lambda: op(self, *args), added, removed)

    def _at(self, key) -> list:
        """``[(key, member)]`` when the key is in, else ``[]``"""
        return [(key, dict.__getitem__(self, key))] if key in self else []

    def __setitem__(self, key, value):
        return self._change(dict.__setitem__, key, value, added=[(key, value)], removed=self._at(key))

    def __delitem__(self, key):
        return self._change(dict.__delitem__, key, added=[], removed=self._at(key))

    def pop(self, key, *default):
        return self._change(dict.pop, key, *default, added=[], removed=self._at(key))

    def popitem(self):
        return self._change(dict.popitem)

    def clear(self):
        return self._change(dict.clear)

    def setdefault(self, key, default=None):
        return self._change(dict.setdefault, key, default)

    def update(self, *args, **kw):
        return self.owner._changing(lambda: dict.update(self, *args, **kw))

    def __ior__(self, other):
        self._change(dict.update, other)
        return self

    def __reduce__(self):  # a copy or a pickle is built without counting as a change
        return (_rebuild, (type(self), self.owner, dict(self)))


class _MemberList(list):
    __slots__ = ("owner",)

    def __init__(self, owner, items=()):
        list.__init__(self, items)
        self.owner = owner

    def _change(self, op, *args, added=None, removed=None):
        return self.owner._changing(lambda: op(self, *args), added, removed)

    def __setitem__(self, i, value):
        return self._change(list.__setitem__, i, value)

    def __delitem__(self, i):
        return self._change(list.__delitem__, i)

    def append(self, item):
        return self._change(list.append, item, added=[(len(self), item)], removed=[])

    def extend(self, items):
        items, n = list(items), len(self)
        added = [(n + i, item) for i, item in enumerate(items)]
        return self._change(list.extend, items, added=added, removed=[])

    def insert(self, i, item):
        return self._change(list.insert, i, item)

    def pop(self, *args):
        return self._change(list.pop, *args)

    def remove(self, item):
        return self._change(list.remove, item)

    def clear(self):
        return self._change(list.clear)

    def reverse(self):
        return self._change(list.reverse)

    def sort(self, *args, **kw):
        return self.owner._changing(lambda: list.sort(self, *args, **kw))

    def __iadd__(self, other):
        self.extend(other)
        return self

    def __imul__(self, n):
        self._change(list.__imul__, n)
        return self

    def __reduce__(self):  # a copy or a pickle is built without counting as a change
        return (_rebuild, (type(self), self.owner, list(self)))


@forge
class ComponentIter(Component):
    """Iterable components are designed to eval a large selection of components either one-by-one or all at once at the system level depending on if `wide` property is set."""

    _item_refs: dict = None

    # the active item's key when not wide: it decides which item's references the system sees
    current_item: iter_tkn = attr.ib(factory=lambda: None, hash=False, eq=False)
    _structural_fields = ("current_item",)

    # what holds the components
    _container = _MemberDict

    @property
    def data(self):
        """the members, in a container that reports every change of them. A collection keeps one
        container for its life: setting `data` puts new members in it."""
        d = self.__dict__.get("_data")
        if d is not None and d.owner is not self:  # a copy holds its own container
            d = self.__dict__["_data"] = type(d)(self, d)
        return d

    @data.setter
    def data(self, value):
        box = self.__dict__.get("_data")
        if box is None:  # the collection being built
            self.__dict__["_data"] = self._container(self, value)
        elif value is not box:  # (an in-place operator on `data` gives the container back: done)
            items = dict(value) if isinstance(box, dict) else list(value)
            self._changing(lambda: self._fill(box, items))

    @staticmethod
    def _fill(box, items):
        """put `items` in the container in place of what it holds (the plain container methods: the
        caller reports the change)"""
        if isinstance(box, dict):
            dict.clear(box)
            dict.update(box, items)
        else:
            list.__setitem__(box, slice(None), items)

    @property
    def wide(self) -> bool:
        """every member's references in the row (True), or one member at a time (False)"""
        return self.__dict__.get("_wide", True)

    @wide.setter
    def wide(self, value):
        old = self.__dict__.get("_wide", True)
        if old != value:
            configuration.log_old(self, "wide", old)  # a revert puts it back
            self.__dict__["_wide"] = value
            self._prv_internal_references = self._item_refs = None  # what it reports changes
            configuration.structure_changed(self)
            self.mark_changed()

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
        return super(ComponentIter, self).__setitem__(key, value)

    # Membership: every change goes through `_changing` (the container calls it)
    @property
    def _members(self):
        """the container of the members; set (a revert puts the old members back, in the same
        container: a reference to `data` stays the collection's), it is announced as a structure
        change"""
        return self.data

    @_members.setter
    def _members(self, value):
        box = self.data
        if box is None:
            self.__dict__["_data"] = self._container(self, value)
        else:
            self._fill(box, dict(value) if isinstance(box, dict) else list(value))
        # what it reports changes; the member it was on is put back by its own log entry
        self._prv_internal_references = self._item_refs = None
        configuration.structure_changed(self)
        self.mark_changed()

    def _changing(self, change, added=None, removed=None):
        """run `change` (it changes the members; `added` and `removed`, the ``(key, member)`` it
        adds and takes out, when it says): an open problem keeps the membership it had (a revert
        puts it back), the problem graph sees the new members, and problems rebuild their
        references"""
        if configuration.logs_old(self, "_members"):  # the copy is made only when it is kept
            old = self.__dict__.get("_data")
            configuration.log_old(self, "_members", self._container(self, old if old is not None else ()))
        out = change()
        self.reset()
        configuration.structure_changed(self, members=None if added is None else (added, removed))
        self.mark_changed()
        return out

    def __copy__(self):
        """a shallow copy: the same members, in a container of its own (the copy of UserDict and
        UserList reads `data` off __dict__, where a collection does not keep it)"""
        inst = type(self).__new__(type(self))
        inst.__dict__.update(self.__getstate__())
        box = inst.__dict__.get("_data")
        if box is not None:
            inst.__dict__["_data"] = type(box)(inst, box)
        return inst

    def copy(self):
        """a shallow copy (UserDict's copy sets `data` on the original to make one; UserList's
        builds the collection from a list)"""
        return self.__copy__()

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
        """`|=` checks every member, then changes the container (which reports it)"""
        other = other.data if isinstance(other, UserDict) else other
        for member in dict(other).values():
            self._check(member)
        self.data.update(other)
        return self


@forge
class ComponentIterator(ComponentIter, UserList):
    """Stores components by name, and allows tabulation of them"""

    component_type: type = attrs.field(validator=check_comp_type)
    _container = _MemberList

    # Dict Setup
    def __on_init__(self):
        UserList.__init__(self)

    def _item_gen(self):
        for i, item in enumerate(self.data):
            yield i, item

    def _item_key(self, itkey, item):
        return f"{self.component_type.__name__.lower()}.{itkey}"

    # members are checked for their type; the container reports the change
    def append(self, item):
        self._check(item)
        return UserList.append(self, item)

    def insert(self, i, item):
        self._check(item)
        return UserList.insert(self, i, item)

    def extend(self, other):
        items = list(other)
        for item in items:
            self._check(item)
        return UserList.extend(self, items)

    def __iadd__(self, other):
        self.extend(other)
        return self

    def __setitem__(self, i, item):
        for each in item if isinstance(i, slice) else (item,):
            self._check(each)
        return UserList.__setitem__(self, i, item)
