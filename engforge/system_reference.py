"""Module to define the Ref class and utility methods for working with it.

Ref's are designed to create adhoc links between the systems & components of the system, and their properties. This is useful for creating optimization problems, and for creating dynamic links between the state and properties of the system. Care must be used on the component objects changing of state, the recommened procedure is to copy your base system to prevent hysterisis and other issues, then push/pop X values through the optimization methods and change state upon success

Ref.component can be a Component,System or dictionary for referencing via keyword. Ref.key can be a string or a callable, if callable the ref will be evaluated as the result of the callable (allow_set=False), this renders the component unused, and disables the ability to set the value of the reference.
"""

import attrs
import inspect
import numpy as np
import collections
import scipy.optimize as sciopt
from contextlib import contextmanager
from engforge.properties import *
import copy
import weakref
from difflib import get_close_matches


class RefLog(LoggingMixin):
    pass


log = RefLog()

_graph = _Configuration = None  # (imported on first use: they import this module)
_FIELDS = weakref.WeakKeyDictionary()  # class -> its attrs fields by name (fixed once it is built)
_NOTHING = object()


def _address(comp, key, use_dict):
    """where a ref's value lives, and whether that is final. On a forge object it is ``(uid, key)``:
    the key of its node in the problem map, never another object's (an id() is given again once
    its object is collected). A forge object being built has no uid yet (its declarations make
    their refs before it joins the graph): by identity until it does. A dict's key, or another
    object's attribute: by identity."""
    global _graph, _Configuration
    if use_dict:
        return ("dict", id(comp), key), True
    if _graph is None:
        from engforge.problem_graph import graph as _graph
        from engforge.configuration import Configuration as _Configuration
    if isinstance(comp, _Configuration):
        if comp.__dict__.get("_uid") is None:
            return ("object", id(comp), key), False
        return (_graph.uid(comp), key), True
    return ("object", id(comp), key), True


_cfg = None  # engforge.configuration (imported on first use: it imports this module)


def _engine_writes(comp, key) -> bool:
    """the engine writes `comp.key` itself, a plain field (configuration.engine_write)"""
    global _cfg
    if _cfg is None:
        from engforge import configuration as _cfg
    return key in _cfg.plain_fields(type(comp))


def _fields_of(cls) -> dict:
    """the attrs fields of `cls` by name"""
    found = _FIELDS.get(cls)
    if found is None:
        found = _FIELDS[cls] = cls.cls_all_attrs_fields()
    return found


def refset_input(refs, delta_dict, chk=True, fail=True, warn=True, scope="ref"):
    """change a set of refs with a dictionary of values. If chk is True k will be checked for membership in refs"""
    keys = set(refs.keys())
    for k, v in delta_dict.items():
        if isinstance(k, Ref):
            k.set_value(v)
            continue

        memb = k in refs
        # if a match or not checking go ahead.
        if not chk or memb:
            refs[k].set_value(v)

        # TODO: handle setting non-ref values such as dictionaries

        elif fail and chk and not memb:
            close = get_close_matches(k, keys)
            raise KeyError(f"{scope}| key {k} not in refs. did you mean {close}?")
        elif warn and chk and not memb:
            close = get_close_matches(k, keys)
            log.warning(f"{scope}| key {k} not in refs. did you mean {close}")


def refset_get(refs, *args, **kw):
    out = {}
    scope = kw.get("scope", "ref")
    for k in refs:
        try:
            # print(k,refs[k])
            out[k] = refs[k].value(refs[k].comp, **kw)
        except Exception as e:
            rf = refs[k]
            log.error(e, f"{scope}| issue with ref: {rf}|{rf.key}|{rf.comp}")

    return out


def scale_val(val, mult=None, bias=None, power=None) -> float:
    if any((mult, bias, power)):
        if power is not None:
            val = val**power
        if mult is not None:
            val = mult * val
        if bias is not None:
            val = bias + val
    return val


def maybe_ref(can, astype=None, mult=None, bias=None, power=None, *args, **kw):
    """returns the value of a ref if it is a ref, otherwise returns the value"""
    if isinstance(can, Ref):
        val = can.value(*args, **kw)
        return scale_val(val, mult, bias, power)
    elif astype and isinstance(can, astype):
        ref = can.as_ref_dict()  # TODO: optimize this
        return scale_val(ref.value(*args, **kw), mult, bias, power)
    return can


def maybe_attr_inst(can, astype=None):
    """returns the ref if is one otherwise convert it, otherwise returns the value"""
    if isinstance(can, Ref):
        return can
    elif astype and isinstance(can, astype):
        return astype.backref.handle_instance(can)
    return can


# Important State Preservation
# TODO: check for hidden X dependents / circular references ect.
# TODO: make global storage for Ref's based on the comp,key pair. This
class Ref:
    """A way to create portable references to system's and their component's properties, ref can also take a key to a zero argument function which will be evald. This is useful for creating an adhoc optimization problems dynamically between variables. However use must be carefully controlled to avoid circular references, and understanding the safe use of the refset_input and refset_get methods (changing state on actual system).

    A dictionary can be used as a component, and the key will be used to access the value in the dictionary.

    The key can be a callable of (*args,**kw) only in which case Ref.value(*args,**kw) will take input, and the ref will be evaluated as the result of the callable (allow_set=False), this renders the component unused, and disables the ability to set the value of the reference.

    A ref is an address: where its value lives (`address`: ``(uid, key)`` on a forge object, the key of its node in the problem map), how to read it (`value`) and how to write it (`set_value`). A problem's state vector is an ordered list of refs (problem_context.Layout).
    """

    __slots__ = [
        "comp",
        "key",
        "_addr",
        "use_call",
        "use_dict",
        "allow_set",
        "eval_f",
        "key_override",
        "_value_eval",
        "_value_set",
        "_direct",
        "_log_func",
        "hxd",
        "_name",
        "attr_type",
    ]
    comp: "TabulationMixin"
    key: str
    use_call: bool
    use_dict: bool
    allow_set: bool
    eval_f: callable
    key_override: bool
    _value_eval: callable
    _log_func: callable
    attr_type: type

    def __init__(self, comp, key, use_call=True, allow_set=True, eval_f=None):
        self.set(comp, key, use_call, allow_set, eval_f)

    def set(self, comp, key, use_call=True, allow_set=True, eval_f=None):
        from engforge.engforge_attributes import AttributedBaseMixin

        self.comp = comp
        if isinstance(self.comp, dict):
            self.use_dict = True
            self._name = "dict"
        else:
            self.use_dict = False

        self.key_override = False
        if callable(key):
            self.key_override = True
            self.key = key  # this should take have signature f(system,slv_info)
            self.use_call = False
            self.allow_set = False
            self.eval_f = eval_f
            self._name = "callable"
        else:
            self.key = key
            self.use_call = use_call
            self.allow_set = allow_set
            self.eval_f = eval_f
            if not self.use_dict:
                self._name = self.comp.classname
        self._addr = None  # (`address`, made on first use)

        self.attr_type = None
        if self.allow_set and isinstance(self.comp, AttributedBaseMixin):
            fieldz = _fields_of(self.comp.__class__)
            atr_canidate = fieldz.get(self.key, None)
            if isinstance(atr_canidate, attrs.Attribute):
                self.attr_type = atr_canidate.type

        if not hasattr(self, "_name"):
            self._name = "NULL"

        self.hxd = str(hex(id(self)))[-6:]

        # TODO: update with change (pyee?)
        self.setup_calls()

    def setup_calls(self):
        """caches the accessors of this address: `_value_eval` reads it, `_value_set` writes it
        (`_direct`: a plain field, which `set_value` writes as the engine's write)"""
        comp, key = self.comp, self.key
        self._direct = False
        if self.key_override or key == "":
            self._value_set = None  # a function or the component itself: nothing to write
        elif self.use_dict:
            self._value_set = lambda val: comp.__setitem__(key, val)
        else:
            self._value_set = lambda val: setattr(comp, key, val)
            self._direct = _engine_writes(comp, key)

        # (not the truth of comp: a collection's is its length, unknown before it has members)
        if isinstance(self.comp, LoggingMixin) and self.comp.log_level <= 2:
            self._log_func = lambda val: self.comp.msg(
                f"REF[get] {str(self):<50} -> {val}"
            )
        else:
            self._log_func = None

        if self.key_override:
            self._value_eval = lambda *a, **kw: self.key(*a, **kw)
        else:
            # do not cross reference vars!
            # TODO: allo for comp/key changes with events
            if self.key == "":  # return the component
                p = lambda *a, **kw: self.comp
            elif self.use_dict:
                p = lambda *a, **kw: self.comp.get(self.key)
            elif self.key in self.comp.__dict__:
                p = lambda *a, **kw: self.comp.__dict__[self.key]
            else:
                p = lambda *a, **kw: getattr(self.comp, self.key)

            if self.eval_f:
                g = lambda *a, **kw: self.eval_f(p(*a, **kw))
            else:
                g = p

            self._value_eval = g

    def copy(self, **changes):
        """copy the reference, and make changes to the copy"""
        if "key" not in changes:
            changes["key"] = self.key
        if "comp" not in changes:
            changes["comp"] = self.comp
        cy = copy.copy(self)
        cy.set(**changes)
        return cy

    def value(self, *args, **kw):
        if log.log_level <= 10:
            try:
                o = self._value_eval(*args, **kw)
                if self._log_func:
                    self._log_func(o)
                return o
            except Exception as e:
                log.error(e, f"issue with ref: {self}|{self.key}|{self.comp}")
        else:
            o = self._value_eval(*args, **kw)
            if self._log_func:
                self._log_func(o)
            return o

    def set_value(self, val):
        if self.allow_set:
            if self._direct:  # a plain field: the engine writes it (configuration.engine_write)
                comp = self.comp
                # a plain value that is already there is not written again (a numpy int or bool
                # equal to an int or bool field's value included: it is not stored). The value the
                # field holds is compared, not what `value` gives (an eval_f's); an array on either
                # side is compared by engine_write
                if self.attr_type in (str, float, int, bool):
                    cur = comp.__dict__.get(self.key, _NOTHING)
                    if cur is not _NOTHING:
                        try:
                            if not (cur != val):
                                return None
                        except (ValueError, TypeError):
                            pass
                if comp and comp.log_level < 10:
                    comp.msg(f"REF[set] {self} <- {val}")
                return _cfg.engine_write(comp, self.key, val)
            # a plain value that is already there is not written again
            if self.attr_type not in (str, float, int, bool) or self.value() != val:
                if not self.use_dict and self.comp and self.comp.log_level < 10:
                    self.comp.msg(f"REF[set] {self} <- {val}")
                return self._value_set(val)
        else:
            raise Exception(f"not allowed to set value on {self.key}")

    @property
    def address(self) -> tuple:
        """where this ref's value lives: two refs with the same address are the same target"""
        found = self._addr
        if found is None:
            found, final = _address(self.comp, self.key, self.use_dict)
            if final:
                self._addr = found
        return found

    def __getstate__(self):
        """a copy (deepcopy, pickle) makes its own address: its component may be a copy too"""
        state = {s: getattr(self, s) for s in self.__slots__ if hasattr(self, s)}
        state["_addr"] = None
        return None, state

    @property
    def full_key(self):
        if self.key_override:
            return f"{self._name}.{self.key.__name__}"
        else:
            return f"{self._name}.{self.key}"

    def __str__(self) -> str:
        if self.use_dict:
            return f"REF[{self.hxd}][DICT.{self.key}]"
        return f"REF[{self.hxd}][{self.full_key}]"

    def __repr__(self) -> str:
        return f"REF[{self.hxd}][{self.full_key}]"

    # Utilty Methods
    refset_get = refset_get
    refset_input = refset_input


class RefFan:
    """one path on every member of a collection: as a signal target, ``branches.dP`` is ``dP`` on
    each branch. Setting it sets every member. The members are those the collection holds when
    the problem is built; a change of membership builds the problem again."""

    __slots__ = ["comp", "key", "refs"]

    def __init__(self, comp, key, refs):
        self.comp = comp  # the collection
        self.key = key  # the path on each member
        self.refs = refs

    def value(self, *args, **kw) -> list:
        return [r.value() for r in self.refs]

    def set_value(self, val):
        for r in self.refs:
            r.set_value(val)

    def leaves(self):
        """the member Refs, through fans of fans (a collection of collections)"""
        for r in self.refs:
            if isinstance(r, RefFan):
                yield from r.leaves()
            else:
                yield r

    def __repr__(self) -> str:
        return f"REFFAN[{len(self.refs)}][{self.key}]"
