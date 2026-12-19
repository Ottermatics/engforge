"""Properties of a model: values computed from its state.

`system_property` makes a method a value of its object, read like an attribute and computed from
the object's fields and the components it holds:

- by default it is computed at every read and recorded in every row (its return annotation is
  int, float or str);
- ``cache=True`` keeps the value until a field of its object, or of what the object holds, is
  assigned (outside every problem, until any write); a list or an array changed in place is no
  write. Only a component or a system keeps one;
- ``save=False`` takes any value and keeps it out of rows and of the class's table.

A value computed once per object is a ``functools.cached_property``.
"""

import copy
import os
import sys
from engforge.logging import LoggingMixin

#: ``ENGFORGE_CACHE_AUDIT=1``: every cache hit also recomputes and compares (engforge.audit)
CACHE_AUDIT = os.environ.get("ENGFORGE_CACHE_AUDIT", "").strip().lower() in ("1", "true", "yes", "on")


class PropertyLog(LoggingMixin):
    pass


log = PropertyLog()

_basic_valild_types = (int, str, float)  # check for return_type


def _as_paths(value):
    """stated reads or writes (``reads=``, ``writes=``) as a tuple of paths: a comma string or an
    iterable of strings; None when nothing is stated"""
    if value is None:
        return None
    given_as_text = isinstance(value, str)
    items = value.split(",") if given_as_text else list(value)
    out = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"reads= and writes= take paths (strings), got {item!r}")
        if item.strip():
            out.append(item.strip())
        elif not given_as_text:  # (a comma string may end in a comma; a listed path is meant)
            raise ValueError(f"reads= and writes= take paths: {item!r} names nothing")
    return tuple(out)


def _units(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"units= takes a unit string such as 'm/s', got {value!r}")
    return value.strip()


class engforge_prop:
    """
    an interface for extension and identification and class return support

    Use as follows:
        @engforge_prop
        def our_custom_function(self) -> return_type:
            pass
    """

    valid_types = _basic_valild_types
    must_return = False
    #: the paths the getter reads, as stated (``reads=``); evidence for the problem map
    reads = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # a property type made while a run is observed has its reads marked too
        observation = sys.modules.get("engforge.observation")
        if observation is not None:
            observation.class_made(cls)

    def __init__(self, fget=None, fset=None, fdel=None, *args, **kwargs):
        """call with the function you want to wrap in a decorator"""
        self.fget = fget
        if fget:
            self.gname = fget.__name__
            self.get_func_return(fget)
        self.fset = fset
        self.fdel = fdel

    def __call__(self, fget=None, fset=None, fdel=None, doc=None, *args, **kwargs):
        """this will be called when input is provided before property is set"""
        if fget and self.fget is None:
            self.gname = fget.__name__
            self.get_func_return(fget)
            self.fget = fget

        if self.fset is None:
            self.fset = fset

        if self.fdel is None:
            self.fdel = fdel

        return self

    def get_func_return(self, func):
        """ensures that the function has a return annotation, and that return annotation is in valid sort types"""
        anno = func.__annotations__
        typ = anno.get("return", None)
        if not typ in self.valid_types and self.must_return:
            raise Exception(
                f"system_property input: function {func.__name__} must have valid return annotation of type: {(int,str,float)}"
            )
        else:
            self.return_type = typ

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self  # class support
        if self.fget is None:
            raise AttributeError("unreadable attribute")
        return self.fget(obj)

    def __set__(self, obj, value):
        if self.fset is None:
            raise AttributeError("can't set attribute")
        self.fset(obj, value)

    def __delete__(self, obj):
        if self.fdel is None:
            raise AttributeError("can't delete attribute")
        self.fdel(obj)

    def _carry_reads(self, other):
        other.reads = self.reads
        return other

    def getter(self, fget):
        return self._carry_reads(type(self)(fget, self.fset, self.fdel, self.__doc__))

    def setter(self, fset):
        return self._carry_reads(type(self)(self.fget, fset, self.fdel, self.__doc__))

    def deleter(self, fdel):
        return self._carry_reads(type(self)(self.fget, self.fset, fdel, self.__doc__))


_the_graph = None


def _graph():
    """the problem graph (resolved on first use: engforge.problem_graph imports this module's users)"""
    global _the_graph
    if _the_graph is None:
        from engforge.problem_graph import graph as _the_graph
    return _the_graph


_NOT_KEPT = object()  # (a cached value not kept on the object yet)
#: the cache audit (engforge.audit): called at every hit with (property, object, the value kept)
_audit_hit = None


def _followed(prop, obj):
    """a value is kept only on a component or a system: the writes to anything else are not seen"""
    from engforge.tabulation import TabulationMixin

    if not isinstance(obj, TabulationMixin):
        name = type(obj).__name__
        raise TypeError(
            f"{name}.{prop.gname}: cache=True keeps a value until something its object reaches is "
            f"written, and the writes to a {name} are not followed (it is no component or system)"
        )


class system_property(engforge_prop):
    """a value of a component or system, computed from its state: ``@system_property`` on a method.

    - ``cache=False`` (default): computed at every read. ``cache=True``: kept on the object (a
      component or a system) until a field of it, or of what it holds, is assigned (outside every
      problem, until any write anywhere); a list or an array changed in place is no write.
    - ``save=True`` (default): recorded in every row, so its return annotation is int, float or
      str. ``save=False``: any value, kept out of rows and of the class's table.
    - ``units=``: the unit of the value; ``reads=``: the paths the getter reads, stated for the
      problem map; ``label=`` and ``desc=``: its label and description.

    The keywords are given by name: ``@system_property(cache=True)``."""

    desc = ""
    label = None
    return_type = None
    must_return = True
    #: the unit of the value (``units="Pa"``), evidence for the problem map and unit checks
    units = None
    cache = False
    save = True

    def __init__(
        self,
        fget=None,
        fset=None,
        fdel=None,
        doc=None,
        *,
        desc=None,
        label=None,
        units=None,
        reads=None,
        cache=False,
        save=True,
    ):
        """the decorator, bare (``@system_property``) or with its keywords
        (``@system_property(cache=True, units="Pa")``). ``dim=`` is a deferred seam (design §9)."""
        self.units = _units(units)
        self.reads = _as_paths(reads)
        self.cache = bool(cache)
        self.save = bool(save)
        self.fget = None
        if fget:
            self._take(fget)

        self.fset = fset
        self.fdel = fdel
        if doc is not None:
            self.__doc__ = doc

        if desc is not None:
            self.desc = desc

        if label is not None:
            self.label = label
        elif fget is not None:
            self.label = fget.__name__.lower()

    def _take(self, fget):
        """`fget` is the getter: named after it, its value kept (``cache=True``) under its name"""
        self.get_func_return(fget)
        self.fget = fget
        self.gname = fget.__name__
        self.private_var = f"_{self.gname}"  # the value kept on the object (cache=True)
        self.token_var = f"_{self.gname}_tok"  # and what it is current for

    def __call__(self, fget=None, fset=None, fdel=None, doc=None):
        """this will be called when input is provided before property is set"""
        if fget and self.fget is None:
            self._take(fget)
        if self.fset is None:
            self.fset = fset
        if self.fdel is None:
            self.fdel = fdel

        if doc is not None:
            self.__doc__ = doc

        if self.label is None and fget is not None:
            self.label = fget.__name__.lower()

        return self

    def get_func_return(self, func):
        """a value recorded in rows is a number or text: its return annotation says which"""
        typ = func.__annotations__.get("return", None)
        if self.save and typ not in (int, str, float):
            raise Exception(
                f"system_property input: function {func.__name__} must have valid return annotation "
                f"of type: {(int, str, float)} (save=False takes any value)"
            )
        self.return_type = typ

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self  # class support
        if self.fget is None:
            raise AttributeError("unreadable attribute")
        if not self.cache:
            return self.fget(obj)
        d = obj.__dict__  # (a hit reads the value and its token where they are kept)
        val = d.get(self.private_var, _NOT_KEPT)
        if val is not _NOT_KEPT and d.get(self.token_var) == _graph().version(obj):
            if _audit_hit is not None:
                _audit_hit(self, obj, val)
            return val
        return self.set_cache(obj)

    def set_cache(self, obj):
        """compute the value and keep it on `obj` with what it is current for"""
        if self.private_var not in obj.__dict__:  # (the first value kept on this object)
            _followed(self, obj)
        val = self.fget(obj)
        d = obj.__dict__
        d[self.private_var] = val
        # the token is taken AFTER the getter ran: what the getter itself writes is absorbed into
        # the value rather than making it stale at once
        d[self.token_var] = _graph().version(obj)
        return val

    def __set__(self, obj, value):
        if self.fset is None:
            raise AttributeError("can't set attribute")
        self.fset(obj, value)

    def __delete__(self, obj):
        if self.fdel is None:
            raise AttributeError("can't delete attribute")
        self.fdel(obj)

    def getter(self, fget):
        other = copy.copy(self)  # (every keyword carried, a subclass's own too)
        other.fget = None
        other._take(fget)
        return other

    def setter(self, fset):
        other = copy.copy(self)
        other.fset = fset
        return other

    def deleter(self, fdel):
        other = copy.copy(self)
        other.fdel = fdel
        return other


if CACHE_AUDIT:  # (after the property: engforge.audit hooks its hits)
    from engforge.audit import audit as _audit

    _audit(True)
