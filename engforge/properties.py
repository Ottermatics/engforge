"""Properties of a model: values computed from its state.

`system_property` makes a method a value of its object, read like an attribute and computed from
the object's fields and the components it holds:

- by default it is computed at every read and recorded in every row (its return annotation is
  int, float or str);
- ``cache=True`` keeps the value until something it reads is written: a field its row reaches
  (`engforge.access`), which component a slot holds, which members a collection holds; one that
  reads the clock is computed again at another time. A list or an array changed in place is no
  write (``mark_changed()`` says so). The rule must follow the getter, or ``reads=`` states what it
  reads. Only a component or a system keeps one;
- ``save=False`` takes any value and keeps it out of rows.

A class's property table (`properties_of`) holds every property its objects have, each with its
``save`` flag; rows record the saved ones. A value computed once per object is a
``functools.cached_property``.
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

#: a getter's ``reads="*"``: it reads anything
ANYTHING = ("*",)


def _as_paths(value, anything=False):
    """stated reads or writes (``reads=``, ``writes=``) as a tuple of paths: a comma string or an
    iterable of strings; None when nothing is stated. `anything`: ``"*"`` alone may stand for every
    path (`ANYTHING`: a getter's reads)"""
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
    out = tuple(out)
    if any("*" in path for path in out) and not (anything and out == ANYTHING):
        raise ValueError(
            f'reads= and writes= take paths, got {value!r}: "*" is no pattern in them. reads="*", alone and '
            f"on a getter (@system_property), says that it reads anything"
        )
    return out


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
    #: the paths the getter reads, as stated (``reads=``): its row (engforge.access)
    reads = None
    #: what a subclass's own ``__get__`` reads of the object besides its getter's reads: paths, added
    #: to the row (``()``: nothing more). A subclass with a ``__get__`` that does not say is not
    #: followed (engforge.access)
    also_reads = ()
    #: recorded in rows (a `system_property` is, unless ``save=False``)
    save = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # a property type made while mapping has its reads counted too
        access = sys.modules.get("engforge.access")
        if access is not None:
            access.class_made(cls)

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


#: kept on a class, in its own __dict__: its property table (`properties_of`)
_TABLE = "_engforge_properties"


def properties_of(cls, recache=False) -> dict:
    """the class's property table: ``{name: engforge_prop}`` of every property an object of `cls`
    has, saved or not (each says with its ``save``), defined on the class or on any class it
    inherits from (a plain mixin too), as the class resolves the name. Made once and kept in the
    class's own __dict__ (a subclass makes its own); ``recache=True`` makes it again."""
    found = None if recache else cls.__dict__.get(_TABLE)
    if found is None:
        found, seen = {}, set()
        for klass in cls.__mro__:
            for name, value in vars(klass).items():
                if name not in seen:
                    seen.add(name)  # (the first class holding the name decides what it is)
                    if isinstance(value, engforge_prop):
                        found[name] = value
        try:
            setattr(cls, _TABLE, found)
        except TypeError:  # (a built-in class)
            pass
    return found


_the_graph = None


def _graph():
    """the problem graph (resolved on first use: engforge.problem.graph imports this module's users)"""
    global _the_graph
    if _the_graph is None:
        from engforge.problem.graph import graph as _the_graph
    return _the_graph


#: the cache audit (engforge.audit): called at every hit with (property, object, the value kept)
_audit_hit = None
#: (Refusal, addresses, reads_clock) of engforge.access, bound on the first cached value
_ACCESS = None


def _access():
    global _ACCESS
    from engforge.access import Refusal, kept_reads, reads_clock

    _ACCESS = (Refusal, kept_reads, reads_clock)
    return _ACCESS


_Tabulation = None


def _followed(prop, obj):
    """a value is kept only on a component or a system: the writes to anything else are not seen"""
    global _Tabulation
    if _Tabulation is None:
        from engforge.tabulation import TabulationMixin as _Tabulation

    if not isinstance(obj, _Tabulation):
        name = type(obj).__name__
        raise TypeError(
            f"{name}.{prop.gname}: cache=True keeps a value until something it reads is written, "
            f"and the writes to a {name} are not followed (it is no component or system)"
        )


class system_property(engforge_prop):
    """a value of a component or system, computed from its state: ``@system_property`` on a method.

    - ``cache=False`` (default): computed at every read. ``cache=True`` (on a component or a
      system): kept until something it reads is written: a field its row reads, the slot it reads
      a component through, or what a property it reads reads (`engforge.access`); a value that
      reads the clock is computed again at another time. A getter whose row the map cannot follow
      cannot be cached: its first read raises and asks for ``reads=``. One that reads anything
      (``reads="*"``) is kept until anything is written, on any object.
    - ``save=True`` (default): recorded in every row, so its return annotation is int, float or
      str. ``save=False``: any value, kept out of rows (a property of the class all the same:
      `properties_of`).
    - ``units=``: the unit of the value; ``reads=``: the paths the getter reads, stated: its row
      (`engforge.access`), or ``"*"``: it reads anything; ``label=`` and ``desc=``: its label and
      description.

    The keywords are given by name: ``@system_property(cache=True)``."""

    desc = ""
    label = None
    return_type = None
    must_return = True
    #: the unit of the value (``units="Pa"``), checked where a declaration couples it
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
        (``@system_property(cache=True, units="Pa")``)."""
        self.units = _units(units)
        self.reads = _as_paths(reads, anything=True)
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
        """`fget` is the getter: named after it"""
        self.get_func_return(fget)
        self.fget = fget
        self.gname = fget.__name__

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
        graph = _the_graph or _graph()
        kept = graph._kept.get(obj.__dict__.get("_uid"))
        if kept is not None:
            entry = kept.get(self.gname)
            if entry is not None and (entry[1] is None or entry[1] == graph.time(obj)):
                if _audit_hit is not None:
                    _audit_hit(self, obj, entry[0])
                return entry[0]
        return self.set_cache(obj)

    def set_cache(self, obj):
        """compute the value and keep it on the graph until an address its row reaches is written
        (with the time, where it reads the clock)"""
        Refusal, kept_reads, reads_clock = _ACCESS or _access()
        _followed(self, obj)
        graph = _the_graph or _graph()
        u = graph.uid(obj)
        if self.reads == ANYTHING:
            return self._kept_until_a_write(obj, graph, u)
        reads = kept_reads(obj, self.gname, u)
        if isinstance(reads, Refusal):
            raise TypeError(
                f"{type(obj).__name__}.{self.gname}: cache=True keeps a value until something it "
                f"reads is written, and the map cannot follow what it reads: {reads}"
            )
        val = self.fget(obj)
        time = graph.time(obj) if reads_clock(type(obj), self.gname) else None
        graph.keep(u, self.gname, val, time, reads)
        return val

    def _kept_until_a_write(self, obj, graph, u):
        """the value of a getter that reads anything: kept while nothing is written on any object, what
        each object holds stands and so does the clock"""
        kept, key = graph._kept.get(u), (self.gname, "*")
        entry = kept.get(key) if kept is not None else None
        if entry is not None and entry[1] == (graph.stamp, graph.structure, graph.time(obj)):
            if _audit_hit is not None:
                _audit_hit(self, obj, entry[0])
            return entry[0]
        val = self.fget(obj)
        graph._kept.setdefault(u, {})[key] = (val, (graph.stamp, graph.structure, graph.time(obj)))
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
