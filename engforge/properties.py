"""
Like typical python properties, normal functions are embelished with additional functionality.

`system_properties` is a core function that adds meta information to a normal python property to include its output in the results. It is the "y" in y=f(x).

`instance_cached` a property that stores its result on the instance the first time it is read

`solver_cached` a property that is recalculated any time there is an update to any attrs variable.
"""

import functools
import weakref
import os
import sys
from engforge.logging import LoggingMixin
from engforge.typing import TABLE_TYPES

IS_BUILD = os.environ.get("SPHINX_BUILD", "false").strip().lower() == "true"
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
        self.valild_types = (int, str, float)  # check for return_type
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


class cache_prop(engforge_prop):
    allow_set: bool = False  # keep this flag false to maintain current persistent value

    def __init__(self, *args, reads=None, **kwargs):
        self.allow_set = True
        self.valild_types = (int, str, float)  # check for return_type
        self.reads = _as_paths(reads)
        super().__init__(*args, **kwargs)

    def __set__(self, instance, value):
        if self.allow_set:
            self.set_cache(instance, reason="change", val=value)
        else:
            raise Exception(f"cannot set {self.gname}")

    def set_cache(self, instance, reason="update", val=None):
        raise NotImplementedError(
            "cache_prop must be subclassed and set_cache method defined"
        )


class system_property(engforge_prop):
    """
    this property notifies the system this is a property to be tabulated in the dataframe output.

    @system_property
    def function(...): < this uses __init__ to assign function

    @system_property(desc='really nice',label='funky function')
    def function(...):    < this uses __call__ to assign function

    When the underlying data has some random element, set stochastic=True and this will flag the component to always save data.

    Functions wrapped with table type must have an return annotion of (int,float,str)... ex def func() -> int:
    """

    desc = ""
    label = None
    stochastic = False
    get_func_return: type = None
    return_type = None
    must_return = True
    #: the unit of the value (``units="Pa"``), evidence for the problem map and unit checks
    units = None

    def __init__(
        self,
        fget=None,
        fset=None,
        fdel=None,
        doc=None,
        desc=None,
        label=None,
        stochastic=False,
        units=None,
        reads=None,
    ):
        """You can initalize just the functions, or precreate the object but with meta
        @system_property
        def function(...): < this uses __init__ to assign function

        @system_property(desc='really nice',label='funky function')
        def function(...):    < this uses __call__ to assign function

        ``units=`` is the unit of the value and ``reads=`` the paths the getter reads, both stated
        for the problem map and the unit checks. (``dim=`` is a deferred seam; see design §9.)
        """
        self.valild_types = (int, str, float)  # check for return_type
        self.units = _units(units)
        self.reads = _as_paths(reads)
        self.fget = fget
        if fget:
            self.gname = fget.__name__  # backs cached_* private_var
            self.get_func_return(fget)

        self.fset = fset
        self.fdel = fdel
        if doc is None and fget is not None:
            doc = fget.__doc__
        elif doc is not None:
            self.__doc__ = doc

        if desc is not None:
            self.desc = desc

        if label is not None:
            self.label = label
        elif fget is not None:
            self.label = fget.__name__.lower()

        # Set random flag
        self.stochastic = stochastic

    def __call__(self, fget=None, fset=None, fdel=None, doc=None):
        """this will be called when input is provided before property is set"""
        if fget and self.fget is None:
            self.gname = fget.__name__
            self.get_func_return(fget)
            self.fget = fget
        if self.fset is None:
            self.fset = fset
        if self.fdel is None:
            self.fdel = fdel

        if doc is None and fget is not None:
            doc = fget.__doc__
        elif doc is not None:
            self.__doc__ = doc

        if self.label is None and fget is not None:
            self.label = fget.__name__.lower()

        return self

    def get_func_return(self, func):
        """ensures that the function has a return annotation, and that return annotation is in valid sort types"""
        anno = func.__annotations__
        typ = anno.get("return", None)
        if not typ in (int, str, float):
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

    def _carry_meta(self, other):
        """copy declaration metadata onto a derived descriptor (getter/setter
        chains recreate positionally and would otherwise drop it)."""
        other.desc = self.desc
        other.label = self.label
        other.stochastic = self.stochastic
        other.units = self.units
        other.reads = self.reads
        return other

    def getter(self, fget):
        return self._carry_meta(type(self)(fget, self.fset, self.fdel, self.__doc__))

    def setter(self, fset):
        return self._carry_meta(type(self)(self.fget, fset, self.fdel, self.__doc__))

    def deleter(self, fdel):
        return self._carry_meta(type(self)(self.fget, self.fset, fdel, self.__doc__))


# aliases
sys_prop = system_property
system_prop = system_property


_the_graph = None


def _graph():
    """the problem graph (resolved on first use: engforge.problem_graph imports this module's users)"""
    global _the_graph
    if _the_graph is None:
        from engforge.problem_graph import graph as _the_graph
    return _the_graph


_NOT_KEPT = object()  # (a cached getter's value not kept on the instance)
#: kept on a class, in its own __dict__: the class keeps TabulationMixin's always_save_data
_PLAIN_SAVE = "_engforge_plain_save"


def _always_save(instance) -> bool:
    """`instance.always_save_data`: read straight off where the class keeps TabulationMixin's own
    (it answers `_always_save_data`) and the instance sets none, else read as it says"""
    cls = type(instance)
    plain = cls.__dict__.get(_PLAIN_SAVE)
    if plain is None:
        import inspect
        from engforge.tabulation import TabulationMixin

        own = TabulationMixin.__dict__.get("always_save_data")
        plain = inspect.getattr_static(cls, "always_save_data", None) is own
        setattr(cls, _PLAIN_SAVE, plain)
    if plain and "always_save_data" not in instance.__dict__:
        return instance._always_save_data
    return instance.always_save_data


class cached_system_property(system_property):
    """A system property that caches the result when nothing changes. Use for expensive functions since the checking adds some overhead"""

    gname: str

    def get_func_return(self, func):
        """ensures that the function has a return annotation, and that return annotation is in valid sort types"""
        anno = func.__annotations__
        typ = anno.get("return", None)
        if not typ in (int, str, float):
            raise Exception(
                f"system_property input: function {func.__name__} must have valid return annotation of type: {(int,str,float)}"
            )
        else:
            self.return_type = typ

    @functools.cached_property
    def private_var(self):  # (named once: a cache hit reads it on every access)
        return f"_{self.gname}"

    @functools.cached_property
    def token_var(self):
        return f"_{self.gname}_tok"

    def __get__(self, instance: "TabulationMixin", objtype=None):
        if instance is None:
            return self
        d = instance.__dict__  # (a hit reads the value and its token where they are kept)
        val = d.get(self.private_var, _NOT_KEPT)
        if val is _NOT_KEPT:
            if not hasattr(instance, self.private_var) and not IS_BUILD:
                from engforge.tabulation import TabulationMixin

                assert issubclass(
                    instance.__class__, TabulationMixin
                ), f"incorrect class: {instance.__class__.__name__}"
                return self.set_cache(instance, reason="set")
            val = getattr(instance, self.private_var)
        if d.get(self.token_var) != _graph().version(instance) or _always_save(instance):
            return self.set_cache(instance)
        return val

    def set_cache(self, instance, reason="update", val=None):
        if log.log_level < 5:
            log.msg(
                f"solver cache for {instance.identity}.{self.private_var}| {reason}"
            )
        if val is None:
            val = self.fget(instance)
        d = instance.__dict__
        d[self.private_var] = val
        # version AFTER fget: writes the getter itself makes are absorbed into
        # the cache rather than invalidating it forever
        d[self.token_var] = _graph().version(instance)
        return val


# aliases
cached_sys_prop = cached_system_property
cached_system_prop = cached_system_property


# TODO: install solver reset / declarative instance cache from graph events?
class solver_cached(cache_prop):
    """
    A property that updates a first time and then anytime time the input data changed, as signaled by attrs.on_setattr callback
    """

    @functools.cached_property
    def private_var(self):  # (named once: a cache hit reads it on every access)
        return f"_{self.gname}"

    @functools.cached_property
    def token_var(self):
        return f"_{self.gname}_tok"

    def __get__(self, instance: "TabulationMixin", objtype=None):
        if instance is None:
            return self  # class-level access returns the descriptor
        d = instance.__dict__  # (a hit reads the value and its token where they are kept)
        val = d.get(self.private_var, _NOT_KEPT)
        if val is _NOT_KEPT:
            if not hasattr(instance, self.private_var) and not IS_BUILD:
                from engforge.tabulation import TabulationMixin

                assert issubclass(
                    instance.__class__, TabulationMixin
                ), f"incorrect class: {instance.__class__.__name__}"
                return self.set_cache(instance, reason="set")
            val = getattr(instance, self.private_var)
        if d.get(self.token_var) != _graph().version(instance) or _always_save(instance):
            return self.set_cache(instance)
        return val

    def set_cache(self, instance, reason="update", val=None):
        if log.log_level < 5:
            log.debug(
                f"caching attr for {instance.identity}.{self.private_var}| {reason}"
            )
        if val is None:
            val = self.fget(instance)  # default!
        d = instance.__dict__
        d[self.private_var] = val
        # version AFTER fget: writes the getter itself makes are absorbed into
        # the cache rather than invalidating it forever
        d[self.token_var] = _graph().version(instance)
        return val


# TODO: install solver reset / declarative instance cache+
class instance_cached(cache_prop):
    """
    A property that caches a result to an instance the first call then returns that each successive call
    """

    @functools.cached_property
    def private_var(self):  # (named once: a cache hit reads it on every access)
        return f"_{self.gname}"

    def __get__(self, instance: "TabulationMixin", objtype=None):
        if instance is None:
            return self  # class-level access
        if not hasattr(instance, self.private_var):
            from engforge.tabulation import TabulationMixin

            if instance.__class__ is not None and not IS_BUILD:  # its an instance
                assert issubclass(
                    instance.__class__, TabulationMixin
                ), f"incorrect class: {instance.__class__.__name__}"
                return self.set_cache(instance, reason="set")
            else:
                return self.fget(instance)
        return getattr(instance, self.private_var)

    def set_cache(self, instance, reason="update", val=None):
        if log.log_level < 5:
            log.debug(
                f"caching instance for {instance.identity}.{self.private_var}| {reason}"
            )
        if val is None:
            val = self.fget(instance)  # default!
        setattr(instance, self.private_var, val)
        return val


if CACHE_AUDIT:  # (after the cached getters: engforge.audit swaps their read)
    from engforge.audit import audit as _audit

    _audit(True)


# #TODO: make a `solver_context` that exposes a ray python remote funciton with wait & other provisions... add to a call graph and optimize later
# NOTE: challenge to handle class/instance/functions with same code
# from engforge.properties import engforge_prop
# class solver_context(engforge_prop):
#
#     fget = None
#
#     def __init__(
#         self,
#         fget=None,
#         **kwargs,
#     ):
#         if fget:
#             self.fget = remote_func_ret(fget)
#         self.ray_kw = kwargs
#
#     def __call__(self, fget=None, fset=None, fdel=None, doc=None):
#         """this will be called when input is provided before property is set"""
#         if fget and self.fget is None:
#             self.fget = remote_func_ret(fget,**self.ray_kw)
#
#         return self
#
#     def __get__(self, obj, objtype=None):
#         if obj is None:
#             return self
#         if self.fget is None:
#             raise AttributeError("unreadable attribute")
#         return self.fget(obj)
#
#
# class remote_func_ret:
#     fget = None
#     remote_fget = None
#     def __init__(self,func=None,**kwargs):
#         self.ray_kwargs = kwargs
#         if func:
#             self.setup_func(func)
#
#     def setup_func(self,func):
#         self.fget = func
#         if self.ray_kwargs:
#             d = ray.remote(**self.ray_kwargs)
#             self.remote_fget = d(func)
#         else:
#             self.remote_fget = ray.remote(func)
#
#     def __call__(self,*args,**kwargs):
#         return self.fget(*args,**kwargs)
#
#     def remote(self,wait=False,getret=False,*args,**kwargs):
#         res = self.remote_fget.remote(*args,**kwargs)
#
#         if wait:
#             ray.wait([res])
#             return res
#         if getret:
#             return ray.get([res])
#         return res
#
#
# @solver_context
# def test_deck(a,b,c):
#     print(a,b,c)
#
#     return a * b * c
#
# @solver_context(num_cpus=2)
# def super_test(a,b,c):
#     print(a,b,c)
#
#     return a * b * c
#
#
# class nonactor:
#
#     def __init__(self,c):
#         self.c = c
#
#     @solver_context
#     def test_inst(self,a,b):
#         print(a,b)
#
#         return a * b  * self.c
#
#     @solver_context(num_cpus=2)
#     def inst_test(self,a,b):
#         print(a,b)
#
#         return a * b  * self.c
#
# print(test_deck)
# print(super_test)
# print(nonactor.test_inst)
# print(nonactor.inst_test)
#
# ac = nonactor(1)
# print(ac.test_inst)
# print(ac.inst_test)
