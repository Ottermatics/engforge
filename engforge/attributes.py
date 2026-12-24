"""Defines a customizeable attrs attribute that is handled in configuration,

on init an instance of `Instance` type for any ATTR_BASE subclass is created"""

import functools
import inspect

import attrs, uuid
from engforge.logging import LoggingMixin
from engforge.selection import own_tags


class ATTRLog(LoggingMixin):
    pass


log = ATTRLog()


class AttributeInstance:
    class_attr: "ATTR_BASE"
    system: "System"
    classname: str = "attribute"  # for ref compatability

    # __slots__ = ["system", "class_attr"]

    def __init__(self, class_attr: "CLASS_ATTR", system: "System", **kwargs) -> None:
        self.class_attr = class_attr
        self.system = system
        self.compile(**kwargs)

    def compile(self, **kwargs):
        # raise NotImplementedError("Override Me!")
        pass

    def as_ref_dict(self) -> dict:
        log.info(f"pass - as ref {self}")
        return None

    def get_alias(self, path):
        return path.split(".")[-1]

    def is_active(self, value=False) -> bool:
        if hasattr(self, "_active"):
            value = self._active
        elif hasattr(self.class_attr, "active"):
            value = self.class_attr.active
        return value

    @property
    def tags(self):
        return self.class_attr.tags


#: the attribute of an object that holds its instances of each kind of declaration with tags
_INSTANCES = {"Signal": "signals", "Solver": "solvers", "Integrator": "transients"}


def _refuse(message):
    from engforge.problem.graph import SchemaError  # (the problem package imports this module)

    raise SchemaError(message)


def takes_keywords(declare):
    """a declaration (`Solver.declare_var`, `Signal.define`, ...) takes the keywords its signature names:
    another one is refused where it is written, naming those it takes; ``tags=``, what a problem asks
    with, by ``tag=``"""
    parameters = inspect.signature(declare).parameters
    named = [f"{p.name}=" for p in parameters.values() if p.kind is p.KEYWORD_ONLY]

    @functools.wraps(declare)
    def checked(*args, **given):
        for key, value in given.items():
            if key in parameters:
                continue
            says = f"it takes no {key}= (its keywords: {', '.join(named)})"
            if key == "tags":
                says = f"tags= is what a problem asks with; a declaration carries tag={value!r}"
            raise TypeError(f"{declare.__qualname__}: {says}")
        return declare(*args, **given)

    return checked


def _is_setting(value) -> bool:
    """a value (a class among them) that declarations inherit, not a method"""
    if isinstance(value, (classmethod, staticmethod, property)):
        return False
    return isinstance(value, type) or not callable(value)


class DeclarationType(type):
    """the type of a declaration (what `Signal.define`, `Solver.declare_var`, `Slot.define`... return)
    and of the kind it is made from (`ATTR_BASE`, `Signal`, `Solver`, `Integrator`, `Slot`).

    A declaration is written in the class body that declares it. Once built it belongs to its class
    (`config_cls`): every object of the class reads it and a problem keeps what it read, so a write is
    refused (`SchemaError`) before it is made. A setting of a kind is refused too: every declaration
    made from it inherits it, the built ones too. A kind's methods are no settings."""

    def __setattr__(cls, name, value):
        cls._check_write(name, f"{name} = {value!r}", value)
        super().__setattr__(name, value)

    def __delattr__(cls, name):
        cls._check_write(name, f"del {name}")
        super().__delattr__(name)

    @property
    def _kind(cls):
        """the kind a declaration is made from (a kind has no name of its own); a kind: itself"""
        return next(base for base in cls.__mro__ if "name" not in vars(base))

    @property
    def _owner(cls):
        """the name of the class the declaration is built into, None before it is"""
        return getattr(vars(cls).get("config_cls"), "__name__", None)

    def _check_write(cls, name, what, *given):
        """refuse the write `what` of the attribute `name` (`given`: its value; nothing: deleted) of a
        built declaration, or of a setting of a kind. A name of Python's own (``__annotations__``, which a
        documentation build writes on the classes it reads) is neither"""
        if name.startswith("__") and name.endswith("__"):
            return
        kind, owner = cls._kind.__name__, cls._owner
        if owner is not None:
            fix = "Declare each variant in the class body and select one with tags= at the call"
            if kind not in _INSTANCES:
                fix = "Declare it so in the class body (a subclass may declare it again)"
            elif name == "active":
                flag = f"obj.{_INSTANCES[kind]}[{cls.name!r}]._active"
                fix = f"Set the flag of one object ({flag}), or select with tags= at the call"
            _refuse(
                f"{owner}.{cls.name}: this {kind} declaration is built into {owner} and is not written "
                f"after ({what}). {fix}."
            )
        if cls._kind is not cls:
            return  # (a class body writes what it declares, a run what it declares at its call)
        held = [vars(base)[name] for base in cls.__mro__ if name in vars(base)] or given
        if held and _is_setting(held[0]):
            _refuse(
                f"{kind}.{name}: every declaration made from {kind} inherits it, the built ones too, so it "
                f"is not written ({what}). Give it on the declaration itself, where it takes one (as "
                f"Solver.declare_var(..., on_missing='error') does)."
            )

    def _check_forge(cls, name, config_class):
        """refuse a declaration built already: one belongs to one class, under one name"""
        if cls._owner is not None:
            kind, into = cls._kind.__name__, config_class.__name__
            _refuse(
                f"{into}.{name}: this {kind} declaration is declared in {cls._owner} as {cls.name!r}; a "
                f"declaration belongs to one class, under one name. Declare it again in the body of {into} "
                f"(the same {kind} call)."
            )

    def _add_limit(cls, value, kind, tag, active):
        """a limit of what the declaration moves (``add_var_constraint``), beside those it has: a problem
        that takes several keeps within each"""
        assert cls._kind is not cls, f"a limit is added to a declaration, not to {cls.__name__}"
        if isinstance(value, bool) or not (isinstance(value, (int, float)) or callable(value)):
            raise TypeError(f"{cls.name}: a limit is a number or a function, got {value!r}")
        if kind not in ("min", "max"):
            raise ValueError(f"{cls.name}: a limit is a 'min' or a 'max', got {kind!r}")
        cls._check_bound(kind, value)
        cls.constraints.append({"type": kind, "value": value, "active": active, "tags": own_tags(tag)})

    def _check_bound(cls, kind, value):
        """refuse a bound given to a built declaration"""
        if cls._owner is not None:
            _refuse(
                f"{cls._owner}.{cls.name}: a bound of a built declaration is not added or changed ({kind} "
                f"{value!r} of {cls.var!r}). Declare it in the class body of {cls._owner}, after the "
                f"declaration ({cls.name}.add_var_constraint). A bound that changes is a function of the "
                f"system; one that some calls take has tag=."
            )


class ATTR_BASE(attrs.Attribute, metaclass=DeclarationType):
    """A base class that handles initalization in the attrs meta class scheme by ultimately createing an Instance"""

    name: str
    config_cls: "System"
    attr_prefix = "ATTR"
    instance_class: AttributeInstance = AttributeInstance  # Define me
    default_options = dict(
        # validator=ATTR_BASE.configure_instance,
        repr=False,
        cmp=None,
        hash=None,
        init=False,  # change this to allow for init input
        metadata=None,
        converter=None,
        kw_only=True,
        eq=None,
        order=None,
        on_setattr=None,
        inherited=False,
    )
    template_class = True

    active: bool
    #: what a problem asks for it by (``tag=``, `selection.own_tags`); none: it is in every problem
    tags: tuple = ()

    none_ok = False

    # Initialization
    @classmethod
    def configure_for_system(cls, name, config_class, **kwargs):
        """add the config class, and perform checks with `class_validate), once: a declaration belongs
        to one class, under one name (it is refused a second, `DeclarationType`)
        :returns: [optional] a dictionary of options to be used in the make_attribute method
        """
        cls._check_forge(name, config_class)
        log.debug(f"{cls.__name__} is being configured for {cls.attr_prefix}")
        # it is found where it is declared: ``Plant.inflow`` (by another process too)
        cls.__module__ = config_class.__module__
        cls.__qualname__ = f"{config_class.__qualname__}.{name}"
        cls.__name__ = name
        cls.name = name
        cls.config_cls = config_class

        return {}  # OVERWRITE ME "custom_options":False

    @classmethod
    def create_instance(cls, instance: "Configuration") -> AttributeInstance:
        """Create an instance of the instance_class"""
        if cls.instance_class is None:
            raise Exception(
                f"Instance Class Hasnt Been Defined For `{cls}.instance_class`"
            )
        if not hasattr(cls, "config_cls"):
            raise Exception(f"`config_cls` hasnt been defined for `{cls}`")

        cls.class_validate(instance=instance)
        return cls.instance_class(cls, instance)

    # Override Me:
    @classmethod
    def configure_instance(cls, instance, attribute, value):
        """validates the instance given attr's init routine"""
        pass

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """validates the declaration against the class of the object being built"""
        pass

    @classmethod
    def define_validate(cls, **kwargs):
        """A method to validate the kwargs passed to the define method"""
        pass

    # Interafce & Utility
    @classmethod
    def define(cls, **kwargs):
        """taking a component or system class as possible input valid input is later validated as an instance of that class or subclass"""
        assert (
            not cls.template_class
        ), f"{cls} is not template class and cannot defined anything, ie anything that has been created as a function of `define` cannot be defined"

        cls.define_validate(**kwargs)

        # Create A New Signals Class
        kw_pairs = [f"{k}_{v}" for k, v in kwargs.items()]
        new_name = f"{cls.attr_prefix}_{('_'.join(kw_pairs))}".replace(".", "_")
        # define the class dictionary
        new_dict = dict(name=new_name)
        new_slot = cls._setup_cls(new_name, new_dict, **kwargs)
        return new_slot

    @classmethod
    def _setup_cls(cls, name, new_dict, **kwargs):
        # randomize name for specifics reasons
        uid = str(uuid.uuid4())
        # base info
        name = name + "_" + uid.replace("-", "")[0:16]
        new_dict["uuid"] = uid
        new_dict["default_options"] = cls.default_options.copy()
        new_dict["template_class"] = False
        new_dict["name"] = name

        # create a new type of attribute
        new_slot = type(name, (cls,), new_dict)
        new_slot.default_options["default"] = new_slot.make_factory()
        new_slot.default_options["validator"] = new_slot.configure_instance
        log.debug(
            f"defined {name}|{new_slot} with {kwargs}| {new_slot.default_options}"
        )
        return new_slot

    @classmethod
    def make_factory(cls, **kwargs):
        # print(f"{cls} making factory with: {kwargs}")
        return attrs.Factory(cls.create_instance, takes_self=True)

    @classmethod
    def make_attribute(cls, name, comp_class, **kwargs):
        """makes an attrs.Attribute for the class"""
        cust_options = cls.configure_for_system(name, comp_class, **kwargs)
        # make copy for new instance
        opts = cls.default_options.copy()
        # update with custom kwargs
        if isinstance(cust_options, dict):
            opts.update(cust_options)
        # input has the final override
        opts.update(kwargs)
        # The core functionality
        opts.update(name=name, type=cls)

        # Handle the default and validator, if not overridden
        if "default" not in kwargs:
            opts["default"] = cls.make_factory()
        if "validator" not in kwargs:
            opts["validator"] = cls.configure_instance

        return attrs.Attribute(**opts)

    # Structural Orchestration Through Subclassing
    @classmethod
    def collect_cls(cls, system) -> dict:
        """collects all the attributes for a system"""
        if not isinstance(system, type):
            system = system.__class__
        return {k: at.type for k, at in system._get_init_attrs_data(cls).items()}

    @classmethod
    def collect_attr_inst(cls, system, handle_inst=True) -> dict:
        """collects all the attribute instances for a system"""
        cattr = cls.collect_cls(system)
        out = {}
        for k, v in cattr.items():
            inst = getattr(system, k)
            if (inst is None and getattr(cls.instance_class, "none_ok", False)) or (
                cls.instance_class is not None
                and not isinstance(inst, cls.instance_class)
            ):
                log.warning(
                    f"Attribute {k}|{inst} is not an instance of {cls.instance_class} in {system}"
                )
                continue

            if inst and handle_inst:
                inst = cls.handle_instance(inst)

            if inst is not None:
                out[k] = inst
        return out

    @staticmethod
    def unpack_atrs(d, pre="", conv=None):
        if not conv:
            conv = lambda v: v
        if isinstance(d, dict):
            for k, v in d.items():
                if not isinstance(v, dict):
                    yield k, pre, conv(v)
                elif v:
                    if pre and not pre.endswith("."):
                        ppre = pre + "."
                    ck = f"{ppre}{k}"
                    for kii, ki, vi in ATTR_BASE.unpack_atrs(v, ck):
                        yield kii, ki, conv(vi)
                else:
                    if pre and not pre.endswith("."):
                        ppre = pre + "."
                    ck = f"{ppre}{k}"
                    yield "", ck, v
        return d

    @classmethod
    def handle_instance(cls, canidate):
        """handles the instance, override as you wish"""
        # print('handle_instance',cls,canidate,cls.instance_class)

        if isinstance(canidate, cls.instance_class):
            o = canidate.as_ref_dict()
            return o
        return canidate  # live and let live

    @classmethod
    def subclasses(cls, out=None) -> list:
        """every kind of declaration made from this one, and from those, in the order they are defined
        :param out: out is to pass when the middle of a recursive operation, do not use it!
        """
        if out is None:
            out = []

        for cls in cls.__subclasses__():
            if not cls.template_class or cls in out:
                continue
            out.append(cls)
            cls.subclasses(out)

        return out
