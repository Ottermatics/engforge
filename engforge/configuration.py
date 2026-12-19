import attr, attrs

from engforge.engforge_attributes import AttributedBaseMixin
from engforge.logging import LoggingMixin, log, change_all_log_levels
from engforge.properties import *
from engforge.env_var import EnvVariable
from engforge.problem_graph import graph
import randomname
import datetime
import copy
import operator
import weakref


# make a module logger
class ConfigLog(LoggingMixin):
    pass


log = ConfigLog()

conv_nms = lambda v: v.split(",") if isinstance(v, str) else v
NAME_ADJ = EnvVariable(
    "FORGE_NAME_ADJ",
    default=(
        "geometry",
        "size",
        "algorithms",
        "complexity",
        "colors",
        "materials",
    ),
    type_conv=conv_nms,
)
NAME_NOUN = EnvVariable(
    "FORGE_NAME_NOUN",
    default=(
        "chemistry",
        "astronomy",
        "linear_algebra",
        "geometry",
        "coding",
        "corporate_job",
        "design",
        "car_parts",
        "machine_learning",
        "physics_units",
    ),
    type_conv=conv_nms,
)
FORGE_DEBUG = EnvVariable(
    "FORGE_LOG_LEVEL",
    default=20,
    type_conv=int,
)


def name_generator(instance):
    """a name generator for the instance"""
    base = str(instance.__class__.__name__).lower() + "-"
    if instance.__class__._use_random_name:
        out = base + randomname.get_name(adj=NAME_ADJ.secret, noun=NAME_NOUN.secret)
    else:
        out = base
    log.debug(f"generated name: {out}")
    return out


PROTECTED_NAMES = [
    "solver",
    "dataframe",
    "time",
    "run_id",
    "converged",
]


def run_pre_compile(acls):
    """run each distinct pre_compile hook in the class MRO once, subclass-first.

    Every mixin's pre_compile is a class-compile step; a plain `acls.pre_compile()`
    would run only the first in the MRO. Deduped by function identity.
    """
    seen = set()
    for klass in acls.__mro__:
        fn = klass.__dict__.get("pre_compile", None)
        if fn is None:
            continue
        func = getattr(fn, "__func__", fn)
        if func in seen:
            continue
        seen.add(func)
        func(acls)


# Wraps Configuration with a decorator, similar to @attrs.define(**options)
def forge(cls=None, **kwargs):
    """Wrap all Configurations with this decorator with the following behavior
    1) we use the callback when any property changes
    2) repr is default
    3) hash is by object identity"""

    # Define defaults and handle conflicts
    dflts = dict(repr=False, eq=False, slots=False, kw_only=True, hash=False)
    for k, v in kwargs.items():
        if k in dflts:
            dflts.pop(k)

    if cls is not None:
        # we can't import system here since cls might be system, so look for any system subclasses
        if "System" in [c.__name__ for c in cls.mro()]:
            log.info(f"Configuring System: {cls.__name__}")
            acls = attr.s(
                cls,
                on_setattr=property_changed,
                field_transformer=signals_slots_handler,
                **dflts,
                **kwargs,
            )

            # must be here since can't inspect till after fields corrected
            run_pre_compile(acls)  # custom class compiler (ALL mro hooks)
            acls.validate_class()
            if acls.__name__ != "Configuration":  # prevent configuration lookup
                acls.compile_classes()  # compile subclasses
            graph.register(acls)  # its declarations are verified lazily, by the problem graph
            return acls

        # Component/Config Flow
        log.msg(f"Configuring: {cls.__name__}")
        acls = attr.s(
            cls,
            on_setattr=property_changed,
            field_transformer=comp_transform,
            **dflts,
            **kwargs,
        )
        if FORGE_DEBUG.in_env:
            change_all_log_levels(inst=acls, new_log_level=FORGE_DEBUG.secret)
        # must be here since can't inspect till after fields corrected
        run_pre_compile(acls)  # custom class compiler (ALL mro hooks)
        acls.validate_class()
        if acls.__name__ != "Configuration":  # prevent configuration lookup
            acls.compile_classes()  # compile subclasses
        graph.register(acls)  # its declarations are verified lazily, by the problem graph
        return acls

    else:

        def f(cls, *args):
            return forge(cls, **kwargs)

        f.__name__ == "forge_wrapper"

        return f


def meta(title, desc=None, **kwargs):
    """a convienience wrapper to add metadata to attr.ib
    :param title: a title that gets formatted for column headers
    :param desc: a description of the property"""
    out = {
        "label": title.replace(".", "_").replace("-", "_").title(),
        "desc": None,
        **kwargs,
    }
    return out


# Change tracking: one sink for every change to a forge object. The problem graph routes it to the
# open problems the object is part of (engforge.problem_graph.graph); each problem owns its change
# logs, its scope and its stamps.
_MISSING = object()
_SCALARS = (int, float, str)
#: a run is observed (graph.observe() keeps it in step with graph.observing): the write hook's one
#: test while it is off, a module name rather than an attribute of the graph
_observing = False
# resolved on first use: these modules import this one
_TabulationMixin = None


def _late_imports():
    global _TabulationMixin
    from engforge.tabulation import TabulationMixin

    _TabulationMixin = TabulationMixin
    return TabulationMixin


class ChangeLog(dict):
    """the first old value of every field changed while it is open: ``{(uid, name): (obj, name,
    old)}``. It belongs to a problem (`problem`) and answers for its scope (`tree`: uid -> object,
    growing while the problem is open). `seq` orders the open logs of every problem: logs open and
    close nested in time."""

    __slots__ = ("tree", "problem", "seq")

    def __init__(self, problem):
        super().__init__()
        self.problem = problem
        self.tree = problem._scope
        self.seq = next(graph._log_order)


def property_changed(instance, variable, value):
    """attrs on_setattr hook, the one place a field write is seen. An unchanged value returns at
    once; a change goes to `record_change`. While observation is on (`graph.observe()`) the write is
    recorded against the running code — same-value writes included, which `record_change` never
    sees. Behaviour is identical when observation is off (one bool check)."""
    if not isinstance(instance, _TabulationMixin or _late_imports()):
        return value

    name = variable.name
    cur = instance.__dict__.get(name, _MISSING)
    if cur is _MISSING:
        cur = getattr(instance, name, _MISSING)  # a slotted class keeps its fields off __dict__
    if isinstance(value, _SCALARS):
        try:
            if value == cur or (value != value and cur != cur):  # unchanged; NaN to NaN too
                if _observing:
                    graph.observe_write(instance, name, False)
                return value
        except (ValueError, TypeError):
            pass  # the field holds an array: not a scalar comparison
    elif value is cur and (value is None or isinstance(value, Configuration)):
        if _observing:  # the same component (or None) assigned again
            graph.observe_write(instance, name, False)
        return value

    if _observing:
        graph.observe_write(instance, name, True)
    record_change(instance, name, cur, value)
    return value


#: kept on a class, in its own __dict__: its plain fields (`plain_fields`)
_PLAIN = "_engforge_plain_fields"


def plain_fields(cls) -> frozenset:
    """the fields of a forge class that the engine writes itself (`engine_write`): attrs fields
    whose only on_setattr is the change hook (none of their own: no validator, no converter), kept
    in the instance's __dict__, that are no slot and decide no structure"""
    found = cls.__dict__.get(_PLAIN)
    if found is None:
        found = frozenset()
        if attrs.has(cls) and issubclass(cls, _TabulationMixin or _late_imports()):
            other = set(graph.schema(cls).slots) | set(getattr(cls, "_structural_fields", ()) or ())
            found = frozenset(
                a.name
                for a in attrs.fields(cls)
                if a.on_setattr is None and a.name not in other and _in_dict(cls, a.name)
            )
        try:
            setattr(cls, _PLAIN, found)
        except TypeError:  # (a built-in class)
            pass
    return found


def _in_dict(cls, name) -> bool:
    """the field is kept in the instance's __dict__: no data descriptor of the class (a slot of a
    slotted class, a property) stands in its place; a tripwire armed on it (or on a base class)
    keeps it there"""
    found = getattr(cls, name, None)
    return found is None or isinstance(found, _Tripwire) or not hasattr(type(found), "__set__")


def engine_write(instance, name, value):
    """a write the engine makes -- an unknown scattered, a field copied by a signal, a value put
    back -- to a plain field (`plain_fields`): what attrs' __setattr__ and the change hook do,
    without their dispatch. While observing it goes through setattr, so the write is recorded
    against the code running."""
    if _observing:
        setattr(instance, name, value)
        return
    d = instance.__dict__
    cur = d.get(name, _MISSING)
    if cur is _MISSING:
        cur = getattr(instance, name, _MISSING)
    if isinstance(value, _SCALARS):
        try:
            if value == cur or (value != value and cur != cur):  # unchanged; NaN to NaN too
                return
        except (ValueError, TypeError):
            pass  # the field holds an array: not a scalar comparison
        else:
            if isinstance(cur, _SCALARS) and log.log_level > 6:
                # one plain value for another: no structure moves (a plain field is no slot and
                # decides none), so the write goes to the problems holding the object at once
                graph.written(instance, name, cur)
                d[name] = value
                return
    elif value is cur and (value is None or isinstance(value, Configuration)):
        return
    record_change(instance, name, cur, value)
    d[name] = value


# The tripwire: a field a reverting child wrote an input to, that the answer of the problem around
# it reads (by the problem map: a read it follows, or one it assumes), stands armed from the child's
# put-back to the end of the step (problem_context: Problem._prepare_watch,
# ProblemExec._watch_after). Read while that problem reads its answer (its objective, equations and
# limits: `answering`), it stops the run, unless the problem wrote the field itself since: its own
# open logs hold it (the step's own writes, and a kept child's, are handed to them; a reverting
# child's are put back). A write of the value the field already holds is no write (nothing is
# logged): it does not make the value the problem's own, and the run stops (the ways out stand:
# revert=False on the child, or read its value by name).
_ABSENT = object()
_wires = {}  # (class, field name) -> the _Tripwire standing in the class for the field
_answering = None  # the problem (its context) reading its answer now


class _Tripwire:
    """a data descriptor that stands in a class for one of its fields while instances of it are
    armed: it reads and writes the instance's __dict__ as the field does, and raises on a read of
    an armed instance while the problem that armed it reads its answer, unless that problem wrote
    the field itself (its open logs hold it)"""

    __slots__ = ("name", "armed", "had")

    def __init__(self, name, had):
        self.name, self.had = name, had
        self.armed = {}  # (id(instance), id(problem)) -> (instance, the problem that armed it, what stops)

    def __get__(self, inst, owner=None):
        if inst is None:
            return self
        if _answering is not None:
            found = self.armed.get((id(inst), id(_answering)))
            if found is not None and found[0] is inst and found[1] is _answering:
                key = (inst.__dict__.get("_uid"), self.name)
                if not any(key in log for log in (_answering._logs or ())):
                    from engforge.problem_context import IllegalArgument

                    raise IllegalArgument(found[2])
                unread = getattr(_answering, "_armed_keys", None)
                if unread:
                    unread.discard(key)  # (read, and the problem's own: nothing to warn of)
        try:
            return inst.__dict__[self.name]
        except KeyError:
            raise AttributeError(self.name) from None

    def __set__(self, inst, value):
        inst.__dict__[self.name] = value


def arm(obj, name, owner, message) -> bool:
    """arm the field `name` of `obj` for the problem `owner`, to stop with `message` if read while
    it reads its answer and not written by it since; False where a slot or a property holds the
    field (not armed)"""
    cls = type(obj)
    wire = _wires.get((cls, name))
    if wire is None:
        had = cls.__dict__.get(name, _ABSENT)
        if had is not _ABSENT and hasattr(type(had), "__set__"):
            return False
        if not _in_dict(cls, name):
            return False
        wire = _wires[(cls, name)] = _Tripwire(name, had)
        setattr(cls, name, wire)
    wire.armed[(id(obj), id(owner))] = (obj, owner, message)
    return True


def disarm(owner):
    """let go of what the problem `owner` armed; a class keeps no tripwire with nothing armed"""
    for key, wire in list(_wires.items()):
        for k in [k for k, v in wire.armed.items() if v[1] is owner]:
            del wire.armed[k]
        if not wire.armed:
            del _wires[key]
            cls, name = key
            if wire.had is _ABSENT:
                delattr(cls, name)
            else:
                setattr(cls, name, wire.had)


def answering(problem):
    """the problem (its context) that reads its answer from now on, or None; returns the one before"""
    global _answering
    was, _answering = _answering, problem
    return was


def record_change(instance, name, cur, value=_MISSING):
    """the single sink for a change of `instance.name` from `cur` to `value`: a change of what it
    holds is a structure event, the old value is logged by the innermost open problem `instance`
    is part of, and the write is routed to every open problem it is part of"""
    if log.log_level <= 6:
        log.debug(f"changed {instance}.{name}: {cur!r} -> {value!r}")

    if isinstance(value, Configuration) or isinstance(cur, Configuration):
        # a slot write: the hook runs before the value is stored, so the graph is told what comes in
        structure_changed(instance, name, value if isinstance(value, Configuration) else None)
    elif name in instance._structural_fields:
        structure_changed(instance)

    if cur is not _MISSING:
        graph.written(instance, name, cur)  # logged by the innermost problem, stamped by every one
    else:
        graph.written(instance, name)


def _log_for(instance, name):
    """the change log that keeps the value `instance.name` goes back to: the innermost open log of
    the innermost open problem `instance` is part of, while it has none for it yet; else None"""
    if graph.restoring or not graph.membership:
        return None
    u = instance.__dict__.get("_uid")
    probs = graph.membership.get(u) if u is not None else None
    if probs:
        logs = probs[-1]._logs
        if logs and (u, name) not in logs[-1]:
            return logs[-1]
    return None


def log_old(instance, name, cur):
    """keep `cur` as the value `instance.name` goes back to, in the innermost open problem
    `instance` is part of (the first old value is the one to go back to). Logging only: a change
    that is not a model input (a system's last problem, which holds its results) is not routed."""
    log = _log_for(instance, name)
    if log is not None:
        log[(instance.__dict__["_uid"], name)] = (instance, name, cur)


def logs_old(instance, name) -> bool:
    """a change of `instance.name` now would have its old value kept (`log_old`): an old value that
    is costly to make is made only then"""
    return _log_for(instance, name) is not None


def structure_changed(holder, slot=None, new=None, members=None):
    """what `holder` holds changed (a slot's component, a collection's members, its active item;
    `slot` and `new` for a slot write not made yet; `members`, the ``(added, removed)`` members of
    a collection's change when it says): the graph moves its edges, and every open problem
    `holder` is part of grows with what it reaches"""
    graph.restructured(holder, slot, new, members)


# Change logs: a problem opens them, and puts back or hands on what they hold when they close.
def scope_open(problem) -> ChangeLog:
    """start a change log of the open problem `problem`: from now on the first old value of every
    field written on an object of its scope is kept in it"""
    entries = ChangeLog(problem)
    problem._logs.append(entries)
    return entries


def _later(problem) -> list:
    """the open problems opened after `problem` (left open inside it)"""
    ops = graph.open_problems
    at = next((i for i, q in enumerate(ops) if q is problem), None)
    return ops[at + 1 :] if at is not None else []


_SEQ = operator.attrgetter("seq")


def _open_logs() -> list:
    """every open change log of every open problem, in the order they opened"""
    logs = [s for q in graph.open_problems if q._logs for s in q._logs]
    logs.sort(key=_SEQ)
    return logs


def _is_open(entries) -> bool:
    logs = entries.problem._logs
    return logs is not None and any(s is entries for s in logs)


def _put_back(todo, logged: bool):
    """write the old values of `todo` back, newest first. A write that raises does not stop the rest.
    Refused writes are tried again after the others (a validator that compares two fields can refuse
    one until the other is back); the first error still standing is raised at the end."""
    error = None
    was = graph.restoring
    graph.restoring = was or not logged
    # observed, a put-back is marked: written as ordinary writes (`logged`) it is still no write of
    # the model, and is not recorded
    mark = graph.push_mark("revert", None) if graph.observing else None
    try:
        pending = todo[::-1]
        while pending:
            refused, error = [], None
            for entry in pending:
                try:
                    obj, name, old = entry
                    if name in plain_fields(type(obj)):
                        engine_write(obj, name, old)
                    else:
                        setattr(obj, name, old)
                except Exception as e:
                    refused.append(entry)
                    error = error or e
            if len(refused) == len(pending):
                break
            pending = refused
    finally:
        graph.restoring = was
        if mark is not None:
            graph.pop_mark(mark)
    if error is not None:
        raise error


def scope_restore(entries):
    """put back every value the log holds, newest first, and empty it"""
    todo = list(entries.values())
    entries.clear()
    _put_back(todo, logged=False)


def scope_revert(entries):
    """put back everything changed since the log `entries` was opened. The logs stay open.

    When logs opened after it are still open, the old values are written back as ordinary writes, so
    each of those logs still knows the state it started from."""
    if not _is_open(entries):
        return
    since = [s for s in _open_logs() if s.seq >= entries.seq]
    if len(since) == 1:
        scope_restore(entries)
        return
    tree = entries.tree
    todo = {}
    for s in since:
        for key, entry in s.items():
            if key[0] in tree:
                todo.setdefault(key, entry)
    _put_back(list(todo.values()), logged=True)


def scope_drop_later(entries):
    """the logs opened after `entries` and left open belong to problems abandoned inside it (they
    never closed): put back what they changed, newest first, as for a problem that raised, and
    close them. Done before `entries` is put back or handed on, so its own old values win."""
    # (each problem's logs are in the order they opened: its last is its newest)
    if not any(q._logs and q._logs[-1].seq > entries.seq for q in graph.open_problems):
        return
    if not _is_open(entries):
        return
    later = [s for s in _open_logs() if s.seq > entries.seq]
    # the first problem opened after `entries` (every log of it is later): it and those after it close
    gone = next((q for q in graph.open_problems if q._logs and q._logs[0].seq > entries.seq), None)
    for q in graph.open_problems:
        if q._logs:
            q._logs[:] = [s for s in q._logs if s.seq <= entries.seq]
    error = None
    for s in reversed(later):
        try:
            scope_restore(s)
        except Exception as e:  # the rest are still put back
            error = error or e
    if gone is not None:
        # they stop being routed to as well: a write on their objects from now on (this problem's
        # own revert and refresh) is logged by the problems around them, not by a problem with no log
        graph.close(gone)
    if error is not None:
        raise error


def scope_close(entries, revert: bool = False):
    """end the log `entries`: put its values back (`revert`), or hand each to the nearest log opened
    before it that answers for its object (which keeps its own older value). Logs opened after it
    and left open are put back first (`scope_drop_later`)."""
    problem, seq = entries.problem, entries.seq
    logs = problem._logs
    if logs and logs[-1] is entries:
        # the usual close: its problem is open and no log opened after it is, so nothing is
        # dropped and it comes off the top of its problem's logs
        newest = held = False
        for q in graph.open_problems:
            held = held or q is problem
            ql = q._logs
            if ql and ql[-1].seq > seq:
                break
        else:
            newest = True
        if newest and held:
            logs.pop()
            if not entries:
                return  # (nothing to put back or hand down)
            if revert:
                scope_restore(entries)
            else:
                _hand_down(entries, _open_logs()[::-1])
            return
    if not _is_open(entries):
        return
    try:
        scope_drop_later(entries)
    finally:
        opened = _open_logs()
        for q in graph.open_problems:
            if q._logs:
                q._logs[:] = [s for s in q._logs if s.seq < entries.seq]
    if revert:
        scope_restore(entries)
        return
    _hand_down(entries, [s for s in reversed(opened) if s.seq < entries.seq])


def _hand_down(entries, below):
    """hand each first old value of the closed log `entries` to the nearest log of `below` (newest
    first) that answers for its object, which keeps its own older one"""
    for key, entry in entries.items():
        for log in below:
            if key[0] in log.tree:
                log.setdefault(key, entry)
                break


def _chain_change_hook(attribute):
    """a field with its own on_setattr replaces the class hook, so run the change hook after it"""
    own = attribute.on_setattr
    if own is None or own is attrs.setters.NO_OP or getattr(own, "_tracks_changes", False):
        return attribute
    piped = attrs.setters.pipe(own, property_changed)
    piped._tracks_changes = True
    return attribute.evolve(on_setattr=piped)


# Class Definition Wrapper Methods
def signals_slots_handler(
    cls, fields, slots=True, signals=True, solvers=True, sys=True
):
    """
    creates attributes as per the attrs.define field_transformer use case.

    Customize initalization with slots,signals,solvers and sys flags.
    """
    from engforge.problem_context import ProblemExec

    log.debug(f"transforming signals and slots for {cls.__name__}")

    # Fields
    for t in fields:
        if t.name in PROTECTED_NAMES:
            raise Exception(f"cannot use {t.name} as a field name, its protected")
        if t.name.startswith("_") and isinstance(
            cls.__dict__.get(t.name), attr._make._CountingAttr
        ):
            # an attrs.field() named _x is dropped below, leaving the field marker as the value
            raise TypeError(
                f"{cls.__name__}.{t.name}: forge drops fields whose name starts with '_'. "
                f"Name it without the underscore, or give it a plain default "
                f"(`{t.name}: {getattr(t.type, '__name__', t.type)} = None`) to keep a "
                f"private class attribute"
            )
        if t.type is None:
            log.warning(f"{cls.__name__}.{t.name} has no type")

    out = []
    field_names = set([o.name for o in fields])
    log.debug(f"fields: {field_names}")

    # Add Fields (no underscored fields)
    in_fields = {f.name: f for f in fields if not f.name.startswith("_")}
    if "name" in in_fields:
        name = in_fields.pop("name")
        out.append(name)

    else:
        log.warning(f"{cls.__name__} does not have a name!")
        name = attrs.Attribute(
            name="name",
            default=attrs.Factory(name_generator, True),
            validator=None,
            repr=True,
            cmp=None,
            eq=True,
            eq_key=None,
            order=True,
            order_key=None,
            hash=None,
            init=True,
            metadata=None,
            type=str,
            converter=None,
            kw_only=True,
            inherited=True,
            on_setattr=None,
            alias="name",
        )
        out.append(name)

    # Add Slots
    if slots:
        for slot_name, slot in cls.slots_attributes().items():
            at = slot.make_attribute(slot_name, cls)
            out.append(at)

    # Add Signals
    if signals:
        for signal_name, signal in cls.signals_attributes().items():
            at = signal.make_attribute(signal_name, cls)
            out.append(at)

    # Add SOLVERS
    if solvers:
        for solver_name, solver in cls.solvers_attributes().items():
            at = solver.make_attribute(solver_name, cls)
            out.append(at)

        # Add Time
        for solver_name, solver in cls.transients_attributes().items():
            # add from cls since not accessible from attrs
            at = solver.make_attribute(solver_name, cls)
            out.append(at)

    created_fields = set([o.name for o in out])

    # Merge Fields Checking if we are overriding an attribute with system_property
    # hack since TabulationMixin isn't available yet
    if "TabulationMixin" in str(cls.mro()):
        cls_properties = cls.system_properties_classdef(True)
    else:
        cls_properties = {}

    cls_dict = cls.__dict__.copy()
    cls.__anony_store = {}
    # print(f'tab found!! {cls_properties.keys()}')
    for k, o in in_fields.items():
        if k not in created_fields:
            if k in cls_properties and o.inherited:
                log.warning(
                    f"{cls.__name__} overriding inherited attr: {o.name} as a system property overriding it"
                )
            elif o.inherited and k in cls_dict:
                log.warning(
                    f"{cls.__name__} overriding inherited attr: {o.name} as {cls_dict[k]} in cls"
                )
                # FIXME: should we deepcopy?
                val = copy.copy(cls_dict[k])
                cls.__anony_store[k] = sscb = lambda: val
                out.append(o.evolve(default=attrs.Factory(sscb)))
            else:
                log.msg(f"{cls.__name__} adding attr: {o.name}")
                out.append(o)
        else:
            log.warning(
                f"{cls.__name__} skipping inherited attr: {o.name} as a custom type overriding it"
            )

    # every slot, inherited ones too, is set before the declarations: a declaration a subclass
    # adds through an inherited slot finds the component there when the object is built
    from engforge.attr_slots import Slot

    is_slot = lambda o: isinstance(o.type, type) and issubclass(o.type, Slot)
    out = out[:1] + [o for o in out[1:] if is_slot(o)] + [o for o in out[1:] if not is_slot(o)]
    return [_chain_change_hook(o) for o in out]


# alternate initalisers
comp_transform = lambda c, f: signals_slots_handler(
    c, f, slots=True, signals=True, solvers=True, sys=False
)


# TODO: Make A MetaClass for Configuration, and provide forge interface there. Problem with replaceing metaclass later, as in the case of a singleton.
@forge
class Configuration(AttributedBaseMixin):
    """Configuration is a pattern for storing attributes that might change frequently, and proivdes the core functionality for a host of different applications.

    Configuration is able to go through itself and its objects and map all included Configurations, just to a specific level.

    Common functionality includes an __on_init__ wrapper for attrs post-init method
    """

    _temp_vars = None

    _use_random_name: bool = True
    name: str = attr.ib(
        default=attrs.Factory(name_generator, True),
        validator=attr.validators.instance_of(str),
        kw_only=True,
    )

    _inherit_parent_attributres = True
    log_fmt = "[%(name)-24s]%(message)s"
    log_silo = True

    _created_datetime = None
    _subclass_init: bool = True

    # fields, other than slots, whose value decides which references exist
    _structural_fields = ()

    def mark_changed(self):
        """explicitly mark this component changed: the write is routed like a field's. Use after
        mutating non-attrs internal state (attrs field writes do this automatically via
        on_setattr)."""
        if _observing:
            graph.observe_write(self, None, True)  # an object-level write: no single field
        graph.written(self)

    # Our Special Init Methodology
    def __on_init__(self):
        """Override this when creating your special init functionality, you must use attrs for input variables, this is called after the object joins the problem graph. subclasses are always called after"""
        pass

    def __pre_init__(self):
        """Override this when creating your special init functionality, you must use attrs for input variables, this is called once the object is in the problem graph, before __on_init__"""
        pass

    def __attrs_post_init__(self):
        """This is called after __init__ by attr's functionality, we expose __oninit__ for you to use!"""
        self._log = None
        self._created_datetime = datetime.datetime.utcnow()
        graph.add(self)  # a node of the problem graph, with edges to what it was built holding

        # subclass instance instance init causes conflicts in structures ect
        self.__pre_init__()
        if self._subclass_init:
            try:
                for comp in self.__class__.mro():
                    if (
                        hasattr(comp, "__pre_init__")
                        and comp.__pre_init__ != Configuration.__pre_init__
                    ):
                        comp.__pre_init__(self)
            except Exception as e:
                self.error(e, f"error in __pre_init__ {e}")

        self.debug(f"created {self.identity}")

        # subclass instance instance init causes conflicts in structures
        self.__on_init__()
        runs = set((self.__class__.__on_init__,))  # keep track of unique functions
        if self._subclass_init:
            try:
                for comp in self.__class__.mro():
                    if (
                        hasattr(comp, "__on_init__")
                        and comp.__on_init__ != Configuration.__on_init__
                        and comp.__on_init__ not in runs
                    ):
                        comp.__on_init__(self)
                        runs.add(comp.__on_init__)

            except Exception as e:
                self.error(e, f"error in __on_init__")

    @classmethod
    def validate_class(cls):
        """A customizeable validator at the end of class creation in forge. A class that declares
        state-space states (``dynamic_state_vars``) without the state-space mixin is refused: its
        states would not be marched."""
        if getattr(cls, "_state_space", False):
            return
        states = getattr(cls, "dynamic_state_vars", None)
        declared = attrs.fields_dict(cls).get("dynamic_state_vars") if attrs.has(cls) else None
        if declared is not None:
            dflt = declared.default
            states = dflt.factory() if isinstance(dflt, attrs.Factory) else dflt
        if states:
            raise TypeError(
                f"{cls.__name__} declares the states {list(states)} (dynamic_state_vars): a "
                f"state-space model inherits engforge.dynamics.DynamicsMixin, as in "
                f"class {cls.__name__}(..., DynamicsMixin)"
            )

    @classmethod
    def pre_compile(cls):
        """an overrideable classmethod that executes when compiled, however will not execute as a subclass"""
        pass

    @classmethod
    def compile_classes(cls):
        """compiles all subclass functionality"""
        cls.cls_compile()
        for subcls in cls.parent_configurations_cls():
            if subcls.subcls_compile is not Configuration:
                log.debug(f"{cls.__name__} compiling {subcls.__name__}")
            subcls.subcls_compile()

    @classmethod
    def cls_compile(cls):
        """compiles this class, override this to compile functionality for this class"""
        pass

    @classmethod
    def subcls_compile(cls):
        """reliably compiles this method even for subclasses, override this to compile functionality for subclass interfaces & mixins"""
        pass

    @classmethod
    def parent_configurations_cls(cls) -> list:
        """returns all subclasses that are a Configuration"""
        return [c for c in cls.mro() if issubclass(c, Configuration)]

    # Identity & location Methods
    @property
    def filename(self):
        """A nice to have, good to override"""
        fil = (
            self.identity.replace(" ", "_")
            .replace("-", "_")
            .replace(":", "")
            .replace("|", "_")
            .title()
        )
        filename = "".join(
            [c for c in fil if c.isalpha() or c.isdigit() or c == "_" or c == "-"]
        ).rstrip()
        return filename

    @property
    def displayname(self):
        dn = (
            self.identity.replace("_", " ")
            .replace("|", " ")
            .replace("-", " ")
            .replace("  ", " ")
            .title()
        )
        # dispname = "".join([c for c in dn if c.isalpha() or c.isdigit() or c=='_' or c=='-']).rstrip()
        return dn

    @property
    def identity(self):
        """A customizeable property that will be in the log by default"""
        if not self.name or self.name == "default":
            return self.classname.lower()
        if self.classname in self.name:
            return self.name.lower()
        return f"{self.classname}-{self.name}".lower()

    @property
    def classname(self):
        """Shorthand for the classname"""
        return str(type(self).__name__).lower()

    # Structural Orchestration Through Subclassing
    @classmethod
    def subclasses(cls, out=None):
        """return all subclasses of components, including their subclasses
        :param out: out is to pass when the middle of a recursive operation, do not use it!
        """

        # init the set by default
        if out is None:
            out = set()

        for cls in cls.__subclasses__():
            out.add(cls)
            cls.subclasses(out)

        return out
