import attr, attrs

from engforge.engforge_attributes import AttributedBaseMixin
from engforge.logging import LoggingMixin, change_all_log_levels
from engforge.env_var import EnvVariable
from engforge.problem.graph import graph
from engforge.properties import engforge_prop, properties_of
from engforge.selection import own_tags
import randomname
import copy
import operator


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


#: (adjective categories, noun categories) -> (adjectives, nouns): the word lists of random names,
#: read once for each choice of categories (`FORGE_NAME_ADJ`, `FORGE_NAME_NOUN`)
_WORDS = {}


def _random_name() -> str:
    """an adjective and a noun of the categories named (randomname's word lists and its random
    generator), joined by "-" """
    key = (tuple(NAME_ADJ.secret), tuple(NAME_NOUN.secret))
    words = _WORDS.get(key)
    if words is None:
        words = _WORDS[key] = tuple(
            randomname.util.get_groups_list(randomname.util.prefix(kind, categories))
            for kind, categories in zip(("a", "n"), key)
        )
    rng = randomname.util.rng
    return "-".join(_word(rng.choice(group)) for group in words)


def _word(item) -> str:
    return (item() if callable(item) else item).replace(" ", "-")


def name_generator(instance):
    """a name generator for the instance: its class's name, then a random adjective and noun where
    the class says (`_use_random_name`)"""
    base = str(instance.__class__.__name__).lower() + "-"
    out = base + _random_name() if instance.__class__._use_random_name else base
    log.debug(f"generated name: {out}")
    return out


PROTECTED_NAMES = [
    "solver",
    "time",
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


#: kept on a class, in its own __dict__: its init hooks (`init_hooks`)
_HOOKS = "_engforge_init_hooks"


def init_hooks(cls) -> tuple:
    """``(pre, on)``: each distinct ``__pre_init__`` and each distinct ``__on_init__`` the classes of
    `cls` define, base first (Configuration's own do nothing and are left out). Made once and kept
    in the class's own __dict__."""
    found = cls.__dict__.get(_HOOKS)
    if found is None:
        found = (_own_hooks(cls, "__pre_init__"), _own_hooks(cls, "__on_init__"))
        try:
            setattr(cls, _HOOKS, found)
        except TypeError:  # (a built-in class)
            pass
    return found


def _own_hooks(cls, name) -> tuple:
    seen, out = set(), []
    for klass in reversed(cls.__mro__):
        fn = klass.__dict__.get(name)
        if fn is None or klass is Configuration:
            continue
        func = getattr(fn, "__func__", fn)
        if func not in seen:
            seen.add(func)
            out.append(func)
    return tuple(out)


# Wraps Configuration with a decorator, similar to @attrs.define(**options)
def _refuse_reserved(cls):
    """a field or a slot named like an option of a verb is refused (`options.RESERVED`): given to a
    verb, the name would be the option. ``name`` is the object's identity, and stays"""
    from engforge.problem.options import IllegalArgument, RESERVED

    declared = set()  # (a signal, an unknown, an equation, an integrator: no input of a verb)
    for kind in ("signals_attributes", "solvers_attributes", "transients_attributes"):
        declared.update(getattr(cls, kind, dict)())
    taken = sorted(f.name for f in attrs.fields(cls) if f.name in RESERVED and f.name not in declared)
    if taken:
        raise IllegalArgument(
            f"{cls.__name__}: {', '.join(taken)} is the name of an option of a verb "
            f"(eval, solve, search, simulate), so no field or slot is named so: rename it"
        )


def _tag_text(tag) -> str:
    """the tags of an object (`Configuration.tag`) as text, each a plain name (`selection.own_tags`)"""
    return ",".join(own_tags(tag))


def _refuse_tag(cls, fields):
    """every component has a `tag` (`Configuration.tag`): a class gives its objects one by a plain value of
    that name; a field, a property or any other thing of its own by that name is refused (it would be lost,
    or leave its objects out of the problems of what holds them)"""
    if not any(a.name == "tag" for base in cls.__mro__[1:] for a in vars(base).get("__attrs_attrs__", ())):
        return  # (`Configuration` itself)
    given = vars(cls).get("tag")
    of_its_own = "tag" in vars(cls).get("__annotations__", ()) or any(
        field.name == "tag" and not field.inherited for field in fields
    )
    if of_its_own or not (given is None or isinstance(given, (str, list, tuple, set, frozenset))):
        raise TypeError(
            f"{cls.__name__}.tag: every component has a tag, by which a problem asks for it (tags=). Give the "
            f"objects of the class one by a plain value (tag = 'standby'), or this another name"
        )
    own_tags(given)


def _refuse_misplaced(cls):
    """a class is forged once, and what a base class writes is a field of `cls` only as a field of the
    base: a declaration (a slot, a signal, an unknown, an equation, an integrator) or a `field` written
    in a base that is not forged, and a plain value for a field of a class further up that the base
    does not have, would be lost, so it is refused where `cls` is defined. (Methods and properties are
    inherited as in any class.)"""
    from engforge.attributes import ATTR_BASE

    if "__attrs_attrs__" in vars(cls):
        raise TypeError(f"{cls.__name__} is forged already: a class is forged once")
    fields_of = lambda c: {a.name for a in vars(c).get("__attrs_attrs__", ())}
    bases = cls.__mro__[1:]
    for i, base in enumerate(bases):
        known = fields_of(base)
        above = set().union(*map(fields_of, bases[i + 1 :]))
        lost = [
            name
            for name, value in vars(base).items()
            if isinstance(value, attr._make._CountingAttr)
            or (not known and isinstance(value, type) and issubclass(value, ATTR_BASE))
            or (name in above and name not in known and not isinstance(value, engforge_prop))
        ]
        if lost:
            how = "@forge" if any(map(fields_of, base.__mro__[1:])) else f"@forge class {base.__name__}(Configuration)"
            raise TypeError(
                f"{cls.__name__}: its base {base.__name__} gives {', '.join(sorted(lost))} and has no such "
                f"field, so that would be no part of {cls.__name__}. Write it in {cls.__name__}, or as a "
                f"field or a declaration of {base.__name__}, forged ({how})"
            )


def _refuse_unforged(cls):
    """an object of a class that is not forged: the fields the class writes and the values it gives
    inherited ones would not be the object's, and a problem would see none of its fields"""
    raise TypeError(
        f"{cls.__name__} is not forged, so no object of it is made: its fields, and the values it gives "
        f"inherited ones, would not be used. Put @forge on it"
    )


def _name_declarations(cls):
    """the declarations of `cls` are its attributes, by their names (attrs takes a field's away)"""
    from engforge.attributes import ATTR_BASE

    for field in attr.fields(cls):
        made = field.type
        if isinstance(made, type) and issubclass(made, ATTR_BASE) and vars(made).get("config_cls") is cls:
            setattr(cls, field.name, made)


def forge(cls=None, **kwargs):
    """Wrap all Configurations with this decorator with the following behavior
    1) we use the callback when any property changes
    2) repr is default
    3) hash is by object identity
    4) a field or a slot named like an option of a verb is refused (`_refuse_reserved`)"""

    # Define defaults and handle conflicts
    dflts = dict(repr=False, eq=False, slots=False, kw_only=True, hash=False)
    for k, v in kwargs.items():
        if k in dflts:
            dflts.pop(k)

    if cls is not None:
        _refuse_misplaced(cls)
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

            _name_declarations(acls)
            _refuse_reserved(acls)
            # must be here since can't inspect till after fields corrected
            run_pre_compile(acls)  # custom class compiler (ALL mro hooks)
            acls.validate_class()
            graph.register(acls)  # its declarations are verified lazily, by the problem graph
            return acls

        # Component/Config Flow
        log.msg(f"Configuring: {cls.__name__}")
        acls = attr.s(
            cls,
            on_setattr=property_changed,
            field_transformer=signals_slots_handler,
            **dflts,
            **kwargs,
        )
        if FORGE_DEBUG.in_env:
            change_all_log_levels(inst=acls, new_log_level=FORGE_DEBUG.secret)
        _name_declarations(acls)
        _refuse_reserved(acls)
        # must be here since can't inspect till after fields corrected
        run_pre_compile(acls)  # custom class compiler (ALL mro hooks)
        acls.validate_class()
        graph.register(acls)  # its declarations are verified lazily, by the problem graph
        return acls

    else:

        def f(cls, *args):
            return forge(cls, **kwargs)

        return f


# Change tracking: one sink for every change to a forge object. The problem graph routes it to the
# open problems the object is part of (engforge.problem.graph.graph); each problem owns its change
# logs and its scope.
_MISSING = object()
_SCALARS = (int, float, str)
#: a run is mapped (engforge.access.mapping keeps it in step with graph.observing): the write
#: hook's one test while it is off, a module name rather than an attribute of the graph
_observing = False
#: loop bodies whose writes are watched now (`kernel._step`): while it is not 0, a field assigned the
#: value it holds is noted as written on the innermost open problem holding it (`_note_assigned`)
_assigning = 0
# resolved on first use: these modules import this one
_TabulationMixin = None


def _note_assigned(instance, name):
    """`instance.name` was assigned the value it holds while a loop body is watched: noted on the
    innermost open problem holding `instance` (its `_assigned`, set only while its body runs), where
    a change would have been logged. A write the body makes inside a problem it opens is that
    problem's."""
    u = instance.__dict__.get("_uid")
    probs = graph.membership.get(u) if u is not None else None
    if probs:
        seen = probs[-1].__dict__.get("_assigned")
        if seen is not None:
            seen.add((u, name))


def _late_imports():
    global _TabulationMixin
    from engforge.tabulation import TabulationMixin

    _TabulationMixin = TabulationMixin
    return TabulationMixin


class ChangeLog(dict):
    """the first old value of every field changed while it is open: ``{(uid, name): (obj, name,
    old)}``. It belongs to a problem (`problem`) and answers for its scope (`tree`: uid -> object,
    growing while the problem is open). `seq` orders the open logs of every problem: logs open and
    close nested in time. A log is also a block (``with``; `kernel.bring_to` gives one):
    leaving it closes it, its values put back (`revert`) or handed down."""

    __slots__ = ("tree", "problem", "seq", "revert")

    def __init__(self, problem):
        super().__init__()
        self.problem = problem
        self.tree = problem._scope
        self.seq = next(graph._log_order)
        self.revert = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        scope_close(self, self.revert)


def property_changed(instance, variable, value):
    """attrs on_setattr hook, the one place a field write is seen. An unchanged value returns at
    once; a change goes to `record_change`. While mapping (`engforge.mapping`) the write is
    counted against the running code — same-value writes included, which `record_change` never
    sees. Behaviour is identical when not mapping (one bool check)."""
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
                    graph.observe_write(instance, name)
                if _assigning:  # (a loop body's write, whatever its value: `kernel._step`)
                    _note_assigned(instance, name)
                return value
        except (ValueError, TypeError):
            pass  # the field holds an array: not a scalar comparison
    elif value is cur and (value is None or isinstance(value, Configuration)):
        if _observing:  # the same component (or None) assigned again
            graph.observe_write(instance, name)
        if _assigning:
            _note_assigned(instance, name)
        return value

    if _observing:
        graph.observe_write(instance, name)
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
    slotted class, a property) stands in its place"""
    found = getattr(cls, name, None)
    return found is None or not hasattr(type(found), "__set__")


def engine_write(instance, name, value):
    """a write the engine makes -- an unknown scattered, a field copied by a signal, a value put
    back -- to a plain field (`plain_fields`): what attrs' __setattr__ and the change hook do,
    without their dispatch. While mapping it goes through setattr, so the write is counted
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
            if isinstance(cur, _SCALARS):
                # one plain value for another: no structure moves (a plain field is no slot and
                # decides none), so the write goes to the problems holding the object at once
                if log.log_level <= 6:
                    log.debug(f"changed {instance}.{name}: {cur!r} -> {value!r}")
                graph.written(instance, name, cur)
                d[name] = value
                return
    elif value is cur and (value is None or isinstance(value, Configuration)):
        return
    record_change(instance, name, cur, value)
    d[name] = value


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
        graph.written(instance, name, cur)  # (logged by the innermost problem holding it)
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
    # while mapping, a put-back is marked: written as ordinary writes (`logged`) it is still no
    # write of the model, and is not counted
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
def _inherited_as_written(cls, fields) -> list:
    """`fields` with each inherited one as the first class up the MRO that writes it has it (attrs gives
    the nearest base's, one that base inherits too: a value another base gives it would be lost)"""
    written = {}
    for base in reversed(cls.__mro__[1:]):
        written.update((a.name, a) for a in vars(base).get("__attrs_attrs__", ()) if not a.inherited)
    return [written[f.name].evolve(inherited=True) if f.inherited and f.name in written else f for f in fields]


def signals_slots_handler(cls, fields):
    """
    creates attributes as per the attrs.define field_transformer use case: the fields, then the
    slots, signals, solvers and integrators declared on the class.
    """
    log.debug(f"transforming signals and slots for {cls.__name__}")
    _refuse_tag(cls, fields)
    fields = _inherited_as_written(cls, fields)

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
    for slot_name, slot in cls.slots_attributes().items():
        at = slot.make_attribute(slot_name, cls)
        out.append(at)

    # Add Signals
    for signal_name, signal in cls.signals_attributes().items():
        at = signal.make_attribute(signal_name, cls)
        out.append(at)

    # Add SOLVERS
    for solver_name, solver in cls.solvers_attributes().items():
        at = solver.make_attribute(solver_name, cls)
        out.append(at)

    # Add Time
    for solver_name, solver in cls.transients_attributes().items():
        # add from cls since not accessible from attrs
        at = solver.make_attribute(solver_name, cls)
        out.append(at)

    created_fields = set([o.name for o in out])

    # Merge Fields Checking if we are overriding an attribute with a property
    cls_properties = properties_of(cls, recache=True)

    cls_dict = cls.__dict__.copy()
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
                # each instance gets a deep copy of the class value (a component given this way
                # is its own, its declarations bound to it)
                val = cls_dict[k]

                def sscb(val=val, where=f"{cls.__name__}.{k}"):
                    """the class value's deep copy for an instance; one that cannot be copied is
                    refused by name (the class holds the value: it can change after the class)"""
                    try:
                        return copy.deepcopy(val)
                    except Exception as error:
                        raise TypeError(
                            f"{where}: a class value that overrides an inherited field is "
                            f"copied for each instance (copy.deepcopy), and this one cannot be "
                            f"({type(error).__name__}: {error}); give the field a factory instead "
                            f"(field(factory=...))"
                        ) from None

                sscb()  # (once here: a value that cannot be copied fails at the class, by name)
                out.append(o.evolve(default=attrs.Factory(sscb), inherited=False))  # (its own)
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


@forge
class Configuration(AttributedBaseMixin):
    """Configuration is a pattern for storing attributes that might change frequently, and proivdes the core functionality for a host of different applications.

    Configuration is able to go through itself and its objects and map all included Configurations, just to a specific level.

    Common functionality includes an __on_init__ wrapper for attrs post-init method
    """

    _use_random_name: bool = True
    name: str = attr.ib(
        default=attrs.Factory(name_generator, True),
        validator=attr.validators.instance_of(str),
        kw_only=True,
    )

    #: what a problem asks for the object by where a slot or a collection holds it (``tags=``), beside the tag of
    #: that slot: one with a tag is in the problems that ask for it, one without in every problem
    #: (`engforge.selection`). In the object's own problems it says nothing
    tag: str = attr.ib(default="", converter=_tag_text, on_setattr=attr.setters.convert, kw_only=True)

    log_fmt = "[%(name)-24s]%(message)s"

    _subclass_init: bool = True

    # fields, other than slots, whose value decides which references exist
    _structural_fields = ("tag",)

    def mark_changed(self):
        """explicitly mark this component changed: the write is routed like a field's. Use after
        mutating non-attrs internal state (attrs field writes do this automatically via
        on_setattr)."""
        if _observing:
            graph.observe_write(self, None)  # an object-level write: no single field
        graph.written(self)

    # Our Special Init Methodology
    def __on_init__(self):
        """Override this when creating your special init functionality, you must use attrs for input variables, this is called after the object joins the problem graph. Each class's own runs once, base first (`init_hooks`)"""
        pass

    def __pre_init__(self):
        """Override this when creating your special init functionality, you must use attrs for input variables, this is called once the object is in the problem graph, before __on_init__. Each class's own runs once, base first (`init_hooks`)"""
        pass

    def __attrs_post_init__(self):
        """This is called after __init__ by attr's functionality: the object joins the problem
        graph, then its ``__pre_init__`` hooks run, then its ``__on_init__`` hooks (`init_hooks`).
        An error in a hook raises."""
        if "__attrs_attrs__" not in vars(type(self)):
            _refuse_unforged(type(self))
        self._log = None
        graph.add(self)  # a node of the problem graph, with edges to what it was built holding

        if self._subclass_init:
            pre, on = init_hooks(type(self))
            for hook in pre:
                hook(self)
            self.debug(f"created {self.identity}")
            for hook in on:
                hook(self)
        else:
            self.__pre_init__()
            self.debug(f"created {self.identity}")
            self.__on_init__()

    @classmethod
    def validate_class(cls):
        """A customizeable validator at the end of class creation in forge. A class that declares
        state-space states (``dynamic_state_vars``) and is no state-space part (its class sets no
        ``_state_space``: `engforge.binding.STATE_SPACE`) is refused: its states would not be marched."""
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
                f"state-space model inherits engforge_control.DynamicsMixin (the engforge-control package), as "
                f"in class {cls.__name__}(..., DynamicsMixin)"
            )

    @classmethod
    def pre_compile(cls):
        """an overrideable classmethod that executes when compiled, however will not execute as a subclass"""
        pass

    # Identity & location Methods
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
