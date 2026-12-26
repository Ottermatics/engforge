"""What a problem asks for of what its system declares: ``tag=`` where something is declared or on a component,
``tags=`` at a verb.

One rule for every kind of thing (`Selection.takes`): what has no tag is in every problem; what has one is
in the problems that ask for it. A call without ``tags=`` asks for ``default``.

An entry of ``tags=`` is one of these, and a ``*`` in it is any text (`matcher`):

- a tag, everything that carries it (``design``), or all of it inside one part (``turb.design``);
- a path, the one thing there (``turb.A_t``; the part ``turb``; one side of a limit by the limit's path and
  the side, ``turb.strong.max``, each of which may be a pattern: ``*.max``);
- a kind, every one of it (`KINDS`).

``!entry`` leaves out what `entry` names, whatever else asks for it (a part with everything in it);
exclusions alone are taken from what ``default`` gives. ``tags=""`` asks for nothing: what has no tag."""

import difflib
import functools
import re

#: the kinds of things a problem is asked for: an entry that is one names every one of it, and no tag
#: has such a name. `parts` are what the system's slots and collections hold
KINDS = ("unknowns", "limits", "equations", "objectives", "signals", "states", "procedures", "parts")
#: what a call asks for that gives no ``tags=``
DEFAULT = "default"


def names(given) -> tuple:
    """the names `given` as a comma separated string or as any iterable of them (a set's sorted), each
    once, without the spaces around it; blanks are dropped. None: no name"""
    if given is None:
        return ()
    if isinstance(given, str):
        given = given.split(",")
    elif isinstance(given, (set, frozenset)):
        given = sorted(given)
    elif not hasattr(given, "__iter__"):
        given = (given,)
    out = {}
    for name in given:
        if not isinstance(name, str):
            raise TypeError(f"a name is a string, got {name!r}")
        if name.strip():
            out[name.strip()] = None
    return tuple(out)


@functools.lru_cache(maxsize=4096)
def matcher(pattern):
    """``matches(name)``: whether `name` is `pattern`, in which a ``*`` is any text (dots included, or
    none) and every other character is itself; case counts. The one pattern of ``tags=``, ``vars=``,
    ``zeros=``, ``obj=`` and the labels an expression names"""
    if "*" not in pattern:
        return lambda name: name == pattern
    whole = re.compile(".*".join(map(re.escape, pattern.split("*"))), re.S).fullmatch
    return lambda name: whole(name) is not None


def nearest(name, among):
    """the one of the names `among` that is nearest to `name`, None where none is near"""
    close = difflib.get_close_matches(name, list(among), n=1)
    return close[0] if close else None


def own_tags(tag) -> tuple:
    """the tags of a declaration, of a slot or of an object (``tag=``): `names`. A tag is a plain name:
    what an entry of ``tags=`` says of more than one is refused (ValueError)"""
    out = names(tag)
    for one in out:
        why = None
        if "*" in one or one.startswith("!"):
            why = "a pattern and an exclusion (!) are what a problem asks with (tags=)"
        elif "." in one:
            why = "a name with a dot is a path; a problem asks for the tag inside a part by it (tags='turb.design')"
        elif one in KINDS:
            why = f"a problem asks for every one of a kind by that name ({', '.join(KINDS)})"
        if why:
            raise ValueError(f"tag={tag!r}: {one!r} is no tag: {why}")
    return out


@functools.lru_cache(maxsize=65536)
def _called(path, tags, kind) -> tuple:
    """every name an entry has for the thing at `path`: its path, its kind, each of its tags, and each
    inside each part around it (``turb.design``)"""
    out = [path, *tags]
    if kind is not None:
        out.append(kind)
    around = path
    while tags and "." in around:
        around = around.rpartition(".")[0]
        out += [f"{around}.{tag}" for tag in tags]
    return tuple(out)


def _around(path) -> list:
    """the paths of what holds the thing at `path`, the nearest first"""
    out = []
    while "." in path:
        path = path.rpartition(".")[0]
        out.append(path)
    return out


def names_it(entry, path, tags=(), kind=None, side=None) -> bool:
    """whether an entry of ``tags=`` (without its ``!``) names the thing at `path`; of the limit there, its
    side `side` (``max``), by the limit's path and the side with a dot between them (``*x`` names no max), by
    its tags or as one of its kind"""
    called = _called(path, tuple(tags), kind)
    if side is not None:
        head, _, tail = entry.rpartition(".")
        if head and matcher(tail)(side) and matcher(head)(path):
            return True
        called = called[1:]
    return any(map(matcher(entry), called))


class Selection:
    """what one problem asks for: `given` is its ``tags=`` (None: none given). `take` are the entries that
    ask, `leave` those written ``!entry``, without the ``!``; `brought` the parts the problem has because
    its call names something in them (`bringing`). Two that ask for the same are equal"""

    __slots__ = ("take", "leave", "brought")

    def __init__(self, given=None):
        self.brought = frozenset()
        entries = (DEFAULT,) if given is None else names(given)
        self.take = tuple(e for e in entries if not e.startswith("!"))
        self.leave = tuple(e[1:].strip() for e in entries if e.startswith("!"))
        if self.leave and not self.take:
            self.take = (DEFAULT,)

    @property
    def key(self) -> tuple:
        return (self.take, self.leave, self.brought)

    def bringing(self, parts) -> "Selection":
        """this selection with the parts at the paths `parts`, whatever their tags"""
        out = Selection(())
        out.take, out.leave, out.brought = self.take, self.leave, frozenset(parts)
        return out

    def __eq__(self, other):
        return isinstance(other, Selection) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def __str__(self):
        return ",".join([*self.take, *(f"!{e}" for e in self.leave)])

    def __repr__(self):
        return f"Selection({str(self)!r})"

    def leaves(self, path, tags=(), kind=None, side=None):
        """the exclusion that names the thing at `path` (its side `side`: `names_it`), or what holds it, as it
        was written (``!entry``); None where none does"""
        for e in self.leave:
            if names_it(e, path, tags, kind, side) or any(map(matcher(e), _around(path))):
                return f"!{e}"
        return None

    def asks(self, path, tags=(), kind=None, side=None) -> bool:
        """whether an entry names the thing at `path` (its side `side`)"""
        return any(names_it(e, path, tags, kind, side) for e in self.take)

    def takes(self, path, tags=(), kind=None, active=True) -> bool:
        """whether the problem has the thing at `path`, of the kind `kind`, that carries `tags`: not where
        an exclusion names it; otherwise always where it has no tag, and where an entry names it where it
        has one. One declared ``active=False`` only where an entry is its path, in full"""
        if self.leaves(path, tags, kind):
            return False
        if not active:
            return path in self.take
        return not tags or self.asks(path, tags, kind)

    def holds(self, path, tags=()) -> bool:
        """whether the problem has the part at `path`, that carries `tags` (its slot's and its own): as it has
        any other thing (`takes`), and where an entry names something in it by the part's name (``turb.A_t``,
        ``turb.*``)"""
        if self.takes(path, tags, "parts"):
            return True
        if self.leaves(path, tags, "parts"):
            return False
        return any(matcher(part)(path) for entry in self.take for part in _around(entry))
