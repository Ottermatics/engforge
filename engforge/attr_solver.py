"""What a problem solves for, as a class declares it (`Solver`): its unknowns, the equations and the
objectives they are solved for, the limits kept (`engforge.limits`); and the code run in every evaluation
(`Solver.procedure`)."""

import inspect
import typing

from engforge.attributes import ATTR_BASE, AttributeInstance, takes_keywords
from engforge.limits import given, locate, margin, read, sides
from engforge.selection import own_tags
from engforge.system_reference import Ref
from engforge.properties import *
from engforge.properties import _as_paths

#: function attribute set by ``@Solver.procedure``: ``(tags, mode)``
PROCEDURE_ATTR = "__engforge_procedure__"
#: function attribute set by ``@Solver.procedure(reads=, writes=)``: ``(reads, writes)``, each a
#: tuple of paths or None; only present when one of them is stated
PROCEDURE_IO_ATTR = "__engforge_procedure_io__"
#: when a procedure runs: with the pre signals, with the post signals, or both
PROCEDURE_MODES = ("pre", "post", "both", "each")


class AttrSolverLog(LoggingMixin):
    pass


log = AttrSolverLog()


ref_type = typing.Union[str, typing.Callable, float, int]
#: the reference an instance keeps of what each kind of declaration is read by
_REFERENCE = {"var": "var", "limit": "what", "eq": "const_f", "obj": "obj"}


class SolverInstance(AttributeInstance):
    """a `Solver` declaration on one object: the references of what it names"""

    system: "System"
    solver: "Solver"

    # what it reads and writes, by what it declares (None: it goes through an empty slot)
    var: "Ref"
    what: "Ref"
    lhs: "Ref"
    rhs: "Ref"
    const_f: "Ref"  # an equation: its left side less its right
    obj_ref: "Ref"  # an objective: what it names
    obj: "Ref"  # and its value

    _active: bool

    def __init__(self, solver: "Solver", system: "System", **kw) -> None:
        """kwargs passed to compile"""
        self.class_attr = self.solver = solver
        self.system = system
        self.compile(**kw)

    def compile(self, **kwargs):
        """finds what the declaration names on its system, as it holds its parts now"""
        decl, system = self.solver, self.system
        if decl.slvtype == "var":
            self.var = locate(system, decl.var)
        elif decl.slvtype == "limit":
            self.what = locate(system, decl.what)
        elif decl.slvtype == "eq":
            self.lhs, self.rhs = lhs, rhs = locate(system, decl.lhs), locate(system, decl.rhs)
            self.const_f = None
            if lhs is not None and rhs is not None:
                self.const_f = self._value(f"{lhs}_{rhs}_eq", lambda sys, prob: read(lhs, prob) - read(rhs, prob))
        elif decl.slvtype == "obj":
            # (maximizing is done by the evaluator: drivers._evaluator)
            self.obj_ref = what = locate(system, decl.obj)
            self.obj = None
            if what is not None:
                self.obj = self._value(f"obj_{decl.obj}_{decl.kind}", lambda sys, prob: read(what, prob))

    def _value(self, name, fn) -> Ref:
        """the reference on its system that computes `fn` (system, problem), called `name`"""
        fn.__name__ = name
        return Ref(self.system, fn)

    def within(self, side) -> Ref:
        """the reference that computes how far what a limit names is inside it on `side` (below zero: past
        it), None where either goes through an empty slot"""
        what, limit = self.what, self.limits[side]
        if what is None or limit is None:
            return None
        return self._value(f"{self.solver.name}_{side}", margin(what, side, limit))

    @property
    def slvtype(self):
        return self.solver.slvtype

    def get_alias(self, pre):
        # the declared var string (e.g. 'filt.w'); composed with the declaring
        # component's prefix into the canonical dotted ref name.
        if self.solver.slvtype == "var":
            return self.solver.var
        return super().get_alias(pre)

    def as_ref_dict(self):
        """``{what it declares: its reference}``: an unknown's field, an equation's difference, an
        objective's value, what a limit names"""
        kind = self.solver.slvtype
        return {kind: getattr(self, _REFERENCE[kind])}


class Solver(ATTR_BASE):
    """what a class declares for a problem to solve: an unknown (`declare_var`), an equation (`con_eq`), a
    limit (`limit`), an objective (`objective`), and a procedure (`procedure`)"""

    #: what it declares: ``var``, ``eq``, ``limit`` or ``obj``; and what of its object it names
    slvtype: str
    var: str = None
    what: ref_type = None
    lhs: ref_type = None
    rhs: ref_type = None
    obj: ref_type = None

    # policy when a declared var/ref resolves into an empty (None) slot:
    # "warn" (once per problem), "error" (raise at establishment), or "skip"
    on_missing: str = "warn"

    attr_prefix = "Solver"
    active: bool
    instance_class = SolverInstance

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """an unknown must be an int or float field; what an equation, a limit and an objective name, and
        what a side of a limit reads, fields or properties, through what the object being built holds
        (graph.check_declaration)"""
        from engforge.problem.graph import graph

        graph.check_declaration(instance, cls)

    @staticmethod
    @takes_keywords
    def procedure(fn=None, *, tag=None, mode="pre", reads=None, writes=None):
        """Tag a method as a procedure: code a component runs as part of every evaluation.

        ``mode="pre"`` (default) runs it after the pre signals and before anything is read, on every
        evaluation. ``mode="post"`` runs it after the post signals: once at the answer of a steady
        point, and before every row (a transient's at its output times). ``mode="both"`` runs it in
        both. ``mode="each"`` is step code: it runs once per step of its problem, where the step's
        state is settled and before anything is read (each eval point; each x a solve evaluates, and
        its answer; each output time of a transient), never in a settle pass or after a revert; it
        may return a problem (or a list) or yield problems, which its problem runs there.

        ``@Solver.procedure`` runs in every problem. ``@Solver.procedure(tag="design")`` runs only
        where a problem asks for one of its tags (``solve(tags="design")``), as every declaration.
        The method takes no arguments besides ``self``; a pre procedure must give the same result
        when it runs again from the same inputs (the solver evaluates the system many times).

        ``reads=`` and ``writes=`` state the paths the procedure reads and writes (relative to its
        component, a comma string or a list): what is stated is its row (`engforge.access`) in place
        of what the rule reads off its source; with one of the two stated, the rule must follow the
        source for the other.
        """
        assert mode in PROCEDURE_MODES, f"mode must be one of {PROCEDURE_MODES}, got {mode!r}"
        tagged = (own_tags(tag), mode)
        stated = reads is not None or writes is not None
        io = (_as_paths(reads), _as_paths(writes)) if stated else None

        def mark(f):
            # the problem calls it with self alone: say so where it is defined, not at every evaluation
            params = list(inspect.signature(f).parameters.values())
            positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            takes_self = bool(params) and (
                params[0].kind in positional or params[0].kind is inspect.Parameter.VAR_POSITIONAL
            )
            required = [
                p.name
                for p in params[1:]
                if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            ]
            if not takes_self or required:
                raise TypeError(
                    f"procedure {f.__qualname__} must take no arguments besides self"
                    + (f"; it requires {required}" if required else "")
                )
            setattr(f, PROCEDURE_ATTR, tagged)
            if io is not None:
                setattr(f, PROCEDURE_IO_ATTR, io)
            return f

        return mark(fn) if fn is not None else mark

    @classmethod
    @takes_keywords
    def declare_var(cls, var: str, *, min=None, max=None, tag=None, active=True, on_missing="warn"):
        """an unknown: the number field at the path `var`, which a solve moves

        :param min: a solve keeps it at or above it (`engforge.limits`). A number is a bound given to the
            optimizer; a path or an expression of paths (``"0.5*room"``) and a function (system, problem)
            are read at each x, as an inequality. It goes with the unknown: a limit that is there only
            when asked for is declared by itself (``Solver.limit("d", max=2.0, tag="small")``)
        :param max: a solve keeps it at or below it
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem
        :param on_missing: when `var` goes through an empty slot: "warn" (one warning per problem), "error"
            (refused as the problem is built), or "skip" (left out without a word)
        """
        assert "," not in var, f"var cannot have commas: {var}"

        assert on_missing in ("warn", "error", "skip"), (
            f"on_missing must be warn|error|skip, got {on_missing!r}"
        )

        new_name = f"Solver_var_{var}".replace(".", "_")
        new_dict = dict(
            name=new_name,  # until configured for system, it gets the assigned name
            active=active,
            var=var,
            slvtype="var",
            on_missing=on_missing,
            limits=sides(f"Solver.declare_var({var!r})", min=min, max=max),
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    @staticmethod
    def _named(value, at):
        """what a declaration names of its system (`limits.given`): a number names nothing (TypeError)"""
        value = given(value, at)
        if isinstance(value, (int, float)):
            raise TypeError(f"{at}: {value!r} is a number: give a value of the system, by its path")
        return value

    @classmethod
    @takes_keywords
    def objective(cls, obj: ref_type, *, kind="min", tag=None, active=True):
        """what a solve makes as small as it can (``kind="max"``: as large)

        :param obj: a path, an expression of paths (``"RSS(p1, p2, config.y)"``, engforge.expressions) or a
            function (system, problem)
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem
        """
        assert kind in ("min", "max"), f"an objective's kind is 'min' or 'max', got {kind!r}"

        new_name = f"Solver_obj_{obj}_{kind}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            obj=cls._named(obj, "Solver.objective"),
            slvtype="obj",
            kind=kind,
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    @classmethod
    @takes_keywords
    def con_eq(cls, lhs: ref_type, rhs: ref_type = 0, *, tag=None, active=True):
        """an equation: `lhs` equals `rhs` where a solve answers

        :param lhs: a path, an expression of paths (``"SUM(a, b)"``), a number or a function (system, problem)
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem
        """
        new_name = f"Solver_coneq_{lhs}_{rhs}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            lhs=given(lhs, "Solver.con_eq", "lhs"),
            rhs=given(rhs, "Solver.con_eq", "rhs"),
            slvtype="eq",
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    @classmethod
    @takes_keywords
    def limit(cls, what: ref_type, *, min=None, max=None, tag=None, active=True):
        """a limit of a value: `what` is kept at or above ``min``, at or below ``max`` (`engforge.limits`).
        On a field the problem moves (an unknown it solves for, a state it marches, by any name its signals
        give it) it is one more limit of that: a number is a bound, and the tightest holds. On any other
        value it is an inequality of a solve, read at each x; a march without a solver does not read it.

        :param what: a path, an expression of paths (``"a / b"``) or a function (system, problem)
        :param min: a number, a path or an expression of paths, or a function (system, problem)
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem. Its sides go by its name and theirs (``strong.max``)
        """
        at = f"Solver.limit({what!r})"
        by = given(what, "Solver.limit")
        if isinstance(by, (int, float)):
            other = next(((s, v) for s, v in (("min", max), ("max", min)) if isinstance(v, str)), None)
            fix = f": Solver.limit({other[1]!r}, {other[0]}={by!r})" if other else ""
            raise TypeError(f"{at}: what is limited is a value of the system, and {by!r} is a number{fix}")
        limits = sides(at, min=min, max=max)
        if not limits:
            raise TypeError(
                f"{at}: say which side: Solver.limit({what!r}, max=...) keeps it at or below, min=... at or above"
            )
        new_name = f"Solver_limit_{what}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            what=by,
            slvtype="limit",
            limits=limits,
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    # what a declaration names is checked when the object is built (class_validate) and when a problem
    # starts (engforge.problem.graph.ProblemGraph.verify)

    @classmethod
    def create_instance(cls, system: "System") -> SolverInstance:
        cls.class_validate(instance=system)
        return SolverInstance(cls, system)
