"""solver defines a SolverMixin for use by System.

Additionally the Solver attribute is defined to add complex behavior to a system as well as add constraints and transient integration.
"""

import inspect
import typing

from engforge.attributes import ATTR_BASE, AttributeInstance, takes_keywords
from engforge.expressions import is_path, parse as parse_expression, reference
from engforge.selection import own_tags
from engforge.system_reference import Ref, maybe_ref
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


ref_type = typing.Union[str, system_property, callable, float, int]


# Solver minimizes residual by changing vars
class SolverInstance(AttributeInstance):
    """A decoupled signal instance to perform operations on a system instance"""

    system: "System"
    solver: "Solver"

    # compiled info
    obj: "Ref"
    var: "Ref"
    lhs: "Ref"
    rhs: "Ref"
    const_f: "Ref"

    _active: bool

    def __init__(self, solver: "Solver", system: "System", **kw) -> None:
        """kwargs passed to compile"""
        self.class_attr = self.solver = solver
        self.system = system
        self.compile(**kw)

    def compile(self, **kwargs):
        """establishes the references for the solver to use directly"""
        from engforge.problem.graph import graph

        def locate(path):
            # a path, or an expression of the declaring object's paths (`RSS(p1, p2, config.y)`)
            if isinstance(path, str) and not is_path(path):
                return reference(self.system, path)
            return graph.locate(self.system, path)

        if self.solver.slvtype == "var":
            self.var = locate(self.solver.var)
            self.system.debug(f"solving with indpendent: {self.var}")

        elif self.solver.slvtype in ["ineq", "eq"]:
            self.lhs = locate(self.solver.lhs)

            if hasattr(self.solver, "rhs") and (
                isinstance(self.solver.rhs, str) or callable(self.solver.rhs)
            ):
                self.rhs = locate(self.solver.rhs)
            elif hasattr(self.solver, "rhs") and self.solver.rhs is not None:
                # raise Exception(f"bad rhs: {self.solver.rhs}")
                self.rhs = self.solver.rhs

            m = " = " if self.solver.slvtype == "eq" else " >= "
            self.system.debug(f"solving {self.lhs}{m}{getattr(self, 'rhs', None)}")

            declared_rhs = isinstance(self.solver.rhs, str) or callable(self.solver.rhs)
            if self.lhs is None or (declared_rhs and self.rhs is None):
                # a side reaches into an empty slot: nothing to evaluate until it is filled
                self.const_f = None
                return

            if hasattr(self, "rhs") and self.rhs is not None:
                fun = lambda sys, prob: maybe_ref(
                    self.lhs, SolverInstance, sys=sys, prob=prob
                ) - maybe_ref(self.rhs, SolverInstance, sys=sys, prob=prob)
                fun.__name__ = f"{self.lhs}_{self.rhs}_{self.solver.slvtype}"
                objfunc = Ref(self.system, fun)
            else:
                objfunc = self.lhs

            if log.log_level <= 6:
                self.system.debug(f"const defined: {objfunc}|{self.solver}")

            self.const_f = objfunc

        elif self.solver.slvtype == "obj":
            self.obj_ref = locate(self.solver.obj)
            if self.obj_ref is None:
                self.obj = None  # it reaches into an empty slot
                return
            # (maximizing is done by the evaluator: drivers._evaluator)
            fun = lambda sys, prob: maybe_ref(self.obj_ref, SolverInstance, sys=sys, prob=prob)
            fun.__name__ = f"obj_{self.solver.obj}_{self.solver.kind}"
            self.obj = Ref(self.system, fun)
            self.system.debug(f"solving with obj: {self.obj}")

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
        out = {"var": None, "eq": None, "ineq": None, "obj": None}

        if self.solver.slvtype == "var":
            out["var"] = self.var
        elif self.solver.slvtype == "obj":
            out["obj"] = self.obj
        elif self.solver.slvtype == "eq":
            out["eq"] = self.const_f
        elif self.solver.slvtype == "ineq":
            out["ineq"] = self.const_f

        return out


class Solver(ATTR_BASE):
    """solver creates subclasses per solver balance"""

    obj: typing.Union[system_property, callable] = None
    var: str = None
    rhs: ref_type = None
    lhs: ref_type = None
    slvtype: str
    constraints: dict

    # policy when a declared var/ref resolves into an empty (None) slot:
    # "warn" (once per problem), "error" (raise at establishment), or "skip"
    on_missing: str = "warn"

    attr_prefix = "Solver"
    active: bool
    instance_class = SolverInstance

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """an unknown must be an int or float field, the sides of an equation or a limit and an
        objective fields or properties, through what the object being built holds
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
    def declare_var(cls, var: str, *, tag=None, active=True, on_missing="warn"):
        """
        Defines a solver variable for optimization in the class, constraints defined on this solver will correspond to the limits of that variable
        :param var: The var attribute for the solver variable.
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem
        :param on_missing: policy when `var` points into an empty (None) slot:
            "warn" (default, one warning per problem), "error" (raise at
            problem establishment), or "skip" (drop the var silently).
        :return: The setup class for the solver variable.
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
            constraints=[],
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    @staticmethod
    def _read(*values):
        """a side or an objective given as a string is a path or an expression of paths: one that
        cannot be read (its grammar, a function not registered) fails where it is declared"""
        for value in values:
            if isinstance(value, str):
                parse_expression(value)

    @classmethod
    @takes_keywords
    def objective(cls, obj: str, *, kind="min", tag=None, active=True):
        """
        Defines a solver variable for optimization in the class, constraints defined on this solver will correspond to the limits of that variable

        :param obj: what is minimized (or maximized): a path, or an expression of paths
            (``"RSS(p1, p2, config.y)"``, engforge.expressions)
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem
        :vara kind: the kind of optimization, either min or max
        :return: The setup class for the solver variable.
        """
        assert kind in ("min", "max")
        cls._read(obj)

        new_name = f"Solver_obj_{obj}_{kind}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            obj=obj,
            slvtype="obj",
            kind=kind,
            constraints=[],
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    @classmethod
    @takes_keywords
    def constraint_equality(
        cls, lhs: "system_property", rhs: "system_property" = 0, *, tag=None, active=True
    ):
        """Defines an equality constraint based on a required lhs of equation, and an optional rhs, the difference of which will be driven to zero. A side is a path, an expression of paths (``"SUM(a, b)"``), a number or a function."""
        cls._read(lhs, rhs)

        # Create A New Signals Class
        new_name = f"Solver_coneq_{lhs}_{rhs}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            lhs=lhs,
            rhs=rhs,
            slvtype="eq",
            constraints=[],
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    con_eq = constraint_equality

    @classmethod
    @takes_keywords
    def constraint_inequality(cls, lhs: ref_type, rhs: ref_type = 0, *, tag=None, active=True):
        """Defines an inequality constraint: lhs >= rhs. A side is a path, an expression of paths, a
        number or a function."""
        cls._read(lhs, rhs)

        # Create A New Signals Class
        new_name = f"Solver_conineq_{lhs}_{rhs}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            active=active,
            lhs=lhs,
            rhs=rhs,
            slvtype="ineq",
            constraints=[],
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    con_ineq = constraint_inequality

    # what a declaration names (an unknown is an int or float field; an equation's sides, a limit
    # and an objective name fields or properties) is checked when the object is built
    # (class_validate) and when a problem starts (engforge.problem.graph.ProblemGraph.verify)

    @classmethod
    def create_instance(cls, system: "System") -> SolverInstance:
        cls.class_validate(instance=system)
        return SolverInstance(cls, system)

    @classmethod
    @takes_keywords
    def add_var_constraint(cls, value, kind="min", *, tag=None, active=True):
        """a limit of the unknown: a problem that solves for it keeps it at or above its ``min``, at or
        below its ``max``. A number is a bound the optimizer is given; a function, f(system, problem), is
        read at each evaluation, the system up to date (`settle.pre_execute`), as an inequality.

        It is declared in the class body, after the unknown: a built one takes no other. It goes with its
        unknown: a problem that has the unknown has its limits, one with a tag where it asks for it.

        :param kind: "min" or "max"
        :param value: a number, or a function of the unknown's system and the problem, f(system, problem)
        :param tag: the names a problem asks for this bound by; ``active=False``: it is there only where
            ``tags=`` gives its path (``x.min``)
        """
        assert getattr(cls, "slvtype", None) == "var", "a limit is added to an unknown (Solver.declare_var)"
        cls._add_limit(value, kind, tag, active)
