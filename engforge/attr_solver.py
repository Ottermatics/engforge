"""solver defines a SolverMixin for use by System.

Additionally the Solver attribute is defined to add complex behavior to a system as well as add constraints and transient integration.
"""

import attrs
import inspect
import uuid
import numpy
from contextlib import contextmanager
import copy
import datetime
import typing

from engforge.attributes import ATTR_BASE, AttributeInstance
from engforge.expressions import is_path, parse as parse_expression, reference
from engforge.system_reference import Ref, maybe_attr_inst, maybe_ref
from engforge.properties import *
from engforge.properties import _as_paths

import itertools

#: function attribute set by ``@Solver.procedure``: ``(combos or None, mode)``
PROCEDURE_ATTR = "__engforge_procedure__"
#: function attribute set by ``@Solver.procedure(reads=, writes=)``: ``(reads, writes)``, each a
#: tuple of paths or None; only present when one of them is stated
PROCEDURE_IO_ATTR = "__engforge_procedure_io__"
#: when a procedure runs: with the pre signals, with the post signals, or both
PROCEDURE_MODES = ("pre", "post", "both", "each")


class AttrSolverLog(LoggingMixin):
    pass


log = AttrSolverLog()


indep_type = typing.Union[str]
dep_type = typing.Union[system_property, callable]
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
    _constraints: list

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
                mult = 1
                bias = None
                power = None
                # careful with kw vs positional args here
                fun = lambda sys, prob: maybe_ref(
                    self.lhs,
                    SolverInstance,
                    sys=sys,
                    prob=prob,
                    mult=mult,
                    bias=bias,
                    power=power,
                ) - maybe_ref(
                    self.rhs,
                    SolverInstance,
                    sys=sys,
                    prob=prob,
                    mult=mult,
                    bias=bias,
                    power=power,
                )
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
            if self.solver.kind == "max":
                mult = None
                bias = None
                power = None
            else:
                mult = None
                bias = None
                power = None

            fun = lambda sys, prob: maybe_ref(
                self.obj_ref,
                SolverInstance,
                sys=sys,
                prob=prob,
                mult=mult,
                bias=bias,
                power=power,
            )
            fun.__name__ = f"obj_{self.solver.obj}_{self.solver.kind}"
            self.obj = Ref(self.system, fun)
            self.system.debug(f"solving with obj: {self.obj}")

    @property
    def constraints(self):
        if hasattr(self, "_constraints"):
            return self._constraints
        if self.solver.slvtype in ["var", "obj"]:
            return self.solver.constraints
        else:
            # just me
            return [
                {
                    "type": self.slvtype,
                    "var": self.solver.lhs,
                    "value": self.const_f,
                }
            ]

    @property
    def slvtype(self):
        return self.solver.slvtype

    @property
    def combos(self):
        return self.solver.combos

    @property
    def normalize(self):
        return self.solver.normalize

    @property
    def active(self):
        if hasattr(self, "_active"):
            return self._active
        return self.solver.active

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

    obj: dep_type = None
    var: indep_type = None
    rhs: ref_type = None
    lhs: ref_type = None
    slvtype: str
    constraints: dict
    combos: list = None

    normalize: ref_type
    allow_constraint_override: bool = True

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
    def procedure(fn=None, *, combos=None, mode="pre", reads=None, writes=None):
        """Tag a method as a procedure: code a component runs as part of every evaluation.

        ``mode="pre"`` (default) runs it after the pre signals and before anything is read, on every
        evaluation. ``mode="post"`` runs it after the post signals: once at the answer of a steady
        point, and before every row (a transient's at its output times). ``mode="both"`` runs it in
        both. ``mode="each"`` is step code: it runs once per step of its problem, where the step's
        state is settled and before anything is read (each eval point; each x a solve evaluates, and
        its answer; each output time of a transient), never in a settle pass or after a revert; it
        may return a problem (or a list) or yield problems, which its problem runs there.

        ``@Solver.procedure`` runs in every problem. ``@Solver.procedure(combos="design")`` runs only
        when one of its combos is selected (``solve(combos="design")``), like any other declaration.
        The method takes no arguments besides ``self``; a pre procedure must give the same result
        when it runs again from the same inputs (the solver evaluates the system many times).

        ``reads=`` and ``writes=`` state the paths the procedure reads and writes (relative to its
        component, a comma string or a list): what is stated is its row (`engforge.access`) in place
        of what the rule reads off its source; with one of the two stated, the rule must follow the
        source for the other.
        """
        assert mode in PROCEDURE_MODES, f"mode must be one of {PROCEDURE_MODES}, got {mode!r}"
        tags = (ATTR_BASE.process_combos(combos) if combos is not None else None, mode)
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
            setattr(f, PROCEDURE_ATTR, tags)
            if io is not None:
                setattr(f, PROCEDURE_IO_ATTR, io)
            return f

        return mark(fn) if fn is not None else mark

    @classmethod
    def configure_for_system(cls, name, config_class, cb=None, **kwargs):
        """add the config class, and perform checks with `class_validate)
        :returns: [optional] a dictionary of options to be used in the make_attribute method
        """
        pre_name = cls.name  # random attr name
        super(Solver, cls).configure_for_system(name, config_class, cb, **kwargs)

        # change name of constraint  var if
        if cls.slvtype == "var":
            # provide defaults ot constraints, and update combo_var with attribut name
            for const in cls.constraints:
                if "combo_var" in const and const["combo_var"] == pre_name:
                    const["combo_var"] = name  # update me
                elif "combo_var" not in const:
                    const["combo_var"] = name  # update me

                if "combos" not in const:
                    const["combos"] = "default"

    # TODO: add normalize attribute to tune optimizations
    @classmethod
    def declare_var(cls, var: str, **kwargs):
        """
        Defines a solver variable for optimization in the class, constraints defined on this solver will correspond to the limits of that variable
        :param var: The var attribute for the solver variable.
        :param combos: The combinations of the solver variable.
        :param on_missing: policy when `var` points into an empty (None) slot:
            "warn" (default, one warning per problem), "error" (raise at
            problem establishment), or "skip" (drop the var silently).
        :return: The setup class for the solver variable.
        """
        assert "," not in var, f"var cannot have commas: {var}"

        # Create A New Signals Class
        active = kwargs.get("active", True)
        combos = kwargs.get("combos", f"default,{var}")  # default + var_name
        on_missing = kwargs.get("on_missing", "warn")
        assert on_missing in ("warn", "error", "skip"), (
            f"on_missing must be warn|error|skip, got {on_missing!r}"
        )

        new_name = f"Solver_var_{var}".replace(".", "_")
        bkw = {"var": var, "value": None}
        constraints = [{"type": "min", **bkw}, {"type": "max", **bkw}]
        new_dict = dict(
            name=new_name,  # until configured for system, it gets the assigned name
            active=active,
            var=var,
            slvtype="var",
            on_missing=on_missing,
            constraints=constraints,
            combos=cls.process_combos(combos),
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
    def objective(cls, obj: str, **kwargs):
        """
        Defines a solver variable for optimization in the class, constraints defined on this solver will correspond to the limits of that variable

        :param obj: what is minimized (or maximized): a path, or an expression of paths
            (``"RSS(p1, p2, config.y)"``, engforge.expressions)
        :param combos: The combinations of the solver variable.
        :vara kind: the kind of optimization, either min or max
        :return: The setup class for the solver variable.
        """
        # Create A New Signals Class
        active = kwargs.get("active", True)
        combos = kwargs.get("combos", "default")
        kind = kwargs.get("kind", "min")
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
            combos=cls.process_combos(combos),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    obj = objective

    @classmethod
    def constraint_equality(
        cls, lhs: "system_property", rhs: "system_property" = 0, **kwargs
    ):
        """Defines an equality constraint based on a required lhs of equation, and an optional rhs, the difference of which will be driven to zero. A side is a path, an expression of paths (``"SUM(a, b)"``), a number or a function."""
        combos = kwargs.get("combos", "default")
        active = kwargs.get("active", True)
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
            combos=cls.process_combos(combos),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    con_eq = constraint_equality

    @classmethod
    def constraint_inequality(cls, lhs: ref_type, rhs: ref_type = 0, **kwargs):
        """Defines an inequality constraint: lhs >= rhs. A side is a path, an expression of paths, a
        number or a function."""
        combos = kwargs.get("combos", "default")
        active = kwargs.get("active", True)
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
            combos=cls.process_combos(combos),
            default_options=cls.default_options.copy(),
        )
        return cls._setup_cls(new_name, new_dict)

    con_ineq = constraint_inequality

    # TODO: add minimize / maximize / objective options

    # what a declaration names (an unknown is an int or float field; an equation's sides, a limit
    # and an objective name fields or properties) is checked when the object is built
    # (class_validate) and when a problem starts (engforge.problem.graph.ProblemGraph.verify)

    @classmethod
    def create_instance(cls, system: "System") -> SolverInstance:
        cls.class_validate(instance=system)
        return SolverInstance(cls, system)

    @classmethod
    def add_var_constraint(cls, value, kind="min", **kwargs):
        """adds a `type` constraint to the solver. If value is numeric it is used as a bound with `scipy` optimize.

        If value is a function it should be of the form value(Xarray) and will establish an inequality constraint that var var must be:
            1. less than for max
            2. more than for min

        During the evaluation of the limit function system.X should be set, and the run's pre phase (`settle.pre_execute`) has already run.

        :param type: str, must be either min or max with var value comparison, or with a function additionally eq,ineq (same as max(0)) can be used
        :value: either a numeric (int,float), or a function, f(system)
        """
        assert cls is not Solver, f"must set constraint on Solver subclass"
        # assert not cls.constraint_exists(type=kind,var=var), f"constraint already exists!"
        assert isinstance(value, (int, float)) or callable(
            value
        ), f"only int,float or callables allow. Callables must take system as argument"

        var = cls.var
        assert var is not None, "must provide var on non-var solvers"
        assert cls.slvtype == "var", "only Solver.declare_var can have constraints"
        assert kind in ("min", "max")

        combo_dflt = "default,lim"
        cmbs = kwargs.get("combos", "")
        combos = cls.process_combos(cmbs, combo_dflt, combo_dflt)
        if isinstance(combos, str):
            combos = combos.split(",")
        active = kwargs.get("active", True)
        const = {
            "type": kind,
            "value": value,
            "var": var,
            "active": active,
            "combos": combos,
            "combo_var": cls.name,
        }
        # print(const,cls.__dict__)

        cinx = cls.constraint_exists(type=kind, var=var)
        inix = cinx is not None
        if cls.allow_constraint_override and inix:
            log.debug(f"replacing constraint {cinx} with {kind} {value} {var}")
            constraint = cls.constraints[cinx]
            constraint.update(const)
        elif not cls.allow_constraint_override and inix:
            cnx = cls.constraints[cinx]
            raise Exception(f"constraint already exists! {cnx}")
        else:
            cls.constraints.append(const)

    @classmethod
    def constraint_exists(cls, **kw):
        """check constraints on the system, return its index position if found, else None."""
        for i, c in enumerate(cls.constraints):
            if all([c[k] == v for k, v in kw.items()]):
                return i
        return None


# Support Previous SnakeCase
Solver = Solver
