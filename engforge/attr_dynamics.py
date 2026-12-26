from engforge.attributes import ATTR_BASE, AttributeInstance
from engforge.dims import Dim
from engforge.limits import given, sides
from engforge.selection import own_tags


# Instance & Attribute definition for integration vars
# Solver minimizes residual by changing independents
class IntegratorInstance(AttributeInstance):
    """A decoupled signal instance to perform operations on a system instance"""

    system: "System"

    # compiled info
    var_ref: "Ref"
    rate_ref: "Ref"

    __slots__ = ["system", "solver", "var_ref", "rate_ref"]

    def __init__(self, solver: "Integrator", system: "System") -> None:
        self.class_attr = self.solver = solver
        self.system = system
        self.compile()

    def compile(self):
        from engforge.problem.graph import graph

        self.var_ref = graph.locate(self.system, self.solver.var)
        self.rate_ref = graph.locate(self.system, self.solver.rate)
        self.system.debug(f"integrating {self.var_ref} with {self.rate_ref}")

    def as_ref_dict(self):
        return {"rate": self.rate_ref, "var": self.var_ref}

    @property
    def var(self):
        return self.class_attr.var

    @property
    def rate(self):
        return self.class_attr.rate

    @property
    def current_rate(self):
        from engforge.problem.graph import graph

        return self.rate_ref.value(self.system, graph.innermost(self.system))


class Integrator(ATTR_BASE):
    """the template of an integrator: a variable marched along an axis at a rate. Declared with
    `Time.integrate(var, rate)` or `axis.integrate(var, rate)` (`engforge.dims.Dim`)."""

    #: the table a problem files integrators under ("time.var", "time.rate"), whatever their axis
    family = "time"
    var: str
    rate: str
    axis: Dim  #: what it marches along
    instance_class = IntegratorInstance

    @classmethod
    def along(cls, axis, var, rate, *, min=None, max=None, tag=None, active=True):
        """the integrator of `var` along `axis` at `rate` (`engforge.dims.Dim.integrate`)"""
        at = f"{axis.name}.integrate({var!r})"
        new_name = f"TRANSIENT_{var}_{rate}".replace(".", "_")
        new_dict = dict(
            name=new_name,
            var=var,
            rate=given(rate, at, "rate"),
            active=active,
            axis=axis,
            limits=sides(at, min=min, max=max),
            tags=own_tags(tag),
        )
        return cls._setup_cls(new_name, new_dict)

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """the integrated var must be an int or float field and the rate a field or a numeric
        property, through what the object being built holds (graph.check_declaration)"""
        from engforge.problem.graph import graph

        graph.check_declaration(instance, cls)


#: the time axis, in seconds: `Time.integrate(var, rate)` declares an integrator in time
Time = Dim.define_axis("time", units="s")
