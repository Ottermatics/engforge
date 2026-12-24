from engforge.attributes import ATTR_BASE, AttributeInstance, takes_keywords
from engforge.dims import Dim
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
    mode: str
    var: str
    rate: str
    #: the axis the integrator marches along (`Time` unless another is given)
    axis = None
    constraints: list
    instance_class = IntegratorInstance

    @classmethod
    def integrate(
        cls,
        var: str,
        rate: "system_property",
        mode: str = "euler",
        active=True,
        tag=None,
        axis=None,
    ):
        """Defines an ODE like integrator: `var` changes along `axis` (default `Time`) at `rate`.

        Input should be of strings to look up the particular property or field
        """
        # Create A New Signals Class
        new_name = f"TRANSIENT_{mode}_{var}_{rate}".replace(".", "_")
        # new_name = new_name
        new_dict = dict(
            mode=mode,
            name=new_name,
            var=var,
            rate=rate,
            active=active,
            axis=axis if axis is not None else Time,
            constraints=[],
            tags=own_tags(tag),
        )
        return cls._setup_cls(new_name, new_dict)

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """the integrated var must be an int or float field and the rate a field or a numeric
        property, through what the object being built holds (graph.check_declaration)"""
        from engforge.problem.graph import graph

        graph.check_declaration(instance, cls)

    @classmethod
    @takes_keywords
    def add_var_constraint(cls, value, kind="min", *, tag=None, active=True):
        """a limit of the integrated state: a march holds the state within its limits. Its rate is 0
        where the state is at or past its min and the rate is negative, or at or past its max and the
        rate is positive, and the state is written into its field within them
        (`problem.drivers.integral_rate`). It goes with its state: a problem that has the state has its
        limits, one with a tag where it asks for it. It is declared in the class body, after its
        integrator: a built one takes no other.

        :param value: a number, or a function of the integrator's system, f(system)
        :param kind: "min" or "max"
        :param tag: the names a problem asks for this limit by; ``active=False``: it is there only where
            ``tags=`` gives its path (``x.min``)
        """
        cls._add_limit(value, kind, tag, active)


#: the time axis, in seconds: `Time.integrate(var, rate)` declares an integrator in time
Time = Dim.define_axis("time", units="s")
