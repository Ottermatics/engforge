"""Axes of the physical basis.

An axis has a name and a unit. `engforge.Time` is the axis ``"time"``, in seconds. Define another
with ``X = Dim.define_axis("x", units="m")`` and look it up with ``Dim("x")``. An integrator marches
along an axis with ``X.integrate(var, rate)`` (``Time.integrate(...)`` for time).
"""

from engforge.attributes import takes_keywords

__all__ = ["Dim"]


class Dim:
    """a named axis with its unit. There is one object per name: defining a name again with the
    same unit returns the axis already defined; with another unit it raises."""

    __slots__ = ("name", "units")
    _registry = {}

    def __new__(cls, name):
        try:
            return cls._registry[name]
        except (KeyError, TypeError):
            raise KeyError(
                f"no axis named {name!r}: define it first with Dim.define_axis({name!r}, units=...)"
            ) from None

    @classmethod
    def define_axis(cls, name: str, units: str = None) -> "Dim":
        """the axis `name` in `units` (a unit string such as ``"m"``; None for an axis without one)"""
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"an axis is named by a string, got {name!r}")
        name = name.strip()
        if units is not None:
            if not isinstance(units, str) or not units.strip():
                raise TypeError(f"units= takes a unit string such as 'm', got {units!r}")
            units = units.strip()
        have = cls._registry.get(name)
        if have is not None:
            if have.units != units:
                raise ValueError(
                    f"the axis {name!r} is defined in {have.units!r}; it cannot be defined again "
                    f"in {units!r}"
                )
            return have
        axis = object.__new__(cls)
        axis.name = name
        axis.units = units
        cls._registry[name] = axis
        return axis

    @takes_keywords
    def integrate(self, var: str, rate, *, min=None, max=None, tag=None, active=True):
        """declare an integrator that marches `var` along this axis at `rate`: the derivative of `var` along
        the axis is `rate`, a path to a field or a property, or a function (system, problem)

        :param min: a march holds `var` at or above it (`engforge.limits`: a number, a path or an expression
            of paths, a function): where `var` is at it and its rate is negative, its rate is 0
        :param max: a march holds `var` at or below it
        :param tag: the names a problem asks for it by (``simulate(tags=...)``); without one it is in every
            problem"""
        from engforge.attr_dynamics import Integrator

        return Integrator.along(self, var, rate, min=min, max=max, tag=tag, active=active)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (Dim, (self.name,))

    def __repr__(self):
        return f"Dim({self.name!r}, units={self.units!r})"
