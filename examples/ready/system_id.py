"""Identify a spring-mass-damper from a recorded trace — class 7, system identification

A test rig shakes a mass on a spring and damper with a known sine force, and its displacement is
recorded. What stiffness k and damping c make the model reproduce that recording? The model marches
the same force over the same 10 s; the misfit is the integral of the squared difference between the
model's x and the recorded x, carried as a state (err) so the march itself computes it. The fit is
an optimization over a whole march: every evaluation of (k, c) is one simulate.

What changed from today's interface:
- The fit is one problem with its unknowns (`vars="k,c"`) and objective (`obj="err"`) named at the
  call. Opened as a block, the solve lays out one `simulate`; each evaluation of (k, c) runs the
  march from the block's recorded state and reads err at its end (XI.9). Today the march sits in a
  procedure or a scipy loop outside the model, and the misfit is summed by hand from the rows.
- The recording is a component the rig holds; it answers the measured x at the rig's clock
  (`self.time`), so the misfit is an ordinary property integrated like any rate.

Not ready yet:
- Today `rig.solve(vars="k,c", obj="err")` runs before the block is entered (Python evaluates the
  call first) and raises "AssertionError: bad input vars" (solveable.py:275): a verb takes no
  vars=/obj=, and the Result it returns is no context manager; needs XI.9 (nested problems).
"""

import numpy

from engforge import System, Component, forge, field, Slot, Solver, Time
from engforge.properties import system_property


@forge
class Recording(Component):
    """a measured displacement trace; tuples, so they stay out of the recorded rows"""

    t_rec: tuple = field(default=(0.0, 1.0))  # when each sample was taken, s
    x_rec: tuple = field(default=(0.0, 0.0))  # the measured displacement, m

    @system_property
    def x_meas(self) -> float:
        """the recording at the clock, interpolated between samples"""
        return float(numpy.interp(self.time, self.t_rec, self.x_rec))


@forge
class Rig(System):
    """a mass on a spring and a damper, forced by a sine; err integrates the misfit to the recording"""

    m: float = field(default=1.0)  # mass, kg
    k: float = field(default=6.0)  # stiffness, N/m (a start, not the answer)
    c: float = field(default=0.2)  # damping, N s/m (a start)
    F0: float = field(default=1.0)  # force amplitude, N
    w_f: float = field(default=2.0)  # forcing frequency, rad/s

    x: float = field(default=0.0)  # displacement, m
    v: float = field(default=0.0)  # velocity, m/s
    err: float = field(default=0.0)  # integral of the squared misfit, m^2 s

    rec: Recording = Slot.define(Recording)

    move = Time.integrate("x", "v")
    accelerate = Time.integrate("v", "acc")
    misfit = Time.integrate("err", "sq_err")

    # the bounds of what the fit may move; naming "k,c" at the call makes them the unknowns
    stiff = Solver.declare_var("k", combos="fit")
    stiff.add_var_constraint(1.0, kind="min", combos="fit")
    stiff.add_var_constraint(50.0, kind="max", combos="fit")
    damp = Solver.declare_var("c", combos="fit")
    damp.add_var_constraint(0.0, kind="min", combos="fit")
    damp.add_var_constraint(5.0, kind="max", combos="fit")

    @system_property
    def force(self) -> float:
        return self.F0 * numpy.sin(self.w_f * self.time)

    @system_property
    def acc(self) -> float:
        return (self.force - self.k * self.x - self.c * self.v) / self.m

    @system_property
    def sq_err(self) -> float:
        return (self.x - self.rec.x_meas) ** 2


def rig(t_rec, x_rec, **kw) -> Rig:
    """a rig holding the recording (t_rec, x_rec)"""
    return Rig(rec=Recording(t_rec=tuple(t_rec), x_rec=tuple(x_rec)), **kw)


def identify(r: Rig) -> tuple:
    """the (k, c) whose march over the recording's 10 s misses it least; kept on the rig"""
    with r.solve(vars="k,c", obj="err") as fit:
        fit.simulate(endtime=10.0, dt=0.05)
    return r.k, r.c


if __name__ == "__main__":
    # the recording comes from the test bench, which makes it by its own integration of a rig
    # whose k and c only it knows; the model never sees them
    from engforge.test.ready.test_system_id import recorded_trace

    t_rec, x_rec = recorded_trace()
    k, c = identify(rig(t_rec, x_rec))
    print(f"identified: k = {k:.6f} N/m, c = {c:.6f} N s/m")
