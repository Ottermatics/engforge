from engforge import *
import attrs

import numpy as np


@forge
class SpringMass(System):
    k: float = attrs.field(default=50)
    m: float = attrs.field(default=1)
    g: float = attrs.field(default=9.81)
    u: float = attrs.field(default=0.3)

    a: float = attrs.field(default=0)
    x: float = attrs.field(default=0.0)
    v: float = attrs.field(default=0.0)

    wo_f: float = attrs.field(default=1.0)
    Fa: float = attrs.field(default=10.0)

    x_neutral: float = attrs.field(default=0.5)

    res = Solver.constraint_equality("sumF")
    var_a = Solver.declare_var("a", combos="a", active=False)
    var_b = Solver.declare_var("u", combos="u", active=False)
    var_b.add_var_constraint(0.0, kind="min")
    var_b.add_var_constraint(1.0, kind="max")

    vtx = Time.integrate("v", "accl")
    xtx = Time.integrate("x", "v")
    xtx.add_var_constraint(0, kind="min")

    pos = Trace.define(y="x", y2=["v", "a"])

    @system_property
    def dx(self) -> float:
        return self.x_neutral - self.x

    @system_property
    def Fspring(self) -> float:
        return self.k * self.dx

    @system_property
    def Fgrav(self) -> float:
        return self.g * self.m

    @system_property
    def Faccel(self) -> float:
        return self.a * self.m

    @system_property
    def Ffric(self) -> float:
        return self.u * self.v

    @system_property
    def sumF(self) -> float:
        return self.Fspring - self.Fgrav - self.Faccel - self.Ffric + self.Fext

    @system_property
    def Fext(self) -> float:
        return self.Fa * np.cos(self.time * self.wo_f)

    @system_property
    def accl(self) -> float:
        return self.sumF / self.m


if __name__ == "__main__":
    # Compare damping u=0 vs u=0.1 in free vibration.
    #
    # simulate() runs one transient per input point: a list input sweeps.
    # The Result maps {"input_sets": {i: point}, "output": {i: dataframe}}.
    DT, END = 0.01, 10.0

    sm = SpringMass(x=0.5, v=0.0, Fa=0)  # free vibration about x_eq
    res = sm.simulate(dt=DT, endtime=END, u=[0.0, 0.1])()

    pts, outs = res["input_sets"], res["output"]
    print(f"\nran {len(pts)} transients (one per damping value):\n")
    print(f"{'case':>4} {'u':>5} {'late amplitude':>15}")

    amp = {}
    for i in sorted(pts):
        df = outs[i]
        x = df["x"].values
        late = x[int(0.75 * len(x)) :]  # last quarter of the march
        a = float(late.max() - late.min())
        amp[pts[i]["u"]] = a
        print(f"{i:>4} {pts[i]['u']:>5} {a:>15.5f}")

    # friction must bleed amplitude out: the damped case oscillates less late on
    assert amp[0.1] < amp[0.0], f"damping should decay the oscillation: {amp}"
    print(
        f"\nOK: damped late amplitude {amp[0.1]:.5f} < undamped {amp[0.0]:.5f}"
        f" ({len(pts)} transients via simulate, one dataframe each)."
    )
