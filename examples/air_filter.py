"""The flow-balance hello-world: a fan and a filter find the airflow `w` where
pressure rises and losses cancel (`sum_dP == 0`), swept over throttle.

Coupling is declared (two Signals), the unknown is declared (`w`), and the
closure is one equality residual -- no update() anywhere.
"""

from engforge.properties import system_property
from engforge import *

import numpy as np


@forge
class Fan(Component):
    n_frac: float = field(default=1)
    dp_design: float = field(default=100)
    w_design: float = field(default=2)

    @system_property
    def dP_fan(self) -> float:
        return self.dp_design * (self.n_frac * self.w_design) ** 2.0


@forge
class Filter(Component):
    w: float = field(default=0)
    k_loss: float = field(default=50)

    @system_property
    def dP_filter(self) -> float:
        return self.k_loss * self.w


@forge
class Airfilter(System):
    throttle: float = field(default=1)
    w: float = field(default=1)
    k_parasitic: float = field(default=0.1)

    fan: Fan = Slot.define(Fan)
    filt: Filter = Slot.define(Filter)

    set_fan_n = Signal.define("fan.n_frac", "throttle", mode="both")
    set_filter_w = Signal.define("filt.w", "w", mode="both")

    flow_var = Solver.declare_var("w", combos="flow")
    flow_var.add_var_constraint(0, "min", combos="flow")

    pr_eq = Solver.constraint_equality("sum_dP", 0, combos="flow")

    @system_property
    def dP_parasitic(self) -> float:
        return self.k_parasitic * self.w**2.0

    @system_property
    def sum_dP(self) -> float:
        return self.fan.dP_fan - self.dP_parasitic - self.filt.dP_filter


if __name__ == "__main__":
    fan = Fan()
    filt = Filter()
    af = Airfilter(fan=fan, filt=filt)
    change_all_log_levels(20, inst=af)  # info

    af.solve(throttle=list(np.arange(0.1, 1.1, 0.1)), combos="*")()

    df = af.dataframe

    # the physics check: opening the throttle must raise the balanced flow,
    # and every point must actually close its pressure residual
    w = df.w.values
    assert (np.diff(w) > 0).all(), f"flow should rise with throttle: {w}"
    resid = df["fan.dP_fan"].values - df.dP_parasitic.values - df["filt.dP_filter"].values
    assert np.abs(resid).max() < 1e-6, f"pressure residual not closed: {resid}"
    print(
        f"\nOK: {len(w)} throttle points, flow {w.min():.4f} -> {w.max():.4f}, "
        f"max |sum_dP| = {np.abs(resid).max():.2e}"
    )
