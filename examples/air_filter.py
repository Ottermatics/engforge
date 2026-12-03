"""The flow-balance hello-world: a fan and a filter find the airflow `w` where
pressure rises and losses cancel (`sum_dP == 0`), swept over throttle.

Coupling is declared (two Signals), the unknown is declared (`w`), and the
closure is one equality residual -- no update() anywhere.

Plotting + the CSV/plot reporters are OPTIONAL ([viz] extra) and only used by
__main__; the model itself imports core-only.
"""

from engforge.analysis import Analysis
from engforge.properties import system_property
from engforge import *

import numpy as np
import os, pathlib
import attrs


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

    flow_curve = Plot.define("throttle", "w", kind="lineplot", title="Flow Curve")

    @system_property
    def dP_parasitic(self) -> float:
        return self.k_parasitic * self.w**2.0

    @system_property
    def sum_dP(self) -> float:
        return self.fan.dP_fan - self.dP_parasitic - self.filt.dP_filter


@forge
class AirfilterAnalysis(Analysis):
    """Reports the air filter's results with its clean air delivery rate"""

    efficiency: float = attrs.field(default=0.95)

    @system_property
    def clean_air_delivery_rate(self) -> float:
        return self.system.w * self.efficiency


if __name__ == "__main__":
    # viz-only imports stay in __main__ so the model imports core-only
    from matplotlib.pylab import subplots
    from engforge.reporting import CSVReporter, DiskPlotReporter

    this_dir = str(pathlib.Path(__file__).parent)
    this_dir = os.path.join(this_dir, "airfilter_report")
    if not os.path.exists(this_dir):
        os.makedirs(this_dir, 0o754, exist_ok=True)

    csv = CSVReporter(path=this_dir, report_mode="daily")
    csv_latest = CSVReporter(path=this_dir, report_mode="single")

    plots = DiskPlotReporter(path=this_dir, report_mode="monthly")
    plots_latest = DiskPlotReporter(path=this_dir, report_mode="single")

    fan = Fan()
    filt = Filter()
    af = Airfilter(fan=fan, filt=filt)
    change_all_log_levels(20, inst=af)  # info

    # Make The Analysis
    sa = AirfilterAnalysis(
        system=af,
        table_reporters=[csv, csv_latest],
        plot_reporters=[plots, plots_latest],
    )

    # Run the analysis! Input passed to system
    sa.run(throttle=list(np.arange(0.1, 1.1, 0.1)), combos="*")

    # CSV's & Plots available in ./airfilter_report!
    af.solve(throttle=list(np.arange(0.1, 1.1, 0.1)), combos="*")

    df = af.dataframe

    # the physics check: opening the throttle must raise the balanced flow,
    # and every point must actually close its pressure residual
    w = df.w.values
    assert (np.diff(w) > 0).all(), f"flow should rise with throttle: {w}"
    resid = df["fan.dp_fan"].values - df.dp_parasitic.values - df["filt.dp_filter"].values
    assert np.abs(resid).max() < 1e-6, f"pressure residual not closed: {resid}"
    print(
        f"\nOK: {len(w)} throttle points, flow {w.min():.4f} -> {w.max():.4f}, "
        f"max |sum_dP| = {np.abs(resid).max():.2e}"
    )

    fig, (ax, ax2) = subplots(2, 1)
    # component columns are DOTTED (`filt.dp_filter`), so they need bracket
    # access — `format_columns` only lowercases, it does not flatten dots
    ax.plot(df.throttle * 100, df.w, "k--", label="flow")
    ax2.plot(df.throttle * 100, df["filt.dp_filter"], label="filter")
    ax2.plot(df.throttle * 100, df.dp_parasitic, label="parasitic")
    ax2.plot(df.throttle * 100, df["fan.dp_fan"], label="fan")
    ax.legend(loc="upper right")
    ax.set_title("flow")
    ax.grid()
    ax2.legend()
    ax2.grid()
    ax2.set_title(f"pressure")
    ax2.set_xlabel(f"throttle%")
