from engforge._testing_components import *

import numpy as np
import unittest


class TestDynamics(unittest.TestCase):
    def test_dynamics(self, endtime=10, dt=0.01):
        dc = DynamicComponent()
        ds = DynamicSystem(comp=dc)

        min_kw = {"normalize": np.array([1 / 1000])}
        df = ds.simulate(dt, endtime, run_solver=False).dataframe

        # ax = df.plot("time", ["x", "comp_x", "trns_x", "comp_x0"])
        # # ax.set_ylim(-1,5)
        # ax2 = ax.twinx()
        # ax2.plot(df.time, df.a, "r--", label="acl")
        # ax2.plot(df.time, df["trns_a"], "b--", label="trans_acl")
        # ax2.plot(df.time, df["spring_accel"], "c--", label="spring_acl")
        # ax2.legend()

        self.assertGreaterEqual(df["time"].max(), endtime - dt)

    def test_steady_state(self):
        """dxdt=0 steady state, scoped to the matrix-dynamics states (the
        structurally consistent subset): every rate drives to zero and the
        spring settles at its natural length x0."""
        dc = DynamicComponent()
        ds = DynamicSystem(comp=dc)

        ans = ds.solve(dxdt=0, combos="time", slv_vars="x,v,comp.x,comp.v")
        output = ans["output"][0]
        self.assertTrue(output["success"])

        all_rate_res = output["Ycon"]
        for rkey, rate_res in all_rate_res.items():
            self.assertAlmostEqual(
                rate_res, 0, places=3, msg=f"Rate {rkey} is not zero"
            )
        self.assertAlmostEqual(ds.comp.x, dc.x0, places=5)

    def test_steady_state_full_mode_reports_failure(self):
        """the FULL 'time' mode adds trns: a double-integrator position
        (trns.x, free at steady state) and a rate equation on an undriven
        field (trns.a, its driver signal isn't tagged for 'time'). The solve
        reports non-success instead of a masked least-squares pass."""
        ds = DynamicSystem(comp=DynamicComponent())
        ans = ds.solve(dxdt=0, combos="time")
        self.assertFalse(ans["output"][0]["success"])
