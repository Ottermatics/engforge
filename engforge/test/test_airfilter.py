"""tests airfilter system operation by solving for airflow between filter and and fan"""

import unittest

from engforge.configuration import forge
from engforge.system import System
from engforge.components import Component
from engforge.attr_dynamics import Time
from engforge.attr_solver import Solver
from engforge.attr_signals import Signal
from engforge.attr_slots import Slot
from engforge.properties import *
from engforge.attr_plotting import *
from engforge.analysis import Analysis

from engforge._testing_components import *

from scipy.optimize import curve_fit, least_squares
import numpy as np

import attrs

# plotting is an optional extra ([viz]); flow_curve() needs it at call time
try:
    import matplotlib  # noqa: F401
    import seaborn  # noqa: F401

    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False


class TestFilterSystem(unittest.TestCase):
    def setUp(self):
        self.af = Airfilter()

    def test_plot(self):
        N = 10
        self.af.solve(throttle=np.linspace(0, 1, N), combos="*", slv_vars="*", revert=True)()
        if HAS_VIZ:
            fig = self.af.flow_curve()
            self.assertIsNotNone(fig)

        df = self.af.dataframe
        self.assertEqual(df.shape[0], N)

        dfv = self.af.dataframe_variants
        self.assertEqual(dfv.shape[0], N)
        self.assertIn("w", dfv.columns)
        self.assertIn("throttle", dfv.columns)

        dfc = self.af.dataframe_constants
        self.assertIsInstance(dfc, dict)

        self.assertEqual(df.shape[1], len(dfc) + dfv.shape[1])


@unittest.skipUnless(HAS_VIZ, "stored-plot capture requires the [viz] extra")
class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.af = AirFilterAnalysis()

    def test_plot(self):
        self.af.run(throttle=np.linspace(0, 1, 10), combos="*", slv_vars="*")
        fig = self.af.system.flow_curve()
        ofig = self.af._stored_plots["airfilteranalysis.airfilter.flow_curve"]
        print(fig)
        print(ofig)

        self.assertIsNotNone(fig)
        self.assertIsNotNone(ofig)


# A runnable version of this model (with plots + reporters) lives in
# examples/air_filter.py
