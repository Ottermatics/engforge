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

from engforge._testing_components import *

from scipy.optimize import curve_fit, least_squares
import numpy as np

import attrs


class TestFilterSystem(unittest.TestCase):
    def setUp(self):
        self.af = Airfilter()

    def test_a_throttle_sweep_records_a_row_per_point(self):
        N = 10
        self.af.solve(throttle=np.linspace(0, 1, N), combos="*", slv_vars="*", revert=True)()

        df = self.af.dataframe
        self.assertEqual(df.shape[0], N)

        dfv = self.af.dataframe_variants
        self.assertEqual(dfv.shape[0], N)
        self.assertIn("w", dfv.columns)
        self.assertIn("throttle", dfv.columns)

        dfc = self.af.dataframe_constants
        self.assertIsInstance(dfc, dict)

        self.assertEqual(df.shape[1], len(dfc) + dfv.shape[1])


# A runnable version of this model lives in examples/air_filter.py
