import unittest
import numpy as np

from engforge._testing_components import *


class TestSliderCrank(unittest.TestCase):
    def test_optimization(self):
        sc = SliderCrank()

        out = sc.solve(combos="design", slv_vars="*", revert=True)()

    def test_design_multiobj(self):
        sc = SliderCrank()

        out = sc.solve(combos="design,*goal,*sym", slv_vars="*", k_spring=10)()

        out = out["output"][0]
        Yobj = set(out["Yobj"])
        self.assertEqual(set(("sym_slv",)), Yobj)

        self.assertAlmostEqual(sc.dx_goal, 0.0, places=3)
        self.assertAlmostEqual(sc.ds_goal, 0.0, places=3)


# BUG:
# ======================================================================
# FAIL: test_design_objs (test_slider_crank.TestSliderCrank)
# ----------------------------------------------------------------------
# Traceback (most recent call last):
#   File "/mnt/c/Users/Sup/Ottermatics Dropbox/Ottermatics/engforge/engforge/test/test_slider_crank.py", line 34, in test_design_objs
#     self.assertEqual(set(('sym_slv',)),Yobj)
# AssertionError: Items in the second set but not the first:
# 'cost_slv'
#     def test_design_objs(self):
#         sc = SliderCrank()
#
#         out = sc.solve(combos='design,*goal,*sym,*cost',slv_vars='*',k_spring=10)
#
#         out = out['output'][0]
#         Yobj = set(out['Yobj'])
#         self.assertEqual(set(('sym_slv',)),Yobj)
#
#         self.assertAlmostEqual(sc.dx_goal,0.0,places=3)
#         self.assertAlmostEqual(sc.ds_goal,0.0,places=3)
