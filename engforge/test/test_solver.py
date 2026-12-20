import unittest
from engforge._testing_components import *
from engforge.problem import Scope
import itertools


indep = "*x,*y,*z"
indep_l = indep.split(",")


import pprint


class SingleCompSolverTest(unittest.TestCase):
    inequality_min = -1e-6

    def setUp(self) -> None:
        self.sc = CubeSystem(comp=CubeComp())

    def test_exec_results(self):
        extra = dict(combos=indep_l, slv_vars=indep, activate=[], only_active=True)
        o = self.sc.solve(**extra)()["output"][0]
        self.assertDictEqual(o["Xstart"], o["Xans"])

    def test_run_results(self):
        """test that inputs stay the same when no objecives present"""
        extra = dict(combos=indep, slv_vars=indep_l, activate=[], only_active=True)

        scx, scy, scz = self.sc.x, self.sc.y, self.sc.z
        sccx, sccy, sccz = self.sc.comp.x, self.sc.comp.y, self.sc.comp.z
        vray = [scx, scy, scz, sccx, sccy, sccz]

        o = self.sc.solve(**extra, revert=True)()

        # dfray = self.sc.dataframe[['x','y','z','comp_x','comp_y','comp_z']].iloc[0].values
        # self.assertFalse(np.all(dfray==vray),msg=f'{dfray}\n{vray}')

        scx, scy, scz = self.sc.x, self.sc.y, self.sc.z
        sccx, sccy, sccz = self.sc.comp.x, self.sc.comp.y, self.sc.comp.z
        v2ray = [scx, scy, scz, sccx, sccy, sccz]

        self.assertTrue(np.all(vray == v2ray), msg="revert values changed!")

    def test_comp_method_equivalence(self):
        objs = {"obj_eff": ["eff", "effF"], "obj_size": ["size", "sizeF"]}
        cons = {
            "ineq_cost": ["costA", "costF", "costP"],
            "ineq_length": ["lenA", "lenF", "lenP"],
        }

        for ok, ck in itertools.product(objs, cons):
            attempts = []
            for var in objs[ok]:
                for con in cons[ck]:
                    extra = dict(
                        combos=[ok, ck, "min_len"],
                        slv_vars=indep,
                        activate=[var, con],
                        only_active=True,
                        both_match=False,
                    )
                    o = self.sc.solve(**extra)()["output"][0]
                    attempts.append(o)

            # check for equivalence
            a0 = attempts[0]
            for atmpt in attempts[1:]:
                ak1 = a0["Xans"]
                ak2 = atmpt["Xans"]
                self.assertEqual(set(ak1), set(ak2))
                for k in ak1:
                    self.assertAlmostEqual(ak1[k], ak2[k], places=4)

    def test_system_execute(self):
        """check the system solver methods work as expected (objectives are optimized)"""
        extra = dict(
            combos="volume,height,min_len,total_*",
            slv_vars=indep,
            activate=[],
            only_active=True,
            both_match=False,
        )

        # (each solve keeps its answer: the second starts from the first's)
        H = self.sc.solve(**extra, weights={"hght": 1, "obj": 0})()["output"][0]
        V = self.sc.solve(**extra, weights={"hght": 0, "obj": 1})()["output"][0]

        self.assertGreater(H["Yobj"]["hght"], V["Yobj"]["hght"])
        self.assertGreater(V["Yobj"]["obj"], H["Yobj"]["obj"])

    def test_system_run(self):
        """check the system solver methods work as expected (objectives are optimized)"""
        extra = dict(
            combos="volume,height,min_len,total_*",
            slv_vars=indep,
            activate=[],
            only_active=True,
            both_match=False,
        )

        H = self.sc.solve(**extra, weights={"hght": 1, "obj": 0}, revert=True)()["output"][0]
        V = self.sc.solve(**extra, weights={"hght": 0, "obj": 1}, revert=True)()["output"][0]

        self.assertGreater(H["Yobj"]["hght"], V["Yobj"]["hght"])
        self.assertGreater(V["Yobj"]["obj"], H["Yobj"]["obj"])

    def test_system_eval(self):
        """eval runs the system at its inputs without solving: solver options are refused and the
        unknowns stay where they are"""
        from engforge.problem import IllegalArgument

        with self.assertRaises(IllegalArgument):
            self.sc.eval(slv_vars=indep, weights={"hght": 1, "obj": 0})()
        start = (self.sc.x, self.sc.y, self.sc.z)
        res = self.sc.eval(combos="volume,height,min_len,total_*")()
        row = res.dataframe.iloc[0]
        self.assertEqual((row["x"], row["y"], row["z"]), start)
        self.assertEqual((self.sc.x, self.sc.y, self.sc.z), start)


# NOTE: a block of commented 0.x-era SliderCrank selection/run-matrix tests used
# to sit here. What they were reaching for is covered live now: the input matrix
# by test_input_groups.py, selection algebra by SolverRefSelection above and
# test_problem.py (ref_attrs selection), constraint satisfaction by
# test_slider_crank.py.
