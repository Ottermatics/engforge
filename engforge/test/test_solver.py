from engforge.binding import bind
import unittest
from engforge._testing_components import *
from engforge.problem_context import ProblemExec
import itertools


indep = "*x,*y,*z"
indep_l = indep.split(",")


class SolverRefSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.sc = CubeSystem()

    def test_comps_solver_act(self):
        inv = "ineq_cost,ineq_length,min_len" + "," + indep
        acts = ["*costA", "*lenA"]
        for act in [True, False]:
            for cmb in [inv, inv.split(",")]:
                extra = dict(
                    combos=cmb,
                    slv_vars="*",
                    activate=acts if act else None,
                    only_active=act,
                )
                info = bind(self.sc, extra).solver["attrs"]
                ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
                self.assertEqual(set(info["solver.var"]), ans)
                self.assertEqual(set(info["dynamics.state"]), ans)
                self.assertEqual(set(info["dynamics.rate"]), ans)

                empt = ["solver.eq", "solver.obj", "time", "slot", "signal"]
                for emp in empt:
                    self.assertEqual(info[emp], {})

                if act:
                    ineq = {"comp.lenA", "comp.costA", "costA", "lenA"}
                    self.assertEqual(set(info["solver.ineq"]), ineq)

    def test_comps_solver_obj(self):
        inv = "obj_size,ineq_cost,ineq_length,min_len" + "," + indep
        acts = ["*costA", "*lenA"]
        aacts = ["*costA", "*lenA", "*size"]
        for act in [True, False]:
            for cmb in [inv, inv.split(",")]:
                actv = acts if act else aacts
                extra = dict(combos=cmb, slv_vars="*", activate=actv, only_active=True)
                info = bind(self.sc, extra).solver["attrs"]
                ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
                self.assertEqual(set(info["solver.var"]), ans)
                self.assertEqual(set(info["dynamics.state"]), ans)
                self.assertEqual(set(info["dynamics.rate"]), ans)

                ineq = {"comp.lenA", "comp.costA", "costA", "lenA"}
                self.assertEqual(set(info["solver.ineq"]), ineq)

                empt = ["solver.eq", "time", "slot", "signal"]
                for emp in empt:
                    self.assertEqual(info[emp], {})

                if not act:
                    obj = {"size", "comp.size"}
                    self.assertEqual(set(info["solver.obj"]), obj)
                else:
                    self.assertEqual(set(info["solver.obj"]), set())

    def test_sys_solver(self):
        # test combos
        inv = "volume,height,min_len,total_*" + "," + indep
        for act in [True, False]:
            for cmb in [inv, inv.split(",")]:
                extra = dict(
                    combos=cmb,
                    slv_vars=indep + ",hght,obj,*sys*",
                    activate=[],
                    only_active=act,
                )
                info = bind(self.sc, extra).solver["attrs"]
                ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
                self.assertEqual(set(info["solver.var"]), ans)
                self.assertEqual(set(info["dynamics.state"]), ans)
                self.assertEqual(set(info["dynamics.rate"]), ans)

                obj = {"hght", "obj"}
                self.assertEqual(set(info["solver.obj"]), obj)
                ineq = {"sys_budget", "sys_length"}
                self.assertEqual(set(info["solver.ineq"]), ineq)

                empt = ["solver.eq", "time", "slot", "signal"]
                for emp in empt:
                    self.assertEqual(info[emp], {})

    def test_xyz_var_only(self):
        """only xyz via vars"""
        inv = indep
        for act in [True, False]:
            for cmb in [inv, inv.split(",")]:
                extra = dict(combos=None, slv_vars=cmb, only_active=act)
                info = bind(self.sc, extra).solver["attrs"]
                ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
                self.assertEqual(set(info["solver.var"]), ans)
                self.assertEqual(set(info["dynamics.state"]), ans)
                self.assertEqual(set(info["dynamics.rate"]), ans)

                empt = [
                    "solver.eq",
                    "solver.ineq",
                    "solver.obj",
                    "time",
                    "slot",
                    "signal",
                ]
                for emp in empt:
                    self.assertEqual(info[emp], {})

    def test_xyz_combo_only(self):
        """only xyz via combos"""
        inv = "x,y,z"
        for act in [True, False]:
            for cmb in [inv, inv.split(",")]:
                extra = dict(combos=None, slv_vars=indep, only_active=act)
                info = bind(self.sc, extra).solver["attrs"]
                ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
                self.assertEqual(set(info["solver.var"]), ans)
                self.assertEqual(set(info["dynamics.state"]), ans)
                self.assertEqual(set(info["dynamics.rate"]), ans)

                empt = [
                    "solver.eq",
                    "solver.ineq",
                    "solver.obj",
                    "time",
                    "slot",
                    "signal",
                ]
                for emp in empt:
                    self.assertEqual(info[emp], {})

    def test_xyz_act_nocombo(self):
        """activated aren't included because no combos are given"""
        extra = dict(
            combos=None,
            slv_vars=indep,
            activate=["*costA", "*lenA", "*size"],
            only_active=True,
        )

        info = bind(self.sc, extra).solver["attrs"]
        ans = {"x", "y", "z", "comp.x", "comp.y", "comp.z"}
        self.assertEqual(set(info["solver.var"]), ans)
        self.assertEqual(set(info["dynamics.state"]), ans)
        self.assertEqual(set(info["dynamics.rate"]), ans)

        empt = [
            "solver.eq",
            "solver.ineq",
            "solver.obj",
            "time",
            "slot",
            "signal",
        ]
        for emp in empt:
            self.assertEqual(info[emp], {})


import pprint


class SingleCompSolverTest(unittest.TestCase):
    inequality_min = -1e-6

    def setUp(self) -> None:
        self.sc = CubeSystem(comp=CubeComp())

    def test_exec_results(self):
        extra = dict(combos=indep_l, slv_vars=indep, activate=[], only_active=True)
        with ProblemExec(self.sc, extra) as pb:
            o = self.sc.execute(**extra)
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
                    o = self.sc.execute(**extra)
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

        H = self.sc.execute(**extra, weights={"hght": 1, "obj": 0})
        V = self.sc.execute(**extra, weights={"hght": 0, "obj": 1})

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

    def test_system_solver(self):
        """check the system solver methods work as expected (objectives are optimized)"""
        extra = dict(
            combos="volume,height,min_len,total_*",
            slv_vars=indep,
            activate=[],
            only_active=True,
            both_match=False,
        )

        H = self.sc.solver(**extra, weights={"hght": 1, "obj": 0})
        V = self.sc.solver(**extra, weights={"hght": 0, "obj": 1})

        self.assertGreater(H["Yobj"]["hght"], V["Yobj"]["hght"])
        self.assertGreater(V["Yobj"]["obj"], H["Yobj"]["obj"])

    def test_system_eval(self):
        """eval runs the system at its inputs without solving: solver options are refused and the
        unknowns stay where they are"""
        from engforge.problem_context import IllegalArgument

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
