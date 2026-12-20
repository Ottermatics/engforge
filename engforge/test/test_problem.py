import unittest
from engforge.problem import Scope
from engforge.problem.graph import graph
from engforge.system import System, forge
from engforge._testing_components import *
import random


@forge(auto_attribs=True)
class SimpleContext(System):
    one: int = 1
    two: int = 2

    def set_rand(self):
        self.one = random.random()
        self.two = random.random()

    def __str__(self):
        return f"{self.one}_{self.two}"


chk = lambda d, k: set(d.get(k)) if k in d else set()


class TestSession(unittest.TestCase):
    """Test lifecycle of a problem and IO of the context"""

    def test_each_run_opens_a_session_of_its_own(self):
        sm = SpringMass(Fa=0, u=5)
        pb = sm.solve(dxdt=0, combos="time", revert=True)
        with pb:
            ssid = graph.innermost(sm).session_id
        with pb:
            trid = graph.innermost(sm).session_id
        self.assertNotEqual(ssid, trid, "Session ID should change after a run")
        self.assertIsNone(graph.innermost(sm))
        self.assertNotIn("_last_context", sm.__dict__)  # the system keeps no last problem

    def test_a_transient_opens_a_session_of_its_own(self):
        sm = SpringMass(Fa=0, u=5)
        with sm.solve(dxdt=0, combos="time", revert=True):
            ssid = graph.innermost(sm).session_id
        with sm.simulate(dt=0.01, endtime=0.1):
            trid = graph.innermost(sm).session_id
        self.assertNotEqual(ssid, trid, "Session ID should change after a run")

    def test_slide_crank_empty(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(sm, {"combos": "", "slv_vars": "", "dxdt": None})
        atx = pbx.plan.ref_attrs
        self.assertEqual(chk(atx, "solver.var"), set())
        self.assertEqual(chk(atx, "solver.obj"), set())
        self.assertEqual(chk(atx, "solver.ineq"), set())
        self.assertEqual(chk(atx, "solver.eq"), set())

        cons = pbx.plan.constraints
        self.assertEqual(cons["constraints"], [])
        self.assertEqual(len(cons["bounds"]), len(atx["solver.var"]))

    def test_slide_crank_dflt(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(sm, {"dxdt": None})
        atx = pbx.plan.ref_attrs
        self.assertEqual(chk(atx, "solver.var"), set())
        self.assertEqual(chk(atx, "solver.obj"), set())
        self.assertEqual(chk(atx, "solver.ineq"), set())
        self.assertEqual(chk(atx, "solver.eq"), set())

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 0)
        self.assertEqual(len(cons["bounds"]), 0)

    def test_slide_crank_design(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(sm, {"combos": "design,cost", "dxdt": None})
        atx = pbx.plan.ref_attrs
        self.assertEqual(
            chk(atx, "solver.var"),
            set(("Lo", "Rc", "Ro", "x_offset", "y_offset")),
        )
        self.assertEqual(chk(atx, "solver.obj"), set(("cost_slv",)))
        self.assertEqual(
            chk(atx, "solver.ineq"),
            set(("crank_pos_slv", "gear_pos_slv", "motor_pos_slv")),
        )
        self.assertEqual(chk(atx, "solver.eq"), set(()))

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 4)
        self.assertEqual(len(cons["bounds"]), 5)

    def test_slide_crank_design_one_match(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(sm, {"combos": "design", "dxdt": None, "both_match": False})
        atx = pbx.plan.ref_attrs
        self.assertEqual(
            chk(atx, "solver.var"),
            set(("Lo", "Rc", "Ro", "x_offset", "y_offset", "X_spring_center")),
        )
        self.assertEqual(chk(atx, "solver.obj"), set(("cost_slv", "sym_slv")))
        self.assertEqual(
            chk(atx, "solver.ineq"),
            set(("crank_pos_slv", "gear_pos_slv", "motor_pos_slv", "size")),
        )
        self.assertEqual(chk(atx, "solver.eq"), set(("gear_speed_slv", "range_slv")))

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 7)
        self.assertEqual(len(cons["bounds"]), 6)

    def test_slide_crank_design_slv_design(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(sm, {"combos": "design", "slv_vars": "*slv", "dxdt": None})
        atx = pbx.plan.ref_attrs
        self.assertEqual(chk(atx, "solver.var"), set())
        self.assertEqual(chk(atx, "solver.obj"), set(()))
        self.assertEqual(
            chk(atx, "solver.ineq"),
            set(("crank_pos_slv", "gear_pos_slv", "motor_pos_slv")),
        )
        self.assertEqual(chk(atx, "solver.eq"), set(()))

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 3)
        self.assertEqual(len(cons["bounds"]), 0)

    def test_slide_crank_design_slv(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(
            sm,
            {
                "combos": "design,cost,speed_goal,range_goal",
                "ign_combos": "max*",
                "slv_vars": "*slv",
                "dxdt": None,
            },
        )
        atx = pbx.plan.ref_attrs
        self.assertEqual(chk(atx, "solver.var"), set())
        self.assertEqual(chk(atx, "solver.obj"), set(("cost_slv",)))
        self.assertEqual(
            chk(atx, "solver.ineq"),
            set(("crank_pos_slv", "gear_pos_slv", "motor_pos_slv")),
        )
        self.assertEqual(chk(atx, "solver.eq"), set(("gear_speed_slv", "range_slv")))

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 5)
        self.assertEqual(len(cons["bounds"]), len(atx["solver.var"]))

    def test_slide_crank_design_slv_one_match(self):
        sm = SliderCrank(Tg=0)
        pbx = Scope(
            sm,
            {
                "combos": "design",
                "ign_combos": "max*",
                "slv_vars": "*slv",
                "dxdt": None,
                "both_match": False,
            },
        )
        atx = pbx.plan.ref_attrs
        self.assertEqual(
            chk(atx, "solver.var"),
            set(("Lo", "Rc", "Ro", "x_offset", "y_offset")),
        )
        self.assertEqual(chk(atx, "solver.obj"), set(("cost_slv", "sym_slv")))
        self.assertEqual(
            chk(atx, "solver.ineq"),
            set(("crank_pos_slv", "gear_pos_slv", "motor_pos_slv")),
        )
        self.assertEqual(chk(atx, "solver.eq"), set(("gear_speed_slv", "range_slv")))

        cons = pbx.plan.constraints
        self.assertEqual(len(cons["constraints"]), 6)
        self.assertEqual(len(cons["bounds"]), len(atx["solver.var"]))

    def test_slide_crank_add_var(self):
        sc = SliderCrank()
        out = sc.solve(
            combos="design,speed_goal,range_goal",
            slv_vars="*",
            add_vars="*gear*",
            both_match=False,
        )()
        # self.assertEqual(len(out['gear_speed_slv']),0)
        print(out)


class TestContextExits(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertEqual(graph.active, [], msg="not cleaned!")

    def test_error_exit(self):
        tst = SimpleContext()

        class TestError(Exception):
            pass

        with self.assertRaises(TestError):  # we should get an error
            with Scope(tst) as pb1:
                tst.set_rand()
                with Scope(tst) as pb2:
                    tst.set_rand()
                    with Scope(tst) as pb3:
                        tst.set_rand()
                        raise TestError(
                            "pocket-sand"
                        )  # TODO: INSERT KING OF THE HILL REFERENCE
        self.assertEqual(graph.active, [])

    def test_context_singularity(self):
        tst = SimpleContext()

        with Scope(tst) as pb1:
            self.assertIs(pb1, graph.innermost(tst))
            self.assertTrue(pb1.entered)
            self.assertFalse(pb1.exited)
            with Scope(tst) as pb2:
                self.assertIs(pb1, pb2)
                self.assertTrue(pb1.entered)
                self.assertFalse(pb1.exited)
                with Scope(tst) as pb3:
                    self.assertIs(pb1, pb3)
                    self.assertTrue(pb3.entered)
                    self.assertFalse(pb3.exited)
        self.assertIsNone(graph.innermost(tst))
        self.assertTrue(pb1.entered)
        self.assertTrue(pb1.exited)

    def test_exit_with_state(self):
        tst = SimpleContext()

        with Scope(tst) as pb1:
            tst.set_rand()
            mid_one = tst.one
            mid_two = tst.two
            with Scope(tst) as pb2:
                tst.set_rand()
                final_one = tst.one
                final_two = tst.two
                with Scope(tst, revert=False) as pb3:  # (it keeps what it changed)
                    tst.set_rand()
                    final_one = tst.one
                    final_two = tst.two
                self.assertEqual(tst.one, final_one)
                self.assertEqual(tst.two, final_two)
            self.assertEqual(tst.one, mid_one)
            self.assertEqual(tst.two, mid_two)
        self.assertEqual(tst.one, 1)
        self.assertEqual(tst.two, 2)

    def test_exit_and_revert(self):
        tst = SimpleContext()

        with Scope(tst) as pb1:
            tst.set_rand()
            mid_one = tst.one
            mid_two = tst.two
            with Scope(tst) as pb2:
                tst.set_rand()
                final_one = tst.one
                final_two = tst.two
                with Scope(tst) as pb3:  # (a block puts back what it changed)
                    tst.set_rand()
                self.assertEqual(tst.one, final_one)
                self.assertEqual(tst.two, final_two)
            self.assertEqual(tst.one, mid_one)
            self.assertEqual(tst.two, mid_two)
        self.assertEqual(tst.one, 1)
        self.assertEqual(tst.two, 2)
