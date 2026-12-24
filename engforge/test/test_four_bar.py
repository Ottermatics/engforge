from engforge import *
import attrs
import numpy


@forge(auto_attribs=True)
class FourBar(System):
    # r1
    r1: float = 0.02
    gamma_zero: float = 10 * 3.1415 / 180  # radians
    gamma: float = 0
    r1_slv = Solver.declare_var("r1", tag="indep,r1")
    r1_slv.add_var_constraint(0.0, kind="min", tag="lim")
    r1_slv.add_var_constraint(0.05, kind="max", tag="lim")

    gz_slv = Solver.declare_var("gamma_zero", tag="indep,zero")
    gz_slv.add_var_constraint(0.0, kind="min", tag="lim")
    gz_slv.add_var_constraint(15 * 3.1415 / 180, kind="max", tag="lim")

    gam_slv = Solver.declare_var("gamma", tag="indep,gamma")
    gam_slv.add_var_constraint(0.0, kind="min", tag="lim")
    gam_sig = Signal.define("gamma", "gamma_zero", tag="gam_sig")

    # arm
    theta: float = 0  # radians
    ra: float = 0.03
    theta_slv = Solver.declare_var("theta", tag="indep,theta")
    theta_slv.add_var_constraint(0.0, kind="min", tag="lim")
    theta_slv.add_var_constraint(3.14159, kind="max", tag="lim")

    # r2
    x2: float = 0.05
    h2: float = 0.0
    x2_slv = Solver.declare_var("x2", tag="indep,x2")
    x2_slv.add_var_constraint(0.025, kind="min", tag="lim")
    x2_slv.add_var_constraint(0.05, kind="max", tag="lim")

    h2_slv = Solver.declare_var("h2", tag="indep,h2")
    h2_slv.add_var_constraint(-0.01, kind="min", tag="lim")
    h2_slv.add_var_constraint(0.01, kind="max", tag="lim")

    len_slv = Solver.con_eq("l3_zero", "l3_gamma", tag="goal,leneq")
    goal_slv = Solver.objective("gamma_goal", kind="max", tag="goal,gamma")
    l3_max = Solver.objective("l3_zero", kind="max", tag="goal,l3max")

    @system_property
    def gamma_goal(self) -> float:
        return self.gamma

    @system_property
    def r3_x_zero(self) -> float:
        """length defined by closed condition"""
        return self.x2 + self.ra - self.r1 * numpy.cos(self.gamma_zero)

    @system_property
    def r3_x(self) -> float:
        """length defined by gamma/theta"""
        return (
            self.x2 + self.ra * numpy.cos(self.theta) - self.r1 * numpy.cos(self.gamma)
        )

    @system_property
    def y_zero(self) -> float:
        """length defined by closed condition"""
        return self.h2 - self.r1 * numpy.sin(self.gamma_zero)

    @system_property
    def y(self) -> float:
        """length defined by gamma/theta"""
        return (
            self.x2 + self.ra * numpy.sin(self.theta) - self.r1 * numpy.sin(self.gamma)
        )

    @system_property
    def l3_zero(self) -> float:
        return self.r3_x_zero**2 + self.y_zero**2

    @system_property
    def l3_gamma(self) -> float:
        return self.r3_x**2 + self.y**2


if __name__ == "__main__":
    # %run -i ~/engforge/engforge/test/test_four_bar.py
    import numpy as np

    fb = FourBar()
    df = fb.solve(tags="*")().dataframe

    fb.solve(tags="goal,gamma,theta,lim", theta=np.linspace(0, 3.14159))()
