"""Combines the tabulation and component mixins to create a mixin for systems and components that have dynamics, such as state space models, while allowing nonlinear dynamics via matrix modification

This module is intended to work alongside the solver module and the Time integrating attributes, and will raise an error if a conflict is detected.

The DynamicsMixin works by establishing a state matricies A, B, C, and D, which are used to define the dynamics of the system. The state matrix A is the primary matrix, and is used to define the state dynamics of the system. The input matrix B is used to define the input dynamics of the system. The output matrix C is used to define the output dynamics of the system. The feedthrough matrix D is used to define the feedthrough dynamics of the system.

As opposed to the Time attribute, which modifies the state of the system, the DynamicsMixin copies the initial values of the state and input which then are integrated over time. At predefined intervals the control and output will stored in the tabulation.

#TODO: The top level system will collect the underlying dynamical systems and combine them to an index and overall state space model. This will allow for the creation of a system of systems, and the ability to create a system of systems with a single state space model.

#TODO: integration is done by the solver, where DynamicSystems have individual solver control, solver control is set for a smart default scipy
"""

from engforge.configuration import Configuration, forge
from engforge.tabulation import TabulationMixin
from engforge import properties as prop
from engforge.attributes import ATTR_BASE
from engforge.properties import instance_cached, solver_cached
from engforge.system_reference import Ref
from engforge.problem_graph import graph
from engforge.problem_context import ProblemExec, Problem, IllegalArgument
from engforge.solveable import (
    SolveableMixin,
    refset_get,
    refset_input,
)


from collections import OrderedDict
import numpy as np
import pandas
import attr, attrs


# Index maps are used to translate between different indexes (local & global)


def valid_mtx(arr):
    if arr is None:
        return False
    elif arr.size == 0:
        return 0
    return True


##TODO: compile problems using index_map
# TODO: move to problem module
class INDEX_MAP:
    oppo = {str: int, int: str}

    def __init__(self, datas: list):
        self.data = [data if not data.startswith(".") else data[1:] for data in datas]
        self.index = {}

    def get(self, key):
        if key.startswith("."):
            key = key[1:]
        if key not in self.index:
            self.index[key] = self.data.index(key)
        return self.index[key]

    def __getitem__(self, key):
        if key.startswith("."):
            key = key[1:]
        return self.get(key)

    def __call__(self, key):
        if key.startswith("."):
            key = key[1:]
        return self.get(key)

    @staticmethod
    def indify(arr, *args):
        return [arr[arg] if isinstance(arg, int) else arr.index(arg) for arg in args]

    def remap_indexes_to(self, new_index, *args, invert=False, old_data=None):
        if old_data is None:
            old_data = self.data
        opt1 = {arg: self.indify(old_data, arg)[0] for arg in args}
        opt2 = {
            arg: (self.indify(old_data, val)[0] if (not isinstance(val, str)) else val)
            for arg, val in opt1.items()
        }
        oop1 = {arg: self.indify(new_index, val)[0] for arg, val in opt2.items()}
        oop2 = {
            arg: (
                self.indify(new_index, val)[0]
                if (invert != isinstance(val, self.oppo[arg.__class__]))
                else val
            )
            for arg, val in oop1.items()
        }
        return oop2


# Quickly create a state space model
# TODO: How to add delay, and feedback?
# TODO: How to add control and limits in general?
# TODO: add time as a state variable
@forge
class DynamicsMixin(Configuration, SolveableMixin):
    """dynamic mixin for components and systems that have dynamics, such as state space models, while allowing nonlinear dynamics via matrix modification. This mixin is intended to work alongside the solver module and the Time integrating attributes, and will raise an error if a conflict is detected #TODO."""

    # time: float = attrs.field(default=0.0)

    dynamic_state_vars: list = []  # attrs.field(factory=list)
    dynamic_input_vars: list = []  # attrs.field(factory=list)
    dynamic_output_vars: list = []  # attrs.field(factory=list)

    # state variables
    dynamic_A = None
    dynamic_B = None
    dynamic_C = None
    dynamic_D = None
    dynamic_F = None
    dynamic_K = None

    # Static linear state
    static_A = None
    static_B = None
    static_C = None
    static_D = None
    static_F = None
    static_K = None

    # TODO:
    # dynamic_control_module = None
    # control_interval:float = 0.0 ##TODO: how often to update the control
    # TODO: how often to update the physics, 0 is everytime
    update_interval: float = 0
    # delay_ms: float = attrs.field(default=None)
    nonlinear: bool = False

    # TODO: add integration state dynamic cache to handle relative time steps
    # TODO: add control module with PID control and pole placement design

    #### State Space Model
    def __pre_init__(self, **kwargs):
        """override this method to define the class"""
        # fields =
        fields = attrs.fields_dict(self.__class__)
        for p in self.dynamic_state_vars:
            assert p in fields, f"state var {p} not in attr: {fields}"
        for p in self.dynamic_output_vars:
            assert p in fields, f"output var {p} not in attr: {fields}"
        for p in self.dynamic_input_vars:
            assert p in fields, f"input var {p} not in attr: {fields}"

    @property
    def time(self):
        """the time this object reads: the clock of the transient marching it (a system in a slot
        follows the transient that holds it), else the time the last transient that kept what it
        marched left it at, else 0 (`graph.clock`)"""
        return graph.time(self)

    @instance_cached
    def is_dynamic(self):
        if self.dynamic_state_vars:
            return True
        return False

    @instance_cached
    def dynamic_state_size(self):
        return len(self.dynamic_state_vars)

    @instance_cached
    def dynamic_input_size(self):
        return len(self.dynamic_input_vars)

    @instance_cached
    def dynamic_output_size(self):
        return len(self.dynamic_output_vars)

    @property
    def dynamic_state(self) -> np.array:
        return np.array([getattr(self, var, np.nan) for var in self.dynamic_state_vars])

    @property
    def dynamic_input(self) -> np.array:
        return np.array([getattr(self, var, np.nan) for var in self.dynamic_input_vars])

    @property
    def dynamic_output(self) -> np.array:
        return np.array(
            [getattr(self, var, np.nan) for var in self.dynamic_output_vars]
        )

    def create_state_matrix(self, **kwargs) -> np.ndarray:
        """creates the state matrix for the system"""
        return np.zeros((self.dynamic_state_size, self.dynamic_state_size))

    def create_input_matrix(self, **kwargs) -> np.ndarray:
        """creates the input matrix for the system, called B"""
        return np.zeros((self.dynamic_state_size, max(self.dynamic_input_size, 1)))

    def create_output_matrix(self, **kwargs) -> np.ndarray:
        """creates the input matrix for the system, called C"""
        return np.zeros((max(self.dynamic_output_size, 1), self.dynamic_state_size))

    def create_feedthrough_matrix(self, **kwargs) -> np.ndarray:
        """creates the input matrix for the system, called D"""
        return np.zeros(
            (max(self.dynamic_output_size, 1), max(self.dynamic_input_size, 1))
        )

    def create_state_constants(self, **kwargs) -> np.ndarray:
        """creates the input matrix for the system, called F"""
        return np.zeros(self.dynamic_state_size)

    def create_output_constants(self, **kwargs) -> np.ndarray:
        """creates the input matrix for the system, called O"""
        return np.zeros(self.dynamic_output_size)

    def create_dynamic_matricies(self, **kw):
        """creates a dynamics object for the system"""
        # State + Control
        self.static_A = self.create_state_matrix(**kw)
        self.static_B = self.create_input_matrix(**kw)
        # Output
        self.static_C = self.create_output_matrix(**kw)
        self.static_D = self.create_feedthrough_matrix(**kw)
        # Constants
        self.static_F = self.create_state_constants(**kw)
        self.static_K = self.create_output_constants(**kw)

        if self.nonlinear:
            self.update_dynamics(0, self.dynamic_state, self.dynamic_input)

    # Nonlinear Support
    # Override these callbacks to modify the state space model
    def update_state(self, t, A, X) -> np.ndarray:
        """override"""
        return A

    def update_input(self, t, B, X, U) -> np.ndarray:
        """override"""
        return B

    def update_output_matrix(self, t, C, X) -> np.ndarray:
        """override"""
        return C

    def update_feedthrough(self, t, D, X, U) -> np.ndarray:
        """override"""
        return D

    def update_state_constants(self, t, F, X) -> np.ndarray:
        """override"""
        return F

    def update_output_constants(self, t, O, X) -> np.ndarray:
        """override"""
        return O

    def update_dynamics(self, t, X, U):
        """Updates dynamics when nonlinear is enabled, otherwise it will do nothing"""
        if not self.nonlinear:
            return

        # try: #NOTE: try catch adds a lot of overhead
        # State + Control
        self.dynamic_A = self.update_state(t, self.static_A, X)
        self.dynamic_B = self.update_input(t, self.static_B, X, U)

        # Output
        self.dynamic_C = self.update_output_matrix(t, self.static_C, X)
        self.dynamic_D = self.update_feedthrough(t, self.static_D, X, U)

        # Constants
        self.dynamic_F = self.update_state_constants(t, self.static_F, X)
        self.dynamic_K = self.update_output_constants(t, self.static_K, X)

        if self.log_level <= 4:
            self.info(
                f"update_dynamics A:{self.dynamic_A} B:{self.dynamic_B} C:{self.dynamic_C} D:{self.dynamic_D} F:{self.dynamic_F} K:{self.dynamic_K}| time:{t} X:{X} U:{U}"
            )

        # except Exception as e:
        #     self.warning(f'update dynamics failed! A:{self.dynamic_A} B:{self.dynamic_B} C:{self.dynamic_C} D:{self.dynamic_D} F:{self.dynamic_F} K:{self.dynamic_K}| time:{t} X:{X} U:{U}')
        #     raise e

    # linear and nonlinear system level IO

    def rate(self, t, dt, X, U, *args, **kwargs):
        """simulate the system over the course of time.

        Args:
            dt (float): interval to integrate over in time
            X (np.ndarray): state input
            U (np.ndarray): control input
            subsystems (bool, optional): simulate subsystems. Defaults to True.

        Returns:
            dataframe: tabulated data
        """
        if self.nonlinear:
            return self.rate_nonlinear(t, dt, X, U, *args, **kwargs)
        else:
            return self.rate_linear(t, dt, X, U, *args, **kwargs)

    def rate_linear(self, t, dt, X, U=None):
        """simulate the system over the course of time. Return time differential of the state."""

        O = 0
        if valid_mtx(self.static_A) and valid_mtx(X):
            O = self.static_A @ X

        if valid_mtx(U) and valid_mtx(self.static_B):
            O += self.static_B @ U

        if valid_mtx(self.static_F):
            O += self.static_F

        return O

    def linear_output(self, t, dt, X, U=None):
        """simulate the system over the course of time. Return time differential of the state.

        Args:
            dt (float): interval to integrate over in time
            X (np.ndarray): state input
            U (np.ndarray): control input

        Returns:
            np.array: time differential of the state
        """
        O = 0
        if valid_mtx(self.static_C) and valid_mtx(X):
            O = self.static_C @ X

        if valid_mtx(U) and valid_mtx(self.static_D):
            O += self.static_D @ U

        if valid_mtx(self.static_K):
            O += self.static_K
        return O

    def rate_nonlinear(self, t, dt, X, U=None, update=True):
        """simulate the system over the course of time. Return time differential of the state.

        Args:
            t (float): time
            dt (float): interval to integrate over in time
            X (np.ndarray): state input
            U (np.ndarray): control input

        Returns:
            np.array: time differential of the state
        """
        if update:
            self.update_dynamics(t, X, U)

        O = 0
        if valid_mtx(self.dynamic_A) and valid_mtx(X):
            O = O + self.dynamic_A @ X

        if valid_mtx(U) and valid_mtx(self.dynamic_B):
            O = O + self.dynamic_B @ U

        if valid_mtx(self.dynamic_F):
            O = O + self.dynamic_F
        return O

    def nonlinear_output(self, t, dt, X, U=None, update=True):
        """simulate the system over the course of time. Return time differential of the state.

        Args:
            dt (float): interval to integrate over in time
            X (np.ndarray): state input
            U (np.ndarray): control input

        Returns:
            np.array: time differential of the state
        """
        if update:
            self.update_dynamics(t, X, U)

        O = 0
        if valid_mtx(self.dynamic_C) and valid_mtx(X):
            O = O + self.dynamic_C @ X

        if valid_mtx(U) and valid_mtx(self.dynamic_D):
            O = O + self.dynamic_D @ U

        if valid_mtx(self.dynamic_K):
            O = O + self.dynamic_K
        return O

    # optimized convience funcitons
    def nonlinear_step(self, t, dt, X, U=None, set_Y=False):
        """Optimal nonlinear steps"""
        # self.time = t #important for simulation, moved to context.integrate
        self.update_dynamics(t, X, U)

        dXdt = self.rate_nonlinear(t, dt, X, U, update=False)
        out = self.nonlinear_output(t, dt, X, U, update=False)

        if set_Y:
            for i, p in enumerate(self.dynamic_output_vars):
                self.Yt_ref[p].set_value(out[p])

        return dXdt

    def linear_step(self, t, dt, X, U=None, set_Y=False):
        """Optimal nonlinear steps"""
        # self.time = t #important for simulation, moved to context.integrate
        self.update_dynamics(t, X, U)
        dXdt = self.rate_linear(t, dt, X, U)
        out = self.linear_output(t, dt, X, U)

        if set_Y:
            for i, p in enumerate(self.dynamic_output_vars):
                self.Yt_ref[p].set_value(out[p])

        return dXdt

    def step(self, t, dt, X, U=None, set_Y=False):
        try:
            if self.nonlinear:
                return self.nonlinear_step(t, dt, X, U, set_Y=set_Y)
            else:
                return self.linear_step(t, dt, X, U, set_Y=set_Y)

        except Exception as e:
            self.warning(
                f"update dynamics failed {e}! A:{self.dynamic_A} B:{self.dynamic_B} C:{self.dynamic_C} D:{self.dynamic_D} F:{self.dynamic_F} K:{self.dynamic_K}| time:{t} X:{X} U:{U} setY:{set_Y}"
            )
            raise e

    # Solver Refs
    # TODO: move to problem context
    @property
    def Xt_ref(self):
        """alias for state values"""
        d = [(var, Ref(self, var)) for var in self.dynamic_state_vars]
        return OrderedDict(d)

    @property
    def Yt_ref(self):
        """alias for output values"""
        d = [(var, Ref(self, var)) for var in self.dynamic_output_vars]
        return OrderedDict(d)

    @property
    def Ut_ref(self):
        """alias for input values"""
        d = [(var, Ref(self, var)) for var in self.dynamic_input_vars]
        return OrderedDict(d)

    @property
    def dXtdt_ref(self):
        """a dictionary of state var rates"""
        d = [(var, self.ref_dXdt(var)) for var in self.dynamic_state_vars]
        return OrderedDict(d)

    @solver_cached
    def cache_dXdt(self):
        """caches the time differential of the state,
        uses current state of X and U to determine the dXdt
        """

        # we need to check the active session to determine if we should refresh the problem matrix
        if hasattr(ProblemExec.class_cache, "session"):
            session = ProblemExec.class_cache.session
            if session and session.dynamic_solve and self.is_dynamic:
                if (
                    session.dxdt != True
                ):  # integration update is handeled, all others are some kind of SS.
                    self.create_dynamic_matricies()

        time, lt = graph.clock(self)  # as `time` reads it
        dt = max(time - lt, 0)
        step = self.step(time, dt, self.dynamic_state, self.dynamic_input)
        if self.log_level <= 10:
            self.debug(f"cache dXdt {time} {lt} {dt}| {step}")
        return step

    def ref_dXdt(self, name: str):
        """returns the reference to the time differential of the state"""
        vars = self.dynamic_state_vars
        assert name in vars, f"name {name} not in state vars"
        inx = vars.index(name)
        accss = lambda sys, prob: self.cache_dXdt[inx]
        accss.__name__ = f"ref_dXdt_{name}"
        return Ref(self, accss)

    def __hash__(self):
        return hash(id(self))


@forge
class GlobalDynamics(DynamicsMixin):
    """This object is inherited by configurations that collect other dynamicMixins and orchestrates their simulation, and steady state analysis

    #TODO: establish bounds in solver
    """

    def setup_global_dynamics(self, **kwargs):
        """recursively creates numeric matricies for the simulation"""
        from engforge.binding import parts

        for _, conf in parts(self):  # the members of a wide collection too
            if isinstance(conf, DynamicsMixin) and conf.is_dynamic:
                conf.create_dynamic_matricies(**kwargs)

    def simulate(
        self,
        dt,
        endtime=None,
        inputs=None,
        *,
        time=None,
        revert=True,
        carry=False,
        run_solver=False,
        min_kw=None,
        sequence=None,
        lift=None,
        **kwargs,
    ):
        """build the problem that marches the integrated states from the time the system reads
        to ``endtime``, or for ``time`` (a duration), once per point of the input matrix, with a
        row at every ``dt`` and at the end. Call it to run it: ``s.simulate(dt, endtime)()``
        returns a `Result`: one Case per point, its rows the time series
        (``result.cases[i].dataframe``; ``result.dataframe`` is every point).

        Inputs work like `solve`: scalar values set the starting state, lists sweep (one transient
        per point), and the selection options (``combos``, ...) pick the integrators and solver
        declarations. ``run_solver=True`` solves the problem's unknowns at every rate evaluation.
        Run inside another problem (e.g. from a procedure) it is its own problem.

        :param revert: put back every field, and the time, when the run ends (default True);
            ``revert=False`` keeps the last transient's state and the time it ended at, so a second
            simulate continues from there (and a system it holds reads that time too)
        :param carry: each transient starts from the state and the time the previous one ended at
            (default False: each starts from the state and the time the run started at). With
            ``endtime=`` a carried sweep's second transient would start at that end time: give
            ``time=`` instead
        """
        if (endtime is None) == (time is None):
            raise IllegalArgument(
                "simulate takes the end time (endtime=) or the duration (time=): one of the two"
            )
        return Problem(
            self,
            "simulate",
            inputs,
            kwargs,
            revert=revert,
            carry=carry,
            sequence=sequence,
            lift=lift,
            args={"dt": dt, "endtime": endtime, "time": time},
            dxdt=True,
            run_solver=run_solver,
            min_kw=min_kw,
        )
