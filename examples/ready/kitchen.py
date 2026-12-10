"""The room temperature from two thermometer readings — nested problems, three levels deep

Coffee poured at 90 C read 70 C after 5 minutes and 56 C after 10. Nobody wrote down the room
temperature or how fast the cup loses heat. Both follow from the two readings: for any room
temperature you try, the cooling rate k is what makes the cup read 70 C at 5 minutes; the room
temperature is the one whose cup, cooling at that k, reads 56 C at 10 minutes.

That sentence is the program:

    with cup.solve(vars="room", zeros="ten.late_miss") as outer:   # choose the room ...
        with outer.solve(vars="k", zeros="five.early_miss") as fit:  # ... fit k at each one
            fit.simulate(endtime=5.0, name="five")                    #     to the 5-min reading
        outer.simulate(endtime=10.0, name="ten")                      # ... and check 10 min

What changed from today's interface (examples/verbs.py's Kitchen):
- The cup is marched by its integrator. Today's example fits k against the closed form
  `room + (temp - room) exp(-k t)`, because a fit cannot run a simulate inside a solve.
- The nested fit is a block inside the outer block, not a procedure that runs `cup.solve()()`.
- The room is the cup's own unknown: today's example copies it onto a Kitchen and pushes it down
  with a procedure.
- Unknowns and equations are named at the call (`vars=`, `zeros=`). Each equation names the
  simulate laid out in its own block and the value it ended with (`ten.late_miss`); the fit keeps
  its k for the simulate after it.
- Each equation goes to the solver as a constraint, so the nested solves hold it to a root: the
  room and k to 4e-9 of the closed form.
"""

from engforge import System, forge, field, Solver, Time
from engforge.properties import system_property


@forge
class Cup(System):
    """dtemp/dt = -k (temp - room): a cup of coffee cooling toward the room"""

    temp: float = field(default=90.0)  # C
    room: float = field(default=20.0)  # C
    k: float = field(default=0.1)  # 1/min
    early: float = field(default=70.0)  # the reading at 5 min, C
    late: float = field(default=56.0)  # the reading at 10 min, C

    cool = Time.integrate("temp", "dtemp")

    # the bounds of what the solves may move: naming "room" or "k" at the call makes it the unknown
    pick_room = Solver.declare_var("room", combos="room")
    pick_room.add_var_constraint(0.0, "min", combos="room")
    pick_room.add_var_constraint(60.0, "max", combos="room")
    fit_k = Solver.declare_var("k", combos="fit")
    fit_k.add_var_constraint(1e-4, "min", combos="fit")
    fit_k.add_var_constraint(1.0, "max", combos="fit")

    @system_property
    def dtemp(self) -> float:
        return -self.k * (self.temp - self.room)

    @system_property
    def early_miss(self) -> float:
        """the cup now against the early reading (meaningful at 5 minutes)"""
        return self.temp - self.early

    @system_property
    def late_miss(self) -> float:
        """the cup now against the late reading (meaningful at 10 minutes)"""
        return self.temp - self.late


def room_from_two_readings(cup: Cup) -> tuple:
    """(room, k): the room temperature, and the cup's cooling rate at it"""
    with cup.solve(vars="room", zeros="ten.late_miss") as outer:
        with outer.solve(vars="k", zeros="five.early_miss") as fit:
            fit.simulate(endtime=5.0, dt=0.05, name="five")
        outer.simulate(endtime=10.0, dt=0.05, name="ten")
    return cup.room, cup.k


if __name__ == "__main__":
    room, k = room_from_two_readings(Cup())
    print(f"room = {room:.6f} C, k = {k:.6f} /min")
