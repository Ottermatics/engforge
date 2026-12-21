"""The four verbs on one small model, and what each leaves on the system.

A cup of coffee cools toward the room: dtemp/dt = -k (temp - room), so
temp(t) = room + (temp0 - room) exp(-k t). Every number below is checked against that closed form.

    verb       at each point                              each point starts      after the verb
    eval       inputs, signals, procedures, a row         from the start         put back
    solve      inputs, solve the unknowns, a row          its guess: last answer the answer stays
    search     as solve, global over the unknowns' bounds its guess: last answer the answer stays
    simulate   one transient                              from the start         put back (and the clock)

`revert=` changes what stays after the verb; `after=` starts a problem from the end of another. A verb called from
a procedure is a nested problem: the kitchen below finds the room temperature from two thermometer
readings, fitting the cup's k to the first reading at every room temperature it tries.
"""

# warnings and worse only, so the checks below are what is printed
import engforge.logging as _elog

_elog.LOG_LEVEL = 30
_elog.LoggingMixin.log_level = 30

import math

from engforge import System, Slot, Solver, Time, forge, field
from engforge.properties import system_property


@forge
class Cup(System):
    """dtemp/dt = -k (temp - room): a cup of coffee cooling toward the room"""

    temp: float = field(default=90.0)  # the coffee, C
    room: float = field(default=20.0)  # the room, C
    k: float = field(default=0.1)  # 1/min
    t_read: float = field(default=5.0)  # when the thermometer was read, min
    temp_read: float = field(default=70.0)  # what it read, C

    cool = Time.integrate("temp", "dtemp")

    kv = Solver.declare_var("k", combos="fit,best")
    kv.add_var_constraint(1e-4, "min", combos="fit,best")
    kv.add_var_constraint(1.0, "max", combos="fit,best")
    read = Solver.con_eq("miss", 0.0, combos="fit")
    best = Solver.objective("miss_sq", kind="min", combos="best")

    @system_property
    def dtemp(self) -> float:
        return -self.k * (self.temp - self.room)

    def temp_at(self, t: float) -> float:
        """the closed form: the temperature t minutes from now"""
        return self.room + (self.temp - self.room) * math.exp(-self.k * t)

    @system_property
    def miss(self) -> float:
        return self.temp_at(self.t_read) - self.temp_read

    @system_property
    def miss_sq(self) -> float:
        return self.miss**2


@forge
class Kitchen(System):
    """The cup (poured at 90 C) read 70 C at 5 min and 56 C at 10 min. Choose the room temperature
    so the late reading holds, with k fitted to the early one by a nested solve."""

    cup: Cup = Slot.define(Cup)
    room: float = field(default=20.0)
    t_late: float = field(default=10.0)
    temp_late: float = field(default=56.0)

    rv = Solver.declare_var("room", combos="room")
    rv.add_var_constraint(0.0, "min", combos="room")
    rv.add_var_constraint(60.0, "max", combos="room")
    late = Solver.con_eq("late_miss", 0.0, combos="room")

    @Solver.procedure(combos="room")
    def fit_cup(self):
        self.cup.room = self.room
        self.cup.solve(combos="fit")()  # a nested problem: k for this room

    @system_property
    def late_miss(self) -> float:
        return self.cup.temp_at(self.t_late) - self.temp_late


def close(a, b, rel):
    return abs(a - b) <= rel * max(1.0, abs(b))


def k_for(read, room=20.0, temp=90.0, t=5.0):
    """the k that cools temp to `read` in t minutes"""
    return math.log((temp - room) / (read - room)) / t


if __name__ == "__main__":
    k_fit = k_for(70.0)  # ln(70 / 50) / 5

    print("eval: the model at three values of k, no solver; the cup is put back")
    cup = Cup()
    res = cup.eval(k=[0.05, 0.1, 0.2])()
    for k, miss in zip(res.dataframe["k"], res.dataframe["miss"]):
        print(f"  k = {k:.2f}/min   predicted - read at 5 min = {miss:+8.3f} C")
        assert close(miss, 20.0 + 70.0 * math.exp(-5.0 * k) - 70.0, 1e-12)
    assert cup.k == 0.1

    print("solve: fit k to the reading; the answer stays on the cup")
    cup.solve(combos="fit")()
    print(f"  k = {cup.k:.6f}/min   closed form {k_fit:.6f}")
    assert close(cup.k, k_fit, 1e-6)

    print("solve(revert=True): the answer is in the Result, the cup is put back")
    other = Cup(k=0.3)
    res = other.solve(combos="fit", revert=True)()
    assert close(res.dataframe["k"].iloc[-1], k_fit, 1e-6) and other.k == 0.3

    print("a sweep: each point's solve starts from the last answer")
    sweep = Cup()
    res = sweep.solve(combos="fit", temp_read=[70.0, 60.0, 50.0])()
    for read, k in zip(res.dataframe["temp_read"], res.dataframe["k"]):
        print(f"  read {read:.0f} C -> k = {k:.6f}/min")
        assert close(k, k_for(read), 1e-6)
    assert close(sweep.k, k_for(50.0), 1e-6)  # the last answer stays

    print("search: global optimization over k's bounds, from a poor start")
    far = Cup(k=0.9)
    far.search(combos="best", config={"options": {"seed": 0}})()
    print(f"  k = {far.k:.6f}/min")
    assert close(far.k, k_fit, 1e-4)

    print("simulate: march 10 minutes; the cup is put back, fields and clock")
    res = cup.simulate(dt=0.01, duration=10.0)()
    temp10 = 20.0 + 70.0 * math.exp(-10.0 * k_fit)
    print(f"  temp(10) = {res.dataframe['temp'].iloc[-1]:.4f} C   closed form {temp10:.4f}")
    assert close(res.dataframe["temp"].iloc[-1], temp10, 1e-4)
    assert cup.temp == 90.0 and cup.time == 0

    print("simulate over two rooms: each transient starts from the same cup")
    res = cup.simulate(dt=0.01, duration=10.0, room=[15.0, 25.0])()
    for case in res.cases:
        room, df = case.inputs["room"], case.dataframe
        assert df["temp"].iloc[0] == 90.0
        assert close(df["temp"].iloc[-1], room + (90.0 - room) * math.exp(-10.0 * k_fit), 1e-4)
        print(f"  room {room:.0f} C: 90.0 -> {df['temp'].iloc[-1]:.4f} C")

    print("simulate(revert=False): keep the state and the clock, then continue")
    cup.simulate(dt=0.01, duration=5.0, revert=False)()
    assert close(cup.temp, 70.0, 1e-4) and cup.time == 5.0
    cup.simulate(dt=0.01, duration=5.0, revert=False)()
    print(f"  t = {cup.time:.0f} min, temp = {cup.temp:.4f} C")
    assert close(cup.temp, temp10, 1e-4) and cup.time == 10.0

    print("a solve inside a procedure: the room temperature from two readings")
    kitchen = Kitchen(cup=Cup())
    kitchen.solve(combos="room")()
    print(f"  room = {kitchen.room:.6f} C (closed form 70/3), k = {kitchen.cup.k:.6f}/min")
    assert close(kitchen.room, 70.0 / 3.0, 1e-5)
    assert close(kitchen.cup.k, math.log(10.0 / 7.0) / 5.0, 1e-5)

    print("all checks passed")
