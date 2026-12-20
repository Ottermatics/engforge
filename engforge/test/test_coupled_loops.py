"""A coupled loop -- signals feeding each other toward a fixed point -- is iterated until nothing
moves, while its change keeps shrinking (each value's own change: one loop at rest does not hide
another still contracting). It is accepted as settled at a fixed point, or where every value has
stopped contracting and dithers about a point in its last bits (within a relative 1e-9, back and
forth, the round-off of a large term it is computed through included). A value creeping one way by
steps that small is iterated on: the tail of a slow contraction comes to rest, a drift raises when
the passes run out. A loop drifting by more, one whose change grows without bound, and a procedure
that never gives the same result again, raise. A value infinite or NaN by design stays as it is."""

import cmath
import math
import unittest
import warnings

import numpy as np

from engforge import System, Component, forge, field, Signal, Slot, Solver
from engforge.problem import IllegalArgument, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property


@forge
class Loop(System):
    """a <- k b + d and b <- a: a loop of gain k, whose fixed point is a = d / (1 - k)"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    k: float = field(default=0.5)
    d: float = field(default=1.0)
    to_a = Signal.define("a", "from_b")
    to_b = Signal.define("b", "from_a")

    @system_property
    def from_b(self) -> float:
        return self.k * self.b + self.d

    @system_property
    def from_a(self) -> float:
        return 1.0 * self.a


P_ATM = 101325.0


@forge
class Gauge(System):
    """two gauge pressures computed as differences of absolute pressures, fed back with gain -0.3:
    dp1 = s / 1.3, its last bits dithering on the grid of 101325"""

    dp1: float = field(default=0.0)
    dp2: float = field(default=0.0)
    s: float = field(default=12.5)
    to1 = Signal.define("dp1", "f1")
    to2 = Signal.define("dp2", "f2")

    @system_property
    def f1(self) -> float:
        return (P_ATM + self.s - 0.3 * self.dp2) - P_ATM

    @system_property
    def f2(self) -> float:
        return 1.0 * self.dp1


@forge
class Two(System):
    """two loops in one system: a large one dithering in its last bits, and a slow small one still
    contracting toward 0.1"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    p: float = field(default=0.0)
    q: float = field(default=0.0)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_p = Signal.define("p", "fp")
    to_q = Signal.define("q", "fq")

    @system_property
    def fa(self) -> float:
        return -0.5 * self.b + (1e6 + 0.1)

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a

    @system_property
    def fp(self) -> float:
        return 0.99 * self.q + 1e-3

    @system_property
    def fq(self) -> float:
        return 1.0 * self.p


@forge
class Chain(System):
    """a read-ahead (z <- q(y) declared before y <- x) to a value that is infinite, NaN or None by
    design at y = 0"""

    x: float = field(default=5.0)
    y: float = field(default=1.0)
    z: float = field(default=1.0)
    mode: str = field(default="inf")
    to_z = Signal.define("z", "qy")
    to_y = Signal.define("y", "px")

    @system_property
    def qy(self) -> float:
        if self.y == 0:
            return {"inf": float("inf"), "nan": float("nan"), "none": None}[self.mode]
        return 1.0 / self.y

    @system_property
    def px(self) -> float:
        return self.x


@forge
class Big(System):
    """a read-ahead over exact integers beyond the range of a float"""

    x: int = field(default=1)
    y: int = field(default=0)
    z: int = field(default=0)
    to_z = Signal.define("z", "qy")
    to_y = Signal.define("y", "px")

    @system_property
    def qy(self) -> int:
        return 2**1100 + self.y

    @system_property
    def px(self) -> int:
        return self.x


@forge
class Counter(System):
    """a pre procedure that never gives the same result again"""

    n: float = field(default=1e10)

    @Solver.procedure
    def bump(self):
        self.n = self.n + 1.0


@forge
class Grow(System):
    """a pre procedure compounding n by 1e-15 a pass: no fixed point, by round-off-sized steps"""

    n: float = field(default=1.0)

    @Solver.procedure
    def grow(self):
        self.n = self.n * (1.0 + 1e-15)


_PASSES = {"n": 0}


@forge
class Ratchet(System):
    """a procedure counting its own passes: a moves +2e, then -e, of itself in turn -- a drift hidden
    in a back and forth, and no fixed point"""

    a: float = field(default=300.0)
    b: float = field(default=300.0)
    e: float = field(default=4e-10)

    @Solver.procedure
    def step(self):
        _PASSES["n"] += 1
        self.a = self.b * (1.0 + self.e * (2.0 if _PASSES["n"] % 2 else -1.0))

    @Solver.procedure
    def back(self):
        self.b = 1.0 * self.a


@forge
class Offset(System):
    """a temperature difference settling near zero (c / (1 - k)), computed through the 300 K it is a
    difference of"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    k: float = field(default=-0.5)
    c: float = field(default=3e-13)
    W: float = field(default=300.0)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")

    @system_property
    def fa(self) -> float:
        return (self.W + (self.k * self.b + self.c)) - self.W

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a


@forge
class Phasor(System):
    """a <- k b + d in complex numbers (procedures)"""

    a: object = field(default=0j)
    b: object = field(default=0j)
    k: object = field(default=-0.9 + 0j)
    d: object = field(default=1 + 1j)

    @Solver.procedure
    def step(self):
        self.a = self.k * self.b + self.d

    @Solver.procedure
    def back(self):
        self.b = 1.0 * self.a


@forge
class Phasors(System):
    """complex arrays: a <- b + 1j, so the imaginary part climbs a unit a pass, the real part rests"""

    a: object = field(factory=lambda: np.zeros(2, dtype=complex))
    b: object = field(factory=lambda: np.zeros(2, dtype=complex))

    @Solver.procedure
    def step(self):
        self.a = self.b + 1j

    @Solver.procedure
    def back(self):
        self.b = np.array(self.a) * 1


@forge
class Strained(System):
    """a chain read ahead, no loop -- stress <- E eps2 <- eps1 <- x -- of very different sizes"""

    x: float = field(default=0.0)
    eps1: float = field(default=0.0)
    eps2: float = field(default=0.0)
    stress: float = field(default=0.0)
    E: float = field(default=2e11)
    to_s = Signal.define("stress", "fs")
    to_e2 = Signal.define("eps2", "fe2")
    to_e1 = Signal.define("eps1", "fe1")

    @system_property
    def fs(self) -> float:
        return self.E * self.eps2

    @system_property
    def fe2(self) -> float:
        return 1.0 * self.eps1

    @system_property
    def fe1(self) -> float:
        return 1.0 * self.x


@forge
class Late(System):
    """a contracting loop (a -> 2) whose value crosses a threshold late in the settle: a word flips, a
    reading becomes defined"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    thr: float = field(default=1.99)
    r: str = field(default="low")
    w: float = field(default=float("nan"))
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")
    to_r = Signal.define("r", "fr")
    to_w = Signal.define("w", "fw")

    @system_property
    def fa(self) -> float:
        return 0.5 * self.b + 1.0

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a

    @system_property
    def fr(self) -> str:
        return "high" if self.a > self.thr else "low"

    @system_property
    def fw(self) -> float:
        return 1000.0 * self.a if self.a > self.thr else float("nan")


@forge
class Margin(Late):
    """and a margin that turns NaN as the value crosses: a number turned NaN as it changed"""

    q: float = field(default=0.0)
    to_q = Signal.define("q", "fq")

    @system_property
    def fq(self) -> float:
        return math.sqrt(self.thr - self.a) if self.a <= self.thr else float("nan")


@forge
class Brink(System):
    """a <- b / 2 + 1, b <- a toward 2, where b has no value past 1.99: a member of the loop turns
    NaN after changing as a number, as a loop leaving a function's domain does"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")

    @system_property
    def fa(self) -> float:
        return 0.5 * self.b + 1.0

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a if self.a <= 1.99 else float("nan")


@forge
class Gap(Late):
    """and a margin that has no value past the threshold: held as None there"""

    q: float = field(default=0.0)
    to_q = Signal.define("q", "fq")

    @system_property
    def fq(self) -> float:
        return math.sqrt(self.thr - self.a) if self.a <= self.thr else None


@forge
class Spiral(System):
    """a damped rotation (gain 0.998, a 200th of a turn a pass): it comes to rest in a cycle of its
    last bits 205 passes long, which neither value repeats on its own in fewer"""

    x: float = field(default=1.0)
    y: float = field(default=0.0)

    @Solver.procedure
    def turn(self):
        th = 2.0 * math.pi / 200.0
        c, s = math.cos(th), math.sin(th)
        x, y = self.x, self.y
        self.x = 0.998 * (c * x - s * y) + 0.3
        self.y = 0.998 * (s * x + c * y) + 0.2


_E = 2.0**-32


def _triangle(b, m):
    """a pure map with no fixed point: up the lattice 1 + j E by 2E on even j, down by 2E on odd j,
    turning at the ends -- an exact cycle of about 2m passes that moves m E, each step 2E (4.7e-10
    of itself)"""
    i = round((b - 1.0) / _E)
    if b < 0.5 or i < 0 or i > 2 * m + 1:
        return 1.0
    if i % 2 == 0:
        return 1.0 + (i + 2 if i < 2 * m else 2 * m + 1) * _E
    return 1.0 + (i - 2 if i > 1 else 0) * _E


@forge
class Triangle(System):
    a: float = field(default=0.0)
    b: float = field(default=0.0)
    m: int = field(default=100)
    to_a = Signal.define("a", "fa")
    to_b = Signal.define("b", "fb")

    @system_property
    def fa(self) -> float:
        return _triangle(self.b, self.m)

    @system_property
    def fb(self) -> float:
        return 1.0 * self.a


_ULP = float(np.spacing(1.0))


@forge
class Gated(System):
    """a value in an exact three-cycle of its last bit, and one that moves only when the first is at
    the top of its cycle: a slow contraction toward `target` (gain k a step), or a drift (`drift` a
    step) -- at rest two passes in three, and never repeating"""

    A: float = field(default=1.0)
    B: float = field(default=1000.0)
    target: float = field(default=2000.0)
    k: float = field(default=0.9e-9)
    drift: float = field(default=0.0)

    @Solver.procedure
    def cycle(self):
        j = int(round((self.A - 1.0) / _ULP))
        self.A = 1.0 + ((j + 1) % 3) * _ULP

    @Solver.procedure
    def integrate(self):
        if self.A - 1.0 > 1.5 * _ULP:
            self.B = self.B + self.k * (self.target - self.B) + self.drift


@forge
class Twin(Component):
    """a value that creeps by 1e-13 a pass (no fixed point), or one that swaps its last bit forever"""

    x: float = field(default=1.0)
    mode: str = field(default="cycle")

    @Solver.procedure
    def step(self):
        self.x = self.x + 1e-13 if self.mode == "creep" else 2.0 - self.x


@forge
class Twins(System):
    A: Twin = Slot.define(Twin)
    B: Twin = Slot.define(Twin)


@forge
class Beside(Loop):
    """a loop beside a large number it does not read (a budget, a serial number)"""

    big: float = field(default=1e12)


@forge
class Zig(System):
    """x <- 1e10 y, y <- x / 2 from the old values: diverging, its change growing every other pass"""

    x: float = field(default=1.0)
    y: float = field(default=1.0)

    @Solver.procedure
    def step(self):
        with np.errstate(all="ignore"):
            self.x, self.y = float(np.float64(1e10) * self.y), 0.5 * self.x


@forge
class Root(System):
    """x <- sqrt(x) - 1: no real fixed point, NaN after a few passes"""

    x: float = field(default=10.0)

    @Solver.procedure
    def step(self):
        with np.errstate(all="ignore"):
            self.x = float(np.sqrt(np.float64(self.x)) - 1.0)


_STEPS = {"n": 0}


@forge
class Drift(System):
    """a procedure that dithers in a two-cycle for ten passes, then drifts by 2**-32 a pass forever"""

    a: float = field(default=0.0)
    b: float = field(default=0.0)

    @Solver.procedure
    def step(self):
        _STEPS["n"] += 1
        n = _STEPS["n"]
        self.a = 1.0 + 2.0**-32 * ((n % 2) if n < 12 else (n - 10))

    @Solver.procedure
    def back(self):
        self.b = self.a * 1.0


#: three damped rotations (gain, angle, offsets) that come to rest in float-level cycles of 53, 37
#: and 23 passes
_ROTATIONS = {53: (0.98, 0.13846594626502495, -3.437734562189462, 44.335671699831366),
              37: (0.98, 1.177429036861578, 38.55369946186897, -23.529654142760435),
              23: (0.95, 3.005654667757662, 17.11562751991073, -12.20202358206106)}


def _rotate(p, x, y):
    r, th, c1, c2 = _ROTATIONS[p]
    C, S = r * math.cos(th), r * math.sin(th)
    return C * x - S * y + c1, S * x + C * y + c2


@forge
class Rotations(System):
    """three independent rotations in one system, each a procedure"""

    x53: float = field(default=0.0)
    y53: float = field(default=0.0)
    x37: float = field(default=0.0)
    y37: float = field(default=0.0)
    x23: float = field(default=0.0)
    y23: float = field(default=0.0)

    @Solver.procedure
    def turn53(self):
        self.x53, self.y53 = _rotate(53, self.x53, self.y53)

    @Solver.procedure
    def turn37(self):
        self.x37, self.y37 = _rotate(37, self.x37, self.y37)

    @Solver.procedure
    def turn23(self):
        self.x23, self.y23 = _rotate(23, self.x23, self.y23)


@forge
class Side(Component):
    x_in: object = field(factory=lambda: np.zeros(3))
    x_out: object = field(factory=lambda: np.zeros(3))
    s: float = field(default=0.95)

    @Solver.procedure
    def update(self):
        self.x_out = self.s * self.x_in + 1.0


@forge
class Arrays(System):
    """a loop of 3-vectors through two procedures: x = s (s x + 1) + 1"""

    A: Side = Slot.define(Side)
    B: Side = Slot.define(Side)
    to_B = Signal.define("B.x_in", "A.x_out")
    to_A = Signal.define("A.x_in", "B.x_out")


def tearDownModule():
    for cls in (Loop, Gauge, Two, Chain, Big, Counter, Grow, Ratchet, Offset, Phasor, Phasors, Strained,
                Late, Margin, Gap, Brink, Spiral, Triangle, Gated, Twin, Twins, Beside, Zig, Root, Drift, Rotations, Side,
                Arrays):
        graph.forget(cls)


def settled(system, **inputs):
    """the system after it is brought up to date (kept)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system.eval(revert=False, **inputs)()
    return system


class TestCoupledLoops(unittest.TestCase):
    def test_a_contracting_loop_settles_at_its_fixed_point(self):
        self.assertEqual(settled(Loop(k=0.5, d=1.0)).a, 2.0)

    def test_a_loop_dithering_on_the_grid_of_a_large_term_settles_within_a_tolerance(self):
        with self.assertRaises(IllegalArgument):
            settled(Gauge(s=12.5))  # (it never comes to rest: its last bits dither)
        system = settled(Gauge(s=12.5), settle_tol=1e-9)  # (it dithers by 1.5e-12 of itself)
        self.assertTrue(math.isclose(system.dp1, 12.5 / 1.3, rel_tol=1e-9))

    def test_a_loop_ending_in_a_two_cycle_of_its_last_bits_settles_within_a_tolerance(self):
        a = settled(Loop(k=-0.99, d=1.0), settle_tol=1e-12).a
        self.assertTrue(math.isclose(a, 1.0 / 1.99, rel_tol=1e-11))

    def test_a_slow_loop_beside_a_dithering_one_reaches_its_fixed_point_within_a_tolerance(self):
        with self.assertRaises(IllegalArgument):
            settled(Two())
        system = settled(Two(), settle_tol=1e-15)
        self.assertTrue(math.isclose(system.p, 0.1, rel_tol=1e-12))
        self.assertTrue(math.isclose(system.a, (1e6 + 0.1) / 1.5, rel_tol=1e-12))

    def test_a_loop_drifting_by_a_hair_a_pass_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(a=300.0, b=300.0, k=1.0, d=1e-7))  # (no fixed point: + 1e-7 every pass)
        self.assertFalse(bool(graph.active))

    def test_a_loop_creeping_by_a_few_ulps_a_pass_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(a=300.0, b=300.0, k=1.0, d=3e-12))  # (no fixed point: + 53 ulps every pass)

    def test_a_procedure_compounding_by_round_off_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Grow())

    def test_a_loop_too_slow_to_settle_raises_rather_than_stop_short(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(a=300.0, b=300.0, k=1.0 - 1e-10, d=1e-7))  # (its fixed point is 1000)

    def test_a_two_cycle_of_tiny_values_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(k=-1.0, d=3e-13))  # (it swaps 0 and 3e-13 forever; 1.5e-13 is no pass's value)

    def test_a_loop_growing_without_bound_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(k=1e10, d=1.0))
        self.assertFalse(bool(graph.active))

    def test_a_procedure_that_never_repeats_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Counter())

    def test_a_value_infinite_by_design_behind_a_read_ahead_stays(self):
        for mode in ("inf", "nan", "none"):
            with self.subTest(mode=mode):
                z = settled(Chain(mode=mode), x=0.0).z
                if mode == "inf":
                    self.assertEqual(z, float("inf"))
                elif mode == "nan":
                    self.assertTrue(z != z)
                else:
                    self.assertIsNone(z)

    def test_a_read_ahead_over_integers_beyond_a_float_settles(self):
        system = settled(Big(), x=5)
        self.assertEqual((system.y, system.z), (5, 2**1100 + 5))

    def test_a_drift_hidden_in_a_back_and_forth_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Ratchet())
        self.assertFalse(bool(graph.active))

    def test_a_value_dithering_near_zero_at_a_large_terms_round_off_raises(self):
        # (its dither is the round-off of the 300 it is computed through, a quarter of itself: the
        # engine cannot tell it from a loop that does not converge)
        with self.assertRaises(IllegalArgument):
            settled(Offset())

    def test_a_loop_of_complex_numbers_settles_within_a_tolerance(self):
        with self.assertRaises(IllegalArgument):
            settled(Phasor(k=-0.5))  # (its last bits cycle)
        for k in (-0.5, -0.9, 0.5j, 0.9j):
            with self.subTest(k=k):
                a = settled(Phasor(k=k), settle_tol=1e-12).a
                self.assertTrue(cmath.isclose(a, (1 + 1j) / (1 - k), rel_tol=1e-9))

    def test_an_imaginary_part_that_climbs_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Phasors())

    def test_a_chain_of_very_different_sizes_read_ahead_settles(self):
        self.assertAlmostEqual(settled(Strained(), x=1e-3).stress, 2e8, places=3)

    def test_values_crossing_a_threshold_late_in_the_settle_settle(self):
        system = settled(Late())
        self.assertEqual(system.a, 2.0)
        self.assertEqual(system.r, "high")
        self.assertEqual(system.w, 2000.0)  # (NaN until the threshold: a first change)

    def test_a_number_turned_nan_as_it_changed_raises(self):
        with self.assertRaises(IllegalArgument) as caught:  # (as a loop leaving a function's domain does)
            settled(Brink())
        self.assertIn("None", str(caught.exception))  # (the way out: a value with no meaning there)

    def test_a_value_fed_by_a_loop_and_nan_at_its_fixed_point_is_the_models(self):
        # the margin is no member of the loop: it is computed once the loop rests, and its NaN there
        # is its first value
        system = settled(Margin())
        self.assertEqual((system.a, system.r), (2.0, "high"))
        self.assertTrue(system.q != system.q)

    def test_a_value_with_no_meaning_past_a_threshold_held_as_none_settles(self):
        system = settled(Gap())
        self.assertEqual((system.a, system.r), (2.0, "high"))
        self.assertIsNone(system.q)

    def test_a_slow_cycle_moving_further_than_round_off_by_round_off_steps_raises(self):
        for m in (20, 100, 1000):  # (cycles of about 40, 200 and 2000 passes)
            with self.subTest(m=m):
                with self.assertRaises(IllegalArgument):
                    settled(Triangle(m=m))

    def test_a_value_at_rest_between_its_steps_is_not_repeating(self):
        # (it moves one pass in three: far from its fixed point, or drifting, it has no period)
        for inputs in (dict(), dict(target=1e6, k=0.9e-12), dict(k=0.0, drift=1e-6)):
            with self.subTest(**inputs):
                with self.assertRaises(IllegalArgument):
                    settled(Gated(**inputs))
        self.assertFalse(bool(graph.active))

    def test_a_creep_beside_a_cycle_of_a_part_of_the_same_name_raises(self):
        twins = Twins(A=Twin(name="twin", mode="creep"), B=Twin(name="twin", x=1.0 + 2.0**-52))
        with self.assertRaises(IllegalArgument):
            settled(twins)
        self.assertFalse(bool(graph.active))

    def test_a_slowly_turning_loop_ending_in_a_long_cycle_of_its_last_bits_settles_within_a_tolerance(self):
        r, th = 0.998, 2.0 * math.pi / 200.0
        rc, rs = r * math.cos(th), r * math.sin(th)
        det = (1.0 - rc) ** 2 + rs * rs
        with self.assertRaises(IllegalArgument):
            settled(Spiral())
        system = settled(Spiral(), settle_tol=1e-12)
        self.assertTrue(math.isclose(system.x, ((1.0 - rc) * 0.3 - rs * 0.2) / det, rel_tol=1e-9))
        self.assertTrue(math.isclose(system.y, (rs * 0.3 + (1.0 - rc) * 0.2) / det, rel_tol=1e-9))

    def test_a_loop_overflowing_after_its_values_changed_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Loop(k=1e100, d=1.0))  # (1, 1e100, 1e200, then inf)

    def test_an_undamped_loop_beside_a_large_number_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Beside(k=-1.0, d=1e-3))  # (it swaps 0 and 1e-3 forever)

    def test_a_loop_diverging_by_turns_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Zig())

    def test_a_value_leaving_its_domain_raises(self):
        with self.assertRaises(IllegalArgument):
            settled(Root())

    def test_a_drift_after_a_short_cycle_raises(self):
        _STEPS["n"] = 0
        with self.assertRaises(IllegalArgument):
            settled(Drift())

    def test_independent_loops_each_in_a_cycle_of_its_own_settle_within_a_tolerance(self):
        with self.assertRaises(IllegalArgument):
            settled(Rotations())
        system = settled(Rotations(), settle_tol=1e-12)
        for p in (53, 37, 23):
            r, th, c1, c2 = _ROTATIONS[p]
            C, S = r * math.cos(th), r * math.sin(th)
            det = (1 - C) ** 2 + S * S
            exact = ((1 - C) * c1 - S * c2) / det
            self.assertTrue(math.isclose(getattr(system, f"x{p}"), exact, rel_tol=1e-9, abs_tol=1e-9), p)

    def test_a_loop_of_arrays_settles(self):
        s = math.sqrt(0.9)
        system = settled(Arrays(A=Side(s=s), B=Side(s=s)))
        exact = (s + 1.0) / (1.0 - s * s)
        np.testing.assert_allclose(np.asarray(system.A.x_out, dtype=float), exact, rtol=1e-12)


class TestTheStrictRule(unittest.TestCase):
    """a loop has settled when a pass changes nothing, or, with ``settle_tol=`` stated, when every
    change of a pass is within it; a value that turns infinite or NaN as it changes stops the run;
    the engine accepts nothing else"""

    def test_a_two_cycle_of_its_last_bits_stops_without_a_tolerance(self):
        with self.assertRaises(IllegalArgument) as caught:
            settled(Loop(k=-0.99, d=1.0))
        message = str(caught.exception)
        self.assertIn("settle_tol", message)  # (the way out)
        self.assertIn("by up to", message)  # (how much they still move)
        self.assertFalse(bool(graph.active))

    def test_a_stated_tolerance_accepts_the_last_bits(self):
        a = settled(Loop(k=-0.99, d=1.0), settle_tol=1e-12).a
        self.assertTrue(math.isclose(a, 1.0 / 1.99, rel_tol=1e-11))

    def test_a_stated_tolerance_ends_a_slow_contraction_early(self):
        a = settled(Loop(k=0.99, d=0.01), settle_tol=1e-6).a  # (its fixed point is 1)
        self.assertLess(abs(a - 1.0), 1e-3)
        self.assertNotEqual(a, settled(Loop(k=0.99, d=0.01)).a)  # (at rest it is closer)


if __name__ == "__main__":
    unittest.main()
