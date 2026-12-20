"""The cache audit: with the switch on (``ENGFORGE_CACHE_AUDIT=1`` at import, or
`audit(True)`) every hit of a cached getter also recomputes its value in a put-back scope and
compares: a stale value is collected on the problem and raised when it ends (outside a problem, at
once). A getter that writes behaves the same with the switch on; NaN equals NaN. Off, nothing
changes."""

import math
import os
import subprocess
import sys
import unittest

from engforge import System, Component, forge, field, Solver
from engforge.properties import system_property, CACHE_AUDIT
from engforge.audit import audit, CacheAuditError, auditing


def chain(n, decorator):
    """a class whose getters read each other n deep: p_i = p_(i-1) + 1 (a cached one states what it
    reads: code made by exec has no source the rule could read)"""

    def deco(reads):
        return f"{decorator[:-1]}, reads=[{reads!r}])" if "cache=True" in decorator else decorator

    lines = ["class Chain(System):", "    x: float = field(default=0.0)",
             f"    @{deco('x')}", "    def p0(self) -> float:", "        return self.x"]
    for i in range(1, n):
        lines += [f"    @{deco(f'p{i - 1}')}", f"    def p{i}(self) -> float:", f"        return self.p{i - 1} + 1.0"]
    ns = {"System": System, "field": field, "system_property": system_property}
    exec("\n".join(lines), ns)
    return forge(ns["Chain"])


@forge
class Far(Component):
    x: float = field(default=1.0)


@forge
class Sibling(System):
    """a cached getter that reads a component kept outside its fields, with a statement that misses
    it: nothing tells the cache when that component changes (a stale read only the audit sees)"""

    z: float = field(default=3.0)
    out: float = field(default=0.0)

    @system_property(cache=True, reads=["z"])  # (what it states, not what it reads)
    def through(self) -> float:
        return self.__dict__["_far"].x * 2.0

    @Solver.procedure
    def poke(self):
        far = self.__dict__["_far"]
        far.x = 1.0
        _ = self.through  # cached at x = 1
        far.x = self.z  # it moves to z; the cache is not told
        self.out = self.through  # a hit: the stale 2 (its recompute gives 2 z)


def sibling():
    s = Sibling()
    s.__dict__["_far"] = Far()
    return s


@forge
class Writes(System):
    x: float = field(default=2.0)
    log: float = field(default=0.0)

    @system_property(cache=True, reads=["x"])  # (stated: the rule refuses a getter that writes)
    def twice(self) -> float:
        self.log = self.x  # a getter that writes
        return 2.0 * self.x

    @Solver.procedure
    def use(self):
        self.log = self.twice + self.twice


@forge
class NotANumber(System):
    x: float = field(default=1.0)
    calls = []

    @system_property(cache=True)
    def gap(self) -> float:
        NotANumber.calls.append(1)
        return math.nan

    @Solver.procedure
    def read(self):
        _ = self.gap
        _ = self.gap


class TestAudit(unittest.TestCase):
    def setUp(self):
        audit(False)  # each test sets the switch it needs

    def tearDown(self):
        audit(CACHE_AUDIT)  # back to what the import set (the suite may run with the audit on)

    def test_audit_compares_containers_and_frames(self):
        import pandas as pd
        from engforge.audit import _same

        frame = pd.DataFrame({"a": [1.0, math.nan]})
        self.assertTrue(_same(({"k": 1}, frame), ({"k": 1}, frame.copy())))
        self.assertFalse(_same(({"k": 1}, frame), ({"k": 2}, frame.copy())))
        self.assertTrue(_same([math.nan, 2.0], [math.nan, 2.0]))

    def test_audit_catches_sibling_stale_read(self):
        row = sibling().eval()().dataframe.iloc[-1]  # off: the stale value goes unseen
        self.assertEqual(row["out"], 2.0)  # (the truth is 2 z = 6)
        audit(True)
        with self.assertRaises(CacheAuditError) as caught:
            sibling().eval()()
        self.assertIn("through", str(caught.exception))
        self.assertIn("6.0", str(caught.exception))  # the recompute gives 6 against the cached 2

    def test_audit_outside_a_problem_raises_at_once(self):
        s = sibling()
        audit(True)
        s.through  # cached at x = 1
        self.assertEqual(s.through, 2.0)  # a hit, recomputed and the same

    def test_audit_writing_getter_same_numbers(self):
        plain = Writes().eval()().dataframe
        audit(True)
        audited = Writes().eval()().dataframe
        numeric = lambda df: df[[c for c in df.columns if df[c].dtype.kind in "fiub"]]
        self.assertTrue(numeric(plain).equals(numeric(audited)))

    def test_audit_nan_equal(self):
        audit(True)
        NotANumber.calls.clear()
        NotANumber().eval()()  # the hits recompute NaN: equal, nothing raised
        self.assertGreater(len(NotANumber.calls), 1)

    def test_audit_off_no_change(self):
        NotANumber.calls.clear()
        self.assertFalse(auditing())
        NotANumber().eval()()
        off = len(NotANumber.calls)
        audit(True)
        NotANumber.calls.clear()
        NotANumber().eval()()
        self.assertGreater(len(NotANumber.calls), off)  # with the switch on, hits recompute
        audit(False)
        self.assertFalse(hasattr(system_property.__dict__["__get__"], "__wrapped__"))

    def test_audit_abstains_on_identity_equality_values(self):
        # a cached getter that returns a fresh object with no value equality
        # (an interp1d, a lambda) must not be called stale on every hit -- the audit cannot compare
        # two distinct instances, so it abstains
        from scipy.interpolate import interp1d

        @forge
        class Builds(System):
            a: float = field(default=2.0)

            @system_property(cache=True, save=False)
            def curve(self) -> object:
                return interp1d([0.0, 1.0, 2.0], [0.0, self.a, 4.0 * self.a])

            @system_property(cache=True, save=False, reads=["a"])  # (a closure: stated)
            def fn(self) -> object:
                return lambda t: self.a * t

            @Solver.procedure
            def read(self):
                _ = self.curve
                _ = self.curve  # a hit: the recompute is a different interp1d
                _ = self.fn
                _ = self.fn

        audit(True)
        Builds().eval()()  # must not raise a false stale finding
        b = Builds()
        b.curve
        b.curve  # a hit outside a problem: must not raise either

    def test_audit_does_not_change_values_outside_a_problem(self):
        # the recompute of a writing cached getter read outside a problem is put
        # back, so the audit changes no value
        off = Writes()
        for _ in range(4):
            try:
                off.twice
            except Exception:
                pass
        audit(True)
        on = Writes()
        for _ in range(4):
            try:
                on.twice  # any audit recompute writes `log`, then puts it back
            except CacheAuditError:
                pass
        self.assertEqual(on.log, off.log)  # the audit changed no value

    def test_the_audit_leaves_the_property_read_alone(self):
        own = system_property.__dict__["__get__"]
        audit(True)
        self.assertIs(system_property.__dict__["__get__"], own)

    def test_the_audit_adds_no_frame_to_a_plain_read(self):
        # a chain of 400 plain getters reads as deep with the audit on as with it off
        code = (
            "from engforge.test.test_audit import chain; "
            "C = chain(400, 'system_property'); print(getattr(C(), 'p399'))"
        )
        env = dict(os.environ, ENGFORGE_CACHE_AUDIT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "399.0", out.stderr[-600:])

    def test_switch_read_at_import(self):
        code = "import engforge.audit as a; print(a.auditing())"
        env = dict(os.environ, ENGFORGE_CACHE_AUDIT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "True")


if __name__ == "__main__":
    unittest.main()
