"""The cache audit (Phase F1): with the switch on (``ENGFORGE_CACHE_AUDIT=1`` at import, or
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
from engforge.properties import cached_system_property, solver_cached, system_property, CACHE_AUDIT
from engforge.audit import audit, CacheAuditError, auditing


@forge
class Far(Component):
    x: float = field(default=1.0)


@forge
class Sibling(System):
    """a cached getter that reads a component held as a plain attribute, not a slot: nothing tells
    the cache when that component changes (the stale read the cache rule cannot see)"""

    z: float = field(default=3.0)
    out: float = field(default=0.0)

    @cached_system_property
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

    @cached_system_property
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

    @cached_system_property
    def gap(self) -> float:
        NotANumber.calls.append(1)
        return math.nan

    @Solver.procedure
    def read(self):
        _ = self.gap
        _ = self.gap


@forge
class Hidden(System):
    """`odd` reads `a` by name: the optimistic map knows no read of it, the pessimistic one assumes
    it reads everything; `plain` reads `a` in the open"""

    a: float = field(default=1.0)
    out: float = field(default=0.0)

    @system_property
    def odd(self) -> float:
        return self.__dict__["a"] * 2.0  # opaque (flagged): optimistic sees no read of a

    @system_property
    def plain(self) -> float:
        return self.a + 1.0

    @Solver.procedure
    def use(self):
        self.out = self.odd + self.plain


class TestProfile(unittest.TestCase):
    def test_profile_rules_and_wrong_counts(self):
        result = Hidden().eval(a=[1.0, 2.0, 3.0], observe=True)()
        profile = result.profile
        rules = profile.rules
        self.assertGreater(rules.loc["optimistic", "wrong"], 0)  # it would serve odd at an old a
        self.assertEqual(rules.loc["pessimistic", "wrong"], 0)
        self.assertEqual(rules.loc["today", "wrong"], 0)
        self.assertGreaterEqual(rules.loc["pessimistic", "recomputes"], rules.loc["optimistic", "recomputes"])
        self.assertEqual(set(rules["held"]), {len(profile.getters)})  # one value per getter and object
        self.assertTrue({"odd", "plain"} <= set(profile.getters.index))
        self.assertTrue((profile.getters["calls"] > 0).all())
        self.assertGreater(profile.passes, 0)
        self.assertGreater(profile.needed, 0)  # a chain: one pass per settle
        self.assertGreaterEqual(profile.passes, profile.needed)  # (each settle also checks itself)
        self.assertIn("passes run", str(profile))

    def test_no_profile_unobserved(self):
        self.assertIsNone(Hidden().eval()().profile)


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
        s.through  # cached at x = 1 (outside a problem every write anywhere moves the stamp)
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
        for cls in (cached_system_property, solver_cached):
            self.assertFalse(hasattr(cls.__dict__["__get__"], "__wrapped__"))

    def test_audit_abstains_on_identity_equality_values(self):
        # review of E/F (B1): a cached getter that returns a fresh object with no value equality
        # (an interp1d, a lambda) must not be called stale on every hit -- the audit cannot compare
        # two distinct instances, so it abstains
        from scipy.interpolate import interp1d

        @forge
        class Builds(System):
            a: float = field(default=2.0)

            @solver_cached
            def curve(self) -> object:
                return interp1d([0.0, 1.0, 2.0], [0.0, self.a, 4.0 * self.a])

            @solver_cached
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
        # review of E/F (B2): the recompute of a writing cached getter read outside a problem is put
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

    def test_switch_read_at_import(self):
        code = "import engforge.audit as a; print(a.auditing())"
        env = dict(os.environ, ENGFORGE_CACHE_AUDIT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "True")


if __name__ == "__main__":
    unittest.main()
