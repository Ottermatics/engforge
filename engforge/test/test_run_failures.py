"""How a run fails. A value a user gives a verb that it does not take is refused by `IllegalArgument`,
naming what was given and what is taken, under ``python -O`` too. An error on the solve paths reaches
the user: the engine's refusal inside the root solve raises at once, another error there falls back
to the minimizer and is named, a model error the one-unknown solve stepped around is named where the
solve does not converge, and a problem's `jacobian` cannot go on without the state it puts back. A
run that fails raises `RunError` (a solve that does not converge where the run is told to raise, a
march whose rates went NaN); a march with nothing to integrate is refused when it is built. A getter
that raises while a row is recorded raises through the run. A failure's traceback is logged once,
and what a solve makes of its objective is said at debug level. The record of an outermost run has
an id."""

import os
import subprocess
import sys
import unittest
import uuid
import warnings
from types import MappingProxyType, SimpleNamespace
from unittest import mock

import engforge
from engforge import Component, Slot, Solver, System, Time, field, forge
from engforge.inputs import load_input_sets, parse_set_overrides
from engforge.problem import IllegalArgument, RunError, compiled, kernel, options
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.results import RECORD_KEYS


@forge
class Gauge(Component):
    v: float = field(default=1.0)

    @system_property
    def w(self) -> float:
        return 2.0 * self.v


@forge
class Rig(System):
    """two inputs and a slot; nothing to integrate"""

    a: float = field(default=1.0)
    b: float = field(default=2.0)
    gauge = Slot.define(Gauge)

    @system_property
    def y(self) -> float:
        return self.a + self.b


@forge
class Refuser(System):
    """x - 2 = 0 from x = 1; past x = 1.5 the engine refuses (`IllegalArgument`)"""

    x: float = field(default=1.0)
    refusals = []
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        if self.x > 1.5:
            Refuser.refusals.append(self.x)
            raise IllegalArgument(f"x = {self.x}: the engine refuses it")
        return self.x - 2.0


@forge
class FlakyRoot(System):
    """1/x - 2 = 0 from x = 2; the model raises once, at the first x other than its start"""

    x: float = field(default=2.0)
    raised = []
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        if self.x != 2.0 and not FlakyRoot.raised:
            FlakyRoot.raised.append(self.x)
            raise RuntimeError(f"x = {self.x}: a flaky model")
        return 1.0 / self.x - 2.0


@forge
class FlakyFree(System):
    """f = -x, no finite optimum; the model raises once, at the first x past 2"""

    x: float = field(default=1.0)
    raised = []
    v = Solver.declare_var("x", combos="b")

    @system_property
    def f(self) -> float:
        if self.x > 2.0 and not FlakyFree.raised:
            FlakyFree.raised.append(self.x)
            raise ValueError(f"x = {self.x}: the model cannot evaluate here")
        return -self.x


@forge
class Walled(System):
    """the limit x <= -5 cannot be met inside the bounds [-3, 4]: no solve converges"""

    x: float = field(default=3.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(-3.0, "min")
    xv.add_var_constraint(4.0, "max")
    obj = Solver.objective("f")
    fence = Solver.con_ineq("room", 0.0)

    @system_property
    def f(self) -> float:
        return (self.x - 1.0) ** 2

    @system_property
    def room(self) -> float:
        return -5.0 - self.x


@forge
class Runaway(System):
    """dh/dt = 1 until h reaches 0.5, NaN past it"""

    h: float = field(default=0.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return 1.0 if self.h < 0.5 else float("nan")


@forge
class Brittle(System):
    """y = 2x, a getter that raises at x = 2"""

    x: float = field(default=1.0)

    @system_property
    def y(self) -> float:
        if self.x == 2.0:
            raise ValueError("y is not defined at x = 2")
        return 2.0 * self.x


@forge
class Broken(System):
    """an objective that raises TypeError at every x"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    o = Solver.objective("f")

    @system_property
    def f(self) -> float:
        return self.x + "a"


@forge
class Even(System):
    """x - 2 = 0: an equation and no objective"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        return self.x - 2.0


@forge
class Loose(System):
    """an unknown with no objective and no equation: a solve for feasibility only"""

    x: float = field(default=1.0)
    xv = Solver.declare_var("x")


@forge
class Tank(System):
    """dh/dt = -h"""

    h: float = field(default=1.0)
    hi = Time.integrate("h", "dh")

    @system_property
    def dh(self) -> float:
        return -self.h


MODELS = (Gauge, Rig, Refuser, FlakyRoot, FlakyFree, Walled, Runaway, Brittle, Broken, Even, Loose, Tank)


def tearDownModule():
    for model in MODELS:
        graph.forget(model)


def logged(test, level):
    """the problem log's records at `level` and above while the block runs (a last record of its
    own ends it, so a block that logs nothing passes too)"""
    return _Logged(test, level)


class _Logged:
    def __init__(self, test, level):
        self.test, self.level = test, level

    def __enter__(self):
        self.cm = self.test.assertLogs(options.log.logger, self.level)
        self.said = self.cm.__enter__()
        return self.said

    def __exit__(self, *exc):
        options.log.logger.log(50, "end of the block")
        return self.cm.__exit__(*exc)


class TestInputsRefused(unittest.TestCase):
    """a value, a group, a path or an input-set file given wrong: `IllegalArgument`, naming it"""

    def refused(self, build) -> str:
        with self.assertRaises(IllegalArgument) as caught:
            build()
        return str(caught.exception)

    def test_a_value_an_input_does_not_take_is_refused_naming_it(self):
        odd = object()
        for build, given in (
            (lambda: Rig().eval(a=odd), "a"),
            (lambda: Rig().eval(a=[1.0, odd]), "a"),
            (lambda: Rig().eval(**{"a,b": [(1.0, odd)]}), "a,b"),
            (lambda: Rig().eval(inputs=[{"a": 1.0}, {"b": odd}]), "b"),
            (lambda: Rig().eval(a=[1.0])(b=odd), "b"),
        ):
            with self.subTest(given=given):
                said = self.refused(build)
                self.assertIn(repr(odd), said)  # what was given
                self.assertIn(given, said)
                self.assertIn("takes a number", said)  # what is taken
        said = self.refused(lambda: Rig().eval(gauge=Rig()))
        self.assertIn("the slot 'gauge' takes a Gauge, not a Rig", said)

    def test_a_group_given_wrong_is_refused_naming_it(self):
        for given, names, says in (
            ({"a,b": [(1.0,)]}, "a,b", "has 1 value"),
            ({"a,b": 3.0}, "a,b", "a list of rows"),
            ({"a,b": [1.0, 2.0]}, "a,b", "is 1.0"),
            ({"a,b": []}, "a,b", "at least one row"),
            ({"a,,b": [(1.0, 2.0)]}, "a,,b", "an empty one"),
            ({"a,a": [(1.0, 2.0)]}, "a,a", "twice"),
            ({"a,b": [(1.0, 2.0)], "a": [3.0]}, "'a'", "once"),
            ({"a,b": [(1.0, 2.0)], "b,gauge.v": [(1.0, 2.0)]}, "'b'", "once"),
        ):
            with self.subTest(given=given):
                said = self.refused(lambda: Rig().eval(**given))
                self.assertIn(names, said)
                self.assertIn(says, said)

    def test_a_path_that_names_no_input_is_refused_naming_it(self):
        for key, says in (
            ("a.x", "'a' is no slot of Rig"),
            ("gauge.nope", "Gauge has no field, property or slot 'nope'"),
            ("gauge.w", "'w' is a property"),
        ):
            with self.subTest(key=key):
                said = self.refused(lambda: Rig().eval(**{key: 2.0}))
                self.assertIn(key, said)
                self.assertIn(says, said)

    def test_an_input_set_file_given_wrong_is_refused_naming_it(self):
        import json
        import tempfile

        for doc, says in (
            ([1, 2], "a JSON object"),
            ({"inputs": {}, "setings": {}}, "'setings'"),
            ({"inputs": [1]}, "'inputs' is an object"),
            ({"settings": 3}, "'settings' is an object"),
            ({"sequence": [1]}, "'sequence' is a list of objects"),
        ):
            with self.subTest(doc=doc):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
                    json.dump(doc, fp)
                try:
                    said = self.refused(lambda: load_input_sets(fp.name))
                finally:
                    os.unlink(fp.name)
                self.assertIn(says, said)
        self.assertIn("KEY=VALUE", self.refused(lambda: parse_set_overrides(["a"])))

    def test_python_O_refuses_a_bad_value_as_well(self):
        # asserts are gone under -O: a value an input does not take was written without a word
        script = (
            "from engforge import System, forge, field\n"
            "from engforge.problem import IllegalArgument\n"
            "@forge\n"
            "class Bare(System):\n"
            "    a: float = field(default=1.0)\n"
            "    b: float = field(default=2.0)\n"
            "for given in ({'a': object()}, {'a,b': [(1.0, object())]}, {'inputs': [{'a': object()}]},\n"
            "              {'a,b': [(1.0,)]}, {'a,,b': [(1.0, 2.0)]}):\n"
            "    try:\n"
            "        Bare().eval(**given)()\n"
            "        print('ran')\n"
            "    except IllegalArgument:\n"
            "        print('refused')\n"
            "    except Exception as error:\n"
            "        print(type(error).__name__)\n"
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(engforge.__file__)))
        env = dict(os.environ, PYTHONPATH=root, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
        out = subprocess.run(
            [sys.executable, "-O", "-c", script], cwd=root, env=env, capture_output=True, text=True, timeout=300
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        lines = [line for line in out.stdout.splitlines() if not line.startswith("[")]
        self.assertEqual(lines, ["refused"] * 5)


class TestTheSolvePaths(unittest.TestCase):
    def setUp(self):
        Refuser.refusals.clear()
        FlakyRoot.raised.clear()
        FlakyFree.raised.clear()

    def test_the_engines_refusal_in_the_root_solve_raises_at_once(self):
        # it was reported as a root failure, and the minimizer ran and met it again
        with logged(self, "WARNING") as said:
            with self.assertRaises(IllegalArgument):
                Refuser().solve()()
        self.assertEqual(len(Refuser.refusals), 1)
        self.assertFalse([line for line in said.output if "root solve failed" in line])
        self.assertFalse(bool(graph.active))

    def test_another_error_in_the_root_solve_falls_back_to_the_minimizer_naming_it(self):
        s = FlakyRoot()
        with logged(self, "WARNING") as said:
            res = s.solve()()
        self.assertTrue(res["output"][0]["success"])
        self.assertAlmostEqual(s.x, 0.5, places=6)
        failed = [line for line in said.output if "root solve failed" in line]
        self.assertEqual(len(failed), 1)
        self.assertIn("RuntimeError", failed[0])
        self.assertIn("a flaky model", failed[0])

    def test_a_one_unknown_solve_that_does_not_converge_names_the_model_error_it_stepped_around(self):
        s = FlakyFree()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = s.solve(vars="x", obj="f", combos="b")()  # (a penalty: the solve went on past it)
        out = res["output"][0]
        self.assertFalse(out["success"])
        self.assertEqual(len(FlakyFree.raised), 1)
        message = out["ans"].message
        self.assertIn("ValueError", message)
        self.assertIn("the model cannot evaluate here", message)
        self.assertIn(repr(FlakyFree.raised[0]), message)  # where
        FlakyFree.raised.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(RunError) as caught:
                FlakyFree().solve(vars="x", obj="f", combos="b", on_fail="raise")()
        self.assertIn("the model cannot evaluate here", str(caught.exception))

    def test_a_jacobian_that_cannot_record_the_state_to_put_back_raises(self):
        # it went on with nothing to put back
        real = graph.walk
        calls = []

        def walk(*a, **kw):
            calls.append(a)
            if len(calls) == 1:
                raise RuntimeError("the state cannot be read")
            return real(*a, **kw)

        s = Refuser()
        with mock.patch.object(graph, "walk", walk):
            with self.assertRaises(RuntimeError):
                s.solve().jacobian()
        self.assertEqual(s.x, 1.0)
        self.assertFalse(bool(graph.active))
        self.assertEqual(s.solve().jacobian().shape, (1, 1))  # (unpatched: taken)

    def test_a_declared_bound_is_read_and_a_path_that_names_nothing_raises(self):
        self.assertEqual(compiled._declared_bounds(Walled(), "x"), (-3.0, 4.0))
        self.assertEqual(compiled._declared_bounds(Rig(), "a"), (None, None))  # (no declaration)
        with self.assertRaises(KeyError):  # (it answered no bound)
            compiled._declared_bounds(Rig(), "nope")

    def test_the_state_a_step_hands_over_raises_what_reading_an_unknown_raises(self):
        # an unknown whose read raised anything was left out of the step's state; one its object
        # holds no value for yet (AttributeError) still is
        class Read:
            def __init__(self, error):
                self.error = error

            def value(self):
                raise self.error

        def state_of(**refs):
            return kernel._state_at(
                SimpleNamespace(_active_case=None, verb="solve", plan=SimpleNamespace(Xref=refs))
            )

        with self.assertRaises(ValueError):
            state_of(x=Read(ValueError("the unknown cannot be read")))
        self.assertEqual(dict(state_of(x=Read(AttributeError("x")))), {})
        w = Walled()
        with w.solve() as p:
            state = p.next()[1]
            p.stop()
            while p.next():
                pass
        self.assertIsInstance(state, MappingProxyType)
        self.assertEqual(list(state.values()), [3.0])


class TestARunThatFails(unittest.TestCase):
    def test_a_solve_that_does_not_converge_told_to_raise_raises_RunError(self):
        w = Walled()
        with self.assertRaises(RunError) as caught:
            w.solve(on_fail="raise")()
        self.assertIn("didnt converge", str(caught.exception))
        self.assertEqual(w.x, 3.0)  # put back
        self.assertFalse(bool(graph.active))

    def test_a_march_whose_rates_go_nan_raises_RunError(self):
        r = Runaway()
        with self.assertRaises(RunError) as caught:
            r.simulate(dt=0.1, duration=1.0)()
        said = str(caught.exception)
        self.assertIn("NaN", said)
        self.assertIn("'h'", said)
        self.assertEqual(r.h, 0.0)
        self.assertFalse(bool(graph.active))

    def test_a_march_with_nothing_to_integrate_is_refused_when_it_is_built(self):
        # it was built, and raised Exception("no transient parameters found") when called
        with self.assertRaises(IllegalArgument) as caught:
            Rig().simulate(dt=0.1, duration=1.0)
        self.assertIn("nothing to integrate", str(caught.exception))
        self.assertEqual(len(Tank().simulate(dt=0.1, duration=0.2)().dataframe), 3)


class TestAGetterThatRaisesAsARowIsRecorded(unittest.TestCase):
    def test_it_raises_through_the_run(self):
        # the row held NaN, the traceback was logged and the run went on
        s = Brittle()
        with self.assertRaises(ValueError) as caught:
            s.eval(x=[1.0, 2.0, 3.0])()
        self.assertIn("y is not defined at x = 2", str(caught.exception))
        self.assertEqual(s.x, 1.0)
        self.assertFalse(bool(graph.active))

    def test_on_fail_decides_as_for_any_error(self):
        res = Brittle().eval(x=[1.0, 2.0, 3.0], on_fail="skip")()
        self.assertEqual(res.dataframe["x"].tolist(), [1.0, 3.0])
        self.assertEqual(res.dataframe["y"].tolist(), [2.0, 6.0])
        self.assertEqual([len(c.rows) for c in res.cases], [1, 0, 1])


class TestWhatIsLogged(unittest.TestCase):
    def test_a_failure_s_traceback_is_logged_once(self):
        # it was logged once per nesting level: three times for a failed solve point
        with logged(self, "ERROR") as said:
            with self.assertRaises(TypeError):
                Broken().solve()()
        tracebacks = [line for line in said.output if "Traceback" in line]
        self.assertEqual(len(tracebacks), 1)

    def test_a_feasibility_solve_is_said_only_where_a_solve_runs_at_debug_level(self):
        # every simulate said "no objective; solving for feasibility only" at INFO
        with mock.patch.object(options.log, "log_level", 10):
            with logged(self, "DEBUG") as said:
                Tank().simulate(dt=0.1, duration=0.2)()
                Tank().eval()()
            self.assertFalse([r for r in said.records if "feasibility" in r.getMessage()])
            with logged(self, "DEBUG") as said:
                Loose().solve()()
            found = [r for r in said.records if "feasibility only" in r.getMessage()]
            self.assertTrue(found)
            self.assertEqual({r.levelname for r in found}, {"DEBUG"})

    def test_an_objective_made_from_the_equations_is_said_at_debug_level(self):
        with mock.patch.object(options.log, "log_level", 10):
            with logged(self, "DEBUG") as said:
                Even().solve()()
        found = [r for r in said.records if "making Yobj" in r.getMessage()]
        self.assertTrue(found)
        self.assertEqual({r.levelname for r in found}, {"DEBUG"})
        with logged(self, "INFO") as said:
            Even().solve()()
        self.assertFalse([line for line in said.output if "making Yobj" in line])


class TestTheRecordId(unittest.TestCase):
    def test_an_outermost_run_s_record_has_an_id(self):
        pb = Rig().eval(a=[1.0, 2.0])
        first, second = pb(), pb()
        for res in (first, second):
            self.assertEqual(str(uuid.UUID(res.id, version=4)), res.id)
        self.assertNotEqual(first.id, second.id)  # (each run its own)
        df = first.record
        self.assertEqual(df.index.names[0], "record")
        self.assertEqual(set(df.index.get_level_values("record")), {first.id})

    def test_a_run_inside_it_is_that_id_and_its_own_keys(self):
        s = Rig()
        inner = []
        with s.eval(a=[1.0, 2.0]) as p:
            while p.next():
                inner.append(s.eval(b=[3.0], name="inner")())
        df = p.result.record
        self.assertIsNone(inner[0].id)  # (its rows are in the record of the outermost run)
        self.assertEqual(set(df.index.get_level_values("record")), {p.result.id})
        rows = df.xs("inner", level="label")
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(rows.index.get_level_values("eval")), [0, 1])

    def test_a_problem_is_not_named_record(self):
        self.assertIn("record", RECORD_KEYS)
        with self.assertRaises(IllegalArgument) as caught:
            Rig().eval(name="record")
        self.assertIn("record", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
