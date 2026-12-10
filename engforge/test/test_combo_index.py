"""S3: which declarations a problem takes is read off the problem graph: each declaration's node is
tagged with its combos, and a selection's combos are matched once each (the combo index)."""

import unittest
from unittest import mock

from engforge import System, forge, field, Solver, Signal
from engforge.problem_context import ProblemExec
from engforge.problem_graph import graph
import engforge.problem_graph as problem_graph
from engforge.properties import system_property
from engforge.solver_utils import filter_combos


@forge
class Tagged(System):
    x: float = field(default=1.0)
    y: float = field(default=1.0)
    z: float = field(default=0.0)
    w: float = field(default=0.0)
    free = Signal.define("z", "x")  # untagged: part of every problem
    only_c = Signal.define("w", "y", combos="c")
    va = Solver.declare_var("x", combos="a")
    vb = Solver.declare_var("y", combos="b")
    f_ab = Solver.objective("f", combos="a,b")

    @system_property
    def f(self) -> float:
        return (self.x - 2.0) ** 2 + (self.y - 3.0) ** 2

    @Solver.procedure(combos="p")
    def tagged_proc(self):
        pass

    @Solver.procedure
    def every_proc(self):
        pass


def taken(selection):
    """the declarations of Tagged a problem with `selection` takes, by the graph"""
    names = ("free", "only_c", "va", "vb", "f_ab", "tagged_proc", "every_proc")
    return {n for n in names if graph.takes(selection, Tagged, n)}


class TestComboIndex(unittest.TestCase):
    def setUp(self):
        graph.verify(Tagged())  # the class is mapped, as when a problem opens on it

    def test_a_selection_takes_what_its_combos_name(self):
        self.assertEqual(taken({"combos": "a"}), {"free", "every_proc", "va", "f_ab"})
        self.assertEqual(taken({"combos": "b,p"}), {"free", "every_proc", "vb", "f_ab", "tagged_proc"})
        # a tagged signal is also in the default problem ("default" and "signals" are its combos)
        self.assertEqual(taken({"combos": "default"}), {"free", "every_proc", "only_c"})

    def test_patterns_only_and_ignore(self):
        everything = {"free", "every_proc", "only_c", "va", "vb", "f_ab", "tagged_proc"}
        self.assertEqual(taken({"combos": "*"}), everything)
        # f_ab stays: one of its combos (a) is still taken
        self.assertEqual(taken({"combos": "*", "ign_combos": "b"}), everything - {"vb"})
        self.assertEqual(
            taken({"combos": "*", "ign_combos": "a,b"}), everything - {"va", "vb", "f_ab"}
        )
        self.assertEqual(taken({"combos": "*", "only_combos": "b"}), {"free", "every_proc", "vb", "f_ab"})
        self.assertEqual(taken({"combos": "?"}), {"free", "every_proc"})  # only * makes a pattern
        self.assertEqual(taken({"combos": "si*"}), {"free", "every_proc", "only_c"})

    def test_no_combos_takes_none_and_combos_none_takes_every_one(self):
        self.assertEqual(taken({}), {"free", "every_proc"})
        self.assertEqual(len(taken({"combos": None})), 7)

    def test_combos_given_as_a_set_are_read_as_a_list(self):
        # the S4 review: a set raised TypeError (unhashable) in the combo index
        self.assertEqual(taken({"combos": {"b", "p"}}), taken({"combos": "b,p"}))
        ignored = {"combos": "*", "ign_combos": {"a", "b"}}
        self.assertEqual(taken(ignored), taken({"combos": "*", "ign_combos": "a,b"}))
        with ProblemExec(Tagged(), {"combos": {"a", "p"}}, root=True) as pb:
            self.assertEqual(sorted(pb.sesh._procedures), ["every_proc", "tagged_proc"])

    def test_the_graph_agrees_with_each_declaration_s_own_combos(self):
        t = Tagged()
        for sel in ({"combos": "a"}, {"combos": "*", "ign_combos": "a"}, {"combos": "c,p"}):
            for name in ("only_c", "va", "vb", "f_ab"):
                inst = getattr(t, name)
                own = bool(filter_combos(name, inst, sel))
                self.assertEqual(graph.takes(sel, Tagged, name), own, (sel, name))

    def test_combos_given_as_any_iterable_are_read_as_a_list(self):
        # the verification round: dict keys and arrays raised TypeError, a generator took nothing
        import numpy as np

        t = Tagged()
        want = ["every_proc", "tagged_proc"]
        for combos in ({"a": 1, "p": 2}.keys(), np.array(["a", "p"]), (c for c in ("a", "p"))):
            with ProblemExec(t, {"combos": combos}, root=True) as pb:
                self.assertEqual(sorted(pb.sesh._procedures), want, type(combos))
                self.assertEqual(sorted(pb.Xref), ["x"], type(combos))

    def test_each_combo_is_matched_once_per_selection(self):
        sel = {"combos": "a*,b", "ign_combos": "zz"}
        with mock.patch.object(problem_graph, "_matches", wraps=problem_graph._matches) as m:
            first = taken(sel)
            calls = m.call_count
            self.assertGreater(calls, 0)
            self.assertEqual(taken(dict(sel)), first)  # an equal selection: nothing matched again
            self.assertEqual(m.call_count, calls)

    def test_a_problem_runs_the_procedures_the_graph_takes(self):
        t = Tagged()
        with ProblemExec(t, {"combos": "a"}, root=True) as pb:
            self.assertEqual(sorted(pb.sesh._procedures), ["every_proc"])
        with ProblemExec(t, {"combos": "a,p"}, root=True) as pb:
            self.assertEqual(sorted(pb.sesh._procedures), ["every_proc", "tagged_proc"])
            self.assertEqual(sorted(pb.Xref), ["x"])

    def test_a_class_the_graph_does_not_map_is_asked_itself(self):
        class Unmapped:  # not a forge class: no declaration nodes
            pass

        self.assertIsNone(graph.takes({"combos": "a"}, Unmapped, "va"))


def tearDownModule():
    graph.forget(Tagged)


if __name__ == "__main__":
    unittest.main()
