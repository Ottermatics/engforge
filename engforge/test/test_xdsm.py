"""The XDSM export: an XDSMjs document read from a problem's declarations, with nothing run."""

import json
import os
import tempfile
import unittest

import numpy as np

from engforge import System, Component, forge, field, Slot, Solver
from engforge.properties import system_property
from engforge.problem import Scope, IllegalArgument
from engforge.problem.graph import graph
from engforge.test.test_verbs import Plant, Sizer

import engforge.logging as _elog

_levels = (_elog.LOG_LEVEL, _elog.LoggingMixin.log_level)
try:
    import examples.design_offdesign as design_offdesign  # the repository's example
except ImportError:  # an installed engforge has no examples
    design_offdesign = None
finally:  # the example quiets logging when it is imported: not for the other tests
    _elog.LOG_LEVEL, _elog.LoggingMixin.log_level = _levels

RAN = []  # what ran while a diagram was drawn (nothing should)


@forge
class Field(System):
    """the largest rectangle a budget fences (examples/field_area.py), with counters on its code"""

    x: float = field(default=1.0)
    y: float = field(default=1.0)
    budget: float = field(default=100.0)
    xv = Solver.declare_var("x")
    xv.add_var_constraint(0.0)
    yv = Solver.declare_var("y")
    yv.add_var_constraint(0.0)
    yv.add_var_constraint(80.0, "max")
    cost = Solver.constraint_inequality("remaining", 0.0)
    obj = Solver.objective("area", kind="max")

    @Solver.procedure
    def note(self):
        RAN.append("procedure")

    @system_property
    def area(self) -> float:
        RAN.append("area")
        return self.x * self.y

    @system_property
    def remaining(self) -> float:
        RAN.append("remaining")
        return self.budget - 2.0 * self.x - self.y


@forge
class Books(Component):
    """builds its references from what it computes, as econ's Economics does"""

    volatile_references = True

    def internal_references(self, recache=True, numeric_only=False):
        RAN.append("internal_references")
        return super().internal_references(recache=recache, numeric_only=numeric_only)


@forge
class BookedField(Field):
    books = Slot.define(Books)


@forge
class Leafy(Component):
    v: float = field(default=1.0)
    vv = Solver.declare_var("v")
    eq = Solver.con_eq("r", 0.0)

    @system_property
    def r(self) -> float:
        return self.v - 2.0


@forge
class Mid(Component):
    b = Slot.define(Leafy)


@forge
class Twin(System):
    """a slot named a_b, and a slot a holding b"""

    a_b = Slot.define(Leafy)
    a = Slot.define(Mid)


def edges(doc) -> dict:
    return {(e["from"], e["to"]): e["name"] for e in doc["edges"]}


class TestXDSM(unittest.TestCase):
    def test_a_solve_inside_a_procedure(self):
        doc = Plant(sizer=Sizer()).xdsm(combos="outer")
        self.assertEqual(
            doc["nodes"],
            [
                {"id": "solver", "name": "Solver", "type": "mda"},
                {"id": "system", "name": "plant", "type": "function"},
                {"id": "p_size", "name": "size()", "type": "function"},
            ],
        )
        self.assertEqual(edges(doc), {("solver", "system"): "d", ("system", "solver"): "g"})
        self.assertEqual(doc["workflow"], ["solver", ["system", "p_size"]])
        self.assertEqual(doc["optpb"], "over d\ng: gap = 0.0\nunknowns - equations = 0")

    def test_a_sweep_draws_the_doe_around_the_driver(self):
        doc = Plant(sizer=Sizer()).xdsm(combos="outer", d=[2.0, 3.0])
        self.assertEqual(doc["nodes"][0], {"id": "doe", "name": "DOE", "type": "doe"})
        self.assertEqual(edges(doc)[("doe", "solver")], "d")
        self.assertEqual(doc["workflow"], ["doe", ["solver", ["system", "p_size"]]])

    def test_an_objective_makes_an_optimizer(self):
        doc = Field().xdsm()
        self.assertEqual(doc["nodes"][0], {"id": "opt", "name": "Optimizer", "type": "optimization"})
        self.assertEqual(
            edges(doc), {("opt", "system"): "x, y", ("system", "opt"): "cost, obj"}
        )
        self.assertEqual(
            doc["optpb"].splitlines(),
            [
                "max area",
                "over 0 <= x, 0 <= y <= 80",
                "cost: remaining >= 0.0",
                "unknowns - equations = 2",
            ],
        )

    def test_nothing_runs_and_nothing_is_left_behind(self):
        RAN.clear()
        f = Field()
        f.xdsm()
        self.assertEqual(RAN, [])  # no getter, no procedure
        self.assertFalse(bool(graph.active))

    def test_nothing_runs_where_references_are_built_by_computing(self):
        # round 3 of the P4 review: drawing built a problem, whose references made econ compute
        # its whole lifecycle (68 getter calls; a getter that raised made the system undrawable)
        RAN.clear()
        BookedField(books=Books()).xdsm()
        self.assertEqual(RAN, [])

    def test_the_selection_is_what_solve_selects(self):
        # round 3 of the P4 review: the selection was split by type, so combos=[...] drew a sweep
        # and no unknowns, scope= was dropped, and an array sweep drew no DOE
        p = lambda: Plant(sizer=Sizer())
        by_text = p().xdsm(combos="outer")
        self.assertEqual(p().xdsm(combos=["outer"]), by_text)
        self.assertEqual(p().xdsm(scope={"combos": "outer"}), by_text)
        swept = p().xdsm(combos="outer", d=np.array([2.0, 3.0]))
        self.assertEqual(swept["nodes"][0]["id"], "doe")
        sequenced = p().xdsm(combos="outer", sequence=[{"d": 2.0}, {"d": 3.0}])
        self.assertEqual(edges(sequenced)[("doe", "solver")], "d")

    def test_node_ids_are_unique(self):
        # round 3 of the P4 review: "." was written "_", so slot a_b and slot a's b were one node
        doc = Twin(a_b=Leafy(), a=Mid(b=Leafy())).xdsm()
        ids = [n["id"] for n in doc["nodes"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("c_a-b", ids)
        self.assertIn("c_a_b", ids)

    def test_what_a_verb_refuses_the_diagram_refuses(self):
        with self.assertRaises(IllegalArgument):
            Field().xdsm(persist=True)  # an option removed in 1.0
        with self.assertRaises(AssertionError):
            Field().xdsm(zzz=[1.0, 2.0])  # no such input

    def test_the_document_is_written_as_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plant.json")
            doc = Plant(sizer=Sizer()).xdsm(path, combos="outer")
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f), doc)


@unittest.skipIf(design_offdesign is None, "the examples are not importable here")
class TestSpool(unittest.TestCase):
    """one model, two problems: the spool's unknowns switch from the hardware (design) to the
    operating point (offdesign), and its signals broadcast them to both children"""

    def doc(self, combos):
        return design_offdesign.spool(theta=1.0).xdsm(combos=combos)

    def test_design(self):
        doc = self.doc("design")
        self.assertEqual([n["id"] for n in doc["nodes"]], ["solver", "system", "c_comp", "c_turb"])
        self.assertEqual(
            edges(doc),
            {
                ("solver", "system"): "A_t, S_t",
                ("system", "solver"): "r_flow, r_shaft",
                ("system", "c_comp"): "N, W",
                ("system", "c_turb"): "W, theta, A_t, S_t",
                ("c_comp", "c_turb"): "PR",
            },
        )
        self.assertEqual(doc["workflow"], ["solver", ["system", "c_comp", "c_turb"]])
        self.assertTrue(doc["optpb"].startswith("over A_t, S_t\n"))
        self.assertTrue(doc["optpb"].endswith("unknowns - equations = 0"))

    def test_offdesign(self):
        doc = self.doc("offdesign")
        self.assertEqual(edges(doc)[("solver", "system")], "N, W")
        self.assertEqual(edges(doc)[("system", "c_turb")], "W, theta, A_t, S_t")
        self.assertTrue(doc["optpb"].startswith("over N, W\n"))


@forge
class Twig(Component):
    x: float = field(default=1.0)


@forge
class Trunk(System):
    a: float = field(default=1.0)
    b: float = field(default=0.0)
    twig: Twig = Slot.define(Twig)
    av = Solver.declare_var("a", combos="fit")
    eq = Solver.con_eq("b", 3.0, combos="fit")

    @system_property
    def total(self) -> float:
        return self.a + self.twig.x

    @Solver.procedure(writes=["b"])
    def set_b(self):
        self.b = self.total * 2

    @system_property
    def odd(self) -> float:
        return self.__dict__["a"]  # the rule cannot follow it: nothing is drawn for it


@forge
class Bough(Component):
    x: float = field(default=1.0)
    y: float = field(default=0.0)

    @system_property
    def odd(self) -> float:
        return self.__dict__["x"]  # the rule cannot follow it


@forge
class Crown(System):
    a: float = field(default=1.0)
    t: Bough = Slot.define(Bough)
    av = Solver.declare_var("a", combos="fit")
    eq = Solver.con_eq("a", 2.0, combos="fit")

    @system_property
    def total(self) -> float:
        return self.a + self.t.odd  # a known row that reads one the rule cannot follow

    @Solver.procedure
    def p(self):
        self.t.y = self.t.x * 2.0 + self.t.odd


class TestTheRows(unittest.TestCase):
    """with ``map=True`` the diagram also draws what the access rows say and the declarations do
    not: what a selected procedure reads and writes, and what a getter reads of another component"""

    def test_without_the_rows_unchanged(self):
        t = Trunk(twig=Twig())
        self.assertEqual(json.dumps(t.xdsm(combos="fit")), json.dumps(t.xdsm(combos="fit", map=False)))

    def test_the_rows_add_procedure_edges_and_getter_reads(self):
        t = Trunk(twig=Twig())
        names = lambda doc: {(e["from"], e["to"]) for e in doc["edges"]}
        plain, mapped = t.xdsm(combos="fit"), t.xdsm(combos="fit", map=True)
        self.assertTrue(names(plain) < names(mapped))
        self.assertIn(("p_set_b", "system"), names(mapped))  # the procedure writes b on the system
        self.assertIn(("c_twig", "system"), names(mapped))  # total (on the system) reads twig.x
        self.assertNotIn("odd", json.dumps(mapped))

    def test_a_known_function_draws_its_own_edges_past_one_the_rule_cannot_follow(self):
        c = Crown(t=Bough())
        names = {(e["from"], e["to"]) for e in c.xdsm(combos="fit", map=True)["edges"]}
        self.assertIn(("c_t", "system"), names)  # total reads t.odd
        self.assertIn(("c_t", "p_p"), names)  # p reads t.x and t.odd
        self.assertIn(("p_p", "c_t"), names)  # p writes t.y

    def test_a_verb_option_removed_is_refused_by_the_diagram_too(self):
        with self.assertRaises(IllegalArgument):
            Trunk(twig=Twig()).xdsm(observe=True)


if __name__ == "__main__":
    unittest.main()
