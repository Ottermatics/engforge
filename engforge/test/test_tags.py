"""What a problem asks for (`tags=`) of what its system declares (`tag=`): one rule for every kind of
declaration, what an entry can name, an entry that names nothing, the tag of a slot (its whole part), the
tags a system has, and a solve left with nothing to solve."""

import copy
import pickle
import unittest
import warnings

import numpy as np

from engforge import Component, Signal, Slot, Solver, System, Time, field, forge
from engforge.component_collections import ComponentDict
from engforge.problem import IllegalArgument, ProblemWarning, Scope
from engforge.problem.graph import graph
from engforge.properties import system_property
from engforge.selection import KINDS, Selection, matcher


# ------------------------------------------------------------------------ one of every kind
@forge
class Kinds(System):
    """of every kind of declaration one without a tag, one tagged fit and one tagged default"""

    u: float = field(default=2.0)
    uf: float = field(default=2.0)
    ud: float = field(default=2.0)
    s: float = field(default=0.0)
    sf: float = field(default=0.0)
    sd: float = field(default=0.0)
    h: float = field(default=0.0)
    hf: float = field(default=0.0)
    hd: float = field(default=0.0)
    unit: float = field(default=1.0)

    free_u = Solver.declare_var("u")
    fit_u = Solver.declare_var("uf", tag="fit")
    dflt_u = Solver.declare_var("ud", tag="default")
    free_e = Solver.con_eq("u", 1.0)
    fit_e = Solver.con_eq("uf", 1.0, tag="fit")
    dflt_e = Solver.con_eq("ud", 1.0, tag="default")
    free_l = Solver.limit("u", min=0.0)
    fit_l = Solver.limit("uf", min=0.0, tag="fit")
    dflt_l = Solver.limit("ud", min=0.0, tag="default")
    free_o = Solver.objective("size")
    fit_o = Solver.objective("size", tag="fit")
    dflt_o = Solver.objective("size", tag="default")
    free_s = Signal.define("s", "unit")
    fit_s = Signal.define("sf", "unit", tag="fit")
    dflt_s = Signal.define("sd", "unit", tag="default")
    free_t = Time.integrate("h", "unit")
    fit_t = Time.integrate("hf", "unit", tag="fit")
    dflt_t = Time.integrate("hd", "unit", tag="default")

    @system_property
    def size(self) -> float:
        return self.u**2

    @Solver.procedure
    def free_p(self):
        pass

    @Solver.procedure(tag="fit")
    def fit_p(self):
        pass

    @Solver.procedure(tag="default")
    def dflt_p(self):
        pass


#: the declarations of `Kinds` of each kind, by the names a problem has them under
NAMED = {
    "unknowns": {"u": "free", "uf": "fit", "ud": "default"},
    "states": {"h": "free", "hf": "fit", "hd": "default"},
    **{
        kind: {f"free_{x}": "free", f"fit_{x}": "fit", f"dflt_{x}": "default"}
        for kind, x in (("equations", "e"), ("objectives", "o"), ("signals", "s"), ("procedures", "p"))
    },
    "limits": {"free_l.min": "free", "fit_l.min": "fit", "dflt_l.min": "default"},  # (each by its side)
}


def taken(system, **options) -> dict:
    """the names a problem on `system` with `options` has, by kind"""
    with Scope(system, dict(options), root=True) as run:
        plan = run.plan
        table = lambda name: set(plan.ref_attrs.get(name) or ())
        return {
            "unknowns": table("solver.var"),
            "equations": table("solver.eq"),
            "limits": table("solver.limit"),
            "objectives": table("solver.obj"),
            "signals": table("signal.signal"),
            "states": set(plan.integrator_var_refs),
            "procedures": set(plan._procedures),
        }


class TestOneRuleForEveryKind(unittest.TestCase):
    """what has no tag is in every problem; what has one is in those that ask for it, and a plain call asks
    for ``default``"""

    def test_what_a_problem_has(self):
        for tags, which in (
            (None, {"free", "default"}),
            ("default", {"free", "default"}),
            ("fit", {"free", "fit"}),
            ("default,fit", {"free", "default", "fit"}),
            ("", {"free"}),
            ("*", {"free", "default", "fit"}),
            ("fi*", {"free", "fit"}),
            ("!default", {"free"}),
            ("fit,!fit", {"free"}),
            ("*,!fit", {"free", "default"}),
        ):
            options = {} if tags is None else {"tags": tags}
            found = taken(Kinds(), **options)
            for kind, names in NAMED.items():
                with self.subTest(tags=tags, kind=kind):
                    self.assertEqual(found[kind], {n for n, tag in names.items() if tag in which})

    def test_no_tags_given_is_the_same_as_none(self):
        self.assertEqual(taken(Kinds(), tags=None), taken(Kinds()))

    def test_a_kind_names_every_one_of_it(self):
        plain = taken(Kinds())
        for kind, names in NAMED.items():
            with self.subTest(kind):
                more, less = taken(Kinds(), tags=f"default,{kind}"), taken(Kinds(), tags=f"!{kind}")
                self.assertEqual(more, {**plain, kind: set(names)})
                self.assertEqual(less, {**plain, kind: set()})

    def test_a_path_names_one(self):
        plain = taken(Kinds())
        for kind, name in (("unknowns", "uf"), ("states", "hf"), ("equations", "fit_e"), ("procedures", "fit_p")):
            with self.subTest(name):
                self.assertEqual(taken(Kinds(), tags=f"default,{name}"), {**plain, kind: plain[kind] | {name}})
        for kind, name in (("unknowns", "u"), ("states", "h"), ("signals", "free_s"), ("procedures", "free_p")):
            with self.subTest(name):
                self.assertEqual(taken(Kinds(), tags=f"!{name}"), {**plain, kind: plain[kind] - {name}})
        for name in ("fit_l", "fit_l.min"):  # (a limit, or a side of it)
            with self.subTest(name):
                self.assertEqual(taken(Kinds(), tags=f"default,{name}"), {**plain, "limits": plain["limits"] | {"fit_l.min"}})
        for name in ("free_l", "free_l.min"):
            with self.subTest(name):
                self.assertEqual(taken(Kinds(), tags=f"!{name}"), {**plain, "limits": plain["limits"] - {"free_l.min"}})

    def test_the_tags_are_given_as_text_or_as_any_iterable(self):
        want = taken(Kinds(), tags="default,fit")
        for given in (["default", "fit"], ("default", " fit "), {"default", "fit"}, {"default": 1, "fit": 2}.keys(),
                      np.array(["default", "fit"]), (t for t in ("default", "fit")), " default , fit "):
            with self.subTest(type(given).__name__):
                self.assertEqual(taken(Kinds(), tags=given), want)

    def test_a_march_goes_as_long_as_the_states_it_has(self):
        for tags, ends in ((None, (1.0, 0.0, 1.0)), ("fit", (1.0, 1.0, 0.0)), ("!states", None)):
            k = Kinds()
            run = lambda: k.simulate(dt=0.5, duration=1.0, revert=False, **({"tags": tags} if tags else {}))()
            with self.subTest(tags):
                if ends is None:
                    with self.assertRaises(IllegalArgument) as refusal:
                        run()
                    self.assertIn("nothing to integrate", str(refusal.exception))
                    continue
                run()
                for got, want in zip((k.h, k.hf, k.hd), ends):
                    self.assertAlmostEqual(got, want, places=9)


class TestMatcher(unittest.TestCase):
    """the one pattern: a ``*`` is any text"""

    def test_a_star_is_any_text_and_nothing_else_is_special(self):
        for pattern, name, right in (
            ("design", "design", True),
            ("design", "Design", False),
            ("des*", "design", True),
            ("des*", "Design", False),
            ("*", "a.b", True),
            ("*", "", True),
            ("pipes.*.q", "pipes.a.b.q", True),
            ("pipes.*.q", "pipes.q", False),
            ("*sims*", "my_sims_1", True),
            ("a?", "ab", False),
            ("a?", "a?", True),
            ("[ab]*", "ab", False),
            ("a.b", "axb", False),
        ):
            with self.subTest(pattern=pattern, name=name):
                self.assertIs(matcher(pattern)(name), right)


# ------------------------------------------------------------------------ two wrong answers it ends
@forge
class Box(System):
    """light at x = -2, where its unknown may not go: x >= 0, which goes with it; x <= 0.5 by a tag"""

    x: float = field(default=1.0)
    width = Solver.declare_var("x", min=0.0, tag="size")
    small = Solver.limit("x", max=0.5, tag="narrow")
    light = Solver.objective("cost", tag="size")

    @system_property
    def cost(self) -> float:
        return (self.x + 2.0) ** 2


@forge
class Walls(System):
    """light at x = -2, its unknown kept above two numbers and two functions, all but the first asked for by
    a tag"""

    x: float = field(default=4.0)
    width = Solver.declare_var("x", min=0.0, tag="size")
    first = Solver.limit("x", min=1.0, tag="firm")
    second = Solver.limit("x", min=lambda s, p: 2.0, tag="read")
    third = Solver.limit("x", min=lambda s, p: 1.5, tag="low")
    light = Solver.objective("cost", tag="size")

    @system_property
    def cost(self) -> float:
        return (self.x + 2.0) ** 2


@forge
class Pipe(Component):
    """finds its own velocity: head = v**2"""

    head: float = field(default=9.0)
    v: float = field(default=1.0)
    speed = Solver.declare_var("v")
    balance = Solver.con_eq("resid", 0.0)
    wide = Solver.declare_var("head", tag="design")

    @system_property
    def resid(self) -> float:
        return self.head - self.v**2


@forge
class Plant(System):
    """sized for a flow through its pipe: area * v = 6"""

    pipe = Slot.define(Pipe)
    area: float = field(default=1.0)
    size = Solver.declare_var("area", tag="plant")
    enough = Solver.con_eq("flow", 6.0, tag="plant")

    @system_property
    def flow(self) -> float:
        return self.area * self.pipe.v


@forge
class Twice(System):
    """one field declared an unknown under two tags, each with a limit of its own"""

    x: float = field(default=1.0)
    first = Solver.declare_var("x", min=0.0, tag="a")
    second = Solver.declare_var("x", min=5.0, tag="b")
    light = Solver.objective("cost")

    @system_property
    def cost(self) -> float:
        return (self.x + 2.0) ** 2


@forge
class TwoRates(System):
    """one state with two rates, a tag each"""

    h: float = field(default=0.0)
    low: float = field(default=1.0)
    high: float = field(default=10.0)
    slow = Time.integrate("h", "low", tag="slow")
    fast = Time.integrate("h", "high", tag="fast")


class TestWhatGoesTogether(unittest.TestCase):
    def test_a_field_declared_under_two_tags_has_what_each_declares(self):
        for tags, x in (("a", 0.0), ("b", 5.0), ("a,b", 5.0)):
            with self.subTest(tags):
                two = Twice()
                self.assertTrue(two.solve(tags=tags)()["output"][0]["success"])
                self.assertAlmostEqual(two.x, x, places=9)

    def test_a_state_has_the_rate_that_is_asked_for(self):
        for tags, h in (("slow", 1.0), ("fast", 10.0)):
            with self.subTest(tags):
                two = TwoRates()
                two.simulate(dt=0.5, duration=1.0, revert=False, tags=tags)()
                self.assertAlmostEqual(two.h, h, places=9)
        for run in (lambda t: t.simulate(dt=0.5, duration=1.0, tags="slow,fast")(), lambda t: t.solve(steady=True, tags="*")()):
            with self.assertRaises(IllegalArgument) as refusal:
                run(TwoRates())
            for text in ("'h'", "slow", "fast"):
                self.assertIn(text, str(refusal.exception))

    def test_a_limit_goes_with_its_unknown(self):
        box = Box()
        box.solve(tags="size")()
        self.assertAlmostEqual(box.x, 0.0, places=9)
        self.assertEqual(self.bounds(Box(), "size"), [0.0, None])
        self.assertEqual(self.bounds(Box(), "size,narrow"), [0.0, 0.5])
        self.assertEqual(self.bounds(Box(), "size,!limits"), [None, None])
        self.assertEqual(self.bounds(Box(), "size,!x.min"), [None, None])
        self.assertEqual(self.bounds(Box(), "size,small"), [0.0, 0.5])
        self.assertEqual(self.bounds(Box(), "size,small.max"), [0.0, 0.5])
        self.assertEqual(self.bounds(Box(), "size,narrow,!small.max"), [0.0, None])

    def bounds(self, system, tags) -> list:
        with Scope(system, {"tags": tags}, root=True) as run:
            return [None if b is None else float(b) for b in run.plan.constraints["bounds"][0]]

    def test_two_limits_of_one_kind_hold_together(self):
        for tags, x in (("size", 0.0), ("size,firm", 1.0), ("size,firm,read", 2.0), ("size,read", 2.0)):
            with self.subTest(tags):
                walls = Walls()
                out = walls.solve(tags=tags)()["output"][0]
                self.assertTrue(out["success"])
                self.assertAlmostEqual(walls.x, x, places=6)
        out = Walls().solve(tags="size,read,low")()["output"][0]  # (each reported by its own name)
        self.assertEqual(set(out["Ycon"]), {"second.min", "third.min"})
        self.assertAlmostEqual(out["Ycon"]["second.min"], 0.0, places=6)
        self.assertAlmostEqual(out["Ycon"]["third.min"], 0.5, places=6)

    def test_a_part_that_balances_itself_does_so_in_the_problem_around_it(self):
        plant = Plant()
        out = plant.solve(tags="plant")()["output"][0]
        self.assertTrue(out["success"])
        self.assertEqual(set(out["Xans"]), {"area", "pipe.v"})
        self.assertAlmostEqual(plant.pipe.v, 3.0, places=9)
        self.assertAlmostEqual(plant.area, 2.0, places=9)


class TestWhatAnEntryNames(unittest.TestCase):
    def test_a_tag_inside_a_part(self):
        self.assertEqual(taken(Plant(), tags="design")["unknowns"], {"pipe.v", "pipe.head"})
        self.assertEqual(taken(Plant(), tags="pipe.design")["unknowns"], {"pipe.v", "pipe.head"})
        self.assertEqual(taken(Plant(), tags="plant,!pipe.*")["unknowns"], {"area"})
        self.assertEqual(taken(Plant(), tags="pipe.*")["unknowns"], {"pipe.v", "pipe.head"})

    def test_a_side_of_a_limit_is_named_by_the_limit_and_by_the_side(self):
        """each of the two may be a pattern; one that is no name of a side (``*x``) does not name every max"""
        for tags, limits in (("small.max", 1), ("*.max", 1), ("small.*", 1), ("s*.m*", 1), ("sm*", 1), ("*x", 0), ("*ax", None),
                             ("size,narrow,!*x", 1), ("size,narrow,!*.max", 0), ("size,narrow,!small.*", 0)):
            with self.subTest(tags):
                if limits is None:
                    with self.assertRaises(IllegalArgument):
                        taken(Box(), tags=tags)
                    continue
                self.assertEqual(taken(Box(), tags=tags)["limits"], {"small.max"} if limits else set())
        self.assertEqual(taken(Box(), tags="*x")["unknowns"], {"x"})
        self.assertEqual(TestWhatGoesTogether().bounds(Box(), "size,!x.*"), [None, None])

    def test_an_inactive_one_is_taken_by_its_whole_path(self):
        plant = Plant()
        plant.pipe.solvers["wide"]._active = False
        for tags, named in (("design", False), ("pipe.*", False), ("*", False), ("pipe.head", True)):
            with self.subTest(tags):
                self.assertEqual("pipe.head" in taken(plant, tags=tags)["unknowns"], named)

    def test_a_selection_says_what_it_asks(self):
        asked = Selection("fit,turb.*,!lim")
        self.assertEqual((asked.take, asked.leave), (("fit", "turb.*"), ("lim",)))
        self.assertEqual(Selection("!a").take, ("default",))
        self.assertEqual((Selection("").take, Selection(None).take), ((), ("default",)))
        self.assertEqual(Selection("a, b"), Selection(["a", "b"]))
        self.assertIn("parts", KINDS)


# ------------------------------------------------------------------------ an entry that names nothing
#: what `Shop.count` ran at
RAN = []


@forge
class Cooled(Component):
    """a part with a tag of its own"""

    t: float = field(default=0.0)
    drive = Solver.declare_var("t", tag="chill")
    low = Solver.con_eq("t", -5.0, tag="chill")


@forge
class Shop(System):
    """an unknown `made` and its equation, tagged fit, a limit tagged tight, and a slot for a part"""

    made: float = field(default=1.0)
    part = Slot.define(Component, none_ok=True, default_ok=False)
    output = Solver.declare_var("made", tag="fit")
    cap = Solver.limit("made", max=9.0, tag="tight")
    enough = Solver.con_eq("made", 4.0, tag="fit")

    @Solver.procedure(tag="counted")
    def count(self):
        RAN.append(self.made)


class TestAnEntryThatNamesNothing(unittest.TestCase):
    def refused(self, make, *says):
        with self.assertRaises(IllegalArgument) as refusal:
            make()
        for text in says:
            self.assertIn(text, str(refusal.exception))
        self.assertFalse(graph.active)

    def test_it_is_refused_before_anything_runs(self):
        shop = Shop()
        RAN.clear()
        self.refused(lambda: shop.solve(tags="fti,counted")(), "'fti'", "did you mean 'fit'", "counted, fit, tight")
        self.assertEqual((shop.made, RAN), (1.0, []))
        self.refused(lambda: shop.eval(tags="fti")(), "'fti'")
        self.refused(lambda: shop.solve(tags="fit,!tigth")(), "'!tigth'", "did you mean 'tight'")
        self.refused(lambda: shop.solve(tags="ft*")(), "'ft*'")
        self.refused(lambda: Plant().solve(tags="pipe.v,pump.v")(), "'pump.v'", "pipe.v")

    def test_an_unknown_goes_by_its_field(self):
        self.refused(lambda: Shop().solve(tags="output")(), "'output'", "'made'")
        self.refused(lambda: Plant().solve(tags="pipe.speed")(), "'pipe.speed'", "'pipe.v'")

    def test_what_is_always_there_to_ask_for(self):
        for tags in ("default", "", "*", "fit,!signals", "fit,states", "tight", "tight,!cap.max", "counted", "!count"):
            with self.subTest(tags):
                Shop().eval(tags=tags)()

    def test_a_part_that_an_input_puts_in_brings_its_tags(self):
        out = Shop().solve(tags="chill", part=Cooled())()["output"][0]
        self.assertEqual(set(out["Xans"]), {"part.t"})
        Shop().eval(tags="chill", part=[Cooled(), Cooled(t=1.0)])()
        Shop().eval(tags="chill", inputs=[{"part": Cooled()}])()
        self.refused(lambda: Shop().solve(tags="chlil", part=Cooled())(), "'chlil'", "did you mean 'chill'")
        shop = Shop()
        problem = shop.solve(tags="chill")
        self.refused(problem, "'chill'")  # (its slot is empty)
        self.assertEqual(set(problem(part=Cooled())["output"][0]["Xans"]), {"part.t"})  # (the call's input)

    def test_a_problem_inside_another_is_asked_as_it_starts(self):
        shop = Shop()
        outer = shop.eval(made=[1.0, 2.0])
        outer.solve(tags="fti", name="inner")
        self.refused(outer, "'fti'")

    def test_a_problem_refused_at_a_step_is_no_result_of_it(self):
        shop = Shop()
        inner = shop.solve(tags="chill")
        with shop.eval() as outer:
            while outer.next():
                self.assertRaises(IllegalArgument, inner)
        shop.part = Cooled()
        self.assertTrue(inner()["output"][0]["success"])

    def test_a_drawing_is_refused_too(self):
        self.refused(lambda: Shop().xdsm(tags="fti"), "'fti'", "did you mean 'fit'")


# ------------------------------------------------------------------------ the tag of a slot
@forge
class Heater(Component):
    """an unknown with its equation, a signal, a state and a procedure, none tagged; a design of its own"""

    power: float = field(default=1.0)
    goal: float = field(default=7.0)
    seen: float = field(default=0.0)
    hot: float = field(default=0.0)
    ran: int = field(default=0)
    move = Solver.declare_var("power")
    law = Solver.con_eq("miss", 0.0)
    look = Signal.define("seen", "goal")
    warm = Time.integrate("hot", "power")
    size = Solver.declare_var("goal", tag="design")
    sized = Solver.con_eq("goal", 4.0, tag="design")

    @system_property
    def miss(self) -> float:
        return self.power - self.goal / 2.0

    @Solver.procedure
    def note(self):
        self.ran = 1


@forge
class Heaters(ComponentDict):
    component_type: type = Heater


@forge
class House(System):
    heater = Slot.define(Heater, tag="winter")
    fan = Slot.define(Heater)
    rooms = Slot.define_iterator(Heaters, tag="winter")


@forge
class Ticking(Component):
    @Solver.procedure(mode="each")
    def tick(self):
        pass


@forge
class Clock(System):
    x: float = field(default=0.0)
    rate: float = field(default=1.0)
    part = Slot.define(Ticking, tag="ticks")
    run = Time.integrate("x", "rate")


class TestWhatATagIs(unittest.TestCase):
    """a tag is a plain name: what a problem asks with is refused where a tag is given"""

    DECLARED = (
        lambda tag: Solver.declare_var("x", tag=tag),
        lambda tag: Solver.con_eq("x", tag=tag),
        lambda tag: Solver.limit("x", min=0, tag=tag),
        lambda tag: Solver.objective("x", tag=tag),
        lambda tag: Signal.define("x", "y", tag=tag),
        lambda tag: Time.integrate("x", "y", tag=tag),
        lambda tag: Solver.procedure(tag=tag),
        lambda tag: Slot.define(Component, tag=tag),
        lambda tag: Slot.define_iterator(Heaters, tag=tag),
    )

    def test_a_pattern_a_path_and_a_kind_are_none(self):
        for i, declare in enumerate(self.DECLARED):
            for tag, says in (("a*", "a*"), ("!a", "!a"), ("turb.design", "path"), (["a", "signals"], "kind")):
                with self.subTest(declaration=i, tag=tag), self.assertRaises(ValueError) as refusal:
                    declare(tag)
                self.assertIn(says, str(refusal.exception))

    def test_several_are_given_as_text_or_as_a_list(self):
        for tag, tags in ((" a, b ", ("a", "b")), (["a", "b"], ("a", "b")), ("", ()), (None, ())):
            with self.subTest(tag):
                self.assertEqual(Solver.declare_var("x", tag=tag).tags, tags)

    def test_a_slot_names_the_keyword_it_takes(self):
        with self.assertRaises(TypeError) as refusal:
            Slot.define(Component, tags="winter")
        self.assertIn("tag='winter'", str(refusal.exception))


class TestTheTagOfASlot(unittest.TestCase):
    """its part is in a problem only where the tag is asked for, and the part's own tags count only then"""

    def state(self, part) -> tuple:
        return tuple(round(v, 6) for v in (part.power, part.goal, part.seen, part.hot, part.ran))

    def test_the_whole_part_follows_it(self):
        off, on = (1.0, 7.0, 0.0, 0.0, 0), (3.5, 7.0, 7.0, 0.0, 1)
        for tags, heater, fan in (
            (None, off, on),
            ("winter", on, on),
            ("design", off, (2.0, 4.0, 4.0, 0.0, 1)),
            ("winter,design", (2.0, 4.0, 4.0, 0.0, 1), (2.0, 4.0, 4.0, 0.0, 1)),
            ("heater", on, on),
            ("heater.design", (2.0, 4.0, 4.0, 0.0, 1), on),  # (what is asked for in a part brings the part)
            ("heater.*", (2.0, 4.0, 4.0, 0.0, 1), on),
            ("heat*.design", (2.0, 4.0, 4.0, 0.0, 1), on),
            ("*,!winter", off, (2.0, 4.0, 4.0, 0.0, 1)),
            ("!fan", off, off),
        ):
            with self.subTest(tags):
                house = House()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ProblemWarning)  # (one of them has nothing to solve)
                    house.solve(**({"tags": tags} if tags else {}))()
                self.assertEqual((self.state(house.heater), self.state(house.fan)), (heater, fan))

    def test_a_march_leaves_its_states(self):
        for tags, hot in (("default", 0.0), ("winter", 2.0)):
            with self.subTest(tags):
                house = House()
                house.simulate(dt=1.0, duration=2.0, revert=False, tags=tags)()
                self.assertAlmostEqual(house.heater.hot, hot, places=9)
                self.assertAlmostEqual(house.fan.hot, 2.0, places=9)

    def test_the_members_of_a_collection_too(self):
        for tags, power in (("default", 1.0), ("winter", 3.5)):
            with self.subTest(tags):
                house = House()
                house.rooms["a"] = Heater()
                house.solve(tags=tags)()
                self.assertAlmostEqual(house.rooms["a"].power, power, places=6)

    def test_a_part_two_slots_hold_is_in_where_one_of_them_is(self):
        part = Heater()
        house = House(heater=part, fan=part)
        house.solve()()
        self.assertAlmostEqual(part.power, 3.5, places=6)

    def test_its_code_at_the_output_times_does_not_run(self):
        """(a march with no output times refuses code that runs at them)"""
        for given in ({}, {"part": Ticking()}):
            with self.subTest(given):
                clock = Clock(part=Ticking())
                clock.simulate(dt="adaptive", duration=1.0, **given)()
                with self.assertRaises(IllegalArgument) as refusal:
                    clock.simulate(dt="adaptive", duration=1.0, tags="ticks", **given)()
                self.assertIn("tick", str(refusal.exception))

    def test_its_values_are_recorded_all_the_same(self):
        row = House().eval()().dataframe.iloc[0]
        self.assertEqual((row["heater.power"], row["heater.miss"]), (1.0, 1.0 - 3.5))

    def test_what_is_in_it_is_there_to_ask_for(self):
        House().eval(tags="heater.design")()  # (a tag of what the slot holds, taken or not)


# ------------------------------------------------------------------------ the tag of an object
@forge
class Station(System):
    """slots with no tag: what is in them may have one"""

    lead = Slot.define(Heater)
    spare = Slot.define(Heater)
    rooms = Slot.define_iterator(Heaters)


class TestTheTagOfAnObject(unittest.TestCase):
    """``Heater(tag="standby")``: as the tag of the slot that holds it, wherever it is held"""

    OFF, ON, SIZED = (1.0, 7.0, 0.0, 0.0, 0), (3.5, 7.0, 7.0, 0.0, 1), (2.0, 4.0, 4.0, 0.0, 1)
    state = TestTheTagOfASlot.state

    def solved(self, system, tags=None, **inputs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ProblemWarning)  # (one of them has nothing to solve)
            system.solve(**({"tags": tags} if tags is not None else {}), **inputs)()
        return system

    def test_the_whole_part_follows_it(self):
        for tags, spare in ((None, self.OFF), ("standby", self.ON), ("spare", self.ON), ("spare.*", self.SIZED), ("*,!standby", self.OFF)):
            with self.subTest(tags):
                s = self.solved(Station(spare=Heater(tag="standby")), tags)
                self.assertEqual(self.state(s.spare), spare)
        self.assertEqual(self.state(self.solved(Station(spare=Heater(tag="standby"))).lead), self.ON)

    def test_one_member_of_a_collection(self):
        for tags, b in ((None, self.OFF), ("standby", self.ON), ("rooms.b", self.ON)):
            with self.subTest(tags):
                s = Station()
                s.rooms["a"], s.rooms["b"] = Heater(), Heater(tag="standby")
                self.solved(s, tags)
                self.assertEqual((self.state(s.rooms["a"]), self.state(s.rooms["b"])), (self.ON, b))

    def test_a_collection(self):
        for tags, power in ((None, 1.0), ("cold", 3.5)):
            with self.subTest(tags):
                s = Station(rooms=Heaters(tag="cold"))
                s.rooms["a"] = Heater()
                self.assertEqual(round(self.solved(s, tags).rooms["a"].power, 6), power)

    def test_with_the_tag_of_its_slot_either_is_asked_for(self):
        for tags, heater in ((None, self.OFF), ("winter", self.ON), ("standby", self.ON), ("winter,!standby", self.OFF)):
            with self.subTest(tags):
                house = self.solved(House(heater=Heater(tag="standby")), tags)
                self.assertEqual(self.state(house.heater), heater)

    def test_a_write_of_it_is_followed(self):
        s = self.solved(Station())
        self.assertEqual(self.state(s.spare), self.ON)
        s.spare.power = 1.0
        s.spare.tag = "standby"
        self.assertEqual(self.solved(s).spare.power, 1.0)
        s.spare.tag = None
        self.assertAlmostEqual(self.solved(s).spare.power, 3.5, places=6)

    def test_a_write_inside_a_problem_is_followed_and_put_back(self):
        s = Station()
        with s.eval() as run:
            while run.next():
                s.spare.tag = "standby"
                s.solve()()
                self.assertAlmostEqual(s.lead.power, 3.5, places=6)
                self.assertEqual(s.spare.power, 1.0)
        self.assertEqual((s.lead.power, s.spare.power, s.spare.tag), (1.0, 1.0, ""))

    def test_the_problems_of_the_object_itself_do_not_ask_for_it(self):
        shop = Shop(tag="corner")
        self.assertTrue(shop.solve(tags="fit")()["output"][0]["success"])
        with self.assertRaises(IllegalArgument):
            shop.solve(tags="corner")()

    def test_a_part_an_input_puts_in(self):
        for tags, power in ((None, 1.0), ("standby", 3.5)):
            with self.subTest(tags):
                put = Heater(tag="standby")
                self.solved(Station(), tags, spare=put)
                self.assertAlmostEqual(put.power, power, places=6)

    def test_the_code_of_one_an_input_puts_in(self):
        """(a march with no output times refuses code that runs at them: only what is in the problem runs)"""
        clock = Clock(part=Ticking())
        clock.simulate(dt="adaptive", duration=1.0, tags="ticks,!off", part=Ticking(tag="off"))()
        with self.assertRaises(IllegalArgument) as refusal:
            clock.simulate(dt="adaptive", duration=1.0, tags="off", part=Ticking(tag="off"))()
        self.assertIn("tick", str(refusal.exception))

    def test_an_input_gives_a_part_one(self):
        """(a sweep over which of them are in)"""
        s = Station()
        df = s.solve(**{"spare.tag": ["", "standby"]}, revert=True)().dataframe
        self.assertEqual([round(v, 6) for v in df["spare.power"]], [3.5, 1.0])
        self.assertEqual(s.spare.tag, "")
        s.rooms["a"] = Heater()  # (and a collection)
        df = s.solve(**{"rooms.tag": ["", "cold"]}, revert=True)().dataframe
        self.assertEqual([round(v, 6) for v in df["rooms.a.power"]], [3.5, 1.0])

    def test_a_class_gives_it_to_its_objects(self):
        Standby = forge(type("Standby", (Heater,), {"tag": "standby"}))
        self.addCleanup(graph.forget, Standby)
        self.assertEqual((Standby().tag, Standby(tag="other").tag, Standby(tag=None).tag, Heater().tag), ("standby", "other", "", ""))
        self.assertEqual(self.state(self.solved(Station(spare=Standby())).spare), self.OFF)
        with self.assertRaises(ValueError) as refusal:
            forge(type("Odd", (Heater,), {"tag": "a.b"}))
        self.assertIn("a.b", str(refusal.exception))

    def test_it_is_a_plain_name_or_several(self):
        for given, tag in ((None, ""), ("", ""), ("a", "a"), (" a, b ", "a,b"), (["a", "b"], "a,b")):
            with self.subTest(given):
                self.assertEqual(Heater(tag=given).tag, tag)
                heater = Heater()
                heater.tag = given
                self.assertEqual(heater.tag, tag)
        for given in ("a*", "!a", "turb.design", "signals"):
            with self.subTest(given):
                with self.assertRaises(ValueError):
                    Heater(tag=given)
                heater = Heater(tag="kept")
                with self.assertRaises(ValueError):
                    heater.tag = given
                self.assertEqual(heater.tag, "kept")

    def test_a_copy_has_it(self):
        self.assertEqual(copy.deepcopy(Heater(tag="a")).tag, "a")
        self.assertEqual(Station(spare=Heater(tag="a")).clone().spare.tag, "a")
        self.assertEqual(pickle.loads(pickle.dumps(Ticking(tag="a"))).tag, "a")

    def test_it_is_no_value_of_the_model(self):
        row = Station(spare=Heater(tag="standby")).eval()().dataframe
        self.assertEqual([c for c in row.columns if "tag" in c], [])
        self.assertEqual(row["spare.power"].iloc[0], 1.0)  # (its values are recorded, in the problem or not)
        with self.assertRaises(IllegalArgument) as refusal:
            Station().eval(tag="standby")()
        self.assertIn("tags=", str(refusal.exception))

    def test_a_class_declares_nothing_else_by_that_name(self):
        """a field of its own named tag would leave its objects out of the problems of what holds them"""

        def worth(self) -> float:
            return 1.0

        for body in (
            {"tag": field(default="P-101"), "__annotations__": {"tag": str}},
            {"tag": "P-101", "__annotations__": {"tag": str}},
            {"tag": system_property(worth)},
            {"tag": property(lambda self: "P-101")},
            {"tag": Slot.define(Heater)},
            {"tag": Signal.define("seen", "goal")},
            {"tag": lambda self: "P-101"},
        ):
            with self.subTest(type(body["tag"]).__name__), self.assertRaises(TypeError) as refusal:
                forge(type("Pumped", (Heater,), {"__annotations__": {}, **body}))
            for text in ("Pumped.tag", "tags=", "another name"):
                self.assertIn(text, str(refusal.exception))

    def test_it_is_listed_and_drawn(self):
        s = Station(spare=Heater(tag="standby"))
        self.assertEqual(s.tags["standby"], ["spare"])
        self.assertIn("over lead.power\n", s.xdsm()["optpb"] + "\n")
        self.assertIn("over lead.power, spare.power\n", s.xdsm(tags="standby")["optpb"] + "\n")


class TestTheTagsOfASystem(unittest.TestCase):
    def test_what_there_is_to_ask_for(self):
        self.assertEqual(
            Plant().tags, {"design": ["pipe.head"], "plant": ["area", "enough"]}
        )
        self.assertEqual(Shop().tags, {"counted": ["count"], "fit": ["made", "enough"], "tight": ["cap"]})
        self.assertEqual(
            House().tags,
            {"design": ["heater.goal", "heater.sized", "fan.goal", "fan.sized"], "winter": ["heater", "rooms"]},
        )


# ------------------------------------------------------------------------ what a call names
@forge
class Tank(Component):
    level: float = field(default=1.0)
    want: float = field(default=3.0)
    fill = Solver.declare_var("level", max=7.0, tag="fit")
    brim = Solver.limit("level", max=5.0, tag="full")
    balance = Solver.con_eq("level", "want", tag="fit")
    spare = Solver.con_eq("level", 4.0, active=False)
    most = Solver.objective("gain", kind="max", tag="fit")

    @system_property
    def gain(self) -> float:
        return -((self.level - 2.0) ** 2)


@forge
class Farm(System):
    """two tanks, one of them in a slot with a tag, and what they hold together"""

    near = Slot.define(Tank)
    far = Slot.define(Tank, tag="winter")
    total = Solver.con_eq("held", 6.0, tag="fit")

    @system_property
    def held(self) -> float:
        return self.near.level + self.far.level


class TestWhatACallNames(unittest.TestCase):
    """zeros= and obj= name what is declared, by its name or a pattern of it, or an expression"""

    def answer(self, system, **options) -> dict:
        out = system.solve(**options)()["output"][0]
        self.assertTrue(out["success"])
        return {name: round(float(x), 6) for name, x in out["Xans"].items()}

    def test_an_equation_by_its_name_or_a_pattern(self):
        for zeros in ("near.balance", "near.*", "*.balance", "near.level - near.want"):
            with self.subTest(zeros):
                self.assertEqual(self.answer(Farm(), vars="near.level", zeros=zeros), {"near.level": 3.0})

    def test_a_pattern_picks_among_the_parts_that_are_there(self):
        both = {"near.level": 3.0, "far.level": 3.0}
        self.assertEqual(self.answer(Farm(), vars="*.level", zeros="*.balance"), {"near.level": 3.0})
        self.assertEqual(self.answer(Farm(), vars="*.level", zeros="*.balance", tags="winter"), both)
        self.assertEqual(self.answer(Farm(), vars="*.level", zeros="*", tags="winter,!total"), both)
        self.assertEqual(self.answer(Farm(), vars="*", zeros="*", tags="winter,!total,!far.level,!far.balance"), {"near.level": 3.0})

    def test_a_pattern_picks_among_the_members_of_a_collection(self):
        house = House(rooms=Heaters())
        house.rooms["a"], house.rooms["b"] = Heater(), Heater(goal=9.0)
        named = {"vars": "rooms.*.power", "zeros": "rooms.*.law"}
        self.assertEqual(self.answer(house, tags="winter", **named), {"rooms.a.power": 3.5, "rooms.b.power": 4.5})
        for option in named:  # (and says where it is where the part is left out)
            given = {**{"vars": "fan.power", "zeros": "fan.law"}, option: named[option]}
            with self.subTest(option), self.assertRaises(IllegalArgument) as refusal:
                house.solve(**given)()
            for text in (f"{option}={named[option]!r}", "leaves out", "rooms.a.", "tags="):
                self.assertIn(text, str(refusal.exception))

    def test_what_an_exclusion_names_is_not_there_to_be_named(self):
        for options, says in (
            ({"vars": "near.level", "zeros": "near.balance", "tags": "!near.balance"}, "zeros='near.balance'"),
            ({"vars": "near.level", "zeros": "total", "tags": "!total"}, "zeros='total'"),
            ({"vars": "near.level", "zeros": "near.b*", "tags": "!near.balance"}, "zeros='near.b*'"),
            ({"vars": "near.level", "obj": "near.most", "tags": "!near.most"}, "obj='near.most'"),
            ({"vars": "near.level", "zeros": "near.level - 3.0", "tags": "!near.level"}, "vars='near.level'"),
            ({"vars": "near.l*", "zeros": "near.level - 3.0", "tags": "!near.level"}, "vars='near.l*'"),
        ):
            with self.subTest(options), self.assertRaises(IllegalArgument) as refusal:
                Farm().solve(**options)()
            for text in (says, "leaves out", options["tags"]):
                self.assertIn(text, str(refusal.exception))

    def test_a_path_brings_the_part_it_goes_into(self):
        for options in (
            {"vars": "far.level", "zeros": "far.balance"},
            {"vars": "far.level", "zeros": "far.level - 3.0"},
            {"vars": ["far.level"], "zeros": ["far.want - far.level"]},
        ):
            with self.subTest(options):
                self.assertEqual(self.answer(Farm(), **options), {"far.level": 3.0})
        with self.assertRaises(IllegalArgument) as refusal:
            Farm().solve(vars="far.level", zeros="far.balance", tags="!winter")()
        for text in ("vars='far.level'", "far", "!winter"):
            self.assertIn(text, str(refusal.exception))

    def test_an_inactive_one_is_named_in_full(self):
        self.assertEqual(self.answer(Farm(), vars="near.level", zeros="near.spare"), {"near.level": 4.0})

    def test_an_unknown_named_has_the_limits_it_gives(self):
        """one declared by itself is there where the call asks for it"""
        for tags, x in ((None, 7.0), ("full", 5.0), ("near.brim", 5.0), ("!near.level.max", 9.0), ("full,!limits", 9.0)):
            with self.subTest(tags):
                asks = {} if tags is None else {"tags": tags}
                out = Farm().solve(vars="near.level", obj="(near.level - 9.0)**2", **asks)()["output"][0]
                self.assertAlmostEqual(out["Xans"]["near.level"], x, places=5)

    def test_an_unknown_lifted_has_them_too(self):
        for tags, top in ((None, 7.0), ("full", 5.0), ("!near.level.max", None)):
            with self.subTest(tags):
                farm = Farm()
                with farm.solve(vars="near.want", obj="SUM(runs.near.level) + (near.want - 1.0)**2", kind="max") as outer:
                    outer.eval(name="runs", lift="near.level", **({"tags": tags} if tags else {}))
                    self.assertEqual([r.bounds for c in outer._children for r in c._lift_refs], [(None, top)])
        with Walls().solve(vars="", obj="SUM(runs.cost)") as outer, self.assertRaises(IllegalArgument) as refusal:
            outer.eval(name="runs", lift="x", tags="read")
        for text in ("lift='x'", "!second.min"):
            self.assertIn(text, str(refusal.exception))

    def test_a_declared_objective_goes_by_its_own_kind(self):
        for obj in ("near.most", "near.*"):
            with self.subTest(obj):
                self.assertAlmostEqual(self.answer(Farm(), vars="near.level", obj=obj)["near.level"], 2.0, places=5)
        with self.assertRaises(IllegalArgument) as refusal:
            Farm().solve(vars="near.level", obj="near.most", kind="min")()
        self.assertIn("near.most (max)", str(refusal.exception))

    def test_a_pattern_that_matches_none_is_refused_as_the_problem_is_built(self):
        for option, value, says in (
            ("zeros", "far.nothing*", "near.balance"),
            ("zeros", "*.nothing", "near.balance"),
            ("obj", "*.nothing", "near.most"),
        ):
            with self.subTest(value), self.assertRaises(IllegalArgument) as refusal:
                Farm().solve(vars="near.level", **{option: value})
            for text in (value, "matches no declared", says):
                self.assertIn(text, str(refusal.exception))

    def test_a_component_is_no_equation(self):
        for option, value in (("zeros", "near"), ("obj", "near"), ("zeros", "near + 1.0")):
            with self.subTest(value), self.assertRaises(IllegalArgument) as refusal:
                Farm().solve(vars="near.level", **{option: value})
            self.assertIn("near is a component", str(refusal.exception))

    def test_a_product_is_no_pattern(self):
        self.assertEqual(self.answer(Farm(), vars="near.level", zeros="near.level*near.want - 6.0"), {"near.level": 2.0})
        self.assertEqual(self.answer(Farm(), vars="near.level", zeros=["near.level*2 - 8.0"]), {"near.level": 4.0})

    def test_names_given_once_are_there_at_every_run(self):
        farm = Farm()
        problem = farm.solve(tags=(t for t in ("fit", "!total")), vars=(n for n in ("near.level",)))
        for _ in range(2):
            farm.near.level = 1.0
            self.assertEqual({n: round(float(x), 6) for n, x in problem()["output"][0]["Xans"].items()}, {"near.level": 3.0})


# ------------------------------------------------------------------------ nothing to solve
class TestNothingToSolve(unittest.TestCase):
    def warned(self, run) -> str:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run()
        return "\n".join(str(w.message) for w in caught if issubclass(w.category, ProblemWarning))

    def test_a_solve_with_no_unknown_warns_naming_what_it_could_solve(self):
        said = self.warned(lambda: Shop().solve()())
        for text in ("nothing to solve", "made (tag 'fit')", "tags=", 'vars=""'):
            self.assertIn(text, said)

    def test_it_is_shown_at_the_line_that_runs_it(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Shop().solve()()
        self.assertEqual([w.filename for w in caught if issubclass(w.category, ProblemWarning)], [__file__])

    def test_it_is_said_once_for_a_run(self):
        said = self.warned(lambda: Shop().solve(made=[1.0, 2.0, 3.0])())
        self.assertEqual(said.count("nothing to solve"), 1)

    def test_no_unknowns_on_purpose_is_quiet(self):
        for given in ("", [], ()):
            with self.subTest(given):
                shop = Shop()
                run = lambda: self.assertIsNone(shop.solve(vars=given)()["output"][0]["success"])
                self.assertEqual(self.warned(run), "")
        out = {}
        self.assertEqual(self.warned(lambda: out.update(Shop().solve(vars="", zeros="made - 4.0")())), "")
        self.assertEqual(out["output"][0]["Yobj"] or out["output"][0]["Ystart"], {"made - 4.0": 10.0})

    def test_what_a_slots_tag_leaves_out_is_named_with_it(self):
        said = self.warned(lambda: Farm().solve(tags="!near")())
        for text in ("near.level (tag 'fit')", "far.level (tag 'fit'; far: tag 'winter')"):
            self.assertIn(text, said)

    def test_a_solve_with_something_to_solve_is_quiet(self):
        self.assertEqual(self.warned(lambda: Shop().solve(tags="fit")()), "")
        self.assertEqual(self.warned(lambda: Shop().eval()()), "")

    def test_a_system_that_declares_no_unknown_says_so(self):
        @forge
        class Bare(System):
            x: float = field(default=1.0)

        self.assertIn("declares no unknown", self.warned(lambda: Bare().solve()()))


def tearDownModule():
    for cls in (Kinds, Box, Walls, Pipe, Plant, Twice, TwoRates, Cooled, Shop, Tank, Farm, Heater, Heaters, House, Ticking, Clock, Station):
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
