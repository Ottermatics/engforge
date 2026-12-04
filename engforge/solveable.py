import attrs, attr
import uuid
import numpy
import numpy as np
import scipy.optimize as sciopt
from contextlib import contextmanager
import copy
import datetime
import typing


# from engforge.dynamics import DynamicsMixin
from engforge.attributes import AttributeInstance
from engforge.engforge_attributes import AttributedBaseMixin
from engforge.configuration import Configuration, forge
from engforge.problem_graph import graph, is_collection, member_type, members_of, owns
from engforge.properties import *
from engforge.system_reference import *
from engforge.system_reference import Ref, RefFan
from engforge.solver_utils import *
from engforge.attr_dynamics import IntegratorInstance

import collections
import itertools


class SolvableLog(LoggingMixin):
    pass


log = SolvableLog()



dflt_dynamics = {
    "dynamics.state": {},
    "dynamics.input": {},
    "dynamics.rate": {},
    "dynamics.output": {},
    "dynamic_comps": {},
}
skipa_attr_names = (
    "index",
    "dynamic_input_vars",
    "dynamic_state_vars",
    "dynamic_output_vars",
)


class SolveableMixin(AttributedBaseMixin):  #'Configuration'
    """commonality for components,systems that identifies subsystems and states for solving.

    This class defines the update structure of components and systems, and the storage of internal references to the system and its components. It also provides a method to iterate over the internal components and their references.

    Importantly it defines the references to the system and its components, and the ability to set the system state from a dictionary of values across multiple objects. It also provides a method to iterate over the internal components and their references. There are several helper functions to these ends.
    """

    #: set True on a class whose `internal_references` builds references from what the component
    #: has just computed (values, not live getters): a problem then gathers the references of
    #: its tree again before every row it records
    volatile_references = False

    _prv_internal_references: dict
    _prv_system_references: dict

    # Procedures: methods tagged @Solver.procedure
    @classmethod
    def procedures_classdef(cls) -> dict:
        """``{name: (combos or None, mode)}`` for the methods tagged ``@Solver.procedure`` on this
        class and its bases, in definition order. What a subclass defines under the same name
        replaces the base's procedure: an attribute, or a field or a declaration (attrs takes those
        out of the class body). A procedure defined below a field of its name stays here, and the
        problem graph refuses it: on an instance the name gives the field's value."""
        key = f"_{cls.__name__}_procedures"
        cached = cls.__dict__.get(key)
        if cached is not None:
            return cached
        from engforge.attr_solver import PROCEDURE_ATTR

        out = {}
        for klass in reversed(cls.__mro__):
            own = {a.name for a in klass.__dict__.get("__attrs_attrs__", ()) if not a.inherited}
            for name in own:
                out.pop(name, None)
            for name, val in vars(klass).items():
                if callable(val) and hasattr(val, PROCEDURE_ATTR):
                    out[name] = getattr(val, PROCEDURE_ATTR)
                elif name in out:
                    del out[name]
        setattr(cls, key, out)
        return out

    def collect_procedures(self) -> dict:
        """``{dotted name: (bound method, combos or None, mode)}`` for every procedure in this
        component's tree: parents before their children, each component's procedures in definition
        order."""
        out = {}
        for pre, comp in graph.walk(self, members=False):
            if not isinstance(comp, SolveableMixin):
                continue
            for name, (combos, mode) in type(comp).procedures_classdef().items():
                out[pre + name] = (getattr(comp, name), combos, mode)
        return out

    # internals caching
    # instance attributes

    # TODO: move all system / property & identification to the problem_context or new system_identificaiton class (problem/base)
    @instance_cached
    def signals(self):
        """this is just a record of signals from this solvable. dont use this to get the signals, use high level signals strategy #TODO: add signals strategy"""
        return {k: getattr(self, k) for k in self.signals_attributes()}

    @instance_cached
    def solvers(self):
        """this is just a record of any solvable attribute. dont use this to get the attribute, use another strategy"""
        return {k: getattr(self, k) for k in self.solvers_attributes()}

    @instance_cached(allow_set=True)
    def transients(self):
        """this is just a record of any transient attribute. dont use this to get the transient, use another strategy"""
        return {k: getattr(self, k) for k in self.transients_attributes()}

    @property
    def iterable_components(self) -> dict:
        """the collections in this object's slots that a verb goes through one member at a time
        (not `wide`): the slots the problem graph lists for the class, read as they are now"""
        out = {}
        for name in graph.schema(type(self)).slots:
            held = getattr(self, name, None)
            if is_collection(held) and not held.wide:
                out[name] = held
        return out

    def internal_references(self, recache=False, numeric_only=False) -> dict:
        """get references to all internal attributes and values, only saving when complete cache info is requested (vs numeric only)"""
        if not numeric_only and (
            recache == False and hasattr(self, "_prv_internal_references")
        ):
            return self._prv_internal_references

        out = self._gather_references(numeric_only=numeric_only)
        if not numeric_only:
            self._prv_internal_references = out
        return out

    def _gather_references(self, numeric_only=False) -> dict:
        out = {}
        out["attributes"] = at = {}
        out["properties"] = pr = {}

        for key in self.system_properties_classdef():
            pr[key] = Ref(self, key, True, False)

        if numeric_only:
            for key in self.numeric_fields():
                at[key] = Ref(self, key, False, True)
        else:
            for key in self.input_fields((list, tuple, dict)):
                at[key] = Ref(self, key, False, True)

        return out

    def _iterate_components(self):
        """sets the current component for each product combination of iterable_components"""

        components = self.iterable_components

        if not components:
            yield  # enter once
        else:

            def _gen(gen, compkey):
                for itemkey, item in gen:
                    yield compkey, itemkey

            iter_vals = {
                cn: _gen(comp._item_gen(), cn) for cn, comp in components.items()
            }

            for out in itertools.product(*list(iter_vals.values())):
                for ck, ikey in out:
                    # TODO: progress bar or print location
                    components[ck].current_item = ikey
                yield out


    # Run & Input
    def _iterate_input_matrix(
        self, point, *, revert=True, carry=True, sequence: list = None, print_kw: dict = None, **kwargs
    ):
        """run `point(pbx, final)` once per point of the input matrix, inside the verb's open
        problem. Each point is its own context: it writes the point's inputs when it is entered and,
        when it exits, keeps what changed (`carry`) or puts it back so the next point starts from the
        state the verb started with. The last point of a verb that keeps (`revert=False`) always
        keeps; `final` tells the point method that it is that one.

        :param kwargs: the inputs: ``field: value | [values]``, comma-group keys whose rows vary
            jointly, dotted slot paths
        :param sequence: a list of override rows, crossed innermost
        :param print_kw: passed to `print_all_info` after each point
        :returns: the verb's Result
        """
        from engforge.problem_context import ProblemExec
        from engforge.inputs import is_group_key, split_group_key, expand_point_factors

        self.debug(f"running [Solver].{point} {self.identity} with input {kwargs}")
        assert hasattr(ProblemExec.class_cache, "session"), "must be active context!"
        session = ProblemExec.class_cache.session

        # validate sequence rows like any other input (keys AND value types)
        for seq in sequence or []:
            for sk, sv in seq.items():
                addty = self._validate_input_key(sk)
                assert self._test_input_value(sv, addty), f"bad sequence value {sk}:{sv!r}"

        _input = self.parse_run_kwargs(**kwargs)
        # split singles vs jointly-varying groups (declaration order kept)
        singles = {k: v for k, v in _input.items() if not is_group_key(k)}
        groups = [(split_group_key(k), v) for k, v in _input.items() if is_group_key(k)]
        points = list(expand_point_factors(singles, groups, sequence))

        # the points of the whole run: each point for each active item of a collection seen one
        # item at a time
        total = len(points)
        for comp in self.iterable_components.values():
            total *= len(list(comp._item_gen()))

        done = 0
        for itercomp in self._iterate_components():
            for icur in points:
                done += 1
                final = done == total and not revert
                # each point gets its own Case on the run's Result
                case = session.begin_case(icur)
                with ProblemExec(
                    self, {}, level_name="point", point=icur, revert=not (carry or final)
                ) as pbx:
                    case.output = point(pbx, final)

                if print_kw and getattr(self, "last_context", None):
                    self.last_context.print_all_info(**print_kw)

        # the run's Result (Mapping-compatible with {"output": {...}, "input_sets": {...}})
        return session.result

    # IO Functions
    def _validate_input_key(self, k):
        """validate ONE run-input key (plain field, slot, or dotted path) and
        return the extra accepted types for its values (slot classes)."""
        # raised, not asserted: python -O must not turn an unknown key into a silent input
        if "." not in k:
            inpossible = set.union(
                set(self.input_fields()), set(self.slots_attributes())
            )
            if k not in inpossible:
                raise AssertionError(f"bad input {k}")
        elif k.split(".")[0] not in self.slots_attributes():
            raise AssertionError(f"bad slot references {k}")
        subslot = self.check_ref_slot_type(k)
        return subslot if subslot is not None else []

    @staticmethod
    def _test_input_value(v, addty):
        return isinstance(v, (int, float, str, *addty)) or v is None

    def parse_run_kwargs(self, **kwargs):
        """ensures correct input for simulation.

        Keys may be plain fields, dotted paths, or comma-joined GROUPS
        (``"a,comp.b": [(1,2),(3,4)]``) whose rows vary jointly (zipped) and
        cross the other inputs — a partial factorial, not a full outer product.

        :returns: dict of {key: list-of-values} for plain keys and
                  {group_key: list-of-row-tuples} for group keys.
        """
        from engforge.inputs import (
            is_group_key,
            split_group_key,
            normalize_group_rows,
        )

        _input = {}
        seen_subkeys = set()

        for k, v in kwargs.items():
            if is_group_key(k):
                subkeys = split_group_key(k)
                dupes = seen_subkeys.intersection(subkeys)
                assert not dupes, f"duplicate input keys across groups: {dupes}"
                seen_subkeys.update(subkeys)

                addtys = [self._validate_input_key(sk) for sk in subkeys]
                rows = normalize_group_rows(k, subkeys, v)
                for i, row in enumerate(rows):
                    for sk, addty, vi in zip(subkeys, addtys, row):
                        assert self._test_input_value(vi, addty), (
                            f"bad value in group {k!r} row {i}: {sk}={vi!r}"
                        )
                _input[k] = rows
                continue

            assert k not in seen_subkeys, f"duplicate input keys across groups: {k}"
            seen_subkeys.add(k)
            addty = self._validate_input_key(k)

            # Ensure Its a List
            if isinstance(v, numpy.ndarray):
                v = v.tolist()

            if not isinstance(v, list):
                assert self._test_input_value(v, addty), f"bad values {k}:{v}"
                v = [v]
            else:
                assert all(
                    [self._test_input_value(vi, addty) for vi in v]
                ), f"bad values: {k}:{v}"

            _input[k] = v

        return _input

    # REFERENCE FUNCTIONS
    # Location Funcitons
    def locate_ref(self, key, fail=True, members=False, **kw):
        """Pass a string of a relative var or property on this system or pass a callable to get a reference to a function. If the key has a `.` in it the comp the lowest level component will be returned, unless a callable is passed in which case this component will be used or the `comp` passed in the kw will be used.
        :param key: the key to locate, or a callable to be used as a reference
        :param comp: the component to use if a callable is passed
        :param members: a path through a collection names that attribute on every member, as a
            `RefFan` (a signal target)
        :returns: the instance assigned to this system. If the key has a `.` in it the comp the lowest level component will be returned
        """

        log.msg(f"locating {self.identity} | key: {key}")
        val = None

        # Handle callable key override
        if callable(key):
            comp = kw.pop("comp", self)
            func = copy.copy(key)
            return Ref(comp, func, **kw)
        else:
            assert "comp" not in kw, f"comp kwarg not allowed with string key {key}"

        if members and is_collection(self) and not owns(type(self), key.split(".")[0]):
            # a path into a collection names that attribute on every member
            refs = [m.locate_ref(key, fail=fail, members=True, **kw) for m in members_of(self)]
            return RefFan(self, key, [r for r in refs if r is not None])

        if "." in key:
            args = key.split(".")
            comp, sub = args[0], ".".join(args[1:])
            if comp not in self.slots_attributes():
                assert not fail, f"invalid {comp} in {key}"
                return None
            # comp_cls = cls.slots_attributes()[comp].type.accepted[0]
            comp = getattr(self, comp)
            if "." not in key:
                return Ref(comp, sub, **kw)
            if members and is_collection(comp):  # an empty collection is a fan of no members
                return comp.locate_ref(sub, fail=fail, members=True, **kw)
            if comp is None:
                return None  # an empty slot
            if is_collection(comp) and not len(comp) and not owns(type(comp), sub.split(".")[0]):
                return None  # a path into the members of a collection with none yet
            return comp.locate_ref(sub, fail=fail, members=members, **kw)

        elif key in self.input_fields():
            # val= cls.input_fields()[key]
            return Ref(self, key, **kw)

        elif key in self.system_properties_classdef():
            # val= cls.system_properties_classdef()[key]
            return Ref(self, key, **kw)

        elif key in self.slots_attributes():
            return Ref(self, key, **kw)

        # Fail on comand but otherwise return val
        if val is None:
            if fail:
                raise Exception(f"key {key} not found")
            return None
        return val

    # Reference Caching
    # TODO: move to problem context
    def system_references(self, recache=False, numeric_only=False, **kw):
        """gather a list of references to attributes and"""
        if (
            not numeric_only
            and not kw
            and (recache == False and hasattr(self, "_prv_system_references"))
        ):
            return self._prv_system_references

        # TODO: system references are really important and nesting them together complicates the refresh process. Each component should be able to refresh itself and its children on set_state, as well as alert parents to change. Ideally the `Ref` objects could stay the same and no `recache` would need to occur. This would be a huge performance boost and fix a lot of the issues with the current system.

        out = self.internal_references(recache, numeric_only=numeric_only)
        tatr = out["attributes"]
        tprp = out["properties"]
        comp_dict = {"": self}
        out["components"] = comp_set_ref = {}

        # what the system reaches through its slots (with ignore_none_comp=False, its empty slots too)
        empty = kw.get("ignore_none_comp", True) is False
        for prefix, comp in graph.walk(self, members=False, empty=empty):
            if not prefix:
                continue  # the system itself
            key = prefix[:-1]
            # find the parent component
            key_segs = key.split(".")
            if len(key_segs) == 1:
                parent = ""
            else:
                parent = ".".join(key_segs[:-1])

            # parent refs for assigning a component: an empty slot has one too, so it can be filled
            if parent in comp_dict:
                comp_set_ref[key] = Ref(comp_dict[parent], key_segs[-1], False, True)
            if comp is None:
                continue
            comp_dict[key] = comp

            sout = comp.internal_references(recache, numeric_only=numeric_only)
            satr = sout["attributes"]
            sprp = sout["properties"]

            # Fill in
            for k, v in satr.items():
                if k in skipa_attr_names:
                    continue
                tatr[f"{key}.{k}"] = v

            for k, v in sprp.items():
                tprp[f"{key}.{k}"] = v

        if not numeric_only and not kw:
            self._prv_system_references = out
        return out

    def collect_solver_refs(
        self,
        conf: "Configuration" = None,
        check_atr_f=None,
        check_kw=None,
        check_dynamics=True,
        **kw,
    ):
        """collects all the references for the system grouped by function and prepended with the system key"""
        from engforge.attributes import ATTR_BASE
        from engforge.engforge_attributes import AttributedBaseMixin

        confobj = conf
        if confobj is None:
            confobj = self

        comp_dict = {}
        attr_dict = {}
        cls_dict = {}
        skipped = {}
        missing = {}  # dotted var name -> on_missing policy (empty-slot targets)

        out = {
            "comps": comp_dict,
            "attrs": attr_dict,
            "type": cls_dict,
            "skipped": skipped,
            "missing": missing,
        }

        # Go through all components. EVERY component's declarations join this
        # problem — there is no "solves itself privately" subtree any more.
        # Narrowing a solve is a SELECTION concern (slv_vars / combos), applied
        # downstream by the name filters, instead of a structural prune nobody
        # could see.
        for key, conf in graph.walk(confobj, members=False):  # key: "a.b." ("" for confobj)
            # Get attributes & attribute instances
            atrs = conf.collect_inst_attributes()
            rawattr = conf.collect_inst_attributes(handle_inst=False)
            comp_dict[key] = conf
            # Gather attribute heirarchy and make key.var the dictionary entry
            for atype, aval in atrs.items():
                ck_type = rawattr[atype]
                if atype not in cls_dict:
                    cls_dict[atype] = {}

                if isinstance(aval, dict) and aval:
                    for k, pre, val in ATTR_BASE.unpack_atrs(aval, atype):
                        # No Room For Components (SLOTS feature)
                        if isinstance(val, (AttributedBaseMixin, ATTR_BASE)):
                            if conf.log_level <= 5:
                                conf.debug(f"skipping comp attr {val}")
                            continue

                        if val is None:
                            # a declared unknown, equation, limit or objective whose own
                            # reference resolved into an empty slot: record it so the problem
                            # applies its on_missing policy instead of dropping it silently.
                            # (k == its own kind guards against the other, unused entries of
                            # an instance, which are legitimately None.)
                            decl = pre.split(".")[-1]
                            slv = getattr(getattr(conf, decl, None), "solver", None)
                            kind = getattr(slv, "slvtype", None)
                            policy = getattr(slv, "on_missing", "warn")
                            if kind == "var" and k == "var":
                                missing[f"{key}{slv.var}"] = policy
                            elif kind is not None and k == kind:
                                # an equation, limit or objective: only when it is selected
                                name = f"{key}{decl}"
                                if not check_atr_f or check_atr_f(
                                    f"{atype}.{k}", name, rawattr[atype][decl], check_kw
                                ):
                                    missing[name] = policy
                            continue

                        if conf.log_level <= 5:
                            conf.msg(f"")
                            conf.msg(f"got val: {k} {pre} {val}")

                        slv_type = None
                        pre_var = pre.split(".")[-1]
                        if hasattr(conf, pre_var):
                            _var = getattr(conf, pre_var)
                            if isinstance(_var, AttributeInstance):
                                slv_type = _var
                            conf.msg(f"slv type: {conf.classname}.{pre_var} -> {_var}")

                        val_type = ck_type[pre_var]

                        # Otherwise assign the data from last var and the compoenent name
                        var_name = pre_var  # prer alias
                        if slv_type:
                            var_name = slv_type.get_alias(pre)

                        # Keep reference to the original type and name
                        scope_name = f"{key}{var_name}"
                        cls_dict[atype][scope_name] = val_type

                        if conf.log_level <= 5:
                            conf.msg(f"rec: {var_name} {k} {pre} {val} {slv_type}")

                        # Check to skip this item
                        # keep references even if null
                        pre = f"{atype}.{k}"  # pre switch
                        if pre not in attr_dict:
                            attr_dict[pre] = {}

                        if isinstance(val, Ref) and val.allow_set:
                            # its a var, skip it if it's already been skipped —
                            # IN THIS SCOPE. Identity, not bare name: `turb.A_t`
                            # and a root `A_t` are DIFFERENT targets (same
                            # convention as the collision guard below); the old
                            # bare-name check silently deleted active vars,
                            # set-order dependent. And same-scope only: a var
                            # skipped in 'solver.var' must not suppress the
                            # same target's 'signal.source' ref (an inactive
                            # var was silently disabling active signals).
                            if val.address in set(skipped.get(pre, ())):
                                continue

                        # Perform the check
                        if check_atr_f and not check_atr_f(
                            pre, scope_name, val_type, check_kw
                        ):
                            if conf.log_level <= 5:
                                conf.msg(f"chk skip {scope_name} {k} {pre} {val}")
                            if pre not in skipped:
                                skipped[pre] = []

                            if isinstance(val, Ref) and val.allow_set:
                                # its a var — record by target identity
                                skipped[pre].append(val.address)
                            else:
                                # not objective or settable, must be a obj/cond
                                skipped[pre].append(scope_name)
                            continue

                        # if the value is a dictionary, unpack it with comp key
                        if val:
                            # two declarers may compose to the same solver-var
                            # name: same target merges, different target is a
                            # naming conflict.
                            if isinstance(val, Ref) and val.allow_set:
                                prior = attr_dict[pre].get(scope_name)
                                if isinstance(prior, Ref) and prior.address != val.address:
                                    from engforge.problem_context import (
                                        IllegalArgument,
                                    )

                                    raise IllegalArgument(
                                        f"solver var name collision: {scope_name!r} "
                                        f"resolves to two different targets "
                                        f"({prior.comp}.{prior.key} and "
                                        f"{val.comp}.{val.key})"
                                    )
                            attr_dict[pre].update({scope_name: val})
                        else:
                            if attr_dict[pre]:
                                continue  # keep it!
                            else:
                                attr_dict[pre] = {}  # reset it

                elif atype not in attr_dict or not attr_dict[atype]:
                    # print(f'unpacking {atype} {aval}')
                    attr_dict[atype] = {}

        # Dynamic Variables Add, following the skipped items
        if check_dynamics:
            dyn_refs = self.collect_dynamic_refs(confobj).copy()
            # house keeping to organize special returns

            # TODO: generalize this with a function to update the attr dict serach result when changing components
            out["dynamic_comps"] = dyn_comp = dyn_refs.pop("dynamic_comps", {})

            # Check the dynamics for the system
            if check_atr_f or any([v for v in skipped.values()]):
                skipd = set()
                # check each group of dynamics
                for pre, refs in dyn_refs.items():
                    if pre not in skipped:
                        skipped[pre] = []

                    if pre not in attr_dict:
                        attr_dict[pre] = {}  # initalize dynamic group

                    # eval each ref for inclusion
                    for var, ref in refs.items():
                        key_segs = var.split(".")
                        key = "" if len(key_segs) == 1 else ".".join(key_segs[:-1])
                        scoped_name = f"{var}"
                        conf = dyn_comp.get(key)

                        is_ref = isinstance(ref, Ref)
                        if not is_ref:
                            conf.info(f"not ref {scoped_name}")
                            continue

                        if is_ref and not ref.allow_set:
                            # adding unsettables (likely rates)
                            attr_dict[pre].update(**{var: ref})
                            self.debug(f"set escape: {scoped_name} {ref}")
                            continue

                        val_type = ref.comp
                        if (
                            check_atr_f
                            and isinstance(var, str)
                            and check_atr_f(pre, var, val_type, check_kw)
                        ):
                            conf.msg(f"dynvar add {pre,var,val_type,skipd}")
                            attr_dict[pre].update(**{var: ref})
                        else:
                            conf.msg(f"dynvar endskip {pre,var,val_type,skipd}")
                            if check_atr_f:  # then it didn't checkout
                                # `scoped_name` (this loop's name). It used to
                                # append `scope_name` -- a leftover from the
                                # attribute loop above, which records the WRONG
                                # name and raises NameError outright in a
                                # dynamics-only system (that loop never ran).
                                skipped[pre].append(scoped_name)

            else:
                # There's no checks to be done, just add these
                attr_dict.update(**dyn_refs)
        else:
            cpy = dflt_dynamics.copy()
            cpy.pop("dynamic_comps", {})
            attr_dict.update(cpy)

        return out

    # Dynamics info refs
    def collect_dynamic_refs(self, conf: "Configuration" = None, **kw) -> dict:
        """collects the dynamics of the systems
        1. Time.integrate
        2. Dynamic Instances
        """
        from engforge.dynamics import DynamicsMixin

        if conf is None:
            conf = self
        dynamics = {k: {} for k in dflt_dynamics}

        for prefix, conf in graph.walk(conf, members=False):
            key = prefix[:-1]
            # FIXME: add a check for the dynamics mixin, that isn't hacky
            # BUG: importing dynamicsmixin resolves as different class in different modules, weird
            # if "dynamicsmixin" not in str(conf.__class__.mro()).lower():
            #     continue
            if not isinstance(conf, DynamicsMixin) or not conf.is_dynamic:
                continue

            sval = f"{key}." if key else ""
            scope = lambda d: {f"{sval}{k}": v for k, v in d.items()}
            dynamics["dynamics.state"].update(scope(conf.Xt_ref))
            dynamics["dynamics.input"].update(scope(conf.Ut_ref))
            dynamics["dynamics.output"].update(scope(conf.Yt_ref))
            dynamics["dynamics.rate"].update(scope(conf.dXtdt_ref))
            dynamics["dynamic_comps"][key] = conf

        return dynamics
