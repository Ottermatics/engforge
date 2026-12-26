"""This module defines the slot attrs attribute to define the update behavior of a component or between components in an analysis"""

"""Signals define data flow in the solver system. These updates can happen before or after a solver execution as defined in SolverMixin

"""


import uuid
from engforge.attributes import ATTR_BASE, AttributeInstance, takes_keywords
from engforge.selection import own_tags

VALID_MODES = ["pre", "post", "both"]


class SignalInstance(AttributeInstance):
    """A decoupled signal instance to perform operations on a system instance"""

    system: "System"
    signal: "Signal"

    # compiled info
    target: "Ref"
    source: "Ref"
    class_attr: "Signal"

    def __init__(self, signal, system) -> None:
        self.class_attr = self.signal = signal
        self.system = system
        self.compile()

    def compile(self, **kwargs):
        from engforge.problem.graph import graph

        self.source = graph.locate(self.system, self.signal.source)
        # a target through a collection is that field on every member (a RefFan)
        self.target = graph.locate(self.system, self.signal.target, members=True)
        self.system.debug(f"SIGNAL| setting {self.target} with {self.source}")

    def apply(self):
        """sets `target` from `source`"""
        val = self.source.value()
        if self.system.log_level < 10:
            self.system.msg(f"Signal| applying {self.source}|{val} to {self.target}")
        self.target.set_value(val)

    @property
    def mode(self) -> str:
        return self.signal.mode

    def as_ref_dict(self) -> dict:
        if self.target is None or self.source is None:
            # an end reaches into an empty slot: the signal is out until it is filled
            return dict(target=None, source=None, signal=None)
        return dict(
            target=self.target,
            source=self.source,
            signal=self,
        )

    def get_alias(self, path):
        return path.split(".")[-1]


class Signal(ATTR_BASE):
    """A base class that handles initalization in the attrs meta class scheme by ultimately createing a SignalInstance"""

    name: str
    mode: str
    target: str
    source: str
    config_cls: "System"
    attr_prefix = "SIGNAL"
    instance_class = SignalInstance

    @classmethod
    @takes_keywords
    def define(cls, target: str, source: str, *, mode="pre", tag=None, active=True):
        """a signal: `target` (a field, or several: ``"comp.W,turb.W"``) is set from `source` (a field or a
        property) in each pass

        :param mode: ``pre``, before anything is read; ``post``, after the answer; ``both``
        :param tag: the names a problem asks for it by (``solve(tags=...)``); without one it is in every
            problem"""
        assert mode in VALID_MODES, f"invalid mode: {mode}"
        for end, path in (("target", target), ("source", source)):
            # (a source that keeps its `trace.Trace` is what a march is given at its call: `Trace.source`)
            if not isinstance(path, str) and not hasattr(path, "trace"):
                raise TypeError(
                    f"Signal.define: {end}={path!r}: a signal copies a field or a property to a field, each "
                    f"named by its path; a value to compute is a system_property"
                )

        # Create A New Signals Class
        new_name = f"Signal_{mode}_{source}_to_{target}".replace(" ", "")
        new_name = new_name.replace(".", "_").replace(",", "_")  # (a target may name several)
        new_name = new_name + "_" + str(uuid.uuid4()).replace("-", "")[0:16]
        new_dict = dict(
            name=new_name,
            mode=mode,
            target=target,
            source=source,
            active=active,
            tags=own_tags(tag),
            default_options=cls.default_options.copy(),
        )
        new_sig = cls._setup_cls(new_name, new_dict)
        return new_sig

    @classmethod
    def class_validate(cls, instance, **kwargs):
        """the target must be an attrs field and the source a field or a property, through what
        the object being built holds (graph.check_declaration)"""
        from engforge.problem.graph import graph

        graph.check_declaration(instance, cls)
