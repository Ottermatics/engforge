"""RunConfig — a small serializable container for the settings of a solve (``config=``).

Carries the optimizer controls: the ``scipy.optimize.minimize`` method, tolerance and options, and
the residual (or objective) a solve must reach to count as a success (``success_thresh``). All
fields are optional and default to empty, so a run with no config uses the solver's built-in
behavior; set a field to opt into specific control.

The object round-trips through plain dicts (``to_dict`` / ``from_dict``), so it
is YAML- and JSON-compatible without any extra dependency. Extend by adding
fields here and surfacing them in ``minimizer_kwargs`` / ``to_dict`` as needed.

    RunConfig(method="SLSQP", tol=1e-9, options={"maxiter": 500})

    # from a YAML/JSON settings block:
    RunConfig.from_dict({"method": "SLSQP", "options": {"maxiter": 500}})
"""

import attrs


@attrs.define
class RunConfig:
    #: scipy.optimize.minimize method (None -> scipy chooses from the problem)
    method: str = None
    #: solver tolerance (None -> scipy default)
    tol: float = None
    #: scipy `options` dict (maxiter, ftol, finite_diff_rel_step, ...)
    options: dict = attrs.field(factory=dict)
    #: the residual (or, where one is given, the objective) a solve must reach to count as a
    #: success (None -> the system's own `success_thresh`, else 1e6 on a residual)
    success_thresh: float = None

    def minimizer_kwargs(self) -> dict:
        """the subset to hand scipy.optimize.minimize; empty keys are omitted
        so unset fields never override scipy's defaults."""
        out = {}
        if self.method is not None:
            out["method"] = self.method
        if self.tol is not None:
            out["tol"] = self.tol
        if self.options:
            out["options"] = dict(self.options)
        return out

    def to_dict(self) -> dict:
        """plain-dict form (YAML/JSON-safe); unset fields are dropped."""
        d = self.minimizer_kwargs()
        if self.success_thresh is not None:
            d["success_thresh"] = self.success_thresh
        return d

    @classmethod
    def from_dict(cls, data) -> "RunConfig":
        """build from a plain dict (or pass through an existing RunConfig /
        None). Unknown keys are refused, naming where a method's own setting goes
        (``options``), so a typo'd setting fails loudly."""
        from engforge.problem.options import IllegalArgument

        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise IllegalArgument(
                f"config={data!r}: the optimizer's settings are a dict (or a RunConfig) of method, tol, "
                f"options and success_thresh: config={{'method': ..., 'tol': ..., 'options': {{...}}}}"
            )
        known = {f.name for f in attrs.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            moved = {k: data[k] for k in unknown}
            raise IllegalArgument(
                f"config: {', '.join(unknown)} is no setting of the run ({', '.join(sorted(known))}); a setting "
                f"of the method goes in its options: config={{'options': {moved!r}}}"
            )
        thresh = data.get("success_thresh")
        if thresh is not None and (isinstance(thresh, bool) or not isinstance(thresh, (int, float))):
            raise IllegalArgument(
                f"config: success_thresh={thresh!r} is a number, the residual a solve must reach"
            )
        return cls(
            method=data.get("method"),
            tol=data.get("tol"),
            options=dict(data.get("options", {})),
            success_thresh=thresh,
        )
