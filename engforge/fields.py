"""`field`: the attrs field of an engforge model, with the unit of its value as metadata."""

import attrs

__all__ = ["field"]


def field(*args, units: str = None, metadata: dict = None, **kwargs):
    """an attrs field (`attrs.field`) that may also state the unit of its value (``units="m/s"``),
    kept in the field's metadata (``"units"``); the value stays a plain number.

    TODO (deferred seam, 2026-12-11; design §4.1 / §9): ``dim=<axis>`` would declare the value a
    coordinate along a `Dim` axis, taking the axis's unit — the scalar a reference frame is built
    from. Deferred until frames exist, because a field or property rarely holds a value in global
    coordinates, so a coordinate-dim has no coherent global meaning yet. 1.0 states ``units=`` only
    (passing ``dim=`` raises: it reaches `attrs.field`, which does not take it)."""
    if units is None:
        return attrs.field(*args, metadata=metadata, **kwargs)
    if not isinstance(units, str) or not units.strip():
        raise TypeError(f"units= takes a unit string such as 'm/s', got {units!r}")
    md = dict(metadata) if metadata else {}
    md["units"] = units.strip()
    return attrs.field(*args, metadata=md, **kwargs)
