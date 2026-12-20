"""`field`: the attrs field of an engforge model, with the unit of its value as metadata."""

import attrs

__all__ = ["field"]


def field(*args, units: str = None, metadata: dict = None, **kwargs):
    """an attrs field (`attrs.field`) that may also state the unit of its value (``units="m/s"``),
    kept in the field's metadata (``"units"``); the value stays a plain number. ``dim=`` is not
    taken (it reaches `attrs.field`, which refuses it)."""
    if units is None:
        return attrs.field(*args, metadata=metadata, **kwargs)
    if not isinstance(units, str) or not units.strip():
        raise TypeError(f"units= takes a unit string such as 'm/s', got {units!r}")
    md = dict(metadata) if metadata else {}
    md["units"] = units.strip()
    return attrs.field(*args, metadata=md, **kwargs)
