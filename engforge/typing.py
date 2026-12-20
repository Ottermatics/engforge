""" """

import attr, numpy
from engforge.properties import *
import attrs

# Type Checking
TABLE_TYPES = (int, float, str, type(None), numpy.integer, numpy.floating)


# Improved Attrs Creation Fields
def Options(*choices, **kwargs):
    """creates an attrs field with validated choices on init and setattr
    :param choices: a list of choices that are validated on input, the first becoming the default unless it is passed in kwargs
    :param kwargs: keyword args passed to attrs field"""
    assert choices, f"must have some choices!"
    assert "type" not in kwargs, "options type set is str"
    valids = set((str, int, float, bool, type(None)))
    assert set([type(c) for c in choices]).issubset(
        valids
    ), f"choices must be in {valids}"
    assert "on_setattr" not in kwargs

    validators = [attrs.validators.in_(choices)]

    # Merge Validators
    if "validators" in kwargs:
        in_validators = kwargs.pop("validators")
        if isinstance(in_validators, list):
            validators.extend(in_validators)
        elif isinstance(in_validators, attr.validators._ValidatorType):
            validators.append(in_validators)
        else:
            raise ValueError(f"bad validator {in_validators}")

    # Default
    if "default" in kwargs:
        default = kwargs.pop("default")
        assert type(default) is str
    else:
        default = choices[0]

    on_setattr = [attrs.setters.validate]

    # Create The Attr!
    a = attrs.field(
        default=default,
        type=str,
        validator=validators,
        on_setattr=on_setattr,
        **kwargs,
    )
    return a
