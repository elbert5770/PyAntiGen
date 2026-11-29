import os
import sys
import warnings

from pyantigen.generate.models import (
    reaction_from_args,
    VALID_RATE_TYPES,
    RATE_TYPES_TWO_CONSTANTS,
)


_OWN_FILES = {os.path.normcase(os.path.abspath(f)) for f in (__file__.replace(".pyc", ".py"),)} | {
    os.path.normcase(os.path.join(os.path.dirname(os.path.abspath(__file__)), n)) for n in ("pyantigen.py", "module_base.py")
}


def _caller_stacklevel():
    """``warnings.warn`` stacklevel of the first frame outside reaction_creation, PyAntiGen.add_reaction and PyAntiGenModule.add_reaction."""
    level, frame = 1, sys._getframe(1)
    while frame is not None and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) in _OWN_FILES:
        level, frame = level + 1, frame.f_back
    return level


def reaction_creation(
    all_reactions,
    counter,
    Reaction_name,
    Reactants,
    Products,
    Rate_type,
    Rate_eqtn_prototype,
    compartment=None,
    compartment_reverse=None,
):
    """
    Create and append a validated reaction to all_reactions.
    Accepts reactants/products as either list of strings or bracket string (e.g. "[A, B]").
    Validates required fields and rate type at call time; raises on invalid input.
    """
    try:
        reaction = reaction_from_args(
            name=Reaction_name,
            reactants=Reactants,
            products=Products,
            rate_type=Rate_type,
            rate_eqtn=Rate_eqtn_prototype,
            compartment=compartment,
            compartment_reverse=compartment_reverse,
        )
    except ValueError as e:
        raise ValueError(f"add_reaction validation failed: {e}") from e

    # Antimony keeps one reaction per name: a second one with the same name replaces the first when the model is loaded, so the first is lost without
    # any error. (Unnamed reactions, stored as "NA", are not checked.)
    if reaction.Reaction_name != "NA" and any(r.get("Reaction_name") == reaction.Reaction_name for r in all_reactions):
        warnings.warn(
            f"add_reaction: a reaction named '{reaction.Reaction_name}' already exists; Antimony will keep only the last one with this name "
            f"and the earlier reaction will be silently overwritten. Give each reaction a unique name.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )

    if reaction.Rate_type in RATE_TYPES_TWO_CONSTANTS:
        counter += 2
    else:
        counter += 1

    all_reactions.append(reaction.to_dict())
    return counter, all_reactions
