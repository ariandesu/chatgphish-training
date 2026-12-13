"""Resolve the pooling a FusionNN configuration was trained with (amendment A12 fix)."""
from __future__ import annotations

from fusion.model import Pooling


def resolve_pooling(config: str, spec_pooling: str, recorded: str | None) -> str:
    """Return the pooling string a configuration must be built with.

    A ``cli`` configuration takes its pooling from the CV run (``recorded``);
    an explicit configuration must return its own, and a recorded pooling
    that contradicts the configuration is an error, not a silent override.
    """
    if spec_pooling == "cli":
        if isinstance(recorded, str) and recorded:
            return recorded
        raise ValueError(
            f"{config} takes its pooling from the CV run; no recorded pooling was given"
        )
    if isinstance(recorded, str) and recorded and recorded != spec_pooling:
        raise ValueError(
            f"{config}: recorded pooling {recorded} differs from its configuration {spec_pooling}"
        )
    return spec_pooling


def to_pooling(choice: str) -> Pooling | str:
    """Turn a pooling choice such as ``"P4k1"`` into the FusionNN argument.

    Mirrors ``fusion.cv._pooling``: P4 choices become a ``Pooling`` with the
    requested ``k``; every other choice stays a mode string.
    """
    if choice.startswith("P4"):
        return Pooling("P4", k=int(choice[2:].lstrip("k")))
    return choice
