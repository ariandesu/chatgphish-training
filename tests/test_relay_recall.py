"""Tests for fusion.relay_recall strict score alignment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.relay_recall import _attack_scores  # noqa: E402


def test_attack_scores_aligns_every_attack_page():
    scores = _attack_scores({"a": 0.2, "b": 0.8}, ["a", "b"], "fusion", "visible")
    assert scores.tolist() == [0.2, 0.8]


def test_attack_scores_raises_on_missing_attack_score():
    with pytest.raises(ValueError, match="1 of 2 attack pages have no score"):
        _attack_scores({"a": 0.2}, ["a", "b"], "fusion", "visible")


def test_attack_scores_raises_on_non_finite_score():
    with pytest.raises(ValueError, match="1 of 2 attack scores are not finite"):
        _attack_scores({"a": float("nan"), "b": 0.8}, ["a", "b"], "fusion", "alltext")
    with pytest.raises(ValueError, match="not finite"):
        _attack_scores({"a": np.inf, "b": 0.8}, ["a", "b"], "lr_all", "visible")
