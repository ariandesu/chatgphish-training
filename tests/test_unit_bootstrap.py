"""Tests for fusion.stats whole-unit bootstrap (amendment A15).

Synthetic in-memory vectors only; no dataset files are read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import stats  # noqa: E402

LABELS = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0], dtype=np.int64)
UNITS = np.array(
    ["p1", "p1", "p1", "p2", "p2", "p3", "p3", "p3", "p4", "p4", "p4", "p4"],
    dtype=object,
)
PERFECT = np.where(LABELS == 1, 0.9, 0.1)
INVERTED = np.where(LABELS == 1, 0.1, 0.9)


def test_unit_paired_bootstrap_identical_scores_have_zero_delta_and_p_one():
    result = stats.unit_paired_bootstrap(LABELS, PERFECT, PERFECT, UNITS, B=100, seed=13)
    assert result["delta"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["ci95_low"] == pytest.approx(0.0)
    assert result["ci95_high"] == pytest.approx(0.0)


def test_unit_paired_bootstrap_plus_one_p_value_for_a_uniform_win():
    result = stats.unit_paired_bootstrap(LABELS, PERFECT, INVERTED, UNITS, B=200, seed=13)
    assert result["delta"] == pytest.approx(1.0)
    assert result["p_value"] == pytest.approx(2.0 / 201.0)
    assert result["ci95_low"] > 0.0
    assert result["ci95_high"] > 0.0


def test_unit_bootstrap_is_reproducible_for_a_fixed_seed():
    rng = np.random.default_rng(0)
    noisy = PERFECT + rng.normal(0.0, 0.05, size=LABELS.size)
    other = INVERTED + rng.normal(0.0, 0.05, size=LABELS.size)
    first = stats.unit_paired_bootstrap(LABELS, noisy, other, UNITS, B=60, seed=42)
    second = stats.unit_paired_bootstrap(LABELS, noisy, other, UNITS, B=60, seed=42)
    assert first == second
    assert stats.unit_ci(LABELS, noisy, UNITS, B=60, seed=42) == stats.unit_ci(
        LABELS, noisy, UNITS, B=60, seed=42
    )


def test_unit_bootstrap_n_units_is_the_number_of_distinct_units():
    result = stats.unit_ci(LABELS, PERFECT, UNITS, B=25, seed=13)
    assert result["n_units"] == len(set(UNITS.tolist()))
    paired = stats.unit_paired_bootstrap(LABELS, PERFECT, INVERTED, UNITS, B=25, seed=13)
    assert paired["n_units"] == len(set(UNITS.tolist()))


def test_unit_without_both_labels_raises_value_error():
    labels = np.array([1, 1, 1, 0], dtype=np.int64)
    units = np.array(["only_attack", "only_attack", "mixed", "mixed"], dtype=object)
    with pytest.raises(ValueError):
        stats._unit_pools(labels, units)
    with pytest.raises(ValueError):
        stats.unit_ci(labels, np.array([0.9, 0.8, 0.7, 0.1]), units, B=10, seed=13)
    with pytest.raises(ValueError):
        stats.unit_paired_bootstrap(
            labels, np.array([0.9, 0.8, 0.7, 0.1]), np.array([0.1, 0.2, 0.8, 0.9]),
            units, B=10, seed=13,
        )


def test_whole_units_are_kept_together():
    pools = stats._unit_pools(LABELS, UNITS)
    seen: list[np.ndarray] = []

    def recording_metric(labels, scores):
        seen.append(np.asarray(scores, dtype=np.float64).copy())
        return float(np.mean(scores))

    row_ids = np.arange(LABELS.size, dtype=np.float64)
    result = stats.unit_ci(LABELS, row_ids, UNITS, B=30, seed=7, metric=recording_metric)
    assert result["n_units"] == len(pools)
    replicates = seen[:30]
    assert len(replicates) == 30
    for scores in replicates:
        take = scores.astype(np.int64)
        for pool in pools:
            per_row = [int(np.count_nonzero(take == row)) for row in pool]
            assert len(set(per_row)) == 1, f"unit {list(pool)} was split apart"
