"""Tests for fusion.stats: cluster ids, the cluster bootstrap and Holm.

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

LABELS = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
CLUSTERS = np.array(
    [
        "S:a1", "S:a1", "S:a2", "S:a2", "S:a2", "S:a3",
        "R:b1", "R:b1", "R:b2", "R:b3", "R:b3", "R:b4",
    ],
    dtype=object,
)
PERFECT = np.where(LABELS == 1, 0.9, 0.1)
INVERTED = np.where(LABELS == 1, 0.1, 0.9)


def _cluster_multiplicities(take: np.ndarray, pool: list) -> list:
    """Number of times each cluster was drawn; a split cluster fails the check."""
    counts = []
    for cluster in pool:
        per_row = [int(np.count_nonzero(take == row)) for row in cluster]
        assert len(set(per_row)) == 1, f"cluster {list(cluster)} was split apart"
        counts.append(per_row[0])
    return counts


def test_paired_bootstrap_identical_scores_have_zero_delta_and_p_one():
    result = stats.paired_bootstrap(LABELS, PERFECT, PERFECT, CLUSTERS, B=100, seed=13)
    assert result["delta"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["ci95_low"] == pytest.approx(0.0)
    assert result["ci95_high"] == pytest.approx(0.0)


def test_paired_bootstrap_plus_one_p_value_for_a_uniform_win():
    result = stats.paired_bootstrap(LABELS, PERFECT, INVERTED, CLUSTERS, B=200, seed=13)
    assert result["delta"] == pytest.approx(1.0)
    assert result["p_value"] == pytest.approx(2.0 / 201.0)
    assert result["ci95_low"] > 0.0
    assert result["ci95_high"] > 0.0
    assert result["n_attack_clusters"] == 3
    assert result["n_benign_clusters"] == 4


def test_paired_bootstrap_counts_distinct_cluster_ids_per_class():
    result = stats.paired_bootstrap(LABELS, PERFECT, INVERTED, CLUSTERS, B=25, seed=3)
    assert result["n_attack_clusters"] == len(set(CLUSTERS[LABELS == 1].tolist()))
    assert result["n_benign_clusters"] == len(set(CLUSTERS[LABELS == 0].tolist()))


def test_paired_bootstrap_is_reproducible_for_a_fixed_seed():
    rng = np.random.default_rng(0)
    noisy = PERFECT + rng.normal(0.0, 0.05, size=LABELS.size)
    other = INVERTED + rng.normal(0.0, 0.05, size=LABELS.size)
    first = stats.paired_bootstrap(LABELS, noisy, other, CLUSTERS, B=60, seed=42)
    second = stats.paired_bootstrap(LABELS, noisy, other, CLUSTERS, B=60, seed=42)
    assert first == second


def test_resample_keeps_clusters_whole():
    attack, benign = stats._cluster_pools(LABELS, CLUSTERS)
    take = stats._resample(np.random.default_rng(7), attack, benign)
    attack_draws = _cluster_multiplicities(take, attack)
    benign_draws = _cluster_multiplicities(take, benign)
    assert sum(attack_draws) == len(attack)
    assert sum(benign_draws) == len(benign)
    attack_rows = sum(d * len(c) for d, c in zip(attack_draws, attack))
    assert len(take) == attack_rows + sum(d * len(c) for d, c in zip(benign_draws, benign))
    assert (LABELS[take[:attack_rows]] == 1).all()
    assert (LABELS[take[attack_rows:]] == 0).all()
    assert np.array_equal(
        stats._resample(np.random.default_rng(7), attack, benign), take
    )


def test_cluster_pools_rejects_mixed_or_missing_classes():
    with pytest.raises(ValueError):
        stats._cluster_pools(
            np.array([1, 0], dtype=np.int64),
            np.array(["shared", "shared"], dtype=object),
        )
    with pytest.raises(ValueError):
        stats._cluster_pools(
            np.array([1, 1], dtype=np.int64),
            np.array(["a", "b"], dtype=object),
        )
    with pytest.raises(ValueError):
        stats._cluster_pools(
            np.array([1, 0], dtype=np.int64),
            np.array(["a"], dtype=object),
        )


def test_cluster_ids_prefixes_by_label():
    frame = {
        "label": [1, 1, 0, 0],
        "seed_id": ["S-1", "S-1", None, None],
        "benign_root_id": [None, None, "R-9", "R-9"],
    }
    ids = stats.cluster_ids(frame)
    assert ids.tolist() == ["S:S-1", "S:S-1", "R:R-9", "R:R-9"]


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   ", "None"])
def test_cluster_ids_raises_when_an_attack_seed_is_missing(missing):
    frame = {
        "label": [1, 0],
        "seed_id": [missing, None],
        "benign_root_id": [None, "R-1"],
    }
    with pytest.raises(ValueError, match="seed_id"):
        stats.cluster_ids(frame)


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   ", "None"])
def test_cluster_ids_raises_when_a_benign_root_is_missing(missing):
    frame = {
        "label": [1, 0],
        "seed_id": ["S-1", None],
        "benign_root_id": [None, missing],
    }
    with pytest.raises(ValueError, match="benign_root_id"):
        stats.cluster_ids(frame)


def test_cluster_ids_requires_the_identifier_columns():
    with pytest.raises(KeyError, match="seed_id"):
        stats.cluster_ids({"label": [1], "benign_root_id": [None]})
    with pytest.raises(KeyError, match="benign_root_id"):
        stats.cluster_ids({"label": [0], "seed_id": ["S-1"]})
    with pytest.raises(KeyError, match="label"):
        stats.cluster_ids({"seed_id": ["S-1"], "benign_root_id": ["R-1"]})


def test_holm_matches_a_hand_computed_adjustment():
    pvalues = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20}
    result = stats.holm(pvalues)
    assert result["a"]["p_adjusted"] == pytest.approx(4 * 0.01)
    assert result["c"]["p_adjusted"] == pytest.approx(3 * 0.03)
    assert result["b"]["p_adjusted"] == pytest.approx(3 * 0.03)
    assert result["d"]["p_adjusted"] == pytest.approx(1 * 0.20)
    assert result["a"]["reject"] is True
    assert result["b"]["reject"] is False
    assert result["c"]["reject"] is False
    assert result["d"]["reject"] is False
    order = sorted(pvalues, key=lambda name: pvalues[name])
    adjusted = [result[name]["p_adjusted"] for name in order]
    assert adjusted == sorted(adjusted)
    assert all(value <= 1.0 for value in adjusted)


def test_holm_caps_adjusted_p_values_at_one():
    result = stats.holm({"a": 0.30, "b": 0.50, "c": 0.40, "d": 0.90})
    assert all(entry["p_adjusted"] == pytest.approx(1.0) for entry in result.values())
    assert all(entry["reject"] is False for entry in result.values())
    assert stats.holm({}) == {}


def test_holm_rejects_p_values_outside_the_unit_interval():
    with pytest.raises(ValueError):
        stats.holm({"a": 1.5})
    with pytest.raises(ValueError):
        stats.holm({"a": -0.1})


def test_metrics_threshold_rates_match_a_hand_computed_example():
    y = [1, 1, 1, 0, 0, 0]
    s = [0.9, 0.7, 0.2, 0.6, 0.4, 0.1]
    out = stats.metrics(y, s, 0.5, 0.75, 0.5)
    assert out["tpr_at_oof_1pct"] == pytest.approx(2 / 3)
    assert out["fpr_at_oof_1pct"] == pytest.approx(1 / 3)
    assert out["tpr_at_oof_5pct"] == pytest.approx(1 / 3)
    assert out["fpr_at_oof_5pct"] == pytest.approx(0.0)
    assert out["precision_at_oof_f1"] == pytest.approx(2 / 3)
    assert out["recall_at_oof_f1"] == pytest.approx(2 / 3)
    assert out["f1_at_oof_f1"] == pytest.approx(2 / 3)
    assert out["mcc_at_oof_f1"] == pytest.approx(1 / 3)
    assert out["auroc"] == pytest.approx(7 / 9)


def test_metrics_thresholds_are_strictly_greater_than():
    out = stats.metrics(LABELS, PERFECT, 0.9, 0.1, 0.5)
    assert out["tpr_at_oof_1pct"] == pytest.approx(0.0)
    assert out["tpr_at_oof_5pct"] == pytest.approx(1.0)
    assert out["fpr_at_oof_5pct"] == pytest.approx(0.0)  # 0.1 > 0.1 is False
