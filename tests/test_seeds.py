"""Tests for fusion.seeds (amendment A17)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.seeds import _metrics, _seed_bootstrap_delta, _mean_sd  # noqa: E402


def test_metrics_hand_computed_at_own_and_common_thresholds():
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.9, 0.4, 0.6, 0.1], dtype=np.float64)
    result = _metrics(labels, scores, thr_1pct=0.5, thr_5pct=0.2)
    assert result["auroc"] == pytest.approx(0.75)
    assert result["tpr_at_own_1pct"] == pytest.approx(0.5)
    assert result["fpr_at_own_1pct"] == pytest.approx(0.5)
    assert result["tpr_at_own_5pct"] == pytest.approx(1.0)
    assert result["fpr_at_own_5pct"] == pytest.approx(0.5)
    assert result["tpr_at_common_1pct_fpr"] == pytest.approx(0.5)


def test_mean_sd_uses_sample_standard_deviation():
    records = [
        {"metrics": {"auroc": 0.9, "auprc": 0.8, "tpr_at_common_1pct_fpr": 0.7,
                     "tpr_at_own_1pct": 0.6, "fpr_at_own_1pct": 0.1,
                     "tpr_at_own_5pct": 0.8, "fpr_at_own_5pct": 0.2}},
        {"metrics": {"auroc": 0.8, "auprc": 0.7, "tpr_at_common_1pct_fpr": 0.6,
                     "tpr_at_own_1pct": 0.5, "fpr_at_own_1pct": 0.0,
                     "tpr_at_own_5pct": 0.7, "fpr_at_own_5pct": 0.1}},
    ]
    mean, sd = _mean_sd(records)
    assert mean["auroc"] == pytest.approx(0.85)
    assert sd["auroc"] == pytest.approx(np.sqrt(0.005))
    assert sd["tpr_at_own_1pct"] == pytest.approx(0.0707106781, abs=1e-6)


def test_seed_bootstrap_delta_draws_seeds_and_clusters_deterministically():
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    clusters = np.array(["S:a", "S:a", "S:b", "R:c", "R:c", "R:d"], dtype=object)
    fusion_vectors = [
        np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05]),
        np.array([0.85, 0.75, 0.65, 0.25, 0.15, 0.1]),
    ]
    deberta_vectors = [
        np.array([0.4, 0.3, 0.2, 0.6, 0.5, 0.45]),
        np.array([0.35, 0.25, 0.15, 0.55, 0.45, 0.4]),
    ]
    first = _seed_bootstrap_delta(labels, fusion_vectors, deberta_vectors, clusters,
                                  B=60, seed=13)
    second = _seed_bootstrap_delta(labels, fusion_vectors, deberta_vectors, clusters,
                                   B=60, seed=13)
    assert first == second
    assert first["delta"] > 0.0
    assert first["ci95_low"] > 0.0
    assert first["p_value"] == pytest.approx(2.0 / 61.0)
    assert first["n_fusion_seeds"] == 2 and first["n_deberta_seeds"] == 2
    assert first["B"] == 60 and first["seed"] == 13
    reversed_result = _seed_bootstrap_delta(labels, deberta_vectors, fusion_vectors,
                                            clusters, B=60, seed=13)
    assert reversed_result["delta"] == pytest.approx(-first["delta"])
    assert reversed_result["ci95_high"] < 0.0


def test_seed_bootstrap_delta_rejects_empty_or_mismatched_inputs():
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    clusters = np.array(["S:a", "S:b", "R:c", "R:d"], dtype=object)
    vector = np.array([0.9, 0.8, 0.2, 0.1])
    with pytest.raises(ValueError, match="at least one seed"):
        _seed_bootstrap_delta(labels, [], [vector], clusters, B=5)
    with pytest.raises(ValueError, match="same length"):
        _seed_bootstrap_delta(labels, [vector[:-1]], [vector], clusters, B=5)
