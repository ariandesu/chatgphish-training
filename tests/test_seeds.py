"""Tests for fusion.seeds (amendment A17)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.seeds import (  # noqa: E402
    _deberta_dir,
    _fusion_dir,
    _load_deberta,
    _load_fusion,
    _mean_sd,
    _metrics,
    _render_markdown,
    _seed_bootstrap_delta,
)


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


def _frame_and_labels() -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.DataFrame({"instance_id": ["a", "b", "c", "d"]})
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    return frame, labels


def _deberta_doc(seed: int) -> dict:
    return {
        "model": "finetune",
        "model_name": "microsoft/deberta-v3-base",
        "settings": {
            "seed": seed,
            "epochs": 4,
            "batch": 8,
            "grad_accum": 2,
            "lr": 2e-05,
            "max_len": 512,
            "limit": None,
            "train_query": None,
            "test_query": None,
        },
        "sizes": {
            "train_rows": 12344,
            "val_rows": 2628,
            "test_unpaired_rows": 1342,
        },
        "metrics": {"thresholds": {"val_1pct_fpr": 0.5, "val_5pct_fpr": 0.2}},
    }


def _write_deberta(root: Path, seed: int, doc: dict) -> Path:
    directory = _deberta_dir(root, seed)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(json.dumps(doc), encoding="utf-8")
    pd.DataFrame({
        "instance_id": ["a", "b", "c", "d"],
        "score": [0.9, 0.4, 0.6, 0.1],
    }).to_csv(directory / "scores_test.csv", index=False)
    return directory


def test_load_deberta_valid_report_loads(tmp_path):
    frame, labels = _frame_and_labels()
    _write_deberta(tmp_path, 23, _deberta_doc(23))
    result = _load_deberta(tmp_path, frame, labels, 23)
    assert result["seed"] == 23
    assert result["thresholds"] == {"thr_1pct": 0.5, "thr_5pct": 0.2}
    assert result["metrics"]["auroc"] == pytest.approx(0.75)
    assert result["scores"].tolist() == pytest.approx([0.9, 0.4, 0.6, 0.1])


def test_load_deberta_missing_seed_raises(tmp_path):
    frame, labels = _frame_and_labels()
    doc = _deberta_doc(23)
    del doc["settings"]["seed"]
    _write_deberta(tmp_path, 23, doc)
    with pytest.raises(ValueError):
        _load_deberta(tmp_path, frame, labels, 23)


def test_load_deberta_wrong_epoch_raises(tmp_path):
    frame, labels = _frame_and_labels()
    doc = _deberta_doc(23)
    doc["settings"]["epochs"] = 3
    _write_deberta(tmp_path, 23, doc)
    with pytest.raises(ValueError):
        _load_deberta(tmp_path, frame, labels, 23)


def test_load_deberta_wrong_train_rows_raises(tmp_path):
    frame, labels = _frame_and_labels()
    doc = _deberta_doc(23)
    doc["sizes"]["train_rows"] = 999
    _write_deberta(tmp_path, 23, doc)
    with pytest.raises(ValueError):
        _load_deberta(tmp_path, frame, labels, 23)


def test_load_fusion_wrong_e_raises(tmp_path):
    frame, labels = _frame_and_labels()
    directory = _fusion_dir(tmp_path, 52)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": 52,
        "train_only": True,
        "n_train_rows": 12344,
        "config": "fusion_P4k1",
        "E": 9,
        "thresholds": {"fpr_1pct": 0.5, "fpr_5pct": 0.2},
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (directory / "test_scores.parquet").write_bytes(b"")
    with pytest.raises(ValueError):
        _load_fusion(tmp_path, frame, labels, 52)


def _render_payload(p_value: float, B: int) -> dict:
    metrics = {
        "auroc": 0.9,
        "auprc": 0.8,
        "tpr_at_common_1pct_fpr": 0.7,
        "tpr_at_own_1pct": 0.6,
        "fpr_at_own_1pct": 0.1,
        "tpr_at_own_5pct": 0.8,
        "fpr_at_own_5pct": 0.2,
    }
    zero_sd = {key: 0.0 for key in metrics}
    thresholds = {"thr_1pct": 0.5, "thr_5pct": 0.2}
    return {
        "models": {
            "fusion_trainonly": {
                "per_seed": [{"seed": 42, "metrics": dict(metrics),
                              "thresholds": dict(thresholds)}],
                "mean": dict(metrics),
                "sd": dict(zero_sd),
            },
            "deberta_v3_base": {
                "per_seed": [{"seed": 13, "metrics": dict(metrics),
                              "thresholds": dict(thresholds)}],
                "mean": dict(metrics),
                "sd": dict(zero_sd),
            },
        },
        "fusion_train_val_reference": {
            "seed": 42,
            "thresholds": dict(thresholds),
            "metrics": dict(metrics),
        },
        "comparison": {
            "fusion_minus_deberta": {
                "delta": 0.1,
                "ci95_low": 0.05,
                "ci95_high": 0.15,
                "p_value": p_value,
                "B": B,
                "seed": 13,
            }
        },
    }


def test_render_markdown_p_value_floor_formatting():
    markdown = _render_markdown(_render_payload(2.0 / 2001.0, 2000))
    assert "<= 0.0010" in markdown
    assert "95% interval (one seed pair)" in markdown
    assert "95% CI" not in markdown
    assert "TPR@frozen 1%" in markdown
    assert "TPR@own" not in markdown
    assert "single random pair of seeds" in markdown
    assert "its floor 2/(B+1)" in markdown
    ordinary = _render_markdown(_render_payload(0.25, 2000))
    assert "<= 0.0010" not in ordinary
    assert "0.2500" in ordinary
