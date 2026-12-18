"""Tests for fusion.a22_precision (A22) on synthetic data only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from fusion import a22_precision as a22
from fusion import evasion
from fusion.a22_precision import (
    MODEL_KEY,
    ORDER_TOL,
    TITLE,
    agreement,
    decision,
    order_check,
    recompute,
    write_report,
)

TARGETS = ("fusion", "deberta")


def test_order_check_passes_at_tolerance():
    first = {"id-a": 0.0, "id-b": 0.5}
    second = {"id-a": ORDER_TOL, "id-b": 0.5 + 9e-6}
    result = order_check(first, second)
    assert result["n"] == 2
    assert result["max_abs_diff"] == pytest.approx(ORDER_TOL)
    assert result["passed"] is True
    assert result["tolerance"] == pytest.approx(ORDER_TOL)


def test_order_check_fails_above_tolerance():
    result = order_check({"id-a": 0.5}, {"id-a": 0.5 + 2e-5})
    assert result["n"] == 1
    assert result["max_abs_diff"] == pytest.approx(2e-5)
    assert result["passed"] is False


def test_order_check_id_mismatch_raises():
    with pytest.raises(ValueError, match="id sets differ"):
        order_check({"id-a": 0.1}, {"id-b": 0.1})
    with pytest.raises(ValueError, match="id sets differ"):
        order_check({"id-a": 0.1, "id-b": 0.2}, {"id-a": 0.1})


def test_agreement_counts_and_crossings():
    reference = {
        "a": 0.99, "b": 0.4, "c": 0.6, "d": 0.1, "e": 0.95, "reference-only": 0.2,
    }
    candidate = {"a": 0.99, "b": 0.40005, "c": 0.4, "d": 0.1005, "e": 0.85}
    result = agreement(reference, candidate, 0.9, 0.5)
    assert result["n"] == 5
    assert result["max_abs_diff"] == pytest.approx(0.2)
    assert result["share_exactly_equal"] == pytest.approx(0.2)
    assert result["share_within_1e-4"] == pytest.approx(0.4)
    assert result["share_within_1e-3"] == pytest.approx(0.6)
    # "e" crosses only the 1% threshold, "c" only the 5% threshold.
    assert result["n_crossing_thr_1pct"] == 1
    assert result["n_crossing_thr_5pct"] == 1
    assert result["crossing_thr_1pct"] == [
        {"reference_score": pytest.approx(0.95), "candidate_score": pytest.approx(0.85)}]
    assert result["crossing_thr_5pct"] == [
        {"reference_score": pytest.approx(0.6), "candidate_score": pytest.approx(0.4)}]
    for pair in result["crossing_thr_1pct"] + result["crossing_thr_5pct"]:
        assert set(pair) == {"reference_score", "candidate_score"}


def test_agreement_candidate_id_missing_from_reference_raises():
    with pytest.raises(ValueError, match="missing from the reference"):
        agreement({"a": 0.1}, {"a": 0.1, "b": 0.2}, 0.9, 0.5)


def _cell(tpr_before, tpr_after, auroc_ci, tpr_1pct_ci, tpr_5pct_ci):
    def diff(ci):
        return {"delta": float((ci[0] + ci[1]) / 2.0),
                "ci95_low": float(ci[0]), "ci95_high": float(ci[1])}

    return {
        "before": {"tpr_1pct": float(tpr_before)},
        "after": {"tpr_1pct": float(tpr_after)},
        "differences": {
            "auroc": diff(auroc_ci),
            "tpr_1pct": diff(tpr_1pct_ci),
            "tpr_5pct": diff(tpr_5pct_ci),
        },
    }


def _bf16_cells(**overrides):
    base = _cell(0.97, 0.44, (-0.18, -0.09), (-0.61, -0.45), (-0.53, -0.37))
    cells = {target: base for target in TARGETS}
    cells.update(overrides)
    return cells


def test_decision_unchanged():
    bf16 = _bf16_cells()
    fp32 = {target: _cell(0.965, 0.445, (-0.17, -0.08), (-0.60, -0.44), (-0.52, -0.36))
            for target in TARGETS}
    result = decision(fp32, bf16)
    assert result["unchanged"] is True
    assert result["verdict"] == "unchanged"
    for target in TARGETS:
        assert result["targets"][target]["unchanged"] is True
        assert "keeps its sign" in result["targets"][target]["reason"]

    # An interval containing zero in bf16 must contain zero in fp32 too.
    bf16_zero = {"fusion": _cell(0.9, 0.8, (-0.02, 0.03), (-0.05, 0.01), (-0.04, 0.02))}
    fp32_zero = {"fusion": _cell(0.9, 0.8, (-0.01, 0.02), (-0.03, 0.04), (-0.05, 0.01))}
    assert decision(fp32_zero, bf16_zero)["unchanged"] is True


def test_decision_tpr_shift_changed():
    bf16 = _bf16_cells()
    changed = _cell(0.99, 0.44, (-0.18, -0.09), (-0.61, -0.45), (-0.53, -0.37))
    fp32 = {"fusion": changed, "deberta": bf16["deberta"]}
    result = decision(fp32, bf16)
    assert result["unchanged"] is False
    assert result["verdict"] == "changed"
    assert result["targets"]["fusion"]["unchanged"] is False
    assert "TPR@1% before differs by 0.0200" in result["targets"]["fusion"]["reason"]
    assert result["targets"]["deberta"]["unchanged"] is True


def test_decision_sign_flip_changed():
    bf16 = _bf16_cells()
    flipped = _cell(0.97, 0.44, (0.01, 0.09), (-0.61, -0.45), (-0.53, -0.37))
    fp32 = {target: flipped for target in TARGETS}
    result = decision(fp32, bf16)
    assert result["unchanged"] is False
    assert result["verdict"] == "changed"
    for target in TARGETS:
        assert result["targets"][target]["unchanged"] is False
        assert "auroc difference interval changes sign" in result["targets"][target]["reason"]


def _tiny_recompute_inputs():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    clusters = np.array(
        ["S:a", "S:a", "S:b", "S:b", "R:c", "R:c", "R:d", "R:d"], dtype=object)
    before = np.array([0.9, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.3])
    after = np.concatenate([[0.7, 0.5, 0.35, 0.25], before[4:]])
    family_codes = ["F1", "F1", "F2", "F2"]
    thr = {"thr_1pct": 0.5, "thr_5pct": 0.2}
    return labels, clusters, before, after, family_codes, thr


def test_recompute_matches_evasion_helpers():
    labels, clusters, before, after, family_codes, thr = _tiny_recompute_inputs()
    result = recompute(labels, clusters, before, after, family_codes, thr, B=25, seed=13)

    expected_before = evasion._score_metrics(labels, before, 0.5, 0.2)
    expected_after = evasion._score_metrics(labels, after, 0.5, 0.2)
    expected_differences = evasion._bootstrap_differences(
        labels, before, after, clusters, 0.5, 0.2, B=25, seed=13)
    assert result["before"] == expected_before
    assert result["after"] == expected_after
    assert result["differences"] == expected_differences
    assert result["benign_fpr_1pct"] == pytest.approx(expected_before["fpr_1pct"])
    assert result["benign_fpr_5pct"] == pytest.approx(expected_before["fpr_5pct"])
    assert result["per_family_tpr_1pct"]["F1"] == {
        "n_attack": 2, "tpr_1pct_before": pytest.approx(1.0),
        "tpr_1pct_after": pytest.approx(0.5)}
    assert result["per_family_tpr_1pct"]["F2"] == {
        "n_attack": 2, "tpr_1pct_before": pytest.approx(0.5),
        "tpr_1pct_after": pytest.approx(0.0)}


def test_write_report_json_holds_no_instance_ids(tmp_path):
    secret_ids = ("SECRET-INSTANCE-1", "EV-orig-SECRET-2", "EV-fusion-final-SECRET-3")
    order_result = order_check(
        {secret_ids[0]: 0.10, secret_ids[1]: 0.20},
        {secret_ids[0]: 0.10, secret_ids[1]: 0.200001})
    agreement_result = agreement(
        {secret_ids[0]: 0.99, secret_ids[1]: 0.10},
        {secret_ids[0]: 0.85, secret_ids[1]: 0.10}, 0.9, 0.5)
    labels, clusters, before, after, family_codes, thr = _tiny_recompute_inputs()
    fp32_cell = recompute(labels, clusters, before, after, family_codes, thr, B=25, seed=13)
    bf16 = _bf16_cells()
    fp32_cells = {}
    for target in TARGETS:
        cell = dict(fp32_cell)
        cell["before"] = {**fp32_cell["before"], "tpr_1pct": bf16[target]["before"]["tpr_1pct"]}
        cell["after"] = {**fp32_cell["after"], "tpr_1pct": bf16[target]["after"]["tpr_1pct"]}
        cell["differences"] = bf16[target]["differences"]
        fp32_cells[target] = cell
    payload = {
        "title": TITLE,
        "thresholds": {"thr_1pct": 0.9, "thr_5pct": 0.5, "model": MODEL_KEY},
        "B": 25,
        "seed": 13,
        "order_checks": {"round_00": order_result},
        "agreement": {"fp32_vs_stored_bf16": agreement_result},
        "targets": {target: {"fp32": fp32_cell, "bf16": bf16[target]} for target in TARGETS},
        "decision": decision(fp32_cells, bf16),
    }
    json_path, md_path = write_report(payload, tmp_path)
    json_text = json_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    for secret in secret_ids:
        assert secret not in json_text
        assert secret not in md_text
    written = json.loads(json_text)
    assert written["title"] == TITLE
    assert "set on bf16 validation scores and are applied unchanged" in md_text
    assert md_text.startswith(TITLE)
    # The module-level constant is the one used in the payload above.
    assert a22.TPR_TOL == pytest.approx(0.015)
