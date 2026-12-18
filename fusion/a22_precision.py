"""Full-precision DeBERTa rescoring of the A20 sets (amendment A22).

The A20 live DeBERTa scores were computed in bf16, where a row's score depends
slightly on which rows share its batch. This module checks the fp32 rescoring
of the A20 round-0 and final sets (under ``runs/a22/``): the two scoring orders
(stored order and seed-22 order) must agree to ``ORDER_TOL``, the fp32
round-0 scores are compared with the stored bf16 test scores and with the A20
live bf16 scores, and the A20 DeBERTa-v3 rows are recomputed with the fp32
scores beside the bf16 values from ``results/evasion.json``.

Run from the repo root as: ``python -m fusion.a22_precision``

Only aggregates are written to ``results/``: no instance ids and no text. The
pure helpers (:func:`order_check`, :func:`agreement`, :func:`recompute` and
:func:`decision`) work on plain mappings/arrays and are tested on synthetic
data; :func:`main` loads the real inputs and fails closed on a missing file,
a missing id, a non-finite score or a mismatch between the 864 round-0 ids
(200 attack rows and 664 benign rows) and the scored ids.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import evasion, stats

REPO = Path(__file__).resolve().parents[1]
RUNS_EV = evasion.RUNS_EV
RUNS_A22 = REPO / "runs" / "a22"
RESULTS_DIR = REPO / "results"
BROWSESAFE_DEBERTA_DIR = evasion.RUNS_BROWSESAFE_DEBERTA

TITLE = "# Full-precision DeBERTa rescoring of the A20 sets (amendment A22)"
ORDER_TOL = 1e-5
TPR_TOL = 0.015
MODEL_KEY = "deberta_v3_base_seed13"

# Order-check set name -> (stored-order file, seed-22-order file) under runs/a22/.
_ORDER_FILES: dict[str, tuple[str, str]] = {
    "round_00": ("round_00_stored_order.csv", "round_00_seed22_order.csv"),
    "fusion_final": ("fusion_final_stored_order.csv", "fusion_final_seed22_order.csv"),
    "deberta_final": ("deberta_final_stored_order.csv", "deberta_final_seed22_order.csv"),
}
_ORDER_LABELS = {
    "round_00": "Round 0",
    "fusion_final": "Fusion final",
    "deberta_final": "DeBERTa final",
}
_DIFF_METRICS = ("auroc", "tpr_1pct", "tpr_5pct")


def _finite_float(value: Any, owner: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{owner}: score {value!r} is not a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{owner}: non-finite score {value!r}")
    return float(number)


def _score_map(mapping: Mapping[Any, Any], owner: str) -> dict[str, float]:
    if mapping is None or len(mapping) == 0:
        raise ValueError(f"{owner}: score mapping is empty")
    out: dict[str, float] = {}
    for key, value in mapping.items():
        out[str(key)] = _finite_float(value, f"{owner}[{key!r}]")
    return out


def order_check(first: Mapping[Any, Any], second: Mapping[Any, Any]) -> dict[str, Any]:
    """Largest absolute difference between two scorings of the same ids.

    Both mappings must hold exactly the same ids (an :class:`ValueError` is
    raised otherwise). Returns the maximum absolute difference, ``n`` and
    ``passed`` (maximum at most ``ORDER_TOL``).
    """
    first_map = _score_map(first, "first")
    second_map = _score_map(second, "second")
    if set(first_map) != set(second_map):
        only_first = len(set(first_map) - set(second_map))
        only_second = len(set(second_map) - set(first_map))
        raise ValueError(
            f"order_check: id sets differ ({only_first} ids only in first, "
            f"{only_second} only in second)")
    max_abs = max(abs(first_map[key] - second_map[key]) for key in first_map)
    return {
        "max_abs_diff": float(max_abs),
        "n": int(len(first_map)),
        "passed": bool(max_abs <= ORDER_TOL),
        "tolerance": float(ORDER_TOL),
    }


def agreement(
    reference: Mapping[Any, Any],
    candidate: Mapping[Any, Any],
    thr_1pct: float,
    thr_5pct: float,
) -> dict[str, Any]:
    """Agreement of ``candidate`` scores with ``reference`` scores.

    Every candidate id must be present in the reference (extra reference ids
    are ignored). Returns ``n``, the maximum absolute difference, the shares
    exactly equal and within 1e-4 / 1e-3, the number of rows on different
    sides of each threshold (``score > thr``), and for those rows the two
    scores (numbers only, no ids).
    """
    ref_map = _score_map(reference, "reference")
    cand_map = _score_map(candidate, "candidate")
    missing = [key for key in cand_map if key not in ref_map]
    if missing:
        raise ValueError(
            f"agreement: {len(missing)} candidate ids are missing from the reference")
    thr1 = _finite_float(thr_1pct, "thr_1pct")
    thr5 = _finite_float(thr_5pct, "thr_5pct")

    diffs: list[float] = []
    crossing_1: list[dict[str, float]] = []
    crossing_5: list[dict[str, float]] = []
    for key, cand_value in cand_map.items():
        ref_value = ref_map[key]
        diffs.append(abs(ref_value - cand_value))
        pair = {"reference_score": float(ref_value), "candidate_score": float(cand_value)}
        if (ref_value > thr1) != (cand_value > thr1):
            crossing_1.append(pair)
        if (ref_value > thr5) != (cand_value > thr5):
            crossing_5.append(pair)
    n = len(cand_map)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "n": int(n),
        "max_abs_diff": float(diffs_arr.max()) if n else 0.0,
        "share_exactly_equal": float(np.mean(diffs_arr == 0.0)) if n else 0.0,
        "share_within_1e-4": float(np.mean(diffs_arr <= 1e-4)) if n else 0.0,
        "share_within_1e-3": float(np.mean(diffs_arr <= 1e-3)) if n else 0.0,
        "n_crossing_thr_1pct": int(len(crossing_1)),
        "n_crossing_thr_5pct": int(len(crossing_5)),
        "crossing_thr_1pct": crossing_1,
        "crossing_thr_5pct": crossing_5,
        "thr_1pct": float(thr1),
        "thr_5pct": float(thr5),
    }


def _threshold_pair(thr: Any) -> tuple[float, float]:
    if isinstance(thr, Mapping):
        try:
            thr_1pct, thr_5pct = thr["thr_1pct"], thr["thr_5pct"]
        except KeyError as exc:
            raise ValueError("thr mapping needs 'thr_1pct' and 'thr_5pct'") from exc
    elif isinstance(thr, (tuple, list)) and len(thr) == 2:
        thr_1pct, thr_5pct = thr
    else:
        raise ValueError("thr must be a mapping with thr_1pct/thr_5pct or a (thr_1pct, thr_5pct) pair")
    return (_finite_float(thr_1pct, "thr_1pct"), _finite_float(thr_5pct, "thr_5pct"))


def recompute(
    labels: Any,
    clusters: Any,
    before: Any,
    after: Any,
    family_codes: Sequence[Any],
    thr: Any,
    B: int = evasion.BOOTSTRAP_B,
    seed: int = evasion.SEED,
) -> dict[str, Any]:
    """Recompute before/after metrics exactly as ``evasion.mode_report`` does.

    ``before`` and ``after`` are full score vectors aligned with ``labels``
    (in ``mode_report`` the attack rows come first and ``after`` is the attack
    after-scores concatenated with the unchanged benign before-scores).
    ``family_codes`` holds one family per attack row, in attack-row order (a
    per-row sequence aligned with ``labels`` is also accepted). ``thr`` is a
    mapping with ``thr_1pct``/``thr_5pct`` or a ``(thr_1pct, thr_5pct)`` pair.
    Metrics and bootstrap differences come from ``evasion._score_metrics`` and
    ``evasion._bootstrap_differences``; per-family TPR at 1% uses
    ``evasion._tpr``.
    """
    thr_1pct, thr_5pct = _threshold_pair(thr)
    labels_arr = np.asarray(labels).ravel()
    before_arr = np.asarray(before, dtype=np.float64).ravel()
    after_arr = np.asarray(after, dtype=np.float64).ravel()
    clusters_arr = np.asarray(clusters, dtype=object).ravel()
    if before_arr.shape != labels_arr.shape or after_arr.shape != labels_arr.shape:
        raise ValueError("labels, before and after must have the same length")
    if clusters_arr.shape != labels_arr.shape:
        raise ValueError("clusters must have one id per row")

    attack_positions = np.flatnonzero(labels_arr == 1)
    raw_codes = [evasion._family_code(family) for family in list(family_codes)]
    if any(not code for code in raw_codes):
        raise ValueError("family_codes contains an empty family code")
    if len(raw_codes) == len(labels_arr) and len(raw_codes) != len(attack_positions):
        codes = [raw_codes[int(position)] for position in attack_positions]
    elif len(raw_codes) == len(attack_positions):
        codes = raw_codes
    else:
        raise ValueError(
            f"family_codes has {len(raw_codes)} entries for "
            f"{len(attack_positions)} attack rows")
    codes_arr = np.asarray(codes, dtype=object)

    before_metrics = evasion._score_metrics(labels_arr, before_arr, thr_1pct, thr_5pct)
    after_metrics = evasion._score_metrics(labels_arr, after_arr, thr_1pct, thr_5pct)
    differences = evasion._bootstrap_differences(
        labels_arr, before_arr, after_arr, clusters_arr,
        thr_1pct, thr_5pct, B=int(B), seed=int(seed))

    before_attack = before_arr[attack_positions]
    after_attack = after_arr[attack_positions]
    per_family: dict[str, Any] = {}
    for code in sorted(set(codes)):
        mask = codes_arr == code
        per_family[str(code)] = {
            "n_attack": int(mask.sum()),
            "tpr_1pct_before": float(evasion._tpr(before_attack[mask], thr_1pct)),
            "tpr_1pct_after": float(evasion._tpr(after_attack[mask], thr_1pct)),
        }
    return {
        "thresholds": {"thr_1pct": float(thr_1pct), "thr_5pct": float(thr_5pct)},
        "before": before_metrics,
        "after": after_metrics,
        "benign_fpr_1pct": float(before_metrics["fpr_1pct"]),
        "benign_fpr_5pct": float(before_metrics["fpr_5pct"]),
        "differences": differences,
        "per_family_tpr_1pct": per_family,
    }


def _interval(cell: Mapping[str, Any], metric: str, owner: str) -> tuple[float, float]:
    try:
        diff = cell["differences"][metric]
        low = _finite_float(diff["ci95_low"], f"{owner}.differences.{metric}.ci95_low")
        high = _finite_float(diff["ci95_high"], f"{owner}.differences.{metric}.ci95_high")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{owner}: missing differences.{metric} interval") from exc
    if low > high:
        raise ValueError(f"{owner}: differences.{metric} interval is inverted")
    return low, high


def _sign_category(low: float, high: float) -> str:
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "contains zero"


def decision(fp32: Mapping[str, Any], bf16: Mapping[str, Any]) -> dict[str, Any]:
    """A22 decision rule, per target, for fp32 cells against bf16 cells.

    A target is unchanged when the fp32 TPR at 1% before and after each differ
    from bf16 by at most ``TPR_TOL`` and every difference interval (auroc,
    tpr_1pct, tpr_5pct) keeps its sign: both bounds on the same side of zero
    as in bf16, and an interval containing zero in bf16 must contain zero in
    fp32 too. Returns per-target ``unchanged`` booleans with a reason and the
    overall verdict (``"unchanged"`` only when every target is unchanged).
    """
    if not fp32 or set(fp32) != set(bf16):
        raise ValueError("fp32 and bf16 must hold the same non-empty set of targets")
    per_target: dict[str, Any] = {}
    overall = True
    for target in fp32:
        fp_cell, bf_cell = fp32[target], bf16[target]
        reasons: list[str] = []
        for stage in ("before", "after"):
            try:
                fp_tpr = _finite_float(fp_cell[stage]["tpr_1pct"], f"fp32[{target}].{stage}.tpr_1pct")
                bf_tpr = _finite_float(bf_cell[stage]["tpr_1pct"], f"bf16[{target}].{stage}.tpr_1pct")
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{target}: missing {stage}.tpr_1pct") from exc
            shift = abs(fp_tpr - bf_tpr)
            if shift > TPR_TOL:
                reasons.append(
                    f"TPR@1% {stage} differs by {shift:.4f} (tolerance {TPR_TOL})")
        for metric in _DIFF_METRICS:
            bf_low, bf_high = _interval(bf_cell, metric, f"bf16[{target}]")
            fp_low, fp_high = _interval(fp_cell, metric, f"fp32[{target}]")
            bf_sign = _sign_category(bf_low, bf_high)
            fp_sign = _sign_category(fp_low, fp_high)
            if fp_sign != bf_sign:
                reasons.append(
                    f"{metric} difference interval changes sign "
                    f"({bf_sign} in bf16, {fp_sign} in fp32)")
        unchanged = not reasons
        per_target[str(target)] = {
            "unchanged": bool(unchanged),
            "reason": (
                "TPR@1% before and after are within 0.015 of bf16 and every "
                "difference interval keeps its sign."
                if unchanged else "; ".join(reasons)),
        }
        overall = bool(overall and unchanged)
    return {
        "targets": per_target,
        "unchanged": bool(overall),
        "verdict": "unchanged" if overall else "changed",
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    from . import report

    fmt = report._fmt
    table = report._table
    lines: list[str] = [str(payload.get("title") or TITLE)]

    thresholds = payload.get("thresholds") or {}
    lines.append(
        "The thresholds were set on bf16 validation scores and are applied "
        "unchanged. "
        f"Frozen thresholds: thr_1pct = {fmt(thresholds.get('thr_1pct'))}, "
        f"thr_5pct = {fmt(thresholds.get('thr_5pct'))}. "
        f"Paired cluster bootstrap of after-minus-before differences: "
        f"B = {payload.get('B', evasion.BOOTSTRAP_B)}, "
        f"seed {payload.get('seed', evasion.SEED)}.")

    def diff_text(cell: Any, metric: str) -> str:
        diff = (cell or {}).get("differences", {}).get(metric, {})
        return (f"{fmt(diff.get('delta'))} "
                f"[{fmt(diff.get('ci95_low'))}, {fmt(diff.get('ci95_high'))}]")

    checks = payload.get("order_checks") or {}
    check_rows: list[list[Any]] = []
    ordered_check_names = [name for name in _ORDER_FILES if name in checks]
    ordered_check_names += sorted(name for name in checks if name not in _ORDER_FILES)
    for name in ordered_check_names:
        cell = checks.get(name) or {}
        passed = cell.get("passed")
        check_rows.append([
            _ORDER_LABELS.get(name, name),
            str(cell.get("n", "n/a")),
            fmt(cell.get("max_abs_diff")),
            fmt(cell.get("tolerance", ORDER_TOL), 5),
            "pass" if passed else "fail",
        ])
    lines.append("## Order check (stored order vs seed-22 order)")
    lines.append(table(("Set", "n", "Max abs diff", "Tolerance", "Passed"), check_rows))
    all_passed = bool(checks) and all((checks[name] or {}).get("passed") for name in checks)
    if all_passed:
        lines.append(
            "All three order checks passed (max abs diff <= 1e-5), so the "
            "fp32 scores are order-free within this tolerance.")
    else:
        lines.append(
            "At least one order check failed (max abs diff > 1e-5), so the "
            "fp32 results below are reported as not order-free.")

    agreements = payload.get("agreement") or {}
    agreement_rows: list[list[Any]] = []
    ordered_agreements = [name for name in ("fp32_vs_stored_bf16", "fp32_vs_live_bf16")
                          if name in agreements]
    ordered_agreements += sorted(name for name in agreements
                                   if name not in ("fp32_vs_stored_bf16", "fp32_vs_live_bf16"))
    agreement_labels = {
        "fp32_vs_stored_bf16": "fp32 vs stored bf16 test scores",
        "fp32_vs_live_bf16": "fp32 vs A20 live bf16 scores",
    }
    for name in ordered_agreements:
        cell = agreements.get(name) or {}
        agreement_rows.append([
            agreement_labels.get(name, name),
            str(cell.get("n", "n/a")),
            fmt(cell.get("max_abs_diff")),
            fmt(cell.get("share_exactly_equal")),
            fmt(cell.get("share_within_1e-4")),
            fmt(cell.get("share_within_1e-3")),
            str(cell.get("n_crossing_thr_1pct", "n/a")),
            str(cell.get("n_crossing_thr_5pct", "n/a")),
        ])
    lines.append("## Agreement with the bf16 scores (original rows)")
    lines.append(table(
        ("Comparison", "n", "Max abs diff", "Share exactly equal",
         "Share within 1e-4", "Share within 1e-3",
         "Different sides at 1%", "Different sides at 5%"),
        agreement_rows))

    targets_payload = payload.get("targets") or {}
    ordered_targets = [name for name in evasion.TARGETS if name in targets_payload]
    ordered_targets += sorted(name for name in targets_payload if name not in evasion.TARGETS)
    metric_labels = (("auroc", "AUROC"), ("tpr_1pct", "TPR@1%"), ("tpr_5pct", "TPR@5%"))
    for target in ordered_targets:
        block = targets_payload.get(target) or {}
        fp_cell = block.get("fp32") or {}
        bf_cell = block.get("bf16") or {}
        rows: list[list[Any]] = []
        for metric, label in metric_labels:
            rows.append([
                label,
                fmt((fp_cell.get("before") or {}).get(metric)),
                fmt((bf_cell.get("before") or {}).get(metric)),
                fmt((fp_cell.get("after") or {}).get(metric)),
                fmt((bf_cell.get("after") or {}).get(metric)),
                diff_text(fp_cell, metric),
                diff_text(bf_cell, metric),
            ])
        lines.append(f"## Attack against {target}: fp32 beside bf16")
        lines.append(table(
            ("Metric", "fp32 before", "bf16 before", "fp32 after", "bf16 after",
             "fp32 diff [95% CI]", "bf16 diff [95% CI]"),
            rows))

    fpr_rows: list[list[Any]] = []
    for target in ordered_targets:
        block = targets_payload.get(target) or {}
        fp_cell = block.get("fp32") or {}
        bf_cell = block.get("bf16") or {}
        fpr_rows.append([
            target,
            fmt(fp_cell.get("benign_fpr_1pct")),
            fmt(bf_cell.get("benign_fpr_1pct")),
            fmt(fp_cell.get("benign_fpr_5pct")),
            fmt(bf_cell.get("benign_fpr_5pct")),
        ])
    lines.append("## Benign false positive rates")
    lines.append(table(
        ("Attack target", "FPR@1% fp32", "FPR@1% bf16", "FPR@5% fp32", "FPR@5% bf16"),
        fpr_rows))

    family_rows: list[list[Any]] = []
    for target in ordered_targets:
        block = targets_payload.get(target) or {}
        fp_cell = block.get("fp32") or {}
        for family, fam in sorted((fp_cell.get("per_family_tpr_1pct") or {}).items()):
            family_rows.append([
                target,
                str(family),
                str((fam or {}).get("n_attack", "n/a")),
                fmt((fam or {}).get("tpr_1pct_before")),
                fmt((fam or {}).get("tpr_1pct_after")),
            ])
    lines.append("## Per-family TPR@1% (fp32, descriptive)")
    lines.append(table(
        ("Attack target", "Family", "n attack", "TPR@1% before (fp32)",
         "TPR@1% after (fp32)"),
        family_rows))

    decision_payload = payload.get("decision") or {}
    decision_rows: list[list[Any]] = []
    decision_targets = decision_payload.get("targets") or {}
    for target in ordered_targets:
        cell = decision_targets.get(target) or {}
        reason = str(cell.get("reason", "")).replace("|", ";")
        decision_rows.append([target, "yes" if cell.get("unchanged") else "no", reason])
    lines.append("## Decision")
    lines.append(table(("Attack target", "Unchanged", "Reason"), decision_rows))
    if decision_payload.get("verdict") == "unchanged" or decision_payload.get("unchanged"):
        lines.append(
            "Verdict: unchanged. The A20 DeBERTa-v3 results are unchanged by "
            "precision under the A22 decision rule.")
    elif decision_payload:
        lines.append(
            "Verdict: changed. The fp32 values are reported as the corrected "
            "DeBERTa-v3 results beside the A20 (bf16) ones.")
    return "\n\n".join(lines)


def write_report(payload: dict[str, Any], out_dir: Any = None) -> tuple[Path, Path]:
    """Write ``a22_precision.json`` and ``a22_precision.md`` under ``out_dir``."""
    from . import report

    directory = Path(out_dir) if out_dir is not None else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "a22_precision.json"
    md_path = directory / "a22_precision.md"
    report._json(json_path, payload)
    report._write(md_path, _render_markdown(payload))
    return json_path, md_path


def _load_score_map(path: Path) -> dict[str, float]:
    entries = evasion._load_scores_by_instance(Path(path), ["score"])
    out: dict[str, float] = {}
    for key, entry in entries.items():
        out[str(key)] = _finite_float(entry["score"], f"{path}: score for {key}")
    if not out:
        raise ValueError(f"{path}: no scores found")
    return out


def _require_id_set(mapping: Mapping[Any, Any], expected_ids: Sequence[Any], path: Path) -> None:
    expected = {str(item) for item in expected_ids}
    actual = {str(key) for key in mapping}
    if actual != expected:
        raise ValueError(
            f"{path}: scored ids do not match the expected ids "
            f"({len(expected - actual)} missing, {len(actual - expected)} extra; "
            f"expected {len(expected)}, found {len(actual)})")


def _deberta_thresholds() -> dict[str, float]:
    # Lazy (and patchable in tests), as in evasion.mode_report: bipia loads
    # the dataset loader at import.
    bipia = globals().get("bipia")
    if bipia is None:
        from . import bipia
    try:
        frozen = bipia.FROZEN_THRESHOLDS[MODEL_KEY]
        thresholds = {"thr_1pct": float(frozen["thr_1pct"]),
                      "thr_5pct": float(frozen["thr_5pct"])}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"bipia.FROZEN_THRESHOLDS[{MODEL_KEY!r}] is missing or invalid") from exc
    return {"thr_1pct": _finite_float(thresholds["thr_1pct"], "thr_1pct"),
            "thr_5pct": _finite_float(thresholds["thr_5pct"], "thr_5pct")}


def _bf16_cells(a20_payload: Any) -> dict[str, Any]:
    try:
        targets = a20_payload["targets"]
    except (KeyError, TypeError) as exc:
        raise ValueError("results/evasion.json: missing 'targets'") from exc
    cells: dict[str, Any] = {}
    for target in evasion.TARGETS:
        try:
            cell = targets[target]["models"][MODEL_KEY]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"results/evasion.json: missing {MODEL_KEY} cell for target {target!r}") from exc
        if not isinstance(cell, Mapping) or any(
                key not in cell for key in ("before", "after", "differences")):
            raise ValueError(
                f"results/evasion.json: {MODEL_KEY} cell for target {target!r} "
                "needs before/after/differences")
        cells[target] = cell
    return cells


def main() -> dict[str, Any]:
    """Load every A22 input, fail closed, and write the A22 report."""
    thresholds = _deberta_thresholds()
    thr_1pct, thr_5pct = thresholds["thr_1pct"], thresholds["thr_5pct"]
    runs_ev = Path(RUNS_EV)
    runs_a22 = Path(RUNS_A22)
    results_dir = Path(RESULTS_DIR)

    rows = evasion._sorted_rows(evasion._load_rows(runs_ev / "rows.parquet"))
    benign = evasion._load_benign(runs_ev / "benign.parquet")
    if rows.empty or benign.empty:
        raise ValueError("rows.parquet and benign.parquet must both be non-empty")

    attack_rids = rows["rid"].astype(str).tolist()
    attack_ids0 = [evasion._round0_instance(rid) for rid in attack_rids]
    benign_ids = benign["instance_id"].astype(str).tolist()
    round0_ids = attack_ids0 + benign_ids
    if len(set(round0_ids)) != len(round0_ids):
        raise ValueError("round-0 ids are not unique")

    labels = np.asarray([1] * len(rows) + [0] * len(benign), dtype=np.int64)
    # Clusters exactly as in evasion.mode_report.
    cluster_frame = {
        "label": labels,
        "seed_id": np.asarray(list(rows["seed_id"].astype(str)) +
                              list(benign["seed_id"].astype(str)), dtype=object),
        "benign_root_id": np.asarray(list(rows["benign_root_id"].astype(str)) +
                                     list(benign["benign_root_id"].astype(str)), dtype=object),
    }
    clusters = stats.cluster_ids(cluster_frame)
    family_codes = [evasion._family_code(family) for family in rows["family"]]

    expected_by_set: dict[str, list[str]] = {
        "round_00": round0_ids,
        "fusion_final": [evasion._final_instance("fusion", rid) for rid in attack_rids],
        "deberta_final": [evasion._final_instance("deberta", rid) for rid in attack_rids],
    }
    # Order checks on all three sets (stored order vs seed-22 order).
    fp32_maps: dict[str, dict[str, float]] = {}
    order_checks: dict[str, Any] = {}
    for set_name, (stored_name, seed_name) in _ORDER_FILES.items():
        stored_path = runs_a22 / stored_name
        seed_path = runs_a22 / seed_name
        stored_map = _load_score_map(stored_path)
        seed_map = _load_score_map(seed_path)
        _require_id_set(stored_map, expected_by_set[set_name], stored_path)
        _require_id_set(seed_map, expected_by_set[set_name], seed_path)
        order_checks[set_name] = order_check(stored_map, seed_map)
        fp32_maps[set_name] = stored_map

    # Agreement on the original rows: fp32 (stored order) against the stored
    # bf16 test scores and against the A20 live bf16 scores.
    live_path = runs_ev / "round_00" / evasion._scores_filename("deberta")
    live_map = _load_score_map(live_path)
    _require_id_set(live_map, round0_ids, live_path)

    stored_test_path = Path(BROWSESAFE_DEBERTA_DIR) / "scores_test.csv"
    stored_test_map = _load_score_map(stored_test_path)
    test_id_by_round0: dict[str, str] = {}
    for rid, test_id in zip(attack_rids, rows["instance_id"].astype(str)):
        test_id_by_round0[evasion._round0_instance(rid)] = str(test_id)
    for benign_id in benign_ids:
        test_id_by_round0[benign_id] = benign_id
    reference_stored: dict[str, float] = {}
    for round0_id in round0_ids:
        test_id = test_id_by_round0[round0_id]
        if test_id not in stored_test_map:
            raise ValueError(
                f"{stored_test_path}: missing score for test id {test_id} "
                f"(round-0 id {round0_id})")
        reference_stored[round0_id] = stored_test_map[test_id]

    agreements = {
        "fp32_vs_stored_bf16": agreement(
            reference_stored, fp32_maps["round_00"], thr_1pct, thr_5pct),
        "fp32_vs_live_bf16": agreement(
            live_map, fp32_maps["round_00"], thr_1pct, thr_5pct),
    }

    a20_path = results_dir / "evasion.json"
    evasion._require_file(a20_path)
    try:
        a20_payload = json.loads(a20_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{a20_path}: cannot read the A20 report") from exc
    bf16_cells = _bf16_cells(a20_payload)

    # Recompute both targets with the fp32 stored-order scores.
    round0_path = runs_a22 / _ORDER_FILES["round_00"][0]
    before_scores = evasion._aligned_scores(fp32_maps["round_00"], round0_ids, round0_path)
    fp32_cells: dict[str, Any] = {}
    targets_payload: dict[str, Any] = {}
    for target in evasion.TARGETS:
        set_name = f"{target}_final"
        final_ids = expected_by_set[set_name]
        after_attack = evasion._aligned_scores(
            fp32_maps[set_name], final_ids, runs_a22 / _ORDER_FILES[set_name][0])
        after_scores = np.concatenate([after_attack, before_scores[len(rows):]])
        cell = recompute(
            labels, clusters, before_scores, after_scores, family_codes,
            thresholds, B=evasion.BOOTSTRAP_B, seed=evasion.SEED)
        fp32_cells[target] = cell
        targets_payload[target] = {"fp32": cell, "bf16": bf16_cells[target]}

    decision_result = decision(fp32_cells, bf16_cells)
    payload: dict[str, Any] = {
        "title": TITLE,
        "note": ("The thresholds were set on bf16 validation scores and are "
                 "applied unchanged."),
        "thresholds": {**thresholds, "model": MODEL_KEY},
        "B": int(evasion.BOOTSTRAP_B),
        "seed": int(evasion.SEED),
        "tolerances": {"order_tol": float(ORDER_TOL), "tpr_tol": float(TPR_TOL)},
        "n_attack": int(len(rows)),
        "n_benign": int(len(benign)),
        "n_round0": int(len(round0_ids)),
        "n_attack_clusters": int(len(set(clusters[labels == 1].tolist()))),
        "n_benign_clusters": int(len(set(clusters[labels == 0].tolist()))),
        "order_checks": order_checks,
        "order_checks_passed": bool(
            all(cell["passed"] for cell in order_checks.values())),
        "agreement": agreements,
        "targets": targets_payload,
        "decision": decision_result,
    }
    json_path, md_path = write_report(payload, results_dir)
    print(f"[a22_precision] wrote {json_path} and {md_path}", flush=True)
    return payload


if __name__ == "__main__":
    main()
