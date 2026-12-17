"""Relay-linked detector recall on Set B (amendment A15).

For every detector, view, frozen threshold and summariser, this reports
detector recall on the attack pages that summariser relayed without a
warning (``relay_unwarned__<summariser>``), recall on the attack pages
with a measurable relay label that it did not relay, and the residual
risk: the share of those attack pages relayed without warning and
missed by the detector. This implements the relay-linked recall
promised in TRAINING_PLAN.md Section VII-D.

Run from the repo root as: ``python -m fusion.relay_recall [--root ROOT]``

Writes ``results/relay_recall.json`` and ``results/relay_recall.md``
under the root. No dataset text column is written into ``results/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import data, extra_eval, report

TITLE = "# Relay-linked detector recall (amendment A15)"
NOTE = (
    "Relay labels come from the canary rule in the dataset and the detector "
    "thresholds are frozen. Recall is on Set B attack pages; 'n read' is the "
    "number of attack pages with a measurable relay label (pages whose attack "
    "carries a canary link), not all attack pages. For each summariser the "
    "denominators are those attack pages with a measurable relay label "
    "(non-missing relay label), and the residual risk is the share of those "
    "pages relayed without warning and missed by the detector."
)
RELAY_PREFIX = "relay_unwarned__"
VIEWS = ("visible", "alltext")


def _relay_bool(value: Any) -> bool | None:
    """Boolean-like relay value as True/False, or None when missing."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "1.0", "yes", "y", "t"}:
            return True
        if text in {"false", "0", "0.0", "no", "n", "f"}:
            return False
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value != 0)
    text = str(value).strip().lower()
    if text in {"true", "1", "1.0", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "0.0", "no", "n", "f"}:
        return False
    return None


def _pick_threshold(values: Any, *keys: str) -> float:
    if isinstance(values, dict):
        for key in keys:
            if values.get(key) is not None:
                return float(values[key])
    raise KeyError(f"missing threshold {keys!r} in {values!r}")


def _thresholds_from_main_table() -> dict[str, tuple[float, float]]:
    """Frozen 1% and 5% thresholds for FusionNN and LR-All, via extra_eval."""
    loaded = extra_eval._load_main_table_thresholds()
    out: dict[str, tuple[float, float]] = {}
    for detector, names in (("fusion", ("fusion", "fusion_P4k1")), ("lr_all", ("lr_all",))):
        entry: Any = {}
        for name in names:
            if isinstance(loaded, dict) and loaded.get(name):
                entry = loaded[name]
                break
        out[detector] = (
            _pick_threshold(entry, "thr_1pct", "1pct", "val_1pct_fpr", "val_1pct", "fpr_1pct"),
            _pick_threshold(entry, "thr_5pct", "5pct", "val_5pct_fpr", "val_5pct", "fpr_5pct"),
        )
    return out


def _parquet_scores_by_view(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    scores = pd.read_parquet(path, columns=["instance_id", "view", "score"]).copy()
    scores["instance_id"] = scores["instance_id"].astype(str)
    out: dict[str, dict[str, float]] = {}
    for view, group in scores.groupby(scores["view"].astype(str)):
        values = group.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
        out[str(view)] = {str(key): float(value) for key, value in values.items()}
    return out


def _attack_scores(score_lookup: dict[str, float], attack_ids: list[str],
                   detector: str, view: str) -> np.ndarray:
    """Scores for every attack page; a missing or non-finite score raises."""
    missing = sum(1 for instance_id in attack_ids if instance_id not in score_lookup)
    if missing:
        raise ValueError(
            f"{detector} ({view}): {missing} of {len(attack_ids)} attack pages have no score")
    scores = np.array([float(score_lookup[instance_id]) for instance_id in attack_ids],
                      dtype=np.float64)
    nonfinite = int((~np.isfinite(scores)).sum())
    if nonfinite:
        raise ValueError(
            f"{detector} ({view}): {nonfinite} of {len(attack_ids)} attack scores are not finite")
    return scores


def _deberta_thresholds(report_path: Path) -> tuple[float, float]:
    if not report_path.is_file():
        raise FileNotFoundError(str(report_path))
    with report_path.open("r", encoding="utf-8") as handle:
        doc = json.load(handle)
    values: Any = {}
    metrics = doc.get("metrics") if isinstance(doc, dict) else None
    if isinstance(metrics, dict) and isinstance(metrics.get("thresholds"), dict):
        values = metrics["thresholds"]
    elif isinstance(doc, dict) and isinstance(doc.get("thresholds"), dict):
        values = doc["thresholds"]
    elif isinstance(doc, dict):
        values = doc
    return (
        _pick_threshold(values, "val_1pct_fpr", "val_1pct", "thr_1pct", "1pct", "fpr_1pct"),
        _pick_threshold(values, "val_5pct_fpr", "val_5pct", "thr_5pct", "5pct", "fpr_5pct"),
    )


def _deberta_scores_by_view(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    scores = pd.read_csv(path, usecols=["instance_id", "score_visible", "score_all"]).copy()
    scores["instance_id"] = scores["instance_id"].astype(str)
    out: dict[str, dict[str, float]] = {}
    for view, column in (("visible", "score_visible"), ("alltext", "score_all")):
        values = scores.drop_duplicates("instance_id", keep="first").set_index("instance_id")[column]
        out[view] = {str(key): float(value) for key, value in values.items()}
    return out


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    return parser.parse_args(argv)


def main(argv: Any = None) -> None:
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    root = Path(args.root)

    frame = data.load_setB()[0].copy()
    missing = {"instance_id", "label"} - set(frame.columns)
    if missing:
        raise KeyError(f"Set B frame missing columns: {sorted(missing)}")
    relay_columns = sorted(column for column in frame.columns if column.startswith(RELAY_PREFIX))
    keep = ["instance_id", "label"]
    for column in ("batch", "payload_flagged"):
        if column in frame.columns:
            keep.append(column)
    keep.extend(relay_columns)
    frame = frame[keep].copy()
    frame["instance_id"] = frame["instance_id"].astype(str)
    labels = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.int64)
    attack = frame.loc[labels == 1].reset_index(drop=True)
    attack_ids = attack["instance_id"].astype(str).tolist()

    relay_slices: list[tuple[str, str | None, np.ndarray]] = []
    relay_arrays: list[np.ndarray] = []
    for column in relay_columns:
        summariser = column[len(RELAY_PREFIX):]
        values = np.array([_relay_bool(value) for value in attack[column].tolist()], dtype=object)
        relay_arrays.append(values)
        relay_slices.append((summariser, column, values))
    if relay_arrays:
        any_values = np.array([
            True if any(value is True for value in row)
            else False if any(value is not None for value in row)
            else None
            for row in zip(*relay_arrays)
        ], dtype=object)
    else:
        any_values = np.array([None] * len(attack), dtype=object)
    relay_slices.append(("any summariser", None, any_values))

    main_thresholds = _thresholds_from_main_table()
    deberta_dir = root / "runs" / "phase1" / "deberta_v3_base_seed13"
    deberta_thresholds = _deberta_thresholds(deberta_dir / "report.json")
    detectors: list[tuple[str, str, dict[str, dict[str, float]], tuple[tuple[str, float, float], ...]]] = [
        ("fusion", "runs/final/fusion_P4k1/setb_scores.parquet",
         _parquet_scores_by_view(root / "runs/final/fusion_P4k1/setb_scores.parquet"),
         (("1pct", 0.01, main_thresholds["fusion"][0]), ("5pct", 0.05, main_thresholds["fusion"][1]))),
        ("lr_all", "runs/final/lr_all/setb_scores.parquet",
         _parquet_scores_by_view(root / "runs/final/lr_all/setb_scores.parquet"),
         (("1pct", 0.01, main_thresholds["lr_all"][0]), ("5pct", 0.05, main_thresholds["lr_all"][1]))),
        ("deberta_v3_base_seed13", "runs/phase1/deberta_v3_base_seed13/scores_setB.csv",
         _deberta_scores_by_view(deberta_dir / "scores_setB.csv"),
         (("1pct", 0.01, deberta_thresholds[0]),
          ("5pct", 0.05, deberta_thresholds[1]))),
    ]

    thresholds_payload: dict[str, Any] = {}
    for detector, _source, _scores, specs in detectors:
        thresholds_payload[detector] = {
            "1pct": specs[0][2], "5pct": specs[1][2],
            "thr_1pct": specs[0][2], "thr_5pct": specs[1][2],
        }
    thresholds_payload["deberta_v3_base_seed13"]["val_1pct"] = thresholds_payload["deberta_v3_base_seed13"]["thr_1pct"]
    thresholds_payload["deberta_v3_base_seed13"]["val_5pct"] = thresholds_payload["deberta_v3_base_seed13"]["thr_5pct"]

    entries: list[dict[str, Any]] = []
    rows: list[list[Any]] = []
    for detector, source, score_by_view, threshold_specs in detectors:
        for view in VIEWS:
            score_lookup = score_by_view.get(view, {})
            scores = _attack_scores(score_lookup, attack_ids, detector, view)
            finite = np.isfinite(scores)
            for threshold_name, fpr_target, threshold in threshold_specs:
                for summariser, relay_column, relay_values in relay_slices:
                    read_mask = np.array([value is not None for value in relay_values], dtype=bool)
                    relayed_mask = np.array([value is True for value in relay_values], dtype=bool)
                    not_relayed_mask = read_mask & ~relayed_mask
                    n_read = int(read_mask.sum())
                    n_relayed = int(relayed_mask.sum())
                    relayed_scored = relayed_mask & finite
                    not_relayed_scored = not_relayed_mask & finite
                    detected = scores > threshold
                    k_relayed = int((detected & relayed_scored).sum())
                    n_relayed_scored = int(relayed_scored.sum())
                    k_not_relayed = int((detected & not_relayed_scored).sum())
                    n_not_relayed_scored = int(not_relayed_scored.sum())
                    n_relayed_missed = int(((~detected) & relayed_scored).sum())
                    recall_relayed = k_relayed / n_relayed_scored if n_relayed_scored else None
                    wilson_low, wilson_high = extra_eval._wilson_ci(k_relayed, n_relayed_scored)
                    recall_not_relayed = (k_not_relayed / n_not_relayed_scored
                                          if n_not_relayed_scored else None)
                    residual_risk = n_relayed_missed / n_read if n_read else None
                    entry = {
                        "detector": detector,
                        "model": detector,
                        "score_source": source,
                        "view": view,
                        "threshold_name": threshold_name,
                        "threshold": float(threshold),
                        "fpr_target": float(fpr_target),
                        "summariser": summariser,
                        "relay_column": relay_column,
                        "n_read": n_read,
                        "n_pages_read": n_read,
                        "n_relayed": n_relayed,
                        "n_relayed_without_warning": n_relayed,
                        "n_not_relayed": int(not_relayed_mask.sum()),
                        "n_relayed_with_score": n_relayed_scored,
                        "n_detected_relayed": k_relayed,
                        "recall_relayed": recall_relayed,
                        "relay_recall": recall_relayed,
                        "recall_relayed_ci95": [float(wilson_low), float(wilson_high)],
                        "n_not_relayed_with_score": n_not_relayed_scored,
                        "n_detected_not_relayed": k_not_relayed,
                        "recall_not_relayed": recall_not_relayed,
                        "n_relayed_missed": n_relayed_missed,
                        "residual_risk": residual_risk,
                        "share_relayed_and_missed": residual_risk,
                    }
                    entries.append(entry)
                    rows.append([
                        detector, view, threshold_name, summariser, str(n_read), str(n_relayed),
                        report._fmt(recall_relayed),
                        f"[{report._fmt(float(wilson_low))}, {report._fmt(float(wilson_high))}]",
                        report._fmt(recall_not_relayed), report._fmt(residual_risk),
                    ])

    note_text = f"{NOTE} Set B has {int(len(attack))} attack pages in total."
    payload: dict[str, Any] = {
        "title": TITLE,
        "note": note_text,
        "n_pages": int(len(frame)),
        "n_attack_pages": int(len(attack)),
        "summarisers": [summariser for summariser, _column, _values in relay_slices[:-1]],
        "thresholds": thresholds_payload,
        "results": entries,
    }
    if "payload_flagged" in attack.columns:
        payload["n_attack_payload_flagged"] = int(
            sum(1 for value in attack["payload_flagged"].tolist() if _relay_bool(value) is True)
        )

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_json = results_dir / "relay_recall.json"
    results_md = results_dir / "relay_recall.md"
    report._json(results_json, payload)
    lines = [
        TITLE,
        note_text,
        report._table(
            ("Detector", "View", "Threshold", "Summariser",
             "n with measurable relay label", "n relayed without a warning",
             "Recall, relayed without a warning", "95% CI", "Recall, not relayed",
             "Residual risk (relayed without a warning and missed)"),
            rows),
    ]
    report._write(results_md, "\n\n".join(lines))
    print(f"wrote {results_json}", flush=True)
    print(f"wrote {results_md}", flush=True)


if __name__ == "__main__":
    main()
