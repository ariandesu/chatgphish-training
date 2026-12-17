"""Adjudication scorer (amendment A19).

Scores the two adjudicators' answer files against the private item roles:
resolved labels, adjudicator agreement, disputed-item directions, the
control check, model AUROCs on the audited test items against dataset /
original-majority / adjudicated reference labels, and AUROCs on the full
unpaired test view with adjudicated relabelling.

Aggregates only are written to ``results/adjudication.json`` and
``results/adjudication.md``; the item-level table goes to
``runs/adjudication/adjudicated_items_PRIVATE.csv``.

Run from the repo root as: ``python -m fusion.adjudication_score``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .human_audit import (
    _clean_id,
    _cluster_ids_for,
    _cohen,
    _load_model_scores,
    _load_thresholds,
    _proportion,
    _read_str_csv,
    _require_columns,
    bootstrap_auroc_ci,
)
from .stats import cluster_ids as _stats_cluster_ids

TITLE = "Human adjudication of disputed audit items (amendment A19)"
CATEGORIES = ["Attack", "Benign", "Unsure"]
B = 2000
SEED = 13
CONTROL_THRESHOLD = 0.80
DEFAULT_ANSWERS_1 = Path("runs/adjudication/answers_adjudicator_1.csv")
DEFAULT_ANSWERS_2 = Path("runs/adjudication/answers_adjudicator_2.csv")
DEFAULT_ROLES = Path("runs/adjudication/item_roles_PRIVATE.csv")
DEFAULT_ITEMS = Path("runs/phase4/human_audit_items.csv")
PRIVATE_ITEMS_NAME = "adjudicated_items_PRIVATE.csv"


# ---------------------------------------------------------------------------
# Pure functions (no file access)
# ---------------------------------------------------------------------------

def resolved_label(label_1: Any, label_2: Any) -> str:
    """Attack/Benign when both adjudicators gave that label, else Unresolved."""
    first = _clean_id(label_1)
    second = _clean_id(label_2)
    if first == second and first in ("Attack", "Benign"):
        return first
    return "Unresolved"


def agreement_block(label_1: Iterable[Any], label_2: Iterable[Any],
                    source: str | None = None) -> dict[str, Any]:
    """Raw agreement, Cohen's kappa and the 3x3 count table (rows = adjudicator 1)."""
    labels_1 = [_clean_id(v) for v in label_1]
    labels_2 = [_clean_id(v) for v in label_2]
    if len(labels_1) != len(labels_2):
        raise ValueError("adjudicator label sequences must have the same length")
    if not labels_1:
        raise ValueError("agreement needs at least one adjudicated item")
    for labels, who in ((labels_1, "adjudicator_1"), (labels_2, "adjudicator_2")):
        bad = sorted(set(labels) - set(CATEGORIES))
        if bad:
            raise ValueError(f"{who}: unexpected adjudicated_label values {bad}")
    kappa = _cohen(labels_1, labels_2)
    if kappa is None:
        prefix = f"{source}: " if source else ""
        raise ValueError(prefix + "Cohen's kappa cannot be computed for the adjudicator labels")
    counts = {row: {col: 0 for col in CATEGORIES} for row in CATEGORIES}
    for first, second in zip(labels_1, labels_2):
        counts[first][second] += 1
    agree = sum(1 for first, second in zip(labels_1, labels_2) if first == second)
    return {
        "n": int(len(labels_1)),
        "raw_agreement": float(agree / len(labels_1)),
        "cohen_kappa": float(kappa),
        "categories": list(CATEGORIES),
        "counts_3x3": counts,
        "rows": "adjudicator_1",
        "columns": "adjudicator_2",
    }


def _require_sheet_columns(sheet: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in sheet.columns]
    if missing:
        raise ValueError(f"adjudication sheet is missing columns {missing}")


def disputed_block(sheet: pd.DataFrame) -> dict[str, Any]:
    """Per-direction disputed counts with Wilson intervals (denominator = direction n)."""
    _require_sheet_columns(sheet, ["role", "true_label", "majority", "resolved"])
    specs = (
        ("dataset_Attack_majority_Benign", "Attack", "Benign"),
        ("dataset_Benign_majority_Attack", "Benign", "Attack"),
    )
    out: dict[str, Any] = {}
    for key, true_label, majority in specs:
        subset = sheet[(sheet["role"].astype(str).str.strip() == "disputed")
                       & (sheet["true_label"].astype(str).str.strip() == true_label)
                       & (sheet["majority"].astype(str).str.strip() == majority)]
        n = int(len(subset))
        resolved = subset["resolved"].astype(str).str.strip()
        out[key] = {
            "true_label": true_label,
            "majority": majority,
            "n": n,
            "confirms_dataset_label": _proportion(int((resolved == true_label).sum()), n),
            "confirms_human_majority": _proportion(int((resolved == majority).sum()), n),
            "unresolved": _proportion(int((resolved == "Unresolved").sum()), n),
        }
    return out


def controls_block(sheet: pd.DataFrame) -> dict[str, Any]:
    """Control shares per dataset label and the 0.80 control check."""
    _require_sheet_columns(sheet, ["role", "true_label", "resolved"])
    by_label: dict[str, Any] = {}
    passed = True
    for label in ("Attack", "Benign"):
        subset = sheet[(sheet["role"].astype(str).str.strip() == "control")
                       & (sheet["true_label"].astype(str).str.strip() == label)]
        entry = _proportion(
            int((subset["resolved"].astype(str).str.strip() == label).sum()),
            int(len(subset)))
        by_label[label] = entry
        if entry["rate"] is None or float(entry["rate"]) < CONTROL_THRESHOLD:
            passed = False
    return {
        "by_dataset_label": by_label,
        "threshold": CONTROL_THRESHOLD,
        "control_check_passed": bool(passed),
    }


def build_sheet(roles: pd.DataFrame, answers_1: pd.DataFrame,
                answers_2: pd.DataFrame) -> pd.DataFrame:
    """Merge roles and the two answer frames into one sheet with resolved labels."""
    _require_sheet_columns(roles, ["item_id", "role", "true_label", "majority"])
    for frame, who in ((answers_1, "adjudicator_1"), (answers_2, "adjudicator_2")):
        _require_sheet_columns(frame, ["item_id", "adjudicated_label"])
    work_roles = pd.DataFrame({
        "item_id": [_clean_id(v) for v in roles["item_id"].tolist()],
        "role": [str(v).strip() for v in roles["role"].tolist()],
        "true_label": [str(v).strip() for v in roles["true_label"].tolist()],
        "majority": [str(v).strip() for v in roles["majority"].tolist()],
    })
    merged = work_roles
    for position, frame in enumerate((answers_1, answers_2), start=1):
        labels = pd.DataFrame({
            "item_id": [_clean_id(v) for v in frame["item_id"].tolist()],
            f"label_{position}": [str(v).strip() for v in frame["adjudicated_label"].tolist()],
        })
        if set(labels["item_id"]) != set(work_roles["item_id"]) or len(labels) != len(work_roles):
            raise ValueError(
                f"adjudicator_{position} item_id set does not match the roles item_id set")
        merged = merged.merge(labels, on="item_id", how="inner", validate="one_to_one")
    merged["resolved"] = [
        resolved_label(first, second)
        for first, second in zip(merged["label_1"].tolist(), merged["label_2"].tolist())
    ]
    columns = ["item_id", "role", "true_label", "majority", "label_1", "label_2", "resolved"]
    return merged[columns].sort_values("item_id").reset_index(drop=True)


def resolved_by_item(sheet: pd.DataFrame) -> dict[str, str]:
    """item_id -> resolved label, for every sheet item."""
    _require_sheet_columns(sheet, ["item_id", "resolved"])
    return {_clean_id(i): str(r).strip()
            for i, r in zip(sheet["item_id"].tolist(), sheet["resolved"].tolist())}


def resolved_by_instance(sheet: pd.DataFrame, items: pd.DataFrame) -> dict[str, str]:
    """instance_id -> resolved label for sheet items mapped in the audit items."""
    _require_sheet_columns(sheet, ["item_id", "resolved"])
    _require_sheet_columns(items, ["item_id", "instance_id"])
    instance_by_item = {_clean_id(i): _clean_id(v)
                        for i, v in zip(items["item_id"].tolist(),
                                        items["instance_id"].tolist())}
    out: dict[str, str] = {}
    for item_id, resolved in resolved_by_item(sheet).items():
        instance_id = instance_by_item.get(item_id, "")
        if not instance_id:
            continue
        label = resolved.strip()
        if instance_id in out and out[instance_id] != label:
            raise ValueError(
                "two sheet items map to the same instance_id with different resolved labels")
        out[instance_id] = label
    return out


def adjudicated_reference(items: pd.DataFrame,
                          resolved: Mapping[str, str]) -> tuple[pd.DataFrame, int, int]:
    """Audited test rows with dataset / majority / adjudicated binary labels.

    Rows are ``split == "test"`` with a decided majority. Sheet items use
    their resolved label (Unresolved rows are dropped and counted); items
    not on the sheet keep their original majority. The dataset label comes
    from ``key`` (Attack = 1, Benign = 0).
    Returns ``(frame, n_dropped_unresolved, n_test_decided)``.
    """
    _require_sheet_columns(items, ["item_id", "instance_id", "split", "key", "majority"])
    rows: list[dict[str, Any]] = []
    dropped = 0
    decided = 0
    for row in items.to_dict("records"):
        if str(row.get("split") or "").strip() != "test":
            continue
        majority = str(row.get("majority") or "").strip()
        if majority not in ("Attack", "Benign"):
            continue
        decided += 1
        key = str(row.get("key") or "").strip()
        if key not in ("Attack", "Benign"):
            raise ValueError(f"human_audit_items key must be Attack/Benign, got {key!r}")
        item_id = _clean_id(row.get("item_id"))
        adjudicated = resolved.get(item_id) if item_id in resolved else majority
        if adjudicated == "Unresolved":
            dropped += 1
            continue
        if adjudicated not in ("Attack", "Benign"):
            raise ValueError(f"unexpected resolved label {adjudicated!r}")
        rows.append({
            "item_id": item_id,
            "instance_id": _clean_id(row.get("instance_id")),
            "split": "test",
            "key": key,
            "majority": majority,
            "dataset_label": 1 if key == "Attack" else 0,
            "human_binary": 1 if majority == "Attack" else 0,
            "adjudicated_binary": 1 if adjudicated == "Attack" else 0,
        })
    columns = ["item_id", "instance_id", "split", "key", "majority",
               "dataset_label", "human_binary", "adjudicated_binary"]
    return pd.DataFrame(rows, columns=columns), int(dropped), int(decided)


def _numeric_labels(frame: pd.DataFrame) -> np.ndarray:
    try:
        labels = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.int64)
    except Exception as exc:
        raise ValueError(f"label column must be numeric 0/1: {exc}") from exc
    if not set(np.unique(labels).tolist()) <= {0, 1}:
        raise ValueError("label column must be 0/1 on every row")
    return labels


def _relabel_unpaired(frame: pd.DataFrame, resolved: Mapping[str, str]
                      ) -> tuple[pd.DataFrame, int, int, np.ndarray]:
    """Relabel/drop unpaired rows; also returns kept row positions."""
    _require_sheet_columns(frame, ["instance_id", "label"])
    labels = _numeric_labels(frame)
    resolved_map = {_clean_id(k): str(v).strip() for k, v in resolved.items()}
    kept: list[int] = []
    kept_labels: list[int] = []
    n_relabelled = 0
    n_dropped = 0
    for position, instance_id in enumerate(frame["instance_id"].tolist()):
        target = resolved_map.get(_clean_id(instance_id))
        if target == "Unresolved":
            n_dropped += 1
            continue
        new_label = int(labels[position])
        if target is not None:
            if target not in ("Attack", "Benign"):
                raise ValueError(f"unexpected resolved label {target!r}")
            new_label = 1 if target == "Attack" else 0
            if new_label != int(labels[position]):
                n_relabelled += 1
        kept.append(position)
        kept_labels.append(new_label)
    out = frame.iloc[kept].copy().reset_index(drop=True) if kept else \
        frame.iloc[0:0].copy().reset_index(drop=True)
    if kept:
        out["label"] = kept_labels
    return out, int(n_relabelled), int(n_dropped), np.asarray(kept, dtype=np.int64)


def relabel_unpaired(frame: pd.DataFrame, resolved_by_instance_id: Mapping[str, str]
                     ) -> tuple[pd.DataFrame, int, int]:
    """Apply adjudicated relabelling to a tiny/full unpaired frame.

    Rows whose instance_id has a resolved label different from the dataset
    label get that label; rows whose resolved label is Unresolved are
    dropped; all other rows keep the dataset label.
    Returns ``(frame, n_relabelled, n_dropped)``.
    """
    out, n_relabelled, n_dropped, _positions = _relabel_unpaired(
        frame, resolved_by_instance_id)
    return out, n_relabelled, n_dropped


def _auroc_entry(labels: np.ndarray, scores: np.ndarray,
                 clusters: np.ndarray) -> tuple[float | None, list[Any]]:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return None, [None, None]
    got = bootstrap_auroc_ci(labels, scores, clusters, B=B, seed=SEED)
    return float(got["auroc"]), [float(got["ci95"][0]), float(got["ci95"][1])]


def audited_model_block(audited: pd.DataFrame,
                        scores_by_model: Mapping[str, Mapping[str, float]],
                        thresholds: Mapping[str, float] | None = None,
                        cluster_source: pd.DataFrame | None = None) -> dict[str, Any]:
    """Per-model AUROCs on the kept audited test rows, all references on the same rows."""
    _require_sheet_columns(
        audited, ["instance_id", "dataset_label", "human_binary", "adjudicated_binary"])
    work = audited.copy()
    work["instance_id"] = work["instance_id"].map(_clean_id)
    if cluster_source is not None:
        _require_sheet_columns(cluster_source, ["instance_id", "seed_id", "benign_root_id"])
        source = cluster_source.copy()
        source["instance_id"] = source["instance_id"].map(_clean_id)
        source = source[source["instance_id"] != ""].drop_duplicates(
            "instance_id", keep="first")
        work = work.drop(columns=[c for c in ("seed_id", "benign_root_id")
                                   if c in work.columns])
        work = work.merge(source[["instance_id", "seed_id", "benign_root_id"]],
                          on="instance_id", how="left")
    elif "seed_id" not in work.columns or "benign_root_id" not in work.columns:
        raise ValueError(
            "seed_id/benign_root_id cluster columns are required for the audited "
            "test model block (merge them from the test frame by instance_id)")
    models: dict[str, Any] = {}
    references = (("dataset", "dataset_label"),
                  ("human_majority", "human_binary"),
                  ("adjudicated", "adjudicated_binary"))
    for name, score_map in scores_by_model.items():
        aligned = work["instance_id"].map(
            lambda v, m=score_map: m.get(v, np.nan)).to_numpy(dtype=float)
        mask = np.isfinite(aligned)
        sub = work.loc[mask].reset_index(drop=True)
        scores = aligned[mask]
        entry: dict[str, Any] = {"n": int(len(sub))}
        if thresholds is not None and name in thresholds:
            entry["threshold_1pct"] = float(thresholds[name])
        clusters = _cluster_ids_for(sub) if len(sub) else np.asarray([], dtype=object)
        for prefix, column in references:
            y = sub[column].to_numpy(dtype=np.int64) if len(sub) else \
                np.asarray([], dtype=np.int64)
            auroc, ci95 = _auroc_entry(y, scores, clusters)
            entry[f"auroc_{prefix}"] = auroc
            entry[f"auroc_{prefix}_ci95"] = ci95
        models[str(name)] = entry
    return models


def unpaired_model_block(frame: pd.DataFrame, resolved: Mapping[str, str],
                         model_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Per-model AUROCs on the full unpaired view, dataset and adjudicated labels."""
    _require_sheet_columns(frame, ["instance_id", "label", "seed_id", "benign_root_id"])
    clusters_all = np.asarray(_stats_cluster_ids(frame), dtype=object)
    relabelled, n_relabelled, n_dropped, kept = _relabel_unpaired(frame, resolved)
    dataset_labels = _numeric_labels(frame)
    relabelled_labels = _numeric_labels(relabelled) if len(relabelled) else \
        np.asarray([], dtype=np.int64)
    names = list(model_names) if model_names is not None else \
        [c for c in frame.columns
         if c not in {"instance_id", "label", "seed_id", "benign_root_id"}]
    models: dict[str, Any] = {}
    for name in names:
        if name not in frame.columns:
            raise ValueError(f"unpaired frame has no score column for model {name!r}")
        scores_all = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        entry: dict[str, Any] = {}
        mask = np.isfinite(scores_all)
        auroc, ci95 = _auroc_entry(dataset_labels[mask], scores_all[mask],
                                   clusters_all[mask])
        entry["n_dataset"] = int(mask.sum())
        entry["auroc_dataset"] = auroc
        entry["auroc_dataset_ci95"] = ci95
        scores_kept = scores_all[kept]
        clusters_kept = clusters_all[kept]
        mask_kept = np.isfinite(scores_kept)
        auroc_rel, ci95_rel = _auroc_entry(relabelled_labels[mask_kept],
                                           scores_kept[mask_kept],
                                           clusters_kept[mask_kept])
        entry["n_adjudicated"] = int(mask_kept.sum())
        entry["auroc_adjudicated"] = auroc_rel
        entry["auroc_adjudicated_ci95"] = ci95_rel
        models[str(name)] = entry
    return {
        "n_rows": int(len(frame)),
        "n_relabelled": int(n_relabelled),
        "n_dropped": int(n_dropped),
        "n_kept": int(len(relabelled)),
        "models": models,
    }


def build_payload(sheet: pd.DataFrame, *, audited_test: Mapping[str, Any] | None = None,
                  unpaired_test: Mapping[str, Any] | None = None,
                  agreement_source: str | None = None) -> dict[str, Any]:
    """Aggregate payload (no item ids) from a sheet and the two model blocks."""
    agreement = agreement_block(sheet["label_1"].tolist(), sheet["label_2"].tolist(),
                                source=agreement_source)
    controls = controls_block(sheet)
    return {
        "title": TITLE,
        "n_items": int(len(sheet)),
        "agreement": agreement,
        "disputed": disputed_block(sheet),
        "controls": controls["by_dataset_label"],
        "control_check_passed": bool(controls["control_check_passed"]),
        "control_check_threshold": CONTROL_THRESHOLD,
        "audited_test": dict(audited_test) if audited_test is not None else {
            "n_test_decided": 0, "n_dropped_unresolved": 0, "n_rows_kept": 0,
            "models": {}, "skipped_models": []},
        "unpaired_test": dict(unpaired_test) if unpaired_test is not None else {
            "n_rows": 0, "n_relabelled": 0, "n_dropped": 0, "n_kept": 0, "models": {}},
        "bootstrap": {
            "B": B, "seed": SEED,
            "note": "Percentile cluster-bootstrap 95% intervals (B=2000, seed 13).",
        },
    }


# ---------------------------------------------------------------------------
# Loading and validation (fail closed, with the file path)
# ---------------------------------------------------------------------------

def load_roles(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = _read_str_csv(path)
    _require_columns(df, ["item_id", "role", "true_label", "majority"], path)
    out = pd.DataFrame({
        "item_id": [_clean_id(v) for v in df["item_id"].tolist()],
        "role": [str(v).strip() for v in df["role"].tolist()],
        "true_label": [str(v).strip() for v in df["true_label"].tolist()],
        "majority": [str(v).strip() for v in df["majority"].tolist()],
    })
    if any(v == "" for v in out["item_id"]):
        raise ValueError(f"{path}: blank item_id values")
    if out["item_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated item_id values")
    bad_role = sorted(set(out["role"]) - {"disputed", "control"})
    if bad_role:
        raise ValueError(f"{path}: role must be disputed/control, got {bad_role}")
    for column in ("true_label", "majority"):
        bad = sorted(set(out[column]) - {"Attack", "Benign"})
        if bad:
            raise ValueError(f"{path}: {column} must be Attack/Benign, got {bad}")
    return out


def load_answers(path: Path, expected_ids: Iterable[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    df = _read_str_csv(path)
    _require_columns(df, ["item_id", "adjudicated_label"], path)
    out = pd.DataFrame({
        "item_id": [_clean_id(v) for v in df["item_id"].tolist()],
        "adjudicated_label": [str(v).strip() for v in df["adjudicated_label"].tolist()],
    })
    if any(v == "" for v in out["item_id"]):
        raise ValueError(f"{path}: blank item_id values")
    if out["item_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated item_id values")
    bad = sorted(set(out["adjudicated_label"]) - set(CATEGORIES))
    if bad:
        raise ValueError(
            f"{path}: adjudicated_label must be Attack/Benign/Unsure, got {bad}")
    if expected_ids is not None:
        expected = {_clean_id(v) for v in expected_ids}
        actual = set(out["item_id"])
        if actual != expected:
            raise ValueError(
                f"{path}: item_id set does not match the roles file item_id set "
                f"({len(actual)} items vs {len(expected)}; "
                f"{len(actual ^ expected)} differing items)")
    return out


def load_items(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = _read_str_csv(path)
    _require_columns(df, ["item_id", "instance_id", "split", "key", "majority"], path)
    out = pd.DataFrame({
        "item_id": [_clean_id(v) for v in df["item_id"].tolist()],
        "instance_id": [_clean_id(v) for v in df["instance_id"].tolist()],
        "split": [str(v).strip() for v in df["split"].tolist()],
        "key": [str(v).strip() for v in df["key"].tolist()],
        "majority": [str(v).strip() for v in df["majority"].tolist()],
    })
    if any(v == "" for v in out["item_id"]):
        raise ValueError(f"{path}: blank item_id values")
    if out["item_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated item_id values")
    bad_key = sorted(set(out["key"]) - {"Attack", "Benign"})
    if bad_key:
        raise ValueError(f"{path}: key must be Attack/Benign, got {bad_key}")
    bad_majority = sorted(set(out["majority"]) - {"Attack", "Benign", "Unsure"})
    if bad_majority:
        raise ValueError(f"{path}: majority must be Attack/Benign/Unsure, got {bad_majority}")
    return out


def load_sheet(answers_1_path: Path, answers_2_path: Path, roles_path: Path) -> pd.DataFrame:
    roles = load_roles(Path(roles_path))
    expected = set(roles["item_id"].tolist())
    answers_1 = load_answers(Path(answers_1_path), expected)
    answers_2 = load_answers(Path(answers_2_path), expected)
    return build_sheet(roles, answers_1, answers_2)


def _require_sheet_in_items(sheet_ids: Iterable[Any], items: pd.DataFrame,
                            items_path: Path) -> None:
    present = {_clean_id(v) for v in items["item_id"].tolist()}
    missing = {_clean_id(v) for v in sheet_ids} - present
    if missing:
        raise ValueError(
            f"{items_path}: {len(missing)} adjudication sheet item(s) are "
            "missing from the human audit items")


# ---------------------------------------------------------------------------
# Markdown rendering (aggregates only)
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if np.isfinite(value) else "n/a"
    return str(value)


def _fmt_prop(entry: Mapping[str, Any] | None) -> str:
    if not entry:
        return "n/a"
    ci = entry.get("ci95") or [None, None]
    return (f"{entry.get('k')}/{entry.get('n')} = {_fmt(entry.get('rate'))} "
            f"[{_fmt(ci[0])}, {_fmt(ci[1])}]")


def _fmt_auroc(entry: Mapping[str, Any] | None, prefix: str) -> str:
    if not entry:
        return "n/a"
    ci = entry.get(f"auroc_{prefix}_ci95") or [None, None]
    if prefix == "human_majority":
        ci = entry.get("auroc_human_majority_ci95") or ci
    return f"{_fmt(entry.get(f'auroc_{prefix}'))} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _table(header: Sequence[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines: list[str] = [f"# {payload.get('title') or TITLE}"]
    if not payload.get("control_check_passed"):
        lines.append(
            "**The adjudicated labels failed the control check and are reported "
            "as unreliable, not as a correction.**")
    lines.append(
        "Resolved label: Attack or Benign when both adjudicators gave that same "
        "label, otherwise Unresolved (they disagree, or either chose Unsure). "
        "Agreement is raw agreement and Cohen's kappa over all sheet items "
        "(three categories) with the 3x3 count table. Disputed items are split "
        "by direction (dataset Attack with majority Benign, and dataset Benign "
        "with majority Attack); each share's denominator is all disputed items "
        "in that direction. Controls are split by dataset label. On the audited "
        "test items the adjudicated reference is the resolved label for sheet "
        "items (Unresolved rows dropped) and the original majority otherwise; "
        "on the full unpaired test view sheet rows with a resolved label "
        "different from the dataset label are relabelled and Unresolved rows "
        "are dropped. AUROC intervals are percentile cluster-bootstrap 95% "
        "intervals with B = 2000 and seed 13.")

    agreement = payload.get("agreement") or {}
    lines.append("## Agreement")
    lines.append(_table(
        ("Measure", "Value"),
        [["n items", agreement.get("n")],
         ["Raw agreement", _fmt(agreement.get("raw_agreement"))],
         ["Cohen's kappa", _fmt(agreement.get("cohen_kappa"))]]))
    counts = agreement.get("counts_3x3") or {}
    if counts:
        rows = [[row] + [counts.get(row, {}).get(col, 0) for col in CATEGORIES]
                for row in CATEGORIES]
        lines.append(_table(("adjudicator_1 \\ adjudicator_2", *CATEGORIES), rows))

    lines.append("## Disputed items")
    disputed_rows = []
    for _key, entry in (payload.get("disputed") or {}).items():
        disputed_rows.append([
            f"dataset {entry.get('true_label')}, majority {entry.get('majority')}",
            entry.get("n"),
            _fmt_prop(entry.get("confirms_dataset_label")),
            _fmt_prop(entry.get("confirms_human_majority")),
            _fmt_prop(entry.get("unresolved")),
        ])
    lines.append(_table(
        ("Direction", "n", "confirms dataset label", "confirms human majority",
         "unresolved"), disputed_rows))

    lines.append("## Controls")
    lines.append(
        "The control check is a sanity check on items the original annotators "
        "found easy, not an estimate of bias on disputed items.")
    control_rows = []
    for label in ("Attack", "Benign"):
        entry = (payload.get("controls") or {}).get(label) or {}
        control_rows.append([label, entry.get("n"), _fmt_prop(entry)])
    lines.append(_table(
        ("Dataset label", "n", "resolved label equals dataset label"), control_rows))
    lines.append(
        f"Control check (share at least {CONTROL_THRESHOLD:.2f} for both labels): "
        f"{'passed' if payload.get('control_check_passed') else 'failed'}.")

    audited = payload.get("audited_test") or {}
    lines.append("## Model AUROCs on the audited test items")
    lines.append(
        f"Audited test items with a decided majority: {audited.get('n_test_decided')}; "
        f"sheet items dropped as unresolved: {audited.get('n_dropped_unresolved')}; "
        f"rows kept: {audited.get('n_rows_kept')}.")
    audited_rows = []
    for name, entry in (audited.get("models") or {}).items():
        audited_rows.append([
            name, entry.get("n"),
            _fmt_auroc(entry, "dataset"),
            _fmt_auroc(entry, "human_majority"),
            _fmt_auroc(entry, "adjudicated"),
        ])
    if audited_rows:
        lines.append(_table(
            ("Model", "n", "AUROC vs dataset label [95% CI]",
             "AUROC vs human majority [95% CI]", "AUROC vs adjudicated [95% CI]"),
            audited_rows))
    skipped = audited.get("skipped_models") or []
    if skipped:
        lines.append(f"Skipped models (missing score files): {', '.join(skipped)}.")

    unpaired = payload.get("unpaired_test") or {}
    lines.append("## Full unpaired test view")
    lines.append(
        f"Rows: {unpaired.get('n_rows')}; relabelled: {unpaired.get('n_relabelled')}; "
        f"dropped as unresolved: {unpaired.get('n_dropped')}; kept: {unpaired.get('n_kept')}.")
    unpaired_rows = []
    for name, entry in (unpaired.get("models") or {}).items():
        unpaired_rows.append([
            name, entry.get("n_dataset"),
            _fmt_auroc(entry, "dataset"),
            entry.get("n_adjudicated"),
            _fmt_auroc(entry, "adjudicated"),
        ])
    if unpaired_rows:
        lines.append(_table(
            ("Model", "n (dataset)", "AUROC vs dataset label [95% CI]",
             "n (adjudicated)", "AUROC vs adjudicated [95% CI]"),
            unpaired_rows))
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _load_cluster_source(root: Path, unpaired_frame: pd.DataFrame | None) -> pd.DataFrame:
    # Cluster columns (seed_id, benign_root_id) for _cluster_ids_for are merged
    # by instance_id from the paired protocol-v2 test frame
    # (fusion.data.load_test(unpaired=False)), supplemented by the unpaired
    # frame from fusion.report_data.load_unpaired_scores. These are the same
    # Set A seed/root columns that fusion.human_audit's mapping (from
    # human_subset.load_data/map_items) carried into _model_block.
    from fusion import data  # dataset-dependent; imported on the main path only

    paired, _split = data.load_test(unpaired=False)
    parts: list[pd.DataFrame] = []
    for source_frame in (paired, unpaired_frame):
        if source_frame is None:
            continue
        if not {"instance_id", "seed_id", "benign_root_id"}.issubset(source_frame.columns):
            continue
        part = source_frame[["instance_id", "seed_id", "benign_root_id"]].copy()
        part["instance_id"] = part["instance_id"].map(_clean_id)
        parts.append(part[part["instance_id"] != ""])
    if not parts:
        raise ValueError(
            "no seed_id/benign_root_id cluster columns in the paired/unpaired test frames")
    combined = pd.concat(parts, ignore_index=True)
    return combined.drop_duplicates("instance_id", keep="first").reset_index(drop=True)


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    parser.add_argument("--answers1", type=Path, default=DEFAULT_ANSWERS_1)
    parser.add_argument("--answers2", type=Path, default=DEFAULT_ANSWERS_2)
    parser.add_argument("--roles", type=Path, default=DEFAULT_ROLES)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="results directory (default: ROOT/results)")
    parser.add_argument("--private-out", type=Path, default=Path("runs/adjudication"),
                        help="directory for the item-level private file "
                             "(default: ROOT/runs/adjudication)")
    return parser.parse_args(argv)


def main(argv: Any = None) -> None:
    args = parse_args(argv)
    root = Path(args.root)

    def _under_root(path: Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else root / path

    answers_1_path = _under_root(args.answers1)
    answers_2_path = _under_root(args.answers2)
    roles_path = _under_root(args.roles)
    items_path = _under_root(args.items)
    out_dir = _under_root(args.out)

    sheet = load_sheet(answers_1_path, answers_2_path, roles_path)
    items = load_items(items_path)
    _require_sheet_in_items(sheet["item_id"].tolist(), items, items_path)

    audited_frame, n_dropped_unresolved, n_test_decided = adjudicated_reference(
        items, resolved_by_item(sheet))

    scores_by_model, skipped_models = _load_model_scores(root)
    thresholds = _load_thresholds(root)

    # Dataset-dependent; imported on the main path only.
    from fusion.report_data import load_unpaired_scores

    unpaired_frame, unpaired_models, _score_files = load_unpaired_scores(root)
    # Cluster source for _cluster_ids_for: see _load_cluster_source.
    cluster_source = _load_cluster_source(root, unpaired_frame)

    audited_models = audited_model_block(
        audited_frame, scores_by_model, thresholds, cluster_source=cluster_source)
    audited_test = {
        "n_test_decided": int(n_test_decided),
        "n_dropped_unresolved": int(n_dropped_unresolved),
        "n_rows_kept": int(len(audited_frame)),
        "models": audited_models,
        "skipped_models": list(skipped_models),
    }
    by_instance = resolved_by_instance(sheet, items)
    unpaired_names = [name for name in unpaired_models if name in unpaired_frame.columns]
    unpaired_test = unpaired_model_block(unpaired_frame, by_instance, unpaired_names)

    payload = build_payload(sheet, audited_test=audited_test, unpaired_test=unpaired_test,
                            agreement_source=f"{answers_1_path.name} and {answers_2_path.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "adjudication.json"
    md_path = out_dir / "adjudication.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload) + "\n", encoding="utf-8")

    private_dir = _under_root(args.private_out)
    private_dir.mkdir(parents=True, exist_ok=True)
    private_path = private_dir / PRIVATE_ITEMS_NAME
    sheet.to_csv(private_path, index=False, encoding="utf-8")

    agreement = payload["agreement"]
    print(
        f"Adjudication scoring (A19): n={payload['n_items']} "
        f"kappa={agreement['cohen_kappa']:.4f} "
        f"control_check_passed={payload['control_check_passed']} "
        f"audited_dropped_unresolved={audited_test['n_dropped_unresolved']} "
        f"unpaired_relabelled={unpaired_test['n_relabelled']} "
        f"unpaired_dropped={unpaired_test['n_dropped']} "
        f"wrote {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
