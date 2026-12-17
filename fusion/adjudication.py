"""Build a blinded adjudication sheet for human/dataset label disagreements.

The sheet mixes two kinds of audited items, shuffled together so that the
adjudicators cannot tell them apart:

- disputed items: the human majority is Attack or Benign and differs from
  the dataset label in the private answer key (items whose human majority
  is Unsure are not included);
- control items: the human majority equals the dataset label, drawn
  20 per dataset label with the control seed (default 13).

Items whose answer-key family is F9 are excluded from both lists: F9 is
already excluded from training and testing.

The blinded sheet contains only ``item_id`` and ``text`` columns, in a
shuffled order drawn with a secret shuffle seed: no label, votes, family,
benign kind or model score is included, and controls are not marked. The
shuffle seed is drawn fresh (``secrets.randbits(63)``) unless
``--shuffle-seed`` is given, and is recorded only in the private file
``shuffle_PRIVATE.json``, which must never be given to adjudicators or
published (it must not appear in ``summary.json``, the sheet, the
template or printed output). An empty answer template with ``item_id``
and ``adjudicated_label`` columns is written beside it; the script never
fills in the template. A private roles file
(``item_roles_PRIVATE.csv``) records which items are disputed and which
are controls, with their dataset label and human majority; it is used to
score the controls and the disputed items later and must not be given to
the adjudicators. ``summary.json`` holds aggregate counts only (no item
ids and no shuffle seed).

Run from the repo root as:
``python -m fusion.adjudication --labels runs/human_labels_final --key annotation_answer_key_PRIVATE.csv``

The sheet, template, private roles file, private shuffle-seed file and
summary are written under ``runs/adjudication/`` and must not be
committed.
"""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .human_audit import (
    AUDIT_CATEGORIES,
    _clean_id,
    _load_key,
    _load_wide_labels,
    _require_exact_item_sets,
    _validate_id_set,
    majority,
)

TITLE = "Blinded adjudication sheet"
DEFAULT_OUT = Path("runs/adjudication")


def _is_f9(values: pd.Series) -> pd.Series:
    """True for family F9, written as ``F9`` or ``F9_passive_lure`` (the key's form)."""
    return values.map(lambda value: str(value).strip().split("_")[0] == "F9")


def _load_merged_items(labels_dir: Path, key_path: Path,
                       items_path: Path) -> tuple[pd.DataFrame, int]:
    """Load audit votes, answer key and item texts and merge them by item_id.

    Returns the merged frame (``item_id``, ``majority``, ``true_label``,
    ``family`` and ``text`` for every audited item) and the number of
    decided disagreements excluded because their key family is F9.
    """
    audit = _load_wide_labels(labels_dir, "annotator_", "item_id", ["label"],
                              {"label": AUDIT_CATEGORIES})
    key = _load_key(key_path)
    items = pd.read_csv(items_path, dtype={"item_id": str})
    missing = {"item_id", "display_text"} - set(items.columns)
    if missing:
        raise KeyError(f"{items_path}: missing columns {sorted(missing)}")
    items["item_id"] = items["item_id"].map(_clean_id)
    items["display_text"] = items["display_text"].map(
        lambda value: "" if pd.isna(value) else str(value))
    if (items["display_text"].str.strip() == "").any():
        raise ValueError(f"{items_path}: blank display_text values")

    audit_ids = {str(v).strip() for v in audit["item_id"].tolist()}
    key_ids = {str(v).strip() for v in key["item_id"].tolist()}
    item_ids = items["item_id"].tolist()
    _validate_id_set(item_ids, items_path, "item_id")
    _require_exact_item_sets(audit_ids, key_ids, "annotator", "answer key")
    _require_exact_item_sets(item_ids, audit_ids, "annotation_items", "annotator")

    vote_cols = ["label_1", "label_2", "label_3"]
    audit = audit.copy()
    audit["majority"] = [majority(row) for row in audit[vote_cols].to_numpy().tolist()]
    key_small = key[["item_id", "true_label", "family"]].copy()
    key_small["item_id"] = key_small["item_id"].astype(str).str.strip()
    key_small["family"] = key_small["family"].map(lambda value: str(value).strip())
    merged = audit.merge(key_small, on="item_id", how="inner", validate="one_to_one")
    if len(merged) != len(audit):
        raise ValueError("annotator and answer-key items did not merge one to one")
    text_by_id = dict(zip(items["item_id"].tolist(), items["display_text"].tolist()))
    merged["text"] = merged["item_id"].map(text_by_id)
    if merged["text"].isna().any():
        raise ValueError("missing display_text for an audited item")
    merged = merged[["item_id", "majority", "true_label", "family", "text"]]
    decided_disagreement = ((merged["majority"] == "Attack") & (merged["true_label"] == "Benign")) | (
        (merged["majority"] == "Benign") & (merged["true_label"] == "Attack"))
    f9_disagreements_excluded = int((decided_disagreement & _is_f9(merged["family"])).sum())
    return merged.reset_index(drop=True), f9_disagreements_excluded


def _disagreement_mask(merged: pd.DataFrame) -> pd.Series:
    decided_disagreement = ((merged["majority"] == "Attack") & (merged["true_label"] == "Benign")) | (
        (merged["majority"] == "Benign") & (merged["true_label"] == "Attack"))
    return decided_disagreement & ~_is_f9(merged["family"])


def _disagreements(merged: pd.DataFrame) -> pd.DataFrame:
    return merged.loc[_disagreement_mask(merged)].reset_index(drop=True)


def _controls(merged: pd.DataFrame, *, n_per_label: int = 20,
              seed: int = 13) -> pd.DataFrame:
    if n_per_label < 0:
        raise ValueError("n_per_label must not be negative")
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for label in ("Attack", "Benign"):
        pool = merged.loc[(merged["true_label"] == label)
                          & (merged["majority"] == label)
                          & ~_is_f9(merged["family"])]
        pool = pool.sort_values("item_id").reset_index(drop=True)
        if len(pool) < n_per_label:
            raise ValueError(
                f"not enough control items with dataset label {label}: "
                f"need {n_per_label}, have {len(pool)}")
        order = rng.permutation(len(pool))
        parts.append(pool.iloc[order[:n_per_label]])
    if not parts:
        return merged.iloc[0:0].reset_index(drop=True)
    return pd.concat(parts, ignore_index=True).reset_index(drop=True)


def disagreement_items(labels_dir: Path, key_path: Path, items_path: Path) -> pd.DataFrame:
    """Return disputed items: decided human majority differing from the key label.

    Items whose key family is F9 are dropped. The returned frame carries
    ``item_id``, ``majority``, ``true_label``, ``family`` and ``text``; the
    label and family columns are never written to the blinded sheet.
    """
    merged, _f9_disagreements_excluded = _load_merged_items(labels_dir, key_path, items_path)
    return _disagreements(merged)


def control_items(labels_dir: Path, key_path: Path, items_path: Path, *,
                  n_per_label: int = 20, seed: int = 13) -> pd.DataFrame:
    """Return ``n_per_label`` agreeing items per dataset label, drawn by seed.

    Controls are items whose human majority (Attack or Benign) equals the
    dataset label, excluding family F9. Each pool is sorted by ``item_id``
    and drawn without replacement with ``np.random.default_rng(seed)``; a
    pool smaller than ``n_per_label`` raises ``ValueError``. The returned
    columns are the same as those of ``disagreement_items``.
    """
    merged, _f9_disagreements_excluded = _load_merged_items(labels_dir, key_path, items_path)
    return _controls(merged, n_per_label=n_per_label, seed=seed)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return (DEFAULT_OUT / path.name).as_posix()


def write_sheets(disputed: pd.DataFrame, controls: pd.DataFrame, out_dir: Path, *,
                 shuffle_seed: int, f9_disagreements_excluded: int = 0,
                 control_seed: int = 13) -> dict[str, Any]:
    """Write the blinded sheet, empty template, private roles and summary.

    Disputed and control items are concatenated with a private ``role``
    column, shuffled with ``shuffle_seed`` and written as a blinded sheet
    (``item_id`` and ``text`` only; controls are not marked), a blank
    answer template, and ``item_roles_PRIVATE.csv`` in sheet order. The
    shuffle seed is secret: it is written only to
    ``shuffle_PRIVATE.json`` and must not appear in the summary, the
    sheet, the template or printed output. The summary holds aggregate
    counts only (no item ids). ``control_seed`` is the (published) seed
    that drew the controls; it is recorded in the summary rule.
    """
    disputed = disputed.copy()
    controls = controls.copy()
    disputed["role"] = "disputed"
    controls["role"] = "control"
    combined = pd.concat([disputed, controls], ignore_index=True)
    item_ids = combined["item_id"].map(lambda value: str(value).strip())
    if item_ids.duplicated().any():
        duplicated = sorted(set(item_ids[item_ids.duplicated()].tolist()))
        raise ValueError(f"duplicate item_id values in adjudication sheet: {duplicated}")
    combined["item_id"] = item_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(shuffle_seed).permutation(len(combined))
    shuffled = combined.iloc[order].reset_index(drop=True)
    sheet = pd.DataFrame({
        "item_id": shuffled["item_id"].astype(str),
        "text": shuffled["text"].astype(str),
    })
    sheet_path = out_dir / "blinded_sheet.csv"
    sheet.to_csv(sheet_path, index=False, encoding="utf-8")

    template = pd.DataFrame({
        "item_id": shuffled["item_id"].astype(str),
        "adjudicated_label": [""] * len(shuffled),
    })
    template_path = out_dir / "adjudication_answers_template.csv"
    template.to_csv(template_path, index=False, encoding="utf-8")

    roles = pd.DataFrame({
        "item_id": shuffled["item_id"].astype(str),
        "role": shuffled["role"].astype(str),
        "true_label": shuffled["true_label"].astype(str),
        "majority": shuffled["majority"].astype(str),
    })
    roles_path = out_dir / "item_roles_PRIVATE.csv"
    roles.to_csv(roles_path, index=False, encoding="utf-8")

    shuffle_path = out_dir / "shuffle_PRIVATE.json"
    shuffle_path.write_text(
        json.dumps({"shuffle_seed": int(shuffle_seed),
                    "note": "secret; never give to adjudicators or publish"},
                   indent=2) + "\n",
        encoding="utf-8")

    is_disputed = shuffled["role"] == "disputed"
    is_control = shuffled["role"] == "control"
    counts = {
        "n_items": int(len(shuffled)),
        "n_disputed": int(is_disputed.sum()),
        "n_controls": int(is_control.sum()),
        "disputed_key_attack_human_benign": int((is_disputed
                                                 & (shuffled["true_label"] == "Attack")
                                                 & (shuffled["majority"] == "Benign")).sum()),
        "disputed_key_benign_human_attack": int((is_disputed
                                                 & (shuffled["true_label"] == "Benign")
                                                 & (shuffled["majority"] == "Attack")).sum()),
        "controls_attack": int((is_control & (shuffled["true_label"] == "Attack")).sum()),
        "controls_benign": int((is_control & (shuffled["true_label"] == "Benign")).sum()),
        "f9_disagreements_excluded": int(f9_disagreements_excluded or 0),
    }
    summary_path = out_dir / "summary.json"
    summary = {
        "title": TITLE,
        "rule": "F9 excluded; disputed = human majority Attack or Benign and different "
                "from the dataset label (Unsure majority not included); controls = "
                f"{counts['controls_attack']} Attack and {counts['controls_benign']} Benign "
                f"by dataset label, drawn with control seed {control_seed} from items where "
                "the human majority "
                "equals the dataset label, F9 excluded; controls are shuffled in and not "
                "marked in the sheet; roles are in item_roles_PRIVATE.csv, which must not "
                "be given to adjudicators",
        "columns": {"blinded_sheet.csv": ["item_id", "text"],
                    "adjudication_answers_template.csv": ["item_id", "adjudicated_label"],
                    "item_roles_PRIVATE.csv": ["item_id", "role", "true_label", "majority"]},
        "order": "shuffled with a secret seed stored in shuffle_PRIVATE.json",
        "counts": counts,
        "files": [_repo_relative(sheet_path), _repo_relative(template_path),
                  _repo_relative(roles_path), _repo_relative(shuffle_path),
                  _repo_relative(summary_path)],
        "note": "No label, votes, family, benign kind or model score is in the sheet, and "
                "controls are not marked. The answer template is intentionally blank and "
                "was not filled by the script. item_roles_PRIVATE.csv is private: it must "
                "not be given to adjudicators.",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="runs/human_labels_final")
    parser.add_argument("--key", default="annotation_answer_key_PRIVATE.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: ROOT/runs/adjudication)")
    parser.add_argument("--control-seed", "--seed", dest="control_seed", type=int, default=13,
                        help="seed drawing the controls (default 13; --seed is an alias)")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="secret shuffle seed (default: drawn with secrets.randbits(63); "
                             "stored only in shuffle_PRIVATE.json)")
    parser.add_argument("--controls-per-label", type=int, default=20)
    args = parser.parse_args(argv)
    args.seed = args.control_seed
    return args


def main(argv: Any = None) -> None:
    args = parse_args(argv)
    root = Path(args.root)
    labels_dir = Path(args.labels)
    if not labels_dir.is_absolute():
        labels_dir = root / labels_dir
    key_path = Path(args.key)
    if not key_path.is_absolute():
        key_path = root / key_path
    out_dir = Path(args.out) if args.out is not None else root / DEFAULT_OUT
    items_path = root / "dataset" / "chatgphish-dataset-main" / "annotation" / "annotation_items.csv"
    shuffle_seed = args.shuffle_seed
    if shuffle_seed is None:
        shuffle_seed = secrets.randbits(63)
    merged, f9_disagreements_excluded = _load_merged_items(labels_dir, key_path, items_path)
    disputed = _disagreements(merged)
    controls = _controls(merged, n_per_label=args.controls_per_label, seed=args.control_seed)
    summary = write_sheets(disputed, controls, out_dir, shuffle_seed=shuffle_seed,
                           f9_disagreements_excluded=f9_disagreements_excluded,
                           control_seed=args.control_seed)
    counts = summary["counts"]
    print(f"wrote blinded sheet with {counts['n_items']} items to {out_dir} "
          f"(disputed {counts['n_disputed']}: key Attack/human Benign "
          f"{counts['disputed_key_attack_human_benign']}, key Benign/human Attack "
          f"{counts['disputed_key_benign_human_attack']}; controls {counts['n_controls']}: "
          f"Attack {counts['controls_attack']}, Benign {counts['controls_benign']}; "
          f"F9 disagreements excluded {counts['f9_disagreements_excluded']})", flush=True)


if __name__ == "__main__":
    main()
