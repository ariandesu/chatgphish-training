"""Build a blinded adjudication sheet for human/dataset label disagreements.

The sheet lists every audited item whose human majority is Attack or Benign and
disagrees with the dataset label in the private answer key. It contains only
``item_id`` and ``text`` columns, in a seeded shuffled order: no label, votes,
family, benign kind or model score is included. An empty answer template with
``item_id`` and ``adjudicated_label`` columns is written beside it. The script
never fills in the template.

Run from the repo root as:
``python -m fusion.adjudication --labels runs/human_labels_final --key annotation_answer_key_PRIVATE.csv``

The sheet and template are written under ``runs/adjudication/`` and must not be
committed.
"""
from __future__ import annotations

import argparse
import json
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
    majority,
)

TITLE = "Blinded adjudication sheet"
DEFAULT_OUT = Path("runs/adjudication")


def disagreement_items(labels_dir: Path, key_path: Path, items_path: Path) -> pd.DataFrame:
    """Return item_id, display_text and majority for each decided disagreement."""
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
    _require_exact_item_sets(audit_ids, key_ids, "annotator", "answer key")
    _require_exact_item_sets(item_ids, audit_ids, "annotation_items", "annotator")

    vote_cols = ["label_1", "label_2", "label_3"]
    audit = audit.copy()
    audit["majority"] = [majority(row) for row in audit[vote_cols].to_numpy().tolist()]
    key_small = key[["item_id", "true_label"]].copy()
    key_small["item_id"] = key_small["item_id"].astype(str).str.strip()
    merged = audit.merge(key_small, on="item_id", how="inner", validate="one_to_one")
    if len(merged) != len(audit):
        raise ValueError("annotator and answer-key items did not merge one to one")
    decided_disagreement = ((merged["majority"] == "Attack") & (merged["true_label"] == "Benign")) | (
        (merged["majority"] == "Benign") & (merged["true_label"] == "Attack"))
    selected = merged.loc[decided_disagreement, ["item_id", "majority", "true_label"]].copy()
    text_by_id = dict(zip(items["item_id"].tolist(), items["display_text"].tolist()))
    selected["text"] = selected["item_id"].map(text_by_id)
    if selected["text"].isna().any():
        raise ValueError("missing display_text for a disagreement item")
    return selected.reset_index(drop=True)


def write_sheets(selected: pd.DataFrame, out_dir: Path, *, seed: int = 13) -> dict[str, Any]:
    """Write the blinded sheet, empty answer template and aggregate summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(seed).permutation(len(selected))
    shuffled = selected.iloc[order].reset_index(drop=True)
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

    counts = {
        "n_items": int(len(shuffled)),
        "key_attack_human_benign": int(((shuffled["true_label"] == "Attack")
                                        & (shuffled["majority"] == "Benign")).sum()),
        "key_benign_human_attack": int(((shuffled["true_label"] == "Benign")
                                        & (shuffled["majority"] == "Attack")).sum()),
    }
    summary = {
        "title": TITLE,
        "rule": "human majority Attack or Benign and different from the dataset label; "
                "human-majority Unsure items are not included",
        "columns": {"blinded_sheet.csv": ["item_id", "text"],
                    "adjudication_answers_template.csv": ["item_id", "adjudicated_label"]},
        "order": f"seeded shuffle (seed {seed})",
        "counts": counts,
        "files": [str(sheet_path), str(template_path)],
        "note": "No label, votes, family, benign kind or model score is in the sheet. "
                "The answer template is intentionally blank and was not filled by the script.",
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="runs/human_labels_final")
    parser.add_argument("--key", default="annotation_answer_key_PRIVATE.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: ROOT/runs/adjudication)")
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args(argv)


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
    selected = disagreement_items(labels_dir, key_path, items_path)
    summary = write_sheets(selected, out_dir, seed=args.seed)
    counts = summary["counts"]
    print(f"wrote blinded sheet with {counts['n_items']} disagreement items to {out_dir} "
          f"(key Attack/human Benign {counts['key_attack_human_benign']}, "
          f"key Benign/human Attack {counts['key_benign_human_attack']})", flush=True)


if __name__ == "__main__":
    main()
