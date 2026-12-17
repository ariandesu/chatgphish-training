"""Tests for fusion.adjudication (blinded sheet; synthetic data only)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import adjudication  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _synthetic(tmp_path: Path) -> tuple[Path, Path, Path]:
    labels = tmp_path / "labels"
    columns = ["item_id", "label", "family", "notes"]
    votes = {
        1: [("i1", "Attack"), ("i2", "Benign"), ("i3", "Attack"), ("i4", "Unsure"),
            ("i5", "Benign")],
        2: [("i1", "Attack"), ("i2", "Attack"), ("i3", "Attack"), ("i4", "Unsure"),
            ("i5", "Attack")],
        3: [("i1", "Attack"), ("i2", "Benign"), ("i3", "Benign"), ("i4", "Unsure"),
            ("i5", "Benign")],
    }
    for number, rows in votes.items():
        _write_csv(labels / f"annotator_{number}.csv",
                   [{"item_id": item, "label": label, "family": "", "notes": "secret"}
                    for item, label in rows], columns)
    key = tmp_path / "annotation_answer_key_PRIVATE.csv"
    key_rows = []
    for item, true_label, sample_type in (
        ("i1", "Attack", "random"), ("i2", "Attack", "random"),
        ("i3", "Benign", "random"), ("i4", "Attack", "targeted"),
        ("i5", "Benign", "random"),
    ):
        key_rows.append({"item_id": item, "label": true_label, "true_label": true_label,
                         "sample_type": sample_type, "family": "F1", "benign_kind": ""})
    _write_csv(key, key_rows, ["item_id", "label", "true_label", "sample_type",
                               "family", "benign_kind"])
    items = tmp_path / "annotation_items.csv"
    _write_csv(items,
               [{"item_id": f"i{i}", "display_text": f"page >>> inserted {i} <<< tail"}
                for i in range(1, 6)], ["item_id", "display_text"])
    return labels, key, items


def test_blinded_sheet_has_only_ids_and_text_and_blank_template(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    selected = adjudication.disagreement_items(labels, key, items)
    # i2 majority Benign vs key Attack; i3 majority Attack vs key Benign.
    # i4 has no majority (Unsure) and is not a disagreement.
    assert set(selected["item_id"]) == {"i2", "i3"}

    out = tmp_path / "adjudication"
    summary = adjudication.write_sheets(selected, out, seed=13)
    assert summary["counts"] == {"n_items": 2, "key_attack_human_benign": 1,
                                 "key_benign_human_attack": 1}
    sheet = pd.read_csv(out / "blinded_sheet.csv")
    assert list(sheet.columns) == ["item_id", "text"]
    assert set(sheet["item_id"]) == {"i2", "i3"}
    for forbidden in ("label", "majority", "vote", "score", "family", "benign_kind",
                      "true_label"):
        assert forbidden not in sheet.columns
    assert "secret" not in sheet.to_csv(index=False)

    template = pd.read_csv(out / "adjudication_answers_template.csv")
    assert list(template.columns) == ["item_id", "adjudicated_label"]
    assert template["adjudicated_label"].isna().all()

    # Seeded order is deterministic.
    first = sheet["item_id"].tolist()
    adjudication.write_sheets(selected, out, seed=13)
    assert pd.read_csv(out / "blinded_sheet.csv")["item_id"].tolist() == first


def test_disagreement_items_rejects_bad_item_sets(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    extra = pd.read_csv(items)
    extra = pd.concat([extra, pd.DataFrame([{"item_id": "i6",
                                              "display_text": "extra text"}])],
                      ignore_index=True)
    extra.to_csv(items, index=False)
    try:
        adjudication.disagreement_items(labels, key, items)
    except ValueError as exc:
        assert "does not exactly match" in str(exc)
    else:
        raise AssertionError("mismatched item sets should raise")
