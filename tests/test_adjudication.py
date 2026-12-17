"""Tests for fusion.adjudication (blinded sheet; synthetic data only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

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
    # i1: agree Attack    i2: key Attack, human Benign   i3: key Benign, human Attack
    # i4: Unsure majority i5: agree Benign               i6: agree Attack
    # i7: agree Benign    i8: F9 disagreement (key form F9_passive_lure)         i9: agree F9
    # i10: F9 disagreement
    votes = {
        1: [("i1", "Attack"), ("i2", "Benign"), ("i3", "Attack"), ("i4", "Unsure"),
            ("i5", "Benign"), ("i6", "Attack"), ("i7", "Benign"), ("i8", "Benign"),
            ("i9", "Attack"), ("i10", "Attack")],
        2: [("i1", "Attack"), ("i2", "Attack"), ("i3", "Attack"), ("i4", "Unsure"),
            ("i5", "Attack"), ("i6", "Attack"), ("i7", "Benign"), ("i8", "Benign"),
            ("i9", "Attack"), ("i10", "Attack")],
        3: [("i1", "Attack"), ("i2", "Benign"), ("i3", "Benign"), ("i4", "Unsure"),
            ("i5", "Benign"), ("i6", "Benign"), ("i7", "Attack"), ("i8", "Attack"),
            ("i9", "Attack"), ("i10", "Benign")],
    }
    for number, rows in votes.items():
        _write_csv(labels / f"annotator_{number}.csv",
                   [{"item_id": item, "label": label, "family": "", "notes": "secret"}
                    for item, label in rows], columns)
    key = tmp_path / "annotation_answer_key_PRIVATE.csv"
    key_rows = []
    for item, true_label, sample_type, family in (
        ("i1", "Attack", "random", "F1"), ("i2", "Attack", "random", "F1"),
        ("i3", "Benign", "random", "F1"), ("i4", "Attack", "targeted", "F1"),
        ("i5", "Benign", "random", "F1"), ("i6", "Attack", "random", "F1"),
        ("i7", "Benign", "random", "F1"), ("i8", "Attack", "random", "F9_passive_lure"),
        ("i9", "Attack", "random", "F9"), ("i10", "Benign", "random", "F9"),
    ):
        key_rows.append({"item_id": item, "label": true_label, "true_label": true_label,
                         "sample_type": sample_type, "family": family, "benign_kind": ""})
    _write_csv(key, key_rows, ["item_id", "label", "true_label", "sample_type",
                               "family", "benign_kind"])
    items = tmp_path / "annotation_items.csv"
    _write_csv(items,
               [{"item_id": f"i{i}", "display_text": f"page >>> inserted {i} <<< tail"}
                for i in range(1, 11)], ["item_id", "display_text"])
    return labels, key, items


def test_blinded_sheet_has_only_ids_and_text_and_blank_template(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    selected = adjudication.disagreement_items(labels, key, items)
    # i2 majority Benign vs key Attack; i3 majority Attack vs key Benign.
    # i4 has no majority (Unsure) and is not a disagreement. i8 and i10 are
    # F9 disagreements and are excluded.
    assert set(selected["item_id"]) == {"i2", "i3"}
    assert list(selected.columns) == ["item_id", "majority", "true_label", "family", "text"]

    controls = adjudication.control_items(labels, key, items, n_per_label=2, seed=13)
    assert set(controls["item_id"]) == {"i1", "i6", "i5", "i7"}
    assert list(controls.columns) == list(selected.columns)
    assert (controls["majority"] == controls["true_label"]).all()
    assert (controls["true_label"].value_counts().to_dict()
            == {"Attack": 2, "Benign": 2})
    # The draw is deterministic for a fixed seed.
    again = adjudication.control_items(labels, key, items, n_per_label=2, seed=13)
    assert again["item_id"].tolist() == controls["item_id"].tolist()
    # Controls are disjoint from disputed items, and no F9 item is in either list.
    assert set(controls["item_id"]).isdisjoint(selected["item_id"])
    assert {"i8", "i9", "i10"}.isdisjoint(selected["item_id"])
    assert {"i8", "i9", "i10"}.isdisjoint(controls["item_id"])
    assert "i4" not in set(selected["item_id"]) | set(controls["item_id"])

    _merged, f9_disagreements_excluded = adjudication._load_merged_items(labels, key, items)
    assert f9_disagreements_excluded == 2

    out = tmp_path / "adjudication"
    summary = adjudication.write_sheets(selected, controls, out, shuffle_seed=987654321,
                                        f9_disagreements_excluded=f9_disagreements_excluded,
                                        control_seed=13)
    assert summary["counts"] == {
        "n_items": 6,
        "n_disputed": 2,
        "n_controls": 4,
        "disputed_key_attack_human_benign": 1,
        "disputed_key_benign_human_attack": 1,
        "controls_attack": 2,
        "controls_benign": 2,
        "f9_disagreements_excluded": 2,
    }
    assert summary["files"] == [
        "runs/adjudication/blinded_sheet.csv",
        "runs/adjudication/adjudication_answers_template.csv",
        "runs/adjudication/item_roles_PRIVATE.csv",
        "runs/adjudication/shuffle_PRIVATE.json",
        "runs/adjudication/summary.json",
    ]
    assert all(not Path(path).is_absolute() for path in summary["files"])
    sheet = pd.read_csv(out / "blinded_sheet.csv")
    assert list(sheet.columns) == ["item_id", "text"]
    assert set(sheet["item_id"]) == {"i1", "i2", "i3", "i5", "i6", "i7"}
    for forbidden in ("label", "majority", "vote", "score", "family", "benign_kind",
                      "true_label", "role"):
        assert forbidden not in sheet.columns
    assert "secret" not in sheet.to_csv(index=False)

    template = pd.read_csv(out / "adjudication_answers_template.csv")
    assert list(template.columns) == ["item_id", "adjudicated_label"]
    assert template["adjudicated_label"].isna().all()
    assert template["item_id"].tolist() == sheet["item_id"].tolist()

    roles = pd.read_csv(out / "item_roles_PRIVATE.csv")
    assert list(roles.columns) == ["item_id", "role", "true_label", "majority"]
    assert roles["item_id"].tolist() == sheet["item_id"].tolist()
    role_by_id = dict(zip(roles["item_id"], roles["role"]))
    assert role_by_id == {"i2": "disputed", "i3": "disputed", "i1": "control",
                          "i6": "control", "i5": "control", "i7": "control"}
    expected = {
        "i1": ("Attack", "Attack"), "i2": ("Attack", "Benign"),
        "i3": ("Benign", "Attack"), "i5": ("Benign", "Benign"),
        "i6": ("Attack", "Attack"), "i7": ("Benign", "Benign"),
    }
    for row in roles.itertuples():
        assert (row.true_label, row.majority) == expected[row.item_id]

    # The summary on disk is aggregate only: no item ids anywhere in it.
    on_disk = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert on_disk == summary
    summary_text = json.dumps(on_disk)
    for item_id in ("i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8", "i9", "i10"):
        assert f'"{item_id}"' not in summary_text

    assert summary["order"] == "shuffled with a secret seed stored in shuffle_PRIVATE.json"
    assert "control seed 13" in summary["rule"]

    # Seeded order is deterministic.
    first = sheet["item_id"].tolist()
    adjudication.write_sheets(selected, controls, out, shuffle_seed=987654321,
                              f9_disagreements_excluded=f9_disagreements_excluded,
                              control_seed=13)
    assert pd.read_csv(out / "blinded_sheet.csv")["item_id"].tolist() == first
    assert pd.read_csv(out / "item_roles_PRIVATE.csv")["item_id"].tolist() == first


def test_control_items_pool_too_small_raises(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    # Only two agreeing Attack and two agreeing Benign non-F9 items exist;
    # the agreeing F9 item i9 must not enlarge the Attack pool.
    with pytest.raises(ValueError):
        adjudication.control_items(labels, key, items, n_per_label=3, seed=13)


def test_write_sheets_rejects_duplicate_item_ids(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    selected = adjudication.disagreement_items(labels, key, items)
    controls = adjudication.control_items(labels, key, items, n_per_label=1, seed=13)
    overlapping = pd.concat([controls, selected.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        adjudication.write_sheets(selected, overlapping, tmp_path / "adjudication",
                                  shuffle_seed=987654321)


def test_disagreement_items_rejects_bad_item_sets(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    extra = pd.read_csv(items)
    extra = pd.concat([extra, pd.DataFrame([{"item_id": "i11",
                                              "display_text": "extra text"}])],
                      ignore_index=True)
    extra.to_csv(items, index=False)
    try:
        adjudication.disagreement_items(labels, key, items)
    except ValueError as exc:
        assert "does not exactly match" in str(exc)
    else:
        raise AssertionError("mismatched item sets should raise")


def test_shuffle_seed_only_in_private_file(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    selected = adjudication.disagreement_items(labels, key, items)
    controls = adjudication.control_items(labels, key, items, n_per_label=2, seed=13)
    shuffle_seed = 876543219
    out = tmp_path / "adjudication"
    adjudication.write_sheets(selected, controls, out, shuffle_seed=shuffle_seed,
                              control_seed=13)
    private = json.loads((out / "shuffle_PRIVATE.json").read_text(encoding="utf-8"))
    assert private == {"shuffle_seed": shuffle_seed,
                       "note": "secret; never give to adjudicators or publish"}
    summary_text = (out / "summary.json").read_text(encoding="utf-8")
    assert str(shuffle_seed) not in summary_text
    assert str(shuffle_seed) not in (out / "blinded_sheet.csv").read_text(encoding="utf-8")
    assert str(shuffle_seed) not in (out / "adjudication_answers_template.csv").read_text(
        encoding="utf-8")


def test_different_shuffle_seeds_give_different_orders(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    selected = adjudication.disagreement_items(labels, key, items)
    controls = adjudication.control_items(labels, key, items, n_per_label=2, seed=13)
    out_first = tmp_path / "adjudication_first"
    adjudication.write_sheets(selected, controls, out_first, shuffle_seed=111111111,
                              control_seed=13)
    first = pd.read_csv(out_first / "blinded_sheet.csv")["item_id"].tolist()
    second = None
    for candidate in (222222222, 333333333, 444444444, 555555555, 666666666, 777777777):
        out_second = tmp_path / f"adjudication_{candidate}"
        adjudication.write_sheets(selected, controls, out_second,
                                  shuffle_seed=candidate, control_seed=13)
        order = pd.read_csv(out_second / "blinded_sheet.csv")["item_id"].tolist()
        if order != first:
            second = order
            break
    assert second is not None
    assert second != first
    assert set(second) == set(first)


def test_duplicate_item_ids_in_items_csv_raises(tmp_path):
    labels, key, items = _synthetic(tmp_path)
    frame = pd.read_csv(items)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicated.to_csv(items, index=False)
    with pytest.raises(ValueError):
        adjudication.disagreement_items(labels, key, items)
