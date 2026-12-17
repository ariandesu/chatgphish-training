"""Tests for fusion.adjudication_score (synthetic data only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import adjudication_score  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _sheet(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Sheet from (role, true_label, majority, resolved) rows."""
    frame = pd.DataFrame(rows, columns=["role", "true_label", "majority", "resolved"])
    frame.insert(0, "item_id", [f"item-{i}" for i in range(len(rows))])
    frame["label_1"] = frame["resolved"].where(frame["resolved"] != "Unresolved", "Attack")
    frame["label_2"] = frame["label_1"].where(frame["resolved"] != "Unresolved", "Benign")
    return frame[["item_id", "role", "true_label", "majority",
                  "label_1", "label_2", "resolved"]]


def test_resolved_label_rule():
    score = adjudication_score.resolved_label
    assert score("Attack", "Attack") == "Attack"
    assert score("Benign", "Benign") == "Benign"
    assert score(" Attack ", "Attack") == "Attack"
    # Disagreement and any Unsure are unresolved, including both Unsure.
    assert score("Attack", "Benign") == "Unresolved"
    assert score("Benign", "Attack") == "Unresolved"
    assert score("Attack", "Unsure") == "Unresolved"
    assert score("Unsure", "Benign") == "Unresolved"
    assert score("Unsure", "Unsure") == "Unresolved"


def test_agreement_block_counts_and_kappa():
    block = adjudication_score.agreement_block(
        ["Attack", "Benign", "Unsure", "Attack"],
        ["Attack", "Benign", "Attack", "Attack"])
    assert block["n"] == 4
    assert block["raw_agreement"] == pytest.approx(0.75)
    assert block["counts_3x3"]["Attack"] == {"Attack": 2, "Benign": 0, "Unsure": 0}
    assert block["counts_3x3"]["Unsure"]["Attack"] == 1
    assert block["cohen_kappa"] is not None


def test_validation_raises_and_extra_columns_allowed(tmp_path):
    roles_path = tmp_path / "item_roles_PRIVATE.csv"
    _write_csv(roles_path,
               [{"item_id": "i1", "role": "disputed", "true_label": "Attack",
                 "majority": "Benign"},
                {"item_id": "i2", "role": "control", "true_label": "Benign",
                 "majority": "Benign"}],
               ["item_id", "role", "true_label", "majority"])
    answers_2 = tmp_path / "answers_adjudicator_2.csv"
    _write_csv(answers_2,
               [{"item_id": "i1", "adjudicated_label": "Benign"},
                {"item_id": "i2", "adjudicated_label": "Benign"}],
               ["item_id", "adjudicated_label"])

    def check(rows: list[dict[str, str]], columns: list[str]) -> pd.DataFrame:
        path = tmp_path / "answers_adjudicator_1.csv"
        _write_csv(path, rows, columns)
        return adjudication_score.load_sheet(path, answers_2, roles_path)

    columns = ["item_id", "adjudicated_label", "notes"]
    # Extra columns are allowed and labels are stripped.
    sheet = check([{"item_id": "i1", "adjudicated_label": " Benign ", "notes": "x"},
                   {"item_id": "i2", "adjudicated_label": "Benign", "notes": "y"}], columns)
    assert sheet["resolved"].tolist() == ["Benign", "Benign"]

    bad_cases = [
        # blank label
        [{"item_id": "i1", "adjudicated_label": ""},
         {"item_id": "i2", "adjudicated_label": "Benign"}],
        # misspelled label
        [{"item_id": "i1", "adjudicated_label": "attack"},
         {"item_id": "i2", "adjudicated_label": "Benign"}],
        # duplicate id
        [{"item_id": "i1", "adjudicated_label": "Attack"},
         {"item_id": "i1", "adjudicated_label": "Attack"},
         {"item_id": "i2", "adjudicated_label": "Benign"}],
        # missing id
        [{"item_id": "i1", "adjudicated_label": "Attack"}],
        # extra id
        [{"item_id": "i1", "adjudicated_label": "Attack"},
         {"item_id": "i2", "adjudicated_label": "Benign"},
         {"item_id": "i3", "adjudicated_label": "Benign"}],
        # blank id
        [{"item_id": "", "adjudicated_label": "Attack"},
         {"item_id": "i2", "adjudicated_label": "Benign"}],
    ]
    answers_1_path = tmp_path / "answers_adjudicator_1.csv"
    for rows in bad_cases:
        full = [{"item_id": r["item_id"], "adjudicated_label": r["adjudicated_label"],
                 "notes": ""} for r in rows]
        _write_csv(answers_1_path, full, columns)
        with pytest.raises(ValueError) as excinfo:
            adjudication_score.load_sheet(answers_1_path, answers_2, roles_path)
        assert str(answers_1_path) in str(excinfo.value)


def test_disputed_direction_counts():
    sheet = _sheet([
        ("disputed", "Attack", "Benign", "Attack"),
        ("disputed", "Attack", "Benign", "Benign"),
        ("disputed", "Attack", "Benign", "Attack"),
        ("disputed", "Attack", "Benign", "Unresolved"),
        ("disputed", "Benign", "Attack", "Benign"),
        ("disputed", "Benign", "Attack", "Unresolved"),
        ("control", "Attack", "Attack", "Attack"),
    ])
    disputed = adjudication_score.disputed_block(sheet)
    attack = disputed["dataset_Attack_majority_Benign"]
    assert attack["n"] == 4
    assert attack["confirms_dataset_label"]["k"] == 2
    assert attack["confirms_dataset_label"]["rate"] == pytest.approx(0.5)
    assert attack["confirms_human_majority"]["k"] == 1
    assert attack["unresolved"]["k"] == 1
    assert len(attack["confirms_dataset_label"]["ci95"]) == 2
    benign = disputed["dataset_Benign_majority_Attack"]
    assert benign["n"] == 2
    assert benign["confirms_dataset_label"]["k"] == 1
    assert benign["confirms_human_majority"]["k"] == 0
    assert benign["unresolved"]["rate"] == pytest.approx(0.5)


def test_control_check_boundary_passing_and_failing():
    def controls(attack_ok: int, benign_ok: int) -> pd.DataFrame:
        rows = ([("control", "Attack", "Attack", "Attack")] * attack_ok
                + [("control", "Attack", "Attack", "Benign")] * (20 - attack_ok)
                + [("control", "Benign", "Benign", "Benign")] * benign_ok
                + [("control", "Benign", "Benign", "Attack")] * (20 - benign_ok))
        return _sheet(rows)

    passing = adjudication_score.controls_block(controls(16, 16))
    assert passing["by_dataset_label"]["Attack"]["rate"] == pytest.approx(0.8)
    assert passing["by_dataset_label"]["Benign"]["rate"] == pytest.approx(0.8)
    assert passing["control_check_passed"] is True

    failing = adjudication_score.controls_block(controls(15, 20))
    assert failing["by_dataset_label"]["Attack"]["k"] == 15
    assert failing["control_check_passed"] is False

    failing_benign = adjudication_score.controls_block(controls(20, 15))
    assert failing_benign["control_check_passed"] is False


def test_relabel_unpaired_counts():
    frame = pd.DataFrame({
        "instance_id": ["a", "b", "c", "d", "e"],
        "label": [1, 0, 1, 0, 1],
        "seed_id": ["s1", "", "s2", "", "s3"],
        "benign_root_id": ["", "r1", "", "r2", ""],
    })
    out, n_relabelled, n_dropped = adjudication_score.relabel_unpaired(
        frame, {"a": "Attack", "b": "Attack", "c": "Unresolved", "d": "Benign"})
    assert n_relabelled == 1
    assert n_dropped == 1
    assert out["instance_id"].tolist() == ["a", "b", "d", "e"]
    assert out["label"].tolist() == [1, 1, 0, 1]


def test_adjudicated_reference_drops_unresolved_sheet_items():
    items = pd.DataFrame([
        {"item_id": "sheet1", "instance_id": "x1", "split": "test",
         "key": "Benign", "majority": "Attack"},
        {"item_id": "sheet2", "instance_id": "x2", "split": "test",
         "key": "Attack", "majority": "Attack"},
        {"item_id": "off1", "instance_id": "x3", "split": "test",
         "key": "Benign", "majority": "Benign"},
        {"item_id": "val1", "instance_id": "x4", "split": "val",
         "key": "Attack", "majority": "Attack"},
        {"item_id": "unsure1", "instance_id": "x5", "split": "test",
         "key": "Attack", "majority": "Unsure"},
    ])
    frame, dropped, decided = adjudication_score.adjudicated_reference(
        items, {"sheet1": "Benign", "sheet2": "Unresolved"})
    assert decided == 3
    assert dropped == 1
    assert frame["item_id"].tolist() == ["sheet1", "off1"]
    # sheet1: dataset Benign (0), majority Attack (1), adjudicated Benign (0).
    assert frame.iloc[0][["dataset_label", "human_binary", "adjudicated_binary"]].tolist() == [0, 1, 0]
    # off-sheet item keeps its original majority as the adjudicated reference.
    assert frame.iloc[1][["dataset_label", "human_binary", "adjudicated_binary"]].tolist() == [0, 0, 0]


def test_payload_json_has_no_item_ids():
    ids = ["synthetic-secret-item-001", "synthetic-secret-item-002",
           "synthetic-secret-item-003", "synthetic-secret-item-004"]
    sheet = pd.DataFrame({
        "item_id": ids,
        "role": ["disputed", "disputed", "control", "control"],
        "true_label": ["Attack", "Benign", "Attack", "Benign"],
        "majority": ["Benign", "Attack", "Attack", "Benign"],
        "label_1": ["Attack", "Benign", "Attack", "Benign"],
        "label_2": ["Benign", "Attack", "Attack", "Unsure"],
    })
    sheet["resolved"] = [
        adjudication_score.resolved_label(a, b)
        for a, b in zip(sheet["label_1"], sheet["label_2"])
    ]
    payload = adjudication_score.build_payload(sheet)
    text = json.dumps(payload)
    markdown = adjudication_score.render_markdown(payload)
    for item_id in ids:
        assert item_id not in text
        assert item_id not in markdown
    assert payload["control_check_passed"] is False
    assert "**The adjudicated labels failed the control check" in markdown
