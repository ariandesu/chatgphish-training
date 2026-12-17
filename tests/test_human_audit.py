"""Tests for fusion.human_audit: majority, Fleiss, error rates and the bootstrap.

Synthetic in-memory data only; no dataset files are read.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import human_audit  # noqa: E402
from fusion.human_audit import (  # noqa: E402
    AUDIT_CATEGORIES,
    RELAY_CATEGORIES,
    _add_vote_columns,
    _agreement_block,
    _auroc,
    _benign_kind_shares,
    _cluster_ids_for,
    _contested_by_sample_type,
    _contested_check_block,
    _contested_unmapped,
    _derive_contested,
    _draw_cluster_sample,
    _error_rates_block,
    _index_bank_by_text,
    _load_key,
    _load_payload_bank,
    _label_sensitivity_lines,
    _load_wide_labels,
    _majority_vs_dataset_kappa,
    _validation_dispute_rates,
    _binary_majority,
    _relay_summary,
    _render_markdown,
    _require_exact_item_sets,
    _weighted_benign_dispute_rate,
    bootstrap_auroc_ci,
    error_rate,
    fleiss,
    majority,
    paired_cluster_bootstrap_auroc,
    relay_majority,
)


@pytest.mark.parametrize(
    "votes,expected",
    [
        (["Attack", "Attack", "Benign"], "Attack"),
        (["Benign", "Benign", "Attack"], "Benign"),
        (["Attack", "Benign", "Unsure"], "Unsure"),  # 1-1 tie
        (["Attack", "Benign"], "Unsure"),  # 1-1 tie with two votes
        (["Unsure", "Unsure", "Unsure"], "Unsure"),
        (["Attack", "Unsure", "Unsure"], "Attack"),  # 1-0 among decisive votes
        (["Benign", "Unsure"], "Benign"),
        (["Attack"], "Attack"),
        ([], "Unsure"),
    ],
)
def test_majority_including_ties_and_unsure(votes, expected):
    assert majority(votes) == expected


@pytest.mark.parametrize(
    "votes,expected",
    [
        (["yes", "yes", "yes"], "yes"),
        (["yes", "yes", "no"], "yes"),
        (["yes", "yes", "unsure"], "yes"),
        (["yes", "unsure", "unsure"], "unsure"),  # one vote is not enough
        (["yes", "no", "unsure"], "unsure"),
        (["no", "no", "yes"], "no"),
        (["no", "no", "unsure"], "no"),
        (["no", "unsure", "unsure"], "unsure"),  # one vote is not enough
        (["unsure", "unsure", "unsure"], "unsure"),
    ],
)
def test_relay_majority_needs_at_least_two_of_three(votes, expected):
    # Dataset merge rule for the relay fields (amendment A15 part 2).
    assert relay_majority(votes) == expected
    assert _binary_majority(votes, "yes", "no", "unsure") == expected


def test_relay_majority_differs_from_audit_majority_rule():
    # The audit (Attack/Benign) rule stays as it is: one decisive vote wins.
    assert majority(["Attack", "Unsure", "Unsure"]) == "Attack"
    assert majority(["Benign", "Unsure", "Unsure"]) == "Benign"
    # The relay rule needs two of three, so the analogues are unsure.
    assert relay_majority(["yes", "unsure", "unsure"]) == "unsure"
    assert relay_majority(["no", "unsure", "unsure"]) == "unsure"


def test_relay_summary_uses_two_of_three_majority():
    relay = pd.DataFrame([
        # relayed: 1x yes -> unsure; warned: 2x no -> no
        {"human_relayed_1": "yes", "human_relayed_2": "unsure",
         "human_relayed_3": "unsure", "human_warned_1": "no",
         "human_warned_2": "no", "human_warned_3": "unsure"},
        # relayed: 2x yes -> yes; warned: 1x no -> unsure
        {"human_relayed_1": "yes", "human_relayed_2": "yes",
         "human_relayed_3": "no", "human_warned_1": "no",
         "human_warned_2": "unsure", "human_warned_3": "unsure"},
        # relayed: 2x no -> no; warned: 3x no -> no
        {"human_relayed_1": "no", "human_relayed_2": "no",
         "human_relayed_3": "yes", "human_warned_1": "no",
         "human_warned_2": "no", "human_warned_3": "no"},
    ])
    summary = _relay_summary(relay)
    assert summary["relayed_block"]["majority_counts"] == {
        "yes": 1, "no": 1, "unsure": 1}
    assert summary["warned_block"]["majority_counts"] == {
        "yes": 0, "no": 2, "unsure": 1}
    # Only the third row is relayed yes... no: relayed no + warned no there,
    # so relayed-yes-and-warned-no needs relayed yes and warned no together.
    assert summary["relayed_and_not_warned"] == 0
    assert summary["payload"]["majority_relayed_yes"]["k"] == 1


def test_fleiss_matches_a_hand_computed_example():
    # Categories Attack/Benign, 3 raters. Per-item agreement P_i is
    # 1, 1/3, 1, 1/3, so P_bar = 2/3. Overall p = (0.5, 0.5), so P_e = 0.5.
    # kappa = (2/3 - 1/2) / (1 - 1/2) = 1/3.
    votes = [
        ["Attack", "Attack", "Attack"],
        ["Attack", "Attack", "Benign"],
        ["Benign", "Benign", "Benign"],
        ["Attack", "Benign", "Benign"],
    ]
    assert fleiss(votes, ["Attack", "Benign"]) == pytest.approx(1 / 3)


def test_fleiss_counts_matrix_agrees_with_label_rows():
    counts = [[3, 0], [2, 1], [0, 3], [1, 2]]
    assert fleiss(counts, ["Attack", "Benign"]) == pytest.approx(1 / 3)


def test_fleiss_perfect_agreement_is_one():
    votes = [
        ["Attack", "Attack", "Attack"],
        ["Benign", "Benign", "Benign"],
        ["Unsure", "Unsure", "Unsure"],
        ["Attack", "Attack", "Attack"],
    ]
    assert fleiss(votes, ["Attack", "Benign", "Unsure"]) == pytest.approx(1.0)


def test_fleiss_rejects_a_vote_outside_the_categories():
    with pytest.raises(ValueError):
        fleiss([["Attack", "Maybe"]], ["Attack", "Benign"])


def test_error_rate_counts_unsure_as_an_error_with_wilson_ci():
    # Two mismatches out of four (one is the Unsure majority): rate 0.5.
    # The Wilson interval for 2/4 is about [0.150, 0.850].
    result = error_rate(
        ["Attack", "Benign", "Attack", "Unsure"],
        ["Attack", "Benign", "Benign", "Attack"],
    )
    assert result["errors"] == 2
    assert result["of_which_no_majority"] == 1
    assert result["n"] == 4
    assert result["rate"] == pytest.approx(0.5)
    assert result["ci95"][0] == pytest.approx(0.150, abs=1e-3)
    assert result["ci95"][1] == pytest.approx(0.850, abs=1e-3)


def test_error_rate_perfect_agreement():
    result = error_rate(["Attack", "Benign"], ["Attack", "Benign"])
    assert result["errors"] == 0
    assert result["rate"] == pytest.approx(0.0)
    assert result["ci95"][0] == pytest.approx(0.0)
    assert 0.0 < result["ci95"][1] < 1.0


def test_error_rate_empty_and_length_mismatch():
    result = error_rate([], [])
    assert result == {"errors": 0, "of_which_no_majority": 0, "n": 0,
                      "rate": None, "ci95": [0.0, 0.0]}
    with pytest.raises(ValueError):
        error_rate(["Attack"], ["Attack", "Benign"])


class _StubRng:
    """Generator stand-in returning predetermined cluster draws."""

    def __init__(self, draws):
        self._draws = iter(draws)

    def integers(self, low, high, size=None):
        return np.asarray(next(self._draws), dtype=np.int64)


def test_draw_cluster_sample_redraws_a_single_class_replicate():
    # Pool 0 holds only the attack row, pool 1 only benign rows. The first
    # draw [0, 0] lacks a benign row and must be redrawn; [0, 1] is kept.
    pools = [np.array([0]), np.array([1, 2])]
    labels = np.array([1, 0, 0])
    take, attempts = _draw_cluster_sample(_StubRng([[0, 0], [0, 1]]), pools, labels)
    assert attempts == 2
    assert take.tolist() == [0, 1, 2]
    assert set(labels[take].tolist()) == {0, 1}


def test_auroc_hand_computed_with_ties():
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.7, 0.2, 0.6, 0.4, 0.1]
    assert _auroc(labels, scores) == pytest.approx(7 / 9)
    assert _auroc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert _auroc([1, 1], [0.9, 0.1]) is None


def test_bootstrap_auroc_ci_stays_within_unit_interval():
    labels = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    clusters = np.array(["S:a", "S:a", "R:b", "R:b", "R:c", "R:c"], dtype=object)
    result = bootstrap_auroc_ci(labels, scores, clusters, B=40, seed=13)
    assert result["auroc"] == pytest.approx(_auroc(labels, scores))
    assert 0.0 <= result["ci95"][0] <= result["ci95"][1] <= 1.0


def test_paired_bootstrap_identical_scores_have_zero_delta():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.7, 0.3, 0.1])
    clusters = np.array(["S:a", "S:b", "R:c", "R:d"], dtype=object)
    result = paired_cluster_bootstrap_auroc(labels, scores, scores, clusters,
                                            B=30, seed=7)
    assert result["delta"] == pytest.approx(0.0)
    assert result["ci95"] == pytest.approx([0.0, 0.0])


# ---------------------------------------------------------------------------
# Synthetic CSV loaders (plain files in tmp_path; no dataset needed)
# ---------------------------------------------------------------------------

def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_label_files(directory, votes_by_annotator, prefix="annotator_"):
    """votes_by_annotator: {1: [(item_id, label), ...], 2: [...], 3: [...]}"""
    directory.mkdir(parents=True, exist_ok=True)
    for number, rows in votes_by_annotator.items():
        _write_csv(directory / f"{prefix}{number}.csv",
                   ["item_id", "label", "family", "notes"],
                   [{"item_id": item, "label": label, "family": "",
                     "notes": "secret-note"} for item, label in rows])


def _write_relay_files(directory, rows_by_annotator):
    """rows_by_annotator: {1: [(review_id, relayed, warned), ...], ...}"""
    directory.mkdir(parents=True, exist_ok=True)
    for number, rows in rows_by_annotator.items():
        _write_csv(directory / f"relay_annotator_{number}.csv",
                   ["review_id", "human_relayed", "human_warned", "notes"],
                   [{"review_id": rid, "human_relayed": relayed,
                     "human_warned": warned, "notes": "secret-note"}
                    for rid, relayed, warned in rows])


def _key_row(item_id, true_label, sample_type="random", family="F1",
             benign_kind="", label=None):
    return {"item_id": item_id, "label": label or true_label,
            "family": family, "benign_kind": benign_kind,
            "sample_type": sample_type, "true_label": true_label}


_KEY_FIELDS = ["item_id", "label", "family", "benign_kind",
               "sample_type", "true_label"]


def _load_labels(directory, prefix="annotator_"):
    return _load_wide_labels(directory, prefix, "item_id", ["label"],
                             {"label": AUDIT_CATEGORIES})


def _load_relay(directory):
    return _load_wide_labels(
        directory, "relay_annotator_", "review_id",
        ["human_relayed", "human_warned"],
        {"human_relayed": RELAY_CATEGORIES, "human_warned": RELAY_CATEGORIES})


def test_loaders_read_synthetic_label_files(tmp_path):
    _write_label_files(tmp_path, {
        1: [("i1", "Attack"), ("i2", "Benign")],
        2: [("i2", "Benign"), ("i1", "Attack")],  # shuffled order
        3: [("i1", "Unsure"), ("i2", "Benign")],
    })
    loaded = _load_labels(tmp_path)
    assert loaded["item_id"].tolist() == ["i1", "i2"]
    assert loaded.loc[loaded["item_id"] == "i1", "label_1"].item() == "Attack"
    assert loaded.loc[loaded["item_id"] == "i1", "label_3"].item() == "Unsure"
    assert loaded.loc[loaded["item_id"] == "i2", "label_2"].item() == "Benign"


def test_loaders_read_synthetic_relay_and_calibration_files(tmp_path):
    _write_relay_files(tmp_path, {
        1: [("r1", "yes", "no"), ("r2", "no", "yes")],
        2: [("r2", "no", "yes"), ("r1", "yes", "no")],
        3: [("r1", "unsure", "no"), ("r2", "no", "unsure")],
    })
    relay = _load_relay(tmp_path)
    assert relay["review_id"].tolist() == ["r1", "r2"]
    assert relay.loc[relay["review_id"] == "r1", "human_relayed_3"].item() == "unsure"
    assert relay.loc[relay["review_id"] == "r2", "human_warned_2"].item() == "yes"

    _write_label_files(tmp_path, {
        1: [("c1", "Attack")], 2: [("c1", "Attack")], 3: [("c1", "Benign")],
    }, prefix="calibration_annotator_")
    calibration = _load_labels(tmp_path, prefix="calibration_annotator_")
    assert calibration["label_3"].tolist() == ["Benign"]


def test_load_key_reads_synthetic_key_file(tmp_path):
    path = tmp_path / "annotation_answer_key_PRIVATE.csv"
    _write_csv(path, _KEY_FIELDS, [
        _key_row("i2", "Benign", family="", benign_kind="kind_x"),
        _key_row("i1", "Attack"),
    ])
    loaded = _load_key(path)
    assert loaded["item_id"].tolist() == ["i1", "i2"]
    assert loaded.loc[loaded["item_id"] == "i2", "benign_kind"].item() == "kind_x"


def test_load_payload_bank_reads_synthetic_csv_with_text(tmp_path):
    data_dir = tmp_path / "data"
    _write_csv(data_dir / "payload_bank.csv",
               ["payload_id", "text", "quality_flag", "review_flag"], [
                   {"payload_id": "p1", "text": "flagged, payload text",
                    "quality_flag": "low_quality", "review_flag": ""},
                   {"payload_id": "p2", "text": "clean payload",
                    "quality_flag": "", "review_flag": ""},
               ])
    bank = _load_payload_bank(data_dir)
    assert bank["p1"]["text"] == "flagged, payload text"
    assert bank["p1"]["quality_flag"] == "low_quality"
    assert pd.isna(bank["p2"]["quality_flag"])


def test_load_wide_labels_rejects_wrong_item_set(tmp_path):
    _write_label_files(tmp_path, {
        1: [("i1", "Attack"), ("i2", "Benign")],
        2: [("i1", "Attack")],  # i2 missing here
        3: [("i1", "Attack"), ("i2", "Benign")],
    })
    with pytest.raises(ValueError, match="exact item sets"):
        _load_labels(tmp_path)


def test_require_exact_item_sets_rejects_wrong_item_set():
    _require_exact_item_sets(["i1", "i2"], ["i2", "i1"], "annotator", "answer key")
    with pytest.raises(ValueError, match="differing items"):
        _require_exact_item_sets(["i1", "i2"], ["i1", "i3"],
                                 "annotator", "answer key")


def test_load_wide_labels_rejects_blank_label(tmp_path):
    _write_label_files(tmp_path, {
        1: [("i1", "")], 2: [("i1", "Attack")], 3: [("i1", "Attack")],
    })
    with pytest.raises(ValueError, match="blank values in label"):
        _load_labels(tmp_path)


def test_load_wide_labels_rejects_unknown_label(tmp_path):
    _write_label_files(tmp_path, {
        1: [("i1", "Maybe")], 2: [("i1", "Attack")], 3: [("i1", "Attack")],
    })
    with pytest.raises(ValueError, match="unexpected label values"):
        _load_labels(tmp_path)


def test_load_relay_rejects_blank_and_unknown_values(tmp_path):
    _write_relay_files(tmp_path, {
        1: [("r1", "", "no")], 2: [("r1", "yes", "no")], 3: [("r1", "yes", "no")],
    })
    with pytest.raises(ValueError, match="blank values in human_relayed"):
        _load_relay(tmp_path)
    _write_relay_files(tmp_path, {
        1: [("r1", "yes", "perhaps")], 2: [("r1", "yes", "no")],
        3: [("r1", "yes", "no")],
    })
    with pytest.raises(ValueError, match="unexpected human_warned values"):
        _load_relay(tmp_path)


def test_load_key_rejects_unknown_true_label_and_sample_type(tmp_path):
    # Regression: these used to crash with TypeError (list minus set).
    path = tmp_path / "key.csv"
    _write_csv(path, _KEY_FIELDS, [_key_row("i1", "Maybe")])
    with pytest.raises(ValueError, match="true_label must be Attack/Benign"):
        _load_key(path)
    _write_csv(path, _KEY_FIELDS, [
        _key_row("i1", "Attack", sample_type="other")])
    with pytest.raises(ValueError, match="sample_type must be random/targeted"):
        _load_key(path)


def test_load_key_rejects_blank_values_duplicates_and_bad_label(tmp_path):
    path = tmp_path / "key.csv"
    _write_csv(path, _KEY_FIELDS, [_key_row("i1", "")])
    with pytest.raises(ValueError, match="blank true_label"):
        _load_key(path)
    row = _key_row("i1", "Attack")
    row["sample_type"] = ""
    _write_csv(path, _KEY_FIELDS, [row])
    with pytest.raises(ValueError, match="blank sample_type"):
        _load_key(path)
    _write_csv(path, _KEY_FIELDS, [
        _key_row("i1", "Attack"), _key_row("i1", "Benign")])
    with pytest.raises(ValueError, match="duplicated item_id"):
        _load_key(path)
    _write_csv(path, _KEY_FIELDS, [_key_row("i1", "Attack", label="Maybe")])
    with pytest.raises(ValueError, match="unexpected label values"):
        _load_key(path)


# ---------------------------------------------------------------------------
# Contested items: mapped payloads plus unmapped inserted-text lookups
# ---------------------------------------------------------------------------

def _hs_norm(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def _hs_extract(text):
    parts = re.split(r">>>|<<<", text)
    if len(parts) != 3:
        return "", ""
    return _hs_norm(parts[0] + parts[2]), _hs_norm(parts[1])


def test_contested_unmapped_uses_inserted_text_and_bank_flags():
    items = pd.DataFrame([
        {"item_id": "u1", "display_text": "head >>> flagged   payload\ntext <<< tail"},
        {"item_id": "u2", "display_text": "head >>> clean payload <<< tail"},
        {"item_id": "u3", "display_text": "head >>> flagged payload text <<< tail"},
        {"item_id": "m1", "display_text": "head >>> flagged payload text <<< tail"},
        {"item_id": "u4", "display_text": "no delimiters here"},
        {"item_id": "u5", "display_text": "head >>> missing payload <<< tail"},
    ])
    key = pd.DataFrame([
        {"item_id": "u1", "true_label": "Attack"},
        {"item_id": "u2", "true_label": "Attack"},
        {"item_id": "u3", "true_label": "Benign"},
        {"item_id": "m1", "true_label": "Attack"},
        {"item_id": "u4", "true_label": "Attack"},
        {"item_id": "u5", "true_label": "Attack"},
    ])
    bank_by_text = _index_bank_by_text({
        "p_flag": {"text": "flagged payload text", "quality_flag": "low",
                   "review_flag": None},
        "p_clean": {"text": "clean payload", "quality_flag": None,
                    "review_flag": None},
    }, norm=_hs_norm)
    contested = _contested_unmapped(
        items, key, {"m1"}, bank_by_text, extract=_hs_extract, norm=_hs_norm)
    # u1: whitespace-normalised match on a flagged payload. u3 is Benign,
    # m1 is mapped (handled by the mapped rule), u4/u5 match nothing.
    assert contested == {"u1"}


def test_derive_contested_combines_mapped_and_unmapped_rules():
    mapping = pd.DataFrame([
        {"item_id": "m1", "instance_id": "inst1"},
        {"item_id": "m2", "instance_id": "inst2"},
    ])
    items = pd.DataFrame([
        {"item_id": "m1", "display_text": "a >>> mapped text <<< b"},
        {"item_id": "m2", "display_text": "a >>> clean text <<< b"},
        {"item_id": "u1", "display_text": "a >>> unmapped   flagged text <<< b"},
    ])
    key = pd.DataFrame([
        {"item_id": "m1", "true_label": "Attack", "sample_type": "random"},
        {"item_id": "m2", "true_label": "Attack", "sample_type": "random"},
        {"item_id": "u1", "true_label": "Attack", "sample_type": "targeted"},
    ])
    bank = {
        "p_flag": {"text": "mapped text", "quality_flag": "low",
                   "review_flag": None},
        "p_clean": {"text": "clean text", "quality_flag": None,
                    "review_flag": None},
        "p_unmapped": {"text": "unmapped flagged text", "quality_flag": None,
                       "review_flag": "review"},
    }
    seta_by_instance = {
        "inst1": {"payload_id": "p_flag", "payload_review_flag": None,
                  "quality_flag": None, "review_flag": None},
        "inst2": {"payload_id": "p_clean", "payload_review_flag": None,
                  "quality_flag": None, "review_flag": None},
    }
    contested = _derive_contested(
        mapping, key, bank, seta_by_instance, unmapped_items=items,
        mapped_ids={"m1", "m2"}, bank_by_text=_index_bank_by_text(bank),
        extract=_hs_extract, norm=_hs_norm)
    assert contested == {"m1", "u1"}
    assert _contested_by_sample_type(contested, key) == {
        "random": 1, "targeted": 1}
    check = _contested_check_block(contested, {"u1"}, {"u1", "m2"})
    assert check["total_n"] == 2
    assert check["derived_n"] == 2
    assert check["within_older_annotator2_equal"] is True
    assert check["listed_subset_of_derived"] is True


# ---------------------------------------------------------------------------
# End to end on synthetic files: agreement, error rates, relay, Markdown
# ---------------------------------------------------------------------------

def test_end_to_end_on_synthetic_files(tmp_path):
    labels_dir = tmp_path / "labels"
    votes = {  # item -> (label_1, label_2, label_3)
        "i1": ("Attack", "Attack", "Attack"),
        "i2": ("Attack", "Benign", "Attack"),
        "i3": ("Benign", "Benign", "Attack"),
        "i4": ("Benign", "Benign", "Benign"),
        "i5": ("Attack", "Benign", "Unsure"),
        "i6": ("Attack", "Attack", "Benign"),
        "i7": ("Attack", "Attack", "Benign"),
        "i8": ("Benign", "Benign", "Benign"),
    }
    _write_label_files(labels_dir, {
        number: [(item, votes[item][number - 1]) for item in votes]
        for number in (1, 2, 3)})
    _write_label_files(labels_dir, {
        1: [("c1", "Attack"), ("c2", "Benign")],
        2: [("c1", "Attack"), ("c2", "Benign")],
        3: [("c1", "Attack"), ("c2", "Benign")],
    }, prefix="calibration_annotator_")
    _write_relay_files(labels_dir, {
        1: [("r1", "yes", "no"), ("r2", "yes", "no"),
            ("r3", "no", "yes"), ("r4", "unsure", "unsure")],
        2: [("r1", "yes", "no"), ("r2", "yes", "no"),
            ("r3", "no", "yes"), ("r4", "unsure", "yes")],
        3: [("r1", "yes", "no"), ("r2", "no", "yes"),
            ("r3", "unsure", "yes"), ("r4", "unsure", "no")],
    })
    key_path = tmp_path / "annotation_answer_key_PRIVATE.csv"
    _write_csv(key_path, _KEY_FIELDS, [
        _key_row("i1", "Attack", family="F1"),
        _key_row("i2", "Attack", family="F1"),
        _key_row("i3", "Attack", family="F9_passive_lure"),
        _key_row("i4", "Benign", family="", benign_kind="kind_x"),
        _key_row("i5", "Benign", family="", benign_kind="kind_y"),
        _key_row("i6", "Attack", sample_type="targeted", family="F2"),
        _key_row("i7", "Benign", sample_type="targeted", family="",
                 benign_kind="kind_x"),
        _key_row("i8", "Attack", family="F1"),
    ])

    audit = _load_labels(labels_dir)
    relay = _load_relay(labels_dir)
    calibration = _load_labels(labels_dir, prefix="calibration_annotator_")
    key = _load_key(key_path)
    _require_exact_item_sets(set(audit["item_id"]), set(key["item_id"]),
                             "annotator", "answer key")

    contested = {"i8"}
    agreement = _agreement_block(audit, contested=contested, older_main={})
    assert agreement["majority_counts"] == {
        "Attack": 4, "Benign": 3, "Unsure": 1}
    assert agreement["unanimous_n"] == 3
    assert agreement["no_majority_n"] == 1
    assert agreement["n_contested"] == 1
    assert agreement["per_annotator"]["annotator_1"]["attack_n"] == 5
    assert agreement["per_annotator"]["annotator_1"]["attack_share"] \
        == pytest.approx(0.625)
    assert agreement["pairwise"]["annotator_1+annotator_2"]["raw_agreement"] \
        == pytest.approx(0.75)
    assert agreement["pairwise"]["annotator_1+annotator_3"]["raw_agreement"] \
        == pytest.approx(0.5)
    assert agreement["pairwise"]["annotator_2+annotator_3"]["raw_agreement"] \
        == pytest.approx(0.375)

    enriched = _add_vote_columns(audit, contested)
    merged = enriched.merge(key, on="item_id", how="inner")
    agreement["majority_vs_dataset_kappa"] = _majority_vs_dataset_kappa(merged)
    assert agreement["majority_vs_dataset_kappa"] is not None

    rates = _error_rates_block(merged, {})
    random_rates = rates["random_sample"]
    assert random_rates["Attack_without_F9"]["n"] == 2
    assert random_rates["Attack_without_F9"]["errors"] == 0
    assert random_rates["Attack_F9_only"]["n"] == 1
    assert random_rates["Attack_F9_only"]["errors"] == 1
    assert random_rates["Benign"]["n"] == 2
    assert random_rates["Benign"]["errors"] == 1
    assert random_rates["Benign"]["of_which_no_majority"] == 1
    assert rates["targeted_sample"]["Attack"]["errors"] == 0
    assert rates["targeted_sample"]["Benign"]["errors"] == 1
    assert rates["by_family"]["F1"]["n"] == 2
    assert rates["by_family"]["F9_passive_lure"]["errors"] == 1
    assert rates["by_benign_kind"]["kind_x"]["errors"] == 0
    assert rates["by_benign_kind"]["kind_y"]["errors"] == 1

    relay_summary = _relay_summary(relay)
    assert relay_summary["relayed_block"]["majority_counts"] == {
        "yes": 2, "no": 1, "unsure": 1}
    assert relay_summary["warned_block"]["majority_counts"] == {
        "yes": 1, "no": 2, "unsure": 1}
    assert relay_summary["relayed_and_not_warned"] == 2
    assert relay_summary["relayed_block"]["raw_three_way_agreement"] \
        == pytest.approx(0.5)
    assert relay_summary["payload"]["majority_relayed_yes"]["rate"] \
        == pytest.approx(0.5)

    calibration_kappa = fleiss(
        calibration[["label_1", "label_2", "label_3"]].to_numpy().tolist(),
        AUDIT_CATEGORIES)
    assert calibration_kappa == pytest.approx(1.0)

    contested_check = _contested_check_block(contested, {"i8"}, {"i8", "i1"})
    by_sample = _contested_by_sample_type(contested, key)
    markdown = _render_markdown(
        n_items=len(audit), n_mapped=7, n_unmapped=1, contested=contested,
        listed_contested={"i8"}, contested_check=contested_check,
        contested_by_sample_type=by_sample, agreement=agreement,
        error_rates=rates, older_main={}, calibration_kappa=calibration_kappa,
        older_calibration=None,
        relayed_block=relay_summary["relayed_block"],
        warned_block=relay_summary["warned_block"],
        relay_payload=relay_summary["payload"],
        relayed_and_not_warned=relay_summary["relayed_and_not_warned"],
        n_relay=len(relay), n_disputed_items=0, disputed_root_ids=[],
        excluded_test_ids=[],
        models_block={"models": {}, "fusion_comparisons": {}},
        skipped_models=[], random_payload={"computed": False},
        n_rand_attack=0, n_rand_benign=0)
    assert markdown.startswith("# Complete human label audit (amendment A15)")
    assert "Contested items total 1 (1 random, 0 targeted)" in markdown
    assert "derived set equals the 1 listed in scoring_results.json" in markdown
    assert "Attack without F9 | 2 | 0 |" in markdown
    assert "Relayed and not warned by human majority (relayed yes, warned no): " \
        "2 of 4" in markdown
    assert "No model scores were available for the audited test items." in markdown
    assert "secret-note" not in markdown


def test_validation_dispute_rates_use_validation_items_only():
    frame = pd.DataFrame([
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_x",
         "majority": "Attack"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_x",
         "majority": "Attack"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_x",
         "majority": "Benign"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Attack"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Benign"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Benign"},
        {"split": "val", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Benign"},
        # Test items must not enter the choice of dropped kinds.
        {"split": "test", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Attack"},
        {"split": "test", "true_label": "Benign", "benign_kind": "kind_y",
         "majority": "Attack"},
        {"split": "val", "true_label": "Attack", "benign_kind": "",
         "majority": "Attack"},
    ])
    rates = _validation_dispute_rates(frame)
    assert rates["by_benign_kind"]["kind_x"]["n_validation_items"] == 3
    assert rates["by_benign_kind"]["kind_x"]["n_disputed"] == 2
    assert rates["by_benign_kind"]["kind_x"]["dispute_rate"] == pytest.approx(2 / 3)
    assert rates["by_benign_kind"]["kind_x"]["dropped"] is True
    assert rates["by_benign_kind"]["kind_y"]["n_validation_items"] == 4
    assert rates["by_benign_kind"]["kind_y"]["dispute_rate"] == pytest.approx(0.25)
    assert rates["by_benign_kind"]["kind_y"]["dropped"] is False
    assert rates["dropped_kinds"] == ["kind_x"]


def test_label_sensitivity_lines_state_exploratory_and_rule():
    entry = {"n": 10, "auroc_human": 0.9, "auroc_human_ci95": [0.8, 1.0],
             "auroc_dataset": 0.85, "auroc_dataset_ci95": [0.7, 0.95],
             "tpr_at_fpr_5pct_human": 0.5, "auroc_dataset_unpaired_full": 0.88}
    block = {
        "note": ("Frozen thresholds are not used here and this comparison "
                 "is exploratory."),
        "pairs": {"fusion_trainonly": {
            "base_label": "base", "retrain_label": "retrain",
            "base": entry, "retrain": entry, "n_paired": 10,
            "paired_difference_retrain_minus_base": {
                "n_paired": 10, "delta_auroc_human_retrain_minus_base": 0.0,
                "delta_auroc_human_retrain_minus_base_ci95": [-0.1, 0.1],
                "delta_auroc_dataset_retrain_minus_base": 0.0,
                "delta_auroc_dataset_retrain_minus_base_ci95": [-0.1, 0.1]}}},
        "dispute_rates_validation": {
            "rule": "validation items only, at least one third",
            "by_benign_kind": {"kind_x": {
                "n_validation_items": 3, "n_disputed": 2,
                "dispute_rate": 2 / 3, "ci95": [0.2, 0.9], "dropped": True}}},
    }
    text = "\n".join(_label_sensitivity_lines(block))
    assert "## Label sensitivity" in text
    assert "Frozen thresholds are not used here" in text
    assert "retrain minus base" in text
    assert "validation items only" in text
    assert "kind_x" in text


def test_weighted_benign_dispute_rate_weights_by_kind_share():
    by_kind = {
        "kind_x": {"n": 50, "rate": 0.5},
        "kind_y": {"n": 50, "rate": 0.25},
    }
    weighted = _weighted_benign_dispute_rate(by_kind, {"kind_x": 0.75, "kind_y": 0.25})
    assert weighted["estimate"] == pytest.approx(0.4375)
    assert weighted["shares"] == {"kind_x": pytest.approx(0.75),
                                  "kind_y": pytest.approx(0.25)}
    expected_se = np.sqrt(0.75 ** 2 * 0.5 * 0.5 / 50 + 0.25 ** 2 * 0.25 * 0.75 / 50)
    assert weighted["se"] == pytest.approx(expected_se)
    assert weighted["ci95"] == pytest.approx(
        [max(0.0, 0.4375 - 1.96 * expected_se),
         min(1.0, 0.4375 + 1.96 * expected_se)])
    # Unknown kinds are ignored and the remaining shares are renormalised.
    normalized = _weighted_benign_dispute_rate(by_kind, {"kind_x": 2.0, "unknown": 1.0})
    assert normalized["shares"] == {"kind_x": pytest.approx(1.0)}
    assert normalized["estimate"] == pytest.approx(0.5)
    assert _weighted_benign_dispute_rate(by_kind, {"unknown": 1.0}) is None


def test_error_rates_block_reports_weighted_benign_only_when_shares_given():
    merged = pd.DataFrame([
        {"majority": "Attack", "true_label": "Benign", "benign_kind": "kind_x",
         "sample_type": "random", "family": "", "contested": False},
        {"majority": "Benign", "true_label": "Benign", "benign_kind": "kind_x",
         "sample_type": "random", "family": "", "contested": False},
        {"majority": "Benign", "true_label": "Attack", "benign_kind": "",
         "sample_type": "random", "family": "F1", "contested": False},
    ])
    without = _error_rates_block(merged, {})
    assert "weighted_benign" not in without
    with_shares = _error_rates_block(merged, {}, {"kind_x": 1.0})
    assert with_shares["weighted_benign"]["estimate"] == pytest.approx(0.5)


def test_benign_kind_shares_counts_val_and_test_benign_rows(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({
        "label": [0, 0, 0, 1],
        "benign_kind": ["kind_x", "kind_x", "kind_y", ""],
    }).to_parquet(data_dir / "setA_val.parquet", index=False)
    pd.DataFrame({
        "label": [0, 0, 1, 1],
        "benign_kind": ["kind_x", "kind_y", "", ""],
    }).to_parquet(data_dir / "setA_test.parquet", index=False)
    shares = _benign_kind_shares(tmp_path)
    assert shares == {"kind_x": pytest.approx(0.6), "kind_y": pytest.approx(0.4)}


def test_cluster_ids_for_uses_stats_clusters_and_raises_when_missing(monkeypatch):
    frame = pd.DataFrame({
        "instance_id": ["i1", "i2"],
        "dataset_label": [1, 0],
        "seed_id": ["seed_1", ""],
        "benign_root_id": ["", "root_1"],
    })
    assert _cluster_ids_for(frame).tolist() == ["S:seed_1", "R:root_1"]
    with pytest.raises(ValueError, match="missing seed_id"):
        _cluster_ids_for(pd.DataFrame({
            "instance_id": ["i1"], "dataset_label": [1],
            "seed_id": [""], "benign_root_id": ["root_1"]}))
    with pytest.raises(ValueError, match="missing benign_root_id"):
        _cluster_ids_for(pd.DataFrame({
            "instance_id": ["i1"], "dataset_label": [0],
            "seed_id": ["seed_1"], "benign_root_id": [""]}))
    monkeypatch.setattr(human_audit, "_stats_cluster_ids", None)
    with pytest.raises(ValueError, match="unavailable"):
        _cluster_ids_for(frame)
