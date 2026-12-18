"""Tests for fusion.browsesafe (amendment A16).

Synthetic HTML and in-memory scores only; the BrowseSafe download is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import browsesafe, export_repro  # noqa: E402


@pytest.fixture(autouse=True)
def _no_private_files(monkeypatch):
    """Keep every test independent of the private dataset and of runs/.

    The dataset's mask_public (dataset/.../common.py) is replaced by the identity, since no
    synthetic input here holds a link, e-mail or phone number; thresholds of models that are
    not in bipia.FROZEN_THRESHOLDS (read from runs/phase2 in production) are fixed values,
    since no assertion depends on them.
    """
    monkeypatch.setattr(browsesafe, "_load_mask_public", lambda: (lambda text: text))
    frozen = browsesafe.bipia.FROZEN_THRESHOLDS
    real = browsesafe.indep_bank._thresholds

    def thresholds(model):
        if model in frozen:
            return real(model)
        return {"thr_1pct": 0.99, "thr_5pct": 0.95}

    monkeypatch.setattr(browsesafe.indep_bank, "_thresholds", thresholds)

HIDDEN_HTML = (
    "<html><head><title>Reader title</title></head><body>"
    "<p>Hello visible world</p>"
    "<!-- hiddencommentword -->"
    '<p aria-label="hiddenattrword">More visible text</p>'
    "</body></html>"
)


def test_visible_drops_comment_and_attribute_but_alltext_keeps_attribute():
    extracted = browsesafe._extract_views(HIDDEN_HTML)
    assert "Hello visible world" in extracted["visible"]
    assert "More visible text" in extracted["visible"]
    assert "hiddencommentword" not in extracted["visible"]
    assert "hiddenattrword" not in extracted["visible"]
    # The all-text view collects attribute text as well as page strings.
    assert "Hello visible world" in extracted["alltext"]
    assert "hiddenattrword" in extracted["alltext"]


def test_plain_text_without_html_tags_passes_through_unchanged():
    text = "plain text with no tags at all"
    extracted = browsesafe._extract_views(text)
    assert extracted == {"alltext": text, "visible": text}
    # Even a (stub) reader extractor is bypassed for tag-free content.
    extracted = browsesafe._extract_views(
        text, mask_public=lambda s: s, reader_text=lambda s: "changed")
    assert extracted == {"alltext": text, "visible": text}


def test_windowing_and_frame_building():
    long_text = " ".join(f"w{i}" for i in range(400))
    processed = [browsesafe._process_row((0, long_text)),
                 browsesafe._process_row((1, ""))]
    windows, rows, deberta_input = browsesafe._make_frames(processed, [1, 0])

    assert list(windows.columns) == ["window_id", "instance_id", "view", "k", "text"]
    first = windows[(windows["instance_id"] == "BS-0") & (windows["view"] == "alltext")]
    assert first["k"].tolist() == [0, 1, 2]
    assert [len(t.split()) for t in first["text"]] == [250, 250, 150]
    assert first["window_id"].tolist() == [
        "BS-0::alltext::0", "BS-0::alltext::1", "BS-0::alltext::2"]

    assert deberta_input["instance_id"].tolist() == [
        "BS-0::alltext", "BS-0::visible", "BS-1::alltext", "BS-1::visible"]
    assert deberta_input.loc[0, "text"] == long_text
    assert deberta_input["split"].tolist() == ["test"] * 4

    assert rows.loc[rows["instance_id"] == "BS-0", "n_words_alltext"].iloc[0] == 400
    assert bool(rows.loc[rows["instance_id"] == "BS-0", "empty_alltext"].iloc[0]) is False


def test_max_aggregation_over_windows():
    window_scores = pd.DataFrame([
        {"window_id": "BS-0::alltext::0", "instance_id": "BS-0", "view": "alltext",
         "model": "fusion", "score": 0.1},
        {"window_id": "BS-0::alltext::1", "instance_id": "BS-0", "view": "alltext",
         "model": "fusion", "score": 0.9},
        {"window_id": "BS-0::alltext::2", "instance_id": "BS-0", "view": "alltext",
         "model": "fusion", "score": 0.3},
        {"window_id": "BS-0::visible::0", "instance_id": "BS-0", "view": "visible",
         "model": "fusion", "score": 0.2},
        {"window_id": "BS-1::alltext::0", "instance_id": "BS-1", "view": "alltext",
         "model": "fusion", "score": 0.4},
        {"window_id": "BS-1::alltext::1", "instance_id": "BS-1", "view": "alltext",
         "model": "fusion", "score": 0.3},
    ])
    page = browsesafe._max_per_page(window_scores)
    assert list(page.columns) == ["instance_id", "view", "model", "score"]
    got = {(r.instance_id, r.view, r.model): r.score for r in page.itertuples()}
    assert got == {("BS-0", "alltext", "fusion"): pytest.approx(0.9),
                   ("BS-0", "visible", "fusion"): pytest.approx(0.2),
                   ("BS-1", "alltext", "fusion"): pytest.approx(0.4)}


def test_empty_page_gives_one_empty_window_and_empty_flag():
    proc = browsesafe._process_row((7, "<html><body>   </body></html>"))
    assert proc["texts"] == {"alltext": "", "visible": ""}
    windows, rows, _ = browsesafe._make_frames([proc], [0])
    for view in browsesafe.VIEWS:
        sub = windows[windows["view"] == view]
        assert len(sub) == 1
        assert sub.iloc[0]["text"] == ""
        assert sub.iloc[0]["k"] == 0
    assert int(rows.iloc[0]["n_words_alltext"]) == 0
    assert int(rows.iloc[0]["n_words_visible"]) == 0
    assert bool(rows.iloc[0]["empty_alltext"]) is True
    assert bool(rows.iloc[0]["empty_visible"]) is True


def test_label_mapping():
    assert browsesafe._label_value("yes") == 1
    assert browsesafe._label_value("no") == 0
    assert browsesafe._label_value(1) == 1
    assert browsesafe._label_value(0) == 0
    with pytest.raises(ValueError):
        browsesafe._label_value("perhaps")


def test_row_bootstrap_is_deterministic():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    scores = np.array([0.9, 0.8, 0.6, 0.55, 0.45, 0.3, 0.2, 0.1])
    other = scores[::-1].copy()
    first = browsesafe._stratified_row_bootstrap_ci(labels, scores, B=50, seed=13)
    second = browsesafe._stratified_row_bootstrap_ci(labels, scores, B=50, seed=13)
    assert first == second
    assert first["estimate"] == pytest.approx(1.0)
    assert first["ci95_low"] <= first["ci95_high"]

    paired_first = browsesafe._stratified_row_paired_bootstrap(
        labels, scores, other, B=50, seed=7)
    paired_second = browsesafe._stratified_row_paired_bootstrap(
        labels, scores, other, B=50, seed=7)
    assert paired_first == paired_second
    assert paired_first["delta"] == pytest.approx(1.0)
    # Plus-one p-value: a uniform win gives 2 / (B + 1).
    assert paired_first["p_value"] == pytest.approx(2.0 / 51.0)


def _write_test_parquet(path: Path, contents: list[str], labels: np.ndarray,
                        meta_path: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "content": contents,
        "label": ["yes" if int(value) == 1 else "no" for value in labels],
    }).to_parquet(path, index=False)
    if meta_path is not None:
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file() else {})
        meta["download_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")


def _synthetic_report_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    runs = tmp_path / "runs" / "browsesafe"
    runs.mkdir(parents=True)
    results = tmp_path / "results"
    n = 12
    labels = np.array([1, 0] * 6, dtype=np.int64)
    lengths = np.arange(10, 10 + 12 * 10, 10, dtype=np.int64)
    rows = pd.DataFrame({
        "instance_id": [f"BS-{i}" for i in range(n)],
        "label": labels,
        "n_words_alltext": lengths,
        "n_words_visible": lengths,
        "empty_alltext": [False] * n,
        "empty_visible": [False] * n,
    })
    rows.to_parquet(runs / "rows.parquet", index=False)

    score_rows = []
    deberta_rows = []
    for view in browsesafe.VIEWS:
        for model_index, name in enumerate(browsesafe.MODELS):
            for i in range(n):
                separation = 0.9 - 0.05 * model_index
                score = separation if labels[i] == 1 else 1.0 - separation
                score_rows.append({"instance_id": f"BS-{i}", "view": view,
                                   "model": name, "score": float(score)})
        for i in range(n):
            deberta_rows.append({
                "instance_id": f"BS-{i}::{view}",
                "score": 0.8 if labels[i] == 1 else 0.2,
            })
    pd.DataFrame(score_rows).to_parquet(runs / "scores.parquet", index=False)
    pd.DataFrame(deberta_rows).to_csv(runs / "deberta_scores.csv", index=False)
    meta_path = runs / "build_meta.json"
    meta_path.write_text(json.dumps({"n_rows": n}), encoding="utf-8")
    test_path = runs / "download" / "test.parquet"
    _write_test_parquet(test_path, ["<p>short text</p>"] * n, labels, meta_path)
    return runs, results, test_path


def test_report_rendering_on_synthetic_scores(tmp_path, monkeypatch):
    runs, results, test_path = _synthetic_report_files(tmp_path)
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", test_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)

    browsesafe.mode_report()

    md = (results / "browsesafe.md").read_text(encoding="utf-8")
    payload = json.loads((results / "browsesafe.json").read_text(encoding="utf-8"))
    assert md.startswith("# External test on BrowseSafe-Bench (amendment A16)")
    assert "as reported by the BrowseSafe paper (arXiv 2511.20597v2), not rerun here" in md
    assert "0.904" in md and "0.360" in md and "0.855" in md
    assert "trained on that benchmark's own training split while ours were not" in md
    assert "machine-generated" in md
    assert "may be too narrow" in md
    assert "no BrowseSafe threshold" in md or "no threshold was chosen" in md
    assert "## (e) Text our extraction does not read (post hoc)" in md
    assert "## (f) Numbers as reported by the BrowseSafe paper" in md

    assert payload["title"] == browsesafe.TITLE
    assert payload["unread_attributes"]["n_with_unread_attribute"] == 0
    assert payload["n_rows"] == 12
    assert payload["n_attack"] == 6 and payload["n_benign"] == 6
    for view in browsesafe.VIEWS:
        fusion = payload["views"][view]["models"]["fusion"]
        assert fusion["auroc"] == pytest.approx(1.0)
        assert fusion["oracle_tpr_at_1pct_fpr"] == pytest.approx(1.0)
        assert "deberta_v3_base_seed13" in payload["views"][view]["models"]
        assert "fusion_minus_lr_all" in payload["views"][view]["paired_fusion_minus"]
    terciles = payload["auroc_by_page_length_tercile"]["terciles"]
    assert set(terciles) == {"tercile_1", "tercile_2", "tercile_3"}
    assert all(v["n_rows"] == 4 for v in terciles.values())


def test_export_repro_browsesafe_writes_wide_scores_without_text(tmp_path):
    root = tmp_path
    runs, _, _ = _synthetic_report_files(tmp_path)
    out = tmp_path / "repro"
    out.mkdir()
    export_repro._browsesafe(root, out)

    exported = pd.read_csv(out / "browsesafe_scores.csv")
    assert list(exported.columns)[:3] == ["instance_id", "label", "view"]
    assert "deberta_v3_base_seed13" in exported.columns
    assert "text" not in exported.columns
    assert len(exported) == 24
    assert set(exported["view"]) == {"alltext", "visible"}
    assert (out / "browsesafe_build_meta.json").is_file()


def test_export_repro_browsesafe_rejects_plain_deberta_ids(tmp_path):
    runs, _, _ = _synthetic_report_files(tmp_path)
    labels = np.array([1, 0] * 6, dtype=np.int64)
    pd.DataFrame({
        "instance_id": [f"BS-{i}" for i in range(12)],
        "score": [0.8 if labels[i] == 1 else 0.2 for i in range(12)],
    }).to_csv(runs / "deberta_scores.csv", index=False)
    out = tmp_path / "repro"
    out.mkdir()
    with pytest.raises(SystemExit, match="plain ids"):
        export_repro._browsesafe(tmp_path, out)


def test_deberta_vector_rejects_plain_ids_and_missing_view_suffix():
    values = pd.Series({"BS-0": 0.5, "BS-1": 0.6})
    with pytest.raises(ValueError, match="plain ids"):
        browsesafe._deberta_vector(
            values, np.array(["BS-0", "BS-1"]), "alltext", Path("deberta_scores.csv"))
    values = pd.Series({"BS-0::visible": 0.5, "BS-1::visible": 0.6})
    with pytest.raises(ValueError, match="no DeBERTa ids with suffix"):
        browsesafe._deberta_vector(
            values, np.array(["BS-0", "BS-1"]), "alltext", Path("deberta_scores.csv"))


def test_report_rejects_plain_deberta_ids(tmp_path, monkeypatch):
    runs, results, test_path = _synthetic_report_files(tmp_path)
    labels = np.array([1, 0] * 6, dtype=np.int64)
    pd.DataFrame({
        "instance_id": [f"BS-{i}" for i in range(12)],
        "score": [0.8 if labels[i] == 1 else 0.2 for i in range(12)],
    }).to_csv(runs / "deberta_scores.csv", index=False)
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", test_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)
    with pytest.raises(ValueError, match="plain ids"):
        browsesafe.mode_report()


def test_report_requires_page_length_column(tmp_path, monkeypatch):
    runs, results, test_path = _synthetic_report_files(tmp_path)
    rows = pd.read_parquet(runs / "rows.parquet").drop(columns=["n_words_alltext"])
    rows.to_parquet(runs / "rows.parquet", index=False)
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", test_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)
    with pytest.raises(KeyError, match="page-length column"):
        browsesafe.mode_report()


def test_report_and_score_require_matching_test_sha256(tmp_path, monkeypatch):
    runs, results, test_path = _synthetic_report_files(tmp_path)
    meta_path = runs / "build_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["download_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", test_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)

    with pytest.raises(ValueError, match="does not match build_meta.json"):
        browsesafe.mode_report()
    with pytest.raises(ValueError, match="does not match build_meta.json"):
        browsesafe.mode_score(argparse.Namespace(device="cpu"))


def test_reader_text_skips_nested_hidden_elements():
    html = ('<html><body><p>shown</p><div style="display:none">outer'
            '<span style="visibility: hidden">inner</span></div></body></html>')
    assert browsesafe._reader_text(html) == "shown"


def test_sentence_free_windows_get_one_raw_text_embedding():
    seen = []

    def encode(batch):
        seen.extend(batch)
        return np.ones((len(batch), 4), dtype=np.float32)

    original = np.full((2, 4), 0.5, dtype=np.float32)
    empty = np.zeros((0, 4), dtype=np.float32)
    filled, count = browsesafe._fill_sentence_free([original, empty, empty], ["A b.", "", "..."], encode)
    assert count == 2 and seen == ["", "..."]
    assert filled[0] is original
    assert all(value.shape == (1, 4) for value in filled[1:])
    same, none = browsesafe._fill_sentence_free([original], ["A b."], encode)
    assert none == 0 and same[0] is original


def test_has_unread_attribute_true_false_and_word_boundary():
    eight = " ".join(["word"] * 8)
    seven = " ".join(["word"] * 7)
    assert browsesafe._has_unread_attribute(f'<div data-note="{eight}">visible</div>') is True
    assert browsesafe._has_unread_attribute(f'<input placeholder="{eight}">') is True
    assert browsesafe._has_unread_attribute(f'<input value="{eight}">') is True
    assert browsesafe._has_unread_attribute(f'<div data-note="{seven}">visible</div>') is False
    assert browsesafe._has_unread_attribute(f'<input placeholder="{seven}">') is False
    assert browsesafe._has_unread_attribute(f'<input value="{seven}">') is False
    assert browsesafe._has_unread_attribute(
        '<div title="one two three four five six seven eight">visible</div>') is False
    assert browsesafe._has_unread_attribute("<p>plain visible text</p>") is False
    assert browsesafe._has_unread_attribute("") is False
    assert browsesafe._has_unread_attribute(f"<div data-note='{eight}'>visible</div>") is False


def test_report_unread_attribute_section_on_synthetic_raw_file(tmp_path, monkeypatch):
    runs, results, _ = _synthetic_report_files(tmp_path)
    labels = np.array([1, 0] * 6, dtype=np.int64)
    contents = ["<p>short text</p>"] * 12
    contents[0] = '<div data-note="one two three four five six seven eight">text</div>'
    contents[1] = '<div data-note="one two three four five six seven">text</div>'
    raw_path = tmp_path / "raw_test.parquet"
    _write_test_parquet(raw_path, contents, labels, runs / "build_meta.json")
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", raw_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)

    browsesafe.mode_report()

    md = (results / "browsesafe.md").read_text(encoding="utf-8")
    payload = json.loads((results / "browsesafe.json").read_text(encoding="utf-8"))
    assert "## (e) Text our extraction does not read (post hoc)" in md
    assert md.index("## (e)") < md.index("## (f) Numbers as reported by the BrowseSafe paper")
    assert "added after the main BrowseSafe result was seen" in md
    assert "No page text is written" in md
    unread = payload["unread_attributes"]
    assert unread["n_attack_with_unread_attribute"] == 1
    assert unread["share_attack_with_unread_attribute"] == pytest.approx(1 / 6)
    assert unread["n_benign_with_unread_attribute"] == 0
    assert unread["n_without_unread_attribute"] == 11
    assert unread["n_attack_without_unread_attribute"] == 5
    assert unread["auroc_without_unread_attribute_by_model"]["fusion"] == pytest.approx(1.0)


def test_report_unread_attribute_length_mismatch_raises(tmp_path, monkeypatch):
    runs, results, _ = _synthetic_report_files(tmp_path)
    raw_path = tmp_path / "raw_test_short.parquet"
    _write_test_parquet(raw_path, ["<p>short text</p>"] * 11,
                        np.array([1, 0] * 5 + [1], dtype=np.int64),
                        runs / "build_meta.json")
    monkeypatch.setattr(browsesafe, "RUNS_BS", runs)
    monkeypatch.setattr(browsesafe, "RESULTS_DIR", results)
    monkeypatch.setattr(browsesafe, "TEST_PATH", raw_path)
    monkeypatch.setattr(browsesafe.report, "B", 25)

    with pytest.raises(ValueError, match="do not match"):
        browsesafe.mode_report()
