"""Tests for fusion.export_repro (strict mode and A17 seed scores)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion import export_repro, seeds  # noqa: E402


def _patch_frame(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(
        export_repro.report_data, "load_unpaired_scores",
        lambda root: (frame.copy(), {}, []),
    )


def test_cv_folds_strict_raises_and_non_strict_prints_and_continues(tmp_path, capsys):
    root = tmp_path / "root"
    out = tmp_path / "out"
    out.mkdir(parents=True)
    missing = root / "runs" / "phase2" / "fusion_P4k1" / "oof.parquet"

    with pytest.raises(SystemExit, match=r"missing .*oof\.parquet"):
        export_repro._cv_folds(root, out, strict=True)

    export_repro._cv_folds(root, out, strict=False)
    captured = capsys.readouterr()
    assert f"skipped {missing}: missing" in captured.out
    assert not (out / "cv_folds.csv.gz").exists()

    # The default (no strict argument) is the non-strict behaviour.
    export_repro._cv_folds(root, out)
    assert "skipped" in capsys.readouterr().out


def test_browsesafe_and_indep_bank_strict_raise_on_missing_rows(tmp_path):
    root = tmp_path / "root"
    out = tmp_path / "out"
    out.mkdir(parents=True)

    with pytest.raises(SystemExit, match=r"missing .*browsesafe.*rows\.parquet"):
        export_repro._browsesafe(root, out, strict=True)
    # Non-strict: silent return, as before.
    export_repro._browsesafe(root, out, strict=False)

    with pytest.raises(SystemExit, match=r"missing .*indep_bank.*rows\.parquet"):
        export_repro._indep_bank(root, out, strict=True)
    export_repro._indep_bank(root, out, strict=False)


def test_seed_scores_writes_expected_columns_in_order(tmp_path, monkeypatch):
    root = tmp_path / "root"
    out = tmp_path / "out"
    out.mkdir(parents=True)
    frame = pd.DataFrame({
        "instance_id": ["b", "a", "c"],
        "label": [0, 1, 0],
    })
    _patch_frame(monkeypatch, frame)

    canonical = ["a", "b", "c"]
    expected = {}
    for index, seed in enumerate(seeds.FUSION_SEEDS):
        directory = seeds._fusion_dir(root, seed)
        directory.mkdir(parents=True, exist_ok=True)
        scores = [0.10 * index + 0.01 * pos for pos in range(3)]
        expected[f"fusion_s{seed}"] = scores
        pd.DataFrame({"instance_id": canonical, "score": scores}).to_parquet(
            directory / "test_scores.parquet", index=False)
    for index, seed in enumerate(seeds.DEBERTA_SEEDS):
        directory = seeds._deberta_dir(root, seed)
        directory.mkdir(parents=True, exist_ok=True)
        scores = [0.50 + 0.10 * index + 0.01 * pos for pos in range(3)]
        expected[f"deberta_s{seed}"] = scores
        pd.DataFrame({"instance_id": canonical, "score": scores}).to_csv(
            directory / "scores_test.csv", index=False)

    seeds_json = root / "results" / "seeds.json"
    seeds_json.parent.mkdir(parents=True, exist_ok=True)
    seeds_json.write_text(json.dumps({"seeds": [42]}), encoding="utf-8")

    export_repro._seed_scores(root, out, strict=True)

    table = pd.read_csv(out / "seeds_test_scores.csv", dtype={"instance_id": str})
    assert list(table.columns) == [
        "instance_id",
        "fusion_s42", "fusion_s52", "fusion_s62", "fusion_s72", "fusion_s82",
        "deberta_s13", "deberta_s23", "deberta_s33", "deberta_s43", "deberta_s53",
    ]
    # Same row order as the unpaired frame (b, a, c), values aligned by id.
    assert table["instance_id"].tolist() == ["b", "a", "c"]
    order = [1, 0, 2]
    for column, scores in expected.items():
        assert table[column].tolist() == pytest.approx([scores[pos] for pos in order])
    assert json.loads((out / "seeds.json").read_text(encoding="utf-8")) == {"seeds": [42]}


def test_seed_scores_missing_seed_strict_raises_non_strict_skips(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    out = tmp_path / "out"
    out.mkdir(parents=True)
    frame = pd.DataFrame({"instance_id": ["a", "b"], "label": [1, 0]})
    _patch_frame(monkeypatch, frame)
    monkeypatch.setattr(seeds, "FUSION_SEEDS", (42, 52))
    monkeypatch.setattr(seeds, "DEBERTA_SEEDS", (13,))
    monkeypatch.setattr(
        seeds, "_fusion_dir",
        lambda base, seed: base / "fusion" / f"s{seed}")
    monkeypatch.setattr(
        seeds, "_deberta_dir",
        lambda base, seed: base / "deberta" / f"s{seed}")

    directory = root / "fusion" / "s42"
    directory.mkdir(parents=True)
    pd.DataFrame({"instance_id": ["a", "b"], "score": [0.9, 0.1]}).to_parquet(
        directory / "test_scores.parquet", index=False)

    with pytest.raises(SystemExit, match=r"missing .*fusion.*s52.*test_scores\.parquet"):
        export_repro._seed_scores(root, out, strict=True)

    export_repro._seed_scores(root, out, strict=False)
    captured = capsys.readouterr().out
    assert "skipped" in captured and "test_scores.parquet" in captured
    table = pd.read_csv(out / "seeds_test_scores.csv", dtype={"instance_id": str})
    assert list(table.columns) == ["instance_id", "fusion_s42"]
    assert table["fusion_s42"].tolist() == pytest.approx([0.9, 0.1])
