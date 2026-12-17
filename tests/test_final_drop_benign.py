"""Tests for fusion.final's bundle subset / drop-benign-kinds helpers.

Small synthetic bundle only. ``fusion.final`` is imported inside the
test helpers, not at module level, so collecting this file does not
import any dataset module.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _final_helpers():
    from fusion.final import (
        _drop_benign_kinds,
        _output_dir,
        _parse_drop_benign_kinds,
        _subset_bundle,
    )

    return _drop_benign_kinds, _output_dir, _parse_drop_benign_kinds, _subset_bundle


def _bundle():
    frame = pd.DataFrame({
        "instance_id": ["i0", "i1", "i2", "i3", "i4"],
        "label": [1, 0, 0, 1, 0],
        "benign_kind": ["", "clean", "hard_ai_note", "hard_ai_note",
                        "hard_instruction"],
    })
    return {
        "frame": frame,
        "texts": np.array(["t0", "t1", "t2", "t3", "t4"], dtype=object),
        "sentences": [np.full((1, 2), float(i)) for i in range(5)],
        "structural": np.arange(10, dtype=np.float64).reshape(5, 2),
        "labels": np.array([1, 0, 0, 1, 0], dtype=np.int64),
        "groups": np.array(["g0", "g1", "g2", "g3", "g4"], dtype=object),
    }


def test_subset_bundle_keeps_every_entry_aligned():
    _drop, _out, _parse, subset = _final_helpers()
    kept = subset(_bundle(), [3, 1])
    assert kept["frame"]["instance_id"].tolist() == ["i3", "i1"]
    assert kept["frame"].index.tolist() == [0, 1]
    assert kept["texts"].tolist() == ["t3", "t1"]
    assert [float(row[0, 0]) for row in kept["sentences"]] == [3.0, 1.0]
    assert kept["structural"].tolist() == [[6.0, 7.0], [2.0, 3.0]]
    assert kept["labels"].tolist() == [1, 0]
    assert kept["groups"].tolist() == ["g3", "g1"]


def test_drop_benign_kinds_drops_only_benign_rows_of_those_kinds():
    drop, _out, _parse, _subset = _final_helpers()
    kept, n_dropped = drop(_bundle(), ["hard_ai_note"])
    # i2 is benign hard_ai_note and goes; i3 is an attack row and stays
    # even though its benign_kind matches.
    assert kept["frame"]["instance_id"].tolist() == ["i0", "i1", "i3", "i4"]
    assert kept["labels"].tolist() == [1, 0, 1, 0]
    assert n_dropped == 1


def test_drop_benign_kinds_multiple_kinds_and_empty_list():
    drop, _out, _parse, _subset = _final_helpers()
    kept, n_dropped = drop(_bundle(), ["hard_ai_note", "hard_instruction"])
    assert kept["frame"]["instance_id"].tolist() == ["i0", "i1", "i3"]
    assert n_dropped == 2
    kept, n_dropped = drop(_bundle(), [])
    assert kept["frame"]["instance_id"].tolist() == ["i0", "i1", "i2", "i3", "i4"]
    assert n_dropped == 0


def test_drop_benign_kinds_unknown_kind_raises():
    drop, _out, _parse, _subset = _final_helpers()
    with pytest.raises(ValueError, match="do not occur"):
        drop(_bundle(), ["no_such_kind"])


def test_parse_drop_benign_kinds():
    _drop, _out, parse, _subset = _final_helpers()
    assert parse("") == []
    assert parse(None) == []
    assert parse("hard_ai_note") == ["hard_ai_note"]
    assert parse(" hard_ai_note, hard_instruction ,,") == [
        "hard_ai_note", "hard_instruction"]


def test_output_dir_default_locations():
    _drop, output_dir, _parse, _subset = _final_helpers()
    default = Path("runs/final")
    assert output_dir("fusion_P4k1", default) == Path("runs/final/fusion_P4k1")
    assert output_dir("fusion_P4k1", default, train_only=True) == Path(
        "runs/final_trainonly/fusion_P4k1")
    assert output_dir("fusion_P4k1", default,
                      dropped_kinds=["hard_ai_note"]) == Path(
        "runs/label_sensitivity/fusion/fusion_P4k1")
    assert output_dir("fusion_P4k1", default, train_only=True,
                      dropped_kinds=["hard_ai_note"]) == Path(
        "runs/label_sensitivity/fusion/fusion_P4k1")
    assert output_dir("fusion_P4k1", Path("somewhere/else"),
                      dropped_kinds=["hard_ai_note"]) == Path(
        "somewhere/else/fusion_P4k1")
