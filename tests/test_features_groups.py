"""Tests for fusion.features (TF-IDF, structural view, sentence split) and groups."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.features import (  # noqa: E402
    build_tfidf,
    sentence_spans,
    split_sentences,
    structural_matrix,
    transform,
)
from fusion.groups import leakage_groups, make_cv_splits  # noqa: E402
from fusion.model import STRUCTURAL_DIM  # noqa: E402

TRAIN_TEXTS = [
    "please verify your account immediately at <URL> and reset your password",
    "verify your account now and reset your password immediately",
    "the quarterly report summary is available inside the archive folder",
    "the archive folder holds every quarterly report summary",
]
TRAIN_LABELS = [1, 1, 0, 0]
HELD_OUT = "plutonium zeppelin unicorn"


def _group_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pair_id": ["p0", "p1", "p2", "p3", "p4", "p5", "p6"],
            "label": [1, 1, 0, 0, 1, 0, 0],
            "seed_id": ["S-1", "S-1", None, None, "S-2", None, None],
            "benign_root_id": [None, None, "R-1", "R-1", None, "R-2", "R-2"],
            "text_masked": [
                "click the link to verify your account now",
                "different wording inside the same seed family",
                "a benign invoice summary from the portal",
                "another benign message about the portal",
                "click the link to verify your account now",
                "meeting notes for the design review today",
                "lunch plans for the team tomorrow afternoon",
            ],
        }
    )


def test_tfidf_vocabulary_comes_from_training_rows_only():
    fitted = build_tfidf(TRAIN_TEXTS, TRAIN_LABELS)
    assert fitted.n_features > 0
    vocabulary = fitted.vectorizer.vocabulary_
    assert "plutonium" not in vocabulary
    assert "zeppelin" not in vocabulary
    held_out = transform(fitted, [HELD_OUT])
    assert held_out.shape == (1, fitted.n_features)
    assert held_out.nnz == 0
    trained = fitted.transform(TRAIN_TEXTS)
    assert trained.shape == (len(TRAIN_TEXTS), fitted.n_features)


def test_structural_matrix_shape_and_finiteness():
    texts = ["Click <URL> now to verify your account!", "", "plain benign note", None]
    matrix = structural_matrix(texts)
    assert STRUCTURAL_DIM == 30
    assert matrix.shape == (len(texts), STRUCTURAL_DIM)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    empty = structural_matrix([""])
    assert empty.shape == (1, STRUCTURAL_DIM)
    assert np.isfinite(empty).all()
    assert structural_matrix([]).shape == (0, STRUCTURAL_DIM)


def test_split_sentences_and_spans():
    text = "Click the link now. Your account is locked! Verify it immediately?"
    sentences = split_sentences(text)
    spans = sentence_spans(text)
    assert sentences == [
        "Click the link now.",
        "Your account is locked!",
        "Verify it immediately?",
    ]
    assert len(spans) == len(sentences) == 3
    for (left, right), sentence in zip(spans, sentences):
        assert 0 <= left < right <= len(text)
        assert " ".join(text[left:right].split()) == sentence


def test_leakage_groups_link_seeds_roots_and_identical_texts():
    frame = _group_frame()
    groups = leakage_groups(frame)
    assert len(groups) == len(frame)
    assert groups.min() >= 0
    distinct = np.unique(groups)
    assert distinct.tolist() == list(range(len(distinct)))
    assert groups[0] == groups[1]  # shared seed_id
    assert groups[2] == groups[3]  # shared benign_root_id
    assert groups[0] == groups[4]  # identical text across different seeds
    assert groups[5] == groups[6]  # shared benign_root_id
    assert len(distinct) == 3


def test_leakage_groups_require_the_expected_columns():
    with pytest.raises(ValueError, match="pair_id"):
        leakage_groups(_group_frame().drop(columns=["pair_id"]))
    with pytest.raises(KeyError, match="text_masked"):
        leakage_groups(_group_frame().drop(columns=["text_masked"]))
    with pytest.raises(KeyError, match="seed_id"):
        leakage_groups(_group_frame().drop(columns=["seed_id"]))


def test_make_cv_splits_keep_groups_on_one_side():
    groups = np.repeat(np.arange(20), 4)
    labels = np.tile([1, 1, 0, 0], 20)
    frame = pd.DataFrame({"label": labels})
    splits = make_cv_splits(frame, groups, n_splits=4, seeds=(42, 52))
    assert len(splits) == 8
    for seed, fold, train_index, validation_index in splits:
        assert set(seed for seed in [seed]).issubset({42, 52})
        train_groups = set(np.unique(groups[train_index]).tolist())
        validation_groups = set(np.unique(groups[validation_index]).tolist())
        assert train_groups.isdisjoint(validation_groups), (seed, fold)
        assert set(train_index.tolist()).isdisjoint(validation_index.tolist())
        assert len(train_index) + len(validation_index) == len(frame)


def test_make_cv_splits_validate_arguments():
    frame = pd.DataFrame({"label": np.tile([1, 0], 20)})
    groups = np.repeat(np.arange(20), 2)
    with pytest.raises(ValueError):
        make_cv_splits(frame, groups, n_splits=1)
    with pytest.raises(ValueError):
        make_cv_splits(frame, groups[:5], n_splits=2, seeds=(42,))
