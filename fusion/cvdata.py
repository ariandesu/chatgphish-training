"""Fold-safe development bundle and pooled semantic views for the baselines.

``load_dev_bundle`` loads the pooled development frame once, with its MiniLM
sentence embeddings aligned to the frame order through ``instance_id``.
``fold_features`` fits the structural scaler and the TF-IDF selector on the
training rows only. ``pooled`` produces the P1 mean, P2 max and P3 mean+max
semantic views consumed by the logistic-regression baselines.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from .data import FORBIDDEN_INPUTS, load_dev, model_text
from .embed import load_sentence_embeddings
from .features import build_tfidf, structural_matrix, transform
from .groups import leakage_groups

POOLED_KINDS: tuple[str, ...] = ("P1", "P2", "P3")


def load_dev_bundle(cache_dir: str | Path) -> dict[str, Any]:
    """Load the dev frame with aligned embeddings, structural view and groups."""
    frame, _ = load_dev()
    texts = model_text(frame).to_numpy()
    sentences = load_sentence_embeddings(Path(cache_dir) / "dev.npz", frame)
    if len(sentences) != len(frame):
        raise ValueError("Sentence embeddings are not aligned to the dev frame")
    return {
        "frame": frame,
        "texts": texts,
        "sentences": sentences,
        "structural": structural_matrix(texts),
        "labels": frame["label"].to_numpy(dtype=np.int64),
        "groups": leakage_groups(frame),
    }


def fold_features(
    bundle: dict[str, Any],
    train_idx: Sequence[int],
    val_idx: Sequence[int],
) -> dict[str, np.ndarray]:
    """Fit the scaler and TF-IDF on ``train_idx`` only, then transform both."""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    structural = bundle["structural"]
    texts = bundle["texts"]
    labels = bundle["labels"]

    scaler = StandardScaler()
    scaler.fit(structural[train_idx])
    tfidf = build_tfidf(texts[train_idx], labels[train_idx])
    return {
        "structural_train": np.asarray(
            scaler.transform(structural[train_idx]), dtype=np.float32
        ),
        "structural_val": np.asarray(
            scaler.transform(structural[val_idx]), dtype=np.float32
        ),
        "lexical_train": np.asarray(
            transform(tfidf, texts[train_idx]).toarray(), dtype=np.float32
        ),
        "lexical_val": np.asarray(
            transform(tfidf, texts[val_idx]).toarray(), dtype=np.float32
        ),
        "train_idx": train_idx,
        "val_idx": val_idx,
    }


def pooled(arrays: Sequence[np.ndarray], kind: str) -> np.ndarray:
    """Pool per-row sentence embeddings: P1 mean, P2 max, P3 mean+max."""
    kind = kind.upper()
    if kind not in POOLED_KINDS:
        raise ValueError(f"kind must be one of {POOLED_KINDS}, got {kind!r}")
    rows = [np.asarray(array, dtype=np.float32) for array in arrays]
    if not rows:
        raise ValueError("pooled() needs at least one row")
    dimension = int(rows[0].shape[-1])
    width = dimension * (2 if kind == "P3" else 1)
    result = np.zeros((len(rows), width), dtype=np.float32)
    for index, row in enumerate(rows):
        if row.ndim != 2 or row.shape[1] != dimension:
            raise ValueError("Every embedding row must share one dimension")
        if row.shape[0] == 0:
            continue
        if kind == "P1":
            result[index] = row.mean(axis=0)
        elif kind == "P2":
            result[index] = row.max(axis=0)
        else:
            result[index, :dimension] = row.mean(axis=0)
            result[index, dimension:] = row.max(axis=0)
    return result


def assert_no_forbidden(columns: Iterable[str]) -> None:
    """Raise if any Section III-B forbidden column is used as an input."""
    names = {str(column) for column in columns}
    offenders = sorted(names.intersection(FORBIDDEN_INPUTS))
    if offenders:
        raise ValueError(f"Forbidden model inputs present: {offenders}")


__all__ = [
    "POOLED_KINDS",
    "assert_no_forbidden",
    "fold_features",
    "load_dev_bundle",
    "pooled",
]
