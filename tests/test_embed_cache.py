"""Tests for the fusion.embed sentence-cache guards.

fusion.embed imports SentenceTransformer at module scope, so the module import
is skipped when sentence-transformers is unavailable; no model is ever loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("sentence_transformers")

from fusion import embed  # noqa: E402

TEXTS = [
    "click the link now.",
    "verify your account immediately!",
    "the meeting moved to friday.",
]
IDS = np.asarray(["i0", "i1", "i2"], dtype=np.str_)
OFFSETS = np.asarray([0, 2, 3, 6], dtype=np.int64)


def write_cache(
    path: Path,
    texts: list[str] | None = None,
    *,
    model_name: str = embed.MODEL_NAME,
    cache_version: int = embed.CACHE_VERSION,
    instance_ids: np.ndarray = IDS,
    offsets: np.ndarray = OFFSETS,
    drop_key: str | None = None,
) -> Path:
    """Write a cache file in exactly the format embed_sentences produces."""
    texts = TEXTS if texts is None else texts
    vectors = np.arange(6 * embed.SEMANTIC_WIDTH, dtype=np.float16).reshape(6, embed.SEMANTIC_WIDTH) \
        if hasattr(embed, "SEMANTIC_WIDTH") else np.zeros((6, 384), dtype=np.float16)
    payload = {
        "vectors": vectors,
        "row_offsets": offsets,
        "instance_ids": instance_ids,
        "text_sha1": embed._text_hashes(texts),
        "model_name": np.asarray(model_name),
        "cache_version": np.asarray(cache_version, dtype=np.int64),
    }
    if drop_key is not None:
        payload.pop(drop_key)
    np.savez(path, **payload)
    return path


def test_text_hashes_are_deterministic_and_sensitive():
    first = embed._text_hashes(TEXTS)
    second = embed._text_hashes(list(TEXTS))
    assert np.array_equal(first, second)
    assert first.shape == (len(TEXTS),)
    assert all(len(value) == 40 for value in first.tolist())
    assert len(set(first.tolist())) == len(TEXTS)
    changed = embed._text_hashes([TEXTS[0], TEXTS[1].upper(), TEXTS[2]])
    assert changed[0] == first[0]
    assert changed[2] == first[2]
    assert changed[1] != first[1]


def test_cache_matches_accepts_a_matching_cache(tmp_path):
    path = write_cache(tmp_path / "cache.npz")
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is True


def test_cache_matches_rejects_changed_text(tmp_path):
    path = write_cache(tmp_path / "cache.npz")
    changed = [TEXTS[0], TEXTS[1] + " please", TEXTS[2]]
    assert embed._cache_matches(path, IDS, embed._text_hashes(changed)) is False


def test_cache_matches_rejects_a_different_model(tmp_path):
    path = write_cache(tmp_path / "cache.npz", model_name="sentence-transformers/other-model")
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False


def test_cache_matches_rejects_a_different_cache_version(tmp_path):
    path = write_cache(tmp_path / "cache.npz", cache_version=embed.CACHE_VERSION + 1)
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False


def test_cache_matches_rejects_different_instance_ids(tmp_path):
    path = write_cache(tmp_path / "cache.npz", instance_ids=np.asarray(["i0", "i1", "i9"], dtype=np.str_))
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False


def test_cache_matches_rejects_bad_offsets_and_missing_keys(tmp_path):
    path = write_cache(tmp_path / "cache.npz", offsets=np.asarray([0, 2, 3, 5], dtype=np.int64))
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False
    path = write_cache(tmp_path / "cache.npz", offsets=np.asarray([1, 2, 3, 6], dtype=np.int64))
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False
    path = write_cache(tmp_path / "cache.npz", drop_key="text_sha1")
    assert embed._cache_matches(path, IDS, embed._text_hashes(TEXTS)) is False


def test_cache_matches_rejects_an_absent_file(tmp_path):
    missing = tmp_path / "absent.npz"
    assert not missing.exists()
    assert embed._cache_matches(missing, IDS, embed._text_hashes(TEXTS)) is False
