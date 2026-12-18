"""Frozen sentence embeddings and sentence-level insertion targets."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from .features import sentence_spans, split_sentences


def SentenceTransformer(*args, **kwargs):  # noqa: N802 - same name as the class it builds
    """Build a sentence-transformers model; the package is imported only when a model is built."""
    from sentence_transformers import SentenceTransformer as _SentenceTransformer

    return _SentenceTransformer(*args, **kwargs)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 256
CACHE_VERSION = 1
_WHITESPACE_RE = re.compile(r"\s+")
_FILLER_STRIP = " \t\r\n.,;:!?\"'“”‘’"


def _normalise_sentence(sentence: str) -> str:
    normalized = _WHITESPACE_RE.sub(" ", sentence.strip().lower())
    return normalized.strip(_FILLER_STRIP)


def _text_hashes(texts: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts],
        dtype=np.str_,
    )


def _cache_matches(
    cache_path: Path,
    instance_ids: np.ndarray,
    hashes: np.ndarray,
) -> bool:
    if not cache_path.is_file():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            required = {
                "vectors", "row_offsets", "instance_ids",
                "text_sha1", "model_name", "cache_version",
            }
            if not required.issubset(cache.files):
                return False
            if cache["model_name"].item() != MODEL_NAME:
                return False
            if int(cache["cache_version"].item()) != CACHE_VERSION:
                return False
            if not np.array_equal(cache["instance_ids"].astype(str), instance_ids):
                return False
            if not np.array_equal(cache["text_sha1"].astype(str), hashes):
                return False
            offsets = cache["row_offsets"]
            if offsets.shape != (len(instance_ids) + 1,):
                return False
            if int(offsets[0]) != 0:
                return False
            if int(offsets[-1]) != cache["vectors"].shape[0]:
                return False
    except Exception:
        return False
    return True


def embed_sentences(frame: pd.DataFrame, cache_path: str | Path) -> Path:
    """Embed every sentence and cache flat float16 vectors plus row offsets."""
    cache_path = Path(cache_path)
    if "instance_id" not in frame.columns or "text_masked" not in frame.columns:
        raise KeyError("frame must contain instance_id and text_masked")
    instance_ids = np.asarray(
        frame["instance_id"].astype(str).tolist(),
        dtype=np.str_,
    )
    if len(set(instance_ids.tolist())) != len(instance_ids):
        raise ValueError("instance_id values must be unique")
    texts = frame["text_masked"].astype(str).tolist()
    hashes = _text_hashes(texts)
    if _cache_matches(cache_path, instance_ids, hashes):
        return cache_path

    sentence_rows = [split_sentences(text) for text in texts]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build the sentence-embedding cache")
    model = SentenceTransformer(MODEL_NAME, device="cuda")
    model.eval()
    model.float()
    flat_sentences = [
        sentence for row in sentence_rows for sentence in row
    ]
    if flat_sentences:
        vectors = model.encode(
            flat_sentences,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float16)
    else:
        dimension = int(model.get_sentence_embedding_dimension())
        vectors = np.zeros((0, dimension), dtype=np.float16)

    offsets = np.zeros(len(sentence_rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in sentence_rows], out=offsets[1:])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        vectors=vectors,
        row_offsets=offsets,
        instance_ids=instance_ids,
        text_sha1=hashes,
        model_name=np.asarray(MODEL_NAME),
        cache_version=np.asarray(CACHE_VERSION, dtype=np.int64),
    )
    del model
    torch.cuda.empty_cache()
    return cache_path


def load_sentence_embeddings(
    cache_path: str | Path,
    frame: pd.DataFrame | None = None,
) -> list[np.ndarray]:
    """Load the cache as one float32 array per row, optionally aligned to a frame."""
    cache_path = Path(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        vectors = cache["vectors"]
        offsets = cache["row_offsets"].astype(np.int64)
        instance_ids = cache["instance_ids"].astype(str).tolist()
    rows = [
        vectors[offsets[index]:offsets[index + 1]].astype(np.float32)
        for index in range(len(instance_ids))
    ]
    if frame is None:
        return rows
    if "instance_id" not in frame.columns:
        raise KeyError("frame must contain instance_id")
    index_by_id = {
        identifier: index for index, identifier in enumerate(instance_ids)
    }
    requested = frame["instance_id"].astype(str).tolist()
    missing = [
        identifier for identifier in requested
        if identifier not in index_by_id
    ]
    if missing:
        raise KeyError(f"Missing {len(missing)} instance_id values from the cache")
    return [rows[index_by_id[identifier]] for identifier in requested]


def _parse_insert_span(value: object) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    try:
        array = np.asarray(value, dtype=np.int64).ravel()
    except (TypeError, ValueError):
        return None
    if array.size < 2:
        return None
    start, end = int(array[0]), int(array[1])
    if end <= start:
        return None
    return start, end


def filler_sentences(frame: pd.DataFrame, n_filler: int) -> set[str]:
    """Sentences in at least N training insertions of both classes."""
    if n_filler < 1:
        raise ValueError("n_filler must be at least 1")
    if "insert_masked" not in frame.columns or "label" not in frame.columns:
        raise KeyError("frame must contain insert_masked and label")
    attack: Counter[str] = Counter()
    benign: Counter[str] = Counter()
    for text, label in zip(frame["insert_masked"], frame["label"]):
        if not isinstance(text, str):
            continue
        sentences = {
            sentence for sentence in (
                _normalise_sentence(part) for part in split_sentences(text)
            ) if sentence
        }
        counter = attack if int(label) == 1 else benign
        counter.update(sentences)
    return {
        sentence for sentence in attack.keys() & benign.keys()
        if attack[sentence] >= n_filler and benign[sentence] >= n_filler
    }


def sentence_insertion_targets(
    frame: pd.DataFrame,
    n_filler: int,
    fillers: set[str] | None = None,
) -> list[np.ndarray]:
    """0/1 sentence targets from insert_span_masked, excluding filler sentences.

    The target marks insertion overlap. Callers that train an attack-only H-sent
    head can zero the rows whose label is benign.
    """
    if "text_masked" not in frame.columns:
        raise KeyError("frame must contain text_masked")
    if "insert_span_masked" not in frame.columns:
        raise KeyError("frame must contain insert_span_masked")
    if fillers is None:
        fillers = filler_sentences(frame, n_filler)
    targets: list[np.ndarray] = []
    for text, span in zip(frame["text_masked"], frame["insert_span_masked"]):
        text = "" if text is None else str(text)
        spans = sentence_spans(text)
        target = np.zeros(len(spans), dtype=np.int8)
        parsed = _parse_insert_span(span)
        if parsed is not None:
            insert_start, insert_end = parsed
            for index, (left, right) in enumerate(spans):
                if right <= insert_start or left >= insert_end:
                    continue
                sentence = _normalise_sentence(text[left:right])
                if sentence and sentence not in fillers:
                    target[index] = 1
        targets.append(target)
    return targets


__all__ = [
    "EMBEDDING_BATCH_SIZE",
    "MODEL_NAME",
    "embed_sentences",
    "filler_sentences",
    "load_sentence_embeddings",
    "sentence_insertion_targets",
]