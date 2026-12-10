"""Leakage groups and grouped cross-validation (Section VI-B)."""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

NEAR_DUPLICATE_THRESHOLD = 0.985
NEAR_DUPLICATE_LENGTH_RATIO = 0.85
NEAR_DUPLICATE_CHUNK_SIZE = 2000
MAX_GROUP_SHARE = 0.10  # amendment A2 (TRAINING_PLAN.md Appendix D)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    value = "" if text is None else str(text)
    value = unicodedata.normalize("NFKC", value).lower()
    return _WHITESPACE_RE.sub(" ", value).strip()


def _char_tfidf(texts: Sequence[str]) -> csr_matrix:
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(5, 5),
        lowercase=False,
        dtype=np.float32,
        norm="l2",
    )
    return vectorizer.fit_transform(texts).tocsr()


def _length_ratio_ok(left: int, right: int, ratio: float) -> bool:
    if left <= 0 or right <= 0:
        return False
    return min(left, right) / max(left, right) >= ratio


def near_duplicate_pairs(
    texts: Sequence[object],
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    length_ratio: float = NEAR_DUPLICATE_LENGTH_RATIO,
    chunk_size: int = NEAR_DUPLICATE_CHUNK_SIZE,
) -> list[tuple[int, int, float]]:
    """Within-set char-5-gram near-duplicate pairs, computed in row chunks."""
    normalized = [normalize_text(text) for text in texts]
    count = len(normalized)
    if count < 2 or not any(normalized):
        return []
    lengths = np.asarray([len(text) for text in normalized], dtype=np.int64)
    matrix = _char_tfidf(normalized)
    pairs: list[tuple[int, int, float]] = []
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        similarities = (matrix[start:stop] @ matrix.T).tocsr()
        for local in range(stop - start):
            row = start + local
            row_start = similarities.indptr[local]
            row_end = similarities.indptr[local + 1]
            columns = similarities.indices[row_start:row_end]
            values = similarities.data[row_start:row_end]
            candidates = np.flatnonzero(
                (columns > row) & (values >= threshold)
            )
            for position in candidates:
                column = int(columns[position])
                if _length_ratio_ok(
                    int(lengths[row]),
                    int(lengths[column]),
                    length_ratio,
                ):
                    pairs.append((row, column, float(values[position])))
    return pairs


def cross_near_duplicate_pairs(
    left_texts: Sequence[object],
    right_texts: Sequence[object],
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    length_ratio: float = NEAR_DUPLICATE_LENGTH_RATIO,
    chunk_size: int = NEAR_DUPLICATE_CHUNK_SIZE,
) -> list[tuple[int, int, float]]:
    """Char-5-gram near-duplicate pairs between two text collections."""
    left = [normalize_text(text) for text in left_texts]
    right = [normalize_text(text) for text in right_texts]
    if not left or not right or not any(left) or not any(right):
        return []
    left_lengths = np.asarray([len(text) for text in left], dtype=np.int64)
    right_lengths = np.asarray([len(text) for text in right], dtype=np.int64)
    matrix = _char_tfidf(left + right)
    left_matrix = matrix[:len(left)]
    right_matrix = matrix[len(left):]
    pairs: list[tuple[int, int, float]] = []
    for start in range(0, len(left), chunk_size):
        stop = min(start + chunk_size, len(left))
        similarities = (left_matrix[start:stop] @ right_matrix.T).tocsr()
        for local in range(stop - start):
            row = start + local
            row_start = similarities.indptr[local]
            row_end = similarities.indptr[local + 1]
            columns = similarities.indices[row_start:row_end]
            values = similarities.data[row_start:row_end]
            candidates = np.flatnonzero(values >= threshold)
            for position in candidates:
                column = int(columns[position])
                if _length_ratio_ok(
                    int(left_lengths[row]),
                    int(right_lengths[column]),
                    length_ratio,
                ):
                    pairs.append((row, column, float(values[position])))
    return pairs


class _UnionFind:
    __slots__ = ("parent", "size")

    def __init__(self, count: int) -> None:
        self.parent = np.arange(count, dtype=np.int64)
        self.size = np.ones(count, dtype=np.int64)

    def find(self, item: int) -> int:
        parent = self.parent
        root = int(item)
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[item]) != item:
            next_item = int(parent[item])
            parent[item] = root
            item = next_item
        return root

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def _union_by_key(
    union_find: _UnionFind,
    frame: pd.DataFrame,
    mask: np.ndarray,
    column: str,
) -> None:
    first: dict[str, int] = {}
    values = frame[column]
    for index in np.flatnonzero(mask):
        value = values.iloc[int(index)]
        if pd.isna(value):
            continue
        key = str(value)
        if not key:
            continue
        if key in first:
            union_find.union(first[key], int(index))
        else:
            first[key] = int(index)


def _pair_values(frame: pd.DataFrame) -> pd.Series:
    if "pair_id" not in frame.columns:
        raise ValueError(
            "A 'pair_id' column is required to keep identical-text and "
            "near-duplicate links out of matched twin pairs."
        )
    return frame["pair_id"]


def _same_pair(pair_values: pd.Series, left: int, right: int) -> bool:
    left_value = pair_values.iloc[int(left)]
    right_value = pair_values.iloc[int(right)]
    if pd.isna(left_value) or pd.isna(right_value):
        return False
    left_key = str(left_value)
    right_key = str(right_value)
    if not left_key or not right_key:
        return False
    return left_key == right_key


def _identical_text_edges(
    pair_values: pd.Series,
    normalized: Sequence[str],
) -> tuple[list[tuple[int, int]], int]:
    edges: list[tuple[int, int]] = []
    skipped = 0
    first_text: dict[str, int] = {}
    for index, text in enumerate(normalized):
        if not text:
            continue
        if text in first_text:
            first = first_text[text]
            if _same_pair(pair_values, first, index):
                skipped += 1
            else:
                edges.append((first, index))
        else:
            first_text[text] = index
    return edges, skipped


def _near_duplicate_edges(
    pair_values: pd.Series,
    near_pairs: Sequence[tuple[int, int, float]],
) -> tuple[list[tuple[int, int]], int]:
    edges: list[tuple[int, int]] = []
    skipped = 0
    for left, right, _similarity in near_pairs:
        left_index = int(left)
        right_index = int(right)
        if _same_pair(pair_values, left_index, right_index):
            skipped += 1
        else:
            edges.append((left_index, right_index))
    return edges, skipped


def leakage_groups(
    frame: pd.DataFrame,
    near_pairs: Sequence[tuple[int, int, float]] | None = None,
) -> np.ndarray:
    """Union-find groups from the four Section VI-B criteria.

    Identical-text and near-duplicate links are not drawn between the rows of
    one matched twin pair (amendment A1).
    """
    pair_values = _pair_values(frame)
    required = {"label", "seed_id", "benign_root_id", "text_masked"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing columns for leakage groups: {sorted(missing)}")
    count = len(frame)
    if count == 0:
        return np.zeros(0, dtype=np.int64)

    labels = frame["label"].to_numpy()
    union_find = _UnionFind(count)
    _union_by_key(union_find, frame, labels == 1, "seed_id")
    _union_by_key(union_find, frame, labels == 0, "benign_root_id")

    normalized = [normalize_text(text) for text in frame["text_masked"]]
    identical_edges, _ = _identical_text_edges(pair_values, normalized)
    for left, right in identical_edges:
        union_find.union(left, right)

    if near_pairs is None:
        near_pairs = near_duplicate_pairs(normalized)
    near_edges, _ = _near_duplicate_edges(pair_values, near_pairs)
    for left, right in near_edges:
        union_find.union(left, right)

    roots = np.asarray(
        [union_find.find(index) for index in range(count)],
        dtype=np.int64,
    )
    _, groups = np.unique(roots, return_inverse=True)
    return groups.astype(np.int64)


def group_report(
    frame: pd.DataFrame,
    groups: Sequence[int] | np.ndarray,
    fail_closed: bool = True,
) -> dict[str, object]:
    """Group counts, size distribution and the 5% fail-closed gate.

    ``text_edges`` recomputes the identical-text and near-duplicate links on
    the frame and records how many were applied and how many were skipped
    because they joined matched twins.
    """
    group_ids = np.asarray(groups, dtype=np.int64)
    if group_ids.ndim != 1 or len(group_ids) != len(frame):
        raise ValueError("groups must be a 1-D array with one id per row")
    count = len(group_ids)
    if count == 0:
        return {
            "counts": {"rows": 0, "groups": 0, "singleton_groups": 0},
            "size_distribution": {
                "min": 0, "max": 0, "mean": 0.0, "median": 0.0,
                "p90": 0.0, "p95": 0.0, "p99": 0.0,
                "size_2_to_5": 0, "size_6_to_10": 0,
                "size_11_to_50": 0, "size_over_50": 0,
            },
            "largest_group_size": 0,
            "largest_group_share": 0.0,
            "largest_group_attack_rows": 0,
            "largest_group_benign_rows": 0,
            "check_passed": True,
            "text_edges": {
                "identical_text": {"applied": 0, "skipped_twins": 0},
                "near_duplicate": {"applied": 0, "skipped_twins": 0},
            },
        }
    if int(group_ids.min()) < 0:
        raise ValueError("groups must be non-negative")

    pair_values = _pair_values(frame)
    if "text_masked" not in frame.columns:
        raise KeyError("Missing columns for group report: ['text_masked']")
    normalized = [normalize_text(text) for text in frame["text_masked"]]
    identical_edges, identical_skipped = _identical_text_edges(
        pair_values,
        normalized,
    )
    near_edges, near_skipped = _near_duplicate_edges(
        pair_values,
        near_duplicate_pairs(normalized),
    )

    raw_sizes = np.bincount(group_ids)
    sizes = raw_sizes[raw_sizes > 0]
    largest_index = int(np.argmax(raw_sizes))
    largest_size = int(raw_sizes[largest_index])
    largest_share = largest_size / count
    if "label" in frame.columns:
        labels = frame["label"].to_numpy()
        largest_attack = int((labels[group_ids == largest_index] == 1).sum())
    else:
        largest_attack = 0
    report: dict[str, object] = {
        "counts": {
            "rows": count,
            "groups": int(len(sizes)),
            "singleton_groups": int((sizes == 1).sum()),
        },
        "size_distribution": {
            "min": int(sizes.min()),
            "max": int(sizes.max()),
            "mean": float(sizes.mean()),
            "median": float(np.median(sizes)),
            "p90": float(np.percentile(sizes, 90)),
            "p95": float(np.percentile(sizes, 95)),
            "p99": float(np.percentile(sizes, 99)),
            "size_2_to_5": int(((sizes >= 2) & (sizes <= 5)).sum()),
            "size_6_to_10": int(((sizes >= 6) & (sizes <= 10)).sum()),
            "size_11_to_50": int(((sizes >= 11) & (sizes <= 50)).sum()),
            "size_over_50": int((sizes > 50).sum()),
        },
        "largest_group_size": largest_size,
        "largest_group_share": float(largest_share),
        "largest_group_attack_rows": largest_attack,
        "largest_group_benign_rows": largest_size - largest_attack,
        "check_passed": bool(largest_share <= MAX_GROUP_SHARE),
        "text_edges": {
            "identical_text": {
                "applied": len(identical_edges),
                "skipped_twins": identical_skipped,
            },
            "near_duplicate": {
                "applied": len(near_edges),
                "skipped_twins": near_skipped,
            },
        },
    }
    if fail_closed and largest_share > MAX_GROUP_SHARE:
        raise ValueError(
            f"Largest leakage group holds {largest_share:.2%} of {count} rows; "
            f"the limit is {MAX_GROUP_SHARE:.0%}."
        )
    return report


def make_cv_splits(
    frame: pd.DataFrame,
    groups: Sequence[int] | np.ndarray,
    n_splits: int = 5,
    seeds: Sequence[int] = (42, 52, 62, 72, 82),
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """StratifiedGroupKFold over the five seeds, asserting group disjointness."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    labels = frame["label"].to_numpy()
    group_ids = np.asarray(groups, dtype=np.int64)
    if len(group_ids) != len(frame):
        raise ValueError("groups must have one id per row")
    dummy = np.zeros((len(frame), 1), dtype=np.uint8)
    splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for seed in seeds:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=int(seed),
        )
        for fold, (train_index, validation_index) in enumerate(
            splitter.split(dummy, labels, group_ids)
        ):
            train_index = train_index.astype(np.int64)
            validation_index = validation_index.astype(np.int64)
            overlap = np.intersect1d(
                group_ids[train_index],
                group_ids[validation_index],
            )
            if overlap.size:
                raise AssertionError(
                    f"Group leakage in seed {seed}, fold {fold}: {overlap[:5]}"
                )
            splits.append(
                (int(seed), int(fold), train_index, validation_index)
            )
    return splits


__all__ = [
    "MAX_GROUP_SHARE",
    "NEAR_DUPLICATE_CHUNK_SIZE",
    "NEAR_DUPLICATE_LENGTH_RATIO",
    "NEAR_DUPLICATE_THRESHOLD",
    "cross_near_duplicate_pairs",
    "group_report",
    "leakage_groups",
    "make_cv_splits",
    "near_duplicate_pairs",
    "normalize_text",
]
