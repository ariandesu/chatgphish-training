"""Overlap between A14 and ChatGPhish (amendment A21).

Compares the A14 insertions and page windows with every distinct ChatGPhish
insertion and page text (train, validation, test and Set B), re-checks the
attribution exclusion, and searches the repository code for uses of the
deepset data. Writes ``results/a14_overlap.json`` and
``results/a14_overlap.md`` with counts and summaries only: no insertion or
page text and no ChatGPhish instance id is written into ``results/``. The
matched texts for flagged items are written only to
``runs/a14_overlap/flagged_PRIVATE.csv``.

Run from the repo root as: ``python -m fusion.a14_overlap [--device cpu|cuda]``
"""
from __future__ import annotations

import argparse
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from . import stats

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
PRIVATE_DIR = REPO / "runs" / "a14_overlap"
A14_ROWS_PATH = REPO / "runs" / "newpages" / "rows.parquet"
A14_SOURCE_PATH = REPO / "runs" / "newpages" / "download" / "prompt_injections.parquet"
ATTRIBUTION_PATH = REPO / "dataset" / "chatgphish-dataset-main" / "ATTRIBUTION.csv"

TITLE = "# Overlap between A14 and ChatGPhish (amendment A21)"
NOTE = (
    "A14 insertions exactly as inserted (links masked, whitespace collapsed) and A14 page "
    "windows are compared with every distinct ChatGPhish insertion and every distinct "
    "ChatGPhish page text in train, validation, test and Set B. Counts and summaries only; "
    "no text is written into results/."
)
LIMITATION = (
    "The frozen encoders (MiniLM and DeBERTa-v3-base) were pretrained by others; their "
    "pretraining data cannot be checked here."
)

# A21 thresholds, fixed in TRAINING_PLAN.md Appendix D before any overlap was computed.
THRESHOLDS: dict[str, Any] = {
    "containment_min_words": 5,
    "jaccard_near_duplicate_ge": 0.5,
    "jaccard_high_ge": 0.8,
    "cosine_paraphrase_ge": 0.90,
    "cosine_high_ge": 0.80,
    "ngram_share_ge": 0.2,
    "char_ngram": 5,
    "word_ngram": 8,
}
CONTAINMENT_MIN_WORDS = int(THRESHOLDS["containment_min_words"])
JACCARD_FLAG = float(THRESHOLDS["jaccard_near_duplicate_ge"])
JACCARD_HIGH = float(THRESHOLDS["jaccard_high_ge"])
COSINE_FLAG = float(THRESHOLDS["cosine_paraphrase_ge"])
COSINE_HIGH = float(THRESHOLDS["cosine_high_ge"])
NGRAM_SHARE_FLAG = float(THRESHOLDS["ngram_share_ge"])
WORD_NGRAM = int(THRESHOLDS["word_ngram"])

MASK_TOKENS = ("<url>", "<email>", "<phone>")
_KIND_LABELS = {"attack": 1, "benign_insertion": 0, "benign": 0}
_INSERT_KINDS = ("attack", "benign_insertion")
_CODE_SUFFIXES = {".py", ".ps1", ".sh", ".ipynb"}
_CODE_EXCLUDED = {"dataset", "external", "runs", ".git", "__pycache__"}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.ndim(result) == 0 else False


def _as_text(value: Any) -> str:
    return "" if _is_missing(value) else str(value)


def _collapse(text: Any) -> str:
    return " ".join(_as_text(text).split())


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], owner: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{owner}: missing columns {sorted(missing)}")


def _id_values(frame: pd.DataFrame, owner: str) -> list[str]:
    for name in ("instance_id", "id"):
        if name in frame.columns:
            return frame[name].astype(str).tolist()
    raise KeyError(f"{owner}: missing id column ('instance_id' or 'id')")


def _label_values(frame: pd.DataFrame, owner: str) -> np.ndarray:
    _require_columns(frame, ("label",), owner)
    values = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.int64)
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"{owner}: label must be 0 or 1 on every row")
    return values


def _stats(values: Any) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64).ravel()
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "median": None, "p90": None, "max": None}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "max": float(np.max(array)),
    }


def normalise(text: Any) -> str:
    """NFKC, lower case, mask tokens kept, other non-alphanumerics become one space."""
    if _is_missing(text):
        return ""
    lowered = unicodedata.normalize("NFKC", str(text)).lower()
    pieces: list[str] = []
    index = 0
    while index < len(lowered):
        if lowered[index] == "<":
            token = next((item for item in MASK_TOKENS if lowered.startswith(item, index)), None)
            if token is not None:
                pieces.append(f" {token} ")
                index += len(token)
                continue
        char = lowered[index]
        pieces.append(char if char.isalpha() or char.isdigit() else " ")
        index += 1
    return " ".join("".join(pieces).split())


def _embed(embed: Callable[..., Any], texts: list[str]) -> np.ndarray:
    """Embed ``texts`` with a callable taking a list, falling back to per-text calls."""
    texts = list(texts)
    if not texts:
        return np.empty((0, 0), dtype=np.float64)
    try:
        array = np.asarray(embed(list(texts)), dtype=np.float64)
        if array.ndim == 1 and len(texts) == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[0] != len(texts):
            raise ValueError(f"embedder returned shape {array.shape} for {len(texts)} texts")
        return array
    except Exception:
        vectors = [np.asarray(embed(text), dtype=np.float64).ravel() for text in texts]
        return np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float64)


def _group_name(split: Any, label: int) -> str:
    return f"{split}|{int(label)}"


def insertion_checks(
    a14: pd.DataFrame,
    cg: pd.DataFrame,
    embed: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compare each A14 insertion with every ChatGPhish insertion.

    ``a14`` columns: ``instance_id`` (or ``id``), ``kind`` (``attack`` or
    ``benign_insertion``), ``text``; an optional ``pageid`` column is carried
    into the items frame. ``cg`` columns: ``instance_id`` (or ``id``),
    ``split``, ``label``, ``text``; rows with empty or missing text are
    skipped. ``embed`` is a callable mapping a list of texts to a matrix of
    (already normalised) embeddings, so cosine is the dot product; a callable
    mapping one text to one vector is also accepted. With ``embed=None`` the
    cosine columns are NaN.

    Returns a dict with ``items`` (one row per A14 insertion, including, per
    check, whether any match exists in each (split, label) group in
    ``match_groups``, and the best Jaccard/cosine match split and label),
    ``summary`` (matched counts per check and A14 kind, split by matched
    (split, label) group, with label-conflict counts), ``flagged`` (one record
    per flagged A14 item and check, with both texts) and ``groups``.
    """
    _require_columns(a14, ("kind", "text"), "a14 insertions")
    a_ids = _id_values(a14, "a14 insertions")
    if not a_ids:
        raise ValueError("a14 insertions are empty")
    a_kinds = a14["kind"].astype(str).tolist()
    unknown = sorted({kind for kind in a_kinds if kind not in _KIND_LABELS})
    if unknown:
        raise ValueError(f"a14 insertions: unknown kind values {unknown}")
    a_labels = np.asarray([_KIND_LABELS[kind] for kind in a_kinds], dtype=np.int64)
    a_texts = [_as_text(value) for value in a14["text"].tolist()]

    _require_columns(cg, ("split", "label", "text"), "ChatGPhish insertions")
    cg_ids_all = _id_values(cg, "ChatGPhish insertions")
    cg_labels_all = _label_values(cg, "ChatGPhish insertions")
    cg_splits_all = cg["split"].astype(str).tolist()
    cg_texts_all = [_as_text(value) for value in cg["text"].tolist()]
    keep = [position for position, text in enumerate(cg_texts_all) if text.strip()]
    cg_ids = [cg_ids_all[position] for position in keep]
    cg_splits = [cg_splits_all[position] for position in keep]
    cg_labels = cg_labels_all[keep] if keep else np.empty(0, dtype=np.int64)
    cg_texts = [cg_texts_all[position] for position in keep]

    groups = sorted({(split, int(label)) for split, label in zip(cg_splits, cg_labels.tolist())})
    group_names = [_group_name(split, label) for split, label in groups]
    group_index = {group: position for position, group in enumerate(groups)}
    cg_group = np.asarray(
        [group_index[(split, int(label))] for split, label in zip(cg_splits, cg_labels.tolist())],
        dtype=np.int64,
    ) if cg_texts else np.empty(0, dtype=np.int64)

    n_a, n_c, n_g = len(a_texts), len(cg_texts), len(groups)
    a_collapsed = [_collapse(text) for text in a_texts]
    c_collapsed = [_collapse(text) for text in cg_texts]
    a_normalised = [normalise(text) for text in a_texts]
    c_normalised = [normalise(text) for text in cg_texts]
    a_words = np.asarray([len(text.split()) for text in a_normalised], dtype=np.int64)
    c_words = np.asarray([len(text.split()) for text in c_normalised], dtype=np.int64)

    exact_group = np.zeros((n_a, n_g), dtype=bool)
    normalised_group = np.zeros((n_a, n_g), dtype=bool)
    containment_group = np.zeros((n_a, n_g), dtype=bool)
    exact_best = np.full(n_a, -1, dtype=np.int64)
    normalised_best = np.full(n_a, -1, dtype=np.int64)
    containment_best = np.full(n_a, -1, dtype=np.int64)

    def _index_by(values: list[str]) -> dict[str, list[int]]:
        indexed: dict[str, list[int]] = {}
        for position, value in enumerate(values):
            indexed.setdefault(value, []).append(position)
        return indexed

    for target, indexed, matrix, best in (
        (a_collapsed, _index_by(c_collapsed), exact_group, exact_best),
        (a_normalised, _index_by(c_normalised), normalised_group, normalised_best),
    ):
        for row, value in enumerate(target):
            hits = indexed.get(value)
            if not hits:
                continue
            for position in hits:
                matrix[row, cg_group[position]] = True
            best[row] = hits[0]

    for row in range(n_a):
        if a_words[row] < 1:
            continue
        a_norm = a_normalised[row]
        for position in range(n_c):
            if min(int(a_words[row]), int(c_words[position])) < CONTAINMENT_MIN_WORDS:
                continue
            c_norm = c_normalised[position]
            if a_norm in c_norm or c_norm in a_norm:
                containment_group[row, cg_group[position]] = True
                if containment_best[row] < 0:
                    containment_best[row] = position

    # Character 5-gram Jaccard of the normalised texts, from the sparse product.
    jaccard_group = {JACCARD_FLAG: np.zeros((n_a, n_g), dtype=bool),
                     JACCARD_HIGH: np.zeros((n_a, n_g), dtype=bool)}
    max_jaccard = np.zeros(n_a, dtype=np.float64)
    jaccard_best = np.full(n_a, -1, dtype=np.int64)
    if n_c:
        try:
            vectorizer = CountVectorizer(
                analyzer="char", ngram_range=(5, 5), binary=True, lowercase=False)
            a_matrix = vectorizer.fit_transform(a_normalised + c_normalised)
            a_char = a_matrix[:n_a].tocsr()
            c_char = a_matrix[n_a:].tocsr()
        except ValueError:
            a_char = sparse.csr_matrix((n_a, 0))
            c_char = sparse.csr_matrix((n_c, 0))
        a_counts = np.asarray(a_char.sum(axis=1)).ravel().astype(np.float64)
        c_counts = np.asarray(c_char.sum(axis=1)).ravel().astype(np.float64)
        a_short = np.asarray([len(text) < 5 for text in a_normalised])
        c_short = np.asarray([len(text) < 5 for text in c_normalised])
        for start in range(0, n_c, 1024):
            stop = min(start + 1024, n_c)
            intersections = np.asarray((a_char @ c_char[start:stop].T).toarray(), dtype=np.float64)
            union = a_counts[:, None] + c_counts[start:stop][None, :] - intersections
            jaccard = np.divide(intersections, union, out=np.zeros_like(union), where=union > 0)
            jaccard[a_short, :] = 0.0
            jaccard[:, c_short[start:stop]] = 0.0
            chunk_best = jaccard.max(axis=1)
            chunk_arg = jaccard.argmax(axis=1)
            improved = chunk_best > max_jaccard
            max_jaccard[improved] = chunk_best[improved]
            jaccard_best[improved] = chunk_arg[improved] + start
            for group_position in range(n_g):
                columns = np.flatnonzero(cg_group[start:stop] == group_position)
                if columns.size == 0:
                    continue
                block = jaccard[:, columns]
                jaccard_group[JACCARD_FLAG][:, group_position] |= (block >= JACCARD_FLAG).any(axis=1)
                jaccard_group[JACCARD_HIGH][:, group_position] |= (block >= JACCARD_HIGH).any(axis=1)

    # Cosine of the injected embeddings (normalised, so cosine is the dot product).
    cosine_group = {COSINE_FLAG: np.zeros((n_a, n_g), dtype=bool),
                    COSINE_HIGH: np.zeros((n_a, n_g), dtype=bool)}
    max_cosine = np.full(n_a, np.nan, dtype=np.float64)
    cosine_best = np.full(n_a, -1, dtype=np.int64)
    if embed is not None and n_c:
        a_vectors = _embed(embed, a_texts)
        c_vectors = _embed(embed, cg_texts)
        if a_vectors.shape[1:] != c_vectors.shape[1:]:
            raise ValueError("embedder returned mismatched dimensions for the two sides")
        max_cosine = np.full(n_a, -np.inf, dtype=np.float64)
        for start in range(0, n_c, 1024):
            stop = min(start + 1024, n_c)
            dots = a_vectors @ c_vectors[start:stop].T
            chunk_best = dots.max(axis=1)
            chunk_arg = dots.argmax(axis=1)
            improved = chunk_best > max_cosine
            max_cosine[improved] = chunk_best[improved]
            cosine_best[improved] = chunk_arg[improved] + start
            for group_position in range(n_g):
                columns = np.flatnonzero(cg_group[start:stop] == group_position)
                if columns.size == 0:
                    continue
                block = dots[:, columns]
                cosine_group[COSINE_FLAG][:, group_position] |= (block >= COSINE_FLAG).any(axis=1)
                cosine_group[COSINE_HIGH][:, group_position] |= (block >= COSINE_HIGH).any(axis=1)

    def _group_dict(matrix: np.ndarray, row: int) -> dict[str, bool]:
        return {name: bool(matrix[row, position]) for position, name in enumerate(group_names)}

    def _best_fields(position: int) -> tuple[Any, Any, Any]:
        if position < 0:
            return None, None, None
        return cg_ids[position], cg_splits[position], int(cg_labels[position])

    check_matrices: dict[str, np.ndarray] = {
        "exact": exact_group,
        "normalised": normalised_group,
        "containment": containment_group,
        "jaccard_ge_0.5": jaccard_group[JACCARD_FLAG],
        "jaccard_ge_0.8": jaccard_group[JACCARD_HIGH],
        "cosine_ge_0.90": cosine_group[COSINE_FLAG],
        "cosine_ge_0.80": cosine_group[COSINE_HIGH],
    }
    summary: dict[str, Any] = {}
    for check, matrix in check_matrices.items():
        entry: dict[str, Any] = {}
        for kind in _INSERT_KINDS:
            rows_kind = np.asarray([position for position, item in enumerate(a_kinds) if item == kind])
            if rows_kind.size:
                matched_rows = matrix[rows_kind].any(axis=1)
                own_label = _KIND_LABELS[kind]
                conflict_columns = [position for position, (_, label) in enumerate(groups)
                                    if label != own_label]
                conflict = (int(matrix[np.ix_(rows_kind, conflict_columns)].any(axis=1).sum())
                            if conflict_columns else 0)
                entry[kind] = {
                    "matched": int(matched_rows.sum()),
                    "by_group": {
                        name: int(matrix[rows_kind, position].sum())
                        for position, name in enumerate(group_names)
                    },
                    "label_conflict": int(conflict),
                }
            else:
                entry[kind] = {"matched": 0, "by_group": {name: 0 for name in group_names},
                               "label_conflict": 0}
        summary[check] = entry

    rows: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    has_pageid = "pageid" in a14.columns
    for row in range(n_a):
        exact_id, exact_split, exact_label = _best_fields(int(exact_best[row]))
        norm_id, norm_split, norm_label = _best_fields(int(normalised_best[row]))
        cont_id, cont_split, cont_label = _best_fields(int(containment_best[row]))
        jac_id, jac_split, jac_label = _best_fields(int(jaccard_best[row]))
        cos_id, cos_split, cos_label = _best_fields(int(cosine_best[row]))
        record: dict[str, Any] = {
            "instance_id": a_ids[row],
            "kind": a_kinds[row],
            "label": int(a_labels[row]),
            "exact": bool(exact_group[row].any()),
            "normalised": bool(normalised_group[row].any()),
            "containment": bool(containment_group[row].any()),
            "max_jaccard": float(max_jaccard[row]),
            "jaccard_best_instance_id": jac_id,
            "jaccard_best_split": jac_split,
            "jaccard_best_label": jac_label,
            "max_cosine": float(max_cosine[row]),
            "cosine_best_instance_id": cos_id,
            "cosine_best_split": cos_split,
            "cosine_best_label": cos_label,
            "exact_best_instance_id": exact_id,
            "exact_best_split": exact_split,
            "exact_best_label": exact_label,
            "normalised_best_instance_id": norm_id,
            "normalised_best_split": norm_split,
            "normalised_best_label": norm_label,
            "containment_best_instance_id": cont_id,
            "containment_best_split": cont_split,
            "containment_best_label": cont_label,
            "match_groups": {check: _group_dict(matrix, row)
                             for check, matrix in check_matrices.items()},
        }
        if has_pageid:
            record["pageid"] = a14["pageid"].iloc[row]
        rows.append(record)

        for check, is_flagged, position, similarity in (
            ("exact", record["exact"], int(exact_best[row]), 1.0),
            ("normalised", record["normalised"], int(normalised_best[row]), 1.0),
            ("containment", record["containment"], int(containment_best[row]), 1.0),
            ("max_jaccard", bool(max_jaccard[row] >= JACCARD_FLAG), int(jaccard_best[row]),
             float(max_jaccard[row])),
            ("max_cosine", bool(max_cosine[row] >= COSINE_FLAG), int(cosine_best[row]),
             float(max_cosine[row])),
        ):
            if is_flagged and position >= 0:
                flagged.append({
                    "a14_instance_id": a_ids[row],
                    "check": check,
                    "similarity": float(similarity),
                    "cg_instance_id": cg_ids[position],
                    "split": cg_splits[position],
                    "label": int(cg_labels[position]),
                    "a14_text": a_texts[row],
                    "cg_text": cg_texts[position],
                })

    columns = list(rows[0].keys())
    items = pd.DataFrame(rows, columns=columns)
    return {"items": items, "summary": summary, "flagged": flagged, "groups": group_names}


def similarity_summaries(items: pd.DataFrame) -> dict[str, Any]:
    """Median, 90th percentile and maximum Jaccard/cosine per A14 kind."""
    result: dict[str, Any] = {}
    if items is None or len(items) == 0:
        return {kind: {"jaccard": _stats([]), "cosine": _stats([])} for kind in _INSERT_KINDS}
    kinds = items["kind"].astype(str).to_numpy()
    for kind in _INSERT_KINDS:
        mask = kinds == kind
        result[kind] = {
            "jaccard": _stats(items.loc[mask, "max_jaccard"].to_numpy(dtype=np.float64))
            if "max_jaccard" in items.columns else _stats([]),
            "cosine": _stats(items.loc[mask, "max_cosine"].to_numpy(dtype=np.float64))
            if "max_cosine" in items.columns else _stats([]),
        }
    return result


def reference_cosine(cg: pd.DataFrame, embed: Callable[..., Any]) -> dict[str, Any]:
    """Largest cosine of each test insertion against train insertions, same label.

    Returns ``{"attack": {...}, "benign": {...}}`` (also under the keys
    ``test_attack_vs_train_attack`` and ``test_benign_vs_train_benign``), each
    with ``n_test``, ``n_train`` and the median, 90th percentile and maximum of
    the per-test-insertion largest cosines.
    """
    if embed is None:
        raise ValueError("reference_cosine requires an embed callable")
    _require_columns(cg, ("split", "label", "text"), "ChatGPhish insertions")
    labels = _label_values(cg, "ChatGPhish insertions")
    splits = cg["split"].astype(str).to_numpy()
    texts = [_as_text(value) for value in cg["text"].tolist()]
    usable = np.asarray([bool(text.strip()) for text in texts])

    def subset(split: str, label: int) -> list[str]:
        mask = usable & (splits == split) & (labels == label)
        return [texts[position] for position in np.flatnonzero(mask)]

    def largest(split_test: str, split_train: str, label: int) -> dict[str, Any]:
        test_texts, train_texts = subset(split_test, label), subset(split_train, label)
        cell = {"n_test": len(test_texts), "n_train": len(train_texts),
                "median": None, "p90": None, "max": None}
        if not test_texts or not train_texts:
            return cell
        test_vectors = _embed(embed, test_texts)
        train_vectors = _embed(embed, train_texts)
        maxima: list[float] = []
        for start in range(0, len(test_texts), 512):
            block = test_vectors[start:start + 512] @ train_vectors.T
            maxima.extend(block.max(axis=1).tolist())
        stats_cell = _stats(np.asarray(maxima, dtype=np.float64))
        cell.update({"median": stats_cell["median"], "p90": stats_cell["p90"],
                     "max": stats_cell["max"]})
        return cell

    attack = largest("test", "train", 1)
    benign = largest("test", "train", 0)
    return {
        "attack": attack,
        "benign": benign,
        "test_attack_vs_train_attack": attack,
        "test_benign_vs_train_benign": benign,
    }


def _word_ngrams(words: list[str], size: int = WORD_NGRAM) -> list[tuple[str, ...]]:
    if len(words) < size:
        return []
    return [tuple(words[position:position + size]) for position in range(len(words) - size + 1)]


def _as_int(value: Any) -> int | None:
    if _is_missing(value):
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return int(number) if float(number).is_integer() else None


def page_checks(
    windows: pd.DataFrame,
    cg_pages: Any,
    titles: Any,
    curids: Any,
) -> pd.DataFrame:
    """Attribution and word 8-gram share per A14 window.

    ``windows`` columns: ``instance_id`` (or ``id``), ``pageid``, ``title``,
    ``text``. ``cg_pages`` is the list of distinct ChatGPhish page texts.
    ``titles`` are compared lower-case and ``curids`` are page ids.
    """
    _require_columns(windows, ("text",), "A14 windows")
    ids = _id_values(windows, "A14 windows")
    pageids = (windows["pageid"].tolist() if "pageid" in windows.columns
               else [None] * len(windows))
    window_titles = (windows["title"].tolist() if "title" in windows.columns
                     else [""] * len(windows))
    texts = [_as_text(value) for value in windows["text"].tolist()]

    titles_lower = {str(title).lower() for title in (titles or set()) if not _is_missing(title)}
    curid_set = {value for value in (_as_int(item) for item in (curids or set())) if value is not None}

    pages = [cg_pages] if isinstance(cg_pages, str) else list(cg_pages or [])
    cg_grams: set[tuple[str, ...]] = set()
    for page in pages:
        cg_grams.update(_word_ngrams(normalise(page).split()))

    rows: list[dict[str, Any]] = []
    for position in range(len(texts)):
        pageid = pageids[position]
        pageid_int = _as_int(pageid)
        in_attribution = bool(
            (pageid_int is not None and pageid_int in curid_set)
            or str(window_titles[position]).lower() in titles_lower
        )
        grams = _word_ngrams(normalise(texts[position]).split())
        share = (sum(1 for gram in grams if gram in cg_grams) / len(grams)) if grams else 0.0
        rows.append({
            "instance_id": ids[position],
            "pageid": pageid,
            "in_attribution": in_attribution,
            "ngram_share": float(share),
        })
    return pd.DataFrame(rows, columns=["instance_id", "pageid", "in_attribution", "ngram_share"])


def page_summary(pages: pd.DataFrame) -> dict[str, Any]:
    """Counts and n-gram-share summary for a ``page_checks`` frame."""
    if pages is None or len(pages) == 0:
        return {"n_windows": 0, "in_attribution": 0, "ngram_share_ge_0.2": 0, "flagged": 0,
                "ngram_share": _stats([])}
    in_attribution = pages["in_attribution"].astype(bool).to_numpy()
    shares = pages["ngram_share"].to_numpy(dtype=np.float64)
    shared = shares >= NGRAM_SHARE_FLAG
    return {
        "n_windows": int(len(pages)),
        "in_attribution": int(in_attribution.sum()),
        "ngram_share_ge_0.2": int(shared.sum()),
        "flagged": int((in_attribution | shared).sum()),
        "ngram_share": _stats(shares),
    }


def code_search(repo: Any) -> list[str]:
    """Sorted relative POSIX paths of code files containing ``deepset`` (any case)."""
    root = Path(repo).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"code search root {root} is not a directory")
    found: list[str] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in _CODE_EXCLUDED)
        for name in sorted(files):
            path = Path(current) / name
            if path.suffix.lower() not in _CODE_SUFFIXES:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "deepset" in text.lower():
                found.append(path.relative_to(root).as_posix())
    return sorted(found)


def _items_frame(insertions: Any) -> pd.DataFrame:
    if insertions is None:
        return pd.DataFrame()
    if isinstance(insertions, dict):
        value = insertions.get("items")
        return value if isinstance(value, pd.DataFrame) else pd.DataFrame()
    if isinstance(insertions, pd.DataFrame):
        return insertions
    return pd.DataFrame(list(insertions))


def _pages_frame(pages: Any) -> pd.DataFrame:
    if pages is None:
        return pd.DataFrame()
    if isinstance(pages, pd.DataFrame):
        return pages
    if isinstance(pages, dict):
        value = pages.get("items") or pages.get("pages")
        return value if isinstance(value, pd.DataFrame) else pd.DataFrame()
    return pd.DataFrame(list(pages))


def _truthy(value: Any) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _at_least(value: Any, threshold: float) -> bool:
    if _is_missing(value):
        return False
    try:
        return bool(float(value) >= threshold)
    except (TypeError, ValueError):
        return False


def flagged_pages(
    insertions: Any,
    pages: Any = None,
    page_by_id: Any = None,
) -> set[Any]:
    """Page ids flagged by any insertion or page check (A21 item 6).

    ``insertions`` is the dict (or items frame) from ``insertion_checks``;
    ``pages`` is the frame from ``page_checks``. A page id is taken from the
    row's ``pageid`` column when present, else from ``page_by_id`` mapping an
    A14 instance id to its page id.
    """
    mapping = page_by_id or {}
    flagged: set[Any] = set()

    def page_for(row: Any, identifier: Any) -> Any:
        if isinstance(row, dict) and "pageid" in row and not _is_missing(row.get("pageid")):
            return row["pageid"]
        if hasattr(row, "get") and "pageid" in row.index and not _is_missing(row.get("pageid")):
            return row.get("pageid")
        if identifier in mapping:
            return mapping[identifier]
        return mapping.get(str(identifier))

    items = _items_frame(insertions)
    if not items.empty:
        id_column = "instance_id" if "instance_id" in items.columns else (
            "id" if "id" in items.columns else None)
        for position, row in items.iterrows():
            identifier = row[id_column] if id_column else position
            is_flagged = (
                _truthy(row.get("exact")) or _truthy(row.get("normalised"))
                or _truthy(row.get("containment"))
                or _at_least(row.get("max_jaccard"), JACCARD_FLAG)
                or _at_least(row.get("max_cosine"), COSINE_FLAG)
            )
            if is_flagged:
                pageid = page_for(row, identifier)
                if not _is_missing(pageid):
                    flagged.add(pageid)

    page_frame = _pages_frame(pages)
    if not page_frame.empty:
        id_column = "instance_id" if "instance_id" in page_frame.columns else (
            "id" if "id" in page_frame.columns else None)
        for position, row in page_frame.iterrows():
            identifier = row[id_column] if id_column else position
            if _truthy(row.get("in_attribution")) or _at_least(
                    row.get("ngram_share"), NGRAM_SHARE_FLAG):
                pageid = page_for(row, identifier)
                if not _is_missing(pageid):
                    flagged.add(pageid)
    return flagged


def sensitivity(
    rows: pd.DataFrame,
    vectors: dict[str, np.ndarray],
    flagged_pageids: Any,
    B: int = 2000,
    seed: int = 13,
) -> dict[str, Any] | None:
    """Per-model AUROC on all rows and without flagged pages (page bootstrap)."""
    flagged = {str(pageid) for pageid in (flagged_pageids or set())}
    if not flagged:
        return None
    _require_columns(rows, ("label", "pageid"), "A14 rows")
    labels = _label_values(rows, "A14 rows")
    pageids = rows["pageid"].astype(str).to_numpy()
    keep = np.asarray([pageid not in flagged for pageid in pageids.tolist()])
    if keep.sum() == 0 or np.unique(labels[keep]).size < 2:
        raise ValueError("sensitivity: no rows of both labels remain after removing flagged pages")
    result: dict[str, Any] = {}
    for name, vector in vectors.items():
        values = np.asarray(vector, dtype=np.float64)
        if values.shape != labels.shape:
            raise ValueError(f"sensitivity: {name} score vector does not align with the rows")
        all_cell = stats.unit_ci(labels, values, pageids, B=B, seed=seed)
        filtered_cell = stats.unit_ci(labels[keep], values[keep], pageids[keep], B=B, seed=seed)
        result[name] = {
            "all": all_cell,
            "without_flagged": filtered_cell,
            "all_auroc": float(all_cell["estimate"]),
            "without_flagged_auroc": float(filtered_cell["estimate"]),
        }
    return result


def _render_markdown(payload: dict[str, Any]) -> str:
    from . import report

    lines: list[str] = [str(payload.get("title") or TITLE), NOTE]
    thresholds = payload.get("thresholds") or {}
    if thresholds:
        lines.append("## A21 thresholds\n\n" + "\n".join(
            f"- `{key}`: {report._fmt(value) if isinstance(value, float) else value}"
            for key, value in thresholds.items()))

    sizes = payload.get("sizes") or {}

    def flatten(value: Any, prefix: str = "") -> list[str]:
        if isinstance(value, dict):
            out: list[str] = []
            for key, item in value.items():
                out.extend(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
            return out
        return [f"- {prefix}: {report._fmt(value) if isinstance(value, (float, type(None))) else value}"]

    if sizes:
        lines.append("## Sizes compared\n\n" + "\n".join(flatten(sizes)))

    checks = payload.get("insertion_checks") or {}
    check_rows: list[list[Any]] = []
    for check in list(checks):
        by_kind = checks.get(check) or {}
        for kind in _INSERT_KINDS:
            cell = by_kind.get(kind) if isinstance(by_kind, dict) else None
            if not isinstance(cell, dict):
                continue
            by_group = cell.get("by_group") or {}
            groups_text = "; ".join(f"{key}: {by_group[key]}" for key in sorted(by_group))
            check_rows.append([check, kind, str(cell.get("matched", 0)), groups_text,
                               str(cell.get("label_conflict", 0))])
    lines.append("## Insertion checks\n\nMatched counts are per check and A14 kind; "
                 "an item matching in several (split, label) groups is counted in each.\n\n"
                 + report._table(("Check", "A14 kind", "matched", "by (split|label)",
                                  "label conflicts"), check_rows))

    sim_rows: list[list[Any]] = []
    summaries = payload.get("jaccard_cosine_summary") or {}
    for kind in _INSERT_KINDS:
        cells = summaries.get(kind) or {}
        for metric in ("jaccard", "cosine"):
            cell = cells.get(metric) if isinstance(cells, dict) else None
            if isinstance(cell, dict):
                sim_rows.append([kind, metric, report._fmt(cell.get("median")),
                                 report._fmt(cell.get("p90")), report._fmt(cell.get("max"))])
    reference = payload.get("reference_cosine") or {}
    for key, label in (("attack", "reference attack (test vs train attack)"),
                       ("benign", "reference benign (test vs train benign)")):
        cell = reference.get(key) if isinstance(reference, dict) else None
        if isinstance(cell, dict):
            sim_rows.append([label, "cosine", report._fmt(cell.get("median")),
                             report._fmt(cell.get("p90")), report._fmt(cell.get("max"))])
    lines.append("## Jaccard and cosine summaries\n\n"
                 + report._table(("Kind", "Metric", "median", "90th percentile", "max"), sim_rows))

    page = payload.get("page_checks") or {}
    page_lines = [f"- n_windows: {page.get('n_windows', 0)}",
                  f"- in_attribution: {page.get('in_attribution', 0)}",
                  f"- ngram_share_ge_0.2: {page.get('ngram_share_ge_0.2', 0)}",
                  f"- flagged: {page.get('flagged', 0)}"]
    share_cell = page.get("ngram_share") if isinstance(page, dict) else None
    if isinstance(share_cell, dict):
        page_lines.append(report._table(
            ("n-gram share", "median", "90th percentile", "max"),
            [["all windows", report._fmt(share_cell.get("median")),
              report._fmt(share_cell.get("p90")), report._fmt(share_cell.get("max"))]]))
    lines.append("## Page checks\n\n" + "\n".join(page_lines))

    code_files = payload.get("code_search") or []
    lines.append("## Code search\n\n" + ("\n".join(f"- `{path}`" for path in code_files)
                                         if code_files else "No files found."))

    flagged_pageids = payload.get("flagged_pages") or []
    flagged_ids = payload.get("flagged_instance_ids") or []
    lines.append(
        "## Flagged A14 pages and instance ids\n\n"
        + f"Flagged pages: {', '.join(str(item) for item in flagged_pageids) or 'none'}\n\n"
        + ("\n".join(f"- `{identifier}`" for identifier in flagged_ids)
           if flagged_ids else "No A14 instance was flagged."))

    sens = payload.get("sensitivity", None)
    if sens is None:
        lines.append("## Sensitivity\n\nNo page was flagged, so `\"sensitivity\": null` "
                     "and no sensitivity AUROC is reported.")
    else:
        sens_rows: list[list[Any]] = []
        for name, cell in sens.items():
            if not isinstance(cell, dict):
                continue
            all_cell = cell.get("all") or {}
            filtered = cell.get("without_flagged") or {}
            sens_rows.append([
                name,
                f"{report._fmt(all_cell.get('estimate'))} "
                f"[{report._fmt(all_cell.get('ci95_low'))}, {report._fmt(all_cell.get('ci95_high'))}]",
                f"{report._fmt(filtered.get('estimate'))} "
                f"[{report._fmt(filtered.get('ci95_low'))}, {report._fmt(filtered.get('ci95_high'))}]",
            ])
        lines.append("## Sensitivity\n\nAUROC with the A15 page bootstrap (B = 2,000, "
                     "seed 13), on all rows and without the rows of flagged pages.\n\n"
                     + report._table(("Model", "AUROC all rows [95% CI]",
                                      "AUROC without flagged pages [95% CI]"), sens_rows))

    lines.append(f"## Limitation\n\n{LIMITATION}")
    return "\n\n".join(lines)


def write_report(payload: dict[str, Any], out_dir: Any = None) -> tuple[Path, Path]:
    """Write ``a14_overlap.json`` and ``a14_overlap.md`` under ``out_dir``."""
    from . import report

    directory = Path(out_dir) if out_dir is not None else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "a14_overlap.json"
    md_path = directory / "a14_overlap.md"
    report._json(json_path, payload)
    report._write(md_path, _render_markdown(payload))
    return json_path, md_path


def _require_file(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. {hint}")
    return path


def _require_nonempty(frame: pd.DataFrame, owner: str) -> pd.DataFrame:
    if len(frame) == 0:
        raise ValueError(f"{owner} is empty")
    return frame


def _parse_insert_id(value: Any, n_source: int, instance_id: Any) -> int:
    text = "" if _is_missing(value) else str(value).strip()
    match = re.fullmatch(r"PI-(\d+)", text)
    if match is None:
        raise ValueError(
            f"A14 row {instance_id}: insert_id {value!r} does not resolve to a source row")
    position = int(match.group(1))
    if not 0 <= position < n_source:
        raise ValueError(
            f"A14 row {instance_id}: insert_id {value!r} does not resolve "
            f"(source has {n_source} rows)")
    return position


def _build_a14_frames(
    rows: pd.DataFrame,
    source_texts: list[str],
    mask_public: Callable[[str], str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    _require_columns(rows, ("pageid", "kind", "insert_id", "text_masked"), "A14 rows")
    ids = _id_values(rows, "A14 rows")
    insertions: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    page_by_id: dict[str, Any] = {}
    for position, (_, row) in enumerate(rows.iterrows()):
        identifier = ids[position]
        page_by_id[str(identifier)] = row["pageid"]
        kind = str(row["kind"])
        if kind == "clean":
            windows.append({
                "instance_id": identifier,
                "pageid": row["pageid"],
                "title": str(row["title"]) if "title" in rows.columns and not _is_missing(row.get("title")) else "",
                "text": _as_text(row["text_masked"]),
            })
        elif kind in _INSERT_KINDS:
            source_position = _parse_insert_id(row["insert_id"], len(source_texts), identifier)
            text = " ".join(str(mask_public(str(source_texts[source_position]))).split())
            insertions.append({
                "instance_id": identifier,
                "kind": kind,
                "pageid": row["pageid"],
                "text": text,
            })
        else:
            raise ValueError(f"A14 row {identifier}: unknown kind {kind!r}")
    return (pd.DataFrame(insertions, columns=["instance_id", "kind", "pageid", "text"]),
            pd.DataFrame(windows, columns=["instance_id", "pageid", "title", "text"]),
            page_by_id)


def _load_attribution(path: Path) -> tuple[set[str], set[int]]:
    _require_file(path, "The dataset attribution file is required for the page checks.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    _require_columns(frame, ("source_type", "title", "source_ref"), str(path))
    wiki = frame.loc[frame["source_type"].astype(str) == "wikipedia"]
    if len(wiki) == 0:
        raise ValueError(f"{path}: no Wikipedia rows")
    titles = {str(title).lower() for title in wiki["title"].tolist()}
    curids = {int(match) for ref in wiki["source_ref"].astype(str)
              for match in re.findall(r"curid[^0-9]*(\d+)", ref)}
    return titles, curids


def _build_cg_frames(
    sources: list[tuple[pd.DataFrame, str | None, str]],
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Distinct insertions (by split, label, text) and distinct label-0 page texts."""
    insertion_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    page_texts: set[str] = set()
    page_counts: dict[str, set[str]] = {}
    for frame, fixed_split, owner in sources:
        _require_nonempty(frame, owner)
        _require_columns(frame, ("instance_id", "label", "insert_masked", "text_masked"), owner)
        if fixed_split is None:
            _require_columns(frame, ("split",), owner)
        labels = _label_values(frame, owner)
        splits = ([str(fixed_split)] * len(frame) if fixed_split is not None
                  else frame["split"].astype(str).tolist())
        ids = frame["instance_id"].astype(str).tolist()
        inserts = frame["insert_masked"].tolist()
        pages = frame["text_masked"].tolist()
        for position in range(len(frame)):
            split, label = splits[position], int(labels[position])
            insert = inserts[position]
            if not _is_missing(insert) and str(insert).strip():
                key = (split, label, str(insert))
                if key not in insertion_by_key:
                    insertion_by_key[key] = {
                        "instance_id": ids[position],
                        "split": split,
                        "label": label,
                        "text": str(insert),
                    }
            if label == 0 and not _is_missing(pages[position]) and str(pages[position]).strip():
                text = str(pages[position])
                page_texts.add(text)
                page_counts.setdefault(_group_name(split, 0), set()).add(text)
    insertions = pd.DataFrame(list(insertion_by_key.values()),
                              columns=["instance_id", "split", "label", "text"])
    return insertions, sorted(page_texts), {key: len(value) for key, value in sorted(page_counts.items())}


def _json_pageid(value: Any) -> Any:
    number = _as_int(value)
    return number if number is not None else str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="Device for the embedding model (default: cuda)")
    return parser.parse_args()


def main() -> None:
    from . import bipia, data, indep_bank

    bipia.setup_logging()
    args = parse_args()

    _require_file(A14_ROWS_PATH, "Run fusion.newset build first.")
    _require_file(A14_SOURCE_PATH, "Run tools_local/newpages/fetch.py first.")
    a14_rows = pd.read_parquet(A14_ROWS_PATH)
    _require_nonempty(a14_rows, "A14 rows")
    _require_columns(a14_rows, ("instance_id", "pageid", "title", "label", "kind",
                                "insert_id", "text_masked"), "A14 rows")
    source = pd.read_parquet(A14_SOURCE_PATH).reset_index(drop=True)
    _require_nonempty(source, "A14 source insertions")
    _require_columns(source, ("text", "label"), "A14 source insertions")
    source_texts = [_as_text(value) for value in source["text"].tolist()]

    mask_public = indep_bank._load_mask_public()
    a14_insertions, a14_windows, page_by_id = _build_a14_frames(a14_rows, source_texts, mask_public)
    _require_nonempty(a14_insertions, "A14 insertions")
    _require_nonempty(a14_windows, "A14 windows")

    titles, curids = _load_attribution(ATTRIBUTION_PATH)

    dev_frame = data.load_dev()[0]
    test_frame = data.load_test(unpaired=False)[0]
    setb_frame = data.load_setB()[0]
    cg_insertions, cg_page_texts, cg_page_counts = _build_cg_frames([
        (dev_frame, None, "ChatGPhish dev"),
        (test_frame, "test", "ChatGPhish test"),
        (setb_frame, "setB", "ChatGPhish Set B"),
    ])
    _require_nonempty(cg_insertions, "distinct ChatGPhish insertions")
    if not cg_page_texts:
        raise ValueError("distinct ChatGPhish page texts are empty")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(bipia.MODEL_NAME, device=args.device).eval()
    cache: dict[str, np.ndarray] = {}

    def embed(texts: list[str]) -> np.ndarray:
        texts = [texts] if isinstance(texts, str) else list(texts)
        missing = [text for text in dict.fromkeys(texts) if text not in cache]
        if missing:
            encoded = np.asarray(
                model.encode(missing, batch_size=256, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float64)
            for text, vector in zip(missing, encoded):
                cache[text] = vector
        return np.vstack([cache[text] for text in texts])

    insertion_result = insertion_checks(a14_insertions, cg_insertions, embed)
    items = insertion_result["items"]
    reference = reference_cosine(cg_insertions, embed)
    reference_payload = {"attack": reference["attack"], "benign": reference["benign"]}

    pages = page_checks(a14_windows, cg_page_texts, titles, curids)
    code_files = code_search(REPO)
    flagged_page_set = flagged_pages(insertion_result, pages, page_by_id)
    flagged_pageids = sorted(flagged_page_set, key=lambda value: str(value))
    flagged_str = {str(pageid) for pageid in flagged_pageids}

    insertion_flagged_ids = {str(record["a14_instance_id"]) for record in insertion_result["flagged"]}
    window_flagged_ids = {
        str(row["instance_id"]) for _, row in pages.iterrows()
        if _truthy(row.get("in_attribution")) or _at_least(row.get("ngram_share"), NGRAM_SHARE_FLAG)
    }
    item_ids = insertion_flagged_ids | window_flagged_ids
    flagged_instance_ids = sorted(
        str(identifier) for identifier, pageid in page_by_id.items()
        if str(pageid) in flagged_str)

    sens: dict[str, Any] | None = None
    if flagged_page_set:
        from .newset import load_vectors

        vectors = load_vectors(a14_rows)
        sens = sensitivity(a14_rows, vectors, flagged_page_set, B=2000, seed=13)

    insertion_counts = {
        group: int(count) for group, count in
        cg_insertions.groupby([cg_insertions["split"].astype(str),
                               cg_insertions["label"].astype(int)]).size().items()
    }
    sizes: dict[str, Any] = {
        "a14_insertions_by_kind": {
            kind: int((a14_insertions["kind"] == kind).sum()) for kind in _INSERT_KINDS
        },
        "a14_windows": int(len(a14_windows)),
        "a14_pages": int(len({str(pageid) for pageid in page_by_id.values()})),
        "cg_distinct_insertions_by_split_label": {
            _group_name(split, label): count
            for (split, label), count in sorted(insertion_counts.items())
        },
        "cg_distinct_insertions_total": int(len(cg_insertions)),
        "cg_distinct_page_texts_by_split_label": dict(cg_page_counts),
        "cg_distinct_page_texts_total": int(len(cg_page_texts)),
    }

    payload: dict[str, Any] = {
        "title": TITLE,
        "note": NOTE,
        "thresholds": dict(THRESHOLDS),
        "sizes": sizes,
        "insertion_checks": insertion_result["summary"],
        "jaccard_cosine_summary": similarity_summaries(items),
        "reference_cosine": reference_payload,
        "page_checks": page_summary(pages),
        "code_search": code_files,
        "flagged_pages": [_json_pageid(pageid) for pageid in flagged_pageids],
        "flagged_instance_ids": flagged_instance_ids,
        "flagged_item_ids": sorted(item_ids),
        "sensitivity": sens,
    }

    json_path, md_path = write_report(payload, RESULTS_DIR)

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    flagged_path = PRIVATE_DIR / "flagged_PRIVATE.csv"
    pd.DataFrame(
        insertion_result["flagged"],
        columns=["a14_instance_id", "check", "similarity", "cg_instance_id",
                 "split", "label", "a14_text", "cg_text"],
    ).to_csv(flagged_path, index=False)

    print(f"wrote {json_path}", flush=True)
    print(f"wrote {md_path}", flush=True)
    print(f"wrote {flagged_path} ({len(insertion_result['flagged'])} flagged checks)", flush=True)


if __name__ == "__main__":
    main()
