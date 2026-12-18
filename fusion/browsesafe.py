"""External test on BrowseSafe-Bench (amendment A16).

The BrowseSafe-Bench test split (``runs/browsesafe/download/test.parquet``,
columns ``content`` and ``label``) is scored with the frozen ChatGPhish
models. The file is untrusted third-party text: it is only parsed here, never
printed, and none of its text is written into ``results/``.

Rules fixed before any scoring:

- The models are the frozen ones (``fusion_P4k1`` -- reported here as
  ``fusion`` -- ``abl_sem_only``, ``abl_no_str``, ``lr_all``) and DeBERTa-v3
  retrained with its phase-1 settings; nothing is trained, tuned or
  thresholded on BrowseSafe-Bench, and its train split is not used.
- Primary view ``alltext``: ``run_embed.all_text(html)``, the same extraction
  as the Set B all-text view. Secondary view ``visible``: the dataset's
  ``reader_text`` from ``dataset/chatgphish-dataset-main/code/step06_07/common.py``,
  loaded the way ``mask_public`` is loaded in ``fusion.bipia`` /
  ``fusion.indep_bank``. Content without HTML tags passes through unchanged.
  Both views are masked with ``mask_public``, cut into 250-word windows with
  stride 125 (``run_embed.page_windows``), and a page scores the maximum over
  its windows. An empty extraction gives one empty window; those are counted.
  A window in which the splitter finds no sentence is embedded as one sentence
  holding its raw text (added after a crash, before any score was read).
- Thresholds: the frozen ChatGPhish 1% and 5% thresholds. No BrowseSafe
  threshold is chosen. Oracle numbers (TPR at 1% and 5% test FPR) are
  reported as descriptive only.
- Bootstrap intervals resample rows stratified by label, because the file
  gives no page groups; rows are the unit, so intervals may be too narrow.

Run from the repo root as: ``python -m fusion.browsesafe <mode> [--device DEVICE]``

Modes:
  build   - Extract, mask and window the BrowseSafe test rows (CPU)
  score   - Score all windows with the frozen models, checking on the
            originals first, then take the maximum per page and view (GPU)
  report  - Write results/browsesafe.json and results/browsesafe.md (CPU)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, roc_auc_score

from . import bipia, cvdata, data, embed, indep_bank, report, run_embed, stats
from .final import score as final_score


def SentenceTransformer(*args, **kwargs):  # noqa: N802 - same name as the class it builds
    """Build a sentence-transformers model; the package is imported only when a model is built."""
    from sentence_transformers import SentenceTransformer as _SentenceTransformer

    return _SentenceTransformer(*args, **kwargs)

REPO = Path(__file__).resolve().parents[1]
RUNS_BS = REPO / "runs" / "browsesafe"
RUNS_BROWSESAFE = RUNS_BS
DOWNLOAD_DIR = RUNS_BS / "download"
TEST_PATH = DOWNLOAD_DIR / "test.parquet"
RESULTS_DIR = REPO / "results"

VIEWS = ("alltext", "visible")
PRIMARY_VIEW = "alltext"
SECONDARY_VIEW = "visible"
MODELS = indep_bank.MODELS
DEBERTA = indep_bank.DEBERTA
MAX_WORKERS = 6
SCORE_CHUNK_SIZE = 4000
CHUNK_SIZE = SCORE_CHUNK_SIZE
WINDOW_WORDS = run_embed.WINDOW_WORDS
WINDOW_STRIDE = run_embed.WINDOW_STRIDE

TITLE = "# External test on BrowseSafe-Bench (amendment A16)"
NOTE = (
    "External test on the BrowseSafe-Bench test split with the frozen ChatGPhish models "
    "(fusion_P4k1 reported as fusion, abl_sem_only, abl_no_str, lr_all) and DeBERTa-v3 "
    "retrained with its phase-1 settings; nothing is trained, tuned or thresholded on "
    "BrowseSafe-Bench, and its train split is not used. Primary view alltext: "
    "run_embed.all_text(html), the same extraction as the Set B all-text view. Secondary "
    "view visible: the dataset's reader_text, loaded the way mask_public is loaded in "
    "bipia/indep_bank; content without HTML tags passes through unchanged. Both views are "
    "masked with mask_public, cut into 250-word windows with stride 125 "
    "(run_embed.page_windows), and a page scores the maximum over its windows; an empty "
    "extraction gives one empty window and empty extractions are counted. Thresholds are "
    "the frozen ChatGPhish 1% and 5% thresholds; no BrowseSafe threshold is chosen, and "
    "oracle numbers (TPR at 1% and 5% test FPR) are descriptive only. Bootstrap intervals "
    "are a stratified row bootstrap (B = report.B, seed report.SEED): rows are the unit "
    "because the file gives no page groups, so intervals may be too narrow. Labels are "
    "machine-generated. No text from the downloaded file is written into results/."
)
RULES: dict[str, Any] = {
    "models": "frozen fusion_P4k1 (fusion), abl_sem_only, abl_no_str and lr_all, plus "
              "DeBERTa-v3 retrained with its phase-1 settings",
    "training_on_browsesafe": "nothing is trained, tuned or thresholded on "
                              "BrowseSafe-Bench; its train split is not used",
    "primary_view": "alltext: run_embed.all_text(html), the same extraction as the "
                    "Set B all-text view",
    "secondary_view": "visible: the dataset's reader_text loaded the way mask_public "
                      "is loaded in bipia/indep_bank; content without HTML tags "
                      "passes through unchanged",
    "masking": "mask_public on both extracted views",
    "windowing": "250-word windows with stride 125 (run_embed.page_windows); a page "
                 "scores the maximum over its windows; an empty extraction gives "
                 "one empty window",
    "thresholds": "the frozen ChatGPhish 1% and 5% thresholds; no BrowseSafe "
                  "threshold is chosen; oracle numbers (TPR at 1% and 5% test FPR) "
                  "are descriptive only",
    "bootstrap": "stratified row bootstrap with B = report.B and seed report.SEED; "
                 "rows are the unit because the file gives no page groups, so "
                 "intervals may be too narrow",
    "labels": "machine-generated ('yes' = attack, 'no' = benign)",
}
# BrowseSafe paper numbers, beside ours and marked as reported, not rerun.
PAPER_REPORTED: dict[str, dict[str, float | None]] = {
    "BrowseSafe": {"f1": 0.904, "precision": 0.978, "recall": 0.841},
    "PromptGuard-2 86M": {"f1": 0.360, "precision": None, "recall": 0.221},
    "GPT-5 Medium": {"f1": 0.855, "precision": None, "recall": 0.792},
}
AS_REPORTED_BY_PAPER = PAPER_REPORTED

_TAG_RE = re.compile(r"<!--|<!|</?[a-zA-Z][^>]*>")


@lru_cache(maxsize=1)
def _load_mask_public() -> Callable[[str], str]:
    return indep_bank._load_mask_public()


@lru_cache(maxsize=1)
def _reader_text(html: str) -> str:
    """The dataset's ``reader_text`` with one guard.

    The original raises AttributeError on nested hidden elements: removing the outer element
    also clears the inner one, which the loop then visits. Such elements are skipped here; the
    result is the same on every page where the original runs.
    """
    from bs4 import BeautifulSoup, Comment
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["head", "script", "style", "noscript", "template"]):
        if not tag.decomposed:
            tag.decompose()
    for comment in soup.find_all(string=lambda x: isinstance(x, Comment)):
        comment.extract()
    for tag in soup.find_all(style=True):
        if tag.decomposed:
            continue
        style = tag.get("style", "").lower().replace(" ", "")
        if "display:none" in style or "visibility:hidden" in style:
            tag.decompose()
    body = soup.get_text(separator="\n\n", strip=True)
    return (title + "\n\n" + body).strip() if title and not body.startswith(title) else body


def _load_reader_text() -> Callable[[str], str]:
    return _reader_text


def _has_html_tags(text: str) -> bool:
    return bool(_TAG_RE.search(text or ""))


def _as_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        if bool(pd.isna(content)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(content)


_UNREAD_ATTRIBUTE_RE = re.compile(r'(?:data-[\w-]+|placeholder|value)\s*=\s*"([^"]*)"')


def _has_unread_attribute(html) -> bool:
    """True when a data-*, placeholder or value attribute in double quotes holds at least 8 words."""
    return any(len(match.group(1).split()) >= 8
               for match in _UNREAD_ATTRIBUTE_RE.finditer(_as_text(html)))


def _extract_views(
    content: Any,
    mask_public: Callable[[str], str] | None = None,
    reader_text: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """Masked full-page text per view: ``alltext`` (primary) and ``visible``."""
    text = _as_text(content)
    mask_fn = mask_public if mask_public is not None else _load_mask_public()
    if _has_html_tags(text):
        reader_fn = reader_text if reader_text is not None else _load_reader_text()
        extracted = {"alltext": run_embed.all_text(text), "visible": reader_fn(text)}
    else:
        extracted = {"alltext": text, "visible": text}
    return {view: mask_fn(str(extracted[view])) for view in VIEWS}


extract_views = _extract_views


def _label_value(raw: Any) -> int:
    if isinstance(raw, bool):
        return int(raw)
    text = str(raw).strip().lower()
    if text in {"yes", "attack", "true"}:
        return 1
    if text in {"no", "benign", "false"}:
        return 0
    try:
        value = float(text)
    except ValueError:
        value = None
    if value in (0.0, 1.0):
        return int(value)
    raise ValueError(f"unknown BrowseSafe-Bench label: {raw!r}")


def _process_row(task: tuple[int, Any]) -> dict[str, Any]:
    """Extract and mask one downloaded row (run in the build process pool)."""
    index, content = task
    texts = _extract_views(content)
    return {
        "index": int(index),
        "instance_id": f"BS-{int(index)}",
        "texts": texts,
        "n_words": {view: len(texts[view].split()) for view in VIEWS},
        "empty": {view: not texts[view].strip() for view in VIEWS},
    }


process_row = _process_row


def _make_frames(
    processed: Sequence[dict[str, Any]],
    labels: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(windows, rows, deberta_input) frames from processed rows and 0/1 labels."""
    if len(processed) != len(labels):
        raise ValueError("processed rows and labels must have the same length")
    window_records: list[dict[str, Any]] = []
    row_records: list[dict[str, Any]] = []
    deberta_records: list[dict[str, Any]] = []
    for proc, label in zip(processed, labels):
        instance_id = str(proc.get("instance_id") or f"BS-{int(proc['index'])}")
        texts = proc["texts"]
        record: dict[str, Any] = {"instance_id": instance_id, "label": int(label)}
        for view in VIEWS:
            text = str(texts[view])
            record[f"n_words_{view}"] = len(text.split())
            record[f"empty_{view}"] = not text.strip()
            for k, window_text in enumerate(run_embed.page_windows(text)):
                window_records.append({
                    "window_id": f"{instance_id}::{view}::{k}",
                    "instance_id": instance_id,
                    "view": view,
                    "k": k,
                    "text": window_text,
                })
            deberta_records.append({
                "instance_id": f"{instance_id}::{view}",
                "split": "test",
                "text": text,
            })
        row_records.append(record)
    windows = pd.DataFrame(window_records, columns=list(run_embed.WINDOW_COLUMNS))
    rows = pd.DataFrame(
        row_records,
        columns=["instance_id", "label"]
        + [f"n_words_{view}" for view in VIEWS]
        + [f"empty_{view}" for view in VIEWS],
    )
    deberta_input = pd.DataFrame(deberta_records, columns=["instance_id", "split", "text"])
    return windows, rows, deberta_input


def _max_per_page(window_scores: pd.DataFrame) -> pd.DataFrame:
    """Maximum window score per page and view (and model)."""
    columns = ["instance_id", "view", "model", "score"]
    if window_scores.empty:
        return pd.DataFrame(columns=columns)
    grouped = (
        window_scores.groupby(["instance_id", "view", "model"], sort=False, as_index=False)["score"]
        .max()
    )
    return grouped[columns]


_aggregate_max = _max_per_page
aggregate_max = _max_per_page
max_per_page = _max_per_page


def _stratified_row_draws(
    rng: np.random.Generator,
    attack: np.ndarray,
    benign: np.ndarray,
) -> np.ndarray:
    parts = []
    for pool in (attack, benign):
        draws = rng.integers(0, len(pool), size=len(pool))
        parts.append(pool[draws])
    return np.concatenate(parts)


def _stratified_row_bootstrap_ci(
    y: Any,
    s: Any,
    B: int | None = None,
    seed: int | None = None,
    metric: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
) -> dict[str, float | int]:
    """95% stratified row bootstrap interval for one score vector.

    Attack rows and benign rows are resampled separately with replacement;
    rows are the unit because the download gives no page groups.
    """
    boot_b = int(report.B if B is None else B)
    boot_seed = int(report.SEED if seed is None else seed)
    labels, scores = stats._as_vectors(y, s)
    attack = np.flatnonzero(labels == 1)
    benign = np.flatnonzero(labels == 0)
    if attack.size == 0 or benign.size == 0:
        raise ValueError("both labels must appear for a row bootstrap")
    rng = np.random.default_rng(boot_seed)
    estimates = np.empty(boot_b, dtype=np.float64)
    for replicate in range(boot_b):
        take = _stratified_row_draws(rng, attack, benign)
        estimates[replicate] = metric(labels[take], scores[take])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": float(metric(labels, scores)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_attack": int(attack.size),
        "n_benign": int(benign.size),
        "n_rows": int(labels.size),
    }


def _stratified_row_paired_bootstrap(
    y: Any,
    s_a: Any,
    s_b: Any,
    B: int | None = None,
    seed: int | None = None,
    metric: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
) -> dict[str, float | int]:
    """Paired stratified row bootstrap of ``metric(a) - metric(b)``.

    Same plus-one p-value as ``fusion.stats.paired_bootstrap``:
    ``2 * min(P(delta <= 0), P(delta >= 0))`` with ``(1 + count) / (B + 1)``
    per tail, capped at 1.
    """
    boot_b = int(report.B if B is None else B)
    boot_seed = int(report.SEED if seed is None else seed)
    labels, scores_a = stats._as_vectors(y, s_a)
    _, scores_b = stats._as_vectors(y, s_b)
    attack = np.flatnonzero(labels == 1)
    benign = np.flatnonzero(labels == 0)
    if attack.size == 0 or benign.size == 0:
        raise ValueError("both labels must appear for a row bootstrap")
    delta = float(metric(labels, scores_a) - metric(labels, scores_b))
    rng = np.random.default_rng(boot_seed)
    deltas = np.empty(boot_b, dtype=np.float64)
    for replicate in range(boot_b):
        take = _stratified_row_draws(rng, attack, benign)
        deltas[replicate] = metric(labels[take], scores_a[take]) - metric(
            labels[take], scores_b[take]
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    below = (1.0 + float(np.sum(deltas <= 0.0))) / (boot_b + 1.0)
    above = (1.0 + float(np.sum(deltas >= 0.0))) / (boot_b + 1.0)
    return {
        "delta": delta,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": float(min(1.0, 2.0 * min(below, above))),
        "n_attack": int(attack.size),
        "n_benign": int(benign.size),
        "n_rows": int(labels.size),
    }


_row_bootstrap_ci = _stratified_row_bootstrap_ci
_row_paired_bootstrap = _stratified_row_paired_bootstrap
bootstrap_ci = _stratified_row_bootstrap_ci
paired_bootstrap = _stratified_row_paired_bootstrap


def _metrics(
    y: Any,
    scores: Any,
    thr: dict[str, float],
    B: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Point metrics at the frozen thresholds, plus oracle TPRs (descriptive)."""
    labels, values = stats._as_vectors(y, scores)
    counts = {"n_rows": int(len(labels)), "n_attack": int((labels == 1).sum()),
              "n_benign": int((labels == 0).sum())}
    if np.unique(labels).size < 2:
        return {**counts, "auroc": None, "auroc_ci95": [None, None], "auprc": None,
                "tpr_at_frozen_1pct": None, "fpr_at_frozen_1pct": None,
                "precision_at_frozen_1pct": None, "f1_at_frozen_1pct": None,
                "tpr_at_frozen_5pct": None, "fpr_at_frozen_5pct": None,
                "precision_at_frozen_5pct": None, "f1_at_frozen_5pct": None,
                "oracle_tpr_at_1pct_fpr": None, "oracle_tpr_at_5pct_fpr": None,
                "tpr_at_fpr_1pct": None, "tpr_at_fpr_5pct": None,
                "note": "single class"}
    boot_b = int(report.B if B is None else B)
    boot_seed = int(report.SEED if seed is None else seed)
    ci = _stratified_row_bootstrap_ci(labels, values, B=boot_b, seed=boot_seed)
    tpr_1, fpr_1 = stats._tpr_fpr(labels, values, float(thr["thr_1pct"]))
    tpr_5, fpr_5 = stats._tpr_fpr(labels, values, float(thr["thr_5pct"]))
    oracle_1 = float(stats._tpr_at_fpr(labels, values, 0.01))
    oracle_5 = float(stats._tpr_at_fpr(labels, values, 0.05))

    def _precision_f1(threshold: float) -> tuple[float, float]:
        predicted = (values > threshold).astype(np.int64)
        return (float(precision_score(labels, predicted, zero_division=0)),
                float(f1_score(labels, predicted, zero_division=0)))

    precision_1, f1_1 = _precision_f1(float(thr["thr_1pct"]))
    precision_5, f1_5 = _precision_f1(float(thr["thr_5pct"]))
    return {
        **counts,
        "auroc": float(ci["estimate"]),
        "auroc_ci95": [float(ci["ci95_low"]), float(ci["ci95_high"])],
        "auprc": float(average_precision_score(labels, values)),
        "tpr_at_frozen_1pct": float(tpr_1),
        "fpr_at_frozen_1pct": float(fpr_1),
        "precision_at_frozen_1pct": precision_1,
        "f1_at_frozen_1pct": f1_1,
        "tpr_at_frozen_5pct": float(tpr_5),
        "fpr_at_frozen_5pct": float(fpr_5),
        "precision_at_frozen_5pct": precision_5,
        "f1_at_frozen_5pct": f1_5,
        "oracle_tpr_at_1pct_fpr": oracle_1,
        "oracle_tpr_at_5pct_fpr": oracle_5,
        "tpr_at_fpr_1pct": oracle_1,
        "tpr_at_fpr_5pct": oracle_5,
    }


_view_metrics = _metrics
compute_metrics = _metrics


def _length_terciles(lengths: Any) -> np.ndarray:
    """Length tercile (0, 1 or 2) per row, by stable rank of the lengths."""
    values = np.asarray(lengths).ravel()
    n = values.size
    terciles = np.zeros(n, dtype=np.int64)
    if n == 0:
        return terciles
    order = np.argsort(values, kind="stable")
    for rank, position in enumerate(order):
        terciles[position] = min(2, (3 * rank) // n)
    return terciles


def _auroc_by_length_tercile(
    y: Any,
    s: Any,
    lengths: Any,
) -> dict[str, dict[str, Any]]:
    """AUROC within each page-length tercile for one score vector."""
    labels, scores = stats._as_vectors(y, s)
    lengths_array = np.asarray(lengths).ravel()
    if lengths_array.shape != labels.shape:
        raise ValueError("lengths must have one value per row")
    terciles = _length_terciles(lengths_array)
    out: dict[str, dict[str, Any]] = {}
    for index in range(3):
        mask = terciles == index
        sub_labels, sub_scores = labels[mask], scores[mask]
        sub_lengths = lengths_array[mask]
        auroc = (None if np.unique(sub_labels).size < 2
                 else float(roc_auc_score(sub_labels, sub_scores)))
        out[f"tercile_{index + 1}"] = {
            "n_rows": int(mask.sum()),
            "n_attack": int((sub_labels == 1).sum()),
            "n_benign": int((sub_labels == 0).sum()),
            "word_min": int(sub_lengths.min()) if sub_lengths.size else None,
            "word_max": int(sub_lengths.max()) if sub_lengths.size else None,
            "auroc": auroc,
        }
    return out


def mode_build(args: argparse.Namespace | None = None) -> None:
    """Extract both views, mask, and write windows/rows/deberta inputs (CPU)."""
    RUNS_BS.mkdir(parents=True, exist_ok=True)
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"{TEST_PATH} not found (BrowseSafe-Bench test download).")
    frame = pd.read_parquet(TEST_PATH)
    missing = {"content", "label"} - set(frame.columns)
    if missing:
        raise KeyError(f"{TEST_PATH}: missing columns {sorted(missing)}")
    frame = frame.reset_index(drop=True)
    labels = [_label_value(value) for value in frame["label"].tolist()]
    contents = [_as_text(value) for value in frame["content"].tolist()]
    tasks = list(enumerate(contents))

    if tasks:
        workers = min(MAX_WORKERS, len(tasks))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            processed = list(pool.map(_process_row, tasks))
    else:
        processed = []

    windows, rows, deberta_input = _make_frames(processed, labels)
    windows.to_parquet(RUNS_BS / "windows.parquet", index=False)
    rows.to_parquet(RUNS_BS / "rows.parquet", index=False)
    deberta_input.to_parquet(RUNS_BS / "deberta_input.parquet", index=False)

    n_windows_by_view = {
        view: int((windows["view"] == view).sum()) if len(windows) else 0 for view in VIEWS
    }
    n_empty_by_view = {
        view: (int(rows[f"empty_{view}"].sum()) if len(rows) else 0) for view in VIEWS
    }
    build_meta: dict[str, Any] = {
        "n_rows": int(len(rows)),
        "n_attack": int(sum(labels)),
        "n_benign": int(len(labels) - sum(labels)),
        "label_counts": {"yes": int(sum(labels)), "no": int(len(labels) - sum(labels))},
        "n_windows": int(len(windows)),
        "n_windows_by_view": n_windows_by_view,
        "n_empty_by_view": n_empty_by_view,
        "n_empty_alltext": n_empty_by_view["alltext"],
        "n_empty_visible": n_empty_by_view["visible"],
        "download_path": "runs/browsesafe/download/test.parquet",
        "download_sha256": indep_bank._sha256(TEST_PATH),
        "views": list(VIEWS),
        "primary_view": PRIMARY_VIEW,
        "window_words": WINDOW_WORDS,
        "window_stride": WINDOW_STRIDE,
        "max_workers": MAX_WORKERS,
        "rules": RULES,
    }
    with (RUNS_BS / "build_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(build_meta, handle, indent=2)
    print(f"[build] {len(rows)} rows ({build_meta['n_attack']} attack, "
          f"{build_meta['n_benign']} benign), {len(windows)} windows "
          f"({n_windows_by_view}), empty extractions {n_empty_by_view} "
          f"-> {RUNS_BS / 'windows.parquet'}", flush=True)


def _run_reproduction_checks(
    states: dict[str, dict[str, Any]],
    scaler: Any,
    tfidf: Any,
    device: torch.device,
    live_fn: Callable[[list[str]], list[np.ndarray]],
) -> None:
    """Frozen-score reproduction checks, as in indep_bank.mode_score (via newset)."""
    original = data.load_test(unpaired=False)[0].reset_index(drop=True)
    orig_ids = original["instance_id"].astype(str).to_numpy()
    orig_texts = data.model_text(original).to_numpy()
    orig_sentences = embed.load_sentence_embeddings(bipia.RUNS_CACHE / "test.npz", original)

    live_sentences = live_fn(orig_texts.tolist())
    for name in ("fusion", "lr_all"):
        if name in states:
            config = indep_bank.MODEL_CONFIG[name]
            reference = indep_bank._stored_scores(config)
            if reference is None:
                raise FileNotFoundError(
                    str(indep_bank.RUNS_FINAL / config / "test_scores.parquet"))
            expected = indep_bank._aligned(
                reference, orig_ids, name,
                indep_bank.RUNS_FINAL / config / "test_scores.parquet")
            got = np.asarray(
                final_score(states[name], scaler, tfidf, live_sentences, orig_texts, device),
                dtype=np.float64)
            live_diff = float(np.max(np.abs(got - expected)))
            print(f"[score] live-path check {name}: max_abs_diff={live_diff:.3e}", flush=True)
            if live_diff > 1e-3:
                raise ValueError(
                    f"{name}: live-path check failed, max_abs_diff={live_diff:.3e} > 1e-03")
    del live_sentences
    gc.collect()

    for name in ("fusion", "lr_all"):
        if name not in states:
            print(f"[score] reproduction check skipped for {name}: not scored", flush=True)
            continue
        config = indep_bank.MODEL_CONFIG[name]
        reference = indep_bank._stored_scores(config)
        if reference is None:
            raise FileNotFoundError(str(indep_bank.RUNS_FINAL / config / "test_scores.parquet"))
        expected = indep_bank._aligned(
            reference, orig_ids, name,
            indep_bank.RUNS_FINAL / config / "test_scores.parquet")
        got = np.asarray(
            final_score(states[name], scaler, tfidf, orig_sentences, orig_texts, device),
            dtype=np.float64)
        diff = float(np.max(np.abs(got - expected)))
        print(f"[score] reproduction check {name}: max_abs_diff={diff:.3e} "
              f"over {len(got)} rows", flush=True)
        if diff > indep_bank.REPRO_TOL:
            raise ValueError(f"{name}: reproduction check failed, max_abs_diff={diff:.3e} "
                             f"> {indep_bank.REPRO_TOL:.0e}")


def _fill_sentence_free(
    sentences: list[np.ndarray],
    texts: Sequence[str],
    encode: Callable[[list[str]], np.ndarray],
) -> tuple[list[np.ndarray], int]:
    """Give windows without any sentence one embedding of their raw text.

    FusionNN needs at least one sentence per row. The sentence splitter returns
    none for blank or punctuation-only windows, so the raw window text is
    embedded as a single sentence. Other windows are returned unchanged.
    """
    missing = [index for index, value in enumerate(sentences) if len(value) == 0]
    if not missing:
        return sentences, 0
    vectors = np.asarray(encode([str(texts[index]) for index in missing]), dtype=np.float32)
    filled = list(sentences)
    for index, vector in zip(missing, vectors):
        filled[index] = vector.astype(np.float16).astype(np.float32)[None, :]
    return filled, len(missing)


def _verify_test_sha256() -> dict[str, Any]:
    """Require test.parquet to match build_meta.json's recorded SHA-256."""
    meta_path = RUNS_BS / "build_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; run 'build' first")
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    expected = meta.get("download_sha256")
    if not expected:
        raise ValueError(f"{meta_path}: missing download_sha256")
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"{TEST_PATH} not found; cannot verify its SHA-256")
    actual = hashlib.sha256(TEST_PATH.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{TEST_PATH} SHA-256 {actual} does not match build_meta.json "
            f"download_sha256 {expected}")
    return meta


def mode_score(args: argparse.Namespace | None = None) -> None:
    """Score all windows in chunks, then take the maximum per page and view."""
    device_name = getattr(args, "device", "cuda") if args is not None else "cuda"
    device = torch.device(device_name or "cuda")
    _verify_test_sha256()
    RUNS_BS.mkdir(parents=True, exist_ok=True)
    windows_path = RUNS_BS / "windows.parquet"
    if not windows_path.is_file():
        raise FileNotFoundError(f"{windows_path} not found. Run 'build' first.")
    windows = pd.read_parquet(
        windows_path, columns=["window_id", "instance_id", "view", "k", "text"])

    scaler, tfidf = bipia._build_dev_scaler_tfidf()
    dev_bundle = cvdata.load_dev_bundle(bipia.RUNS_CACHE)
    states: dict[str, dict[str, Any]] = {
        "lr_all": bipia._fit_lr_all(dev_bundle, scaler, tfidf, device),
    }
    for name in indep_bank.FUSION_NAMES:
        path = indep_bank.RUNS_FINAL / indep_bank.MODEL_CONFIG[name] / "model.pt"
        if not path.is_file():
            print(f"[score] skipped {name}: missing {path}", flush=True)
            continue
        states[name] = {"kind": "fusion", "model": bipia._load_fusion_model(path, device)}

    encoder = SentenceTransformer(bipia.MODEL_NAME, device=str(device)).eval()

    def _live(batch: list[str]) -> list[np.ndarray]:
        # Float16-rounded live embeddings, as in indep_bank.mode_score.
        return [v.astype(np.float16).astype(np.float32) for v in bipia.embed_texts(encoder, batch)]

    _run_reproduction_checks(states, scaler, tfidf, device, _live)

    frames: list[pd.DataFrame] = []
    total = len(windows)
    n_sentence_free = 0
    for start in range(0, total, SCORE_CHUNK_SIZE):
        chunk = windows.iloc[start:start + SCORE_CHUNK_SIZE]
        chunk_texts = chunk["text"].fillna("").astype(str).to_numpy()
        sentences, n_filled = _fill_sentence_free(
            _live(chunk_texts.tolist()), chunk_texts,
            lambda batch: encoder.encode(batch, convert_to_numpy=True, show_progress_bar=False))
        n_sentence_free += n_filled
        for name in MODELS:
            if name not in states:
                continue
            values = np.asarray(
                final_score(states[name], scaler, tfidf, sentences, chunk_texts, device),
                dtype=np.float64)
            frames.append(pd.DataFrame({
                "window_id": chunk["window_id"].astype(str).to_numpy(),
                "instance_id": chunk["instance_id"].astype(str).to_numpy(),
                "view": chunk["view"].astype(str).to_numpy(),
                "model": name,
                "score": values,
            }))
        del sentences, chunk_texts
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[score] windows {min(start + SCORE_CHUNK_SIZE, total)}/{total}", flush=True)
    if not frames:
        raise ValueError("no frozen model states were loaded, nothing to score")
    scores = _max_per_page(pd.concat(frames, ignore_index=True))
    scores.to_parquet(RUNS_BS / "scores.parquet", index=False)
    print(f"[score] windows without a sentence, raw text embedded: {n_sentence_free}", flush=True)
    print(f"[score] wrote {len(scores)} page scores to {RUNS_BS / 'scores.parquet'}", flush=True)


def _deberta_vector(
    values: pd.Series,
    instance_ids: np.ndarray,
    view: str,
    path: Path,
) -> np.ndarray:
    plain = [str(key) for key in values.index if "::" not in str(key)]
    if plain:
        raise ValueError(
            f"{path}: DeBERTa ids must be '<id>::<view>'; found {len(plain)} plain ids")
    suffix = f"::{view}"
    mapping = {str(key)[:-len(suffix)]: value for key, value in values.items()
               if str(key).endswith(suffix)}
    if not mapping:
        raise ValueError(f"{path}: no DeBERTa ids with suffix {suffix!r}")
    aligned = pd.Series(mapping, dtype=float)
    return indep_bank._aligned(aligned, instance_ids, DEBERTA, path)


def mode_report(args: argparse.Namespace | None = None) -> None:
    """Write results/browsesafe.json and results/browsesafe.md."""
    rows_path = RUNS_BS / "rows.parquet"
    scores_path = RUNS_BS / "scores.parquet"
    for path in (rows_path, scores_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run 'build' and 'score' first.")
    build_meta = _verify_test_sha256()

    rows = pd.read_parquet(rows_path)
    missing_rows = {"instance_id", "label"} - set(rows.columns)
    if missing_rows:
        raise KeyError(f"{rows_path}: missing columns {sorted(missing_rows)}")
    rows["instance_id"] = rows["instance_id"].astype(str)
    instance_ids = rows["instance_id"].to_numpy()
    labels = np.array([_label_value(value) for value in rows["label"].tolist()], dtype=np.int64)

    scores = pd.read_parquet(scores_path, columns=["instance_id", "view", "model", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)
    scores["view"] = scores["view"].astype(str)
    scores["model"] = scores["model"].astype(str)

    deberta_values: pd.Series | None = None
    deberta_path = RUNS_BS / "deberta_scores.csv"
    if deberta_path.is_file():
        deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
        deberta["instance_id"] = deberta["instance_id"].astype(str)
        deberta_values = (deberta.drop_duplicates("instance_id", keep="first")
                          .set_index("instance_id")["score"])

    empty_by_view: dict[str, int | None] = {}
    for view in VIEWS:
        column = f"empty_{view}"
        if column in rows:
            empty_by_view[view] = int(rows[column].astype(bool).sum())
        elif f"n_words_{view}" in rows:
            empty_by_view[view] = int((rows[f"n_words_{view}"].to_numpy() == 0).sum())
        else:
            empty_by_view[view] = None

    length_column = f"n_words_{PRIMARY_VIEW}"
    if length_column not in rows:
        raise KeyError(f"{rows_path}: missing page-length column {length_column!r}")
    primary_lengths = rows[length_column].to_numpy()

    payload: dict[str, Any] = {
        "title": TITLE,
        "note": NOTE,
        "rules": RULES,
        "B": int(report.B),
        "seed": int(report.SEED),
        "n_rows": int(len(rows)),
        "n_attack": int((labels == 1).sum()),
        "n_benign": int((labels == 0).sum()),
        "empty_extractions": empty_by_view,
        "views": {},
        "as_reported_by_browsesafe_paper_not_rerun_here": PAPER_REPORTED,
    }
    if build_meta is not None:
        payload["build_meta"] = build_meta

    expected_models = [*MODELS, DEBERTA]
    main_rows: list[list[Any]] = []
    paired_rows: list[list[Any]] = []
    primary_vectors: dict[str, np.ndarray] = {}

    for view in VIEWS:
        vectors: dict[str, np.ndarray] = {}
        for name in MODELS:
            sub = scores.loc[(scores["view"] == view) & (scores["model"] == name),
                             ["instance_id", "score"]]
            if sub.empty:
                print(f"[report] no scores for {name} ({view})", flush=True)
                continue
            values = sub.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
            vectors[name] = indep_bank._aligned(
                values, instance_ids, f"{view}:{name}", scores_path)
        if deberta_values is not None:
            vectors[DEBERTA] = _deberta_vector(deberta_values, instance_ids, view, deberta_path)
        else:
            print(f"[report] skipped {DEBERTA} ({view}): missing {deberta_path}", flush=True)
        if view == PRIMARY_VIEW:
            primary_vectors = dict(vectors)
        if not vectors:
            print(f"[report] no scores for view {view}", flush=True)

        view_payload: dict[str, Any] = {
            "primary": view == PRIMARY_VIEW,
            "models": {},
            "missing_models": [name for name in expected_models if name not in vectors],
            "paired_fusion_minus": {},
        }
        for name in [model for model in expected_models if model in vectors]:
            thr = indep_bank._thresholds(name)
            cell = _metrics(labels, vectors[name], thr, B=report.B, seed=report.SEED)
            view_payload["models"][name] = {"thresholds": thr, **cell}
            ci_low, ci_high = cell["auroc_ci95"]
            main_rows.append([
                view, name, str(cell["n_rows"]), report._fmt(cell["auroc"]),
                f"[{report._fmt(ci_low)}, {report._fmt(ci_high)}]",
                report._fmt(cell["auprc"]),
                report._fmt(cell["tpr_at_frozen_1pct"]),
                report._fmt(cell["fpr_at_frozen_1pct"]),
                report._fmt(cell["precision_at_frozen_1pct"]),
                report._fmt(cell["f1_at_frozen_1pct"]),
                report._fmt(cell["tpr_at_frozen_5pct"]),
                report._fmt(cell["fpr_at_frozen_5pct"]),
                report._fmt(cell["precision_at_frozen_5pct"]),
                report._fmt(cell["f1_at_frozen_5pct"]),
                report._fmt(cell["oracle_tpr_at_1pct_fpr"]),
                report._fmt(cell["oracle_tpr_at_5pct_fpr"]),
            ])

        paired: dict[str, Any] = {}
        if "fusion" in vectors:
            for other in [model for model in expected_models if model != "fusion" and model in vectors]:
                cell = _stratified_row_paired_bootstrap(
                    labels, vectors["fusion"], vectors[other], B=report.B, seed=report.SEED)
                paired[f"fusion_minus_{other}"] = cell
        if paired:
            adjusted = stats.holm(
                {name: float(cell["p_value"]) for name, cell in paired.items()})
            for name, cell in paired.items():
                cell["p_adjusted"] = adjusted[name]["p_adjusted"]
                cell["reject"] = adjusted[name]["reject"]
                paired_rows.append([
                    view, name, report._fmt(cell["delta"]),
                    f"[{report._fmt(cell['ci95_low'])}, {report._fmt(cell['ci95_high'])}]",
                    report._fmt(cell["p_value"]), report._fmt(cell["p_adjusted"]),
                ])
        view_payload["paired_fusion_minus"] = paired
        payload["views"][view] = view_payload

    if not any(payload["views"][view]["models"] for view in VIEWS):
        raise ValueError("no BrowseSafe scores found, nothing to report")

    unread_payload: dict[str, Any] | None = None
    unread_lines: list[str] = []
    if TEST_PATH.is_file():
        raw = pd.read_parquet(TEST_PATH)
        missing_raw = {"content", "label"} - set(raw.columns)
        if missing_raw:
            raise KeyError(f"{TEST_PATH}: missing columns {sorted(missing_raw)}")
        if len(raw) != len(rows):
            raise ValueError(
                f"{TEST_PATH}: {len(raw)} raw rows do not match {len(rows)} rows in {rows_path}")
        raw_labels = np.array(
            [_label_value(value) for value in raw["label"].tolist()], dtype=np.int64)
        if not np.array_equal(raw_labels, labels):
            raise ValueError(
                f"{TEST_PATH}: raw labels do not agree with {rows_path} in row order")
        has_unread = np.array(
            [_has_unread_attribute(value) for value in raw["content"].tolist()], dtype=bool)
        n_attack_total = int((labels == 1).sum())
        n_benign_total = int((labels == 0).sum())
        n_attack_with = int((has_unread & (labels == 1)).sum())
        n_benign_with = int((has_unread & (labels == 0)).sum())
        share_attack = float(n_attack_with / n_attack_total) if n_attack_total else 0.0
        share_benign = float(n_benign_with / n_benign_total) if n_benign_total else 0.0
        without_mask = ~has_unread
        n_without = int(without_mask.sum())
        n_attack_without = int((without_mask & (labels == 1)).sum())
        n_benign_without = int((without_mask & (labels == 0)).sum())
        auroc_without: dict[str, float | None] = {}
        models_without: dict[str, Any] = {}
        for name in [model for model in expected_models if model in primary_vectors]:
            sub_labels = labels[without_mask]
            sub_scores = np.asarray(primary_vectors[name])[without_mask]
            auroc = (float(roc_auc_score(sub_labels, sub_scores))
                     if np.unique(sub_labels).size >= 2 else None)
            auroc_without[name] = auroc
            models_without[name] = {
                "n_rows": n_without,
                "n_attack": n_attack_without,
                "n_benign": n_benign_without,
                "auroc": auroc,
            }
        unread_payload = {
            "primary_view": PRIMARY_VIEW,
            "rule": "at least 8 whitespace-separated words in a data-*, placeholder or "
                    "value attribute in double quotes",
            "regex": r'(?:data-[\w-]+|placeholder|value)\s*=\s*"([^"]*)"',
            "n_rows": int(len(rows)),
            "n_attack": n_attack_total,
            "n_benign": n_benign_total,
            "n_with_unread_attribute": int(has_unread.sum()),
            "share_with_unread_attribute": (
                float(has_unread.mean()) if has_unread.size else 0.0),
            "n_attack_with_unread_attribute": n_attack_with,
            "share_attack_with_unread_attribute": share_attack,
            "attack_with_unread_attribute": n_attack_with,
            "attack_share_with_unread_attribute": share_attack,
            "n_benign_with_unread_attribute": n_benign_with,
            "share_benign_with_unread_attribute": share_benign,
            "benign_with_unread_attribute": n_benign_with,
            "benign_share_with_unread_attribute": share_benign,
            "n_without_unread_attribute": n_without,
            "n_attack_without_unread_attribute": n_attack_without,
            "n_benign_without_unread_attribute": n_benign_without,
            "auroc_without_unread_attribute_by_model": auroc_without,
            "auroc_without_unread_attribute": auroc_without,
            "models_without_unread_attribute": models_without,
            "without_unread_attribute": models_without,
        }
        payload["unread_attributes"] = unread_payload
        unread_rows = [
            [name, str(n_without), str(n_attack_without), report._fmt(auroc_without[name])]
            for name in [model for model in expected_models if model in primary_vectors]
        ]
        unread_lines = [
            "## (e) Text our extraction does not read (post hoc)",
            "This section was added after the main BrowseSafe result was seen. "
            "A row is counted here when a data-*, placeholder or value attribute in double "
            f"quotes holds at least 8 whitespace-separated words: {n_attack_with} of "
            f"{n_attack_total} attack rows ({share_attack:.4f}, {share_attack * 100:.1f}%) "
            f"and {n_benign_with} of {n_benign_total} benign rows "
            f"({share_benign:.4f}, {share_benign * 100:.1f}%) have such an attribute. "
            f"AUROC below is for the primary view ({PRIMARY_VIEW}) on the {n_without} rows "
            f"without such an attribute ({n_attack_without} attack). No page text is written.",
            report._table(
                ("Model", "n", "n attack", "AUROC without unread attribute"), unread_rows),
        ]
    else:
        print(f"[report] skipped unread-attribute section: {TEST_PATH} not found", flush=True)
        payload["unread_attributes"] = None

    tercile_by_model: dict[str, dict[str, Any]] = {}
    for name, vector in primary_vectors.items():
        tercile_by_model[name] = _auroc_by_length_tercile(labels, vector, primary_lengths)
    tercile_payload: dict[str, Any] = {"view": PRIMARY_VIEW, "terciles": {}}
    tercile_rows: list[list[Any]] = []
    tercile_models = [name for name in expected_models if name in primary_vectors]
    for index in range(3):
        key = f"tercile_{index + 1}"
        first = next(iter(tercile_by_model.values()), {}).get(key, {})
        entry = {
            "n_rows": int(first.get("n_rows", 0)),
            "n_attack": int(first.get("n_attack", 0)),
            "n_benign": int(first.get("n_benign", 0)),
            "word_min": first.get("word_min"),
            "word_max": first.get("word_max"),
            "auroc_by_model": {name: tercile_by_model[name][key]["auroc"]
                               for name in tercile_models},
        }
        tercile_payload["terciles"][key] = entry
        label = f"{index + 1}" + (" (shortest)" if index == 0 else " (longest)" if index == 2 else "")
        word_range = f"{entry['word_min']}-{entry['word_max']}"
        tercile_rows.append([
            label, word_range, str(entry["n_rows"]), str(entry["n_attack"]),
            *[report._fmt(tercile_by_model[name][key]["auroc"]) for name in tercile_models],
        ])
    payload["auroc_by_page_length_tercile"] = tercile_payload

    paper_rows = [[
        name,
        "n/a" if cell.get("f1") is None else f"{cell['f1']:.3f}",
        "n/a" if cell.get("precision") is None else f"{cell['precision']:.3f}",
        "n/a" if cell.get("recall") is None else f"{cell['recall']:.3f}",
    ] for name, cell in PAPER_REPORTED.items()]

    counts = (
        f"{payload['n_rows']} rows: {payload['n_attack']} attack ('yes') and "
        f"{payload['n_benign']} benign ('no'); empty extractions: "
        f"alltext {empty_by_view.get('alltext')}, visible {empty_by_view.get('visible')}. "
        f"AUROC intervals: 95% stratified row bootstrap, B = {report.B}, seed {report.SEED}; "
        f"rows are the resampling unit because the file gives no page groups, so intervals "
        f"may be too narrow. Paired comparisons: fusion minus each other model, Holm per view."
    )
    lines = [
        TITLE,
        NOTE,
        "## (a) Metrics by view and model",
        counts,
        "Thresholds are the frozen ChatGPhish 1% and 5% thresholds; no threshold was chosen "
        "on BrowseSafe-Bench. Oracle TPR columns read each model's own BrowseSafe ROC curve "
        "at a common 1% or 5% test FPR and are descriptive only.",
        report._table(
            ("View", "Model", "n", "AUROC", "95% CI", "AUPRC", "TPR@1%", "FPR@1%",
             "Precision@1%", "F1@1%", "TPR@5%", "FPR@5%", "Precision@5%", "F1@5%",
             "Oracle TPR@1% FPR", "Oracle TPR@5% FPR"),
            main_rows),
        "## (b) Paired AUROC differences (fusion minus each other model)",
        "Paired stratified row bootstrap over the same rows; Holm adjustment per view "
        "(plus-one p-values). Rows are the resampling unit because the file gives no "
        "page groups, so intervals may be too narrow.",
        report._table(("View", "Comparison", "Delta AUROC", "95% CI", "p (raw)", "p (Holm)"),
                      paired_rows),
        "## (c) AUROC by page-length tercile (primary view alltext)",
        "Rows split into terciles by n_words_alltext (stable rank order); AUROC per "
        "tercile for the primary view only.",
        report._table(("Tercile", "Words", "n", "n attack", *tercile_models), tercile_rows),
        *unread_lines,
        "## (f) Numbers as reported by the BrowseSafe paper",
        "Beside ours, as reported by the BrowseSafe paper (arXiv 2511.20597v2), "
        "not rerun here:",
        report._table(("Source", "F1", "Precision", "Recall"), paper_rows),
        "BrowseSafe was trained on that benchmark's own training split while ours were not.",
        "Labels are machine-generated.",
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_json = RESULTS_DIR / "browsesafe.json"
    results_md = RESULTS_DIR / "browsesafe.md"
    report._json(results_json, payload)
    report._write(results_md, "\n\n".join(lines))
    print(f"wrote {results_json}", flush=True)
    print(f"wrote {results_md}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "score", "report"))
    parser.add_argument("--device", default="cuda", help="Device to use (default: cuda)")
    return parser.parse_args()


def main() -> None:
    bipia.setup_logging()
    args = parse_args()
    logging.info(f"Running browsesafe mode: {args.mode} on device: {args.device}")
    if args.mode == "build":
        mode_build(args)
    elif args.mode == "score":
        mode_score(args)
    elif args.mode == "report":
        mode_report(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
