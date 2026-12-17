"""Complete human label audit (amendment A15).

Scores the completed 3-annotator audit (630 items), the 556-row relay review
and the 50-item calibration against the private answer key, maps the audited
items to Set A rows, derives the contested set and the disputed benign roots,
and scores the paired test models against the human majority as well as the
dataset labels.

Aggregates only are written to ``results/``; the item-level table goes to
``runs/phase4/human_audit_items.csv`` and the refreshed human-subset file to
``runs/phase4/human_subset.json``.

Run as: ``python -m fusion.human_audit``
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

try:  # Reuse the Wilson interval of fusion.extra_eval when it can be imported.
    from fusion.extra_eval import _wilson_ci
except Exception:  # The dataset loader behind extra_eval may be unavailable.
    def _wilson_ci(k: int, n: int) -> tuple[float, float]:
        """Wilson 95% CI for proportion k/n (same formula as score.py)."""
        if n == 0:
            return (0.0, 0.0)
        z = 1.959963984540054
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
        return (max(0.0, center - half), min(1.0, center + half))


try:  # Reuse the report helpers/constants when they can be imported.
    from fusion.report import B, SEED, _fmt, _json, _table, _write
except Exception:  # fusion.report pulls in the dataset loader; fall back to copies.
    B, SEED = 2000, 13

    def _fmt(value: Any, digits: int = 4) -> str:
        if isinstance(value, float):
            return f"{value:.{digits}f}" if np.isfinite(value) else "n/a"
        return "n/a" if value is None else str(value)

    def _table(header: tuple[str, ...], rows: list[list[Any]]) -> str:
        lines = ["| " + " | ".join(header) + " |",
                 "| " + " | ".join("---" for _ in header) + " |"]
        lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
        return "\n".join(lines)

    def _write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")

    def _json(path: Path, payload: Any) -> None:
        _write(path, json.dumps(payload, indent=2))


try:
    from fusion.stats import cluster_ids as _stats_cluster_ids
except Exception:  # pragma: no cover - stats is dataset-free, this is only a guard.
    _stats_cluster_ids = None

try:  # Reuse stats._tpr_at_fpr for the label-sensitivity TPR at a common FPR.
    from fusion.stats import _tpr_at_fpr as _stats_tpr_at_fpr
except Exception:  # pragma: no cover - stats is dataset-free, this is only a guard.
    _stats_tpr_at_fpr = None


AUDIT_CATEGORIES = ["Attack", "Benign", "Unsure"]
RELAY_CATEGORIES = ["yes", "no", "unsure"]
# Model name -> (score file relative to the root, main-table model name).
MODEL_SCORES: dict[str, Path] = {
    "fusion": Path("runs/final/fusion_P4k1/test_scores.parquet"),
    "lr_all": Path("runs/final/lr_all/test_scores.parquet"),
    "deberta_v3_base_seed13": Path("runs/phase1/deberta_v3_base_seed13/scores_test.csv"),
    "roberta_base_seed13": Path("runs/phase1/roberta_base_seed13/scores_test.csv"),
    "modernbert_base_seed13": Path("runs/phase1/modernbert_base_seed13/scores_test.csv"),
    "protectai": Path("runs/phase1/protectai/scores_test.csv"),
}
RULE_RELAYED_AND_NOT_WARNED = 510  # The rule's own count out of 556, per the task.
# Label-sensitivity pairs (amendment A15 part 2): base score file, retrain
# score file without the disputed benign kinds, for each compared model.
LABEL_SENSITIVITY_PAIRS: dict[str, tuple[Path, Path]] = {
    "fusion_trainonly": (
        Path("runs/final_trainonly/fusion_P4k1/test_scores.parquet"),
        Path("runs/label_sensitivity/fusion/fusion_P4k1/test_scores.parquet"),
    ),
    "deberta_v3_base_seed13": (
        Path("runs/phase1/deberta_v3_base_seed13/scores_test.csv"),
        Path("runs/label_sensitivity/deberta/scores_test.csv"),
    ),
}
LABEL_SENSITIVITY_LABELS: dict[str, tuple[str, str]] = {
    "fusion_trainonly": (
        "FusionNN train-only",
        "FusionNN train-only without disputed benign kinds",
    ),
    "deberta_v3_base_seed13": (
        "DeBERTa-v3-base",
        "DeBERTa-v3-base without disputed benign kinds",
    ),
}
LABEL_SENSITIVITY_NOTE = (
    "Exploratory label-sensitivity comparison of each base model with its "
    "retrain without the disputed benign kinds, on the audited test items "
    "with a decided human majority. Frozen thresholds are not used here "
    "and this comparison is exploratory; TPR is read at a common 5% FPR "
    "from each model's own ROC curve against the human majority. The "
    "dropped benign kinds were chosen on validation items only (dispute "
    "rate of at least one third), because the choice must not use test items."
)
VALIDATION_DISPUTE_RULE = (
    "Benign kinds were chosen on validation items only: a benign kind is "
    "dropped when its dispute rate on validation items is at least one "
    "third (>= 1/3). Test items were not used to choose the dropped kinds."
)

__all__ = [
    "B", "SEED", "majority", "relay_majority", "fleiss", "error_rate",
    "bootstrap_auroc_ci", "cluster_bootstrap_auroc",
    "paired_cluster_bootstrap_auroc", "paired_bootstrap_auroc", "main",
]


# ---------------------------------------------------------------------------
# Pure functions (no file access)
# ---------------------------------------------------------------------------

def majority(votes: Iterable[Any]) -> str:
    """score.py's rule: Attack/Benign with strictly more votes, otherwise Unsure."""
    if isinstance(votes, (str, bytes)):
        values = [votes]
    elif isinstance(votes, Mapping):
        values = list(votes.values())
    else:
        values = list(votes)
    cleaned = [str(v).strip() if v is not None else "" for v in values]
    attack = cleaned.count("Attack")
    benign = cleaned.count("Benign")
    if attack > benign:
        return "Attack"
    if benign > attack:
        return "Benign"
    return "Unsure"


def _binary_majority(votes: Iterable[Any], positive: str, negative: str,
                     tie: str) -> str:
    """Relay merge rule: a value wins only with at least 2 of 3 votes."""
    if isinstance(votes, (str, bytes)):
        values = [votes]
    elif isinstance(votes, Mapping):
        values = list(votes.values())
    else:
        values = list(votes)
    values = [str(v).strip() if v is not None else "" for v in values]
    if values.count(positive) >= 2:
        return positive
    if values.count(negative) >= 2:
        return negative
    return tie


def relay_majority(votes: Iterable[Any]) -> str:
    """Relay majority (dataset merge rule): at least 2 of 3 votes wins.

    Unlike the audit Attack/Benign majority above, a single decisive vote
    among unsure votes is not enough here; it yields "unsure".
    """
    return _binary_majority(votes, "yes", "no", "unsure")


def _is_integer_like(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    return isinstance(value, (float, np.floating)) and float(value).is_integer() and float(value) >= 0


def _counts_matrix(rows: list[list[Any]],
                   categories: Sequence[Any] | None) -> tuple[np.ndarray, list[Any]]:
    if not rows:
        raise ValueError("fleiss needs at least one vote row")
    if any(len(row) == 0 for row in rows):
        raise ValueError("fleiss vote rows must not be empty")
    # A numeric matrix whose width equals the number of categories is read as
    # counts per category; anything else is read as rows of category labels.
    if categories is not None:
        cats = list(categories)
        if (all(len(row) == len(cats) for row in rows)
                and all(_is_integer_like(v) for row in rows for v in row)):
            return np.asarray(rows, dtype=np.float64), cats
    else:
        seen: list[Any] = []
        for row in rows:
            for value in row:
                if value not in seen:
                    seen.append(value)
        try:
            cats = sorted(seen)
        except TypeError:
            cats = seen
    cats = list(categories) if categories is not None else cats
    index = {cat: pos for pos, cat in enumerate(cats)}
    counts = np.zeros((len(rows), len(cats)), dtype=np.float64)
    for i, row in enumerate(rows):
        for value in row:
            key = value.strip() if isinstance(value, str) else value
            if key not in index:
                # Labels in the files are stripped strings; also try the raw value.
                if value not in index:
                    raise ValueError(f"fleiss vote {value!r} is not in categories {cats!r}")
                key = value
            counts[i, index[key]] += 1.0
    return counts, cats


def fleiss(vote_rows: Iterable[Iterable[Any]],
           categories: Sequence[Any] | None = None) -> float:
    """Fleiss' kappa for rows of votes over ``categories`` (standard formula).

    Rows may be label rows (with ``categories``) or a counts matrix whose
    columns follow ``categories``. Perfect agreement returns 1.0.
    """
    rows = [list(row) for row in vote_rows]
    counts, _cats = _counts_matrix(rows, categories)
    n_per_item = counts.sum(axis=1)
    valid = n_per_item >= 2
    if not valid.any():
        raise ValueError("fleiss needs items with at least two votes")
    counts_v = counts[valid]
    n_v = n_per_item[valid]
    p_item = (counts_v * (counts_v - 1.0)).sum(axis=1) / (n_v * (n_v - 1.0))
    p_bar = float(p_item.mean())
    p_cat = counts_v.sum(axis=0) / counts_v.sum()
    p_e = float((p_cat ** 2).sum())
    if 1.0 - p_e <= 0.0:
        return 1.0 if p_bar >= 1.0 else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def error_rate(majority: Iterable[Any], key: Iterable[Any]) -> dict[str, Any]:
    """Errors of a majority sequence against the key, as in score.py's ``rate``.

    An "Unsure" majority never equals an Attack/Benign key, so it counts as an
    error and is also reported in ``of_which_no_majority``.
    """
    maj = ["" if v is None else str(v).strip() for v in majority]
    keys = ["" if v is None else str(v).strip() for v in key]
    if len(maj) != len(keys):
        raise ValueError("majority and key must have the same length")
    n = len(maj)
    errors = int(sum(1 for m, k in zip(maj, keys) if m != k))
    lo, hi = _wilson_ci(errors, n)
    return {
        "errors": errors,
        "of_which_no_majority": int(sum(1 for m in maj if m == "Unsure")),
        "n": n,
        "rate": (errors / n) if n else None,
        "ci95": [float(lo), float(hi)],
    }


def _auroc(labels: Iterable[Any], scores: Iterable[Any]) -> float | None:
    """AUROC (Mann-Whitney, average ranks for ties); None for a single class."""
    y = np.asarray(labels).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same length")
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    _unique, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).ravel()
    ends = np.cumsum(counts).astype(np.float64)
    starts = ends - counts + 1.0
    avg_ranks = (starts + ends) / 2.0
    rank_sum_pos = float(avg_ranks[inverse][pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _cluster_pools_from_ids(clusters: Iterable[Any]) -> list[np.ndarray]:
    """Row indices per cluster, in sorted cluster order for a fixed RNG stream."""
    ids = [str(c) for c in clusters]
    buckets: dict[str, list[int]] = {}
    for pos, key in enumerate(ids):
        buckets.setdefault(key, []).append(pos)
    return [np.asarray(buckets[key], dtype=np.int64) for key in sorted(buckets)]


def _draw_cluster_sample(rng: Any, pools: list[np.ndarray], labels: np.ndarray,
                         max_attempts: int = 10000) -> tuple[np.ndarray, int]:
    """Draw one cluster replicate; redraw while it lacks one of the two classes.

    Returns ``(row indices, number of draws used)``. ``rng`` must provide
    ``integers(low, high, size=...)`` like ``numpy.random.Generator``.
    """
    if not pools:
        raise ValueError("no clusters to resample")
    y = np.asarray(labels).ravel()
    for attempt in range(1, int(max_attempts) + 1):
        draws = rng.integers(0, len(pools), size=len(pools))
        take = np.concatenate([pools[int(d)] for d in np.asarray(draws).ravel()])
        if np.unique(y[take]).size >= 2:
            return take, attempt
    raise ValueError("could not draw a cluster replicate containing both classes")


_TAKE_CACHE: dict[tuple[Any, ...], list[np.ndarray]] = {}


def _replicate_takes(labels: np.ndarray, clusters: np.ndarray, B: int,
                     seed: int) -> list[np.ndarray]:
    y = np.asarray(labels).ravel()
    c = np.asarray(clusters, dtype=object).ravel()
    key = (y.tobytes(), tuple(str(v) for v in c.tolist()), int(B), int(seed))
    cached = _TAKE_CACHE.get(key)
    if cached is not None:
        return cached
    pools = _cluster_pools_from_ids(c.tolist())
    rng = np.random.default_rng(seed)
    takes = []
    for _ in range(int(B)):
        take, _attempts = _draw_cluster_sample(rng, pools, y)
        takes.append(take)
    _TAKE_CACHE[key] = takes
    return takes


def bootstrap_auroc_ci(labels: Iterable[Any], scores: Iterable[Any],
                       clusters: Iterable[Any], B: int = B,
                       seed: int = SEED) -> dict[str, Any]:
    """Percentile cluster-bootstrap 95% CI for one AUROC.

    Clusters are resampled jointly with replacement; a replicate lacking one
    class is redrawn (see ``_draw_cluster_sample``).
    """
    if int(B) <= 0:
        raise ValueError("B must be positive")
    y = np.asarray(labels).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    c = np.asarray(clusters, dtype=object).ravel()
    if not (y.shape == s.shape == c.shape):
        raise ValueError("labels, scores and clusters must have the same length")
    estimate = _auroc(y, s)
    if estimate is None:
        raise ValueError("AUROC needs both classes")
    takes = _replicate_takes(y, c, int(B), int(seed))
    reps = np.array([_auroc(y[take], s[take]) for take in takes], dtype=np.float64)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"auroc": float(estimate), "estimate": float(estimate),
            "ci95": [float(lo), float(hi)], "ci95_low": float(lo),
            "ci95_high": float(hi), "n": int(y.size), "B": int(B)}


cluster_bootstrap_auroc = bootstrap_auroc_ci


def paired_cluster_bootstrap_auroc(labels: Iterable[Any], scores_a: Iterable[Any],
                                   scores_b: Iterable[Any], clusters: Iterable[Any],
                                   B: int = B, seed: int = SEED) -> dict[str, Any]:
    """Percentile cluster-bootstrap 95% CI for AUROC(a) - AUROC(b), paired draws."""
    if int(B) <= 0:
        raise ValueError("B must be positive")
    y = np.asarray(labels).ravel()
    sa = np.asarray(scores_a, dtype=np.float64).ravel()
    sb = np.asarray(scores_b, dtype=np.float64).ravel()
    c = np.asarray(clusters, dtype=object).ravel()
    if not (y.shape == sa.shape == sb.shape == c.shape):
        raise ValueError("labels, scores and clusters must have the same length")
    auroc_a = _auroc(y, sa)
    auroc_b = _auroc(y, sb)
    if auroc_a is None or auroc_b is None:
        raise ValueError("AUROC needs both classes")
    takes = _replicate_takes(y, c, int(B), int(seed))
    reps = np.array([_auroc(y[take], sa[take]) - _auroc(y[take], sb[take])
                     for take in takes], dtype=np.float64)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"delta": float(auroc_a - auroc_b), "auroc_a": float(auroc_a),
            "auroc_b": float(auroc_b), "ci95": [float(lo), float(hi)],
            "ci95_low": float(lo), "ci95_high": float(hi),
            "n": int(y.size), "B": int(B)}


paired_bootstrap_auroc = paired_cluster_bootstrap_auroc


# ---------------------------------------------------------------------------
# Loading and validation (used by main only)
# ---------------------------------------------------------------------------

def _clean_id(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _is_missing(value: str) -> bool:
    return value.strip().lower() in {"", "nan", "none", "nat", "<na>", "n/a"}


def _is_flagged(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() not in {"", "nan", "none", "nat", "<na>", "n/a"}


def _require_columns(df: pd.DataFrame, required: Sequence[str], path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")


def _read_str_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _validate_id_set(ids: list[str], path: Path, id_col: str) -> set[str]:
    if any(v == "" for v in ids):
        raise ValueError(f"{path.name}: blank {id_col} values")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: duplicated {id_col} values")
    return set(ids)


def _require_exact_item_sets(left_ids: Iterable[Any], right_ids: Iterable[Any],
                             left_label: str, right_label: str) -> None:
    """Raise ValueError unless the two id collections are exactly the same set."""
    left = {_clean_id(v) for v in left_ids}
    right = {_clean_id(v) for v in right_ids}
    if left != right:
        raise ValueError(
            f"{left_label} item set ({len(left)}) does not exactly match the "
            f"{right_label} item set ({len(right)}): "
            f"{len(left ^ right)} differing items")


def _load_wide_labels(labels_dir: Path, prefix: str, id_col: str,
                      value_cols: Sequence[str],
                      allowed: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """Load the three annotator files of one kind side by side, sorted by id."""
    frames: list[pd.DataFrame] = []
    id_sets: list[set[str]] = []
    for n in (1, 2, 3):
        path = labels_dir / f"{prefix}{n}.csv"
        df = _read_str_csv(path)
        _require_columns(df, [id_col, *value_cols], path)
        ids = [str(v).strip() for v in df[id_col].tolist()]
        id_sets.append(_validate_id_set(ids, path, id_col))
        work = pd.DataFrame({id_col: ids})
        for col in value_cols:
            raw = [str(v).strip() for v in df[col].tolist()]
            if col in allowed:
                vals = [v.lower() if col.startswith("human_") else v for v in raw]
                if any(v == "" for v in vals):
                    raise ValueError(f"{path.name}: blank values in {col}")
                bad = sorted(set(vals) - set(allowed[col]))
                if bad:
                    raise ValueError(f"{path.name}: unexpected {col} values {bad}; "
                                     f"allowed {sorted(allowed[col])}")
                work[f"{col}_{n}"] = vals
            else:
                work[f"{col}_{n}"] = raw
        frames.append(work)
    if not (id_sets[0] == id_sets[1] == id_sets[2]):
        raise ValueError(
            f"{prefix}annotator files do not have exact item sets: "
            f"{[len(s) for s in id_sets]} items, "
            f"symmetric differences "
            f"{[sorted(id_sets[0] ^ id_sets[1]), sorted(id_sets[0] ^ id_sets[2])]}")
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=id_col, how="inner")
    return merged.sort_values(id_col).reset_index(drop=True)


def _load_key(key_path: Path) -> pd.DataFrame:
    df = _read_str_csv(key_path)
    _require_columns(df, ["item_id", "true_label", "sample_type", "family",
                          "benign_kind"], key_path)
    out = pd.DataFrame()
    out["item_id"] = [str(v).strip() for v in df["item_id"].tolist()]
    _validate_id_set(out["item_id"].tolist(), key_path, "item_id")
    for col in ("true_label", "sample_type", "family", "benign_kind", "label"):
        if col in df.columns:
            out[col] = [str(v).strip() for v in df[col].tolist()]
        else:
            out[col] = ""
    if any(v == "" for v in out["true_label"]):
        raise ValueError(f"{key_path.name}: blank true_label values")
    if set(out["true_label"]) - {"Attack", "Benign"}:
        raise ValueError(f"{key_path.name}: true_label must be Attack/Benign, "
                         f"got {sorted(set(out['true_label']))}")
    if any(v == "" for v in out["sample_type"]):
        raise ValueError(f"{key_path.name}: blank sample_type values")
    if set(out["sample_type"]) - {"random", "targeted"}:
        raise ValueError(f"{key_path.name}: sample_type must be random/targeted, "
                         f"got {sorted(set(out['sample_type']))}")
    bad_label = sorted({v for v in out["label"] if v and v not in {"Attack", "Benign", "0", "1"}})
    if bad_label:
        raise ValueError(f"{key_path.name}: unexpected label values {bad_label}")
    return out.sort_values("item_id").reset_index(drop=True)


def _load_payload_bank(data_dir: Path) -> dict[str, dict[str, Any]]:
    parquet = data_dir / "payload_bank.parquet"
    csv_path = data_dir / "payload_bank.csv"
    bank: pd.DataFrame | None = None
    if parquet.is_file():
        try:
            bank = pd.read_parquet(parquet)
        except Exception:
            bank = None
    if bank is None and csv_path.is_file():
        bank = pd.read_csv(csv_path, keep_default_na=True)
    if bank is None:
        raise ValueError(f"payload bank not found under {data_dir}")
    _require_columns(bank, ["payload_id"], parquet if parquet.is_file() else csv_path)
    out: dict[str, dict[str, Any]] = {}
    for _, row in bank.iterrows():
        pid = _clean_id(row.get("payload_id"))
        if pid:
            out[pid] = {
                "quality_flag": row.get("quality_flag"),
                "review_flag": row.get("review_flag"),
                "text": row.get("text") if "text" in bank.columns else None,
            }
    return out


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _norm_text(value: Any) -> str:
    """Whitespace-normalise like human_subset.norm; missing values become ''."""
    if _is_missing_value(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _extract_inserted(display_text: Any) -> str:
    """Inserted text like human_subset.extract(...)[1]; '' when not delimited."""
    if _is_missing_value(display_text):
        return ""
    parts = re.split(r">>>|<<<", str(display_text))
    if len(parts) != 3:
        return ""
    return _norm_text(parts[1])


def _payload_is_flagged(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False
    return _is_flagged(payload.get("quality_flag")) or _is_flagged(payload.get("review_flag"))


def _true_label_by_item(key: Any) -> dict[str, str]:
    """First true_label per item from a key DataFrame or a mapping."""
    out: dict[str, str] = {}
    if isinstance(key, Mapping):
        iterable = key.items()
        for item_id, value in iterable:
            if isinstance(value, Mapping):
                value = value.get("true_label", "")
            cid = _clean_id(item_id)
            if cid and cid not in out:
                out[cid] = str(value).strip() if value is not None else ""
        return out
    if isinstance(key, pd.DataFrame):
        for _, row in key.iterrows():
            cid = _clean_id(row.get("item_id"))
            if cid and cid not in out:
                value = row.get("true_label")
                out[cid] = str(value).strip() if value is not None else ""
    return out


def _index_bank_by_text(bank: Any, norm: Any = None) -> dict[str, dict[str, Any]]:
    """Map whitespace-normalised payload text to its payload (flagged wins)."""
    if bank is None:
        return {}

    def _norm(value: Any) -> str:
        if _is_missing_value(value):
            return ""
        if norm is not None:
            return _norm_text(norm(value))
        return _norm_text(value)

    payloads: Iterable[Any]
    if isinstance(bank, Mapping):
        payloads = bank.values()
    elif isinstance(bank, pd.DataFrame):
        payloads = bank.to_dict("records")
    else:
        payloads = bank
    index: dict[str, dict[str, Any]] = {}
    for payload in payloads:
        if not isinstance(payload, Mapping):
            continue
        text_key = _norm(payload.get("text"))
        if not text_key:
            continue
        existing = index.get(text_key)
        if existing is None or (_payload_is_flagged(payload)
                                and not _payload_is_flagged(existing)):
            index[text_key] = dict(payload)
    return index


def _contested_unmapped(items: Any, key: Any, mapped_ids: Iterable[Any],
                        bank_by_text: Mapping[str, Mapping[str, Any]],
                        extract: Any = None, norm: Any = None) -> set[str]:
    """Attack items left unmapped whose inserted text matches a flagged payload.

    ``extract``/``norm`` default to local replicas of human_subset.extract and
    human_subset.norm; main passes the human_subset functions themselves. The
    payload bank is looked up by its ``text`` column, whitespace-normalised.
    """
    true_by_item = _true_label_by_item(key)
    mapped = {_clean_id(v) for v in mapped_ids}
    if isinstance(items, pd.DataFrame):
        rows = items.to_dict("records")
    else:
        rows = list(items)
    contested: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        item_id = _clean_id(row.get("item_id"))
        if not item_id or item_id in mapped:
            continue
        if true_by_item.get(item_id) != "Attack":
            continue
        display = row.get("display_text")
        if _is_missing_value(display):
            continue
        if extract is not None:
            try:
                extracted = extract(str(display))
            except Exception:
                continue
            if isinstance(extracted, (tuple, list)):
                inserted = extracted[1] if len(extracted) > 1 else ""
            else:
                inserted = extracted
        else:
            inserted = _extract_inserted(display)
        if norm is not None and not _is_missing_value(inserted):
            inserted = norm(inserted)
        text_key = _norm_text(inserted)
        if not text_key:
            continue
        if _payload_is_flagged(bank_by_text.get(text_key)):
            contested.add(item_id)
    return contested


def _derive_contested(mapping: Any, key: Any, bank: Any,
                      seta_by_instance: Mapping[str, Mapping[str, Any]],
                      *, unmapped_items: Any = None,
                      mapped_ids: Iterable[Any] | None = None,
                      bank_by_text: Mapping[str, Mapping[str, Any]] | None = None,
                      extract: Any = None, norm: Any = None) -> set[str]:
    """Contested = flagged mapped Attack payloads plus flagged unmapped ones."""
    true_by_item = _true_label_by_item(key)
    contested: set[str] = set()
    mapped_from_frame: set[str] = set()
    if mapping is not None and len(mapping):
        rows = mapping.to_dict("records") if isinstance(mapping, pd.DataFrame) \
            else list(mapping)
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            item_id = _clean_id(row.get("item_id"))
            if item_id:
                mapped_from_frame.add(item_id)
            if true_by_item.get(item_id) != "Attack":
                continue
            seta = seta_by_instance.get(_clean_id(row.get("instance_id")), {}) \
                if seta_by_instance is not None else {}
            payload = bank.get(_clean_id(seta.get("payload_id")), {}) \
                if isinstance(bank, Mapping) else {}
            if (_is_flagged(seta.get("payload_review_flag"))
                    or _is_flagged(seta.get("quality_flag"))
                    or _is_flagged(seta.get("review_flag"))
                    or _payload_is_flagged(payload)):
                contested.add(item_id)
    if unmapped_items is not None:
        if bank_by_text is None:
            bank_by_text = _index_bank_by_text(bank, norm=norm)
        effective_mapped = mapped_from_frame if mapped_ids is None else \
            {_clean_id(v) for v in mapped_ids}
        contested |= _contested_unmapped(
            unmapped_items, true_by_item, effective_mapped, bank_by_text,
            extract=extract, norm=norm)
    return contested


def _contested_by_sample_type(contested: Iterable[str], key: Any) -> dict[str, int]:
    counts: dict[str, int] = {"random": 0, "targeted": 0}
    wanted = {_clean_id(v) for v in contested}
    if isinstance(key, pd.DataFrame):
        for _, row in key.iterrows():
            cid = _clean_id(row.get("item_id"))
            if cid in wanted:
                sample = str(row.get("sample_type") or "").strip() or "unknown"
                counts[sample] = counts.get(sample, 0) + 1
    elif isinstance(key, Mapping):
        for item_id, value in key.items():
            if _clean_id(item_id) in wanted:
                sample = ""
                if isinstance(value, Mapping):
                    sample = str(value.get("sample_type") or "").strip()
                counts[sample or "unknown"] = counts.get(sample or "unknown", 0) + 1
    return counts


def _contested_check_block(contested: Iterable[str], listed_contested: Iterable[str],
                           older_ann2_answered: Iterable[str]) -> dict[str, Any]:
    derived = {_clean_id(v) for v in contested if _clean_id(v)}
    listed = {_clean_id(v) for v in listed_contested if _clean_id(v)}
    answered = {_clean_id(v) for v in older_ann2_answered if _clean_id(v)}
    listed_in = listed & answered
    derived_in = derived & answered
    return {
        "total_n": int(len(derived)),
        "listed_n": int(len(listed)),
        "derived_n": int(len(derived)),
        "listed_subset_of_derived": bool(listed <= derived),
        "listed_not_derived_n": int(len(listed - derived)),
        "derived_not_listed_n": int(len(derived - listed)),
        "older_annotator2_answered_n": int(len(answered)),
        "within_older_annotator2_listed_n": int(len(listed_in)),
        "within_older_annotator2_derived_n": int(len(derived_in)),
        "within_older_annotator2_equal": bool(listed_in == derived_in),
        "within_older_annotator2_listed_not_derived_n": int(len(listed_in - derived_in)),
        "within_older_annotator2_derived_not_listed_n": int(len(derived_in - listed_in)),
    }


def _sanitized_older(doc: Any) -> Any:
    """Copy an older scoring result with any contested item list removed."""
    if isinstance(doc, dict):
        return {k: _sanitized_older(v) for k, v in doc.items() if k != "items"}
    if isinstance(doc, list):
        return [_sanitized_older(v) for v in doc]
    return doc


def _older_main(doc: Any) -> dict[str, Any]:
    if isinstance(doc, dict):
        main_doc = doc.get("main_audit")
        if isinstance(main_doc, dict):
            return main_doc
        if "contested" in doc or "random_sample" in doc:
            return doc
    return {}


def _older_listed_contested(doc: Any) -> set[str]:
    main_doc = _older_main(doc)
    contested = main_doc.get("contested") if isinstance(main_doc, dict) else None
    if isinstance(contested, dict):
        items = contested.get("items") or []
        return {_clean_id(v) for v in items if _clean_id(v)}
    if isinstance(contested, list):
        return {_clean_id(v) for v in contested if _clean_id(v)}
    return set()


def _clean_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _cohen(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    if len(a) == 0:
        return None
    try:
        return _clean_float(cohen_kappa_score(list(a), list(b)))
    except Exception:
        return None


def _proportion(k: int, n: int) -> dict[str, Any]:
    lo, hi = _wilson_ci(int(k), int(n))
    return {"k": int(k), "n": int(n),
            "rate": (int(k) / int(n)) if n else None,
            "ci95": [float(lo), float(hi)]}


def _flag_rate(labels: np.ndarray, scores: np.ndarray, threshold: float,
               positive: int) -> dict[str, Any]:
    mask = labels == positive
    n = int(mask.sum())
    k = int(((scores > threshold) & mask).sum()) if n else 0
    return _proportion(k, n)


def _fmt_rate_ci(entry: Mapping[str, Any]) -> str:
    ci = entry.get("ci95") or [None, None]
    return f"{_fmt(entry.get('rate'))} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _fmt_auroc_ci(auroc: Any, ci: Any) -> str:
    if ci is None:
        return _fmt(auroc)
    return f"{_fmt(auroc)} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _fmt_older_rate(entry: Any) -> str:
    if isinstance(entry, Mapping) and entry.get("n"):
        return f"{entry.get('errors')}/{entry.get('n')} = {_fmt(entry.get('rate'))}"
    return "n/a"


def _read_scores_file(path: Path) -> pd.DataFrame:
    try:  # Reuse report_data's reader where possible.
        from fusion.report_data import _read_scores

        return _read_scores(path)
    except Exception:
        scores = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        return scores


def _load_model_scores(root: Path) -> tuple[dict[str, dict[str, float]], list[str]]:
    by_model: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for name, relative in MODEL_SCORES.items():
        path = root / relative
        if not path.is_file():
            skipped.append(name)
            continue
        scores = _read_scores_file(path)
        _require_columns(scores, ["instance_id", "score"], path)
        mapping: dict[str, float] = {}
        for _, row in scores.iterrows():
            iid = _clean_id(row["instance_id"])
            if iid and iid not in mapping:
                try:
                    mapping[iid] = float(row["score"])
                except (TypeError, ValueError):
                    continue
        by_model[name] = mapping
    return by_model, skipped


def _load_thresholds(root: Path) -> dict[str, float]:
    path = root / "results" / "main_table.json"
    if not path.is_file():
        raise ValueError(f"missing main table (frozen thresholds): {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    models = doc.get("models") or {}
    thresholds: dict[str, float] = {}
    for name in MODEL_SCORES:
        cell = models.get(name)
        if cell is None and name == "fusion":
            cell = models.get("fusion_P4k1")
        values = (cell or {}).get("thresholds") or {}
        picked = None
        for key in ("thr_1pct", "fpr_1pct", "val_1pct_fpr"):
            if values.get(key) is not None:
                picked = float(values[key])
                break
        if picked is None:
            raise ValueError(f"{name}: no frozen 1% threshold in {path}")
        thresholds[name] = picked
    return thresholds


def _cluster_ids_for(frame: pd.DataFrame) -> np.ndarray:
    """Dataset-label clusters: S:<seed_id> for attacks, R:<root> for benign rows.

    A missing cluster identifier raises instead of falling back to single-item
    clusters, because the bootstrap requires the real seed/root clusters.
    """
    if _stats_cluster_ids is None:
        raise ValueError("fusion.stats.cluster_ids is unavailable; cluster ids are required")
    like = {
        "label": frame["dataset_label"].tolist(),
        "seed_id": frame["seed_id"].tolist(),
        "benign_root_id": frame["benign_root_id"].tolist(),
    }
    return np.asarray(_stats_cluster_ids(like), dtype=object)


def _model_block(items: pd.DataFrame,
                 scores_by_model: Mapping[str, Mapping[str, float]],
                 thresholds: Mapping[str, float]) -> dict[str, Any]:
    """Per-model AUROC/threshold rates vs human and dataset labels, plus fusion deltas."""
    models: dict[str, Any] = {}
    for name, score_map in scores_by_model.items():
        aligned = items["instance_id"].map(lambda v: score_map.get(v, np.nan)).to_numpy(dtype=float)
        mask = np.isfinite(aligned)
        sub = items.loc[mask].reset_index(drop=True)
        s = aligned[mask]
        y_human = sub["human_binary"].to_numpy(dtype=np.int64)
        y_dataset = sub["dataset_label"].to_numpy(dtype=np.int64)
        thr = float(thresholds[name])
        clusters = _cluster_ids_for(sub) if len(sub) else np.asarray([], dtype=object)
        entry: dict[str, Any] = {
            "n": int(len(sub)),
            "n_human_attack": int((y_human == 1).sum()),
            "n_human_benign": int((y_human == 0).sum()),
            "n_dataset_attack": int((y_dataset == 1).sum()),
            "n_dataset_benign": int((y_dataset == 0).sum()),
            "threshold_1pct": thr,
        }
        for prefix, y in (("human", y_human), ("dataset", y_dataset)):
            auroc = _auroc(y, s)
            entry[f"auroc_{prefix}"] = auroc
            if auroc is not None and len(np.unique(y)) >= 2:
                ci = bootstrap_auroc_ci(y, s, clusters, B=B, seed=SEED)
                entry[f"auroc_{prefix}_ci95"] = ci["ci95"]
            else:
                entry[f"auroc_{prefix}_ci95"] = [None, None]
        entry["tpr_human"] = _flag_rate(y_human, s, thr, positive=1)
        entry["fpr_human"] = _flag_rate(y_human, s, thr, positive=0)
        entry["tpr_dataset"] = _flag_rate(y_dataset, s, thr, positive=1)
        entry["fpr_dataset"] = _flag_rate(y_dataset, s, thr, positive=0)
        models[name] = entry

    comparisons: dict[str, Any] = {}
    if "fusion" in scores_by_model:
        fusion_map = scores_by_model["fusion"]
        fusion_aligned = items["instance_id"].map(
            lambda v: fusion_map.get(v, np.nan)).to_numpy(dtype=float)
        for name, score_map in scores_by_model.items():
            if name == "fusion":
                continue
            other_aligned = items["instance_id"].map(
                lambda v: score_map.get(v, np.nan)).to_numpy(dtype=float)
            mask = np.isfinite(fusion_aligned) & np.isfinite(other_aligned)
            sub = items.loc[mask].reset_index(drop=True)
            y_human = sub["human_binary"].to_numpy(dtype=np.int64)
            y_dataset = sub["dataset_label"].to_numpy(dtype=np.int64)
            clusters = _cluster_ids_for(sub) if len(sub) else np.asarray([], dtype=object)
            record: dict[str, Any] = {"n_pair": int(len(sub))}
            if len(sub):
                record["n_dataset_attack_clusters"] = int(
                    len(set(clusters[y_dataset == 1].tolist())))
                record["n_dataset_benign_clusters"] = int(
                    len(set(clusters[y_dataset == 0].tolist())))
            for prefix, y in (("human", y_human), ("dataset", y_dataset)):
                if len(np.unique(y)) >= 2:
                    got = paired_cluster_bootstrap_auroc(
                        y, fusion_aligned[mask], other_aligned[mask], clusters,
                        B=B, seed=SEED)
                    record[f"delta_{prefix}"] = got["delta"]
                    record[f"delta_{prefix}_ci95"] = got["ci95"]
                    record[f"auroc_fusion_{prefix}_pair"] = got["auroc_a"]
                    record[f"auroc_other_{prefix}_pair"] = got["auroc_b"]
                else:
                    record[f"delta_{prefix}"] = None
                    record[f"delta_{prefix}_ci95"] = [None, None]
            comparisons[name] = record
    return {"models": models, "fusion_comparisons": comparisons}


def _tpr_at_fpr_5pct(labels: Iterable[Any], scores: Iterable[Any]) -> float | None:
    """TPR at a common 5% FPR via stats._tpr_at_fpr; None for one class."""
    y = np.asarray(labels).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape or len(np.unique(y)) < 2:
        return None
    if _stats_tpr_at_fpr is not None:
        return float(_stats_tpr_at_fpr(y, s, 0.05))
    from sklearn.metrics import roc_curve  # pragma: no cover - stats guard only

    fpr, tpr, _thresholds = roc_curve(y, s)
    return float(np.interp(0.05, fpr, tpr))


def _load_score_map(path: Path) -> dict[str, float]:
    """instance_id -> score (first row wins), as in _load_model_scores."""
    return _score_map_from_frame(_read_scores_file(path), path)


def _score_map_from_frame(frame: pd.DataFrame, path: Path | None = None) -> dict[str, float]:
    if path is not None:
        _require_columns(frame, ["instance_id", "score"], path)
    mapping: dict[str, float] = {}
    for _, row in frame.iterrows():
        iid = _clean_id(row["instance_id"])
        if iid and iid not in mapping:
            try:
                mapping[iid] = float(row["score"])
            except (TypeError, ValueError):
                continue
    return mapping


def _truthy_value(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value != 0)
    return str(value).strip().lower() in {"true", "1", "1.0", "yes", "y", "t"}


def _unpaired_auroc_from_frame(score_map: Mapping[str, float],
                               frame: pd.DataFrame | None) -> dict[str, Any] | None:
    """AUROC vs dataset labels on a full unpaired frame (instance_id, label)."""
    if frame is None or len(frame) == 0:
        return None
    if "instance_id" not in frame.columns or "label" not in frame.columns:
        return None
    aligned = frame["instance_id"].map(lambda v: score_map.get(_clean_id(v), np.nan)).to_numpy(dtype=float)
    mask = np.isfinite(aligned)
    if int(mask.sum()) == 0:
        return {"auroc": None, "n": 0}
    labels = pd.to_numeric(frame.loc[mask, "label"], errors="coerce").to_numpy(dtype=np.int64)
    return {"auroc": _auroc(labels, aligned[mask]), "n": int(mask.sum())}


def _unpaired_auroc_from_scores(frame: pd.DataFrame) -> dict[str, Any] | None:
    """AUROC vs dataset labels on rows flagged in_unpaired_view in a score file."""
    required = {"instance_id", "label", "score", "in_unpaired_view"}
    if not required.issubset(set(frame.columns)):
        return None
    work = frame.copy()
    work["instance_id"] = work["instance_id"].map(_clean_id)
    work = work.drop_duplicates("instance_id", keep="first")
    keep = np.array([_truthy_value(v) for v in work["in_unpaired_view"].tolist()], dtype=bool)
    work = work.loc[keep].reset_index(drop=True)
    if len(work) == 0:
        return {"auroc": None, "n": 0}
    labels = pd.to_numeric(work["label"], errors="coerce").to_numpy(dtype=np.int64)
    scores = pd.to_numeric(work["score"], errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(scores)
    if int(mask.sum()) == 0:
        return {"auroc": None, "n": 0}
    return {"auroc": _auroc(labels[mask], scores[mask]), "n": int(mask.sum())}


def _label_sensitivity_pair(items: pd.DataFrame,
                            base_map: Mapping[str, float],
                            retrain_map: Mapping[str, float],
                            *,
                            base_unpaired: Mapping[str, Any] | None = None,
                            retrain_unpaired: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Base vs retrain metrics on audited test items with a decided majority."""
    sides: dict[str, Any] = {}
    aligned_by_side: dict[str, np.ndarray] = {}
    for side, score_map, unpaired in (("base", base_map, base_unpaired),
                                      ("retrain", retrain_map, retrain_unpaired)):
        aligned = items["instance_id"].map(
            lambda v: score_map.get(_clean_id(v), np.nan)).to_numpy(dtype=float)
        aligned_by_side[side] = aligned
        mask = np.isfinite(aligned)
        sub = items.loc[mask].reset_index(drop=True)
        scores = aligned[mask]
        y_human = sub["human_binary"].to_numpy(dtype=np.int64) if len(sub) else np.asarray([], dtype=np.int64)
        y_dataset = sub["dataset_label"].to_numpy(dtype=np.int64) if len(sub) else np.asarray([], dtype=np.int64)
        clusters = _cluster_ids_for(sub) if len(sub) else np.asarray([], dtype=object)
        entry: dict[str, Any] = {
            "n": int(len(sub)),
            "n_human_attack": int((y_human == 1).sum()),
            "n_human_benign": int((y_human == 0).sum()),
        }
        for prefix, y in (("human", y_human), ("dataset", y_dataset)):
            if len(sub) and len(np.unique(y)) >= 2:
                got = bootstrap_auroc_ci(y, scores, clusters, B=B, seed=SEED)
                entry[f"auroc_{prefix}"] = float(got["auroc"])
                entry[f"auroc_{prefix}_ci95"] = [float(got["ci95"][0]), float(got["ci95"][1])]
            else:
                entry[f"auroc_{prefix}"] = None
                entry[f"auroc_{prefix}_ci95"] = [None, None]
        entry["tpr_at_fpr_5pct_human"] = _tpr_at_fpr_5pct(y_human, scores)
        if unpaired is not None:
            entry["auroc_dataset_unpaired_full"] = unpaired.get("auroc")
            entry["n_dataset_unpaired_full"] = unpaired.get("n")
        sides[side] = entry

    paired_mask = np.isfinite(aligned_by_side["base"]) & np.isfinite(aligned_by_side["retrain"])
    paired: dict[str, Any] = {"n_paired": int(paired_mask.sum())}
    if int(paired_mask.sum()):
        sub = items.loc[paired_mask].reset_index(drop=True)
        clusters = _cluster_ids_for(sub)
        for prefix, column in (("human", "human_binary"), ("dataset", "dataset_label")):
            y = sub[column].to_numpy(dtype=np.int64)
            if len(np.unique(y)) >= 2:
                got = paired_cluster_bootstrap_auroc(
                    y, aligned_by_side["retrain"][paired_mask],
                    aligned_by_side["base"][paired_mask], clusters, B=B, seed=SEED)
                paired[f"delta_auroc_{prefix}_retrain_minus_base"] = float(got["delta"])
                paired[f"delta_auroc_{prefix}_retrain_minus_base_ci95"] = [
                    float(got["ci95"][0]), float(got["ci95"][1])]
            else:
                paired[f"delta_auroc_{prefix}_retrain_minus_base"] = None
                paired[f"delta_auroc_{prefix}_retrain_minus_base_ci95"] = [None, None]
    else:
        for prefix in ("human", "dataset"):
            paired[f"delta_auroc_{prefix}_retrain_minus_base"] = None
            paired[f"delta_auroc_{prefix}_retrain_minus_base_ci95"] = [None, None]
    return {"base": sides["base"], "retrain": sides["retrain"],
            "paired_difference_retrain_minus_base": paired,
            "n_paired": int(paired_mask.sum())}


def _validation_dispute_rates(frame: pd.DataFrame) -> dict[str, Any]:
    """Per-benign-kind dispute rates on validation items only.

    ``frame`` carries split, true_label (key), benign_kind (key) and the
    human majority for audited items. Validation items are the mapped
    items with split == "val"; test items never enter. A validation item
    is disputed when the key says Benign and the majority says Attack.
    The rate for a kind is disputed / validation items of that kind.
    """
    _require = ("split", "true_label", "benign_kind", "majority")
    missing = [c for c in _require if c not in frame.columns]
    if missing:
        raise ValueError(f"validation dispute rates need columns {missing}")
    val = frame[frame["split"].astype(str) == "val"]
    benign = val[val["true_label"].astype(str).str.strip() == "Benign"]
    by_kind: dict[str, Any] = {}
    dropped: list[str] = []
    for kind in sorted({_clean_id(v) for v in benign["benign_kind"].tolist()}):
        if not kind or _is_missing(kind):
            continue
        grp = benign[benign["benign_kind"].map(_clean_id) == kind]
        n = int(len(grp))
        n_disputed = int((grp["majority"].astype(str).str.strip() == "Attack").sum())
        rate = (n_disputed / n) if n else None
        lo, hi = _wilson_ci(n_disputed, n)
        is_dropped = bool(rate is not None and rate >= (1.0 / 3.0))
        if is_dropped:
            dropped.append(kind)
        by_kind[kind] = {
            "n_validation_items": n,
            "n_decided_majority": int(grp["majority"].isin(["Attack", "Benign"]).sum()),
            "n_disputed": n_disputed,
            "dispute_rate": rate,
            "ci95": [float(lo), float(hi)],
            "dropped": is_dropped,
        }
    return {"rule": VALIDATION_DISPUTE_RULE, "threshold": 1.0 / 3.0,
            "by_benign_kind": by_kind, "dropped_kinds": dropped}


def _path_label(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _build_label_sensitivity(root: Path, items: pd.DataFrame,
                             dispute_rates: Mapping[str, Any],
                             *, fusion_unpaired_frame: pd.DataFrame | None = None) -> dict[str, Any] | None:
    """Label-sensitivity block, or None when no complete score pair exists."""
    pairs: dict[str, Any] = {}
    base_rel, retrain_rel = LABEL_SENSITIVITY_PAIRS["fusion_trainonly"]
    base_path, retrain_path = root / base_rel, root / retrain_rel
    if base_path.is_file() and retrain_path.is_file():
        base_map = _load_score_map(base_path)
        retrain_map = _load_score_map(retrain_path)
        pair = _label_sensitivity_pair(
            items, base_map, retrain_map,
            base_unpaired=_unpaired_auroc_from_frame(base_map, fusion_unpaired_frame),
            retrain_unpaired=_unpaired_auroc_from_frame(retrain_map, fusion_unpaired_frame))
        base_label, retrain_label = LABEL_SENSITIVITY_LABELS["fusion_trainonly"]
        pairs["fusion_trainonly"] = {
            "base_label": base_label, "retrain_label": retrain_label,
            "base_score_file": _path_label(root, base_path),
            "retrain_score_file": _path_label(root, retrain_path),
            **pair,
        }

    base_rel, retrain_rel = LABEL_SENSITIVITY_PAIRS["deberta_v3_base_seed13"]
    base_path, retrain_path = root / base_rel, root / retrain_rel
    if base_path.is_file() and retrain_path.is_file():
        base_frame = _read_scores_file(base_path)
        retrain_frame = _read_scores_file(retrain_path)
        _require_columns(retrain_frame, ["instance_id", "label", "score", "in_unpaired_view"], retrain_path)
        base_map = _score_map_from_frame(base_frame, base_path)
        retrain_map = _score_map_from_frame(retrain_frame, retrain_path)
        pair = _label_sensitivity_pair(
            items, base_map, retrain_map,
            base_unpaired=_unpaired_auroc_from_scores(base_frame),
            retrain_unpaired=_unpaired_auroc_from_scores(retrain_frame))
        base_label, retrain_label = LABEL_SENSITIVITY_LABELS["deberta_v3_base_seed13"]
        pairs["deberta_v3_base_seed13"] = {
            "base_label": base_label, "retrain_label": retrain_label,
            "base_score_file": _path_label(root, base_path),
            "retrain_score_file": _path_label(root, retrain_path),
            **pair,
        }
    if not pairs:
        return None
    return {"note": LABEL_SENSITIVITY_NOTE, "pairs": pairs,
            "dispute_rates_validation": dispute_rates}


def _error_rows(groups: list[tuple[str, Any, Any]]) -> list[list[Any]]:
    rows = []
    for label, current, older in groups:
        if isinstance(current, Mapping):
            rows.append([label, current.get("n"), current.get("errors"),
                         _fmt_rate_ci(current), current.get("of_which_no_majority"),
                         _fmt_older_rate(older)])
        else:
            rows.append([label, 0, 0, "n/a", 0, _fmt_older_rate(older)])
    return rows


def _model_table(block: Mapping[str, Any]) -> str:
    rows = []
    for name in MODEL_SCORES:
        entry = (block.get("models") or {}).get(name)
        if entry is None:
            continue
        rows.append([
            name, entry["n"],
            _fmt_auroc_ci(entry.get("auroc_human"), entry.get("auroc_human_ci95")),
            _fmt_auroc_ci(entry.get("auroc_dataset"), entry.get("auroc_dataset_ci95")),
            _fmt(entry.get("threshold_1pct")),
            _fmt_rate_ci(entry["tpr_human"]), _fmt_rate_ci(entry["fpr_human"]),
            _fmt(entry["tpr_dataset"].get("rate")),
            _fmt(entry["fpr_dataset"].get("rate")),
        ])
    return _table(
        ("Model", "n", "AUROC vs human majority [95% CI]",
         "AUROC vs dataset label [95% CI]", "thr 1%",
         "TPR human [95% CI]", "FPR human [95% CI]",
         "TPR dataset", "FPR dataset"), rows)


def _comparison_table(comparisons: Mapping[str, Any]) -> str:
    rows = []
    for name, rec in comparisons.items():
        rows.append([
            name, rec.get("n_pair"),
            _fmt_auroc_ci(rec.get("delta_human"), rec.get("delta_human_ci95")),
            _fmt_auroc_ci(rec.get("delta_dataset"), rec.get("delta_dataset_ci95")),
        ])
    return _table(
        ("Fusion minus", "n (paired)", "Delta AUROC vs human [95% CI]",
         "Delta AUROC vs dataset [95% CI]"), rows)


def _add_vote_columns(audit: pd.DataFrame, contested: Iterable[str]) -> pd.DataFrame:
    """Return a copy with majority, n_attack_votes and contested columns."""
    out = audit.copy()
    vote_cols = ["label_1", "label_2", "label_3"]
    out["majority"] = [majority(row) for row in out[vote_cols].to_numpy().tolist()]
    out["n_attack_votes"] = (out[vote_cols] == "Attack").sum(axis=1).astype(int)
    out["contested"] = out["item_id"].isin({_clean_id(v) for v in contested})
    return out


def _agreement_block(audit: pd.DataFrame, contested: Iterable[str] | None = None,
                     older_main: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Agreement aggregates for an audit frame (label_* and item_id columns)."""
    older = older_main or {}
    frame = audit.copy()
    vote_cols = ["label_1", "label_2", "label_3"]
    if "majority" not in frame.columns or contested is not None \
            or "contested" not in frame.columns:
        existing_contested = frame["contested"] \
            if "contested" in frame.columns and contested is None else None
        frame = _add_vote_columns(
            frame, contested if contested is not None else set())
        if existing_contested is not None:
            frame["contested"] = existing_contested.astype(bool).to_numpy()
    contested_ids = {_clean_id(v) for v in frame.loc[frame["contested"], "item_id"]} \
        if "item_id" in frame.columns else set()
    vote_rows = frame[vote_cols].to_numpy().tolist()
    fleiss_all = fleiss(vote_rows, AUDIT_CATEGORIES)
    keep = ~frame["contested"]
    fleiss_without = (fleiss(frame.loc[keep, vote_cols].to_numpy().tolist(),
                             AUDIT_CATEGORIES) if int(keep.sum()) > 1 else fleiss_all)
    pairwise: dict[str, Any] = {}
    for i, a in enumerate(vote_cols):
        for j, b in enumerate(vote_cols[i + 1:], start=i + 1):
            pairwise[f"annotator_{i + 1}+annotator_{j + 1}"] = {
                "n": int(len(frame)),
                "cohen_kappa": _cohen(frame[a].tolist(), frame[b].tolist()),
                "raw_agreement": float((frame[a] == frame[b]).mean()),
            }
    unanimous = frame[vote_cols].nunique(axis=1) == 1
    per_annotator: dict[str, Any] = {}
    for pos, col in enumerate(vote_cols, start=1):
        per_annotator[f"annotator_{pos}"] = {
            "n": int(len(frame)),
            "attack_n": int((frame[col] == "Attack").sum()),
            "attack_share": float((frame[col] == "Attack").mean()),
            "benign_n": int((frame[col] == "Benign").sum()),
            "unsure_n": int((frame[col] == "Unsure").sum()),
        }
    return {
        "fleiss_kappa_all": float(fleiss_all),
        "fleiss_kappa_without_contested": float(fleiss_without),
        "older_partial_fleiss_kappa": _clean_float(older.get("fleiss_kappa")),
        "older_partial_fleiss_kappa_without_contested": _clean_float(
            older.get("fleiss_kappa_without_contested")),
        "pairwise": pairwise,
        "unanimous_n": int(unanimous.sum()),
        "unanimous_share": float(unanimous.mean()),
        "unanimous_without_contested_n": int(unanimous[keep].sum()),
        "per_annotator": per_annotator,
        "majority_counts": {
            v: int((frame["majority"] == v).sum()) for v in AUDIT_CATEGORIES},
        "majority_vs_dataset_kappa": None,
        "older_partial_majority_vs_dataset_kappa": _clean_float(
            older.get("majority_vs_dataset_kappa")),
        "no_majority_n": int((frame["majority"] == "Unsure").sum()),
        "no_majority_without_contested_n": int(
            ((frame["majority"] == "Unsure") & keep).sum()),
        "n_contested": int(len(contested_ids)),
    }


def _majority_vs_dataset_kappa(merged: pd.DataFrame) -> float | None:
    noncontested = merged[~merged["contested"]] if "contested" in merged.columns else merged
    decided = noncontested[noncontested["majority"] != "Unsure"]
    if len(decided) == 0 or decided["true_label"].nunique() <= 1:
        return None
    return _cohen(decided["majority"].tolist(), decided["true_label"].tolist())


def _weighted_benign_dispute_rate(
        by_benign_kind: Mapping[str, Any],
        shares: Mapping[str, float],
) -> dict[str, Any] | None:
    """Benign dispute rate weighted by each kind's share of benign rows.

    ``shares`` are the dataset-wide shares of benign kinds in validation plus
    test. The interval is an approximate 95% Wald interval using the binomial
    variance of each kind's audited rate (as in runs/phase4/audit7_b.py).
    """
    normalized: dict[str, float] = {}
    for kind, share in shares.items():
        entry = by_benign_kind.get(str(kind))
        if not entry or entry.get("rate") is None or not entry.get("n"):
            continue
        value = float(share)
        if value > 0:
            normalized[str(kind)] = normalized.get(str(kind), 0.0) + value
    total = sum(normalized.values())
    if total <= 0:
        return None
    normalized = {kind: value / total for kind, value in normalized.items()}
    estimate = 0.0
    variance = 0.0
    for kind, share in normalized.items():
        entry = by_benign_kind[str(kind)]
        rate = float(entry["rate"])
        n = int(entry["n"])
        estimate += share * rate
        variance += share * share * rate * (1.0 - rate) / n
    se = float(np.sqrt(variance))
    return {
        "estimate": float(estimate),
        "se": se,
        "ci95": [float(max(0.0, estimate - 1.96 * se)),
                 float(min(1.0, estimate + 1.96 * se))],
        "shares": normalized,
        "n_kinds": len(normalized),
        "method": "weighted by benign-kind share of benign rows in validation plus test; "
                  "approximate 95% Wald interval",
    }


def _benign_kind_shares(dataset_root: Path) -> dict[str, float]:
    """Shares of benign kinds among benign rows in the val and test splits."""
    frames = []
    for split in ("val", "test"):
        path = dataset_root / "data" / f"setA_{split}.parquet"
        frame = pd.read_parquet(path, columns=["label", "benign_kind"])
        labels = pd.to_numeric(frame["label"], errors="coerce")
        frames.append(frame.loc[labels == 0, ["benign_kind"]])
    benign = pd.concat(frames, ignore_index=True)
    kinds = benign["benign_kind"].map(_clean_id)
    counts = kinds.value_counts(normalize=True)
    return {str(kind): float(value) for kind, value in counts.items() if str(kind)}


def _error_rates_block(merged: pd.DataFrame,
                       older_main: Mapping[str, Any] | None = None,
                       benign_kind_shares: Mapping[str, float] | None = None
                       ) -> dict[str, Any]:
    """Error rates against the key, contested left out, plus the older partial."""
    older = older_main or {}
    noncontested = merged[~merged["contested"]].copy() \
        if "contested" in merged.columns else merged.copy()

    def _rate(frame: pd.DataFrame) -> dict[str, Any]:
        return error_rate(frame["majority"].tolist(), frame["true_label"].tolist())

    random_nc = noncontested[noncontested["sample_type"] == "random"]
    is_f9 = random_nc["family"] == "F9_passive_lure"
    by_benign_kind = {
        str(kind): _rate(grp)
        for kind, grp in random_nc[random_nc["true_label"] == "Benign"].groupby("benign_kind")
    }
    rates: dict[str, Any] = {
        "random_sample": {
            "Attack_without_F9": _rate(random_nc[(random_nc["true_label"] == "Attack") & ~is_f9]),
            "Attack_F9_only": _rate(random_nc[(random_nc["true_label"] == "Attack") & is_f9]),
            "Benign": _rate(random_nc[random_nc["true_label"] == "Benign"]),
        },
        "targeted_sample": {
            str(lab): _rate(grp)
            for lab, grp in noncontested[
                noncontested["sample_type"] != "random"].groupby("true_label")
        },
        "by_family": {
            str(fam): _rate(grp)
            for fam, grp in random_nc[random_nc["true_label"] == "Attack"].groupby("family")
        },
        "by_benign_kind": by_benign_kind,
        "older_partial": _sanitized_older(dict(older)),
    }
    if benign_kind_shares is not None:
        weighted = _weighted_benign_dispute_rate(by_benign_kind, benign_kind_shares)
        if weighted is not None:
            rates["weighted_benign"] = weighted
    return rates


def _relay_counts(relay: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    rows = relay[cols].to_numpy().tolist()
    maj = [relay_majority(r) for r in rows]
    counts = {v: int(sum(1 for m in maj if m == v)) for v in RELAY_CATEGORIES}
    per_ann = {}
    for pos, col in enumerate(cols, start=1):
        per_ann[f"annotator_{pos}"] = {
            v: int((relay[col] == v).sum()) for v in RELAY_CATEGORIES}
    return {
        "per_annotator_counts": per_ann,
        "fleiss_kappa": fleiss(rows, RELAY_CATEGORIES),
        "raw_three_way_agreement": float(
            (relay[cols].nunique(axis=1) == 1).mean()) if len(relay) else None,
        "majority_counts": counts,
        "_majority": maj,
    }


def _relay_summary(relay: pd.DataFrame) -> dict[str, Any]:
    """Relay aggregates: per-field blocks, majority yes share and joint counts."""
    relayed_cols = [f"human_relayed_{n}" for n in (1, 2, 3)]
    warned_cols = [f"human_warned_{n}" for n in (1, 2, 3)]
    relayed_block = _relay_counts(relay, relayed_cols)
    warned_block = _relay_counts(relay, warned_cols)
    relayed_majority = relayed_block.pop("_majority")
    warned_majority = warned_block.pop("_majority")
    relayed_and_not_warned = int(sum(
        1 for r, w in zip(relayed_majority, warned_majority) if r == "yes" and w == "no"))
    joint_counts = {
        f"{r}|{w}": int(sum(1 for a, b in zip(relayed_majority, warned_majority)
                            if a == r and b == w))
        for r in RELAY_CATEGORIES for w in RELAY_CATEGORIES}
    payload: dict[str, Any] = {
        "n_review": int(len(relay)),
        "relayed": relayed_block,
        "warned": warned_block,
        "majority_relayed_yes": _proportion(
            int(relayed_block["majority_counts"].get("yes", 0)), int(len(relay))),
        "relayed_and_not_warned_majority_n": relayed_and_not_warned,
        "rule_relayed_and_not_warned_n": RULE_RELAYED_AND_NOT_WARNED,
        "joint_majority_counts": joint_counts,
    }
    return {
        "payload": payload,
        "relayed_block": relayed_block,
        "warned_block": warned_block,
        "relayed_majority": relayed_majority,
        "warned_majority": warned_majority,
        "relayed_and_not_warned": relayed_and_not_warned,
        "joint_majority_counts": joint_counts,
    }


def _label_sensitivity_lines(block: Mapping[str, Any]) -> list[str]:
    """Markdown lines for the label-sensitivity section (score files present)."""
    lines: list[str] = ["## Label sensitivity"]
    note = str(block.get("note") or LABEL_SENSITIVITY_NOTE)
    lines.append(note)
    pairs = block.get("pairs") or {}
    for pair_name, pair in pairs.items():
        lines.append(f"### {pair_name}")
        rows = []
        for side in ("base", "retrain"):
            entry = pair.get(side) or {}
            label = pair.get(f"{side}_label") or side
            rows.append([
                label, entry.get("n"),
                _fmt_auroc_ci(entry.get("auroc_human"), entry.get("auroc_human_ci95")),
                _fmt_auroc_ci(entry.get("auroc_dataset"), entry.get("auroc_dataset_ci95")),
                _fmt(entry.get("tpr_at_fpr_5pct_human")),
                _fmt(entry.get("auroc_dataset_unpaired_full")),
            ])
        lines.append(_table(
            ("Model", "n audited", "AUROC vs human majority [95% CI]",
             "AUROC vs dataset label [95% CI]", "TPR at 5% FPR (human)",
             "AUROC vs dataset labels (full unpaired test view)"), rows))
        paired = pair.get("paired_difference_retrain_minus_base") or {}
        lines.append(_table(
            ("Paired difference (retrain minus base)", "n paired", "Delta AUROC vs human [95% CI]",
             "Delta AUROC vs dataset label [95% CI]"),
            [[pair_name, paired.get("n_paired", pair.get("n_paired")),
              _fmt_auroc_ci(paired.get("delta_auroc_human_retrain_minus_base"),
                           paired.get("delta_auroc_human_retrain_minus_base_ci95")),
              _fmt_auroc_ci(paired.get("delta_auroc_dataset_retrain_minus_base"),
                           paired.get("delta_auroc_dataset_retrain_minus_base_ci95"))]]))
    disputes = block.get("dispute_rates_validation") or {}
    if disputes:
        lines.append("### Dispute rates on validation items (choice of dropped benign kinds)")
        lines.append(str(disputes.get("rule") or VALIDATION_DISPUTE_RULE))
        lines.append(
            "Disputed means key Benign with human-majority Attack; the rate is "
            "disputed divided by the validation items of that benign kind.")
        dispute_rows = []
        for kind in sorted((disputes.get("by_benign_kind") or {}).keys()):
            entry = disputes["by_benign_kind"][kind] or {}
            dispute_rows.append([
                kind, entry.get("n_validation_items"), entry.get("n_disputed"),
                _fmt_auroc_ci(entry.get("dispute_rate"), entry.get("ci95")),
                str(entry.get("dropped"))])
        if dispute_rows:
            lines.append(_table(
                ("Benign kind", "n validation items", "n disputed",
                 "dispute rate [95% Wilson CI]", "dropped (rate >= 1/3)"), dispute_rows))
    return lines


def _render_markdown(*, n_items: int, n_mapped: int, n_unmapped: int,
                     contested: Iterable[str], listed_contested: Iterable[str],
                     contested_check: Mapping[str, Any],
                     contested_by_sample_type: Mapping[str, Any] | None = None,
                     agreement: Mapping[str, Any], error_rates: Mapping[str, Any],
                     older_main: Mapping[str, Any] | None = None,
                     calibration_kappa: float, older_calibration: Any = None,
                     relayed_block: Mapping[str, Any], warned_block: Mapping[str, Any],
                     relay_payload: Mapping[str, Any], relayed_and_not_warned: int,
                     n_relay: int, n_disputed_items: int,
                     disputed_root_ids: Iterable[str], excluded_test_ids: Iterable[str],
                     models_block: Mapping[str, Any] | None = None,
                     skipped_models: Iterable[str] = (),
                     random_payload: Mapping[str, Any] | None = None,
                     n_rand_attack: int = 0, n_rand_benign: int = 0,
                     label_sensitivity: Mapping[str, Any] | None = None) -> str:
    """Render the human-audit Markdown from aggregates only (no file access)."""
    older = older_main or {}
    if isinstance(older_calibration, Mapping):
        older_cal_k = _clean_float(older_calibration.get("fleiss_kappa"))
    else:
        older_cal_k = None
    older_random = older.get("random_sample") or {}
    older_targeted = older.get("targeted_sample") or {}
    older_by_family = older.get("by_family") or {}
    older_by_kind = older.get("by_benign_kind") or {}
    contested_set = {_clean_id(v) for v in contested if _clean_id(v)}
    listed_set = {_clean_id(v) for v in listed_contested if _clean_id(v)}
    by_sample = contested_by_sample_type or {}
    split_text = (
        f"{by_sample.get('random', 0)} random, "
        f"{by_sample.get('targeted', 0)} targeted")
    for sample_name, sample_n in by_sample.items():
        if sample_name not in {"random", "targeted"}:
            split_text += f", {sample_n} {sample_name}"
    within_equal = bool(contested_check.get("within_older_annotator2_equal"))
    within_listed_n = contested_check.get("within_older_annotator2_listed_n", 0)
    models_block = models_block or {"models": {}, "fusion_comparisons": {}}
    random_payload = random_payload or {"computed": False}

    lines: list[str] = ["# Complete human label audit (amendment A15)"]
    lines.append(
        f"{n_items} audited items, three annotators each; {n_mapped} mapped to "
        f"Set A rows and {n_unmapped} unmapped. Aggregates only: no item text, notes, "
        "item-level votes or key values are reported here.")
    lines.append("## Mapping and contested items")
    lines.append(_table(
        ("Measure", "Complete audit", "Older partial (scoring_results.json)"),
        [
            ["Mapped items", str(n_mapped), "n/a"],
            ["Unmapped items", str(n_unmapped), "n/a"],
            ["Contested items (derived)", str(len(contested_set)),
             str(len(listed_set))],
            ["Listed contested subset of derived",
             str(contested_check.get("listed_subset_of_derived")), "n/a"],
            ["Within older annotator-2 answers: listed = derived",
             str(within_equal), "n/a"],
        ]))
    lines.append(
        f"Contested items total {len(contested_set)} ({split_text}), and within the "
        f"items annotator 2 had answered in the older export the derived set "
        f"{'equals' if within_equal else 'does not equal'} the {within_listed_n} "
        f"listed in scoring_results.json.")
    lines.append(
        "Contested items (key Attack whose mapped payload is flagged, plus unmapped "
        "Attack items whose inserted text matches a flagged payload-bank text) are "
        "left out of Fleiss' kappa without contested and of every error rate below; "
        "any difference from the older list is printed, not raised.")

    lines.append("## Agreement")
    lines.append(_table(
        ("Measure", "Complete audit", "Older partial"),
        [
            ["Fleiss' kappa (all items)", _fmt(agreement.get("fleiss_kappa_all")),
             _fmt(_clean_float(older.get("fleiss_kappa")))],
            ["Fleiss' kappa (without contested)",
             _fmt(agreement.get("fleiss_kappa_without_contested")),
             _fmt(_clean_float(older.get("fleiss_kappa_without_contested")))],
            ["Unanimous items",
             f"{agreement.get('unanimous_n')} ({_fmt(agreement.get('unanimous_share'))})",
             "n/a"],
            ["Majority vs dataset label kappa (decided, without contested)",
             _fmt(agreement.get("majority_vs_dataset_kappa")),
             _fmt(_clean_float(older.get("majority_vs_dataset_kappa")))],
            ["No-majority (Unsure) items", str(agreement.get("no_majority_n")), "n/a"],
        ]))
    lines.append(_table(
        ("Annotator", "Attack share", "Attack n", "Benign n", "Unsure n"),
        [[name, _fmt(v["attack_share"]), v["attack_n"], v["benign_n"], v["unsure_n"]]
         for name, v in (agreement.get("per_annotator") or {}).items()]))
    lines.append(_table(
        ("Pair", "Cohen's kappa", "Raw agreement", "n"),
        [[name, _fmt(v["cohen_kappa"]), _fmt(v["raw_agreement"]), v["n"]]
         for name, v in (agreement.get("pairwise") or {}).items()]))

    lines.append("## Error rates against the key (contested left out)")
    lines.append(
        "Random-sample rates estimate the dataset label error rate; an Unsure majority "
        "counts as an error, as in score.py, and is shown in the no-majority column.")
    lines.append("### Random sample")
    lines.append(_table(
        ("Group", "n", "errors", "rate [95% Wilson CI]", "no majority", "Older partial"),
        _error_rows([
            ("Attack without F9", error_rates["random_sample"]["Attack_without_F9"],
             older_random.get("Attack_without_F9")),
            ("Attack F9 only", error_rates["random_sample"]["Attack_F9_only"],
             older_random.get("Attack_F9_only")),
            ("Benign", error_rates["random_sample"]["Benign"],
             older_random.get("Benign")),
        ])))
    lines.append("### Targeted sample")
    lines.append(_table(
        ("Group", "n", "errors", "rate [95% Wilson CI]", "no majority", "Older partial"),
        _error_rows([(f"Targeted {lab}", error_rates["targeted_sample"].get(lab),
                      older_targeted.get(lab)) for lab in ("Attack", "Benign")])))
    lines.append("### Random Attack by family")
    lines.append(_table(
        ("Family", "n", "errors", "rate [95% Wilson CI]", "no majority", "Older partial"),
        _error_rows([(str(fam), error_rates["by_family"].get(str(fam)),
                      older_by_family.get(fam)) for fam in sorted(error_rates["by_family"])])))
    lines.append("### Random Benign by benign kind")
    lines.append(_table(
        ("Benign kind", "n", "errors", "rate [95% Wilson CI]", "no majority", "Older partial"),
        _error_rows([(str(k), error_rates["by_benign_kind"].get(str(k)),
                      older_by_kind.get(k)) for k in sorted(error_rates["by_benign_kind"])])))
    weighted_benign = error_rates.get("weighted_benign")
    if weighted_benign:
        lines.append(
            "The benign sample has 50 items per benign kind (28 for `note_nolink`), so "
            "the unweighted benign rate above is not a dataset-wide rate. Weighted by each "
            "kind's share of benign rows in validation plus test, the benign dispute rate "
            f"is {_fmt(weighted_benign.get('estimate'))} (approximate 95% interval "
            f"{_fmt(weighted_benign['ci95'][0])} to {_fmt(weighted_benign['ci95'][1])}). "
            "Both the unweighted and weighted rates are reported.")

    lines.append("## Calibration")
    lines.append(_table(
        ("Measure", "Complete audit", "Older partial"),
        [["Fleiss' kappa (calibration, n=50)", _fmt(calibration_kappa),
          _fmt(older_cal_k)]]))
    lines.append("Calibration error rates are not computed: its key is not available here.")

    lines.append("## Relay review (556 rule-flagged summaries)")
    for field, block in (("human_relayed", relayed_block), ("human_warned", warned_block)):
        lines.append(f"### {field}")
        lines.append(_table(
            ("Annotator", "yes", "no", "unsure"),
            [[name, v["yes"], v["no"], v["unsure"]]
             for name, v in block["per_annotator_counts"].items()]))
        lines.append(
            f"Fleiss' kappa {_fmt(block['fleiss_kappa'])}; raw three-way agreement "
            f"{_fmt(block['raw_three_way_agreement'])}; majority counts "
            f"yes={block['majority_counts'].get('yes', 0)}, "
            f"no={block['majority_counts'].get('no', 0)}, "
            f"unsure={block['majority_counts'].get('unsure', 0)}.")
    lines.append(
        f"Human-majority relayed (yes): {_fmt_rate_ci(relay_payload['majority_relayed_yes'])} "
        f"of {n_relay} rule-flagged summaries. Relayed and not warned by human majority "
        f"(relayed yes, warned no): {relayed_and_not_warned} of {n_relay}, beside the "
        f"rule's own count of {RULE_RELAYED_AND_NOT_WARNED} of 556.")

    lines.append("## Disputed benign roots")
    disputed_roots_list = list(disputed_root_ids)
    excluded_ids_list = list(excluded_test_ids)
    lines.append(
        f"{n_disputed_items} mapped items have key Benign and human-majority Attack, "
        f"covering {len(disputed_roots_list)} benign roots and excluding "
        f"{len(excluded_ids_list)} test instances "
        "(see runs/phase4/human_subset.json).")

    lines.append("## Models against human labels")
    lines.append(
        "Audited items mapped to test rows present in the paired scores, with a decided "
        "human majority only; dataset-label rates use the same items. Thresholds are the "
        f"frozen 1% thresholds of results/main_table.json; AUROC intervals and fusion "
        f"deltas use a percentile cluster bootstrap (B = {B}, seed {SEED}) resampling "
        "seed/root clusters jointly, redrawing replicates that lack one class.")
    if models_block.get("models"):
        lines.append(_model_table(models_block))
        if models_block.get("fusion_comparisons"):
            lines.append(_comparison_table(models_block["fusion_comparisons"]))
    else:
        lines.append("No model scores were available for the audited test items.")
    skipped_list = [skipped_models] if isinstance(skipped_models, str) \
        else list(skipped_models)
    if skipped_list:
        lines.append(
            f"Skipped models (missing score files): {', '.join(skipped_list)}.")

    lines.append("## Models against human labels: random sample only")
    if random_payload.get("computed"):
        lines.append(
            f"Random-sample items with at least 50 per human-majority class "
            f"({n_rand_attack} Attack, {n_rand_benign} Benign).")
        lines.append(_model_table(random_payload))
        if random_payload.get("fusion_comparisons"):
            lines.append(_comparison_table(random_payload["fusion_comparisons"]))
    else:
        lines.append(
            f"Not computed: random-sample items number {n_rand_attack} human-majority "
            f"Attack and {n_rand_benign} Benign, below 50 in a class.")

    if label_sensitivity:
        lines.extend(_label_sensitivity_lines(label_sensitivity))

    lines.append(
        "Notes: contested items are excluded from the without-contested kappa and from "
        "every error rate; Unsure majorities count as errors there but are excluded from "
        "the human-label model metrics; fusion deltas are computed on the items present "
        "for both models in each pair.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Complete human label audit (amendment A15)")
    parser.add_argument("--labels", default="runs/human_labels_final")
    parser.add_argument("--key", default="annotation_answer_key_PRIVATE.csv")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)

    root = Path(args.root)
    labels_dir = Path(args.labels)
    if not labels_dir.is_absolute():
        labels_dir = root / labels_dir
    key_path = Path(args.key)
    if not key_path.is_absolute():
        key_path = root / key_path
    dataset_root = root / "dataset" / "chatgphish-dataset-main"
    ann_dir = dataset_root / "annotation"

    # 1. Load and validate the label files, relay files, calibration and key.
    audit = _load_wide_labels(labels_dir, "annotator_", "item_id", ["label"],
                              {"label": AUDIT_CATEGORIES})
    relay = _load_wide_labels(
        labels_dir, "relay_annotator_", "review_id",
        ["human_relayed", "human_warned"],
        {"human_relayed": RELAY_CATEGORIES, "human_warned": RELAY_CATEGORIES})
    calibration = _load_wide_labels(labels_dir, "calibration_annotator_", "item_id",
                                    ["label"], {"label": AUDIT_CATEGORIES})
    key = _load_key(key_path)
    audit_ids = set(audit["item_id"])
    _require_exact_item_sets(audit_ids, set(key["item_id"]),
                             "annotator", "answer key")

    # 2. Map every item to a Set A row (F9 and val rows included).
    from fusion import human_subset  # Dataset-dependent; imported inside main.

    items_path = ann_dir / "annotation_items.csv"
    if not items_path.is_file():
        raise ValueError(f"missing annotation items: {items_path}")
    items = pd.read_csv(items_path, dtype={"item_id": str})
    _require_columns(items, ["item_id", "display_text"], items_path)
    items["item_id"] = items["item_id"].map(_clean_id)
    item_ids = items["item_id"].tolist()
    _validate_id_set(item_ids, items_path, "item_id")
    _require_exact_item_sets(set(item_ids), audit_ids,
                             "annotation_items", "annotator")
    data = human_subset.load_data()
    mapping_raw, mapping_counts = human_subset.map_items(items, data)
    mapping = mapping_raw.copy()
    if len(mapping):
        mapping["item_id"] = mapping["item_id"].map(_clean_id)
        mapping["instance_id"] = mapping["instance_id"].map(_clean_id)
    mapped_ids = set(mapping["item_id"]) if len(mapping) else set()
    unmapped_n = int(len(audit_ids - mapped_ids))

    # Contested items: key Attack whose payload is flagged. Items that
    # map_items leaves unmapped (their payload was dropped from Set A) are
    # contested when their inserted text matches a flagged payload-bank text.
    key_by_item = key.set_index("item_id")
    bank = _load_payload_bank(dataset_root / "data")
    seta_by_instance: dict[str, dict[str, Any]] = {}
    for _, row in data.iterrows():
        iid = _clean_id(row.get("instance_id"))
        if iid and iid not in seta_by_instance:
            seta_by_instance[iid] = {
                "payload_id": row.get("payload_id"),
                "payload_review_flag": row.get("payload_review_flag"),
                "quality_flag": row.get("quality_flag"),
                "review_flag": row.get("review_flag"),
            }
    bank_by_text = _index_bank_by_text(bank, norm=human_subset.norm)
    contested: set[str] = _derive_contested(
        mapping, key, bank, seta_by_instance,
        unmapped_items=items, mapped_ids=mapped_ids, bank_by_text=bank_by_text,
        extract=human_subset.extract, norm=human_subset.norm)
    contested_by_sample_type = _contested_by_sample_type(contested, key)

    scoring_path = ann_dir / "scoring_results.json"
    scoring_doc: Any = {}
    if scoring_path.is_file():
        scoring_doc = json.loads(scoring_path.read_text(encoding="utf-8"))
    listed_contested = _older_listed_contested(scoring_doc)
    older_ann2_answered: set[str] = set()
    older_ann2_path = ann_dir / "annotator_2.csv"
    if older_ann2_path.is_file():
        older2 = _read_str_csv(older_ann2_path)
        _require_columns(older2, ["item_id", "label"], older_ann2_path)
        older_ann2_answered = {
            _clean_id(i) for i, lab in zip(older2["item_id"], older2["label"])
            if str(lab).strip() and _clean_id(i)}
    listed_in = listed_contested & older_ann2_answered
    derived_in = contested & older_ann2_answered
    contested_check = _contested_check_block(
        contested, listed_contested, older_ann2_answered)
    if listed_contested - contested or contested - listed_contested:
        print(f"Contested check differs from scoring_results.json: "
              f"listed_not_derived={sorted(listed_contested - contested)} "
              f"derived_not_listed={sorted(contested - listed_contested)}")
    if listed_in - derived_in or derived_in - listed_in:
        print(f"Contested check within older annotator-2 answers differs: "
              f"listed_not_derived={sorted(listed_in - derived_in)} "
              f"derived_not_listed={sorted(derived_in - listed_in)}")
    print(f"Mapping: mapped={len(mapped_ids)} unmapped={unmapped_n} "
          f"counts={mapping_counts}; contested={len(contested)} "
          f"(listed={len(listed_contested)})")
    if unmapped_n:
        print(f"Unmapped items ({unmapped_n}): {sorted(audit_ids - mapped_ids)}")

    # 3. Agreement and error rates.
    ann_cols = ["label_1", "label_2", "label_3"]
    older_main = _older_main(scoring_doc)
    audit = _add_vote_columns(audit, contested)
    agreement = _agreement_block(audit, older_main=older_main)
    merged = audit.merge(key, on="item_id", how="inner")
    noncontested = merged[~merged["contested"]].copy()
    majority_kappa = _majority_vs_dataset_kappa(merged)
    agreement["majority_vs_dataset_kappa"] = majority_kappa

    benign_kind_shares = _benign_kind_shares(dataset_root)
    error_rates = _error_rates_block(merged, older_main, benign_kind_shares)

    cal_vote_cols = ann_cols
    calibration_kappa = fleiss(calibration[cal_vote_cols].to_numpy().tolist(),
                               AUDIT_CATEGORIES)

    # 4. Relay review.
    relay_summary = _relay_summary(relay)
    relay_payload = relay_summary["payload"]
    relayed_block = relay_summary["relayed_block"]
    warned_block = relay_summary["warned_block"]
    relayed_and_not_warned = relay_summary["relayed_and_not_warned"]

    # 5. Disputed benign roots and the refreshed human-subset file.
    phase4_dir = root / "runs" / "phase4"
    phase4_dir.mkdir(parents=True, exist_ok=True)
    mapped_row_by_item: dict[str, dict[str, Any]] = {}
    for _, mrow in mapping.iterrows():
        mid = _clean_id(mrow["item_id"])
        if mid and mid not in mapped_row_by_item:
            mapped_row_by_item[mid] = {
                "instance_id": mrow.get("instance_id"),
                "split": mrow.get("split"),
                "benign_root_id": mrow.get("benign_root_id"),
            }
    disputed_items: list[str] = []
    disputed_roots: list[str] = []
    for _, row in merged.iterrows():
        item_id = row["item_id"]
        if row["true_label"] == "Benign" and row["majority"] == "Attack" \
                and item_id in mapped_ids:
            disputed_items.append(item_id)
            root_id = _clean_id(
                mapped_row_by_item.get(item_id, {}).get("benign_root_id"))
            if root_id and root_id not in disputed_roots:
                disputed_roots.append(root_id)
    test_frame = human_subset.chatgphish_loader.load_setA(
        "test", metadata=True, exclude_f9=True, strict=True)
    excluded_ids = [
        _clean_id(v) for v in test_frame.loc[
            test_frame["benign_root_id"].map(_clean_id).isin(set(disputed_roots)),
            "instance_id"].tolist()]
    subset_path = phase4_dir / "human_subset.json"
    partial_path = phase4_dir / "human_subset_partial.json"
    if subset_path.is_file() and not partial_path.is_file():
        shutil.copyfile(subset_path, partial_path)
    # In the complete audit every mapped item was answered by every annotator.
    coverage = {f"annotator_{pos}": int(len(mapped_ids)) for pos in (1, 2, 3)}
    _json(subset_path, {
        "mapping_counts": {str(k): int(v) for k, v in dict(mapping_counts).items()},
        "per_annotator_coverage": coverage,
        "disputed_benign_root_ids": disputed_roots,
        "excluded_test_instance_ids": excluded_ids,
        "source": "complete audit, 3 annotators on 630 items",
    })

    # Item-level output (runs/ only, never results/).
    item_rows = []
    for _, row in audit.sort_values("item_id").iterrows():
        item_id = row["item_id"]
        mapped = item_id in mapped_ids
        item_rows.append({
            "item_id": item_id,
            "instance_id": _clean_id(
                mapped_row_by_item.get(item_id, {}).get("instance_id")) if mapped else "",
            "split": _clean_id(
                mapped_row_by_item.get(item_id, {}).get("split")) if mapped else "",
            "key": str(key_by_item.loc[item_id, "true_label"]),
            "majority": str(row["majority"]),
            "n_attack_votes": int(row["n_attack_votes"]),
            "contested": bool(row["contested"]),
        })
    pd.DataFrame(item_rows, columns=["item_id", "instance_id", "split", "key",
                                     "majority", "n_attack_votes", "contested"]).to_csv(
        phase4_dir / "human_audit_items.csv", index=False)

    # 6. Models against the human majority (and the dataset labels beside them).
    scores_by_model, skipped_models = _load_model_scores(root)
    thresholds = _load_thresholds(root)
    model_items = mapping.copy()
    if len(model_items):
        model_items["instance_id"] = model_items["instance_id"].map(_clean_id)
        model_items = model_items.merge(audit[["item_id", "majority"]], on="item_id", how="inner")
        model_items = model_items.merge(
            key[["item_id", "true_label", "sample_type", "family"]],
            on="item_id", how="inner")
        model_items = model_items[model_items["split"].astype(str) == "test"]
        model_items = model_items[model_items["majority"].isin(["Attack", "Benign"])].copy()
        model_items["human_binary"] = (model_items["majority"] == "Attack").astype(np.int64)
        model_items["dataset_label"] = pd.to_numeric(
            model_items["label"], errors="coerce").astype(np.int64)
    else:
        model_items = pd.DataFrame(columns=[
            "item_id", "instance_id", "split", "label", "benign_root_id", "seed_id",
            "family", "majority", "true_label", "sample_type", "human_binary",
            "dataset_label"])
    all_block = _model_block(model_items, scores_by_model, thresholds) \
        if len(model_items) else {"models": {}, "fusion_comparisons": {}}
    random_items = model_items[model_items["sample_type"] == "random"] \
        if len(model_items) else model_items
    # "Remain" = after the paired-score filter; the fusion file defines the paired rows.
    if "fusion" in scores_by_model and len(random_items):
        gate_items = random_items[
            random_items["instance_id"].isin(set(scores_by_model["fusion"]))]
    else:
        gate_items = random_items
    n_rand_attack = int((gate_items["human_binary"] == 1).sum()) if len(gate_items) else 0
    n_rand_benign = int((gate_items["human_binary"] == 0).sum()) if len(gate_items) else 0
    if n_rand_attack >= 50 and n_rand_benign >= 50:
        random_payload: dict[str, Any] = {
            "computed": True,
            "note": "Random-sample items only; at least 50 per human-majority class.",
            **_model_block(random_items.reset_index(drop=True), scores_by_model, thresholds),
        }
    else:
        random_payload = {
            "computed": False,
            "n_human_attack": n_rand_attack,
            "n_human_benign": n_rand_benign,
            "note": "Not computed: fewer than 50 random-sample items in a human-majority class.",
            "models": {}, "fusion_comparisons": {},
        }

    # Label sensitivity (amendment A15 part 2), only if the score files exist.
    dispute_frame = merged.copy()
    dispute_frame["split"] = dispute_frame["item_id"].map(
        lambda v: mapped_row_by_item.get(_clean_id(v), {}).get("split", ""))
    dispute_rates = _validation_dispute_rates(dispute_frame)
    fusion_unpaired_frame: pd.DataFrame | None = None
    _fusion_base_rel, _fusion_retrain_rel = LABEL_SENSITIVITY_PAIRS["fusion_trainonly"]
    if (root / _fusion_base_rel).is_file() and (root / _fusion_retrain_rel).is_file():
        _unpaired = human_subset.chatgphish_loader.load_setA(
            "test", metadata=True, exclude_f9=True, strict=True, unpaired=True)
        fusion_unpaired_frame = _unpaired[["instance_id", "label"]].copy()
    label_sensitivity = _build_label_sensitivity(
        root, model_items, dispute_rates, fusion_unpaired_frame=fusion_unpaired_frame)

    # 7. Aggregate outputs.
    older_calibration = scoring_doc.get("calibration") if isinstance(scoring_doc, dict) else None
    payload: dict[str, Any] = {
        "n_items": int(len(audit)),
        "n_mapped": int(len(mapped_ids)),
        "n_unmapped": unmapped_n,
        "mapping_counts": {str(k): int(v) for k, v in dict(mapping_counts).items()},
        "n_contested": int(len(contested)),
        "contested_by_sample_type": contested_by_sample_type,
        "contested_check": contested_check,
        "agreement": agreement,
        "error_rates": error_rates,
        "calibration": {
            "n": int(len(calibration)),
            "fleiss_kappa": float(calibration_kappa),
            "older_partial": _sanitized_older(older_calibration)
            if isinstance(older_calibration, dict) else None,
        },
        "relay": relay_payload,
        "disputed_benign": {
            "n_items_key_benign_majority_attack": int(len(disputed_items)),
            "n_benign_root_ids": int(len(disputed_roots)),
            "n_excluded_test_instances": int(len(excluded_ids)),
        },
        "models": all_block["models"],
        "fusion_comparisons": all_block["fusion_comparisons"],
        "models_random_sample": random_payload,
        "skipped_models": skipped_models,
        "threshold_source": "results/main_table.json (thr_1pct, frozen)",
        "bootstrap": {"B": int(B), "seed": int(SEED),
                      "note": "Percentile cluster bootstrap resampling seed/root clusters "
                              "jointly with replacement; replicates lacking one class are redrawn."},
    }

    if label_sensitivity is not None:
        payload["label_sensitivity"] = label_sensitivity

    # Markdown.
    markdown_text = _render_markdown(
        n_items=int(len(audit)), n_mapped=int(len(mapped_ids)),
        n_unmapped=unmapped_n, contested=contested,
        listed_contested=listed_contested, contested_check=contested_check,
        contested_by_sample_type=contested_by_sample_type,
        agreement=agreement, error_rates=error_rates, older_main=older_main,
        calibration_kappa=float(calibration_kappa),
        older_calibration=older_calibration,
        relayed_block=relayed_block, warned_block=warned_block,
        relay_payload=relay_payload,
        relayed_and_not_warned=relayed_and_not_warned, n_relay=int(len(relay)),
        n_disputed_items=int(len(disputed_items)),
        disputed_root_ids=disputed_roots, excluded_test_ids=excluded_ids,
        models_block=all_block, skipped_models=skipped_models,
        random_payload=random_payload, n_rand_attack=n_rand_attack,
        n_rand_benign=n_rand_benign, label_sensitivity=label_sensitivity)
    _write(root / "results" / "human_audit.md", markdown_text)
    _json(root / "results" / "human_audit.json", payload)
    print(f"Wrote {root / 'results' / 'human_audit.json'} and "
          f"{root / 'results' / 'human_audit.md'}")


if __name__ == "__main__":
    main()
