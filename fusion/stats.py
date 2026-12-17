"""Metrics, two-level cluster bootstrap and Holm control (VI-C, VIII-C, VIII-D).
Scores are frozen before evaluation: thresholds come from pooled development
OOF scores and the test set is scored once (Section VIII-E).
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score, roc_curve

N_BINS = 15
ALPHA = 0.05
Metric = Callable[[np.ndarray, np.ndarray], float]


def _as_vectors(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y, dtype=np.int64).ravel()
    scores = np.asarray(s, dtype=np.float64).ravel()
    if labels.shape != scores.shape:
        raise ValueError("y and s must have the same length")
    return labels, scores


def _tpr_fpr(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    predicted = scores > threshold
    return float(predicted[labels == 1].mean()), float(predicted[labels == 0].mean())


def _tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(target, fpr, tpr))


def _ece(labels: np.ndarray, scores: np.ndarray, n_bins: int = N_BINS) -> float:
    bounded = np.clip(scores, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(bounded, edges[1:-1]), 0, n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        mask = bins == index
        if mask.any():
            error += mask.mean() * abs(bounded[mask].mean() - labels[mask].mean())
    return float(error)


def metrics(y: ArrayLike, s: ArrayLike, thr_1pct: float,
            thr_5pct: float, thr_f1: float) -> dict[str, float]:
    """Section VIII-C metrics for one frozen score vector.

    A row is positive when ``score > threshold``; ``tpr_at_fpr_1pct``
    interpolates the ROC curve at FPR 1% and ECE uses 15 equal-width bins.
    """
    labels, scores = _as_vectors(y, s)
    tpr_1pct, fpr_1pct = _tpr_fpr(labels, scores, thr_1pct)
    tpr_5pct, fpr_5pct = _tpr_fpr(labels, scores, thr_5pct)
    predicted = (scores > thr_f1).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "pauroc_0_05": float(roc_auc_score(labels, scores, max_fpr=0.05)),
        "tpr_at_oof_1pct": tpr_1pct,
        "fpr_at_oof_1pct": fpr_1pct,
        "tpr_at_oof_5pct": tpr_5pct,
        "fpr_at_oof_5pct": fpr_5pct,
        "tpr_at_fpr_1pct": _tpr_at_fpr(labels, scores, 0.01),
        "precision_at_oof_f1": float(precision_score(labels, predicted, zero_division=0)),
        "recall_at_oof_f1": float(recall_score(labels, predicted, zero_division=0)),
        "f1_at_oof_f1": float(f1_score(labels, predicted, zero_division=0)),
        "mcc_at_oof_f1": float(matthews_corrcoef(labels, predicted)),
        "ece": _ece(labels, scores),
        "brier": float(brier_score_loss(labels, scores)),
    }


def cluster_ids(frame: Mapping[str, Sequence[object]]) -> np.ndarray:
    """Section VIII-D units: ``S:<seed_id>`` or ``R:<benign_root_id>``.

    Each cluster holds one label; a missing identifier raises ValueError.
    """
    missing = {"label", "seed_id", "benign_root_id"} - set(frame)
    if missing:
        raise KeyError(f"Missing columns for cluster ids: {sorted(missing)}")
    labels = np.asarray(frame["label"])
    seeds = np.asarray(frame["seed_id"], dtype=object)
    roots = np.asarray(frame["benign_root_id"], dtype=object)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("label must be 0 or 1 on every row")
    ids = np.empty(len(labels), dtype=object)
    for position, label in enumerate(labels):
        prefix = "S:" if label == 1 else "R:"
        value = seeds[position] if label == 1 else roots[position]
        text = "" if value is None else str(value).strip()
        if not text or text.lower() in {"nan", "none", "nat", "<na>"}:
            raise ValueError(f"missing {'seed_id' if label == 1 else 'benign_root_id'} on row {position}; cluster ids are required for the bootstrap")
        ids[position] = prefix + text
    return ids


def _cluster_pools(labels: np.ndarray,
                   clusters: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if labels.shape != clusters.shape:
        raise ValueError("clusters must have one id per row")
    buckets: dict[str, list[int]] = {}
    for position, key in enumerate(clusters):
        buckets.setdefault(str(key), []).append(position)
    attack = {str(key) for key in clusters[labels == 1]}
    benign = {str(key) for key in clusters[labels == 0]}
    if attack & benign or not attack or not benign:
        raise ValueError("clusters must hold one label; both labels must appear")
    return (
        [np.asarray(buckets[key], dtype=np.int64) for key in sorted(attack)],
        [np.asarray(buckets[key], dtype=np.int64) for key in sorted(benign)],
    )


def _resample(rng: np.random.Generator, attack: list[np.ndarray],
              benign: list[np.ndarray]) -> np.ndarray:
    parts = []
    for pool in (attack, benign):
        draws = rng.integers(0, len(pool), size=len(pool))
        parts.append(np.concatenate([pool[draw] for draw in draws]))
    return np.concatenate(parts)


def paired_bootstrap(
    y: ArrayLike, s_a: ArrayLike, s_b: ArrayLike, clusters: ArrayLike,
    B: int = 2000, seed: int = 13, metric: Metric = roc_auc_score,
) -> dict[str, float | int]:
    """Paired two-level cluster bootstrap of ``metric(a) - metric(b)``.

    Attack clusters and benign clusters are resampled separately with
    replacement and the same row index scores both models. Returns the
    full-data delta, its 95% percentile interval, the two-sided
    ``2 * min(P(delta <= 0), P(delta >= 0))`` p-value with the plus-one
    correction ``(1 + count) / (B + 1)`` for each tail, capped at 1, and the
    attack and benign cluster counts.
    """
    labels, scores_a = _as_vectors(y, s_a)
    _, scores_b = _as_vectors(y, s_b)
    attack, benign = _cluster_pools(labels, np.asarray(clusters).ravel())
    delta = float(metric(labels, scores_a) - metric(labels, scores_b))
    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for replicate in range(B):
        take = _resample(rng, attack, benign)
        deltas[replicate] = metric(labels[take], scores_a[take]) - metric(
            labels[take], scores_b[take]
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    below = (1.0 + float(np.sum(deltas <= 0.0))) / (B + 1.0)
    above = (1.0 + float(np.sum(deltas >= 0.0))) / (B + 1.0)
    return {
        "delta": delta,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": float(min(1.0, 2.0 * min(below, above))),
        "n_attack_clusters": len(attack),
        "n_benign_clusters": len(benign),
    }


def cluster_ci(
    y: ArrayLike, s: ArrayLike, clusters: ArrayLike,
    B: int = 2000, seed: int = 13, metric: Metric = roc_auc_score,
) -> dict[str, float | int]:
    """95% two-level cluster-bootstrap interval for one score vector."""
    labels, scores = _as_vectors(y, s)
    attack, benign = _cluster_pools(labels, np.asarray(clusters).ravel())
    rng = np.random.default_rng(seed)
    estimates = np.empty(B, dtype=np.float64)
    for replicate in range(B):
        take = _resample(rng, attack, benign)
        estimates[replicate] = metric(labels[take], scores[take])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": float(metric(labels, scores)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_attack_clusters": len(attack),
        "n_benign_clusters": len(benign),
    }


def _unit_pools(labels: ArrayLike, units: ArrayLike) -> list[np.ndarray]:
    """Row-index pools for whole resampling units, in sorted unit order.

    One int64 array per distinct ``str(unit)``; every unit must hold at
    least one row of each label, and at least two units must exist.
    """
    labels_array = np.asarray(labels)
    units_array = np.asarray(units, dtype=object)
    if labels_array.shape != units_array.shape:
        raise ValueError("labels and units must have the same shape")
    label_values = labels_array.ravel()
    unit_values = units_array.ravel()
    buckets: dict[str, list[int]] = {}
    for position, key in enumerate(unit_values):
        buckets.setdefault(str(key), []).append(position)
    if len(buckets) < 2:
        raise ValueError("at least two units are required")
    pools = [np.asarray(buckets[key], dtype=np.int64) for key in sorted(buckets)]
    for key, pool in zip(sorted(buckets), pools):
        unit_labels = label_values[pool]
        if not ((unit_labels == 0).any() and (unit_labels == 1).any()):
            raise ValueError(f"unit {key!r} does not hold both labels")
    return pools


def unit_ci(
    y: ArrayLike, s: ArrayLike, units: ArrayLike,
    B: int = 2000, seed: int = 13, metric: Metric = roc_auc_score,
) -> dict[str, float | int]:
    """95% whole-unit bootstrap interval for one score vector.

    Units holding rows of both labels are resampled whole with
    replacement, so all rows of a drawn unit enter the replicate
    together. Returns the full-data estimate, its 95% percentile
    interval and the number of units.
    """
    labels, scores = _as_vectors(y, s)
    pools = _unit_pools(labels, np.asarray(units, dtype=object).ravel())
    rng = np.random.default_rng(seed)
    estimates = np.empty(B, dtype=np.float64)
    for replicate in range(B):
        draws = rng.integers(0, len(pools), size=len(pools))
        take = np.concatenate([pools[draw] for draw in draws])
        estimates[replicate] = metric(labels[take], scores[take])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": float(metric(labels, scores)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_units": len(pools),
    }


def unit_paired_bootstrap(
    y: ArrayLike, s_a: ArrayLike, s_b: ArrayLike, units: ArrayLike,
    B: int = 2000, seed: int = 13, metric: Metric = roc_auc_score,
) -> dict[str, float | int]:
    """Paired whole-unit bootstrap of ``metric(a) - metric(b)``.

    Units holding rows of both labels are resampled whole with
    replacement and the same row index scores both models. Returns the
    full-data delta, its 95% percentile interval, the two-sided
    ``2 * min(P(delta <= 0), P(delta >= 0))`` p-value with the plus-one
    correction ``(1 + count) / (B + 1)`` for each tail, capped at 1, and
    the unit count.
    """
    labels, scores_a = _as_vectors(y, s_a)
    _, scores_b = _as_vectors(y, s_b)
    pools = _unit_pools(labels, np.asarray(units, dtype=object).ravel())
    delta = float(metric(labels, scores_a) - metric(labels, scores_b))
    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for replicate in range(B):
        draws = rng.integers(0, len(pools), size=len(pools))
        take = np.concatenate([pools[draw] for draw in draws])
        deltas[replicate] = metric(labels[take], scores_a[take]) - metric(
            labels[take], scores_b[take]
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    below = (1.0 + float(np.sum(deltas <= 0.0))) / (B + 1.0)
    above = (1.0 + float(np.sum(deltas >= 0.0))) / (B + 1.0)
    return {
        "delta": delta,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": float(min(1.0, 2.0 * min(below, above))),
        "n_units": len(pools),
    }


def holm(pvalues: Mapping[str, float],
         alpha: float = ALPHA) -> dict[str, dict[str, float | bool]]:
    """Holm step-down adjustment over the declared comparison family.

    Returns one entry per name with ``p_adjusted`` (monotone in sorted order,
    capped at 1) and ``reject`` (adjusted p-value at most ``alpha``).
    """
    names = list(pvalues)
    if not names:
        return {}
    raw = np.asarray([float(pvalues[name]) for name in names], dtype=np.float64)
    if np.any((raw < 0.0) | (raw > 1.0)):
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(raw, kind="stable")
    multipliers = np.arange(len(names), 0, -1, dtype=np.float64)
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(raw[order] * multipliers))
    adjusted = np.empty(len(names), dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return {
        name: {
            "p_adjusted": float(adjusted[index]),
            "reject": bool(adjusted[index] <= alpha),
        }
        for index, name in enumerate(names)
    }


__all__ = ["ALPHA", "N_BINS", "cluster_ci", "cluster_ids", "holm", "metrics",
           "paired_bootstrap", "unit_ci", "unit_paired_bootstrap"]
