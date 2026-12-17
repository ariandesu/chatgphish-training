"""Five-seed matched retrains (amendment A17).

Both models are trained on the 12,344-row train split only. FusionNN uses the
frozen P4k1 configuration and epoch; DeBERTa-v3-base uses its phase-1 settings
with the validation split picking the best epoch and the validation thresholds.
Nothing is re-selected from test results.

Run from the repo root as: ``python -m fusion.seeds [--root ROOT]``

Writes ``results/seeds.json`` and ``results/seeds.md`` under the root.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import data, report, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FUSION_SEEDS = (42, 52, 62, 72, 82)
DEBERTA_SEEDS = (13, 23, 33, 43, 53)
B, SEED = 2000, 13
TITLE = "# Five-seed matched retrains (amendment A17)"
METRICS = (
    "auroc",
    "auprc",
    "tpr_at_common_1pct_fpr",
    "tpr_at_own_1pct",
    "fpr_at_own_1pct",
    "tpr_at_own_5pct",
    "fpr_at_own_5pct",
)
EXPECTED_DEBERTA_REPORT: dict[str, Any] = {
    "model": "finetune",
    "model_name": "microsoft/deberta-v3-base",
    "settings": {
        "epochs": 4,
        "batch": 8,
        "grad_accum": 2,
        "lr": 2e-05,
        "max_len": 512,
        "limit": None,
        "train_query": None,
        "test_query": None,
    },
    "sizes": {
        "train_rows": 12344,
        "val_rows": 2628,
        "test_unpaired_rows": 1342,
    },
}
NOTE = (
    "Both models are trained on the 12,344-row train split only. FusionNN uses "
    "the frozen P4k1 configuration and epoch (E = 10); DeBERTa-v3-base uses its "
    "phase-1 settings, with the validation split picking the best epoch and the "
    "validation 1% and 5% FPR thresholds. Frozen thresholds are FusionNN's "
    "cross-validation out-of-fold thresholds, shared by all its seeds, and each "
    "DeBERTa-v3 seed's own validation thresholds. No model, pooling, epoch or "
    "threshold was selected "
    "from test results, and the frozen seed-42 model remains the paper's headline "
    "model. Metrics are on the frozen unpaired test view; TPR at a common 1% test "
    "FPR is read from each seed's own ROC curve and is descriptive. The "
    "FusionNN-minus-DeBERTa-v3 interval draws one seed for each model and resamples "
    "attack seed clusters and benign root clusters separately (B = 2,000, seed 13); "
    "positive values mean FusionNN is higher."
)


def _fusion_dir(root: Path, seed: int) -> Path:
    if seed == 42:
        return root / "runs" / "final_trainonly" / "fusion_P4k1"
    return root / "runs" / "seeds" / f"fusion_s{seed}" / "fusion_P4k1"


def _deberta_dir(root: Path, seed: int) -> Path:
    if seed == 13:
        return root / "runs" / "phase1" / "deberta_v3_base_seed13"
    return root / "runs" / "seeds" / f"deberta_s{seed}"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _aligned(frame: pd.DataFrame, path: Path) -> np.ndarray:
    if path.suffix == ".parquet":
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path)
    missing_columns = {"instance_id", "score"} - set(table.columns)
    if missing_columns:
        raise KeyError(f"{path}: missing columns {sorted(missing_columns)}")
    table["instance_id"] = table["instance_id"].astype(str)
    values = table.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
    aligned = frame["instance_id"].astype(str).map(values)
    if aligned.isna().any():
        raise ValueError(f"{path}: {int(aligned.isna().sum())} test rows have no score")
    scores = aligned.to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"{path}: non-finite scores")
    return scores


def _fusion_thresholds(meta: dict[str, Any], path: Path) -> tuple[float, float]:
    thresholds = meta.get("thresholds") or {}
    missing = [key for key in ("fpr_1pct", "fpr_5pct") if thresholds.get(key) is None]
    if missing:
        raise KeyError(f"{path}: missing thresholds {missing}")
    return float(thresholds["fpr_1pct"]), float(thresholds["fpr_5pct"])


def _deberta_thresholds(doc: dict[str, Any], path: Path) -> tuple[float, float]:
    thresholds = (doc.get("metrics") or {}).get("thresholds") or {}
    missing = [key for key in ("val_1pct_fpr", "val_5pct_fpr") if thresholds.get(key) is None]
    if missing:
        raise KeyError(f"{path}: missing thresholds {missing}")
    return float(thresholds["val_1pct_fpr"]), float(thresholds["val_5pct_fpr"])


def _metrics(labels: np.ndarray, scores: np.ndarray,
             thr_1pct: float, thr_5pct: float) -> dict[str, float]:
    positives = labels == 1
    negatives = labels == 0
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "tpr_at_common_1pct_fpr": float(stats._tpr_at_fpr(labels, scores, 0.01)),
        "tpr_at_own_1pct": float((scores[positives] > thr_1pct).mean()),
        "fpr_at_own_1pct": float((scores[negatives] > thr_1pct).mean()),
        "tpr_at_own_5pct": float((scores[positives] > thr_5pct).mean()),
        "fpr_at_own_5pct": float((scores[negatives] > thr_5pct).mean()),
    }


def _mean_sd(records: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    mean: dict[str, float] = {}
    sd: dict[str, float] = {}
    for name in METRICS:
        values = np.asarray([record["metrics"][name] for record in records], dtype=np.float64)
        mean[name] = float(values.mean())
        sd[name] = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return mean, sd


def _seed_bootstrap_delta(
    labels: np.ndarray,
    fusion_vectors: list[np.ndarray],
    deberta_vectors: list[np.ndarray],
    clusters: np.ndarray,
    *,
    B: int = B,
    seed: int = SEED,
) -> dict[str, Any]:
    """Bootstrap FusionNN minus DeBERTa-v3, drawing a seed for each model.

    Each replicate draws one FusionNN seed and one DeBERTa-v3 seed uniformly,
    resamples attack seed clusters and benign root clusters separately, and
    computes the AUROC difference on the same resampled rows. The point
    estimate is the mean per-seed AUROC of FusionNN minus that of DeBERTa-v3.
    """
    labels = np.asarray(labels, dtype=np.int64).ravel()
    fusion_vectors = [np.asarray(values, dtype=np.float64).ravel() for values in fusion_vectors]
    deberta_vectors = [np.asarray(values, dtype=np.float64).ravel() for values in deberta_vectors]
    if not fusion_vectors or not deberta_vectors:
        raise ValueError("both models need at least one seed")
    for values in [*fusion_vectors, *deberta_vectors]:
        if values.shape != labels.shape:
            raise ValueError("labels and scores must have the same length")
    attack, benign = stats._cluster_pools(labels, np.asarray(clusters, dtype=object).ravel())
    delta = float(
        np.mean([roc_auc_score(labels, values) for values in fusion_vectors])
        - np.mean([roc_auc_score(labels, values) for values in deberta_vectors])
    )
    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for replicate in range(B):
        fusion_index = int(rng.integers(0, len(fusion_vectors)))
        deberta_index = int(rng.integers(0, len(deberta_vectors)))
        take = stats._resample(rng, attack, benign)
        y = labels[take]
        deltas[replicate] = (
            roc_auc_score(y, fusion_vectors[fusion_index][take])
            - roc_auc_score(y, deberta_vectors[deberta_index][take])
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
        "n_fusion_seeds": len(fusion_vectors),
        "n_deberta_seeds": len(deberta_vectors),
        "B": int(B),
        "seed": int(seed),
        "method": "each replicate draws one seed per model and resamples attack and "
                  "benign clusters separately; point estimate is the mean per-seed AUROC "
                  "difference; two-sided plus-one p-value",
    }


def _load_fusion(root: Path, frame: pd.DataFrame, labels: np.ndarray, seed: int,
                 *, train_only: bool = True) -> dict[str, Any]:
    directory = (_fusion_dir(root, seed) if train_only
                 else root / "runs" / "final" / "fusion_P4k1")
    scores_path = directory / "test_scores.parquet"
    meta_path = directory / "meta.json"
    if not scores_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"missing FusionNN seed {seed} outputs in {directory}")
    meta = _read_json(meta_path)
    if int(meta.get("seed", -1)) != seed:
        raise ValueError(f"{meta_path}: recorded seed {meta.get('seed')} != {seed}")
    if train_only and not meta.get("train_only"):
        raise ValueError(f"{meta_path}: expected a train-only fit")
    if train_only and int(meta.get("n_train_rows", 0)) != 12344:
        raise ValueError(f"{meta_path}: expected 12344 train rows, got {meta.get('n_train_rows')}")
    if meta.get("config") != "fusion_P4k1":
        raise ValueError(f"{meta_path}: expected config 'fusion_P4k1', got {meta.get('config')!r}")
    if "E" not in meta:
        raise ValueError(f"{meta_path}: missing E")
    try:
        epochs = int(meta["E"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{meta_path}: invalid E {meta.get('E')!r}") from exc
    if epochs != 10:
        raise ValueError(f"{meta_path}: expected E 10, got {meta.get('E')!r}")
    pooling = meta.get("pooling")
    if pooling is not None and pooling != "P4k1":
        raise ValueError(f"{meta_path}: expected pooling 'P4k1' or absent, got {pooling!r}")
    if meta.get("dropped_benign_kinds"):
        raise ValueError(
            f"{meta_path}: expected no dropped benign kinds, "
            f"got {meta.get('dropped_benign_kinds')!r}")
    thr_1pct, thr_5pct = _fusion_thresholds(meta, meta_path)
    scores = _aligned(frame, scores_path)
    return {
        "seed": seed,
        "thresholds": {"thr_1pct": thr_1pct, "thr_5pct": thr_5pct},
        "metrics": _metrics(labels, scores, thr_1pct, thr_5pct),
        "scores": scores,
    }


def _load_deberta(root: Path, frame: pd.DataFrame, labels: np.ndarray,
                  seed: int) -> dict[str, Any]:
    directory = _deberta_dir(root, seed)
    scores_path = directory / "scores_test.csv"
    report_path = directory / "report.json"
    if not scores_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"missing DeBERTa seed {seed} outputs in {directory}")
    doc = _read_json(report_path)
    settings = doc.get("settings")
    if not isinstance(settings, dict):
        raise ValueError(f"{report_path}: missing settings")
    if "seed" not in settings or settings.get("seed") is None:
        raise ValueError(f"{report_path}: missing settings.seed")
    try:
        recorded_seed = int(settings["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{report_path}: invalid settings.seed {settings.get('seed')!r}") from exc
    if recorded_seed != seed:
        raise ValueError(f"{report_path}: recorded seed {recorded_seed} != {seed}")
    for key in ("model", "model_name"):
        if key not in doc:
            raise ValueError(f"{report_path}: missing {key}")
        if doc[key] != EXPECTED_DEBERTA_REPORT[key]:
            raise ValueError(
                f"{report_path}: expected {key} {EXPECTED_DEBERTA_REPORT[key]!r}, "
                f"got {doc[key]!r}")
    for section in ("settings", "sizes"):
        expected_section = EXPECTED_DEBERTA_REPORT[section]
        actual_section = doc.get(section)
        if not isinstance(actual_section, dict):
            raise ValueError(f"{report_path}: missing {section}")
        for key, expected in expected_section.items():
            if key not in actual_section:
                raise ValueError(f"{report_path}: missing {section}.{key}")
            actual = actual_section[key]
            if key == "lr":
                try:
                    actual_lr = float(actual)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{report_path}: expected settings.lr {expected!r}, "
                        f"got {actual!r}") from exc
                if not math.isclose(actual_lr, expected):
                    raise ValueError(
                        f"{report_path}: expected settings.lr {expected!r}, got {actual!r}")
            elif actual != expected:
                raise ValueError(
                    f"{report_path}: expected {section}.{key} {expected!r}, got {actual!r}")
    thr_1pct, thr_5pct = _deberta_thresholds(doc, report_path)
    scores = _aligned(frame, scores_path)
    return {
        "seed": seed,
        "thresholds": {"thr_1pct": thr_1pct, "thr_5pct": thr_5pct},
        "metrics": _metrics(labels, scores, thr_1pct, thr_5pct),
        "scores": scores,
    }


def _fmt(value: Any) -> str:
    return report._fmt(value)


def _fmt_mean_sd(mean: dict[str, float], sd: dict[str, float], key: str) -> str:
    return f"{mean[key]:.4f} ± {sd[key]:.4f}"


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [TITLE, NOTE]
    header = ("Model", "Seed", "AUROC", "AUPRC", "TPR@common 1% FPR",
              "TPR@frozen 1%", "FPR@frozen 1%", "TPR@frozen 5%", "FPR@frozen 5%",
              "thr 1%", "thr 5%")
    rows: list[list[Any]] = []
    for model_key, label in (("fusion_trainonly", "FusionNN"),
                             ("deberta_v3_base", "DeBERTa-v3")):
        for record in payload["models"][model_key]["per_seed"]:
            m = record["metrics"]
            t = record["thresholds"]
            rows.append([
                label, str(record["seed"]),
                _fmt(m["auroc"]), _fmt(m["auprc"]),
                _fmt(m["tpr_at_common_1pct_fpr"]),
                _fmt(m["tpr_at_own_1pct"]), _fmt(m["fpr_at_own_1pct"]),
                _fmt(m["tpr_at_own_5pct"]), _fmt(m["fpr_at_own_5pct"]),
                _fmt(t["thr_1pct"]), _fmt(t["thr_5pct"]),
            ])
    lines.append("## Per-seed results")
    lines.append(report._table(header, rows))

    summary_rows: list[list[Any]] = []
    for model_key, label in (("fusion_trainonly", "FusionNN train-only"),
                             ("deberta_v3_base", "DeBERTa-v3 train-only")):
        block = payload["models"][model_key]
        mean, sd = block["mean"], block["sd"]
        summary_rows.append([
            label, str(len(block["per_seed"])),
            _fmt_mean_sd(mean, sd, "auroc"),
            _fmt_mean_sd(mean, sd, "auprc"),
            _fmt_mean_sd(mean, sd, "tpr_at_common_1pct_fpr"),
            _fmt_mean_sd(mean, sd, "tpr_at_own_1pct"),
            _fmt_mean_sd(mean, sd, "fpr_at_own_1pct"),
            _fmt_mean_sd(mean, sd, "tpr_at_own_5pct"),
            _fmt_mean_sd(mean, sd, "fpr_at_own_5pct"),
        ])
    reference = payload["fusion_train_val_reference"]
    rm = reference["metrics"]
    summary_rows.append([
        "FusionNN train+val (old headline, seed 42)", "1",
        _fmt(rm["auroc"]), _fmt(rm["auprc"]),
        _fmt(rm["tpr_at_common_1pct_fpr"]),
        _fmt(rm["tpr_at_own_1pct"]), _fmt(rm["fpr_at_own_1pct"]),
        _fmt(rm["tpr_at_own_5pct"]), _fmt(rm["fpr_at_own_5pct"]),
    ])
    lines.append("## Mean ± SD across seeds")
    lines.append(report._table(
        ("Model", "Seeds", "AUROC", "AUPRC", "TPR@common 1% FPR",
         "TPR@frozen 1%", "FPR@frozen 1%", "TPR@frozen 5%", "FPR@frozen 5%"),
        summary_rows))

    comparison = payload["comparison"]["fusion_minus_deberta"]
    p_floor = 2.0 / (int(comparison["B"]) + 1.0)
    try:
        p_is_floor = math.isclose(float(comparison["p_value"]), p_floor)
    except (TypeError, ValueError):
        p_is_floor = False
    if p_is_floor:
        p_text = f"<= {_fmt(p_floor)}"
    else:
        p_text = _fmt(comparison["p_value"])
    lines.append("## FusionNN minus DeBERTa-v3 (seed-drawing cluster bootstrap)")
    lines.append(report._table(
        ("Comparison", "Delta AUROC", "95% interval (one seed pair)", "p (two-sided)", "B", "Seed"),
        [["FusionNN train-only minus DeBERTa-v3 train-only",
          _fmt(comparison["delta"]),
          f"[{_fmt(comparison['ci95_low'])}, {_fmt(comparison['ci95_high'])}]",
          p_text, str(comparison["B"]), str(comparison["seed"])]]))
    lines.append(
        "Because each replicate draws one seed per model, the interval describes "
        "the difference for a single random pair of seeds, not the uncertainty of "
        "the mean of five" + (", and the p-value is at its floor 2/(B+1)." if p_is_floor
                              else "."))
    lines.append(
        f"The old train+validation FusionNN fit (seed 42) reaches AUROC "
        f"{_fmt(rm['auroc'])} beside the five-seed train-only mean of "
        f"{_fmt(payload['models']['fusion_trainonly']['mean']['auroc'])} "
        f"(SD {_fmt(payload['models']['fusion_trainonly']['sd']['auroc'])}); "
        f"DeBERTa-v3 train-only mean AUROC is "
        f"{_fmt(payload['models']['deberta_v3_base']['mean']['auroc'])} "
        f"(SD {_fmt(payload['models']['deberta_v3_base']['sd']['auroc'])}). "
        "All comparisons are descriptive; the interval above is for a single "
        "random pair of seeds, not the uncertainty of the mean of five, and no "
        "decision or model was re-selected.")
    return "\n\n".join(lines) + "\n"


def main(argv: Any = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory for seeds.json and seeds.md (default: ROOT/results)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    out_dir = Path(args.out) if args.out is not None else root / "results"

    frame = data.load_test(unpaired=True)[0].copy()
    frame["instance_id"] = frame["instance_id"].astype(str)
    labels = frame["label"].to_numpy(dtype=np.int64)
    clusters = stats.cluster_ids(frame)

    fusion_records = [_load_fusion(root, frame, labels, seed) for seed in FUSION_SEEDS]
    fusion_thresholds = {
        (record["thresholds"]["thr_1pct"], record["thresholds"]["thr_5pct"])
        for record in fusion_records
    }
    if len(fusion_thresholds) != 1:
        raise ValueError(
            "FusionNN train-only seeds must share identical thr_1pct and thr_5pct "
            f"(the frozen CV thresholds); got {sorted(fusion_thresholds)}")
    deberta_records = [_load_deberta(root, frame, labels, seed) for seed in DEBERTA_SEEDS]
    reference = _load_fusion(root, frame, labels, 42, train_only=False)

    fusion_mean, fusion_sd = _mean_sd(fusion_records)
    deberta_mean, deberta_sd = _mean_sd(deberta_records)
    comparison = _seed_bootstrap_delta(
        labels,
        [record["scores"] for record in fusion_records],
        [record["scores"] for record in deberta_records],
        clusters,
    )

    def _strip(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{key: value for key, value in record.items() if key != "scores"}
                for record in records]

    payload: dict[str, Any] = {
        "title": TITLE,
        "amendment": "A17",
        "note": NOTE,
        "B": B,
        "seed": SEED,
        "n_rows": int(len(labels)),
        "n_attack": int((labels == 1).sum()),
        "n_benign": int((labels == 0).sum()),
        "n_attack_clusters": int(len(set(clusters[labels == 1].tolist()))),
        "n_benign_clusters": int(len(set(clusters[labels == 0].tolist()))),
        "models": {
            "fusion_trainonly": {
                "seeds": list(FUSION_SEEDS),
                "per_seed": _strip(fusion_records),
                "mean": fusion_mean,
                "sd": fusion_sd,
            },
            "deberta_v3_base": {
                "seeds": list(DEBERTA_SEEDS),
                "per_seed": _strip(deberta_records),
                "mean": deberta_mean,
                "sd": deberta_sd,
            },
        },
        "fusion_train_val_reference": {
            "seed": 42,
            "thresholds": reference["thresholds"],
            "metrics": reference["metrics"],
        },
        "comparison": {"fusion_minus_deberta": comparison},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "seeds.json"
    md_path = out_dir / "seeds.md"
    report._json(json_path, payload)
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
