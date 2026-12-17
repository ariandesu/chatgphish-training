"""5x5 repeated grouped CV for the LR baselines, FusionNN and its ablations.

Every config runs the 25 (seed, fold) splits from ``groups.make_cv_splits``.
LR configs give one validation score per fold; fusion configs train for
``--epochs-max`` and report epoch E, the floored median of each fold's
best-validation-AUROC epoch.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import cvdata, trainloop
from .embed import filler_sentences, sentence_insertion_targets
from .groups import make_cv_splits
from .model import FusionNN, Pooling

FILLER_N = 20
FAMILIES = ("benign", "F1", "F2", "F3", "F5", "F6", "F8")
FAMILY_INDEX = {name: index for index, name in enumerate(FAMILIES)}

CONFIGS = {
    "lr_semantic_P1": {"kind": "lr", "view": "P1"},
    "lr_semantic_P2": {"kind": "lr", "view": "P2"},
    "lr_semantic_P3": {"kind": "lr", "view": "P3"},
    "lr_structural": {"kind": "lr", "view": "structural"},
    "lr_lexical": {"kind": "lr", "view": "lexical"},
    "lr_all": {"kind": "lr", "view": "all"},
    "fusion_P1": {"kind": "fusion", "pooling": "P1"},
    "fusion_P2": {"kind": "fusion", "pooling": "P2"},
    "fusion_P3": {"kind": "fusion", "pooling": "P3"},
    "fusion_P4k1": {"kind": "fusion", "pooling": "P4k1"},
    "fusion_P4k3": {"kind": "fusion", "pooling": "P4k3"},
    "abl_no_sem": {"kind": "fusion", "pooling": "cli", "view_keep": (False, True, True)},
    "abl_no_str": {"kind": "fusion", "pooling": "cli", "view_keep": (True, False, True)},
    "abl_no_lex": {"kind": "fusion", "pooling": "cli", "view_keep": (True, True, False)},
    "abl_sem_only": {"kind": "fusion", "pooling": "cli", "view_keep": (True, False, False)},
    "abl_str_only": {"kind": "fusion", "pooling": "cli", "view_keep": (False, True, False)},
    "abl_lex_only": {"kind": "fusion", "pooling": "cli", "view_keep": (False, False, True)},
    "abl_no_attention": {"kind": "fusion", "pooling": "cli", "model": {"use_attention": False}},
    "abl_no_moddrop": {"kind": "fusion", "pooling": "cli", "model": {"modality_dropout": 0.0}},
    "abl_sent": {"kind": "fusion", "pooling": "cli", "model": {"use_sent_head": True}, "loss": {"lambda_sent": 0.5}},
    "abl_pair": {"kind": "fusion", "pooling": "cli", "loss": {"lambda_pair": 0.5, "margin": 1.0}},
    "abl_fam": {"kind": "fusion", "pooling": "cli", "model": {"use_family_head": True, "n_families": 7}, "loss": {"lambda_fam": 0.5}},
}
ORDER = tuple(CONFIGS)

def _pooling(spec, default):
    choice = default if spec == "cli" else spec
    if choice.startswith("P4"):
        return Pooling("P4", k=int(choice[2:].lstrip("k")))
    return choice

def _threshold_at_fpr(labels, scores, target):
    benign = np.sort(scores[np.asarray(labels) == 0])
    values = np.unique(benign)
    counts = benign.size - np.searchsorted(benign, values, side="left")
    feasible = np.flatnonzero(counts <= int(np.floor(target * benign.size)))
    if feasible.size:
        return float(values[feasible[0]])
    return float(np.nextafter(values[-1], np.inf))

def _oof_row(frame, labels, val_idx, seed, fold, score):
    return pd.DataFrame({"instance_id": frame["instance_id"].iloc[val_idx].to_numpy(),
                         "label": labels[val_idx], "seed": seed, "fold": fold,
                         "score": np.asarray(score, dtype=np.float64)})

def _pair_partners(frame, train_idx):
    local = {int(row): index for index, row in enumerate(train_idx)}
    mates = frame.groupby("pair_id").indices
    partners = np.full(len(train_idx), -1, dtype=np.int64)
    for index, row in enumerate(train_idx):
        pair = frame["pair_id"].iloc[int(row)]
        for other in mates.get(pair, ()) if not pd.isna(pair) else ():
            if int(other) != int(row) and int(other) in local:
                partners[index] = local[int(other)]
                break
    return partners

def _family_targets(frame, train_idx):
    targets = np.empty(len(train_idx), dtype=np.int64)
    for local, row in enumerate(train_idx):
        family = frame["family"].iloc[int(row)]
        code = family.split("_", 1)[0] if isinstance(family, str) else None
        label = int(frame["label"].iloc[int(row)])
        targets[local] = 0 if label == 0 else FAMILY_INDEX.get(code, -100)
    return targets

def _extra(name, frame, train_idx):
    if name == "abl_sent":
        train_frame = frame.iloc[train_idx]
        fillers = filler_sentences(train_frame, FILLER_N)
        return {"sent_targets": sentence_insertion_targets(train_frame, FILLER_N, fillers)}
    if name == "abl_pair":
        return {"pair": _pair_partners(frame, train_idx)}
    if name == "abl_fam":
        return {"family": _family_targets(frame, train_idx)}
    return None

def _view_model(keep):
    mask = torch.tensor(keep, dtype=torch.bool)
    class ViewMaskedFusion(FusionNN):
        def forward(self, sem_sentences, sem_mask, structural, lexical, view_keep=None):
            return super().forward(sem_sentences, sem_mask, structural, lexical, view_keep=mask)
    return ViewMaskedFusion

def _train_fold(spec, bundle, features, train_idx, val_idx, extra, seed, args):
    sentences, labels = bundle["sentences"], bundle["labels"]
    train_sent = [sentences[int(index)] for index in train_idx]
    val_sent = [sentences[int(index)] for index in val_idx]
    kwargs = dict(spec.get("model", {}))
    kwargs["pooling"] = _pooling(spec["pooling"], args.pooling)
    loss_cfg = {"lambda_sent": 0.0, "lambda_fam": 0.0, "lambda_pair": 0.0, "margin": 1.0}
    loss_cfg.update(spec.get("loss", {}))
    original = trainloop.FusionNN
    if spec.get("view_keep") is not None:
        trainloop.FusionNN = _view_model(spec["view_keep"])
    try:
        return trainloop.train_fusion(
            train_sent, features["structural_train"], features["lexical_train"],
            labels[train_idx], val_sent, features["structural_val"],
            features["lexical_val"], labels[val_idx], kwargs, loss_cfg,
            args.epochs_max, seed, args.device, extra)
    finally:
        trainloop.FusionNN = original

def _lr_inputs(view, semantic, features, train_idx, val_idx):
    train_parts, val_parts = [], []
    if semantic is not None:
        train_parts.append(semantic[train_idx])
        val_parts.append(semantic[val_idx])
    if view in ("structural", "all"):
        train_parts.append(features["structural_train"])
        val_parts.append(features["structural_val"])
    if view in ("lexical", "all"):
        train_parts.append(features["lexical_train"])
        val_parts.append(features["lexical_val"])
    if len(train_parts) == 1:
        return train_parts[0], val_parts[0]
    return np.hstack(train_parts), np.hstack(val_parts)

def _summarise(name, spec, oof, chosen, best_epochs, started, args):
    labels, scores = oof["label"].to_numpy(), oof["score"].to_numpy()
    per_seed = {str(int(seed)): float(roc_auc_score(group["label"], group["score"]))
                for seed, group in oof.groupby("seed")}
    values = np.asarray(list(per_seed.values()), dtype=np.float64)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    pooling = args.pooling if spec.get("pooling") == "cli" else spec.get("pooling")
    return {
        "config": name, "kind": spec["kind"], "pooling": pooling,
        "chosen_epoch": chosen,
        "fold_best_epochs": [int(epoch) for epoch in best_epochs],
        "per_seed_auroc": per_seed,
        "per_seed_mean_auroc": float(values.mean()),
        "per_seed_sd_auroc": float(values.std(ddof=1)),
        "pooled_auroc": float(roc_auc_score(labels, scores)),
        "pooled_auprc": float(average_precision_score(labels, scores)),
        "pooled_pauroc_0_05": float(roc_auc_score(labels, scores, max_fpr=0.05)),
        "thresholds": {"fpr_1pct": _threshold_at_fpr(labels, scores, 0.01),
                       "fpr_5pct": _threshold_at_fpr(labels, scores, 0.05),
                       "best_f1": float(thresholds[int(np.argmax(f1[:-1]))])},
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }

def _write(name, oof, summary, args):
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(out_dir / "oof.parquet", index=False)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[{name}] pooled AUROC {summary['pooled_auroc']:.4f} | "
          f"mean {summary['per_seed_mean_auroc']:.4f} sd {summary['per_seed_sd_auroc']:.4f}"
          f" | {summary['runtime_seconds']:.1f}s", flush=True)

def run_lr(name, spec, bundle, splits, args):
    started = time.perf_counter()
    labels, view = bundle["labels"], spec["view"]
    semantic = None
    if view in ("P1", "P2", "P3", "all"):
        # LR-All ("all") is a linear baseline on the three concatenated views
        # with mean+max (P3) semantic pooling; it is not the no-attention ablation.
        semantic = cvdata.pooled(bundle["sentences"], "P3" if view == "all" else view)
    rows = []
    for seed, fold, train_idx, val_idx in splits:
        begin = time.perf_counter()
        if np.intersect1d(bundle["groups"][train_idx], bundle["groups"][val_idx]).size:
            raise AssertionError(f"Group leakage in seed {seed} fold {fold}")
        features = cvdata.fold_features(bundle, train_idx, val_idx)
        train_x, val_x = _lr_inputs(view, semantic, features, train_idx, val_idx)
        scaler = StandardScaler(with_mean=not sp.issparse(train_x))
        model = LogisticRegression(max_iter=2000)
        model.fit(scaler.fit_transform(train_x), labels[train_idx])
        score = model.predict_proba(scaler.transform(val_x))[:, 1]
        rows.append(_oof_row(bundle["frame"], labels, val_idx, seed, fold, score))
        print(f"[{name}] seed {seed} fold {fold}: auroc {roc_auc_score(labels[val_idx], score):.4f}"
              f" | {time.perf_counter() - begin:.1f}s", flush=True)
    oof = pd.concat(rows, ignore_index=True)
    _write(name, oof, _summarise(name, spec, oof, None, [], started, args), args)

def run_fusion(name, spec, bundle, splits, args):
    started = time.perf_counter()
    labels, folds, best_epochs = bundle["labels"], [], []
    for seed, fold, train_idx, val_idx in splits:
        begin = time.perf_counter()
        if np.intersect1d(bundle["groups"][train_idx], bundle["groups"][val_idx]).size:
            raise AssertionError(f"Group leakage in seed {seed} fold {fold}")
        features = cvdata.fold_features(bundle, train_idx, val_idx)
        extra = _extra(name, bundle["frame"], train_idx)
        history = _train_fold(spec, bundle, features, train_idx, val_idx, extra, seed, args)
        aurocs = np.asarray(history["per_epoch_val_auroc"], dtype=np.float64)
        best = int(np.nanargmax(aurocs)) + 1 if np.isfinite(aurocs).any() else int(aurocs.size)
        best_epochs.append(best)
        folds.append((seed, fold, val_idx, history))
        print(f"[{name}] seed {seed} fold {fold}: best epoch {best} "
              f"auroc {history['per_epoch_val_auroc'][best - 1]:.4f}"
              f" | {time.perf_counter() - begin:.1f}s", flush=True)
    chosen = max(1, min(int(np.floor(np.median(best_epochs))), args.epochs_max))
    rows = [_oof_row(bundle["frame"], labels, val_idx, seed, fold,
                     history["per_epoch_val_probs"][chosen - 1])
            for seed, fold, val_idx, history in folds]
    oof = pd.concat(rows, ignore_index=True)
    _write(name, oof, _summarise(name, spec, oof, chosen, best_epochs, started, args), args)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=(*ORDER, "all"), default="all")
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs-max", type=int, default=30)
    parser.add_argument("--pooling", choices=("P1", "P2", "P3", "P4k1", "P4k3"), default="P3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grouping", choices=("leakage", "page"), default="leakage")
    args = parser.parse_args()
    if args.epochs_max < 1:
        parser.error("--epochs-max must be at least 1")
    if args.out is None:
        args.out = Path("runs/phase2_pagegroup" if args.grouping == "page" else "runs/phase2")
    return args

def main():
    args = parse_args()
    cvdata.assert_no_forbidden(["text_masked"])
    bundle = cvdata.load_dev_bundle(args.cache)
    if args.grouping == "page":
        if bundle["frame"]["page_id"].isna().any():
            raise ValueError('page_id has missing values; page-disjoint grouping would merge them')
        bundle["groups"] = pd.factorize(bundle["frame"]["page_id"])[0]
        print(f"[grouping] page-disjoint grouping over "
              f"{int(pd.Series(bundle['groups']).nunique())} page groups", flush=True)
    splits = make_cv_splits(bundle["frame"], bundle["groups"])
    names = ORDER if args.config == "all" else (args.config,)
    for name in names:
        spec = CONFIGS[name]
        print(f"[{name}] running {len(splits)} splits", flush=True)
        if spec["kind"] == "lr":
            run_lr(name, spec, bundle, splits, args)
        else:
            run_fusion(name, spec, bundle, splits, args)

if __name__ == "__main__":
    main()
