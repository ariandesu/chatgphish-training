"""P4k1 sentence-selection check on dev seed-42 fold 0 (validation rows only; no test split)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import cvdata, trainloop
from .features import sentence_spans
from .groups import make_cv_splits
from .model import Pooling, collate

BATCH = 256


def _span(value):
    try:
        if isinstance(value, str):
            value = json.loads(value)
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return (start, end) if end > start else None


def _overlap(span, spans, index):
    left, right = spans[index]
    return left < span[1] and span[0] < right


def _top1(model, sentences, structural, lexical, labels, device):
    rows = [{"sem_sentences": np.asarray(sentences[i], dtype=np.float32),
             "structural": structural[i], "lexical": lexical[i],
             "label": float(labels[i])} for i in range(len(sentences))]
    model.eval()
    tops = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH):
            batch = collate(rows[start:start + BATCH])
            batch = {key: tensor.to(device) for key, tensor in batch.items()}
            tops.append(model.pooling(batch["sem_sentences"], batch["sem_mask"])[1]
                        .argmax(dim=1).cpu().numpy())
    return np.concatenate(tops)


def run_fold(bundle, seed, fold, train_idx, val_idx, epochs, device):
    """Run the selection check for a single fold and return the result dict."""
    features = cvdata.fold_features(bundle, train_idx, val_idx)
    sentences = bundle["sentences"]
    labels = bundle["labels"]
    train_sent = [sentences[int(i)] for i in train_idx]
    val_sent = [sentences[int(i)] for i in val_idx]

    box, original = {}, trainloop.FusionNN
    def factory(*args, **kwargs):
        box["model"] = original(*args, **kwargs)
        return box["model"]
    trainloop.FusionNN = factory
    try:
        history = trainloop.train_fusion(
            train_sent, features["structural_train"], features["lexical_train"],
            labels[train_idx], val_sent, features["structural_val"],
            features["lexical_val"], labels[val_idx],
            {"pooling": Pooling("P4", k=1)},
            {"lambda_sent": 0.0, "lambda_fam": 0.0, "lambda_pair": 0.0, "margin": 1.0},
            epochs, seed, device)
    finally:
        trainloop.FusionNN = original

    tops = _top1(box["model"], val_sent, features["structural_val"],
                 features["lexical_val"], labels[val_idx], device)
    val_frame = bundle["frame"].iloc[val_idx]
    val_spans = [sentence_spans(str(text)) for text in bundle["texts"][val_idx]]
    all_chance = np.asarray([1.0 / max(len(spans), 1) for spans in val_spans])
    rows = []
    for position, index in enumerate(val_idx):
        span = _span(val_frame["insert_span_masked"].iloc[position])
        if span is not None:
            rows.append((int(labels[int(index)]),
                         _overlap(span, val_spans[position], int(tops[position])),
                         all_chance[position]))
    truth = np.asarray([row[0] for row in rows], dtype=np.int64)
    hits = np.asarray([row[1] for row in rows], dtype=bool)
    chance = np.asarray([row[2] for row in rows], dtype=np.float64)
    attack = truth == 1
    auroc = float(history["per_epoch_val_auroc"][-1])
    result = {
        "seed": seed, "fold": fold, "epochs": epochs, "pooling": "P4k1",
        "val_rows": int(len(val_idx)), "rows_with_insert": int(len(rows)),
        "val_auroc": auroc if np.isfinite(auroc) else None,
        "chance_rate": float(all_chance.mean()),
        "attack": {"rows": int(attack.sum()),
                   "share": float(hits[attack].mean()) if attack.any() else None,
                   "chance": float(chance[attack].mean()) if attack.any() else None},
        "benign": {"rows": int((~attack).sum()),
                   "share": float(hits[~attack].mean()) if (~attack).any() else None,
                   "chance": float(chance[~attack].mean()) if (~attack).any() else None},
    }
    # Free GPU memory
    del box["model"]
    torch.cuda.empty_cache()
    return result


def _summarize(folds):
    """Compute summary statistics across folds."""
    keys = ["val_auroc", "attack_share", "benign_share", "attack_chance", "benign_chance"]
    arrays = {k: [] for k in keys}
    for f in folds:
        arrays["val_auroc"].append(f["val_auroc"])
        arrays["attack_share"].append(f["attack"]["share"])
        arrays["benign_share"].append(f["benign"]["share"])
        arrays["attack_chance"].append(f["attack"]["chance"])
        arrays["benign_chance"].append(f["benign"]["chance"])

    def stats(arr):
        arr = np.asarray([v for v in arr if v is not None], dtype=np.float64)
        if len(arr) == 0:
            return {"mean": None, "sd": None, "min": None, "max": None}
        return {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    summary = {k: stats(arrays[k]) for k in keys}
    summary["n_folds"] = len(folds)
    summary["epochs"] = folds[0]["epochs"] if folds else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase2/selection_check.json"))
    parser.add_argument("--all-folds", action="store_true",
                        help="Run all 25 folds (5 seeds x 5 folds) and write summary to runs/phase2/selection_check_25.json")
    args = parser.parse_args()

    bundle = cvdata.load_dev_bundle(args.cache)
    frame, labels = bundle["frame"], bundle["labels"]
    splits = list(make_cv_splits(frame, bundle["groups"]))

    if args.all_folds:
        folds = []
        for seed, fold, train_idx, val_idx in splits:
            result = run_fold(bundle, seed, fold, train_idx, val_idx, args.epochs, args.device)
            folds.append(result)
            print(f"seed={seed} fold={fold} val_auroc={result['val_auroc']:.4f} "
                  f"attack_share={result['attack']['share']:.4f} benign_share={result['benign']['share']:.4f}")
        summary = _summarize(folds)
        out_data = {"folds": folds, "summary": summary}
        out_path = args.out if args.out != Path("runs/phase2/selection_check.json") else Path("runs/phase2/selection_check_25.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    else:
        seed, fold, train_idx, val_idx = next(
            split for split in splits if split[0] == 42 and split[1] == 0)
        result = run_fold(bundle, seed, fold, train_idx, val_idx, args.epochs, args.device)
        print(json.dumps(result, indent=2))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()