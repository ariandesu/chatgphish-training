"""Generalisation tests for the frozen ChatGPhish-FusionNN models (Phase 3).

``python -m fusion.generalise --config fusion_P3 --test all`` retrains each
restricted development view with the Phase-2 frozen epoch and scores the
headline unpaired test view. Per-row scores go to
``<out>/<config>/<test>/<condition>.parquet``, metrics to ``results.json`` and
one line per condition to ``runs/TEST_LOG.md``.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import cv, cvdata, data, embed, final
from .features import build_tfidf

LOFO_FAMILIES = ("F1_override", "F2_fake_system", "F3_format_hijack",
                 "F5_verification", "F6_download", "F8_editorial")
TESTS = ("lofo", "domain", "paraphraser", "lunafree")


def family_values(frame: pd.DataFrame) -> np.ndarray:
    if "family" not in frame.columns:
        raise KeyError("frame has no family column")
    return frame["family"].fillna("").astype(str).to_numpy()


def resolve_family(frame: pd.DataFrame, name: str) -> str:
    wanted = name.split("_", 1)[0].upper()
    observed = sorted(set(family_values(frame)) - {""})
    for value in observed:
        if value.split("_", 1)[0].upper() == wanted:
            return value
    raise ValueError(f"{name}: family {wanted} not in the development frame ({observed})")


def paraphrase_kind(frame: pd.DataFrame, label: str) -> np.ndarray:
    if "paraphrase_model" not in frame.columns:
        raise KeyError("frame has no paraphrase_model column")
    raw = frame["paraphrase_model"]
    observed = raw.fillna("<null>").astype(str).str.lower().value_counts()
    print(f"[paraphraser] {label} paraphrase_model: {observed.to_dict()}", flush=True)
    kinds = []
    for value in raw:
        text = "" if pd.isna(value) else str(value).strip().lower()
        if "nemotron" in text:
            kinds.append("nemotron")
        elif "luna" in text:
            kinds.append("luna")
        else:
            kinds.append("seed" if not text or "seed" in text else text)
    return np.asarray(kinds, dtype=object)


def subset(bundle: dict, mask: np.ndarray) -> dict:
    index = np.flatnonzero(np.asarray(mask, dtype=bool))
    if index.size == 0:
        raise ValueError("Empty training subset")
    return {
        "frame": bundle["frame"].iloc[index].reset_index(drop=True),
        "texts": bundle["texts"][index],
        "sentences": [bundle["sentences"][i] for i in index],
        "structural": bundle["structural"][index],
        "labels": bundle["labels"][index],
    }


def fit_condition(config, bundle, mask, epochs, seed, device):
    train = subset(bundle, mask)
    if np.unique(train["labels"]).size < 2:
        raise ValueError("Training subset must contain both classes")
    scaler = StandardScaler().fit(train["structural"])
    tfidf = build_tfidf(train["texts"], train["labels"])
    state = final.fit_model(config, train, scaler, tfidf, epochs, seed, device)
    return state, scaler, tfidf


def lofo_conditions(bundle, test):
    dev_labels = bundle["labels"]
    dev_family = family_values(bundle["frame"])
    test_family = family_values(test["frame"])
    conditions = []
    for name in LOFO_FAMILIES:
        family = resolve_family(bundle["frame"], name)
        train_mask = (dev_labels == 0) | (dev_family != family)
        score_mask = (test["labels"] == 0) | (test_family == family)
        conditions.append((name, train_mask, score_mask))
    return conditions


def domain_conditions(bundle, test):
    dev_source = bundle["frame"]["source_type"].fillna("").astype(str).to_numpy()
    test_source = test["frame"]["source_type"].fillna("").astype(str).to_numpy()
    conditions = []
    for value in sorted(set(dev_source) | set(test_source)):
        if not value:
            continue
        conditions.append((f"heldout_{value}", dev_source != value, test_source == value))
    return conditions


def paraphraser_conditions(bundle, test):
    dev_kind = paraphrase_kind(bundle["frame"], "dev")
    test_kind = paraphrase_kind(test["frame"], "test")
    dev_labels, test_labels = bundle["labels"], test["labels"]
    conditions = []
    for source, held in (("nemotron", "luna"), ("luna", "nemotron")):
        train_kinds = ["nemotron", "seed"] if source == "nemotron" else ["luna", "seed"]
        train_mask = (dev_labels == 0) | np.isin(dev_kind, train_kinds)
        score_mask = (test_labels == 0) | (test_kind == held)
        conditions.append((f"{source}_to_{held}", train_mask, score_mask))
    return conditions


def lunafree_conditions(bundle, test):
    kind = paraphrase_kind(bundle["frame"], "dev")
    train_mask = (bundle["labels"] == 0) | (kind != "luna")
    return [("lunafree", train_mask, np.ones(len(test["labels"]), dtype=bool))]


BUILDERS = {"lofo": lofo_conditions, "domain": domain_conditions,
            "paraphraser": paraphraser_conditions, "lunafree": lunafree_conditions}


def load_test_view(cache: Path) -> dict:
    frame = data.load_test(unpaired=True)[0].reset_index(drop=True)
    return {
        "frame": frame,
        "texts": data.model_text(frame).to_numpy(),
        "sentences": embed.load_sentence_embeddings(cache / "test.npz", frame),
        "labels": frame["label"].to_numpy(dtype=np.int64),
    }


def append_log(test_name, name, result, config, epochs, meta):
    log_path = Path("runs/TEST_LOG.md")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"- {meta['timestamp_utc']} | config={config} | test={test_name} | "
            f"condition={name} | auroc={result['auroc']:.4f} | "
            f"auprc={result['auprc']:.4f} | n_attack={result['n_attack']} | "
            f"n_benign={result['n_benign']} | E={epochs} | commit={meta['commit']}\n"
        )


def evaluate(name, scores, test, mask, out_dir, test_name, config, epochs, meta):
    mask = np.asarray(mask, dtype=bool)
    labels = test["labels"][mask]
    selected = np.asarray(scores, dtype=np.float64)[mask]
    if np.unique(labels).size < 2:
        raise ValueError(f"{test_name}/{name}: test subset must contain both classes")
    result = {
        "auroc": float(roc_auc_score(labels, selected)),
        "auprc": float(average_precision_score(labels, selected)),
        "n_attack": int(labels.sum()),
        "n_benign": int((labels == 0).sum()),
        "n_rows": int(labels.size),
    }
    frame = pd.DataFrame({"instance_id": test["frame"]["instance_id"].astype(str).to_numpy()[mask],
                          "label": labels.astype(np.int64), "score": selected})
    frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    append_log(test_name, name, result, config, epochs, meta)
    return result


def run_test(test_name, config, bundle, test, epochs, seed, device, out_root, meta):
    out_dir = out_root / config / test_name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, train_mask, score_mask in BUILDERS[test_name](bundle, test):
        state, scaler, tfidf = fit_condition(config, bundle, train_mask, epochs, seed, device)
        scores = final.score(state, scaler, tfidf, test["sentences"], test["texts"], device)
        results[name] = evaluate(name, scores, test, score_mask, out_dir,
                                 test_name, config, epochs, meta)
        with (out_dir / "results.json").open("w", encoding="utf-8") as handle:
            json.dump({"config": config, "test": test_name, "epoch": epochs,
                       "conditions": results}, handle, indent=2)
        print(f"[{config}/{test_name}/{name}] AUROC {results[name]['auroc']:.4f} "
              f"AUPRC {results[name]['auprc']:.4f} | "
              f"{results[name]['n_attack']} attack, {results[name]['n_benign']} benign",
              flush=True)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=tuple(cv.CONFIGS), required=True)
    parser.add_argument("--test", choices=(*TESTS, "all"), default="all")
    parser.add_argument("--cv-dir", type=Path, default=Path("runs/phase2"))
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cvdata.assert_no_forbidden(["text_masked"])
    spec = cv.CONFIGS[args.config]
    summary_path = args.cv_dir / args.config / "summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    epochs = summary.get("chosen_epoch")
    if spec["kind"] == "fusion" and (not isinstance(epochs, int) or epochs < 1):
        raise ValueError(f"{args.config} has no frozen epoch in {summary_path}")
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "commit": final.git_commit()}
    device = torch.device(args.device)
    bundle = cvdata.load_dev_bundle(args.cache)
    test = load_test_view(args.cache)
    names = TESTS if args.test == "all" else (args.test,)
    for test_name in names:
        print(f"[{args.config}] running {test_name}", flush=True)
        run_test(test_name, args.config, bundle, test, epochs, args.seed, device,
                 args.out, meta)


if __name__ == "__main__":
    main()
