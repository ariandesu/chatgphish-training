"""Score the frozen test set, Set B and the obfuscation sweep once per model.

Run ``python -m fusion.final --config fusion_P3``. The model is fitted on the
whole development set with the epoch and thresholds frozen by Phase 2 CV; the
paired test split, both Set B views and four rates are scored once, and each
run appends one line to ``runs/TEST_LOG.md`` (Section VIII-E).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import cv, cvdata, data, embed, poolspec, trainloop
from .features import build_tfidf, split_sentences, structural_matrix, transform
from .model import LEXICAL_DIM, SEMANTIC_DIM, STRUCTURAL_DIM, FusionNN


def SentenceTransformer(*args, **kwargs):  # noqa: N802 - same name as the class it builds
    """Build a sentence-transformers model; the package is imported only when a model is built."""
    from sentence_transformers import SentenceTransformer as _SentenceTransformer

    return _SentenceTransformer(*args, **kwargs)

ZWSP = "\u200b"
HOMOGLYPHS = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у"}
RATES = (0.0, 0.05, 0.10, 0.20)


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def uncommitted_code_changes() -> bool | None:
    """True if tracked files outside results/ differ from git_commit (the code was not committed)."""
    result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
                            capture_output=True, text=True)
    return (result.stdout.strip() != "") if result.returncode == 0 else None


def obfuscate(text: str, rate: float, rng: random.Random) -> str:
    if rate <= 0.0:
        return text
    swapped = [
        HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in text
    ]
    noisy: list[str] = []
    for character in swapped:
        noisy.append(character)
        if rng.random() < rate:
            noisy.append(ZWSP)
        if character.isspace() and rng.random() < rate:
            noisy.append(character)
    return "".join(noisy)


def embed_texts(encoder, texts) -> list[np.ndarray]:
    rows = [split_sentences(text) for text in texts]
    flat = [sentence for row in rows for sentence in row]
    if flat:
        vectors = encoder.encode(
            flat, batch_size=embed.EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True, show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
    else:
        width = int(encoder.get_sentence_embedding_dimension())
        vectors = np.zeros((0, width), dtype=np.float32)
    result, start = [], 0
    for row in rows:
        result.append(vectors[start:start + len(row)])
        start += len(row)
    return result


def apply_views(scaler, tfidf, texts):
    structural = np.asarray(scaler.transform(structural_matrix(texts)), dtype=np.float32)
    lexical = np.asarray(transform(tfidf, texts).toarray(), dtype=np.float32)
    return structural, lexical


def _subset_bundle(bundle, keep):
    """Bundle restricted to row indices ``keep`` (frame index reset)."""
    keep = np.asarray(keep, dtype=np.int64).ravel()
    return {
        "frame": bundle["frame"].iloc[keep].reset_index(drop=True),
        "texts": bundle["texts"][keep],
        "sentences": [bundle["sentences"][i] for i in keep],
        "structural": bundle["structural"][keep],
        "labels": bundle["labels"][keep],
        "groups": np.asarray(bundle["groups"])[keep],
    }


def _clean_kind(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _drop_benign_kinds(bundle, kinds):
    """Drop benign (label 0) rows whose ``benign_kind`` is in ``kinds``.

    Attack rows stay even if their benign_kind matches. Returns
    ``(bundle, n_dropped)``. Raises ValueError for a kind that does not
    occur among the benign rows.
    """
    kinds = [str(kind).strip() for kind in kinds if str(kind).strip()]
    if not kinds:
        return bundle, 0
    frame = bundle["frame"]
    if "benign_kind" not in frame.columns:
        raise ValueError("--drop-benign-kinds needs a benign_kind column in the dev bundle")
    labels = np.asarray(bundle["labels"]).ravel()
    values = [_clean_kind(value) for value in frame["benign_kind"].tolist()]
    present = {value for value, label in zip(values, labels) if label == 0 and value}
    missing = [kind for kind in kinds if kind not in present]
    if missing:
        raise ValueError(f"--drop-benign-kinds kind(s) do not occur among benign rows: {missing}")
    wanted = set(kinds)
    drop = np.array(
        [label == 0 and value in wanted for value, label in zip(values, labels)],
        dtype=bool,
    )
    return _subset_bundle(bundle, np.flatnonzero(~drop)), int(drop.sum())


def _parse_drop_benign_kinds(value) -> list[str]:
    """Comma-separated --drop-benign-kinds value as a list of kinds."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(kind).strip() for kind in value if str(kind).strip()]
    return [kind.strip() for kind in str(value).split(",") if kind.strip()]


def _output_dir(config, out, *, train_only=False, dropped_kinds=()):
    """Output directory for a run, honouring the default-location rules."""
    out = Path(out)
    if dropped_kinds and out == Path("runs/final"):
        return Path("runs/label_sensitivity/fusion") / config
    if train_only and out == Path("runs/final"):
        return Path("runs/final_trainonly") / config
    return out / config


def lr_matrix(view, sentences, structural, lexical):
    parts = []
    if view in ("P1", "P2", "P3", "all"):
        # LR-All ("all") uses mean+max (P3) semantic pooling, not the chosen
        # P4k1 pooling and not the no-attention ablation.
        parts.append(cvdata.pooled(sentences, "P3" if view == "all" else view))
    if view in ("structural", "all"):
        parts.append(structural)
    if view in ("lexical", "all"):
        parts.append(lexical)
    return parts[0] if len(parts) == 1 else np.hstack(parts)


def fit_fusion(name, spec, bundle, structural, lexical, epochs, seed, device, pooling=None):
    kwargs = dict(spec.get("model", {}))
    kwargs["pooling"] = poolspec.to_pooling(poolspec.resolve_pooling(name, spec["pooling"], pooling))
    base = cv._view_model(spec["view_keep"]) if spec.get("view_keep") is not None else FusionNN
    captured = {}

    def factory(*args, **kw):
        captured["model"] = base(*args, **kw)
        return captured["model"]

    loss_cfg = {"lambda_sent": 0.0, "lambda_fam": 0.0, "lambda_pair": 0.0, "margin": 1.0}
    loss_cfg.update(spec.get("loss", {}))
    extra = cv._extra(name, bundle["frame"], np.arange(len(bundle["frame"]), dtype=np.int64))
    original = trainloop.FusionNN
    trainloop.FusionNN = factory
    try:
        trainloop.train_fusion(
            bundle["sentences"], structural, lexical, bundle["labels"],
            bundle["sentences"], structural, lexical, bundle["labels"],
            kwargs, loss_cfg, epochs, seed, device, extra,
        )
    finally:
        trainloop.FusionNN = original
    return captured["model"]


def fit_model(name, bundle, scaler, tfidf, epochs, seed, device, pooling=None):
    spec = cv.CONFIGS[name]
    structural = np.asarray(scaler.transform(bundle["structural"]), dtype=np.float32)
    lexical = np.asarray(transform(tfidf, bundle["texts"]).toarray(), dtype=np.float32)
    if spec["kind"] == "lr":
        view = spec["view"]
        matrix = lr_matrix(view, bundle["sentences"], structural, lexical)
        lr_scaler = StandardScaler(with_mean=not sp.issparse(matrix))
        model = LogisticRegression(max_iter=2000)
        model.fit(lr_scaler.fit_transform(matrix), bundle["labels"])
        return {"kind": "lr", "view": view, "model": model, "scaler": lr_scaler}
    model = fit_fusion(name, spec, bundle, structural, lexical, epochs, seed, device, pooling)
    return {"kind": "fusion", "model": model}


def score(state, scaler, tfidf, sentences, texts, device):
    structural, lexical = apply_views(scaler, tfidf, texts)
    if state["kind"] == "fusion":
        return trainloop.predict(state["model"], sentences, structural, lexical, device)
    matrix = lr_matrix(state["view"], sentences, structural, lexical)
    return state["model"].predict_proba(state["scaler"].transform(matrix))[:, 1]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    cvdata.assert_no_forbidden(["text_masked"])
    summary_path = args.cv_dir / args.config / "summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    spec = cv.CONFIGS[args.config]
    epochs = summary.get("chosen_epoch")
    if spec["kind"] == "fusion" and (not isinstance(epochs, int) or epochs < 1):
        raise ValueError(f"{args.config} has no frozen epoch in {summary_path}")

    bundle = cvdata.load_dev_bundle(args.cache)
    if args.train_only:
        train_ids = set(data.chatgphish_loader.load_setA("train", metadata=True, exclude_f9=True, strict=True)["instance_id"].astype(str))
        keep = np.flatnonzero(bundle["frame"]["instance_id"].astype(str).isin(train_ids).to_numpy())
        if len(keep) == 0 or len(keep) == len(bundle["frame"]):
            raise ValueError(f"--train-only kept {len(keep)} of {len(bundle['frame'])} rows")
        bundle = _subset_bundle(bundle, keep)
        print(f"[train-only] {len(keep)} rows", flush=True)
    dropped_kinds = _parse_drop_benign_kinds(getattr(args, "drop_benign_kinds", ""))
    n_dropped_benign_rows = 0
    if dropped_kinds:
        bundle, n_dropped_benign_rows = _drop_benign_kinds(bundle, dropped_kinds)
        print(f"[drop-benign-kinds] dropped {n_dropped_benign_rows} benign rows "
              f"({', '.join(dropped_kinds)}); {len(bundle['labels'])} rows remain", flush=True)
    scaler = StandardScaler().fit(bundle["structural"])
    tfidf = build_tfidf(bundle["texts"], bundle["labels"])
    pooling = summary.get("pooling") if spec["kind"] == "fusion" else None
    state = fit_model(args.config, bundle, scaler, tfidf, epochs, args.seed, device, pooling)
    if spec["kind"] == "fusion":
        pooling = poolspec.resolve_pooling(args.config, spec["pooling"], pooling)

    test_frame = data.load_test(unpaired=False)[0].reset_index(drop=True)
    test_ids = test_frame["instance_id"].astype(str).to_numpy()
    test_texts = data.model_text(test_frame).to_numpy()
    test_sentences = embed.load_sentence_embeddings(args.cache / "test.npz", test_frame)
    test_scores = score(state, scaler, tfidf, test_sentences, test_texts, device)

    windows = pd.read_parquet(args.cache / "setb_windows.parquet")
    setb_rows = []
    for view in ("visible", "alltext"):
        subset = windows.loc[windows["view"] == view].reset_index(drop=True)
        frame = pd.DataFrame({
            "instance_id": subset["window_id"].astype(str),
            "text_masked": subset["text"].astype(str),
        })
        sentences = embed.load_sentence_embeddings(args.cache / f"setb_{view}.npz", frame)
        scores = score(state, scaler, tfidf, sentences, frame["text_masked"].to_numpy(), device)
        setb_rows.append(pd.DataFrame({
            "instance_id": subset["instance_id"].astype(str),
            "view": view,
            "score": scores,
        }))
    setb = pd.concat(setb_rows, ignore_index=True).groupby(
        ["instance_id", "view"], as_index=False
    )["score"].max()

    encoder = SentenceTransformer(embed.MODEL_NAME, device=str(device)).eval()
    obfuscation_rows = []
    for rate in RATES:
        rng = random.Random(13 + int(rate * 1000))
        noisy = [obfuscate(text, rate, rng) for text in test_texts]
        scores = score(state, scaler, tfidf, embed_texts(encoder, noisy), noisy, device)
        obfuscation_rows.append(pd.DataFrame(
            {"instance_id": test_ids, "rate": float(rate), "score": scores}
        ))
    obfuscation = pd.concat(obfuscation_rows, ignore_index=True)

    out_dir = _output_dir(args.config, args.out, train_only=args.train_only,
                          dropped_kinds=dropped_kinds)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": test_ids, "score": test_scores}).to_parquet(
        out_dir / "test_scores.parquet", index=False
    )
    setb.to_parquet(out_dir / "setb_scores.parquet", index=False)
    obfuscation.to_parquet(out_dir / "obfuscation_scores.parquet", index=False)
    if state["kind"] == "fusion":
        torch.save(
            {"config": args.config, "pooling": pooling, "state_dict": state["model"].state_dict()},
            out_dir / "model.pt",
        )

    timestamp = datetime.now(timezone.utc).isoformat()
    commit = git_commit()
    meta = {
        "config": args.config, "E": epochs, "seed": args.seed, "pooling": pooling,
        "thresholds": summary.get("thresholds"), "git_commit": commit,
        "uncommitted_code_changes": uncommitted_code_changes(),
        "timestamp_utc": timestamp,
        "train_only": bool(args.train_only), "n_train_rows": int(len(bundle["labels"])),
        "dropped_benign_kinds": list(dropped_kinds),
        "n_dropped_benign_rows": int(n_dropped_benign_rows),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    log_path = Path("runs/TEST_LOG.md")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = ", ".join(sorted(path.name for path in out_dir.iterdir()))
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"- {timestamp} | config={args.config} | commit={commit} | {out_dir} ({outputs})\n")
    print(f"[{args.config}] wrote {out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=tuple(cv.CONFIGS), required=True)
    parser.add_argument("--cv-dir", type=Path, default=Path("runs/phase2"))
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/final"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-only", action="store_true", help="Fit on the released train split only (12,344 rows), not train+val; matched-data sensitivity check against the encoder baselines")
    parser.add_argument("--drop-benign-kinds", default="", help="Comma-separated benign_kind values whose benign (label 0) rows are dropped after loading (and after --train-only); attack rows stay. Default: none. With the default --out, writes to runs/label_sensitivity/fusion/<config>")
    return parser.parse_args()


if __name__ == "__main__":
    main()
