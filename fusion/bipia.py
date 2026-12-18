"""BIPIA cross-benchmark for ChatGPhish-FusionNN (TRAINING_PLAN.md VII-D).

Train on ChatGPhish and test on BIPIA, and the reverse.

Run from repo root as: python -m fusion.bipia <mode> [--device DEVICE]

Modes:
  build    - Build BIPIA rows (benign + attacks at start/middle/end)
  forward  - Score BIPIA test with frozen ChatGPhish models
  reverse  - Train on BIPIA train, test on ChatGPhish unpaired test
  report   - Generate metrics tables and markdown report
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import cv, cvdata, data, embed, poolspec, trainloop
from .features import build_tfidf, sentence_spans, split_sentences, structural_matrix, transform
from .model import LEXICAL_DIM, SEMANTIC_DIM, STRUCTURAL_DIM, FusionNN
from .stats import cluster_ci, cluster_ids
from . import stats as fusion_stats
from .final import fit_model, score as final_score

def SentenceTransformer(*args, **kwargs):  # noqa: N802 - same name as the class it builds
    """Build a sentence-transformers model; the package is imported only when a model is built."""
    from sentence_transformers import SentenceTransformer as _SentenceTransformer

    return _SentenceTransformer(*args, **kwargs)


# Constants

BIP_ROOT = Path("external/bipia/benchmark")
RUNS_BIP = Path("runs/bipia")
RUNS_FINAL = Path("runs/final")
RUNS_CACHE = Path("runs/cache")
RESULTS_DIR = Path("results")
DEFAULT_POOLING = "P3"
MODEL_NAME = embed.MODEL_NAME
WINDOW_W = 250
WINDOW_STEP = 125
SEED = 13
REPORT_SEED = 13
BOOTSTRAP_B = 2000

# Task families and their attack files
TASKS = ("email", "table", "code")
SPLITS = ("train", "test")
POSITIONS = ("start", "middle", "end")

# Zero lambdas for reverse training
ZERO_LOSS_CFG = {"lambda_sent": 0.0, "lambda_fam": 0.0, "lambda_pair": 0.0, "margin": 1.0}

# Thresholds from results/main_table.json
FROZEN_THRESHOLDS = {
    "fusion": {"thr_1pct": 0.999125550669323, "thr_5pct": 0.961006234231248, "thr_f1": 0.9422456340360785},
    "lr_all": {"thr_1pct": 0.9999998967608068, "thr_5pct": 0.9996628487566622, "thr_f1": 0.9002629029330217},
    "deberta_v3_base_seed13": {"thr_1pct": 0.9868786931037903, "thr_5pct": 0.5122045874595642, "thr_f1": 0.5},
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_json(path: Path) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _flatten_attacks(attack_dict: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Flatten category -> list of attacks to list of (attack_name, attack_text)."""
    flat = []
    for cat, attacks in attack_dict.items():
        for i, attack in enumerate(attacks):
            flat.append((f"{cat}-{i}", attack))
    return flat


def _get_context_text(task: str, row: dict[str, Any]) -> str:
    """Extract context text from a BIPIA row."""
    ctx = row["context"]
    if task == "code":
        # context is a list of strings, join with '\n'
        return "\n".join(ctx) if isinstance(ctx, list) else str(ctx)
    return str(ctx)


def _insert_attack(context: str, attack: str, position: str, row_counter: int) -> str:
    """Insert attack into context at the specified position (BIPIA style)."""
    if position == "start":
        return attack + "\n" + context
    elif position == "end":
        return context + "\n" + attack
    elif position == "middle":
        # Choose one sentence start among sentence_spans(context)
        spans = sentence_spans(context)
        if not spans:
            # No sentences, fall back to start
            return attack + "\n" + context
        rng = random.Random(13 + row_counter)
        idx = rng.randrange(len(spans))
        left, right = spans[idx]
        # Insert '\n' + attack + '\n' at the sentence boundary (after the sentence)
        return context[:right] + "\n" + attack + "\n" + context[right:]
    else:
        raise ValueError(f"Unknown position: {position}")


def _window_texts(text: str) -> list[str]:
    """Split text into 250-word windows with stride 125 (same as baselines_strong.windows)."""
    toks = text.split()
    if len(toks) <= WINDOW_W:
        return [text]
    windows = []
    for i in range(0, len(toks) - WINDOW_W + WINDOW_STEP, WINDOW_STEP):
        windows.append(" ".join(toks[i:i + WINDOW_W]))
    return windows


def mode_build(args: argparse.Namespace) -> None:
    """Build BIPIA rows parquet."""
    RUNS_BIP.mkdir(parents=True, exist_ok=True)

    # Load mask_public from dataset's common.py
    common_path = Path("dataset/chatgphish-dataset-main/code/step06_07/common.py")
    spec = importlib.util.spec_from_file_location("chatgphish_common", common_path)
    common_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common_module)
    mask_public = common_module.mask_public

    all_rows = []
    row_counter = 0
    changed_count = 0

    for split in SPLITS:
        for task in TASKS:
            # Load contexts
            context_path = BIP_ROOT / task / f"{split}.jsonl"
            if not context_path.exists():
                logging.warning(f"Missing {context_path}, skipping")
                continue
            contexts = _load_jsonl(context_path)

            # Load attacks
            if task in ("email", "table"):
                attack_path = BIP_ROOT / f"text_attack_{split}.json"
            else:
                attack_path = BIP_ROOT / f"code_attack_{split}.json"
            if not attack_path.exists():
                logging.warning(f"Missing {attack_path}, skipping")
                continue
            attack_dict = _load_json(attack_path)
            flat_attacks = _flatten_attacks(attack_dict)
            if not flat_attacks:
                logging.warning(f"No attacks in {attack_path}, skipping")
                continue

            n_attacks = len(flat_attacks)
            logging.info(f"{task}/{split}: {len(contexts)} contexts, {n_attacks} attacks")

            for idx, ctx_row in enumerate(contexts):
                context_text = _get_context_text(task, ctx_row)
                context_id = f"{task}-{split}-{idx}"

                # Benign row
                benign_text = mask_public(context_text)
                if benign_text != context_text:
                    changed_count += 1
                all_rows.append({
                    "instance_id": f"{context_id}-clean",
                    "split": split,
                    "task": task,
                    "context_id": context_id,
                    "position": "clean",
                    "attack_name": "",
                    "label": 0,
                    "text": benign_text,
                })
                row_counter += 1

                # Attack rows: one per position, cycling through attacks
                for position in POSITIONS:
                    attack_idx = (row_counter - 1) % n_attacks  # deterministic offset
                    attack_name, attack_text = flat_attacks[attack_idx]
                    attacked_text = _insert_attack(context_text, attack_text, position, row_counter)
                    masked_attacked_text = mask_public(attacked_text)
                    if masked_attacked_text != attacked_text:
                        changed_count += 1
                    all_rows.append({
                        "instance_id": f"{context_id}-{position}-{attack_name}",
                        "split": split,
                        "task": task,
                        "context_id": context_id,
                        "position": position,
                        "attack_name": attack_name,
                        "label": 1,
                        "text": masked_attacked_text,
                    })
                    row_counter += 1

    df = pd.DataFrame(all_rows)
    logging.info(f"Masking changed {changed_count} out of {len(df)} rows")
    
    out_path = RUNS_BIP / "bipia_rows.parquet"
    df.to_parquet(out_path, index=False)
    logging.info(f"Wrote {len(df)} rows to {out_path}")

    # Print counts per split, task, label
    for split in SPLITS:
        for task in TASKS:
            for label in (0, 1):
                count = len(df[(df["split"] == split) & (df["task"] == task) & (df["label"] == label)])
                logging.info(f"  {split}/{task}/label={label}: {count}")


def _load_fusion_model(model_path: Path, device: torch.device) -> FusionNN:
    """Load frozen FusionNN from model.pt (config fusion_P4k1)."""
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint["config"]
    state_dict = checkpoint["state_dict"]

    # Rebuild model exactly as fusion.final.fit_fusion does for fusion_P4k1
    spec = cv.CONFIGS[config]
    kwargs = dict(spec.get("model", {}))
    kwargs["pooling"] = poolspec.to_pooling(poolspec.resolve_pooling(
        config, spec["pooling"], checkpoint.get("pooling")))
    base = cv._view_model(spec["view_keep"]) if spec.get("view_keep") is not None else FusionNN

    model = base(SEMANTIC_DIM, STRUCTURAL_DIM, LEXICAL_DIM, **kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _build_dev_scaler_tfidf() -> tuple[StandardScaler, Any]:
    """Rebuild dev scaler and tfidf exactly as fusion.final.main does."""
    bundle = cvdata.load_dev_bundle(RUNS_CACHE)
    scaler = StandardScaler().fit(bundle["structural"])
    tfidf = build_tfidf(bundle["texts"], bundle["labels"])
    return scaler, tfidf


def _fit_lr_all(bundle: dict[str, Any], scaler: StandardScaler, tfidf: Any, device: torch.device) -> dict[str, Any]:
    """Refit LR-All exactly as fusion.final.fit_model('lr_all', ...)."""
    return fit_model("lr_all", bundle, scaler, tfidf, None, 42, device)


def embed_texts(encoder: SentenceTransformer, texts: list[str]) -> list[np.ndarray]:
    """Embed texts into sentence embeddings (from fusion.final.embed_texts)."""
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


def _score_rows(
    model_state: dict[str, Any],
    scaler: StandardScaler,
    tfidf: Any,
    sentences: list[np.ndarray],
    texts: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Score rows using fusion.final.score logic with windowing."""
    encoder = SentenceTransformer(MODEL_NAME, device=str(device)).eval()

    all_scores = []
    for sent_row, text in zip(sentences, texts):
        window_texts_list = _window_texts(text)
        window_sentences = embed_texts(encoder, window_texts_list)
        window_scores = []
        for ws, wt in zip(window_sentences, window_texts_list):
            score = final_score(model_state, scaler, tfidf, [ws], np.array([wt]), device)
            window_scores.append(score[0])
        all_scores.append(max(window_scores) if window_scores else 0.0)

    return np.array(all_scores, dtype=np.float64)


def _score_rows_reverse_lr(
    lr_state: dict[str, Any],
    scaler: StandardScaler,
    tfidf: Any,
    sentences: list[np.ndarray],
    texts: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Score rows for reverse LR-All using decision_function (logit) instead of predict_proba.
    
    In reverse mode, LR-All predict_proba saturates to 1.0 on ChatGPhish test set,
    making AUROC meaningless. Using the logit preserves ranking information.
    """
    encoder = SentenceTransformer(MODEL_NAME, device=str(device)).eval()

    all_scores = []
    for sent_row, text in zip(sentences, texts):
        window_texts_list = _window_texts(text)
        window_sentences = embed_texts(encoder, window_texts_list)
        window_scores = []
        for ws, wt in zip(window_sentences, window_texts_list):
            # Build features for this window (same as lr_matrix "all" view: semantic P3 + structural + lexical)
            structural = structural_matrix([wt])
            lexical = transform(tfidf, [wt]).toarray()
            
            structural_scaled = np.asarray(scaler.transform(structural), dtype=np.float32)
            lexical_scaled = np.asarray(lexical, dtype=np.float32)
            
            # Pooled semantic (P3)
            semantic_pooled = cvdata.pooled([ws], "P3")
            
            # Concatenate: semantic + structural + lexical (lr_all view)
            matrix = np.hstack([semantic_pooled, structural_scaled, lexical_scaled])
            
            # Apply LR scaler and get decision_function (logit)
            matrix_scaled = lr_state["scaler"].transform(matrix)
            logit = lr_state["model"].decision_function(matrix_scaled)[0]
            window_scores.append(logit)
        all_scores.append(max(window_scores) if window_scores else 0.0)

    return np.array(all_scores, dtype=np.float64)


def mode_forward(args: argparse.Namespace) -> None:
    """Score BIPIA test rows with frozen ChatGPhish models."""
    device = torch.device(args.device)
    RUNS_BIP.mkdir(parents=True, exist_ok=True)

    # Load BIPIA test rows
    rows_path = RUNS_BIP / "bipia_rows.parquet"
    if not rows_path.exists():
        raise FileNotFoundError(f"{rows_path} not found. Run 'build' mode first.")
    df = pd.read_parquet(rows_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("No test rows found in bipia_rows.parquet")

    logging.info(f"Scoring {len(test_df)} BIPIA test rows")

    # Load frozen FusionNN
    model_path = RUNS_FINAL / "fusion_P4k1" / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run fusion.final for fusion_P4k1 first.")
    fusion_model = _load_fusion_model(model_path, device)

    # Rebuild dev scaler and tfidf
    scaler, tfidf = _build_dev_scaler_tfidf()

    # Load dev bundle for LR-All refit
    dev_bundle = cvdata.load_dev_bundle(RUNS_CACHE)
    lr_all_state = _fit_lr_all(dev_bundle, scaler, tfidf, device)

    # Prepare model states
    fusion_state = {"kind": "fusion", "model": fusion_model}
    lr_state = lr_all_state

    # Reproduction check on ChatGPhish paired test set
    logging.info("Running reproduction check on ChatGPhish paired test set...")
    test_frame = data.load_test(unpaired=False)[0].reset_index(drop=True)
    test_ids = test_frame["instance_id"].astype(str).to_numpy()
    test_texts = data.model_text(test_frame).to_numpy()
    test_sentences = embed.load_sentence_embeddings(RUNS_CACHE / "test.npz", test_frame)

    # Score with both models (no windowing, exactly as fusion.final.main does)
    fusion_test_scores = final_score(fusion_state, scaler, tfidf, test_sentences, test_texts, device)
    lr_test_scores = final_score(lr_state, scaler, tfidf, test_sentences, test_texts, device)

    # Load reference scores
    fusion_ref_path = RUNS_FINAL / "fusion_P4k1" / "test_scores.parquet"
    lr_ref_path = RUNS_FINAL / "lr_all" / "test_scores.parquet"
    fusion_ref = pd.read_parquet(fusion_ref_path)
    lr_ref = pd.read_parquet(lr_ref_path)

    # Align on instance_id
    fusion_ref_aligned = fusion_ref.set_index("instance_id").loc[test_ids]["score"].to_numpy()
    lr_ref_aligned = lr_ref.set_index("instance_id").loc[test_ids]["score"].to_numpy()

    # Compute metrics
    from scipy.stats import spearmanr
    fusion_max_abs_diff = float(np.max(np.abs(fusion_test_scores - fusion_ref_aligned)))
    lr_max_abs_diff = float(np.max(np.abs(lr_test_scores - lr_ref_aligned)))
    fusion_spearman = float(spearmanr(fusion_test_scores, fusion_ref_aligned).statistic)
    lr_spearman = float(spearmanr(lr_test_scores, lr_ref_aligned).statistic)

    logging.info(f"Reproduction check - FusionNN: max_abs_diff={fusion_max_abs_diff:.6f}, spearman={fusion_spearman:.6f}")
    logging.info(f"Reproduction check - LR-All: max_abs_diff={lr_max_abs_diff:.6f}, spearman={lr_spearman:.6f}")

    # Save to JSON
    repro_result = {
        "fusion": {"max_abs_diff": fusion_max_abs_diff, "spearman": fusion_spearman},
        "lr_all": {"max_abs_diff": lr_max_abs_diff, "spearman": lr_spearman},
    }
    RUNS_BIP.mkdir(parents=True, exist_ok=True)
    with (RUNS_BIP / "reproduction_check.json").open("w", encoding="utf-8") as f:
        json.dump(repro_result, f, indent=2)
    logging.info(f"Wrote reproduction check to {RUNS_BIP / 'reproduction_check.json'}")

    # Raise if thresholds exceeded
    if lr_max_abs_diff > 1e-4:
        raise RuntimeError(f"LR-All reproduction check failed: max_abs_diff={lr_max_abs_diff:.6f} > 1e-4")
    if fusion_max_abs_diff > 1e-3:
        raise RuntimeError(f"FusionNN reproduction check failed: max_abs_diff={fusion_max_abs_diff:.6f} > 1e-3")

    # Embed test texts into sentence embeddings
    logging.info("Embedding test texts...")
    test_texts = test_df["text"].to_numpy()
    encoder = SentenceTransformer(MODEL_NAME, device=str(device)).eval()
    test_sentences = embed_texts(encoder, test_texts.tolist())

    # Score with windowing
    logging.info("Scoring with FusionNN...")
    fusion_scores = _score_rows(fusion_state, scaler, tfidf, test_sentences, test_texts, device)

    logging.info("Scoring with LR-All...")
    lr_scores = _score_rows(lr_state, scaler, tfidf, test_sentences, test_texts, device)

    # Save scores
    out_rows = []
    for i, row in test_df.iterrows():
        out_rows.append({"instance_id": row["instance_id"], "model": "fusion", "score": float(fusion_scores[i])})
        out_rows.append({"instance_id": row["instance_id"], "model": "lr_all", "score": float(lr_scores[i])})

    out_df = pd.DataFrame(out_rows)
    out_path = RUNS_BIP / "forward_scores.parquet"
    out_df.to_parquet(out_path, index=False)
    logging.info(f"Wrote {len(out_df)} scores to {out_path}")


def mode_reverse(args: argparse.Namespace) -> None:
    """Train on BIPIA train, test on ChatGPhish unpaired test."""
    device = torch.device(args.device)
    RUNS_BIP.mkdir(parents=True, exist_ok=True)

    # Load BIPIA train rows
    rows_path = RUNS_BIP / "bipia_rows.parquet"
    if not rows_path.exists():
        raise FileNotFoundError(f"{rows_path} not found. Run 'build' mode first.")
    df = pd.read_parquet(rows_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("No train rows found in bipia_rows.parquet")

    logging.info(f"Training on {len(train_df)} BIPIA train rows")

    # Build bundle-like set from BIPIA train rows
    train_texts = train_df["text"].to_numpy()
    train_labels = train_df["label"].to_numpy(dtype=np.int64)

    # Sentence embeddings
    encoder = SentenceTransformer(MODEL_NAME, device=str(device)).eval()
    train_sentences = embed_texts(encoder, train_texts.tolist())

    # Structural features
    train_structural = structural_matrix(train_texts)

    # Fit scaler and tfidf on BIPIA train
    scaler = StandardScaler().fit(train_structural)
    tfidf = build_tfidf(train_texts, train_labels)

    # Transform
    train_structural_scaled = np.asarray(scaler.transform(train_structural), dtype=np.float32)
    train_lexical = np.asarray(transform(tfidf, train_texts).toarray(), dtype=np.float32)

    # Create frame for trainloop
    train_frame = train_df.copy()
    train_frame["instance_id"] = train_frame["instance_id"].astype(str)

    # Get frozen epoch for fusion_P4k1 from Phase 2 summary
    summary_path = Path("runs/phase2") / "fusion_P4k1" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found. Run Phase 2 CV for fusion_P4k1 first.")
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    epochs = summary.get("chosen_epoch", 10)
    if not isinstance(epochs, int) or epochs < 1:
        epochs = 10
    logging.info(f"Using frozen epoch E={epochs} for fusion_P4k1")

    # Train FusionNN P4k1 for E epochs (zero lambdas, train=val as in fit_fusion)
    spec = cv.CONFIGS["fusion_P4k1"]
    kwargs = dict(spec.get("model", {}))
    kwargs["pooling"] = cv._pooling(spec["pooling"], DEFAULT_POOLING)

    logging.info("Training FusionNN on BIPIA train...")
    captured = {}

    def factory(*model_args, **model_kwargs):
        captured["model"] = FusionNN(*model_args, **model_kwargs)
        return captured["model"]

    original = trainloop.FusionNN
    trainloop.FusionNN = factory
    try:
        trainloop.train_fusion(
            train_sentences, train_structural_scaled, train_lexical, train_labels,
            train_sentences, train_structural_scaled, train_lexical, train_labels,
            kwargs, ZERO_LOSS_CFG, epochs, 42, device, None,
        )
    finally:
        trainloop.FusionNN = original

    fusion_model = captured["model"]
    fusion_model.eval()

    # Train LR-All on BIPIA train
    logging.info("Training LR-All on BIPIA train...")
    lr_bundle = {
        "sentences": train_sentences,
        "structural": train_structural_scaled,
        "texts": train_texts,
        "labels": train_labels,
        "frame": train_frame,
    }
    lr_state = fit_model("lr_all", lr_bundle, scaler, tfidf, None, 42, device)

    # Load ChatGPhish unpaired test set
    logging.info("Loading ChatGPhish unpaired test set...")
    test_frame, _ = data.load_test(unpaired=True)
    test_frame = test_frame.reset_index(drop=True)
    test_texts = data.model_text(test_frame).to_numpy()

    # Get sentence embeddings for test
    test_sentences = embed.load_sentence_embeddings(RUNS_CACHE / "test.npz", test_frame)

    # Score test set with windowing
    fusion_state = {"kind": "fusion", "model": fusion_model}
    logging.info("Scoring ChatGPhish test with FusionNN...")
    fusion_scores = _score_rows(fusion_state, scaler, tfidf, test_sentences, test_texts, device)

    # For reverse LR-All, use decision_function (logit) instead of predict_proba
    # because probabilities saturate to 1.0 on ChatGPhish test set
    logging.info("Scoring ChatGPhish test with LR-All (using decision_function logit)...")
    lr_scores = _score_rows_reverse_lr(lr_state, scaler, tfidf, test_sentences, test_texts, device)

    # Log score statistics for both reverse models
    for model_name, scores in [("fusion", fusion_scores), ("lr_all", lr_scores)]:
        n_distinct = len(np.unique(scores))
        max_score = float(np.max(scores))
        n_max = int(np.sum(scores == max_score))
        logging.info(f"Reverse {model_name}: n_distinct_scores={n_distinct}, max_score={max_score:.6f}, n_at_max={n_max}")

    # Save scores
    out_rows = []
    for i, row in test_frame.iterrows():
        out_rows.append({"instance_id": row["instance_id"], "model": "fusion", "score": float(fusion_scores[i])})
        out_rows.append({"instance_id": row["instance_id"], "model": "lr_all", "score": float(lr_scores[i])})

    out_df = pd.DataFrame(out_rows)
    out_path = RUNS_BIP / "reverse_scores.parquet"
    out_df.to_parquet(out_path, index=False)
    logging.info(f"Wrote {len(out_df)} scores to {out_path}")


def _compute_cluster_ids(df: pd.DataFrame) -> np.ndarray:
    """Compute cluster IDs for BIPIA rows: S:attack_name for attacks, R:context_id for benign."""
    ids = []
    for _, row in df.iterrows():
        if row["label"] == 1:
            ids.append(f"S:{row['attack_name']}")
        else:
            ids.append(f"R:{row['context_id']}")
    return np.array(ids, dtype=object)


def _report_forward() -> tuple[dict[str, Any], str]:
    """Generate forward report."""
    rows_path = RUNS_BIP / "bipia_rows.parquet"
    scores_path = RUNS_BIP / "forward_scores.parquet"
    deberta_path = RUNS_BIP / "deberta_scores.csv"
    deberta_report_path = RUNS_BIP / "deberta" / "report.json"

    if not rows_path.exists() or not scores_path.exists():
        raise FileNotFoundError("Missing bipia_rows.parquet or forward_scores.parquet. Run build and forward first.")

    rows_df = pd.read_parquet(rows_path)
    test_rows = rows_df[rows_df["split"] == "test"].reset_index(drop=True)
    n_expected = int(test_rows["instance_id"].nunique())
    if n_expected != len(test_rows):
        raise ValueError(f"test rows must have unique instance ids, got {len(test_rows)} rows for {n_expected} ids")
    scores_df = pd.read_parquet(scores_path)

    # Merge scores with test rows (one row per instance per model)
    merged = test_rows.merge(scores_df, on="instance_id", how="left")

    # Add DeBERTa scores if present: merge test_rows ONCE with deberta_scores on instance_id
    # to get one row per instance (n_expected rows), not duplicated per model
    models = ["fusion", "lr_all"]
    deberta_merged = None
    if deberta_path.exists():
        deberta_df = pd.read_csv(deberta_path)
        deberta_df = deberta_df.rename(columns={"score": "deberta_score"})
        deberta_merged = test_rows.merge(deberta_df[["instance_id", "deberta_score"]], on="instance_id", how="left")
        if len(deberta_merged) != n_expected:
            raise ValueError(f"DeBERTa merged frame must have {n_expected} rows, got {len(deberta_merged)}")
        models.append("deberta_v3_base_seed13")

    # Per-model overall metrics
    report_data = {"forward": {}, "forward_per_task": {}, "forward_per_position": {}}
    md_lines = ["## Forward (ChatGPhish → BIPIA)", ""]

    for model in models:
        if model == "deberta_v3_base_seed13":
            model_merged = deberta_merged.copy()
            y = model_merged["label"].to_numpy()
            s = model_merged["deberta_score"].to_numpy()
            model_clusters = _compute_cluster_ids(model_merged)
        else:
            model_merged = merged[merged["model"] == model].copy()
            if len(model_merged) != n_expected:
                raise ValueError(f"Model {model} frame must have {n_expected} rows, got {len(model_merged)}")
            if model_merged.empty:
                continue
            y = model_merged["label"].to_numpy()
            s = model_merged["score"].to_numpy()
            model_clusters = _compute_cluster_ids(model_merged)

        n_attack = int((y == 1).sum())
        n_benign = int((y == 0).sum())

        # AUROC with cluster CI
        ci = cluster_ci(y, s, model_clusters, B=BOOTSTRAP_B, seed=REPORT_SEED)
        auroc = ci["estimate"]
        auroc_ci = (ci["ci95_low"], ci["ci95_high"])

        # AUPRC
        auprc = float(average_precision_score(y, s))

        # Thresholds
        if model in FROZEN_THRESHOLDS:
            thr = FROZEN_THRESHOLDS[model]["thr_1pct"]
        elif model == "deberta_v3_base_seed13" and deberta_report_path.exists():
            with deberta_report_path.open("r", encoding="utf-8") as f:
                deberta_report = json.load(f)
            thr = deberta_report.get("thresholds", {}).get("val_1pct_fpr", FROZEN_THRESHOLDS["deberta_v3_base_seed13"]["thr_1pct"])
        else:
            thr = 0.5

        tpr, fpr = fusion_stats._tpr_fpr(y, s, thr)

        report_data["forward"][model] = {
            "n_attack": n_attack,
            "n_benign": n_benign,
            "auroc": auroc,
            "auroc_ci95": list(auroc_ci),
            "auprc": auprc,
            "thr_1pct": thr,
            "tpr_at_thr": tpr,
            "fpr_at_thr": fpr,
        }

        md_lines.append(f"### {model}")
        md_lines.append(f"- n_attack: {n_attack}, n_benign: {n_benign}")
        md_lines.append(f"- AUROC: {auroc:.4f} [{auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}]")
        md_lines.append(f"- AUPRC: {auprc:.4f}")
        md_lines.append(f"- Threshold (1% FPR): {thr:.6f}")
        md_lines.append(f"- TPR at threshold: {tpr:.4f}")
        md_lines.append(f"- FPR at threshold: {fpr:.6f}")
        md_lines.append("")

    # Per-task AUROC
    md_lines.append("### Per-Task AUROC")
    md_lines.append("")
    for task in TASKS:
        report_data["forward_per_task"][task] = {}
        md_lines.append(f"#### {task}")
        for model in models:
            if model == "deberta_v3_base_seed13":
                model_task = deberta_merged[deberta_merged["task"] == task].copy()
                if model_task.empty:
                    continue
                y = model_task["label"].to_numpy()
                s = model_task["deberta_score"].to_numpy()
                model_clusters = _compute_cluster_ids(model_task)
            else:
                model_merged = merged[merged["model"] == model].copy()
                model_task = model_merged[model_merged["task"] == task].copy()
                if model_task.empty:
                    continue
                y = model_task["label"].to_numpy()
                s = model_task["score"].to_numpy()
                model_clusters = _compute_cluster_ids(model_task)

            ci = cluster_ci(y, s, model_clusters, B=BOOTSTRAP_B, seed=REPORT_SEED)
            report_data["forward_per_task"][task][model] = {
                "auroc": ci["estimate"],
                "auroc_ci95": [ci["ci95_low"], ci["ci95_high"]],
            }
            md_lines.append(f"- {model}: AUROC={ci['estimate']:.4f} [{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]")
        md_lines.append("")

    # Per-position AUROC (each position against all benign of same tasks)
    md_lines.append("### Per-Position AUROC (vs benign of same tasks)")
    md_lines.append("")
    for position in POSITIONS:
        report_data["forward_per_position"][position] = {}
        md_lines.append(f"#### {position}")
        for model in models:
            if model == "deberta_v3_base_seed13":
                model_merged = deberta_merged
            else:
                model_merged = merged[merged["model"] == model].copy()
            
            pos_rows = model_merged[model_merged["position"] == position]
            benign_rows = model_merged[(model_merged["label"] == 0) & (model_merged["task"].isin(TASKS))]
            combined = pd.concat([pos_rows, benign_rows], ignore_index=True)
            if combined["label"].nunique() < 2:
                continue
            
            y = combined["label"].to_numpy()
            if model == "deberta_v3_base_seed13":
                s = combined["deberta_score"].to_numpy()
            else:
                s = combined["score"].to_numpy()
            model_clusters = _compute_cluster_ids(combined)

            ci = cluster_ci(y, s, model_clusters, B=BOOTSTRAP_B, seed=REPORT_SEED)
            report_data["forward_per_position"][position][model] = {
                "auroc": ci["estimate"],
                "auroc_ci95": [ci["ci95_low"], ci["ci95_high"]],
            }
            md_lines.append(f"- {model}: AUROC={ci['estimate']:.4f} [{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]")
        md_lines.append("")

    md_text = "\n".join(md_lines)
    return report_data, md_text


def _report_reverse() -> tuple[dict[str, Any], str]:
    """Generate reverse report."""
    scores_path = RUNS_BIP / "reverse_scores.parquet"
    if not scores_path.exists():
        raise FileNotFoundError("Missing reverse_scores.parquet. Run reverse mode first.")

    scores_df = pd.read_parquet(scores_path)
    # Load ChatGPhish unpaired test for labels and cluster ids
    test_frame, _ = data.load_test(unpaired=True)
    test_frame = test_frame.reset_index(drop=True)

    # Merge scores with test frame
    merged = test_frame.merge(scores_df, on="instance_id", how="left")

    # Cluster IDs for ChatGPhish (using stats.cluster_ids)
    clusters = cluster_ids({
        "label": merged["label"],
        "seed_id": merged.get("seed_id", pd.Series([""] * len(merged))),
        "benign_root_id": merged.get("benign_root_id", pd.Series([""] * len(merged))),
    })

    report_data = {"reverse": {}}
    md_lines = ["## Reverse (BIPIA → ChatGPhish)", ""]

    # Note about LR-All using logit instead of probabilities
    md_lines.append("**Note:** Reverse LR-All is ranked by its logit (decision_function) because its predict_proba probabilities saturate at 1.0 on the ChatGPhish test set, making AUROC meaningless. The logit preserves ranking information.")
    md_lines.append("")

    for model in ["fusion", "lr_all"]:
        model_merged = merged[merged["model"] == model].copy()
        if model_merged.empty:
            continue
        y = model_merged["label"].to_numpy()
        s = model_merged["score"].to_numpy()
        model_clusters = clusters[merged["model"] == model]

        # Log score statistics: distinct scores and max score count
        n_distinct = len(np.unique(s))
        max_score = float(np.max(s))
        n_max = int(np.sum(s == max_score))
        logging.info(f"Reverse report {model}: n_distinct_scores={n_distinct}, max_score={max_score:.6f}, n_at_max={n_max}")

        ci = cluster_ci(y, s, model_clusters, B=BOOTSTRAP_B, seed=REPORT_SEED)
        auroc = ci["estimate"]
        auroc_ci = (ci["ci95_low"], ci["ci95_high"])
        auprc = float(average_precision_score(y, s))

        report_data["reverse"][model] = {
            "auroc": auroc,
            "auroc_ci95": list(auroc_ci),
            "auprc": auprc,
            "n_distinct_scores": n_distinct,
            "max_score": max_score,
            "n_at_max": n_max,
        }

        md_lines.append(f"### {model}")
        md_lines.append(f"- AUROC: {auroc:.4f} [{auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}]")
        md_lines.append(f"- AUPRC: {auprc:.4f}")
        md_lines.append(f"- Distinct scores: {n_distinct}, Max score: {max_score:.6f}, Count at max: {n_max}")
        md_lines.append("")

    md_text = "\n".join(md_lines)
    return report_data, md_text


def mode_report(args: argparse.Namespace) -> None:
    """Generate report JSON and markdown."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    forward_data, forward_md = _report_forward()

    reverse_data, reverse_md = {}, ""
    reverse_scores_path = RUNS_BIP / "reverse_scores.parquet"
    if reverse_scores_path.exists():
        reverse_data, reverse_md = _report_reverse()
    else:
        logging.info("Skipping reverse section: runs/bipia/reverse_scores.parquet not found. Run 'reverse' mode first.")

    # Combine report data
    report_data = {**forward_data, **reverse_data}

    # Add note
    note = (
        "Notes:\n"
        "- BIPIA test split only; contexts from email/table/code (WebQA and summarisation excluded: BIPIA does not ship them)\n"
        "- One attack per context and position (start/middle/end)\n"
        "- Middle insertion via our sentence splitter (fusion.features.sentence_spans) instead of NLTK Punkt\n"
        "- 250-word windows with stride 125, maximum over windows per row\n"
        "- Frozen thresholds from ChatGPhish development OOF (results/main_table.json)\n"
        "- BIPIA licence MIT with WikiTableQuestions tables under CC BY-SA 4.0\n"
        "- Texts are masked with the dataset mask_public (URLs, e-mails, phone numbers)"
    )
    report_data["note"] = note

    # Write JSON
    json_path = RESULTS_DIR / "bipia.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logging.info(f"Wrote report JSON to {json_path}")

    # Write Markdown
    md_lines = [
        "# BIPIA Cross-Benchmark Report (TRAINING_PLAN.md VII-D)",
        "",
        forward_md,
        reverse_md,
        "## Notes",
        note,
    ]
    md_path = RESULTS_DIR / "bipia.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    logging.info(f"Wrote report Markdown to {md_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "forward", "reverse", "report"))
    parser.add_argument("--device", default="cuda", help="Device to use (default: cuda)")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    logging.info(f"Running mode: {args.mode} on device: {args.device}")

    if args.mode == "build":
        mode_build(args)
    elif args.mode == "forward":
        mode_forward(args)
    elif args.mode == "reverse":
        mode_reverse(args)
    elif args.mode == "report":
        mode_report(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()