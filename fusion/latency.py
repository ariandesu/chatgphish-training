"""Measure inference latency for FusionNN and DeBERTa on ChatGPhish unpaired test set.

Run from repo root as:
    python -m fusion.latency --model fusion|deberta --device cuda|cpu --n 300 --out runs/latency/<name>.json
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fusion", "deberta"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=None, help="Rows per batch for both models; preprocessing (sentence splitting and MiniLM embedding for FusionNN, tokenisation for DeBERTa) is timed per batch. Default: legacy behaviour (FusionNN embeds all rows at once, DeBERTa uses batches of 8).")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_test_texts(n: int) -> list[str]:
    """Load first n rows of unpaired test set texts."""
    frame, _ = data.load_test(unpaired=True)
    frame = frame.head(n).reset_index(drop=True)
    texts = data.model_text(frame).tolist()
    return texts


def count_params(module: torch.nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


def run_fusion_latency(texts: list[str], device: torch.device, batch_size: int | None = None) -> dict:
    """Run FusionNN end-to-end latency measurement."""
    # Fusion-only imports (avoid loading sentence_transformers/fusion modules for DeBERTa)
    from . import embed, final
    from .bipia import _build_dev_scaler_tfidf, _load_fusion_model
    from sentence_transformers import SentenceTransformer

    # Build scaler and tfidf (fitting time excluded from timing)
    scaler, tfidf = _build_dev_scaler_tfidf()

    # Load frozen FusionNN model
    model_path = Path("runs/final/fusion_P4k1/model.pt")
    fusion_model = _load_fusion_model(model_path, device)

    # Load MiniLM encoder
    encoder = SentenceTransformer(embed.MODEL_NAME, device=str(device)).eval()

    # Parameter counts
    fusion_trainable, fusion_total = count_params(fusion_model)

    # Count MiniLM encoder parameters
    minilm_trainable, minilm_total = count_params(encoder)

    # Warm-up: first 16 rows - run FULL pipeline
    warm_n = min(16, len(texts))
    if warm_n > 0:
        warm_texts = texts[:warm_n]
        with torch.no_grad():
            warm_sentences = final.embed_texts(encoder, warm_texts)
            _ = final.score(
                {"kind": "fusion", "model": fusion_model},
                scaler,
                tfidf,
                warm_sentences,
                np.array(warm_texts),
                device,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Reset peak memory stats
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_rows = len(texts)
    batch_ms: list[float] = []

    if batch_size is None:
        # (a) Embed texts: sentence splitting + MiniLM embedding
        if device.type == "cuda":
            torch.cuda.synchronize()
        embed_start = time.perf_counter()
        with torch.no_grad():
            sentence_rows = final.embed_texts(encoder, texts)
        if device.type == "cuda":
            torch.cuda.synchronize()
        embed_end = time.perf_counter()
        embed_seconds = embed_end - embed_start

        # (b) Score: structural features, TF-IDF, and FusionNN forward pass
        if device.type == "cuda":
            torch.cuda.synchronize()
        score_start = time.perf_counter()
        with torch.no_grad():
            _ = final.score(
                {"kind": "fusion", "model": fusion_model},
                scaler,
                tfidf,
                sentence_rows,
                np.array(texts),
                device,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        score_end = time.perf_counter()
        score_seconds = score_end - score_start
    else:
        # Matched batches: sentence splitting and MiniLM embedding are inside the
        # timed region, one timed region per chunk of batch_size rows.
        embed_seconds = 0.0
        score_seconds = 0.0
        for i in range(0, n_rows, batch_size):
            chunk = texts[i:i + batch_size]
            if device.type == "cuda":
                torch.cuda.synchronize()
            chunk_start = time.perf_counter()
            with torch.no_grad():
                sentence_rows = final.embed_texts(encoder, chunk)
            if device.type == "cuda":
                torch.cuda.synchronize()
            chunk_embed_end = time.perf_counter()
            with torch.no_grad():
                _ = final.score(
                    {"kind": "fusion", "model": fusion_model},
                    scaler,
                    tfidf,
                    sentence_rows,
                    np.array(chunk),
                    device,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            chunk_end = time.perf_counter()
            embed_seconds += chunk_embed_end - chunk_start
            score_seconds += chunk_end - chunk_embed_end
            batch_ms.append((chunk_end - chunk_start) * 1000)

    total_seconds = embed_seconds + score_seconds
    ms_per_row = (total_seconds * 1000) / n_rows
    rows_per_sec = n_rows / total_seconds

    peak_gpu_mem_mb = None
    if device.type == "cuda":
        peak_gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # Process peak RSS
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = usage.ru_maxrss / 1024  # Linux returns KB, macOS returns bytes

    result = {
        "total_seconds": total_seconds,
        "ms_per_row": ms_per_row,
        "rows_per_second": rows_per_sec,
        "peak_gpu_memory_mb": peak_gpu_mem_mb,
        "peak_rss_mb": peak_rss_mb,
        "breakdown_ms_per_row": {
            "embed": (embed_seconds * 1000) / n_rows,
            "features_and_head": (score_seconds * 1000) / n_rows,
        },
        "params": {
            "fusion_trainable": fusion_trainable,
            "fusion_total": fusion_total,
            "minilm_trainable": minilm_trainable,
            "minilm_total": minilm_total,
        },
    }
    if batch_size is not None:
        spans = np.asarray(batch_ms, dtype=float)
        result["batch_size"] = batch_size
        result["ms_per_batch_median"] = float(np.median(spans))
        result["ms_per_batch_p95"] = float(np.percentile(spans, 95))
    return result


def run_deberta_latency(texts: list[str], device: torch.device, batch_size: int | None = None) -> dict:
    """Run DeBERTa latency measurement."""
    # Lazy import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = "microsoft/deberta-v3-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    deberta = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, torch_dtype=torch.float32
    ).to(device).eval()

    # Parameter counts
    deberta_trainable, deberta_total = count_params(deberta)

    reported_batch_size = batch_size
    batch_size = 8 if batch_size is None else batch_size
    n_rows = len(texts)
    batch_ms: list[float] = []

    # Warm-up: first 16 rows - run FULL pipeline (tokenize + forward)
    warm_n = min(16, n_rows)
    if warm_n > 0:
        with torch.no_grad():
            for i in range(0, warm_n, batch_size):
                end_i = min(i + batch_size, warm_n)
                batch_texts = texts[i:end_i]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                _ = deberta(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Reset peak memory stats
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Timed run - end-to-end (tokenize + forward per batch)
    tokenize_total = 0.0
    forward_total = 0.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    overall_start = time.perf_counter()

    with torch.no_grad():
        for i in range(0, n_rows, batch_size):
            end_i = min(i + batch_size, n_rows)
            batch_texts = texts[i:end_i]

            # Tokenize
            if device.type == "cuda":
                torch.cuda.synchronize()
            tok_start = time.perf_counter()
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tok_end = time.perf_counter()
            tokenize_total += tok_end - tok_start

            # Forward pass
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_start = time.perf_counter()
            _ = deberta(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_end = time.perf_counter()
            forward_total += fwd_end - fwd_start
            batch_ms.append((fwd_end - tok_start) * 1000)

    if device.type == "cuda":
        torch.cuda.synchronize()
    overall_end = time.perf_counter()

    total_seconds = overall_end - overall_start
    ms_per_row = (total_seconds * 1000) / n_rows
    rows_per_sec = n_rows / total_seconds

    peak_gpu_mem_mb = None
    if device.type == "cuda":
        peak_gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # Process peak RSS
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = usage.ru_maxrss / 1024

    return {
        "total_seconds": total_seconds,
        "ms_per_row": ms_per_row,
        "rows_per_second": rows_per_sec,
        "peak_gpu_memory_mb": peak_gpu_mem_mb,
        "peak_rss_mb": peak_rss_mb,
        "breakdown_ms_per_row": {
            "tokenize": (tokenize_total * 1000) / n_rows,
            "forward": (forward_total * 1000) / n_rows,
        },
        "ms_per_batch_median": float(np.median(np.asarray(batch_ms, dtype=float))),
        "ms_per_batch_p95": float(np.percentile(np.asarray(batch_ms, dtype=float), 95)),
        "batch_size": reported_batch_size,
        "params": {
            "deberta_trainable": deberta_trainable,
            "deberta_total": deberta_total,
        },
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    # Load test texts
    texts = load_test_texts(args.n)
    actual_n = len(texts)

    # Run latency measurement
    if args.model == "fusion":
        measurements = run_fusion_latency(texts, device, args.batch_size)
    else:
        measurements = run_deberta_latency(texts, device, args.batch_size)

    # Build output JSON
    gpu_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device)

    output = {
        "model": args.model,
        "device": args.device,
        "n": actual_n,
        "batch_size": args.batch_size,
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "measurements": measurements,
    }

    # Create output directory and write JSON
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Print JSON
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()