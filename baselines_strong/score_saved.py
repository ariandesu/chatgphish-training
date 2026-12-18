"""Score texts with a saved fine-tuned encoder (used by the A20 evasion test).

Run in the encoder environment (``~/venv26``) from the repository root:
``python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input X.parquet --out Y.csv``

The input parquet needs ``instance_id`` and ``text``. Scoring uses
``strong_baselines.score_finetuned`` with ``max_len=512``, the same encoding
as training and evaluation. Output: ``instance_id, score``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strong_baselines  # noqa: E402
from strong_baselines import score_finetuned  # noqa: E402


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = {"instance_id", "text"} - set(frame.columns)
    if missing:
        raise KeyError(f"{path}: missing columns {sorted(missing)}")
    if frame["instance_id"].astype(str).duplicated().any():
        raise ValueError(f"{path}: duplicate instance_id values")
    if frame["text"].isna().any():
        raise ValueError(f"{path}: missing text values")
    return frame


def score_to_csv(frame, out: Path, order_seed, model, tokenizer, device) -> None:
    texts = frame["text"].astype(str).tolist()
    order = (np.random.default_rng(order_seed).permutation(len(texts))
             if order_seed is not None else np.arange(len(texts)))
    permuted = score_finetuned([texts[i] for i in order], model, tokenizer, device, 512)
    if len(permuted) != len(frame):
        raise ValueError("scorer returned a different number of scores")
    scores = np.empty(len(texts), dtype=float)
    scores[order] = permuted
    print(f"[score_saved] precision={'fp32' if not strong_baselines.USE_BF16 else 'bf16 autocast'} "
          f"batch={strong_baselines.INFERENCE_BATCH_SIZE} order_seed={order_seed}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": frame["instance_id"].astype(str), "score": scores}).to_csv(
        out, index=False)
    print(f"[score_saved] {len(frame)} rows -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--job", nargs=3, action="append", metavar=("INPUT", "OUT", "ORDER_SEED"),
                        help="repeatable, instead of --input/--out: several sets with one model load; "
                             "ORDER_SEED is an integer or 'none' (A22)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp32", action="store_true",
                        help="switch off bf16 autocast so inference runs in fp32 (A22)")
    parser.add_argument("--order-seed", type=int, default=None,
                        help="score the rows in a fixed random order, written back in input order (A22)")
    args = parser.parse_args()
    if args.job:
        if args.input or args.out or args.order_seed is not None:
            parser.error("--job cannot be combined with --input, --out or --order-seed")
        jobs = [(Path(a), Path(b), None if c == "none" else int(c)) for a, b, c in args.job]
    elif args.input and args.out:
        jobs = [(args.input, args.out, args.order_seed)]
    else:
        parser.error("give --input and --out, or one or more --job")
    if args.fp32:
        strong_baselines.USE_BF16 = False

    if not (args.model_dir / "config.json").is_file():
        raise FileNotFoundError(f"no saved model in {args.model_dir}")
    frames = [load_frame(path) for path, _, _ in jobs]

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    for frame, (_, out, order_seed) in zip(frames, jobs):
        score_to_csv(frame, out, order_seed, model, tokenizer, device)


if __name__ == "__main__":
    main()
