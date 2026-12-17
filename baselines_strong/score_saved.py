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

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strong_baselines import score_finetuned  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not (args.model_dir / "config.json").is_file():
        raise FileNotFoundError(f"no saved model in {args.model_dir}")
    frame = pd.read_parquet(args.input)
    missing = {"instance_id", "text"} - set(frame.columns)
    if missing:
        raise KeyError(f"{args.input}: missing columns {sorted(missing)}")
    if frame["instance_id"].astype(str).duplicated().any():
        raise ValueError(f"{args.input}: duplicate instance_id values")
    if frame["text"].isna().any():
        raise ValueError(f"{args.input}: missing text values")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    scores = score_finetuned(frame["text"].astype(str).tolist(), model, tokenizer, device, 512)
    if len(scores) != len(frame):
        raise ValueError("scorer returned a different number of scores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": frame["instance_id"].astype(str), "score": scores}).to_csv(
        args.out, index=False)
    print(f"[score_saved] {len(frame)} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
