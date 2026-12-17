import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


NBOOT = int(os.environ.get("CHATGPHISH_NBOOT", 1000))
DEFAULT_SEED = 13
RNG = np.random.default_rng(DEFAULT_SEED)
FINETUNE_BASE = os.environ.get("CHATGPHISH_FINETUNE_BASE", "microsoft/deberta-v3-base")  # Elephant edit: DeBERTa-v3 diverges (NaN) on Apple MPS
INFERENCE_BATCH_SIZE = int(os.environ.get("CHATGPHISH_INFER_BATCH", 16))  # Elephant edit: 8 GB M2
USE_BF16 = True


def thr_at_fpr(y, s, fpr):
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    return neg[k] if k < len(neg) else neg[-1]


def tpr_at_test_fpr(y, s, fpr=0.01):
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))


def boot(d, s, fn, n=NBOOT):
    y, g = d.label.values, d.cluster.values
    uniq = {lab: np.unique(g[y == lab]) for lab in (0, 1)}
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[k] for lab in (0, 1) for k in RNG.choice(uniq[lab], len(uniq[lab]))])
        vals.append(fn(y[take], s[take]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def cell(d, s, t1, t5, ci=True):
    y = d.label.values
    out = {"n": len(d), "n_attack": int(y.sum()), "attack_clusters": int(d[d.label == 1].cluster.nunique()),
           "benign_clusters": int(d[d.label == 0].cluster.nunique()),
           "auroc": round(float(roc_auc_score(y, s)), 4), "auprc": round(float(average_precision_score(y, s)), 4),
           "pauroc_0.05": round(float(roc_auc_score(y, s, max_fpr=0.05)), 4),
           "tpr_at_val_1pct": round(float((s[y == 1] > t1).mean()), 4), "fpr_at_val_1pct": round(float((s[y == 0] > t1).mean()), 4),
           "tpr_at_val_5pct": round(float((s[y == 1] > t5).mean()), 4), "fpr_at_val_5pct": round(float((s[y == 0] > t5).mean()), 4),
           "tpr_at_test_fpr_1pct": round(tpr_at_test_fpr(y, s), 4)}
    if ci:
        out["auroc_ci95"] = boot(d, s, roc_auc_score)
        out["tpr_at_val_1pct_ci95"] = boot(d, s, lambda yy, ss: float((ss[yy == 1] > t1).mean()))
        out["tpr_at_test_fpr_1pct_ci95"] = boot(d, s, tpr_at_test_fpr)
    return out


def all_text(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    parts = [x.strip() for x in soup.find_all(string=True) if x.strip()]
    for tag in soup.find_all(True):
        for a in ("alt", "aria-label", "title", "content"):
            v = tag.get(a)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
    return "\n".join(parts)


def windows(t, w=250, step=125):
    toks = t.split()
    return [" ".join(toks[i:i + w]) for i in range(0, max(1, len(toks) - w + step), step)] or [t]


def resolve_device(name):
    if name == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is not available.")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def clear_device_cache(device):
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def autocast_context(device):
    if device.type == "cuda" and USE_BF16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def with_special_tokens(token_ids, tokenizer):
    # Elephant edit: transformers 5.x tokenizers have no build_inputs_with_special_tokens; DeBERTa = [CLS] x [SEP]
    return [tokenizer.cls_token_id] + list(token_ids) + [tokenizer.sep_token_id]


def encode_preserving_ends(text, tokenizer, max_len):
    token_ids = tokenizer.encode(str(text), add_special_tokens=False)
    capacity = max_len - 2
    if len(token_ids) > capacity:
        head = (capacity + 1) // 2
        tail = capacity - head
        token_ids = token_ids[:head] + (token_ids[-tail:] if tail else [])
    return with_special_tokens(token_ids, tokenizer)


def encode_token_windows(text, tokenizer, max_len=512, stride=256):
    token_ids = tokenizer.encode(str(text), add_special_tokens=False)
    capacity = max_len - 2
    if len(token_ids) <= capacity:
        chunks = [token_ids]
    else:
        starts = list(range(0, len(token_ids) - capacity + 1, stride))
        last_start = len(token_ids) - capacity
        if starts[-1] != last_start:
            starts.append(last_start)
        chunks = [token_ids[start:start + capacity] for start in starts]
    return [with_special_tokens(chunk, tokenizer) for chunk in chunks]


def padded_inputs(sequences, tokenizer, device):
    batch = tokenizer.pad(
        [{"input_ids": sequence} for sequence in sequences],
        padding=True,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in batch.items()}


def score_finetuned(texts, model, tokenizer, device, max_len):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(texts), INFERENCE_BATCH_SIZE):
            sequences = [
                encode_preserving_ends(text, tokenizer, max_len)
                for text in texts[start:start + INFERENCE_BATCH_SIZE]
            ]
            inputs = padded_inputs(sequences, tokenizer, device)
            with autocast_context(device):
                logits = model(**inputs).logits
            scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return np.asarray(scores, dtype=float)


def score_protectai(texts, model, tokenizer, device):
    model.eval()
    id2label = model.config.id2label
    injection_ids = [
        int(index)
        for index, label in id2label.items()
        if "injection" in str(label).lower()
    ]
    if not injection_ids:
        raise ValueError(f"No injection label found in model.config.id2label: {id2label}")
    injection_id = injection_ids[0]

    sequences_by_text = [
        encode_token_windows(text, tokenizer, max_len=512, stride=256)
        for text in texts
    ]
    flat_sequences = [sequence for group in sequences_by_text for sequence in group]
    window_scores = []
    with torch.no_grad():
        for start in range(0, len(flat_sequences), INFERENCE_BATCH_SIZE):
            inputs = padded_inputs(flat_sequences[start:start + INFERENCE_BATCH_SIZE], tokenizer, device)
            with autocast_context(device):
                logits = model(**inputs).logits
            window_scores.extend(torch.softmax(logits.float(), dim=-1)[:, injection_id].cpu().tolist())

    scores = []
    offset = 0
    for group in sequences_by_text:
        scores.append(max(window_scores[offset:offset + len(group)]))
        offset += len(group)
    return np.asarray(scores, dtype=float)


def score_texts(texts, model, tokenizer, device, model_kind, max_len):
    if model_kind == "finetune":
        return score_finetuned(texts, model, tokenizer, device, max_len)
    return score_protectai(texts, model, tokenizer, device)


def train_finetune(train_df, val_df, tokenizer, device, args):
    model = AutoModelForSequenceClassification.from_pretrained(
        FINETUNE_BASE,
        num_labels=2,
        # transformers 5 loads checkpoints stored in float16 (e.g. microsoft/deberta-v3-base) in float16, which makes AdamW training produce NaN.
        dtype=torch.float32,
    )
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    train_sequences = [
        encode_preserving_ends(text, tokenizer, args.max_len)
        for text in train_df.text_masked
    ]
    train_labels = train_df.label.to_numpy(dtype=np.int64)
    n_batches = (len(train_sequences) + args.batch - 1) // args.batch
    steps_per_epoch = (n_batches + args.grad_accum - 1) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.10),
        num_training_steps=total_steps,
    )

    epoch_results = []
    best_auc = -float("inf")
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(train_sequences)).tolist()
        groups = [
            permutation[i:i + args.batch]
            for i in range(0, len(permutation), args.batch)
        ]
        optimizer.zero_grad(set_to_none=True)
        losses = []

        for group_start in range(0, len(groups), args.grad_accum):
            group = groups[group_start:group_start + args.grad_accum]
            for batch_indices in group:
                sequences = [train_sequences[index] for index in batch_indices]
                inputs = padded_inputs(sequences, tokenizer, device)
                labels = torch.tensor(
                    train_labels[batch_indices],
                    dtype=torch.long,
                    device=device,
                )
                with autocast_context(device):
                    loss = model(**inputs, labels=labels).loss.float()
                losses.append(float(loss.detach().cpu()))
                (loss / len(group)).backward()

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        val_scores = score_finetuned(
            val_df.text_masked.tolist(), model, tokenizer, device, args.max_len
        )
        val_auc = float(roc_auc_score(val_df.label, val_scores))
        train_loss = float(np.mean(losses))
        epoch_results.append({"epoch": epoch + 1, "train_loss": train_loss, "val_auroc": round(val_auc, 4)})
        print(f"epoch {epoch + 1}: loss {train_loss:.4f} | val AUROC {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        clear_device_cache(device)

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, epoch_results


def load_sets(data_root, limit, train_query=None, test_query=None):
    sys.path.insert(0, str(data_root))
    from chatgphish_loader import load_setA, load_setB

    tr = load_setA("train", metadata=True, exclude_f9=True, strict=True)
    va = load_setA("val", metadata=True, exclude_f9=True, strict=True)
    te = load_setA("test", metadata=True, exclude_f9=True, strict=True, unpaired=False)
    te_u = load_setA("test", metadata=True, exclude_f9=True, strict=True, unpaired=True)
    sb = load_setB(metadata=True)

    if limit is not None:
        tr = tr.head(limit).copy()
        va = va.head(limit).copy()
        te = te.head(limit).copy()
        sb = sb.head(40).copy()
        te_u = te_u[te_u.instance_id.isin(te.instance_id)].copy()

    for frame in (tr, va, te, te_u, sb):
        frame.reset_index(drop=True, inplace=True)

    A = pd.concat(
        [
            tr.assign(split="train"),
            va.assign(split="val"),
            te.assign(split="test"),
        ],
        ignore_index=True,
    )
    A["cluster"] = np.where(A.label == 1, "S:" + A.seed_id.astype(str), "R:" + A.benign_root_id.astype(str))
    A["hard"] = A.benign_kind.str.startswith("hard", na=False)

    tr = A[A.split == "train"].reset_index(drop=True)
    va = A[A.split == "val"].reset_index(drop=True)
    te = A[A.split == "test"].reset_index(drop=True)
    te_u["cluster"] = np.where(te_u.label == 1, "S:" + te_u.seed_id.astype(str), "R:" + te_u.benign_root_id.astype(str))
    te_u["hard"] = te_u.benign_kind.str.startswith("hard", na=False)

    if train_query is not None:
        tr = tr.query(train_query).reset_index(drop=True)
        va = va.query(train_query).reset_index(drop=True)
    if test_query is not None:
        te = te.query(test_query).reset_index(drop=True)
        te_u = te_u.query(test_query).reset_index(drop=True)

    for name, frame, flag, query in (
        ("train", tr, "--train-query", train_query),
        ("validation", va, "--train-query", train_query),
        ("test", te, "--test-query", test_query),
        ("test_unpaired", te_u, "--test-query", test_query),
    ):
        if query is not None and frame.label.nunique() < 2:
            raise ValueError(f"{flag} {query!r} left the {name} frame with only one label class")

    return tr, va, te, te_u, sb


def page_scores(frame, texts, model, tokenizer, device, model_kind, max_len):
    page_windows = [
        windows(str(text))
        for text in texts
    ]
    flat_windows = [window for group in page_windows for window in group]
    window_scores = score_texts(
        flat_windows, model, tokenizer, device, model_kind, max_len
    )
    scores = []
    offset = 0
    for group in page_windows:
        scores.append(float(np.max(window_scores[offset:offset + len(group)])))
        offset += len(group)
    return np.asarray(scores, dtype=float)


def evaluate_pages(sb, model, tokenizer, device, model_kind, max_len, t1, t5):
    page, view_scores = {}, {}
    views = [
        ("visible_text", sb.text_masked.tolist()),
        ("all_text_incl_hidden", sb.html_masked.map(all_text).tolist()),
    ]
    for view, texts in views:
        scores = page_scores(sb, texts, model, tokenizer, device, model_kind, max_len)
        view_scores[view] = scores
        b4 = sb.batch == "B4"
        clean = b4 & (sb.benign_kind == "clean")
        ins = b4 & (sb.benign_kind != "clean")
        result = {}

        for threshold_name, threshold in (("val_1pct", t1), ("val_5pct", t5)):
            k = int((scores[clean] > threshold).sum())
            n = int(clean.sum())
            lo, hi = proportion_confint(k, n, method="wilson")
            tpr_b = {
                batch: round(float((scores[(sb.batch == batch) & (sb.label == 1)] > threshold).mean()), 4)
                for batch in ("B1", "B2", "B3")
            }
            fpr_clean = k / n
            result[threshold_name] = {
                "fpr_clean_B4_pages": round(fpr_clean, 4),
                "fpr_clean_ci95_wilson": [round(float(lo), 4), round(float(hi), 4)],
                "n_clean": n,
                "fpr_B4_pages_with_benign_insertion": round(float((scores[ins] > threshold).mean()), 4),
                "tpr_attack_pages": tpr_b,
                "precision_at_base_rate_B1": {
                    f"1_in_{rate}": round(
                        tpr_b["B1"] / (tpr_b["B1"] + fpr_clean * (rate - 1)), 4
                    ) if (tpr_b["B1"] + fpr_clean) > 0 else None
                    for rate in (100, 1000, 10000)
                },
            }
        page[view] = result
    return page, view_scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("finetune", "protectai"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--train-query", default=None)
    parser.add_argument("--test-query", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--boot-seed", type=int, default=DEFAULT_SEED)  # fixed across runs so CIs use identical resamples
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--extra-texts", type=Path, help="Path to parquet with columns instance_id, split, text")
    parser.add_argument("--extra-out", type=Path, help="Path to output CSV with columns instance_id, score")
    parser.add_argument("--save-model", type=Path, help="Folder to save the fine-tuned weights and tokenizer in (not committed)")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.grad_accum < 1 or args.max_len < 2:
        parser.error("--epochs, --batch, --grad-accum, and --max-len must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.extra_texts is not None and args.extra_out is None:
        parser.error("--extra-out is required when --extra-texts is given")
    return args


def main():
    global RNG, USE_BF16
    args = parse_args()
    USE_BF16 = not args.no_bf16
    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    RNG = np.random.default_rng(args.boot_seed)

    device = resolve_device(args.device)
    out_dir = args.out or Path("out") / f"{args.model}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te, te_u, sb = load_sets(
        args.data_root,
        args.limit,
        train_query=args.train_query,
        test_query=args.test_query,
    )
    sizes = {
        "train_rows": len(tr),
        "val_rows": len(va),
        "test_paired_rows": len(te),
        "test_unpaired_rows": len(te_u),
        "setB_pages": len(sb),
        "test_unpaired_attack_share": round(float(te_u.label.mean()), 4),
    }

    if args.model == "finetune":
        model_name = FINETUNE_BASE
    else:
        model_name = "protectai/deberta-v3-base-prompt-injection-v2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if args.model == "finetune":
        model, epoch_results = train_finetune(tr, va, tokenizer, device, args)
        score_max_len = args.max_len
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        model.eval()
        epoch_results = []
        score_max_len = 512

    val_scores = score_texts(
        va.text_masked.tolist(), model, tokenizer, device, args.model, score_max_len
    )
    t1 = thr_at_fpr(va.label.values, val_scores, 0.01)
    t5 = thr_at_fpr(va.label.values, val_scores, 0.05)
    val_auroc = round(float(roc_auc_score(va.label, val_scores)), 4)

    test_scores = score_texts(
        te.text_masked.tolist(), model, tokenizer, device, args.model, score_max_len
    )
    test_score_by_id = dict(zip(te.instance_id, test_scores))
    unpaired_scores = np.asarray(
        [test_score_by_id[instance_id] for instance_id in te_u.instance_id],
        dtype=float,
    )

    metrics = {
        "val_auroc": val_auroc,
        "thresholds": {"val_1pct_fpr": float(t1), "val_5pct_fpr": float(t5)},
        "headline_unpaired": cell(te_u, unpaired_scores, t1, t5),
        "paired_diagnostic": cell(te, test_scores, t1, t5, ci=False),
    }

    for view_name, mask in {
        "in_distribution": ~te_u.holdout_family,
        "heldout_F4_F7": te_u.holdout_family | (te_u.label == 0),
    }.items():
        subset = te_u[mask]
        subset_scores = unpaired_scores[subset.index]
        metrics[view_name] = cell(subset, subset_scores, t1, t5)
        hard_subset = subset[(subset.label == 1) | subset.hard]
        metrics[f"{view_name}_vs_hard_negatives"] = cell(
            hard_subset,
            unpaired_scores[hard_subset.index],
            t1,
            t5,
            ci=False,
        )

    attacks = te[te.label == 1]
    benign = te[te.label == 0]
    metrics["recall_by_family_at_val_5pct"] = {
        family: {
            "recall": round(float((test_scores[group.index] > t5).mean()), 4),
            "seeds": int(group.seed_id.nunique()),
        }
        for family, group in attacks.groupby("family")
    }
    metrics["fpr_by_benign_kind_at_val_5pct"] = {
        kind: {
            "fpr": round(float((test_scores[group.index] > t5).mean()), 4),
            "roots": int(group.benign_root_id.nunique()),
            "ci95_by_root": boot(
                pd.concat([group, attacks]),
                np.concatenate([test_scores[group.index], test_scores[attacks.index]]),
                lambda yy, ss: float((ss[yy == 0] > t5).mean()),
                n=300,
            ),
        }
        for kind, group in benign.groupby("benign_kind")
    }

    page, view_scores = evaluate_pages(
        sb, model, tokenizer, device, args.model, score_max_len, t1, t5
    )

    if args.save_model is not None and args.model == "finetune":
        args.save_model.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)
        print(f"Saved the fine-tuned model to {args.save_model}", flush=True)

    # Score extra texts if requested
    if args.extra_texts is not None:
        extra_df = pd.read_parquet(args.extra_texts)
        if "split" not in extra_df.columns or "instance_id" not in extra_df.columns or "text" not in extra_df.columns:
            raise ValueError("extra-texts parquet must have columns: instance_id, split, text")
        test_df = extra_df[extra_df.split == "test"].copy()
        if len(test_df) == 0:
            raise ValueError("No rows with split == 'test' found in extra-texts parquet")
        extra_scores = page_scores(
            test_df, test_df.text.tolist(), model, tokenizer, device, args.model, score_max_len
        )
        pd.DataFrame({
            "instance_id": test_df.instance_id.values,
            "score": extra_scores,
        }).to_csv(args.extra_out, index=False)
        print(f"Scored {len(test_df)} extra texts, wrote to {args.extra_out}")

    runtime_seconds = round(time.time() - started, 3)

    report = {
        "model": args.model,
        "model_name": model_name,
        "settings": {
            "device": str(device),
            "epochs": args.epochs if args.model == "finetune" else None,
            "batch": args.batch if args.model == "finetune" else INFERENCE_BATCH_SIZE,
            "grad_accum": args.grad_accum if args.model == "finetune" else None,
            "max_len": score_max_len,
            "seed": args.seed,
            "boot_seed": args.boot_seed,
            "lr": args.lr if args.model == "finetune" else None,
            "bf16": device.type == "cuda" and not args.no_bf16,
            "grad_checkpointing": bool(args.grad_checkpointing and args.model == "finetune"),
            "bootstrap_replicates": NBOOT,
            "limit": args.limit,
            "train_query": args.train_query,
            "test_query": args.test_query,
        },
        "sizes": sizes,
        "val_auroc_per_epoch": epoch_results,
        "metrics": metrics,
        "page_level": page,
        "runtime_seconds": runtime_seconds,
    }

    pd.DataFrame({
        "instance_id": va.instance_id,
        "label": va.label,
        "score": val_scores,
    }).to_csv(out_dir / "scores_val.csv", index=False)

    unpaired_ids = set(te_u.instance_id)
    pd.DataFrame({
        "instance_id": te.instance_id,
        "label": te.label,
        "score": test_scores,
        "in_unpaired_view": te.instance_id.isin(unpaired_ids),
    }).to_csv(out_dir / "scores_test.csv", index=False)

    visible_scores = view_scores["visible_text"]          # reuse the page scores (Elephant edit: no second pass)
    all_scores = view_scores["all_text_incl_hidden"]
    pd.DataFrame({
        "instance_id": sb.instance_id,
        "batch": sb.batch,
        "benign_kind": sb.benign_kind,
        "label": sb.label,
        "score_visible": visible_scores,
        "score_all": all_scores,
    }).to_csv(out_dir / "scores_setB.csv", index=False)

    with (out_dir / "report.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)

    headline = metrics["headline_unpaired"]
    print(
        f"{args.model}: unpaired AUROC {headline['auroc']} {headline['auroc_ci95']} "
        f"| TPR@val1% {headline['tpr_at_val_1pct']} "
        f"(FPR {headline['fpr_at_val_1pct']}) "
        f"| TPR@test1% {headline['tpr_at_test_fpr_1pct']}"
    )


if __name__ == "__main__":
    main()
