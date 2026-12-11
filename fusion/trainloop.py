"""Training loop and inference helper for the three-view FusionNN.

``train_fusion`` seeds every RNG, optimises ``FusionNN(384, 30, 1000,
**model_kwargs)`` with AdamW and records validation probabilities and AUROC
after every epoch. ``extra_tr`` optionally supplies per-row ``sent_targets``,
``family`` labels and ``pair`` partner indices; twin rows stay in one batch so
the pair margin only sees in-batch partners. No CLI.
"""
from __future__ import annotations

import contextlib
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .model import FusionNN, collate, losses

BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 2e-4


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and every CUDA device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _amp(device: torch.device):
    """bf16 autocast on CUDA, a no-op elsewhere."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _rows(sentences, structural, lexical, labels=None, extra=None):
    rows = []
    for index in range(len(sentences)):
        row = {
            "sem_sentences": np.asarray(sentences[index], dtype=np.float32),
            "structural": np.asarray(structural[index], dtype=np.float32),
            "lexical": np.asarray(lexical[index], dtype=np.float32),
            "label": 0.0 if labels is None else float(labels[index]),
        }
        if extra is not None:
            if "sent_targets" in extra:
                row["sent_targets"] = np.asarray(
                    extra["sent_targets"][index], dtype=np.float32
                )
            if "family" in extra:
                row["family"] = int(extra["family"][index])
        rows.append(row)
    return rows


def _bundles(count: int, partners) -> list[list[int]]:
    """Group rows connected by pair edges so twins share a batch."""
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in range(count):
        partner = int(partners[row])
        if 0 <= partner < count and partner != row:
            left, right = find(row), find(partner)
            if left != right:
                parent[right] = left

    groups: dict[int, list[int]] = {}
    for row in range(count):
        groups.setdefault(find(row), []).append(row)
    return list(groups.values())


def _batches(count, partners, batch_size, generator):
    if partners is None:
        order = torch.randperm(count, generator=generator).tolist()
        return [
            order[start:start + batch_size]
            for start in range(0, count, batch_size)
        ]
    bundles = _bundles(count, partners)
    order = torch.randperm(len(bundles), generator=generator).tolist()
    batches: list[list[int]] = []
    current: list[int] = []
    for position in order:
        bundle = bundles[position]
        if current and len(current) + len(bundle) > batch_size:
            batches.append(current)
            current = []
        current.extend(bundle)
        if len(current) >= batch_size:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def _pair_batch(indices, partners, labels):
    position = {int(row): slot for slot, row in enumerate(indices)}
    left: list[int] = []
    right: list[int] = []
    for row in indices:
        partner = int(partners[row])
        if partner < 0 or partner == row or partner not in position:
            continue
        if int(partners[partner]) == row and row > partner:
            continue
        first, second = row, partner
        if labels is not None and float(labels[second]) > float(labels[first]):
            first, second = second, first
        left.append(position[first])
        right.append(position[second])
    return (
        torch.tensor(left, dtype=torch.long),
        torch.tensor(right, dtype=torch.long),
    )


def _auroc(labels, probabilities) -> float:
    truth = np.asarray(labels, dtype=np.int64)
    if truth.size == 0 or np.unique(truth).size < 2:
        return float("nan")
    return float(roc_auc_score(truth, probabilities))


def predict(model, sent, structural, lexical, device, batch_size=EVAL_BATCH_SIZE):
    """Return phishing probabilities for a split in eval mode.

    Inference runs in fp32 (no autocast); probabilities are computed from
    logits in float64 via sigmoid so confident scores do not round to 1.0
    (bf16 rounding made many scores exactly 1.0).
    """
    target = torch.device(device)
    rows = _rows(sent, structural, lexical)
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = collate(rows[start:start + batch_size])
            batch = {key: value.to(target) for key, value in batch.items()}
            out = model(
                batch["sem_sentences"],
                batch["sem_mask"],
                batch["structural"],
                batch["lexical"],
            )
            pieces.append(torch.sigmoid(out["logit"].double()).cpu().numpy())
    if not pieces:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(pieces)


def train_fusion(
    sent_tr,
    str_tr,
    lex_tr,
    y_tr,
    sent_va,
    str_va,
    lex_va,
    y_va,
    model_kwargs,
    loss_cfg,
    epochs,
    seed,
    device,
    extra_tr=None,
):
    """Train FusionNN and return per-epoch validation probs, AUROC and loss."""
    _seed_everything(seed)
    target = torch.device(device)
    model = FusionNN(384, 30, 1000, **model_kwargs).to(target)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(seed)
    partners = None if extra_tr is None else extra_tr.get("pair")
    train_rows = _rows(sent_tr, str_tr, lex_tr, y_tr, extra_tr)

    history = {
        "per_epoch_val_probs": [],
        "per_epoch_val_auroc": [],
        "per_epoch_train_loss": [],
    }
    for _ in range(int(epochs)):
        model.train()
        running = 0.0
        seen = 0
        for indices in _batches(len(train_rows), partners, BATCH_SIZE, generator):
            batch = collate([train_rows[row] for row in indices])
            if partners is not None:
                batch["pair_a"], batch["pair_b"] = _pair_batch(
                    indices, partners, y_tr
                )
            batch = {key: value.to(target) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with _amp(target):
                out = model(
                    batch["sem_sentences"],
                    batch["sem_mask"],
                    batch["structural"],
                    batch["lexical"],
                )
            out = {key: value.float() for key, value in out.items()}
            total, _ = losses(out, batch, loss_cfg)
            total.backward()
            optimizer.step()
            running += float(total.detach()) * len(indices)
            seen += len(indices)
        history["per_epoch_train_loss"].append(running / max(seen, 1))
        probabilities = predict(model, sent_va, str_va, lex_va, target)
        history["per_epoch_val_probs"].append(probabilities)
        history["per_epoch_val_auroc"].append(_auroc(y_va, probabilities))
    return history
