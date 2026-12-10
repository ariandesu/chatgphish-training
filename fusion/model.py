"""ChatGPhish-FusionNN: pooling, branches, fusion, heads and losses.

Implements Sections IV-B, IV-E and IV-F of the training plan and the
ablation switches of TABLE V. This module contains no training loop.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SEMANTIC_DIM = 384
STRUCTURAL_DIM = 30
LEXICAL_DIM = 1000
HIDDEN_DIM = 128
POOL_SCORE_HIDDEN = 128
SEMANTIC_DROPOUT = 0.25
STRUCTURAL_DROPOUT = 0.15
LEXICAL_DROPOUT = 0.25
POOLING_MODES = ("P1", "P2", "P3", "P4")
TOP_K_CHOICES = (1, 3)


class Pooling(nn.Module):
    """Sentence pooling P1-P4 over a padded ``[B, S, D]`` embedding batch.

    P1 averages the valid sentences, P2 takes their element-wise maximum,
    P3 concatenates the mean and the maximum, and P4 averages the top-k
    sentences ranked by the learned score ``a_i = w^T tanh(W e_i)``.

    Parameters
    ----------
    mode:
        One of ``"P1"``, ``"P2"``, ``"P3"`` or ``"P4"`` (case-insensitive).
    in_dim:
        Sentence-embedding width (384 for MiniLM).
    hidden_dim:
        Hidden width of the P4 score network.
    k:
        Number of sentences averaged by P4; must be 1 or 3.
    """

    def __init__(
        self,
        mode: str = "P1",
        in_dim: int = SEMANTIC_DIM,
        hidden_dim: int = POOL_SCORE_HIDDEN,
        k: int = 3,
    ) -> None:
        super().__init__()
        normalized = str(mode).upper()
        if normalized not in POOLING_MODES:
            raise ValueError(
                f"Unknown pooling mode {mode!r}; expected one of {POOLING_MODES}"
            )
        if in_dim < 1:
            raise ValueError("in_dim must be positive")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if k not in TOP_K_CHOICES:
            raise ValueError(f"k must be one of {TOP_K_CHOICES}")
        self.mode = normalized
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.k = k
        if self.mode == "P4":
            self.score_hidden = nn.Linear(in_dim, hidden_dim)
            self.score_out = nn.Linear(hidden_dim, 1, bias=False)
        else:
            self.score_hidden = None
            self.score_out = None

    @property
    def output_dim(self) -> int:
        """Width of the pooled semantic vector."""
        return 2 * self.in_dim if self.mode == "P3" else self.in_dim

    def forward(
        self,
        embeddings: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Pool a padded sentence batch.

        Parameters
        ----------
        embeddings:
            ``[B, S, in_dim]`` sentence embeddings; padded positions may be
            arbitrary because ``mask`` excludes them.
        mask:
            ``[B, S]`` boolean tensor, ``True`` for real sentences.

        Returns
        -------
        pooled:
            ``[B, output_dim]`` pooled semantic vector.
        scores:
            ``[B, S]`` P4 sentence scores with padded positions set to
            ``-inf``; ``None`` for P1-P3.
        """
        if embeddings.dim() != 3:
            raise ValueError("embeddings must have shape [B, S, D]")
        if embeddings.size(-1) != self.in_dim:
            raise ValueError(
                f"expected embedding width {self.in_dim}, got {embeddings.size(-1)}"
            )
        if mask.shape != embeddings.shape[:2]:
            raise ValueError("mask must have shape [B, S] matching embeddings")
        boolean_mask = mask.bool()
        if boolean_mask.size(1) == 0:
            raise ValueError("cannot pool an empty sentence dimension")
        if not bool(boolean_mask.any(dim=1).all()):
            raise ValueError("every row must contain at least one unmasked sentence")

        if self.mode == "P1":
            return self._mean(embeddings, boolean_mask), None
        if self.mode == "P2":
            return self._max(embeddings, boolean_mask), None
        if self.mode == "P3":
            mean = self._mean(embeddings, boolean_mask)
            maximum = self._max(embeddings, boolean_mask)
            return torch.cat([mean, maximum], dim=-1), None
        return self._top_k(embeddings, boolean_mask)

    @staticmethod
    def _mean(embeddings: Tensor, mask: Tensor) -> Tensor:
        weights = mask.unsqueeze(-1).to(embeddings.dtype)
        count = weights.sum(dim=1).clamp(min=1.0)
        return (embeddings * weights).sum(dim=1) / count

    @staticmethod
    def _max(embeddings: Tensor, mask: Tensor) -> Tensor:
        masked = embeddings.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        pooled = masked.amax(dim=1)
        return pooled.masked_fill(pooled == float("-inf"), 0.0)

    def _top_k(self, embeddings: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        assert self.score_hidden is not None and self.score_out is not None
        scores = self.score_out(torch.tanh(self.score_hidden(embeddings))).squeeze(-1)
        masked_scores = scores.masked_fill(~mask, float("-inf"))
        k = min(self.k, embeddings.size(1))
        top_indices = masked_scores.topk(k, dim=1).indices
        gather = top_indices.unsqueeze(-1).expand(-1, -1, embeddings.size(-1))
        selected = torch.gather(embeddings, 1, gather)
        selected_mask = torch.gather(mask, 1, top_indices)
        gates = torch.sigmoid(torch.gather(scores, 1, top_indices))
        weights = gates * selected_mask.to(embeddings.dtype)
        pooled = (selected * weights.unsqueeze(-1)).sum(dim=1)
        k_eff = selected_mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = pooled / k_eff.to(embeddings.dtype)
        return pooled, masked_scores


class Branch(nn.Module):
    """One view branch: Linear -> LayerNorm -> GELU -> Dropout.

    Parameters
    ----------
    in_dim:
        View-specific input width.
    out_dim:
        Branch output width; fixed at 128 by the specification.
    dropout:
        Branch dropout (0.25 semantic/lexical, 0.15 structural).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = HIDDEN_DIM,
        dropout: float = SEMANTIC_DROPOUT,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError("in_dim must be positive")
        if out_dim < 1:
            raise ValueError("out_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.layers = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Map ``[B, in_dim]`` inputs to ``[B, out_dim]``."""
        return self.layers(inputs)


class FusionNN(nn.Module):
    """Three-view FusionNN with attention fusion and optional heads.

    Parameters
    ----------
    sem_dim:
        Sentence-embedding width (384 for MiniLM); the pooling rule maps it
        to ``sem_dim`` or ``2 * sem_dim`` dimensions.
    str_dim:
        Structural view width (30).
    lex_dim:
        Lexical view width (1000).
    pooling:
        A :class:`Pooling` instance or a P1-P4 mode string.
    use_attention:
        If ``True``, fuse the three modality tokens with 4-head attention
        plus the residual projection (Section IV-E). If ``False``,
        concatenate the three branch outputs and project to 128
        (ablation row 6).
    modality_dropout:
        Per-view drop probability used only in training.
    heads:
        Number of attention heads; must divide 128.
    use_sent_head:
        Add ``Linear(384 -> 1)`` per-sentence logits (H-sent).
    use_family_head:
        Add ``Linear(128 -> n_families)`` on the fused vector (H-fam).
    n_families:
        Number of family classes, including benign.

    Notes
    -----
    ``forward`` returns ``logit`` and ``prob``. It also returns
    ``sent_scores`` for P4, ``sent_logits`` with H-sent and
    ``family_logits`` with H-fam.
    """

    def __init__(
        self,
        sem_dim: int,
        str_dim: int,
        lex_dim: int,
        pooling: Pooling | str,
        use_attention: bool = True,
        modality_dropout: float = 0.3,
        heads: int = 4,
        use_sent_head: bool = False,
        use_family_head: bool = False,
        n_families: int = 7,
    ) -> None:
        super().__init__()
        if isinstance(pooling, str):
            pooling = Pooling(pooling, in_dim=sem_dim)
        if not isinstance(pooling, Pooling):
            raise TypeError("pooling must be a Pooling instance or a P1-P4 string")
        if pooling.in_dim != sem_dim:
            raise ValueError("pooling.in_dim must equal sem_dim")
        if str_dim < 1 or lex_dim < 1:
            raise ValueError("str_dim and lex_dim must be positive")
        if not 0.0 <= modality_dropout < 1.0:
            raise ValueError("modality_dropout must be in [0, 1)")
        if heads < 1 or HIDDEN_DIM % heads != 0:
            raise ValueError(f"heads must be a positive divisor of {HIDDEN_DIM}")
        if n_families < 2:
            raise ValueError("n_families must be at least 2")
        if use_sent_head and sem_dim != SEMANTIC_DIM:
            raise ValueError(f"use_sent_head requires sem_dim={SEMANTIC_DIM}")

        self.sem_dim = sem_dim
        self.str_dim = str_dim
        self.lex_dim = lex_dim
        self.pooling = pooling
        self.use_attention = bool(use_attention)
        self.modality_dropout = float(modality_dropout)
        self.heads = heads
        self.use_sent_head = bool(use_sent_head)
        self.use_family_head = bool(use_family_head)
        self.n_families = n_families

        pooled_dim = pooling.output_dim
        self.sem_branch = Branch(pooled_dim, HIDDEN_DIM, SEMANTIC_DROPOUT)
        self.str_branch = Branch(str_dim, HIDDEN_DIM, STRUCTURAL_DROPOUT)
        self.lex_branch = Branch(lex_dim, HIDDEN_DIM, LEXICAL_DROPOUT)

        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                HIDDEN_DIM, heads, batch_first=True
            )
            self.residual = nn.Linear(
                pooled_dim + str_dim + lex_dim, HIDDEN_DIM
            )
            self.concat_fusion = None
        else:
            self.attention = None
            self.residual = None
            self.concat_fusion = nn.Linear(3 * HIDDEN_DIM, HIDDEN_DIM)

        self.head = nn.Sequential(
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        self.sent_head = (
            nn.Linear(SEMANTIC_DIM, 1) if self.use_sent_head else None
        )
        self.family_head = (
            nn.Linear(HIDDEN_DIM, n_families) if self.use_family_head else None
        )

    def forward(
        self,
        sem_sentences: Tensor,
        sem_mask: Tensor,
        structural: Tensor,
        lexical: Tensor,
        view_keep: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Score a batch and return logits, probabilities and enabled heads.

        Parameters
        ----------
        sem_sentences:
            ``[B, S, sem_dim]`` padded sentence embeddings.
        sem_mask:
            ``[B, S]`` boolean mask of real sentences.
        structural:
            ``[B, str_dim]`` structural features.
        lexical:
            ``[B, lex_dim]`` dense selected TF-IDF features.
        view_keep:
            Optional ``[3]`` boolean tensor, ``True`` to keep a view. Used
            for ablation rows 3-5; a dropped view zeros both its branch
            output and its raw input.

        Returns
        -------
        dict
            ``logit`` ``[B]``, ``prob`` ``[B]``, ``sent_scores`` ``[B, S]``
            for P4, ``sent_logits`` ``[B, S]`` with H-sent, and
            ``family_logits`` ``[B, n_families]`` with H-fam.
        """
        if sem_sentences.dim() != 3:
            raise ValueError("sem_sentences must have shape [B, S, sem_dim]")
        batch_size = sem_sentences.size(0)
        if sem_sentences.size(-1) != self.sem_dim:
            raise ValueError(
                f"expected sem_dim={self.sem_dim}, got {sem_sentences.size(-1)}"
            )
        if sem_mask.shape != sem_sentences.shape[:2]:
            raise ValueError("sem_mask must have shape [B, S]")
        if structural.shape != (batch_size, self.str_dim):
            raise ValueError(
                f"structural must have shape [{batch_size}, {self.str_dim}]"
            )
        if lexical.shape != (batch_size, self.lex_dim):
            raise ValueError(
                f"lexical must have shape [{batch_size}, {self.lex_dim}]"
            )

        pooled, sent_scores = self.pooling(sem_sentences, sem_mask)
        keep = self._view_keep(batch_size, pooled.device, view_keep)
        keep_float = keep.to(pooled.dtype)

        h_sem = self.sem_branch(pooled) * keep_float[:, 0].unsqueeze(-1)
        h_str = self.str_branch(structural) * keep_float[:, 1].unsqueeze(-1)
        h_lex = self.lex_branch(lexical) * keep_float[:, 2].unsqueeze(-1)
        raw_sem = pooled * keep_float[:, 0].unsqueeze(-1)
        raw_str = structural * keep_float[:, 1].unsqueeze(-1)
        raw_lex = lexical * keep_float[:, 2].unsqueeze(-1)

        if self.use_attention:
            assert self.attention is not None and self.residual is not None
            tokens = torch.stack([h_sem, h_str, h_lex], dim=1)
            attended, _ = self.attention(
                tokens, tokens, tokens, need_weights=False
            )
            fused = attended.mean(dim=1)
            raw = torch.cat([raw_sem, raw_str, raw_lex], dim=-1)
            fused = fused + self.residual(raw)
        else:
            assert self.concat_fusion is not None
            fused = self.concat_fusion(torch.cat([h_sem, h_str, h_lex], dim=-1))

        logit = self.head(fused).squeeze(-1)
        output: dict[str, Tensor] = {
            "logit": logit,
            "prob": torch.sigmoid(logit),
        }
        if sent_scores is not None:
            output["sent_scores"] = sent_scores
        if self.sent_head is not None:
            output["sent_logits"] = self.sent_head(sem_sentences).squeeze(-1)
        if self.family_head is not None:
            output["family_logits"] = self.family_head(fused)
        return output

    def _view_keep(
        self,
        batch_size: int,
        device: torch.device,
        view_keep: Tensor | None,
    ) -> Tensor:
        allowed = torch.ones(3, dtype=torch.bool, device=device)
        if view_keep is not None:
            if view_keep.numel() != 3:
                raise ValueError("view_keep must contain exactly three entries")
            allowed = view_keep.to(device=device, dtype=torch.bool).reshape(3)
            if not bool(allowed.any()):
                raise ValueError("view_keep must keep at least one view")
        keep = allowed.unsqueeze(0).expand(batch_size, 3).clone()
        if not self.training or self.modality_dropout <= 0.0:
            return keep
        dropped = torch.rand(batch_size, 3, device=device) < self.modality_dropout
        keep = keep & ~dropped
        empty = ~keep.any(dim=1)
        if bool(empty.any()):
            candidates = allowed.unsqueeze(0).expand(batch_size, 3)
            weights = candidates[empty].to(torch.float32)
            picks = torch.multinomial(weights, 1).squeeze(1)
            keep[empty] = False
            keep[empty, picks] = True
        return keep

    def count_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


def _dense_view(
    row: Mapping[str, Any],
    key: str,
    width: int,
    index: int,
) -> Tensor:
    if key not in row:
        raise KeyError(f"row {index} is missing {key}")
    value = torch.as_tensor(row[key], dtype=torch.float32).reshape(-1)
    if value.numel() != width:
        raise ValueError(f"row {index} {key} must have {width} values")
    return value


def _scalar_field(
    row: Mapping[str, Any],
    key: str,
    dtype: torch.dtype,
    index: int,
) -> Tensor:
    if key not in row:
        raise KeyError(f"row {index} is missing {key}")
    value = torch.as_tensor(row[key], dtype=dtype)
    if value.numel() != 1:
        raise ValueError(f"row {index} {key} must be a scalar")
    return value.reshape(())


def collate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Tensor]:
    """Pad sentence embeddings and stack dense views into one batch.

    Each row must provide ``sem_sentences`` ``[n_i, 384]``, ``structural``
    ``[30]``, ``lexical`` ``[1000]`` and ``label``. Optional row keys are
    ``sent_targets`` ``[n_i]`` and ``family``.

    Returns
    -------
    dict
        ``sem_sentences`` ``[B, S, 384]`` float32, ``sem_mask`` ``[B, S]``
        bool, ``structural`` ``[B, 30]`` float32, ``lexical`` ``[B, 1000]``
        float32, ``label`` ``[B]`` float32, plus ``sent_targets`` and
        ``family`` when every row supplies them.
    """
    if not rows:
        raise ValueError("rows must not be empty")

    sentences: list[Tensor] = []
    for index, row in enumerate(rows):
        if "sem_sentences" not in row:
            raise KeyError(f"row {index} is missing sem_sentences")
        array = torch.as_tensor(row["sem_sentences"], dtype=torch.float32)
        if array.dim() != 2 or array.size(1) != SEMANTIC_DIM:
            raise ValueError(
                f"row {index} sem_sentences must have shape [n, {SEMANTIC_DIM}]"
            )
        if array.size(0) == 0:
            raise ValueError(f"row {index} has no sentences")
        sentences.append(array)

    batch_size = len(rows)
    max_sentences = max(int(array.size(0)) for array in sentences)
    padded = torch.zeros(
        batch_size, max_sentences, SEMANTIC_DIM, dtype=torch.float32
    )
    mask = torch.zeros(batch_size, max_sentences, dtype=torch.bool)
    for index, array in enumerate(sentences):
        length = array.size(0)
        padded[index, :length] = array
        mask[index, :length] = True

    structural = torch.stack([
        _dense_view(row, "structural", STRUCTURAL_DIM, index)
        for index, row in enumerate(rows)
    ])
    lexical = torch.stack([
        _dense_view(row, "lexical", LEXICAL_DIM, index)
        for index, row in enumerate(rows)
    ])
    labels = torch.stack([
        _scalar_field(row, "label", torch.float32, index)
        for index, row in enumerate(rows)
    ])
    batch: dict[str, Tensor] = {
        "sem_sentences": padded,
        "sem_mask": mask,
        "structural": structural,
        "lexical": lexical,
        "label": labels,
    }

    if any("sent_targets" in row for row in rows):
        if not all("sent_targets" in row for row in rows):
            raise ValueError("sent_targets must be present in every row or none")
        targets = torch.zeros(batch_size, max_sentences, dtype=torch.float32)
        for index, (row, array) in enumerate(zip(rows, sentences)):
            value = torch.as_tensor(
                row["sent_targets"], dtype=torch.float32
            ).reshape(-1)
            if value.numel() != array.size(0):
                raise ValueError(
                    f"row {index} sent_targets length must match its sentences"
                )
            targets[index, : value.numel()] = value
        batch["sent_targets"] = targets

    if any("family" in row for row in rows):
        if not all("family" in row for row in rows):
            raise ValueError("family must be present in every row or none")
        batch["family"] = torch.stack([
            _scalar_field(row, "family", torch.long, index)
            for index, row in enumerate(rows)
        ])
    return batch


def _non_negative(cfg: Mapping[str, float], key: str) -> float:
    value = float(cfg.get(key, 0.0))
    if value < 0.0:
        raise ValueError(f"{key} must be non-negative")
    return value


def losses(
    out: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    cfg: Mapping[str, float],
) -> tuple[Tensor, dict[str, Tensor]]:
    """Composite training loss (Section IV-F, Eq. 6).

    Parameters
    ----------
    out:
        Model output from :meth:`FusionNN.forward`.
    batch:
        Batch with ``label`` ``[B]``; optional ``sem_mask`` and
        ``sent_targets`` for H-sent, ``family`` ``[B]`` with -100 ignored
        for H-fam, and ``pair_a``/``pair_b`` batch indices for H-pair.
    cfg:
        Loss weights ``lambda_sent``, ``lambda_fam`` and ``lambda_pair``
        (default 0) and the twin-pair ``margin`` (default 1.0).

    Returns
    -------
    total:
        Weighted sum used for back-propagation.
    parts:
        Detached unweighted components ``bce``, ``sent``, ``fam`` and
        ``pair``.
    """
    if "logit" not in out:
        raise KeyError("out must contain logit")
    if "label" not in batch:
        raise KeyError("batch must contain label")

    logit = out["logit"].reshape(-1)
    label = batch["label"].to(device=logit.device, dtype=logit.dtype).reshape(-1)
    if label.shape != logit.shape:
        raise ValueError("label must match the logit batch size")

    lambda_sent = _non_negative(cfg, "lambda_sent")
    lambda_fam = _non_negative(cfg, "lambda_fam")
    lambda_pair = _non_negative(cfg, "lambda_pair")
    margin = float(cfg.get("margin", 1.0))
    if margin < 0.0:
        raise ValueError("margin must be non-negative")

    zero = logit.new_zeros(())
    bce = F.binary_cross_entropy_with_logits(logit, label)

    sent_loss = zero
    if lambda_sent > 0.0:
        if "sent_logits" not in out:
            raise KeyError("lambda_sent > 0 requires out['sent_logits']")
        if "sent_targets" not in batch or "sem_mask" not in batch:
            raise KeyError(
                "lambda_sent > 0 requires batch['sent_targets'] and batch['sem_mask']"
            )
        sent_logits = out["sent_logits"].to(logit.dtype)
        sent_targets = batch["sent_targets"].to(
            device=logit.device, dtype=logit.dtype
        )
        valid = batch["sem_mask"].to(device=logit.device, dtype=torch.bool)
        if sent_logits.shape != sent_targets.shape:
            raise ValueError("sent_logits and sent_targets must share [B, S]")
        if valid.shape != sent_targets.shape:
            raise ValueError("sem_mask must share [B, S] with sent_targets")
        if bool(valid.any()):
            sent_loss = F.binary_cross_entropy_with_logits(
                sent_logits[valid], sent_targets[valid]
            )

    fam_loss = zero
    if lambda_fam > 0.0:
        if "family_logits" not in out or "family" not in batch:
            raise KeyError(
                "lambda_fam > 0 requires out['family_logits'] and batch['family']"
            )
        family_logits = out["family_logits"]
        family = batch["family"].to(
            device=family_logits.device, dtype=torch.long
        ).reshape(-1)
        valid = family != -100
        if bool(valid.any()):
            fam_loss = F.cross_entropy(family_logits[valid], family[valid])

    pair_loss = zero
    if lambda_pair > 0.0:
        if "pair_a" not in batch or "pair_b" not in batch:
            raise KeyError(
                "lambda_pair > 0 requires batch['pair_a'] and batch['pair_b']"
            )
        pair_a = batch["pair_a"].to(
            device=logit.device, dtype=torch.long
        ).reshape(-1)
        pair_b = batch["pair_b"].to(
            device=logit.device, dtype=torch.long
        ).reshape(-1)
        if pair_a.shape != pair_b.shape:
            raise ValueError("pair_a and pair_b must have the same length")
        if pair_a.numel() > 0:
            difference = logit[pair_a] - logit[pair_b]
            pair_loss = torch.relu(margin - difference).mean()

    total = (
        bce
        + lambda_sent * sent_loss
        + lambda_fam * fam_loss
        + lambda_pair * pair_loss
    )
    parts = {
        "bce": bce.detach(),
        "sent": sent_loss.detach(),
        "fam": fam_loss.detach(),
        "pair": pair_loss.detach(),
    }
    return total, parts


__all__ = ["Branch", "FusionNN", "Pooling", "collate", "losses"]
