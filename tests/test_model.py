"""Tests for fusion.model: pooling P1-P4, FusionNN, collate and losses.

Synthetic CPU-only tensors with fixed seeds; no dataset files are read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.model import (  # noqa: E402
    LEXICAL_DIM,
    SEMANTIC_DIM,
    STRUCTURAL_DIM,
    FusionNN,
    Pooling,
    collate,
    losses,
)

DEVICE = torch.device("cpu")
MODES = ("P1", "P2", "P3", "P4")


def pooled_width(mode: str) -> int:
    return 2 * SEMANTIC_DIM if mode == "P3" else SEMANTIC_DIM


def make_pooling(mode: str, k: int = 3) -> Pooling:
    """Build the module exactly as FusionNN does when handed a mode string."""
    torch.manual_seed(1234)
    return Pooling(mode, in_dim=SEMANTIC_DIM, k=k).to(DEVICE).eval()


def p4_scores(pooling: Pooling, embeddings: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return pooling.score_out(torch.tanh(pooling.score_hidden(embeddings))).squeeze(-1)


def padded_batch(n_real: int, n_pad: int, batch: int = 2, seed: int = 0):
    """Real sentence embeddings followed by large random values in padded slots."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    real = torch.randn(batch, n_real, SEMANTIC_DIM, generator=generator)
    filler = (torch.rand(batch, n_pad, SEMANTIC_DIM, generator=generator) * 2 - 1) * 1e4
    embeddings = torch.cat([real, filler], dim=1)
    mask = torch.cat(
        [
            torch.ones(batch, n_real, dtype=torch.bool),
            torch.zeros(batch, n_pad, dtype=torch.bool),
        ],
        dim=1,
    )
    return real, embeddings, mask


def tiny_rows(count: int = 3, seed: int = 0) -> list[dict]:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    rows = []
    for index in range(count):
        rows.append(
            {
                "sem_sentences": torch.randn(2 + index, SEMANTIC_DIM, generator=generator),
                "structural": torch.randn(STRUCTURAL_DIM, generator=generator),
                "lexical": torch.randn(LEXICAL_DIM, generator=generator),
                "label": float(index % 2),
            }
        )
    return rows


def build_model(
    pooling: str = "P1",
    modality_dropout: float = 0.0,
    use_attention: bool = True,
) -> FusionNN:
    torch.manual_seed(1234)
    return FusionNN(
        sem_dim=SEMANTIC_DIM,
        str_dim=STRUCTURAL_DIM,
        lex_dim=LEXICAL_DIM,
        pooling=pooling,
        use_attention=use_attention,
        modality_dropout=modality_dropout,
    ).to(DEVICE)


@pytest.mark.parametrize("mode", MODES)
def test_pooling_output_shape(mode):
    pooling = make_pooling(mode)
    _, embeddings, mask = padded_batch(3, 2)
    with torch.no_grad():
        pooled, scores = pooling(embeddings, mask)
    assert pooling.output_dim == pooled_width(mode)
    assert pooled.shape == (2, pooled_width(mode))
    assert torch.isfinite(pooled).all()
    if mode == "P4":
        assert scores is not None
        assert scores.shape == embeddings.shape[:2]
        assert torch.isneginf(scores.masked_select(~mask)).all()
    else:
        assert scores is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", (1, 3))
def test_padded_positions_do_not_change_the_output(mode, k):
    pooling = make_pooling(mode, k=k)
    real, embeddings, mask = padded_batch(4, 3)
    with torch.no_grad():
        tight, _ = pooling(real, mask[:, : real.size(1)])
        padded, _ = pooling(embeddings, mask)
    assert torch.isfinite(padded).all()
    assert torch.allclose(tight, padded, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_single_sentence_row(mode):
    pooling = make_pooling(mode)
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    sentence = torch.randn(1, 1, SEMANTIC_DIM, generator=generator)
    mask = torch.ones(1, 1, dtype=torch.bool)
    with torch.no_grad():
        pooled, _ = pooling(sentence, mask)
    assert pooled.shape == (1, pooled_width(mode))
    assert torch.isfinite(pooled).all()
    if mode in ("P1", "P2"):
        assert torch.allclose(pooled[0], sentence[0, 0], rtol=1e-5, atol=1e-6)
    elif mode == "P3":
        doubled = torch.cat([sentence[0, 0], sentence[0, 0]])
        assert torch.allclose(pooled[0], doubled, rtol=1e-5, atol=1e-6)


def test_top_k_beyond_the_real_count_averages_real_sentences_only():
    pooling = make_pooling("P4", k=3)
    real, embeddings, mask = padded_batch(2, 3)  # k=3 > n_real=2, so k_eff = 2
    with torch.no_grad():
        pooled, scores = pooling(embeddings, mask)
        gates = torch.sigmoid(p4_scores(pooling, real))
        expected = (real * gates.unsqueeze(-1)).sum(dim=1) / float(real.size(1))
    assert not torch.isnan(pooled).any()
    assert torch.isfinite(pooled).all()
    assert torch.allclose(pooled, expected, rtol=1e-5, atol=1e-6)
    assert torch.isneginf(scores.masked_select(~mask)).all()


def test_top_k_one_keeps_only_the_highest_scoring_sentence():
    pooling = make_pooling("P4", k=1)
    real, _, mask = padded_batch(3, 0)
    with torch.no_grad():
        pooled, _ = pooling(real, mask)
        scores = p4_scores(pooling, real)
        best = scores.argmax(dim=1)
        gather = best[:, None, None].expand(-1, -1, SEMANTIC_DIM)
        gates = torch.sigmoid(scores.gather(1, best[:, None]))
        expected = (real.gather(1, gather) * gates.unsqueeze(-1)).squeeze(1)
    assert pooled.shape == (2, SEMANTIC_DIM)
    assert torch.allclose(pooled, expected, rtol=1e-5, atol=1e-6)


def test_collate_pads_sentences_and_stacks_views():
    batch = collate(tiny_rows(3))
    assert batch["sem_sentences"].shape == (3, 4, SEMANTIC_DIM)
    assert batch["sem_mask"].shape == (3, 4)
    assert batch["sem_mask"].sum(dim=1).tolist() == [2, 3, 4]
    assert batch["structural"].shape == (3, STRUCTURAL_DIM)
    assert batch["lexical"].shape == (3, LEXICAL_DIM)
    assert batch["label"].tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        collate([])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("use_attention", (True, False))
def test_forward_returns_finite_logits_and_sigmoid_probabilities(mode, use_attention):
    model = build_model(pooling=mode, use_attention=use_attention)
    model.eval()
    batch = collate(tiny_rows(3))
    with torch.no_grad():
        out = model(
            batch["sem_sentences"],
            batch["sem_mask"],
            batch["structural"],
            batch["lexical"],
        )
    assert out["logit"].shape == (3,)
    assert torch.isfinite(out["logit"]).all()
    assert torch.isfinite(out["prob"]).all()
    assert torch.allclose(out["prob"], torch.sigmoid(out["logit"]))
    assert "sent_logits" not in out
    assert "family_logits" not in out
    if mode == "P4":
        assert out["sent_scores"].shape == (3, 4)
    else:
        assert "sent_scores" not in out


@pytest.mark.parametrize("use_attention", (True, False))
def test_dropped_views_do_not_affect_the_output(use_attention):
    model = build_model(pooling="P2", use_attention=use_attention)
    model.eval()
    batch = collate(tiny_rows(2))
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    other_structural = torch.randn(batch["structural"].shape, generator=generator)
    other_lexical = torch.randn(batch["lexical"].shape, generator=generator)
    assert not torch.allclose(batch["structural"], other_structural)
    assert not torch.allclose(batch["lexical"], other_lexical)
    semantic = batch["sem_sentences"]
    mask = batch["sem_mask"]
    with torch.no_grad():
        base = model(
            semantic, mask, batch["structural"], batch["lexical"],
            view_keep=torch.tensor([True, False, False], device=DEVICE),
        )
        swapped = model(
            semantic, mask, other_structural, other_lexical,
            view_keep=torch.tensor([True, False, False], device=DEVICE),
        )
        control = model(
            semantic, mask, other_structural, other_lexical,
            view_keep=torch.tensor([True, True, True], device=DEVICE),
        )
    assert torch.allclose(base["logit"], swapped["logit"], rtol=0.0, atol=1e-6)
    assert not torch.allclose(base["logit"], control["logit"], rtol=0.0, atol=1e-6)


def test_evaluation_forward_passes_are_identical():
    model = build_model(pooling="P3", modality_dropout=0.3)
    model.eval()
    batch = collate(tiny_rows(2))
    torch.manual_seed(21)
    with torch.no_grad():
        first = model(
            batch["sem_sentences"], batch["sem_mask"],
            batch["structural"], batch["lexical"],
        )
        second = model(
            batch["sem_sentences"], batch["sem_mask"],
            batch["structural"], batch["lexical"],
        )
    assert torch.equal(first["logit"], second["logit"])


def test_training_view_keep_never_drops_every_view():
    model = build_model(modality_dropout=0.95)
    model.train()
    torch.manual_seed(21)
    keep = model._view_keep(64, DEVICE, None)
    assert keep.shape == (64, 3)
    assert keep.dtype == torch.bool
    assert keep.any(dim=1).all()
    assert (~keep).any()


def test_modality_dropout_must_be_below_one():
    with pytest.raises(ValueError):
        build_model(modality_dropout=1.0)


def test_view_keep_repairs_only_inside_the_allowed_views():
    model = build_model(modality_dropout=0.95)
    model.train()
    torch.manual_seed(31)
    allowed = torch.tensor([True, False, True], dtype=torch.bool, device=DEVICE)
    keep = model._view_keep(64, DEVICE, allowed)
    assert keep.any(dim=1).all()
    assert not bool(keep[:, 1].any())
    with pytest.raises(ValueError):
        model._view_keep(4, DEVICE, torch.tensor([False, False, False]))
    with pytest.raises(ValueError):
        model._view_keep(4, DEVICE, torch.tensor([True, True]))


def test_view_keep_is_inert_outside_training():
    model = build_model(modality_dropout=0.95)
    model.eval()
    keep = model._view_keep(8, DEVICE, None)
    assert keep.shape == (8, 3)
    assert bool(keep.all())


def test_losses_reduce_to_bce_when_aux_weights_are_zero():
    logit = torch.tensor([1.2, -0.4, 0.7, 2.1])
    label = torch.tensor([1.0, 0.0, 1.0, 0.0])
    cfg = {"lambda_pair": 0.0, "lambda_sent": 0.0, "lambda_fam": 0.0}
    total, parts = losses({"logit": logit}, {"label": label}, cfg)
    bce = F.binary_cross_entropy_with_logits(logit, label)
    assert torch.allclose(total, bce, rtol=1e-6, atol=1e-7)
    assert torch.allclose(parts["bce"], bce, rtol=1e-6, atol=1e-7)
    assert parts["pair"].item() == 0.0
    assert parts["sent"].item() == 0.0
    assert parts["fam"].item() == 0.0


def test_pair_term_is_zero_when_every_twin_clears_the_margin():
    logit = torch.tensor([5.0, 0.0, 4.0, -1.0])
    label = torch.tensor([1.0, 0.0, 1.0, 0.0])
    batch = {
        "label": label,
        "pair_a": torch.tensor([0, 2]),
        "pair_b": torch.tensor([1, 3]),
    }
    total, parts = losses({"logit": logit}, batch, {"lambda_pair": 0.5, "margin": 1.0})
    bce = F.binary_cross_entropy_with_logits(logit, label)
    assert parts["pair"].item() == pytest.approx(0.0)
    assert torch.allclose(total, bce, rtol=1e-6, atol=1e-7)


def test_pair_term_is_positive_inside_the_margin():
    logit = torch.tensor([0.5, 0.0, 0.2, 0.0])
    label = torch.tensor([1.0, 0.0, 1.0, 0.0])
    batch = {
        "label": label,
        "pair_a": torch.tensor([0, 2]),
        "pair_b": torch.tensor([1, 3]),
    }
    total, parts = losses({"logit": logit}, batch, {"lambda_pair": 0.5, "margin": 1.0})
    expected = torch.relu(1.0 - (logit[[0, 2]] - logit[[1, 3]])).mean()
    bce = F.binary_cross_entropy_with_logits(logit, label)
    assert parts["pair"].item() == pytest.approx(expected.item())
    assert parts["pair"].item() == pytest.approx(0.65)
    assert torch.allclose(total, bce + 0.5 * expected, rtol=1e-6, atol=1e-7)


def test_pair_weights_require_the_pair_index_keys():
    logit = torch.tensor([0.4, 0.1])
    batch = {"label": torch.tensor([1.0, 0.0])}
    with pytest.raises(KeyError):
        losses({"logit": logit}, batch, {"lambda_pair": 0.5})
