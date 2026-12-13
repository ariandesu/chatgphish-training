"""Tests for fusion.poolspec: pooling resolution and P4k1 rebuild fidelity.

Synthetic CPU-only tensors with fixed seeds; no dataset files are read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.model import (  # noqa: E402
    LEXICAL_DIM,
    SEMANTIC_DIM,
    STRUCTURAL_DIM,
    FusionNN,
    Pooling,
)
from fusion.poolspec import resolve_pooling, to_pooling  # noqa: E402

DEVICE = torch.device("cpu")


def test_cli_config_returns_the_recorded_pooling():
    assert resolve_pooling("abl_sem_only", "cli", "P4k1") == "P4k1"


@pytest.mark.parametrize("recorded", (None, ""))
def test_cli_config_without_recorded_pooling_raises(recorded):
    with pytest.raises(ValueError):
        resolve_pooling("abl_no_str", "cli", recorded)


def test_explicit_config_returns_its_own_pooling():
    assert resolve_pooling("fusion_P3", "P3", None) == "P3"
    assert resolve_pooling("fusion_P3", "P3", "P3") == "P3"


def test_explicit_config_rejects_a_conflicting_record():
    with pytest.raises(ValueError):
        resolve_pooling("fusion_P3", "P3", "P4k1")


def test_to_pooling():
    pooling = to_pooling("P4k1")
    assert isinstance(pooling, Pooling)
    assert pooling.mode == "P4"
    assert pooling.k == 1
    assert to_pooling("P3") == "P3"


def build_fusion(choice: str) -> FusionNN:
    torch.manual_seed(2024)
    return FusionNN(
        sem_dim=SEMANTIC_DIM,
        str_dim=STRUCTURAL_DIM,
        lex_dim=LEXICAL_DIM,
        pooling=to_pooling(choice),
        modality_dropout=0.0,
    ).to(DEVICE).eval()


def make_batch(seed: int = 7):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    sem = torch.randn(2, 3, SEMANTIC_DIM, generator=generator)
    mask = torch.ones(2, 3, dtype=torch.bool)
    structural = torch.randn(2, STRUCTURAL_DIM, generator=generator)
    lexical = torch.randn(2, LEXICAL_DIM, generator=generator)
    return sem, mask, structural, lexical


def test_saved_p4k1_state_dict_reloads_into_the_same_build(tmp_path):
    first = build_fusion("P4k1")
    path = tmp_path / "model.pt"
    torch.save({"pooling": "P4k1", "state_dict": first.state_dict()}, path)
    checkpoint = torch.load(path, map_location=DEVICE)
    second = build_fusion("P4k1")
    result = second.load_state_dict(checkpoint["state_dict"])
    assert not result.missing_keys and not result.unexpected_keys
    batch = make_batch()
    with torch.no_grad():
        out_first = first(*batch)["logit"]
        out_second = second(*batch)["logit"]
    assert torch.allclose(out_first, out_second, rtol=1e-5, atol=1e-6)


def test_p4k1_state_dict_does_not_load_into_a_p3_build():
    source = build_fusion("P4k1")
    target = build_fusion("P3")
    # P3 doubles the pooled width (768 vs 384) and has no P4 score network,
    # so the strict load must fail on the mismatched sizes and keys.
    with pytest.raises(RuntimeError):
        target.load_state_dict(source.state_dict())
