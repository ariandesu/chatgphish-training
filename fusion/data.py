"""Protocol-v2 data loading for ChatGPhish-FusionNN Phase 0.

Every Set A view uses ``exclude_f9=True`` and ``strict=True``. The development
set pools the released train and validation splits; the test loader exposes the
paired diagnostic view and the headline unpaired view.

``load_dev``, ``load_test`` and ``load_setB`` return ``(frame, column_split)``.
``ColumnSplit`` records which columns are model inputs, the target, grouping
keys, the Section III-B forbidden inputs and the remaining analysis columns.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pandas as pd

MODEL_INPUT = "text_masked"

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_ROOT = _REPO_ROOT / "dataset" / "chatgphish-dataset-main"


def _resolve_data_root() -> Path:
    configured = os.environ.get("CHATGPHISH_DATA_ROOT")
    root = Path(configured).expanduser() if configured else _DEFAULT_DATA_ROOT
    return root.resolve()


DATA_ROOT = _resolve_data_root()

# Section III-B: these columns are never model inputs.
FORBIDDEN_INPUTS: tuple[str, ...] = (
    "pair_id",
    "page_id",
    "family",
    "benign_kind",
    "seed_id",
    "benign_root_id",
    "source_type",
    "paraphrase_model",
    "insert_span_masked",
)
def _load_chatgphish_loader(root: Path) -> ModuleType:
    loader_path = root / "chatgphish_loader.py"
    if not loader_path.is_file():
        raise FileNotFoundError(f"chatgphish_loader.py not found under {root}")
    spec = importlib.util.spec_from_file_location("chatgphish_loader", loader_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {loader_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["chatgphish_loader"] = module
    spec.loader.exec_module(module)
    return module


class _LazyLoader:
    """Loads the dataset's ``chatgphish_loader.py`` on first use, not at import.

    Importing this module (and the report helpers that import it) therefore
    works without the private dataset; any data access still fails closed
    with ``FileNotFoundError`` when the loader is missing.
    """

    def __init__(self) -> None:
        self._module: ModuleType | None = None

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if self._module is None:
            self._module = _load_chatgphish_loader(DATA_ROOT)
        return getattr(self._module, name)


chatgphish_loader = _LazyLoader()


def set_data_root(path: str | Path) -> Path:
    """Point the data module at another dataset checkout."""
    global DATA_ROOT, chatgphish_loader
    root = Path(path).expanduser().resolve()
    chatgphish_loader = _load_chatgphish_loader(root)
    DATA_ROOT = root
    return DATA_ROOT


@dataclass(frozen=True)
class ColumnSplit:
    """Column roles for a loaded frame."""

    inputs: tuple[str, ...]
    target: str
    grouping: tuple[str, ...]
    forbidden: tuple[str, ...]
    analysis: tuple[str, ...]

    def validate(self, frame: pd.DataFrame) -> None:
        for role, columns in (
            ("inputs", self.inputs),
            ("grouping", self.grouping),
            ("forbidden", self.forbidden),
            ("analysis", self.analysis),
        ):
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                raise KeyError(f"Missing {role} columns: {missing}")
        if self.target not in frame.columns:
            raise KeyError(f"Missing target column: {self.target}")
        overlap = set(self.inputs) & set(self.forbidden)
        if overlap:
            raise ValueError(f"Model inputs overlap forbidden inputs: {sorted(overlap)}")

    def as_dict(self) -> dict[str, list[str] | str]:
        return {
            "inputs": list(self.inputs),
            "target": self.target,
            "grouping": list(self.grouping),
            "forbidden": list(self.forbidden),
            "analysis": list(self.analysis),
        }
def _column_split(
    frame: pd.DataFrame,
    *,
    inputs: tuple[str, ...],
    grouping: tuple[str, ...],
) -> ColumnSplit:
    target = "label"
    forbidden = tuple(column for column in FORBIDDEN_INPUTS if column in frame.columns)
    assigned = set(inputs) | {target} | set(grouping) | set(FORBIDDEN_INPUTS)
    analysis = tuple(column for column in frame.columns if column not in assigned)
    split = ColumnSplit(
        inputs=inputs,
        target=target,
        grouping=grouping,
        forbidden=forbidden,
        analysis=analysis,
    )
    split.validate(frame)
    return split


def _validate_labels(frame: pd.DataFrame) -> None:
    unexpected = sorted(set(frame["label"].unique()) - {0, 1})
    if unexpected:
        raise ValueError(f"Unexpected labels: {unexpected}")


def load_dev() -> tuple[pd.DataFrame, ColumnSplit]:
    """Pool the released train and validation splits under protocol v2."""
    frames = [
        chatgphish_loader.load_setA(
            split,
            metadata=True,
            exclude_f9=True,
            strict=True,
        )
        for split in ("train", "val")
    ]
    frame = pd.concat(frames, ignore_index=True)
    _validate_labels(frame)
    return frame, _column_split(
        frame,
        inputs=(MODEL_INPUT,),
        grouping=("instance_id", "pair_id", "page_id"),
    )


def load_test(unpaired: bool) -> tuple[pd.DataFrame, ColumnSplit]:
    """Load the test split; ``unpaired=True`` is the headline view."""
    frame = chatgphish_loader.load_setA(
        "test",
        metadata=True,
        exclude_f9=True,
        strict=True,
        unpaired=unpaired,
    )
    frame = frame.reset_index(drop=True)
    _validate_labels(frame)
    return frame, _column_split(
        frame,
        inputs=(MODEL_INPUT,),
        grouping=("instance_id", "pair_id", "page_id"),
    )
def load_setB() -> tuple[pd.DataFrame, ColumnSplit]:
    """Load the whole-page Set B test set."""
    frame = chatgphish_loader.load_setB(metadata=True).reset_index(drop=True)
    _validate_labels(frame)
    return frame, _column_split(
        frame,
        inputs=(MODEL_INPUT,),
        grouping=("instance_id", "page_id"),
    )


def model_text(frame: pd.DataFrame) -> pd.Series:
    """Return the only permitted model input column."""
    if MODEL_INPUT not in frame.columns:
        raise KeyError(f"Missing model input column: {MODEL_INPUT}")
    text = frame[MODEL_INPUT]
    if text.isna().any():
        raise ValueError(f"{MODEL_INPUT} contains missing values")
    return text.astype(str)


__all__ = [
    "DATA_ROOT",
    "FORBIDDEN_INPUTS",
    "MODEL_INPUT",
    "ColumnSplit",
    "chatgphish_loader",
    "load_dev",
    "load_setB",
    "load_test",
    "model_text",
    "set_data_root",
]