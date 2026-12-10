"""Assemble unpaired test scores from every available model source.

Each score table is joined onto the protocol-v2 unpaired test frame by
``instance_id``; the score files that were read are returned for hashing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from . import data

ENCODERS = (
    "protectai",
    "roberta_base_seed13",
    "modernbert_base_seed13",
    "deberta_v3_base_seed13",
)
JUDGES = {
    "judge_luna": "baselines_strong/llm_judge/scores.csv",
    "judge_qwen": "baselines_strong/llm_judge/out_qwen/qwen3.7-flash/scores.csv",
}
JUDGE_SPLIT = "test_unpaired"
JUDGE_VAL_SPLIT = "val"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _skip(name: str, reason: str) -> None:
    print(f"[report_data] skipped {name}: {reason}", flush=True)


def _read_scores(path: Path, split: str | None = None) -> pd.DataFrame:
    scores = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return scores.loc[scores["split"] == split] if split is not None else scores


def _val_thresholds(labels: pd.Series, scores: pd.Series) -> dict[str, float]:
    """Freeze the FPR-target and best-F1 cuts on validation scores."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    benign = np.sort(scores[labels == 0])
    positives = np.sort(scores[labels == 1])

    def at_fpr(target: float) -> float:
        ranked = benign[::-1]
        index = int(np.floor(target * ranked.size))
        return float(ranked[index if index < ranked.size else -1])

    values = np.unique(scores)
    tp = positives.size - np.searchsorted(positives, values, side="right")
    fp = benign.size - np.searchsorted(benign, values, side="right")
    fn = positives.size - tp
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-12)
    return {
        "fpr_1pct": at_fpr(0.01),
        "fpr_5pct": at_fpr(0.05),
        "best_f1": float(values[int(np.argmax(f1))]),
    }


def _attach(
    frame: pd.DataFrame,
    name: str,
    scores: pd.DataFrame,
    models: dict[str, dict[str, Any]],
    *,
    val_auroc: float | None = None,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    scores = scores[["instance_id", "score"]].copy()
    scores["instance_id"] = scores["instance_id"].astype(str)
    values = scores.drop_duplicates("instance_id").set_index("instance_id")["score"]
    frame[name] = frame["instance_id"].astype(str).map(values)
    models[name] = {"val_auroc": val_auroc, "thresholds": thresholds}
    return frame


def _nb_scores(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    train = data.chatgphish_loader.load_setA(
        "train", metadata=True, exclude_f9=True, strict=True
    )
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, use_idf=False, norm=None),
        MultinomialNB(alpha=0.5),
    )
    model.fit(data.model_text(train), train["label"])
    scores = pd.DataFrame({
        "instance_id": frame["instance_id"].astype(str),
        "score": model.predict_proba(data.model_text(frame))[:, 1],
    })
    val = data.chatgphish_loader.load_setA(
        "val", metadata=True, exclude_f9=True, strict=True
    )
    thresholds = _val_thresholds(
        val["label"], model.predict_proba(data.model_text(val))[:, 1]
    )
    return scores, thresholds


def load_unpaired_scores(
    root: str | Path = ".",
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[str]]:
    """Return ``(frame, models, score_files)`` for the unpaired test view."""
    base = Path(root)
    frame = data.load_test(unpaired=True)[0]
    frame["instance_id"] = frame["instance_id"].astype(str)
    models: dict[str, dict[str, Any]] = {}
    files: list[str] = []

    choice_file = base / "runs" / "phase2" / "pooling_choice.json"
    if not choice_file.is_file():
        _skip("fusion", f"missing {choice_file}")
    else:
        choice = _read_json(choice_file).get("choice")
        if not choice:
            _skip("fusion", f"no 'choice' in {choice_file}")
        else:
            out = base / "runs" / "final" / str(choice)
            scores_path, meta_path = out / "test_scores.parquet", out / "meta.json"
            if not scores_path.is_file():
                _skip("fusion", f"missing {scores_path}")
            else:
                meta = _read_json(meta_path) if meta_path.is_file() else {}
                frame = _attach(
                    frame, "fusion", _read_scores(scores_path), models,
                    val_auroc=meta.get("val_auroc"), thresholds=meta.get("thresholds"),
                )
                files.append(str(scores_path))

    scores_path = base / "runs" / "final" / "lr_all" / "test_scores.parquet"
    meta_path = scores_path.with_name("meta.json")
    if not scores_path.is_file():
        _skip("lr_all", f"missing {scores_path}")
    else:
        meta = _read_json(meta_path) if meta_path.is_file() else {}
        frame = _attach(
            frame, "lr_all", _read_scores(scores_path), models,
            val_auroc=meta.get("val_auroc"), thresholds=meta.get("thresholds"),
        )
        files.append(str(scores_path))

    for name in ENCODERS:
        scores_path = base / "runs" / "phase1" / name / "scores_test.csv"
        report_path = base / "runs" / "phase1" / name / "report.json"
        if not scores_path.is_file() or not report_path.is_file():
            missing = scores_path if not scores_path.is_file() else report_path
            _skip(name, f"missing {missing}")
            continue
        metrics = _read_json(report_path).get("metrics", {})
        frame = _attach(
            frame, name, _read_scores(scores_path), models,
            val_auroc=metrics.get("val_auroc"), thresholds=metrics.get("thresholds"),
        )
        files.append(str(scores_path))

    for name, relative in JUDGES.items():
        scores_path = base / relative
        if not scores_path.is_file():
            _skip(name, f"missing {scores_path}")
            continue
        try:
            scores = _read_scores(scores_path, JUDGE_SPLIT)
            val = _read_scores(scores_path, JUDGE_VAL_SPLIT)
        except KeyError:
            _skip(name, f"no split column in {scores_path}")
            continue
        thresholds = _val_thresholds(val["label"], val["score"])
        frame = _attach(frame, name, scores, models, thresholds=thresholds)
        files.append(str(scores_path))

    nb_scores, nb_thresholds = _nb_scores(frame)
    frame = _attach(frame, "nb", nb_scores, models, thresholds=nb_thresholds)
    return frame, models, files
