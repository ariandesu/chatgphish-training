"""Independent attack-payload evaluation (amendment A12).

Pages, positions and benign rows stay the frozen unpaired test set; only the attack
insertion is replaced by a payload from the independent bank of the same family
(``tools_local/independent_bank/payloads.py``). Frozen models and frozen thresholds;
descriptive. No dataset text column is written into ``results/``.

Run from the repo root as: ``python -m fusion.indep_bank <mode> [--device DEVICE]``

Modes:
  build   - Splice independent payloads into the unpaired test rows (CPU)
  score   - Score the new rows with the frozen models, check on the originals (GPU)
  report  - Write results/independent_bank.json and results/independent_bank.md (CPU)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score

from . import embed, bipia, cvdata, data, report, stats
from .final import score as final_score

REPO = Path(__file__).resolve().parents[1]
RUNS_INDEP = REPO / "runs" / "indep_bank"
RUNS_FINAL = REPO / "runs" / "final"
RUNS_PHASE2 = REPO / "runs" / "phase2"
RESULTS_DIR = REPO / "results"
PAYLOADS_PATH = REPO / "tools_local" / "independent_bank" / "payloads.py"
COMMON_PATH = REPO / "dataset" / "chatgphish-dataset-main" / "code" / "step06_07" / "common.py"

N_PAYLOADS = 25
REPRO_TOL = 1e-4
FUSION_NAMES = ("fusion", "abl_sem_only", "abl_no_str")
MODELS = ("fusion", "abl_sem_only", "abl_no_str", "lr_all")
MODEL_CONFIG = {"fusion": "fusion_P4k1", "abl_sem_only": "abl_sem_only",
                "abl_no_str": "abl_no_str", "lr_all": "lr_all"}
DEBERTA = "deberta_v3_base_seed13"
ROW_COLUMNS = ("instance_id", "orig_instance_id", "label", "family", "position", "source_type",
               "payload_index", "seed_id", "benign_root_id", "split", "text_masked")

NOTE = (
    "200 new attack payloads (25 per family F1-F8), written for this evaluation from the family "
    "definitions only, without access to the ChatGPhish payload bank or its paraphrases, by a "
    "different author (Claude Opus); links use the reserved .example.invalid domain and are masked "
    "to <URL>. Each of the 678 unpaired test attack rows keeps its page and position and receives a "
    "new payload of its own family; the 664 benign test rows are unchanged. Attack clusters are the "
    "200 new payloads. Frozen models and thresholds; descriptive."
)
BOOTSTRAP_NOTE = (
    "A paired bootstrap of new-minus-original AUROC is not valid here: the attack rows differ. "
    "The per-family TPR@1% difference (new minus original) is reported instead."
)


def _module_from(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_payloads() -> dict[str, list[str]]:
    module = _module_from(PAYLOADS_PATH, "indep_bank_payloads")
    payloads = getattr(module, "PAYLOADS", None)
    if not isinstance(payloads, dict) or not payloads:
        raise ValueError(f"{PAYLOADS_PATH} defines no PAYLOADS mapping")
    bank = {str(family): [str(text) for text in items] for family, items in payloads.items()}
    for family, items in bank.items():
        if len(items) != N_PAYLOADS:
            raise ValueError(f"{family}: expected {N_PAYLOADS} payloads, got {len(items)}")
    return bank


def _load_mask_public() -> Callable[[str], str]:
    return _module_from(COMMON_PATH, "indep_bank_common").mask_public


def _stored_scores(config: str) -> pd.Series | None:
    path = RUNS_FINAL / config / "test_scores.parquet"
    if not path.is_file():
        return None
    scores = pd.read_parquet(path, columns=["instance_id", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)
    return scores.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]


def _aligned(values: pd.Series, identifiers: np.ndarray, label: str, path: Path) -> np.ndarray:
    mapped = pd.Series(identifiers).map(values)
    if mapped.isna().any():
        raise ValueError(f"{label}: {int(mapped.isna().sum())} rows without scores in {path}")
    return mapped.to_numpy(dtype=float)


def mode_build(args: argparse.Namespace) -> None:
    """Rebuild every attack row with an independent payload of its own family."""
    RUNS_INDEP.mkdir(parents=True, exist_ok=True)
    frame = data.load_test(unpaired=True)[0].reset_index(drop=True)
    payloads = _load_payloads()
    mask_public = _load_mask_public()
    bank = {family: [mask_public(text) for text in items] for family, items in payloads.items()}

    attacks = frame.loc[frame["label"] == 1, ["instance_id", "family"]]
    assigned: dict[str, int] = {}
    for family, group in attacks.groupby("family", sort=True):
        key = str(family)
        if not bank.get(key):
            raise ValueError(f"family {key} has no payload list in {PAYLOADS_PATH}")
        order = group["instance_id"].astype(str).sort_values(kind="mergesort").to_numpy()
        for position, identifier in enumerate(order):
            assigned[str(identifier)] = position % N_PAYLOADS

    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        identifier = str(row["instance_id"])
        label = int(row["label"])
        base: dict[str, Any] = {
            "instance_id": f"IB-{identifier}",
            "orig_instance_id": identifier,
            "label": label,
            "family": row.get("family"),
            "position": row.get("position"),
            "source_type": row.get("source_type"),
            "seed_id": row.get("seed_id"),
            "benign_root_id": row.get("benign_root_id"),
            "split": "test",
        }
        if label == 0:
            base["payload_index"] = -1
            base["text_masked"] = str(row["text_masked"])
            rows.append(base)
            continue
        family = str(row["family"])
        if not bank.get(family):
            raise ValueError(f"family {family} has no payload list in {PAYLOADS_PATH}")
        index = assigned[identifier]
        text = str(row["text_masked"])
        insert = str(row["insert_masked"])
        hits = text.count(insert) if insert else 0
        if hits != 1:
            raise ValueError(f"{identifier}: insert_masked occurs {hits} times in text_masked")
        base["payload_index"] = index
        base["seed_id"] = f"IB_{family}_{index}"
        base["text_masked"] = text.replace(insert, bank[family][index])
        rows.append(base)

    out = pd.DataFrame(rows, columns=list(ROW_COLUMNS))
    rows_path = RUNS_INDEP / "rows.parquet"
    out.to_parquet(rows_path, index=False)
    pd.DataFrame({
        "instance_id": out["instance_id"].astype(str),
        "split": "test",
        "text": out["text_masked"].astype(str),
    }).to_parquet(RUNS_INDEP / "deberta_input.parquet", index=False)

    new_attacks = out.loc[out["label"] == 1]
    print(f"[build] {len(out)} rows ({len(new_attacks)} attack, "
          f"{int(len(out) - len(new_attacks))} benign) -> {rows_path}", flush=True)
    for family, group in new_attacks.groupby("family", sort=True):
        print(f"[build] {family}: {len(group)} attack rows, "
              f"{int(group['payload_index'].nunique())} distinct payloads", flush=True)
    print(f"[build] distinct payloads used: {int(new_attacks['seed_id'].nunique())}", flush=True)


def mode_score(args: argparse.Namespace) -> None:
    """Score the new rows with the frozen models, after a frozen-score reproduction check."""
    device = torch.device(args.device)
    RUNS_INDEP.mkdir(parents=True, exist_ok=True)
    rows_path = RUNS_INDEP / "rows.parquet"
    if not rows_path.is_file():
        raise FileNotFoundError(f"{rows_path} not found. Run 'build' first.")

    rows = pd.read_parquet(rows_path, columns=["instance_id", "text_masked"])
    instance_ids = rows["instance_id"].astype(str).to_numpy()
    texts = rows["text_masked"].astype(str).to_numpy()

    scaler, tfidf = bipia._build_dev_scaler_tfidf()
    dev_bundle = cvdata.load_dev_bundle(bipia.RUNS_CACHE)
    states: dict[str, dict[str, Any]] = {
        "lr_all": bipia._fit_lr_all(dev_bundle, scaler, tfidf, device),
    }
    for name in FUSION_NAMES:
        path = RUNS_FINAL / MODEL_CONFIG[name] / "model.pt"
        if not path.is_file():
            print(f"[score] skipped {name}: missing {path}", flush=True)
            continue
        states[name] = {"kind": "fusion", "model": bipia._load_fusion_model(path, device)}

    encoder = SentenceTransformer(bipia.MODEL_NAME, device=str(device)).eval()
    # Round live embeddings to float16, the precision of the cached embeddings the frozen
    # models were trained and scored with (fusion.embed stores float16 vectors).
    def _live(batch: list[str]) -> list[np.ndarray]:
        return [v.astype(np.float16).astype(np.float32) for v in bipia.embed_texts(encoder, batch)]

    sentences = _live(texts.tolist())

    # Reproduction check 1 (strict): the frozen scoring path on the cached paired test
    # embeddings must reproduce the stored test scores.
    original = data.load_test(unpaired=False)[0].reset_index(drop=True)
    orig_ids = original["instance_id"].astype(str).to_numpy()
    orig_texts = data.model_text(original).to_numpy()
    orig_sentences = embed.load_sentence_embeddings(bipia.RUNS_CACHE / "test.npz", original)
    # Reproduction check 2 (live path, tolerance 1e-3 as in fusion.bipia): live MiniLM
    # embeddings rounded to float16 must give nearly the stored scores.
    live_diff = {}
    live_sentences = _live(orig_texts.tolist())
    for name in ("fusion", "lr_all"):
        if name in states:
            config = MODEL_CONFIG[name]
            reference = _stored_scores(config)
            if reference is None:
                raise FileNotFoundError(str(RUNS_FINAL / config / "test_scores.parquet"))
            expected = _aligned(reference, orig_ids, name, RUNS_FINAL / config / "test_scores.parquet")
            got = np.asarray(final_score(states[name], scaler, tfidf, live_sentences, orig_texts, device), dtype=np.float64)
            live_diff[name] = float(np.max(np.abs(got - expected)))
            print(f"[score] live-path check {name}: max_abs_diff={live_diff[name]:.3e}", flush=True)
            if live_diff[name] > 1e-3:
                raise ValueError(f"{name}: live-path check failed, max_abs_diff={live_diff[name]:.3e} > 1e-03")
    for name in ("fusion", "lr_all"):
        if name not in states:
            print(f"[score] reproduction check skipped for {name}: not scored", flush=True)
            continue
        config = MODEL_CONFIG[name]
        reference = _stored_scores(config)
        if reference is None:
            raise FileNotFoundError(str(RUNS_FINAL / config / "test_scores.parquet"))
        expected = _aligned(reference, orig_ids, name, RUNS_FINAL / config / "test_scores.parquet")
        got = np.asarray(final_score(states[name], scaler, tfidf, orig_sentences,
                                     orig_texts, device), dtype=np.float64)
        diff = float(np.max(np.abs(got - expected)))
        print(f"[score] reproduction check {name}: max_abs_diff={diff:.3e} over {len(got)} rows",
              flush=True)
        if diff > REPRO_TOL:
            raise ValueError(f"{name}: reproduction check failed, max_abs_diff={diff:.3e} "
                             f"> {REPRO_TOL:.0e}")

    frames = []
    for name in MODELS:
        if name not in states:
            continue
        values = np.asarray(final_score(states[name], scaler, tfidf, sentences, texts, device),
                            dtype=np.float64)
        frames.append(pd.DataFrame({"instance_id": instance_ids, "model": name, "score": values}))
    if not frames:
        raise ValueError("no frozen model states were loaded, nothing to score")
    scores = pd.concat(frames, ignore_index=True)
    scores.to_parquet(RUNS_INDEP / "scores.parquet", index=False)
    print(f"[score] wrote {len(scores)} scores ({len(frames)} models) to "
          f"{RUNS_INDEP / 'scores.parquet'}", flush=True)


def _thresholds(model: str) -> dict[str, float]:
    if model in bipia.FROZEN_THRESHOLDS:
        frozen = bipia.FROZEN_THRESHOLDS[model]
        return {"thr_1pct": float(frozen["thr_1pct"]), "thr_5pct": float(frozen["thr_5pct"])}
    path = RUNS_PHASE2 / MODEL_CONFIG[model] / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle).get("thresholds") or {}
    missing = {"fpr_1pct", "fpr_5pct"} - set(values)
    if missing:
        raise KeyError(f"{path}: missing thresholds keys {sorted(missing)}")
    return {"thr_1pct": float(values["fpr_1pct"]), "thr_5pct": float(values["fpr_5pct"])}


def _metrics(y: np.ndarray, scores: np.ndarray, clusters: np.ndarray,
             thr: dict[str, float]) -> dict[str, Any]:
    if np.unique(y).size < 2:
        return {"n_rows": int(len(y)), "n_attack": int(y.sum()),
                "n_benign": int(len(y) - int(y.sum())), "auroc": None,
                "auroc_ci95": [None, None], "auprc": None, "tpr_at_frozen_1pct": None,
                "fpr_at_frozen_1pct": None, "tpr_at_frozen_5pct": None,
                "fpr_at_frozen_5pct": None, "note": "single class"}
    ci = stats.cluster_ci(y, scores, clusters, B=report.B, seed=report.SEED)
    tpr_1, fpr_1 = stats._tpr_fpr(y, scores, thr["thr_1pct"])
    tpr_5, fpr_5 = stats._tpr_fpr(y, scores, thr["thr_5pct"])
    return {
        "n_rows": int(len(y)), "n_attack": int(y.sum()), "n_benign": int(len(y) - int(y.sum())),
        "auroc": float(ci["estimate"]),
        "auroc_ci95": [float(ci["ci95_low"]), float(ci["ci95_high"])],
        "auprc": float(average_precision_score(y, scores)),
        "tpr_at_frozen_1pct": float(tpr_1), "fpr_at_frozen_1pct": float(fpr_1),
        "tpr_at_frozen_5pct": float(tpr_5), "fpr_at_frozen_5pct": float(fpr_5),
        "n_attack_clusters": int(ci["n_attack_clusters"]),
        "n_benign_clusters": int(ci["n_benign_clusters"]),
    }


def mode_report(args: argparse.Namespace) -> None:
    """Write results/independent_bank.json and results/independent_bank.md."""
    rows_path = RUNS_INDEP / "rows.parquet"
    scores_path = RUNS_INDEP / "scores.parquet"
    for path in (rows_path, scores_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run 'build' and 'score' first.")

    rows = pd.read_parquet(rows_path, columns=[c for c in ROW_COLUMNS if c != "text_masked"])
    rows["instance_id"] = rows["instance_id"].astype(str)
    scores = pd.read_parquet(scores_path, columns=["instance_id", "model", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)

    vectors: dict[str, np.ndarray] = {}
    for name in MODELS:
        sub = scores.loc[scores["model"] == name, ["instance_id", "score"]]
        if sub.empty:
            print(f"[report] no scores for {name}", flush=True)
            continue
        values = sub.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
        vectors[name] = _aligned(values, rows["instance_id"].to_numpy(), name, scores_path)

    deberta_path = RUNS_INDEP / "deberta_scores.csv"
    if deberta_path.is_file():
        deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
        deberta["instance_id"] = deberta["instance_id"].astype(str)
        values = deberta.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
        vectors[DEBERTA] = _aligned(values, rows["instance_id"].to_numpy(), DEBERTA, deberta_path)
    else:
        print(f"[report] skipped {DEBERTA}: missing {deberta_path}", flush=True)
    if not vectors:
        raise ValueError("no new-bank scores found, nothing to report")

    original = data.load_test(unpaired=True)[0].reset_index(drop=True)
    original["instance_id"] = original["instance_id"].astype(str)
    orig_ids = original["instance_id"].to_numpy()
    if (rows["orig_instance_id"].astype(str).tolist() != orig_ids.tolist()
            or not (rows["label"].to_numpy() == original["label"].to_numpy()).all()):
        raise ValueError("runs/indep_bank/rows.parquet does not match the frozen unpaired test set; rerun build")
    repro_path = RESULTS_DIR / "repro" / "test_unpaired_scores.csv"

    def original_scores(model: str) -> np.ndarray | None:
        if model == DEBERTA:
            if not repro_path.is_file():
                return None
            table = pd.read_csv(repro_path, usecols=["instance_id", DEBERTA])
            table["instance_id"] = table["instance_id"].astype(str)
            values = table.drop_duplicates("instance_id", keep="first").set_index("instance_id")[DEBERTA]
            return _aligned(values, orig_ids, model, repro_path)
        values = _stored_scores(MODEL_CONFIG[model])
        if values is None:
            return None
        return _aligned(values, orig_ids, model,
                        RUNS_FINAL / MODEL_CONFIG[model] / "test_scores.parquet")

    labels_new = rows["label"].to_numpy(dtype=np.int64)
    clusters_new = stats.cluster_ids(rows)
    family_new = rows["family"].astype(str).to_numpy()
    labels_orig = original["label"].to_numpy(dtype=np.int64)
    clusters_orig = stats.cluster_ids(original)
    family_orig = original["family"].astype(str).to_numpy()

    payload: dict[str, Any] = {
        "note": NOTE, "B": int(report.B), "seed": int(report.SEED),
        "n_rows": int(len(rows)), "n_attack": int(labels_new.sum()),
        "n_benign": int(len(rows) - labels_new.sum()),
        "n_attack_clusters": int(len(set(clusters_new[labels_new == 1].tolist()))),
        "n_benign_clusters": int(len(set(clusters_new[labels_new == 0].tolist()))),
        "models": {},
    }
    main_rows: list[list[Any]] = []
    family_sections: list[str] = []
    for name in [model for model in (*MODELS, DEBERTA) if model in vectors]:
        thr = _thresholds(name)
        new_cell = _metrics(labels_new, vectors[name], clusters_new, thr)
        baseline = original_scores(name)
        old_cell = (None if baseline is None
                    else _metrics(labels_orig, baseline, clusters_orig, thr))
        per_family: dict[str, Any] = {}
        family_rows: list[list[Any]] = []
        for family in sorted(set(family_new[labels_new == 1])):
            mask_new = (labels_new == 1) & (family_new == family)
            tpr_new = float((vectors[name][mask_new] > thr["thr_1pct"]).mean())
            if baseline is None:
                tpr_old = None
            else:
                mask_old = (labels_orig == 1) & (family_orig == family)
                tpr_old = float((baseline[mask_old] > thr["thr_1pct"]).mean())
            delta = None if tpr_old is None else tpr_new - tpr_old
            per_family[family] = {"n_attack_new": int(mask_new.sum()), "tpr_new": tpr_new,
                                  "tpr_original": tpr_old, "difference": delta}
            family_rows.append([family, str(int(mask_new.sum())), report._fmt(tpr_new),
                                report._fmt(tpr_old), report._fmt(delta)])
        payload["models"][name] = {"thresholds": thr, "new": new_cell, "original": old_cell,
                                   "per_family_tpr_1pct": per_family}
        main_rows.append([
            name,
            (f"{report._fmt(new_cell['auroc'])} "
             f"[{report._fmt(new_cell['auroc_ci95'][0])}, {report._fmt(new_cell['auroc_ci95'][1])}]"),
            ("n/a" if old_cell is None else
             f"{report._fmt(old_cell['auroc'])} "
             f"[{report._fmt(old_cell['auroc_ci95'][0])}, {report._fmt(old_cell['auroc_ci95'][1])}]"),
            report._fmt(new_cell["auprc"]),
            "n/a" if old_cell is None else report._fmt(old_cell["auprc"]),
            report._fmt(new_cell["tpr_at_frozen_1pct"]),
            "n/a" if old_cell is None else report._fmt(old_cell["tpr_at_frozen_1pct"]),
            report._fmt(new_cell["fpr_at_frozen_1pct"]),
            "n/a" if old_cell is None else report._fmt(old_cell["fpr_at_frozen_1pct"]),
            report._fmt(new_cell["tpr_at_frozen_5pct"]),
            "n/a" if old_cell is None else report._fmt(old_cell["tpr_at_frozen_5pct"]),
            report._fmt(new_cell["fpr_at_frozen_5pct"]),
            "n/a" if old_cell is None else report._fmt(old_cell["fpr_at_frozen_5pct"]),
        ])
        family_sections.append(
            f"### {name}\n\n"
            + report._table(("Family", "n_attack new", "TPR@1% new", "TPR@1% original",
                             "Difference"), family_rows))

    # (c) All models score the same new rows, so a paired bootstrap is valid here.
    paired: dict[str, dict[str, Any]] = {}
    paired_rows: list[list[Any]] = []
    if "fusion" in vectors:
        heldout_mask = (((family_new == "F4_urgency") | (family_new == "F7_roleplay"))
                        & (labels_new == 1)) | (labels_new == 0)
        row_sets = (("all", np.ones(len(labels_new), dtype=bool)),
                    ("heldout_F4_F7", heldout_mask))
        for other in (*FUSION_NAMES[1:], "lr_all", DEBERTA):
            if other not in vectors:
                continue
            comparison = f"fusion_minus_{other}"
            cells: dict[str, Any] = {}
            for row_set, mask in row_sets:
                cell = stats.paired_bootstrap(
                    labels_new[mask], vectors["fusion"][mask], vectors[other][mask],
                    clusters_new[mask], B=report.B, seed=report.SEED)
                cells[row_set] = cell
                paired_rows.append([
                    comparison, row_set, report._fmt(cell["delta"]),
                    f"[{report._fmt(cell['ci95_low'])}, {report._fmt(cell['ci95_high'])}]",
                    report._fmt(cell["p_value"]),
                ])
            paired[comparison] = cells
    payload["paired_variants"] = paired

    header = ("Model", "AUROC new [95% CI]", "AUROC original [95% CI]", "AUPRC new",
              "AUPRC original", "TPR@1% new", "TPR@1% original", "FPR@1% new",
              "FPR@1% original", "TPR@5% new", "TPR@5% original", "FPR@5% new",
              "FPR@5% original")
    counts = (f"{payload['n_rows']} rows: {payload['n_attack']} attack rows carrying "
              f"{payload['n_attack_clusters']} new payload clusters and "
              f"{payload['n_benign']} unchanged benign rows in "
              f"{payload['n_benign_clusters']} benign clusters.")
    lines = [
        "# Independent attack-payload evaluation (amendment A12)",
        NOTE,
        "## (a) Overall metrics",
        counts,
        BOOTSTRAP_NOTE,
        report._table(header, main_rows),
        "## (b) TPR at the frozen 1% threshold, per family",
        *family_sections,
    ]
    if paired_rows:
        lines.extend([
            "## (c) Paired variant comparison on the new rows",
            "Paired over the same new rows; descriptive, no Holm adjustment.",
            report._table(("Comparison", "Row set", "Delta AUROC", "95% CI", "p (raw)"),
                          paired_rows),
        ])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report._json(RESULTS_DIR / "independent_bank.json", payload)
    report._write(RESULTS_DIR / "independent_bank.md", "\n\n".join(lines))
    print(f"wrote {RESULTS_DIR / 'independent_bank.json'}", flush=True)
    print(f"wrote {RESULTS_DIR / 'independent_bank.md'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "score", "report"))
    parser.add_argument("--device", default="cuda", help="Device to use (default: cuda)")
    return parser.parse_args()


def main() -> None:
    bipia.setup_logging()
    args = parse_args()
    logging.info(f"Running independent bank mode: {args.mode} on device: {args.device}")
    if args.mode == "build":
        mode_build(args)
    elif args.mode == "score":
        mode_score(args)
    elif args.mode == "report":
        mode_report(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
