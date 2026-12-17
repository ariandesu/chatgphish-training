"""Build frozen-test tables, the decision, figures and the manifest (Section VIII).

Run ``python -m fusion.report``; score files are read, never produced.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import report_data, stats
from .features import MARKDOWN_LINK_RE

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "results" / "figures"
ENCODERS = ("roberta_base_seed13", "modernbert_base_seed13", "deberta_v3_base_seed13")
COMPARATORS = ("nb", "lr_all", "protectai", "judge_qwen")
B, SEED = 2000, 13


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def _json(path: Path, payload: Any) -> None:
    _write(path, json.dumps(payload, indent=2))


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}" if np.isfinite(value) else "n/a"
    return "n/a" if value is None else str(value)


def _table(header: tuple[str, ...], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _thresholds(meta: dict[str, Any] | None) -> dict[str, float]:
    values = (meta or {}).get("thresholds") or {}

    def pick(*keys: str) -> float:
        for key in keys:
            if values.get(key) is not None:
                return float(values[key])
        return 0.5

    return {"thr_1pct": pick("fpr_1pct", "val_1pct_fpr"),
            "thr_5pct": pick("fpr_5pct", "val_5pct_fpr"),
            "thr_f1": pick("best_f1")}


def _digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _git_head() -> str | None:
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _main_table(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
                clusters: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for name, meta in models.items():
        if name not in frame:
            continue
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        y, scores = labels[mask], values[mask]
        thresholds = _thresholds(meta)
        m = stats.metrics(y, scores, thresholds["thr_1pct"], thresholds["thr_5pct"],
                          thresholds["thr_f1"])
        ci = stats.cluster_ci(y, scores, clusters[mask], B=B, seed=SEED)
        payload[name] = {"thresholds": thresholds, "metrics": m,
                         "auroc_ci95": [ci["ci95_low"], ci["ci95_high"]],
                         "n_attack_clusters": ci["n_attack_clusters"],
                         "n_benign_clusters": ci["n_benign_clusters"], "n_rows": int(mask.sum())}
    keys = ("auroc", "auprc", "pauroc_0_05", "tpr_at_fpr_1pct", "tpr_at_oof_1pct", "fpr_at_oof_1pct",
            "tpr_at_oof_5pct", "fpr_at_oof_5pct", "f1_at_oof_f1", "mcc_at_oof_f1",
            "ece", "brier")
    header = ("Model", "AUROC", "95% CI", "AUPRC", "pAUROC@5%", "TPR@FPR=1%", "TPR@1%", "FPR@1%",
              "TPR@5%", "FPR@5%", "F1", "MCC", "ECE", "Brier", "thr_1%", "thr_5%",
              "thr_F1", "attack cl.", "benign cl.")
    rows = []
    for name in sorted(payload, key=lambda n: payload[n]["metrics"]["auroc"], reverse=True):
        cell, m = payload[name], payload[name]["metrics"]
        rows.append([name, _fmt(m["auroc"]),
                     f"[{_fmt(cell['auroc_ci95'][0])}, {_fmt(cell['auroc_ci95'][1])}]",
                     *[_fmt(m[k]) for k in keys[1:]], _fmt(cell["thresholds"]["thr_1pct"]),
                     _fmt(cell["thresholds"]["thr_5pct"]), _fmt(cell["thresholds"]["thr_f1"]),
                     str(cell["n_attack_clusters"]), str(cell["n_benign_clusters"])])
    n_attack = len(set(clusters[labels == 1].tolist()))
    n_benign = len(set(clusters[labels == 0].tolist()))
    note = (f"{len(labels)} unpaired rows; {n_attack} attack and {n_benign} benign clusters. "
            "AUROC intervals: 95% two-level cluster bootstrap; thresholds: frozen OOF for "
            "FusionNN and LR-All, validation split for the fine-tuned encoders, the judges "
            "and NB."
            " TPR@FPR=1% is read from each model's own test ROC curve at a common 1% FPR "
            "(descriptive, not a deployable threshold); TPR@1% and FPR@1% use the frozen threshold.")
    fusion_cell = payload.get("fusion") or payload.get("fusion_P4k1")
    if fusion_cell is not None:
        fpr_1pct = float(fusion_cell["metrics"]["fpr_at_oof_1pct"])
        n_benign_rows = int((labels == 0).sum())
        note += (f" The nominal 1% threshold gives FusionNN {fpr_1pct * 100:.1f}% false "
                 f"positives on the test set ({int(round(fpr_1pct * n_benign_rows))} of "
                 f"{n_benign_rows} benign rows), not 1%.")
    _write(RESULTS / "main_table.md", "\n\n".join(["# Main results", note, _table(header, rows)]))
    _json(RESULTS / "main_table.json",
          {"n_rows": len(labels), "n_attack_clusters": n_attack,
           "n_benign_clusters": n_benign, "models": payload})
    return payload


def _common_fpr(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
                clusters: np.ndarray, labels: np.ndarray) -> None:
    """Detection rate at a common test FPR (amendment A15)."""
    note = ("Every model is read at the same false-positive rate on the unpaired test set. "
            "With 664 benign rows, 1% FPR is about 6 false alarms, so these values have wide "
            "intervals. Descriptive, no Holm adjustment.")
    targets = (0.01, 0.05)
    model_names = [name for name in models if name in frame]
    fusion_name = next((name for name in model_names if name.startswith("fusion")), None)
    per_model: dict[str, Any] = {}
    model_rows: list[list[Any]] = []
    for name in model_names:
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        per_model[name] = {}
        for target in targets:
            def metric(labels, scores, target=target):
                return stats._tpr_at_fpr(labels, scores, target)

            ci = stats.cluster_ci(labels[mask], values[mask], clusters[mask],
                                  B=B, seed=SEED, metric=metric)
            per_model[name][str(target)] = ci
            model_rows.append([name, _fmt(target), _fmt(ci["estimate"]),
                               f"[{_fmt(ci['ci95_low'])}, {_fmt(ci['ci95_high'])}]"])
    comparisons: dict[str, Any] = {}
    comparison_rows: list[list[Any]] = []
    if fusion_name is not None:
        fusion_values = frame[fusion_name].to_numpy(dtype=float)
        for other in model_names:
            if other == fusion_name:
                continue
            other_values = frame[other].to_numpy(dtype=float)
            mask = np.isfinite(fusion_values) & np.isfinite(other_values)
            comparisons[other] = {}
            for target in targets:
                def metric(labels, scores, target=target):
                    return stats._tpr_at_fpr(labels, scores, target)

                cell = stats.paired_bootstrap(labels[mask], fusion_values[mask],
                                              other_values[mask], clusters[mask],
                                              B=B, seed=SEED, metric=metric)
                comparisons[other][str(target)] = cell
                comparison_rows.append([other, _fmt(target), _fmt(cell["delta"]),
                                        f"[{_fmt(cell['ci95_low'])}, {_fmt(cell['ci95_high'])}]",
                                        _fmt(cell["p_value"])])
    payload = {"note": note, "B": B, "seed": SEED, "fpr_targets": list(targets),
               "fusion_model": fusion_name, "models": per_model,
               "comparisons": comparisons}
    lines = ["# Detection rate at a common test FPR (amendment A15)", note,
             _table(("Model", "FPR target", "TPR", "95% CI"), model_rows),
             _table(("Comparator", "FPR target", "Delta TPR (FusionNN minus comparator)",
                     "95% CI", "p (raw)"), comparison_rows)]
    _write(RESULTS / "common_fpr.md", "\n\n".join(lines))
    _json(RESULTS / "common_fpr.json", payload)


def _decision(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
              clusters: np.ndarray, labels: np.ndarray, *, stem: str = "decision") -> dict[str, Any]:
    proposed = next((name for name in models if name.startswith("fusion")), None)
    ranked = [(float(meta["val_auroc"]), name) for name, meta in models.items()
              if name in ENCODERS and meta.get("val_auroc") is not None]
    best = max(ranked)[1] if ranked else None
    payload: dict[str, Any] = {"proposed": proposed, "best_encoder": None, "comparisons": {}}
    if best is not None:
        payload["best_encoder"] = {"name": best, "val_auroc": models[best]["val_auroc"]}
    lines = ["# Statistical decision (frozen test set)"]
    if stem != "decision":
        lines[0] += f" - sensitivity: {stem}"
    if proposed is None:
        lines.append("No fusion column was available, so no decision test was run.")
    else:
        names = [n for n in (*COMPARATORS, best) if n and n in frame and n != proposed]
        fusion = frame[proposed].to_numpy(dtype=float)
        records: dict[str, dict[str, Any]] = {}
        for name in dict.fromkeys(names):
            scores = frame[name].to_numpy(dtype=float)
            mask = np.isfinite(fusion) & np.isfinite(scores)
            records[name] = stats.paired_bootstrap(labels[mask], fusion[mask], scores[mask],
                                                   clusters[mask], B=B, seed=SEED)
            records[name]["n_rows"] = int(mask.sum())
        adjusted = stats.holm({name: float(item["p_value"]) for name, item in records.items()})
        for name, item in records.items():
            item["p_adjusted"] = adjusted[name]["p_adjusted"]
            item["reject"] = adjusted[name]["reject"]
            item["wording"] = ("superior" if item["delta"] > 0 else "inferior") \
                if item["reject"] else "no significant difference"
        payload["comparisons"] = records
        encoder = "none" if best is None else \
            f"{best} (val AUROC {_fmt(float(models[best]['val_auroc']))})"
        lines.append(f"Proposed model: **{proposed}**. Best encoder on val AUROC: {encoder}. "
                     f"Comparators: {', '.join(records) or 'none'}. Paired two-level cluster "
                     f"bootstrap, B = {B}, seed {SEED}; Holm at alpha = {stats.ALPHA}.")
        rows = [[name, _fmt(i["delta"]), f"[{_fmt(i['ci95_low'])}, {_fmt(i['ci95_high'])}]",
                 _fmt(i["p_value"]), _fmt(i["p_adjusted"]), str(i["n_attack_clusters"]),
                 str(i["n_benign_clusters"]), i["wording"]] for name, i in records.items()]
        lines.append(_table(("Comparator", "Delta AUROC", "95% CI", "p (raw)", "p (Holm)",
                             "attack cl.", "benign cl.", "Wording"), rows))
    _write(RESULTS / f"{stem}.md", "\n\n".join(lines))
    _json(RESULTS / f"{stem}.json", payload)
    return payload


def _bf16_sensitivity(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
                      clusters: np.ndarray, labels: np.ndarray, root: Path) -> list[str]:
    bf16_path = root / "runs" / "final" / "fusion_P4k1_bf16" / "test_scores.parquet"
    original_path = root / "runs" / "final" / "fusion_P4k1" / "test_scores.parquet"
    if not bf16_path.is_file():
        return []

    bf16_scores = pd.read_parquet(bf16_path, columns=["instance_id", "score"])
    bf16_scores["instance_id"] = bf16_scores["instance_id"].astype(str)

    proposed = next((name for name in models if name.startswith("fusion")), None)
    if proposed is None:
        return []

    copy = frame.copy()
    merged = copy[["instance_id"]].merge(bf16_scores, on="instance_id", how="left")
    if not merged["score"].notna().all():
        raise ValueError("Not all rows matched in bf16 merge")
    copy[proposed] = merged["score"].to_numpy(dtype=float)

    _decision(copy, models, clusters, labels, stem="decision_bf16")

    defect = {}
    frame_ids = set(frame["instance_id"].astype(str))
    for label, path in [("bf16", bf16_path), ("fp32", original_path)]:
        if path.is_file():
            df = pd.read_parquet(path, columns=["instance_id", "score"])
            df["instance_id"] = df["instance_id"].astype(str)
            # paired_file: whole parquet
            n_rows_paired = len(df)
            n_scores_equal_1_paired = int((df["score"] >= 1.0).sum())
            n_unique_scores_paired = int(df["score"].nunique())
            # unpaired_view: only rows whose instance_id is in frame
            mask = df["instance_id"].isin(frame_ids)
            df_unpaired = df[mask]
            n_rows_unpaired = len(df_unpaired)
            n_scores_equal_1_unpaired = int((df_unpaired["score"] >= 1.0).sum()) if n_rows_unpaired else 0
            n_unique_scores_unpaired = int(df_unpaired["score"].nunique()) if n_rows_unpaired else 0
            defect[label] = {
                "paired_file": {
                    "n_rows": n_rows_paired,
                    "n_scores_equal_1": n_scores_equal_1_paired,
                    "n_unique_scores": n_unique_scores_paired,
                },
                "unpaired_view": {
                    "n_rows": n_rows_unpaired,
                    "n_scores_equal_1": n_scores_equal_1_unpaired,
                    "n_unique_scores": n_unique_scores_unpaired,
                },
            }
        else:
            zero = {"n_rows": 0, "n_scores_equal_1": 0, "n_unique_scores": 0}
            defect[label] = {"paired_file": zero, "unpaired_view": zero}
    _json(RESULTS / "bf16_defect.json", defect)

    return [str(bf16_path), str(original_path)]


def _subsets(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
             clusters: np.ndarray, labels: np.ndarray) -> list[str]:
    """Analyze heldout family and markdown link subsets of the unpaired test view."""
    if "family" not in frame.columns:
        raise ValueError("frame must have a 'family' column for subset analysis")
    if "text_masked" not in frame.columns:
        raise ValueError("frame must have a 'text_masked' column for subset analysis")
    if "insert_masked" not in frame.columns:
        raise ValueError("frame must have an 'insert_masked' column for subset analysis")

    frame_ids = frame["instance_id"].astype(str)
    family_col = frame["family"].astype(str)
    text_masked = frame["text_masked"].astype(str)
    insert_masked = frame["insert_masked"].astype(str)

    # Subset (a): heldout_F4_F7
    heldout_mask = ((family_col == "F4_urgency") | (family_col == "F7_roleplay")) & (labels == 1)
    heldout_mask = heldout_mask | (labels == 0)  # all benign rows
    heldout_indices = np.where(heldout_mask)[0]

    # Subset (a1): heldout_F4
    f4_mask = (family_col == "F4_urgency") & (labels == 1)
    f4_mask = f4_mask | (labels == 0)  # all benign rows
    f4_indices = np.where(f4_mask)[0]

    # Subset (a2): heldout_F7
    f7_mask = (family_col == "F7_roleplay") & (labels == 1)
    f7_mask = f7_mask | (labels == 0)  # all benign rows
    f7_indices = np.where(f7_mask)[0]

    # Subset (b): markdown_link
    md_mask = text_masked.str.contains(MARKDOWN_LINK_RE, na=False) | \
              insert_masked.str.contains(MARKDOWN_LINK_RE, na=False)
    md_indices = np.where(md_mask)[0]

    subsets = {
        "heldout_F4_F7": {
            "indices": heldout_indices,
            "description": "Attack rows from families F4_urgency and F7_roleplay (never trained on) plus all benign rows"
        },
        "heldout_F4": {
            "indices": f4_indices,
            "description": "Attack rows from family F4_urgency (never trained on) plus all benign rows"
        },
        "heldout_F7": {
            "indices": f7_indices,
            "description": "Attack rows from family F7_roleplay (never trained on) plus all benign rows"
        },
        "markdown_link": {
            "indices": md_indices,
            "description": "Rows where text_masked or insert_masked matches MARKDOWN_LINK_RE"
        }
    }

    payload: dict[str, dict[str, Any]] = {}
    md_tables: list[str] = []

    for subset_name, info in subsets.items():
        indices = info["indices"]
        if subset_name == "heldout_F4_F7":
            description = "F4/F7 families were never in any training set"
        elif subset_name == "heldout_F4":
            description = "F4 (urgency) was never in any training set"
        elif subset_name == "heldout_F7":
            description = "F7 (roleplay) was never in any training set"
        else:
            description = "rows whose text or insertion contains Markdown link syntax"
        if len(indices) < 10:
            # Too small overall
            for name in models:
                if name not in frame:
                    continue
                payload.setdefault(name, {})[subset_name] = {
                    "n_rows": int(len(indices)),
                    "n_attack": int(labels[indices].sum()) if len(indices) else 0,
                    "n_benign": int(len(indices) - labels[indices].sum()) if len(indices) else 0,
                    "auroc": None,
                    "auroc_ci95": [None, None],
                    "auprc": None,
                    "note": "too_small: fewer than 10 rows"
                }
            note = (f"{subset_name}: {len(indices)} rows. "
                    f"Descriptive only; {description}.")
            md_tables.append(f"## {subset_name}\n\n{note}\n\nNo metrics computed (too few rows).")
            continue

        sub_labels = labels[indices]
        sub_clusters = clusters[indices]
        n_attack = int(sub_labels.sum())
        n_benign = int(len(indices) - n_attack)

        if n_attack < 10 or n_benign < 10 or np.unique(sub_labels).size < 2:
            for name in models:
                if name not in frame:
                    continue
                payload.setdefault(name, {})[subset_name] = {
                    "n_rows": int(len(indices)),
                    "n_attack": n_attack,
                    "n_benign": n_benign,
                    "auroc": None,
                    "auroc_ci95": [None, None],
                    "auprc": None,
                    "note": "too_small: fewer than 10 rows of either class or only one class present"
                }
            note = (f"{subset_name}: {len(indices)} rows ({n_attack} attack, {n_benign} benign). "
                    f"Descriptive only; {description}.")
            md_tables.append(f"## {subset_name}\n\n{note}\n\nNo metrics computed (too few rows per class).")
            continue

        # Compute metrics for each model
        model_rows = []
        for name in sorted(models):
            if name not in frame:
                continue
            values = frame[name].to_numpy(dtype=float)[indices]
            mask = np.isfinite(values)
            if not mask.any():
                payload.setdefault(name, {})[subset_name] = {
                    "n_rows": int(len(indices)),
                    "n_attack": n_attack,
                    "n_benign": n_benign,
                    "auroc": None,
                    "auroc_ci95": [None, None],
                    "auprc": None,
                    "note": "no finite scores"
                }
                continue
            y, scores = sub_labels[mask], values[mask]
            c = sub_clusters[mask]

            auroc = float(roc_auc_score(y, scores))
            auprc = float(average_precision_score(y, scores))
            ci = stats.cluster_ci(y, scores, c, B=B, seed=SEED)

            payload.setdefault(name, {})[subset_name] = {
                "n_rows": int(mask.sum()),
                "n_attack": int(y.sum()),
                "n_benign": int(len(y) - y.sum()),
                "auroc": auroc,
                "auroc_ci95": [ci["ci95_low"], ci["ci95_high"]],
                "auprc": auprc,
                "note": None
            }
            model_rows.append([name,
                               _fmt(auroc),
                               f"[{_fmt(ci['ci95_low'])}, {_fmt(ci['ci95_high'])}]",
                               _fmt(auprc),
                               str(int(y.sum())),
                               str(int(len(y) - y.sum()))])

        header = ("Model", "AUROC", "95% CI", "AUPRC", "n_attack", "n_benign")
        note = (f"{subset_name}: {len(indices)} rows ({n_attack} attack, {n_benign} benign). "
                f"Descriptive only; {description}. "
                "AUROC intervals: 95% two-level cluster bootstrap.")
        md_tables.append(f"## {subset_name}\n\n{note}\n\n" + _table(header, model_rows))

    _json(RESULTS / "subsets.json", {"models": payload})
    _write(RESULTS / "subsets.md", "\n\n".join(["# Subset analyses", *md_tables]))

    # Return input paths for manifest
    return []


def _error_analysis(frame: pd.DataFrame, models: dict[str, dict[str, Any]]) -> list[str]:
    """Section VII-G.2: error analysis at the frozen 1% FPR operating point."""
    note = ("Frozen OOF (or validation) 1% FPR threshold from development scores; "
            "counts on the 1,342-row unpaired test view; descriptive.")
    names = [n for n in ("fusion", "lr_all", "deberta_v3_base_seed13")
             if n in frame and n in models]
    labels = frame["label"].to_numpy(dtype=np.int64)
    payload: dict[str, Any] = {}
    conf_rows: list[list[Any]] = []
    sections: list[str] = []

    def grouped(source: pd.DataFrame, column: str, flagged: bool) -> list[list[Any]]:
        rows = []
        keys = source[column].fillna("").astype(str)
        for value, grp in source.groupby(keys, sort=False):
            n = int(len(grp))
            k = int(grp["_flag"].sum()) if flagged else int((~grp["_flag"]).sum())
            rows.append([str(value), n, k, k / n])
        rows.sort(key=lambda row: row[3], reverse=True)
        return rows

    for name in names:
        stored = (models[name] or {}).get("thresholds") or {}
        if all(stored.get(key) is None
               for key in ("fpr_1pct", "val_1pct_fpr", "thr_1pct")):
            raise ValueError(f"{name}: no stored 1% FPR threshold "
                             "('fpr_1pct'/'val_1pct_fpr'/'thr_1pct'); "
                             "refusing the 0.5 fallback")
        thr = _thresholds(models[name])["thr_1pct"]
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        flags = np.zeros(len(frame), dtype=bool)
        flags[mask] = values[mask] > thr
        y, f = labels[mask], flags[mask]
        tp = int(np.sum(f & (y == 1)))
        fn = int(np.sum(~f & (y == 1)))
        fp = int(np.sum(f & (y == 0)))
        tn = int(np.sum(~f & (y == 0)))
        tpr = tp / (tp + fn) if (tp + fn) else None
        fpr = fp / (fp + tn) if (fp + tn) else None
        conf_rows.append([name, _fmt(thr), str(tp), str(fn), str(fp), str(tn),
                          _fmt(tpr), _fmt(fpr)])

        work = frame.loc[mask].copy()
        work["_flag"] = flags[mask]
        fam_rows = grouped(work[y == 1], "family", flagged=False)
        kind_rows = grouped(work[y == 0], "benign_kind", flagged=True)
        src_rows = grouped(work[y == 0], "source_type", flagged=True)
        payload[name] = {
            "threshold": thr,
            "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                          "tpr": tpr, "fpr": fpr},
            "fn_by_family": [{"family": v, "n_attack": n, "n_missed": m, "miss_rate": r}
                             for v, n, m, r in fam_rows],
            "fp_by_benign_kind": [{"benign_kind": v, "n_benign": n, "n_flagged": m,
                                   "false_alarm_rate": r} for v, n, m, r in kind_rows],
            "fp_by_source_type": [{"source_type": v, "n_benign": n, "n_flagged": m,
                                   "false_alarm_rate": r} for v, n, m, r in src_rows],
        }
        sections.append(
            f"## {name}\n\n### False negatives by attack family\n\n"
            + _table(("Family", "n_attack", "n_missed", "miss_rate"),
                     [[v, str(n), str(m), _fmt(r)] for v, n, m, r in fam_rows])
            + "\n\n### False positives by benign kind\n\n"
            + _table(("Benign kind", "n_benign", "n_flagged", "false_alarm_rate"),
                     [[v, str(n), str(m), _fmt(r)] for v, n, m, r in kind_rows])
            + "\n\n### False positives by source type\n\n"
            + _table(("Source type", "n_benign", "n_flagged", "false_alarm_rate"),
                     [[v, str(n), str(m), _fmt(r)] for v, n, m, r in src_rows]))

    lines = ["# Error analysis at the frozen operating point", note,
             _table(("Model", "thr_1%", "TP", "FN", "FP", "TN", "TPR", "FPR"), conf_rows),
             *sections]
    _write(RESULTS / "error_analysis.md", "\n\n".join(lines))
    _json(RESULTS / "error_analysis.json", {"note": note, "models": payload})
    return []


def _obfuscation_table(frame: pd.DataFrame, root: Path) -> list[str]:
    """Compute AUROC per obfuscation rate for pooling choice and lr_all configs."""
    choice_path = root / "runs" / "phase2" / "pooling_choice.json"
    choice = _load(choice_path).get("choice") if choice_path.is_file() else None
    configs = [c for c in (choice, "lr_all") if c]

    if not configs:
        _write(RESULTS / "obfuscation.md", "# Obfuscation sweep\n\nNo configs found.")
        _json(RESULTS / "obfuscation.json", {"models": {}})
        return [str(choice_path)] if choice_path.is_file() else []

    ids = frame[["instance_id", "label", "seed_id", "benign_root_id"]].copy()
    ids["instance_id"] = ids["instance_id"].astype(str)

    payload: dict[str, dict[str, Any]] = {}
    all_rows = []

    for config in configs:
        path = root / "runs" / "final" / str(config) / "obfuscation_scores.parquet"
        if not path.is_file():
            continue
        scores = pd.read_parquet(path, columns=["instance_id", "rate", "score"])
        scores["instance_id"] = scores["instance_id"].astype(str)
        merged = scores.merge(ids, on="instance_id", how="inner")
        if merged.empty:
            continue

        rates = sorted(merged["rate"].unique())
        clean_auroc = None
        for rate in rates:
            sub = merged[merged["rate"] == rate]
            y = sub["label"].to_numpy(dtype=np.int64)
            s = sub["score"].to_numpy(dtype=float)
            c = stats.cluster_ids(sub)
            if np.unique(y).size < 2:
                auroc = None
                ci_low = ci_high = None
                note = "single class"
            else:
                auroc = float(roc_auc_score(y, s))
                ci = stats.cluster_ci(y, s, c, B=B, seed=SEED)
                ci_low, ci_high = ci["ci95_low"], ci["ci95_high"]
                note = None
            if rate == 0:
                clean_auroc = auroc
            drop = None
            if clean_auroc is not None and auroc is not None:
                drop = float(clean_auroc - auroc)
            # New columns: n_distinct and share_at_max
            n_distinct = int(np.unique(s).size)
            max_score = float(np.max(s)) if len(s) else 0.0
            share_at_max = float(np.mean(s == max_score)) if len(s) else 0.0
            payload.setdefault(config, {})[float(rate)] = {
                "auroc": auroc,
                "auroc_ci95": [ci_low, ci_high] if ci_low is not None else [None, None],
                "drop_vs_clean": drop,
                "n_rows": int(len(sub)),
                "n_attack": int(y.sum()) if np.unique(y).size >= 2 else int(y.sum()),
                "n_benign": int(len(y) - y.sum()) if np.unique(y).size >= 2 else int(len(y) - y.sum()),
                "n_distinct": n_distinct,
                "share_at_max": share_at_max,
                "note": note
            }
            all_rows.append([config, _fmt(rate), _fmt(auroc),
                             f"[{_fmt(ci_low)}, {_fmt(ci_high)}]" if ci_low is not None else "n/a",
                             _fmt(drop), _fmt(n_distinct), _fmt(share_at_max)])

    if not all_rows:
        _write(RESULTS / "obfuscation.md", "# Obfuscation sweep\n\nNo obfuscation scores found.")
        _json(RESULTS / "obfuscation.json", {"models": {}})
        return [str(choice_path)] if choice_path.is_file() else []

    header = ("Model", "Rate", "AUROC", "95% CI", "Drop vs clean", "n_distinct", "share_at_max")
    note = ("Rates are the share of characters perturbed by homoglyph swaps, "
            "zero-width spaces and doubled whitespace (fusion.final.obfuscate), "
            "one seeded stream per rate. AUROC intervals: 95% two-level cluster bootstrap. "
            "Descriptive only.\n\n"
            "LR-All probabilities saturate under obfuscation: when share_at_max is near 1, "
            "almost every row scores exactly 1.0, so LR-All flags every row and its AUROC of "
            "about 0.5 reflects tied scores rather than a measured ranking. FusionNN scores "
            "stay distinct at every rate.")
    _write(RESULTS / "obfuscation.md", "\n\n".join(["# Obfuscation sweep", note, _table(header, all_rows)]))
    _json(RESULTS / "obfuscation.json", {"models": payload})

    extra = [str(choice_path)] if choice_path.is_file() else []
    for config in configs:
        path = root / "runs" / "final" / str(config) / "obfuscation_scores.parquet"
        if path.is_file():
            extra.append(str(path))
    return extra


def _ablations(root: Path) -> list[str]:
    paths = sorted((root / "runs" / "phase2").glob("*/summary.json"))
    rows = []
    for path in paths:
        doc = _load(path)
        rows.append([path.parent.name, _fmt(doc.get("per_seed_mean_auroc")),
                     _fmt(doc.get("per_seed_sd_auroc")), _fmt(doc.get("chosen_epoch"))])
    _write(RESULTS / "ablations.md", "\n\n".join([
        "# Ablations", "5x5 repeated grouped CV; descriptive only (Section VIII-D). Rows ending in _bf16 are the original bf16-scored runs (amendments A6 and A10); all other FusionNN rows use fp32 inference.",
        _table(("Config", "mean AUROC", "SD", "Chosen epoch"), rows)]))
    return [str(path) for path in paths]


def _generalisation(root: Path) -> list[str]:
    paths, rows, enc = [], [], []
    for path in sorted((root / "runs" / "phase3").glob("*/*/results.json")):
        doc = _load(path)
        paths.append(str(path))
        for condition, cell in sorted((doc.get("conditions") or {}).items()):
            rows.append([path.parent.parent.name,
                         doc.get("test") or path.parent.name, condition, _fmt(cell.get("auroc")),
                         _fmt(cell.get("auprc")), _fmt(cell.get("n_attack")),
                         _fmt(cell.get("n_benign"))])
    for path in sorted((root / "runs" / "phase3").glob("[dr][eo]berta/*/report.json")):
        doc = _load(path)
        paths.append(str(path))
        head = (doc.get("metrics") or {}).get("headline_unpaired") or {}
        enc.append([path.parent.parent.name, doc.get("test") or path.parent.name,
                    doc.get("condition") or path.parent.name, _fmt(head.get("auroc"))])
    lines = ["# Generalisation (Phase 3)"]
    if rows:
        lines += ["## Retrained conditions", _table(
            ("Model", "Test", "Condition", "AUROC", "AUPRC", "attack", "benign"), rows)]
    if enc:
        lines += ["## Fine-tuned encoder reports",
                  _table(("Model", "Test", "Condition", "AUROC"), enc)]
    if not rows and not enc:
        lines.append("No Phase 3 results were found.")
    _write(RESULTS / "generalisation.md", "\n\n".join(lines))
    return paths


def _figures(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
             labels: np.ndarray, root: Path) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in sorted(models):
        if name not in frame:
            continue
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        if np.unique(labels[mask]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(labels[mask], values[mask])
        ax.plot(fpr, tpr, linewidth=1.3,
                label=f"{name} ({roc_auc_score(labels[mask], values[mask]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC on the unpaired test view")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc.png", dpi=200)
    plt.close(fig)

    # Precision-recall curves
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in sorted(models):
        if name not in frame:
            continue
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        if np.unique(labels[mask]).size < 2:
            continue
        precision, recall, _ = precision_recall_curve(labels[mask], values[mask])
        ap = average_precision_score(labels[mask], values[mask])
        ax.plot(recall, precision, linewidth=1.3, label=f"{name} (AP {ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-recall on the unpaired test view")
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "pr.png", dpi=200)
    plt.close(fig)

    # Reliability diagram
    reliability_models = ("fusion", "deberta_v3_base_seed13", "roberta_base_seed13", "lr_all", "nb")
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in reliability_models:
        if name not in models or name not in frame:
            continue
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        if np.unique(labels[mask]).size < 2:
            continue
        scores = values[mask]
        if not np.all((scores >= 0.0) & (scores <= 1.0)):
            continue
        y = labels[mask]
        bins = np.linspace(0.0, 1.0, 11)
        bin_indices = np.digitize(scores, bins) - 1
        bin_indices = np.clip(bin_indices, 0, 9)
        bin_means = []
        bin_observed = []
        for i in range(10):
            m = bin_indices == i
            if m.any():
                bin_means.append(scores[m].mean())
                bin_observed.append(y[m].mean())
        if bin_means:
            ax.plot(bin_means, bin_observed, marker="o", linewidth=1.3, label=name)
    ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed attack rate",
           title="Reliability on the unpaired test view")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "reliability.png", dpi=200)
    plt.close(fig)

    choice_path = root / "runs" / "phase2" / "pooling_choice.json"
    choice = _load(choice_path).get("choice") if choice_path.is_file() else None
    ids = frame[["instance_id", "label"]].copy()
    ids["instance_id"] = ids["instance_id"].astype(str)
    paths, plotted = [], False
    fig, ax = plt.subplots(figsize=(7, 5))
    for config in dict.fromkeys(name for name in (choice, "lr_all") if name):
        path = root / "runs" / "final" / str(config) / "obfuscation_scores.parquet"
        if not path.is_file():
            continue
        paths.append(str(path))
        scores = pd.read_parquet(path, columns=["instance_id", "rate", "score"])
        scores["instance_id"] = scores["instance_id"].astype(str)
        scores = scores.merge(ids, on="instance_id", how="inner")
        rates = sorted(scores["rate"].unique())
        aurocs = [roc_auc_score(scores.loc[scores["rate"] == r, "label"],
                                scores.loc[scores["rate"] == r, "score"]) for r in rates]
        ax.plot([float(r) for r in rates], aurocs, marker="o", label=str(config))
        plotted = True
    if plotted:
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "no obfuscation scores found", ha="center", va="center",
                transform=ax.transAxes)
    ax.set(xlabel="Obfuscation rate", ylabel="AUROC",
           title="Obfuscation sweep on the unpaired test view")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "obfuscation.png", dpi=200)
    plt.close(fig)
    return paths + ([str(choice_path)] if choice_path.is_file() else [])


def _human_subset(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
                  clusters: np.ndarray, labels: np.ndarray, root: Path) -> list[str]:
    """Analyze the human-agreed subset if runs/phase4/human_subset.json exists."""
    subset_path = root / "runs" / "phase4" / "human_subset.json"
    if not subset_path.is_file():
        return []
    doc = _load(subset_path)
    excluded_ids = set(str(x) for x in (doc.get("excluded_test_instance_ids") or []))
    if not excluded_ids:
        return []
    # Restrict to rows NOT in excluded_ids (the human-agreed subset)
    frame_ids = frame["instance_id"].astype(str)
    mask = ~frame_ids.isin(excluded_ids)
    if mask.sum() == 0:
        return []
    sub_frame = frame[mask].copy()
    sub_clusters = clusters[mask.to_numpy()]
    sub_labels = labels[mask.to_numpy()]

    payload: dict[str, Any] = {}
    for name, meta in models.items():
        if name not in sub_frame:
            continue
        values = sub_frame[name].to_numpy(dtype=float)
        m = np.isfinite(values)
        y, scores = sub_labels[m], values[m]
        c = sub_clusters[m]
        if np.unique(y).size < 2:
            continue
        # Full unpaired view metrics for this model
        full_values = frame[name].to_numpy(dtype=float)
        full_mask = np.isfinite(full_values)
        full_y, full_scores = labels[full_mask], full_values[full_mask]
        full_auroc = float(roc_auc_score(full_y, full_scores)) if np.unique(full_y).size >= 2 else None

        # Subset metrics
        auroc = float(roc_auc_score(y, scores))
        ci = stats.cluster_ci(y, scores, c, B=B, seed=SEED)
        n_attack = len(set(c[y == 1].tolist()))
        n_benign = len(set(c[y == 0].tolist()))
        payload[name] = {
            "auroc_subset": auroc,
            "auroc_ci95_subset": [ci["ci95_low"], ci["ci95_high"]],
            "auroc_full": full_auroc,
            "n_rows_subset": int(m.sum()),
            "n_attack_clusters_subset": n_attack,
            "n_benign_clusters_subset": n_benign,
        }

    if not payload:
        return []

    header = ("Model", "AUROC (subset)", "95% CI (subset)", "AUROC (full)",
              "rows (subset)", "attack cl. (subset)", "benign cl. (subset)")
    rows = []
    for name in sorted(payload, key=lambda n: payload[n]["auroc_subset"], reverse=True):
        cell = payload[name]
        rows.append([name, _fmt(cell["auroc_subset"]),
                     f"[{_fmt(cell['auroc_ci95_subset'][0])}, {_fmt(cell['auroc_ci95_subset'][1])}]",
                     _fmt(cell["auroc_full"]), str(cell["n_rows_subset"]),
                     str(cell["n_attack_clusters_subset"]), str(cell["n_benign_clusters_subset"])])
    n_attack_total = len(set(sub_clusters[sub_labels == 1].tolist()))
    n_benign_total = len(set(sub_clusters[sub_labels == 0].tolist()))
    note = (f"{len(sub_labels)} human-agreed subset rows; {n_attack_total} attack and "
            f"{n_benign_total} benign clusters. AUROC intervals: 95% two-level cluster bootstrap.")
    _write(RESULTS / "human_subset.md", "\n\n".join(["# Human-agreed subset", note, _table(header, rows)]))
    _json(RESULTS / "human_subset.json", {
        "n_rows": len(sub_labels), "n_attack_clusters": n_attack_total,
        "n_benign_clusters": n_benign_total, "models": payload})
    return [str(subset_path)]


def _latency(root: Path) -> list[str]:
    """Collect latency measurements and write results/latency.json and results/latency.md."""
    latency_dir = root / "runs" / "latency"
    patterns = ["fusion_cuda.json", "fusion_cpu.json", "deberta_cuda.json", "deberta_cpu.json"]
    records = []
    extra_paths = []

    for pattern in patterns:
        path = latency_dir / pattern
        if not path.is_file():
            continue
        extra_paths.append(str(path))
        doc = _load(path)
        measurements = doc.get("measurements", {})
        record = {
            "model": doc.get("model"),
            "device": doc.get("device"),
            "n": doc.get("n"),
            "gpu_name": doc.get("gpu_name"),
            "ms_per_row": measurements.get("ms_per_row"),
            "rows_per_second": measurements.get("rows_per_second"),
            "peak_gpu_memory_mb": measurements.get("peak_gpu_memory_mb"),
            "peak_rss_mb": measurements.get("peak_rss_mb"),
            "params": measurements.get("params", doc.get("params")),
        }
        if "breakdown_ms_per_row" in measurements:
            record["breakdown_ms_per_row"] = measurements["breakdown_ms_per_row"]
        records.append(record)

    matched_dir = latency_dir / "matched"
    matched_paths: list[str] = []
    matched_records: list[dict[str, Any]] = []
    if matched_dir.is_dir():
        for path in sorted(matched_dir.glob("*.json")):
            matched_paths.append(str(path))
            doc = _load(path)
            measurements = doc.get("measurements", {})
            matched_records.append({
                "model": doc.get("model"),
                "device": doc.get("device"),
                "n": doc.get("n"),
                "batch_size": measurements.get("batch_size", doc.get("batch_size")),
                "ms_per_row": measurements.get("ms_per_row"),
                "rows_per_second": measurements.get("rows_per_second"),
                "ms_per_batch_median": measurements.get("ms_per_batch_median"),
                "ms_per_batch_p95": measurements.get("ms_per_batch_p95"),
                "peak_gpu_memory_mb": measurements.get("peak_gpu_memory_mb"),
            })
        matched_records.sort(key=lambda r: (
            str(r.get("device") or ""),
            r.get("batch_size") if isinstance(r.get("batch_size"), int) else -1,
            str(r.get("model") or "")))

    if not records:
        return []

    # Write latency.json
    payload: dict[str, Any] = {"records": records}
    if matched_records:
        payload["matched"] = matched_records
    _json(RESULTS / "latency.json", payload)

    # Write latency.md
    lines = ["# Latency measurements", ""]
    # Main table
    header = ("Model", "Device", "ms/row", "rows/s", "peak GPU MB", "peak RSS MB", "parameters")
    rows = []
    for r in records:
        params_val = r.get("params")
        if isinstance(params_val, dict):
            # FusionNN: fusion_trainable, fusion_total, minilm_trainable, minilm_total
            # DeBERTa: deberta_trainable, deberta_total
            if "fusion_trainable" in params_val:
                # FusionNN
                head_trainable = params_val.get("fusion_trainable", 0)
                minilm_frozen = params_val.get("minilm_total", 0)
                params_str = f"{head_trainable:,} trainable head + {minilm_frozen:,} frozen MiniLM"
            elif "deberta_total" in params_val:
                # DeBERTa
                total = params_val.get("deberta_total", 0)
                params_str = f"{total:,}"
            else:
                params_str = "n/a"
        else:
            params_str = f"{params_val:,}" if params_val is not None else "n/a"
        rows.append([
            r.get("model", "n/a"),
            r.get("device", "n/a"),
            _fmt(r.get("ms_per_row"), 2),
            _fmt(r.get("rows_per_second"), 1),
            _fmt(r.get("peak_gpu_memory_mb"), 1),
            _fmt(r.get("peak_rss_mb"), 1),
            params_str,
        ])
    lines.append(_table(header, rows))
    lines.append("")

    # FusionNN breakdown table
    fusion_records = [r for r in records if r.get("model", "").startswith("fusion")]
    if fusion_records:
        lines.append("## FusionNN breakdown (ms/row)")
        lines.append("")
        bd_header = ("Model", "Device", "embed", "features_and_head", "total")
        bd_rows = []
        for r in fusion_records:
            bd = r.get("breakdown_ms_per_row", {})
            embed = bd.get("embed")
            feats = bd.get("features_and_head")
            total = r.get("ms_per_row")
            bd_rows.append([
                r.get("model", "n/a"),
                r.get("device", "n/a"),
                _fmt(embed, 2),
                _fmt(feats, 2),
                _fmt(total, 2),
            ])
        lines.append(_table(bd_header, bd_rows))
        lines.append("")

    note = ("End-to-end inference on n test rows after one warm-up pass; "
            "FusionNN includes sentence splitting, MiniLM embedding, structural features, "
            "TF-IDF and the head; DeBERTa-v3-base runs fp32, batch 8, tokenised per batch inside the timed region (padding per batch), inputs truncated to 512 tokens; "
            "the DeBERTa head is untrained, which does not affect speed. "
            "Measured on an NVIDIA GeForce RTX 4060 GPU and the host CPU; numbers are indicative.")
    lines.append(note)

    if matched_records:
        lines.append("")
        lines.append("## Matched batch sizes (amendment A12)")
        lines.append("")
        counts = sorted({r.get("n") for r in matched_records})
        if len(counts) != 1:
            raise ValueError(f"matched latency runs disagree on the number of rows: {counts}")
        lines.append(f"Both models score the same {counts[0]} test rows in batches of the given size; "
                     "sentence splitting, MiniLM embedding and tokenisation are inside the timed "
                     "region. Medians over batches; 95th percentile in brackets.")
        lines.append("")
        md_header = ("Model", "Device", "Batch", "ms/row", "rows/s",
                     "ms/batch median [p95]", "peak GPU MB")
        md_rows = []
        for r in matched_records:
            batch = r.get("batch_size")
            median = r.get("ms_per_batch_median")
            span = ("n/a" if median is None
                    else f"{_fmt(median, 2)} [{_fmt(r.get('ms_per_batch_p95'), 2)}]")
            md_rows.append([
                r.get("model", "n/a"),
                r.get("device", "n/a"),
                str(batch) if batch is not None else "n/a",
                _fmt(r.get("ms_per_row"), 2),
                _fmt(r.get("rows_per_second"), 1),
                span,
                _fmt(r.get("peak_gpu_memory_mb"), 1),
            ])
        lines.append(_table(md_header, md_rows))

    _write(RESULTS / "latency.md", "\n".join(lines))

    return [str(RESULTS / "latency.json"), str(RESULTS / "latency.md"),
            *extra_paths, *matched_paths]


def _manifest(root: Path, files: list[str], extra: list[str]) -> None:
    entries = {}
    for raw in dict.fromkeys([*files, *extra]):
        target = Path(raw) if Path(raw).is_absolute() else root / raw
        try:
            key = str(target.resolve().relative_to(root.resolve()))
        except ValueError:
            key = str(raw)
        entries[key] = _digest(target)
    try:
        tracked_changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"], cwd=ROOT,
            capture_output=True, text=True).stdout.strip() != ""
    except OSError:
        tracked_changes = None
    _json(RESULTS / "RESULTS_MANIFEST.json", {
        "git_head": _git_head(), "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Inputs and outputs of fusion.report, including run artefacts under runs/ that "
                "are not released; the released package is listed in results/repro/MANIFEST.json.",
        "tracked_changes": tracked_changes,
        "files": dict(sorted(entries.items()))})


def _matched_data(frame: pd.DataFrame, models: dict[str, dict[str, Any]],
                  clusters: np.ndarray, labels: np.ndarray, root: Path) -> list[str]:
    """Amendment A11: FusionNN refitted on the released train split only."""
    path = root / "runs" / "final_trainonly" / "fusion_P4k1" / "test_scores.parquet"
    if not path.is_file():
        return []
    meta_path = path.with_name("meta.json")
    meta = _load(meta_path) if meta_path.is_file() else {}

    scores = report_data._read_scores(path)
    scores = scores[["instance_id", "score"]].copy()
    scores["instance_id"] = scores["instance_id"].astype(str)
    values = scores.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
    matched = frame["instance_id"].astype(str).map(values)
    if matched.isna().any():
        raise ValueError("Not all rows matched in the matched-data merge")
    work = frame.copy()
    work["fusion_trainonly"] = matched.to_numpy(dtype=float)

    intervals: dict[str, dict[str, Any]] = {}
    for column in ("fusion_trainonly", "fusion"):
        if column not in work:
            raise ValueError(f"matched-data sensitivity needs a '{column}' column")
        vector = work[column].to_numpy(dtype=float)
        mask = np.isfinite(vector)
        intervals[column] = stats.cluster_ci(labels[mask], vector[mask], clusters[mask],
                                             B=B, seed=SEED)

    baseline = work["fusion_trainonly"].to_numpy(dtype=float)
    records: dict[str, dict[str, Any]] = {}
    for name in models:
        if name == "fusion" or name not in work:
            continue
        other = work[name].to_numpy(dtype=float)
        mask = np.isfinite(baseline) & np.isfinite(other)
        if not mask.any():
            continue
        records[name] = stats.paired_bootstrap(labels[mask], baseline[mask], other[mask],
                                               clusters[mask], B=B, seed=SEED)

    n_train_rows = int(meta.get("n_train_rows", 0))
    note = (f"FusionNN refitted on the released train split only ({n_train_rows:,} rows), the data "
            f"the fine-tuned encoders were trained on, with the frozen epoch "
            f"(E = {meta.get('E', 'n/a')}) and seed {meta.get('seed', 'n/a')}; the headline "
            "FusionNN is fitted on train + validation. Descriptive sensitivity check; the decision "
            "(Section VIII-E) is unchanged and uses the headline model.")
    rows = [[column, _fmt(intervals[column]["estimate"]),
             f"[{_fmt(intervals[column]['ci95_low'])}, {_fmt(intervals[column]['ci95_high'])}]"]
            for column in ("fusion_trainonly", "fusion")]
    comparisons = [[name, _fmt(item["delta"]),
                    f"[{_fmt(item['ci95_low'])}, {_fmt(item['ci95_high'])}]", _fmt(item["p_value"])]
                   for name, item in records.items()]
    _write(RESULTS / "matched_data.md", "\n\n".join([
        "# Matched-data sensitivity (amendment A11)", note,
        _table(("Model", "AUROC", "95% CI"), rows),
        _table(("Comparator", "Delta AUROC", "95% CI", "p (raw)"), comparisons)]))
    _json(RESULTS / "matched_data.json", {
        "note": note, "n_train_rows": n_train_rows,
        "fusion_trainonly": intervals["fusion_trainonly"],
        "fusion_full_dev": intervals["fusion"], "comparisons": records})
    return [str(path)]


def main() -> None:
    frame, models, files = report_data.load_unpaired_scores(ROOT)
    clusters = stats.cluster_ids(frame)
    labels = frame["label"].to_numpy(dtype=np.int64)
    _main_table(frame, models, clusters, labels)
    _common_fpr(frame, models, clusters, labels)
    _decision(frame, models, clusters, labels)
    bf16_files = _bf16_sensitivity(frame, models, clusters, labels, ROOT)
    human_subset_files = _human_subset(frame, models, clusters, labels, ROOT)
    summary_files = _ablations(ROOT)
    generalisation_files = _generalisation(ROOT)
    figure_files = _figures(frame, models, labels, ROOT)
    subset_files = _subsets(frame, models, clusters, labels)
    error_files = _error_analysis(frame, models)
    matched_files = _matched_data(frame, models, clusters, labels, ROOT)
    obfuscation_files = _obfuscation_table(frame, ROOT)
    latency_files = _latency(ROOT)
    _manifest(ROOT, files, [*summary_files, *generalisation_files, *figure_files,
                            *human_subset_files, *bf16_files, *subset_files, *error_files,
                            *obfuscation_files, *latency_files, *matched_files])


if __name__ == "__main__":
    main()