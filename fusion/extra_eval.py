"""Extra evaluations: Set B page-level metrics (RQ4-3) and generalisation uncertainty.

Run as: python -m fusion.extra_eval
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from fusion.data import load_setB, load_test
from fusion.stats import cluster_ids, cluster_ci, _tpr_at_fpr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% CI for proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return (float(lo), float(hi))


def _precision_at_base_rate(tpr: float, fpr: float, rate: int) -> float | None:
    """Precision at 1 in `rate` base rate using the same formula as evaluate_pages."""
    denom = tpr + fpr * (rate - 1)
    if denom <= 0:
        return None
    return round(tpr / denom, 4)


def _precision_at_base_rate_interval(tpr: float, fpr_wilson_lo: float, fpr_wilson_hi: float, rate: int) -> list[float | None] | None:
    """Precision interval at 1 in `rate` base rate using Wilson bounds on FPR.
    
    Low bound uses Wilson upper bound of FPR (more conservative precision).
    High bound uses Wilson lower bound of FPR (less conservative precision).
    """
    denom_lo = tpr + fpr_wilson_hi * (rate - 1)  # Wilson upper bound -> lower precision
    denom_hi = tpr + fpr_wilson_lo * (rate - 1)  # Wilson lower bound -> higher precision
    if denom_lo <= 0 or denom_hi <= 0:
        return None
    low = round(tpr / denom_lo, 4)
    high = round(tpr / denom_hi, 4)
    return [low, high]


def _load_main_table_thresholds() -> dict[str, dict[str, float]]:
    """Load frozen OOF thresholds from results/main_table.json."""
    path = RESULTS_DIR / "main_table.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    thresholds = {}
    for model_name in ("fusion", "lr_all"):
        model_data = data["models"][model_name]
        thresholds[model_name] = {
            "thr_1pct": model_data["thresholds"]["thr_1pct"],
            "thr_5pct": model_data["thresholds"]["thr_5pct"],
        }
    return thresholds


def _compute_page_level_for_model(
    model_key: str,
    thresholds: dict[str, float],
    setb_frame: pd.DataFrame,
    setb_scores: pd.DataFrame,
) -> dict[str, Any]:
    """Compute page-level metrics for one model, mirroring evaluate_pages exactly."""
    log.info(f"Computing page-level metrics for {model_key}")

    # Merge scores with Set B frame
    merged = setb_scores.merge(
        setb_frame[["instance_id", "batch", "label", "benign_kind"]],
        on="instance_id",
        how="left",
    )
    if len(merged) != len(setb_scores):
        raise ValueError("Merge dropped rows")
    if not merged['batch'].notna().all():
        raise ValueError('Set B ids did not match')

    results = {}
    for view in ("visible", "alltext"):
        view_scores = merged[merged["view"] == view].reset_index(drop=True)
        scores = view_scores["score"].to_numpy()
        batch = view_scores["batch"].to_numpy()
        label = view_scores["label"].to_numpy()
        benign_kind = view_scores["benign_kind"].to_numpy()

        b4 = batch == "B4"
        clean = b4 & (benign_kind == "clean")
        ins = b4 & (benign_kind != "clean")

        view_result = {}
        for threshold_name, threshold in (
            ("1pct", thresholds["thr_1pct"]),
            ("5pct", thresholds["thr_5pct"]),
        ):
            # FPR on clean B4 pages with Wilson CI
            clean_mask = clean
            n_clean = int(clean_mask.sum())
            k_fp = int((scores[clean_mask] > threshold).sum())
            fpr_clean = k_fp / n_clean if n_clean > 0 else 0.0
            wilson_lo, wilson_hi = _wilson_ci(k_fp, n_clean)

            # FPR on B4 with benign insertion
            fpr_ins = float((scores[ins] > threshold).mean()) if ins.any() else 0.0

            # TPR on attack pages per batch
            tpr_b = {}
            for batch_name in ("B1", "B2", "B3"):
                mask = (batch == batch_name) & (label == 1)
                if mask.any():
                    tpr_b[batch_name] = round(float((scores[mask] > threshold).mean()), 4)
                else:
                    tpr_b[batch_name] = 0.0

            # Precision at base rate for B1 (point estimate)
            precision_at_base_rate = {}
            # Precision at base rate for B1 (interval using Wilson bounds on clean-B4 FPR)
            precision_at_base_rate_interval = {}
            tpr_b1 = tpr_b.get("B1", 0.0)
            for rate in (100, 1000, 10000):
                precision_at_base_rate[f"1_in_{rate}"] = _precision_at_base_rate(tpr_b1, fpr_clean, rate)
                interval = _precision_at_base_rate_interval(tpr_b1, wilson_lo, wilson_hi, rate)
                precision_at_base_rate_interval[f"1_in_{rate}"] = interval

            view_result[threshold_name] = {
                "fpr_clean_B4_pages": round(fpr_clean, 4),
                "fpr_clean_ci95_wilson": [round(wilson_lo, 4), round(wilson_hi, 4)],
                "n_clean": n_clean,
                "fpr_B4_pages_with_benign_insertion": round(fpr_ins, 4),
                "tpr_attack_pages": tpr_b,
                "precision_at_base_rate_B1": precision_at_base_rate,
                "precision_at_base_rate_B1_interval": precision_at_base_rate_interval,
            }
        results[view] = view_result
    return results


def _load_deberta_page_level() -> dict[str, Any]:
    """Load DeBERTa's existing page-level numbers from phase1 report.json and add precision intervals."""
    path = REPO_ROOT / "runs" / "phase1" / "deberta_v3_base_seed13" / "report.json"
    with path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    page_level = report.get("page_level", {})
    # Map visible_text -> visible, all_text_incl_hidden -> alltext
    mapped = {}
    for src_view, dst_view in (("visible_text", "visible"), ("all_text_incl_hidden", "alltext")):
        if src_view in page_level:
            mapped[dst_view] = {}
            for threshold_name, metrics in page_level[src_view].items():
                # Map val_1pct -> 1pct, val_5pct -> 5pct (neutral names)
                mapped_threshold = "1pct" if threshold_name == "val_1pct" else "5pct"
                # Copy existing metrics and add precision intervals
                enriched = dict(metrics)
                fpr_clean = metrics.get("fpr_clean_B4_pages", 0.0)
                wilson = metrics.get("fpr_clean_ci95_wilson", [0.0, 0.0])
                wilson_lo, wilson_hi = wilson[0], wilson[1]
                tpr_b = metrics.get("tpr_attack_pages", {})
                tpr_b1 = tpr_b.get("B1", 0.0)
                precision_interval = {}
                for rate in (100, 1000, 10000):
                    interval = _precision_at_base_rate_interval(tpr_b1, wilson_lo, wilson_hi, rate)
                    precision_interval[f"1_in_{rate}"] = interval
                enriched["precision_at_base_rate_B1_interval"] = precision_interval
                mapped[dst_view][mapped_threshold] = enriched
    return mapped


def run_page_level_analysis() -> dict[str, Any]:
    """Part 1: Set B page-level metrics (RQ4-3)."""
    log.info("=== Part 1: Set B page-level metrics ===")

    # Load thresholds
    main_thresholds = _load_main_table_thresholds()

    # Load Set B frame
    setb_frame, _ = load_setB()

    # Load and compute for each model
    all_results = {}

    for model_key in ("fusion_P4k1", "lr_all"):
        model_thresholds = main_thresholds["fusion"] if model_key == "fusion_P4k1" else main_thresholds["lr_all"]
        scores_path = REPO_ROOT / "runs" / "final" / model_key / "setb_scores.parquet"
        setb_scores = pd.read_parquet(scores_path)
        all_results[model_key] = _compute_page_level_for_model(
            model_key, model_thresholds, setb_frame, setb_scores
        )

    # Load DeBERTa for side-by-side
    all_results["deberta_v3_base_seed13"] = _load_deberta_page_level()

    # Add threshold_source field to each model's results
    threshold_sources = {
        "fusion_P4k1": "oof",
        "lr_all": "oof",
        "deberta_v3_base_seed13": "validation",
    }
    for model_key, source in threshold_sources.items():
        if model_key in all_results:
            all_results[model_key]["_threshold_source"] = source

    # Write JSON
    json_path = RESULTS_DIR / "page_level.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Wrote {json_path}")

    # Write markdown table
    md_path = RESULTS_DIR / "page_level.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Set B Page-Level Metrics (RQ4-3)\n\n")
        f.write(
            "Thresholds: FusionNN and LR-All use frozen OOF thresholds from results/main_table.json; "
            "DeBERTa uses validation thresholds (val_1pct/val_5pct).\n"
            "Threshold names in table: '1pct' and '5pct' (neutral names for all models).\n\n"
        )
        f.write(
            "| model | view | threshold | FPR clean B4 [Wilson 95% CI] | "
            "FPR B4 with benign insertion | TPR B1 | TPR B2 | TPR B3 | "
            "precision@1:100 | precision@1:1000 | precision@1:10000 |\n"
        )
        f.write(
            "|-------|------|-----------|-------------------------------|-------------------------------|--------|--------|--------|"
            "---------------|------------------|-------------------|\n"
        )

        # Threshold label mapping
        threshold_labels = {
            "fusion_P4k1": {"1pct": "1% OOF thr", "5pct": "5% OOF thr"},
            "lr_all": {"1pct": "1% OOF thr", "5pct": "5% OOF thr"},
            "deberta_v3_base_seed13": {"1pct": "1% val thr", "5pct": "5% val thr"},
        }

        def fmt_precision_interval(point: float | None, interval: list[float | None] | None) -> str:
            """Format precision as 'point [low, high]' with 4 decimals, n/a for null."""
            if point is None:
                point_str = "n/a"
            else:
                point_str = f"{point:.4f}"
            if interval is None:
                interval_str = "n/a"
            else:
                lo, hi = interval
                if lo is None or hi is None:
                    interval_str = "n/a"
                else:
                    interval_str = f"[{lo:.4f}, {hi:.4f}]"
            return f"{point_str} {interval_str}"

        for model_key in ("fusion_P4k1", "lr_all", "deberta_v3_base_seed13"):
            model_results = all_results[model_key]
            for view in ("visible", "alltext"):
                if view not in model_results:
                    continue
                for threshold_name in ("1pct", "5pct"):
                    if threshold_name not in model_results[view]:
                        continue
                    m = model_results[view][threshold_name]
                    tpr_b = m["tpr_attack_pages"]
                    precision = m["precision_at_base_rate_B1"]
                    precision_interval = m.get("precision_at_base_rate_B1_interval", {})
                    fpr_clean = m["fpr_clean_B4_pages"]
                    wilson = m["fpr_clean_ci95_wilson"]
                    fpr_ins = m["fpr_B4_pages_with_benign_insertion"]

                    thr_label = threshold_labels.get(model_key, {}).get(threshold_name, threshold_name)

                    f.write(
                        f"| {model_key} | {view} | {thr_label} | "
                        f"{fpr_clean:.4f} [{wilson[0]:.4f}, {wilson[1]:.4f}] | "
                        f"{fpr_ins:.4f} | "
                        f"{tpr_b.get('B1', 0):.4f} | {tpr_b.get('B2', 0):.4f} | {tpr_b.get('B3', 0):.4f} | "
                        f"{fmt_precision_interval(precision.get('1_in_100'), precision_interval.get('1_in_100'))} | "
                        f"{fmt_precision_interval(precision.get('1_in_1000'), precision_interval.get('1_in_1000'))} | "
                        f"{fmt_precision_interval(precision.get('1_in_10000'), precision_interval.get('1_in_10000'))} |\n"
                    )

        f.write(
            "\n*Note: The threshold is set at 1% or 5% FPR on development (OOF) or validation scores; "
            "the FPR it actually reaches on clean B4 pages is the FPR column. "
            "Precision at a base rate uses the clean-B4 FPR; the interval uses its Wilson bounds, "
            "so it is wide when only 59 clean pages are available.*\n"
        )
    log.info(f"Wrote {md_path}")

    return all_results


def _map_deberta_folder(folder_name: str) -> tuple[str, str]:
    """Map DeBERTa folder name to (test, condition)."""
    mapping = {
        "lofo_F1_override": ("lofo", "F1_override"),
        "lofo_F2_fake_system": ("lofo", "F2_fake_system"),
        "lofo_F3_format_hijack": ("lofo", "F3_format_hijack"),
        "lofo_F5_verification": ("lofo", "F5_verification"),
        "lofo_F6_download": ("lofo", "F6_download"),
        "lofo_F8_editorial": ("lofo", "F8_editorial"),
        "domain_heldout_commoncrawl": ("domain", "heldout_commoncrawl"),
        "domain_heldout_docs": ("domain", "heldout_docs"),
        "domain_heldout_wikipedia": ("domain", "heldout_wikipedia"),
        "paraphraser_luna_to_nemotron": ("paraphraser", "luna_to_nemotron"),
        "paraphraser_nemotron_to_luna": ("paraphraser", "nemotron_to_luna"),
        "lunafree": ("lunafree", "lunafree"),
    }
    if folder_name not in mapping:
        log.warning(f"Unknown DeBERTa folder name '{folder_name}'; using fallback (folder_name, folder_name)")
    return mapping.get(folder_name, (folder_name, folder_name))


def _extract_deberta_generalisation() -> dict[str, Any]:
    """Extract DeBERTa generalisation metrics from phase3 report.json files."""
    deberta_dir = REPO_ROOT / "runs" / "phase3" / "deberta"
    results = {}

    for folder in deberta_dir.iterdir():
        if not folder.is_dir():
            continue
        report_path = folder / "report.json"
        if not report_path.exists():
            continue
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)

        headline = report.get("metrics", {}).get("headline_unpaired", {})
        test_name, condition = _map_deberta_folder(folder.name)

        entry = {
            "model": "deberta_v3_base_seed13",
            "test": test_name,
            "condition": condition,
        }

        # AUROC with CI
        if "auroc" in headline:
            entry["auroc"] = headline["auroc"]
        if "auroc_ci95" in headline:
            entry["auroc_ci95"] = headline["auroc_ci95"]

        # TPR@1% FPR - look for test-1%-FPR TPR key
        tpr_keys = [
            "tpr_at_test_fpr_1pct",
            "tpr_at_test_1pct_fpr",
            "tpr_at_1pct_fpr",
        ]
        for key in tpr_keys:
            if key in headline:
                entry["tpr_at_1pct_fpr"] = headline[key]
                break

        # Also record val_1pct TPR/FPR if present
        if "tpr_at_val_1pct" in headline:
            entry["tpr_at_val_1pct"] = headline["tpr_at_val_1pct"]
        if "fpr_at_val_1pct" in headline:
            entry["fpr_at_val_1pct"] = headline["fpr_at_val_1pct"]

        results[f"deberta_v3_base_seed13|{test_name}|{condition}"] = entry

    return results


def _compute_fusion_lr_generalisation(
    model_key: str,
    test_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Compute generalisation metrics for FusionNN or LR-All using cluster bootstrap."""
    model_dir = REPO_ROOT / "runs" / "phase3" / model_key
    results = {}

    for test_folder in ("lofo", "domain", "paraphraser", "lunafree"):
        folder_path = model_dir / test_folder
        if not folder_path.exists():
            continue

        for parquet_file in folder_path.glob("*.parquet"):
            if parquet_file.name == "results.json":
                continue
            condition = parquet_file.stem
            log.info(f"Processing {model_key} / {test_folder} / {condition}")

            scores_df = pd.read_parquet(parquet_file)
            # Validate parquet has required columns and no duplicate instance_ids
            required_cols = {"instance_id", "label", "score"}
            missing = required_cols - set(scores_df.columns)
            if missing:
                raise ValueError(f"{model_key}/{test_folder}/{condition}: parquet missing required columns: {missing}")
            if scores_df["instance_id"].duplicated().any():
                raise ValueError(f"{model_key}/{test_folder}/{condition}: parquet has duplicated instance_id values")

            # Merge with test frame to get seed_id and benign_root_id
            merged = scores_df.merge(
                test_frame[["instance_id", "seed_id", "benign_root_id"]],
                on="instance_id",
                how="left",
            )
            if len(merged) != len(scores_df):
                raise ValueError(f"Merge dropped rows for {model_key}/{test_folder}/{condition}")

            labels = merged["label"].to_numpy()
            scores = merged["score"].to_numpy()
            clusters = cluster_ids(merged)

            # Cluster bootstrap CI for AUROC
            ci_result = cluster_ci(labels, scores, clusters, B=2000, seed=13)

            # TPR@1% FPR
            tpr_at_1pct = _tpr_at_fpr(labels, scores, 0.01)

            results[f"{model_key}|{test_folder}|{condition}"] = {
                "model": model_key,
                "test": test_folder,
                "condition": condition,
                "auroc": ci_result["estimate"],
                "auroc_ci95": [ci_result["ci95_low"], ci_result["ci95_high"]],
                "tpr_at_1pct_fpr": tpr_at_1pct,
                "n_attack_clusters": ci_result["n_attack_clusters"],
                "n_benign_clusters": ci_result["n_benign_clusters"],
            }

    return results


def run_generalisation_analysis() -> dict[str, Any]:
    """Part 2: Generalisation uncertainty with cluster bootstrap."""
    log.info("=== Part 2: Generalisation uncertainty ===")

    # Load test frame (unpaired) for cluster IDs
    test_frame, _ = load_test(unpaired=True)

    all_results = {}

    # DeBERTa
    log.info("Loading DeBERTa generalisation metrics...")
    deberta_results = _extract_deberta_generalisation()
    all_results.update(deberta_results)

    # FusionNN and LR-All
    for model_key in ("fusion_P4k1", "lr_all"):
        log.info(f"Computing generalisation metrics for {model_key}...")
        model_results = _compute_fusion_lr_generalisation(model_key, test_frame)
        all_results.update(model_results)

    # Write JSON
    json_path = RESULTS_DIR / "generalisation_ci.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Wrote {json_path}")

    # Write markdown table
    md_path = RESULTS_DIR / "generalisation_ci.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Generalisation Uncertainty (Cluster Bootstrap)\n\n")
        f.write(
            "FusionNN and LR-All intervals use a two-level cluster bootstrap with B=2000, seed 13. "
            "DeBERTa intervals are taken from its phase3 report.json files, which used B=1000 (baselines_strong/strong_baselines.py NBOOT).\n\n"
        )
        f.write(
            "| test | condition | "
            "DeBERTa AUROC [95% CI] | DeBERTa TPR@1% FPR | "
            "FusionNN AUROC [95% CI] | FusionNN TPR@1% FPR | "
            "LR-All AUROC [95% CI] | LR-All TPR@1% FPR |\n"
        )
        f.write(
            "|------|-----------|------------------------|-------------------|-------------------------|---------------------|"
            "---------------------|---------------------|\n"
        )

        # Group by (test, condition)
        grouped = {}
        for key, entry in all_results.items():
            test = entry["test"]
            condition = entry["condition"]
            model = entry["model"]
            grouped.setdefault((test, condition), {})[model] = entry

        for (test, condition), models in sorted(grouped.items()):
            def fmt_auroc(entry: dict) -> str:
                if "auroc" not in entry:
                    return "N/A"
                auroc = entry["auroc"]
                if "auroc_ci95" in entry:
                    lo, hi = entry["auroc_ci95"]
                    return f"{auroc:.4f} [{lo:.4f}, {hi:.4f}]"
                return f"{auroc:.4f}"

            def fmt_tpr(entry: dict) -> str:
                if "tpr_at_1pct_fpr" in entry:
                    return f"{entry['tpr_at_1pct_fpr']:.4f}"
                return "N/A"

            deberta = models.get("deberta_v3_base_seed13", {})
            fusion = models.get("fusion_P4k1", {})
            lr = models.get("lr_all", {})

            f.write(
                f"| {test} | {condition} | "
                f"{fmt_auroc(deberta)} | {fmt_tpr(deberta)} | "
                f"{fmt_auroc(fusion)} | {fmt_tpr(fusion)} | "
                f"{fmt_auroc(lr)} | {fmt_tpr(lr)} |\n"
            )

        f.write(
            "\n*Note: Descriptive only, no significance test. FusionNN and LR-All intervals use a two-level cluster bootstrap with B=2000, seed 13. "
            "DeBERTa intervals are taken from its phase3 report.json files, which used B=1000 (baselines_strong/strong_baselines.py NBOOT).*\n"
        )
    log.info(f"Wrote {md_path}")

    return all_results


def main() -> None:
    log.info("Starting extra evaluations...")

    # Part 1
    run_page_level_analysis()

    # Part 2
    run_generalisation_analysis()

    log.info("All done!")


if __name__ == "__main__":
    main()