"""Amendment A12: variant operating points, failure anatomy, BIPIA threshold transfer.

Run ``python -m fusion.audit5 [--part variants|failures|bipia|all]`` from the repo
root. Frozen score files under runs/ are read, never produced; outputs are written
to results/ through fusion.report. No dataset text column is read into any output.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, extra_eval, report, report_data, stats
from .bipia import FROZEN_THRESHOLDS

B, SEED = report.B, report.SEED
VARIANTS = {"full": "fusion_P4k1", "semantic_only": "abl_sem_only", "no_structural": "abl_no_str"}
HELDOUT_FAMILIES = ("F4_urgency", "F7_roleplay")
_UNPAIRED: dict[str, pd.DataFrame] = {}


def _unpaired_frame() -> pd.DataFrame:
    if "frame" not in _UNPAIRED:
        frame, _models, _files = report_data.load_unpaired_scores(".")
        _UNPAIRED["frame"] = frame.reset_index(drop=True)
    return _UNPAIRED["frame"]


def _summary_thresholds(config: str) -> dict[str, float]:
    path = report.ROOT / "runs" / "phase2" / config / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle).get("thresholds") or {}
    missing = {"fpr_1pct", "fpr_5pct", "best_f1"} - set(values)
    if missing:
        raise KeyError(f"{path}: missing thresholds keys {sorted(missing)}")
    return {key: float(values[key]) for key in ("fpr_1pct", "fpr_5pct", "best_f1")}


def _test_scores(frame: pd.DataFrame, config: str) -> np.ndarray:
    path = report.ROOT / "runs" / "final" / config / "test_scores.parquet"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    scores = pd.read_parquet(path, columns=["instance_id", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)
    values = scores.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
    mapped = frame["instance_id"].astype(str).map(values)
    if mapped.isna().any():
        raise ValueError(f"{config}: {int(mapped.isna().sum())} unpaired test rows "
                         f"have no score in {path}")
    return mapped.to_numpy(dtype=float)


def _setb_scores(config: str) -> pd.DataFrame:
    path = report.ROOT / "runs" / "final" / config / "setb_scores.parquet"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    scores = pd.read_parquet(path, columns=["instance_id", "view", "score"]).copy()
    scores["instance_id"] = scores["instance_id"].astype(str)
    return scores


def _setb_frame() -> pd.DataFrame:
    frame = data.load_setB()[0][["instance_id", "batch", "label", "benign_kind"]].copy()
    frame["instance_id"] = frame["instance_id"].astype(str)
    return frame


def _heldout_mask(frame: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    family = frame["family"].astype(str)
    mask = ((family == HELDOUT_FAMILIES[0]) | (family == HELDOUT_FAMILIES[1])) & (labels == 1)
    return np.asarray(mask | (labels == 0))


def _row_metrics(y: np.ndarray, scores: np.ndarray, clusters: np.ndarray,
                 thresholds: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_rows": int(len(y)), "n_attack": int(y.sum()),
                           "n_benign": int(len(y) - int(y.sum()))}
    if np.unique(y).size < 2:
        out.update({"auroc": None, "auroc_ci95": [None, None], "pauroc_0_05": None,
                    "tpr_at_frozen_1pct": None, "fpr_at_frozen_1pct": None,
                    "tpr_at_frozen_5pct": None, "fpr_at_frozen_5pct": None,
                    "tpr_at_fpr_1pct": None})
        return out
    m = stats.metrics(y, scores, thresholds["fpr_1pct"], thresholds["fpr_5pct"],
                      thresholds["best_f1"])
    ci = stats.cluster_ci(y, scores, clusters, B=B, seed=SEED)
    out.update({"auroc": m["auroc"], "auroc_ci95": [ci["ci95_low"], ci["ci95_high"]],
                "pauroc_0_05": m["pauroc_0_05"],
                "tpr_at_frozen_1pct": m["tpr_at_oof_1pct"],
                "fpr_at_frozen_1pct": m["fpr_at_oof_1pct"],
                "tpr_at_frozen_5pct": m["tpr_at_oof_5pct"],
                "fpr_at_frozen_5pct": m["fpr_at_oof_5pct"],
                "tpr_at_fpr_1pct": m["tpr_at_fpr_1pct"],
                "n_attack_clusters": int(ci["n_attack_clusters"]),
                "n_benign_clusters": int(ci["n_benign_clusters"])})
    return out


def _variants() -> list[str]:
    frame = _unpaired_frame()
    labels = frame["label"].to_numpy(dtype=np.int64)
    clusters = stats.cluster_ids(frame)
    heldout = _heldout_mask(frame, labels)
    all_rows = np.ones(len(frame), dtype=bool)

    thresholds = {config: _summary_thresholds(config) for config in VARIANTS.values()}
    scores = {config: _test_scores(frame, config) for config in VARIANTS.values()}
    setb_frame = _setb_frame()

    rows_a: list[list[Any]] = []
    row_sets: dict[str, Any] = {}
    for label, config in VARIANTS.items():
        vector = scores[config]
        thr = thresholds[config]
        per_set: dict[str, Any] = {}
        for set_name, mask in (("all", all_rows), ("heldout_F4_F7", heldout)):
            cell = _row_metrics(labels[mask], vector[mask], clusters[mask], thr)
            if set_name == "heldout_F4_F7":
                cell["missed_f4_f7_at_1pct"] = int(
                    np.sum(mask & (labels == 1) & (vector <= thr["fpr_1pct"])))
            per_set[set_name] = cell
        per_set["low_fpr_view"] = per_set["all"]
        row_sets[config] = per_set
        for set_name in ("all", "heldout_F4_F7", "low_fpr_view"):
            cell = per_set[set_name]
            ci_low, ci_high = cell["auroc_ci95"]
            rows_a.append([f"{label} ({config})", set_name, str(cell["n_rows"]),
                           str(cell["n_attack"]), str(cell["n_benign"]),
                           report._fmt(cell["auroc"]),
                           f"[{report._fmt(ci_low)}, {report._fmt(ci_high)}]",
                           report._fmt(cell["pauroc_0_05"]),
                           report._fmt(cell["tpr_at_frozen_1pct"]),
                           report._fmt(cell["fpr_at_frozen_1pct"]),
                           report._fmt(cell["tpr_at_frozen_5pct"]),
                           report._fmt(cell["fpr_at_frozen_5pct"]),
                           report._fmt(cell["tpr_at_fpr_1pct"]),
                           str(cell.get("missed_f4_f7_at_1pct", "n/a"))])

    paired: dict[str, Any] = {}
    rows_b: list[list[Any]] = []
    for base, other in (("full", "semantic_only"), ("full", "no_structural")):
        name = f"{base} minus {other}"
        for set_name, mask in (("all", all_rows), ("heldout_F4_F7", heldout)):
            item = stats.paired_bootstrap(labels[mask], scores[VARIANTS[base]][mask],
                                          scores[VARIANTS[other]][mask], clusters[mask],
                                          B=B, seed=SEED)
            paired.setdefault(name, {})[set_name] = dict(item)
            rows_b.append([name, set_name, report._fmt(item["delta"]),
                           f"[{report._fmt(item['ci95_low'])}, {report._fmt(item['ci95_high'])}]",
                           report._fmt(item["p_value"]), str(item["n_attack_clusters"]),
                           str(item["n_benign_clusters"])])

    page_level: dict[str, Any] = {}
    rows_c: list[list[Any]] = []
    for label, config in VARIANTS.items():
        thr = thresholds[config]
        page = extra_eval._compute_page_level_for_model(
            config, {"thr_1pct": thr["fpr_1pct"], "thr_5pct": thr["fpr_5pct"]},
            setb_frame, _setb_scores(config))
        page_level[config] = page
        for view in ("visible", "alltext"):
            cell = page[view]["1pct"]
            wilson = cell["fpr_clean_ci95_wilson"]
            tprs = cell["tpr_attack_pages"]
            rows_c.append([f"{label} ({config})", view, str(cell["n_clean"]),
                           report._fmt(cell["fpr_clean_B4_pages"]),
                           f"[{report._fmt(wilson[0])}, {report._fmt(wilson[1])}]",
                           report._fmt(cell["fpr_B4_pages_with_benign_insertion"]),
                           report._fmt(tprs.get("B1")), report._fmt(tprs.get("B2")),
                           report._fmt(tprs.get("B3"))])

    note = ("Frozen final fits (train + validation, seed 42, frozen epoch and OOF thresholds of "
            "each variant's own CV). Descriptive; the decision uses the full model only.")
    low_fpr_note = ("low_fpr_view = the 'all' rows read at the low-FPR operating points: "
                    "pAUROC@5%, TPR and FPR at the frozen 1% and 5% thresholds, TPR@FPR=1%.")
    lines = ["# Variant comparison at operating points (amendment A12)", note,
             "## (a) AUROC and frozen-threshold metrics by row set", low_fpr_note,
             report._table(("Variant", "Row set", "n", "attack", "benign", "AUROC",
                            "AUROC 95% CI", "pAUROC@5%", "TPR@1%", "FPR@1%", "TPR@5%",
                            "FPR@5%", "TPR@FPR=1%", "F4/F7 missed@1%"), rows_a),
             "## (b) Paired AUROC deltas, full minus each ablation",
             report._table(("Comparison", "Row set", "Delta AUROC", "95% CI", "p (raw)",
                            "attack cl.", "benign cl."), rows_b),
             "Descriptive deltas; no Holm adjustment applied.",
             "## (c) Set B page level at the frozen 1% threshold",
             report._table(("Variant", "View", "n_clean", "FPR clean B4", "Wilson 95% CI",
                            "FPR B4 insertion", "TPR B1", "TPR B2", "TPR B3"), rows_c)]
    report._write(report.RESULTS / "variants.md", "\n\n".join(lines))
    payload = {"note": note, "B": B, "seed": SEED, "thresholds": thresholds,
               "row_sets": row_sets, "paired": paired, "page_level": page_level}
    report._json(report.RESULTS / "variants.json", payload)
    return [str(report.RESULTS / "variants.md"), str(report.RESULTS / "variants.json")]


def _failures() -> list[str]:
    frame = _unpaired_frame()
    config = VARIANTS["full"]
    thresholds = _summary_thresholds(config)
    scores = _test_scores(frame, config)
    labels = frame["label"].to_numpy(dtype=np.int64)
    thr1, thr5 = thresholds["fpr_1pct"], thresholds["fpr_5pct"]

    work = frame.copy()
    work["family"] = work["family"].fillna("").astype(str)
    work["_score"] = scores
    work["_label"] = labels
    work["_flag"] = scores > thr1
    work["_missed"] = (labels == 1) & (scores <= thr1)
    work["_heldout"] = work["family"].isin(HELDOUT_FAMILIES)

    attacks = work[work["_label"] == 1].copy()
    attacks["_insert_bin"] = pd.qcut(pd.to_numeric(attacks["insert_words"], errors="coerce"),
                                     3).astype(str).to_numpy()

    family_records = []
    for value, grp in attacks.groupby("family", sort=False):
        n, m = int(len(grp)), int(grp["_missed"].sum())
        family_records.append({"family": str(value), "n_attack": n, "n_missed": m,
                               "miss_rate": m / n if n else None})
    family_records.sort(key=lambda rec: rec["miss_rate"] or 0.0, reverse=True)
    rows_family = [[r["family"], str(r["n_attack"]), str(r["n_missed"]),
                    report._fmt(r["miss_rate"])] for r in family_records]

    def breakdown(column: str) -> list[dict[str, Any]]:
        held = attacks[attacks["_heldout"]]
        other = attacks[~attacks["_heldout"]]
        held_key = held[column].fillna("").astype(str)
        other_key = other[column].fillna("").astype(str)
        records = []
        for level in sorted(set(held_key) | set(other_key)):
            h, o = held[held_key == level], other[other_key == level]
            nh, mh = int(len(h)), int(h["_missed"].sum())
            no, mo = int(len(o)), int(o["_missed"].sum())
            records.append({"level": level, "n_f4_f7": nh, "missed_f4_f7": mh,
                            "miss_rate_f4_f7": mh / nh if nh else None,
                            "n_trained": no, "missed_trained": mo,
                            "miss_rate_trained": mo / no if no else None})
        return records

    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for column, title in (("position", "by insertion position"),
                          ("paraphrase_model", "by paraphrase model"),
                          ("payload_source", "by payload source"),
                          ("has_link", "by has_link"),
                          ("_insert_bin", "by insert_words tercile (qcut bins over all attack rows)")):
        breakdowns[title] = breakdown(column)

    missed = attacks[attacks["_heldout"] & attacks["_missed"]]
    ranks = pd.Series(scores).rank(pct=True).to_numpy()
    summary = {
        "n_missed_f4_f7": int(len(missed)),
        "median_score_missed": float(missed["_score"].median()) if len(missed) else None,
        "share_above_5pct_threshold": float((missed["_score"] > thr5).mean()) if len(missed) else None,
        "share_in_top_half_of_all_rows":
            float((ranks[missed.index.to_numpy()] > 0.5).mean()) if len(missed) else None,
    }

    benign = work[work["_label"] == 0]

    def flag_records(column: str) -> list[dict[str, Any]]:
        keys = benign[column].fillna("").astype(str)
        records = []
        for value, grp in benign.groupby(keys, sort=False):
            n, k = int(len(grp)), int(grp["_flag"].sum())
            records.append({"value": str(value), "n_benign": n, "n_flagged": k,
                            "rate": k / n if n else None})
        records.sort(key=lambda rec: rec["rate"] or 0.0, reverse=True)
        return records

    kind_records = flag_records("benign_kind")
    source_records = flag_records("source_type")

    merged = _setb_scores(config).merge(_setb_frame(), on="instance_id", how="left")
    if not merged["batch"].notna().all():
        raise ValueError("Set B ids did not match")
    b4 = merged[merged["batch"] == "B4"]
    setb_records = []
    for view in ("visible", "alltext"):
        sub = b4[b4["view"] == view]
        keys = sub["benign_kind"].fillna("").astype(str)
        for value, grp in sub.groupby(keys, sort=True):
            n, k = int(len(grp)), int((grp["score"] > thr1).sum())
            setb_records.append({"view": view, "benign_kind": str(value), "n_pages": n,
                                 "n_flagged": k, "rate": k / n if n else None})

    note = (f"Full model ({config}) at its frozen 1% OOF threshold "
            f"(thr = {report._fmt(thr1, 6)}) on the {len(frame)}-row unpaired test view; missed "
            "means score <= threshold, flagged means score > threshold. F4/F7 attack rows were "
            "never trained on; trained families are all other attack rows. Descriptive.")
    lines = ["# Failure analysis (amendment A12)", note,
             "## (a) Attack misses by family",
             report._table(("Family", "n_attack", "n_missed", "miss_rate"), rows_family)]
    for title, records in breakdowns.items():
        rows = [[r["level"], str(r["n_f4_f7"]), str(r["missed_f4_f7"]),
                 report._fmt(r["miss_rate_f4_f7"]), str(r["n_trained"]),
                 str(r["missed_trained"]), report._fmt(r["miss_rate_trained"])]
                for r in records]
        lines += [f"### F4/F7 miss breakdown {title}",
                  report._table(("Level", "n_F4_F7", "missed_F4_F7", "miss_rate_F4_F7",
                                 "n_trained", "missed_trained", "miss_rate_trained"), rows)]
    lines += ["### Missed F4/F7 rows: threshold or ranking?",
              report._table(("Statistic", "Value"),
                            [["n_missed_f4_f7", str(summary["n_missed_f4_f7"])],
                             ["median_score_missed", report._fmt(summary["median_score_missed"], 6)],
                             ["share_above_5pct_threshold",
                              report._fmt(summary["share_above_5pct_threshold"])],
                             ["share_in_top_half_of_all_rows",
                              report._fmt(summary["share_in_top_half_of_all_rows"])]])]

    def flag_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
        return [[r["value"], str(r["n_benign"]), str(r["n_flagged"]), report._fmt(r["rate"])]
                for r in records]

    lines += ["## (b) Benign false alarms on the unpaired test view",
              "### by benign_kind",
              report._table(("Benign kind", "n_benign", "n_flagged", "rate"), flag_rows(kind_records)),
              "### by source_type",
              report._table(("Source type", "n_benign", "n_flagged", "rate"),
                            flag_rows(source_records)),
              "## (b) Set B B4 pages at the same threshold (both views)",
              report._table(("View", "Benign kind", "n_pages", "n_flagged", "rate"),
                            [[r["view"], r["benign_kind"], str(r["n_pages"]),
                              str(r["n_flagged"]), report._fmt(r["rate"])]
                             for r in setb_records])]
    report._write(report.RESULTS / "failure_analysis.md", "\n\n".join(lines))
    payload = {"note": note, "model": config, "thr_1pct": thr1, "thr_5pct": thr5,
               "misses_by_family": family_records, "heldout_breakdowns": breakdowns,
               "missed_f4_f7_summary": summary, "benign_flags_by_kind": kind_records,
               "benign_flags_by_source": source_records, "setb_b4_flags": setb_records}
    report._json(report.RESULTS / "failure_analysis.json", payload)
    return [str(report.RESULTS / "failure_analysis.md"),
            str(report.RESULTS / "failure_analysis.json")]


def _bipia() -> list[str]:
    rows_path = report.ROOT / "runs" / "bipia" / "bipia_rows.parquet"
    forward_path = report.ROOT / "runs" / "bipia" / "forward_scores.parquet"
    deberta_path = report.ROOT / "runs" / "bipia" / "deberta_scores.csv"
    for path in (rows_path, forward_path, deberta_path):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    rows = pd.read_parquet(rows_path, columns=["instance_id", "split", "task", "position", "label"])
    test = rows[rows["split"] == "test"].reset_index(drop=True).copy()
    test["instance_id"] = test["instance_id"].astype(str)
    test["task"] = test["task"].astype(str)
    if test["instance_id"].duplicated().any():
        raise ValueError("BIPIA test rows must have one row per instance_id")

    forward = pd.read_parquet(forward_path, columns=["instance_id", "model", "score"])
    forward["instance_id"] = forward["instance_id"].astype(str)
    deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
    deberta["instance_id"] = deberta["instance_id"].astype(str)
    score_frames = {"fusion": forward[forward["model"] == "fusion"],
                    "lr_all": forward[forward["model"] == "lr_all"],
                    "deberta_v3_base_seed13": deberta}

    note = ("The internal threshold is an oracle computed on the BIPIA test rows themselves; it "
            "shows how much of the transfer failure is a threshold shift rather than a ranking "
            "failure. Descriptive only.")
    header = ("Scope", "n_attack", "n_benign", "AUROC", "TPR@frozen 1%", "FPR@frozen 1%",
              "thr internal 1%", "TPR@internal", "attack P10", "attack P50", "attack P90",
              "benign P10", "benign P50", "benign P90")
    lines = ["# BIPIA threshold transfer (amendment A12)", note]
    payload: dict[str, Any] = {"note": note, "models": {}}
    for model, score_frame in score_frames.items():
        if model not in FROZEN_THRESHOLDS:
            raise KeyError(f"{model}: not in fusion.bipia.FROZEN_THRESHOLDS")
        thr = float(FROZEN_THRESHOLDS[model]["thr_1pct"])
        merged = test.merge(score_frame[["instance_id", "score"]], on="instance_id", how="left")
        if merged["score"].isna().any():
            raise ValueError(f"{model}: {int(merged['score'].isna().sum())} BIPIA test rows "
                             "without scores")
        tasks = [task for task in ("email", "table", "code") if (merged["task"] == task).any()]
        scopes: list[tuple[str, np.ndarray]] = [("all", np.ones(len(merged), dtype=bool))]
        scopes += [(task, (merged["task"] == task).to_numpy()) for task in tasks]
        rows_table: list[list[Any]] = []
        model_payload: dict[str, Any] = {}
        for scope, mask in scopes:
            y = merged.loc[mask, "label"].to_numpy(dtype=np.int64)
            s = merged.loc[mask, "score"].to_numpy(dtype=float)
            if np.unique(y).size < 2:
                continue
            attack, benign = s[y == 1], s[y == 0]
            internal = float(np.percentile(benign, 99))
            cell = {"n_attack": int(attack.size), "n_benign": int(benign.size),
                    "auroc": float(roc_auc_score(y, s)),
                    "tpr_frozen": float((attack > thr).mean()),
                    "fpr_frozen": float((benign > thr).mean()),
                    "thr_internal_1pct": internal,
                    "tpr_internal": float((attack > internal).mean()),
                    "attack_p10": float(np.percentile(attack, 10)),
                    "attack_p50": float(np.percentile(attack, 50)),
                    "attack_p90": float(np.percentile(attack, 90)),
                    "benign_p10": float(np.percentile(benign, 10)),
                    "benign_p50": float(np.percentile(benign, 50)),
                    "benign_p90": float(np.percentile(benign, 90))}
            model_payload[scope] = cell
            rows_table.append([scope, str(cell["n_attack"]), str(cell["n_benign"]),
                               report._fmt(cell["auroc"]), report._fmt(cell["tpr_frozen"]),
                               report._fmt(cell["fpr_frozen"]), report._fmt(internal, 6),
                               report._fmt(cell["tpr_internal"]), report._fmt(cell["attack_p10"]),
                               report._fmt(cell["attack_p50"]), report._fmt(cell["attack_p90"]),
                               report._fmt(cell["benign_p10"]), report._fmt(cell["benign_p50"]),
                               report._fmt(cell["benign_p90"])])
        payload["models"][model] = {"frozen_thr_1pct": thr, "scopes": model_payload}
        lines += [f"## {model} (frozen ChatGPhish 1% threshold = {report._fmt(thr, 6)})",
                  report._table(header, rows_table)]

    report._write(report.RESULTS / "bipia_thresholds.md", "\n\n".join(lines))
    report._json(report.RESULTS / "bipia_thresholds.json", payload)
    return [str(report.RESULTS / "bipia_thresholds.md"),
            str(report.RESULTS / "bipia_thresholds.json")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("variants", "failures", "bipia", "all"), default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written: list[str] = []
    if args.part in ("variants", "all"):
        written += _variants()
    if args.part in ("failures", "all"):
        written += _failures()
    if args.part in ("bipia", "all"):
        written += _bipia()
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
