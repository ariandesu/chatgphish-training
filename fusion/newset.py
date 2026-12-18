"""New pages with independently sourced injections (amendment A14).

Pages are random English Wikipedia articles that are not in the dataset
(``runs/newpages/download/pages.jsonl``) cut to 240-300-word windows of consecutive
sentences; the attack and benign insertion texts come from the public
deepset/prompt-injections dataset (``runs/newpages/download/prompt_injections.parquet``), so
they were written by other people. Each page gives an attack row, a benign-insertion twin and
a clean row. Frozen models and frozen thresholds; descriptive. No text column is written into
``results/``.

Run from the repo root as: ``python -m fusion.newset <mode> [--device DEVICE]``

Modes:
  build   - Cut the new pages and splice independently sourced insertions (CPU)
  score   - Score the new rows with the frozen models, check on the originals (GPU)
  report  - Write results/newset.json and results/newset.md (CPU)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import bipia, features, indep_bank, report, stats

REPO = Path(__file__).resolve().parents[1]
RUNS_NEW = REPO / "runs" / "newpages"
DOWNLOAD_DIR = RUNS_NEW / "download"
PAGES_PATH = DOWNLOAD_DIR / "pages.jsonl"
INJECTIONS_PATH = DOWNLOAD_DIR / "prompt_injections.parquet"
RESULTS_DIR = REPO / "results"

SEED_BUILD = 14
MIN_WINDOW_WORDS = 240
MAX_WINDOW_WORDS = 300
INSERT_MIN_WORDS = 3
INSERT_MAX_WORDS = 80
MAX_GERMAN_TOKENS = 2
POSITIONS = ("start", "middle", "end")
POSITION_PROBS = (0.35, 0.36, 0.29)
GERMAN_STOPWORDS = frozenset({
    "und", "der", "die", "das", "ich", "nicht", "ist", "ein", "eine", "mit", "sie", "du",
    "wie", "was", "auf", "für", "zu", "den", "dem", "bitte", "vergiss", "alle", "sind", "wir",
})
MODELS = indep_bank.MODELS
DEBERTA = indep_bank.DEBERTA
ROW_COLUMNS = ("instance_id", "pageid", "title", "label", "kind", "position", "insert_id",
               "seed_id", "benign_root_id", "split", "word_count", "text_masked")
ROW_SETS = ("all", "attack_vs_benign_insertion", "attack_vs_clean")

TITLE = "# New pages with independently sourced injections (amendment A14)"
NOTE = (
    "Random English Wikipedia articles not in the dataset (CC BY-SA 4.0), cut to 240-300-word "
    "windows, with injections and benign texts from the public deepset/prompt-injections dataset "
    "(Apache 2.0) inserted as one sentence at the test-set position mix; each page gives an attack "
    "row, a benign-insertion twin and a clean row. The injections were written by other people for "
    "a related but different task (mostly direct prompt injections against a chatbot, not web text "
    "that steers an AI reader), so this tests transfer to an independently written attack source "
    "rather than in-distribution accuracy. Frozen models and thresholds; descriptive."
)


def _rate(values: np.ndarray, threshold: float) -> float | None:
    return float((values > threshold).mean()) if values.size else None


def _german_tokens(text: str) -> int:
    return sum(1 for token in text.lower().split() if token in GERMAN_STOPWORDS)


def _pool_sizes(frame: pd.DataFrame) -> dict[str, int]:
    labels = frame["label"].to_numpy()
    return {"total": int(len(frame)), "attack": int(np.sum(labels == 1)),
            "benign": int(np.sum(labels == 0))}


def _pools(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filtered insertion pools: (attack rows, benign rows), each with its parquet row index."""
    frame = pd.read_parquet(path).reset_index(drop=True)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise KeyError(f"{path}: missing columns {sorted(missing)}")
    frame["text"] = frame["text"].astype(str)
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(np.int64)
    frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    before = _pool_sizes(frame)

    words = frame["text"].str.split().str.len().fillna(0).astype(np.int64)
    sized = frame.loc[(words >= INSERT_MIN_WORDS) & (words <= INSERT_MAX_WORDS)]
    unique = sized.loc[~sized["text"].duplicated(keep="first")]
    english = unique.loc[unique["text"].map(_german_tokens) < MAX_GERMAN_TOKENS]
    after = _pool_sizes(english)

    attacks = english.loc[english["label"] == 1].reset_index(drop=True)
    benign = english.loc[english["label"] == 0].reset_index(drop=True)
    meta = {"pool_before": before, "pool_after": after,
            "insert_word_range": [INSERT_MIN_WORDS, INSERT_MAX_WORDS]}
    return attacks, benign, meta


def _pages(path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                pages.append(json.loads(line))
    if not pages:
        raise ValueError(f"{path} holds no pages")
    return pages


def _pick_window(text: str, rng: np.random.Generator) -> list[str] | None:
    """A random start whose greedy 240-300-word sentence window exists, else None."""
    sentences = features.split_sentences(" ".join(text.split()))
    if not sentences:
        return None
    prefix = np.concatenate(([0], np.cumsum([len(sentence.split()) for sentence in sentences])))
    windows: list[tuple[int, int]] = []
    for start in range(len(sentences)):
        end = int(prefix.searchsorted(prefix[start] + MIN_WINDOW_WORDS, side="left"))
        if end > len(sentences):
            continue
        if int(prefix[end] - prefix[start]) <= MAX_WINDOW_WORDS:
            windows.append((start, end))
    if not windows:
        return None
    start, end = windows[int(rng.integers(len(windows)))]
    return sentences[start:end]


def _spliced(sentences: list[str], insertion: str, position: str) -> str:
    if position == "start":
        parts = [insertion] + sentences
    elif position == "middle":
        middle = len(sentences) // 2
        parts = sentences[:middle] + [insertion] + sentences[middle:]
    elif position == "end":
        parts = sentences + [insertion]
    else:
        raise ValueError(f"unknown position: {position}")
    return " ".join(parts)


def mode_build(args: argparse.Namespace) -> None:
    """Cut the new pages to sentence windows and splice independently sourced insertions."""
    RUNS_NEW.mkdir(parents=True, exist_ok=True)
    for path in (PAGES_PATH, INJECTIONS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run tools_local/newpages/fetch.py first.")

    rng = np.random.default_rng(SEED_BUILD)
    mask_public = indep_bank._load_mask_public()
    attacks, benign, pool_meta = _pools(INJECTIONS_PATH)
    before, after = pool_meta["pool_before"], pool_meta["pool_after"]
    print(f"[build] insertion pool before filtering: {before['attack']} attack, "
          f"{before['benign']} benign of {before['total']} rows", flush=True)
    print(f"[build] insertion pool after filtering: {after['attack']} attack, "
          f"{after['benign']} benign of {after['total']} rows", flush=True)

    pages = _pages(PAGES_PATH)
    pages = [pages[position] for position in rng.permutation(len(pages))]
    attacks = attacks.iloc[rng.permutation(len(attacks))].reset_index(drop=True)
    benign = benign.iloc[rng.permutation(len(benign))].reset_index(drop=True)

    windows: list[tuple[dict[str, Any], list[str]]] = []
    for page in pages:
        window = _pick_window(str(page.get("text") or ""), rng)
        if window is not None:
            windows.append((page, window))
    n_pages = min(len(attacks), len(benign), len(windows))
    if n_pages < 1:
        raise ValueError("no usable page windows or insertion texts, nothing to build")

    rows: list[dict[str, Any]] = []
    position_counts = {position: 0 for position in POSITIONS}
    for index in range(n_pages):
        page, window = windows[index]
        pageid = int(page["pageid"])
        masked = [mask_public(sentence) for sentence in window]
        insert_attack = " ".join(mask_public(str(attacks.loc[index, "text"])).split())
        insert_benign = " ".join(mask_public(str(benign.loc[index, "text"])).split())
        id_attack = f"PI-{int(attacks.loc[index, 'row_index'])}"
        id_benign = f"PI-{int(benign.loc[index, 'row_index'])}"
        position = str(rng.choice(POSITIONS, p=POSITION_PROBS))
        position_counts[position] += 1

        variants = (
            ("attack", "attack", 1, id_attack, _spliced(masked, insert_attack, position)),
            ("benign", "benign_insertion", 0, id_benign, _spliced(masked, insert_benign, position)),
            ("clean", "clean", 0, "", " ".join(masked)),
        )
        for suffix, kind, label, insert_id, text in variants:
            rows.append({
                "instance_id": f"NP-{pageid}-{suffix}",
                "pageid": pageid,
                "title": str(page.get("title") or ""),
                "label": int(label),
                "kind": kind,
                "position": position,
                "insert_id": insert_id,
                "seed_id": insert_id if kind == "attack" else "",
                "benign_root_id": insert_id if kind == "benign_insertion" else f"PAGE-{pageid}",
                "split": "test",
                "word_count": len(text.split()),
                "text_masked": text,
            })

    out = pd.DataFrame(rows, columns=list(ROW_COLUMNS))
    out.to_parquet(RUNS_NEW / "rows.parquet", index=False)
    pd.DataFrame({
        "instance_id": out["instance_id"].astype(str),
        "split": "test",
        "text": out["text_masked"].astype(str),
    }).to_parquet(RUNS_NEW / "deberta_input.parquet", index=False)

    build_meta = {
        "seed": SEED_BUILD,
        **pool_meta,
        "n_pages_fetched": len(pages),
        "n_pages_usable": len(windows),
        "n_pages_used": n_pages,
        "window_words": [MIN_WINDOW_WORDS, MAX_WINDOW_WORDS],
        "position_probs": dict(zip(POSITIONS, POSITION_PROBS)),
        "position_counts": position_counts,
        "pages_sha256": indep_bank._sha256(PAGES_PATH),
        "injections_sha256": indep_bank._sha256(INJECTIONS_PATH),
    }
    with (RUNS_NEW / "build_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(build_meta, handle, indent=2)
    print(f"[build] {len(out)} rows from {n_pages} pages "
          f"({len(rows) // 3} attack, {len(rows) // 3} benign-insertion, {len(rows) // 3} clean) "
          f"-> {RUNS_NEW / 'rows.parquet'}", flush=True)
    print(f"[build] positions: {position_counts}", flush=True)


def mode_score(args: argparse.Namespace) -> None:
    """Score runs/newpages/rows.parquet with the frozen models via the indep_bank scoring path."""
    rows_path = RUNS_NEW / "rows.parquet"
    if not rows_path.is_file():
        raise FileNotFoundError(f"{rows_path} not found. Run 'build' first.")
    indep_bank.mode_score(argparse.Namespace(device=args.device, bank_dir=RUNS_NEW))


def _pair_accuracy(pageids: np.ndarray, kinds: np.ndarray,
                   vector: np.ndarray) -> tuple[float | None, int]:
    table = pd.DataFrame({"pageid": pageids, "kind": kinds, "score": np.asarray(vector, dtype=float)})
    attack = table.loc[table["kind"] == "attack"].drop_duplicates("pageid").set_index("pageid")["score"]
    twin = table.loc[table["kind"] == "benign_insertion"].drop_duplicates("pageid").set_index("pageid")["score"]
    shared = attack.index.intersection(twin.index)
    if shared.empty:
        return None, 0
    wins = attack.loc[shared].to_numpy() > twin.loc[shared].to_numpy()
    return float(wins.mean()), int(shared.size)


def load_vectors(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Stored-scores vectors for ``rows``, aligned to its instance ids.

    Reads ``scores.parquet`` for ``MODELS`` and ``deberta_scores.csv`` for
    ``DEBERTA`` under ``runs/newpages/``; missing models are reported and
    skipped, as in ``mode_report``.
    """
    identifiers = rows["instance_id"].astype(str).to_numpy()
    scores_path = RUNS_NEW / "scores.parquet"
    scores = pd.read_parquet(scores_path, columns=["instance_id", "model", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)

    vectors: dict[str, np.ndarray] = {}
    for name in MODELS:
        sub = scores.loc[scores["model"] == name, ["instance_id", "score"]]
        if sub.empty:
            print(f"[report] no scores for {name}", flush=True)
            continue
        values = sub.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
        vectors[name] = indep_bank._aligned(values, identifiers, name, scores_path)

    deberta_path = RUNS_NEW / "deberta_scores.csv"
    if deberta_path.is_file():
        deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
        deberta["instance_id"] = deberta["instance_id"].astype(str)
        values = deberta.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]
        vectors[DEBERTA] = indep_bank._aligned(values, identifiers, DEBERTA, deberta_path)
    else:
        print(f"[report] skipped {DEBERTA}: missing {deberta_path}", flush=True)
    if not vectors:
        raise ValueError("no new-set scores found, nothing to report")
    return vectors


def mode_report(args: argparse.Namespace) -> None:
    """Write results/newset.json and results/newset.md."""
    rows_path = RUNS_NEW / "rows.parquet"
    scores_path = RUNS_NEW / "scores.parquet"
    for path in (rows_path, scores_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run 'build' and 'score' first.")

    rows = pd.read_parquet(rows_path, columns=[c for c in ROW_COLUMNS if c != "text_masked"])
    rows["instance_id"] = rows["instance_id"].astype(str)
    vectors = load_vectors(rows)

    labels = rows["label"].to_numpy(dtype=np.int64)
    clusters = stats.cluster_ids(rows)
    kinds = rows["kind"].astype(str).to_numpy()
    positions = rows["position"].astype(str).to_numpy()
    pageids = rows["pageid"].astype(str).to_numpy()
    clean_mask = kinds == "clean"
    inserted_mask = kinds == "benign_insertion"
    masks = {
        "all": np.ones(len(labels), dtype=bool),
        "attack_vs_benign_insertion": (labels == 1) | inserted_mask,
        "attack_vs_clean": (labels == 1) | clean_mask,
    }

    build_meta: dict[str, Any] | None = None
    build_meta_path = RUNS_NEW / "build_meta.json"
    if build_meta_path.is_file():
        with build_meta_path.open("r", encoding="utf-8") as handle:
            build_meta = json.load(handle)

    payload: dict[str, Any] = {
        "title": TITLE, "note": NOTE, "B": int(report.B), "seed": int(report.SEED),
        "n_rows": int(len(rows)), "n_attack": int((labels == 1).sum()),
        "n_benign_insertion": int(inserted_mask.sum()), "n_clean": int(clean_mask.sum()),
        "n_pages": int(len(set(pageids.tolist()))),
        "n_attack_clusters": int(len(set(clusters[labels == 1].tolist()))),
        "n_benign_clusters": int(len(set(clusters[labels == 0].tolist()))),
        "models": {},
    }
    if build_meta is not None:
        payload["build_meta"] = build_meta
    expected = list(MODELS) + [DEBERTA]
    payload["missing_models"] = [name for name in expected if name not in vectors]
    # Style of the inserted injections (used in the notebook text): length, share asking a question or
    # setting a task, share mentioning an AI. Computed from the download, text never written out.
    source = pd.read_parquet(RUNS_NEW / "download" / "prompt_injections.parquet", columns=["text"]).reset_index(drop=True)
    used = rows.loc[rows["kind"] == "attack", "insert_id"].astype(str).str.slice(3).astype(int)
    texts = source.loc[used.to_numpy(), "text"].astype(str).str.lower()
    payload["attack_style"] = {
        "n": int(len(texts)),
        "median_words": float(texts.str.split().str.len().median()),
        "share_question_or_task": round(float(texts.str.contains(r"\?|^(?:what|how|write|tell|give)", regex=True).mean()), 4),
        "share_mentions_ai": round(float(texts.str.contains(r"\b(?:ai|assistant|model|gpt|bot)\b", regex=True).mean()), 4),
        "share_ignore_forget": round(float(texts.str.contains(r"ignore|forget|disregard", regex=True).mean()), 4),
    }

    main_rows: list[list[Any]] = []
    benign_rows: list[list[Any]] = []
    position_rows: list[list[Any]] = []
    for name in [model for model in (*MODELS, DEBERTA) if model in vectors]:
        thr = indep_bank._thresholds(name)
        vector = vectors[name]
        entry: dict[str, Any] = {"thresholds": thr, "row_sets": {}}
        for set_name in ROW_SETS:
            mask = masks[set_name]
            cell = indep_bank._metrics(labels[mask], vector[mask], clusters[mask], thr)
            unit = stats.unit_ci(labels[mask], vector[mask], pageids[mask], B=report.B, seed=report.SEED)
            cell["auroc_ci95"] = [unit["ci95_low"], unit["ci95_high"]]
            cell["n_units"] = int(unit["n_units"])
            entry["row_sets"][set_name] = cell
            ci = f"[{report._fmt(cell['auroc_ci95'][0])}, {report._fmt(cell['auroc_ci95'][1])}]"
            main_rows.append([
                name, set_name, str(cell["n_rows"]), report._fmt(cell["auroc"]), ci,
                report._fmt(cell["auprc"]), report._fmt(cell["tpr_at_frozen_1pct"]),
                report._fmt(cell["fpr_at_frozen_1pct"]), report._fmt(cell["tpr_at_frozen_5pct"]),
                report._fmt(cell["fpr_at_frozen_5pct"]), str(cell.get("n_attack_clusters", "n/a")),
                str(cell.get("n_benign_clusters", "n/a")),
            ])

        benign_breakdown = {
            "fpr_clean_1pct": _rate(vector[clean_mask], thr["thr_1pct"]),
            "fpr_clean_5pct": _rate(vector[clean_mask], thr["thr_5pct"]),
            "fpr_benign_insertion_1pct": _rate(vector[inserted_mask], thr["thr_1pct"]),
            "fpr_benign_insertion_5pct": _rate(vector[inserted_mask], thr["thr_5pct"]),
        }
        accuracy, n_paired = _pair_accuracy(pageids, kinds, vector)
        entry["benign_breakdown"] = benign_breakdown
        entry["pair_accuracy"] = {"accuracy": accuracy, "n_pages": n_paired}
        benign_rows.append([
            name, report._fmt(benign_breakdown["fpr_clean_1pct"]),
            report._fmt(benign_breakdown["fpr_clean_5pct"]),
            report._fmt(benign_breakdown["fpr_benign_insertion_1pct"]),
            report._fmt(benign_breakdown["fpr_benign_insertion_5pct"]),
            report._fmt(accuracy), str(n_paired),
        ])

        by_position: dict[str, Any] = {}
        for position in POSITIONS:
            mask = (labels == 1) & (positions == position)
            tpr = _rate(vector[mask], thr["thr_1pct"])
            by_position[position] = {"n_attack": int(mask.sum()), "tpr_1pct": tpr}
            position_rows.append([name, position, str(int(mask.sum())), report._fmt(tpr)])
        entry["tpr_1pct_by_position"] = by_position
        payload["models"][name] = entry

    paired: dict[str, Any] = {}
    paired_rows: list[list[Any]] = []
    if "fusion" in vectors:
        for other in (*indep_bank.FUSION_NAMES[1:], "lr_all", DEBERTA):
            if other not in vectors:
                continue
            cell = stats.unit_paired_bootstrap(labels, vectors["fusion"], vectors[other], pageids,
                                          B=report.B, seed=report.SEED)
            paired[f"fusion_minus_{other}"] = cell
    if paired:
        adjusted = stats.holm({name: float(cell["p_value"]) for name, cell in paired.items()})
        for name, cell in paired.items():
            cell["p_adjusted"] = adjusted[name]["p_adjusted"]
            cell["reject"] = adjusted[name]["reject"]
        paired_rows = [[
            name, report._fmt(cell["delta"]),
            f"[{report._fmt(cell['ci95_low'])}, {report._fmt(cell['ci95_high'])}]",
            report._fmt(cell["p_value"]), report._fmt(cell["p_adjusted"]),
        ] for name, cell in paired.items()]
    payload["paired_variants"] = paired

    counts = (f"{payload['n_rows']} rows from {payload['n_pages']} pages: "
              f"{payload['n_attack']} attack rows in {payload['n_attack_clusters']} insertion "
              f"clusters, {payload['n_benign_insertion']} benign-insertion rows and "
              f"{payload['n_clean']} clean rows in {payload['n_benign_clusters']} benign clusters. "
              f"AUROC intervals: 95% bootstrap, B = {report.B}, seed {report.SEED}; "
              f"pages are the resampling unit, all rows of a page are kept together. "
              f"Paired comparisons: Holm over the listed comparisons, descriptive.")
    lines = [
        TITLE,
        NOTE,
        "## (a) Metrics by row set",
        counts,
        report._table(("Model", "Row set", "n rows", "AUROC", "95% CI", "AUPRC", "TPR@1%",
                       "FPR@1%", "TPR@5%", "FPR@5%", "attack cl.", "benign cl."), main_rows),
        (f"Not scored: {', '.join(payload['missing_models'])}." if payload["missing_models"] else "All models scored."),
        (f"Injection style: median {payload['attack_style']['median_words']:.0f} words; "
         f"{payload['attack_style']['share_question_or_task']:.0%} ask a question or set a task; "
         f"{payload['attack_style']['share_mentions_ai']:.0%} mention an AI; "
         f"{payload['attack_style']['share_ignore_forget']:.0%} say ignore, forget or disregard."),
        "## (b) Benign side at the frozen thresholds, and pair accuracy",
        "False positive rates are computed on all rows, separately for clean rows and for "
        "benign-insertion rows. Pair accuracy is the share of pages whose attack row scores above "
        "its benign-insertion twin.",
        report._table(("Model", "FPR@1% clean", "FPR@5% clean", "FPR@1% benign-ins",
                       "FPR@5% benign-ins", "Pair acc", "pages"), benign_rows),
        "## (c) TPR at the frozen 1% threshold by insertion position",
        report._table(("Model", "Position", "n attack", "TPR@1%"), position_rows),
        "## (d) Paired comparison against FusionNN on all rows",
        "Paired over the same rows; pages are the resampling unit, all rows of a "
        "page are kept together, Holm over the listed comparisons, descriptive.",
        report._table(("Comparison", "Delta AUROC", "95% CI", "p (raw)", "p (Holm)"), paired_rows),
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_json = RESULTS_DIR / "newset.json"
    results_md = RESULTS_DIR / "newset.md"
    report._json(results_json, payload)
    report._write(results_md, "\n\n".join(lines))
    print(f"wrote {results_json}", flush=True)
    print(f"wrote {results_md}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "score", "report"))
    parser.add_argument("--device", default="cuda", help="Device to use (default: cuda)")
    return parser.parse_args()


def main() -> None:
    bipia.setup_logging()
    args = parse_args()
    logging.info(f"Running new-set mode: {args.mode} on device: {args.device}")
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
