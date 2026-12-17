"""Write the reproducibility package under ``results/repro``.

Run ``python -m fusion.export_repro`` from the repository root: it exports the
unpaired test scores with their cluster ids, every frozen test-score file, the
CV fold assignment, the frozen development artefacts and a checksum of the
released dataset. Nothing is retrained or rescored here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import data, report_data, seeds, stats


def _emit(path: Path) -> None:
    print(f"[export_repro] wrote {path}", flush=True)


def _missing(path: Path) -> None:
    print(f"[export_repro] skipped {path}: missing", flush=True)


def _missing_or_raise(path: Path, strict: bool = False) -> None:
    if strict:
        raise SystemExit(f"[export_repro] missing {path}")
    _missing(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _first_scores(path: Path) -> pd.Series:
    scores = pd.read_parquet(path, columns=["instance_id", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)
    return scores.drop_duplicates("instance_id", keep="first").set_index("instance_id")["score"]


def _unpaired_scores(root: Path, out: Path) -> None:
    frame, models, _ = report_data.load_unpaired_scores(root)
    table = pd.DataFrame({
        "instance_id": frame["instance_id"].astype(str).to_numpy(),
        "label": frame["label"].to_numpy(),
        "cluster_id": stats.cluster_ids(frame),
    })
    for name in models:
        if name in frame:
            table[name] = frame[name].to_numpy(dtype=float)
    trainonly = root / "runs" / "final_trainonly" / "fusion_P4k1" / "test_scores.parquet"
    if trainonly.is_file():
        table["fusion_trainonly"] = table["instance_id"].map(_first_scores(trainonly))
        if table["fusion_trainonly"].isna().any():
            raise SystemExit("[export_repro] train-only scores missing for some unpaired rows")
    target = out / "test_unpaired_scores.csv"
    table.to_csv(target, index=False)
    _emit(target)


def _score_files(root: Path, out: Path) -> None:
    for directory, prefix in ((root / "runs" / "final", "final_"),
                              (root / "runs" / "final_trainonly", "trainonly_final_")):
        for path in sorted(directory.glob("*/test_scores.parquet")):
            scores = pd.read_parquet(path, columns=["instance_id", "score"])
            scores["instance_id"] = scores["instance_id"].astype(str)
            target = out / f"{prefix}{path.parent.name}_test_scores.csv"
            scores.to_csv(target, index=False)
            _emit(target)


def _seed_scores(root: Path, out: Path, strict: bool = False) -> None:
    frame, _, _ = report_data.load_unpaired_scores(root)
    table = pd.DataFrame({
        "instance_id": frame["instance_id"].astype(str).to_numpy(),
    })
    for seed in seeds.FUSION_SEEDS:
        path = Path(seeds._fusion_dir(root, seed)) / "test_scores.parquet"
        if not path.is_file():
            _missing_or_raise(path, strict)
            continue
        table[f"fusion_s{seed}"] = seeds._aligned(frame, path)
    for seed in seeds.DEBERTA_SEEDS:
        path = Path(seeds._deberta_dir(root, seed)) / "scores_test.csv"
        if not path.is_file():
            _missing_or_raise(path, strict)
            continue
        table[f"deberta_s{seed}"] = seeds._aligned(frame, path)
    target = out / "seeds_test_scores.csv"
    table.to_csv(target, index=False)
    _emit(target)
    seeds_path = root / "results" / "seeds.json"
    if not seeds_path.is_file():
        _missing_or_raise(seeds_path, strict)
    else:
        target = out / "seeds.json"
        shutil.copy2(seeds_path, target)
        _emit(target)


def _cv_folds(root: Path, out: Path, strict: bool = False) -> None:
    path = root / "runs" / "phase2" / "fusion_P4k1" / "oof.parquet"
    if not path.is_file():
        _missing_or_raise(path, strict)
        return
    folds = pd.read_parquet(path, columns=["instance_id", "seed", "fold"])
    folds["instance_id"] = folds["instance_id"].astype(str)
    folds = folds.sort_values(["seed", "fold", "instance_id"], kind="stable")
    target = out / "cv_folds.csv.gz"
    folds.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0})
    _emit(target)


def _frozen(root: Path, out: Path, strict: bool = False) -> None:
    frozen = out / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    targets = [
        (root / "runs" / "phase2" / "pooling_choice.json", "pooling_choice.json"),
        (root / "runs" / "phase2" / "pooling_choice_bf16.json", "pooling_choice_bf16.json"),
        (root / "runs" / "phase2" / "fusion_P4k1" / "summary.json", "fusion_P4k1_cv_summary.json"),
        (root / "runs" / "phase2" / "fusion_P4k3" / "summary.json", "fusion_P4k3_cv_summary.json"),
    ]
    for directory, prefix in ((root / "runs" / "final", "final_"),
                              (root / "runs" / "final_trainonly", "trainonly_")):
        targets.extend((meta, f"{prefix}{meta.parent.name}_meta.json")
                       for meta in sorted(directory.glob("*/meta.json")))
    for source, name in targets:
        if not source.is_file():
            _missing_or_raise(source, strict)
            continue
        target = frozen / name
        shutil.copy2(source, target)
        _emit(target)


def _checksums(out: Path) -> None:
    root = data.DATA_ROOT
    sums_path = root / "SHA256SUMS.txt"
    listed = [line for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    verified, mismatches = 0, []
    for line in listed:
        digest, _, relative = line.partition("  ")
        relative = relative.strip()
        source = root / relative
        if relative and source.is_file() and _sha256(source) == digest.strip():
            verified += 1
        else:
            mismatches.append(relative)
    payload = {
        "data_root": root.name,
        "sha256_of_SHA256SUMS": _sha256(sums_path),
        "sha256_of_loader": _sha256(root / "chatgphish_loader.py"),
        "files_listed": len(listed),
        "files_verified": verified,
        "mismatches": mismatches,
    }
    target = out / "dataset_checksums.json"
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _emit(target)
    if mismatches:
        raise SystemExit(f"[export_repro] dataset checksum mismatch for {len(mismatches)} "
                         f"file(s): {', '.join(mismatches[:5])}")


def _indep_bank(root: Path, out: Path, strict: bool = False) -> None:
    for directory, name in ((root / "runs" / "indep_bank", "independent_bank"),
                            (root / "runs" / "indep_bank_seed13", "independent_bank_seed13")):
        rows_path = directory / "rows.parquet"
        if not rows_path.is_file():
            if strict:
                raise SystemExit(f"[export_repro] missing {rows_path}")
            continue
        rows = pd.read_parquet(rows_path)
        rows["instance_id"] = rows["instance_id"].astype(str)
        table = rows[["instance_id", "orig_instance_id", "label", "family", "position",
                      "payload_index", "seed_id", "benign_root_id"]].copy()
        table["cluster_id"] = stats.cluster_ids(rows)
        target = out / f"{name}_rows.csv"
        table.to_csv(target, index=False)
        _emit(target)

        scores = pd.read_parquet(directory / "scores.parquet")
        scores["instance_id"] = scores["instance_id"].astype(str)
        wide = scores.pivot_table(index="instance_id", columns="model",
                                  values="score", aggfunc="first")
        deberta_path = directory / "deberta_scores.csv"
        if deberta_path.is_file():
            deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
            deberta["instance_id"] = deberta["instance_id"].astype(str)
            deberta = (deberta.drop_duplicates("instance_id", keep="first")
                       .set_index("instance_id")["score"])
            wide["deberta_v3_base_seed13"] = deberta
        wide = wide.reindex(pd.Index(rows["instance_id"].to_numpy(), name="instance_id"))
        incomplete = sorted(str(column) for column in wide.columns if wide[column].isna().any())
        if incomplete:
            raise SystemExit(f"[export_repro] {name}: rows without scores for "
                             f"{', '.join(incomplete)}")
        target = out / f"{name}_scores.csv"
        wide.reset_index().to_csv(target, index=False)
        _emit(target)

        meta_path = directory / "build_meta.json"
        if meta_path.is_file():
            target = out / f"{name}_build_meta.json"
            shutil.copy2(meta_path, target)
            _emit(target)

    payloads_path = root / "tools_local" / "independent_bank" / "payloads.py"
    if payloads_path.is_file():
        target = out / "independent_payloads.py"
        shutil.copy2(payloads_path, target)
        _emit(target)
    else:
        _missing_or_raise(payloads_path, strict)


def _browsesafe(root: Path, out: Path, strict: bool = False) -> None:
    directory = root / "runs" / "browsesafe"
    rows_path = directory / "rows.parquet"
    if not rows_path.is_file():
        if strict:
            raise SystemExit(f"[export_repro] missing {rows_path}")
        return
    rows = pd.read_parquet(rows_path, columns=["instance_id", "label"])
    rows["instance_id"] = rows["instance_id"].astype(str)
    scores = pd.read_parquet(directory / "scores.parquet",
                             columns=["instance_id", "view", "model", "score"])
    scores["instance_id"] = scores["instance_id"].astype(str)
    scores["view"] = scores["view"].astype(str)
    scores["model"] = scores["model"].astype(str)

    deberta: pd.Series | None = None
    deberta_path = directory / "deberta_scores.csv"
    if deberta_path.is_file():
        table = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
        table["instance_id"] = table["instance_id"].astype(str)
        deberta = (table.drop_duplicates("instance_id", keep="first")
                   .set_index("instance_id")["score"])

    present_views = list(dict.fromkeys(scores["view"].tolist()))
    views = [view for view in ("alltext", "visible") if view in present_views]
    views.extend(view for view in present_views if view not in views)
    preferred = ("fusion", "abl_sem_only", "abl_no_str", "lr_all", "deberta_v3_base_seed13")
    frames: list[pd.DataFrame] = []
    for view in views:
        sub = scores.loc[scores["view"] == view]
        wide = sub.pivot_table(index="instance_id", columns="model",
                               values="score", aggfunc="first")
        if deberta is not None:
            plain = [str(key) for key in deberta.index if "::" not in str(key)]
            if plain:
                raise SystemExit(
                    f"[export_repro] browsesafe: DeBERTa ids must be '<id>::<view>'; "
                    f"found {len(plain)} plain ids")
            suffix = f"::{view}"
            mapping = {str(key)[:-len(suffix)]: value for key, value in deberta.items()
                       if str(key).endswith(suffix)}
            if not mapping:
                raise SystemExit(
                    f"[export_repro] browsesafe {view}: no DeBERTa ids with suffix {suffix!r}")
            wide["deberta_v3_base_seed13"] = pd.Series(mapping, dtype=float)
        wide = wide.reindex(pd.Index(rows["instance_id"].to_numpy(), name="instance_id"))
        incomplete = sorted(str(column) for column in wide.columns if wide[column].isna().any())
        if incomplete:
            raise SystemExit(f"[export_repro] browsesafe {view}: rows without scores for "
                             f"{', '.join(incomplete)}")
        model_columns = [name for name in preferred if name in wide]
        model_columns.extend(sorted(set(wide.columns) - set(model_columns)))
        table = wide[model_columns].reset_index()
        table.insert(1, "label", rows["label"].to_numpy())
        table.insert(2, "view", view)
        frames.append(table)
    if not frames:
        raise SystemExit("[export_repro] browsesafe: no scores found")
    target = out / "browsesafe_scores.csv"
    pd.concat(frames, ignore_index=True).to_csv(target, index=False)
    _emit(target)

    meta_path = directory / "build_meta.json"
    if meta_path.is_file():
        target = out / "browsesafe_build_meta.json"
        shutil.copy2(meta_path, target)
        _emit(target)


def _a14(root: Path, out: Path, strict: bool = False) -> None:
    pages = root / "runs" / "newpages"
    rows_path = pages / "rows.parquet"
    if strict and not rows_path.is_file():
        raise SystemExit(f"[export_repro] missing {rows_path}")
    if rows_path.is_file():
        rows = pd.read_parquet(rows_path)
        rows["instance_id"] = rows["instance_id"].astype(str)
        table = rows[["instance_id", "pageid", "title", "label", "kind", "position",
                      "insert_id", "seed_id", "benign_root_id", "word_count"]].copy()
        table["cluster_id"] = stats.cluster_ids(rows)
        target = out / "newset_rows.csv"
        table.to_csv(target, index=False)
        _emit(target)

        scores = pd.read_parquet(pages / "scores.parquet")
        scores["instance_id"] = scores["instance_id"].astype(str)
        wide = scores.pivot_table(index="instance_id", columns="model",
                                  values="score", aggfunc="first")
        deberta_path = pages / "deberta_scores.csv"
        if deberta_path.is_file():
            deberta = pd.read_csv(deberta_path, usecols=["instance_id", "score"])
            deberta["instance_id"] = deberta["instance_id"].astype(str)
            deberta = (deberta.drop_duplicates("instance_id", keep="first")
                       .set_index("instance_id")["score"])
            wide["deberta_v3_base_seed13"] = deberta
        wide = wide.reindex(pd.Index(rows["instance_id"].to_numpy(), name="instance_id"))
        incomplete = sorted(str(column) for column in wide.columns if wide[column].isna().any())
        if incomplete:
            raise SystemExit("[export_repro] newset: rows without scores for "
                             f"{', '.join(incomplete)}")
        target = out / "newset_scores.csv"
        wide.reset_index().to_csv(target, index=False)
        _emit(target)

        for source, name in ((pages / "build_meta.json", "newset_build_meta.json"),
                             (pages / "download" / "fetch_meta.json", "newset_fetch_meta.json")):
            if source.is_file():
                target = out / name
                shutil.copy2(source, target)
                _emit(target)

    review = root / "runs" / "label_review"
    # The key was kept outside the repository during the review (reviewers could read the tree); it is
    # released here, after the review, together with the reviewers' answers.
    key_path = Path(os.environ.get("LABEL_REVIEW_KEY", str(Path.home() / "label_review_private" / "key.csv")))
    if key_path.is_file():
        target = out / "label_review_key.csv"
        shutil.copy2(key_path, target)
        _emit(target)
        for path in sorted(review.glob("*.txt")):
            if path.name == "items.txt":
                continue
            target = out / f"label_review_answers_{path.name}"
            shutil.copy2(path, target)
            _emit(target)


def _human_audit(root: Path, out: Path, strict: bool = False) -> None:
    source = root / "results" / "human_audit.json"
    if not source.is_file():
        _missing_or_raise(source, strict)
        return
    target = out / "human_audit.json"
    shutil.copy2(source, target)
    _emit(target)


def _package_manifest(out: Path, root: Path = Path(".")) -> None:
    target = out / "MANIFEST.json"
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root)
        git_head = done.stdout.strip() if done.returncode == 0 else "unknown"
    except OSError:
        git_head = "unknown"
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
            capture_output=True, text=True, cwd=root)
        tracked_changes = (status.stdout.strip() != "") if status.returncode == 0 else None
    except OSError:
        tracked_changes = None
    files = {path.relative_to(out).as_posix(): _sha256(path)
             for path in sorted(out.rglob("*")) if path.is_file() and path != target}
    payload = {
        "git_head": git_head,
        "tracked_changes": tracked_changes,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Every file of the released reproducibility package with its SHA-256. "
                "results/RESULTS_MANIFEST.json additionally lists internal run artefacts under "
                "runs/ that are not released.",
        "files": dict(sorted(files.items())),
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _emit(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    parser.add_argument("--out", type=Path, default=Path("results/repro"),
                        help="reproducibility package directory")
    parser.add_argument("--strict", action="store_true",
                        help="stop on any missing input instead of skipping it")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    _unpaired_scores(root, out)
    _score_files(root, out)
    _seed_scores(root, out, args.strict)
    _cv_folds(root, out, args.strict)
    _frozen(root, out, args.strict)
    _checksums(out)
    _indep_bank(root, out, args.strict)
    _a14(root, out, args.strict)
    _browsesafe(root, out, args.strict)
    _human_audit(root, out, args.strict)
    _package_manifest(out, root)


if __name__ == "__main__":
    main()
