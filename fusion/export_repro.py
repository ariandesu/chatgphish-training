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
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import data, report_data, stats


def _emit(path: Path) -> None:
    print(f"[export_repro] wrote {path}", flush=True)


def _missing(path: Path) -> None:
    print(f"[export_repro] skipped {path}: missing", flush=True)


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


def _cv_folds(root: Path, out: Path) -> None:
    path = root / "runs" / "phase2" / "fusion_P4k1" / "oof.parquet"
    if not path.is_file():
        _missing(path)
        return
    folds = pd.read_parquet(path, columns=["instance_id", "seed", "fold"])
    folds["instance_id"] = folds["instance_id"].astype(str)
    folds = folds.sort_values(["seed", "fold", "instance_id"], kind="stable")
    target = out / "cv_folds.csv.gz"
    folds.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0})
    _emit(target)


def _frozen(root: Path, out: Path) -> None:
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
            _missing(source)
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


def _package_manifest(out: Path, root: Path = Path(".")) -> None:
    target = out / "MANIFEST.json"
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root)
        git_head = done.stdout.strip() if done.returncode == 0 else "unknown"
    except OSError:
        git_head = "unknown"
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    _unpaired_scores(root, out)
    _score_files(root, out)
    _cv_folds(root, out)
    _frozen(root, out)
    _checksums(out)
    _package_manifest(out, root)


if __name__ == "__main__":
    main()
