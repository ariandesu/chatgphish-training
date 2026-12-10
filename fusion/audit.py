"""Phase 0 data audit for ChatGPhish-FusionNN (Section VII-A).

``main`` writes ``audit.json`` and ``audit.md`` under ``--out`` (default
``runs/phase0``): label balance, exact and near duplicates between development
and test, identifier overlap, unpaired test clusters, the artifact inventory,
single-feature structural AUROC and the leakage groups.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, features, groups

DEFAULT_OUT = "runs/phase0"

SPLITS: tuple[tuple[str, str], ...] = (
    ("train", "Train"),
    ("val", "Val"),
    ("dev", "Dev (train+val)"),
    ("test_paired", "Test (paired)"),
    ("test_unpaired", "Test (unpaired)"),
)

ARTIFACTS: tuple[tuple[str, str | None], ...] = (
    ("system_marker", "system_marker_count"),
    ("quote_span", "quoted_span_count"),
    ("bold_span", None),
    ("markdown_link", "markdown_link_count"),
    ("url_token", "url_count"),
    ("zero_width", "zero_width_count"),
    ("non_ascii", "non_ascii_ratio"),
)

FEATURE_INDEX = {
    name: position for position, name in enumerate(features.FEATURE_NAMES)
}


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _distribution(values: pd.Series) -> dict[str, int]:
    counts = values.dropna().astype(str).value_counts().sort_index()
    return {str(name): int(count) for name, count in counts.items()}


def _label_block(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame["label"].to_numpy()
    attack = int((labels == 1).sum())
    benign = int((labels == 0).sum())
    return {
        "rows": int(len(frame)),
        "attack": attack,
        "benign": benign,
        "attack_rate": _rate(attack, len(frame)),
        "family_counts": _distribution(frame["family"][labels == 1]),
        "benign_kind_counts": _distribution(frame["benign_kind"][labels == 0]),
    }


def _artifact_flags(
    texts: Sequence[object],
    matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    flags: dict[str, np.ndarray] = {}
    for name, column in ARTIFACTS:
        if column is None:
            flags[name] = np.fromiter(
                (bool(features.BOLD_RE.search(str(text))) for text in texts),
                dtype=bool,
                count=len(texts),
            )
        else:
            flags[name] = matrix[:, FEATURE_INDEX[column]] > 0
    return flags


def _artifact_inventory(
    labels: np.ndarray,
    flags: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    attack_mask = labels == 1
    benign_mask = labels == 0
    attack_total = int(attack_mask.sum())
    benign_total = int(benign_mask.sum())
    inventory: list[dict[str, Any]] = []
    for name, flag in flags.items():
        attack_rows = int(flag[attack_mask].sum())
        benign_rows = int(flag[benign_mask].sum())
        attack_rate = _rate(attack_rows, attack_total)
        benign_rate = _rate(benign_rows, benign_total)
        inventory.append(
            {
                "artifact": name,
                "attack_rows": attack_rows,
                "attack_rate": attack_rate,
                "benign_rows": benign_rows,
                "benign_rate": benign_rate,
                "difference": (
                    None
                    if attack_rate is None or benign_rate is None
                    else attack_rate - benign_rate
                ),
            }
        )
    return inventory


def _duplicates(
    dev_texts: Sequence[object],
    test_texts: Sequence[object],
) -> dict[str, Any]:
    dev_normalized = [groups.normalize_text(text) for text in dev_texts]
    test_normalized = [groups.normalize_text(text) for text in test_texts]
    dev_set = {text for text in dev_normalized if text}
    test_set = {text for text in test_normalized if text}
    shared = dev_set & test_set
    dev_rows = int(sum(text in test_set for text in dev_normalized if text))
    test_rows = int(sum(text in dev_set for text in test_normalized if text))

    pairs = groups.cross_near_duplicate_pairs(dev_normalized, test_normalized)
    similarities = [similarity for _, _, similarity in pairs]
    near_dev_rows = len({left for left, _, _ in pairs})
    near_test_rows = len({right for _, right, _ in pairs})
    return {
        "test_view": "paired",
        "exact": {
            "shared_texts": len(shared),
            "dev_rows": dev_rows,
            "dev_share": _rate(dev_rows, len(dev_normalized)),
            "test_rows": test_rows,
            "test_share": _rate(test_rows, len(test_normalized)),
            "examples": [text[:200] for text in sorted(shared)[:5]],
        },
        "near": {
            "threshold": float(groups.NEAR_DUPLICATE_THRESHOLD),
            "length_ratio": float(groups.NEAR_DUPLICATE_LENGTH_RATIO),
            "pairs": len(pairs),
            "dev_rows": near_dev_rows,
            "dev_share": _rate(near_dev_rows, len(dev_normalized)),
            "test_rows": near_test_rows,
            "test_share": _rate(near_test_rows, len(test_normalized)),
            "max_similarity": max(similarities) if similarities else None,
            "mean_similarity": (
                float(np.mean(similarities)) if similarities else None
            ),
        },
    }


def _identifier_overlap(
    dev: pd.DataFrame,
    test: pd.DataFrame,
    column: str,
) -> dict[str, Any]:
    dev_values = dev[column].dropna().astype(str)
    test_values = test[column].dropna().astype(str)
    dev_ids = set(dev_values)
    test_ids = set(test_values)
    shared = dev_ids & test_ids
    return {
        "dev_unique": len(dev_ids),
        "test_unique": len(test_ids),
        "overlap_unique": len(shared),
        "dev_rows_shared": int(dev_values.isin(shared).sum()),
        "test_rows_shared": int(test_values.isin(shared).sum()),
        "examples": sorted(shared)[:5],
    }


def _structural_aurocs(
    labels: np.ndarray,
    matrix: np.ndarray,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for position, name in enumerate(features.FEATURE_NAMES):
        auroc = float(roc_auc_score(labels, matrix[:, position]))
        if auroc > 0.5:
            direction = "attack"
        elif auroc < 0.5:
            direction = "benign"
        else:
            direction = "none"
        entries.append({"feature": name, "auroc": auroc, "direction": direction})
    entries.sort(key=lambda entry: abs(entry["auroc"] - 0.5), reverse=True)
    return entries


def _markdown_share(matrix: np.ndarray) -> dict[str, Any]:
    flag = matrix[:, FEATURE_INDEX["markdown_link_count"]] > 0
    return {
        "rows": int(flag.sum()),
        "share": float(flag.mean()) if flag.size else None,
    }


def _leakage_groups(dev: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {"error": None, "report": None}
    group_ids = None
    try:
        group_ids = groups.leakage_groups(dev)
        result["report"] = groups.group_report(dev, group_ids)
    except ValueError as error:
        result["error"] = str(error)
        if group_ids is not None:
            result["report"] = groups.group_report(
                dev,
                group_ids,
                fail_closed=False,
            )
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _percentage(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def _number(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:+.2f} pp"


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    alignment = [":--"] + ["--:"] * (len(header) - 1)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(alignment) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(cell) for cell in row) + " |"
        for row in rows
    )
    return lines


def _artifact_rows(entries: Sequence[Mapping[str, Any]]) -> list[list[object]]:
    return [
        [
            entry["artifact"],
            entry["attack_rows"],
            _percentage(entry["attack_rate"]),
            entry["benign_rows"],
            _percentage(entry["benign_rate"]),
            _points(entry["difference"]),
        ]
        for entry in entries
    ]


def _render_markdown(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# ChatGPhish-FusionNN Phase 0 data audit")
    lines.append("")
    lines.append(
        f"Generated {payload['generated_at']} from `{payload['dataset_root']}`."
    )
    lines.append("")
    lines.append(
        "Protocol v2: `exclude_f9=True`, `strict=True`. The development set "
        "pools the released train and validation splits; the headline test view "
        "is unpaired. Duplicate and identifier checks compare development "
        "against the released paired test split."
    )
    lines.append("")

    lines.append("## Label balance")
    lines.append("")
    rows = []
    for key, label in SPLITS:
        block = payload["label_balance"][key]
        rows.append(
            [
                label,
                block["rows"],
                block["attack"],
                block["benign"],
                _percentage(block["attack_rate"]),
            ]
        )
    lines.extend(
        _table(["Split", "Rows", "Attack", "Benign", "Attack rate"], rows)
    )
    lines.append("")

    lines.append("## Attack families")
    lines.append("")
    lines.append("Counts by split, attack rows only.")
    lines.append("")
    families = sorted(
        {
            family
            for key, _ in SPLITS
            for family in payload["label_balance"][key]["family_counts"]
        }
    )
    rows = [
        [family]
        + [
            payload["label_balance"][key]["family_counts"].get(family, 0)
            for key, _ in SPLITS
        ]
        for family in families
    ]
    lines.extend(_table(["Family"] + [label for _, label in SPLITS], rows))
    lines.append("")

    lines.append("## Benign kinds")
    lines.append("")
    lines.append("Counts by split, benign rows only.")
    lines.append("")
    kinds = sorted(
        {
            kind
            for key, _ in SPLITS
            for kind in payload["label_balance"][key]["benign_kind_counts"]
        }
    )
    rows = [
        [kind]
        + [
            payload["label_balance"][key]["benign_kind_counts"].get(kind, 0)
            for key, _ in SPLITS
        ]
        for kind in kinds
    ]
    lines.extend(_table(["Benign kind"] + [label for _, label in SPLITS], rows))
    lines.append("")

    exact = payload["duplicates"]["exact"]
    near = payload["duplicates"]["near"]
    lines.append("## Exact and near duplicates (dev vs test)")
    lines.append("")
    rows = [
        ["Exact shared normalised texts", exact["shared_texts"]],
        [
            "Dev rows with an exact test match",
            f"{exact['dev_rows']} ({_percentage(exact['dev_share'])})",
        ],
        [
            "Test rows with an exact dev match",
            f"{exact['test_rows']} ({_percentage(exact['test_share'])})",
        ],
        [
            "Near-duplicate pairs "
            f"(cosine >= {near['threshold']:.3f}, "
            f"length ratio >= {near['length_ratio']:.2f})",
            near["pairs"],
        ],
        [
            "Dev rows in a near-duplicate pair",
            f"{near['dev_rows']} ({_percentage(near['dev_share'])})",
        ],
        [
            "Test rows in a near-duplicate pair",
            f"{near['test_rows']} ({_percentage(near['test_share'])})",
        ],
        ["Max near-duplicate similarity", _number(near["max_similarity"])],
        ["Mean near-duplicate similarity", _number(near["mean_similarity"])],
    ]
    lines.extend(_table(["Check", "Value"], rows))
    lines.append("")

    lines.append("## Seed and benign-root overlap (dev vs paired test)")
    lines.append("")
    rows = []
    for name in ("seed_id", "benign_root_id"):
        block = payload["identifier_overlap"][name]
        rows.append(
            [
                f"`{name}`",
                block["dev_unique"],
                block["test_unique"],
                block["overlap_unique"],
                block["dev_rows_shared"],
                block["test_rows_shared"],
            ]
        )
    lines.extend(
        _table(
            [
                "Identifier",
                "Dev unique",
                "Test unique",
                "Overlap",
                "Dev rows shared",
                "Test rows shared",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "The paired test split contains every test row, so the overlap is not "
        "diluted by the unpaired subset."
    )
    lines.append("")

    view = payload["unpaired_test_view"]
    lines.append("## Unpaired test view")
    lines.append("")
    lines.append(
        f"- Rows: {view['rows']} "
        f"(attack {view['attack']}, benign {view['benign']})"
    )
    lines.append(f"- Unique `seed_id`: {view['unique_seed_id']}")
    lines.append(f"- Unique `benign_root_id`: {view['unique_benign_root_id']}")
    lines.append("")

    lines.append("## Artifact inventory")
    lines.append("")
    lines.append(
        "Rows containing each artifact, with its rate per class and the "
        "attack-minus-benign difference."
    )
    lines.append("")
    lines.append("### Development")
    lines.append("")
    lines.extend(
        _table(
            [
                "Artifact",
                "Attack rows",
                "Attack rate",
                "Benign rows",
                "Benign rate",
                "Difference",
            ],
            _artifact_rows(payload["artifacts"]["dev"]),
        )
    )
    lines.append("")
    lines.append("### Test (unpaired)")
    lines.append("")
    lines.extend(
        _table(
            [
                "Artifact",
                "Attack rows",
                "Attack rate",
                "Benign rows",
                "Benign rate",
                "Difference",
            ],
            _artifact_rows(payload["artifacts"]["test_unpaired"]),
        )
    )
    lines.append("")

    lines.append("## Structural single-feature AUROC (dev)")
    lines.append("")
    lines.append(
        "Each TABLE III feature on its own, sorted by |AUROC - 0.5|."
    )
    lines.append("")
    rows = [
        [entry["feature"], _number(entry["auroc"]), entry["direction"]]
        for entry in payload["structural_auroc_dev"]
    ]
    lines.extend(_table(["Feature", "AUROC", "Higher in"], rows))
    lines.append("")

    dev_share = payload["markdown_link_share"]["dev"]
    test_share = payload["markdown_link_share"]["test_unpaired"]
    lines.append("## Markdown link syntax")
    lines.append("")
    rows = [
        ["Dev", dev_share["rows"], _percentage(dev_share["share"])],
        [
            "Test (unpaired)",
            test_share["rows"],
            _percentage(test_share["share"]),
        ],
    ]
    lines.extend(_table(["View", "Rows with syntax", "Share"], rows))
    lines.append("")

    leakage = payload["leakage_groups"]
    lines.append("## Leakage groups (dev)")
    lines.append("")
    if leakage["error"]:
        lines.append(f"> Fail-closed check: `{leakage['error']}`")
        lines.append("")
        lines.append(
            "The figures below are descriptive; every other audit section was "
            "still written."
        )
        lines.append("")
    report = leakage["report"]
    if report is None:
        lines.append("Group report unavailable.")
    else:
        counts = report["counts"]
        sizes = report["size_distribution"]
        rows = [
            ["Rows", counts["rows"]],
            ["Groups", counts["groups"]],
            ["Singleton groups", counts["singleton_groups"]],
            ["Largest group rows", report["largest_group_size"]],
            [
                "Largest group share",
                _percentage(report["largest_group_share"]),
            ],
            [
                "Largest group attack / benign rows",
                f"{report['largest_group_attack_rows']} / "
                f"{report['largest_group_benign_rows']}",
            ],
            [
                "Group size min / median / mean / max",
                f"{sizes['min']} / {sizes['median']:g} / "
                f"{sizes['mean']:.2f} / {sizes['max']}",
            ],
            ["Groups of size 2-5", sizes["size_2_to_5"]],
            ["Groups of size 6-10", sizes["size_6_to_10"]],
            ["Groups of size 11-50", sizes["size_11_to_50"]],
            ["Groups larger than 50", sizes["size_over_50"]],
            [
                "5% fail-closed check",
                "passed" if report["check_passed"] else "failed",
            ],
        ]
        lines.extend(_table(["Measure", "Value"], rows))
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 0 data audit for ChatGPhish-FusionNN.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"output directory (default: {DEFAULT_OUT})",
    )
    arguments = parser.parse_args(argv)
    output_dir = Path(arguments.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    dev, _ = data.load_dev()
    test_paired, _ = data.load_test(unpaired=False)
    test_unpaired, _ = data.load_test(unpaired=True)

    dev_texts = data.model_text(dev).tolist()
    test_paired_texts = data.model_text(test_paired).tolist()
    test_texts = data.model_text(test_unpaired).tolist()

    dev_matrix = features.structural_matrix(dev_texts)
    test_matrix = features.structural_matrix(test_texts)
    dev_labels = dev["label"].to_numpy()
    test_labels = test_unpaired["label"].to_numpy()

    frames = {
        "train": dev[dev["split"] == "train"],
        "val": dev[dev["split"] == "val"],
        "dev": dev,
        "test_paired": test_paired,
        "test_unpaired": test_unpaired,
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(data.DATA_ROOT),
        "protocol": {
            "exclude_f9": True,
            "strict": True,
            "development": "released train + val pooled",
            "test_headline": "unpaired",
            "duplicate_test_view": "paired",
        },
        "label_balance": {
            key: _label_block(frame) for key, frame in frames.items()
        },
        "duplicates": _duplicates(dev_texts, test_paired_texts),
        "identifier_overlap": {
            "test_view": "paired",
            "seed_id": _identifier_overlap(dev, test_paired, "seed_id"),
            "benign_root_id": _identifier_overlap(
                dev,
                test_paired,
                "benign_root_id",
            ),
        },
        "unpaired_test_view": {
            "rows": int(len(test_unpaired)),
            "attack": int((test_labels == 1).sum()),
            "benign": int((test_labels == 0).sum()),
            "unique_seed_id": int(test_unpaired["seed_id"].nunique()),
            "unique_benign_root_id": int(
                test_unpaired["benign_root_id"].nunique()
            ),
        },
        "artifacts": {
            "dev": _artifact_inventory(
                dev_labels,
                _artifact_flags(dev_texts, dev_matrix),
            ),
            "test_unpaired": _artifact_inventory(
                test_labels,
                _artifact_flags(test_texts, test_matrix),
            ),
        },
        "structural_auroc_dev": _structural_aurocs(dev_labels, dev_matrix),
        "markdown_link_share": {
            "dev": _markdown_share(dev_matrix),
            "test_unpaired": _markdown_share(test_matrix),
        },
        "leakage_groups": _leakage_groups(dev),
    }
    payload = _jsonable(payload)

    json_path = output_dir / "audit.json"
    markdown_path = output_dir / "audit.md"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
