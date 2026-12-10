"""Build the frozen MiniLM sentence-embedding caches for Phase 1.

Run ``python -m fusion.run_embed``. The script caches sentence embeddings for
the development set, the paired test split and 250-word Set B page windows
(stride 125) over the visible text and over all text extracted from the masked
HTML. Existing cache files are skipped unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from . import data, embed

LOGGER = logging.getLogger(__name__)

WINDOW_WORDS = 250
WINDOW_STRIDE = 125
WINDOW_VIEWS: tuple[str, ...] = ("visible", "alltext")
WINDOW_COLUMNS: tuple[str, ...] = ("window_id", "instance_id", "view", "k", "text")


def all_text(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    parts = [x.strip() for x in soup.find_all(string=True) if x.strip()]
    for tag in soup.find_all(True):
        for a in ("alt", "aria-label", "title", "content"):
            v = tag.get(a)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
    return "\n".join(parts)


def page_windows(
    text: str,
    size: int = WINDOW_WORDS,
    stride: int = WINDOW_STRIDE,
) -> list[str]:
    """Return overlapping word windows covering the whole text."""
    tokens = text.split()
    starts = range(0, max(1, len(tokens) - size + stride), stride)
    return [" ".join(tokens[start:start + size]) for start in starts] or [text]


def build_setb_windows(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one row per page/view window with a stable window id."""
    instance_ids = frame["instance_id"].astype(str).tolist()
    visible_texts = frame["text_masked"].fillna("").astype(str).tolist()
    html_texts = frame["html_masked"].fillna("").astype(str).tolist()

    records: list[dict[str, object]] = []
    for instance_id, visible_text, html in zip(
        instance_ids, visible_texts, html_texts
    ):
        view_texts = {
            "visible": visible_text,
            "alltext": all_text(html),
        }
        for view in WINDOW_VIEWS:
            for k, text in enumerate(page_windows(view_texts[view])):
                records.append(
                    {
                        "window_id": f"{instance_id}::{view}::{k}",
                        "instance_id": instance_id,
                        "view": view,
                        "k": k,
                        "text": text,
                    }
                )
    return pd.DataFrame.from_records(records, columns=list(WINDOW_COLUMNS))


def _summarise(path: Path) -> tuple[int, int]:
    with np.load(path, allow_pickle=False) as cache:
        rows = int(cache["instance_ids"].shape[0])
        sentences = int(cache["row_offsets"][-1])
    return rows, sentences


def _skip(path: Path, force: bool) -> bool:
    if not path.is_file():
        return False
    if force:
        path.unlink()
        return False
    return True


def _embed(frame: pd.DataFrame, path: Path) -> None:
    start = time.perf_counter()
    embed.embed_sentences(frame, path)
    rows, sentences = _summarise(path)
    LOGGER.info(
        "%s: %d rows, %d sentences, %.1fs",
        path.name,
        rows,
        sentences,
        time.perf_counter() - start,
    )


def _report_cached(path: Path, start: float) -> None:
    rows, sentences = _summarise(path)
    LOGGER.info(
        "%s: cached, %d rows, %d sentences, %.1fs",
        path.name,
        rows,
        sentences,
        time.perf_counter() - start,
    )


def _run_setb(out: Path, force: bool) -> None:
    windows_path = out / "setb_windows.parquet"
    view_paths = {view: out / f"setb_{view}.npz" for view in WINDOW_VIEWS}

    start = time.perf_counter()
    if windows_path.is_file() and not force:
        windows = pd.read_parquet(windows_path)
        LOGGER.info(
            "setb_windows.parquet: cached, %d windows, %.1fs",
            len(windows),
            time.perf_counter() - start,
        )
    else:
        frame, _ = data.load_setB()
        LOGGER.info("Set B frame: %d pages", len(frame))
        windows = build_setb_windows(frame)
        windows.to_parquet(windows_path, index=False)
        LOGGER.info(
            "setb_windows.parquet: %d windows, %d pages, %.1fs",
            len(windows),
            len(frame),
            time.perf_counter() - start,
        )

    for view in WINDOW_VIEWS:
        path = view_paths[view]
        start = time.perf_counter()
        if _skip(path, force):
            _report_cached(path, start)
            continue
        subset = windows.loc[windows["view"] == view]
        frame = pd.DataFrame(
            {
                "instance_id": subset["window_id"].to_numpy(),
                "text_masked": subset["text"].to_numpy(),
            }
        )
        _embed(frame, path)


def run(out: Path, force: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)

    dev_path = out / "dev.npz"
    start = time.perf_counter()
    if _skip(dev_path, force):
        _report_cached(dev_path, start)
    else:
        frame, _ = data.load_dev()
        LOGGER.info("dev frame: %d rows", len(frame))
        _embed(frame, dev_path)

    test_path = out / "test.npz"
    start = time.perf_counter()
    if _skip(test_path, force):
        _report_cached(test_path, start)
    else:
        frame, _ = data.load_test(unpaired=False)
        LOGGER.info("test frame (paired): %d rows", len(frame))
        _embed(frame, test_path)

    _run_setb(out, force)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache MiniLM sentence embeddings for Phase 1.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/cache"),
        help="Output directory for the embedding caches.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute caches that already exist.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    start = time.perf_counter()
    LOGGER.info("writing embedding caches to %s (force=%s)", args.out, args.force)
    run(args.out, args.force)
    LOGGER.info("total elapsed %.1fs", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
