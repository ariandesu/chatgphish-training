"""Download the inputs of the new evaluation set (amendment A14). Data only; nothing downloaded is executed.

1. New pages: English Wikipedia articles from the Hugging Face mirror wikimedia/wikipedia (dump 20231101.en,
   plain text), read through the datasets-server rows API at seeded random offsets (the MediaWiki API
   rate-limited this connection to about one request per 40 s), excluding every page whose title or curid is
   in the dataset's ATTRIBUTION.csv and list pages. Licence CC BY-SA 4.0.
2. Independently sourced injection texts: the Hugging Face dataset deepset/prompt-injections (Apache 2.0),
   fetched through the datasets-server parquet listing.
Output: runs/newpages/download/{pages.jsonl, prompt_injections.parquet, fetch_meta.json}.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "newpages" / "download"
UA = {"User-Agent": "research-eval-script/1.0 (prompt-injection detection evaluation)"}
N_PAGES = 150
MIN_WORDS = 600


def _get(url: str) -> bytes:
    """GET with polite retries: on HTTP 429/503 wait as long as Retry-After asks (Wikimedia API etiquette)."""
    for attempt in range(12):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code not in (429, 503):
                raise
            wait = int(err.headers.get("Retry-After", "30") or 30) + 2
            print(f"[fetch] HTTP {err.code}, waiting {wait}s (attempt {attempt + 1})", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up after repeated rate limiting: {url}")


HF_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.en"
           "&split=train&offset={offset}&length=100")
HF_TOTAL = 6407814  # rows in the 20231101.en split


def fetch_pages_hf(excluded_titles: set[str], excluded_ids: set[int], seed: int = 14) -> list[dict]:
    import random
    rng = random.Random(seed)
    pages: list[dict] = []
    seen: set[int] = set()
    while len(pages) < N_PAGES:
        offset = rng.randrange(0, HF_TOTAL - 100)
        rows = json.loads(_get(HF_ROWS.format(offset=offset)))["rows"]
        for item in rows:
            r = item["row"]
            pid, title, text = int(r["id"]), r["title"], r["text"]
            words = len(text.split())
            if (pid in seen or words < MIN_WORDS or title.lower() in excluded_titles or pid in excluded_ids
                    or title.startswith("List of")):
                continue
            seen.add(pid)
            pages.append({"pageid": pid, "revid": None, "title": title, "words": words, "text": text,
                          "source": f"wikimedia/wikipedia 20231101.en offset {offset}"})
            if len(pages) >= N_PAGES:
                break
        time.sleep(1.0)
    return pages


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    attr = pd.read_csv(ROOT / "dataset" / "chatgphish-dataset-main" / "ATTRIBUTION.csv")
    wiki = attr[attr.source_type == "wikipedia"]
    excluded_titles = set(wiki.title.astype(str).str.lower())
    excluded_ids = {int(m) for ref in wiki.source_ref.astype(str) for m in re.findall(r"curid[^0-9]*(\d+)", ref)}
    pages = fetch_pages_hf(excluded_titles, excluded_ids)
    with (OUT / "pages.jsonl").open("w", encoding="utf-8") as fh:
        for p in pages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    listing = json.loads(_get("https://datasets-server.huggingface.co/parquet?dataset=deepset/prompt-injections"))
    frames = []
    for f in listing["parquet_files"]:
        raw = _get(f["url"])
        target = OUT / f"pi_{f['split']}.parquet"
        target.write_bytes(raw)
        frames.append(pd.read_parquet(target).assign(split=f["split"]))
    pi = pd.concat(frames, ignore_index=True)
    pi.to_parquet(OUT / "prompt_injections.parquet", index=False)
    meta = {"fetched_utc": datetime.now(timezone.utc).isoformat(), "n_pages": len(pages),
            "pages_source": "Hugging Face wikimedia/wikipedia, config 20231101.en, datasets-server rows API, seed 14",
            "excluded_dataset_wikipedia_titles": len(excluded_titles), "excluded_curids": len(excluded_ids),
            "pi_rows": int(len(pi)), "pi_label_counts": pi["label"].value_counts().to_dict(),
            "pi_files": [f["url"] for f in listing["parquet_files"]]}
    (OUT / "fetch_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
