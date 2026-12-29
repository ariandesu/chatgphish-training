#!/usr/bin/env python3
"""TRAINING_PLAN.md VII-F: undisputed subset (called the human-agreed subset in the plan)."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "dataset" / "chatgphish-dataset-main"
ANN_DIR = DATA_ROOT / "annotation"
OUT_DIR = REPO_ROOT / "runs" / "phase4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DATA_ROOT))
import chatgphish_loader  # type: ignore

def norm(t: str) -> str: return re.sub(r"\s+", " ", str(t)).strip()

def extract(text: str) -> tuple[str, str]:
    p = re.split(r">>>|<<<", text)
    if len(p) != 3: return "", ""
    return norm(p[0] + p[2]), norm(p[1])

def load_ann() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    items = pd.read_csv(ANN_DIR / "annotation_items.csv")
    ann = {f"annotator_{n}": pd.read_csv(ANN_DIR / f"annotator_{n}.csv") for n in (1,2,3)}
    return items, ann, pd.read_csv(REPO_ROOT / "annotation_answer_key_PRIVATE.csv")

def load_data() -> pd.DataFrame:
    return pd.concat([chatgphish_loader.load_setA(s, metadata=True, exclude_f9=False, strict=False).assign(split=s) for s in ("val","test")], ignore_index=True)

def candidates(page: str, df: pd.DataFrame) -> list[str]:
    if len(page) < 40: return []
    frags = [page[i:i+40] for i in range(0, len(page)-39, 20)]
    dn = df.assign(text_masked_norm=df["text_masked"].map(norm))
    pairs = set()
    for f in frags[:5]:
        m = dn[dn["text_masked_norm"].str.contains(norm(f), regex=False)]
        if len(m): pairs.update(m["pair_id"].unique())
    return list(pairs)

def pick_row(pid: str, ins: str, df: pd.DataFrame):
    pr = df[df["pair_id"]==pid].copy()
    if not len(pr): return None
    pr["ins_norm"] = pr["insert_masked"].map(norm)
    ex = pr[pr["ins_norm"]==ins]
    if len(ex)==1: return ex.iloc[0]
    ct = pr[pr["ins_norm"].str.contains(ins, regex=False) | pr["ins_norm"].apply(lambda x: ins.find(x) >= 0)]
    if len(ct)==1: return ct.iloc[0]
    return None

def map_items(items: pd.DataFrame, df: pd.DataFrame):
    rec, u, a, nf = [], 0, 0, 0
    for _, it in items.iterrows():
        page, ins = extract(it["display_text"])
        if not page or not ins: nf+=1; continue
        c = candidates(page, df)
        mr = None
        if len(c)==1:
            mr = pick_row(c[0], ins, df)
            u+=1 if mr is not None else 0; nf+=1 if mr is None else 0
        elif len(c)>1:
            ms = [pick_row(p, ins, df) for p in c]
            ms = [m for m in ms if m is not None]
            if len(ms)==1: mr, u = ms[0], u+1
            elif len(ms)>1: a+=1
            else: nf+=1
        else: nf+=1
        if mr is not None:
            rec.append({"item_id":it["item_id"],"instance_id":mr["instance_id"],"pair_id":mr["pair_id"],"split":mr["split"],"label":int(mr["label"]),"benign_root_id":mr.get("benign_root_id",""),"seed_id":mr.get("seed_id",""),"family":mr.get("family","")})
    print(f"Mapping: unique={u}, ambiguous={a}, not_found={nf}")
    return pd.DataFrame(rec), {"unique":u,"ambiguous":a,"not_found":nf}

def majority(map_df: pd.DataFrame, ann: dict[str, pd.DataFrame]):
    lm = {"Attack":1,"Benign":0}
    maj, cov = [], {k:0 for k in ann}
    for _, r in map_df.iterrows():
        v = []
        for n, adf in ann.items():
            ar = adf[adf["item_id"]==r["item_id"]]
            if len(ar) and pd.notna(ar.iloc[0]["label"]):
                ls = str(ar.iloc[0]["label"]).strip()
                if ls in lm: v.append(lm[ls]); cov[n]+=1
        maj.append(1 if v and sum(v)>len(v)/2 else (0 if v else None))
    map_df["human_majority"] = maj
    return map_df, cov

def main():
    items, ann, _ = load_ann()
    data = load_data()
    mapping, mc = map_items(items, data)
    mapping, cov = majority(mapping, ann)
    disputed = mapping[(mapping["label"]==0)&(mapping["human_majority"]==1)]["benign_root_id"].dropna().unique().tolist()
    test_df = chatgphish_loader.load_setA("test", metadata=True, exclude_f9=True, strict=True)
    excluded = test_df[test_df["benign_root_id"].isin(disputed)]["instance_id"].tolist()
    mapping.drop(columns=["human_majority"], errors="ignore").to_csv(OUT_DIR/"item_mapping.csv", index=False)
    json.dump({"mapping_counts":mc,"per_annotator_coverage":cov,"disputed_benign_root_ids":disputed,"excluded_test_instance_ids":excluded}, open(OUT_DIR/"human_subset.json","w"), indent=2)
    print(f"Disputed benign roots: {len(disputed)}")
    print(f"Excluded test instances: {len(excluded)}")
    print(f"Output written to {OUT_DIR}")

if __name__=="__main__": main()