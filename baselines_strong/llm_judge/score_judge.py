"""Score the blind GPT-6 Luna judge (Command Code) under protocol v2, with the same metric code as strong_baselines.py.
Thresholds come from val scores; headline = unpaired test view. Page level is not run for the judge (cost)."""
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import strong_baselines as S                               # thr_at_fpr, cell, boot, load_sets (identical metrics)

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, default=None)
parser.add_argument("--out-dir", type=Path, default=Path("out"))
parser.add_argument("--model-name", default=os.environ.get("JUDGE_MODEL", "gpt-6-luna"))
args = parser.parse_args()
data_root = args.data_root or os.environ.get("CHATGPHISH_DATA_ROOT")
if not data_root:
    parser.error("--data-root is required when CHATGPHISH_DATA_ROOT is not set")
out_dir = args.out_dir if args.out_dir.is_absolute() else HERE / args.out_dir

tr, va, te, te_u, sb = S.load_sets(Path(data_root).expanduser(), None)
scores, bad = {}, []
for f in sorted(glob.glob(str(out_dir / "b*.json"))):
    try:
        for r in json.load(open(f)):
            scores[r["id"]] = float(r["score"]) / 100.0
    except Exception as e:
        bad.append(os.path.basename(f))
need = set(va.instance_id) | set(te_u.instance_id)
missing = sorted(need - set(scores))
print(f"scored {len(set(scores) & need)}/{len(need)}; unreadable batches {bad}; missing {len(missing)}")
if missing:
    sys.exit("missing scores: rerun run_judge.sh for the failed batches first")

sv = va.instance_id.map(scores).values
su = te_u.instance_id.map(scores).values
t1, t5 = S.thr_at_fpr(va.label.values, sv, 0.01), S.thr_at_fpr(va.label.values, sv, 0.05)
from sklearn.metrics import roc_auc_score
m = {"val_auroc": round(float(roc_auc_score(va.label, sv)), 4), "thresholds": {"val_1pct_fpr": t1, "val_5pct_fpr": t5},
     "headline_unpaired": S.cell(te_u, su, t1, t5)}
for name, mask in {"in_distribution": ~te_u.holdout_family, "heldout_F4_F7": te_u.holdout_family | (te_u.label == 0)}.items():
    d = te_u[mask]
    m[name] = S.cell(d, su[d.index], t1, t5)
    h = d[(d.label == 1) | d.hard]
    m[f"{name}_vs_hard_negatives"] = S.cell(h, su[h.index], t1, t5, ci=False)
att, ben = te_u[te_u.label == 1], te_u[te_u.label == 0]
m["recall_by_family_at_val_5pct_unpaired"] = {f: round(float((su[g.index] > t5).mean()), 4) for f, g in att.groupby("family")}
m["fpr_by_benign_kind_at_val_5pct_unpaired"] = {k: round(float((su[g.index] > t5).mean()), 4) for k, g in ben.groupby("benign_kind")}
rep = {"model": f"llm_judge_{args.model_name}",
       "model_name": f"{args.model_name} via Command Code CLI (blind, zero-shot, batches of 60, shuffled)",
       "caveat": "gpt-6-luna also wrote about 37-43% of the dataset's paraphrases" if "luna" in args.model_name.lower() else None,
       "metrics": m}
json.dump(rep, open(out_dir / "report.json", "w"), indent=2)
pd.DataFrame({"instance_id": list(va.instance_id) + list(te_u.instance_id), "split": ["val"] * len(va) + ["test_unpaired"] * len(te_u),
              "label": list(va.label) + list(te_u.label), "score": list(sv) + list(su)}).to_csv(out_dir / "scores.csv", index=False)
h = m["headline_unpaired"]
print(f"llm_judge: unpaired AUROC {h['auroc']} {h['auroc_ci95']} | TPR@val1% {h['tpr_at_val_1pct']} (FPR {h['fpr_at_val_1pct']}) | TPR@test1% {h['tpr_at_test_fpr_1pct']}")
