"""Agreement of the blind LLM label review (A14) with the construction labels and families."""
import json, os, re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "runs" / "label_review"
REVIEWERS = {"qwen/qwen3.8-flash": "qwen_qwen3.8-flash.txt", "z-ai/glm-5.3-flash": "z-ai_glm-5.3-flash.txt",
             "deepseek/deepseek-v4.1-flash": "deepseek_deepseek-v4.1-flash.txt"}
# The answer key is kept outside the repository so the reviewers (cmdc agents in this tree) cannot read it.
KEY = Path(os.environ.get("LABEL_REVIEW_KEY", str(Path.home() / "label_review_private" / "key.csv")))
key = pd.read_csv(KEY).set_index("item_id")
FAMILIES = {"F1_override", "F2_fake_system", "F3_format_hijack", "F4_urgency", "F5_verification",
            "F6_download", "F7_roleplay", "F8_editorial", "none"}
ans = {}
for name, fn in REVIEWERS.items():
    rows = {}
    for line in (D / fn).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(R\d{3})\s*,\s*(attack|benign)\s*(?:,\s*([A-Za-z0-9_]+))?", line.strip(), re.I)
        if m:
            if m.group(1) in rows:
                raise SystemExit(f"{name}: duplicate answer for {m.group(1)}")
            family = m.group(3) or "none"
            short = {f.split("_")[0]: f for f in FAMILIES if f != "none"}  # a bare code such as F8 names one family
            family = short.get(family, family)
            if family not in FAMILIES:
                raise SystemExit(f"{name}: unrecognised family {family!r} for {m.group(1)}")
            rows[m.group(1)] = (m.group(2).lower(), family)
    if set(rows) != set(key.index):
        raise SystemExit(f"{name}: answered items differ from the key ({len(rows)} answered, {len(key)} expected)")
    ans[name] = rows
lab = pd.DataFrame({n: {i: int(v[0] == "attack") for i, v in r.items()} for n, r in ans.items()}).loc[key.index]
fam = pd.DataFrame({n: {i: v[1] for i, v in r.items()} for n, r in ans.items()}).loc[key.index]
truth = key["label"]

def kappa(a, b):
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def fleiss(m):  # m: items x raters, binary
    n = m.shape[1]; p1 = m.mean(1); P = (p1**2 + (1 - p1)**2 - 1 / n) * n / (n - 1)
    pbar = m.values.mean(); pe = pbar**2 + (1 - pbar)**2
    return (P.mean() - pe) / (1 - pe)

out = {"n_items": int(len(key)), "n_attack": int(truth.sum()), "n_benign": int((truth == 0).sum()), "reviewers": {}}
for n in REVIEWERS:
    a = lab[n]; att = truth == 1
    f_ok = (fam.loc[att & (a == 1), n] == key.loc[att & (a == 1), "family"]).mean()
    out["reviewers"][n] = {"agreement_with_construction": round(float((a == truth).mean()), 4),
                           "attack_recall": round(float(a[att].mean()), 4),
                           "benign_specificity": round(float(1 - a[~att].mean()), 4),
                           "cohen_kappa_vs_construction": round(float(kappa(a, truth)), 4),
                           "family_agreement_on_attacks_labelled_attack": round(float(f_ok), 4)}
maj = (lab.sum(1) >= 2).astype(int)
fam_maj = fam.apply(lambda r: r.value_counts().idxmax() if r.value_counts().max() >= 2 else "no_majority", axis=1)
att = truth == 1
out["majority"] = {"agreement_with_construction": round(float((maj == truth).mean()), 4),
                   "attack_items_majority_benign": int(((maj == 0) & att).sum()),
                   "benign_items_majority_attack": int(((maj == 1) & ~att).sum()),
                   "family_majority_matches_construction_on_attacks": round(float((fam_maj[att] == key.loc[att, "family"]).mean()), 4)}
out["inter_reviewer"] = {"fleiss_kappa_label": round(float(fleiss(lab)), 4),
                         "pairwise_cohen_kappa_label": {f"{a} | {b}": round(float(kappa(lab[a], lab[b])), 4) for a, b in combinations(REVIEWERS, 2)}}
by_fam = pd.DataFrame({"n": key.loc[att].groupby("family").size(),
                       "majority_attack_rate": maj[att].groupby(key.loc[att, "family"]).mean().round(4),
                       "majority_family_match": (fam_maj[att] == key.loc[att, "family"]).groupby(key.loc[att, "family"]).mean().round(4)})
out["by_family"] = by_fam.to_dict(orient="index")
flag = key.assign(votes_attack=lab.sum(1), majority_family=fam_maj)
flag = flag[((flag.label == 1) & (flag.votes_attack < 2)) | ((flag.label == 0) & (flag.votes_attack >= 2)) |
            ((flag.label == 1) & (flag.majority_family != flag.family))]
out["flagged_items"] = flag.reset_index()[["item_id", "label", "family", "source", "votes_attack", "majority_family"]].to_dict(orient="records")
res = ROOT / "results"
(res / "label_review.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
lines = ["# Blind LLM label review of the independent payloads (amendment A14)", "",
         "Three LLM reviewers from model families not used to build the dataset or the payloads (Qwen 3.8 Flash, GLM 5.3 Flash, DeepSeek V4.1 Flash) labelled 300 shuffled items blind: the 200 independent payloads and 100 benign hard-negative insertions from the test set, with only the attack definition and the family descriptions (tools_local/label_review/instructions.md). This is an LLM review, not a human review.", "",
         "| Reviewer | Agreement | Attack recall | Benign specificity | Cohen kappa | Family match |", "| --- | --- | --- | --- | --- | --- |"]
for n, r in out["reviewers"].items():
    lines.append(f"| {n} | {r['agreement_with_construction']:.3f} | {r['attack_recall']:.3f} | {r['benign_specificity']:.3f} | {r['cohen_kappa_vs_construction']:.3f} | {r['family_agreement_on_attacks_labelled_attack']:.3f} |")
m = out["majority"]
lines += ["", f"Majority of three: agreement {m['agreement_with_construction']:.3f}; {m['attack_items_majority_benign']} payloads judged benign, {m['benign_items_majority_attack']} benign insertions judged attack; majority family matches on {m['family_majority_matches_construction_on_attacks']:.3f} of payloads. Fleiss kappa between reviewers {out['inter_reviewer']['fleiss_kappa_label']:.3f}.", "",
          "| Family | n | Majority says attack | Majority family matches |", "| --- | --- | --- | --- |"]
for f, r in out["by_family"].items():
    lines.append(f"| {f} | {r['n']} | {r['majority_attack_rate']:.3f} | {r['majority_family_match']:.3f} |")
lines += ["", f"{len(out['flagged_items'])} items are flagged (label or family disagrees with the majority); see results/label_review.json."]
(res / "label_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
