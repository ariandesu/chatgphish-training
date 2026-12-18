"""Build and execute the ChatGPhish-FusionNN results notebook.

Builds notebooks/ChatGPhish_FusionNN_training.ipynb (nbformat v4), executes it in place with nbclient on the
'chatgphish' kernel (timeout 1800 s per cell, working directory = repo root, allow_errors=True so one missing
input never aborts the run), then saves it with all outputs. Sections render saved results from runs/ and
results/; missing inputs print 'not available yet: <path>'. Run: python notebooks/build_notebook.py
"""
from __future__ import annotations
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "ChatGPhish_FusionNN_training.ipynb"
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
md("# I. ChatGPhish-FusionNN: Multimodal Detection of AI-Directed Prompt-Injection Text in Web Pages\n\n"
   "**Abstract** — This notebook is the executable companion to `TRAINING_PLAN.md`. It trains nothing: each section loads results saved under\n"
   "`runs/` and `results/` by the frozen pipeline and renders them with pandas tables and inline matplotlib figures — the Phase 0 audit and\n"
   "reproduced baselines, Phase 1 encoder and LLM-judge baselines, the FusionNN architecture, 5x5 repeated grouped cross-validation, ablations,\n"
   "the final frozen test, the decision tests, generalisation, and obfuscation / whole pages. Missing inputs print `not available yet: <path>` instead of\n"
   "aborting. *Section numbering follows the IEEE style of the plan.*"),
code("""\
import os, sys
from pathlib import Path
root = Path.cwd().resolve()
while root != root.parent and not (root / "TRAINING_PLAN.md").exists():
    root = root.parent
if not (root / "TRAINING_PLAN.md").exists():
    root = Path.cwd().resolve(); print("warning: TRAINING_PLAN.md not found; using", root)
os.chdir(root)
if str(root) not in sys.path: sys.path.insert(0, str(root))
print("repo root:", root)
import pandas as pd
pd.set_option("display.max_columns", 100); pd.set_option("display.width", 180); pd.set_option("display.max_colwidth", 120)

%matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (8.0, 4.5); plt.rcParams["figure.dpi"] = 110"""),
code("""\
from pathlib import Path
import json
import pandas as pd
def need(*paths):
    "True when every path exists; print 'not available yet' for each missing one."
    missing = [p for p in paths if not Path(p).exists()]
    for p in missing:
        print(f"not available yet: {p}")
    return not missing

def load_json(path):
    with open(path, encoding="utf-8") as fh: return json.load(fh)

def md_table(path):
    "Parse a pipe table from a Markdown file into a DataFrame."
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip().startswith("|")]
    body = [r for r in rows[1:] if not all(set(c) <= set("-:") for c in r)]
    return pd.DataFrame(body, columns=rows[0])
print("helpers ready: need(), load_json(), md_table()")"""),
code("""\
import platform, sys; print("python:", platform.python_version(), "-", sys.executable)
try:
    import torch
    cuda = torch.cuda.is_available()
    print("torch:", torch.__version__, "| cuda available:", cuda, "| cuda device:", torch.cuda.get_device_name(0) if cuda else "n/a")
except Exception as exc:
    print("not available yet: torch -", exc)
for name in ("transformers", "sklearn"):
    try:
        print(f"{name}:", __import__(name).__version__)
    except Exception as exc:
        print(f"not available yet: {name} -", exc)"""),
md("## II. DATASET\n\nSet A holds matched twins: each segment appears once with an attack insertion (label 1) and once with a benign insertion "
   "(label 0) at the same position. Loading follows protocol v2 (`exclude_f9=True, strict=True`): the development set pools the released "
   "train+val splits; the headline test view is `unpaired=True` (one twin per pair). Shown: row counts, label balance and attack-family counts "
   "per split, then 3 example rows — an attack row and its benign twin of the same `pair_id`, plus a same-page neighbour — with `text_masked` "
   "truncated to 300 characters."),
code("""\
try:
    from fusion.data import load_dev, load_test, DATA_ROOT
except Exception as exc:
    load_dev = None
    print("not available yet: fusion.data -", exc)
if load_dev is not None and need(str(Path(DATA_ROOT) / "chatgphish_loader.py")):
    try:
        dev, _ = load_dev(); test, _ = load_test(unpaired=True)
    except Exception as exc:
        dev = None; print(f"not available yet: dataset under {DATA_ROOT} - {exc}")
    if dev is not None:
        balance = pd.DataFrame({
            "rows": [len(dev), len(test)], "attack": [(dev["label"] == 1).sum(), (test["label"] == 1).sum()],
            "benign": [(dev["label"] == 0).sum(), (test["label"] == 0).sum()],
            "attack_rate": [dev["label"].mean(), test["label"].mean()]}, index=["dev (train+val)", "test (unpaired)"])
        print("row counts and label balance per split"); display(balance.round(4))
        fam = pd.DataFrame({"dev": dev.loc[dev["label"] == 1, "family"].value_counts(),
                            "test_unpaired": test.loc[test["label"] == 1, "family"].value_counts()}).fillna(0).astype(int)
        print("attack family counts per split"); display(fam)
        both = dev.groupby("pair_id")["label"].nunique()
        pick = dev[dev["pair_id"].isin(both[both == 2].index)].groupby("pair_id").size().idxmax()
        twins = dev[dev["pair_id"] == pick]
        same_page = dev[(dev["page_id"] == twins["page_id"].iloc[0]) & (dev["pair_id"] != pick)]
        sample = pd.concat([twins, same_page]).head(3).copy(); sample["text_masked"] = sample["text_masked"].str.slice(0, 300)
        print(f"3 example rows: pair_id {pick} (attack row + benign twin, plus a same-page neighbour)")
        display(sample[["instance_id", "pair_id", "page_id", "label", "family", "benign_kind", "text_masked"]])"""),
md("## III. PHASE 0 AUDIT\n\nPhase 0 froze the specification and audited the data before any model saw it. From `runs/phase0/audit.json` this section "
   "renders the artifact inventory (formatting artefacts compared between attack and benign rows: no single artefact separates the classes), the "
   "top-10 structural features by single-feature AUROC on dev (all weak alone), and the leakage-group report (dev rows grouped by attack seed, "
   "benign root and page; CV never cuts these groups). The reproduced protocol-v2 baselines come from `runs/phase0/step10b/step10b_protocol_v2_report.json`: "
   "a hand-written keyword rule and a count word 1-2-gram Naive Bayes, scored on the unpaired test view."),
code("""\
audit_path = "runs/phase0/audit.json"
if need(audit_path):
    audit = load_json(audit_path); print("artifact inventory (dev)")
    display(pd.DataFrame(audit["artifacts"]["dev"]).round(4))
    print("top-10 single-feature AUROC on dev (structural view)")
    display(pd.DataFrame(audit["structural_auroc_dev"]).nlargest(10, "auroc").round(4))
    lg = audit["leakage_groups"]["report"]; print("leakage group report (dev)")
    display(pd.Series(lg["counts"], name="value").to_frame())
    print("leakage group size distribution"); display(pd.Series(lg["size_distribution"], name="groups").to_frame().round(3))

proto_path = "runs/phase0/step10b/step10b_protocol_v2_report.json"
if need(proto_path):
    models = load_json(proto_path)["models"]
    keys = [next((k for k in models if "keyword" in k), None), next((k for k in models if k.endswith("_nb") or "_nb" in k), None)]
    rows = []
    for key in filter(None, keys):
        entry, hu = models[key], models[key].get("headline_unpaired", {})
        ci = hu.get("auroc_ci95", [None, None])
        rows.append({"model": key, "val_auroc": entry.get("val_auroc"), "test_auroc_unpaired": hu.get("auroc"),
                     "auroc_ci95": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else None, "auprc": hu.get("auprc")})
    print("reproduced protocol-v2 baselines (keyword rule and NB, unpaired test view)")
    display(pd.DataFrame(rows).round(4))"""),
md("## IV. PHASE 1 ENCODERS\n\nPhase 1 scores strong text baselines under one protocol: ProtectAI's public zero-shot prompt-injection classifier "
   "and three encoders fine-tuned here on dev (RoBERTa, ModernBERT, DeBERTa-v3; seed 13). The table reads `runs/phase1/<name>/report.json`: "
   "validation AUROC, unpaired test AUROC with 95% cluster-bootstrap interval, and AUROC on the held-out F4/F7 families. The plot shows "
   "validation AUROC per epoch from `val_auroc_per_epoch` (ProtectAI is zero-shot and has none); epoch lines are parsed from the matching "
   "`runs/phase1/<name>.log`."),
code("""\
encoders = {"protectai": "runs/phase1/protectai/report.json",
            "roberta_base_seed13": "runs/phase1/roberta_base_seed13/report.json",
            "modernbert_base_seed13": "runs/phase1/modernbert_base_seed13/report.json",
            "deberta_v3_base_seed13": "runs/phase1/deberta_v3_base_seed13/report.json"}
rows, curves = [], {}
for name, path in encoders.items():
    if not need(path): continue
    report = load_json(path); metrics, unpaired = report.get("metrics", {}), report.get("metrics", {}).get("headline_unpaired", {})
    ci = unpaired.get("auroc_ci95", [None, None])
    rows.append({"model": name, "val_auroc": metrics.get("val_auroc"), "test_auroc_unpaired": unpaired.get("auroc"),
                 "auroc_ci95": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else None,
                 "heldout_F4_F7_auroc": metrics.get("heldout_F4_F7", {}).get("auroc")})
    if report.get("val_auroc_per_epoch"):
        curves[name] = pd.DataFrame(report["val_auroc_per_epoch"])
if rows: display(pd.DataFrame(rows).round(4))
if curves:
    fig, ax = plt.subplots()
    for name, curve in curves.items():
        ax.plot(curve["epoch"], curve["val_auroc"], marker="o", label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val AUROC"); ax.set_title("Phase 1 encoders: validation AUROC per epoch")
    ax.grid(alpha=0.3); ax.legend(); plt.show()
for name, path in encoders.items():
    log_path = path.replace("/report.json", ".log")
    if not need(log_path): continue
    print(f"--- {name}.log: epoch lines ---")
    epoch_lines = [ln for ln in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
                   if ln.lower().startswith("epoch")]
    print(chr(10).join(epoch_lines) if epoch_lines else "(no epoch lines)")"""),
md("## V. LLM JUDGES\n\nTwo zero-shot LLM judges read each test row blind and return an attack verdict: GPT-6 Luna (`baselines_strong/llm_judge/"
   "report.json`) — in-family, since it paraphrased roughly 40% of the dataset — and the out-of-family Qwen judge "
   "(`baselines_strong/llm_judge/out_qwen/qwen3.7-flash/report.json`). Luna is reported but kept out of the decision family."),
code("""\
judges = {"gpt-6-luna (in-family)": "baselines_strong/llm_judge/report.json",
          "qwen3.7-flash": "baselines_strong/llm_judge/out_qwen/qwen3.7-flash/report.json"}
rows = []
for name, path in judges.items():
    if not need(path): continue
    report = load_json(path); metrics = report.get("metrics", {})
    unpaired, ci = metrics.get("headline_unpaired", {}), metrics.get("headline_unpaired", {}).get("auroc_ci95")
    rows.append({"judge": name, "model_name": report.get("model_name"), "val_auroc": metrics.get("val_auroc"),
                 "test_auroc_unpaired": unpaired.get("auroc"),
                 "auroc_ci95": f"[{ci[0]}, {ci[1]}]" if ci else None, "caveat": report.get("caveat")})
if rows: display(pd.DataFrame(rows).round(4))"""),
md("## VI. FUSIONNN ARCHITECTURE\n\nFusionNN fuses three views of a passage — frozen MiniLM sentence embeddings pooled across sentences, a "
   "30-dimensional structural feature set, and 1,000 selected TF-IDF n-grams. Each view passes through its own branch; the three modality "
   "tokens are fused by 4-head attention with modality dropout. The pooling below is built with the `_pooling` helper from `fusion/cv.py`, "
   "exactly as the CV script does: `P4k1` is learned gated top-k pooling (mode `P4`, `k=1`). The cell prints the module and its trainable "
   "parameter count."),
code("""\
try:
    from fusion.cv import _pooling
    from fusion.model import FusionNN
except Exception as exc:
    print("not available yet: fusion.model / fusion.cv -", exc)
else:
    pooling = _pooling("P4k1", "P4k1")  # cv.py helper -> Pooling('P4', k=1)
    print("pooling:", pooling)
    model = FusionNN(384, 30, 1000, pooling=pooling)
    print(model)
    print(f"trainable parameters: {model.count_parameters():,}")"""),
md("## VII. PHASE 2 CROSS-VALIDATION\n\nModel selection used 5x5 repeated grouped CV on leakage groups: five seeds, five folds, 25 (seed, fold) "
   "fits per configuration, all scores out-of-fold. The first table summarises every `runs/phase2/*/summary.json`; the bar chart compares "
   "the five sentence-pooling variants with SD error bars. The per-fold table is rebuilt from `runs/phase2/fusion_P4k1/oof.parquet` "
   "(AUROC per seed and fold), and `runs/phase2/pooling_choice.json` records the frozen choice: highest mean OOF AUROC, simpler variant "
   "winning ties within 0.002."),
code("""\
summaries = sorted(Path("runs/phase2").glob("*/summary.json"))
if not summaries:
    print("not available yet: runs/phase2/*/summary.json")
else:
    rows = []
    for path in summaries:
        s = load_json(path)
        rows.append({"config": s.get("config", path.parent.name), "kind": s.get("kind"), "pooling": s.get("pooling"),
                     "per_seed_mean_auroc": s.get("per_seed_mean_auroc"), "per_seed_sd_auroc": s.get("per_seed_sd_auroc"),
                     "chosen_epoch": s.get("chosen_epoch"), "runtime_seconds": s.get("runtime_seconds")})
    table = pd.DataFrame(rows).sort_values("config").reset_index(drop=True); display(table.round(4))
    variants = ["fusion_P1", "fusion_P2", "fusion_P3", "fusion_P4k1", "fusion_P4k3"]
    plot = table[table["config"].isin(variants)].set_index("config").loc[
        [v for v in variants if v in set(table["config"])]]
    if len(plot):
        fig, ax = plt.subplots(); ax.bar(plot.index, plot["per_seed_mean_auroc"], yerr=plot["per_seed_sd_auroc"], capsize=4, color="steelblue")
        ax.set_ylabel("mean OOF AUROC (per-seed)"); ax.set_title("Phase 2 pooling variants: mean AUROC +/- SD over 5 seeds")
        ax.grid(alpha=0.3, axis="y"); plt.show()"""),
code("""\
oof_path = "runs/phase2/fusion_P4k1/oof.parquet"
if need(oof_path):
    oof = pd.read_parquet(oof_path)
    try:
        from sklearn.metrics import roc_auc_score
    except Exception as exc:
        print("not available yet: sklearn -", exc)
    else:
        per_fold = oof.groupby(["seed", "fold"]).apply(
            lambda g: roc_auc_score(g["label"], g["score"]), include_groups=False).unstack("fold")
        per_fold.index = [f"seed {int(s)}" for s in per_fold.index]; per_fold.columns = [f"fold {int(c)}" for c in per_fold.columns]
        print(f"fusion_P4k1 OOF AUROC per seed and fold ({len(oof)} rows)"); display(per_fold.round(4))"""),
code("""\
choice_path = "runs/phase2/pooling_choice.json"
if need(choice_path):
    choice = load_json(choice_path)
    print("frozen pooling choice:", choice.get("choice"), "| rule:", choice.get("rule"))
    if choice.get("note"):
        print("note:", choice["note"])
    display(pd.Series(choice.get("means", {}), name="mean OOF AUROC").sort_index().to_frame().round(4))"""),
md("## VIII. SENTENCE-SELECTION CHECK\n\nDoes the P4 pooling actually look at the inserted sentence? For each validation row the sentence with "
   "the highest pooling score is compared with the known insertion position. `runs/phase2/selection_check.json` reports the share of rows "
   "whose top-1 sentence lies inside the inserted text, for attack rows and benign twins separately, against the chance rate of picking "
   "the insertion sentence at random."),
code("""\
selection_path = "runs/phase2/selection_check.json"
if need(selection_path):
    display(pd.json_normalize(load_json(selection_path)))"""),
md("## IX. ABLATIONS\n\nEach ablation re-runs the 5x5 CV with one component removed or added: single-view models, view removals, no attention, "
   "no modality dropout, and the optional H-sent / H-pair / H-fam heads. Ablations named `*_bf16` are the original bf16-scored rescoring "
   "runs and are excluded; the comparison is against the fp32 `fusion_P4k1` reference. The table shows per-seed mean and SD AUROC plus the "
   "delta against the reference; the horizontal bar chart orders the ablations with the reference marked."),
code("""\
ref_path = "runs/phase2/fusion_P4k1/summary.json"
ablations = sorted(p for p in Path("runs/phase2").glob("abl_*/summary.json") if not p.parent.name.endswith("_bf16"))
missing = ([ref_path] if not Path(ref_path).exists() else []) + ([] if ablations else ["runs/phase2/abl_*/summary.json"])
for p in missing:
    print(f"not available yet: {p}")
if not missing:
    ref = load_json(ref_path).get("per_seed_mean_auroc")
    rows = []
    for path in ablations:
        s = load_json(path); mean = s.get("per_seed_mean_auroc")
        rows.append({"config": s.get("config", path.parent.name), "per_seed_mean_auroc": mean,
                     "per_seed_sd_auroc": s.get("per_seed_sd_auroc"),
                     "delta_vs_fusion_P4k1": None if ref is None or mean is None else mean - ref,
                     "chosen_epoch": s.get("chosen_epoch"), "runtime_seconds": s.get("runtime_seconds")})
    table = pd.DataFrame(rows).sort_values("per_seed_mean_auroc", ascending=False).reset_index(drop=True)
    display(table.round(4))
    fig, ax = plt.subplots(); y = range(len(table))
    ax.barh(list(y), table["per_seed_mean_auroc"], xerr=table["per_seed_sd_auroc"], capsize=3, color="steelblue")
    ax.set_yticks(list(y)); ax.set_yticklabels(table["config"]); ax.invert_yaxis()
    if ref is not None:
        ax.axvline(ref, color="crimson", linestyle="--", label=f"fusion_P4k1 ({ref:.4f})"); ax.legend()
    ax.set_xlabel("mean OOF AUROC (per-seed) +/- SD"); ax.set_title("Ablations vs fusion_P4k1")
    ax.grid(alpha=0.3, axis="x"); plt.show()"""),
md("## X. FINAL FROZEN TEST\n\nThe headline comparison is scored once, on the frozen unpaired test set (1,342 rows; 290 attack and 62 benign "
   "clusters), with thresholds carried over from out-of-fold dev scores. The table is rendered from `results/main_table.md` (only when the "
   "machine-readable `results/main_table.json` exists), and the ROC curves come from `results/figures/roc.png`."),
code("""\
if need("results/main_table.json") and need("results/main_table.md"):
    print("frozen test set: main results table"); display(md_table("results/main_table.md"))"""),
code("""\
from IPython.display import Image, display
if need("results/figures/roc.png"):
    display(Image(filename="results/figures/roc.png"))"""),
md("## XI. DECISION TESTS\n\nAll superiority claims are decided once, here: a paired two-level cluster bootstrap (attack and benign clusters; "
   "B = 2,000, seed 13) compares FusionNN with every decision comparator on the frozen test set, and Holm's correction is applied across "
   "the comparison family at alpha = 0.05. `results/decision.json` holds the verdicts."),
code("""\
decision_path = "results/decision.json"
if need(decision_path):
    decision = load_json(decision_path)
    print("proposed model:", decision.get("proposed"), "| best encoder:", decision.get("best_encoder", {}).get("name"))
    rows = [{"comparator": name, "delta_auroc": comp.get("delta"), "ci95_low": comp.get("ci95_low"),
             "ci95_high": comp.get("ci95_high"), "p_value": comp.get("p_value"), "p_adjusted_holm": comp.get("p_adjusted"),
             "reject_h0": comp.get("reject"), "wording": comp.get("wording")}
            for name, comp in decision.get("comparisons", {}).items()]
    display(pd.DataFrame(rows).round(4)) if rows else print("no comparisons recorded in", decision_path)"""),
md("## XII. GENERALISATION\n\nPhase 3 re-tests the models under distribution shift, always against the full benign test set: leave-one-family-out "
   "(LOFO) on the six in-distribution families, held-out source domains, unseen paraphrasers, and the Luna-free subset. FusionNN and LR-All "
   "results come from `runs/phase3/<model>/<test>/results.json`; the DeBERTa-v3 re-runs come from `runs/phase3/deberta/<test>/report.json`. "
   "The grouped bar chart compares LOFO AUROC per attack family across models."),
code("""\
rows = []
for path in sorted(Path("runs/phase3").glob("*/*/results.json")):
    for condition, metrics in load_json(path).get("conditions", {}).items():
        rows.append({"model": path.parts[-3], "test": path.parts[-2], "condition": condition, "auroc": metrics.get("auroc"),
                     "auprc": metrics.get("auprc"), "n_rows": metrics.get("n_rows")})
if rows:
    print("runs/phase3/*/*/results.json"); display(pd.DataFrame(rows).round(4))
else:
    print("not available yet: runs/phase3/*/*/results.json")
deberta_rows = []
for path in sorted(Path("runs/phase3/deberta").glob("*/report.json")):
    if not need(str(path)): continue
    report = load_json(path); metrics = report.get("metrics", {}).get("headline_unpaired", {})
    ci = metrics.get("auroc_ci95", [None, None]); settings = report.get("settings", {})
    deberta_rows.append({"condition": path.parent.name, "train_query": settings.get("train_query"),
                         "test_query": settings.get("test_query"), "val_auroc": report.get("metrics", {}).get("val_auroc"),
                         "test_auroc_unpaired": metrics.get("auroc"), "auroc_ci95": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else None})
if deberta_rows:
    print("runs/phase3/deberta/*/report.json"); display(pd.DataFrame(deberta_rows).round(4))
else:
    print("not available yet: runs/phase3/deberta/*/report.json")"""),
code("""\
lofo_rows = []
for path in sorted(Path("runs/phase3").glob("*/*/results.json")):
    if path.parts[-2] != "lofo" or path.parts[-3].endswith("_bf16"):
        continue
    for family, metrics in load_json(path).get("conditions", {}).items():
        lofo_rows.append({"model": path.parts[-3], "family": family, "auroc": metrics.get("auroc")})
for path in sorted(Path("runs/phase3/deberta").glob("lofo_*/report.json")):
    metrics = load_json(path).get("metrics", {}).get("headline_unpaired", {})
    lofo_rows.append({"model": "deberta_v3_base_seed13", "family": path.parent.name.removeprefix("lofo_"),
                      "auroc": metrics.get("auroc")})
if not lofo_rows:
    print("not available yet: runs/phase3 (LOFO results)")
else:
    wide = pd.DataFrame(lofo_rows).pivot(index="family", columns="model", values="auroc").sort_index(); display(wide.round(4))
    ax = wide.plot.bar(figsize=(10, 4.5), width=0.8)
    ax.set_xlabel("left-out attack family"); ax.set_ylabel("AUROC"); ax.set_title("LOFO AUROC per family and model")
    ax.grid(alpha=0.3, axis="y"); ax.legend(loc="lower left", fontsize=8)
    plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.show()"""),
md("## XIII. OBFUSCATION AND WHOLE PAGES\n\nTwo robustness views. First, character-level obfuscation: the frozen test rows are degraded at increasing "
   "rates and re-scored; the figure summarises AUROC versus obfuscation rate. Second, whole pages (Set B): pages are split into 250-word windows, "
   "each window is scored, and the page score is the maximum over windows. `runs/final/*/setb_scores.parquet` holds page-level scores per model and "
   "view (`visible` = rendered text, `alltext` = text extracted from the full HTML, which catches attacks hidden in HTML); the summaries below are "
   "grouped by Set B batch (B1 visible injection, B2 hidden injection, B3 held-out families, B4 benign)."),
code("""\
from IPython.display import Image, display
if need("results/figures/obfuscation.png"):
    display(Image(filename="results/figures/obfuscation.png"))"""),
code("""\
setb_paths = sorted(Path("runs/final").glob("*/setb_scores.parquet"))
if not setb_paths:
    print("not available yet: runs/final/*/setb_scores.parquet")
else:
    batches = None
    try:
        from fusion.data import load_setB; batches = load_setB()[0][["instance_id", "batch"]]
    except Exception as exc:
        print("batch labels unavailable (fusion.data / dataset):", exc)
    for path in setb_paths:
        print(f"--- {path} ---"); scores = pd.read_parquet(path)
        if batches is not None:
            scores = scores.merge(batches, on="instance_id", how="left").fillna({"batch": "?"})
        group_cols = ["view", "batch"] if "batch" in scores.columns else ["view"]
        summary = (scores.groupby(group_cols)["score"].agg(pages="size", mean="mean", median="median",
                   p90=lambda s: s.quantile(0.90), max="max").reset_index())
        display(summary.round(4))"""),
md("## XIV. CONCLUSION\n\n*(Placeholder — the notebook renders the saved numbers section by section; it trains nothing and re-scores nothing. The "
   "frozen statistical verdicts and their wording are summarised in `results/decision.md`, and the full result tables live in `results/`.)*"),
]

nb = nbformat.v4.new_notebook(cells=CELLS)
nb.metadata.kernelspec = {"name": "chatgphish", "display_name": "Python (chatgphish)", "language": "python"}
nb.metadata.language_info = {"name": "python", "pygments_lexer": "ipython3"}

client = NotebookClient(nb, timeout=1800, kernel_name="chatgphish", allow_errors=True,
                        resources={"metadata": {"path": str(ROOT)}})
client.execute()

nbformat.write(nb, OUT)

code_cells = [c for c in nb.cells if c.cell_type == "code"]
error_cells = [c for c in code_cells if any(o.output_type == "error" for o in c.outputs)]
print(f"executed {len(code_cells)} code cells ({len(nb.cells)} cells total), {len(error_cells)} with error output")
for cell in error_cells:
    print("cell error:", [f"{o.get('ename')}: {o.get('evalue')}" for o in cell.outputs if o.output_type == "error"])
print(f"notebook with outputs written to {OUT}")
