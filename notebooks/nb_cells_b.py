"""Notebook cells for sections VIII–XIV (Kaggle-style)."""
import os, json, glob
from typing import List
import nbformat.v4 as nbf

def cells() -> List:
    c = []
    # VIII
    c.append(nbf.new_markdown_cell("## VIII. Sentence-selection check\n\nDisplay sentence-selection validation metrics from `runs/phase2/selection_check.json`."))
    c.append(nbf.new_code_cell(
        "import json, pandas as pd\n"
        "path = 'runs/phase2/selection_check.json'\n"
        "if os.path.exists(path):\n"
        "    with open(path) as f: data = json.load(f)\n"
        "    display(pd.DataFrame([data]))\n"
        "else: print(f'not available yet: {path}')"
    ))
    # IX
    c.append(nbf.new_markdown_cell("## IX. Ablations\n\nTable and horizontal bar chart of per-seed mean AUROC with SD for each ablation "
                                    "`runs/phase2/abl_*/summary.json`. Reference `fusion_P4k1` shown as vertical line."))
    c.append(nbf.new_code_cell(
        "import os, json, glob, pandas as pd\nimport matplotlib.pyplot as plt\n"
        "abl_paths = sorted(glob.glob('runs/phase2/abl_*/summary.json'))\n"
        "ref_path = 'runs/phase2/fusion_P4k1/summary.json'\n"
        "rows = []\n"
        "for p in abl_paths:\n"
        "    if os.path.exists(p):\n"
        "        with open(p) as f: d = json.load(f)\n"
        "        rows.append({'config': d.get('config'), 'mean_auroc': d.get('per_seed_mean_auroc'), 'sd_auroc': d.get('per_seed_sd_auroc')})\n"
        "ref_val = json.load(open(ref_path)).get('per_seed_mean_auroc') if os.path.exists(ref_path) else None\n"
        "if rows:\n"
        "    df = pd.DataFrame(rows).sort_values('mean_auroc', ascending=False)\n"
        "    display(df)\n"
        "    plt.figure(figsize=(8, 4)); y = range(len(df))\n"
        "    plt.barh(y, df['mean_auroc'], xerr=df['sd_auroc'], capsize=4, color='steelblue')\n"
        "    if ref_val: plt.axvline(ref_val, color='red', linestyle='--', label=f'fusion_P4k1 ({ref_val:.4f})')\n"
        "    plt.yticks(y, df['config']); plt.xlabel('Per-seed mean AUROC')\n"
        "    plt.title('Ablation study (mean ± SD over 5 seeds)'); plt.legend(); plt.tight_layout(); plt.show()\n"
        "else:\n"
        "    for p in abl_paths:\n"
        "        if not os.path.exists(p): print(f'not available yet: {p}')\n"
        "    if not os.path.exists(ref_path): print(f'not available yet: {ref_path}')"
    ))
    # X
    c.append(nbf.new_markdown_cell("## X. Final frozen test\n\nDisplay main results table from `results/main_table.json` and ROC curve from `results/figures/roc.png`."))
    c.append(nbf.new_code_cell(
        "import os, json, pandas as pd\n"
        "path = 'results/main_table.json'\n"
        "if os.path.exists(path):\n"
        "    with open(path) as f: data = json.load(f)\n"
        "    rows = [{'model': m, 'AUROC': info['metrics'].get('auroc'), 'AUPRC': info['metrics'].get('auprc'),\n"
        "             'pAUROC@0.05': info['metrics'].get('pauroc_0_05'), 'ECE': info['metrics'].get('ece'),\n"
        "             'Brier': info['metrics'].get('brier')}\n"
        "            for m, info in data.get('models', {}).items()]\n"
        "    display(pd.DataFrame(rows))\n"
        "else: print(f'not available yet: {path}')"
    ))
    c.append(nbf.new_code_cell(
        "import os\nfrom IPython.display import Image, display\n"
        "img_path = 'results/figures/roc.png'\n"
        "if os.path.exists(img_path): display(Image(filename=img_path))\n"
        "else: print(f'not available yet: {img_path}')"
    ))
    # XI
    c.append(nbf.new_markdown_cell("## XI. Decision tests\n\nDisplay statistical decision results from `results/decision.json` (delta, ci, p, adjusted p, wording)."))
    c.append(nbf.new_code_cell(
        "import os, json, pandas as pd\n"
        "path = 'results/decision.json'\n"
        "if os.path.exists(path):\n"
        "    with open(path) as f: data = json.load(f)\n"
        "    comps = data.get('comparisons', {})\n"
        "    if comps:\n"
        "        rows = [{'comparison': n, 'delta': v.get('delta'), 'ci_low': v.get('ci',[None,None])[0],\n"
        "                 'ci_high': v.get('ci',[None,None])[1], 'p': v.get('p'), 'p_adj': v.get('p_adjusted'),\n"
        "                 'wording': v.get('wording')} for n, v in comps.items()]\n"
        "        display(pd.DataFrame(rows))\n"
        "    else: display(pd.DataFrame([data]))\n"
        "else: print(f'not available yet: {path}')"
    ))
    # XII
    c.append(nbf.new_markdown_cell("## XII. Generalisation\n\nConcatenate `runs/phase3/*/*/results.json` (model, test, condition, AUROC, AUPRC) "
                                    "and `runs/phase3/deberta/*/report.json` (condition=folder, AUROC=metrics.headline_unpaired.auroc). "
                                    "Display table and grouped bar chart of LOFO AUROC per family per model."))
    c.append(nbf.new_code_cell(
        "import os, json, glob, pandas as pd\n"
        "rows = []\n"
        "for p in glob.glob('runs/phase3/*/*/results.json'):\n"
        "    if os.path.exists(p):\n"
        "        with open(p) as f: d = json.load(f)\n"
        "        # path: runs/phase3/<model>/<test>/results.json\n"
        "        parts = p.split(os.sep)\n"
        "        model = parts[-3] if len(parts) >= 3 else None\n"
        "        test = parts[-2] if len(parts) >= 2 else None\n"
        "        for cond, m in d.get('conditions', {}).items():\n"
        "            rows.append({'model': model, 'test': test, 'condition': cond,\n"
        "                         'auroc': m.get('auroc'), 'auprc': m.get('auprc')})\n"
        "for p in glob.glob('runs/phase3/deberta/*/report.json'):\n"
        "    if os.path.exists(p):\n"
        "        with open(p) as f: d = json.load(f)\n"
        "        cond = os.path.basename(os.path.dirname(p))\n"
        "        # cond format: <test>_<rest> e.g. lofo_family1, domain_shift, etc.\n"
        "        test = cond.split('_')[0] if '_' in cond else cond\n"
        "        condition = cond[len(test)+1:] if '_' in cond else ''\n"
        "        auroc = d.get('metrics', {}).get('headline_unpaired', {}).get('auroc')\n"
        "        auprc = d.get('metrics', {}).get('headline_unpaired', {}).get('auprc')\n"
        "        if auroc is not None: rows.append({'model': 'deberta', 'test': test, 'condition': condition,\n"
        "                                           'auroc': auroc, 'auprc': auprc})\n"
        "if rows:\n"
        "    df = pd.DataFrame(rows)\n"
        "    display(df)\n"
        "else:\n"
        "    for p in glob.glob('runs/phase3/*/*/results.json'):\n"
        "        if not os.path.exists(p): print(f'not available yet: {p}')\n"
        "    for p in glob.glob('runs/phase3/deberta/*/report.json'):\n"
        "        if not os.path.exists(p): print(f'not available yet: {p}')"
    ))
    c.append(nbf.new_code_cell(
        "import pandas as pd\nimport matplotlib.pyplot as plt\n"
        "try:\n"
        "    df_lofo = df[df['test'] == 'lofo'].copy()\n"
        "    if not df_lofo.empty:\n"
        "        families = sorted(df_lofo['condition'].unique()); models = sorted(df_lofo['model'].unique())\n"
        "        x = range(len(families)); width = 0.8 / max(len(models), 1)\n"
        "        plt.figure(figsize=(10, 5))\n"
        "        for i, m in enumerate(models):\n"
        "            vals = [df_lofo[(df_lofo['model'] == m) & (df_lofo['condition'] == f)]['auroc'].values for f in families]\n"
        "            vals = [v[0] if len(v) else None for v in vals]\n"
        "            plt.bar([xi + i * width for xi in x], vals, width, label=m)\n"
        "        plt.xticks([xi + width * (len(models) - 1) / 2 for xi in x], families, rotation=30, ha='right')\n"
        "        plt.ylabel('AUROC'); plt.title('LOFO AUROC per family per model'); plt.legend(); plt.tight_layout(); plt.show()\n"
        "    else: print('No LOFO data available')\n"
        "except NameError: print('Run the previous cell first to create df')"
    ))
    # XIII
    c.append(nbf.new_markdown_cell("## XIII. Obfuscation and whole pages\n\nShow `results/figures/obfuscation.png`. "
                                    "For each `runs/final/*/setb_scores.parquet`, display `describe()` of page scores by view."))
    c.append(nbf.new_code_cell(
        "import os\nfrom IPython.display import Image, display\n"
        "img_path = 'results/figures/obfuscation.png'\n"
        "if os.path.exists(img_path): display(Image(filename=img_path))\n"
        "else: print(f'not available yet: {img_path}')"
    ))
    c.append(nbf.new_code_cell(
        "import os, glob, pandas as pd\n"
        "paths = sorted(glob.glob('runs/final/*/setb_scores.parquet'))\n"
        "if paths:\n"
        "    for p in paths:\n"
        "        print(f'=== {p} ==='); df = pd.read_parquet(p)\n"
        "        if 'view' in df.columns:\n"
        "            for v, g in df.groupby('view'): print(f'--- view={v} ---'); display(g.describe())\n"
        "        else: display(df.describe())\n"
        "else:\n"
        "    for p in glob.glob('runs/final/*/setb_scores.parquet'):\n"
        "        if not os.path.exists(p): print(f'not available yet: {p}')"
    ))
    # XIV
    c.append(nbf.new_markdown_cell("## XIV. Label robustness: human-agreed subset\n\n"
                                    "23 benign roots disputed by a human majority are removed and every model is re-scored on the agreed subset. "
                                    "This checks whether label noise materially changes the rankings."))
    c.append(nbf.new_code_cell(
        "import os, json, pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "phase4_path = 'runs/phase4/human_subset.json'\n"
        "if os.path.exists(phase4_path):\n"
        "    with open(phase4_path) as f: data = json.load(f)\n"
        "    print('mapping_counts:', data.get('mapping_counts'))\n"
        "    print('per_annotator_coverage:', data.get('per_annotator_coverage'))\n"
        "    disputed = data.get('disputed_roots', [])\n"
        "    print(f'Number of disputed roots removed: {len(disputed)}')\n"
        "else:\n"
        "    print(f'not available yet: {phase4_path}')\n"
        "results_path = 'results/human_subset.json'\n"
        "if os.path.exists(results_path):\n"
        "    with open(results_path) as f: res = json.load(f)\n"
        "    # Model data is under 'models' key; each entry has 'auroc_full' and 'auroc_subset'\n"
        "    rows = []\n"
        "    for model, vals in res.get('models', {}).items():\n"
        "        if isinstance(vals, dict):\n"
        "            rows.append({'model': model, 'full_auroc': vals.get('auroc_full'), 'subset_auroc': vals.get('auroc_subset')})\n"
        "    df = pd.DataFrame(rows)\n"
        "    display(df)\n"
        "    if not df.empty:\n"
        "        x = range(len(df))\n"
        "        width = 0.35\n"
        "        plt.figure(figsize=(10, 5))\n"
        "        plt.bar([xi - width/2 for xi in x], df['full_auroc'], width, label='Full', color='steelblue')\n"
        "        plt.bar([xi + width/2 for xi in x], df['subset_auroc'], width, label='Human-agreed subset', color='orange')\n"
        "        plt.xticks(x, df['model'], rotation=30, ha='right')\n"
        "        plt.ylabel('AUROC')\n"
        "        plt.title('Full vs Human-agreed Subset AUROC per Model')\n"
        "        plt.legend()\n"
        "        plt.tight_layout()\n"
        "        plt.show()\n"
        "else:\n"
        "    print(f'not available yet: {results_path}')"
    ))
    # XV
    c.append(nbf.new_markdown_cell("## XV. Conclusion\n\nThe decision results are documented in `results/decision.md`. "
                                    "The full experimental specification is in `TRAINING_PLAN.md`."))
    return c