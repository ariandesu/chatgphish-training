# Reproducibility package

For the paper "Inspecting Web Text for Indirect Prompt Injection: Accuracy, Transfer and Adaptive Attacks".

It lets a reader recompute the main tables and p values from the model scores, without a GPU
and without handling any attack text.

## Quick start

    node recompute.mjs

Needs Node.js 18 or newer and no packages; takes about ten seconds. It prints the AUROC column of
Table 3, Table 4, and the five planned comparisons of Section 5.4 with raw and Holm-adjusted
p values for 2,000 and 100,000 resamples. The smallest possible raw p is 2/(B + 1), so values at
that floor mean "no resample crossed zero". Another seed changes the p values slightly:
`node recompute.mjs 100000 8`.

## Contents

| Path | What it is |
| --- | --- |
| `data/test_unpaired_scores.csv` | Label, bootstrap cluster and every model's score for the 1,342 test rows |
| `data/seeds_test_scores.csv` | Scores of the ten five-seed runs (Table 4) |
| `data/newset_*.csv`, `independent_bank_*.csv`, `browsesafe_scores.csv` | Rows and scores of the external and new-payload tests |
| `data/latency.json` | Raw timing summary behind Table 5 |
| `data/human_majority_127.json` | Aggregates behind the 127-item column of Table 10 |
| `data/decision.json` | The planned comparisons as first computed (B = 2,000) |
| `tables/` | The full result reports |
| `MODELS.md` | Exact model identifiers and the selection procedure of each model type |
| `prompts/judge_prompt.txt` | Prompt of the two language-model judges |
| `environment/` | Pinned Python requirements of the original runs |
| `SHA256SUMS.txt` | Checksums of all files |

## Left out of this package on purpose

- Page text, attack sentences and links: the source files contain live malicious addresses.
- Individual annotator labels, notes and the annotation key; only totals are given.
- Model weights.

The score column names use the project's short names: `fusion` is FusionNN, `lr_all` is LR-All, `nb` is
Naive Bayes, `judge_luna` and `judge_qwen` are the two judges, `fusion_trainonly` is FusionNN fitted on
the training split only.
