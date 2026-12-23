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

## How the planned comparisons are computed

Input: `data/test_unpaired_scores.csv`, one line per test row. `label` is 1 for attack and 0 for harmless.
`cluster_id` is the template cluster: `S:...` for the 290 attack templates, `R:...` for the 62 harmless ones.

| Step | First calculation (B = 2,000) | Recalculation (B = 100,000) |
| --- | --- | --- |
| Code | `fusion/stats.py`, `paired_bootstrap` (Python) | `recompute.mjs` (Node.js), written separately |
| Random numbers | NumPy `default_rng` (PCG64), seed 13 | mulberry32, seed 7 |
| Result | `data/decision.json` | printed by the script |

Both do the same thing:

1. Draw 290 attack clusters and 62 harmless clusters separately, with replacement, and keep all their rows.
   The same draw is used for both models of a comparison.
2. Compute AUROC(FusionNN) minus AUROC(comparator) on those rows; ties count one half.
3. Interval: the 2.5th and 97.5th percentiles of the B differences, with linear interpolation.
4. Raw p: 2 x (1 + k) / (B + 1), at most 1, where k is the smaller of the number of differences <= 0 and >= 0.
5. Holm step-down adjustment over the five comparisons.

| Comparator | k of 100,000 | Raw p | Holm-adjusted p |
| --- | --- | --- | --- |
| Naive Bayes | 7 | 0.00016 | 0.00032 |
| LR-All | 0 | 0.00002 | 0.00010 |
| ProtectAI | 0 | 0.00002 | 0.00010 |
| Qwen 3.7 judge | 71 | 0.00144 | 0.00144 |
| DeBERTa-v3 | 0 | 0.00002 | 0.00010 |

The seed was not chosen by its result: with seed 8 the adjusted values are 0.00044, 0.00010, 0.00010, 0.00110 and 0.00010.

The smallest possible raw p with 100,000 resamples is 2/100,001 = 0.00002; Holm multiplies it by five, which gives 0.0001.

## Tests with an explicit null hypothesis

    node null_tests.mjs           # a few seconds
    node null_tests.mjs --size    # with the error-rate check, about a minute

The bootstrap p values come from inverting a percentile interval and have no explicit null distribution. After the
results were known, two tests that have one were planned (amendment A23 of the project plan) and then run:

- **Clustered Wald test** (Obuchowski 1997). Null: equal AUROC. Variance from the 290 attack and 62 harmless
  clusters; t distribution with 61 degrees of freedom.
- **Cluster swap test.** Null: the two models are exchangeable within every cluster. Scores are replaced by
  midranks, and the two models are swapped at random for whole clusters, 100,000 times (mulberry32, seed 7).

| Comparator | Difference | 95% Wald interval | Holm p, Wald | Holm p, swap | Holm p, bootstrap (B = 100,000) |
| --- | --- | --- | --- | --- | --- |
| Naive Bayes | 0.0300 | 0.0076 to 0.0524 | 0.0096 | 0.00012 | 0.00032 |
| LR-All | 0.0529 | 0.0308 to 0.0751 | 0.00005 | 0.00005 | 0.00010 |
| ProtectAI | 0.3012 | 0.2685 to 0.3338 | < 0.00001 | 0.00005 | 0.00010 |
| Qwen 3.7 judge | 0.0382 | 0.0164 to 0.0600 | 0.0026 | 0.0011 | 0.0014 |
| DeBERTa-v3 | -0.0225 | -0.0368 to -0.0082 | 0.0053 | 0.00005 | 0.00010 |

On data sets made null by random swaps, a 5% test should reject 5%. The Wald test rejected 2.9 to 7.3% and the
bootstrap 4.6 to 9.4% (highest for DeBERTa-v3), so the Wald p values are the ones to rely on.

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
| `null_tests.mjs`, `tables/null_tests.txt` | The two tests with an explicit null, and their output |
| `original/stats.py` | The Python module that made the first bootstrap calculation |
| `MODELS.md` | Exact model identifiers and the selection procedure of each model type |
| `prompts/judge_prompt.txt` | Prompt of the two language-model judges |
| `environment/` | Pinned Python requirements of the original runs |
| `SHA256SUMS.txt` | Checksums of all files (`sha256sum -c SHA256SUMS.txt`) |

## Left out of this package on purpose

- Page text, attack sentences and links: the source files contain live malicious addresses.
- Individual annotator labels, notes and the annotation key; only totals are given.
- Model weights.

The score column names use the project's short names: `fusion` is FusionNN, `lr_all` is LR-All, `nb` is
Naive Bayes, `judge_luna` and `judge_qwen` are the two judges, `fusion_trainonly` is FusionNN fitted on
the training split only.
