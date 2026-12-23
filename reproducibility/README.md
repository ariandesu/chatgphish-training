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
| Code | `original/stats.py`, function `paired_bootstrap` (Python; `fusion/stats.py` in the project repository) | `recompute.mjs` (Node.js), written separately |
| Random numbers | NumPy `default_rng` (PCG64), seed 13 | mulberry32, seed 7 |
| Result | `data/decision.json` | printed by the script |

The two programs use different random generators and seeds. `node recompute.mjs` also prints a run with
B = 2,000, but that run uses mulberry32 with seed 7. It will therefore be close to, not identical to,
`data/decision.json`, which came from the Python program with PCG64 and seed 13.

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

    node null_tests.mjs                       # both tests, a few seconds
    node null_tests.mjs --size                # also the error-rate check as planned, about 15 seconds
    node null_tests.mjs --size nb             # error-rate check of one comparison only
    node null_tests.mjs --size all 11 10000   # the error rates in the paper, several minutes

The bootstrap p values come from inverting a percentile interval and have no explicit null distribution. After the
results were known, two further tests were planned and then run. The dated plan is in `plan/amendment_A23.md`.

| | Clustered Wald test | Cluster swap test |
| --- | --- | --- |
| Role | Primary | Sensitivity analysis |
| Null hypothesis | Both models have the same AUROC | Both models are exchangeable within every cluster |
| Method | Variance from the 290 attack and 62 harmless clusters (Obuchowski 1997), t distribution with 61 degrees of freedom | Scores replaced by midranks; the two models swapped at random for whole clusters, 100,000 times (mulberry32, seed 7) |

**The two null hypotheses are not the same.** Exchangeable models have the same AUROC, but models with the same
AUROC need not be exchangeable. A small swap p value alone is therefore not proof of a difference in AUROC; it
supports the Wald test but does not replace it.

| Comparator | Difference | 95% Wald interval | Holm p, Wald | Holm p, swap | Holm p, bootstrap (B = 100,000) |
| --- | --- | --- | --- | --- | --- |
| Naive Bayes | 0.0300 | 0.0076 to 0.0524 | 0.0096 | 0.00012 | 0.00032 |
| LR-All | 0.0529 | 0.0308 to 0.0751 | 0.00005 | 0.00005 | 0.00010 |
| ProtectAI | 0.3012 | 0.2685 to 0.3338 | < 0.00001 | 0.00005 | 0.00010 |
| Qwen 3.7 judge | 0.0382 | 0.0164 to 0.0600 | 0.0026 | 0.0011 | 0.0014 |
| DeBERTa-v3 | -0.0225 | -0.0368 to -0.0082 | 0.0053 | 0.00005 | 0.00010 |

**Error rates.** On data sets made null by random swaps, a 5% test should reject 5%. The planned check used 500 null
data sets for the bootstrap. A second seed moved its range from 4.6-9.4% to 6.2-11.0%, so the check was extended to
10,000 sets (not part of the original plan). The bootstrap then rejected 5.5 to 8.2% and the Wald test 3.2 to 7.2%,
so the Wald p values are the ones to rely on. All runs are in `tables/null_tests.txt`.

## What this package does and does not show

It recomputes the reported AUROC values, intervals and tests from the released model scores. It does not repeat the
training of the models, the calls to hosted language models or the building of the dataset.

## Contents

| Path | What it is |
| --- | --- |
| `data/test_unpaired_scores.csv` | Label, bootstrap cluster and every model's score for the 1,342 test rows |
| `data/seeds_test_scores.csv` | Scores of the ten five-seed runs (Table 4) |
| `data/newset_*.csv`, `independent_bank_*.csv`, `browsesafe_scores.csv` | Rows and scores of the external and new-payload tests |
| `data/latency.json` | Raw timing summary behind Table 5 |
| `data/human_majority_127.json` | Aggregates behind the 127-item column of Table 11 |
| `data/decision.json` | The planned comparisons as first computed (B = 2,000) |
| `tables/` | The full result reports |
| `null_tests.mjs`, `tables/null_tests.txt` | The two tests with an explicit null, and their output |
| `plan/amendment_A23.md` | The dated plan of the two added tests |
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
