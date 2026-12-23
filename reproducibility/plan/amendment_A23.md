# Amendment A23: the dated plan for the two added tests

This is the text of amendment A23, copied word for word from the project plan (`TRAINING_PLAN.md`).

| Event | Time (UTC) |
| --- | --- |
| Plan below committed to version control and published | 2026-12-23 16:40:40 |
| First results of the two tests committed | 2026-12-23 16:43:14 |

- SHA-256 of the full plan file at the first commit: `cbebb5bbe168add10b31320106f3c4ecc7833f0f9b8216e9a0002b6912db65ee`. The public
  repository holds that version of the file; its address is left out here for blind review.
- **What this shows and what it does not.** The plan was written after the main results and the bootstrap
  p values were known, so these tests are not pre-registered in the usual sense. The times show that the
  choice of tests, their settings and the reporting rule were fixed before the tests themselves were run.
  They were recorded by git on the authors' computer.

## Text of the amendment

**A23 (2026-12-23, after all results, before either new test was computed; no new score, model or threshold).**
- **What happened.** An external review of the paper noted that the p-values of the five planned comparisons come from inverting the percentile bootstrap (twice the smaller share of resampled differences at or beyond zero) and that this procedure has no explicit null distribution. The decision of Section VIII-D and its results (`results/decision.*`) stay as they are.
- **Amendment.** Two tests with an explicit null hypothesis are added for the same five comparisons (FusionNN against nb, lr_all, protectai, judge_qwen and deberta_v3_base_seed13), on the same 1,342 rows with the same 290 attack and 62 benign clusters, two-sided, each with Holm adjustment over the five. (1) *Clustered Wald test.* H0: equal AUROC. The variance of the paired AUROC difference is the clustered nonparametric estimate of Obuchowski (1997): with K the cluster-by-cluster matrix of kernel differences, v_i the row sum of attack cluster i divided by the number of benign rows, minus the number of its rows times the observed difference, and the same for benign clusters, the variance is A/(A-1) * sum(v_i^2)/N_attack^2 + B/(B-1) * sum(w_j^2)/N_benign^2. The statistic is referred to a t distribution with 61 degrees of freedom (the smaller number of clusters minus one), and the matching 95% interval is reported. (2) *Cluster swap test.* H0: within every cluster the two models are exchangeable. Each model's scores are replaced by their midranks over the 1,342 rows, which leaves AUROC unchanged; the two models are then swapped at random for whole clusters, 100,000 times (mulberry32, seed 7); p = (1 + number of swapped differences at least as large in absolute value as the observed one) / 100,001. (3) *Size check.* For each comparison, 10,000 null data sets are made by the same random swaps (seed 11); the share rejected at 0.05 is reported for the Wald test on all of them and for the percentile bootstrap (1,000 resamples) on the first 500.
- **Reporting rule.** All values are reported. A comparison is described as supported only if the bootstrap, the Wald test and the swap test all give a Holm-adjusted p below 0.05; otherwise the paper says which test disagrees. If the bootstrap rejects clearly more than 5% of the null data sets, the paper says so and leads with the other tests.
