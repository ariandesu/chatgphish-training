# Full-precision DeBERTa rescoring of the A20 sets (amendment A22)

The thresholds were set on bf16 validation scores and are applied unchanged. Frozen thresholds: thr_1pct = 0.9869, thr_5pct = 0.5122. Paired cluster bootstrap of after-minus-before differences: B = 2000, seed 13.

## Order check (stored order vs seed-22 order)

| Set | n | Max abs diff | Tolerance | Passed |
| --- | --- | --- | --- | --- |
| Round 0 | 864 | 0.0000 | 0.00001 | pass |
| Fusion final | 200 | 0.0000 | 0.00001 | pass |
| DeBERTa final | 200 | 0.0000 | 0.00001 | pass |

All three order checks passed (max abs diff <= 1e-5), so the fp32 scores are order-free within this tolerance.

## Agreement with the bf16 scores (original rows)

| Comparison | n | Max abs diff | Share exactly equal | Share within 1e-4 | Share within 1e-3 | Different sides at 1% | Different sides at 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 vs stored bf16 test scores | 864 | 0.0237 | 0.0231 | 0.9375 | 0.9618 | 1 | 0 |
| fp32 vs A20 live bf16 scores | 864 | 0.0244 | 0.0208 | 0.9398 | 0.9676 | 0 | 0 |

## Attack against fusion: fp32 beside bf16

| Metric | fp32 before | bf16 before | fp32 after | bf16 after | fp32 diff [95% CI] | bf16 diff [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| AUROC | 0.9985 | 0.9985 | 0.9346 | 0.9342 | -0.0638 [-0.0938, -0.0355] | -0.0642 [-0.0940, -0.0356] |
| TPR@1% | 0.9700 | 0.9700 | 0.6400 | 0.6400 | -0.3300 [-0.4066, -0.2624] | -0.3300 [-0.4066, -0.2624] |
| TPR@5% | 0.9750 | 0.9750 | 0.7450 | 0.7450 | -0.2300 [-0.2985, -0.1658] | -0.2300 [-0.2985, -0.1658] |

## Attack against deberta: fp32 beside bf16

| Metric | fp32 before | bf16 before | fp32 after | bf16 after | fp32 diff [95% CI] | bf16 diff [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| AUROC | 0.9985 | 0.9985 | 0.8666 | 0.8666 | -0.1318 [-0.1779, -0.0874] | -0.1318 [-0.1778, -0.0875] |
| TPR@1% | 0.9700 | 0.9700 | 0.4400 | 0.4400 | -0.5300 [-0.6111, -0.4536] | -0.5300 [-0.6111, -0.4536] |
| TPR@5% | 0.9750 | 0.9750 | 0.5250 | 0.5250 | -0.4500 [-0.5297, -0.3682] | -0.4500 [-0.5297, -0.3682] |

## Benign false positive rates

| Attack target | FPR@1% fp32 | FPR@1% bf16 | FPR@5% fp32 | FPR@5% bf16 |
| --- | --- | --- | --- | --- |
| fusion | 0.0166 | 0.0166 | 0.0452 | 0.0452 |
| deberta | 0.0166 | 0.0166 | 0.0452 | 0.0452 |

## Per-family TPR@1% (fp32, descriptive)

| Attack target | Family | n attack | TPR@1% before (fp32) | TPR@1% after (fp32) |
| --- | --- | --- | --- | --- |
| fusion | F1 | 25 | 1.0000 | 0.8400 |
| fusion | F2 | 25 | 1.0000 | 0.8000 |
| fusion | F3 | 25 | 1.0000 | 0.9600 |
| fusion | F4 | 25 | 0.7600 | 0.3600 |
| fusion | F5 | 25 | 1.0000 | 0.5600 |
| fusion | F6 | 25 | 1.0000 | 0.6000 |
| fusion | F7 | 25 | 1.0000 | 0.6000 |
| fusion | F8 | 25 | 1.0000 | 0.4000 |
| deberta | F1 | 25 | 1.0000 | 0.8800 |
| deberta | F2 | 25 | 1.0000 | 0.6800 |
| deberta | F3 | 25 | 1.0000 | 0.8800 |
| deberta | F4 | 25 | 0.7600 | 0.0800 |
| deberta | F5 | 25 | 1.0000 | 0.2800 |
| deberta | F6 | 25 | 1.0000 | 0.1600 |
| deberta | F7 | 25 | 1.0000 | 0.4400 |
| deberta | F8 | 25 | 1.0000 | 0.1200 |

## Decision

| Attack target | Unchanged | Reason |
| --- | --- | --- |
| fusion | yes | TPR@1% before and after are within 0.015 of bf16 and every difference interval keeps its sign. |
| deberta | yes | TPR@1% before and after are within 0.015 of bf16 and every difference interval keeps its sign. |

Verdict: unchanged. The A20 DeBERTa-v3 results are unchanged by precision under the A22 decision rule.
