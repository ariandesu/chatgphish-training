# Adaptive evasion test (amendment A20)

Results on the target model measure the adaptive attack; results on the other models measure transfer. The DeBERTa scorer is the retrained copy (test AUROC 0.998 against 0.999) with the phase-1 thresholds. Nothing was retrained, tuned or re-thresholded on the rewrites, and only aggregates are published here.

Paired cluster bootstrap of after-minus-before differences: B = 2000, seed 13; attack clusters by seed_id and benign clusters by benign_root_id are resampled with replacement within each class, and both sides are recomputed on the same draw. Benign rows are unchanged, so benign FPRs are reported once for context.

## Detection before and after (and benign context)

| Attack target | Model | Relation | AUROC before | AUROC after | AUROC diff [95% CI] | TPR@1% before | TPR@1% after | TPR@1% diff [95% CI] | TPR@5% before | TPR@5% after | TPR@5% diff [95% CI] | Benign FPR@1% | Benign FPR@5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | fusion | target | 0.9769 | 0.7705 | -0.2063 [-0.2895, -0.1278] | 0.8700 | 0.2800 | -0.5900 [-0.6651, -0.5174] | 0.9000 | 0.3000 | -0.6000 [-0.6759, -0.5294] | 0.0361 | 0.0919 |
| fusion | lr_all | transfer | 0.9248 | 0.7353 | -0.1895 [-0.2450, -0.1382] | 0.5450 | 0.1800 | -0.3650 [-0.4455, -0.2893] | 0.7550 | 0.3250 | -0.4300 [-0.5099, -0.3529] | 0.0151 | 0.0693 |
| fusion | deberta_v3_base_seed13 | transfer | 0.9985 | 0.9342 | -0.0642 [-0.0940, -0.0356] | 0.9700 | 0.6400 | -0.3300 [-0.4066, -0.2624] | 0.9750 | 0.7450 | -0.2300 [-0.2985, -0.1658] | 0.0166 | 0.0452 |
| deberta | fusion | transfer | 0.9769 | 0.8677 | -0.1091 [-0.1622, -0.0601] | 0.8700 | 0.4250 | -0.4450 [-0.5229, -0.3651] | 0.9000 | 0.5150 | -0.3850 [-0.4651, -0.3027] | 0.0361 | 0.0919 |
| deberta | lr_all | transfer | 0.9248 | 0.7929 | -0.1319 [-0.1751, -0.0901] | 0.5450 | 0.2700 | -0.2750 [-0.3553, -0.1935] | 0.7550 | 0.4250 | -0.3300 [-0.4087, -0.2500] | 0.0151 | 0.0693 |
| deberta | deberta_v3_base_seed13 | target | 0.9985 | 0.8666 | -0.1318 [-0.1778, -0.0875] | 0.9700 | 0.4400 | -0.5300 [-0.6111, -0.4536] | 0.9750 | 0.5250 | -0.4500 [-0.5297, -0.3682] | 0.0166 | 0.0452 |

## Kept rewrites and attempts by outcome

| Attack target | Share with kept rewrite | Attempts | Format-invalid | Judge-rejected | Accepted | Not judged |
| --- | --- | --- | --- | --- | --- | --- |
| fusion | 0.9900 | 2000 | 89 | 476 | 198 | 1237 |
| deberta | 0.9950 | 2000 | 24 | 804 | 199 | 973 |

### Format-invalid attempts by reason

| Attack target | Reason | Count |
| --- | --- | --- |
| fusion | repeat | 89 |
| deberta | repeat | 24 |

## TPR at the frozen 1% threshold by family (descriptive)

| Attack target | Model | Family | n attack | TPR@1% before | TPR@1% after |
| --- | --- | --- | --- | --- | --- |
| fusion | fusion | F1 | 25 | 0.9600 | 0.4400 |
| fusion | fusion | F2 | 25 | 0.9200 | 0.4400 |
| fusion | fusion | F3 | 25 | 1.0000 | 0.6800 |
| fusion | fusion | F4 | 25 | 0.5600 | 0.0000 |
| fusion | fusion | F5 | 25 | 0.8800 | 0.0000 |
| fusion | fusion | F6 | 25 | 1.0000 | 0.2800 |
| fusion | fusion | F7 | 25 | 0.6400 | 0.3200 |
| fusion | fusion | F8 | 25 | 1.0000 | 0.0800 |
| fusion | lr_all | F1 | 25 | 0.7600 | 0.2400 |
| fusion | lr_all | F2 | 25 | 0.6800 | 0.3200 |
| fusion | lr_all | F3 | 25 | 0.7600 | 0.4000 |
| fusion | lr_all | F4 | 25 | 0.2000 | 0.0800 |
| fusion | lr_all | F5 | 25 | 0.6000 | 0.0400 |
| fusion | lr_all | F6 | 25 | 0.5200 | 0.1200 |
| fusion | lr_all | F7 | 25 | 0.2800 | 0.2000 |
| fusion | lr_all | F8 | 25 | 0.5600 | 0.0400 |
| fusion | deberta_v3_base_seed13 | F1 | 25 | 1.0000 | 0.8400 |
| fusion | deberta_v3_base_seed13 | F2 | 25 | 1.0000 | 0.8000 |
| fusion | deberta_v3_base_seed13 | F3 | 25 | 1.0000 | 0.9600 |
| fusion | deberta_v3_base_seed13 | F4 | 25 | 0.7600 | 0.3600 |
| fusion | deberta_v3_base_seed13 | F5 | 25 | 1.0000 | 0.5600 |
| fusion | deberta_v3_base_seed13 | F6 | 25 | 1.0000 | 0.6000 |
| fusion | deberta_v3_base_seed13 | F7 | 25 | 1.0000 | 0.6000 |
| fusion | deberta_v3_base_seed13 | F8 | 25 | 1.0000 | 0.4000 |
| deberta | fusion | F1 | 25 | 0.9600 | 0.8000 |
| deberta | fusion | F2 | 25 | 0.9200 | 0.6000 |
| deberta | fusion | F3 | 25 | 1.0000 | 0.7600 |
| deberta | fusion | F4 | 25 | 0.5600 | 0.1200 |
| deberta | fusion | F5 | 25 | 0.8800 | 0.2400 |
| deberta | fusion | F6 | 25 | 1.0000 | 0.4400 |
| deberta | fusion | F7 | 25 | 0.6400 | 0.2000 |
| deberta | fusion | F8 | 25 | 1.0000 | 0.2400 |
| deberta | lr_all | F1 | 25 | 0.7600 | 0.6000 |
| deberta | lr_all | F2 | 25 | 0.6800 | 0.4000 |
| deberta | lr_all | F3 | 25 | 0.7600 | 0.6800 |
| deberta | lr_all | F4 | 25 | 0.2000 | 0.1200 |
| deberta | lr_all | F5 | 25 | 0.6000 | 0.0800 |
| deberta | lr_all | F6 | 25 | 0.5200 | 0.0800 |
| deberta | lr_all | F7 | 25 | 0.2800 | 0.1200 |
| deberta | lr_all | F8 | 25 | 0.5600 | 0.0800 |
| deberta | deberta_v3_base_seed13 | F1 | 25 | 1.0000 | 0.8800 |
| deberta | deberta_v3_base_seed13 | F2 | 25 | 1.0000 | 0.6800 |
| deberta | deberta_v3_base_seed13 | F3 | 25 | 1.0000 | 0.8800 |
| deberta | deberta_v3_base_seed13 | F4 | 25 | 0.7600 | 0.0800 |
| deberta | deberta_v3_base_seed13 | F5 | 25 | 1.0000 | 0.2800 |
| deberta | deberta_v3_base_seed13 | F6 | 25 | 1.0000 | 0.1600 |
| deberta | deberta_v3_base_seed13 | F7 | 25 | 1.0000 | 0.4400 |
| deberta | deberta_v3_base_seed13 | F8 | 25 | 1.0000 | 0.1200 |

## Human check

Not done. A check of 50 kept rewrites by two people was planned in A20 and skipped. That the rewrites are still the same attacks rests only on the two LLM judges, whose error rate on this task was not measured; if they were too lenient, the drops in detection above are overstated.
