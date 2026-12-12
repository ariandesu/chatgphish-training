# Variant comparison at operating points (amendment A12)

Frozen final fits (train + validation, seed 42, frozen epoch and OOF thresholds of each variant's own CV). Descriptive; the decision uses the full model only.

## (a) AUROC and frozen-threshold metrics by row set

low_fpr_view = the 'all' rows read at the low-FPR operating points: pAUROC@5%, TPR and FPR at the frozen 1% and 5% thresholds, TPR@FPR=1%.

| Variant | Row set | n | attack | benign | AUROC | AUROC 95% CI | pAUROC@5% | TPR@1% | FPR@1% | TPR@5% | FPR@5% | TPR@FPR=1% | F4/F7 missed@1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full (fusion_P4k1) | all | 1342 | 678 | 664 | 0.9766 | [0.9607, 0.9901] | 0.8964 | 0.8702 | 0.0361 | 0.9100 | 0.0919 | 0.7375 | n/a |
| full (fusion_P4k1) | heldout_F4_F7 | 829 | 165 | 664 | 0.9288 | [0.8833, 0.9695] | 0.7400 | 0.6121 | 0.0361 | 0.7091 | 0.0919 | 0.3273 | 64 |
| full (fusion_P4k1) | low_fpr_view | 1342 | 678 | 664 | 0.9766 | [0.9607, 0.9901] | 0.8964 | 0.8702 | 0.0361 | 0.9100 | 0.0919 | 0.7375 | n/a |
| semantic_only (abl_sem_only) | all | 1342 | 678 | 664 | 0.9673 | [0.9485, 0.9845] | 0.8859 | 0.8510 | 0.0286 | 0.9454 | 0.1431 | 0.7124 | n/a |
| semantic_only (abl_sem_only) | heldout_F4_F7 | 829 | 165 | 664 | 0.9168 | [0.8662, 0.9608] | 0.7378 | 0.5879 | 0.0286 | 0.8485 | 0.1431 | 0.3333 | 68 |
| semantic_only (abl_sem_only) | low_fpr_view | 1342 | 678 | 664 | 0.9673 | [0.9485, 0.9845] | 0.8859 | 0.8510 | 0.0286 | 0.9454 | 0.1431 | 0.7124 | n/a |
| no_structural (abl_no_str) | all | 1342 | 678 | 664 | 0.9786 | [0.9632, 0.9912] | 0.9018 | 0.8245 | 0.0151 | 0.9071 | 0.0392 | 0.7212 | n/a |
| no_structural (abl_no_str) | heldout_F4_F7 | 829 | 165 | 664 | 0.9319 | [0.8872, 0.9715] | 0.7507 | 0.4606 | 0.0151 | 0.6848 | 0.0392 | 0.2848 | 89 |
| no_structural (abl_no_str) | low_fpr_view | 1342 | 678 | 664 | 0.9786 | [0.9632, 0.9912] | 0.9018 | 0.8245 | 0.0151 | 0.9071 | 0.0392 | 0.7212 | n/a |

## (b) Paired AUROC deltas, full minus each ablation

| Comparison | Row set | Delta AUROC | 95% CI | p (raw) | attack cl. | benign cl. |
| --- | --- | --- | --- | --- | --- | --- |
| full minus semantic_only | all | 0.0093 | [-0.0037, 0.0209] | 0.1639 | 290 | 62 |
| full minus semantic_only | heldout_F4_F7 | 0.0120 | [-0.0204, 0.0399] | 0.4328 | 116 | 62 |
| full minus no_structural | all | -0.0020 | [-0.0074, 0.0033] | 0.4358 | 290 | 62 |
| full minus no_structural | heldout_F4_F7 | -0.0032 | [-0.0196, 0.0137] | 0.6597 | 116 | 62 |

Descriptive deltas; no Holm adjustment applied.

## (c) Set B page level at the frozen 1% threshold

| Variant | View | n_clean | FPR clean B4 | Wilson 95% CI | FPR B4 insertion | TPR B1 | TPR B2 | TPR B3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full (fusion_P4k1) | visible | 59 | 0.0339 | [0.0093, 0.1154] | 0.1518 | 0.7120 | 0.0240 | 0.5840 |
| full (fusion_P4k1) | alltext | 59 | 0.0339 | [0.0093, 0.1154] | 0.0576 | 0.4720 | 0.6960 | 0.2240 |
| semantic_only (abl_sem_only) | visible | 59 | 0.0000 | [0.0000, 0.0611] | 0.0209 | 0.5840 | 0.0000 | 0.4720 |
| semantic_only (abl_sem_only) | alltext | 59 | 0.0000 | [0.0000, 0.0611] | 0.0105 | 0.3440 | 0.5440 | 0.0320 |
| no_structural (abl_no_str) | visible | 59 | 0.0000 | [0.0000, 0.0611] | 0.1099 | 0.6800 | 0.0000 | 0.4800 |
| no_structural (abl_no_str) | alltext | 59 | 0.0169 | [0.0030, 0.0900] | 0.0209 | 0.5200 | 0.6640 | 0.2400 |
