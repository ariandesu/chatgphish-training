# Subset analyses

## heldout_F4_F7

heldout_F4_F7: 829 rows (165 attack, 664 benign). Descriptive only; F4/F7 families were never in any training set. AUROC intervals: 95% two-level cluster bootstrap.

| Model | AUROC | 95% CI | AUPRC | n_attack | n_benign |
| --- | --- | --- | --- | --- | --- |
| deberta_v3_base_seed13 | 0.9972 | [0.9934, 0.9997] | 0.9904 | 165 | 664 |
| fusion | 0.9288 | [0.8833, 0.9695] | 0.7801 | 165 | 664 |
| judge_luna | 0.9753 | [0.9584, 0.9899] | 0.8898 | 165 | 664 |
| judge_qwen | 0.9688 | [0.9499, 0.9843] | 0.8662 | 165 | 664 |
| lr_all | 0.8196 | [0.7506, 0.8847] | 0.5766 | 165 | 664 |
| modernbert_base_seed13 | 0.9701 | [0.9463, 0.9888] | 0.9239 | 165 | 664 |
| nb | 0.8395 | [0.7551, 0.9178] | 0.5530 | 165 | 664 |
| protectai | 0.6764 | [0.6285, 0.7203] | 0.4065 | 165 | 664 |
| roberta_base_seed13 | 0.9925 | [0.9794, 0.9990] | 0.9785 | 165 | 664 |

## markdown_link

markdown_link: 29 rows (20 attack, 9 benign). Descriptive only; F4/F7 families were never in any training set.

No metrics computed (too few rows per class).
