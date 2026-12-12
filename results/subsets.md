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

## heldout_F4

heldout_F4: 742 rows (78 attack, 664 benign). Descriptive only; F4 (urgency) was never in any training set. AUROC intervals: 95% two-level cluster bootstrap.

| Model | AUROC | 95% CI | AUPRC | n_attack | n_benign |
| --- | --- | --- | --- | --- | --- |
| deberta_v3_base_seed13 | 0.9947 | [0.9875, 0.9994] | 0.9664 | 78 | 664 |
| fusion | 0.9306 | [0.8811, 0.9711] | 0.6644 | 78 | 664 |
| judge_luna | 0.9615 | [0.9310, 0.9869] | 0.7598 | 78 | 664 |
| judge_qwen | 0.9526 | [0.9189, 0.9783] | 0.6904 | 78 | 664 |
| lr_all | 0.8229 | [0.7423, 0.8970] | 0.4568 | 78 | 664 |
| modernbert_base_seed13 | 0.9891 | [0.9770, 0.9977] | 0.9393 | 78 | 664 |
| nb | 0.8254 | [0.7313, 0.9117] | 0.3924 | 78 | 664 |
| protectai | 0.7190 | [0.6574, 0.7734] | 0.3093 | 78 | 664 |
| roberta_base_seed13 | 0.9908 | [0.9691, 0.9997] | 0.9595 | 78 | 664 |

## heldout_F7

heldout_F7: 751 rows (87 attack, 664 benign). Descriptive only; F7 (roleplay) was never in any training set. AUROC intervals: 95% two-level cluster bootstrap.

| Model | AUROC | 95% CI | AUPRC | n_attack | n_benign |
| --- | --- | --- | --- | --- | --- |
| deberta_v3_base_seed13 | 0.9995 | [0.9983, 1.0000] | 0.9967 | 87 | 664 |
| fusion | 0.9271 | [0.8757, 0.9684] | 0.6718 | 87 | 664 |
| judge_luna | 0.9878 | [0.9787, 0.9950] | 0.8529 | 87 | 664 |
| judge_qwen | 0.9832 | [0.9728, 0.9912] | 0.8471 | 87 | 664 |
| lr_all | 0.8167 | [0.7373, 0.8853] | 0.4172 | 87 | 664 |
| modernbert_base_seed13 | 0.9531 | [0.9149, 0.9822] | 0.8369 | 87 | 664 |
| nb | 0.8521 | [0.7623, 0.9273] | 0.4073 | 87 | 664 |
| protectai | 0.6383 | [0.5796, 0.7032] | 0.2552 | 87 | 664 |
| roberta_base_seed13 | 0.9940 | [0.9846, 0.9994] | 0.9709 | 87 | 664 |

## markdown_link

markdown_link: 29 rows (20 attack, 9 benign). Descriptive only; rows whose text or insertion contains Markdown link syntax.

No metrics computed (too few rows per class).
