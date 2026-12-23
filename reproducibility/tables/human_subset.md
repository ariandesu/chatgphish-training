# Human-agreed subset

1024 human-agreed subset rows; 290 attack and 48 benign clusters. AUROC intervals: 95% two-level cluster bootstrap.

| Model | AUROC (subset) | 95% CI (subset) | AUROC (full) | rows (subset) | attack cl. (subset) | benign cl. (subset) |
| --- | --- | --- | --- | --- | --- | --- |
| deberta_v3_base_seed13 | 0.9991 | [0.9977, 0.9999] | 0.9990 | 1024 | 290 | 48 |
| roberta_base_seed13 | 0.9980 | [0.9949, 0.9998] | 0.9979 | 1024 | 290 | 48 |
| modernbert_base_seed13 | 0.9917 | [0.9850, 0.9964] | 0.9903 | 1024 | 290 | 48 |
| fusion | 0.9760 | [0.9547, 0.9906] | 0.9766 | 1024 | 290 | 48 |
| judge_luna | 0.9716 | [0.9513, 0.9853] | 0.9639 | 1024 | 290 | 48 |
| judge_qwen | 0.9505 | [0.9280, 0.9680] | 0.9384 | 1024 | 290 | 48 |
| nb | 0.9489 | [0.9249, 0.9679] | 0.9466 | 1024 | 290 | 48 |
| lr_all | 0.9240 | [0.8863, 0.9511] | 0.9236 | 1024 | 290 | 48 |
| protectai | 0.6620 | [0.6202, 0.6989] | 0.6754 | 1024 | 290 | 48 |
