# Human-agreed subset

1179 human-agreed subset rows; 290 attack and 54 benign clusters. AUROC intervals: 95% two-level cluster bootstrap.

| Model | AUROC (subset) | 95% CI (subset) | AUROC (full) | rows (subset) | attack cl. (subset) | benign cl. (subset) |
| --- | --- | --- | --- | --- | --- | --- |
| deberta_v3_base_seed13 | 0.9988 | [0.9973, 0.9998] | 0.9990 | 1179 | 290 | 54 |
| roberta_base_seed13 | 0.9973 | [0.9931, 0.9997] | 0.9979 | 1179 | 290 | 54 |
| modernbert_base_seed13 | 0.9887 | [0.9800, 0.9961] | 0.9903 | 1179 | 290 | 54 |
| fusion | 0.9721 | [0.9568, 0.9875] | 0.9766 | 1179 | 290 | 54 |
| judge_luna | 0.9600 | [0.9376, 0.9799] | 0.9639 | 1179 | 290 | 54 |
| judge_qwen | 0.9380 | [0.9136, 0.9617] | 0.9384 | 1179 | 290 | 54 |
| nb | 0.9336 | [0.9027, 0.9642] | 0.9466 | 1179 | 290 | 54 |
| lr_all | 0.9097 | [0.8757, 0.9444] | 0.9236 | 1179 | 290 | 54 |
| protectai | 0.6668 | [0.6319, 0.6992] | 0.6754 | 1179 | 290 | 54 |
