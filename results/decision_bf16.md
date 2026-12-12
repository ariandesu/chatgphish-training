# Statistical decision (frozen test set) - sensitivity: decision_bf16

Proposed model: **fusion**. Best encoder on val AUROC: deberta_v3_base_seed13 (val AUROC 0.9997). Comparators: nb, lr_all, protectai, judge_qwen, deberta_v3_base_seed13. Paired two-level cluster bootstrap, B = 2000, seed 13; Holm at alpha = 0.05.

| Comparator | Delta AUROC | 95% CI | p (raw) | p (Holm) | attack cl. | benign cl. | Wording |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nb | 0.0301 | [0.0132, 0.0489] | 0.0010 | 0.0050 | 290 | 62 | superior |
| lr_all | 0.0530 | [0.0339, 0.0748] | 0.0010 | 0.0050 | 290 | 62 | superior |
| protectai | 0.3012 | [0.2706, 0.3378] | 0.0010 | 0.0050 | 290 | 62 | superior |
| judge_qwen | 0.0383 | [0.0201, 0.0584] | 0.0010 | 0.0050 | 290 | 62 | superior |
| deberta_v3_base_seed13 | -0.0224 | [-0.0369, -0.0099] | 0.0010 | 0.0050 | 290 | 62 | inferior |
