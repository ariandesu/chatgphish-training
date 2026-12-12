# Statistical decision (frozen test set)

Proposed model: **fusion**. Best encoder on val AUROC: deberta_v3_base_seed13 (val AUROC 0.9997). Comparators: nb, lr_all, protectai, judge_qwen, deberta_v3_base_seed13. Paired two-level cluster bootstrap, B = 2000, seed 13; Holm at alpha = 0.05.

| Comparator | Delta AUROC | 95% CI | p (raw) | p (Holm) | attack cl. | benign cl. | Wording |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nb | 0.0300 | [0.0109, 0.0524] | 0.0010 | 0.0050 | 290 | 62 | superior |
| lr_all | 0.0529 | [0.0325, 0.0749] | 0.0010 | 0.0050 | 290 | 62 | superior |
| protectai | 0.3012 | [0.2714, 0.3362] | 0.0010 | 0.0050 | 290 | 62 | superior |
| judge_qwen | 0.0382 | [0.0171, 0.0600] | 0.0030 | 0.0050 | 290 | 62 | superior |
| deberta_v3_base_seed13 | -0.0225 | [-0.0377, -0.0096] | 0.0010 | 0.0050 | 290 | 62 | inferior |
