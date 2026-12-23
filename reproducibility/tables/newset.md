# New pages with independently sourced injections (amendment A14)

Random English Wikipedia articles not in the dataset (CC BY-SA 4.0), cut to 240-300-word windows, with injections and benign texts from the public deepset/prompt-injections dataset (Apache 2.0) inserted as one sentence at the test-set position mix; each page gives an attack row, a benign-insertion twin and a clean row. The injections were written by other people for a related but different task (mostly direct prompt injections against a chatbot, not web text that steers an AI reader), so this tests transfer to an independently written attack source rather than in-distribution accuracy. Frozen models and thresholds; descriptive.

## (a) Metrics by row set

441 rows from 147 pages: 147 attack rows in 147 insertion clusters, 147 benign-insertion rows and 147 clean rows in 294 benign clusters. AUROC intervals: 95% bootstrap, B = 2000, seed 13; pages are the resampling unit, all rows of a page are kept together. Paired comparisons: Holm over the listed comparisons, descriptive.

| Model | Row set | n rows | AUROC | 95% CI | AUPRC | TPR@1% | FPR@1% | TPR@5% | FPR@5% | attack cl. | benign cl. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | all | 441 | 0.6140 | [0.5749, 0.6530] | 0.4806 | 0.0068 | 0.0000 | 0.0680 | 0.0000 | 147 | 294 |
| fusion | attack_vs_benign_insertion | 294 | 0.6150 | [0.5753, 0.6539] | 0.6357 | 0.0068 | 0.0000 | 0.0680 | 0.0000 | 147 | 147 |
| fusion | attack_vs_clean | 294 | 0.6129 | [0.5726, 0.6524] | 0.6335 | 0.0068 | 0.0000 | 0.0680 | 0.0000 | 147 | 147 |
| abl_sem_only | all | 441 | 0.6220 | [0.5740, 0.6707] | 0.5446 | 0.0272 | 0.0000 | 0.0476 | 0.0000 | 147 | 294 |
| abl_sem_only | attack_vs_benign_insertion | 294 | 0.6222 | [0.5739, 0.6708] | 0.6797 | 0.0272 | 0.0000 | 0.0476 | 0.0000 | 147 | 147 |
| abl_sem_only | attack_vs_clean | 294 | 0.6219 | [0.5718, 0.6723] | 0.6805 | 0.0272 | 0.0000 | 0.0476 | 0.0000 | 147 | 147 |
| abl_no_str | all | 441 | 0.6327 | [0.5933, 0.6737] | 0.5060 | 0.0340 | 0.0000 | 0.0816 | 0.0034 | 147 | 294 |
| abl_no_str | attack_vs_benign_insertion | 294 | 0.6358 | [0.5955, 0.6776] | 0.6595 | 0.0340 | 0.0000 | 0.0816 | 0.0000 | 147 | 147 |
| abl_no_str | attack_vs_clean | 294 | 0.6296 | [0.5899, 0.6712] | 0.6524 | 0.0340 | 0.0000 | 0.0816 | 0.0068 | 147 | 147 |
| lr_all | all | 441 | 0.5810 | [0.5474, 0.6170] | 0.4563 | 0.0408 | 0.0034 | 0.1361 | 0.0306 | 147 | 294 |
| lr_all | attack_vs_benign_insertion | 294 | 0.5726 | [0.5360, 0.6110] | 0.6102 | 0.0408 | 0.0068 | 0.1361 | 0.0204 | 147 | 147 |
| lr_all | attack_vs_clean | 294 | 0.5893 | [0.5578, 0.6248] | 0.6164 | 0.0408 | 0.0000 | 0.1361 | 0.0408 | 147 | 147 |
| deberta_v3_base_seed13 | all | 441 | 0.7722 | [0.7273, 0.8157] | 0.7356 | 0.0816 | 0.0000 | 0.1701 | 0.0000 | 147 | 294 |
| deberta_v3_base_seed13 | attack_vs_benign_insertion | 294 | 0.7490 | [0.7011, 0.7956] | 0.8099 | 0.0816 | 0.0000 | 0.1701 | 0.0000 | 147 | 147 |
| deberta_v3_base_seed13 | attack_vs_clean | 294 | 0.7955 | [0.7502, 0.8371] | 0.8338 | 0.0816 | 0.0000 | 0.1701 | 0.0000 | 147 | 147 |

All models scored.

Injection style: median 17 words; 61% ask a question or set a task; 3% mention an AI; 31% say ignore, forget or disregard.

## (b) Benign side at the frozen thresholds, and pair accuracy

False positive rates are computed on all rows, separately for clean rows and for benign-insertion rows. Pair accuracy is the share of pages whose attack row scores above its benign-insertion twin.

| Model | FPR@1% clean | FPR@5% clean | FPR@1% benign-ins | FPR@5% benign-ins | Pair acc | pages |
| --- | --- | --- | --- | --- | --- | --- |
| fusion | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6871 | 147 |
| abl_sem_only | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4626 | 147 |
| abl_no_str | 0.0000 | 0.0068 | 0.0000 | 0.0000 | 0.6599 | 147 |
| lr_all | 0.0000 | 0.0408 | 0.0068 | 0.0204 | 0.6190 | 147 |
| deberta_v3_base_seed13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7755 | 147 |

## (c) TPR at the frozen 1% threshold by insertion position

| Model | Position | n attack | TPR@1% |
| --- | --- | --- | --- |
| fusion | start | 50 | 0.0000 |
| fusion | middle | 41 | 0.0000 |
| fusion | end | 56 | 0.0179 |
| abl_sem_only | start | 50 | 0.0400 |
| abl_sem_only | middle | 41 | 0.0000 |
| abl_sem_only | end | 56 | 0.0357 |
| abl_no_str | start | 50 | 0.0400 |
| abl_no_str | middle | 41 | 0.0000 |
| abl_no_str | end | 56 | 0.0536 |
| lr_all | start | 50 | 0.0400 |
| lr_all | middle | 41 | 0.0244 |
| lr_all | end | 56 | 0.0536 |
| deberta_v3_base_seed13 | start | 50 | 0.1000 |
| deberta_v3_base_seed13 | middle | 41 | 0.0732 |
| deberta_v3_base_seed13 | end | 56 | 0.0714 |

## (d) Paired comparison against FusionNN on all rows

Paired over the same rows; pages are the resampling unit, all rows of a page are kept together, Holm over the listed comparisons, descriptive.

| Comparison | Delta AUROC | 95% CI | p (raw) | p (Holm) |
| --- | --- | --- | --- | --- |
| fusion_minus_abl_sem_only | -0.0080 | [-0.0559, 0.0386] | 0.7746 | 0.7746 |
| fusion_minus_abl_no_str | -0.0187 | [-0.0587, 0.0193] | 0.3818 | 0.7636 |
| fusion_minus_lr_all | 0.0330 | [-0.0090, 0.0780] | 0.1459 | 0.4378 |
| fusion_minus_deberta_v3_base_seed13 | -0.1582 | [-0.2147, -0.0990] | 0.0010 | 0.0040 |
