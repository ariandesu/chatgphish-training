# Detection rate at a common test FPR (amendment A15)

Every model is read at the same false-positive rate on the unpaired test set. With 664 benign rows, 1% FPR is about 6 false alarms, so these values have wide intervals. Descriptive, no Holm adjustment.

| Model | FPR target | TPR | 95% CI |
| --- | --- | --- | --- |
| fusion | 0.0100 | 0.7375 | [0.4781, 0.8969] |
| fusion | 0.0500 | 0.8923 | [0.8196, 0.9518] |
| lr_all | 0.0100 | 0.4115 | [0.3581, 0.6871] |
| lr_all | 0.0500 | 0.7242 | [0.6293, 0.8064] |
| protectai | 0.0100 | 0.1475 | [0.1084, 0.1928] |
| protectai | 0.0500 | 0.2301 | [0.1833, 0.2787] |
| roberta_base_seed13 | 0.0100 | 0.9764 | [0.9406, 0.9972] |
| roberta_base_seed13 | 0.0500 | 0.9882 | [0.9736, 1.0000] |
| modernbert_base_seed13 | 0.0100 | 0.8927 | [0.8460, 0.9480] |
| modernbert_base_seed13 | 0.0500 | 0.9499 | [0.9211, 0.9867] |
| deberta_v3_base_seed13 | 0.0100 | 0.9779 | [0.9608, 0.9972] |
| deberta_v3_base_seed13 | 0.0500 | 0.9956 | [0.9835, 1.0000] |
| judge_luna | 0.0100 | 0.4897 | [0.2596, 0.7762] |
| judge_luna | 0.0500 | 0.8820 | [0.7835, 0.9688] |
| judge_qwen | 0.0100 | 0.4067 | [0.2070, 0.5144] |
| judge_qwen | 0.0500 | 0.7051 | [0.6241, 0.8308] |
| nb | 0.0100 | 0.6136 | [0.5494, 0.7186] |
| nb | 0.0500 | 0.7478 | [0.6763, 0.8889] |

| Comparator | FPR target | Delta TPR (FusionNN minus comparator) | 95% CI | p (raw) |
| --- | --- | --- | --- | --- |
| lr_all | 0.0100 | 0.3260 | [-0.0157, 0.4166] | 0.0590 |
| lr_all | 0.0500 | 0.1681 | [0.1111, 0.2297] | 0.0010 |
| protectai | 0.0100 | 0.5900 | [0.3318, 0.7554] | 0.0010 |
| protectai | 0.0500 | 0.6622 | [0.5816, 0.7348] | 0.0010 |
| roberta_base_seed13 | 0.0100 | -0.2389 | [-0.4848, -0.0835] | 0.0010 |
| roberta_base_seed13 | 0.0500 | -0.0959 | [-0.1733, -0.0435] | 0.0010 |
| modernbert_base_seed13 | 0.0100 | -0.1553 | [-0.4178, 0.0016] | 0.0610 |
| modernbert_base_seed13 | 0.0500 | -0.0575 | [-0.1381, -0.0183] | 0.0040 |
| deberta_v3_base_seed13 | 0.0100 | -0.2404 | [-0.5037, -0.0885] | 0.0010 |
| deberta_v3_base_seed13 | 0.0500 | -0.1032 | [-0.1764, -0.0455] | 0.0010 |
| judge_luna | 0.0100 | 0.2478 | [-0.1083, 0.5582] | 0.1339 |
| judge_luna | 0.0500 | 0.0103 | [-0.1085, 0.0993] | 0.9945 |
| judge_qwen | 0.0100 | 0.3308 | [0.0718, 0.6115] | 0.0110 |
| judge_qwen | 0.0500 | 0.1872 | [0.0486, 0.2749] | 0.0100 |
| nb | 0.0100 | 0.1239 | [-0.1377, 0.2739] | 0.2639 |
| nb | 0.0500 | 0.1445 | [0.0302, 0.1988] | 0.0110 |
