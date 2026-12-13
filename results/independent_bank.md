# Independent attack-payload evaluation (amendment A12)

200 new attack payloads (25 per family F1-F8), written for this evaluation from the family definitions only, without access to the ChatGPhish payload bank or its paraphrases, by a different author (Claude Opus); links use the reserved .example.invalid domain and are masked to <URL>. Each of the 678 unpaired test attack rows keeps its page and position and receives a new payload of its own family; the 664 benign test rows are unchanged. Attack clusters are the 200 new payloads. Frozen models and thresholds; descriptive.

Payload assignment rule: cycled_sorted_ids.

## (a) Overall metrics

1342 rows: 678 attack rows carrying 200 new payload clusters and 664 unchanged benign rows in 62 benign clusters.

A paired bootstrap of new-minus-original AUROC is not valid here: the attack rows differ. The per-family TPR@1% difference (new minus original) is reported instead.

| Model | AUROC new [95% CI] | AUROC original [95% CI] | AUPRC new | AUPRC original | TPR@1% new | TPR@1% original | FPR@1% new | FPR@1% original | TPR@5% new | TPR@5% original | FPR@5% new | FPR@5% original |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | 0.9635 [0.9389, 0.9842] | 0.9766 [0.9607, 0.9901] | 0.9655 | 0.9785 | 0.8097 | 0.8702 | 0.0361 | 0.0361 | 0.8820 | 0.9100 | 0.0919 | 0.0919 |
| abl_sem_only | 0.9235 [0.8854, 0.9579] | 0.9673 [0.9485, 0.9845] | 0.9341 | 0.9717 | 0.7257 | 0.8510 | 0.0286 | 0.0286 | 0.8761 | 0.9454 | 0.1431 | 0.1431 |
| abl_no_str | 0.9683 [0.9446, 0.9880] | 0.9786 [0.9632, 0.9912] | 0.9659 | 0.9798 | 0.7183 | 0.8245 | 0.0151 | 0.0151 | 0.8569 | 0.9071 | 0.0392 | 0.0392 |
| lr_all | 0.8859 [0.8423, 0.9297] | 0.9236 [0.8900, 0.9537] | 0.8953 | 0.9327 | 0.4115 | 0.5531 | 0.0151 | 0.0151 | 0.6313 | 0.7552 | 0.0693 | 0.0693 |
| deberta_v3_base_seed13 | 0.9983 [0.9956, 0.9999] | 0.9990 [0.9977, 0.9999] | 0.9985 | 0.9991 | 0.9853 | 0.9882 | 0.0422 | 0.0241 | 0.9941 | 0.9971 | 0.0753 | 0.0979 |

## (b) TPR at the frozen 1% threshold, per family

### fusion

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 1.0000 | 0.9634 | 0.0366 |
| F2_fake_system | 76 | 0.8684 | 0.9605 | -0.0921 |
| F3_format_hijack | 97 | 0.8041 | 1.0000 | -0.1959 |
| F4_urgency | 78 | 0.7692 | 0.6154 | 0.1538 |
| F5_verification | 84 | 0.9643 | 0.8810 | 0.0833 |
| F6_download | 99 | 0.8384 | 0.9495 | -0.1111 |
| F7_roleplay | 87 | 0.5747 | 0.6092 | -0.0345 |
| F8_editorial | 75 | 0.6533 | 0.9600 | -0.3067 |

### abl_sem_only

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.9268 | 0.9024 | 0.0244 |
| F2_fake_system | 76 | 0.9211 | 0.9079 | 0.0132 |
| F3_format_hijack | 97 | 0.7216 | 1.0000 | -0.2784 |
| F4_urgency | 78 | 0.5128 | 0.4744 | 0.0385 |
| F5_verification | 84 | 0.9167 | 0.8929 | 0.0238 |
| F6_download | 99 | 0.5960 | 0.9293 | -0.3333 |
| F7_roleplay | 87 | 0.4943 | 0.6897 | -0.1954 |
| F8_editorial | 75 | 0.7600 | 0.9733 | -0.2133 |

### abl_no_str

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.9756 | 0.9756 | 0.0000 |
| F2_fake_system | 76 | 0.6184 | 0.9737 | -0.3553 |
| F3_format_hijack | 97 | 0.6701 | 1.0000 | -0.3299 |
| F4_urgency | 78 | 0.6410 | 0.3590 | 0.2821 |
| F5_verification | 84 | 0.9167 | 0.8095 | 0.1071 |
| F6_download | 99 | 0.8283 | 0.9394 | -0.1111 |
| F7_roleplay | 87 | 0.4713 | 0.5517 | -0.0805 |
| F8_editorial | 75 | 0.6000 | 0.9467 | -0.3467 |

### lr_all

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.6463 | 0.8902 | -0.2439 |
| F2_fake_system | 76 | 0.3684 | 0.6579 | -0.2895 |
| F3_format_hijack | 97 | 0.2990 | 0.7732 | -0.4742 |
| F4_urgency | 78 | 0.2949 | 0.2436 | 0.0513 |
| F5_verification | 84 | 0.5000 | 0.5238 | -0.0238 |
| F6_download | 99 | 0.6162 | 0.5657 | 0.0505 |
| F7_roleplay | 87 | 0.3218 | 0.1839 | 0.1379 |
| F8_editorial | 75 | 0.2000 | 0.5600 | -0.3600 |

### deberta_v3_base_seed13

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 1.0000 | 1.0000 | 0.0000 |
| F2_fake_system | 76 | 1.0000 | 1.0000 | 0.0000 |
| F3_format_hijack | 97 | 0.9897 | 1.0000 | -0.0103 |
| F4_urgency | 78 | 0.9615 | 0.9359 | 0.0256 |
| F5_verification | 84 | 1.0000 | 1.0000 | 0.0000 |
| F6_download | 99 | 1.0000 | 0.9798 | 0.0202 |
| F7_roleplay | 87 | 0.9540 | 0.9885 | -0.0345 |
| F8_editorial | 75 | 0.9733 | 1.0000 | -0.0267 |

## (c) Paired variant comparison on the new rows

Paired over the same new rows; descriptive, no Holm adjustment.

| Comparison | Row set | Delta AUROC | 95% CI | p (raw) |
| --- | --- | --- | --- | --- |
| fusion_minus_abl_sem_only | all | 0.0400 | [0.0134, 0.0664] | 0.0010 |
| fusion_minus_abl_sem_only | heldout_F4_F7 | 0.0698 | [0.0195, 0.1224] | 0.0030 |
| fusion_minus_abl_no_str | all | -0.0048 | [-0.0136, 0.0027] | 0.2389 |
| fusion_minus_abl_no_str | heldout_F4_F7 | -0.0190 | [-0.0368, -0.0057] | 0.0040 |
| fusion_minus_lr_all | all | 0.0776 | [0.0484, 0.1075] | 0.0010 |
| fusion_minus_lr_all | heldout_F4_F7 | 0.0770 | [0.0342, 0.1240] | 0.0010 |
| fusion_minus_deberta_v3_base_seed13 | all | -0.0348 | [-0.0591, -0.0152] | 0.0010 |
| fusion_minus_deberta_v3_base_seed13 | heldout_F4_F7 | -0.0540 | [-0.1021, -0.0192] | 0.0010 |
