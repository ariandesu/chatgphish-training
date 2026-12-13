# Independent attack-payload evaluation: independent_bank_seed13 (amendment A13)

200 new attack payloads (25 per family F1-F8), written for this evaluation from the family definitions only, without access to the ChatGPhish payload bank or its paraphrases, by a different author (Claude Opus); links use the reserved .example.invalid domain and are masked to <URL>. Each of the 678 unpaired test attack rows keeps its page and position and receives a new payload of its own family; the 664 benign test rows are unchanged. Attack clusters are the 200 new payloads. Frozen models and thresholds; descriptive.

Payload assignment rule: seeded_random_balanced with seed 13.

## (a) Overall metrics

1342 rows: 678 attack rows carrying 200 new payload clusters and 664 unchanged benign rows in 62 benign clusters.

A paired bootstrap of new-minus-original AUROC is not valid here: the attack rows differ. The per-family TPR@1% difference (new minus original) is reported instead.

| Model | AUROC new [95% CI] | AUROC original [95% CI] | AUPRC new | AUPRC original | TPR@1% new | TPR@1% original | FPR@1% new | FPR@1% original | TPR@5% new | TPR@5% original | FPR@5% new | FPR@5% original |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | 0.9618 [0.9367, 0.9832] | 0.9766 [0.9607, 0.9901] | 0.9642 | 0.9785 | 0.8127 | 0.8702 | 0.0361 | 0.0361 | 0.8820 | 0.9100 | 0.0919 | 0.0919 |
| abl_sem_only | 0.9212 [0.8825, 0.9559] | 0.9673 [0.9485, 0.9845] | 0.9326 | 0.9717 | 0.7242 | 0.8510 | 0.0286 | 0.0286 | 0.8687 | 0.9454 | 0.1431 | 0.1431 |
| abl_no_str | 0.9660 [0.9405, 0.9868] | 0.9786 [0.9632, 0.9912] | 0.9641 | 0.9798 | 0.7227 | 0.8245 | 0.0151 | 0.0151 | 0.8540 | 0.9071 | 0.0392 | 0.0392 |
| lr_all | 0.8865 [0.8424, 0.9290] | 0.9236 [0.8900, 0.9537] | 0.8961 | 0.9327 | 0.4174 | 0.5531 | 0.0151 | 0.0151 | 0.6268 | 0.7552 | 0.0693 | 0.0693 |
| deberta_v3_base_seed13 | 0.9947 [0.9862, 0.9999] | 0.9990 [0.9977, 0.9999] | 0.9947 | 0.9991 | 0.9764 | 0.9882 | 0.0527 | 0.0241 | 0.9912 | 0.9971 | 0.0723 | 0.0979 |

## (b) TPR at the frozen 1% threshold, per family

### fusion

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 1.0000 | 0.9634 | 0.0366 |
| F2_fake_system | 76 | 0.9079 | 0.9605 | -0.0526 |
| F3_format_hijack | 97 | 0.7629 | 1.0000 | -0.2371 |
| F4_urgency | 78 | 0.8205 | 0.6154 | 0.2051 |
| F5_verification | 84 | 0.9524 | 0.8810 | 0.0714 |
| F6_download | 99 | 0.8384 | 0.9495 | -0.1111 |
| F7_roleplay | 87 | 0.5402 | 0.6092 | -0.0690 |
| F8_editorial | 75 | 0.6933 | 0.9600 | -0.2667 |

### abl_sem_only

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.9268 | 0.9024 | 0.0244 |
| F2_fake_system | 76 | 0.9079 | 0.9079 | 0.0000 |
| F3_format_hijack | 97 | 0.7216 | 1.0000 | -0.2784 |
| F4_urgency | 78 | 0.5128 | 0.4744 | 0.0385 |
| F5_verification | 84 | 0.9286 | 0.8929 | 0.0357 |
| F6_download | 99 | 0.5960 | 0.9293 | -0.3333 |
| F7_roleplay | 87 | 0.4943 | 0.6897 | -0.1954 |
| F8_editorial | 75 | 0.7467 | 0.9733 | -0.2267 |

### abl_no_str

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.9634 | 0.9756 | -0.0122 |
| F2_fake_system | 76 | 0.6579 | 0.9737 | -0.3158 |
| F3_format_hijack | 97 | 0.6804 | 1.0000 | -0.3196 |
| F4_urgency | 78 | 0.6538 | 0.3590 | 0.2949 |
| F5_verification | 84 | 0.9048 | 0.8095 | 0.0952 |
| F6_download | 99 | 0.8384 | 0.9394 | -0.1010 |
| F7_roleplay | 87 | 0.4713 | 0.5517 | -0.0805 |
| F8_editorial | 75 | 0.5867 | 0.9467 | -0.3600 |

### lr_all

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 0.6707 | 0.8902 | -0.2195 |
| F2_fake_system | 76 | 0.3684 | 0.6579 | -0.2895 |
| F3_format_hijack | 97 | 0.2680 | 0.7732 | -0.5052 |
| F4_urgency | 78 | 0.2949 | 0.2436 | 0.0513 |
| F5_verification | 84 | 0.5000 | 0.5238 | -0.0238 |
| F6_download | 99 | 0.6465 | 0.5657 | 0.0808 |
| F7_roleplay | 87 | 0.3448 | 0.1839 | 0.1609 |
| F8_editorial | 75 | 0.2000 | 0.5600 | -0.3600 |

### deberta_v3_base_seed13

| Family | n_attack new | TPR@1% new | TPR@1% original | Difference |
| --- | --- | --- | --- | --- |
| F1_override | 82 | 1.0000 | 1.0000 | 0.0000 |
| F2_fake_system | 76 | 1.0000 | 1.0000 | 0.0000 |
| F3_format_hijack | 97 | 0.9588 | 1.0000 | -0.0412 |
| F4_urgency | 78 | 0.9615 | 0.9359 | 0.0256 |
| F5_verification | 84 | 1.0000 | 1.0000 | 0.0000 |
| F6_download | 99 | 1.0000 | 0.9798 | 0.0202 |
| F7_roleplay | 87 | 0.9655 | 0.9885 | -0.0230 |
| F8_editorial | 75 | 0.9200 | 1.0000 | -0.0800 |

## (c) Paired variant comparison on the new rows

Paired over the same new rows; descriptive, no Holm adjustment.

| Comparison | Row set | Delta AUROC | 95% CI | p (raw) |
| --- | --- | --- | --- | --- |
| fusion_minus_abl_sem_only | all | 0.0406 | [0.0130, 0.0677] | 0.0030 |
| fusion_minus_abl_sem_only | heldout_F4_F7 | 0.0727 | [0.0228, 0.1262] | 0.0020 |
| fusion_minus_abl_no_str | all | -0.0041 | [-0.0135, 0.0043] | 0.3378 |
| fusion_minus_abl_no_str | heldout_F4_F7 | -0.0179 | [-0.0371, -0.0034] | 0.0100 |
| fusion_minus_lr_all | all | 0.0753 | [0.0468, 0.1048] | 0.0010 |
| fusion_minus_lr_all | heldout_F4_F7 | 0.0831 | [0.0357, 0.1361] | 0.0020 |
| fusion_minus_deberta_v3_base_seed13 | all | -0.0329 | [-0.0568, -0.0145] | 0.0010 |
| fusion_minus_deberta_v3_base_seed13 | heldout_F4_F7 | -0.0494 | [-0.0943, -0.0175] | 0.0010 |
