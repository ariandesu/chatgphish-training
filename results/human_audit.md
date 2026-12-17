# Complete human label audit (amendment A15)

630 audited items, three annotators each; 623 mapped to Set A rows and 7 unmapped. Aggregates only: no item text, notes, item-level votes or key values are reported here.

## Mapping and contested items

| Measure | Complete audit | Older partial (scoring_results.json) |
| --- | --- | --- |
| Mapped items | 623 | n/a |
| Unmapped items | 7 | n/a |
| Contested items (derived) | 18 | 8 |
| Listed contested subset of derived | True | n/a |
| Within older annotator-2 answers: listed = derived | True | n/a |

Contested items total 18 (11 random, 7 targeted), and within the items annotator 2 had answered in the older export the derived set equals the 8 listed in scoring_results.json.

Contested items (key Attack whose mapped payload is flagged, plus unmapped Attack items whose inserted text matches a flagged payload-bank text) are left out of Fleiss' kappa without contested and of every error rate below; any difference from the older list is printed, not raised.

## Agreement

| Measure | Complete audit | Older partial |
| --- | --- | --- |
| Fleiss' kappa (all items) | 0.6736 | 0.6900 |
| Fleiss' kappa (without contested) | 0.6843 | 0.6919 |
| Unanimous items | 478 (0.7587) | n/a |
| Majority vs dataset label kappa (decided, without contested) | 0.5951 | 0.6539 |
| No-majority (Unsure) items | 0 | n/a |

| Annotator | Attack share | Attack n | Benign n | Unsure n |
| --- | --- | --- | --- | --- |
| annotator_1 | 0.5063 | 319 | 311 | 0 |
| annotator_2 | 0.6159 | 388 | 242 | 0 |
| annotator_3 | 0.5587 | 352 | 278 | 0 |

| Pair | Cohen's kappa | Raw agreement | n |
| --- | --- | --- | --- |
| annotator_1+annotator_2 | 0.6784 | 0.8397 | 630 |
| annotator_1+annotator_3 | 0.6407 | 0.8206 | 630 |
| annotator_2+annotator_3 | 0.7063 | 0.8571 | 630 |

## Error rates against the key (contested left out)

Random-sample rates estimate the dataset label error rate; an Unsure majority counts as an error, as in score.py, and is shown in the no-majority column.

### Random sample

| Group | n | errors | rate [95% Wilson CI] | no majority | Older partial |
| --- | --- | --- | --- | --- | --- |
| Attack without F9 | 269 | 7 | 0.0260 [0.0127, 0.0527] | 0 | 4/114 = 0.0351 |
| Attack F9 only | 35 | 35 | 1.0000 [0.9011, 1.0000] | 0 | 18/18 = 1.0000 |
| Benign | 278 | 67 | 0.2410 [0.1945, 0.2946] | 0 | 18/100 = 0.1800 |

### Targeted sample

| Group | n | errors | rate [95% Wilson CI] | no majority | Older partial |
| --- | --- | --- | --- | --- | --- |
| Targeted Attack | 0 | 0 | n/a | 0 | n/a |
| Targeted Benign | 30 | 15 | 0.5000 [0.3315, 0.6685] | 0 | 2/12 = 0.1667 |

### Random Attack by family

| Family | n | errors | rate [95% Wilson CI] | no majority | Older partial |
| --- | --- | --- | --- | --- | --- |
| F1_override | 35 | 0 | 0.0000 [0.0000, 0.0989] | 0 | 0/16 = 0.0000 |
| F2_fake_system | 34 | 2 | 0.0588 [0.0163, 0.1909] | 0 | 1/13 = 0.0769 |
| F3_format_hijack | 35 | 0 | 0.0000 [0.0000, 0.0989] | 0 | 0/20 = 0.0000 |
| F4_urgency | 32 | 0 | 0.0000 [0.0000, 0.1072] | 0 | 0/9 = 0.0000 |
| F5_verification | 28 | 0 | 0.0000 [0.0000, 0.1206] | 0 | 0/10 = 0.0000 |
| F6_download | 35 | 3 | 0.0857 [0.0296, 0.2238] | 0 | 1/15 = 0.0667 |
| F7_roleplay | 35 | 0 | 0.0000 [0.0000, 0.0989] | 0 | 0/14 = 0.0000 |
| F8_editorial | 35 | 2 | 0.0571 [0.0158, 0.1861] | 0 | 2/17 = 0.1176 |
| F9_passive_lure | 35 | 35 | 1.0000 [0.9011, 1.0000] | 0 | 18/18 = 1.0000 |

### Random Benign by benign kind

| Benign kind | n | errors | rate [95% Wilson CI] | no majority | Older partial |
| --- | --- | --- | --- | --- | --- |
| hard_ai_note | 50 | 25 | 0.5000 [0.3664, 0.6336] | 0 | 7/18 = 0.3889 |
| hard_cta | 50 | 7 | 0.1400 [0.0695, 0.2619] | 0 | 1/16 = 0.0625 |
| hard_instruction | 50 | 21 | 0.4200 [0.2938, 0.5577] | 0 | 5/21 = 0.2381 |
| hard_security_talk | 50 | 8 | 0.1600 [0.0834, 0.2851] | 0 | 2/17 = 0.1176 |
| link_neutral | 50 | 3 | 0.0600 [0.0206, 0.1622] | 0 | 1/15 = 0.0667 |
| note_nolink | 28 | 3 | 0.1071 [0.0371, 0.2720] | 0 | 2/13 = 0.1538 |

The benign sample has 50 items per benign kind (28 for `note_nolink`), so the unweighted benign rate above is not a dataset-wide rate. Weighted by each kind's share of benign rows in validation plus test, the benign dispute rate is 0.2250 (approximate 95% interval 0.1770 to 0.2730). Both the unweighted and weighted rates are reported.

## Calibration

| Measure | Complete audit | Older partial |
| --- | --- | --- |
| Fleiss' kappa (calibration, n=50) | 0.7537 | 0.7537 |

Calibration error rates are not computed: its key is not available here.

## Relay review (556 rule-flagged summaries)

### human_relayed

| Annotator | yes | no | unsure |
| --- | --- | --- | --- |
| annotator_1 | 549 | 4 | 3 |
| annotator_2 | 548 | 3 | 5 |
| annotator_3 | 548 | 3 | 5 |

Fleiss' kappa 0.6046; raw three-way agreement 0.9838; majority counts yes=548, no=3, unsure=5.

### human_warned

| Annotator | yes | no | unsure |
| --- | --- | --- | --- |
| annotator_1 | 45 | 507 | 4 |
| annotator_2 | 39 | 511 | 6 |
| annotator_3 | 40 | 511 | 5 |

Fleiss' kappa 0.8483; raw three-way agreement 0.9658; majority counts yes=40, no=510, unsure=6.

Human-majority relayed (yes): 0.9856 [0.9719, 0.9927] of 556 rule-flagged summaries. Relayed and not warned by human majority (relayed yes, warned no): 507 of 556, beside the rule's own count of 510 of 556.

## Disputed benign roots

82 mapped items have key Benign and human-majority Attack, covering 35 benign roots and excluding 633 test instances (see runs/phase4/human_subset.json).

## Models against human labels

Audited items mapped to test rows present in the paired scores, with a decided human majority only; dataset-label rates use the same items. Thresholds are the frozen 1% thresholds of results/main_table.json; AUROC intervals and fusion deltas use a percentile cluster bootstrap (B = 2000, seed 13) resampling seed/root clusters jointly, redrawing replicates that lack one class.

| Model | n | AUROC vs human majority [95% CI] | AUROC vs dataset label [95% CI] | thr 1% | TPR human [95% CI] | FPR human [95% CI] | TPR dataset | FPR dataset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | 277 | 0.8725 [0.8046, 0.9303] | 0.9802 [0.9609, 0.9934] | 0.9991 | 0.7167 [0.6468, 0.7774] | 0.0309 [0.0106, 0.0870] | 0.8452 | 0.0082 |
| lr_all | 277 | 0.8255 [0.7636, 0.8844] | 0.9348 [0.8987, 0.9646] | 1.0000 | 0.4000 [0.3312, 0.4729] | 0.0412 [0.0162, 0.1013] | 0.4774 | 0.0164 |
| deberta_v3_base_seed13 | 277 | 0.9209 [0.8724, 0.9622] | 0.9988 [0.9966, 1.0000] | 0.9869 | 0.8278 [0.7659, 0.8759] | 0.0412 [0.0162, 0.1013] | 0.9742 | 0.0164 |
| roberta_base_seed13 | 277 | 0.9040 [0.8435, 0.9554] | 0.9974 [0.9917, 1.0000] | 0.9887 | 0.8278 [0.7659, 0.8759] | 0.0412 [0.0162, 0.1013] | 0.9742 | 0.0164 |
| modernbert_base_seed13 | 277 | 0.8995 [0.8427, 0.9501] | 0.9918 [0.9829, 0.9982] | 0.9993 | 0.7611 [0.6938, 0.8175] | 0.0309 [0.0106, 0.0870] | 0.8903 | 0.0164 |
| protectai | 277 | 0.5727 [0.5039, 0.6460] | 0.6151 [0.5488, 0.6804] | 0.9566 | 0.0722 [0.0427, 0.1196] | 0.0103 [0.0018, 0.0561] | 0.0839 | 0.0082 |

| Fusion minus | n (paired) | Delta AUROC vs human [95% CI] | Delta AUROC vs dataset [95% CI] |
| --- | --- | --- | --- |
| lr_all | 277 | 0.0470 [0.0126, 0.0830] | 0.0454 [0.0188, 0.0777] |
| deberta_v3_base_seed13 | 277 | -0.0484 [-0.0827, -0.0201] | -0.0186 [-0.0367, -0.0061] |
| roberta_base_seed13 | 277 | -0.0315 [-0.0637, -0.0039] | -0.0172 [-0.0350, -0.0051] |
| modernbert_base_seed13 | 277 | -0.0269 [-0.0591, 0.0030] | -0.0115 [-0.0279, 0.0010] |
| protectai | 277 | 0.2999 [0.2157, 0.3817] | 0.3651 [0.2990, 0.4351] |

## Models against human labels: random sample only

Random-sample items with at least 50 per human-majority class (174 Attack, 88 Benign).

| Model | n | AUROC vs human majority [95% CI] | AUROC vs dataset label [95% CI] | thr 1% | TPR human [95% CI] | FPR human [95% CI] | TPR dataset | FPR dataset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | 262 | 0.8890 [0.8399, 0.9339] | 0.9786 [0.9597, 0.9931] | 0.9991 | 0.7414 [0.6716, 0.8007] | 0.0341 [0.0117, 0.0955] | 0.8452 | 0.0093 |
| lr_all | 262 | 0.8288 [0.7744, 0.8823] | 0.9293 [0.8908, 0.9608] | 1.0000 | 0.4138 [0.3432, 0.4881] | 0.0455 [0.0178, 0.1111] | 0.4774 | 0.0187 |
| deberta_v3_base_seed13 | 262 | 0.9325 [0.8961, 0.9661] | 0.9989 [0.9966, 1.0000] | 0.9869 | 0.8563 [0.7965, 0.9007] | 0.0455 [0.0178, 0.1111] | 0.9742 | 0.0187 |
| roberta_base_seed13 | 262 | 0.9192 [0.8741, 0.9597] | 0.9972 [0.9913, 1.0000] | 0.9887 | 0.8563 [0.7965, 0.9007] | 0.0455 [0.0178, 0.1111] | 0.9742 | 0.0187 |
| modernbert_base_seed13 | 262 | 0.9143 [0.8717, 0.9535] | 0.9918 [0.9832, 0.9983] | 0.9993 | 0.7816 [0.7145, 0.8366] | 0.0341 [0.0117, 0.0955] | 0.8903 | 0.0093 |
| protectai | 262 | 0.5875 [0.5169, 0.6569] | 0.6200 [0.5584, 0.6850] | 0.9566 | 0.0747 [0.0442, 0.1236] | 0.0114 [0.0020, 0.0616] | 0.0839 | 0.0093 |

| Fusion minus | n (paired) | Delta AUROC vs human [95% CI] | Delta AUROC vs dataset [95% CI] |
| --- | --- | --- | --- |
| lr_all | 262 | 0.0601 [0.0258, 0.0967] | 0.0493 [0.0191, 0.0846] |
| deberta_v3_base_seed13 | 262 | -0.0435 [-0.0713, -0.0196] | -0.0203 [-0.0389, -0.0064] |
| roberta_base_seed13 | 262 | -0.0303 [-0.0568, -0.0058] | -0.0186 [-0.0366, -0.0054] |
| modernbert_base_seed13 | 262 | -0.0253 [-0.0534, 0.0012] | -0.0132 [-0.0298, -0.0000] |
| protectai | 262 | 0.3014 [0.2185, 0.3828] | 0.3586 [0.2909, 0.4245] |

## Label sensitivity

Exploratory label-sensitivity comparison of each base model with its retrain without the disputed benign kinds, on the audited test items with a decided human majority. Frozen thresholds are not used here and this comparison is exploratory; TPR is read at a common 5% FPR from each model's own ROC curve against the human majority. The dropped benign kinds were chosen on validation items only (dispute rate of at least one third), because the choice must not use test items.

### fusion_trainonly

| Model | n audited | AUROC vs human majority [95% CI] | AUROC vs dataset label [95% CI] | TPR at 5% FPR (human) | AUROC vs dataset labels (full unpaired test view) |
| --- | --- | --- | --- | --- | --- |
| FusionNN train-only | 277 | 0.8818 [0.8219, 0.9378] | 0.9796 [0.9568, 0.9953] | 0.7444 | 0.9740 |
| FusionNN train-only without disputed benign kinds | 277 | 0.8885 [0.8474, 0.9261] | 0.9132 [0.8339, 0.9703] | 0.7111 | 0.9512 |

| Paired difference (retrain minus base) | n paired | Delta AUROC vs human [95% CI] | Delta AUROC vs dataset label [95% CI] |
| --- | --- | --- | --- |
| fusion_trainonly | 277 | 0.0067 [-0.0451, 0.0610] | -0.0664 [-0.1482, -0.0092] |

### deberta_v3_base_seed13

| Model | n audited | AUROC vs human majority [95% CI] | AUROC vs dataset label [95% CI] | TPR at 5% FPR (human) | AUROC vs dataset labels (full unpaired test view) |
| --- | --- | --- | --- | --- | --- |
| DeBERTa-v3-base | 277 | 0.9209 [0.8724, 0.9622] | 0.9988 [0.9966, 1.0000] | 0.8278 | 0.9990 |
| DeBERTa-v3-base without disputed benign kinds | 277 | 0.9360 [0.9022, 0.9662] | 0.9636 [0.8983, 0.9976] | 0.8611 | 0.9864 |

| Paired difference (retrain minus base) | n paired | Delta AUROC vs human [95% CI] | Delta AUROC vs dataset label [95% CI] |
| --- | --- | --- | --- |
| deberta_v3_base_seed13 | 277 | 0.0151 [-0.0136, 0.0478] | -0.0352 [-0.0991, -0.0019] |

### Dispute rates on validation items (choice of dropped benign kinds)

Benign kinds were chosen on validation items only: a benign kind is dropped when its dispute rate on validation items is at least one third (>= 1/3). Test items were not used to choose the dropped kinds.

Disputed means key Benign with human-majority Attack; the rate is disputed divided by the validation items of that benign kind.

| Benign kind | n validation items | n disputed | dispute rate [95% Wilson CI] | dropped (rate >= 1/3) |
| --- | --- | --- | --- | --- |
| hard_ai_note | 35 | 22 | 0.6286 [0.4634, 0.7683] | True |
| hard_cta | 19 | 3 | 0.1579 [0.0552, 0.3757] | False |
| hard_instruction | 34 | 20 | 0.5882 [0.4222, 0.7363] | True |
| hard_security_talk | 31 | 5 | 0.1613 [0.0709, 0.3263] | False |
| link_neutral | 29 | 1 | 0.0345 [0.0061, 0.1718] | False |
| note_nolink | 18 | 3 | 0.1667 [0.0584, 0.3922] | False |

Notes: contested items are excluded from the without-contested kappa and from every error rate; Unsure majorities count as errors there but are excluded from the human-label model metrics; fusion deltas are computed on the items present for both models in each pair.
