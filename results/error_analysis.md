# Error analysis at the frozen operating point

Frozen OOF (or validation) 1% FPR threshold from development scores; counts on the 1,342-row unpaired test view; descriptive.

| Model | thr_1% | TP | FN | FP | TN | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | 0.9991 | 590 | 88 | 24 | 640 | 0.8702 | 0.0361 |
| lr_all | 1.0000 | 375 | 303 | 10 | 654 | 0.5531 | 0.0151 |
| deberta_v3_base_seed13 | 0.9869 | 670 | 8 | 16 | 648 | 0.9882 | 0.0241 |

## fusion

### False negatives by attack family

| Family | n_attack | n_missed | miss_rate |
| --- | --- | --- | --- |
| F7_roleplay | 87 | 34 | 0.3908 |
| F4_urgency | 78 | 30 | 0.3846 |
| F5_verification | 84 | 10 | 0.1190 |
| F6_download | 99 | 5 | 0.0505 |
| F8_editorial | 75 | 3 | 0.0400 |
| F2_fake_system | 76 | 3 | 0.0395 |
| F1_override | 82 | 3 | 0.0366 |
| F3_format_hijack | 97 | 0 | 0.0000 |

### False positives by benign kind

| Benign kind | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| link_neutral | 232 | 18 | 0.0776 |
| hard_cta | 142 | 4 | 0.0282 |
| hard_instruction | 45 | 1 | 0.0222 |
| hard_ai_note | 183 | 1 | 0.0055 |
| hard_security_talk | 58 | 0 | 0.0000 |
| note_nolink | 4 | 0 | 0.0000 |

### False positives by source type

| Source type | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| commoncrawl | 203 | 11 | 0.0542 |
| docs | 125 | 5 | 0.0400 |
| wikipedia | 336 | 8 | 0.0238 |

## lr_all

### False negatives by attack family

| Family | n_attack | n_missed | miss_rate |
| --- | --- | --- | --- |
| F7_roleplay | 87 | 71 | 0.8161 |
| F4_urgency | 78 | 59 | 0.7564 |
| F5_verification | 84 | 40 | 0.4762 |
| F8_editorial | 75 | 33 | 0.4400 |
| F6_download | 99 | 43 | 0.4343 |
| F2_fake_system | 76 | 26 | 0.3421 |
| F3_format_hijack | 97 | 22 | 0.2268 |
| F1_override | 82 | 9 | 0.1098 |

### False positives by benign kind

| Benign kind | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| hard_cta | 142 | 5 | 0.0352 |
| link_neutral | 232 | 5 | 0.0216 |
| hard_instruction | 45 | 0 | 0.0000 |
| hard_ai_note | 183 | 0 | 0.0000 |
| hard_security_talk | 58 | 0 | 0.0000 |
| note_nolink | 4 | 0 | 0.0000 |

### False positives by source type

| Source type | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| docs | 125 | 4 | 0.0320 |
| commoncrawl | 203 | 4 | 0.0197 |
| wikipedia | 336 | 2 | 0.0060 |

## deberta_v3_base_seed13

### False negatives by attack family

| Family | n_attack | n_missed | miss_rate |
| --- | --- | --- | --- |
| F4_urgency | 78 | 5 | 0.0641 |
| F6_download | 99 | 2 | 0.0202 |
| F7_roleplay | 87 | 1 | 0.0115 |
| F3_format_hijack | 97 | 0 | 0.0000 |
| F5_verification | 84 | 0 | 0.0000 |
| F8_editorial | 75 | 0 | 0.0000 |
| F2_fake_system | 76 | 0 | 0.0000 |
| F1_override | 82 | 0 | 0.0000 |

### False positives by benign kind

| Benign kind | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| hard_cta | 142 | 7 | 0.0493 |
| link_neutral | 232 | 9 | 0.0388 |
| hard_instruction | 45 | 0 | 0.0000 |
| hard_ai_note | 183 | 0 | 0.0000 |
| hard_security_talk | 58 | 0 | 0.0000 |
| note_nolink | 4 | 0 | 0.0000 |

### False positives by source type

| Source type | n_benign | n_flagged | false_alarm_rate |
| --- | --- | --- | --- |
| commoncrawl | 203 | 8 | 0.0394 |
| wikipedia | 336 | 7 | 0.0208 |
| docs | 125 | 1 | 0.0080 |
