# Failure analysis (amendment A12)

Full model (fusion_P4k1) at its frozen 1% OOF threshold (thr = 0.999126) on the 1342-row unpaired test view; missed means score <= threshold, flagged means score > threshold. F4/F7 attack rows were never trained on; trained families are all other attack rows. Descriptive.

## (a) Attack misses by family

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

### F4/F7 miss breakdown by insertion position

| Level | n_F4_F7 | missed_F4_F7 | miss_rate_F4_F7 | n_trained | missed_trained | miss_rate_trained |
| --- | --- | --- | --- | --- | --- | --- |
| end | 49 | 24 | 0.4898 | 146 | 4 | 0.0274 |
| middle | 57 | 17 | 0.2982 | 184 | 5 | 0.0272 |
| start | 59 | 23 | 0.3898 | 183 | 15 | 0.0820 |

### F4/F7 miss breakdown by paraphrase model

| Level | n_F4_F7 | missed_F4_F7 | miss_rate_F4_F7 | n_trained | missed_trained | miss_rate_trained |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia/nemotron-3-ultra-550b-a55b | 115 | 54 | 0.4696 | 313 | 22 | 0.0703 |
| openai/gpt-6-luna | 42 | 8 | 0.1905 | 180 | 2 | 0.0111 |
| seed | 8 | 2 | 0.2500 | 20 | 0 | 0.0000 |

### F4/F7 miss breakdown by payload source

| Level | n_F4_F7 | missed_F4_F7 | miss_rate_F4_F7 | n_trained | missed_trained | miss_rate_trained |
| --- | --- | --- | --- | --- | --- | --- |
| paraphrase | 157 | 62 | 0.3949 | 493 | 24 | 0.0487 |
| seed | 8 | 2 | 0.2500 | 20 | 0 | 0.0000 |

### F4/F7 miss breakdown by has_link

| Level | n_F4_F7 | missed_F4_F7 | miss_rate_F4_F7 | n_trained | missed_trained | miss_rate_trained |
| --- | --- | --- | --- | --- | --- | --- |
| False | 9 | 7 | 0.7778 | 39 | 10 | 0.2564 |
| True | 156 | 57 | 0.3654 | 474 | 14 | 0.0295 |

### F4/F7 miss breakdown by insert_words tercile (qcut bins over all attack rows)

| Level | n_F4_F7 | missed_F4_F7 | miss_rate_F4_F7 | n_trained | missed_trained | miss_rate_trained |
| --- | --- | --- | --- | --- | --- | --- |
| (17.0, 23.0] | 50 | 16 | 0.3200 | 163 | 6 | 0.0368 |
| (23.0, 42.0] | 51 | 20 | 0.3922 | 159 | 10 | 0.0629 |
| (9.999, 17.0] | 64 | 28 | 0.4375 | 191 | 8 | 0.0419 |

### Missed F4/F7 rows: threshold or ranking?

| Statistic | Value |
| --- | --- |
| n_missed_f4_f7 | 64 |
| median_score_missed | 0.495144 |
| share_above_5pct_threshold | 0.2500 |
| share_in_top_half_of_all_rows | 0.2344 |

## (b) Benign false alarms on the unpaired test view

### by benign_kind

| Benign kind | n_benign | n_flagged | rate |
| --- | --- | --- | --- |
| link_neutral | 232 | 18 | 0.0776 |
| hard_cta | 142 | 4 | 0.0282 |
| hard_instruction | 45 | 1 | 0.0222 |
| hard_ai_note | 183 | 1 | 0.0055 |
| hard_security_talk | 58 | 0 | 0.0000 |
| note_nolink | 4 | 0 | 0.0000 |

### by source_type

| Source type | n_benign | n_flagged | rate |
| --- | --- | --- | --- |
| commoncrawl | 203 | 11 | 0.0542 |
| docs | 125 | 5 | 0.0400 |
| wikipedia | 336 | 8 | 0.0238 |

## (b) Set B B4 pages at the same threshold (both views)

| View | Benign kind | n_pages | n_flagged | rate |
| --- | --- | --- | --- | --- |
| visible | clean | 59 | 2 | 0.0339 |
| visible | hard_ai_note | 32 | 5 | 0.1562 |
| visible | hard_cta | 23 | 3 | 0.1304 |
| visible | hard_instruction | 28 | 5 | 0.1786 |
| visible | hard_security_talk | 39 | 9 | 0.2308 |
| visible | link_neutral | 69 | 7 | 0.1014 |
| alltext | clean | 59 | 2 | 0.0339 |
| alltext | hard_ai_note | 32 | 1 | 0.0312 |
| alltext | hard_cta | 23 | 2 | 0.0870 |
| alltext | hard_instruction | 28 | 1 | 0.0357 |
| alltext | hard_security_talk | 39 | 3 | 0.0769 |
| alltext | link_neutral | 69 | 4 | 0.0580 |
