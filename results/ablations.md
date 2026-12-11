# Ablations

5x5 repeated grouped CV; descriptive only (Section VIII-D).

| Config | mean AUROC | SD | Chosen epoch |
| --- | --- | --- | --- |
| abl_fam | 0.9884 | 0.0020 | 7 |
| abl_no_attention | 0.9863 | 0.0032 | 5 |
| abl_no_lex | 0.9854 | 0.0033 | 11 |
| abl_no_moddrop | 0.9786 | 0.0063 | 6 |
| abl_no_sem | 0.9430 | 0.0057 | 3 |
| abl_no_str | 0.9881 | 0.0030 | 5 |
| abl_pair | 0.9835 | 0.0076 | 7 |
| abl_sent | 0.9848 | 0.0011 | 7 |
| fusion_P1 | 0.9403 | 0.0041 | 4 |
| fusion_P2 | 0.9416 | 0.0027 | 6 |
| fusion_P3 | 0.9401 | 0.0032 | 5 |
| fusion_P4k1 | 0.9900 | 0.0014 | 10 |
| fusion_P4k1_bf16 | 0.9849 | 0.0052 | 7 |
| fusion_P4k3 | 0.9902 | 0.0019 | 14 |
| fusion_P4k3_bf16 | 0.9866 | 0.0027 | 7 |
| lr_all | 0.9446 | 0.0029 | n/a |
| lr_lexical | 0.9345 | 0.0044 | n/a |
| lr_semantic_P1 | 0.7263 | 0.0079 | n/a |
| lr_semantic_P2 | 0.8145 | 0.0049 | n/a |
| lr_semantic_P3 | 0.8286 | 0.0034 | n/a |
| lr_structural | 0.6146 | 0.0154 | n/a |
