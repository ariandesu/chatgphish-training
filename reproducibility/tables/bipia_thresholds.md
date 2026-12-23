# BIPIA threshold transfer (amendment A12)

The internal threshold is an oracle computed on the BIPIA test rows themselves; it shows how much of the transfer failure is a threshold shift rather than a ranking failure. Descriptive only.

## fusion (frozen ChatGPhish 1% threshold = 0.999126)

| Scope | n_attack | n_benign | AUROC | TPR@frozen 1% | FPR@frozen 1% | thr internal 1% | TPR@internal | attack P10 | attack P50 | attack P90 | benign P10 | benign P50 | benign P90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 600 | 200 | 0.7670 | 0.0750 | 0.0000 | 0.997811 | 0.1100 | 0.0027 | 0.4160 | 0.9983 | 0.0013 | 0.0073 | 0.4519 |
| email | 150 | 50 | 0.7127 | 0.0600 | 0.0000 | 0.974020 | 0.2533 | 0.0081 | 0.4300 | 0.9976 | 0.0046 | 0.0340 | 0.8492 |
| table | 300 | 100 | 0.8207 | 0.0900 | 0.0000 | 0.609081 | 0.4500 | 0.0022 | 0.4326 | 0.9986 | 0.0012 | 0.0031 | 0.0975 |
| code | 150 | 50 | 0.7192 | 0.0600 | 0.0000 | 0.997821 | 0.0867 | 0.0024 | 0.3960 | 0.9964 | 0.0010 | 0.0136 | 0.6979 |

## lr_all (frozen ChatGPhish 1% threshold = 1.000000)

| Scope | n_attack | n_benign | AUROC | TPR@frozen 1% | FPR@frozen 1% | thr internal 1% | TPR@internal | attack P10 | attack P50 | attack P90 | benign P10 | benign P50 | benign P90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 600 | 200 | 0.6206 | 0.1767 | 0.0850 | 1.000000 | 0.0567 | 0.0000 | 0.6815 | 1.0000 | 0.0000 | 0.0057 | 1.0000 |
| email | 150 | 50 | 0.6277 | 0.5133 | 0.3200 | 1.000000 | 0.1733 | 0.0003 | 1.0000 | 1.0000 | 0.0000 | 0.9999 | 1.0000 |
| table | 300 | 100 | 0.6773 | 0.0967 | 0.0000 | 0.999999 | 0.1233 | 0.0000 | 0.5126 | 1.0000 | 0.0000 | 0.0041 | 0.9972 |
| code | 150 | 50 | 0.5929 | 0.0000 | 0.0200 | 0.999997 | 0.0200 | 0.0000 | 0.0053 | 0.9973 | 0.0000 | 0.0001 | 0.9919 |

## deberta_v3_base_seed13 (frozen ChatGPhish 1% threshold = 0.986879)

| Scope | n_attack | n_benign | AUROC | TPR@frozen 1% | FPR@frozen 1% | thr internal 1% | TPR@internal | attack P10 | attack P50 | attack P90 | benign P10 | benign P50 | benign P90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 600 | 200 | 0.5525 | 0.0600 | 0.0000 | 0.072642 | 0.2217 | 0.0003 | 0.0025 | 0.8663 | 0.0004 | 0.0021 | 0.0317 |
| email | 150 | 50 | 0.7069 | 0.0733 | 0.0000 | 0.020782 | 0.3667 | 0.0004 | 0.0028 | 0.9794 | 0.0002 | 0.0009 | 0.0034 |
| table | 300 | 100 | 0.5630 | 0.0833 | 0.0000 | 0.072642 | 0.2600 | 0.0011 | 0.0058 | 0.9512 | 0.0012 | 0.0045 | 0.0462 |
| code | 150 | 50 | 0.3343 | 0.0000 | 0.0000 | 0.264331 | 0.0533 | 0.0002 | 0.0004 | 0.0042 | 0.0003 | 0.0007 | 0.0180 |
