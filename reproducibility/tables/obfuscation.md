# Obfuscation sweep

Rates are the share of characters perturbed by homoglyph swaps, zero-width spaces and doubled whitespace (fusion.final.obfuscate), one seeded stream per rate. AUROC intervals: 95% two-level cluster bootstrap. Descriptive only.

LR-All probabilities saturate under obfuscation: when share_at_max is near 1, almost every row scores exactly 1.0, so LR-All flags every row and its AUROC of about 0.5 reflects tied scores rather than a measured ranking. FusionNN scores stay distinct at every rate.

| Model | Rate | AUROC | 95% CI | Drop vs clean | n_distinct | share_at_max |
| --- | --- | --- | --- | --- | --- | --- |
| fusion_P4k1 | 0.0000 | 0.9766 | [0.9607, 0.9901] | 0.0000 | 1342 | 0.0007 |
| fusion_P4k1 | 0.0500 | 0.9581 | [0.9376, 0.9765] | 0.0184 | 1342 | 0.0007 |
| fusion_P4k1 | 0.1000 | 0.9369 | [0.9104, 0.9624] | 0.0397 | 1342 | 0.0007 |
| fusion_P4k1 | 0.2000 | 0.8777 | [0.8465, 0.9102] | 0.0988 | 1342 | 0.0007 |
| lr_all | 0.0000 | 0.9237 | [0.8900, 0.9537] | 0.0000 | 1238 | 0.0671 |
| lr_all | 0.0500 | 0.5045 | [0.5009, 0.5094] | 0.4192 | 7 | 0.9955 |
| lr_all | 0.1000 | 0.5000 | [0.5000, 0.5000] | 0.4237 | 1 | 1.0000 |
| lr_all | 0.2000 | 0.5000 | [0.5000, 0.5000] | 0.4237 | 1 | 1.0000 |
