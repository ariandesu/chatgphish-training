# Five-seed matched retrains (amendment A17)

Both models are trained on the 12,344-row train split only. FusionNN uses the frozen P4k1 configuration and epoch (E = 10); DeBERTa-v3-base uses its phase-1 settings, with the validation split picking the best epoch and the validation 1% and 5% FPR thresholds. Frozen thresholds are FusionNN's cross-validation out-of-fold thresholds, shared by all its seeds, and each DeBERTa-v3 seed's own validation thresholds. No model, pooling, epoch or threshold was selected from test results, and the frozen seed-42 model remains the paper's headline model. Metrics are on the frozen unpaired test view; TPR at a common 1% test FPR is read from each seed's own ROC curve and is descriptive. The FusionNN-minus-DeBERTa-v3 interval draws one seed for each model and resamples attack seed clusters and benign root clusters separately (B = 2,000, seed 13); positive values mean FusionNN is higher.

## Per-seed results

| Model | Seed | AUROC | AUPRC | TPR@common 1% FPR | TPR@frozen 1% | FPR@frozen 1% | TPR@frozen 5% | FPR@frozen 5% | thr 1% | thr 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FusionNN | 42 | 0.9740 | 0.9788 | 0.8024 | 0.8348 | 0.0151 | 0.9351 | 0.1205 | 0.9991 | 0.9610 |
| FusionNN | 52 | 0.9756 | 0.9782 | 0.8156 | 0.8850 | 0.0602 | 0.9469 | 0.1280 | 0.9991 | 0.9610 |
| FusionNN | 62 | 0.9769 | 0.9804 | 0.7581 | 0.8923 | 0.0377 | 0.9351 | 0.1024 | 0.9991 | 0.9610 |
| FusionNN | 72 | 0.9666 | 0.9660 | 0.5737 | 0.7301 | 0.0196 | 0.8982 | 0.0919 | 0.9991 | 0.9610 |
| FusionNN | 82 | 0.9704 | 0.9711 | 0.6032 | 0.8628 | 0.0617 | 0.9454 | 0.1355 | 0.9991 | 0.9610 |
| DeBERTa-v3 | 13 | 0.9990 | 0.9991 | 0.9779 | 0.9882 | 0.0241 | 0.9971 | 0.0979 | 0.9869 | 0.5122 |
| DeBERTa-v3 | 23 | 0.9980 | 0.9982 | 0.9779 | 0.9779 | 0.0105 | 0.9897 | 0.0889 | 0.7797 | 0.0115 |
| DeBERTa-v3 | 33 | 0.9983 | 0.9984 | 0.9658 | 0.9926 | 0.0617 | 0.9985 | 0.1069 | 0.8289 | 0.1016 |
| DeBERTa-v3 | 43 | 0.9995 | 0.9995 | 0.9838 | 0.9735 | 0.0015 | 0.9985 | 0.0904 | 0.9740 | 0.0013 |
| DeBERTa-v3 | 53 | 0.9972 | 0.9974 | 0.9440 | 0.9882 | 0.0542 | 0.9985 | 0.1596 | 0.8423 | 0.0154 |

## Mean ± SD across seeds

| Model | Seeds | AUROC | AUPRC | TPR@common 1% FPR | TPR@frozen 1% | FPR@frozen 1% | TPR@frozen 5% | FPR@frozen 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FusionNN train-only | 5 | 0.9727 ± 0.0042 | 0.9749 ± 0.0061 | 0.7106 ± 0.1140 | 0.8410 ± 0.0659 | 0.0389 ± 0.0219 | 0.9322 ± 0.0198 | 0.1157 ± 0.0181 |
| DeBERTa-v3 train-only | 5 | 0.9984 ± 0.0009 | 0.9985 ± 0.0008 | 0.9699 ± 0.0159 | 0.9841 ± 0.0080 | 0.0304 ± 0.0265 | 0.9965 ± 0.0038 | 0.1087 ± 0.0293 |
| FusionNN train+val (old headline, seed 42) | 1 | 0.9766 | 0.9785 | 0.7375 | 0.8702 | 0.0361 | 0.9100 | 0.0919 |

## FusionNN minus DeBERTa-v3 (seed-drawing cluster bootstrap)

| Comparison | Delta AUROC | 95% interval (one seed pair) | p (two-sided) | B | Seed |
| --- | --- | --- | --- | --- | --- |
| FusionNN train-only minus DeBERTa-v3 train-only | -0.0257 | [-0.0468, -0.0113] | <= 0.0010 | 2000 | 13 |

Because each replicate draws one seed per model, the interval describes the difference for a single random pair of seeds, not the uncertainty of the mean of five, and the p-value is at its floor 2/(B+1).

The old train+validation FusionNN fit (seed 42) reaches AUROC 0.9766 beside the five-seed train-only mean of 0.9727 (SD 0.0042); DeBERTa-v3 train-only mean AUROC is 0.9984 (SD 0.0009). All comparisons are descriptive; the interval above is for a single random pair of seeds, not the uncertainty of the mean of five, and no decision or model was re-selected.
