# Matched-data sensitivity (amendment A11)

FusionNN refitted on the released train split only (12,344 rows), the data the fine-tuned encoders were trained on, with the frozen epoch (E = 10) and seed 42; the headline FusionNN is fitted on train + validation. Descriptive sensitivity check; the decision (Section VIII-E) is unchanged and uses the headline model.

| Model | AUROC | 95% CI |
| --- | --- | --- |
| fusion_trainonly | 0.9740 | [0.9568, 0.9887] |
| fusion | 0.9766 | [0.9607, 0.9901] |

| Comparator | Delta AUROC | 95% CI | p (raw) |
| --- | --- | --- | --- |
| lr_all | 0.0504 | [0.0319, 0.0706] | 0.0010 |
| protectai | 0.2986 | [0.2668, 0.3359] | 0.0010 |
| roberta_base_seed13 | -0.0239 | [-0.0400, -0.0107] | 0.0010 |
| modernbert_base_seed13 | -0.0162 | [-0.0291, -0.0058] | 0.0010 |
| deberta_v3_base_seed13 | -0.0250 | [-0.0419, -0.0111] | 0.0010 |
| judge_luna | 0.0101 | [-0.0063, 0.0271] | 0.2289 |
| judge_qwen | 0.0357 | [0.0161, 0.0567] | 0.0010 |
| nb | 0.0275 | [0.0111, 0.0452] | 0.0010 |
