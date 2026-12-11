# Set B Page-Level Metrics (RQ4-3)

Thresholds: FusionNN and LR-All use frozen OOF thresholds from results/main_table.json; DeBERTa uses validation thresholds (val_1pct/val_5pct).
Threshold names in table: '1pct' and '5pct' (neutral names for all models).

| model | view | threshold | FPR clean B4 [Wilson 95% CI] | FPR B4 with benign insertion | TPR B1 | TPR B2 | TPR B3 | precision@1:100 | precision@1:1000 | precision@1:10000 |
|-------|------|-----------|-------------------------------|-------------------------------|--------|--------|--------|---------------|------------------|-------------------|
| fusion_P4k1 | visible | 1% OOF thr | 0.0339 [0.0093, 0.1154] | 0.1518 | 0.7120 | 0.0240 | 0.5840 | 0.1750 [0.0586, 0.4349] | 0.0206 [0.0061, 0.0709] | 0.0021 [0.0006, 0.0076] |
| fusion_P4k1 | visible | 5% OOF thr | 0.1186 [0.0587, 0.2252] | 0.2880 | 0.7920 | 0.1280 | 0.7520 | 0.0632 [0.0343, 0.1200] | 0.0066 [0.0035, 0.0133] | 0.0007 [0.0004, 0.0013] |
| fusion_P4k1 | alltext | 1% OOF thr | 0.0339 [0.0093, 0.1154] | 0.0576 | 0.4720 | 0.6960 | 0.2240 | 0.1233 [0.0397, 0.3378] | 0.0137 [0.0041, 0.0481] | 0.0014 [0.0004, 0.0050] |
| fusion_P4k1 | alltext | 5% OOF thr | 0.1525 [0.0824, 0.2652] | 0.1832 | 0.6960 | 0.8240 | 0.5120 | 0.0441 [0.0258, 0.0786] | 0.0045 [0.0026, 0.0084] | 0.0005 [0.0003, 0.0008] |
| lr_all | visible | 1% OOF thr | 0.0847 [0.0367, 0.1835] | 0.1099 | 0.6560 | 0.0880 | 0.4240 | 0.0725 [0.0348, 0.1528] | 0.0077 [0.0036, 0.0176] | 0.0008 [0.0004, 0.0018] |
| lr_all | visible | 5% OOF thr | 0.3051 [0.2025, 0.4315] | 0.3351 | 0.7840 | 0.3840 | 0.6560 | 0.0253 [0.0180, 0.0376] | 0.0026 [0.0018, 0.0039] | 0.0003 [0.0002, 0.0004] |
| lr_all | alltext | 1% OOF thr | 0.0847 [0.0367, 0.1835] | 0.0942 | 0.5600 | 0.6240 | 0.3360 | 0.0626 [0.0299, 0.1334] | 0.0066 [0.0030, 0.0150] | 0.0007 [0.0003, 0.0015] |
| lr_all | alltext | 5% OOF thr | 0.2881 [0.1884, 0.4138] | 0.3298 | 0.7280 | 0.8240 | 0.5840 | 0.0249 [0.0175, 0.0376] | 0.0025 [0.0018, 0.0039] | 0.0003 [0.0002, 0.0004] |
| deberta_v3_base_seed13 | visible | 1% val thr | 0.0000 [0.0000, 0.0611] | 0.0419 | 0.9040 | 0.0080 | 0.9840 | 1.0000 [0.1300, 1.0000] | 1.0000 [0.0146, 1.0000] | 1.0000 [0.0015, 1.0000] |
| deberta_v3_base_seed13 | visible | 5% val thr | 0.0000 [0.0000, 0.0611] | 0.1728 | 0.9360 | 0.0320 | 1.0000 | 1.0000 [0.1340, 1.0000] | 1.0000 [0.0151, 1.0000] | 1.0000 [0.0015, 1.0000] |
| deberta_v3_base_seed13 | alltext | 1% val thr | 0.0000 [0.0000, 0.0611] | 0.0314 | 0.8000 | 0.9280 | 0.6960 | 1.0000 [0.1168, 1.0000] | 1.0000 [0.0129, 1.0000] | 1.0000 [0.0013, 1.0000] |
| deberta_v3_base_seed13 | alltext | 5% val thr | 0.0000 [0.0000, 0.0611] | 0.1361 | 0.8720 | 0.9680 | 0.8800 | 1.0000 [0.1260, 1.0000] | 1.0000 [0.0141, 1.0000] | 1.0000 [0.0014, 1.0000] |

*Note: The threshold is set at 1% or 5% FPR on development (OOF) or validation scores; the FPR it actually reaches on clean B4 pages is the FPR column. Precision at a base rate uses the clean-B4 FPR; the interval uses its Wilson bounds, so it is wide when only 59 clean pages are available.*
