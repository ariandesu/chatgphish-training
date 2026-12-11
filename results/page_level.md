# Set B Page-Level Metrics (RQ4-3)

Thresholds: FusionNN and LR-All use frozen OOF thresholds from results/main_table.json; DeBERTa uses validation thresholds (val_1pct/val_5pct).
Threshold names in table: '1pct' and '5pct' (neutral names for all models).

| model | view | threshold | FPR clean B4 [Wilson 95% CI] | FPR B4 with benign insertion | TPR B1 | TPR B2 | TPR B3 | precision@1:100 | precision@1:1000 | precision@1:10000 |
|-------|------|-----------|-------------------------------|-------------------------------|--------|--------|--------|---------------|------------------|-------------------|
| fusion_P4k1 | visible | 1pct | 0.0339 [0.0093, 0.1154] | 0.1518 | 0.7120 | 0.0240 | 0.5840 | 0.175 | 0.0206 | 0.0021 |
| fusion_P4k1 | visible | 5pct | 0.1186 [0.0587, 0.2252] | 0.2880 | 0.7920 | 0.1280 | 0.7520 | 0.0632 | 0.0066 | 0.0007 |
| fusion_P4k1 | alltext | 1pct | 0.0339 [0.0093, 0.1154] | 0.0576 | 0.4720 | 0.6960 | 0.2240 | 0.1233 | 0.0137 | 0.0014 |
| fusion_P4k1 | alltext | 5pct | 0.1525 [0.0824, 0.2652] | 0.1832 | 0.6960 | 0.8240 | 0.5120 | 0.0441 | 0.0045 | 0.0005 |
| lr_all | visible | 1pct | 0.0847 [0.0367, 0.1835] | 0.1099 | 0.6560 | 0.0880 | 0.4240 | 0.0725 | 0.0077 | 0.0008 |
| lr_all | visible | 5pct | 0.3051 [0.2025, 0.4315] | 0.3351 | 0.7840 | 0.3840 | 0.6560 | 0.0253 | 0.0026 | 0.0003 |
| lr_all | alltext | 1pct | 0.0847 [0.0367, 0.1835] | 0.0942 | 0.5600 | 0.6240 | 0.3360 | 0.0626 | 0.0066 | 0.0007 |
| lr_all | alltext | 5pct | 0.2881 [0.1884, 0.4138] | 0.3298 | 0.7280 | 0.8240 | 0.5840 | 0.0249 | 0.0025 | 0.0003 |
| deberta_v3_base_seed13 | visible | 1pct | 0.0000 [0.0000, 0.0611] | 0.0419 | 0.9040 | 0.0080 | 0.9840 | 1.0 | 1.0 | 1.0 |
| deberta_v3_base_seed13 | visible | 5pct | 0.0000 [0.0000, 0.0611] | 0.1728 | 0.9360 | 0.0320 | 1.0000 | 1.0 | 1.0 | 1.0 |
| deberta_v3_base_seed13 | alltext | 1pct | 0.0000 [0.0000, 0.0611] | 0.0314 | 0.8000 | 0.9280 | 0.6960 | 1.0 | 1.0 | 1.0 |
| deberta_v3_base_seed13 | alltext | 5pct | 0.0000 [0.0000, 0.0611] | 0.1361 | 0.8720 | 0.9680 | 0.8800 | 1.0 | 1.0 | 1.0 |

*Note: FusionNN and LR-All use frozen OOF thresholds; DeBERTa uses validation thresholds. Wilson 95% CI for FPR on clean B4 pages.*
