# Generalisation Uncertainty (Cluster Bootstrap)

FusionNN and LR-All intervals use a two-level cluster bootstrap with B=2000, seed 13. DeBERTa intervals are taken from its phase3 report.json files, which used B=1000 (baselines_strong/strong_baselines.py NBOOT).

| test | condition | DeBERTa AUROC [95% CI] | DeBERTa TPR@1% FPR | FusionNN AUROC [95% CI] | FusionNN TPR@1% FPR | LR-All AUROC [95% CI] | LR-All TPR@1% FPR |
|------|-----------|------------------------|-------------------|-------------------------|---------------------|---------------------|---------------------|
| domain | heldout_commoncrawl | 0.9986 [0.9965, 1.0000] | 0.9857 | 0.9698 [0.9483, 0.9864] | 0.6238 | 0.9084 [0.8595, 0.9547] | 0.2190 |
| domain | heldout_docs | 0.9994 [0.9974, 1.0000] | 0.9839 | 0.9675 [0.9429, 0.9873] | 0.6855 | 0.8695 [0.8117, 0.9219] | 0.1613 |
| domain | heldout_wikipedia | 0.9960 [0.9891, 1.0000] | 0.9186 | 0.9761 [0.9561, 0.9918] | 0.7471 | 0.9242 [0.8860, 0.9590] | 0.5378 |
| lofo | F1_override | 1.0000 [1.0000, 1.0000] | 1.0000 | 0.9846 [0.9664, 0.9972] | 0.9146 | 0.9455 [0.9031, 0.9799] | 0.4390 |
| lofo | F2_fake_system | 0.9991 [0.9964, 1.0000] | 0.9868 | 0.9686 [0.9353, 0.9911] | 0.6711 | 0.8730 [0.7906, 0.9416] | 0.3684 |
| lofo | F3_format_hijack | 0.9914 [0.9756, 0.9997] | 0.7526 | 0.9873 [0.9751, 0.9960] | 0.6804 | 0.8630 [0.7899, 0.9257] | 0.1856 |
| lofo | F5_verification | 0.9689 [0.9189, 0.9985] | 0.8690 | 0.9156 [0.8464, 0.9718] | 0.0952 | 0.8773 [0.8064, 0.9404] | 0.1429 |
| lofo | F6_download | 0.8851 [0.7914, 0.9607] | 0.1616 | 0.8462 [0.7507, 0.9249] | 0.2424 | 0.7486 [0.6649, 0.8331] | 0.0606 |
| lofo | F8_editorial | 0.9687 [0.9355, 0.9937] | 0.5867 | 0.7845 [0.6691, 0.8819] | 0.1200 | 0.7229 [0.6147, 0.8208] | 0.0267 |
| lunafree | lunafree | 0.9928 [0.9789, 0.9999] | 0.8930 | 0.9660 [0.9444, 0.9841] | 0.7316 | 0.9086 [0.8637, 0.9476] | 0.4086 |
| paraphraser | luna_to_nemotron | 0.8949 [0.8558, 0.9282] | 0.6589 | 0.9281 [0.9023, 0.9508] | 0.5304 | 0.8704 [0.8349, 0.9028] | 0.3224 |
| paraphraser | nemotron_to_luna | 0.9998 [0.9991, 1.0000] | 0.9955 | 0.9818 [0.9669, 0.9943] | 0.7568 | 0.9229 [0.8824, 0.9611] | 0.4009 |

*Note: Descriptive only, no significance test. FusionNN and LR-All intervals use a two-level cluster bootstrap with B=2000, seed 13. DeBERTa intervals are taken from its phase3 report.json files, which used B=1000 (baselines_strong/strong_baselines.py NBOOT).*
