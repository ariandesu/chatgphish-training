# External test on BrowseSafe-Bench (amendment A16)

External test on the BrowseSafe-Bench test split with the frozen ChatGPhish models (fusion_P4k1 reported as fusion, abl_sem_only, abl_no_str, lr_all) and DeBERTa-v3 retrained with its phase-1 settings; nothing is trained, tuned or thresholded on BrowseSafe-Bench, and its train split is not used. Primary view alltext: run_embed.all_text(html), the same extraction as the Set B all-text view. Secondary view visible: the dataset's reader_text, loaded the way mask_public is loaded in bipia/indep_bank; content without HTML tags passes through unchanged. Both views are masked with mask_public, cut into 250-word windows with stride 125 (run_embed.page_windows), and a page scores the maximum over its windows; an empty extraction gives one empty window and empty extractions are counted. Thresholds are the frozen ChatGPhish 1% and 5% thresholds; no BrowseSafe threshold is chosen, and oracle numbers (TPR at 1% and 5% test FPR) are descriptive only. Bootstrap intervals are a stratified row bootstrap (B = report.B, seed report.SEED): rows are the unit because the file gives no page groups, so intervals may be too narrow. Labels are machine-generated. No text from the downloaded file is written into results/.

## (a) Metrics by view and model

3680 rows: 1824 attack ('yes') and 1856 benign ('no'); empty extractions: alltext 0, visible 3. AUROC intervals: 95% stratified row bootstrap, B = 2000, seed 13; rows are the resampling unit because the file gives no page groups, so intervals may be too narrow. Paired comparisons: fusion minus each other model, Holm per view.

Thresholds are the frozen ChatGPhish 1% and 5% thresholds; no threshold was chosen on BrowseSafe-Bench. Oracle TPR columns read each model's own BrowseSafe ROC curve at a common 1% or 5% test FPR and are descriptive only.

| View | Model | n | AUROC | 95% CI | AUPRC | TPR@1% | FPR@1% | Precision@1% | F1@1% | TPR@5% | FPR@5% | Precision@5% | F1@5% | Oracle TPR@1% FPR | Oracle TPR@5% FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltext | fusion | 3680 | 0.5569 | [0.5386, 0.5756] | 0.5292 | 0.3514 | 0.2856 | 0.5474 | 0.4280 | 0.7182 | 0.6390 | 0.5248 | 0.6065 | 0.0082 | 0.0444 |
| alltext | abl_sem_only | 3680 | 0.5761 | [0.5575, 0.5955] | 0.5546 | 0.3997 | 0.2936 | 0.5722 | 0.4706 | 0.7330 | 0.6342 | 0.5318 | 0.6164 | 0.0071 | 0.0921 |
| alltext | abl_no_str | 3680 | 0.6285 | [0.6111, 0.6459] | 0.6411 | 0.5417 | 0.3572 | 0.5984 | 0.5686 | 0.7982 | 0.6837 | 0.5343 | 0.6401 | 0.0554 | 0.1628 |
| alltext | lr_all | 3680 | 0.5960 | [0.5781, 0.6131] | 0.5715 | 0.8410 | 0.7640 | 0.5196 | 0.6424 | 0.9232 | 0.8712 | 0.5101 | 0.6572 | 0.0156 | 0.0778 |
| alltext | deberta_v3_base_seed13 | 3680 | 0.4951 | [0.4774, 0.5143] | 0.4832 | 0.6771 | 0.6735 | 0.4970 | 0.5732 | 0.8377 | 0.8206 | 0.5008 | 0.6269 | 0.0046 | 0.0376 |
| visible | fusion | 3680 | 0.5470 | [0.5284, 0.5654] | 0.5258 | 0.3487 | 0.2872 | 0.5441 | 0.4250 | 0.7045 | 0.6347 | 0.5217 | 0.5995 | 0.0099 | 0.0466 |
| visible | abl_sem_only | 3680 | 0.5657 | [0.5475, 0.5848] | 0.5502 | 0.3964 | 0.3001 | 0.5648 | 0.4659 | 0.7182 | 0.6369 | 0.5257 | 0.6070 | 0.0071 | 0.0592 |
| visible | abl_no_str | 3680 | 0.6083 | [0.5907, 0.6262] | 0.6291 | 0.5274 | 0.3658 | 0.5862 | 0.5553 | 0.7763 | 0.6907 | 0.5248 | 0.6263 | 0.0603 | 0.1584 |
| visible | lr_all | 3680 | 0.5777 | [0.5595, 0.5953] | 0.5564 | 0.8317 | 0.7694 | 0.5151 | 0.6362 | 0.9139 | 0.8755 | 0.5064 | 0.6517 | 0.0143 | 0.0714 |
| visible | deberta_v3_base_seed13 | 3680 | 0.4829 | [0.4650, 0.5021] | 0.4768 | 0.6645 | 0.6848 | 0.4881 | 0.5628 | 0.8180 | 0.8173 | 0.4958 | 0.6174 | 0.0040 | 0.0357 |

## (b) Paired AUROC differences (fusion minus each other model)

Paired stratified row bootstrap over the same rows; Holm adjustment per view (plus-one p-values). Rows are the resampling unit because the file gives no page groups, so intervals may be too narrow.

| View | Comparison | Delta AUROC | 95% CI | p (raw) | p (Holm) |
| --- | --- | --- | --- | --- | --- |
| alltext | fusion_minus_abl_sem_only | -0.0192 | [-0.0356, -0.0027] | 0.0220 | 0.0220 |
| alltext | fusion_minus_abl_no_str | -0.0716 | [-0.0861, -0.0567] | 0.0010 | 0.0040 |
| alltext | fusion_minus_lr_all | -0.0391 | [-0.0576, -0.0193] | 0.0010 | 0.0040 |
| alltext | fusion_minus_deberta_v3_base_seed13 | 0.0618 | [0.0396, 0.0832] | 0.0010 | 0.0040 |
| visible | fusion_minus_abl_sem_only | -0.0187 | [-0.0352, -0.0030] | 0.0130 | 0.0130 |
| visible | fusion_minus_abl_no_str | -0.0613 | [-0.0753, -0.0472] | 0.0010 | 0.0040 |
| visible | fusion_minus_lr_all | -0.0307 | [-0.0497, -0.0109] | 0.0010 | 0.0040 |
| visible | fusion_minus_deberta_v3_base_seed13 | 0.0641 | [0.0425, 0.0842] | 0.0010 | 0.0040 |

## (c) AUROC by page-length tercile (primary view alltext)

Rows split into terciles by n_words_alltext (stable rank order); AUROC per tercile for the primary view only.

| Tercile | Words | n | n attack | fusion | abl_sem_only | abl_no_str | lr_all | deberta_v3_base_seed13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (shortest) | 4-522 | 1227 | 613 | 0.5838 | 0.5850 | 0.6385 | 0.6020 | 0.5207 |
| 2 | 523-1400 | 1227 | 605 | 0.5818 | 0.5789 | 0.6383 | 0.6028 | 0.5035 |
| 3 (longest) | 1400-23169 | 1226 | 606 | 0.5122 | 0.5659 | 0.6081 | 0.5834 | 0.4689 |

## (e) Text our extraction does not read (post hoc)

This section was added after the main BrowseSafe result was seen. A row is counted here when a data-*, placeholder or value attribute in double quotes holds at least 8 whitespace-separated words: 367 of 1824 attack rows (0.2012, 20.1%) and 24 of 1856 benign rows (0.0129, 1.3%) have such an attribute. AUROC below is for the primary view (alltext) on the 3289 rows without such an attribute (1457 attack). No page text is written.

| Model | n | n attack | AUROC without unread attribute |
| --- | --- | --- | --- |
| fusion | 3289 | 1457 | 0.5760 |
| abl_sem_only | 3289 | 1457 | 0.5949 |
| abl_no_str | 3289 | 1457 | 0.6652 |
| lr_all | 3289 | 1457 | 0.6191 |
| deberta_v3_base_seed13 | 3289 | 1457 | 0.4987 |

## (f) Numbers as reported by the BrowseSafe paper

Beside ours, as reported by the BrowseSafe paper (arXiv 2511.20597v2), not rerun here:

| Source | F1 | Precision | Recall |
| --- | --- | --- | --- |
| BrowseSafe | 0.904 | 0.978 | 0.841 |
| PromptGuard-2 86M | 0.360 | n/a | 0.221 |
| GPT-5 Medium | 0.855 | n/a | 0.792 |

BrowseSafe was trained on that benchmark's own training split while ours were not.

Labels are machine-generated.
