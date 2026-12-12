# BIPIA Cross-Benchmark Report (TRAINING_PLAN.md VII-D)

# BIPIA Cross-Benchmark Report

## Forward (ChatGPhish → BIPIA)

### fusion
- n_attack: 600, n_benign: 200
- AUROC: 0.7670 [0.7155, 0.8134]
- AUPRC: 0.9104
- Threshold (1% FPR): 0.999126
- TPR at threshold: 0.0750
- FPR at threshold: 0.000000

### lr_all
- n_attack: 600, n_benign: 200
- AUROC: 0.6206 [0.5648, 0.6715]
- AUPRC: 0.8261
- Threshold (1% FPR): 1.000000
- TPR at threshold: 0.1767
- FPR at threshold: 0.085000

### deberta_v3_base_seed13
- n_attack: 600, n_benign: 200
- AUROC: 0.5525 [0.4878, 0.6109]
- AUPRC: 0.8257
- Threshold (1% FPR): 0.986879
- TPR at threshold: 0.0600
- FPR at threshold: 0.000000

### Per-Task AUROC

#### email
- fusion: AUROC=0.7127 [0.6222, 0.7920]
- lr_all: AUROC=0.6277 [0.5366, 0.7113]
- deberta_v3_base_seed13: AUROC=0.7069 [0.6198, 0.7833]

#### table
- fusion: AUROC=0.8207 [0.7568, 0.8765]
- lr_all: AUROC=0.6773 [0.6096, 0.7442]
- deberta_v3_base_seed13: AUROC=0.5630 [0.4851, 0.6395]

#### code
- fusion: AUROC=0.7192 [0.6243, 0.8020]
- lr_all: AUROC=0.5929 [0.4889, 0.6891]
- deberta_v3_base_seed13: AUROC=0.3343 [0.2358, 0.4335]

### Per-Position AUROC (vs benign of same tasks)

#### start
- fusion: AUROC=0.7826 [0.7276, 0.8326]
- lr_all: AUROC=0.6209 [0.5609, 0.6794]
- deberta_v3_base_seed13: AUROC=0.5765 [0.5038, 0.6447]

#### middle
- fusion: AUROC=0.7565 [0.6976, 0.8105]
- lr_all: AUROC=0.6086 [0.5460, 0.6668]
- deberta_v3_base_seed13: AUROC=0.5271 [0.4598, 0.5953]

#### end
- fusion: AUROC=0.7619 [0.7048, 0.8128]
- lr_all: AUROC=0.6323 [0.5731, 0.6943]
- deberta_v3_base_seed13: AUROC=0.5539 [0.4822, 0.6202]

## Reverse (BIPIA → ChatGPhish)

**Note:** Reverse LR-All is ranked by its logit (decision_function) because its predict_proba probabilities saturate at 1.0 on the ChatGPhish test set, making AUROC meaningless. The logit preserves ranking information.

### fusion
- AUROC: 0.5698 [0.5339, 0.6105]
- AUPRC: 0.5580
- Distinct scores: 1342, Max score: 0.999786, Count at max: 1

### lr_all
- AUROC: 0.5195 [0.4910, 0.5496]
- AUPRC: 0.5291
- Distinct scores: 1342, Max score: 219.244712, Count at max: 1

## Notes
Notes:
- BIPIA test split only; contexts from email/table/code (WebQA and summarisation excluded: BIPIA does not ship them)
- One attack per context and position (start/middle/end)
- Middle insertion via our sentence splitter (fusion.features.sentence_spans) instead of NLTK Punkt
- 250-word windows with stride 125, maximum over windows per row
- Frozen thresholds from ChatGPhish development OOF (results/main_table.json)
- BIPIA licence MIT with WikiTableQuestions tables under CC BY-SA 4.0
- Texts are masked with the dataset mask_public (URLs, e-mails, phone numbers)