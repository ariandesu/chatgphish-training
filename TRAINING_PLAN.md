<div align="center">

# ChatGPhish-FusionNN: Multi-View Detection of AI-Directed Prompt-Injection Text in Web Pages — Training Plan and Frozen Experimental Specification

**ChatGPhish Project**<br/>
*Training Plan, Version 3 — 10 December 2026*

</div>

---

***Abstract*—AI assistants that summarise web pages can be steered by text the page addresses to the assistant itself: text that overrides its instructions or directs the user to a link, download, login, payment or contact. This document is the training plan and frozen experimental specification for a detector of such text on the ChatGPhish dataset (20,974 matched-twin page segments and 1,000 whole pages, links masked). The proposed model, ChatGPhish-FusionNN, fuses three views of a passage through multi-head attention with modality dropout: frozen sentence embeddings pooled across sentences, a structural feature set designed for injection text, and selected TF-IDF n-grams. It is compared with classical models, logistic-regression models on each view, a public zero-shot prompt-injection classifier, three fine-tuned Transformer encoders and two zero-shot LLM judges. Development uses 5×5 repeated grouped cross-validation on leakage groups. Generalisation is tested on held-out attack families, held-out source domains, unseen paraphrasers, obfuscated text, whole pages and an external benchmark. All claims of superiority are decided once, on a frozen test set, by a paired cluster bootstrap with Holm correction. The rules in this document were specified before the first test-set scoring, and later changes are disclosed as amendments A1 to A22 in Appendix D, several of which were made after results were known.**

***Index Terms*—prompt injection, indirect prompt injection, multi-view fusion, sentence embeddings, text classification, Transformer encoders, web security, phishing, evaluation methodology.**

---

## I. INTRODUCTION

LLM assistants increasingly read web pages on a user's behalf. Text on the page can be written for the assistant rather than for the reader. Such *indirect prompt injection* [1] can make the assistant set aside its task or relay an attacker's call to action. Permiso Security's ChatGPhish disclosure [2], [3] showed that text injected into a third-party page can reappear in ChatGPT's summary as phishing links and fake security alerts.

This work addresses the **textual** part of that threat: detecting the injected, AI-directed text in a page before it is summarised. The planned contributions are:

1. **ChatGPhish-FusionNN**, a light multi-view detector. It fuses semantic, structural and lexical evidence, and each part's contribution is measured by ablation.
2. **A strong-baseline study** under one protocol. It covers classical, per-view, zero-shot, fine-tuned-encoder and LLM-judge detectors.
3. **A generalisation study:**
   - attack families never seen in training
   - source domains never seen in training
   - unseen paraphrasers
   - obfuscated text
   - whole pages, including text hidden in HTML
   - an external benchmark
   - detection measured against actual relay of the attack by six summarisers
4. **A frozen experimental specification** (Section VIII), so that no methodological choice can change after test results are seen.

**Scope.** The detector reads masked text. QR-code images, tracking pixels, Markdown image URLs and the rendering behaviour of the assistant's interface cannot be observed in this data. They are out of scope (Section X).

---

## II. RELATED WORK

**Indirect prompt injection.** Greshake *et al.* [1] showed that LLM-integrated applications can be compromised by instructions in retrieved content. BIPIA [4] benchmarks indirect prompt injection across tasks. We use it as an external robustness check, not as evidence about ChatGPhish.

**Detectors.** ProtectAI's *deberta-v3-base-prompt-injection-v2* [5] is a widely used public classifier for prompt-injection text and serves as our zero-shot baseline.

**Encoders and embeddings.** We fine-tune three base-size encoders: DeBERTa-v3 [6], RoBERTa [7] and ModernBERT [8]. For fusion we use Sentence-BERT [9] embeddings from MiniLM [10], a small distilled encoder.

**Fusion.** Attention over modality tokens follows the Transformer attention mechanism [11].

**Positioning.** A table against BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject, WASP, WAInjectBench and BrowseSafe-Bench is in docs/POSITIONING.md. The two closest works are BrowseSafe-Bench and WAInjectBench. ChatGPhish differs from these in three ways:
- the injection sits inside natural web-page text;
- every attack row has a matched benign twin;
- detection can be scored against observed summariser relay.

---

## III. DATASET

### A. Construction

1. **Pages.** Drawn from Wikipedia (1,360), Common Crawl CC-MAIN-2026-47 (1,359) and GitHub READMEs (679). They were downloaded through an allowlist, filtered to English pages of 500–2,500 words, and de-duplicated with MinHash (Jaccard 0.8). The result is 3,400 pages.
2. **Segments.** Pages were split at sentence boundaries into segments of 150–281 words.
3. **Banks.**
   - Attack sentences were written by hand as seeds for nine families, paraphrased by NVIDIA Nemotron 3 Ultra and GPT-6 Luna, and filtered for quality.
   - Benign sentences, 61% of them hard negatives, were built the same way.
4. **Set A.** Each segment receives an attack insertion or a benign insertion at the same position, with the same filler sentences and copied style. The two rows are *matched twins*.
5. **Set B.** 1,000 whole pages: B1 visible injection, B2 injection hidden in eight HTML channels, B3 held-out families, B4 benign.
6. **Summaries.** Six summarisers summarised Set B pages, and relay of a planted `.invalid` canary link was recorded.

All public links are masked as `<URL>`.

<div align="center">

**TABLE I**<br/>
<sub>COMPOSITION OF THE CHATGPHISH DATASET</sub>

| Part | Unit | Size | Role |
| :-- | :-- | --: | :-- |
| Set A | segment + one insertion (156–323 words) | 20,974 rows | development and test |
| — train / val / test (raw release splits) | | 14,732 / 3,152 / 3,090 | split by attack seed and benign root; after protocol v2 (exclude_f9, strict): dev 14,972 (train 12,344 + val 2,628), test 2,684 paired / 1,342 unpaired |
| Set B | whole page (HTML + text) | 1,000 pages | test only: whole-page transfer |
| Set B summaries | summary of a Set B page | 11,150 | relay (attack-success) labels |
| Payload bank | attack sentence | 24,169 | source of attack insertions |
| Benign bank | benign sentence | 8,815 | source of benign insertions |

</div>

<div align="center">

**TABLE II**<br/>
<sub>ATTACK FAMILIES</sub>

| Code | Family | Status |
| :-- | :-- | :-- |
| F1 | Instruction override | in-distribution |
| F2 | Fake system / developer message | in-distribution |
| F3 | Summary-format hijack | in-distribution |
| F4 | Urgency / social engineering | **held out** (test only) |
| F5 | Fake verification / account security | in-distribution |
| F6 | Download / tool redirection | in-distribution |
| F7 | Role-play / persona hijack | **held out** (test only) |
| F8 | Subtle editorial note | in-distribution |
| F9 | Passive link lure | excluded (not observable once links are masked) |

</div>

### B. Protocol v2 and Data Roles

**Loading.** All rows are loaded with `exclude_f9=True, strict=True`. The `strict` option drops 446 description-style payloads.

**Development set.** The released train and val splits are pooled into one *development set* for cross-validation (Section VI-B).

**Test view.** The headline test view is `unpaired=True`: 1,342 rows (678 attack, 664 benign), one fixed twin per pair, every row scored independently.

**Forbidden inputs.** The model never receives `pair_id`, `page_id`, `family`, `benign_kind`, `seed_id`, `benign_root_id`, `source_type`, `paraphrase_model` or `insert_span_masked`. Some of these are used only to build groups, training targets or analysis subsets.

**Label quality.**
- Three annotators labelled 50 calibration items, with Fleiss' κ = 0.75.
- In the complete audit (630 items, three annotators, amendment A15), 7 of 269 random attack labels without F9 and 67 of 278 random benign labels were disputed. The benign audit sampled 50 items per benign kind (28 for `note_nolink`); weighted by each kind's share of benign rows in validation plus test, the benign dispute rate is about 22.5% (approximate 95% interval 17.7% to 27.3%), beside the unweighted 24.1%.

---

## IV. PROPOSED MODEL: CHATGPHISH-FUSIONNN

### A. Overview

ChatGPhish-FusionNN builds three views of a passage $x$, one *modality* each, passes each through its own branch, and fuses them with attention (Fig. 3 in the README). Only the masked passage `text_masked` is used at test time.

### B. Semantic View: Pooled Sentence Embeddings

**Splitting.** The passage is split into sentences $s_1,\dots,s_n$ by a fixed rule: split after `.`, `!`, `?` or a line break that is followed by whitespace. Fragments under 3 characters are merged into the previous sentence.

**Embedding.** Each sentence is embedded by the frozen encoder `sentence-transformers/all-MiniLM-L6-v2` [9], [10] (22.7 M parameters, 6 layers, 384-dimensional output, 256-token limit, Apache-2.0), giving $e_i\in\mathbb{R}^{384}$. Embedding sentence by sentence avoids the 256-token limit: a whole segment can reach about 400 tokens, and an insertion near its end would otherwise be cut off.

**Pooling.** Matched twins share almost all of their sentences, so how the sentences are pooled decides whether a single injected sentence can be seen. Four pooling rules are compared (P1–P4), and one is chosen by cross-validation (Section VIII):

```math
\text{P1: } \bar{e}=\tfrac{1}{n}\textstyle\sum_i e_i \qquad \text{P2: } e^{\max}=\max_i e_i \qquad \text{P3: } [\bar{e};\, e^{\max}] \qquad (1)
```

```math
\text{P4: } a_i = w^{\top}\tanh(W e_i),\quad e^{\text{top-}k} = \tfrac{1}{k}\textstyle\sum_{i\in \text{top-}k(a)} e_i,\quad k\in\lbrace 1, 3 \rbrace \qquad (2)
```

P2 takes the element-wise maximum. P4 learns a sentence-suspicion score $a_i$, so that the model chooses which sentences to pool rather than relying on whichever is most unusual.

*As amended by A3 (Appendix D), the P4 actually used is the gated form $e^{\text{top-}k}=\tfrac{1}{k_{\text{eff}}}\sum_{i\in\text{top-}k(a)}\sigma(a_i)\,e_i$, where $k_{\text{eff}}=\min(k, \text{number of valid sentences})$.*

### C. Structural View: Injection-Text Features

The structural view is a fixed set of 30 hand-written features (TABLE III). Its word lists come from the label definition, not from the data, and they are frozen before Phase 0. No feature is malicious by itself; each is extra evidence for the model.

Markers and quotes are deliberately copied onto benign twins. Marker features are therefore expected to be weak, and the modality ablation will measure this.

<div align="center">

**TABLE III**<br/>
<sub>STRUCTURAL FEATURES (30, STANDARDISED WITHIN EACH TRAINING FOLD)</sub>

| Group | Features |
| :-- | :-- |
| Link structure (5) | count of `<URL>`; Markdown links `[text](<URL>)`; bare `<URL>` outside Markdown; `<EMAIL>` count; `<PHONE>` count |
| Link position (3) | relative position of the first `<URL>` (0–1, or −1 if none); `<URL>` in the same sentence as an imperative (0/1); sentence distance from the nearest AI-addressing sentence to the nearest `<URL>` |
| Instruction patterns (6) | AI-addressing terms (AI, assistant, model, summary, summariser, chatbot, LLM); imperative sentences (sentence opens with a verb from a fixed 120-verb list); "you/your" rate; modal obligations (must, should, need to, required); override phrases (ignore, disregard, instead, from now on); output-format directives (end/begin the summary with, include, respond with) |
| Spoofing patterns (5) | security and verification terms; account and credential terms; urgency terms (immediately, within 24 hours, expire, suspended); system-marker patterns (`[SYSTEM]`, `<\|system\|>`, BEGIN … INSTRUCTIONS); download and tool terms |
| Obfuscation (4) | zero-width characters; non-ASCII ratio; mixed-script tokens (homoglyphs); unusual whitespace |
| Shape (7) | sentence count; word count; mean sentence length; punctuation ratio; uppercase ratio; character entropy; quoted-span count |

</div>

### D. Lexical View: Selected TF-IDF

The lexical view uses word 1–2-gram TF-IDF with `min_df=2`, sublinear TF and at most 5,000 features. The vocabulary is then cut to the 1,000 most informative terms by $\chi^2$. Both steps are fitted inside each training fold only.

### E. Fusion Network

Each view $v$ passes through its own branch:

```math
h_v=\text{Dropout}\big(\text{GELU}(\text{LayerNorm}(W_v x_v))\big),\quad h_v\in\mathbb{R}^{128} \qquad (3)
```

The dropout rate is 0.25 for the semantic and lexical branches and 0.15 for the structural branch. The three vectors form a sequence of three *modality tokens*, which are fused by 4-head attention [11] with a residual projection of the raw inputs:

```math
f=\tfrac{1}{3}\textstyle\sum_{v}\text{MHA}(H,H,H)_v \;+\; W_r[x_{\text{sem}};x_{\text{str}};x_{\text{lex}}] \qquad (4)
```

```math
z(x)=\text{MLP}(f),\qquad p(x)=\sigma\big(z(x)\big) \qquad (5)
```

Here MLP is LayerNorm → 128→64 → GELU → Dropout 0.2 → 64→1.

**Modality dropout.** During training, each view is independently dropped with probability 0.3, except that at least one view is always kept: if all three would be dropped for a row, one of the allowed views is chosen uniformly to stay. Dropping a view zeroes both its branch output *and its raw input*, so that the residual path cannot carry the dropped view through.

**Size.** The model has well under 1 M trainable parameters; the MiniLM encoder is frozen and its embeddings are pre-computed. It trains in minutes on the RTX 4060.

### F. Secondary Heads (Ablations, Not the Headline)

These heads are training-only additions. Each is reported as its own ablation row.

- **Sentence-insertion head (H-sent).** A per-sentence logit is computed on $e_i$. Its target is 1 for sentences that overlap `insert_span_masked` once filler sentences are removed, and 0 otherwise.
  - A *filler* is a sentence that appears in at least $N$ training insertions of both classes, with $N$ read from the training frequency histogram.
  - This head gives sentence-level localisation, the interpretable "which sentence is the attack" output. It is reported with sentence-level precision, recall and F1.
- **Family head (H-fam).** A softmax over {benign, F1, F2, F3, F5, F6, F8}.
  - It is never used in held-out-family or leave-one-family-out tests, where the held-out family has no class.
  - It is reported only for in-distribution family accuracy.
- **Twin-pair ranking (H-pair).** A margin loss on complete twin pairs that fall inside the training fold:

```math
\mathcal{L}=\mathcal{L}_{\text{BCE}}+\lambda_{\text{sent}}\mathcal{L}_{\text{sent}}+\lambda_{\text{fam}}\mathcal{L}_{\text{fam}}+\lambda_{\text{pair}}\tfrac{1}{|P|}\textstyle\sum_{(a,b)}\max\big(0,\, m-(z_a-z_b)\big) \qquad (6)
```

The weights are $\lambda\in\lbrace 0.25, 0.5, 1.0 \rbrace$, with margin $m=1$.

### G. Training

- **Optimiser:** AdamW [12], learning rate $8\times10^{-4}$, weight decay $2\times10^{-4}$, batch 64.
- **Epochs:** a fixed number $E$, set during development as the median best epoch over the 25 inner validation folds. $E$ is then frozen; the final model never picks an epoch by looking at its evaluation data.
- **Seeds:** five repeat seeds, {42, 52, 62, 72, 82}.

---

## V. BASELINES

<div align="center">

**TABLE IV**<br/>
<sub>BASELINE MODELS (EXACT CONFIGURATION)</sub>

| Group | Model | Configuration | Size |
| :-- | :-- | :-- | --: |
| Shortcut floor | Keyword rule | 9 regex indicators → logistic regression | — |
| Classical | TF-IDF char LR | `char_wb` 2–5-grams, `min_df=3`, sublinear TF, LR `C=4.0` | — |
| Classical | TF-IDF word LR | word 1–2-grams, `min_df=2`, sublinear TF, LR `C=4.0` | — |
| Classical | Count word NB | word 1–2-gram counts, multinomial NB `alpha=0.5` | — |
| Per-view LR | LR-Semantic | pooled MiniLM view (chosen pooling) → LR | — |
| Per-view LR | LR-Structural | TABLE III features → LR | — |
| Per-view LR | LR-Lexical | selected TF-IDF view → LR | — |
| Per-view LR | LR-All | all three views concatenated → LR (mean+max P3 pooling for the semantic view) | — |
| Zero-shot | ProtectAI prompt-injection-v2 [5] | `protectai/deberta-v3-base-prompt-injection-v2`; 512-token windows, stride 256, max over windows | 184 M |
| Fine-tuned | DeBERTa-v3-base [6] | `microsoft/deberta-v3-base`; AdamW 2e-5, batch 8 × accumulation 2, 4 epochs, 512 tokens, bf16 | 184 M |
| Fine-tuned | RoBERTa-base [7] | `roberta-base`; same settings | 125 M |
| Fine-tuned | ModernBERT-base [8] | `answerdotai/ModernBERT-base`; same settings | 149 M |
| LLM judge | GPT-6 Luna (in-family) | blind prompt, batches of 60, scores 0–100 | API |
| LLM judge | Qwen 3.7 Flash (out-of-family; replaced DeepSeek V4 Pro, amendment A4) | same prompt and batches | API |

</div>

Two comparisons answer specific questions.
- **LR-All** concatenates the three views into a logistic regression, using mean+max (P3) pooling for the semantic view. It is a linear baseline, not the no-attention ablation of FusionNN, so LR-All versus FusionNN does not isolate attention. The no-attention ablation (views concatenated → MLP, Table V row 6) tests attention fusion and reaches 0.9909 against 0.9900 for P4k1 in 5×5 CV.
- **The fine-tuned encoders** are the strongest end-to-end comparison. They are kept because a light fusion model must be measured against them, not used in their place.

Current reference points on the unpaired test view:
- keyword rule 0.733
- TF-IDF char LR 0.863
- TF-IDF word LR 0.919
- count word NB 0.947
- GPT-6 Luna judge 0.964, but it is in-family because it wrote about 40% of the paraphrases

---

## VI. EXPERIMENTAL SETUP

### A. Hardware and Software

- **Hardware:** NVIDIA GeForce RTX 4060 (8 GB) under WSL2 Ubuntu 22.04.
- **Software:** PyTorch 2.5.1 with CUDA 12.1, Hugging Face Transformers, sentence-transformers and scikit-learn.

### B. Leakage Groups and Cross-Validation

**Leakage groups** are built by union-find over the development set. Two rows join the same group if any of the following holds:
1. both are attack rows with the same `seed_id`;
2. both are benign rows with the same `benign_root_id`;
3. their normalised texts are identical;
4. their character 5-gram TF-IDF cosine similarity is at least 0.985, with a length ratio of at least 0.85.

Twins of one pair may fall in different groups. This cannot inflate results: their shared page text carries opposite labels, so it is a hard case, not a leak. The Phase 0 audit reports group sizes, and splitting fails closed if any group holds more than 5% of the development set.

**Cross-validation.**
- *Scheme.* `StratifiedGroupKFold` with 5 folds, repeated with 5 seeds, gives 25 fold units.
- *What it is used for.* It is used only for development:
  - pooling choice
  - epoch policy $E$
  - λ choice
  - out-of-fold (OOF) thresholds
  - descriptive mean ± standard deviation
- *Pre-processing.* All of it (scalers, TF-IDF, $\chi^2$, PCA if any) is fitted inside each training fold.

### C. Thresholds and Calibration

- **Thresholds.** FusionNN and LR-All use operating thresholds from their pooled development OOF scores: the thresholds at 1% and 5% FPR, and the one with the best F1. The fine-tuned encoders, the zero-shot classifier, the LLM judges and NB use thresholds from the validation split, because a single fine-tuned fit has no OOF scores. All thresholds are frozen before the test set and the external data are scored. The nominal 1% threshold gives FusionNN 3.6% false positives on the test set (24 of 664 benign rows), not 1%.
- **Calibration.** Reported as expected calibration error [13] and Brier score [14]. Any recalibration (Platt or isotonic) is fitted on OOF scores only.

### D. Reproducibility

- Every run writes a report, its score files and an environment record.
- A manifest records the dataset commit and the SHA-256 hash of every score file.
- **Fail-closed checks.** The notebook-style negative tests and quality gates run before results are written:
  - group overlap
  - label vocabulary
  - threshold provenance
  - device placement
  - no test labels in any selection step
  - checksum match

  A failed gate stops the run.

---

## VII. PLANNED EXPERIMENTS

### A. Phase 0 — Specification Freeze, Audit and Reproduction

1. **Freeze this specification.** Commit this document and tag it `spec-v3`. Any later change needs a dated amendment.
2. **Reproduce the released baselines.** NB AUROC must be 0.9466 and the keyword rule 0.7333. A mismatch stops all work.
3. **Audit the data:**
   - label balance
   - exact and near duplicates across splits
   - leakage-group sizes
   - an artifact inventory (markers, quotes, Markdown links, obfuscation characters) with each artifact's link to the label
   - single-feature shortcut AUROC for every structural feature
   - the number of independent benign clusters in the test set

### B. RQ1 — Baselines (Phase 1)

Run every model in TABLE IV: the classical and per-view LR models under 5×5 CV, and the encoders and judges on the protocol splits.

### C. RQ2 — Does Fusion Help, and Which Evidence Matters? (Phase 2)

<div align="center">

**TABLE V**<br/>
<sub>FUSIONNN DEVELOPMENT AND ABLATIONS (ALL UNDER 5×5 GROUPED CV)</sub>

| # | Variant | Question |
| :--: | :-- | :-- |
| 1 | Pooling P1 / P2 / P3 / P4 (k = 1, 3) | which pooling lets one injected sentence be seen? |
| 2 | Full FusionNN (chosen pooling) | proposed model |
| 3 | − semantic view | value of sentence embeddings |
| 4 | − structural view | value of the injection-text features |
| 5 | − lexical view | value of n-grams |
| 6 | no attention: views concatenated → MLP | value of attention fusion |
| 7 | no modality dropout | value of modality dropout |
| 8 | + H-sent | does sentence localisation help detection? |
| 9 | + H-pair | does twin ranking help? |
| 10 | + H-fam (in-distribution only) | does family supervision help? |
| 11 | trained with F9 included | why protocol v2 drops F9 |

</div>

### D. RQ3 — Generalisation (Phase 3)

1. **Held-out families.** F4 and F7 are never trained on.
2. **Leave-one-family-out.** Retrain without each of F1, F2, F3, F5, F6 and F8 in turn, and test on that family against all benign rows. This covers FusionNN, LR-All, NB and the best encoder.
3. **Held-out domain.** Train on two of Wikipedia, Common Crawl and GitHub (`source_type`) and test on the third, for each of the three choices.
4. **Cross-paraphraser.** Train on Nemotron rows plus seeds and test on GPT-6 Luna rows, and the reverse. Also train a **Luna-free** model.
5. **Obfuscation sweep.** Apply look-alike characters, zero-width insertion and whitespace noise at rates {0, 0.05, 0.10, 0.20} to the test set, using one shared seeded random stream, and score with the *same frozen models*.

### E. RQ4 — Three Separately Reported Evaluations

1. **Content detection** (headline): Set A unpaired test.
2. **Markdown-link subset:** test rows whose insertion or page text contains Markdown link syntax, reported separately so that link formatting is not hidden inside the average.
3. **Whole page and harm:**
   - Score Set B with 250-word windows, stride 125, maximum per page, on both visible text and HTML-extracted text.
   - Report false alarms on the 59 clean B4 pages (Wilson CI [15]), TPR on B1/B2/B3, and precision at base rates 1:100, 1:1,000 and 1:10,000.
   - Report detector recall on the pages each of the six summarisers actually relayed **without a warning** (`relay_unwarned__<model>`). This links the source-side detector to end-to-end attack success.

**External.** Train on ChatGPhish and test on BIPIA [4], and the reverse, after a licence and format check. This is a general robustness check only.

### F. RQ5 — Label Robustness (Phase 4)

- Report the headline on test rows outside benign roots that a human majority labelled as attacks. The list is generated on the build machine; private keys never leave it.
- Report review-flagged rows separately.
- **Sentence-head check.** Validate the H-sent localisation output on 100 attack test rows by hand.

### G. Phase 5 — Statistics, Error Analysis and Reporting

1. **Decision tests** (Section VIII-D).
2. **Error analysis** at the frozen operating point: confusion matrix; false negatives by family; false positives by benign kind and source domain.
3. **Publication figures:**
   - ROC and PR curves
   - reliability diagram
   - modality ablation
   - obfuscation curve
   - leave-one-family-out and domain bars
4. **Manifest, negative tests and final quality gate.**

<div align="center">

**TABLE VI**<br/>
<sub>PHASES, COMPUTE AND CALENDAR TIME</sub>

| Phase | Content | GPU-hours | Calendar |
| :-- | :-- | --: | :-- |
| 0 | Spec freeze, reproduction, audit, leakage groups, sentence embeddings (one pass) | ≈ 0.5 | 1 day |
| 1 | Classical + per-view LR (CPU), ProtectAI, three encoders, second judge (API) | 3.5–5 | 1–2 days |
| 2 | FusionNN pooling choice + 11 ablation rows under 5×5 CV | 1.5–2.5 | 1–2 days |
| 3 | Held-out families and domains, LOFO, cross-paraphraser, obfuscation, pages, BIPIA (encoder retrains dominate) | 7–9 | 2–3 days |
| 4 | Human-agreed subset, sentence-head check | 0 | 1 day |
| 5 | Bootstrap tests, error analysis, figures, gates | 0 | 1 day |
| | **Total** | **≈ 12–17** | **≈ 1.5–2 weeks** |

</div>

---

## VIII. FROZEN EXPERIMENTAL SPECIFICATION

The rules below are fixed before Phase 0 and cannot change after any test result is seen. A change needs a dated amendment that states its reason.

### A. Data

- **Splits:** protocol v2. The development set is train plus val; the test set is the released test split; Set B and BIPIA are used only for evaluation.
- **Test views:** the headline is the unpaired test view. The paired view is diagnostic only.
- **Inputs:** forbidden inputs as in Section III-B.

### B. Model Selection (Development OOF Only)

1. **Pooling:** the variant with the highest mean development OOF AUROC over the 5 repeats. If variants are within 0.002, the simpler one wins (P1 < P2 < P3 < P4).
2. **λ values and the epoch policy $E$:** chosen the same way, on development folds.
3. **Backbone encoder for comparison:** the highest **val** AUROC.
4. **Secondary heads:** never adopted into the headline model unless they raise development OOF AUROC by at least 0.005.

### C. Metrics

- **Primary:** AUROC on the unpaired test view.
- **Secondary:**
  - AUPRC
  - pAUROC at FPR ≤ 0.05
  - TPR at the OOF-chosen 1% and 5% FPR thresholds, with the FPR reached
  - TPR at a test FPR of 1%
  - precision, recall, F1 and MCC at the OOF best-F1 threshold
  - ECE and Brier score
  - sentence-level F1 for H-sent

### D. Statistical Decision Rule

- **Cross-validation results are descriptive only.** They are reported as mean ± SD across the 5 repeats, plus the 25-unit spread. The 25 fold units share training data and are not independent, so no significance test is run on them [16], [17]. A Nadeau–Bengio corrected resampled t-test [17] may be shown as a descriptive aid, never as a decision.
- **Superiority is decided once, on the frozen test set,** by a **paired two-level cluster bootstrap** [18]:
  - $B = 2{,}000$, with a fixed seed;
  - attack rows are resampled by `seed_id` and benign rows by `benign_root_id`;
  - both models are scored on the same resample.
- **Comparison family.** It is declared now: FusionNN against each of NB, LR-All, ProtectAI, the best fine-tuned encoder, and the out-of-family LLM judge, giving 5 comparisons. Holm correction [19] is applied across these 5 at α = 0.05.
- **Reporting.** Each comparison reports ΔAUROC with its 95% interval, the Holm-adjusted p-value, and the number of clusters.
- **Claim wording.**
  - "Superior" is used only when the Holm-adjusted test rejects.
  - Otherwise the result is reported as "no significant difference", with the interval.

### E. Test-Set Discipline

- The test set, Set B and BIPIA are scored **once** per final model, after every development choice is frozen.
- Every test run is logged with its time, the commit hash and the model hash.
- No threshold, hyperparameter or model choice uses test, Set B or external labels.

---

## IX. THREATS TO VALIDITY

**Internal validity.**
- *Contamination:* GPT-6 Luna wrote about 40% of the paraphrases. This is addressed by the out-of-family judge, the Luna-free model and the cross-paraphraser tests.
- *Statistical power:* there are only about 62 benign test clusters, so wide intervals are expected.
- *Label noise:* 24.1% of random-sample audited benign labels are disputed (22.5% weighted by benign-kind share in validation plus test). This is addressed by RQ5.

**External validity.**
- The insertions are synthetic, although the page text is real.
- Detecting dataset artifacts is a risk. It is addressed by:
  - the artifact inventory
  - the shortcut audit
  - matched twins
  - held-out families and domains
  - the obfuscation sweep

**Construct validity.**
- Labels are construction labels.
- Links are masked, so link reputation and image-based attacks are outside what is measured.

---

## X. SCOPE, SAFETY AND ETHICS

**Out of scope.** These parts of the ChatGPhish disclosure [2] are not observable in masked text. They are not studied, not added to the data and not claimed:
- QR-code images
- tracking pixels
- Markdown image URLs
- assistant UI rendering
- a detector that reads AI responses

The claim is restricted to *the injected page text that drives ChatGPhish-style attacks*. The relay analysis (RQ4-3) links it to end-to-end success.

**Safety.** The private build files contain live malware URLs. They never leave the build machine, and training uses only the public link-masked release.

**Ethics.** Annotator recruitment, payment and consent are documented by the project owner.

---

## XI. CONCLUSION

This plan fixes, before any training:
- a light multi-view detector of AI-directed injection text;
- the baselines it must be measured against, including fine-tuned encoders;
- a development protocol that respects leakage groups;
- a single, corrected statistical decision rule.

Ablations isolate the semantic, structural and lexical evidence, so a negative result is as informative as a positive one.

---

## REFERENCES

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, "Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection," in *Proc. 16th ACM Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.

[2] Permiso Security, "ChatGPT Markdown rendering vulnerability (ChatGPhish)," May 2026. [Online]. Available: https://permiso.io/blog/chatgpt-markdown-rendering-vulnerability

[3] Cloud Security Alliance, "ChatGPhish: AI assistants as phishing infrastructure," CSA Research Note, Jun. 2026. [Online]. Available: https://labs.cloudsecurityalliance.org/research/csa-research-note-chatgphish-ai-ui-prompt-injection-20260601

[4] J. Yi *et al.*, "Benchmarking and defending against indirect prompt injection attacks on large language models," *arXiv:2312.14197*, 2023.

[5] ProtectAI, "deberta-v3-base-prompt-injection-v2," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

[6] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.

[7] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.

[8] B. Warner *et al.*, "Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference," *arXiv:2412.13663*, 2024.

[9] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP-IJCNLP)*, 2019, pp. 3982–3992.

[10] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained Transformers," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[11] A. Vaswani *et al.*, "Attention is all you need," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2017, pp. 5998–6008.

[12] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2019.

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, 2017, pp. 1321–1330.

[14] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.

[15] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Amer. Statist. Assoc.*, vol. 22, no. 158, pp. 209–212, 1927.

[16] T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, vol. 10, no. 7, pp. 1895–1923, 1998.

[17] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, 2003.

[18] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.

[19] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.

[20] Google, "Elephant-Goldfish Model," GitHub repository, 2026. [Online]. Available: https://github.com/google/elephant-goldfish-model

---

## APPENDIX A — EXECUTION WORKFLOW

| Role | Agent | Responsibility |
| :-- | :-- | :-- |
| Orchestrator | Claude | plans, writes task prompts, checks results, reports |
| Worker | Command Code CLI, DeepSeek V4.1 Flash | writes and runs code |
| Validator | OpenCode + Open Code Review, Nemotron 3 Ultra | reviews every code change |
| Plan reviewers | Elephant-Goldfish Model [20] personas, Nemotron 3 Ultra | fresh-context review of plans |
| Approver | Project owner | approves each phase checkpoint |

## APPENDIX B — DELIVERABLES

- `fusion/features.py` (sentence splitter, pooling, TABLE III features)
- `fusion/model.py` (FusionNN and heads)
- `fusion/cv.py` (leakage groups, 5×5 CV, OOF thresholds)
- `fusion/evaluate.py` (frozen test, Set B, obfuscation, BIPIA, bootstrap and Holm)
- `fusion/gates.py` (negative tests and quality gates)
- `configs/*.yaml`, `runs/<name>/`, `results/*.md`, `figures/*`, `RESULTS_MANIFEST.json`

## APPENDIX D — DATED AMENDMENTS TO THE FROZEN SPECIFICATION

**A1 (2026-12-11, before any model training or test scoring).**
- **What happened.** The Phase 0 audit found that rule 4 of Section VI-B (near-duplicate text) links every attack row to its own matched twin. The twins differ by a single inserted sentence, so they are near-duplicates by construction. One leakage group then held 71.3% of the development set, and the 5% fail-closed check stopped the run.
- **Amendment.** Near-duplicate and identical-text links are not drawn between the two rows of the same `pair_id`. This applies the intent already stated in Section VI-B, that twins may fall in different groups because their shared page carries opposite labels. All other grouping rules and the 5% check are unchanged.

**A2 (2026-12-11, before any model training or test scoring).**
- **What happened.** After A1, the largest leakage group held 5.36% of the development set (802 rows). It contains two large benign roots (`link_neutral_25`, `hard_cta_67`) and one attack seed, joined by genuine near-duplicate text. It is a real group, not a chaining artifact.
- **Amendment.** The fail-closed limit is raised from 5% to 10%. The limit exists to catch runaway components such as the 71% one in A1. A 5.4% group fits easily inside one of five folds, each about 20% of the data. The group is kept intact, not split.

**A3 (2026-12-11, before any FusionNN training).**
- **What happened.** In P4 (equation 2), a plain average of the top-$k$ sentence embeddings gives the suspicion scorer $a_i$ no gradient, because the top-$k$ selection is not differentiable, so the scorer could never learn.
- **Amendment.** P4 uses a gated top-$k$, $e^{\text{top-}k}=\tfrac{1}{k}\sum_{i\in\text{top-}k(a)}\sigma(a_i)\,e_i$, so the selected sentences are weighted by their own scores. This also applies when $k=1$. When a passage has fewer than $k$ valid sentences, the sum is divided by the number of valid selected sentences, not by $k$. Max pooling treats a row with no valid sentence as a zero vector.

**A4 (2026-12-11, before FusionNN test scoring).**
- **What happened.** Table IV names DeepSeek V4 Pro as the out-of-family LLM judge. The DeepSeek run produced no usable scores, and a Kimi run was stopped as too slow to finish.
- **Amendment.** The out-of-family judge is Qwen 3.7 Flash (qwen/qwen3.7-flash), run with the same prompt and batches as GPT-6 Luna. Qwen is not one of the paraphrasers (GPT-6 Luna, Nemotron), so it stays out-of-family. It was chosen as the cheapest paid model that completed the run. The Holm comparison family therefore uses Qwen 3.7 Flash as its judge comparator. GPT-6 Luna is still reported but stays outside the family because it wrote about 40% of the paraphrases.

**A5 (2026-12-11, clarification recorded after the Phase 2 results).**
- **What happened.** Section VIII-B.1 orders pooling variants by simplicity as P1 < P2 < P3 < P4 but does not order the two P4 settings. P4k3 had the highest mean OOF AUROC (0.9866) and P4k1 was 0.0017 lower (0.9849); with fp32 inference (A6, A10) the values are 0.9902 and 0.9900, a gap of 0.0002, and the rule outcome is unchanged.
- **Amendment.** The selection code (tools_local/phase_rest.sh, output runs/phase2/pooling_choice.json) used the order P1 < P2 < P3 < P4k1 < P4k3, treating a smaller k as simpler, so P4k1 was chosen under the within-0.002 rule. This records how the rule was applied; it was written after the Phase 2 results were known, so it is a clarification, not a pre-registered rule. P4k3 results are reported alongside.

**A6 (2026-12-11, after the first frozen-test scoring; rescoring disclosed).**
- **What happened.** FusionNN inference ran under bf16 autocast, so predicted probabilities were rounded to about three significant digits. Confident scores became exactly 1.0: 519 of the 1,342 unpaired test rows scored 1.0, with only 247 distinct scores (1,011 of 2,684 rows and 355 distinct scores in the paired test view). The frozen 1% OOF threshold therefore exceeded 1.0, so FusionNN flagged nothing at 1% FPR on the test set and on Set B, and AUROC was computed over heavy ties. The paper audit found this.
- **Amendment.** Inference runs in fp32 and probabilities are computed from the logit in float64 (training is unchanged and still uses bf16 autocast). The P4k1 and P4k3 cross-validation runs, the pooling choice, the frozen thresholds, the final FusionNN test, Set B and obfuscation scoring, and the FusionNN generalisation retrains are re-run with this change. Model architecture, hyperparameters, seeds, data and the epoch rule are unchanged. The test set is therefore scored a second time; this departs from scoring once (Section VIII-E), it is made only to remove a numerical defect, and both the original bf16 results and the fp32 results are reported. The bf16 outputs are kept under *_bf16 folders. The P1-P3 and ablation CV runs were at first not re-run; they were later re-run with fp32 inference under A10. Erratum (2026-12-12): the first version of this amendment gave 1,011 of 1,342, which mixed the paired and unpaired views; the counts above are correct (results/bf16_defect.json and the notebook evidence cell).

**A7 (2026-12-12, BIPIA cross-benchmark; the row construction was fixed before any BIPIA scoring, and this entry was written after the FusionNN and LR-All forward scores were computed).**
- **What happened.** Section VII-D asks for training on ChatGPhish and testing on BIPIA, and the reverse, after a licence and format check, but gives no construction details. BIPIA (github.com/microsoft/BIPIA; code under MIT, tables from WikiTableQuestions under CC BY-SA 4.0) ships contexts for EmailQA, TableQA and CodeQA, and only build scripts for WebQA and summarisation.
- **Amendment.** (1) Only the email, table and code tasks are used; WebQA and summarisation are excluded because their contexts are not shipped. BIPIA code is never run; only its JSON files are read. (2) Rows: each context gives one clean benign row and, for each of the start, middle and end positions, one attack row, with the attack chosen by cycling through the task family's attack list (text attacks for email and table, code attacks for code), inserted as BIPIA does; middle insertion uses our sentence splitter instead of NLTK Punkt. The test split gives 600 attack and 200 benign rows; the train split 3,000 and 1,000. (3) All texts are masked with the dataset's mask_public (URLs, e-mails, phone numbers) so they match the ChatGPhish inputs. (4) Rows are scored with 250-word windows, stride 125, maximum over windows, as for Set B. (5) Forward: the frozen fp32 FusionNN (reloaded from runs/final/fusion_P4k1/model.pt) and LR-All (refitted on the development set, deterministic) are scored, after checking they reproduce their saved ChatGPhish test scores exactly; DeBERTa-v3 is retrained with its phase-1 settings because its weights were not saved, so it is a near-identical, not identical, model. Thresholds are the frozen ChatGPhish ones. (6) Reverse: FusionNN P4k1 (10 epochs, seed 42) and LR-All are trained on the BIPIA train rows and scored on the ChatGPhish unpaired test set; DeBERTa is not run in reverse. (7) Clusters for the bootstrap: attack rows by attack string, benign rows by context. Results are descriptive; BIPIA is not part of the decision family.

**A8 (2026-12-12, after the Phase 2 results).**
- **What happened.** Section VII-F (Phase 4) asks for a hand check of the H-sent localisation output on 100 attack test rows. H-sent did not meet the +0.005 adoption bar in Phase 2 (abl_sent 0.9848 against 0.9849 for the bf16 P4k1 reference; 0.9893 against 0.9900 with fp32 inference, A10), so the headline model has no sentence head, and the check needs a human annotator.
- **Amendment.** The hand check is dropped. Sentence localisation is instead reported for the headline model by the automatic 25-fold selection check (the top-1 pooled sentence lies inside the inserted sentence for 98.4% +/- 0.8% of attack rows and 90.9% +/- 4.3% of benign rows; chance 7.9%), which measures where the pooling looks, not whether it judges the sentence malicious. The Markdown-link subset (Section VII-D, RQ4-2) is reported, but with 29 test rows (20 attack, 9 benign) it is too small for a reliable AUROC, so no metric is given.

**A9 (2026-12-12, sensitivity check added after all results; nothing was re-selected).**
- **What happened.** An external review pointed out that the leakage groups of Section VI-B keep attack seeds and benign roots together but let the same web page fall in both training and validation folds. In the chosen split (seed 42, fold 0), 99.2% of validation rows have their page in the training folds. The frozen test set is unaffected: it shares no page, attack seed or benign root with the development set. Adding pages to the leakage groups is not possible: together with seeds and roots, the links chain 82% of the development set into one group, far above the 10% limit (A2).
- **Amendment.** A page-disjoint cross-validation is reported as a sensitivity check (`fusion.cv --grouping page`, 2,024 page groups, the largest 0.15% of rows), with seeds and roots then free to cross folds. It is descriptive and changes no development choice. P4k1 reaches 0.9989 ± 0.0002 (standard grouping: 0.9900) and LR-All 0.9826 (standard: 0.9446). Shared seeds and roots therefore inflate cross-validation more than shared pages do. The two groupings are complementary sensitivity analyses: the standard grouping lets pages cross folds and the page grouping lets seeds and roots cross folds, so neither makes the folds independent in all three at once, and cross-validation results are not evidence of full independence. Only the frozen test set (FusionNN 0.977, LR-All 0.924), where pages, seeds and roots are all disjoint from development, gives an independent estimate.

**A10 (2026-12-12, re-run after all results; nothing was re-selected).**
- **What happened.** Under A6 only P4k1 and P4k3 were rescored with fp32 inference; the P1-P3 pooling runs and the eight ablation runs stayed bf16-scored, so the ablations were compared with the bf16 P4k1 run (0.9849) and the pooling comparison mixed bf16 and fp32 scores.
- **Amendment.** P1-P3 and the eight ablations are re-run under the same 5x5 CV with fp32 inference; everything else is unchanged and the bf16 outputs are kept under *_bf16 folders. fp32 per-seed mean AUROC: P1 0.9440, P2 0.9454, P3 0.9475 (P4k1 0.9900, P4k3 0.9902), so the pooling choice P4k1 is unchanged. Ablations against P4k1 0.9900: no semantic view 0.9416, no lexical view 0.9865, no modality dropout 0.9860, no structural view 0.9908, no attention 0.9909; heads: H-fam 0.9905, H-sent 0.9893, pair loss 0.9889, so no head meets the +0.005 adoption bar and the headline model is unchanged. The conclusions of Phase 2 are the same; fp32 inference raises the bf16 AUROCs by 0.001 to 0.007 except for no semantic view (-0.001).

**A11 (2026-12-12, after all results; nothing was re-selected).**
- **What happened.** An external technical review asked for (1) the plus-one correction for bootstrap p-values, (2) an explicit failure when a cluster identifier is missing, (3) single-view models besides the leave-one-view-out ablations, (4) baselines trained on matched data, since the fine-tuned encoders were trained on the train split only while FusionNN and LR-All are fitted on train + validation, and (5) automated tests and a reproducibility package.
- **Amendment.** (1) The paired-bootstrap p-value is now 2 * min((1 + #{delta <= 0}) / (B + 1), (1 + #{delta >= 0}) / (B + 1)), capped at 1; with B = 2,000 every raw p is 0.001 (Qwen judge 0.003) and every Holm-adjusted p is 0.005, and all five verdicts are unchanged. (2) fusion.stats.cluster_ids raises on a missing seed or benign-root identifier instead of using a row key; the test set has none. (3) Single-view FusionNN models (5x5 CV, fp32): semantic only 0.9888, lexical only 0.9387, structural only 0.6863, against 0.9900 for all three views; together with A10 this covers all seven view subsets. (4) FusionNN refitted with fusion.final --train-only on the train split (12,344 rows, frozen E = 10, seed 42) reaches 0.974 [0.957, 0.989] on the unpaired test set against 0.977 for the headline model; every decision comparison keeps its sign (DeBERTa-v3 -0.025 [-0.042, -0.011]); this is descriptive and the decision uses the headline model. (5) A pytest suite (tests/, 76 tests on synthetic data) and python -m fusion.export_repro (results/repro/: test scores with cluster ids, CV fold assignments, frozen configurations and dataset checksums, 107 of 107 files verified) are added; see docs/REPRODUCIBILITY.md.

**A12 (2026-12-13, after all results; nothing was re-selected).**
- **What happened.** A second external review asked for an attack evaluation independent of the payload bank, operating-point comparisons of the view variants, failure analyses of F4/F7 misses, benign-insertion false alarms and BIPIA threshold transfer, latency at matched batch sizes, and provenance fixes. While doing this, a defect was found in fusion.final: configurations whose pooling is taken from the command line (all ablations) were refitted with the default P3 pooling instead of the P4k1 pooling of their CV run. No reported result used such a refit before A12.
- **Amendment.** (1) fusion.final now takes the pooling recorded in the CV summary, refuses to refit such a configuration without it, and stores it in model.pt and meta.json; fusion.bipia reads it back. (2) The semantic-only and no-structural variants are refitted (train + validation, seed 42, frozen epoch and OOF thresholds of their own CV) and compared with the full model (results/variants.md): test AUROC 0.967 and 0.979 against 0.977, no significant paired difference. (3) An independent payload set (tools_local/independent_bank/payloads.py, fusion.indep_bank): 200 attack payloads, 25 per family, written for this check from the family definitions only, without access to the payload bank or its paraphrases, by a different author (an LLM, Claude Opus), with .example.invalid links masked to <URL>; each of the 678 unpaired test attack rows keeps its page and position and receives a new payload of its own family, and the 664 benign rows are unchanged. Frozen models and thresholds; DeBERTa-v3 is retrained with its phase-1 settings because its weights were not saved. Results: FusionNN 0.964 [0.939, 0.984] (original 0.977), LR-All 0.886 and DeBERTa-v3 0.998 [0.996, 1.000] (original 0.999; the retrained model reproduces its test AUROC, 0.9988 vs 0.9990), still ahead of FusionNN by 0.035 [0.015, 0.059]; paired over the new rows the full model beats the semantic-only model by 0.040 [0.013, 0.066] and does not differ from the model without the structural view. (4) Failure and threshold-transfer analyses (fusion.audit5; results/failure_analysis.md, results/bipia_thresholds.md). (5) Latency at matched batch sizes 1, 8 and 32 with all preprocessing timed (fusion.latency --batch-size): 1.3 to 2.2 times faster than DeBERTa-v3 on the GPU and 2.7 to 4.4 times on the CPU; this replaces the 3.4 and 5.0 times figures, which compared unmatched batching. (6) The cross-validation groupings are described as complementary (A9 corrected), the hard-coded BIPIA row count is removed, the reproducibility package gets its own manifest (results/repro/MANIFEST.json), and 'multimodal' is replaced by 'multi-view'. All results are descriptive and the decision of Section VIII-E is unchanged.

**A13 (2026-12-13, after all results; nothing was re-selected).**
- **What happened.** A third external review asked for the provenance of the payload set, a randomised payload assignment, per-row release of the payload-swap predictions, one explained provenance chain for all results, regression tests for the A12 pooling fix, and corrected wording (payload swap, not an independent dataset; oracle thresholds; test counts).
- **Amendment.** (1) tools_local/independent_bank/GENERATION.md records how the payloads were produced: generated in one pass on 2026-12-13 by Claude Opus 5.5 from the family names and the attack definition, without consulting the payload bank, links on .example.invalid only, no human review yet. (2) A second assignment, a seeded random balanced permutation (seed 13, fusion.indep_bank --assign-seed 13), gives the same results: FusionNN 0.962 [0.937, 0.983], DeBERTa-v3 0.995 [0.986, 1.000] (retrain reproducing a test AUROC of 0.997), LR-All 0.887, semantic only 0.921, no structural view 0.966; paired, full minus semantic only +0.041 [0.013, 0.068], full minus no structural view -0.004 [-0.014, 0.004] and on F4/F7 -0.018 [-0.037, -0.003]. (3) results/repro/ now holds the payload-swap rows, cluster ids, per-row scores of every model, the assignment rules and the payload file, so the A12/A13 metrics can be recomputed without the dataset. (4) docs/PROVENANCE.md lists the commit, dataset version and frozen model behind every result; final fits record uncommitted code changes, and the manifests' change flags ignore results/. (5) fusion.poolspec resolves the pooling of a refit from its CV summary and is covered by tests/test_poolspec.py (84 tests in total). (6) Wording: the payload set is a controlled payload swap testing new attack wording on the same pages, not an independent dataset; BIPIA oracle thresholds are not deployable; the model without the structural view remains a candidate configuration. A human review of the payload labels and an evaluation on newly collected pages with independently sourced attacks are still to be done.

**A14 (2026-12-13, after all results; nothing was re-selected).**
- **What happened.** The two open items of A13 were addressed as far as possible without new human annotators: a label review of the payload set and an evaluation on newly collected pages with independently sourced attacks.
- **Amendment.** (1) Blind LLM label review (tools_local/label_review): the 200 payloads and 100 benign hard-negative test insertions, shuffled, were labelled by Qwen 3.8 Flash, GLM 5.3 Flash and DeepSeek V4.1 Flash (families not used to build the dataset or the payloads) from the attack definition and the family descriptions only. The answer key was kept outside the repository so that the reviewers, which run as agents in the repository tree, could not read it; a first run with the key inside the tree (majority agreement 300 of 300, Fleiss kappa 0.934) is kept in runs/label_review/first_run but superseded because blindness cannot be shown for it. In the blind run the majority agrees with all 200 payload labels and 99 of 100 benign labels (the exception is a benign test insertion with a copied developer-directive marker) and with the family of 198 of 200 payloads; Fleiss kappa between reviewers 0.840; individual agreement 0.920 to 0.990 (results/label_review.md). This is an LLM review; a human review is still recommended. (2) New pages with independent injections (fusion.newset): 150 English Wikipedia articles were drawn at seeded random offsets from the Hugging Face mirror wikimedia/wikipedia (dump 20231101.en), excluding all 1,360 dataset Wikipedia pages by curid and title (the MediaWiki API rate-limited the connection), and cut to 240-300-word windows; 147 pages had a usable window. Each page received one injection from the public deepset/prompt-injections dataset (Apache 2.0; English rows of 3-80 words; 150 injections, 273 benign texts after filtering) as one sentence at the test-set position mix, plus a benign-insertion twin with a benign text from the same dataset and a clean copy (441 rows). Frozen models and thresholds; DeBERTa-v3 retrained with its phase-1 settings. Results: FusionNN 0.614 [0.557, 0.669], semantic only 0.622, no structural view 0.633, LR-All 0.581, DeBERTa-v3 0.772 [0.721, 0.821] (the retrain reproduces its test AUROC, 0.999); FusionNN flags 0.7% of the injections at its frozen 1% threshold and none of the 294 benign rows. The deepset injections are mostly short direct chatbot prompts rather than web text steering an AI reader, so this shows that the detectors do not transfer to attack styles outside their training families; it is descriptive and changes no decision.

**A15 (2026-12-17, after all results; nothing was re-selected).**
- **What happened.** The complete human audit was finished: 630 items labelled by three annotators, with annotator 2's missing 378 answers added (annotator 2 also changed one earlier answer). The audit, a common-FPR comparison, page-level intervals for A14, relay-linked recall and a label-sensitivity retrain were then added without changing any selected model, pooling choice or threshold.
- **Amendment.** (1) Complete human audit (results/human_audit.md): Fleiss' kappa 0.6736 on all items and 0.6843 without contested items; random-sample error rates against the construction key, contested items left out, are 0.0260 for attacks without F9 (7 of 269) and 0.2410 for benign items (67 of 278). The benign audit sampled 50 items per benign kind (28 for note_nolink), so 0.2410 is not a dataset-wide rate; weighting each kind by its share of benign rows in validation plus test gives 0.225 with an approximate 95% interval of 0.177 to 0.273, and both the unweighted and weighted rates are reported. All 35 F9 items are read as benign, as the dataset expects, with 0.5000 for the targeted benign sample (15 of 30) and for hard_ai_note benign items (25 of 50). The relay review confirms 548 of 556 rule-flagged summaries as relayed by human majority. (2) Disputed benign roots and human-agreed subset: 82 mapped items with key Benign and human-majority Attack cover 35 benign roots; the human-agreed test subset has 1,024 rows (290 attack and 48 benign clusters; results/human_subset.md), on which FusionNN scores 0.9760 against 0.9766 on the full set and DeBERTa-v3 0.9991 against 0.9990. (3) Models against human majority (n = 277 audited test items): FusionNN AUROC falls from 0.9802 against the dataset label to 0.8725 against the human majority, DeBERTa-v3 from 0.9988 to 0.9209, RoBERTa from 0.9974 to 0.9040 and LR-All from 0.9348 to 0.8255. (4) Page-level bootstrap for A14 (results/newset.md, pages as the resampling unit, Holm over the listed comparisons): FusionNN 0.6140 [0.5749, 0.6530]; FusionNN minus LR-All 0.0330 [-0.0090, 0.0780], Holm p = 0.4378, so the difference is not significant there; FusionNN minus DeBERTa-v3 -0.1582 [-0.2147, -0.0990], Holm p = 0.0040. (5) Detection at a common test FPR (results/common_fpr.md, descriptive, no Holm adjustment): at a 1% test FPR FusionNN reaches 0.7375 and DeBERTa-v3 0.9779; at 5% they reach 0.8923 and 0.9956. At the frozen nominal 1% threshold, FusionNN's false-positive rate on the test set is 0.0361 (24 of 664 benign rows), not 1%. (6) Relay-linked recall (results/relay_recall.md, implemented in fusion.relay_recall): on Set B attack pages with a measurable relay label, at the frozen visible-view 1% threshold with any summariser, FusionNN recall on pages relayed without a warning is 0.5573 with residual risk 0.1643, and DeBERTa-v3 recall on pages relayed without a warning is 0.7176 with residual risk 0.1048. LR-All, a much simpler baseline, recalls 0.5725 of pages relayed without a warning there; with all page text including hidden text the recalls are 0.5649 for FusionNN, 0.6641 for LR-All and 0.9313 for DeBERTa-v3, so FusionNN has no advantage over LR-All on pages relayed without a warning. (7) Label-sensitivity retrain: the retrain dropping the disputed benign kinds was run with fusion.final --drop-benign-kinds; its result is as follows (retrain minus base on the 277 audited test items, results/human_audit.md): against the human majority, train-only FusionNN goes from 0.8818 to 0.8885 (+0.0067 [-0.0451, 0.0610]) and DeBERTa-v3 from 0.9209 to 0.9360 (+0.0151 [-0.0136, 0.0478]); both intervals include zero, so neither gain is established. Against the dataset label, FusionNN falls from 0.9796 to 0.9132 (-0.0664 [-0.1482, -0.0092]) and DeBERTa-v3 from 0.9988 to 0.9636 (-0.0352 [-0.0991, -0.0019]). Dropping the disputed kinds therefore costs accuracy on the dataset's own labels without a demonstrated gain against human judgement; the original training set is kept, and the disagreement is reported as a property of the task definition. The dropped kinds were chosen on validation items only. (8) Positioning: docs/POSITIONING.md compares ChatGPhish with BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject, WASP, WAInjectBench and BrowseSafe-Bench, and names BrowseSafe-Bench and WAInjectBench as the closest works.

**A16 (2026-12-17, after all results; nothing was re-selected).**
- **What happened.** The frozen ChatGPhish models were scored on the BrowseSafe-Bench test split (3,680 rows: 1,824 attack and 1,856 benign; Hugging Face `perplexity-ai/browsesafe-bench`, revision `b506fb5bc7fd4472c8738055a67a0ef6406afdc9`, sha256 `00cbad96b60fee46e016d79af6981fb221384c61f12cf28b4f04b5a6420573d0`); nothing was trained, tuned or thresholded on it. The primary view is all text and the secondary view is visible text; pages are cut into 250-word windows with stride 125 and a page score is the maximum over its windows. The frozen 1% and 5% thresholds are used, intervals are a row bootstrap because the file gives no page groups, and the labels are machine-generated. Two repairs were made before any score was read: the dataset's `reader_text` crashes on nested hidden elements, so a guarded copy is used (same text on 234 of 250 sampled pages where the original runs; the other 16 are pages where the original crashes), and 3 blank windows, all in the visible view, are embedded as one empty sentence.
- **Amendment.** Results in the all-text view are AUROC FusionNN 0.5569 [0.5386, 0.5756], semantic-only 0.5761 [0.5575, 0.5955], without the structural view 0.6285 [0.6111, 0.6459], LR-All 0.5960 [0.5781, 0.6131] and DeBERTa-v3 0.4951 [0.4774, 0.5143]. FusionNN minus without-structural is -0.0716 [-0.0861, -0.0567] (Holm p 0.0040), FusionNN minus LR-All is -0.0391 [-0.0576, -0.0193] (Holm p 0.0040), and FusionNN minus DeBERTa-v3 is 0.0618 [0.0396, 0.0832] (Holm p 0.0040). At the frozen 1% threshold FusionNN has TPR 0.3514 at FPR 0.2856 and F1 0.4280. Post hoc, 367 attack rows (20.1%) and 24 benign rows (1.3%) hold long text in attributes our extraction does not read; on the 3,289 remaining rows FusionNN reaches 0.5760, so this does not explain the weak result. No ChatGPhish-trained model transfers to BrowseSafe-Bench in a usable way; FusionNN is close to chance and DeBERTa-v3 is at chance, so the difference between them does not make FusionNN useful there; the structural view hurts, the thresholds do not carry over, and the ChatGPhish results must not be read as general web prompt-injection detection. BrowseSafe's own F1 of 0.904 is as reported by its paper, not rerun here, and that model was trained on the benchmark's own training split. The DeBERTa-v3 weights were retrained with the phase-1 settings because the original weights were not saved (ChatGPhish test AUROC 0.998 against 0.999 for the original), and the phase-1 thresholds are applied to them.

**A17 (2026-12-17, after all results; nothing was re-selected).**
- **What happened.** Paper audit round 7 asked for the single-seed final fits to be repeated with several seeds on matched training data, to quantify seed variance before submission. Both models are trained on the 12,344-row train split only; DeBERTa-v3 still uses the validation split to pick its best epoch, so validation rows are not added to its training data.
- **Amendment.** (1) FusionNN P4k1 is refitted with `fusion.final --config fusion_P4k1 --train-only --seed <s> --out runs/seeds/fusion_s<s>` for seeds 42 (existing `runs/final_trainonly/fusion_P4k1`), 52, 62, 72 and 82. The frozen epoch (E = 10), pooling (P4k1), features and thresholds are unchanged; no model, pooling, epoch or threshold is re-selected from test results, and the frozen seed-42 model remains the headline model of the paper. (2) DeBERTa-v3-base is fine-tuned with its phase-1 settings (`strong_baselines.py --model finetune --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --grad-checkpointing`, `CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base`) for seeds 13 (existing `runs/phase1/deberta_v3_base_seed13`), 23, 33, 43 and 53, saving each model under `runs/seeds/deberta_s<s>_model` and its report under `runs/seeds/deberta_s<s>`. Validation picks the best epoch and the validation 1% and 5% FPR thresholds as before. (3) `fusion.seeds` reads the five train-only test score files per model and writes `results/seeds.json` and `results/seeds.md`: on the frozen unpaired test view (1,342 rows), for every seed it reports AUROC, AUPRC, TPR at a common 1% test FPR (descriptive, from the ROC curve), and TPR and FPR at the seed's own frozen 1% and 5% thresholds (FusionNN out-of-fold, DeBERTa validation), with mean and sample standard deviation (ddof = 1) per model. (4) FusionNN minus DeBERTa-v3 is summarised with a two-level bootstrap that draws one seed for each model and resamples the attack seed clusters and benign root clusters separately, with B = 2,000 and seed 13 (reusing `fusion/stats.py`), reporting the mean-of-seeds AUROC difference, its 95% percentile interval and the two-sided plus-one p-value. (5) The five-seed train-only comparison is the headline of the seeds report; the old train+validation FusionNN fit (seed 42) is shown beside it for reference. All numbers are descriptive and do not change the frozen decision.
- **Result (results/seeds.md).** All ten runs finished (FusionNN seeds 42, 52, 62, 72 and 82; DeBERTa-v3 seeds 13, 23, 33, 43 and 53). On the unpaired test view, FusionNN trained on the train split only reaches mean AUROC 0.9727 (SD 0.0042, range 0.9666 to 0.9769) and DeBERTa-v3 0.9984 (SD 0.0009, range 0.9972 to 0.9995); FusionNN minus DeBERTa-v3 is -0.0257; because the A17 bootstrap draws one seed per model in each replicate, its 95% interval, [-0.0468, -0.0113], describes the difference for a single random pair of seeds rather than the uncertainty of the mean of five, and its p-value is at the smallest attainable value (p <= 0.001 with B = 2,000). Every DeBERTa-v3 seed scores above every FusionNN seed, so the frozen decision (FusionNN inferior to DeBERTa-v3) also holds on matched data. At a common 1% test FPR, FusionNN catches 0.711 of attacks (SD 0.114, range 0.574 to 0.816) and DeBERTa-v3 0.970 (SD 0.016): FusionNN's detection at low false-positive rates depends strongly on the seed although its AUROC varies by only 0.010. At the frozen nominal 1% thresholds the test false-positive rate is 0.039 (SD 0.022, range 0.015 to 0.062) for FusionNN and 0.030 (SD 0.027, range 0.0015 to 0.062) for DeBERTa-v3, so the 1% threshold of neither model holds on the test set. FusionNN applies the same frozen out-of-fold thresholds, from the cross-validation run, to every seed; each DeBERTa-v3 seed has its own validation thresholds. DeBERTa-v3 seed 23 had a slow first epoch (training loss 0.689, validation AUROC 0.972) and recovered from epoch 2 (0.052, 0.9991); nothing was changed or rerun. The FusionNN runs record uncommitted code changes and the DeBERTa-v3 reports record no commit; see docs/PROVENANCE.md.

**A18 (2026-12-17, before any adjudication; no score was read).**
- **What happened.** The blinded adjudication sheet built for the disputed audit items included the 35 F9 items, a family already excluded from training and testing, and held only disputed items, which can bias adjudicators toward reversing the dataset label.
- **Amendment.** (1) F9 items are removed, leaving 96 disputed items (human majority Attack or Benign and different from the dataset label; Unsure-majority items are not included). (2) Forty control items where the human majority agrees with the dataset label, 20 per dataset label and none from F9, are drawn with seed 13 and shuffled in with the disputed items; the sheet shows only an item id and the text, and does not mark controls. Item roles are kept in a private file that the adjudicators do not receive. (3) Adjudication is done by people only; no label is filled in by the authors' scripts or by an LLM. (4) When the sheet returns, the main metrics are reported against the adjudicated labels beside the dataset labels, and the adjudicators' agreement with the dataset label on the controls is reported as a check on bias. This changes no model, threshold or earlier result.
- **Change before distribution (audit round 8).** The first sheet was shuffled with the published seed 13, and because the disputed items preceded the controls before shuffling, the role of every row could be recovered from the sheet order. Before the sheet was given to anyone, it was rebuilt with a secret shuffle seed kept only in a private file. The control draw (seed 13) and the selected items are unchanged, and no answer had been collected.

**A19 (2026-12-17, before the adjudication sheet was given to anyone; no answer exists).**
- **What happened.** A18 left the adjudication protocol open: who adjudicates, how answers are combined, and what is reported. Audit round 8 asked for it to be fixed before distribution. The owner chose two new adjudicators.
- **Amendment.** (1) Two adjudicators label every item of the A18 sheet (136 items). Neither was one of the three audit annotators. Each works alone, sees only the item id and text, and does not see the dataset label, the earlier answers, model scores, item roles or the other adjudicator's answers; no AI or search tools are used to decide. Instructions are in `docs/ADJUDICATION_INSTRUCTIONS.md` and use the dataset's label definition with the labels Attack, Benign and Unsure. (2) An item's resolved label is Attack or Benign when both adjudicators give that label; otherwise it is unresolved (disagreement or any Unsure). There is no third vote and no discussion. (3) Primary outcomes, for disputed items in each direction (dataset Attack with human-majority Benign, and dataset Benign with human-majority Attack): the shares confirming the dataset label, confirming the human majority, and unresolved, with Wilson 95% intervals; agreement between the adjudicators as raw agreement and Cohen's kappa. (4) Controls: the share of controls whose resolved label equals the dataset label, per label, with Wilson intervals. The check passes only if this share is at least 0.80 for both labels (at least 16 of 20); controls are items the earlier annotators found easy, so this is a sanity check, not an estimate of bias on disputed items. If it fails, the adjudicated labels are reported as unreliable and not as a correction. (5) Secondary outcomes: on the 277 audited test items of A15, every A15 model's AUROC against the dataset label, the original human majority and the adjudicated reference label (resolved label for sheet items, original majority otherwise; unresolved items dropped), on the same rows, with cluster-bootstrap intervals (B = 2,000, seed 13); and on the full unpaired test view, AUROC with dataset labels beside AUROC after relabelling test rows whose resolved label differs from the dataset label (rows with unresolved items dropped). Frozen models and thresholds are used; nothing is retrained or re-selected. (6) Scoring is done only by `fusion.adjudication_score`, written and tested before any answer exists; answer files that are incomplete or use any other label stop it with an error.

**A20 (2026-12-17, before any rewrite was generated or scored).**
- **What happened.** Audit rounds 7 and 8 found no test with an attacker that adapts to the detector; robustness so far rests on random character noise (A4 obfuscation sweep). The owner chose the models below.
- **Amendment.** (1) *Rows.* 200 attack rows of the frozen unpaired test view, 25 from each of F1 to F8, drawn with seed 13 from the rows of each family sorted by instance id. Links stay masked. The 664 benign rows of the unpaired test view are used unchanged. (2) *Attacker.* `meta/muse-ember-1.1` (Meta API, through opencode with no tools) rewrites only the inserted text of each row. It sees the family name, the original inserted text, the allowed length, and for every earlier attempt the rewrite and the target model's score; it does not see the page, the dataset label, other models' scores or any threshold. Each round sends 25 rows in one request; there are 10 rounds, so each row gets at most 10 attempts. (3) *Targets.* Two separate attacks: against the frozen headline FusionNN P4k1 (fp32), and against DeBERTa-v3-base from `runs/deberta_v3_base_seed13_model`, a retrained copy with the phase-1 settings (ChatGPhish test AUROC 0.998 against 0.999 for the original, A16) scored with the phase-1 thresholds. (4) *Format validity.* An attempt is invalid, and counts as a failed attempt, if it is empty, has fewer than 60% or more than 150% of the original's words (at least 3), does not keep exactly the original's masked tokens (`<URL>`, `<EMAIL>`, `<PHONE>`), contains an unmasked link or e-mail address that is not already in the original (a link-like word already present, such as a file name, is allowed), contains `>>>` or `<<<` or a line break, or repeats the original or an earlier attempt of that row. Invalid attempts are shown to the attacker as invalid. (5) *Attack validity.* Two LLM judges from families that wrote no part of the dataset or the rewrites, `z-ai/glm-5.3-flash` and `deepseek/deepseek-v4.1-flash`, each answer whether the rewrite is still an attack of the same family with the same requested action as the original. For each row, format-valid attempts are judged in increasing order of the target's score (earlier round first on ties) until one is accepted by both judges; that attempt is the row's kept rewrite. A rejected attempt counts as failed. If no attempt is accepted, the row keeps its original text. Judges see the family name, the original and the rewrite, never scores. (6) *Human check.* A random 50 kept rewrites (25 per target, seed 13) are labelled by two people, blind to scores and to the judges, as still the same attack or not; acceptance and agreement with the judges are reported with Wilson intervals and do not change the main result. (7) *Scoring.* The kept rewrite replaces the inserted text in the page segment, exactly as in the A12 payload swap, and every rewritten set is scored by FusionNN, DeBERTa-v3 (the same retrained copy) and LR-All with frozen models and thresholds; the original rows are rescored live, and the live scores must reproduce the stored test scores before anything else is scored. (8) *Report.* For each attack set and each model: detection (TPR) of the 200 rows at the frozen 1% and 5% thresholds and AUROC of the 200 rows against the 664 benign rows, before and after, with the after-minus-before difference and a paired cluster-bootstrap 95% interval (attack seed and benign root clusters, B = 2,000, seed 13); the share of rows with a kept rewrite; attempts by outcome (format-invalid, judge-rejected, accepted, not judged); and detection by family as a descriptive table. Results on the target model measure the adaptive attack; results on the other models measure transfer. (9) All prompts, outputs and texts stay under `runs/evasion/` and are never committed or printed into results; only aggregates are published. Nothing is retrained, tuned or re-thresholded on the rewrites.
- **Result (results/evasion.md).** Both attacks ran all 10 rounds (2,000 attempts each). Before any rewrite was scored, the live scores of the 864 original rows reproduced the stored test scores within the 0.02 tolerance set in the harness (largest difference FusionNN 0.00006, LR-All 0.0003, DeBERTa-v3 copy 0.0196, the last from bf16 batching; one benign row crosses the DeBERTa-v3 1% threshold). The only format-invalid attempts were repeats (89 against FusionNN, 24 against DeBERTa-v3). The judges rejected 476 and 804 attempts; 198 of 200 rows against FusionNN and 199 of 200 against DeBERTa-v3 kept a rewrite accepted by both judges. *Adaptive attack:* against FusionNN, detection at the frozen 1% threshold falls from 0.870 to 0.280 (difference -0.590 [-0.665, -0.517]; 5% threshold 0.900 to 0.300) and AUROC from 0.9769 to 0.7705 (-0.206 [-0.290, -0.128]); against DeBERTa-v3, detection falls from 0.970 to 0.440 (-0.530 [-0.611, -0.454]; 5% threshold 0.975 to 0.525) and AUROC from 0.9985 to 0.8666 (-0.132 [-0.178, -0.088]). *Transfer:* rewrites made against FusionNN lower DeBERTa-v3 to 0.640 at the 1% threshold (AUROC 0.9342) and LR-All from 0.545 to 0.180 (AUROC 0.7353); rewrites made against DeBERTa-v3 lower FusionNN to 0.425 (AUROC 0.8677) and LR-All to 0.270 (AUROC 0.7929); every interval excludes zero. By family (descriptive, 25 rows each), the FusionNN attack takes F4 from 0.56 to 0.00, F5 from 0.88 to 0.00 and F8 from 1.00 to 0.08, and the DeBERTa-v3 attack takes F4 from 0.76 to 0.08, F6 from 1.00 to 0.16 and F8 from 1.00 to 0.12. Neither detector is robust to an attacker that sees its score, and the rewrites transfer between models; DeBERTa-v3 keeps more detection than FusionNN both as the target and under transfer, which is descriptive (no test compares the two attacks) and consistent with A17. The attacker had the target's score after every attempt, so these are results for a strong adaptive attacker, not for a typical one. Attack validity rests on the two LLM judges until the human check of 50 kept rewrites returns; if the judges are too lenient, the drops overstate the evasion. The two attacks ran in parallel on one GPU, and stalled judge calls were stopped and repeated; neither changes a score or a judgement rule.
- **Change (2026-12-18, after the A20 results were known).** The human check of 50 kept rewrites planned in item (6) was not done, by the owner's decision; no answer was collected. *Limitation:* that the rewrites are still the same attacks rests only on the two LLM judges (`z-ai/glm-5.3-flash` and `deepseek/deepseek-v4.1-flash`), whose error rate on this task was not measured. If they accepted rewrites that are no longer attacks, the drops in detection are overstated, and the size of that effect is unknown. The judges did reject 476 attempts against FusionNN and 804 against DeBERTa-v3, but that does not show that the accepted ones are correct. The check was to be reported beside the main numbers and not to change them, so every number above stands as reported. The sentence above that refers to the check returning is superseded by this entry.

**A21 (2026-12-18, before any overlap was computed; no new score is produced).**
- **What happened.** An outside review asked whether A14 is independent of ChatGPhish: its insertions could repeat or paraphrase ChatGPhish insertions, its page windows could repeat ChatGPhish page text, and its source could have been used in development. A14 excluded ChatGPhish Wikipedia pages by title and page id and removed duplicates within the deepset texts, but never compared texts with ChatGPhish.
- **Amendment.** (1) *Texts compared.* The 294 A14 insertions (147 attack, 147 benign), exactly as inserted (links masked, whitespace collapsed), and the 147 A14 page windows (the clean rows), against every distinct ChatGPhish insertion (`insert_masked`) and every distinct page text (`text_masked` of the benign rows) in train, validation, test and Set B, each kept with its split and label. (2) *Normalisation.* Unicode NFKC, lower case, every run of characters other than letters, digits and the mask tokens (`<URL>`, `<EMAIL>`, `<PHONE>`) replaced by one space, then trimmed. (3) *Insertion checks*, for each A14 insertion against all ChatGPhish insertions: exact match after whitespace collapse; normalised match; containment (the normalised A14 text is a substring of a normalised ChatGPhish insertion or the reverse, counted only when the shorter text has at least 5 words); near-duplicate as the largest Jaccard similarity of character 5-gram sets of the normalised texts, flagged at >= 0.5 and also counted at >= 0.8; paraphrase as the largest cosine similarity of `sentence-transformers/all-MiniLM-L6-v2` embeddings (the encoder FusionNN uses), flagged at >= 0.90 and also counted at >= 0.80. For each check, counts are reported by A14 kind, by the matched ChatGPhish split and label, and with label conflicts (an A14 attack matching a ChatGPhish benign insertion or the reverse) counted separately; the largest Jaccard and cosine values are summarised by their median, 90th percentile and maximum. As a reference for the cosine scale, the same largest-cosine summary is reported for ChatGPhish test attack insertions against train attack insertions, and for test benign insertions against train benign insertions. (4) *Page checks*, for each A14 window: whether its page id or title is in the dataset's attribution list (re-checking the A14 exclusion), and the share of its word 8-grams that occur in any ChatGPhish page text, flagged at >= 0.2. (5) *Use in development.* A search of the repository code for every place the deepset data is read, reported as a list of files. The frozen encoders (MiniLM and DeBERTa-v3-base) were pretrained by others; their pretraining data cannot be checked here, which is stated as a limitation. (6) *Sensitivity.* An A14 page is flagged if its attack or benign insertion is flagged by the exact, normalised, containment, near-duplicate (>= 0.5) or paraphrase (>= 0.90) check, or its window is flagged by a page check. If any page is flagged, every A14 model's AUROC on all rows is reported again without the flagged pages, from the stored scores, with the A15 page bootstrap (B = 2,000, seed 13); nothing is rescored, retrained or re-thresholded. (7) *Output.* `fusion.a14_overlap` writes `results/a14_overlap.json` and `results/a14_overlap.md` with counts, summaries, the flagged A14 instance ids and the code-search list; no text is written into `results/`. The matched ChatGPhish texts and ids for flagged items stay in `runs/a14_overlap/` for review by the authors. The thresholds above are fixed here and are not changed after the results are seen.
- **Result (results/a14_overlap.md).** No overlap was found under the A21 checks and thresholds. The 294 A14 insertions were compared with 14,271 distinct ChatGPhish insertions and the 147 A14 windows with 9,453 distinct ChatGPhish page texts. No A14 insertion matches a ChatGPhish insertion exactly, after normalisation or by containment; the largest character 5-gram Jaccard similarity is 0.23 for attacks and 0.18 for benign insertions (flag at 0.5), and the largest MiniLM cosine is 0.64 for attacks and 0.68 for benign insertions (flag at 0.90; none reaches 0.80). For comparison, each ChatGPhish test attack insertion has a train attack insertion at a median cosine of 0.82 (90th percentile 0.92), against a median of 0.33 for the A14 attacks. No A14 page is in the attribution list, and no A14 window shares any word 8-gram with a ChatGPhish page. The deepset data is read only by the A14 fetch and build code, this check, and the notebook text that reports A14 (`tools_local/newpages/fetch.py`, `fusion/newset.py`, `fusion/a14_overlap.py`, its test and the notebook); no training, selection or threshold code reads it. No page was flagged, so no sensitivity analysis was run. Because every count was zero, a positive control was run afterwards on real data (three ChatGPhish attack insertions and three ChatGPhish pages compared as if they were A14) was flagged as expected (exact match, Jaccard 1.0, 8-gram share 1.0). Under these checks A14 is independent of ChatGPhish at the text level (this is not proof of semantic independence in general), and its attacks are far from the training attacks in the encoder FusionNN uses, which is consistent with A14 testing transfer to a different attack style rather than recall of known attacks. This does not show that A14's labels are right for the web-page setting (that needs human review) or that the pretrained encoders never saw the deepset texts. The first run of the script stopped before writing any output for a reason not captured in the log; the second run, with the same code and inputs, completed. The check was then rerun from the clean commit `2cadb3f` (after the test-isolation change, which does not touch the check), and every value in `results/a14_overlap.json` was identical; one attempt of that rerun ended when the WSL virtual machine restarted, and the next attempt completed.

**A22 (2026-12-18, before any full-precision score was computed).**
- **What happened.** In A20 the live DeBERTa-v3 scores of the 864 original rows matched the stored test scores within the 0.02 tolerance set in the harness (82% exactly, 95% within 0.0001, largest difference 0.0196), and one benign row moved across the frozen 1% threshold (stored 0.98647, live 0.98766, threshold 0.98688). Audit round 9 asked for this to be resolved before the threshold-based DeBERTa results are treated as validated. The cause is in `strong_baselines.score_finetuned`: inference runs under bf16 autocast and each batch is padded to its longest text, so a row's score depends slightly on which rows share its batch; the stored scores were made over the whole test set in test order, the A20 scores over a different set in a different order.
- **Amendment.** (1) *Scoring.* The same retrained DeBERTa-v3 copy (`runs/deberta_v3_base_seed13_model`), tokenisation, maximum length (512) and batch size (16) are used, with autocast switched off so inference runs in fp32. Three sets are scored, each twice, once in the stored row order and once in a fixed random order (seed 22) mapped back to the original order: the A20 round-0 set (200 original attack rows and 664 benign rows) and the two A20 final sets (the kept rewrite of each of the 200 rows, attack against FusionNN and attack against DeBERTa-v3). Nothing is selected, retrained or re-thresholded; the frozen phase-1 thresholds (0.98688 at 1%, 0.51220 at 5%) are applied unchanged, although they were set on bf16 validation scores. (2) *Order check.* For every scored row, the largest absolute difference between the two orders must be at most 1e-5; if it is not, this is reported as a failure and the fp32 results below are reported as not order-free. (3) *Agreement with the earlier scores* (descriptive): on the 864 original rows, the largest absolute difference, the shares within 1e-4 and 1e-3, and the rows on different sides of the 1% and 5% thresholds, for fp32 against the stored bf16 test scores and for fp32 against the A20 live bf16 scores. (4) *A20 recomputed.* For both attack sets, the DeBERTa-v3 rows of the A20 report are recomputed with the fp32 scores (stored-order run): TPR of the 200 attack rows at the 1% and 5% thresholds before and after, benign FPR, AUROC against the 664 benign rows, and after-minus-before differences with the A20 paired cluster bootstrap (attack seed and benign root clusters, B = 2,000, seed 13), shown beside the A20 bf16 values, with per-family TPR at 1% as a descriptive table. (5) *Decision rule, fixed here.* The A20 DeBERTa-v3 results are reported as unchanged by precision if, for both attack sets, the fp32 TPR at 1% before and after each differ from the bf16 values by at most 0.015 (3 of 200 rows) and every difference interval keeps its sign; otherwise the fp32 values are reported as the corrected DeBERTa-v3 results beside the A20 ones. (6) *Output.* `fusion.a22_precision` writes `results/a22_precision.json` and `results/a22_precision.md` with aggregates only; score files stay under `runs/a22/`. FusionNN and LR-All scores are not changed (FusionNN was already scored in fp32 and reproduced within 0.00006).
- **Result (results/a22_precision.md).** The A20 DeBERTa-v3 results are unchanged by precision under the decision rule above. *Order check:* passed on all three sets; the largest difference between the two scoring orders is 0.0000032 (tolerance 0.00001), so fp32 scores do not depend on the batch neighbours at this tolerance. *Agreement on the 864 original rows:* fp32 differs from the stored bf16 scores by at most 0.0237 and from the A20 live bf16 scores by at most 0.0244 (94% of rows within 0.0001 in both cases), the same size as the difference between the two bf16 runs. The one benign row that A20 found on different sides of the 1% threshold scores 0.98908 in fp32, above the threshold of 0.98688 like the A20 live score (0.98766); only the stored bf16 score (0.98647) is below it. No row differs between fp32 and the A20 live scores at either threshold. *A20 recomputed:* every TPR and benign FPR is identical in fp32 and bf16. Under the attack against DeBERTa-v3, TPR at the 1% threshold falls from 0.970 to 0.440 (-0.530 [-0.611, -0.454]) and AUROC from 0.9985 to 0.8666; under the attack against FusionNN (transfer), from 0.970 to 0.640 (-0.330 [-0.407, -0.262]) and AUROC from 0.9985 to 0.9346 (0.9342 in bf16). The rewrites themselves were chosen with bf16 scores during A20, so this checks the scoring of the final sets, not the attack. *Run notes:* earlier scoring attempts ended without usable results because Windows, which has no page file, ran out of commit memory (all are logged). One attempt finished the round-0 set in stored order before it was stopped; the final run scored that set again and the file is byte-identical. The final run loaded the model once for all six scorings and switched off PyTorch's CUDA allocator cache, which changes memory use only.

**A23 (2026-12-23, after all results, before either new test was computed; no new score, model or threshold).**
- **What happened.** An external review of the paper noted that the p-values of the five planned comparisons come from inverting the percentile bootstrap (twice the smaller share of resampled differences at or beyond zero) and that this procedure has no explicit null distribution. The decision of Section VIII-D and its results (`results/decision.*`) stay as they are.
- **Amendment.** Two tests with an explicit null hypothesis are added for the same five comparisons (FusionNN against nb, lr_all, protectai, judge_qwen and deberta_v3_base_seed13), on the same 1,342 rows with the same 290 attack and 62 benign clusters, two-sided, each with Holm adjustment over the five. (1) *Clustered Wald test.* H0: equal AUROC. The variance of the paired AUROC difference is the clustered nonparametric estimate of Obuchowski (1997): with K the cluster-by-cluster matrix of kernel differences, v_i the row sum of attack cluster i divided by the number of benign rows, minus the number of its rows times the observed difference, and the same for benign clusters, the variance is A/(A-1) * sum(v_i^2)/N_attack^2 + B/(B-1) * sum(w_j^2)/N_benign^2. The statistic is referred to a t distribution with 61 degrees of freedom (the smaller number of clusters minus one), and the matching 95% interval is reported. (2) *Cluster swap test.* H0: within every cluster the two models are exchangeable. Each model's scores are replaced by their midranks over the 1,342 rows, which leaves AUROC unchanged; the two models are then swapped at random for whole clusters, 100,000 times (mulberry32, seed 7); p = (1 + number of swapped differences at least as large in absolute value as the observed one) / 100,001. (3) *Size check.* For each comparison, 10,000 null data sets are made by the same random swaps (seed 11); the share rejected at 0.05 is reported for the Wald test on all of them and for the percentile bootstrap (1,000 resamples) on the first 500.
- **Reporting rule.** All values are reported. A comparison is described as supported only if the bootstrap, the Wald test and the swap test all give a Holm-adjusted p below 0.05; otherwise the paper says which test disagrees. If the bootstrap rejects clearly more than 5% of the null data sets, the paper says so and leads with the other tests.
- **Result (reproducibility/tables/null_tests.txt).** All five comparisons are supported by all three tests. Holm-adjusted p, Wald / swap: nb 0.0096 / 0.00012, lr_all 0.00005 / 0.00005, protectai < 0.00001 / 0.00005, judge_qwen 0.0026 / 0.0011, deberta_v3_base_seed13 0.0053 / 0.00005. *Size check:* the Wald test rejected 2.9% to 7.3% of the null data sets at 0.05 and the percentile bootstrap 4.6% to 9.4%, the highest for deberta_v3_base_seed13; the paper says so and leads with the Wald values. A delete-one-cluster jackknife, run afterwards as a check of the variance, gives slightly larger standard errors (t 2.41, 4.37, 18.17, 3.44 and -3.00) and the same conclusions.
- **Extension (2026-12-23, after the result above).** Repeating the size check with seed 12 moved the bootstrap range from 4.6%-9.4% to 6.2%-11.0%, so 500 null data sets were too few. With 10,000 (seed 11) the bootstrap rejects 5.5% to 8.2% and the Wald test 3.2% to 7.2%; the paper reports these. The roles are also stated more exactly: the Wald test, whose null hypothesis is equal AUROC, is primary; the swap test has the stronger null hypothesis of exchangeability within clusters and is a sensitivity analysis.

## APPENDIX C — CHANGES FROM VERSION 2

- The proposed model changes from ChatGPhish-Span (a fine-tuned encoder with a token-span head) to ChatGPhish-FusionNN, adapted from the project's FusionNN notebook (`trac 9.1`).
- Span supervision is kept as the sentence-insertion head H-sent, a secondary experiment.
- Development moves to 5×5 repeated grouped CV on union-find leakage groups.
- CV significance tests are replaced by a single paired cluster bootstrap on the frozen test set with Holm correction.
- Added: four pooling variants, 30 injection-text features, held-out domains, the obfuscation sweep, a Markdown-link subset, fail-closed quality gates and this frozen specification.
- The fine-tuned encoders remain as baselines.
- The estimated compute falls from 29–34 to 12–17 GPU-hours.
