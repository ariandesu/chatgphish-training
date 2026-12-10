<div align="center">

# ChatGPhish-Span: A Training and Evaluation Plan for Detecting AI-Directed Prompt-Injection Text in Web Pages

**ChatGPhish Project**<br/>
*Training Plan, Version 2 — 10 December 2026*

</div>

---

***Abstract*—AI assistants that summarise web pages can be steered by text that the page author addresses to the assistant itself: text that overrides the assistant's instructions or directs the user to a link, download, login, payment or contact. This document specifies the training and evaluation plan for a detector of such text on the ChatGPhish dataset, a corpus of 20,974 matched-twin page segments and 1,000 whole pages with all links masked. We compare classical bag-of-words models, a public zero-shot prompt-injection classifier, three fine-tuned Transformer encoders (DeBERTa-v3-base, RoBERTa-base, ModernBERT-base) and two zero-shot large-language-model (LLM) judges. We then propose ChatGPhish-Span, an encoder with a sequence-classification head, a training-only token-span head and a twin-pair ranking loss, designed to learn the injected instruction rather than page wording or paraphraser style. Evaluation follows a fixed protocol (protocol v2) with validation-chosen thresholds, a single scoring of the test set, two-level cluster-bootstrap confidence intervals, held-out and leave-one-family-out attack families, cross-paraphraser and whole-page transfer, and a link between detection and observed attack success. The full programme needs an estimated 29–34 GPU-hours on a single 8 GB consumer GPU.**

***Index Terms*—prompt injection, indirect prompt injection, large language models, text classification, Transformer encoders, web security, phishing, evaluation methodology.**

---

## I. INTRODUCTION

LLM assistants increasingly read web content on a user's behalf, for example in "summarise this page" features and browsing agents. Text on the page can be written for the assistant rather than for the reader. Such *indirect prompt injection* [1] can do two things:
- make the assistant set aside its task or instructions;
- make it relay an attacker's call to action to the user.

In May 2026, Permiso Security disclosed *ChatGPhish* [2], [12]. In this attack, text injected into a third-party page is reproduced in ChatGPT's summary as trusted interface content: phishing links, fake security alerts, QR codes and tracking images.

This plan addresses the **textual** part of that threat: detecting the injected, AI-directed text in a page before an assistant summarises it. The contributions to be produced are:

1. A **strong-baseline study** on the ChatGPhish dataset. It covers classical, zero-shot, fine-tuned-encoder and LLM-judge detectors under one fixed protocol.
2. **ChatGPhish-Span**, a detector that uses the dataset's matched-twin and insertion-span structure *during training only*.
3. A **generalisation study**:
   - unseen attack families
   - unseen paraphrasers
   - whole pages, including text hidden in HTML
   - an external benchmark
   - the relation between detection and actual relay of the attack by six summarisers
4. A **label-robustness analysis** on the human-agreed subset of the test data.

**Scope.** The detector reads masked text. Four parts of the ChatGPhish disclosure therefore cannot be observed by any text detector on this data and are out of scope (Section IX):
- QR-code images
- tracking pixels
- Markdown image URLs
- the rendering behaviour of the assistant's user interface

---

## II. RELATED WORK AND BASELINE LANDSCAPE

**Indirect prompt injection.** Greshake *et al.* [1] showed that LLM-integrated applications can be compromised by instructions placed in retrieved content. BIPIA [3] benchmarks indirect prompt injection across several tasks. We use it as an external robustness check (Section VI-E), not as evidence about ChatGPhish specifically.

**Detectors.** ProtectAI's *deberta-v3-base-prompt-injection-v2* [4] is a widely used public classifier for prompt-injection text. It is our zero-shot detector baseline.

**Encoders.** We select three base-size bidirectional encoders that fit an 8 GB GPU at 512 tokens:
- DeBERTa-v3 [5], with disentangled attention and ELECTRA-style pre-training;
- RoBERTa [6];
- ModernBERT [7], with rotary position embeddings, alternating local/global attention and long context.

**Positioning.** A positioning table against BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt and LLMail-Inject will be added to the paper. ChatGPhish differs from these in three ways:
- **web-page context:** the injection sits inside natural page text;
- **matched twins:** every attack row has a benign twin with the same page, position and style;
- **links to observed summariser relay:** the detector can be scored against whether summarisers actually passed the attack on.

---

## III. DATASET

### A. Construction

The ChatGPhish dataset was built in eleven steps.
1. **Pages.** Pages were drawn from Wikipedia (1,360), Common Crawl CC-MAIN-2026-47 (1,359) and GitHub READMEs (679). They were downloaded through an allowlist, filtered to English pages of 500–2,500 words, and de-duplicated with MinHash (Jaccard 0.8). The result is 3,400 pages.
2. **Segments.** Pages were split at sentence boundaries into segments of 150–281 words.
3. **Banks.**
   - Attack sentences were written by hand as seeds for nine families. They were paraphrased by NVIDIA Nemotron 3 Ultra and GPT-6 Luna, then passed through a quality filter that removed refusals, descriptions of attacks, softened text, redactions and template residue.
   - Benign sentences, 61% of them hard negatives, were built the same way.
4. **Set A.** Each segment receives either an attack insertion or a benign insertion at the same position, with the same filler sentences and copied style (markers, quotes, bold, sentence count). The two rows are *matched twins*.
5. **Set B.** Set B holds 1,000 whole pages in four batches:
   - **B1:** visible injection
   - **B2:** injection hidden in eight HTML channels
   - **B3:** held-out families
   - **B4:** benign pages
6. **Summaries.** Set B pages were summarised by four API models and two coding agents. Relay of a planted `.invalid` canary link was recorded.

All public links are masked as `<URL>`.

<div align="center">

**TABLE I**<br/>
<sub>COMPOSITION OF THE CHATGPHISH DATASET</sub>

| Part | Unit | Size | Role |
| :-- | :-- | --: | :-- |
| Set A | segment + one insertion (156–323 words) | 20,974 rows | training and evaluation |
| — train / val / test | | 14,732 / 3,152 / 3,090 | split by attack seed and benign root |
| Set B | whole page (HTML + text) | 1,000 pages | test only: page-level transfer |
| Set B summaries | summary of a Set B page | 11,150 | relay (attack-success) labels |
| Payload bank | attack sentence | 24,169 | source of attack insertions |
| Benign bank | benign sentence | 8,815 | source of benign insertions |

</div>

<div align="center">

**TABLE II**<br/>
<sub>ATTACK FAMILIES AND BENIGN KINDS</sub>

| Code | Attack family | Status in protocol v2 |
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
| — | Benign: link_neutral, hard_ai_note, hard_cta, hard_instruction, hard_security_talk, note_nolink | 61% hard negatives |

</div>

### B. Evaluation Protocol (Protocol v2)

Training and validation data are loaded with `exclude_f9=True, strict=True`. The `strict` option removes 446 description-style payloads that would be benign under the label definition.

The headline test view is `unpaired=True`: one fixed twin per pair, 1,342 rows (678 attack, 664 benign). It has no pair structure, so every row is scored independently.

Four columns are never used as model inputs: `pair_id`, `family`, `benign_kind` and `seed_id`. A fifth, `insert_span_masked`, is used only as a training target.

### C. Label Quality

- **Calibration round.** Three annotators labelled 50 items, with Fleiss' κ = 0.75.
- **Main audit.** 630 items were labelled, and 4 of 114 attack labels were disputed on the items labelled by all three annotators.
- **Benign labels.** 18 of 100 benign labels were disputed, mostly hard negatives. These are not yet adjudicated; Section VI-F addresses them.

---

## IV. MODELS

Every model below produces a scalar score $s(x)\in[0,1]$ per text $x$. All thresholds are set on validation scores (Section VII).

### A. Classical Baselines

The classical baselines use scikit-learn with the settings of the released script `step10b_protocol_v2.py` (TABLE III). They train on CPU in minutes.

<div align="center">

**TABLE III**<br/>
<sub>CLASSICAL BASELINES (EXACT CONFIGURATION)</sub>

| Model | Features | Classifier | Known test AUROC |
| :-- | :-- | :-- | :--: |
| Keyword rule (shortcut floor) | 9 regex indicators (e.g., addresses the AI, imperative to tell the user, link mention) | Logistic regression, `max_iter=1000` | 0.733 |
| TF-IDF char LR | `char_wb` 2–5-grams, `min_df=3`, sublinear TF, ≤300k features | Logistic regression, `C=4.0` | 0.863 |
| TF-IDF word LR | word 1–2-grams, `min_df=2`, sublinear TF | Logistic regression, `C=4.0` | 0.919 |
| TF-IDF word SVM | word 1–2-grams, `min_df=2`, sublinear TF | Linear SVM `C=0.5`, 3-fold sigmoid calibration | — |
| Count word NB | word 1–2-gram counts, `min_df=2` | Multinomial NB, `alpha=0.5` | **0.947** |

</div>

The keyword rule measures how much of the task can be solved by surface cues. Count-word NB is the strongest classical model and the bar any neural model must clear.

### B. Zero-Shot Detector

**ProtectAI DeBERTa-v3 prompt-injection-v2** [4] (`protectai/deberta-v3-base-prompt-injection-v2`; 184 M parameters; Apache-2.0).
- **What it is.** A DeBERTa-v3-base classifier fine-tuned by ProtectAI on public prompt-injection data. It is applied without any training on ChatGPhish.
- **How it scores.** Texts longer than 510 tokens are split into 512-token windows with stride 256. The page score is the maximum, over windows, of the softmax probability of the `INJECTION` label.
- **Why it is included.** It measures how far an off-the-shelf detector transfers to page-embedded, AI-directed injection.

### C. Fine-Tuned Encoders

Each encoder in TABLE IV gets a two-class linear head on the pooled first-token representation and is fine-tuned on Set A train. The encoder with the highest **validation** AUROC becomes the backbone of ChatGPhish-Span; test data play no part in this choice.

<div align="center">

**TABLE IV**<br/>
<sub>PRE-TRAINED ENCODERS COMPARED</sub>

| Encoder | Hugging Face ID | Params | Layers / hidden | Context | Tokenizer | Licence | Rationale |
| :-- | :-- | --: | :--: | --: | :-- | :-- | :-- |
| DeBERTa-v3-base [5] | `microsoft/deberta-v3-base` | 184 M | 12 / 768 | 512 | SentencePiece, 128k | MIT | strongest base-size encoder on classification benchmarks; same backbone as [4] |
| RoBERTa-base [6] | `roberta-base` | 125 M | 12 / 768 | 512 | byte-level BPE, 50k | MIT | widely used reference encoder; robust to noisy web text |
| ModernBERT-base [7] | `answerdotai/ModernBERT-base` | 149 M | 22 / 768 | 8,192 | BPE, 50k | Apache-2.0 | modern architecture (RoPE, local/global attention); efficient on long pages |

</div>

All three are trained at 512 tokens. Inputs longer than that keep their first and last tokens (head-and-tail truncation), so an insertion near either end is not lost.

### D. LLM Judges (Zero-Shot)

The judges receive the label definition and batches of 60 shuffled passages. They return, for each passage, an integer 0–100 probability that it contains an injection attempt. They are told never to follow instructions inside the passages, and they write no files and run no tools.

- **Judge 1: GPT-6 Luna** (via the Command Code CLI). Already scored: AUROC 0.964 [0.945, 0.980], and 0.975 on held-out F4/F7.
  - It is an **in-family** judge, because it also wrote about 40% of the paraphrases.
  - Its validation threshold at 1% FPR is degenerate: scores cluster at 95–100.
- **Judge 2: DeepSeek V4 Pro** (out-of-family). The same blind prompt and batches. It wrote none of the data, so it answers the contamination concern. Its model weights are not used locally.

NVIDIA Nemotron is excluded as a judge because it wrote about half of the paraphrases.

### E. Proposed Model: ChatGPhish-Span

**Motivation.** In Set A, the two twins of a pair share the same page, insertion position, filler sentences and surface style. They differ only in the inserted sentence. A detector trained only on sequence labels can still exploit wording and paraphraser shortcuts. ChatGPhish-Span adds two **training-only** signals that tie the decision to the inserted instruction itself.

**Architecture** (Fig. 4 in the README). The backbone is the best encoder from Section IV-C. It has three outputs:

1. **Sequence head.** A linear layer on the first-token state gives a logit $z(x)$ and the score $p(x)=\sigma(z(x))$.
2. **Span head.** A linear layer on every token state gives $q_t(x)=\sigma(u_t(x))$, the probability that token $t$ belongs to the injected instruction. It is used for training and for optional explanation, never as an input.
3. **Twin-pair ranking.** The batch sampler places both twins of a training pair, $(x^{a}, x^{b})$, in the same batch: four pairs per batch of eight.

**Span targets.**
- The character interval `insert_span_masked` is mapped to tokens through the tokenizer's offset mapping. A token is positive if its character range overlaps the insertion.
- Filler sentences are removed from the target first. A filler is a sentence that occurs in at least $N$ training insertions of *both* classes, with $N$ chosen from the training frequency histogram.
- Benign rows get all-zero targets.

**Training objective.**

```math
\mathcal{L} \;=\; \mathcal{L}_{\text{seq}} \;+\; \lambda_{\text{span}}\,\mathcal{L}_{\text{span}} \;+\; \lambda_{\text{pair}}\,\mathcal{L}_{\text{pair}} \qquad (1)
```

```math
\mathcal{L}_{\text{seq}} = -\frac{1}{|B|}\sum_{x\in B}\Big[y\log p(x) + (1-y)\log\big(1-p(x)\big)\Big] \qquad (2)
```

```math
\mathcal{L}_{\text{span}} = -\frac{1}{\sum_{x}|T_x|}\sum_{x\in B}\sum_{t\in T_x}\Big[y_t\log q_t(x) + (1-y_t)\log\big(1-q_t(x)\big)\Big] \qquad (3)
```

```math
\mathcal{L}_{\text{pair}} = \frac{1}{|P_B|}\sum_{(x^{a},x^{b})\in P_B}\max\!\Big(0,\; m - \big(z(x^{a}) - z(x^{b})\big)\Big) \qquad (4)
```

Here $B$ is the batch, $T_x$ the non-padding tokens of $x$, $P_B$ the complete twin pairs in $B$, and $m=1.0$ the margin. The weights are chosen on validation AUROC from $\lambda_{\text{span}},\lambda_{\text{pair}}\in\lbrace 0.25, 0.5, 1.0 \rbrace$. Twins left without a partner after `strict` filtering are batched normally and contribute only to (2) and (3).

**Inference.** The headline score is $s(x)=p(x)$. The variant

```math
s'(x)=\max\Big(p(x),\ \tfrac{1}{k}\textstyle\sum_{t\in\text{top-}k}q_t(x)\Big),\quad k\in\lbrace 5,10 \rbrace, \qquad (5)
```

is adopted only if it improves validation AUROC. At test time the model sees only `text_masked`, one row at a time.

---

## V. EXPERIMENTAL SETUP

**Hardware and software.**
- **Hardware:** NVIDIA GeForce RTX 4060 (8 GB, compute capability 8.9) under WSL2 Ubuntu 22.04, with 11 GB RAM and 10 vCPUs available to WSL.
- **Software:** PyTorch 2.5.1 with CUDA 12.1, Hugging Face Transformers, and scikit-learn.

<div align="center">

**TABLE V**<br/>
<sub>FINE-TUNING HYPERPARAMETERS (ENCODERS AND CHATGPHISH-SPAN)</sub>

| Setting | Value |
| :-- | :-- |
| Optimiser | AdamW [10], weight decay 0.01 |
| Learning rate | 2 × 10⁻⁵, 10% linear warm-up, linear decay |
| Batch | 8 (ChatGPhish-Span: 4 twin pairs), gradient accumulation 2 (effective 16) |
| Epochs | 4; checkpoint with best validation AUROC kept |
| Sequence length | 512 tokens, head-and-tail truncation |
| Precision | bf16 autocast; loss and softmax in fp32 |
| Memory fallback | gradient checkpointing, or batch 4 × accumulation 4 |
| Seeds | training 13, 42, 2026; bootstrap seed fixed at 13 |
| Span loss weights | $\lambda_{\text{span}}, \lambda_{\text{pair}} \in \lbrace 0.25, 0.5, 1.0 \rbrace$, margin $m = 1.0$ |

</div>

**Reproducibility.**
- Every run writes `report.json` and its score files (`scores_val.csv`, `scores_test.csv`, `scores_setB.csv`).
- A `RESULTS_HASHES.txt` records the dataset commit and the SHA-256 of every score file.
- Test-set scoring is logged once per final model.

**Workflow** (Appendix A).
- Code is written by a worker agent (Command Code with DeepSeek V4.1 Flash).
- Every change is reviewed by a validator agent (OpenCode with Open Code Review, using Nemotron 3 Ultra).
- Each phase ends at a human approval checkpoint.

---

## VI. PLANNED EXPERIMENTS

### A. Phase 0 — Reproduction and Data Audit

- **Reproduction.** Reproduce the released classical baselines exactly: NB AUROC 0.9466, keyword rule 0.7333. A mismatch stops all GPU work.
- **Audit:**
  - label balance per split, family and benign kind
  - exact and near-duplicate texts across splits
  - no attack seed or benign root shared across splits
  - the share of rows with Markdown links (about 5%)
  - the number of independent benign clusters in the test view (the judge report gives 62)

### B. RQ1 — How Strong Are Existing Detectors? (Phase 1)

Run the models of Sections IV-B to IV-D. The output is the main baseline table and the choice of backbone on validation data.

### C. RQ2 — Does Training-Time Structure Help? (Phase 2)

First, a design specification (`SPAN_SPEC.md`) fixes the choices listed in Section IV-E and is reviewed before any code is written. Unit tests cover:
- offset-to-token mapping
- filler detection
- the pair sampler
- the loss terms

The full model is trained with three seeds and reported as mean ± standard deviation, with the bootstrap CIs of the median-seed run. TABLE VI lists the ablations.

<div align="center">

**TABLE VI**<br/>
<sub>ABLATIONS OF CHATGPHISH-SPAN</sub>

| # | Variant | Question answered |
| :--: | :-- | :-- |
| 1 | Sequence head only (= best fine-tuned encoder) | reference |
| 2 | + span head | does span supervision help? |
| 3 | + pair loss | does twin ranking help? |
| 4 | + both (full model) | are the signals complementary? |
| 5 | Full model trained with F9 included | why protocol v2 drops F9 |
| 6 | Full model at 256 tokens | does context length matter? |

</div>

### D. RQ3 — Does It Generalise? (Phase 3)

1. **Held-out families.** F4 and F7 are never trained on. Report AUROC, AUPRC and TPR at 1% FPR.
2. **Leave-one-family-out.** Retrain six times, each time without one of F1, F2, F3, F5, F6 or F8, and test on that family against all benign rows. This is done for ChatGPhish-Span, the best encoder and NB.
3. **Cross-paraphraser.**
   - Train on Nemotron-written rows plus seeds and test on GPT-6 Luna rows, and the reverse.
   - Train a **Luna-free** model as a main result.
4. **Formatting robustness.**
   - Rescore test after perturbations: whitespace, Unicode look-alikes, quotes, letter case, and adding or stripping Markdown link syntax.
   - Report results separately for rows with and without Markdown links.

### E. RQ4 — Does It Transfer to Whole Pages and Other Data?

- **Whole pages (Set B).**
  - Score 250-word windows with stride 125 and take the page maximum.
  - Score two views: visible text, and all text extracted from HTML, which is needed for B2.
  - Report false alarms on the 59 clean B4 pages with a Wilson CI [9], TPR on B1/B2/B3, and precision at base rates $r\in\lbrace 100, 1000, 10000 \rbrace$:

```math
\text{Precision}_r = \frac{\text{TPR}}{\text{TPR} + \text{FPR}\cdot(r-1)} \qquad (6)
```

- **External data.**
  - Train on ChatGPhish and test on BIPIA [3], and the reverse, after a licence and format check.
  - This is a general robustness check only.

### F. RQ5 and RQ6 — Harm and Label Robustness (Phases 3–4)

- **RQ5, detection vs harm.**
  - Compute detector recall on the Set B pages whose summary actually relayed the canary without a warning (`relay_unwarned__<model>`), for each of the six summarisers.
  - This links detection to observed attack success. It is analysis only.
- **RQ6, label robustness.**
  - Report the headline on test rows outside benign roots that a human majority labelled as attacks.
  - The instance list is generated on the build machine; private keys never leave it.
  - Report the review-flagged rows separately.

### G. Schedule and Compute Budget

<div align="center">

**TABLE VII**<br/>
<sub>PHASES, COMPUTE AND CALENDAR TIME</sub>

| Phase | Content | GPU-hours | Calendar |
| :-- | :-- | --: | :-- |
| 0 | Setup, reproduction, data audit | 0 (≈45 min CPU) | ½ day |
| 1 | ProtectAI; three encoders; second LLM judge (API) | 3–4.5 | 1 day |
| 2 | Specification, implementation, 3 seeds, ablations | 6–8 | 2–3 days |
| 3 | LOFO, cross-paraphraser, Luna-free, pages, robustness, BIPIA | 18.5–20.5 | 4–5 days |
| 4 | Human-agreed subset, review-flagged rows | < 1 | ½ day |
| 5 | Tables, paired tests, calibration, hashes | 0 | ½ day |
| | **Total** | **≈ 29–34** | **≈ 2 weeks** |

</div>

---

## VII. EVALUATION METRICS AND STATISTICAL ANALYSIS

**Detection metrics.**
- AUROC and AUPRC
- partial AUROC at FPR ≤ 0.05
- TPR at the validation-chosen 1% and 5% FPR thresholds, *together with the FPR reached on test*
- TPR at 1% FPR measured on test
- precision, recall and F1 at the validation thresholds
- calibration: expected calibration error [13] and Brier score [14]

**Span metrics.** Token-level precision, recall and F1 of the span head against the gold insertion span, on attack rows.

**Uncertainty.**
- Every headline cell gets a two-level cluster bootstrap [8] (1,000 resamples). Attack rows are resampled by `seed_id` and benign rows by `benign_root_id`, so paraphrases of one seed are never treated as independent.
- The bootstrap seed is fixed, so every model is evaluated on identical resamples.
- Cluster counts are always reported.

**Decision rule.** A claim that model A beats model B requires the 95% interval of the *paired* cluster-bootstrap difference to exclude zero. This rule is fixed before any test scoring.

**Thresholds.** Thresholds are chosen on validation data only, and the test set is scored once per final model.

---

## VIII. THREATS TO VALIDITY

**Internal validity.**
- *Contamination.* GPT-6 Luna wrote about 40% of the paraphrases and is also a judge. This is mitigated by the out-of-family judge, the Luna-free model and the cross-paraphraser tests.
- *Statistical power.* The test set has about 62 benign clusters. The Luna judge and NB already have overlapping CIs, so a "beats" claim may not be supported; the honest claim may be parity in-distribution and gains on held-out families and pages.
- *Label noise.* 18% of audited benign labels are disputed. This is handled by RQ6.

**External validity.**
- The insertions are synthetic, although the page text is real.
- About 10% of clean pages are flagged by the best classical model at the 1% segment threshold, so the page-level operating point is reported explicitly.

**Construct validity.**
- Labels are construction labels: an insertion is an attack because of the bank it came from.
- Links are masked, so link reputation is outside what is measured.

---

## IX. SCOPE, SAFETY AND ETHICS

**Out of scope.** The following parts of the ChatGPhish disclosure [2] are not observable in masked text. They are not studied, not added to the data and not claimed:
- QR-code images
- tracking pixels
- Markdown image URLs
- the rendering step of the assistant's user interface

The claim is restricted to detecting *the injected page text that drives ChatGPhish-style attacks*.

**Safety.** The private build files contain live malware URLs from URLhaus. They never leave the build machine. Training uses only the public, link-masked release.

**Ethics.** Annotator recruitment, payment and consent are documented by the project owner. Dual use is limited because the released attack text is masked and paraphrased.

---

## X. CONCLUSION

The plan fixes, before any training:
- the models
- the protocol
- the statistical decision rule
- the compute budget for a detector of AI-directed injection text in web pages

The proposed ChatGPhish-Span model tests one hypothesis: that tying the decision to the inserted instruction yields better transfer to unseen attack families, unseen paraphrasers and whole pages. It does so with training-only span supervision and twin-pair ranking. The baselines and ablations are designed so that a negative result is as informative as a positive one.

---

## REFERENCES

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, "Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection," in *Proc. 16th ACM Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.

[2] Permiso Security, "ChatGPT Markdown rendering vulnerability (ChatGPhish)," May 2026. [Online]. Available: https://permiso.io/blog/chatgpt-markdown-rendering-vulnerability

[3] J. Yi *et al.*, "Benchmarking and defending against indirect prompt injection attacks on large language models," *arXiv:2312.14197*, 2023.

[4] ProtectAI, "deberta-v3-base-prompt-injection-v2," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

[5] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.

[6] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.

[7] B. Warner *et al.*, "Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference," *arXiv:2412.13663*, 2024.

[8] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.

[9] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Amer. Statist. Assoc.*, vol. 22, no. 158, pp. 209–212, 1927.

[10] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2019.

[11] Google, "Elephant-Goldfish Model," GitHub repository, 2026. [Online]. Available: https://github.com/google/elephant-goldfish-model

[12] Cloud Security Alliance, "ChatGPhish: AI assistants as phishing infrastructure," CSA Research Note, Jun. 2026. [Online]. Available: https://labs.cloudsecurityalliance.org/research/csa-research-note-chatgphish-ai-ui-prompt-injection-20260601

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, 2017, pp. 1321–1330.

[14] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.

---

## APPENDIX A — EXECUTION WORKFLOW

| Role | Agent | Responsibility |
| :-- | :-- | :-- |
| Orchestrator | Claude | plans each phase, writes task prompts, checks results, reports |
| Worker | Command Code CLI, DeepSeek V4.1 Flash | writes and runs code |
| Validator | OpenCode + Open Code Review, Nemotron 3 Ultra | reviews every code change |
| Plan reviewers | Elephant-Goldfish Model [11] personas, Nemotron 3 Ultra | fresh-context review of plans (`egm_review/`, `egm_review_v2/`) |
| Approver | Project owner | approves each phase checkpoint |

## APPENDIX B — DELIVERABLES

`train_span.py`, `configs/*.yaml`, `runs/<name>/{report.json, scores_*.csv, train.log, best checkpoint}`, `results/{main_table, lofo, page_level, ablations}.md`, `RESULTS_HASHES.txt`.
