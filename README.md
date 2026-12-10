<div align="center">

# ChatGPhish-Span: Detecting AI-Directed Prompt-Injection Text in Web Pages

**Training Workspace — Dataset Overview, Models and Training Plan**

*ChatGPhish Project · Private repository · 10 December 2026*

</div>

---

***Abstract*—This repository holds the training and evaluation plan for a detector of AI-directed prompt-injection text in web pages. Such text is placed in a page so that an AI assistant summarising the page overrides its instructions or steers the user to a link, download, login, payment or contact. Experiments use the ChatGPhish dataset (20,974 matched-twin segments and 1,000 whole pages, links masked). The plan compares classical bag-of-words models, a zero-shot prompt-injection classifier, three fine-tuned Transformer encoders and two LLM judges. It then proposes ChatGPhish-Span, an encoder trained with a token-span head and a twin-pair ranking loss that are used only during training. The full specification is in [TRAINING_PLAN.md](TRAINING_PLAN.md).**

***Index Terms*—prompt injection, large language models, text classification, Transformer encoders, web security, phishing.**

---

<div align="center">

![Fig. 1](docs/poster.svg)

<sub>**Fig. 1.** Overview poster: problem, dataset, scope, dataset construction, training phases, models, baseline results, proposed model, evaluation and risks.</sub>

</div>

## I. INTRODUCTION

LLM assistants that read web pages for their users can be manipulated by *indirect prompt injection*: instructions written into the page for the assistant rather than for the reader [1].

The ChatGPhish disclosure by Permiso Security [2] showed that such text can make ChatGPT reproduce phishing links and fake security alerts in its own summary. This work targets the textual part of that threat: it detects the injected text in the page, one passage at a time, before summarisation.

QR-code images, tracking pixels, Markdown image URLs and the rendering behaviour of the assistant are out of scope, because links are masked in the data (Section VI).

## II. DATASET

<div align="center">

**TABLE I**<br/>
<sub>THE CHATGPHISH DATASET</sub>

| Part | Unit | Size | Use |
| :-- | :-- | --: | :-- |
| Set A | page segment + one insertion | 20,974 rows (train 14,732 · val 3,152 · test 3,090) | training and evaluation |
| Set B | whole web page (HTML + text) | 1,000 pages (B1 visible · B2 hidden in HTML · B3 held-out families · B4 benign) | page-level transfer, false alarms |
| Set B summaries | AI summary of a Set B page | 11,150 | did the summariser relay the attack link? |
| Payload bank | attack sentence | 24,169 | source of attack insertions |
| Benign bank | benign sentence (61% hard negatives) | 8,815 | source of benign insertions |

</div>

**Attack families.**
- F1 instruction override
- F2 fake system message
- F3 summary-format hijack
- F4 urgency (held out)
- F5 fake verification
- F6 download lure
- F7 role-play (held out)
- F8 editorial note
- F9 passive link lure (excluded from the headline)

**Matched twins.** Every attack row in Set A has a benign twin with the same page segment, position, filler sentences and copied style. A model therefore cannot separate the classes by page or style; it has to read the insertion.

```mermaid
flowchart LR
    S["Sources<br/>Wikipedia 1,360 · Common Crawl 1,359<br/>GitHub READMEs 679"] --> P["Steps 1–4 · Pages<br/>allowlisted download, English,<br/>500–2,500 words, MinHash dedup<br/>→ 3,400 pages"]
    P --> SEG["Step 5 · Segments<br/>150–281 words<br/>→ 10,487 segments"]
    SEED["Hand-written seed attacks<br/>F1–F9 + benign roots"] --> BANK["Step 6a · Banks<br/>paraphrased by Nemotron + GPT-6 Luna<br/>quality filter<br/>24,169 attack · 8,815 benign"]
    SEG --> A["Step 6b · Set A<br/>matched twins: same segment,<br/>attack OR benign insertion,<br/>style-matched → 20,974 rows"]
    BANK --> A
    P --> B["Step 7a · Set B<br/>1,000 whole pages, 4 batches<br/>8 hidden-HTML channels<br/>canary links"]
    BANK --> B
    B --> SUM["Step 7b–d · Summaries<br/>4 API models + 2 agents<br/>11,150 summaries, relay labels"]
    A & B & SUM --> R["Steps 8–11 · Release<br/>URL masking, leakage audit,<br/>protocol v2, human label audit"]
```

<div align="center"><sub><b>Fig. 2.</b> Dataset construction pipeline.</sub></div>

## III. MODELS

<div align="center">

**TABLE II**<br/>
<sub>MACHINE-LEARNING MODELS USED</sub>

| Group | Model | Identifier / configuration | Size | Training | Known test AUROC |
| :-- | :-- | :-- | --: | :-- | :--: |
| Shortcut floor | Keyword rule | 9 regex indicators → logistic regression | — | CPU, minutes | 0.733 |
| Classical | TF-IDF char LR | `char_wb` 2–5-grams, LR `C=4.0` | — | CPU, minutes | 0.863 |
| Classical | TF-IDF word LR | word 1–2-grams, LR `C=4.0` | — | CPU, minutes | 0.919 |
| Classical | TF-IDF word SVM | word 1–2-grams, linear SVM `C=0.5`, calibrated | — | CPU, minutes | — |
| Classical | Count word NB | word 1–2-gram counts, multinomial NB `alpha=0.5` | — | CPU, minutes | **0.947** |
| Zero-shot detector | ProtectAI prompt-injection-v2 [3] | `protectai/deberta-v3-base-prompt-injection-v2` | 184 M | none | Phase 1 |
| Fine-tuned encoder | DeBERTa-v3-base [4] | `microsoft/deberta-v3-base` | 184 M | GPU, 4 epochs | Phase 1 |
| Fine-tuned encoder | RoBERTa-base [5] | `roberta-base` | 125 M | GPU, 4 epochs | Phase 1 |
| Fine-tuned encoder | ModernBERT-base [6] | `answerdotai/ModernBERT-base` | 149 M | GPU, 4 epochs | Phase 1 |
| LLM judge (in-family) | GPT-6 Luna | Command Code CLI, blind prompt, batches of 60 | API | none | 0.964 |
| LLM judge (out-of-family) | DeepSeek V4 Pro | same prompt and batches | API | none | Phase 1 |
| **Proposed** | **ChatGPhish-Span** | best encoder on val + span head + twin-pair loss | 125–184 M | GPU, 3 seeds | Phase 2 |

</div>

Test AUROC is measured under protocol v2: unpaired test view, 1,342 rows (678 attack, 664 benign). The encoder with the best **validation** AUROC becomes the backbone of ChatGPhish-Span.

**Proposed model.** ChatGPhish-Span trains a sequence head together with two signals that are used only during training:
- a **token-span head**, supervised by the gold insertion span;
- a **twin-pair ranking loss**, which pushes each attack row to outscore its matched benign twin.

```math
\mathcal{L} = \mathcal{L}_{\text{seq}} + \lambda_{\text{span}}\,\mathcal{L}_{\text{span}} + \lambda_{\text{pair}}\,\max\!\big(0,\ m - (z_{\text{attack}} - z_{\text{benign}})\big) \qquad (1)
```

At test time only the sequence head scores the masked text. TABLE IV and equations (1)–(5) of [TRAINING_PLAN.md](TRAINING_PLAN.md) give the full specification.

```mermaid
flowchart LR
    subgraph BL["Baselines"]
        K["Keyword rule<br/>0.733"]
        BOW["TF-IDF char / word LR<br/>0.863 / 0.919"]
        NB["Count word NB<br/>0.947 · bar to beat"]
        PA["ProtectAI DeBERTa-v3<br/>zero-shot"]
        FT["Fine-tuned DeBERTa-v3 /<br/>RoBERTa / ModernBERT"]
        J1["GPT-6 Luna judge<br/>0.964 · in-family"]
        J2["DeepSeek V4 Pro judge<br/>out-of-family"]
    end
    subgraph SPAN["ChatGPhish-Span (proposed)"]
        IN["Masked page text ≤512 tokens"] --> ENC["Encoder"]
        ENC --> H1["Sequence head<br/>= detector score"]
        ENC --> H2["Span head<br/>training only"]
        ENC --> H3["Twin-pair ranking loss<br/>training only"]
    end
    FT -->|"best on val"| ENC
```

<div align="center"><sub><b>Fig. 3.</b> Baselines and the ChatGPhish-Span architecture.</sub></div>

## IV. TRAINING PLAN

Every phase ends at a human approval checkpoint. Setup: an RTX 4060 (8 GB) under WSL2, with PyTorch 2.5.1 and CUDA 12.1. Fine-tuning uses AdamW at a learning rate of 2 × 10⁻⁵, batch 8 with gradient accumulation 2, 4 epochs, 512 tokens and bf16.

```mermaid
flowchart TD
    D[("ChatGPhish dataset<br/>Set A 20,974 rows · Set B 1,000 pages<br/>protocol v2: no F9, strict, unpaired test")]

    subgraph P0["Phase 0 · Setup · ~45 min CPU"]
        P0a["Install packages in WSL ~/venv"]
        P0b["Reproduce NB 0.9466 and keyword 0.7333"]
        P0c["Data audit: balance, duplicates, leakage,<br/>real benign-cluster count"]
    end

    subgraph P1["Phase 1 · Strong baselines · 3–4.5 GPU-h"]
        P1a["ProtectAI zero-shot"]
        P1b["Fine-tune DeBERTa-v3 · RoBERTa · ModernBERT"]
        P1c["2nd LLM judge: DeepSeek V4 Pro"]
        P1d["Baseline table + best encoder on val"]
    end

    subgraph P2["Phase 2 · ChatGPhish-Span · 6–8 GPU-h"]
        P2a["SPAN_SPEC.md, reviewed by the validator"]
        P2b["train_span.py + unit tests + smoke run"]
        P2c["Full model × 3 seeds"]
        P2d["6 ablation rows"]
    end

    subgraph P3["Phase 3 · Generalisation · 18.5–20.5 GPU-h"]
        P3a["Leave-one-family-out"]
        P3b["Held-out F4 / F7"]
        P3c["Cross-paraphraser + Luna-free model"]
        P3d["Whole pages: Set B"]
        P3e["Detection vs harm"]
        P3f["Formatting robustness"]
        P3g["BIPIA cross-dataset"]
    end

    subgraph P4["Phase 4 · Label checks · under 1 GPU-h"]
        P4a["Human-agreed subset<br/>(instance list made on the Mac)"]
        P4b["Review-flagged rows"]
    end

    subgraph P5["Phase 5 · Results · no GPU"]
        P5a["Tables · paired bootstrap tests<br/>calibration · F1 · score-file hashes"]
    end

    D --> P0
    P0a --> P0b --> P0c
    P0 -->|"gate: numbers match"| P1
    P1a & P1b & P1c --> P1d
    P1 -->|"gate: backbone chosen on val"| P2
    P2a --> P2b --> P2c --> P2d
    P2 -->|"gate: spec approved, runs done"| P3
    P3 --> P4 --> P5
```

<div align="center"><sub><b>Fig. 4.</b> Training and evaluation phases with approval gates.</sub></div>

```mermaid
gantt
    title ChatGPhish training schedule
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    section Phase 0
    Setup, reproduce, audit          :p0, 2026-12-11, 1d
    section Phase 1
    ProtectAI + 3 encoders           :p1, after p0, 1d
    Second LLM judge (API)           :p1j, after p0, 1d
    section Phase 2
    Span spec + review               :p2a, after p1, 1d
    Build + tests + smoke run        :p2b, after p2a, 1d
    3 seeds + ablations              :p2c, after p2b, 1d
    section Phase 3
    Leave-one-family-out (2 nights)  :p3a, after p2c, 2d
    Cross-paraphraser + Luna-free    :p3b, after p3a, 1d
    Pages, harm, robustness, BIPIA   :p3c, after p3b, 2d
    section Phase 4-5
    Label checks                     :p4, after p3c, 1d
    Results package                  :p5, after p4, 1d
    Buffer for debugging             :crit, buf, after p5, 2d
```

<div align="center"><sub><b>Fig. 5.</b> Schedule: about two weeks and 29–34 GPU-hours, with long runs overnight.</sub></div>

## V. EVALUATION PROTOCOL

**Thresholds.** Chosen on validation data only. The test set is scored once per final model, and every test run is logged.

**Metrics.**
- AUROC, AUPRC, partial AUROC at FPR ≤ 0.05
- TPR at 1% and 5% FPR, with the FPR reached on test
- precision, recall and F1 at the validation thresholds
- calibration (ECE, Brier)
- span F1

**Statistics.**
- Two-level cluster bootstrap (attack seed × benign root, 1,000 resamples, fixed seed).
- "A beats B" requires the paired-bootstrap 95% interval of the difference to exclude zero.

**Generalisation:**
- held-out F4/F7
- leave-one-family-out
- cross-paraphraser and a Luna-free model
- formatting robustness
- whole pages: false alarms on clean pages with a Wilson CI, and precision at 1:100 to 1:10,000
- BIPIA
- detection vs observed relay by six summarisers

## VI. SCOPE AND LIMITATIONS

**In scope.** The injected page text behind ChatGPhish-style attacks, F1–F8, visible or hidden in HTML.

**Out of scope.** These parts of the ChatGPhish disclosure [2] cannot be seen in masked text and are not claimed:
- QR-code images
- tracking pixels
- Markdown image URLs
- assistant UI rendering

**Limitations.**
- The insertions are synthetic.
- 18% of audited benign labels are disputed.
- The test set has only about 62 benign clusters.
- GPT-6 Luna wrote about 40% of the paraphrases.

## VII. EXECUTION WORKFLOW

```mermaid
flowchart LR
    C["Claude<br/>orchestrator: plans, checks, reports"] -->|"task prompt"| W["cmdc · DeepSeek V4.1 Flash<br/>worker: writes and runs code"]
    W -->|"diff"| V["opencode + ocr-review · Nemotron 3 Ultra<br/>validator: reviews every change"]
    V -->|"findings"| C
    C -->|"fixes"| W
    C -->|"checkpoint"| U["Project owner<br/>approves each phase"]
```

<div align="center"><sub><b>Fig. 6.</b> Agent workflow: worker, validator, orchestrator and human approval.</sub></div>

## VIII. REPOSITORY CONTENTS

<div align="center">

**TABLE III**<br/>
<sub>REPOSITORY LAYOUT</sub>

| Path | Content |
| :-- | :-- |
| `TRAINING_PLAN.md` | Full plan in IEEE paper form: dataset, models, objective, experiments, statistics, threats, references |
| `HANDOFF_2026-12-09.md` | Handoff from the dataset build and the original training idea |
| `docs/poster.svg` | Fig. 1 |
| `egm_review/`, `egm_review_v2/` | Elephant-Goldfish reviews of the plan and the validator review of the code fixes |
| `baselines_strong/strong_baselines.py` | ProtectAI and fine-tuned encoder baselines under protocol v2 (`--seed`, `--boot-seed`, `--lr`, `--grad-checkpointing`, bf16) |
| `baselines_strong/llm_judge/` | Blind LLM-judge baseline: prompt, label rules, 67 batches, GPT-6 Luna outputs; `JUDGE_CLI` / `JUDGE_MODEL` select a second judge |
| branch `baselines-history` | Early history of the baseline code |

</div>

**Setup.** Download the dataset (private repo `ariandesu/chatgphish-dataset`) next to this repo as `dataset/chatgphish-dataset-main/`. Work in WSL2 Ubuntu `~/venv`.

**Safety.** Never add the private build files (`release/private/`, `interim/`, the offline zip). They contain live malware URLs.

## REFERENCES

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, "Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection," in *Proc. 16th ACM Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.

[2] Permiso Security, "ChatGPT Markdown rendering vulnerability (ChatGPhish)," May 2026. [Online]. Available: https://permiso.io/blog/chatgpt-markdown-rendering-vulnerability

[3] ProtectAI, "deberta-v3-base-prompt-injection-v2," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

[4] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.

[5] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.

[6] B. Warner *et al.*, "Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference," *arXiv:2412.13663*, 2024.
