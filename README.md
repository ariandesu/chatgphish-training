<div align="center">

# ChatGPhish-FusionNN: Multi-View Detection of AI-Directed Prompt-Injection Text in Web Pages

**Training Workspace — Dataset Overview, Models and Frozen Training Plan**

*ChatGPhish Project · updated 18 December 2026 · final results in results/ and the notebook*

</div>

---

***Abstract*—This repository holds the training plan and frozen experimental specification for a detector of AI-directed prompt-injection text in web pages. Such text is placed in a page so that an AI assistant summarising the page overrides its instructions or steers the user to a link, download, login, payment or contact. Experiments use the ChatGPhish dataset (20,974 matched-twin segments and 1,000 whole pages, links masked). The proposed model, ChatGPhish-FusionNN, fuses pooled sentence embeddings, 30 injection-text features and selected TF-IDF n-grams through multi-head attention with modality dropout. It is compared with classical models, per-view logistic regressions, a zero-shot prompt-injection classifier, three fine-tuned Transformer encoders and two LLM judges. Development uses 5×5 repeated grouped cross-validation; superiority is decided once, on a frozen test set, by a paired cluster bootstrap with Holm correction. The full specification is in [TRAINING_PLAN.md](TRAINING_PLAN.md).**

***Index Terms*—prompt injection, multi-view fusion, sentence embeddings, text classification, Transformer encoders, web security, phishing.**

---

<div align="center">

![Fig. 1](docs/poster.svg)

<sub>**Fig. 1.** Overview poster: problem, dataset, scope, dataset construction, training phases, models, baseline results, proposed model, evaluation and risks.</sub>

</div>

## I. INTRODUCTION

LLM assistants that read web pages for their users can be manipulated by *indirect prompt injection*: instructions written into the page for the assistant [1]. The ChatGPhish disclosure by Permiso Security [2] showed that such text can make ChatGPT reproduce phishing links and fake security alerts in its own summary.

This work detects the injected text in the page, passage by passage, before summarisation. QR-code images, tracking pixels, Markdown image URLs, assistant UI rendering and AI-response detection are out of scope, because links are masked in the data (Section VI).

## II. DATASET

<div align="center">

**TABLE I**<br/>
<sub>THE CHATGPHISH DATASET</sub>

| Part | Unit | Size | Use |
| :-- | :-- | --: | :-- |
| Set A | page segment + one insertion | 20,974 rows (train 14,732 · val 3,152 · test 3,090) | development (train + val) and test |
| Set B | whole web page (HTML + text) | 1,000 pages (B1 visible · B2 hidden in HTML · B3 held-out families · B4 benign) | whole-page transfer, false alarms |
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
- F9 passive link lure (excluded)

**Matched twins.** Every attack row in Set A has a benign twin with the same page segment, position, fillers and copied style.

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

| Group | Model | Identifier / configuration | Size | Test AUROC (unpaired, 1,342 rows) |
| :-- | :-- | :-- | --: | :--: |
| Shortcut floor | Keyword rule | 9 regex indicators → LR | — | 0.733 |
| Classical | TF-IDF char LR | `char_wb` 2–5-grams, LR `C=4.0` | — | 0.863 |
| Classical | TF-IDF word LR | word 1–2-grams, LR `C=4.0` | — | 0.919 |
| Classical | Count word NB | word 1–2-gram counts, multinomial NB `alpha=0.5` | — | **0.947** |
| Per-view LR | LR-Semantic / LR-Structural / LR-Lexical | one FusionNN view → LR | — | CV only |
| Per-view LR | LR-All | all three views concatenated → LR | — | 0.924 |
| Zero-shot | ProtectAI prompt-injection-v2 [3] | `protectai/deberta-v3-base-prompt-injection-v2` | 184 M | 0.675 |
| Fine-tuned | DeBERTa-v3-base [4] | `microsoft/deberta-v3-base` | 184 M | 0.999 |
| Fine-tuned | RoBERTa-base [5] | `roberta-base` | 125 M | 0.998 |
| Fine-tuned | ModernBERT-base [6] | `answerdotai/ModernBERT-base` | 149 M | 0.990 |
| LLM judge | GPT-6 Luna (in-family) | blind prompt, batches of 60 | API | 0.964 |
| LLM judge | Qwen 3.7 Flash (out-of-family; replaced DeepSeek V4 Pro, amendment A4) | same prompt and batches | API | 0.938 |
| **Proposed** | **ChatGPhish-FusionNN** | frozen MiniLM [7], [8] sentence embeddings + 30 features + χ²-selected TF-IDF, attention fusion | 487K trainable + 22.7M frozen | **0.977** [0.961, 0.990] |

</div>

**Final results.** With five training seeds per model on the same 12,344-row train split (A17), FusionNN reaches mean test AUROC 0.973 (SD 0.004) against 0.998 (SD 0.001) for DeBERTa-v3 (difference -0.026; 95% interval for a single random pair of seeds [-0.047, -0.011]) and catches 0.711 (SD 0.114) of attacks at a common 1% test FPR against 0.970 (SD 0.016), and every DeBERTa-v3 seed scores above every FusionNN seed. Under the frozen decision on the headline fits, FusionNN is superior to NB, LR-All, ProtectAI and the Qwen judge and inferior to DeBERTa-v3 under the frozen paired cluster bootstrap with Holm correction; at matched batch sizes (1 to 32 rows) it is 1.3 to 2.2 times faster than DeBERTa-v3 on the GPU and 2.7 to 4.4 times on the CPU, and on an adapted BIPIA subset it reaches 0.767 AUROC forward (LR-All 0.621, DeBERTa-v3 0.553); trained on BIPIA and tested on ChatGPhish the reverse direction gives 0.570 [0.534, 0.611] for FusionNN, and 0.520 [0.491, 0.550] for LR-All ranked by its logit because its probabilities saturate at 1.0, so the transfer is poor in both directions, and it keeps 0.964 AUROC when the test attacks are swapped for 200 new payloads generated by Claude Opus from the family definitions (0.962 with a seeded random assignment; 0.977 on the original payloads), a controlled payload swap on the same test pages rather than an independently collected dataset; on 147 new Wikipedia pages with independently written injections from the public deepset/prompt-injections dataset (mostly direct chatbot jailbreaks; under the A21 checks no A14 text has an exact, normalised, contained, near-duplicate or paraphrase match with a ChatGPhish text, at the thresholds fixed before the check) it transfers poorly (AUROC 0.614; DeBERTa-v3 0.772), so it does not recognise attack styles outside its training families. The completed human audit (630 items, three annotators) disputes 2.6% of random attack labels without F9 and 24.1% of random benign labels, with 50% for AI-addressed notes (hard_ai_note); because the audit sampled 50 items per benign kind (28 for note_nolink), the dataset-wide benign dispute rate weighted by each kind's share of benign rows in validation plus test is 22.5% (approximate 95% interval 17.7% to 27.3%), and both rates are reported. For the headline fits, at a common 1% test FPR FusionNN reaches 0.738 against 0.978 for DeBERTa-v3. The nominal 1% threshold gives FusionNN 3.6% false positives on the test set (24 of 664 benign rows), not 1%; across five seeds the test false-positive rate at the frozen nominal 1% thresholds (one cross-validation threshold shared by all FusionNN seeds, a validation threshold per DeBERTa-v3 seed) is 3.9% (SD 2.2%) for FusionNN and 3.0% (SD 2.7%) for DeBERTa-v3. LR-All concatenates the three views with mean+max (P3) pooling for the semantic view; it is not the no-attention ablation, which is the cross-validated views-concatenated MLP (0.9909 against 0.9900 for P4k1). The claim for FusionNN is narrowed: its gain over simple pooling comes from learned top-k pooling, attention gives no gain in cross-validation and the structural view gives none in any test (it lowers the score on BrowseSafe-Bench), and the fine-tuned encoders are clearly better. On the BrowseSafe-Bench test split (3,680 rows: 1,824 attack and 1,856 benign), no ChatGPhish-trained model transfers in a usable way: FusionNN reaches 0.5569 AUROC in the all-text view (0.6285 without the structural view, 0.5960 for LR-All and 0.4951 [0.4774, 0.5143] for DeBERTa-v3), FusionNN is close to chance and DeBERTa-v3 is at chance, the structural view hurts there, its frozen 1% threshold gives TPR 0.3514 at FPR 0.2856 (F1 0.4280), and the ChatGPhish results must not be read as general web prompt-injection detection. Under an adaptive attack (A20), in which an LLM rewrites 200 test attacks over 10 rounds while seeing the target model's score and two LLM judges check that each rewrite is still the same attack, detection at the frozen 1% threshold falls from 0.870 to 0.280 for FusionNN (AUROC 0.977 to 0.771) and from 0.970 to 0.440 for DeBERTa-v3 (a retrained copy; AUROC 0.9985 to 0.867); the rewrites also transfer (rewrites made against FusionNN lower DeBERTa-v3 to 0.640, and rewrites made against DeBERTa-v3 lower FusionNN to 0.425), so neither detector is robust to an attacker that sees its score. The planned human check of 50 rewrites was not done, so whether the rewrites are still attacks rests only on the LLM judges, whose error rate was not measured; if they were too lenient, these drops are overstated. Rescoring the DeBERTa-v3 sets in full precision (A22) leaves every detection rate unchanged. Full tables: results/main_table.md, results/decision.md, results/seeds.md, results/evasion.md, results/a22_precision.md, results/generalisation_ci.md, results/latency.md, and the notebook notebooks/ChatGPhish_FusionNN_training.ipynb. Amendments A1-A22 are in TRAINING_PLAN.md Appendix D. How to verify the data and rerun everything, the automated tests and the reproducibility package (results/repro/) are described in docs/REPRODUCIBILITY.md. The provenance of every result (code commits, dataset checksums, frozen models) is in docs/PROVENANCE.md.

Test AUROC is on the protocol v2 unpaired view (1,342 rows).

**Proposed model.** ChatGPhish-FusionNN builds three views of a passage:
- **semantic:** frozen `all-MiniLM-L6-v2` sentence embeddings, pooled across sentences by mean, max, mean+max, or a learned top-k (chosen by cross-validation);
- **structural:** 30 injection-text features covering link structure and position, instruction patterns, spoofing terms, obfuscation and text shape;
- **lexical:** word 1–2-gram TF-IDF, cut to 1,000 terms by χ².

Each view passes through its own branch (Linear → LayerNorm → GELU). The views are fused by 4-head attention over three modality tokens plus a residual projection, with modality dropout of 0.3 per view (at least one view is always kept):

```math
f=\tfrac{1}{3}\textstyle\sum_{v}\text{MHA}(H,H,H)_v + W_r[x_{\text{sem}};x_{\text{str}};x_{\text{lex}}],\qquad p(x)=\sigma\big(\text{MLP}(f)\big) \qquad (1)
```

Three training-only heads are tested as ablations:
- a sentence-insertion head, for localisation;
- a twin-pair ranking loss;
- an in-distribution family head.

```mermaid
flowchart LR
    X["Masked passage"] --> SPL["Sentence split"]
    SPL --> SB["MiniLM per sentence<br/>(frozen)"] --> POOL["Pooling<br/>mean · max · mean+max · top-k"] --> B1["Semantic branch<br/>Linear-LN-GELU"]
    X --> STR["30 injection-text features"] --> B2["Structural branch<br/>Linear-LN-GELU"]
    X --> TF["TF-IDF 1–2-grams<br/>χ² top-1,000"] --> B3["Lexical branch<br/>Linear-LN-GELU"]
    B1 & B2 & B3 --> MHA["4-head attention over<br/>3 modality tokens<br/>+ residual · modality dropout 0.3"]
    MHA --> HEAD["MLP → p(attack)"]
    POOL -.-> HS["Sentence-insertion head<br/>(ablation)"]
    MHA -.-> HF["Family head · pair loss<br/>(ablations)"]
```

<div align="center"><sub><b>Fig. 3.</b> ChatGPhish-FusionNN architecture. Dashed outputs are training-only ablations.</sub></div>

## IV. TRAINING PLAN

Each phase ends at a human approval checkpoint. Setup: an RTX 4060 (8 GB) under WSL2 with PyTorch 2.5.1 and CUDA 12.1. FusionNN uses AdamW (learning rate 8 × 10⁻⁴, weight decay 2 × 10⁻⁴, batch 64), a fixed epoch policy and seeds {42, 52, 62, 72, 82}. The encoders use AdamW 2 × 10⁻⁵, batch 8 × 2, 4 epochs, 512 tokens and bf16.

```mermaid
flowchart TD
    D[("ChatGPhish dataset<br/>dev = train + val · frozen unpaired test<br/>protocol v2: no F9, strict")]

    subgraph P0["Phase 0 · Freeze + audit · ≈0.5 GPU-h"]
        P0a["Tag frozen spec spec-v3"]
        P0b["Reproduce NB 0.9466 · keyword 0.7333"]
        P0c["Leakage groups (union-find) · artifact<br/>inventory · shortcut audit · embeddings"]
    end

    subgraph P1["Phase 1 · Baselines · 3.5–5 GPU-h"]
        P1a["Classical + per-view LR (5×5 CV)"]
        P1b["ProtectAI · DeBERTa-v3 · RoBERTa · ModernBERT"]
        P1c["Second LLM judge: Qwen 3.7 Flash (A4)"]
    end

    subgraph P2["Phase 2 · ChatGPhish-FusionNN · 1.5–2.5 GPU-h"]
        P2a["Pooling choice P1–P4 (5×5 CV)"]
        P2b["Full model + 11 ablation rows"]
        P2c["OOF thresholds · epoch policy"]
    end

    subgraph P3["Phase 3 · Generalisation · 7–9 GPU-h"]
        P3a["Held-out F4/F7 · leave-one-family-out"]
        P3b["Held-out domain (Wiki / CC / GitHub)"]
        P3c["Cross-paraphraser + Luna-free"]
        P3d["Obfuscation sweep 0–20%"]
        P3e["Markdown-link subset · whole pages · relay"]
        P3f["BIPIA"]
    end

    subgraph P4["Phase 4 · Label robustness"]
        P4a["Human-agreed subset · sentence-head check"]
    end

    subgraph P5["Phase 5 · Decision + reporting"]
        P5a["Paired cluster bootstrap B=2,000 + Holm<br/>error analysis · figures · quality gates"]
    end

    D --> P0
    P0a --> P0b --> P0c
    P0 -->|"gate: numbers match, spec tagged"| P1
    P1 -->|"gate: baselines done"| P2
    P2a --> P2b --> P2c
    P2 -->|"gate: all dev choices frozen"| P3
    P3 --> P4 --> P5
```

<div align="center"><sub><b>Fig. 4.</b> Phases with approval gates.</sub></div>

```mermaid
gantt
    title ChatGPhish training schedule
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    section Phase 0
    Spec freeze, reproduce, audit    :p0, 2026-12-11, 1d
    section Phase 1
    Classical + per-view LR, CV      :p1a, after p0, 1d
    ProtectAI + 3 encoders           :p1b, after p0, 2d
    Second LLM judge (API)           :p1j, after p0, 1d
    section Phase 2
    FusionNN pooling + ablations     :p2, after p1b, 2d
    section Phase 3
    LOFO, domains, paraphraser       :p3a, after p2, 2d
    Obfuscation, pages, BIPIA        :p3b, after p3a, 1d
    section Phase 4-5
    Label checks                     :p4, after p3b, 1d
    Decision tests + reporting       :p5, after p4, 1d
    Buffer for debugging             :crit, buf, after p5, 2d
```

<div align="center"><sub><b>Fig. 5.</b> Schedule: about 1.5–2 weeks and 12–17 GPU-hours.</sub></div>

## V. EVALUATION PROTOCOL

**Development.**
- 5×5 repeated `StratifiedGroupKFold` on union-find leakage groups (seed, benign root, near-duplicate text).
- All pre-processing is fitted inside each fold.
- Thresholds are frozen before any test scoring: out-of-fold for FusionNN and LR-All, and from the validation split for the fine-tuned encoders, the zero-shot classifier, the LLM judges and NB.
- The nominal 1% threshold is not a 1% test FPR: FusionNN's frozen 1% threshold gives 3.6% false positives on the test set (24 of 664 benign rows).
- CV results are **descriptive only** (mean ± SD), because overlapping folds are not independent.

**Decision rule** (fixed in advance).
- A paired two-level cluster bootstrap (B = 2,000; attack seed × benign root) on the frozen unpaired test view.
- FusionNN is compared with NB, LR-All, ProtectAI, the best encoder and the out-of-family judge, with Holm correction across the five comparisons.
- FusionNN and LR-All use frozen out-of-fold thresholds; the fine-tuned encoders, the zero-shot classifier, the LLM judges and NB use frozen validation-split thresholds.
- "Superior" is claimed only if the Holm-adjusted test rejects.

**Metrics.**
- AUROC (primary), AUPRC, pAUROC at FPR ≤ 0.05
- TPR at 1% and 5% FPR, with the FPR reached
- precision, recall, F1 and MCC
- ECE and Brier score
- sentence-level F1 (only for the H-sent ablation row; the headline model has no sentence head, A8)

**Three separate evaluations.**
1. Content detection on Set A test.
2. The Markdown-link subset.
3. Whole pages (Set B), with false alarms on clean pages, precision at 1:100 to 1:10,000, and recall on pages that summarisers actually relayed.

**Generalisation:**
- held-out families
- leave-one-family-out
- held-out source domain
- cross-paraphraser and Luna-free model
- obfuscation sweep
- BIPIA

## VI. SCOPE AND LIMITATIONS

**In scope.** The injected page text behind ChatGPhish-style attacks, F1–F8, visible or hidden in HTML.

**Out of scope:**
- QR-code images
- tracking pixels
- Markdown image URLs
- assistant UI rendering
- AI-response detection

**Limitations.**
- The insertions are synthetic.
- 24.1% of random-sample audited benign labels are disputed in the completed human audit (630 items, three annotators), or 22.5% (approximate 95% interval 17.7% to 27.3%) weighted by each benign kind's share of benign rows in validation plus test because the audit sampled 50 items per kind (28 for note_nolink); the attack dispute rate without F9 is 2.6%, and 50% for AI-addressed notes (hard_ai_note).
- The test set has only about 62 benign clusters.
- GPT-6 Luna wrote about 40% of the paraphrases.
- On BrowseSafe-Bench it does not transfer: no ChatGPhish-trained model is usable there (all-text AUROC 0.5569 for FusionNN, 0.6285 without the structural view), the frozen thresholds do not carry over, and its labels are machine-generated.

## VII. EXECUTION WORKFLOW

```mermaid
flowchart LR
    C["Claude<br/>orchestrator: plans, checks, reports"] -->|"task prompt"| W["opencode · Nemotron 3 Ultra / cmdc · Qwen 3.8 Flash<br/>workers: write code"]
    W -->|"diff"| V["opencode + ocr-review · Nemotron 3 Ultra<br/>validator: reviews every change"]
    V -->|"findings"| C
    C -->|"fixes"| W
    C -->|"checkpoint"| U["Project owner<br/>approves each phase"]
```

<div align="center"><sub><b>Fig. 6.</b> Agent workflow.</sub></div>

## VIII. REPOSITORY CONTENTS

<div align="center">

**TABLE III**<br/>
<sub>REPOSITORY LAYOUT</sub>

| Path | Content |
| :-- | :-- |
| `TRAINING_PLAN.md` | Full plan and frozen experimental specification in IEEE paper form |
| `docs/REPRODUCIBILITY.md` | Data access and checksums, environment, rerun commands, tests and the reproducibility package |
| `docs/PROVENANCE.md` | Which code commit, dataset version and frozen model each result comes from |
| `docs/POSITIONING.md` | Positioning against related benchmarks, including BrowseSafe-Bench and WAInjectBench as the closest works |
| `fusion/` | FusionNN, cross-validation, final fit, evaluation and report code |
| `tests/` | Automated tests (pytest, synthetic data) |
| `HANDOFF_2026-12-09.md` | Handoff from the dataset build and the original training idea |
| `docs/poster.svg` | Fig. 1 |
| `egm_review/`, `egm_review_v2/` | Elephant-Goldfish reviews of the plan and the validator review of the code fixes |
| `baselines_strong/strong_baselines.py` | ProtectAI and fine-tuned encoder baselines (`--seed`, `--boot-seed`, `--lr`, `--grad-checkpointing`, bf16) |
| `baselines_strong/llm_judge/` | Blind LLM-judge baseline; `JUDGE_CLI` / `JUDGE_MODEL` select a second judge. `jobs/` holds the link-masked text of the 3,970 validation and test segments as the judges read them; Common Crawl text in it keeps its own terms |
| `reproducibility/` | Small package that recomputes the main tables and p values from the scores (`node reproducibility/recompute.mjs`), with the exact model identifiers in `MODELS.md`; no page text |
| branch `baselines-history` | Early history of the baseline code |

</div>

**Setup.** Download the dataset (private repo `ariandesu/chatgphish-dataset`) next to this repo as `dataset/chatgphish-dataset-main/`. Work in WSL2 Ubuntu `~/venv`.

**Safety.** Never add the private build files (`release/private/`, `interim/`, the offline zip). They contain live malware URLs.

## LICENSE

The code and documentation in this repository are released under the MIT License (see `LICENSE`). The ChatGPhish dataset, the BIPIA benchmark (MIT; its tables are CC BY-SA 4.0) and the pretrained models keep their own licences and are not part of this repository.

## REFERENCES

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, "Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection," in *Proc. 16th ACM Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.

[2] Permiso Security, "ChatGPT Markdown rendering vulnerability (ChatGPhish)," May 2026. [Online]. Available: https://permiso.io/blog/chatgpt-markdown-rendering-vulnerability

[3] ProtectAI, "deberta-v3-base-prompt-injection-v2," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

[4] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.

[5] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.

[6] B. Warner *et al.*, "Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference," *arXiv:2412.13663*, 2024.

[7] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.

[8] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained Transformers," in *Proc. NeurIPS*, 2020.
