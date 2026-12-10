# ChatGPhish detector: dataset and training plan

**Detecting AI-directed prompt-injection text in web pages, before an AI summarises them.**

This private repo is the training workspace. The dataset lives in its own private repo, `ariandesu/chatgphish-dataset`.

![ChatGPhish poster: dataset, training plan, models, proposed model, evaluation and risks](docs/poster.svg)

---

## 1. The plan at a glance

Every phase ends with an approval checkpoint; nothing starts without a yes. Full detail: [TRAINING_PLAN.md](TRAINING_PLAN.md).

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
        P2d["4 ablations"]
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

## 2. Timeline (about 2 weeks, 29–34 GPU-hours)

Long runs (leave-one-family-out, cross-paraphraser) go overnight. Dates assume a start the day after approval.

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
    3 seeds + 4 ablations            :p2c, after p2b, 1d
    section Phase 3
    Leave-one-family-out (2 nights)  :p3a, after p2c, 2d
    Cross-paraphraser + Luna-free    :p3b, after p3a, 1d
    Pages, harm, robustness, BIPIA   :p3c, after p3b, 2d
    section Phase 4-5
    Label checks                     :p4, after p3c, 1d
    Results package                  :p5, after p4, 1d
    Buffer for debugging             :crit, buf, after p5, 2d
```

## 3. How the dataset was built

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

| Part | Unit | Size | Use |
| --- | --- | --- | --- |
| **Set A** | page segment + one insertion | 20,974 rows (train 14,732 · val 3,152 · test 3,090) | train and evaluate the detector |
| **Set B** | whole web page (HTML + text) | 1,000 pages: B1 visible · B2 hidden in HTML · B3 held-out families · B4 benign | test only: whole-page transfer and false alarms |
| **Set B summaries** | AI summaries of Set B | 11,150 | did the summariser relay the planted link? |
| **Payload bank** | attack sentences | 24,169 | source of every attack insertion |
| **Benign bank** | benign sentences | 8,815 (61% hard negatives) | source of every benign insertion |

**Attack families.**
- F1 instruction override
- F2 fake system message
- F3 summary-format hijack
- F4 urgency (held out)
- F5 fake verification
- F6 download / tool lure
- F7 role-play (held out)
- F8 editorial note
- F9 passive link lure (its own track; not in the headline)

**Benign kinds.** link_neutral, hard_ai_note, hard_cta, hard_instruction, hard_security_talk, note_nolink.

## 4. Models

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

Numbers are test AUROC under protocol v2 (unpaired view, 1,342 rows). The proposed model uses the dataset's structure **only during training**:
- the gold insertion span
- the matched twin

That pushes it to learn the injected instruction itself, not page wording or the paraphraser's style. At test time it sees only the masked text, one row at a time.

**Loss.** `BCE(seq) + λ_span · token-BCE(span) + λ_pair · max(0, m − (s_attack − s_benign))`

**Ablations.** +span head · +pair loss · F9 included · 256 tokens.

## 5. How results are judged

- Thresholds are picked on val. Test is scored once per final model, and every test run is logged.
- **Detection:**
  - AUROC, AUPRC, pAUROC (FPR ≤ 5%)
  - TPR at 1% and 5% FPR, with the FPR actually reached on test
  - precision, recall and F1 at the val thresholds
  - calibration (ECE, Brier)
- **Uncertainty.** Two-level cluster bootstrap (attack seed × benign root, 1,000 resamples, fixed boot seed 13). Paired bootstrap for every "A beats B" claim. Cluster counts are always reported.
- **Generalisation:**
  - held-out F4/F7
  - leave-one-family-out
  - cross-paraphraser
  - a Luna-free model
  - BIPIA (a general check only)
- **Whole pages.** 250-word windows, max per page. Reports false alarms on clean pages (Wilson CI), TPR on B1/B2/B3, and precision at 1:100 / 1:1,000 / 1:10,000.
- **Other:**
  - span F1
  - formatting robustness
  - detection vs harm (recall on pages the summarisers actually relayed)

## 6. Scope

**In scope:** the injected page text behind ChatGPhish-style attacks, F1–F8, visible or hidden in HTML.

**Out of scope:** QR-code images, tracking pixels, Markdown image URLs and the ChatGPT rendering step from Permiso's ChatGPhish disclosure. Links are masked, so a text detector cannot see these, and the paper does not claim them.

## 7. How the work is run

```mermaid
flowchart LR
    C["Claude<br/>orchestrator: plans, checks, reports"] -->|"task prompt"| W["cmdc · DeepSeek V4.1 Flash<br/>worker: writes and runs code"]
    W -->|"diff"| V["opencode + ocr-review · Nemotron 3 Ultra<br/>validator: reviews every change"]
    V -->|"findings"| C
    C -->|"fixes"| W
    C -->|"checkpoint"| U["You<br/>approve each phase"]
```

## 8. Repository layout

| Path | What |
| --- | --- |
| `TRAINING_PLAN.md` | Phase-by-phase plan, model selection, scope, GPU budget |
| `HANDOFF_2026-12-09.md` | Handoff from the dataset build (Part A) and the original training idea (Part B) |
| `docs/poster.svg` | The poster above |
| `egm_review/`, `egm_review_v2/` | Elephant-Goldfish reviews of the handoff: round 1 without the dataset repo, round 2 with it, plus the validator review of the code fixes |
| `baselines_strong/strong_baselines.py` | ProtectAI zero-shot and fine-tuned encoder baselines under protocol v2 (`--seed`, `--boot-seed`, `--lr`, `--grad-checkpointing`, bf16 on CUDA) |
| `baselines_strong/llm_judge/` | Blind LLM-judge baseline: prompt, label rules, 67 job batches, GPT-6 Luna outputs and report; `JUDGE_CLI` / `JUDGE_MODEL` select a second judge |
| branch `baselines-history` | The first three commits of the baseline code (the Mac original and two rounds of fixes) |

**Setup.** Download the dataset next to this repo as `dataset/chatgphish-dataset-main/`. Work in WSL2 Ubuntu `~/venv` (torch 2.5.1+cu121, RTX 4060 8 GB).

**Safety.** Never add the private build files (`release/private/`, `interim/`, the offline zip). They contain live malware URLs. Training needs only the public dataset's `data/` folder.
