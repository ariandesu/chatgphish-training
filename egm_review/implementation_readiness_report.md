
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
! retrying (attempt 2): Provider request failed with HTTP 429: {"status":429,"title":"Too Many Requests"}
ΓåÆ Read tools/elephant-goldfish-model/agents/implementation_readiness.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/implementation-readiness-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I'll analyze Part B of the handoff document against the Implementation Readiness Standard. Let me systematically review each section.
Γ£▒ Grep "^## B" in HANDOFF_2026-12-09.md ┬╖ 13 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
# Implementation Readiness Audit: Part B (Training Plan)

## Findings

### 1. Blocker ΓÇö Missing Target Scope & File Boundary (B5, B6, B10)

**Affected Scope**: Phase 2 (ChatGPhish-Span model), Phase 3 (Generalisation tests), B10 Files to produce

**Finding**: The plan lists *some* output files in B10 (`train_span.py`, `configs/*.yaml`, `runs/<name>/`, `results/*.md`) but does **not** provide an explicit, exhaustive list of repository-relative file paths to be created or modified for Phase 2 and Phase 3 implementation. Critical omissions:
- No path for the twin-pair batch sampler implementation
- No path for the span head module (token classification head)
- No path for the custom loss function (BCE + ╬╗_span┬╖token-BCE + ╬╗_pair┬╖margin)
- No path for the `insert_span_masked` ΓåÆ token offset mapping utility
- No path for filler-sentence detection logic (frequency-based on train split)
- No path for LOFO retraining orchestration (6├ù full retrains)
- No path for cross-paraphraser split logic (`paraphrase_model` filtering)
- No path for Set B page-level windowing (250-word stride 125, `all_text()` extraction)
- No path for detection-vs-harm linkage (`relay_unwarned__<model>` columns)

The standard requires "explicit list of exact repository-relative file paths... suitable for enforcing a Phase 5 write allowlist." This is absent.

---

### 2. Blocker ΓÇö Zero-Decision Rule Violations: Architecture & Training Details Left to Implementer (B5)

**Affected Scope**: Phase 2 ΓÇö ChatGPhish-Span model (lines 254ΓÇô294)

**Finding**: Multiple critical design decisions are **not** pre-determined:

| Decision Required | Document Text | Why It Fails Zero-Decision Rule |
|-------------------|---------------|--------------------------------|
| **Span head architecture** | "Token span head. It tags the tokens of the inserted attack." | No specification of head type (linear, CRF, BiLSTM+CRF), number of layers, hidden size, dropout, or tagging scheme (BIO, BIOES, binary). |
| **Filler detection algorithm** | "Fillers are the few sentences that appear in the insertions of both classes many times; detect them by frequency on the training split." | No threshold, no definition of "sentence" (spaCy? NLTK? `nltk.sent_tokenize`?), no handling of near-duplicates, no spec for whether to use train-only or train+val frequency. |
| **`insert_span_masked` ΓåÆ token mapping** | "Training targets come from `insert_span_masked` (character offsets in `text_masked`), mapped to tokens with the tokenizer's `offset_mapping`." | No handling of: (a) offsets falling inside a token, (b) offsets spanning multiple tokens, (c) subword tokenization mismatches, (d) what to do when mapping yields zero tokens. |
| **Twin-pair batch sampler** | "The batch sampler puts both twins of a pair in the same batch... Both twins come from the train split." | No specification of: (a) batch size per pair (2? 4?), (b) what to do when dataset size isn't divisible, (c) whether to shuffle pairs or keep order, (d) how to handle pairs where one twin is filtered out. |
| **Loss hyperparameters** | "Start with ╬╗_span = 0.5, ╬╗_pair = 0.5, margin = 1.0, and tune ╬╗ on val." | "Tune ╬╗ on val" leaves the tuning procedure (grid? random? Bayesian?), search space, and selection criterion (AUROC? pAUROC?) to the implementer. |
| **Test-time scoring** | "Either the sequence probability alone (headline) or `max(seq, top-k span mean)`. Choose on val; never on test." | No definition of `top-k` (k=?), no specification of `span mean` (mean over all predicted attack tokens? max token prob? mean of top-k token probs?). |
| **Ablation 5 (F9 included)** | "Full model trained with F9 included (shows why protocol v2 drops it)." | No spec for whether this uses `exclude_f9=False` in data loading or a different data split entirely. |
| **Ablation 6 (256 tokens)** | "Full model at 256 tokens (does context length matter?)." | No spec for whether this means truncation, sliding window, or a separate training run with `max_length=256`. |

---

### 3. Major ΓÇö Phase 3 Generalisation Tests Lack Actionable Steps (B6)

**Affected Scope**: Phase 3 (lines 295ΓÇô317)

**Finding**: Each sub-task describes *what* to do but not *how* to implement it in code:

1. **LOFO (line 297ΓÇô299)**: "Retrain the full model 6 times, each time without one in-distribution family... This takes about 4ΓÇô5 hours per model, so run it overnight." ΓÇö No script path, no data filtering logic (how to exclude a family: by `family` column? `seed_id`?), no automation for 6├ù training loop.

2. **Cross-paraphraser (lines 301ΓÇô303)**: "Train on Nemotron-written rows plus seeds, then test on GPT-6 Luna rows... Filter by `paraphrase_model` (`metadata=True`)." ΓÇö No spec for where `metadata=True` comes from (which file/column), no code structure for the two directional runs.

3. **Page level (lines 304ΓÇô310)**: "Score 250-word windows with stride 125... For B2, extract all text from `html_masked`, using `all_text()` in `step10b`." ΓÇö No implementation of windowing (sentence-aware? token-aware?), no `all_text()` function signature or location, no calibration procedure for "val segment FPR maps to target page FPR."

4. **Detection vs harm (lines 311ΓÇô314)**: "Use the `relay_unwarned__<model>` columns in `setB_test_pages`." ΓÇö No spec for which file contains these columns, no join key, no analysis code structure.

5. **Cross-dataset (line 316)**: "Train on ChatGPhish, then test on one public prompt-injection set. Also train on that set and test on ChatGPhish." ΓÇö No named public dataset, no data format harmonization plan, no code structure.

---

### 4. Major ΓÇö Phase 4 Label-Robustness Checks Missing Implementation Details (B7)

**Affected Scope**: Phase 4 (lines 318ΓÇô324)

**Finding**: 
- "Generate the list of disputed roots there and copy only the list of `instance_id`s to the PC" ΓÇö No script, no disputation criteria (majority vote? unanimous?), no file format for the copied list.
- "Report the review-flagged (description-style) rows apart. They are already excluded by `strict`." ΓÇö No spec for how to identify these rows programmatically (which column: `review_flag`? `payload_review_flag`?), no separate reporting code.

---

### 5. Major ΓÇö B10 Files to Produce Is Incomplete and Non-Exhaustive

**Affected Scope**: B10 (lines 347ΓÇô355)

**Finding**: The listed files cover only ~30% of what Phase 2ΓÇô3 actually require. Missing from the allowlist:
- `data_utils/span_targets.py` (offset mapping + filler detection)
- `data_utils/twin_sampler.py` (pair batch sampler)
- `models/span_head.py` (token classification head)
- `models/losses.py` (composite loss with ╬╗ tuning)
- `training/train_span.py` (main training loop ΓÇö listed but no internal module deps)
- `eval/lofo.py`, `eval/cross_paraphraser.py`, `eval/page_level.py`, `eval/detection_vs_harm.py`, `eval/cross_dataset.py`
- `eval/label_robustness.py` (human-agreed + contested)
- `configs/span_base.yaml`, `configs/span_ablation_*.yaml` (one per ablation)

The standard requires this list to be "suitable for enforcing a Phase 5 write allowlist without unapproved adjacent refactors." The current list fails this.

---

### 6. Major ΓÇö No Test Plan (Happy Path + Edge Cases)

**Affected Scope**: Entire Part B

**Finding**: The document contains **zero** test cases. The standard requires: "Specific test cases (happy path and edge cases) that must be implemented." Required but absent:
- Unit tests for `insert_span_masked` ΓåÆ token mapping (exact match, partial overlap, no overlap, subword boundary)
- Unit tests for filler detection (frequency threshold boundary, empty insertions)
- Unit tests for twin-pair sampler (odd dataset size, missing twin, shuffle determinism)
- Unit tests for composite loss (╬╗=0 reduces to BCE, gradient flow through all terms)
- Integration smoke test (`--limit 256` mentioned but no assertions)
- Regression tests for each ablation configuration
- Property tests for Set B windowing (coverage, no gaps, stride correctness)

---

### 7. Nit ΓÇö B4 Phase 1 References Non-Existent Files

**Affected Scope**: B4 (lines 232ΓÇô253)

**Finding**: 
- "Copy `dataset_build/baselines_strong/strong_baselines.py` and `llm_judge/` from the Mac; they are not in the repo yet." ΓÇö This instructs the implementer to manually copy files from another machine, which violates reproducibility. The plan should either: (a) include these in the repo, or (b) provide exact download/copy commands with checksums.

---

### 8. Nit ΓÇö B2 Windows Setup Mentions WSL2 Fallback Without Decision

**Affected Scope**: B2 (line 205ΓÇô206)

**Finding**: "If QLoRA fails, run that part in **WSL2 Ubuntu**... or skip the LLM track." ΓÇö This leaves a runtime architectural decision (WSL2 vs native vs skip) to the implementer at execution time. The plan should pick one and document the exact WSL2 setup if chosen.

---

## Verdict

**NOT WORKABLE**

The plan fails the Implementation Readiness Standard on multiple Blocker and Major findings. It leaves critical architectural decisions (span head design, filler detection, offset mapping, pair sampler, loss tuning, test-time scoring) to the implementer, lacks an exhaustive file boundary, provides no test plan, and Phases 2ΓÇô3 are described at a conceptual level without actionable implementation steps. A competent engineer unfamiliar with the codebase **cannot** execute this plan and produce correct changes on the first attempt without making independent design choices.
