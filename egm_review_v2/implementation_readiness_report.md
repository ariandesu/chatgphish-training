
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
ΓåÆ Read tools/elephant-goldfish-model/agents/implementation_readiness.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/implementation-readiness-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Γ£▒ Glob "**/*" in dataset/chatgphish-dataset-main ┬╖ 100 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/README.md 
ΓåÆ Read dataset/chatgphish-dataset-main/SCHEMA.json 
ΓåÆ Read dataset/chatgphish-dataset-main/DATASHEET.md 
ΓåÆ Read dataset/chatgphish-dataset-main/docs/EVALUATION_PROTOCOL_V2.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/chatgphish_loader.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
! retrying (attempt 2): Provider request failed with HTTP 429: {"status":429,"title":"Too Many Requests"}
ΓåÆ Read dataset/chatgphish-dataset-main/code/step06_07/step10b_protocol_v2.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I have all the context needed. Let me audit the HANDOFF document's Part B against the actual repository code and schema.
Γ£▒ Grep "strong_baselines|llm_judge" in dataset/chatgphish-dataset-main ┬╖ 0 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
! retrying (attempt 2): Provider request failed with HTTP 429: {"status":429,"title":"Too Many Requests"}
Now let me do a thorough audit of Part B against the actual repo. I'll check each claim systematically.
ΓåÆ Read HANDOFF_2026-12-09.md [offset=154, limit=250]
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I have all the information needed. Let me compile the audit findings.

---

## Implementation Readiness Audit: HANDOFF_2026-12-09.md Part B

### Summary
The HANDOFF document's Part B describes a training plan for a ChatGPhish detector on Windows. I have verified its claims against the actual dataset repository (`F:\Chatgphis training\dataset\chatgphish-dataset-main`), including `README.md`, `SCHEMA.json`, `DATASHEET.md`, `docs/EVALUATION_PROTOCOL_V2.md`, `chatgphish_loader.py`, and `code/step06_07/step10b_protocol_v2.py`.

The core data infrastructure **exists and matches** the document's specifications. However, the implementation plan for the proposed model (ChatGPhish-Span) leaves several critical design decisions to the implementer, and key baseline code (`strong_baselines.py`, `llm_judge/`) is acknowledged as missing from the public repo.

---

### Findings

#### Blocker
None. The dataset, loader, schema, and evaluation protocol are all present and consistent with the document.

#### Major

| # | Affected Scope | Finding & Guidance |
|---|----------------|---------------------|
| 1 | **B3ΓÇôB4: `strong_baselines.py` and `llm_judge/`** | The document states (B3 line 230): *"Copy `dataset_build/baselines_strong/strong_baselines.py` and `llm_judge/` from the Mac; they are not in the repo yet."* **These files do not exist in the public repository** (verified by grep). The entire Phase 1 (B4) depends on `strong_baselines.py`'s CLI interface (`--model protectai`, `--model finetune`, `--data-root`, `--out`, `--epochs`, `--batch`, `--grad-accum`) and its metric `cell()` function. The `llm_judge/run_judge.sh` script is also required for the second LLM judge. Without access to the private Mac build folder, the implementer must either obtain these files externally or **reimplement them from scratch**ΓÇöa significant design effort not scoped in the plan. |
| 2 | **B5: ChatGPhish-Span architecture ΓÇö filler detection** | *"Fillers are the few sentences that appear in the insertions of both classes many times; detect them by frequency on the training split."* **No algorithm, frequency threshold, or exact procedure is specified.** The implementer must decide: what counts as "many times" (absolute count? relative frequency?), whether to use n-gram or sentence-level matching, how to handle partial overlaps, and whether to remove detected fillers from `insert_span_masked` before mapping to token offsets. This is a core preprocessing step for the span head targets. |
| 3 | **B5: ChatGPhish-Span architecture ΓÇö `top-k` in test scoring** | *"Either the sequence probability alone (headline) or `max(seq, top-k span mean)`. Choose on val; never on test."* **`k` is undefined.** The implementer must choose `k` (e.g., 1, 3, 5, all span tokens?), whether it's a hyperparameter to tune, and how to compute "span mean" (mean over which tokensΓÇöthe predicted span? the gold span? all non-zero logits?). This directly affects the headline metric. |
| 4 | **B5: ChatGPhish-Span architecture ΓÇö pair sampler & loss** | The document describes a twin-pair ranking loss and a batch sampler that "puts both twins of a pair in the same batch." **No implementation details are given:** how to construct batches of 4 pairs (8 rows) from the training split while respecting `exclude_f9`/`strict` filtering, whether to shuffle pairs or keep order, how to handle the final partial batch, and whether the margin loss uses the sequence-head logits or probabilities. The loss formula `L = BCE(sequence) + ╬╗_span ┬╖ token-BCE(span) + ╬╗_pair ┬╖ margin` uses `margin` as a term but the ranking loss is `max(0, margin ΓêÆ (s_attack ΓêÆ s_benign))`ΓÇöthe document conflates the margin hyperparameter with the loss term. |
| 5 | **B5: ChatGPhish-Span ΓÇö `insert_span_masked` to token mapping** | *"Training targets come from `insert_span_masked` (character offsets in `text_masked`), mapped to tokens with the tokenizer's `offset_mapping`."* **No guidance on handling misalignment:** the character offsets may not align perfectly with token boundaries (e.g., the span starts/ends inside a token). The implementer must decide: include partial tokens? snap to nearest token? use `offset_mapping` with `truncation=True` and handle overflow? This is a known tricky issue in span-based NER/QA. |
| 6 | **B4: `strong_baselines.py` CLI contract** | The example commands assume a specific CLI (`--model protectai|finetune`, `--data-root`, `--out`, `--epochs`, `--batch`, `--grad-accum`, `CHATGPHISH_FINETUNE_BASE` env var). **This interface is not documented anywhere in the repo.** If the implementer must write `strong_baselines.py` themselves (per Finding #1), the CLI design is entirely left to them. |
| 7 | **B7: Human-agreed subset ΓÇö disputed roots list** | *"The Mac build folder has the human labels (`annotation/annotator_*.csv`) and the private keys; generate the list of disputed roots there and copy only the list of `instance_id`s to the PC."* The repo **does contain** `annotation/annotator_1.csv`, `annotator_2.csv`, `annotator_3.csv`, `calibration_annotator_*.csv` (verified), but the **adjudication logic** (how to derive "benign roots that a human majority labelled Attack" from these CSVs) is not specified. The implementer must reconstruct the mapping from annotation items ΓåÆ `instance_id` ΓåÆ `benign_root_id` using the private keys (which are not in the repo). |

#### Nit

| # | Affected Scope | Finding & Guidance |
|---|----------------|---------------------|
| 1 | **B2 line 210: git clone URL** | `git clone https://github.com/ariandesu/chatgphish-dataset.git` points to the **private** repo. The public dataset is at `https://github.com/ariandesu/chatgphish-dataset` (same URL but public access may differ). The README says "Public release repo (private on GitHub)" ΓÇö clarify whether the training PC needs access to the private repo or if the public fork/clone is sufficient. |
| 2 | **B3 line 226: path separator** | Command uses `code\step06_07\step10b_protocol_v2.py` (Windows backslash). The repo uses forward slashes; Python accepts both on Windows, but the `make_all.sh` and other scripts use `/`. Consistency would help. |
| 3 | **B8 line 332: benign root count** | *"Note the cluster counts: test has only 72 benign roots."* The `DATASHEET.md` benign-roots table (lines 460ΓÇô474) sums to **94 test roots** (15+12+9+6+9+6+9+6+13+9). The discrepancy may be because not all bank roots appear in Set A test rows, but the document states it as a fact without source. Verify by running `load_setA("test", metadata=True).benign_root_id.nunique()`. |
| 4 | **B10: `train_span.py` reuse of `strong_baselines.py`** | *"It should reuse `strong_baselines.py`'s loading and metric functions."* Since `strong_baselines.py` doesn't exist in the repo (Finding #1), this is unactionable until that file is obtained or written. The `cell()` function exists in `step10b_protocol_v2.py` and could be reused directly. |
| 5 | **B6.4: `all_text()` location** | *"using `all_text()` in `step10b`"* ΓÇö the function is defined in `step10b_protocol_v2.py` (lines 217ΓÇô226), not in a shared module. The implementer must copy or import it. |
| 6 | **B6.5: `relay_unwarned__<model>` column names** | The exact column names in `setB_test_pages` include the model suffix (e.g., `relay_unwarned__gpt_6_luna`, `relay_unwarned__gemma_3_12b_it`). The document uses a placeholder `<model>`; the implementer must use the actual column names from the data (verified in `SCHEMA.json` lines 449ΓÇô472). |

---

### Standard Compliance Check (Implementation Readiness Standard)

| Requirement | Status | Notes |
|-------------|--------|-------|
| **Zero-Decision Rule** | **FAIL** | Multiple design choices left to implementer: filler detection algorithm, `top-k` value, pair sampler construction, span-target alignment handling, `strong_baselines.py` CLI, human-agreed subset derivation. |
| **Target Scope & File Boundary** | **PARTIAL** | Lists `train_span.py`, `configs/*.yaml`, `runs/<name>/`, `results/*.md`, `RESULTS_HASHES.txt` but does not specify exact file changes to existing repo files (e.g., no modifications to `chatgphish_loader.py` or `step10b_protocol_v2.py` are needed, which is correct). |
| **Actionable Steps** | **PARTIAL** | Environment setup (B2) and baseline reproduction (B3) are actionable. Model implementation (B5) and evaluation phases (B6ΓÇôB7) contain high-level summaries, not precise execution steps. |
| **Test Plan** | **MISSING** | No specific test cases (unit, integration, smoke tests) are defined for the new model code. The document describes evaluation *of the model* but not *testing the implementation*. |

---

### Verdict

**WORKABLE WITH CHANGES**

The dataset, loader, schema, and evaluation protocol are complete and correct. The plan is **workable** for reproducing baselines (Phase 0) and for running the evaluation scripts. However, the **core novel contribution (ChatGPhish-Span in Phase 2)** is **not implementation-ready**: it requires the implementer to make at least 5 significant design decisions (filler detection, `top-k`, pair sampler, span alignment, loss formulation) that the plan does not resolve. Additionally, the strong baselines code (`strong_baselines.py`, `llm_judge/`) is missing from the public repo and must be sourced externally or reimplemented.

**To make this WORKABLE:**
1. Obtain `strong_baselines.py` and `llm_judge/` from the private build folder, or add a Phase 1.5 to implement them with a fully specified CLI and `cell()` function.
2. Convert B5 architecture description into a detailed spec: exact filler detection algorithm (with threshold), exact `top-k` definition, pair sampler pseudocode, span alignment strategy, and loss function with clarified margin usage.
3. Specify the human-agreed subset derivation logic in B7 using the annotation CSVs that exist in the repo.
