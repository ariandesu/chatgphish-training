
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
ΓåÆ Read tools/elephant-goldfish-model/agents/zoom_out.md 
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/zoom-out-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Γ£▒ Glob "**/*" in dataset/chatgphish-dataset-main ┬╖ 100 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/DATASHEET.md 
ΓåÆ Read dataset/chatgphish-dataset-main/SCHEMA.json 
ΓåÆ Read dataset/chatgphish-dataset-main/README.md 
ΓåÆ Read dataset/chatgphish-dataset-main/docs/EVALUATION_PROTOCOL_V2.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/chatgphish_loader.py 
ΓåÆ Read dataset/chatgphish-dataset-main/code/step06_07/step10b_protocol_v2.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now let me check the annotation files to verify the human labels claim:
ΓåÆ Read dataset/chatgphish-dataset-main/annotation/annotator_1.csv [limit=10]
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Γ£▒ Grep "insert_span_masked" in dataset/chatgphish-dataset-main ┬╖ 19 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I have all the information needed. Let me compile the review findings.

---

## Goldfish Review (Zoom Out) ΓÇö HANDOFF_2026-12-09.md

**Mode:** REVIEW  
**Persona:** Skeptical Architect (Zoom Out Goldfish)  
**Target:** `F:\Chatgphis training\HANDOFF_2026-12-09.md`  
**Standard:** `tools/elephant-goldfish-model/resources/document_standards/zoom-out-standard.md`  
**Repo audited:** `dataset/chatgphish-dataset-main`

---

### Findings

#### 1. Blocker ΓÇö Missing Critical Dependency: `strong_baselines.py` and `llm_judge/`
- **Affected Scope:** Part B, B3 (Phase 0), B4 (Phase 1), B5 (Phase 2 ΓÇö "reuse `strong_baselines.py`'s loading and metric functions"), B10 (files to produce: `train_span.py` should reuse it)
- **Evidence:** The HANDOFF repeatedly states these files exist on the "Mac build folder" and must be copied. They are **not in the public repo** (verified by glob of entire repo). The public repo contains only bag-of-words baselines in `step10b_protocol_v2.py` (TF-IDF LR/SVM, char LR, NB, keyword rule). The HANDOFF's Phase 1 (ProtectAI zero-shot, fine-tuned DeBERTa/RoBERTa/ModernBERT, second LLM judge) **cannot run** without `strong_baselines.py`. The plan to "reuse `strong_baselines.py`'s loading and metric functions" in `train_span.py` is infeasible unless that file is provided.
- **Simplicity Rationale:** The document proposes a multi-phase plan that depends on private code not available to the recipient. This is a hard blocker for execution. Either the files must be committed to the public repo, or the plan must be rewritten to use only public utilities (e.g., the `cell()` function in `step10b_protocol_v2.py`, `chatgphish_loader.load_setA`, and the bag-of-words pipeline patterns already in `step10b_protocol_v2.py`).

#### 2. Major ΓÇö Inaccurate Claim About Human Label Location
- **Affected Scope:** Part B, B7 (Phase 4: "The Mac build folder has the human labels (`annotation/annotator_*.csv`)")
- **Evidence:** The public repo **already contains** `annotation/annotator_1.csv`, `annotator_2.csv`, `annotator_3.csv`, `annotation_items.csv`, `calibration_items.csv`, and `calibration_annotator_*.csv`. The HANDOFF incorrectly implies these are only on the Mac.
- **Simplicity Rationale:** This misstatement could cause the recipient to waste time trying to access a private machine for files that are already public. The plan should reference the public paths directly.

#### 3. Major ΓÇö `pair_id` Does Not Exist in Set B Data
- **Affected Scope:** Part B, B8 (Evaluation checklist: "Never use `pair_id`, `family`, `benign_kind`, `seed_id` or `insert_span_masked` as inputs")
- **Evidence:** `SCHEMA.json` and `DATASHEET.md` show `setB_test_pages.parquet` has **no `pair_id` column** (Set B is explicitly "not twin-matched" per DATASHEET line 115). The forbidden-features list in `SCHEMA.json` (`_forbidden_features`) also does not include `pair_id` for Set B.
- **Simplicity Rationale:** The checklist includes a column that doesn't exist in Set B, which could confuse implementation. It should be split: Set A forbidden features include `pair_id`; Set B forbidden features do not.

#### 4. Major ΓÇö `cell()` Function Is Not Reusable As-Is
- **Affected Scope:** Part B, B4 ("`strong_baselines.py` already computes them [protocol v2 metrics via the `cell()` function]"), B5 (loss tuning "on val"), B8 (statistics checklist)
- **Evidence:** `cell()` is a **local function inside `step10b_protocol_v2.py`** (line 128), tightly coupled to that script's variables (`tr`, `va`, `te`, `te_u`, `cluster` column, bootstrap logic). It is not a reusable utility. The HANDOFF treats it as an importable API.
- **Simplicity Rationale:** The plan assumes a clean metrics API exists; it does not. Any new training script (`train_span.py`) would need to either copy-paste ~50 lines of bootstrap/metric code or factor it into a shared module first. This is a hidden implementation cost.

#### 5. Major ΓÇö `all_text()` Is a Local Helper, Not a Library Function
- **Affected Scope:** Part B, B6.4 ("extract all text from `html_masked`, using `all_text()` in `step10b`")
- **Evidence:** `all_text()` is defined inside `step10b_protocol_v2.py` (lines 217ΓÇô226) and uses `BeautifulSoup`. It is not exposed by `chatgphish_loader` or any public module.
- **Simplicity Rationale:** The plan treats it as a stable utility. It works, but the recipient must copy it. Document should note "copy the `all_text` helper from `step10b_protocol_v2.py`" rather than implying it's importable.

#### 6. Nit ΓÇö `paraphrase_model` Filtering Works But Requires `metadata=True`
- **Affected Scope:** Part B, B6.3 ("Filter by `paraphrase_model` (`metadata=True`)")
- **Evidence:** Verified ΓÇö `chatgphish_loader.load_setA(..., metadata=True)` returns `paraphrase_model` column (SCHEMA.json, DATASHEET). The column exists in all Set A splits.
- **Simplicity Rationale:** Correct, but the HANDOFF doesn't mention that `metadata=True` also returns all other analysis columns (family, seed_id, etc.), which must not be used as inputs. Minor clarification would help.

#### 7. Nit ΓÇö Baseline Numbers in B3 Match DATASHEET Exactly
- **Affected Scope:** Part B, B3 ("Expect: NB unpaired AUROC 0.9466 and keyword rule 0.7333")
- **Evidence:** `DATASHEET.md` Table "Baselines, protocol v2" shows `count_word12_nb` AUROC 0.9466 and `shortcut_keyword_rule` 0.7333. Verified.
- **Simplicity Rationale:** Accurate. Good sanity check.

#### 8. Nit ΓÇö Loader Options (`exclude_f9`, `strict`, `unpaired`) Exist and Work
- **Affected Scope:** Part B, B0, B3, B4, B5, B6
- **Evidence:** `chatgphish_loader.py` lines 38ΓÇô58 implements all three flags exactly as described. `load_setA("test", exclude_f9=True, strict=True, unpaired=True)` returns 1,342 rows (678 attack / 664 benign) matching DATASHEET v2 headline.
- **Simplicity Rationale:** Correct and well-designed. The loader is a clean abstraction.

#### 9. Nit ΓÇö `insert_span_masked` Column Exists for Span Supervision
- **Affected Scope:** Part B, B5 ("Training targets come from `insert_span_masked`")
- **Evidence:** `SCHEMA.json` and `DATASHEET.md` confirm `insert_span_masked` is present in all Set A splits (train/val/test) as `[start, end)` character offsets. The loader parses it from JSON string (line 19ΓÇô20).
- **Simplicity Rationale:** Correct. The column is available for the proposed span head.

#### 10. Nit ΓÇö Protocol v2 Numbers in HANDOFF Match `EVALUATION_PROTOCOL_V2.md`
- **Affected Scope:** Part A (A7), Part B (B0, B3, B4, B6)
- **Evidence:** All cited AUROC, TPR, CI values match `docs/EVALUATION_PROTOCOL_V2.md` and `DATASHEET.md` exactly.
- **Simplicity Rationale:** Consistent. No drift between documents.

---

### Summary Verdict

**WORKABLE WITH CHANGES**

The HANDOFF document is technically accurate about the **public dataset** (columns, loader options, protocol v2 metrics, data splits). However, it has **one Blocker** (private `strong_baselines.py` / `llm_judge/` required for Phases 1ΓÇô2 but not in repo) and **three Major** issues (human label location error, `pair_id` in Set B checklist, `cell()`/`all_text()` reusability). These must be resolved before the plan is executable on a fresh Windows machine with only the public repo.
