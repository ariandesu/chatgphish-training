
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/agents/zoom_out.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/zoom-out-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I'll audit the target document against the Zoom-Out Standard. Let me analyze it thoroughly.
ΓåÆ Read HANDOFF_2026-12-09.md [offset=250, limit=150]
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I'll provide my audit findings against the Zoom-Out Standard.

---

## Audit Findings: HANDOFF_2026-12-09.md

### Blocker Findings

**1. Over-engineered model architecture (B5: Phase 2 ΓÇö ChatGPhish-Span)**
- **Affected Scope**: Section B5, lines 254ΓÇô294
- **Simplicity Rationale**: The proposed model introduces three heads (sequence, token span, twin-pair ranking) with a composite loss `L = BCE + ╬╗_span┬╖token-BCE + ╬╗_pair┬╖margin`, custom batch sampler for twin pairs, character-to-token offset mapping via `offset_mapping`, and a frequency-based filler detection heuristic. At test time, only the sequence head is used ΓÇö the span head and pair loss are training-only auxiliaries. This is a **lot of machinery for a detector whose headline claim is "beats strong baselines on unseen attack families."** The token span head in particular requires: (a) mapping `insert_span_masked` character offsets to tokens, (b) detecting filler sentences by frequency on the training split, (c) zeroing benign-row tags. The twin-pair ranking loss requires a custom batch sampler that pairs twins. All this complexity must be implemented, debugged, and maintained, yet contributes only indirectly to the final score. A simpler alternative: use the twin structure for contrastive learning at the embedding level (e.g., InfoNCE on CLS tokens) without a token-level head, or just rely on the matched-twin data augmentation that the dataset already provides.

**2. Premature hyperparameter commitments (B5: Loss & Training recipe)**
- **Affected Scope**: Section B5, lines 274ΓÇô285
- **Simplicity Rationale**: The document specifies `╬╗_span = 0.5, ╬╗_pair = 0.5, margin = 1.0` as starting points and says "tune ╬╗ on val" without defining the search space or criteria. It also fixes epochs=4, lr=2e-5, batch=8, accumulation=2, seeds={13,42,2026}. These are **implementation-level hyperparameters presented as design decisions**. A high-altitude plan should declare *what* to tune (e.g., "loss weights for auxiliary heads") not *what values to start with*. The same applies to the augmentation ablations ("drop or shuffle filler sentences; mask random 10% of `<URL>` tokens") ΓÇö these are code-level details, not architectural choices.

**3. Excessive generalization test scope (B6: Phase 3)**
- **Affected Scope**: Section B6, lines 295ΓÇô316
- **Simplicity Rationale**: The plan demands: (1) LOFO ΓÇö 6 full retrains ├ù 3 seeds = 18 training runs ├ù ~45 min = **13.5+ GPU hours**; (2) cross-paraphraser (2 directions); (3) page-level sliding windows (250/125) across Set B; (4) detection-vs-harm linkage; (5) cross-dataset transfer. This is **far beyond what's needed to support the paper claim** ("beats strong baselines on unseen attack families and transfers to whole pages"). LOFO alone is 6 retrains; the held-out F4/F7 families *already* test unseen families. Cross-paraphraser and cross-dataset are valuable but the page-level and detection-vs-harm analyses are separate research questions. The scope reads like a thesis chapter, not a conference paper. **YAGNI**: prioritize LOFO on held-out families + one cross-dataset test; defer the rest.

---

### Major Findings

**4. Filler detection by frequency heuristic (B5: Token span head)**
- **Affected Scope**: Section B5, lines 266ΓÇô267
- **Simplicity Rationale**: "Fillers are the few sentences that appear in the insertions of both classes many times; detect them by frequency on the training split." This is a **data-dependent heuristic baked into the training target construction**. It assumes fillers are identifiable by frequency alone, which may not hold (e.g., if benign insertions share common phrasing with attack fillers). It also couples the model to a specific dataset artifact. At the architectural level, this should be "use the insertion span as supervision" ΓÇö the filler-handling method is a code-level implementation detail.

**5. Unresolved test-time scoring strategy (B5: Score at test time)**
- **Affected Scope**: Section B5, lines 277ΓÇô278
- **Simplicity Rationale**: "Either the sequence probability alone (headline) or `max(seq, top-k span mean)`. Choose on val; never on test." This leaves a **core design decision open**. The headline metric (sequence probability) should be the primary; the span-augmented score is an ablation. Presenting both as equivalent options at the plan stage indicates the architecture hasn't been thought through to a decision.

**6. Statistical over-specification (B8: Evaluation checklist)**
- **Affected Scope**: Section B8, lines 229ΓÇô231
- **Simplicity Rationale**: "Two-level cluster bootstrap CIs (attack `seed_id` ├ù benign `benign_root_id`, 1,000 resamples) on every headline cell. Paired cluster bootstrap for 'model A beats model B'." This level of statistical rigor is **appropriate for a final paper, not a training plan**. It dictates analysis code before the models exist. A plan should state "report cluster-bootstrap CIs per protocol v2" and defer the resample count to the analysis phase.

**7. Windows environment details in a design document (B2, B3)**
- **Affected Scope**: Sections B2ΓÇôB3, lines 190ΓÇô227
- **Simplicity Rationale**: The document includes conda commands, `pip install` lines, `certutil` hash verification, `PYTORCH_CUDA_ALLOC_CONF`, `num_workers=0` workaround, and a `.bat` script for baseline reproduction. These are **reproducibility / onboarding details**, not architectural decisions. They belong in a `SETUP.md` or `README`, not the high-level training plan.

---

### Nit Findings

**8. Aggressive 6-day schedule (B9)**
- **Affected Scope**: Section B9, lines 338ΓÇô345
- **Simplicity Rationale**: Day 1 expects Windows setup + 3 fine-tunes; Day 2 expects model implementation + smoke test; Day 3 expects 3 seeds ├ù 4 ablations; Day 4 expects LOFO (6 retrains) + 3 other generalization tests. **No buffer for debugging, OOM errors, failed runs, or dataset issues**. A realistic plan adds 50% margin.

**9. Over-prescriptive output file list (B10)**
- **Affected Scope**: Section B10, lines 349ΓÇô354
- **Simplicity Rationale**: Specifies exact filenames (`train_span.py`, `configs/*.yaml`, `runs/<name>/report.json`, `scores_val.csv`, `scores_test.csv`, `scores_setB.csv`, `RESULTS_HASHES.txt`, four `.md` result files). This is **project management detail**, not design.

**10. Dataset-side prerequisites mixed into training plan (B12)**
- **Affected Scope**: Section B12, lines 372ΓÇô380
- **Simplicity Rationale**: Items like "settle disputed benign items," "add benign roots for 'tell the user' gap," "add more test benign roots and clean pages," "human check 100ΓÇô150 relay summaries" are **dataset improvements that affect label quality**. They're marked "can run alongside training" but some (e.g., benign root gap) directly impact the evaluation. The plan should distinguish: (a) prerequisites for clean results, (b) nice-to-have improvements.

---

## Verdict

**WORKABLE WITH CHANGES**

The handoff document is thorough and the dataset construction (Part A) is well-documented. The training plan (Part B) has a clear goal and leverages existing code (`strong_baselines.py`, `llm_judge`). However, the proposed **ChatGPhish-Span architecture (B5) is over-engineered** for the stated claim ΓÇö three heads, custom loss, custom sampler, and heuristic filler removal add significant complexity for marginal gain. The **generalization test scope (B6) is excessive** and should be trimmed to LOFO on held-out families + one cross-dataset test. The document also **drops to implementation altitude** in multiple sections (hyperparameters, filler heuristic, Windows setup, statistical resample counts, file naming). Trim the architecture to a sequence head + contrastive twin loss; defer auxiliary heads and heuristics to ablations; reduce the generalization matrix; move setup/statistics/file conventions to separate docs.
