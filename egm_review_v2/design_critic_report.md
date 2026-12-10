
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
ΓåÆ Read tools/elephant-goldfish-model/agents/design_critic.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/heilmeier-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Γ£▒ Glob "**/*" in dataset/chatgphish-dataset-main ┬╖ 100 matches
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/README.md 
ΓåÆ Read dataset/chatgphish-dataset-main/docs/EVALUATION_PROTOCOL_V2.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/SCHEMA.json 
ΓåÆ Read dataset/chatgphish-dataset-main/DATASHEET.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/chatgphish_loader.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/code/step06_07/step10b_protocol_v2.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read dataset/chatgphish-dataset-main/code/step06_07/common.py 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I have a thorough understanding of the repository and the HANDOFF document. Let me compile my findings.

---

## Design Critic Review: HANDOFF_2026-12-09.md

### Audit Method
- **Persona**: Design Critic Goldfish (read-only, stateless, adversarial)
- **Standard**: Heilmeier Catechism (all 7 questions must be answered without ambiguity)
- **Scope**: Entire HANDOFF document vs. actual dataset repository at `F:\Chatgphis training\dataset\chatgphish-dataset-main`

---

### Findings

#### 1. [Blocker] Strong baselines code not available in public repository
**Affected Scope**: HANDOFF ┬ºB3ΓÇôB4 (Phase 0ΓÇô1), `dataset_build/baselines_strong/strong_baselines.py`, `llm_judge/`
**Finding & Recommendation**: The HANDOFF explicitly instructs: "Copy `dataset_build/baselines_strong/strong_baselines.py` and `llm_judge/` from the Mac; they are not in the repo yet" (┬ºB3, line 230). These files exist only in the private build folder (`~/Documents/Phishing Dataset/chatgphish_build/dataset_build/baselines_strong/`), which is **not** cloned to the training PC per the safety rule (┬ºA2, line 59ΓÇô60). Without this code, Phase 1 (ProtectAI zero-shot, fine-tuned encoder, second LLM judge) cannot be executed as specified. The public repo contains only bag-of-words baselines (`step10b_protocol_v2.py`). This is a hard blocker for the "strong baselines" must-have from the IEEE audit (┬ºA6, line 129).

#### 2. [Blocker] Human label adjudication data unavailable on training PC
**Affected Scope**: HANDOFF ┬ºB7 (Phase 4), ┬ºA5 (Label quality), `annotation/annotator_*.csv`
**Finding & Recommendation**: ┬ºB7 states: "The Mac build folder has the human labels (`annotation/annotator_*.csv`) and the private keys; generate the list of disputed roots there and copy only the list of `instance_id`s to the PC." The raw annotator CSVs *are* in the public repo (`annotation/annotator_1/2/3.csv`), but the adjudicated "disputed roots list" requires the private `annotation_contested_items_PRIVATE.csv` and the adjudication step (which ┬ºA5 line 114 says "Not adjudicated"). The human-agreed subset reporting cannot be completed without access to the private build folder. This blocks the "Benign-label adjudication, or reporting on the human-agreed subset" must-have (┬ºA6, line 131).

#### 3. [Major] QLoRA on Windows RTX 4060 is unverified and high-risk
**Affected Scope**: HANDOFF ┬ºB1 (Hardware budget), ┬ºB2 (Setup step 4), ┬ºB4 (Phase 1 Qwen2.5-1.5B QLoRA)
**Finding & Recommendation**: The HANDOFF acknowledges: "Recent bitsandbytes releases support Windows natively. If QLoRA fails, run that part in **WSL2 Ubuntu**, which gives the same GPU, or skip the LLM track" (┬ºB2, line 205ΓÇô206). This is a major unmitigated risk: (a) 4-bit QLoRA on 8 GB VRAM with a 1.5B model is at the edge of feasibility; (b) Windows bitsandbytes has historically had CUDA version mismatches and compilation issues; (c) falling back to WSL2 adds environment complexity and the schedule (┬ºB9) does not budget time for this. The "skip the LLM track" fallback undermines the paper claim which requires "beating strong baselines" including an LLM judge.

#### 4. [Major] Cross-dataset generalisation test has no target dataset specified
**Affected Scope**: HANDOFF ┬ºB6 (Phase 3, item 6), ┬ºB11 (Paper outline ┬º2 positioning table)
**Finding & Recommendation**: ┬ºB6 says: "Train on ChatGPhish, then test on one public prompt-injection set. Also train on that set and test on ChatGPhish." The related work (┬ºB11) lists BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject, Greshake et al., but **no specific dataset is selected, verified for licence compatibility, or confirmed to have a compatible task format** (AI-directed injection in web pages vs. direct prompt injection). The cross-dataset test is a headline generalisation claim; without a concrete target, this is an unmitigated research risk.

#### 5. [Major] Filler detection method for span head is underspecified
**Affected Scope**: HANDOFF ┬ºB5 (ChatGPhish-Span architecture, "Token span head"), line 266ΓÇô267
**Finding & Recommendation**: "Fillers: the span includes filler sentences, so remove them from the target. Fillers are the few sentences that appear in the insertions of both classes many times; detect them by frequency on the training split." No frequency threshold, minimum count, or validation method is given. Filler sentences are shared by attack/benign twins by construction (┬ºA4 step 6b), so high-frequency sentences in the *insertion* column will be fillersΓÇöbut the span target uses `insert_span_masked` (character offsets in `text_masked`). Mapping "frequency in insertion" to "character offsets in full text" requires alignment logic not described. This introduces label noise risk for the span head, a core component of the proposed model.

#### 6. [Major] GPT-6 Luna judge baseline is compromised by data contamination
**Affected Scope**: HANDOFF ┬ºA7 (Caveats, line 149ΓÇô150), ┬ºB4 (Phase 1 item 3), ┬ºB8 (Statistics checklist)
**Finding & Recommendation**: The HANDOFF acknowledges: "GPT-6 Luna also wrote about 40% of the paraphrases" (┬ºA7, line 150). The Luna judge is evaluated on test data containing paraphrases it generatedΓÇöa clear train/test leakage. ┬ºB4 item 3 proposes a "Second LLM judge from a different model family" to address this, but the Luna judge numbers (┬ºA7 table) are still presented as a baseline without this caveat prominently flagged. The cross-paraphraser test (┬ºB6 item 3) is similarly compromised: training on Nemotron rows and testing on Luna rows shares the Luna model family with the Luna judge.

#### 7. [Major] Luna judge's val-chosen 1% threshold is degenerate
**Affected Scope**: HANDOFF ┬ºA7 (Caveats, line 149), ┬ºB8 (Thresholds)
**Finding & Recommendation**: "The Luna judge's val-chosen 1% threshold is degenerate: many benign rows score 95ΓÇô100, so nothing is flagged above it" (┬ºA7, line 149). This means the TPR @ val 1% FPR for the Luna judge is effectively 0 (or undefined), yet the table reports 0.490. The protocol requires reporting "TPR at the val-chosen 1% FPR **with the FPR reached on test**" (┬ºB8, line 327); a degenerate threshold violates this. The Luna judge should not be used as a primary baseline without a calibration fix (e.g., isotonic regression on val).

#### 8. [Major] Benign label dispute rate (~18%) undermines label reliability
**Affected Scope**: ┬ºA5 (Human audit), ┬ºA6 (Must-haves), ┬ºB7 (Label-robustness), DATASHEET.md (Label quality)
**Finding & Recommendation**: Human audit shows 18/100 benign labels disputed (18%, CI 11.7ΓÇô26.7%), mostly in hard negatives (┬ºA5, line 113; DATASHEET line 597). The audit was not adjudicated (┬ºA5, line 114). The HANDOFF proposes "human-agreed subset" reporting (┬ºB7) but this requires the private adjudication (Blocker #2). Without clean labels, the "beats strong baselines" claim rests on noisy ground truth. The paper must explicitly report results on the human-agreed subset or the adjudicated labelsΓÇöneither is currently available.

#### 9. [Nit] Schedule is aggressively optimistic (6 days for all phases + paper)
**Affected Scope**: HANDOFF ┬ºB9 (Suggested schedule)
**Finding & Recommendation**: Day 1 includes Windows setup, NB reproduction, ProtectAI, *and* fine-tuning 3 encoders (DeBERTa, RoBERTa, ModernBERT). Day 3 expects "Full-model runs (3 seeds) + 4 ablations". Day 4 expects LOFO overnight (6 retrains ├ù ~45 min = 4.5h) plus cross-paraphraser, page-level, detection-vs-harm. Day 5 adds cross-dataset test (untargeted, Major #4), human-agreed subset (Blocker #2), and tables/figures. Day 6 is paper writing. This assumes zero debugging, zero environment issues (cf. Major #3), and immediate access to private files (Blockers #1, #2). A 2ΓÇô3 week buffer is more realistic.

#### 10. [Nit] Page-level precision estimates assume independence
**Affected Scope**: ┬ºB6 item 4, DATASHEET.md (Baselines protocol v2), EVALUATION_PROTOCOL_V2.md
**Finding & Recommendation**: The precision-at-base-rate formula `TPR / (TPR + FPR * (r - 1))` (step10b line 254) assumes each page is an independent trial. Set B pages are not independent (shared seeds, shared benign roots, clustered by source). The Wilson CI on clean-page FPR (step10b line 248) accounts for binomial variance but not cluster variance. The paper should use cluster-bootstrap CIs for page-level precision, or at least acknowledge the limitation.

#### 11. [Nit] "Detection vs harm" table uses AI-checked relay labels, not human
**Affected Scope**: ┬ºB6 item 5, DATASHEET.md (Relay check)
**Finding & Recommendation**: ┬ºB6 says: "Compute detector recall on the Set B pages that each summariser actually relayed. Use the `relay_unwarned__<model>` columns... for analysis only." DATASHEET ┬ºRelay check confirms: "Hand check of every summary that contains a canary: not done by people (0/556); instead two blind AI passes checked all of them." The "detection vs harm" linkage is therefore AI-checked, not human-verified. The paper must disclose this.

---

### Standard Compliance (Heilmeier Catechism)

| Question | Addressed? | Notes |
|----------|------------|-------|
| **Objectives** | Γ£à | Clear paper claim in ┬ºB0 |
| **State of the Art** | Γ£à | ┬ºB11 lists 7 related datasets; baselines in ┬ºA7 |
| **New Approach** | Γ£à | ChatGPhish-Span (┬ºB5) with span head + pair loss |
| **Impact** | Γ£à | Detector for AI-directed injection in web pages |
| **Risks** | ΓÜá∩╕Å Partial | Some risks acknowledged (┬ºA7 caveats, ┬ºB12), but Blockers #1ΓÇô2 and Majors #3ΓÇô8 are unmitigated |
| **Cost** | Γ£à | Hardware budget ┬ºB1, time estimates ┬ºB1, ┬ºB9 |
| **Timeline** | ΓÜá∩╕Å Optimistic | ┬ºB9 schedule lacks contingency for Blockers/Majors |
| **Metrics & Exams** | Γ£à | Protocol v2 fully specified (AUROC, pAUROC, TPR@FPR, cluster CIs, LOFO, cross-paraphraser, page-level) |

---

### Verdict

**NOT WORKABLE** in current form.

**Rationale**: Two **Blockers** (strong baselines code unavailable; human adjudication data unavailable) prevent completing the IEEE must-haves. Three **Majors** (QLoRA on Windows, unspecified cross-dataset target, underspecified filler detection) are unmitigated research risks that could invalidate the headline generalisation claims. The Luna judge baseline is compromised (Major #6ΓÇô7). The schedule does not account for these blockers.

**Minimum changes to reach WORKABLE WITH CHANGES**:
1. Commit `strong_baselines.py` and `llm_judge/` to the public repo (or provide a public alternative).
2. Complete human adjudication and release the disputed-roots list (or explicitly limit claims to the human-agreed subset using only public annotator CSVs).
3. Select and verify a cross-dataset target (e.g., HackAPrompt or Tensor Trust) with compatible format and licence.
4. Specify the filler detection algorithm (frequency threshold, alignment method) or drop the span head ablation.
5. Replace or fix the Luna judge baseline (calibration, or use only the second LLM judge).
6. Add 2ΓÇô3 weeks of schedule contingency.

With these changes, the plan would be **WORKABLE WITH CHANGES**.
