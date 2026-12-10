
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/agents/design_critic.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/resources/document_standards/heilmeier-standard.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
Now I have all three documents. Let me audit the HANDOFF document against the Heilmeier Catechism standard.

---

## Audit Findings: HANDOFF_2026-12-09.md vs. Heilmeier Standard

### Blocker Findings

**1. Missing Explicit "State of the Art" Answer**  
**Severity**: Blocker  
**Affected Scope**: Whole document (no dedicated section); partial coverage in A7 baseline table and B11 paper outline  
**Finding & Recommendation**: The Heilmeier standard requires: *"How is it done today, and what are the limits of current practice?"* The document shows *their own* baselines (keyword rule, TF-IDF, NB, GPT-6 Luna) in A7, but never articulates the broader field's state of the art. The B11 outline merely lists related-work names (BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject, Greshake et al.) without explaining how each addresses the problem, what their reported numbers are, or where they fall short. A competent outsider cannot confirm this question is answered. **Add a dedicated "State of the Art" section summarizing each major prior work's approach, reported performance, and specific limitations that ChatGPhish-Span overcomes.**

**2. Missing Explicit "Risks" Answer**  
**Severity**: Blocker  
**Affected Scope**: A6 (Must-haves), B7 (label-robustness), B12 (dataset TODOs) ΓÇö scattered, not a unified risk analysis  
**Finding & Recommendation**: The standard asks: *"What are the risks and the payoffs?"* The document lists open TODOs (strong baselines, positioning, benign adjudication, cross-dataset test, more clean pages, human relay check) and known limitations (synthetic data, disputed benign labels, 10% clean-page false alarms, masked links). But these are not framed as *research risks* with likelihood/impact and mitigation plans. For example: the GPT-6 Luna judge wrote ~40% of paraphrases (A7 caveat) ΓÇö this is a data-contamination risk that could invalidate the "beats strong baselines" claim if the model simply memorizes Luna's style. The 6-day timeline (B9) is itself a schedule risk. **Add a dedicated "Risks" section mapping each risk to (likelihood ├ù impact), mitigation, and fallback.**

**3. Timeline Is Unrealistic (Schedule Risk)**  
**Severity**: Blocker  
**Affected Scope**: B9 (Suggested schedule)  
**Finding & Recommendation**: B9 compresses everything into 6 calendar days: Windows setup, 3 strong baselines + second LLM judge, implementing a novel multi-head model with twin-pair sampler, 3-seed full runs + 4 ablations, 6 LOFO retrains (4ΓÇô5 hrs each = 24ΓÇô30 hrs), cross-paraphraser, page-level, detection-vs-harm, cross-dataset, human-agreed subset, *and* paper writing. LOFO alone needs ~30 GPU-hours; the 4060 cannot run LOFO "overnight" and also train the main model. The plan assumes zero debugging, zero failed runs, and zero iteration on ╬╗ tuning. **Expand the timeline to a realistic 3ΓÇô4 week Gantt with explicit GPU-hour budgets, dependency ordering, and buffer for failed seeds.**

**4. No Explicit Cost Analysis (Monetary/Headcount)**  
**Severity**: Blocker  
**Affected Scope**: B1 (Hardware budget) ΓÇö only lists existing hardware, no cost  
**Finding & Recommendation**: The standard requires: *"How much will it cost in terms of resources, compute, or headcount?"* B1 describes the *available* hardware (RTX 4060, i5-10500, 32 GB RAM) and rough run times, but never states the *cost* ΓÇö e.g., "0 USD additional cloud compute; 1 researcher ├ù 3ΓÇô4 weeks; 0 additional headcount." If the 4060 fails QLoRA and WSL2 is needed, that's extra setup time. **Add a one-paragraph cost summary: compute cost (USD), headcount weeks, and any software licences.**

---

### Major Findings

**5. Impact Not Explicitly Articulated**  
**Severity**: Major  
**Affected Scope**: B0 (Goal and claim), B11 intro bullet  
**Finding & Recommendation**: The standard asks: *"Who cares? If successful, what difference will it make?"* B0 states the paper claim ("beats strong baselines on unseen attack families and transfers to whole pages") but not *why that matters*. B11 intro says "why detection matters" but doesn't write it. The stakeholder (browser vendors? AI-assistant platforms? security teams?) and the concrete harm prevented (credential theft? malicious downloads? enterprise data exfiltration?) are absent. **Write a 3ΓÇô4 sentence Impact statement naming the deployed systems at risk, the attack vector, and the operational benefit of a deployable page-level detector.**

**6. "Why New Approach Will Succeed" Is Thin**  
**Severity**: Major  
**Affected Scope**: B5 (Phase 2: proposed model)  
**Finding & Recommendation**: B5 describes the architecture (three heads, twin-pair loss) and says it "targets the wording and paraphraser shortcuts the audit found." But it does not explain *why* span supervision + pair ranking should generalize to *unseen* families (F4/F7) better than a plain fine-tuned encoder. The mechanismΓÇö"forces the model to separate texts that differ only in the insertion"ΓÇöis asserted without a causal argument linking span-level signal to family-invariant features. **Add a paragraph: "We expect success because (a) the span head isolates the injected instruction from template context, (b) pair ranking directly optimizes the matched-twin separation that the audit showed shortcuts exploit, and (c) both signals are trained only on in-distribution families but tested on held-out F4/F7, providing a clean generalization exam."**

**7. Data Contamination Risk (GPT-6 Luna Wrote 40% of Paraphrases)**  
**Severity**: Major  
**Affected Scope**: A7 (Caveats), B4.3 (Second LLM judge), B5 (training)  
**Finding & Recommendation**: A7 explicitly notes: "GPT-6 Luna also wrote about 40% of the paraphrases." The Luna judge is then used as a baseline (AUROC 0.964) and the plan proposes a second LLM judge from a different family (B4.3). But the *proposed model* (ChatGPhish-Span) will be trained on data 40% generated by Luna ΓÇö if the model learns Luna-specific phrasing, the "beats Luna" claim is circular. The cross-paraphraser test (B6.3) partially addresses this but only at evaluation time, not training. **Mitigation: either (a) train a variant excluding all Luna paraphrases and report it as a primary result, or (b) explicitly frame Luna as an "in-family" baseline and only claim "beats *out-of-family* baselines."**

**8. Cross-Dataset Test Underspecified**  
**Severity**: Major  
**Affected Scope**: B6.6 (Cross-dataset)  
**Finding & Recommendation**: "Train on ChatGPhish, then test on one public prompt-injection set. Also train on that set and test on ChatGPhish." No dataset is named, no acquisition plan, no license check, no format mapping. The IEEE "must-have" in A6.2 ("positioning against existing injection datasets, with a cross-dataset test") cannot be satisfied without this. **Name the target dataset (e.g., HackAPrompt, Tensor Trust, BIPIA), confirm licence compatibility, and add a data-mapping step to the schedule.**

**9. Benign Label Dispute Unresolved ΓÇö Workaround Only**  
**Severity**: Major  
**Affected Scope**: A5 (Human audit: 18/100 benign disagree), A6.3, B7.1, B12.1ΓÇô2  
**Finding & Recommendation**: 18% disagreement on benign labels (mostly hard negatives) is high. The plan falls back to "human-agreed subset" reporting (B7.1) and adding more benign roots (B12.2). But the core issue ΓÇö *what the ground truth actually is* ΓÇö remains unadjudicated. For an IEEE paper, reviewers will demand either adjudication or a clear argument that the noise is symmetric and doesn't bias the headline. **Either complete adjudication before paper submission, or add a statistical analysis showing the disagreement rate's effect on AUROC confidence intervals.**

**10. Hardware Plan Has Unmitigated QLoRA Risk on Windows**  
**Severity**: Major  
**Affected Scope**: B1 (Hardware budget), B2.4 (Windows notes), B4.2 (Fine-tuned encoder)  
**Finding & Recommendation**: B1 says "1ΓÇô1.5B-parameter LLMs only with 4-bit QLoRA" and B2.4 says "If QLoRA fails, run that part in WSL2 UbuntuΓÇª or skip the LLM track." This is a single point of failure: if QLoRA on Windows 4060 doesn't work, the LLM baseline track is dropped, weakening the "strong baselines" requirement. No fallback cloud GPU budget is mentioned. **Add a contingency: budget for 1ΓÇô2 days of cloud GPU (e.g., RunPod RTX 3090/4090) if WSL2 QLoRA fails.**

---

### Nit Findings

**11. Ethics Section Incomplete**  
**Severity**: Nit  
**Affected Scope**: B11.8 (Ethics), B12.5  
**Finding & Recommendation**: B11.8 lists topics but says "needs facts from the project owner." B12.5 repeats "Write the annotator ethics paragraph (needs facts from the project owner)." For a submission-ready plan, this should be drafted with placeholders. **Draft the ethics paragraph now with [TODO: fill in X] placeholders.**

**12. Implementation Detail Overload in Proposal**  
**Severity**: Nit  
**Affected Scope**: B2 (Windows setup commands), B3 (exact reproduction commands), B5 (exact ╬╗ values, batch sizes)  
**Finding & Recommendation**: The Heilmeier standard targets a *proposal* audience. Exact `conda` commands, `certutil` hash checks, and `PYTORCH_CUDA_ALLOC_CONF` env vars belong in a runbook, not the proposal. **Move B2ΓÇôB3 to a separate "Runbook" appendix; keep the proposal at architecture/recipe level.**

**13. LOFO Computational Cost Underestimated**  
**Severity**: Nit  
**Affected Scope**: B6.1 (LOFO), B1 (run times)  
**Finding & Recommendation**: B1 says "Leave-one-family-out for one model (6 retrains): 3ΓÇô5 hours." B6.1 says "about 4ΓÇô5 hours per model, so run it overnight." 6 retrains ├ù 4 hrs = 24 hrs, not "overnight" (8ΓÇô10 hrs). The 4060 cannot parallelize. **Correct to "24ΓÇô30 GPU-hours; schedule over 2ΓÇô3 nights."**

**14. Clean-Page False Alarm Rate High (10.2%) With No Mitigation Plan**  
**Severity**: Nit  
**Affected Scope**: A7 (Page level), B11.7 (Limitations)  
**Finding & Recommendation**: 10.2% of clean pages flagged is noted as a limitation but no threshold-calibration or post-processing mitigation is proposed. B6.4 mentions optional calibration "Use val windows, never Set B" but doesn't commit to it. **Either commit to calibration as a primary result or explain why 10% FPR is acceptable for the target deployment.**

---

## Verdict

**WORKABLE WITH CHANGES** ΓÇö The document contains a strong dataset, a clear protocol, a novel model architecture, and thorough evaluation planning. However, it fails the Heilmeier Catechism on four Blocker criteria (State of the Art, Risks, Timeline, Cost) and has Major gaps in Impact justification, data contamination handling, cross-dataset specificity, and label adjudication. These must be resolved before the proposal can support an IEEE paper claim.
