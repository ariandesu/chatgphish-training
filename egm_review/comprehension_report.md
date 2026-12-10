
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read tools/elephant-goldfish-model/agents/comprehension.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
ΓåÆ Read HANDOFF_2026-12-09.md 
> build ┬╖ nvidia/nemotron-3-ultra-550b-a55b
**What this proposes**

The document is a handoff for the "ChatGPhish" projectΓÇöa research dataset for detecting AI-directed prompt-injection text in web pages, plus a detailed training plan to build a detector model ("ChatGPhish-Span") on a Windows PC with an RTX 4060 (8 GB VRAM). Part A describes how the dataset was constructed: sources (Wikipedia, Common Crawl, GitHub, URLhaus), a 10-step build pipeline, label quality work (human audit, AI raters, relay labels), audit results, and current baseline numbers under "protocol v2." Part B specifies a 6-day training schedule across four phases: reproduce baselines, finish strong baselines (ProtectAI, fine-tuned encoders, second LLM judge), train the proposed multi-head DeBERTa-v3-base model with span detection and twin-pair ranking loss, run generalisation tests (LOFO, held-out families, cross-paraphraser, page-level Set B, detection-vs-harm, cross-dataset), and label-robustness checks. It also lists required output files, a paper outline, and remaining dataset tasks.

**How the existing system works, per this document**

The dataset exists in a private GitHub repo (`chatgphish-dataset`) with public release files under `data/`. The build pipeline (Steps 1ΓÇô11) ran partly on Kaggle notebooks and partly locally, producing Set A (20,974 matched twin rows from 2,398 pages, split train/val/test), Set B (1,000 whole pages in 4 batches), a payload bank (24,169 attack sentences across 9 families), and a benign bank (8,815 sentences). Human labelling was partially done (630 items, 3 annotators, Fleiss' ╬║ 0.75 on calibration) but stopped; AI raters (two blind `agy` passes) cover the rest. Two audit rounds occurred: Round 1 (5 Claude reviewers, EGM method) found 5 Blockers, most fixed except baselines, positioning, and benign labels; Round 2 (5 GPT-6 Luna reviewers via Command Code) found 0 Blockers. Current protocol v2 baselines show NB at 0.947 AUROC and GPT-6 Luna judge at 0.964 AUROC. The private build folder contains live malware URLs and answer keys; the training PC must only use the public repo's `data/` folder.

---

### Findings

#### ≡ƒö┤ Blocker ΓÇö Section B2 (Setup), Step 5: Private repo access assumed without fallback
**Affected Scope:** B2 step 5 ("Get the data. You need GitHub access to the private repo.") and the `git clone` command pointing to `https://github.com/ariandesu/chatgphish-dataset.git`  
**Discrepancy Description & Rationale:** The document states the public release repo is *private on GitHub* (A2 table: "Public release repo (private on GitHub)") and instructs the user to clone it, but provides no alternative if the reader lacks access. The safety rule (A2) says "Training needs only the public repo's `data/` folder," yet the repo itself is private. A naive reader cannot obtain the data without credentials or an access request process, which is not described. This is a hard blocker for reproducibility.

#### ≡ƒö┤ Blocker ΓÇö Section B4 Phase 1, Item 1 & 3: `strong_baselines.py` and `llm_judge/` not in the repo
**Affected Scope:** B4 step 1 (ProtectAI), step 3 (second LLM judge), and B2 step 5 note ("Copy `dataset_build/baselines_strong/strong_baselines.py` and `llm_judge/` from the Mac; they are not in the repo yet.")  
**Discrepancy Description & Rationale:** Critical baseline code lives only on the author's Mac in the private build folder (`dataset_build/baselines_strong/`). The document explicitly says these are "not in the repo yet" and instructs copying them manually. No path, sharing method, or release plan is given. A new contributor cannot run Phase 1 without these files, making the plan infeasible as written.

#### ≡ƒö┤ Blocker ΓÇö Section B7 Phase 4: Human labels and private keys only on Mac, no transfer method
**Affected Scope:** B7 item 1 ("The Mac build folder has the human labels (`annotation/annotator_*.csv`) and the private keys; generate the list of disputed roots there and copy only the list of `instance_id`s to the PC.")  
**Discrepancy Description & Rationale:** The human-agreed subset analysis requires files that exist only on the author's Mac (`annotation/annotator_*.csv`, private answer keys). The document says to "generate the listΓÇª there and copy only the list" but does not specify how to transfer that list (file format, secure channel, script). Since the private keys contain live malware URLs (A2 safety rule), the transfer method must avoid copying them. This gap blocks the label-robustness check.

#### ≡ƒƒá Major ΓÇö Section A4 Step 10b / B0: `EVALUATION_PROTOCOL_V2.md` referenced but not included
**Affected Scope:** A4 step 10b output (`docs/EVALUATION_PROTOCOL_V2.md`), B0 ("Everything below follows **protocol v2**, the recommended setting in `docs/EVALUATION_PROTOCOL_V2.md`")  
**Discrepancy Description & Rationale:** The entire training plan depends on "protocol v2" settings (`exclude_f9=True, strict=True, unpaired=True`, etc.), but the protocol document itself is not provided in the handoff. A naive reader cannot verify the exact evaluation logic, metric definitions, or data-loading parameters without it. The document assumes the reader can access the private repo's `docs/` folder, which loops back to the private-repo access blocker.

#### ≡ƒƒá Major ΓÇö Section A1 / A4: "Protocol v2" definition relies on private audit context
**Affected Scope:** A1 table (attack families: "F9ΓÇª excluded under protocol v2"), A4 step 10b ("protocol v2 (recommended): no F9, strict, unpaired test view, cluster CIs, keyword floor, LOFO, cross-paraphraser, clean-page false alarms"), A6 ("Round 1ΓÇª Fixed: framing, protocol, pair leakage, F9, docs")  
**Discrepancy Description & Rationale:** "Protocol v2" is defined by a list of changes made in response to Round 1 audit findings, but the original protocol (v1) is never described. Terms like "pair leakage," "keyword floor," and "LOFO" appear without inline definitions. The reader must infer v2 from v1 fixes, but v1 is absent. This assumes the reader attended the audit or has the audit reports (which are in private build folders per A2).

#### ≡ƒƒá Major ΓÇö Section B5: "Filler sentences" detection method underspecified
**Affected Scope:** B5 Architecture, Token span head, bullet 3 ("Fillers: the span includes filler sentences, so remove them from the target. Fillers are the few sentences that appear in the insertions of both classes many times; detect them by frequency on the training split.")  
**Discrepancy Description & Rationale:** The method for identifying filler sentences ("detect them by frequency on the training split") is vague. No frequency threshold, minimum count, or algorithm is given. Since filler removal directly affects the span-head training targets, this ambiguity could change model behavior. A naive implementer would have to guess the heuristic.

#### ≡ƒƒá Major ΓÇö Section B5: Twin-pair batch sampler assumes `pair_id` availability in training data
**Affected Scope:** B5 "Twin-pair ranking loss" ("The batch sampler puts both twins of a pair in the same batchΓÇª Both twins come from the train split") and B8 checklist ("Never use `pair_id`ΓÇª as inputs. Training targets and batch construction are fine.")  
**Discrepancy Description & Rationale:** The document says `pair_id` must not be a model input but is needed for batch construction. It does not confirm whether `pair_id` exists in the public release `data/` files (Set A train/val/test parquet). If the public release omits `pair_id` (e.g., for privacy or because `unpaired=True` test view doesn't need it), the pair sampler cannot be implemented. The schema is not shown.

#### ≡ƒƒá Major ΓÇö Section B6 Item 4: Set B page-level extraction depends on `step10b`'s `all_text()` function
**Affected Scope:** B6 item 4 bullet 2 ("For B2, extract all text from `html_masked`, using `all_text()` in `step10b`.")  
**Discrepancy Description & Rationale:** The function `all_text()` lives in `step10b_protocol_v2.py` (A4 step 10b), which is in the private repo's `code/` folder. The training PC only has the public `data/` folder per the safety rule. The document does not say to copy this script or reimplement the extraction. Without it, B2 page scoring cannot be reproduced.

#### ≡ƒƒá Major ΓÇö Section B6 Item 6: Cross-dataset test names target datasets but not which ones
**Affected Scope:** B6 item 6 ("Train on ChatGPhish, then test on one public prompt-injection set. Also train on that set and test on ChatGPhish.")  
**Discrepancy Description & Rationale:** The paper outline (B11) lists candidate datasets (BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject, Greshake et al.), but the training plan does not specify which one to use, where to get it, or its license/compatibility. This is a concrete deliverable ("Cross-dataset test") with an undefined dependency.

#### ≡ƒƒí Nit ΓÇö Section B1: "Rough run times" table lacks units for "Inference over Set B (about 9k windows per view)"
**Affected Scope:** B1 table row "Inference over Set B (about 9k windows per view) | 3ΓÇô6 minutes"  
**Discrepancy Description & Rationale:** "Per view" is undefined. Set B has 4 batches (B1ΓÇôB4) and multiple summariser views (b1_html, b2_text, all_canary per A4 step 7b). The reader cannot map "9k windows per view" to a concrete count without knowing how many views exist and how windowing is configured.

#### ≡ƒƒí Nit ΓÇö Section B4 Phase 1 Item 2: NaN problem attributed to "Mac GPU" without explanation
**Affected Scope:** B4 item 2 ("On CUDA, DeBERTa-v3 trains normally; its NaN problem was specific to the Mac GPU.")  
**Discrepancy Description & Rationale:** The document mentions a NaN issue on the author's Mac GPU but does not describe the cause (e.g., MPS backend, dtype, optimizer settings) or confirm it won't recur on Windows CUDA. A naive reader cannot assess risk or apply a workaround if it does recur.

#### ≡ƒƒí Nit ΓÇö Section B12 Item 5: Annotator ethics paragraph needs "facts from the project owner"
**Affected Scope:** B12 item 5 ("Write the annotator ethics paragraph (needs facts from the project owner).")  
**Discrepancy Description & Rationale:** The handoff does not identify who the "project owner" is, how to contact them, or what facts are needed (IRB status, payment, consent process, demographics). This is a paper-writing dependency left entirely unspecified.

---

### Verdict

**NOT WORKABLE** ΓÇö The plan has three Blockers (private repo access, missing baseline code on Mac, human labels on Mac with no transfer method) that prevent a new contributor from obtaining data, running Phase 1 baselines, or completing Phase 4 label-robustness checks. Multiple Majors (protocol v2 definition, filler detection, pair_id availability, Set B extraction, cross-dataset selection) add significant implementation ambiguity.
