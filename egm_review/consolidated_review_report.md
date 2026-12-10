# EGM review of HANDOFF_2026-12-09.md: combined report

**Date:** 2026-12-10.

**How it was run:**
- 4 Goldfish reviewers, each a separate `opencode run` on `nvidia/nemotron-3-ultra-550b-a55b`.
- Each reviewer got only its persona, its standard and the handoff.
- Personas and standards come from google/elephant-goldfish-model (cloned into `tools/`).
- The official OpenCode adapter needs opencode 1.18.29 and a POSIX filesystem. This PC has opencode 2.5.1 on Windows, so each reviewer ran as its own process. That still gives each one a fresh context.

| Reviewer | Standard | Verdict | Report |
| --- | --- | --- | --- |
| Zoom-out (simplicity) | zoom-out | Workable with changes | `zoom_out_report.md` |
| Comprehension (fresh reader) | none | Not workable | `comprehension_report.md` |
| Design critic (research soundness) | Heilmeier | Workable with changes | `design_critic_report.md` |
| Implementation readiness (Part B) | implementation-readiness | Not workable | `implementation_readiness_report.md` |

## Overall verdict (orchestrator)

**The research plan is workable. The handoff is not yet executable.**

The two "not workable" verdicts are about gaps in the document: missing files, access, and decisions left open. They are not about the research idea. The core idea holds up:
- matched twins
- the span head and pair loss as training-only signals
- protocol v2
- held-out families, LOFO, page-level and detection-vs-harm tests

All of it fits an RTX 4060.

## Real blockers (must fix before Phase 1)

1. **The data and code are not on this PC.** This folder holds only the handoff. The following must be cloned or copied first:
   - the private `chatgphish-dataset` repo, which needs your GitHub access
   - `strong_baselines.py` and `llm_judge/`, which are only on the Mac
   - `EVALUATION_PROTOCOL_V2.md` and `step10b`'s `all_text()`, which are in the repo

   Phase 0 (reproduce NB AUROC 0.9466) is the gate.
2. **ChatGPhish-Span design decisions are still open.** Fix these before the worker codes:
   - the filler-detection rule (threshold and sentence splitter)
   - the span head shape (linear on top of the token states, binary tags)
   - edge cases when mapping offsets to tokens
   - the pair sampler when a twin is missing after `strict` filtering
   - the λ search grid and the metric it is selected on
   - the test-time `k`
3. **Check that `pair_id` and `insert_span_masked` exist in the public `data/` parquet files.** The pair loss and the span head depend on them.

## Major (fix in the plan)

4. **The schedule is too short.**
   - The handoff contradicts itself: B1 says LOFO takes 3–5 h for 6 retrains, while B6 says 4–5 h per model.
   - Realistic: about 45 min × 6 ≈ 4.5–6 GPU-h per model. LOFO for 3 models (NB is cheap) takes 2 nights.
   - The main runs (3 seeds) and 6 ablations add about 8–10 GPU-h.
   - Plan on about 2 weeks, not 6 days.

   *(The design critic's "24–30 h" and zoom-out's "13.5 h" figures misread the handoff.)*
5. **Data written by GPT-6 Luna (about 40% of paraphrases).** Make the Luna-free training variant a primary result, not only a cross-paraphraser analysis. Treat the Luna judge as an in-family baseline.
6. **The cross-dataset test names no dataset.**
   - Pick one now: BIPIA is closest, since it covers indirect injection in documents.
   - Check its licence.
   - Add a step that maps its format to ChatGPhish.
7. **Too little statistical power for "beats".** Test has only 72 benign roots, and the NB and Luna CIs already overlap (0.947 [0.918, 0.972] vs 0.964 [0.945, 0.980]). Pre-register the paired cluster-bootstrap test as the decision rule. Accept that "matches the best baseline, wins on held-out families and pages" may be the honest claim.
8. **Benign-label disputes (18/100).** Keep the human-agreed-subset analysis as a required result, not optional.

## Downgraded or rejected reviewer points

- **"No state-of-the-art, cost and impact sections" (Blocker, design critic):** this is a handoff, not a grant proposal. These belong in the paper (B11), so I downgraded them to Nit.
- **"Over-engineered, cut the span head" (Blocker, zoom-out):** rejected as a Blocker. Ablations 1–4 already test whether each part earns its place. A simpler contrastive-only variant can be added as an ablation.
- **"Hyperparameters, setup commands and file names are too detailed" (zoom-out):** rejected. The implementation-readiness reviewer needs more of this detail, not less.
- **"No unit tests" (implementation readiness):** accepted as Major for the span-target mapping and the pair sampler only.

## Environment notes (orchestrator, not given to reviewers)

- The handoff's B2 assumes native Windows with conda.
- This PC already has a working CUDA stack in WSL2: Ubuntu 22.04, torch 2.5.1+cu121, RTX 4060 verified.
- Recommended: run everything in WSL2 `~/venv`. This also removes the Windows QLoRA risk.
- Check that bitsandbytes and transformers are installed there.

## Suggested next steps

1. You give access to the dataset repo and the Mac-only code, then Phase 0 (reproduce NB).
2. The worker (cmdc) writes `PLAN_v2.md`, which fixes blockers 2–3 and majors 4–8. The validator reviews it again.
3. Then Phase 1 baselines.
