# Paper-readiness audit, round 3

**Target:** `notebooks/ChatGPhish_FusionNN_training.ipynb` at commit `479060d`. This is after the round-2 fixes, the 25-fold selection check and BIPIA.

**Reviewers:** six fresh opencode runs on NVIDIA Nemotron 3 Ultra, run one at a time, all read-only (none wrote a file this round):
- OCR review of `notebooks/` and the `fusion/` report, eval, trainloop, selection and BIPIA code.
- Five Elephant-Goldfish personas: comprehension, structural, style, codebase-details and design critic.

**Verification:** Claude checked every finding below against the notebook, `results/`, `runs/`, `fusion/` and `TRAINING_PLAN.md`. Raw reports are in `runs/audit/` (gitignored).

## Verdict

**Not ready as a paper yet: major revisions, now almost entirely writing plus a few small analyses.**

| Reviewer | Verdict |
|---|---|
| Comprehension | Major revisions |
| Structural | Major revisions |
| Codebase-details | Major revisions |
| Style | Not ready as a notebook; Major revisions for the paper draft |
| Design critic | Not ready |

All five agree on the following:
- **Protocol:** the protocol, statistics and honesty are strong.
- **Numbers:** they match `results/`.
- **Remaining work:** the notebook is a computational appendix. A real IEEE paper must be written around it.

No new numerical error was found in the notebook this round. Every number claim checked against the JSON files matches.

## A. Confirmed issues (new or still open)

### Analyses promised in the spec but missing (no GPU needed)

| # | Issue (verified) | Raised by | Fix |
|---|---|---|---|
| A1 | **Held-out F4/F7 AUROC for FusionNN missing.** F4 and F7 are never trained on (spec VII-D.1). The encoders report it (Phase 1 table); FusionNN, LR-All and NB do not, and the main table has no column for it. | structural #14 | Compute it from the saved test scores (F4/F7 attack rows vs all benign) with cluster CIs; add it to the main table. |
| A2 | **Markdown-link subset (RQ4-2) missing.** Spec VII-E promises it; no code or result exists. | structural #18, design | Compute AUROC on test rows whose insertion or text has Markdown link syntax, from saved scores. |
| A3 | **Obfuscation results are only a figure.** No numbers for AUROC at each rate. | comprehension N9, style #18, design | Add a table (AUROC at 0, 5, 10 and 20% for FusionNN and LR-All) from `obfuscation_scores.parquet`. |
| A4 | **No deployment numbers.** FusionNN loses to DeBERTa (−0.022), so the paper's case rests on cost. Parameter counts are given, but no latency, memory or throughput. | comprehension B2, design checklist | Measure ms/row and peak memory for FusionNN (including MiniLM) and DeBERTa on the RTX 4060 and on CPU. |
| A5 | **Hand check of the sentence head on 100 rows (RQ5) not done.** It needs a human. The sentence head was not adopted (below the +0.005 bar). | structural #19 | Either you check 100 rows by hand, or an amendment drops it because the head was not adopted. |

### Corrections and disclosures

- **Single-dataset limitation:** "Single dataset" in the Limitations is out of date. It should read "a single training dataset", since BIPIA was used as an external test.
- **BIPIA operating point:** the BIPIA sentence gives AUROC only. At the frozen 1% threshold, FusionNN catches 7.5% of BIPIA attacks and DeBERTa 6.0%, so the thresholds don't transfer. State this.
- **Ablation wording:**
  - Say plainly that only the semantic view clearly matters. Removing the structural view gives 0.9881 and removing the lexical view 0.9854, against the bf16 P4k1 reference of 0.9849, so neither drops AUROC.
  - The `quote_span` artifact differs by 0.033 between the classes; mention it as a weak residual cue.
- **Selector wording:** the 98.4% result shows the pooling *locates the inserted sentence*. It finds it in both classes (90.9% for benign rows) and is not trained to do so. Phrase it that way, not as "finds the attack sentence".
- **Stale-number risk:** the Conclusion and one human-subset print line hard-code numbers (OCR #2, #3). Either generate them from the JSON files or add a note that they were frozen at a named commit.
- **Spec Table I:** the 14,732 / 3,152 / 3,090 figures are raw split sizes. Label them so, next to the protocol-v2 sizes.
- **Code hygiene:** `assert` is used for data checks in `report.py` and `extra_eval.py` (OCR #12). Use `raise`.
- **Reproducibility package:** there is no `requirements.txt` or environment file.
- **Luna and judge thresholds:** a footnote should say Luna's 1% OOF threshold equals its maximum score (discrete judge outputs), which is why its TPR and FPR are 0.

### Paper writing (unchanged from round 2, all reviewers)

W1–W9 are still open:
- **W1:** an abstract that states the results.
- **W2:** an introduction.
- **W3:** related work, with the promised positioning table (BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt, LLMail-Inject).
- **W4:** the method, in prose and equations.
- **W5:** the setup.
- **W6:** numbered captions on every table and figure.
- **W7:** IEEE references, dropping `[20]`, the Elephant-Goldfish GitHub repo.
- **W8:** reproducibility and ethics statements, including data availability.
- **W9:** limitations and threats to validity in the main text, with the A5/A6 deviations shown up front.

## B. Reviewer claims rejected after checking

| Claim | Why rejected |
|---|---|
| CV and ablation runs are "already fp32" because `predict()` now runs in fp32 (codebase #4, #37) | `abl_no_sem` and `fusion_P1` summaries are dated 11 December, 06:52 and 03:38. The fp32 change to `trainloop.py` was committed at 22:49 that day. Those runs used the old bf16 inference, so "bf16-scored" is correct. |
| Removing 23 roots removes "37% of benign clusters" (design M5) | Only 8 of the 62 test benign clusters are disputed (13%). 23 is the count over the whole dataset. |
| With only 62 benign clusters, "superior" and p < 0.001 cannot be claimed (design B2) | The cluster bootstrap resamples those 62 clusters, so the intervals already reflect them. Every Holm-significant interval excludes 0, for example NB +0.030 [0.011, 0.052]. Low power is a stated limitation; it doesn't invalidate significant results. |
| Pooling chosen on dependent CV folds needs nested CV (design B1) | Choosing on development CV and then testing once on a separate, untouched test set is the standard protocol. Selection bias affects only the CV numbers, which are labelled descriptive. The test set played no part in the choice. The post-hoc tie-break (A5) is disclosed. |
| A2 (5% → 10%) is a post-hoc rationalisation (design B4) | A2 is dated before any training or test scoring, and depends on group sizes only, never on model results. It is disclosed. It is data-dependent, but not outcome-dependent. |
| Final training with train = validation is misleading (design M6) | That is by design: the frozen epoch E is used and nothing is selected on that signal (spec VI-B). |
| Only one encoder in the Holm family (design M8) | The family was pre-declared as the best encoder by validation AUROC (spec VIII-D). |
| Rounding 0.9766 → 0.977 and 0.9607 → 0.961 is "wrong" (codebase #1, #2) | This is standard 3-decimal rounding. |
| DeBERTa B = 1,000 is a "code vs documentation mismatch" (codebase #7) | DeBERTa's `report.json` records `bootstrap_replicates: 1000`. The note is correct. |
| `roc_auc_score` can fail on single-class folds (OCR #4) | StratifiedGroupKFold folds: every one of the 25 OOF folds has both classes (checked). |
| `allow_errors=True` hides failures (OCR #1) | `build_notebook.py` counts error outputs and exits 1 (added in round 1). The latest build had 42 cells and 0 errors. |
| BIPIA should not be presented as a generalisation claim (design M4) | It is labelled descriptive, outside the decision family, with its construction recorded in A7. The Conclusion says neither dataset covers the other. The 3:1 class ratio is noted, and AUROC does not depend on class ratio. |

## C. Suggested order

1. **Small analyses, about 1 h, no GPU:** A1 F4/F7, A2 Markdown-link subset, A3 obfuscation table, A4 latency and memory, plus the corrections above and `requirements.txt`.
2. **A5:** your choice: a manual check of 100 rows, or an amendment dropping it.
3. **Writing, about 3–4 h:** W1–W9 as an IEEEtran LaTeX paper. The notebook stays the companion artifact.

## D. Status after the round-3 fixes (2026-12-12)

Done (Nemotron wrote the code; OCR found no real blocking issue; Claude checked every output):

| Item | Result |
|---|---|
| A1 Held-out F4/F7 (`results/subsets.md`) | FusionNN 0.929 [0.883, 0.970]; DeBERTa 0.997 (matches its Phase 1 report exactly); RoBERTa 0.993; ModernBERT 0.970; Luna 0.975; Qwen 0.969; NB 0.840; LR-All 0.820; ProtectAI 0.676 |
| A2 Markdown-link subset | Only 29 test rows (20 attack, 9 benign): too small for an AUROC, reported as such (A8) |
| A3 Obfuscation table (`results/obfuscation.md`) | FusionNN 0.977 / 0.958 / 0.937 / 0.878 at 0 / 5 / 10 / 20%. LR-All saturates: from 5%, 99.6–100% of rows score exactly 1.0, so its AUROC of about 0.5 is tied scores. A tie column was added so this is visible. |
| A4 Latency and memory (`results/latency.md`) | End to end on 300 test rows. FusionNN 7.8 ms/row on GPU and 97 ms on CPU, of which MiniLM embedding is 5.6 and 95 ms. DeBERTa-v3 26.8 and 487 ms. FusionNN is 3.4× faster on GPU and 5.0× faster on CPU; peak GPU memory is 1.17 GB vs 1.42 GB. |
| A5 Sentence-head hand check | Dropped by amendment A8: H-sent was not adopted, and the 25-fold automatic check reports localisation |

Corrections and other changes:
- **Conclusion text:** a single *training* dataset; the BIPIA operating point (7.5% / 6.0% TPR); only the semantic view matters in the ablations; the selector locates the insertion in both classes; F4/F7, obfuscation and latency sentences; and a note that the hand-written numbers defer to the generated tables.
- **Main table:** a Luna/judge threshold footnote.
- **Spec:** Table I labelled as raw splits, with the protocol-v2 sizes alongside, and amendment A8 added.
- **Code hygiene:** `assert` replaced by `raise` in `report.py`, `extra_eval.py` and `bipia.py`.
- **Environments:** `requirements.txt` (main) and `requirements-deberta.txt`.

Errors caught along the way:
- Nemotron's report edit renamed a loop variable and broke the decision table; it was restored.
- The obfuscation merge was missing the cluster columns.
- The latency parameter lookup read the wrong key (twice). One of the two was caused by a wrong key name in Claude's prompt.
- The first FusionNN timing left embedding out of the timed region.
- OCR found that DeBERTa tokenisation was left out of the timer. Re-measuring with it (and padding per batch) lowered DeBERTa's time, so the speed-ups fell from the first figures of 3.6× / 6.4× to 3.4× / 5.0×.
- OCR's one "blocking" item (Windows `ru_maxrss` units) was rejected. The `resource` module does not exist on Windows, and the script runs under Linux, where the units are KB.

Still open: W1–W9, the paper writing.
