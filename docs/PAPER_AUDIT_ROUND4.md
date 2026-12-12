# Paper-readiness audit, round 4 (cmdc)

**Target:** `notebooks/ChatGPhish_FusionNN_training.ipynb` at commit `03de061`. This is after the round-3 fixes: F4/F7, Markdown-link, obfuscation, latency, A8.

**Reviewers:** six fresh **cmdc** runs (Command Code CLI 1.96.1) on `qwen/qwen3.7-flash`, the cheapest paid model on the Go plan.
- Comprehension and structural ran sequentially; at your request, the other four then ran in parallel.
- All ran in default permission mode (read-only), and none wrote a file.
- OCR rules and diff: cmdc cannot run the `ocr` CLI, so Claude ran `ocr delegate preview` and `ocr delegate rule --from ea33629~1` and gave cmdc the rules (`runs/audit/ocr_rules.md`) and the matching diff (`runs/audit/ocr_diff.patch`), as the ocr-review skill specifies.

**Verification:** Claude checked every finding against the notebook, `results/`, `runs/`, `fusion/`, `TRAINING_PLAN.md` and the dataset loader. Raw reports are in `runs/audit/` (gitignored).

## Verdict

**Not ready as a paper; major revisions needed. The experiments and numbers hold, and the work left is mostly writing plus a few small fixes.**

| Reviewer | Verdict |
|---|---|
| Comprehension | Not ready |
| Structural | Major revisions |
| Style | Major revisions |
| Codebase-details | Major revisions |
| Design critic | Major revisions |
| OCR | No blocking issues |

All five Elephant-Goldfish reviewers again say the work reads as a lab notebook, not an IEEE paper. The codebase reviewer checked the parameter counts, CV statistics, selection-check aggregates, BIPIA reproduction check and most AUROCs, and found them internally consistent. The design critic credits the transparency, the cluster bootstrap and the generalisation breadth.

## A. Confirmed issues

### Errors in the generated output (fix)

| # | Issue (verified) | Raised by |
|---|---|---|
| E1 | `results/subsets.md`: the Markdown-link section repeats the F4/F7 note ("F4/F7 families were never in any training set"). It is a copy-paste bug in `report.py` `_subsets`. | structural #9 |
| E2 | The main-table "Params" entry for ProtectAI reads "184M (DeBERTa-v3-base)". It should say it is the public, already fine-tuned `protectai/deberta-v3-base-prompt-injection-v2`, used zero-shot, so it is not confused with our own DeBERTa row. | style N4, design F2, codebase #3 |
| E3 | `results/bipia.md` has two top-level headings. | comprehension #14 |
| E4 | Conclusion: "LR-All probabilities saturate at 1.0 from a 5% rate" is slightly imprecise. At 5%, 99.6% of rows are tied (7 distinct values); full ties start at 10%. | structural #15 |
| E5 | The Phase 2 per-fold cell prints a pandas `FutureWarning` (`groupby().apply`). | comprehension #17, design F11 |

### Analysis promised in the spec but missing

| # | Issue | Raised by |
|---|---|---|
| M1 | **Error analysis at the frozen operating point** (spec VII-G.2): a confusion matrix, false negatives by family, and false positives by benign kind and source domain. None exists. It can be computed from the saved test scores with no GPU. | design F19 |

### Small additions and clarifications (all valid)

- **"Multimodal"** in the title: all three views come from the same text. "Multi-view" (three-view) fusion is more accurate. Raised by style, codebase and design.
- **Parameters:** report the total loaded at inference, about 23.2 M (487,297 trainable + 22,713,216 frozen MiniLM), next to DeBERTa's 184.4 M, as well as the trainable count. Raised by comprehension and structural.
- **F4/F7:** report F4 and F7 separately as well as combined (comprehension).
- **Reverse BIPIA:** the Conclusion should say DeBERTa was not run in reverse (codebase; A7 already says so).
- **Chance rate:** state that the 7.9% selection chance is the mean of 1/(number of sentences) per row (codebase).
- **Residual input:** explain the 1,414 inputs (384 + 30 + 1,000) (codebase).
- **Phase 1 table:** label ProtectAI as zero-shot in the table itself (codebase).
- **Dataset counts:** give the row breakdown. Train goes 14,732 → 12,494 after excluding F9 → 12,344 after `strict`; validation goes 3,152 → 2,690 → 2,628 (codebase; verified with the dataset loader).
- **Equation (2):** it divides by *k*, but A3 and the code divide by the number of valid selected sentences (*k_eff*) when fewer than *k* exist. Align the equation (design F20).
- **Thresholds:** state why the page-level and BIPIA thresholds differ. FusionNN and LR-All use OOF thresholds; DeBERTa uses its validation thresholds because it was trained once on train/validation with no OOF scores (design F9).
- **Audits:** explain that the 18% disputed-label figure (Phase 0 audit of 100 benign items) and the 23 disputed roots (three-annotator subset) are different audits (design F16).
- **CV vs test:** discuss the gap between CV AUROC 0.990 and test 0.977 (structural #8).
- **Ceiling:** discuss near-ceiling encoder AUROC and what each model exploits (structural #7, design F18).
- **`bipia.py`:** `test_texts` is reused for two datasets, and the check expects a fixed 800 rows; derive it from the data (OCR #1, #2).

### Optional extra compute (reviewers asked; not required for correctness)

- **fp32 ablations:** re-run the 8 ablations with fp32 inference so they share the headline scale. That is about 8 × 35 min of GPU time (design F7). The current bf16 comparison is internally consistent and disclosed.
- **Generalisation tests:** paired tests for the 12 generalisation conditions (design F8). By design they are descriptive.

### Paper writing (unchanged, W1–W9)

- Abstract, introduction with contributions, and related work with the positioning table.
- Method and setup in prose, numbered IEEE captions, and IEEE references.
- Reproducibility and ethics statements, and threats to validity.
- An author block and an IEEE section order (structural #1–#3).

## B. Reviewer claims rejected after checking

| Claim | Why rejected |
|---|---|
| "DeBERTa catches only 60% of held-out F6 attacks" is false, because recall is 99.5% (codebase #1) | It read the Phase 1 report. The sentence is about the leave-F6-out retrain: `runs/phase3/deberta/lofo_F6_download/report.json` has `tpr_at_val_1pct` 0.596 and `fpr_at_val_1pct` 0.0693, exactly as written. |
| The Qwen Holm-adjusted p (0.002 = raw) suggests a bug (design F17) | Qwen has the largest raw p of the five (the others are 0.0), so in Holm's step-down it gets multiplier 1. 0.002 is correct. |
| The B = 1,000 DeBERTa CIs are "artificially wider" (design F3) or "narrower / optimistic" (codebase #6) | The two reviewers contradict each other. Fewer bootstrap replicates add Monte Carlo noise to the interval ends, with no systematic direction. It is disclosed. |
| The Conclusion omits the reverse BIPIA direction (structural #17) | It is there ("Trained on BIPIA and tested on ChatGPhish, FusionNN reaches 0.570…"), and the reviewer quotes it. |
| Structural and lexical views give "marginal gains" (structural #16) | Removing them gives 0.988 and 0.985, against the 0.985 reference, so AUROC does not fall. No gain is shown, which is what the Conclusion says. |
| F4 + F7 = 165 + 87 = 252 attack rows (structural #10) | 165 already counts both families (78 F4 + 87 F7). |
| MiniLM has 22,072,576 parameters, not 22.7 M (style M8) | Counted from the loaded model: 22,713,216. |
| "The DeBERTa head is untrained" is wrong or ambiguous (codebase #9) | In the latency test the head is deliberately untrained (random init, speed only), as stated. Speed doesn't depend on the weights. |
| Choosing the best encoder by validation AUROC is circular (comprehension #5) | It was pre-declared (spec VIII-D), and the test set played no part. |
| The artifact-inventory table is empty (comprehension #12) | It is an export artifact (a print header followed by the table). The table renders below it. |
| Test AUROC "DeBERTa 0.999 → 0.977 fusion" shows a gap (comprehension #4) | It compares two different models. |
| Reported p-values must be exact (design F6) | With B = 2,000 and no crossing of 0, the bootstrap resolves only p < 0.001. Exact smaller values do not exist for this test. |

## C. Suggested order

1. **E1–E5 and M1 plus the small clarifications (about 1 h, no GPU).** This includes the error-analysis tables, "multi-view" wording, total parameters, the F4/F7 split, equation (2) and the threshold note.
2. **Optional:** fp32 ablations, about 4.5 GPU-hours.
3. **Writing W1–W9:** paused at your request.

## D. Status after the fixes (2026-12-12): round 4 plus the external review

Coding was done by cmdc on `qwen/qwen3.8-flash`, the cheapest strong paid model at $0.16/$0.47 per 1M tokens. cmdc returns exact search-and-replace edits (`tools_local/cmdc_edit.ps1`). OCR was then run with cmdc: no blocking issues, and every new number was confirmed against the artifacts. Claude checked every output.

**Round-4 output errors and the missing analysis:**
- E1–E5 fixed: the subsets note, the ProtectAI label, the duplicate BIPIA heading, the saturation wording and the pandas warning.
- M1 added: `results/error_analysis.md` (confusion matrix, missed attacks by family, false alarms by benign kind and source). 72% of FusionNN's 88 missed attacks are in the never-trained F4/F7 families.

**Small additions:**
- "Multi-view" wording.
- Total loaded parameters (about 23.2 M).
- F4 0.931 and F7 0.927 reported separately.
- The note that DeBERTa was not run on reverse BIPIA.
- The chance-rate definition and the residual 1,414 inputs.
- Model types in the Phase 1 table.
- The F9/strict row breakdown.
- A3's form of equation (2).
- The threshold-source note and the two-audits clarification.

**External review:**
- **README:** brought up to date (final AUROCs, the Qwen judge, workers, "Private repository" removed).
- **"TPR at 1% test FPR":** now labelled descriptive.
- **Limitations added:** a single payload bank with two paraphrasers, Set B drawn from the same bank, and the adapted BIPIA subset.
- **Page-disjoint CV (amendment A9):**
  - **Test set:** already fully disjoint in pages, seeds and roots.
  - **CV folds:** shared pages (99.2%).
  - **Page-level grouping:** combined with seeds and roots it chains 82% of rows into one group, so a page-only check was run instead.
  - **Result:** P4k1 0.9989 and LR-All 0.9826, against 0.9900 and 0.9446 for standard CV. Shared seeds and roots inflate CV more than shared pages, so the standard grouping is the stricter one.

**Robustness:** the error analysis raises an error instead of silently falling back to a 0.5 threshold, and page grouping rejects missing `page_id` values.

**Open:**
- **Licence:** waiting for your choice.
- **Repository visibility:** it is public now; your decision.
- **Optional:** fp32 re-runs of P1–P3 and the ablations (about 6.5 GPU-h).
- **Paper writing:** W1–W9.
