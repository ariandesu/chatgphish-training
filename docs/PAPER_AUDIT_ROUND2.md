# Paper-readiness audit, round 2

**Target:** `notebooks/ChatGPhish_FusionNN_training.ipynb` at commit `8d87075`. This version is after the round-1 fixes and the fp32 rescoring (amendment A6).

**Reviewers:** six fresh opencode runs on NVIDIA Nemotron 3 Ultra, run one at a time because parallel runs hit HTTP 429:
- OCR review of the notebook builder, `report.py`, `extra_eval.py` and `trainloop.py`.
- Five Elephant-Goldfish personas: comprehension, structural, style, codebase-details and design critic.

**Verification:** Claude checked every finding below against the notebook, `results/`, `runs/`, `fusion/` and `TRAINING_PLAN.md`. Raw reports are in `runs/audit/` (gitignored).

**Process note:** the style reviewer broke the read-only instruction and wrote `notebook_review_findings.md` in the repo root. It was moved to `runs/audit/style_wrote_this_file.md`; nothing else was changed.

## Verdict

**Still not ready as an IEEE paper. Major revisions are needed, but the remaining work is mostly writing and a few added analyses.**

All five Elephant-Goldfish reviewers gave the same verdict: "Major revisions" from four of them and "Not ready" from the design critic. They also agree on the following:
- **Round-1 fixes:** they hold.
- **Numbers:** the numbers in the text match `results/`. The codebase reviewer re-derived the 12/12 and 11/12 generalisation counts, the NB/Qwen swap and the 23 roots / 1,179 rows, and all check out.
- **Statistics:** the protocol and statistics are sound.

What keeps the notebook from being a paper:
- It is still written as a results log.
- Four analyses promised in the frozen spec are missing.
- The test-set rescoring needs to be shown, not just disclosed.

## A. Confirmed issues

### Must fix (methods and analyses)

| # | Issue (verified) | Raised by | Fix |
|---|---|---|---|
| A1 | **The test set was scored twice (A6) and only the fp32 run is shown.** Spec VIII-E says "scored once". A6 discloses the rescoring, but the bf16 decision table is not in the notebook. I checked commit `bed46ee`: under bf16 the five verdicts were identical (4 superior, 1 inferior, all p < 0.001), so the conclusion holds either way. | design, comprehension, style, codebase | Show the bf16 and fp32 decision tables side by side as a sensitivity check. State the double scoring in Limitations and the abstract. |
| A2 | **BIPIA cross-benchmark missing.** Spec VII-D promises it. No `runs/` folder or code mentions BIPIA. | design | Run it, or drop it from the spec with an amendment. |
| A3 | **Reliability diagram and PR curves missing.** Spec VII-G.3 lists them as publication figures; only `roc.png` and `obfuscation.png` exist. | design, structural, style | Generate both figures from the saved scores (no retraining). |
| A4 | **Sentence-selection check covers one fold only** (seed 42, fold 0). The 99.3% claim rests on it. | design | Run it on all 25 folds and report mean ± SD, or qualify the claim. |
| A5 | **Precision at base rate is reported as 1.0 for DeBERTa.** This comes from 0 false positives on 59 clean pages (Wilson upper bound 6.1%). At that bound, precision at 1:10,000 would be about 0.0015. | comprehension, structural, codebase | Report precision using the Wilson interval bounds, or omit it when there are 0 false positives. |
| A6 | **"1pct" page-level label is misleading.** FusionNN's OOF 1% threshold gives 3.4% FPR on clean B4 pages (2/59, CI 0.9–11.5%). | design | Relabel it as "OOF 1% threshold" and show the achieved FPR. |
| A7 | **The bf16 defect is described but not shown.** The claim also had the wrong count: "1,011 of 1,342" mixed the paired (2,684-row) and unpaired views; the unpaired count is 519 of 1,342. | codebase | Add a cell that counts scores equal to 1.0 in `fusion_P4k1_bf16/test_scores.parquet`. |

### Must write (paper form): all five EGM reviewers

| # | Missing |
|---|---|
| W1 | **Abstract.** It still says "This notebook loads…", gives no result, and omits that FusionNN is inferior to DeBERTa. |
| W2 | **Introduction** with contributions and a scope statement. |
| W3 | **Related work**, plus the comparison table promised in spec II. |
| W4 | **Method in prose and equations**: views, P1–P4, gated top-k (A3), attention fusion, the residual (384 + 30 + 1,000 = 1,414 inputs), and modality dropout 0.3. |
| W5 | **Experimental setup:** seeds, the 5×5 grouped CV, leakage groups with A1/A2, epoch rule, OOF thresholds, and hardware. Also explain the dataset counts: dev 14,972 = train 12,344 + val 2,628 after `exclude_f9` and `strict`, versus 14,732 / 3,152 / 3,090 in Table I. |
| W6 | **Numbered captions** on every table and figure, with cross-references. |
| W7 | **IEEE-format references.** Drop `[20]`, the Elephant-Goldfish GitHub repo, which is a tooling reference and not a citation. |
| W8 | **Reproducibility / artifact appendix** (code, data access, versions, commands) and an **ethics statement**. |
| W9 | **Expanded Limitations:** 62 benign test clusters, ECE 0.083 for FusionNN vs 0.048 for DeBERTa, the A5 tie-break chosen post-hoc, P1–P3 and ablations still bf16, and DeBERTa CIs using B = 1,000. |

### Small corrections (verified)

- **Parameter count:** "under 1 M parameters" should say 487,297 trainable plus about 22.7 M frozen MiniLM.
- **Typo:** the Conclusion reads "Hardest families: F6 and F8. at the validation…". Also add that DeBERTa's 60% on F6 comes at an actual FPR of 6.9%.
- **Excluded-row counts:** the human-subset cell prints "352 excluded test instances" next to 1,179 kept rows. 352 is the count in the paired view (2,684 rows); the unpaired view excludes 163. Label both.
- **Tie-break wording:** say "P4k1 kept … simpler" is a post-hoc tie-break (A5).
- **Ablation wording:** say "removing the semantic view drops CV AUROC to 0.943" is bf16-scored.
- **CV labelling:** label per-seed SD and the CV tables "descriptive only".
- **Main table:** add AUROC 95% CI and TPR at the actual 1% test FPR (0.7375) to the displayed table. Mark GPT-6 Luna as in-family. Add a parameters column.
- **Spec Table IV:** it still names DeepSeek V4 Pro (A4 records the switch). Update the table.
- **ProtectAI:** note it is zero-shot (its log has no epoch lines).
- **Bar chart:** the LOFO bar chart now includes `fusion_P4k1_bf16`. For the paper figure, show only the fp32 model.
- **OCR minors:**
  - `_map_deberta_folder` silently falls back on unknown folders; add a warning.
  - `p.split(os.sep)` is not portable; use `Path(p).parts`.

## B. Reviewer claims rejected after checking

| Claim | Why rejected |
|---|---|
| "DeBERTa catches only 60% of F6" is wrong; it is 16% (codebase #7) | They are two different metrics. `tpr_at_val_1pct` = 0.596 at the validation threshold (FPR 0.069), and `tpr_at_test_fpr_1pct` = 0.1616. The sentence says "validation threshold" and is correct. |
| "test FPR 0.036" conflates metrics (codebase #3) | `fpr_at_oof_1pct` = 0.0361 is the test FPR reached at the OOF threshold, which is what the text says. TPR at an exact 1% test FPR (0.7375) is a useful addition, listed above. |
| Rounding 0.9766 → 0.977 or 0.9607 → 0.961 is a "misrepresentation" (codebase #1, #2; comprehension #1) | This is standard 3-decimal rounding. |
| Holm should exclude the DeBERTa comparison because it is "inferior" (comprehension #2) | The bootstrap p-values are two-sided, and Holm controls the family-wise error for two-sided tests. The family was pre-declared (spec VIII-D). |
| The comparator was chosen post-hoc (style #4) | DeBERTa was chosen by validation AUROC as pre-declared, not on test. |
| `allow_errors=True` silently corrupts outputs (OCR #1) | Errors are kept as error outputs. Since round 1, `build_notebook.py` counts them and exits 1. The latest build had 0 errors. |
| Duplicate `instance_id`s could corrupt the CI merge (OCR #3) | Checked: no phase-3 parquet has duplicate ids. Validation would be good hygiene but is not a defect. |
| The `[dr][eo]berta` glob is over-broad (OCR #8) | Only `deberta` and `roberta` folders exist. |
| bf16 Set B means being lower "suggests more than rounding" (codebase #24) | The fp32 final model was retrained with E = 10 instead of 7 (A6), so the scores come from a different model. |
| Obfuscation figure may use bf16 scores (comprehension #15) | `report.py` reads `runs/final/fusion_P4k1`, the fp32 run. |
| 23/623 = 3.7% label noise (style #9) | 23 is benign roots and 623 is annotation items, so the ratio is meaningless. |
| Empty "Artifact Inventory" table (structural M1) | This is an export artifact: a print header followed by the table. |
| 352 excluded = 26% of the test set (structural M10) | 352 is from the 2,684-row paired view. In the unpaired view it is 163 of 1,342 (12%). |

## C. Suggested order

1. **Code, about 1.5 h, no GPU:**
   - A1 sensitivity table and A7 evidence cell.
   - A3 reliability diagram and PR curves.
   - A5/A6 page-level labels and intervals.
   - The small corrections and OCR minors.
2. **Compute, about 1 h, GPU:**
   - A4 selection check on 25 folds.
   - A2 BIPIA: about 1–2 h more if it is run; otherwise drop it with an amendment.
3. **Writing, about 3–4 h:**
   - W1–W9, best done as an IEEEtran LaTeX paper.
   - The notebook stays the companion artifact, with captions and a reproducibility section added.

## D. Status after the code fixes (2026-12-12)

Done (Nemotron wrote the code; OCR found no issues; Claude checked every output):
- **A1:** bf16 sensitivity decision table (`results/decision_bf16.*`). It gives the same five verdicts as fp32.
- **A7:** saturation evidence (`results/bf16_defect.json`), showing both views. This also corrected an earlier error: the unpaired count is 519 of 1,342, not "1,011 of 1,342". The paired file has 1,011 of 2,684. A6, the Conclusion and both audit docs are corrected.
- **A3:** PR curves and reliability diagram (`results/figures/pr.png`, `reliability.png`).
- **A5, A6:** page-level threshold labels now name their source, and precision at base rates has Wilson-bound intervals.
- **Small corrections:**
  - Main table gains a CI column, TPR at 1% test FPR, a parameters column and the Luna in-family label.
  - 352/163 exclusion labels.
  - Conclusion typo and parameter wording.
  - Tie-break marked post-hoc, plus the limitations added.
  - "Descriptive only" notes on the CV tables.
  - ProtectAI zero-shot note and dataset-count note.
  - Spec Table IV names Qwen.
  - The bf16 rows are kept out of the LOFO chart.
- **OCR minors:** a warning on unknown DeBERTa folders, `Path(p).parts`, and parquet validation.

Still open:
- **A2 BIPIA:** run it, or drop it by amendment.
- **A4:** sentence-selection check on 25 folds (GPU).
- **W1–W9:** paper writing.

## E. A4 done (2026-12-12)

The sentence-selection check was run on all 25 CV folds (P4k1, 10 epochs, fp32 inference). Results are in `runs/phase2/selection_check_25.json` and the notebook's section VIII.

| Top-1 sentence inside the inserted text | 25 folds (mean ± SD, range) | Earlier single fold |
|---|---|---|
| Attack rows | 98.4% ± 0.8 (96.9–99.5) | 99.3% |
| Benign rows | 90.9% ± 4.3 (79.7–96.0) | 92.1% |
| Chance | 7.9% | 7.9% |

The Conclusion now cites 98.4%, and the "one fold" limitation is removed. OCR found two bugs in the new display cell: it read the wrong JSON key (`per_fold` instead of `folds`) and was missing an import. Both are fixed.

Still open:
- **A2 (BIPIA):** waiting for the user's decision to download it or drop it.
- **W1–W9:** paper writing.

## F. A2 done (2026-12-12): BIPIA cross-benchmark

The user approved the download. BIPIA (`github.com/microsoft/BIPIA`, MIT; tables CC BY-SA 4.0) was cloned into `external/` (gitignored). Only its JSON files were read; none of its code was run. The construction is recorded in amendment A7. Results are in `results/bipia.*` and the notebook, section XIII.

| AUROC (cluster bootstrap 95% CI) | FusionNN | LR-All | DeBERTa-v3 |
|---|---|---|---|
| ChatGPhish → BIPIA test (600 attack / 200 benign) | 0.767 [0.716, 0.813] | 0.621 [0.565, 0.672] | 0.553 [0.488, 0.611] |
| BIPIA train → ChatGPhish test | 0.570 [0.534, 0.611] | 0.520 [0.491, 0.550] | not run |

Checks:
- **Frozen models:** the reloaded FusionNN and refitted LR-All reproduce their saved ChatGPhish test scores exactly (maximum difference 0.0).
- **DeBERTa:** it was retrained with its phase-1 settings because its weights were not saved. It reaches ChatGPhish test AUROC 0.998, against 0.999 for the original.

Two bugs in Nemotron's report code were caught by Claude's independent recomputation and fixed:
- DeBERTa rows were counted twice.
- Reverse LR-All probabilities saturated at exactly 1.0, so it is now ranked by its logit.

OCR found no blocking issues.

Still open: W1–W9, the paper writing.
