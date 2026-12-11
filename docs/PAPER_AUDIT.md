# Paper-readiness audit of the training notebook

**Target:** `notebooks/ChatGPhish_FusionNN_training.ipynb` (commit `016ae0b`), judged as an IEEE conference paper or its companion artifact.
**Reviewers:** 6 fresh opencode runs on NVIDIA Nemotron 3 Ultra (read-only):
- OCR review (`ocr-review` skill) of the notebook builder code.
- Five Elephant-Goldfish personas: comprehension, structural, style, codebase-details and design critic.
**Verification:** Claude checked every finding below against the notebook outputs, `results/`, `runs/`, `fusion/` and `TRAINING_PLAN.md`. Raw reviewer reports are in `runs/audit/` (gitignored).

## Verdict

**Not ready as a paper. Major revisions needed.** The experiments are sound. Every reviewer agreed the protocol is rigorous, and every blocker that claimed the statistics or the data split were invalid turned out to be wrong when checked.

The problems are elsewhere:
- **Display bugs:** two notebook tables show wrong values.
- **Wrong sentence:** one claim in the Conclusion is false.
- **Missing analysis:** the whole-page (Set B) metrics promised in the spec are not computed for FusionNN.
- **Undocumented spec change:** the LLM judge was swapped without an amendment.
- **Not written as a paper:** the notebook is a results log. It has no related work, method, references or captions.

The reviewers' verdicts were Not ready (design critic) and Major revisions (the other four). OCR made no overall verdict.

## A. Confirmed defects (fix before anything else)

| # | Severity | Where | Problem (verified) | Fix |
|---|---|---|---|---|
| A1 | Blocker | Cell 22, decision tests | The 95% CI and raw p columns all show `None`. The cell reads `ci` and `p`, but `results/decision.json` stores `ci95_low`, `ci95_high` and `p_value`. Found by Claude; the reviewers missed it. | Read the right keys. |
| A2 | Blocker | Cell 30, human subset | Prints "disputed roots removed: 0". The file key is `disputed_benign_root_ids` (23 roots, 352 excluded test instances), and the cell reads `disputed_roots`. The Conclusion's "23" is correct. Four reviewers misread this as the Conclusion being wrong. | Read the right key. |
| A3 | Blocker | Cell 31, Conclusion | "identical model ranking" on the human-agreed subset is **false**. NB and the Qwen judge swap places: full set NB 0.9466 > Qwen 0.9384; subset Qwen 0.9380 > NB 0.9336. Found by Claude. | Say the ranking is unchanged except NB and Qwen, which swap. |
| A4 | Major | Cell 31 + spec Table IV | The spec names DeepSeek V4 Pro as the out-of-family judge, but Qwen 3.7 Flash was used, and no amendment records the switch (`TRAINING_PLAN.md` has no mention of Qwen). | Add amendment A4 with the reason: DeepSeek and Kimi failed or were too slow, so Qwen, the cheapest paid option, was used. |
| A5 | Major | Cells 27–28, spec RQ4-3 | Set B (whole pages) shows only `describe()` of FusionNN and LR-All scores. The spec promises TPR on B1–B3, false-alarm rate on clean B4 pages and precision at base rates. DeBERTa's `report.json` has these numbers; FusionNN and LR-All do not. | Compute the same page-level metrics for FusionNN and LR-All from `setb_scores.parquet` using their OOF thresholds. |
| A6 | Major | Cell 0, abstract | The abstract says results cover only "Phase 0 … Phase 2 … the final pooling choice". It is outdated and states no result. | Rewrite as a paper abstract with the headline numbers. |
| A7 | Major | All markdown cells | Section text is build instructions ("Load `runs/…`. Render tables for …"), not paper prose. | Replace with descriptive text. |
| A8 | Minor | Cell 31 | "catches only 60% of held-out F6 attacks" is true (`TPR@val1%` 0.596 in `gpu_queue.log` and the run report), but no notebook cell shows it. | Add a TPR at 1% FPR column to the generalisation table. |
| A9 | Minor | `build_notebook.py` | `allow_errors=True`, and the error count is printed but does not fail the build (OCR). | Exit non-zero when errors > 0. |

## B. Paper content missing (all five EGM reviewers agree)

1. **Related work** section positioned against BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt and LLMail-Inject. The spec promises a comparison table that doesn't exist.
2. **Method** section with the equations from `TRAINING_PLAN.md` IV-B to IV-F: pooling P1–P4 including the gated top-k (A3), branches, attention fusion, modality dropout 0.3, and the loss.
3. **Experimental setup:**
   - seeds 42, 52, 62, 72 and 82, and 5×5 StratifiedGroupKFold over leakage groups;
   - amendments A1 and A2, with A2 noted as made before any training;
   - the epoch rule (E = 7, median best epoch);
   - thresholds taken from OOF scores;
   - hyperparameters.
4. **Statistical decision rule** stated in the text: paired two-level cluster bootstrap, B = 2,000, Holm over the 5 pre-declared comparisons.
5. **Numbered captions** on every table and figure (Table I…, Fig. 1…).
6. **References** in IEEE format. The notebook has none, and the spec's list includes blog posts and arXiv preprints.
7. **Dataset counts explained.** Table I says 14,732 / 3,152 / 3,090, but the notebook shows 14,972 dev rows and 1,342 unpaired test rows after `exclude_f9=True, strict=True`. State the filtering.

## C. Reporting fixes (valid, small)

- **p-values:** report p < 0.001 instead of `0.0`. `stats.py:154–160` gives 0 when all 2,000 bootstrap deltas have the same sign, which is a correct result, not a bug. The smallest value it can resolve is 2/B = 0.001, so the result is p < 0.001.
- **CV numbers:** label them "descriptive only". The 25 folds share training data, so the SD error bars do not show independent variation (spec VIII-D).
- **Generalisation wording:** "beats" and "leads" are untested descriptive comparisons. Say so, and add per-condition bootstrap CIs.
- **Terminology:** call the F1–F8 retrains "leave-one-family-out". Keep "held-out families" for F4 and F7, which are test-only and already scored in Phase 1.
- **Pooling tie-break:** spec VIII-B.1 ranks P1 < P2 < P3 < P4 but does not rank k within P4. State that k = 1 counts as simpler than k = 3, which is how P4k1 (0.9849) beat P4k3 (0.9866), a gap of 0.0017.
- **Parameter count:** 487,297 trainable parameters plus the frozen MiniLM encoder (about 22.7 M) needed at inference.
- **Selection check:** it ran on one fold (seed 42, fold 0). Report the benign share too: 92.1% against 7.9% chance. Benign rows also have an inserted sentence, so this is good localisation for both classes, not a weakness.
- **Ablations:** add the reference row to the table and state the closest head: H-fam +0.0035, below the +0.005 bar.
- **Naming:**
  - Use "GPT-6 Luna (in-family)" consistently.
  - The domain named `docs` in the data should get a single description in the paper (Table I says GitHub READMEs).
- **Limitations:**
  - The gated top-k sends gradient only through the selected sentences.
  - Calibration: ECE is 0.076 for FusionNN and 0.048 for DeBERTa.
  - LR-All scores whole pages very high (mean 0.79), which is unexplained.
  - Each obfuscation rate uses a single seed.
  - Only 62 benign clusters.

## D. Reviewer claims rejected after checking

| Claim (reviewer) | Why rejected |
|---|---|
| p = 0.0 is "impossible", so the bootstrap is broken and all statistics are invalid (design B1, others) | `stats.py` computes p = 2·min(share of deltas ≤ 0, share ≥ 0). If no replicate crosses 0, the result is p < 1/B. This is correct; only the display needs changing (see C). |
| Raising the group limit to 10% (A2) was post-hoc gaming that leaks benign rows into test (design B2) | A2 is dated "before any model training or test scoring" (`TRAINING_PLAN.md:577`). A leakage group keeps near-duplicates in the **same** fold, which prevents leakage rather than causing it. |
| Choosing the "best encoder" on validation is double-dipping (design B4) | The comparison family is pre-declared in the frozen spec (`TRAINING_PLAN.md:443`), and selection uses validation, never test. |
| Luna was left out of the family to hide a loss (design B5) | Luna is excluded because it wrote about 40% of the paraphrases (in-family), as declared. FusionNN (0.977) also scores higher than Luna (0.964). |
| The 5th comparison against DeBERTa is missing (structural B2) | It is in `decision.json`: −0.022 [−0.037, −0.010], Holm p < 0.001, "inferior". |
| DeBERTa domain and LOFO retrains break the frozen-test rule (structural B4) | Spec VII-D.2 prescribes these retrains. Each run's `train_query` excludes the held-out family or domain. |
| DeBERTa LOFO F1 = 1.000 must be leakage (style #12, design B3) | Verified: `train_query "family != 'F1_override'"`. The test set has 82 attack and 664 benign rows. Perfect separation on a small, distinctive family is plausible. |
| The F8 number 0.969 is copied from Common Crawl (codebase #3) | Common Crawl is 0.999. F8 is 0.9687, which rounds to 0.969. |
| abl_fam is not a clean head test (codebase #6) | abl_fam is exactly "base + family head", which is the adoption test the spec defines. |
| ProtectAI cannot have a validation AUROC (style #7) | A zero-shot model can still be scored on the validation split, which is what this value is. |
| Benign selection share 92% is "chance" or means a "non-existent insertion" (style #11, codebase #8) | Chance is 7.9%. Benign rows have a benign inserted sentence, and all 2,767 validation rows have one. |
| Cells can show stale numbers from earlier kernel state (OCR #6–8) | The notebook is executed top to bottom in a fresh kernel by `build_notebook.py`. This is only a risk if someone runs cells by hand out of order. |
| The new `[dr][eo]berta` glob in `report.py` is fragile (OCR) | It matches exactly `deberta` and `roberta`. Verified output lists all 12 DeBERTa runs. |

## E. Suggested order of work

1. Fix A1–A3 (one-line key fixes plus one sentence), rebuild, push.
2. Add amendment A4 (judge swap) to `TRAINING_PLAN.md`.
3. Compute Set B page metrics for FusionNN and LR-All (A5) and per-condition CIs and TPR for generalisation.
4. Turn the notebook into paper form: abstract, related work, method, setup, statistics, captions, references (A6, A7, B).

Steps 1–3 are code (Nemotron worker, then OCR review). Step 4 is writing, best done as a separate LaTeX IEEE paper (IEEEtran) with the notebook as its companion artifact.

## F. Found while fixing (open, needs a decision)

**FusionNN scores saturate at 1.0 (Major).** FusionNN probabilities are produced under bf16 autocast (`fusion/trainloop.py:38`), so confident scores round to exactly 1.0:
- 519 of the 1,342 unpaired test rows score exactly 1.0, with 247 distinct scores (1,011 of 2,684 in the paired test view, 355 distinct). An earlier draft of this report said "1,011 of 1,342", which mixed the two views.
- The frozen 1% OOF threshold is therefore 1.0000000000000002, and FusionNN flags nothing at 1% FPR: TPR 0 on the test set (`main_table.json`) and on Set B (`results/page_level.md`).
- AUROC is computed over many ties, so 0.977 probably understates FusionNN.

The fix is to score logits in fp32 and rank on logits. That changes OOF thresholds and test scores, so it means re-running Phase 2 OOF for P4k1 and the final scoring. Under the frozen protocol it needs a dated amendment (A6), because the test set would be rescored.

## G. Status of fixes (2026-12-11)

Fixed and pushed:
- A1–A3, A8 and A9.
- A4 (amendment A4, plus A5 for the pooling tie-break).
- A5: Set B page metrics for FusionNN and LR-All, in `results/page_level.md`.
- Per-condition AUROC CIs and TPR at 1% FPR, in `results/generalisation_ci.md`.

Still open:
- A6, A7 and section B (paper writing).
- The section C wording items.
- Section F.

## H. Section F resolved (2026-12-11, amendment A6)

`predict()` now runs inference in fp32 and returns float64 probabilities; training is unchanged. Re-run: P4k1 and P4k3 CV, pooling choice, final FusionNN test, Set B and obfuscation, and FusionNN generalisation. The bf16 outputs are kept locally under `*_bf16`.

| FusionNN | bf16 (before) | fp32 (after) |
|---|---|---|
| Unpaired test rows scored exactly 1.0 | 519 of 1,342 (paired view: 1,011 of 2,684) | 0 |
| Distinct unpaired test scores | 247 | 1,342 |
| CV AUROC P4k1 / P4k3 | 0.9849 / 0.9866 | 0.9900 / 0.9902 |
| Pooling choice | P4k1 | P4k1 (within 0.002, simpler) |
| Epoch E | 7 | 10 |
| Test AUROC | 0.9766 [0.9615, 0.9898] | 0.9766 [0.9607, 0.9901] |
| TPR at frozen 1% OOF threshold | 0.000 | 0.870 (FPR 0.036) |
| Holm decision | 4 superior, 1 inferior | unchanged (Qwen p = 0.002) |

Generalisation:
- FusionNN still beats LR-All in all 12 conditions.
- FusionNN still leads DeBERTa only on Luna→Nemotron, now 0.928 vs 0.895.
- F8 fell from 0.818 to 0.785. Wikipedia rose from 0.959 to 0.976, and docs from 0.952 to 0.968.

Still bf16-scored:
- P1–P3 and the ablations.
- The ablations are compared with the bf16 P4k1 run.
