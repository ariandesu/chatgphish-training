# Paper audit, round 8: state of the model training after the five-seed retrains

Audited version: `2c469b9` (public files only, plus `results/` and a seed-run log extract). Date: 2026-12-17. Four read-only reviews, each a fresh opencode run on Muse Ember 1.1 (Meta API) in a copy of the repository that holds no dataset, raw human labels or answer key:

| Method | Review |
| --- | --- |
| elephant-goldfish, design critic | methodology (hostile reviewer) |
| elephant-goldfish, codebase details | every A17/A18 number and claim against `results/seeds.*`, the seed logs and the code |
| elephant-goldfish, implementation readiness | whether the remaining work can be run without re-selection |
| open-code-review (delegate mode) | code changed in `7e676b2..HEAD` |

Raw reviews: `runs/audit/round8_2026-12-17/` (not committed). The findings below were checked against the files by Claude; a finding is listed only if it holds.

## Verdict

**The core training is done and sound; the paper is not ready to submit.** All four reviews agree that the five-seed matched comparison (A17) was run as specified with nothing re-selected, and that it supports one firm conclusion: on the dataset's labels, every DeBERTa-v3 seed scores above every FusionNN seed (AUROC 0.9972-0.9995 against 0.9666-0.9769). No further retraining of the main models is needed for a dataset and benchmark paper with narrowed claims. What blocks submission is the adjudication (A18 has a blinding flaw and no return protocol), a few code guards and text errors, the open experiments, and the release.

## Round-7 gaps now

| Round-7 gap | Now |
| --- | --- |
| One training seed per final model | Closed for FusionNN and DeBERTa-v3 (five seeds each, matched training rows). RoBERTa and ModernBERT are still one seed |
| Unmatched headline training data | Matched comparison exists (A17); the frozen decision and README Table II still compare a 14,972-row FusionNN with 12,344-row encoders and must be labelled so |
| Eight text problems, fallbacks | Closed |
| Adaptive attacker | Open (A19 not designed) |
| Disputed labels not adjudicated | Open; sheet built but must be rebuilt (finding 1) |
| BrowseSafe training control | Open (optional) |
| Nominal 1% threshold does not hold | Reported; five seeds confirm it for both models (test FPR 0.15% to 6.2%) |

## Confirmed: fix before adjudication or release (no retraining)

| # | Severity | Finding | Evidence | Fix |
| --- | --- | --- | --- | --- |
| 1 | Blocker | The blinded sheet can be un-shuffled. Disputed items fill positions 0-95 and controls 96-135 before the shuffle, and both the shuffle seed (13) and the counts are published, so anyone can recover which rows are controls. Found by three of four reviews | `fusion/adjudication.py:188,196,250`; `TRAINING_PLAN.md` A18 "(seed 13)" | Shuffle with a secret seed kept only in the private roles file; drop it from `summary.json` and A18; keep the seed-13 control draw. Roles and selection do not change, so this is not re-selection |
| 2 | Blocker | No adjudication protocol: number of adjudicators, independence, allowed labels, instructions, merge and tie rule, handling of contested and validation items, what "main metrics against adjudicated labels" means, and what is done if control agreement is low. No code reads the returned answers | `TRAINING_PLAN.md` A18 (4); template only has `adjudicated_label` | Commit a protocol amendment and a tested scorer before the sheet goes out. Primary outcomes should be reversal and confirmation rates by direction with intervals; model metrics only on a predeclared row set. Controls are a sanity check on easy items, not an estimate of bias on disputed items |
| 3 | Major | `fusion/seeds.py` accepts a DeBERTa report with no recorded seed, and checks none of the other A17-fixed settings (FusionNN epoch, pooling, thresholds; DeBERTa train rows, epochs, lr) | `fusion/seeds.py:225-227` | Fail when the seed is missing or any recorded setting differs; add loader tests. Published numbers are unaffected (all records match) |
| 4 | Major | The A17 interval is labelled a 95% CI for the mean-of-seeds difference, but each bootstrap replicate draws one seed per model, so it is an interval for a single random seed pair (wider than a CI for the mean). The method is the one A17 specified; the label is wrong. p = 0.0010 is the smallest attainable value (2/2,001) | `fusion/seeds.py:157-179`; `results/seeds.md:32`; A17 (4) | Relabel it "single-seed-pair interval" and write p <= 0.001. Optionally add an estimand-matched interval as a disclosed amendment |
| 5 | Major | Provenance text says all A17 runs record uncommitted code changes; only the FusionNN fits record a commit and that flag. DeBERTa reports record neither | `TRAINING_PLAN.md` A17 result; `docs/PROVENANCE.md:41`; `baselines_strong/strong_baselines.py` | Restrict the sentence to FusionNN; say the DeBERTa runs rest on the chain log and the working tree at `5c1e517` |
| 6 | Major | The A17 row of `docs/REPRODUCIBILITY.md` gives the DeBERTa command only as extra flags; with the scorer's defaults it would train 3 epochs, not 4 | `docs/REPRODUCIBILITY.md:48`; `strong_baselines.py` `--epochs default=3` | Give the full command from `tools_local/chain_seeds.sh` |
| 7 | Major | The release package cannot recompute `results/seeds.*`: per-seed test scores are not exported | `fusion/export_repro.py:52-70`; `fusion/seeds.py:345-347` | Export per-seed test scores and thresholds (not weights) |
| 8 | Major | The release exporter skips missing inputs with a printed message and still writes a manifest | `fusion/export_repro.py:73-77,100-102,141-142,190-191,312-314` | Add a release mode that raises on any missing expected file |
| 9 | Minor | Duplicate ids in `annotation_items.csv` would pass the set check and silently keep the last text | `fusion/adjudication.py:85,96` | Reuse `_validate_id_set` from `fusion/human_audit.py` |
| 10 | Minor | FusionNN seed 62 started twice and seed 72 was stopped and restarted; provenance does not say so. The log shows the first seed-62 run was cut off when the chain was relaunched at 18:13 and the reported model is from the 18:14 run | `runs/gpu_queue.log` | One sentence in `docs/PROVENANCE.md` |
| 11 | Minor | The column "own 1%" is not each FusionNN seed's own threshold (one frozen CV threshold for all seeds); the README sentence on test FPR across seeds lacks this | `results/seeds.md`; `README.md:103` | Rename for FusionNN or add the clause |
| 12 | Minor | `docs/REPRODUCIBILITY.md:22` lists only the CV seeds and one bootstrap | | List the DeBERTa seeds and both bootstraps |

### Status of these fixes (2026-12-17, same day)

Fixed: 1 (sheet rebuilt with a secret shuffle seed kept in `runs/adjudication/shuffle_PRIVATE.json`; same 136 items and roles, new order; the seed-13 sheet is kept in `runs/adjudication/superseded_136_seed13/` and must not be handed out), 3, 4 (relabelled; numbers unchanged), 5, 6, 7 (`seeds_test_scores.csv` and `seeds.json` in the package; all ten AUROCs recompute from it), 8 (`fusion.export_repro --strict`, also for A14 rows and `seeds.json`; the release script uses it), 9, 10, 11 (FusionNN columns now read "frozen"), 12. 190 tests pass. Open: 2 (needs the owner's decisions on who adjudicates and how).

## Paper framing (for the owner's paper request; no code change)

- Lead with the matched five-seed comparison; label the frozen decision and README Table II as unequal training data (14,972 against 12,344 rows). "Matched" means matched training rows only: FusionNN's epoch and thresholds come from cross-validation on train + validation, DeBERTa's from the validation split.
- Report FusionNN's detection at 1% FPR with its range (0.57 to 0.82), not only mean and SD.
- The abstract in `README.md:13` still presents fusion "through multi-head attention"; attention and the structural view give no gain. Frame the contribution as the dataset, protocol and label-disagreement findings, with FusionNN as a reference model.
- Say how often the frozen test set was used after the decision, and that cross-validation folds share pages, so CV numbers are not generalisation evidence.
- Frozen thresholds do not transfer (test FPR 0.15% to 6.2% at "1%"; 28.6% on BrowseSafe-Bench).
- Ethics and data availability (annotator recruitment, payment, consent; access and licence) can only come from the owner.

## Still open experiments

- **Adaptive evasion (A19):** must be fully specified before any generation: subset, generator, score access, attempt budget, acceptance rule, an independent score-blind check that rewrites are still attacks, all attempts in the denominator, frozen thresholds, metrics and bootstrap. Without it the paper must limit robustness claims to non-adaptive attacks.
- **BrowseSafe-Bench training control:** needs its own amendment (train file revision and checksum, view, window-to-row rule, internal validation split, models and settings, thresholds or AUROC only, bootstrap). Without it, the A16 transfer result stays exploratory.

## Rejected or qualified claims

| Claim | Why |
| --- | --- |
| The duplicate seed-62 start is unexplained | The queue log explains it (relaunch at 18:13); it only needs writing down (finding 10) |
| The release manifest is self-referential | The project already regenerates outputs from a clean clone at the code commit and commits them afterwards; only the written checklist is missing |
| The bootstrap is a defect in the code | The code does what A17 specified before scoring; only the label is wrong (finding 4) |
