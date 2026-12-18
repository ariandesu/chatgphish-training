# Provenance of the released results

Each FusionNN fit, report and export records the git commit that was checked out when it was produced; the fine-tuned encoder reports record none. Artefacts were produced over several commits as the experiments grew (amendments A1-A22), so different files name different commits. Old records are not rewritten; this page explains the chain.

## Code, data and release

| Item | Where it is recorded | Value |
| --- | --- | --- |
| Released code and evidence package | `results/repro/MANIFEST.json` (`git_head`; `tracked_changes` false means no uncommitted code outside `results/`) | the release commit |
| Report inputs and outputs | `results/RESULTS_MANIFEST.json` (`git_head`, `tracked_changes`, SHA-256 of every input and output, including internal `runs/` files that are not released) | regenerated at the release commit |
| Dataset | `results/repro/dataset_checksums.json` | ChatGPhish 2026-12-09, `sha256(SHA256SUMS.txt)` = `78e8977e…7d73`, 107 of 107 files verified |
| Human labels | `results/human_audit.md` (aggregates only) | Exported from the labelling site on 2026-12-17; aggregates released only, private labels and key not released |
| Independent payloads | `results/repro/independent_payloads.py`, `tools_local/independent_bank/GENERATION.md`, `payloads_sha256` in `results/repro/independent_bank*_build_meta.json` | 200 payloads, written 2026-12-13 |
| BrowseSafe-Bench | `results/browsesafe.md`, `results/browsesafe.json` | Test split revision `b506fb5bc7fd4472c8738055a67a0ef6406afdc9`, sha256 `00cbad96b60fee46e016d79af6981fb221384c61f12cf28b4f04b5a6420573d0`, card licence MIT; only ids, labels and scores are released, no page text |

`tracked_changes` / `uncommitted_code_changes` ignore `results/`, which the report itself rewrites. Records written before 2026-12-13 have no such flag.

## Frozen models (`results/repro/frozen/*_meta.json`)

| Model | Commit at fit time | Fitted (UTC) | Notes |
| --- | --- | --- | --- |
| FusionNN P4k1 (headline) | `bed46ee` | 2026-12-11 16:21 | fp32 inference (A6); epoch 10 and thresholds from `runs/phase2/fusion_P4k1` |
| FusionNN P4k1, bf16 inference (superseded) | `f28b608` | 2026-12-11 04:58 | kept for the A6 sensitivity check |
| LR-All | `ce6e9e1` | 2026-12-10 21:29 | deterministic |
| FusionNN P4k1, train split only (A11) | `bc4a881` | 2026-12-12 16:22 | matched-data check |
| FusionNN P4k1, train split only, seeds 52, 62, 72, 82 (A17) | `2c1e17f` (52), `58a3ab1` (62), `5c1e517` (72, 82), each with uncommitted changes (see below) | 2026-12-17 | seed 42 is the A11 fit; models under `runs/seeds/` (not released) |
| DeBERTa-v3, seeds 23, 33, 43, 53 (A17) | working tree at `5c1e517` (the scorer records no commit) | 2026-12-17 | phase-1 settings; weights saved under `runs/seeds/` (not released); seed 13 is the phase-1 run |
| Semantic-only, no-structural (A12) | `1767e9c` plus the uncommitted pooling fix | 2026-12-12 19:13 and 19:18 | the fix (fit with the pooling of the CV run) was committed in `b25d148`; the first refits with the wrong pooling were discarded and are not reported |
| DeBERTa-v3 (encoder baselines) | trained in `baselines_strong`; weights not saved | | retrained with the phase-1 settings for BIPIA (A7) and for the independent payload sets (A12, A13); each retrain reproduces the original test AUROC within 0.002 (0.997-0.999; original 0.999) |

Code changes after a model was fitted did not touch its training path, except where an amendment says so (A6 fp32 inference, A10 fp32 re-runs, A12 pooling fix). Each amendment in `TRAINING_PLAN.md` Appendix D states what was re-run.

## Reproducing a number

1. Check the dataset with `python -m fusion.export_repro` (it fails on any checksum mismatch).
2. Recompute test metrics from `results/repro/test_unpaired_scores.csv` and the independent-payload metrics from `results/repro/independent_bank*_rows.csv` and `*_scores.csv` with `fusion.stats` (no dataset access needed).
3. Retrain with the commands in `docs/REPRODUCIBILITY.md`; GPU results can differ slightly across hardware and library versions (`requirements.txt`, `requirements-deberta.txt`).

The A15 label-sensitivity retrains and the A16 BrowseSafe-Bench scores were produced on 2026-12-17 from the working tree on top of `e2ad0b3`, before that code was committed; the same code was committed afterwards on the same day, with report text, a post hoc report section and tests added after the scoring runs. The reports were then regenerated from a clean checkout.

The A17 FusionNN seed runs (2026-12-17) record `uncommitted_code_changes: true`; the DeBERTa-v3 reports record no commit or flag, so their provenance rests on `runs/gpu_queue.log` and the working tree at `5c1e517`. The cause is the owner's uncommitted edit of `notebooks/build_notebook.py`, which is not on any training path, and, for FusionNN seed 52, `fusion/seeds.py`, `fusion/adjudication.py` and their tests, which were written but not yet committed (they were committed in `58a3ab1`). Between `2c1e17f` and `5c1e517` only these new scripts, their tests and documentation changed; the training code (`fusion/`, apart from the two new scripts, and `baselines_strong/`) is identical across all seed runs. FusionNN seed 62 was started twice: the first run (18:08 local time) was cut off when the chain was relaunched at 18:13, and the reported model comes from the run started at 18:14. Seed 72 was stopped at 18:23 at the owner's request and rerun from the start at 18:43. Every reported model comes from one completed run.

The A20 adaptive evasion test ran from 2026-12-17 23:27 to 2026-12-18 01:59 (local time, UTC+6) with the harness committed in `f41d2a5` before any rewrite was generated; the design was committed in `3a95508`. Only the driver script (`tools_local/evasion_run.ps1`) changed during the run, in `380b9c0`: the first run stopped at 23:33 because a warning on the error stream was treated as a failure, and it resumed from its completion markers with no rewrite or score lost. Stalled judge calls (over 10 minutes) were stopped and repeated. All scores come from the frozen models: the headline FusionNN P4k1 (fp32), LR-All, and the retrained DeBERTa-v3 copy `runs/deberta_v3_base_seed13_model` from A16 with the phase-1 thresholds. The rewrites, prompts, judge answers and per-row scores stay under `runs/evasion/` and are not released; `results/evasion.md` and `results/evasion.json` hold aggregates only.

The A21 overlap check (2026-12-18) was run with the code in the commit that adds `fusion/a14_overlap.py`, on top of the design commit `fde3caa`; it reads stored data only and produces no model score.
The A21 report was rerun on the clean commit `2cadb3f` (2026-12-18 12:13, GPU) and was identical, value for value, to the first run on the working tree at `fde3caa`. The released copy comes from the release rebuild at `698a3a0` (2026-12-18, CPU); it differs from the GPU runs only in the seventh decimal of the cosine summaries, and every count is the same.

Release rebuild of 2026-12-18: every report, the reproducibility package (now with the A17 per-seed test scores, `seeds_test_scores.csv` and `seeds.json`) and the notebook were regenerated from a fresh clone of `698a3a0` with `runs/audit/release.sh` (229 tests passed; 82 notebook cells, none with an error). Both manifests name `698a3a0`; absolute paths were made relative after the build. Reports not changed by the rebuild were byte-identical to the committed ones.

The A22 full-precision DeBERTa-v3 scores were computed on 2026-12-18 from 14:44 to 14:49 (local time, GPU) with `tools_local/chain_a22.sh` at `d4459bd`; the design was committed in `0d02962` before any score, and the report module in `0409089`. Failed and stopped attempts are listed in `runs/gpu_queue.log`; the score files stay under `runs/a22/`.

Second release rebuild of 2026-12-18 (after A22): every report, the reproducibility package and the notebook were regenerated from a fresh clone of `fbc1929` on the CPU, with the exit status of every step checked (84 notebook cells, none with an error). Every report was byte-identical to the committed one; only the notebook and the two manifests changed. Both manifests name `fbc1929`, and all 39 and 91 listed hashes were verified. Absolute paths were made relative after the build. The 239 tests passed separately on a clean clone of `8a77f27`, which differs from `fbc1929` only in the README date and a handoff line.

Third release rebuild of 2026-12-18 (after the A20 human check was skipped): the same procedure from a fresh clone of `6305922`. `results/evasion.md` gained the section that says the human check was not done; every other report was byte-identical and no number changed. The notebook (84 cells, none with an error) and both manifests were rebuilt; both manifests name `6305922`, and all 39 and 91 listed hashes were verified. An earlier attempt at `a89994d` was cut off by a shutdown of the PC and left no output.
