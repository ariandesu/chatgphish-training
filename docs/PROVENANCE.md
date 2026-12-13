# Provenance of the released results

Each artefact records the git commit that was checked out when it was produced. Artefacts were produced over several commits as the experiments grew (amendments A1-A13), so different files name different commits. Old records are not rewritten; this page explains the chain.

## Code, data and release

| Item | Where it is recorded | Value |
| --- | --- | --- |
| Released code and evidence package | `results/repro/MANIFEST.json` (`git_head`; `tracked_changes` false means no uncommitted code outside `results/`) | the release commit |
| Report inputs and outputs | `results/RESULTS_MANIFEST.json` (`git_head`, `tracked_changes`, SHA-256 of every input and output, including internal `runs/` files that are not released) | regenerated at the release commit |
| Dataset | `results/repro/dataset_checksums.json` | ChatGPhish 2026-12-09, `sha256(SHA256SUMS.txt)` = `78e8977e…7d73`, 107 of 107 files verified |
| Independent payloads | `results/repro/independent_payloads.py`, `tools_local/independent_bank/GENERATION.md`, `payloads_sha256` in `results/repro/independent_bank*_build_meta.json` | 200 payloads, written 2026-12-13 |

`tracked_changes` / `uncommitted_code_changes` ignore `results/`, which the report itself rewrites. Records written before 2026-12-13 have no such flag.

## Frozen models (`results/repro/frozen/*_meta.json`)

| Model | Commit at fit time | Fitted (UTC) | Notes |
| --- | --- | --- | --- |
| FusionNN P4k1 (headline) | `bed46ee` | 2026-12-11 16:21 | fp32 inference (A6); epoch 10 and thresholds from `runs/phase2/fusion_P4k1` |
| FusionNN P4k1, bf16 inference (superseded) | `f28b608` | 2026-12-11 04:58 | kept for the A6 sensitivity check |
| LR-All | `ce6e9e1` | 2026-12-10 21:29 | deterministic |
| FusionNN P4k1, train split only (A11) | `bc4a881` | 2026-12-12 16:22 | matched-data check |
| Semantic-only, no-structural (A12) | `1767e9c` plus the uncommitted pooling fix | 2026-12-12 19:13 and 19:18 | the fix (fit with the pooling of the CV run) was committed in `b25d148`; the first refits with the wrong pooling were discarded and are not reported |
| DeBERTa-v3 (encoder baselines) | trained in `baselines_strong`; weights not saved | | retrained with the phase-1 settings for BIPIA (A7) and for the independent payload sets (A12, A13); each retrain reproduces the original test AUROC within 0.002 (0.997-0.999; original 0.999) |

Code changes after a model was fitted did not touch its training path, except where an amendment says so (A6 fp32 inference, A10 fp32 re-runs, A12 pooling fix). Each amendment in `TRAINING_PLAN.md` Appendix D states what was re-run.

## Reproducing a number

1. Check the dataset with `python -m fusion.export_repro` (it fails on any checksum mismatch).
2. Recompute test metrics from `results/repro/test_unpaired_scores.csv` and the independent-payload metrics from `results/repro/independent_bank*_rows.csv` and `*_scores.csv` with `fusion.stats` (no dataset access needed).
3. Retrain with the commands in `docs/REPRODUCIBILITY.md`; GPU results can differ slightly across hardware and library versions (`requirements.txt`, `requirements-deberta.txt`).
