# Reproducibility

How to check and rerun the ChatGPhish-FusionNN experiments. Everything here is about experiments; the specification is [TRAINING_PLAN.md](../TRAINING_PLAN.md).

## 1. Data

- **Dataset.** ChatGPhish, version 2026-12-09 (DATASHEET status: preview). The dataset lives in a separate private repository (`ariandesu/chatgphish-dataset`) because the attack rows contain live malicious URLs (masked in model inputs). Ask the owner for access. The dataset is not part of this repository.
- **Placement.** Unpack it as `dataset/chatgphish-dataset-main/` next to this README, or set `CHATGPHISH_DATA_ROOT` to its folder.
- **Integrity.** The dataset ships `SHA256SUMS.txt` (107 files). `python -m fusion.export_repro` verifies every listed file and writes `results/repro/dataset_checksums.json`, stopping with an error on any mismatch. The copy used for all reported results has:
  - `sha256(SHA256SUMS.txt)` = `78e8977e9073806ebc2f99487edf7dbfeaa879e9d6ba41a64a1793c390297d73`
  - `sha256(chatgphish_loader.py)` = `971096ef11bf5393ba08c978c8de43808d1d311b2b0c99b7a5e10cc7a2d668fd`
  - 107 of 107 files verified.
- **Protocol.** Protocol v2 (`exclude_f9=True`, `strict=True`). Development = train + validation, 14,972 rows; frozen test set 2,684 paired / 1,342 unpaired rows, disjoint from development in pages, attack seeds and benign roots.
- **Never committed.** The dataset, the private annotation key, `release/private/`, `interim/` and any offline archive.

## 2. Environment

- Windows 11 + WSL2 Ubuntu, NVIDIA RTX 4060 (8 GB).
- Main environment (`~/venv`, Python 3.10): `requirements.txt` (torch 2.5.1+cu121, transformers, sentence-transformers, scikit-learn, pandas, pyarrow ≥ 23).
- Encoder baselines (`venv26`): `requirements-deberta.txt` (torch 2.6.0+cu124).
- Tests: `pip install pytest`.
- Seeds: CV seeds {42, 52, 62, 72, 82}; final FusionNN seed 42; A17 retrains FusionNN seeds {42, 52, 62, 72, 82} and DeBERTa-v3 seeds {13, 23, 33, 43, 53}. The frozen paired cluster bootstrap (`fusion/stats.py`) and the A17 seed-drawing bootstrap (`fusion/seeds.py`, one seed per model per replicate) both use B = 2,000 and seed 13.

## 3. Rerunning

Run from the repository root inside `~/venv`.

| Step | Command | Output |
| --- | --- | --- |
| Sentence embeddings | `python -m fusion.run_embed` | `runs/cache/*.npz` (text-hash checked) |
| 5×5 CV, one config | `python -m fusion.cv --config fusion_P4k1 --pooling P4k1 --epochs-max 20` | `runs/phase2/<config>/` |
| Page-disjoint CV (A9) | add `--grouping page` | `runs/phase2_pagegroup/` |
| Final fit and test scoring | `python -m fusion.final --config fusion_P4k1` | `runs/final/fusion_P4k1/` |
| Matched-data fit (A11) | `python -m fusion.final --config fusion_P4k1 --train-only` | `runs/final_trainonly/` |
| Encoder baselines | `baselines_strong/strong_baselines.py` (in `venv26`) | `baselines_strong/out/` |
| Generalisation | `python -m fusion.generalise ...` | `runs/phase3/` |
| BIPIA (A7) | `python -m fusion.bipia ...` | `runs/bipia/` |
| Latency | `python -m fusion.latency ...` | `runs/latency/` |
| Matched-batch latency (A12) | `python -m fusion.latency --model fusion --device cuda --batch-size 8 --out runs/latency/matched/fusion_cuda_b8.json` (and `--model deberta` in `venv26`; batch 1, 8, 32; cuda and cpu) | `runs/latency/matched/` |
| Variants, failures, BIPIA thresholds (A12) | `python -m fusion.audit5` | `results/variants.md`, `results/failure_analysis.md`, `results/bipia_thresholds.md` |
| Independent payload set (A12) | `python -m fusion.indep_bank build` (add `--bank-dir runs/indep_bank_seed13 --assign-seed 13` and `--results-name independent_bank_seed13` for the seeded assignment, A13), then `score`, then the DeBERTa scorer with `--extra-texts runs/indep_bank/deberta_input.parquet`, then `report` | `results/independent_bank.md` |
| Blind LLM label review (A14) | `python tools_local/label_review/make_items.py`, then `tools_local/label_review/run_panel.ps1 -Model <model>` for qwen/qwen3.8-flash, z-ai/glm-5.3-flash and deepseek/deepseek-v4.1-flash, then `python tools_local/label_review/analyse.py` | `results/label_review.md` |
| New pages, independent injections (A14) | `python -I tools_local/newpages/fetch.py` (Hugging Face wikimedia/wikipedia 20231101.en and deepset/prompt-injections), then `python -m fusion.newset build`, `score`, the DeBERTa scorer with `--extra-texts runs/newpages/deberta_input.parquet`, and `report` | `results/newset.md` |
| Complete human label audit (A15) | `python -m fusion.human_audit --labels runs/human_labels_final --key annotation_answer_key_PRIVATE.csv` (needs the private labels and key, not released) | `results/human_audit.md`, `results/human_audit.json` |
| Relay-linked recall (A15) | `python -m fusion.relay_recall` | `results/relay_recall.md`, `results/relay_recall.json` |
| Label-sensitivity retrain (A15) | `python -m fusion.final --config fusion_P4k1 --train-only --drop-benign-kinds hard_ai_note,hard_instruction`, and the DeBERTa scorer with `--train-query "not (benign_kind in ['hard_ai_note', 'hard_instruction'])"` | `runs/label_sensitivity/fusion/fusion_P4k1/` |
| BrowseSafe-Bench (A16) | Download the test file at revision `b506fb5bc7fd4472c8738055a67a0ef6406afdc9` to `runs/browsesafe/download/test.parquet`, then `python -m fusion.browsesafe build`, `score`, the DeBERTa scorer with `--extra-texts runs/browsesafe/deberta_input.parquet --extra-out runs/browsesafe/deberta_scores.csv --save-model <folder>`, then `report` | `results/browsesafe.md` |
| Five-seed retrains (A17) | `python -m fusion.final --config fusion_P4k1 --train-only --seed <s> --out runs/seeds/fusion_s<s>` (seeds 52, 62, 72, 82; seed 42 is the existing `runs/final_trainonly/fusion_P4k1`), and in `baselines_strong/` with `~/venv26` and `CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base`: `python strong_baselines.py --model finetune --data-root <dataset> --out runs/seeds/deberta_s<s> --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed <s> --device cuda --grad-checkpointing --save-model runs/seeds/deberta_s<s>_model` (as in `tools_local/chain_seeds.sh`) (seeds 23, 33, 43, 53; seed 13 is the existing `runs/phase1/deberta_v3_base_seed13`), then `python -m fusion.seeds` | `results/seeds.md`, `results/seeds.json` |
| Adaptive evasion test (A20) | `python -m fusion.evasion select`, `python -m fusion.evasion round0`, scoring with `python -m fusion.evasion score --set runs/evasion/round_00/candidates.parquet --out runs/evasion/round_00/scores_fv.csv` and (in `venv26`) `python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/round_00/candidates.parquet --out runs/evasion/round_00/scores_deberta.csv`, then `python -m fusion.evasion round0-check`, rounds via `tools_local/evasion_run.ps1` (prompts, collect, scoring and merge per round for each target), judging with `judge-prompts` and `judge-collect` waves, `python -m fusion.evasion final --target <target>` with both scorers on each final set, `human-sheet`, then `python -m fusion.evasion report` | `results/evasion.md`, `results/evasion.json` |
| Blinded adjudication sheet (not committed) | `python -m fusion.adjudication --labels runs/human_labels_final --key annotation_answer_key_PRIVATE.csv` (needs the private labels and key; F9 items are excluded, disputed items are those whose human majority Attack or Benign differs from the dataset label, the controls are 20 per dataset label drawn with seed 13 from agreeing non-F9 items and shuffled in unmarked with a secret seed kept in `shuffle_PRIVATE.json`, the sheet writes `item_id` and `text` only, the answer template is left blank, and the private roles file `item_roles_PRIVATE.csv` and `shuffle_PRIVATE.json` must not be given to adjudicators) | `runs/adjudication/` |
| Adjudication scoring (A19, after both answer files return) | `python -m fusion.adjudication_score` (needs the two answer files, the private roles file and `runs/phase4/human_audit_items.csv`) | `results/adjudication.md` |
| Overlap between A14 and ChatGPhish (A21) | `python -m fusion.a14_overlap --device cuda` | `results/a14_overlap.md`, `results/a14_overlap.json` |
| Full-precision DeBERTa rescoring (A22) | `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/round_00/candidates.parquet --out runs/a22/round_00_stored_order.csv --fp32`; `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/round_00/candidates.parquet --out runs/a22/round_00_seed22_order.csv --fp32 --order-seed 22`; `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/fusion/final/candidates.parquet --out runs/a22/fusion_final_stored_order.csv --fp32`; `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/fusion/final/candidates.parquet --out runs/a22/fusion_final_seed22_order.csv --fp32 --order-seed 22`; `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/deberta/final/candidates.parquet --out runs/a22/deberta_final_stored_order.csv --fp32`; `~/venv26/bin/python baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input runs/evasion/deberta/final/candidates.parquet --out runs/a22/deberta_final_seed22_order.csv --fp32 --order-seed 22`; then `python -m fusion.a22_precision` | `results/a22_precision.md`, `results/a22_precision.json` |
| Tables, decision, figures | `python -m fusion.report` | `results/` |
| Reproducibility package | `python -m fusion.export_repro` | `results/repro/` |
| Notebook | `python notebooks/build_notebook.py` | `notebooks/ChatGPhish_FusionNN_training.ipynb` |
| Tests | `python -m pytest -q tests` | 239 tests, CPU, under 1 min; they need neither the private dataset nor a GPU; without sentence-transformers the 8 tests of test_embed_cache.py are skipped as one module |

The chain scripts in `tools_local/chain_*.sh` record the exact sequences that were run on the GPU. `runs/gpu_queue.log` and `runs/TEST_LOG.md` (not committed) log every run with its git commit.

## 4. Reproducibility package (`results/repro/`)

- `MANIFEST.json`: SHA-256 of every file in the package, the git commit it was exported from and whether tracked files had uncommitted changes. `results/RESULTS_MANIFEST.json` also lists internal run artefacts under `runs/`, which are not released.
- `independent_bank_rows.csv`, `independent_bank_seed13_rows.csv`: the payload-swap rows (instance id, original instance id, label, family, position, payload index, payload cluster, benign root, bootstrap cluster id; no text), `*_scores.csv`: the score of every model on each row, `*_build_meta.json`: assignment rule, seed, payload counts and the SHA-256 of the payload file; `independent_payloads.py`: the 200 payloads (links on .example.invalid only). The A12/A13 metrics can be recomputed from these files alone.
- `newset_rows.csv`, `newset_scores.csv`, `newset_build_meta.json`, `newset_fetch_meta.json`: the A14 new-pages set (page ids and titles, insertion ids, labels, clusters, every model's score; no text) and its download record; `label_review_key.csv`, `label_review_answers_*.txt`: the blind LLM label review (item ids, construction labels, each reviewer's answers).
- Provenance of every file: `docs/PROVENANCE.md`.
- `test_unpaired_scores.csv`: instance id, label, bootstrap cluster id and the score of every model on the 1,342 unpaired test rows (no text). The decision test can be recomputed from this file alone with `fusion.stats.paired_bootstrap`.
- `seeds_test_scores.csv`, `seeds.json` (A17): the test score of every FusionNN and DeBERTa-v3 seed on the 1,342 unpaired rows, aligned with `test_unpaired_scores.csv`, and the seeds report with thresholds; `results/seeds.md` can be recomputed from these files.
- `final_<config>_test_scores.csv`, `trainonly_final_<config>_test_scores.csv`: paired test scores of each frozen FusionNN / LR-All fit.
- `cv_folds.csv.gz`: the fold of every development row for each of the five CV seeds.
- `frozen/`: pooling choice (fp32 and bf16), CV summaries with the frozen epoch and OOF thresholds, and the meta file of every final fit (epoch, seed, thresholds, git commit, time).
- `dataset_checksums.json`: see Section 1.

For a release, run `python -m fusion.export_repro --strict`, which stops on any missing input instead of skipping it.

## 5. Model size and cost

| Model | Parameters | Stored size | GPU ms/row | CPU ms/row |
| --- | --- | --- | --- | --- |
| FusionNN head | 487,297 trainable | 1.96 MB (`model.pt`, fp32 state dict) | 7.8 (with MiniLM) | 97 (with MiniLM) |
| MiniLM-L6 encoder (frozen) | 22.7 M | 90.9 MB (`model.safetensors`) | included above | included above |
| DeBERTa-v3-base (fine-tuned) | 184.4 M | about 738 MB in fp32 (from the parameter count; weights not saved) | 26.8 | 487 |

The ms/row columns are the original measurement (FusionNN embeds all 300 rows at once, DeBERTa uses batches of 8). At matched batch sizes (A12, `results/latency.md`) FusionNN takes 24.4 / 14.1 / 12.7 ms per row on the GPU at batch 1 / 8 / 32 against 31.5 / 24.6 / 28.5 ms for DeBERTa, and 99 / 185 / 177 ms on the CPU against 433 / 499 / 656 ms; peak memory and throughput are in `results/latency.md`.

## 6. Automated tests (`tests/`)

Synthetic data only; the dataset is never loaded.

- `test_model.py`: pooling P1–P4 output shapes, padded positions ignored, single-sentence rows, top-k with k above the sentence count; dropped views have no effect; modality dropout keeps at least one view and is off at evaluation; the loss reduces to BCE without auxiliary weights; the pair term and its margin.
- `test_stats.py`: paired bootstrap (identity gives p = 1, a uniform win gives the plus-one minimum 2/(B+1), reproducible, cluster counts), whole-cluster resampling, mixed or missing classes rejected, cluster ids required (missing ids raise), Holm against a hand computation, thresholded metrics on a toy example.
- `test_features_groups.py`: TF-IDF vocabulary from training rows only, structural matrix shape, sentence splitting and spans, leakage groups (shared seed, root, identical text), CV splits keep each group on one side.
- `test_embed_cache.py`: text hashes; the embedding cache is rejected on a changed text, model name, cache version, instance ids or offsets.
- `test_poolspec.py`: a configuration whose pooling comes from its CV run is refitted and reloaded with the recorded pooling, a missing or conflicting recorded pooling raises, and a P4k1 state dict cannot be loaded into a P3 model (A12 fix).
- `test_seeds.py` (A17): hand-computed threshold metrics, sample standard deviation across seeds, deterministic seed-drawing cluster bootstrap with a positive and a reversed difference, and rejection of empty or mismatched inputs.
- `test_adjudication.py`: synthetic human/dataset disagreements exclude F9 items (counted in the summary) and produce a sheet with only `item_id` and `text`, mixing disputed items with agreeing, label-balanced, seed-deterministic controls disjoint from the disputed items (a too-small control pool raises), a blank answer template, no votes or labels, a private roles file with the right roles, a summary with no item ids, deterministic order, and rejection of duplicate item ids and mismatched item sets.
- `test_export_repro.py`: strict mode raises on a missing input and non-strict mode prints and continues, and `_seed_scores` writes the per-seed test scores with the expected columns in the expected order (synthetic files under `tmp_path`).
- `test_adjudication_score.py`: resolved-label rule including Unsure and disagreement cases, validation raising on blank/misspelled labels, duplicate, missing and extra ids, disputed-direction counts and the control check at the 16-of-20 boundary (passing and failing), relabelling counts on a tiny synthetic unpaired frame, and a payload JSON with no item ids.
- `test_evasion.py` (A20): selection (25 per family, deterministic, anonymous ids that do not follow family order, a repeated insert raises); prompt-file content on a tiny synthetic state (scores formatted to four decimals, invalid attempts shown with their reasons); every A20 format-check reason; JSON-line reply parsing with ANSI codes and stray text and a zero-object batch raising; judge collection (both judges must say YES, a missing answer raises); judging order (score ascending, ties by round, stopping at the first accepted attempt); final kept-rewrite selection with and without accepted attempts; the report bootstrap on a tiny synthetic set (deterministic, interval contains the point difference); human-check acceptance and judge agreement; and a report JSON containing no ids or text.
- `test_a14_overlap.py` (A21): `normalise` (NFKC, case, punctuation, mask tokens kept); exact vs normalised vs containment (5-word rule both directions) and empty ChatGPhish texts skipped; character 5-gram Jaccard against a hand-computed example and 0 for short texts; cosine maximum with a fake embedder (list and single-text forms) and best-match split/label; label-conflict counting; reference cosine on a tiny frame; page word 8-gram share hand-computed and attribution by id and by title; code search finds a planted file and skips excluded folders (`tmp_path`); flagged-page logic; A14 insertion text reconstruction and an unresolved `insert_id` raising; attribution parsing; and a `write_report` JSON holding no text and no ChatGPhish ids.
- `test_a22_precision.py` (A22): `order_check` passing at the tolerance, failing above it and raising on an id mismatch; `agreement` counts on a hand-made example including a threshold crossing at each threshold (crossing rows hold the two scores only) and raising when a candidate id is missing from the reference; `decision` unchanged (including an interval containing zero in both precisions), changed on a TPR@1% shift of 0.02 and changed on a sign flip; `recompute` on a tiny synthetic set matching `evasion._score_metrics` and `evasion._bootstrap_differences` called directly; and a `write_report` JSON and Markdown holding no instance ids (`tmp_path`).
- `test_data_lazy_loader.py`: `fusion.data` and the report helpers import without the private dataset, and the first data access then raises `FileNotFoundError`. With the lazy sentence-transformers import in `fusion/{embed,bipia,browsesafe,final,indep_bank}.py` and the synthetic masking function and thresholds of `test_browsesafe.py`, the suite was checked on a fresh clone with no `dataset/` and no `runs/` folder: 239 passed, and 231 passed with test_embed_cache.py skipped when sentence-transformers is also missing. pyarrow (in requirements.txt) is needed for the parquet tests.
