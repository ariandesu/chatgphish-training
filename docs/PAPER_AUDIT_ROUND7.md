# Paper audit, round 7: is the current training and evaluation enough for an IEEE conference paper?

Audited version: `7e676b2` (public files only). Date: 2026-12-17. Eight read-only reviews, each a fresh run:

| Method | Review | Model |
| --- | --- | --- |
| elephant-goldfish | methodology (hostile reviewer) | Nemotron 3.5 Super, Muse Ember 1.1 |
| elephant-goldfish | paper structure | Nemotron 3.5 Super |
| elephant-goldfish | readability | Nemotron 3 Ultra |
| elephant-goldfish | wording | Nemotron 3.5 Super |
| elephant-goldfish | numbers and method against results and code | Muse Ember 1.1 |
| open-code-review | code changed since `e2ad0b3` | Nemotron 3 Ultra (seven of nine files), Muse Ember 1.1 (all nine) |

The main claims below were then checked against the files by Claude. Claims not listed were not checked one by one.

## Verdict

**Major revisions.** The evidence is enough to start writing a dataset and benchmark paper. It is not enough to submit, and it does not support FusionNN as a better detector. Reviewers were split between "major revisions" and "not ready" on the experiments; none said ready.

## Confirmed: wrong or unclear text (no retraining)

| # | Problem | Evidence |
| --- | --- | --- |
| 1 | LR-All is described as "fusion without attention" with the chosen pooling, but the code uses mean+max pooling (P3). LR-All against FusionNN therefore does not isolate attention; the no-attention ablation does. | `fusion/cv.py:191`, `fusion/final.py:160`, `TRAINING_PLAN.md:238-252` |
| 2 | Thresholds are described as out-of-fold for every model; the fine-tuned encoders use validation thresholds. | `fusion/report.py:67-69`, `TRAINING_PLAN.md:293`, `results/main_table.md:3` |
| 3 | Relay-linked recall covers attacks relayed **without a warning**; the summary text only says "relayed". | `fusion/relay_recall.py:4-8` |
| 4 | Modality dropout always keeps at least one view; the plan says views are dropped independently. | `fusion/model.py:411-418`, `TRAINING_PLAN.md:195` |
| 5 | The plan still quotes the old partial audit (4 of 114, 18 of 100). | `TRAINING_PLAN.md:119` |
| 6 | The README gives only the good BIPIA direction (0.767); the reverse direction is 0.570 for FusionNN. | `results/bipia.md`, `README.md:103` |
| 7 | The notebook says P4k1 pools the semantic **and structural** views; it pools sentences only. | `notebooks/nb_cells_a.py:19` |
| 8 | The audit sampled 50 items per benign kind (28 for `note_nolink`), so 24.1% is not the dataset-wide rate. Weighted by how common each kind is in validation and test, it is about **22.5%** (approx. 95% interval 17.7 to 27.3). Found while checking, not by a reviewer. | `runs/phase4/audit7_b.py` (local) |

## Confirmed: gaps in the evidence

| # | Gap | Status |
| --- | --- | --- |
| 1 | Final models use one training seed each. | open |
| 2 | No attacker that adapts to the detector; only random character noise was tested. | open |
| 3 | No usable transfer: BrowseSafe-Bench 0.557, new pages 0.614. No control shows that the same models can learn BrowseSafe when trained on its training split. | open |
| 4 | Disputed benign labels are not adjudicated; FusionNN falls from 0.980 to 0.873 against the human majority. | needs people |
| 5 | The headline comparison gives FusionNN 14,972 training rows and the encoders 12,344. | matched check exists (0.974, same ranking); use it as the headline or retrain the encoders |
| 6 | The nominal 1% threshold gives 3.6% false positives on the test set. | reported; must be stated plainly |
| 7 | Attention and the structural view do not help. | reported; the contribution must be reworded |

## Rejected claims

| Claim | Why |
| --- | --- |
| All 35 F9 attacks are label errors | F9 is excluded from training and test because masked links make it unobservable; people are expected to read it as benign |
| The leakage limit was relaxed after seeing results | A2 is dated before any training or scoring; its reason is recorded |
| Page bootstrap "will crash on real data" | Every A14 page holds both labels; the report runs |
| TPR at a fixed FPR is inflated by extrapolation | `np.interp` does not extrapolate and the ROC curve always reaches FPR 1 |
| The headline 0.977 cannot be verified | It is 0.9766 rounded |
| The 50% for AI-addressed notes comes from the targeted sample | It is 25 of 50 in the random sample |
| Modality dropout of 0.3 is missing from the model | It is in `fusion/model.py`; the reviewer read the layer dropout values |

## Code risks that did not affect a published number

BrowseSafe DeBERTa scores all carry per-view ids, the downloaded file still matches its recorded checksum, the page-length column exists and no human-audit test row lacks a cluster id. The fallbacks should still raise errors instead of continuing: `fusion/browsesafe.py:712` and `:765`, `fusion/export_repro.py` (plain-id mapping), `fusion/human_audit.py:920`, `fusion/relay_recall.py:213-236`.

## Order of work

1. Fix the eight text problems and make the fallbacks strict.
2. Repeat the final FusionNN and DeBERTa fits with several seeds, on matched data.
3. Add an adaptive paraphrase attack, with a check that the rewritten attacks still work.
4. Adjudicate the disputed items with people and report the main table against those labels too.
5. Train on the BrowseSafe-Bench training split as a control.
6. Write the paper as a dataset and benchmark study.
