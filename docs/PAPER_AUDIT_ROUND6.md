# Paper audit, round 6: is the dataset, labelling and training enough for an IEEE conference paper?

Audit by cmdc with DeepSeek V4.1 Flash (`runs/audit/ieee_brief.md`, raw report `runs/audit/ieee_audit_deepseek.md`), given the training repository **and** the local copy of the dataset repository with its human annotation. Every claim was then checked against the files by Claude. Date: 2026-12-13.

## Why the external review said "dataset private, no human review"

The external reviewer only had a ZIP of this training repository. The two other repositories were not in it:

- `ariandesu/chatgphish-dataset` (GitHub visibility: **private**): the data, DATASHEET and the human annotation (`annotation/`).
- `ariandesu/chatgphish-labelling` (private): the website the three annotators used. Its exported labels are the `annotation/*.csv` files in the dataset repository. Its README holds the annotators' access codes, so it must stay private and was not given to the auditing model.

So "no human review" is **wrong for the dataset labels**: three human annotators labelled a 50-item calibration set and a 630-item audit. It is **right for the newer evaluation sets**: the A12/A13 payloads and the A14 deepset texts have only an LLM review.

## Verdict (DeepSeek, confirmed)

**Major revisions.** The dataset, protocol and reproducibility package are publishable; the label evidence is incomplete and the model claims must be narrowed.

## Claims checked

| # | Claim | Check | Result |
| --- | --- | --- | --- |
| 1 | 20,974 rows = 10,487 twins from 2,398 pages; 24,169 payloads; 8,815 benign insertions | DATASHEET.md:54, dataset README:27-31 | Confirmed |
| 2 | Shortcut checks: best non-semantic feature 0.5097, style-only GBM 0.5015 | DATASHEET.md:518-526 | Confirmed |
| 3 | 1,245 template seeds; in-distribution test families rest on 11-47 seeds | DATASHEET.md:802-803 | Confirmed |
| 4 | Every Set A benign row carries an insertion; clean pages only in Set B | test benign kinds are all insertion kinds | Confirmed |
| 5 | Dataset called "public (masked) release" but training README says private | dataset README:3, training README:301; GitHub visibility PRIVATE | Confirmed; the repository is in fact private |
| 6 | Common Crawl text is non-commercial research only | DATA_LICENSE.md:5 | Confirmed |
| 7 | Ethics: only "documented by the project owner", no consent/IRB record in the repos | TRAINING_PLAN.md:494 | Confirmed |
| 8 | Positioning table against BIPIA, InjecAgent, AgentDojo, … "will be added to the paper" | TRAINING_PLAN.md:50 | Confirmed |
| 9 | Calibration 50 items, Fleiss 0.7537, majority disagrees on 9/50 | annotation/scoring_results.json | Confirmed |
| 10 | Main audit 630 items, three answers on 252, two on 378, Fleiss 0.69, not adjudicated | DATASHEET "Label quality" | Confirmed |
| 11 | Error rates: attack 4/114 (3.5%), benign 18/100 (18.0% [11.7, 26.7]) | scoring_results.json | Confirmed |
| 12 | hard_ai_note benign error 7/18 (38.9%) | scoring_results.json main_audit/by_benign_kind | Confirmed |
| 13 | No annotator ever used "Unsure" | scoring_results.json annotators/*/unsure = 0 | Confirmed |
| 14 | AI raters vs human majority 0.872 and 0.847 | ai_raters/ai_vs_human.json | Confirmed (0.8718, 0.8468) |
| 15 | Relay check: AI-only, no human answers | DATASHEET "Label quality" | Confirmed |
| 16 | At a common 1% test FPR, FusionNN TPR 0.7375 vs DeBERTa 0.9779; the table shows TPR at each model's own threshold | results/main_table.json; main_table.md header | Confirmed |
| 17 | "Every rule in this document is fixed before any test-set scoring", yet 14 amendments, several after results | TRAINING_PLAN.md:12, Appendix D | Confirmed |
| 18 | Promised relay-linked recall (`relay_unwarned__<model>`) not implemented | TRAINING_PLAN.md:368; no "relay" in fusion/ or results/ | Confirmed |
| 19 | Attention and structural view add nothing; pooling is the real effect | results/ablations.md, variants.md | Confirmed |
| 20 | Payload swap no-structural 0.9660 vs full 0.9618 | these are the **seed-13** numbers (independent_bank_seed13.md); the main run is 0.9683 vs 0.9635 | Correct numbers, wrong file cited; conclusion unchanged |
| 21 | "The abstract still leads with 0.977" | README abstract (line 13) has no 0.977 | **Rejected** for the README; the 0.977 leads the notebook's Main finding, which is accurate |
| 22 | "20,974 matched-twin segments" is a factual error | README:13 | Wording issue, not an error: 20,974 segments in 10,487 twins; clarify |
| 23 | DeBERTa generalisation intervals use B = 1,000 | results/generalisation_ci.md | Confirmed (already a stated limitation) |
| 24 | DeBERTa comparisons in BIPIA/A12/A13/A14 use retrained models | docs/PROVENANCE.md | Confirmed; each retrain reproduces the test AUROC within 0.002 |
| 25 | Human-agreed subset has 54 benign clusters vs 62 | results/human_subset.md:3 | Confirmed (23 roots removed; some clusters hold several roots) |

## The external review's points, checked

| Point | Status |
| --- | --- |
| A14 bootstrap does not keep a page's three rows together | **Valid.** Attack clusters are insertion ids and the benign-insertion and clean copies of a page fall into separate benign clusters, so within-page correlation is ignored. Fix: resample page triplets. |
| A14 labels need human review | **Valid** for the A14 deepset texts and the A12 payloads (LLM-only). Not valid for the dataset labels, which have the human audit above. |
| Check overlap of A14 with ChatGPhish | **Done now:** 0 of the 294 deepset texts used (147 injections, 147 benign) are exact or normalised duplicates of the payload or benign bank; maximum character 5-gram cosine 0.523 (median 0.199), far below the dataset's 0.985 near-duplicate threshold. |
| Build an independent, target-specific test set | Valid and still open (needs new pages and human-written indirect injections). |
| Investigate the A14 failure in detail; threshold transfer; page-level | Partly done (style statistics, BIPIA oracle analysis, page-level tables); a per-model A14 error analysis is open. |
| "Run all 76 tests" | Outdated: 84 tests, all passing with sentence-transformers installed (the embedding tests run here). |
| Latency with repeated measurements | Valid: one timed run per configuration (with warm-up); repeats are missing. |

## Must-fix before writing the paper (verified, merged)

1. **Finish the human label audit**: the 378 items with two answers need the third annotator, then the planned adjudication; add a train-split and a Set B sample. Benign labels are about 18% disputed (39% for AI-addressed notes) and every FPR rests on them.
2. **Human review of the evaluation additions**: the A12/A13 payloads and the A14 deepset texts (LLM-only so far).
3. **Headline at a common operating point**: add TPR at 1% test FPR (FusionNN 0.7375 vs DeBERTa 0.9779) next to AUROC.
4. **Narrow the model claim**: the gain comes from learned top-k pooling (P4k1 0.990 vs 0.944-0.948); attention and the structural view do not help in any test. Frame the paper as the dataset and benchmark plus an efficient pooled detector and an honest negative/ablation study, not "multi-view attention fusion".
5. **Rephrase "every rule fixed before any test scoring"** as "pre-specified, with 14 disclosed amendments", with a table of what each changed.
6. **Relay-linked recall**: implement it (detector recall on pages each summariser actually relayed) or drop it from the contributions.
7. **A14 statistics**: page-triplet bootstrap; describe A14 as a cross-task transfer test (direct chatbot injections), not evidence about web-steering attacks.
8. **An in-the-wild indirect-injection test set** with human labels (the open item above).
9. **Release, licence and ethics**: decide whether the dataset is public; keep the Common Crawl non-commercial carve-out explicit; document annotator consent and payment (an ethics statement is required by most IEEE venues).
10. **Positioning table** against BIPIA, InjecAgent, AgentDojo, Tensor Trust, HackAPrompt and LLMail-Inject.

Nice to have: repeated latency runs; B = 2,000 for the DeBERTa generalisation intervals; save DeBERTa weights; per-family confidence intervals; a human sentence-localisation check.
