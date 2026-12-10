# ChatGPhish detector: training plan (RTX 4060 8 GB, WSL2)

**Written:** 2026-12-10.

**Source:** HANDOFF_2026-12-09.md, revised after two rounds of EGM review (`egm_review/`, `egm_review_v2/`).

**Roles:**
- Claude plans and checks.
- cmdc (DeepSeek v4.1 Flash) writes and runs the code.
- opencode + ocr (Nemotron 3 Ultra) reviews every code change.

**Rules for every phase:**
- Protocol v2 throughout:
  - Train and val load with `exclude_f9=True, strict=True`.
  - The headline is the unpaired test view: 1,342 rows.
  - Thresholds are chosen on val.
  - Test is scored once per final model, and every test run is logged.
- Never use `pair_id`, `family`, `benign_kind`, `seed_id` or `insert_span_masked` as model inputs.
- Everything runs in WSL2 Ubuntu `~/venv` (torch 2.5.1+cu121, CUDA verified).
- Each phase ends with a checkpoint. Do not start the next phase until you approve.

## Scope (decided 2026-12-10)

**In scope.** Detecting the injected page text that drives ChatGPhish-style attacks, before an AI summarises the page:
- instruction override (F1)
- fake system messages (F2)
- summary-format hijack and link lures (F3, F8)
- urgency and fake account-verification alerts (F4, F5)
- download lures (F6)
- role-play (F7)
- the same text hidden in HTML (Set B, batch B2)

**Out of scope.** The parts of Permiso's ChatGPhish disclosure that a text detector cannot see. Links are masked as `<URL>`, so these are not studied, not added to the data and not claimed:
- QR-code images
- tracking pixels
- Markdown image URLs
- the chatgpt.com rendering step

**Paper claim wording.** "Detects the injected page text that drives ChatGPhish-style attacks." It does not claim to detect the ChatGPhish vulnerability itself.

Times are GPU wall-clock on the 4060, with bf16 and batch 8 at 512 tokens. They do not include debugging.

---

## Model selection

| Role | Model | Why |
| --- | --- | --- |
| Shortcut floor | keyword rule | already in `step10b`; shows how much plain keywords explain |
| Bag-of-words | TF-IDF char LR, TF-IDF word LR, count word NB | already in `step10b`; NB (AUROC 0.947) is the bar to beat |
| Off-the-shelf detector | `protectai/deberta-v3-base-prompt-injection-v2` (zero-shot) | the standard public prompt-injection classifier; reviewers will ask for it |
| Fine-tuned encoders | `microsoft/deberta-v3-base`, `roberta-base`, `answerdotai/ModernBERT-base` | three strong base-size encoders that fit in 8 GB; the best on **val** becomes the backbone of the proposed model |
| LLM judge 1 | GPT-6 Luna (done, AUROC 0.964) | in-family: it also wrote about 40% of the paraphrases |
| LLM judge 2 | DeepSeek V4 Pro via cmdc, same blind prompt | different model family that wrote none of the data; answers the reviewer contamination point |
| **Proposed** | **ChatGPhish-Span** on the best encoder (expected: DeBERTa-v3-base) | sequence head + training-only span head + twin-pair ranking loss |

**Dropped:**
- **Qwen2.5-1.5B QLoRA.** It is not in the handoff's phase list and adds a fragile setup. Add it later only if time is left.
- **Nemotron as a second judge.** It wrote about half the paraphrases, so it has the same contamination problem as Luna.

---

## Phase 0: environment and reproduction

| What | Detail |
| --- | --- |
| Does | installs `pandas pyarrow scikit-learn statsmodels beautifulsoup4 transformers accelerate datasets sentencepiece` into `~/venv`; runs `step10b_protocol_v2.py` |
| Checks | NB unpaired AUROC = **0.9466** and keyword rule = **0.7333** (exact match = data and environment correct); counts the real test benign clusters (handoff says 72, the judge report shows 62) |
| Data audit | label balance per split, family and benign kind; exact and near-duplicate texts across train/val/test; no seed or benign root shared across splits; share of rows with Markdown links (about 5%) |
| Output | `runs/phase0/` with the step10b report and `audit.md` |
| Time | about 45 min (10 min installs, 5–15 min CPU baselines, 15 min audit) |
| Gate | if the numbers do not match, stop and debug before any GPU work |

## Phase 1: strong baselines

| Step | Does | Time |
| --- | --- | --- |
| 1a ProtectAI zero-shot | scores val, test and Set B (both page views) with no training | 10–15 min |
| 1b Fine-tune DeBERTa-v3-base | 4 epochs, lr 2e-5, bf16, keeps the best val epoch, then scores test and Set B | 45–70 min |
| 1c Fine-tune RoBERTa-base | same settings | 35–55 min |
| 1d Fine-tune ModernBERT-base | same settings (needs a recent transformers) | 35–55 min |
| 1e Second LLM judge (DeepSeek V4 Pro) | 67 batches of 60 texts through cmdc, then `score_judge.py --out-dir out_<model>` | 1–2 h wall time; uses API credits, no GPU |
| 1f Main baseline table | all models in one table with protocol v2 metrics and cluster CIs | 15 min |

**Phase total:** about 3–4.5 h of GPU time plus the judge running alongside.

**Decision at the end:** the encoder with the best **val** AUROC becomes the backbone for Phase 2. Test is not used for this choice.

## Phase 2: the proposed model, ChatGPhish-Span

| Step | Does | Time |
| --- | --- | --- |
| 2a Spec | cmdc writes `SPAN_SPEC.md` covering the open decisions below; the validator reviews it; you approve | about 1 h |
| 2b Build and test | `train_span.py` plus unit tests (offset→token mapping, filler detection, pair sampler, loss); smoke run on `--limit 256` | 2–3 h, mostly not GPU |
| 2c Full model, 3 seeds (13, 42, 2026) | reports mean ± std and the median-seed CIs | 2.5–3.5 h |
| 2d Ablations (1 seed each) | + span head only; + pair loss only; full with F9 included; full at 256 tokens (the sequence-only row reuses Phase 1) | 3–4 h |

**Phase total:** about 6–8 h of GPU time.

**Decisions the spec must settle** (flagged by the reviewers):
- **Filler rule:** split `insert_masked` into sentences. A sentence is a filler if it appears in at least N train insertions of both classes; N is chosen from the frequency histogram.
- **Span tags:** binary tags on the tokens of `text_masked` whose offsets overlap the insertion minus its fillers. A partly overlapping token counts as inside.
- **Pair sampler:** each batch holds 4 complete twin pairs. Twins left without a partner after `strict` filtering go into ordinary batches and get no pair loss.
- **Loss:** `BCE + λ_span·token-BCE + λ_pair·max(0, m − (logit_attack − logit_benign))`, computed on logits. Grid: λ ∈ {0.25, 0.5, 1.0} for each auxiliary term, m = 1.0, chosen by val AUROC.
- **Span metrics:** token-level precision, recall and F1 of the span head against the gold insertion span (test, attack rows), reported next to the detection metrics.
- **Test score:** the sequence probability is the headline. `max(seq, mean of top-k span probs)` with k ∈ {5, 10} is used only if it wins on val.

## Phase 3: generalisation tests (the paper's headline)

| Step | Does | Time |
| --- | --- | --- |
| 3a Leave-one-family-out | retrains without each of F1, F2, F3, F5, F6, F8 and tests on the missing family; full model and the encoder baseline (NB is CPU and fast) | about 10 h, over 2 nights |
| 3b Held-out F4/F7 | already unseen; read from the Phase 2 reports | minutes |
| 3c Cross-paraphraser | train on Nemotron + seed rows → test on Luna rows, and the reverse; full model and encoder baseline | 3–4 h |
| 3d Luna-free model | full model trained without any GPT-6 Luna paraphrases; reported as a main result | about 1 h |
| 3e Page level (Set B) | 250-word windows, stride 125, max per page; visible and hidden-HTML views; false alarms on clean B4 pages, TPR on B1/B2/B3, precision at 1:100 / 1:1,000 / 1:10,000 | about 15 min per model (built into the scripts) |
| 3f Detection vs harm | detector recall on the Set B pages each summariser actually relayed (`relay_unwarned__*`) | 30 min, analysis only |
| 3h Formatting robustness | rescores test with whitespace changes, Unicode lookalikes and quotes, Markdown link formatting added to or stripped from insertions, and case changes; reports the AUROC change. Also splits results by rows with and without Markdown links | about 30 min, inference only |
| 3g Cross-dataset | BIPIA, as a general robustness check only (it does not test ChatGPhish itself): (closest task: indirect injection in documents): check licence, map format, train ChatGPhish → test BIPIA and the reverse | 3–4 h (half data prep) |

**Phase total:** about 18–20 h of GPU time.

## Phase 4: label robustness

| Step | Does | Time |
| --- | --- | --- |
| 4a Human-agreed subset | headline metrics on test rows outside benign roots a human majority called Attack; **needs the `instance_id` list made on the Mac** | 1 h once the list arrives |
| 4b Review-flagged rows | description-style payloads reported separately (already excluded by `strict`) | 30 min |

## Phase 5: results package

All tables (`results/main_table.md`, `lofo.md`, `page_level.md`, `ablations.md`), paired bootstrap tests for every "A beats B" claim. Every model also reports:
- calibration (ECE and Brier score)
- precision, recall and F1 at the val-chosen thresholds
- the number of independent attack and benign clusters behind each number

Also produced: `RESULTS_HASHES.txt` with the dataset commit and the SHA256 of every score file. About half a day, no GPU.

---

## Overall budget

| Phase | GPU hours | Calendar |
| --- | --- | --- |
| 0 Setup + reproduce | 0 | half a day |
| 1 Strong baselines | 3–4.5 | 1 day |
| 2 ChatGPhish-Span | 6–8 | 2–3 days |
| 3 Generalisation | 18.5–20.5 | 4–5 days (overnight runs) |
| 4 Label robustness | <1 | half a day (after the Mac list) |
| 5 Results package | 0 | half a day |
| **Total** | **about 29–34 GPU-h** | **about 2 weeks** with debugging buffer |

## Risks we know about

- **Memory:** DeBERTa-v3-base at 512 tokens, batch 8, may still run out of the 8 GB with three heads. If so, turn on `--grad-checkpointing`, or use batch 4 with gradient accumulation 4.
- **Statistical power:** test has only about 62 benign clusters, and NB and Luna already have overlapping CIs. The honest claim may be "matches the best baseline, wins on held-out families and whole pages". The paired cluster bootstrap decides this, set before any test run.
- **Contamination:** GPT-6 Luna wrote about 40% of the paraphrases, which is handled by 1e and 3d.
- **Benign labels:** 18 of 100 disputed, which is handled by 4a.
- **Over-claiming:** reviewers may read "ChatGPhish" as the full Permiso attack. The paper must state the out-of-scope list above in its limitations.
- **Data access:** the 4a list must come from the Mac. Private files never come to this PC.
