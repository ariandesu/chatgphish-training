# EGM review round 2 (with the dataset repo): combined report

**Date:** 2026-12-10.

**How it was run:**
- 4 Goldfish reviewers, each a separate `opencode run` on `nvidia/nemotron-3-ultra-550b-a55b`.
- Each reviewer got its persona, its standard, the handoff, and read access to the repo at `dataset/chatgphish-dataset-main`.
- All 107 repo files were checked against `SHA256SUMS.txt`, with no mismatches.

| Reviewer | Round 1 (handoff only) | Round 2 (with repo) |
| --- | --- | --- |
| Zoom-out | Workable with changes | Workable with changes |
| Comprehension | Not workable | **Workable with changes** |
| Design critic (Heilmeier) | Workable with changes | Not workable |
| Implementation readiness | Not workable | **Workable with changes** |

## Overall verdict (orchestrator)

**Workable with changes.** With the repo available, the plan's facts check out:
- the columns (`pair_id`, `insert_span_masked`, `paraphrase_model`, `seed_id`, `benign_root_id`, `relay_unwarned__*`)
- the loader flags (`exclude_f9`, `strict`, `unpaired`)
- the protocol v2 numbers (NB 0.9466, keyword 0.7333), which match `DATASHEET.md` and `EVALUATION_PROTOCOL_V2.md`

**Phase 0 can start now.** The design critic's "not workable" comes from two items. One is fixable with the Mac files, and one is a reviewer misreading (see below).

## What to fix

### Blocker (only one left)
1. **`strong_baselines.py` and `llm_judge/` are only on the Mac.** Phase 1 cannot run as written. Choose one:
   - (a) copy them from the Mac, or
   - (b) have the worker rewrite them from the plan.

   Rewriting is feasible: ProtectAI zero-shot plus a HF fine-tune are standard. For metrics, reuse the bootstrap code in `step10b_protocol_v2.py`.

### Major
2. **ChatGPhish-Span still leaves these decisions open:**
   - **Filler rule:** split `insert_masked` into sentences, mark a sentence as filler if it appears in at least N train insertions of both classes, and pick N from the train frequency histogram.
   - **Edge cases when mapping offsets to tokens.**
   - **Pair sampler:** what happens when `strict` drops one twin.
   - **The margin loss:** does it use logits or probabilities?
   - **The value of `k`.**
   - **The λ grid.**

   Write these into a short spec before coding.
3. **Make shared code reusable.** `cell()` and `all_text()` are local functions inside `step10b_protocol_v2.py`. Factor them into a small `eval_utils.py` in our working folder; don't edit the release repo.
4. **The cross-dataset test still names no target.** Pick one (BIPIA is closest: indirect injection in documents) and check its licence and format.
5. **GPT-6 Luna wrote about 40% of the paraphrases.** Report a Luna-free training variant. Treat the Luna judge as an in-family baseline.
6. **Schedule:** plan about 2 weeks, not 6 days.
7. **Human-agreed subset (B7) still needs the Mac.**
   - The public `annotation/` files have only `item_id`, `display_text` and labels.
   - Mapping items to `instance_id` and `benign_root_id` needs the private keys. The handoff is right here; two reviewers wrongly called it a "location error".
   - Generate the `instance_id` list on the Mac, as planned.

### Nit
- The handoff says test has "72 benign roots"; one reviewer counts 94 in the DATASHEET bank table. These may count different things (roots in the bank vs roots appearing in the unpaired test view). Check with `load_setA(...).benign_root_id.nunique()` in Phase 0.
- Page-level precision uses Wilson CIs, which ignore clustering; say so in the paper.
- Detection-vs-harm uses relay labels checked by AI, not by people; disclose this.
- Set B has no `pair_id`, so the B8 list of forbidden inputs applies to Set A only.

## Reviewer points rejected

- **"`insert_span_masked` offsets won't match the tokenizer" (comprehension, Blocker):** wrong. The model tokenizes `text_masked`, the same string the offsets refer to, so `offset_mapping` lines up directly.
- **"Luna's 0.490 TPR contradicts the degenerate threshold" (design critic):** wrong. That column is TPR at 1% FPR *measured on test*. The degenerate one is the val-chosen threshold, and the handoff reports that separately.
- **"Luna judging its own paraphrases is train/test leakage":** this is a bias risk, not leakage, since the judge is zero-shot. Handled by item 5.
- **"QLoRA on Windows is high-risk" (design critic):** we run in WSL2, where CUDA is already verified.

## Environment action

Install into WSL `~/venv`: `pandas pyarrow scikit-learn statsmodels beautifulsoup4 transformers accelerate datasets peft bitsandbytes sentencepiece`. `pyarrow` is missing now, so the parquet files can't be read yet.

## Next steps

1. Phase 0: install the packages, then have the worker (cmdc) reproduce NB 0.9466 and keyword 0.7333 with `step10b_protocol_v2.py`.
2. Decide: copy the Mac baseline code, or have the worker rewrite it.
3. The worker writes the ChatGPhish-Span spec (item 2). The validator reviews it again before any training code is written.
