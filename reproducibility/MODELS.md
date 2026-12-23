# Models used, with the exact identifiers

Identifiers are given as they were requested from the provider. The calling tools stored
no dated snapshot, so a hosted model may have changed since. The last column is the dated
version that the OpenRouter catalogue listed for the same identifier on 23 December 2026.
It was looked up afterwards; it is not a record of what was served.

## Hosted language models

| Role in the paper | Identifier requested | Called through | Catalogue version (looked up later) |
| --- | --- | --- | --- |
| Paraphrasing (Section 4.1) | `nvidia/nemotron-3-ultra-550b-a55b` | NVIDIA API | nemotron-3-ultra-550b-a55b-20260604 |
| Paraphrasing (4.1) and judge baseline (3.2) | `gpt-6-luna` | Command Code CLI (judge) | gpt-6-luna-20260922 |
| Judge baseline (3.2) | `qwen/qwen3.7-flash` | Command Code CLI | qwen3.7-flash-20260727 |
| Attacker in the adaptive test (5.1) | `meta/muse-ember-1.1` | opencode CLI | muse-ember-1.1-20261208 |
| Rewrite judge (5.1) | `z-ai/glm-5.3-flash` | Command Code CLI | glm-5.3-flash-20260826 |
| Rewrite judge (5.1) | `deepseek/deepseek-v4.1-flash` | Command Code CLI | deepseek-v4.1-flash-20260910 |
| Page summariser (4.2), 1,000 pages | `upstage/solar-mini-4-5` | OpenRouter | not looked up |
| Page summariser (4.2), 1,000 pages | `openai/gpt-6-luna` | OpenRouter | gpt-6-luna-20260922 |
| Page summariser (4.2), 1,000 pages | `meta-llama/llama-3.1-8b-instruct` | OpenRouter | not looked up |
| Page summariser (4.2), 1,000 pages | `google/gemma-3-12b-it` | OpenRouter | not looked up |
| Page summariser (4.2), 575 pages | Muse Spark 1.3 Contributor | opencode agent | not looked up |
| Page summariser (4.2), 575 pages | Nemotron 3.5 Super VL 120B A12B | opencode agent | not looked up |

GPT-6 Luna wrote part of the paraphrases and is also a judge baseline, so its score may be inflated.

## Models run locally (Hugging Face identifiers)

| Role | Identifier |
| --- | --- |
| Fine-tuned encoders | `microsoft/deberta-v3-base`, `roberta-base`, `answerdotai/ModernBERT-base` |
| Public detector, used as released | `protectai/deberta-v3-base-prompt-injection-v2` |
| Frozen sentence encoder in FusionNN | `sentence-transformers/all-MiniLM-L6-v2` |

## How each model type was selected (five-seed comparison, Table 4)

| | FusionNN | DeBERTa-v3 |
| --- | --- | --- |
| Training rows | 12,344 | 12,344 |
| Seeds | 42, 52, 62, 72, 82 | 13, 23, 33, 43, 53 |
| Epochs | 10 for every seed, fixed beforehand by cross-validation on training plus validation rows | best of 4 by validation AUROC, separately per seed: 3, 4, 1, 3, 1 |
| Threshold | one value for every seed, from the same cross-validation | one value per seed, from the validation split |
| Test rows used for any choice | none | none |
