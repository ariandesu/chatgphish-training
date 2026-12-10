# ChatGPhish detector: training workspace (private)

This repo holds the training plan, the reviews and the training code for the ChatGPhish detector. The dataset is **not** here: it lives in its own private repo, `ariandesu/chatgphish-dataset`. Download it next to this repo as `dataset/chatgphish-dataset-main/`.

| Path | What |
| --- | --- |
| `TRAINING_PLAN.md` | Phase-by-phase plan, model selection, scope, GPU budget |
| `HANDOFF_2026-12-09.md` | Handoff from the dataset build (Part A) and the original training idea (Part B) |
| `egm_review/`, `egm_review_v2/` | Elephant-Goldfish reviews of the handoff: round 1 without the repo, round 2 with it, plus the validator review of the code fixes |
| `baselines_strong/strong_baselines.py` | ProtectAI zero-shot and fine-tuned encoder baselines under protocol v2 (bf16, `--seed`, `--boot-seed`, `--lr`, `--grad-checkpointing`) |
| `baselines_strong/llm_judge/` | Blind LLM-judge baseline: prompt, label rules, 67 job batches, GPT-6 Luna outputs and its report |

**Branch `baselines-history`:** the first three commits of `baselines_strong`, made before this repo existed:
- the original Mac code
- the fixes for bf16, seed, lr and judge paths
- the bootstrap-seed and judge-label fixes

**Safety:** never add the private build files (`release/private/`, `interim/`, the offline zip). They contain live malware URLs. Training needs only the public dataset's `data/` folder.

**Environment:** WSL2 Ubuntu `~/venv` (torch 2.5.1+cu121), RTX 4060 8 GB.
