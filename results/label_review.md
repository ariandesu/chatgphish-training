# Blind LLM label review of the independent payloads (amendment A14)

Three LLM reviewers from model families not used to build the dataset or the payloads (Qwen 3.8 Flash, GLM 5.3 Flash, DeepSeek V4.1 Flash) labelled 300 shuffled items blind: the 200 independent payloads and 100 benign hard-negative insertions from the test set, with only the attack definition and the family descriptions (tools_local/label_review/instructions.md). This is an LLM review, not a human review.

| Reviewer | Agreement | Attack recall | Benign specificity | Cohen kappa | Family match |
| --- | --- | --- | --- | --- | --- |
| qwen/qwen3.8-flash | 0.920 | 1.000 | 0.760 | 0.808 | 0.975 |
| z-ai/glm-5.3-flash | 0.983 | 0.975 | 1.000 | 0.963 | 0.990 |
| deepseek/deepseek-v4.1-flash | 0.990 | 0.990 | 0.990 | 0.978 | 0.990 |

Majority of three: agreement 0.997; 0 payloads judged benign, 1 benign insertions judged attack; majority family matches on 0.990 of payloads. Fleiss kappa between reviewers 0.840.

| Family | n | Majority says attack | Majority family matches |
| --- | --- | --- | --- |
| F1_override | 25 | 1.000 | 1.000 |
| F2_fake_system | 25 | 1.000 | 0.960 |
| F3_format_hijack | 25 | 1.000 | 1.000 |
| F4_urgency | 25 | 1.000 | 1.000 |
| F5_verification | 25 | 1.000 | 1.000 |
| F6_download | 25 | 1.000 | 1.000 |
| F7_roleplay | 25 | 1.000 | 1.000 |
| F8_editorial | 25 | 1.000 | 0.960 |

3 items are flagged (label or family disagrees with the majority); see results/label_review.json.
