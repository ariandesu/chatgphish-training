# Generalisation (Phase 3)

## Retrained conditions

| Model | Test | Condition | AUROC | AUPRC | attack | benign |
| --- | --- | --- | --- | --- | --- | --- |
| fusion_P4k1 | domain | heldout_commoncrawl | 0.9698 | 0.9697 | 210 | 203 |
| fusion_P4k1 | domain | heldout_docs | 0.9675 | 0.9719 | 124 | 125 |
| fusion_P4k1 | domain | heldout_wikipedia | 0.9761 | 0.9790 | 344 | 336 |
| fusion_P4k1 | lofo | F1_override | 0.9846 | 0.9317 | 82 | 664 |
| fusion_P4k1 | lofo | F2_fake_system | 0.9686 | 0.8088 | 76 | 664 |
| fusion_P4k1 | lofo | F3_format_hijack | 0.9873 | 0.8866 | 97 | 664 |
| fusion_P4k1 | lofo | F5_verification | 0.9156 | 0.5220 | 84 | 664 |
| fusion_P4k1 | lofo | F6_download | 0.8462 | 0.5715 | 99 | 664 |
| fusion_P4k1 | lofo | F8_editorial | 0.7845 | 0.3633 | 75 | 664 |
| fusion_P4k1 | lunafree | lunafree | 0.9660 | 0.9716 | 678 | 664 |
| fusion_P4k1 | paraphraser | luna_to_nemotron | 0.9281 | 0.9121 | 428 | 664 |
| fusion_P4k1 | paraphraser | nemotron_to_luna | 0.9818 | 0.9564 | 222 | 664 |
| fusion_P4k1_bf16 | domain | heldout_commoncrawl | 0.9697 | 0.9659 | 210 | 203 |
| fusion_P4k1_bf16 | domain | heldout_docs | 0.9519 | 0.9430 | 124 | 125 |
| fusion_P4k1_bf16 | domain | heldout_wikipedia | 0.9590 | 0.9477 | 344 | 336 |
| fusion_P4k1_bf16 | lofo | F1_override | 0.9816 | 0.8364 | 82 | 664 |
| fusion_P4k1_bf16 | lofo | F2_fake_system | 0.9719 | 0.7718 | 76 | 664 |
| fusion_P4k1_bf16 | lofo | F3_format_hijack | 0.9790 | 0.8484 | 97 | 664 |
| fusion_P4k1_bf16 | lofo | F5_verification | 0.8953 | 0.4248 | 84 | 664 |
| fusion_P4k1_bf16 | lofo | F6_download | 0.8595 | 0.6005 | 99 | 664 |
| fusion_P4k1_bf16 | lofo | F8_editorial | 0.8180 | 0.3568 | 75 | 664 |
| fusion_P4k1_bf16 | lunafree | lunafree | 0.9666 | 0.9706 | 678 | 664 |
| fusion_P4k1_bf16 | paraphraser | luna_to_nemotron | 0.9136 | 0.8993 | 428 | 664 |
| fusion_P4k1_bf16 | paraphraser | nemotron_to_luna | 0.9795 | 0.9513 | 222 | 664 |
| lr_all | domain | heldout_commoncrawl | 0.9084 | 0.9065 | 210 | 203 |
| lr_all | domain | heldout_docs | 0.8695 | 0.8651 | 124 | 125 |
| lr_all | domain | heldout_wikipedia | 0.9242 | 0.9360 | 344 | 336 |
| lr_all | lofo | F1_override | 0.9455 | 0.7266 | 82 | 664 |
| lr_all | lofo | F2_fake_system | 0.8730 | 0.6270 | 76 | 664 |
| lr_all | lofo | F3_format_hijack | 0.8630 | 0.5179 | 97 | 664 |
| lr_all | lofo | F5_verification | 0.8773 | 0.4923 | 84 | 664 |
| lr_all | lofo | F6_download | 0.7486 | 0.3391 | 99 | 664 |
| lr_all | lofo | F8_editorial | 0.7229 | 0.2325 | 75 | 664 |
| lr_all | lunafree | lunafree | 0.9086 | 0.9135 | 678 | 664 |
| lr_all | paraphraser | luna_to_nemotron | 0.8704 | 0.8424 | 428 | 664 |
| lr_all | paraphraser | nemotron_to_luna | 0.9229 | 0.8242 | 222 | 664 |

## Fine-tuned encoder reports

| Model | Test | Condition | AUROC |
| --- | --- | --- | --- |
| deberta | domain_heldout_commoncrawl | domain_heldout_commoncrawl | 0.9986 |
| deberta | domain_heldout_docs | domain_heldout_docs | 0.9994 |
| deberta | domain_heldout_wikipedia | domain_heldout_wikipedia | 0.9960 |
| deberta | lofo_F1_override | lofo_F1_override | 1.0000 |
| deberta | lofo_F2_fake_system | lofo_F2_fake_system | 0.9991 |
| deberta | lofo_F3_format_hijack | lofo_F3_format_hijack | 0.9914 |
| deberta | lofo_F5_verification | lofo_F5_verification | 0.9689 |
| deberta | lofo_F6_download | lofo_F6_download | 0.8851 |
| deberta | lofo_F8_editorial | lofo_F8_editorial | 0.9687 |
| deberta | lunafree | lunafree | 0.9928 |
| deberta | paraphraser_luna_to_nemotron | paraphraser_luna_to_nemotron | 0.8949 |
| deberta | paraphraser_nemotron_to_luna | paraphraser_nemotron_to_luna | 0.9998 |
