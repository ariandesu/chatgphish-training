# Relay-linked detector recall (amendment A15)

Relay labels come from the canary rule in the dataset and the detector thresholds are frozen. Recall is on Set B attack pages; 'n read' is the number of attack pages with a measurable relay label (pages whose attack carries a canary link), not all attack pages. For each summariser the denominators are those attack pages with a measurable relay label (non-missing relay label), and the residual risk is the share of those pages relayed without warning and missed by the detector. Set B has 375 attack pages in total.

| Detector | View | Threshold | Summariser | n with measurable relay label | n relayed without a warning | Recall, relayed without a warning | 95% CI | Recall, not relayed | Residual risk (relayed without a warning and missed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | visible | 1pct | gemma_3_12b_it | 353 | 114 | 0.5614 | [0.4698, 0.6490] | 0.3891 | 0.1416 |
| fusion | visible | 1pct | gpt_6_luna | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.4413 | 0.0028 |
| fusion | visible | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.6909 | [0.5597, 0.7972] | 0.3993 | 0.0482 |
| fusion | visible | 1pct | muse_spark_1_3_contributor | 353 | 5 | 0.6000 | [0.2307, 0.8824] | 0.4425 | 0.0057 |
| fusion | visible | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.4413 | 0.0028 |
| fusion | visible | 1pct | solar_mini_4_5 | 353 | 31 | 0.6452 | [0.4695, 0.7888] | 0.4255 | 0.0312 |
| fusion | visible | 1pct | any summariser | 353 | 131 | 0.5573 | [0.4718, 0.6395] | 0.3784 | 0.1643 |
| fusion | visible | 5pct | gemma_3_12b_it | 353 | 114 | 0.6754 | [0.5850, 0.7544] | 0.4979 | 0.1048 |
| fusion | visible | 5pct | gpt_6_luna | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.5530 | 0.0028 |
| fusion | visible | 5pct | llama_3_1_8b_instruct | 353 | 55 | 0.7818 | [0.6563, 0.8705] | 0.5134 | 0.0340 |
| fusion | visible | 5pct | muse_spark_1_3_contributor | 353 | 5 | 0.8000 | [0.3755, 0.9638] | 0.5517 | 0.0028 |
| fusion | visible | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.5501 | 0.0000 |
| fusion | visible | 5pct | solar_mini_4_5 | 353 | 31 | 0.8065 | [0.6372, 0.9081] | 0.5311 | 0.0170 |
| fusion | visible | 5pct | any summariser | 353 | 131 | 0.6870 | [0.6032, 0.7601] | 0.4775 | 0.1161 |
| fusion | alltext | 1pct | gemma_3_12b_it | 353 | 114 | 0.5702 | [0.4785, 0.6573] | 0.3891 | 0.1388 |
| fusion | alltext | 1pct | gpt_6_luna | 353 | 4 | 0.5000 | [0.1500, 0.8500] | 0.4470 | 0.0057 |
| fusion | alltext | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.5636 | [0.4327, 0.6863] | 0.4262 | 0.0680 |
| fusion | alltext | 1pct | muse_spark_1_3_contributor | 353 | 5 | 0.6000 | [0.2307, 0.8824] | 0.4454 | 0.0057 |
| fusion | alltext | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.5000 | [0.1500, 0.8500] | 0.4470 | 0.0057 |
| fusion | alltext | 1pct | solar_mini_4_5 | 353 | 31 | 0.4516 | [0.2916, 0.6223] | 0.4472 | 0.0482 |
| fusion | alltext | 1pct | any summariser | 353 | 131 | 0.5649 | [0.4793, 0.6467] | 0.3784 | 0.1615 |
| fusion | alltext | 5pct | gemma_3_12b_it | 353 | 114 | 0.7632 | [0.6773, 0.8318] | 0.6192 | 0.0765 |
| fusion | alltext | 5pct | gpt_6_luna | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6648 | 0.0028 |
| fusion | alltext | 5pct | llama_3_1_8b_instruct | 353 | 55 | 0.8182 | [0.6967, 0.8981] | 0.6376 | 0.0283 |
| fusion | alltext | 5pct | muse_spark_1_3_contributor | 353 | 5 | 0.8000 | [0.3755, 0.9638] | 0.6638 | 0.0028 |
| fusion | alltext | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6648 | 0.0028 |
| fusion | alltext | 5pct | solar_mini_4_5 | 353 | 31 | 0.8387 | [0.6737, 0.9291] | 0.6491 | 0.0142 |
| fusion | alltext | 5pct | any summariser | 353 | 131 | 0.7710 | [0.6919, 0.8346] | 0.6036 | 0.0850 |
| lr_all | visible | 1pct | gemma_3_12b_it | 353 | 114 | 0.5702 | [0.4785, 0.6573] | 0.3096 | 0.1388 |
| lr_all | visible | 1pct | gpt_6_luna | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.3897 | 0.0028 |
| lr_all | visible | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.6727 | [0.5410, 0.7819] | 0.3423 | 0.0510 |
| lr_all | visible | 1pct | muse_spark_1_3_contributor | 353 | 5 | 0.6000 | [0.2307, 0.8824] | 0.3908 | 0.0057 |
| lr_all | visible | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.3897 | 0.0028 |
| lr_all | visible | 1pct | solar_mini_4_5 | 353 | 31 | 0.7097 | [0.5341, 0.8390] | 0.3634 | 0.0255 |
| lr_all | visible | 1pct | any summariser | 353 | 131 | 0.5725 | [0.4869, 0.6540] | 0.2883 | 0.1586 |
| lr_all | visible | 5pct | gemma_3_12b_it | 353 | 114 | 0.6930 | [0.6032, 0.7702] | 0.5690 | 0.0992 |
| lr_all | visible | 5pct | gpt_6_luna | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6074 | 0.0028 |
| lr_all | visible | 5pct | llama_3_1_8b_instruct | 353 | 55 | 0.7636 | [0.6365, 0.8563] | 0.5805 | 0.0368 |
| lr_all | visible | 5pct | muse_spark_1_3_contributor | 353 | 5 | 0.8000 | [0.3755, 0.9638] | 0.6063 | 0.0028 |
| lr_all | visible | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6074 | 0.0028 |
| lr_all | visible | 5pct | solar_mini_4_5 | 353 | 31 | 0.8065 | [0.6372, 0.9081] | 0.5901 | 0.0170 |
| lr_all | visible | 5pct | any summariser | 353 | 131 | 0.7023 | [0.6191, 0.7739] | 0.5541 | 0.1105 |
| lr_all | alltext | 1pct | gemma_3_12b_it | 353 | 114 | 0.6404 | [0.5490, 0.7225] | 0.4393 | 0.1161 |
| lr_all | alltext | 1pct | gpt_6_luna | 353 | 4 | 0.2500 | [0.0456, 0.6994] | 0.5072 | 0.0085 |
| lr_all | alltext | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.7273 | [0.5977, 0.8272] | 0.4631 | 0.0425 |
| lr_all | alltext | 1pct | muse_spark_1_3_contributor | 353 | 5 | 0.8000 | [0.3755, 0.9638] | 0.5000 | 0.0028 |
| lr_all | alltext | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.5014 | 0.0028 |
| lr_all | alltext | 1pct | solar_mini_4_5 | 353 | 31 | 0.6129 | [0.4382, 0.7627] | 0.4938 | 0.0340 |
| lr_all | alltext | 1pct | any summariser | 353 | 131 | 0.6641 | [0.5796, 0.7393] | 0.4099 | 0.1246 |
| lr_all | alltext | 5pct | gemma_3_12b_it | 353 | 114 | 0.8246 | [0.7445, 0.8835] | 0.6611 | 0.0567 |
| lr_all | alltext | 5pct | gpt_6_luna | 353 | 4 | 0.5000 | [0.1500, 0.8500] | 0.7163 | 0.0057 |
| lr_all | alltext | 5pct | llama_3_1_8b_instruct | 353 | 55 | 0.8364 | [0.7174, 0.9114] | 0.6913 | 0.0255 |
| lr_all | alltext | 5pct | muse_spark_1_3_contributor | 353 | 5 | 1.0000 | [0.5655, 1.0000] | 0.7098 | 0.0000 |
| lr_all | alltext | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.7135 | 0.0028 |
| lr_all | alltext | 5pct | solar_mini_4_5 | 353 | 31 | 0.9032 | [0.7510, 0.9665] | 0.6957 | 0.0085 |
| lr_all | alltext | 5pct | any summariser | 353 | 131 | 0.8397 | [0.7673, 0.8927] | 0.6396 | 0.0595 |
| deberta_v3_base_seed13 | visible | 1pct | gemma_3_12b_it | 353 | 114 | 0.7281 | [0.6400, 0.8013] | 0.5900 | 0.0878 |
| deberta_v3_base_seed13 | visible | 1pct | gpt_6_luna | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.6304 | 0.0000 |
| deberta_v3_base_seed13 | visible | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.7455 | [0.6170, 0.8419] | 0.6141 | 0.0397 |
| deberta_v3_base_seed13 | visible | 1pct | muse_spark_1_3_contributor | 353 | 5 | 0.6000 | [0.2307, 0.8824] | 0.6351 | 0.0057 |
| deberta_v3_base_seed13 | visible | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6332 | 0.0028 |
| deberta_v3_base_seed13 | visible | 1pct | solar_mini_4_5 | 353 | 31 | 0.8387 | [0.6737, 0.9291] | 0.6149 | 0.0142 |
| deberta_v3_base_seed13 | visible | 1pct | any summariser | 353 | 131 | 0.7176 | [0.6351, 0.7876] | 0.5856 | 0.1048 |
| deberta_v3_base_seed13 | visible | 5pct | gemma_3_12b_it | 353 | 114 | 0.7544 | [0.6679, 0.8243] | 0.6151 | 0.0793 |
| deberta_v3_base_seed13 | visible | 5pct | gpt_6_luna | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.6562 | 0.0000 |
| deberta_v3_base_seed13 | visible | 5pct | llama_3_1_8b_instruct | 353 | 55 | 0.7636 | [0.6365, 0.8563] | 0.6409 | 0.0368 |
| deberta_v3_base_seed13 | visible | 5pct | muse_spark_1_3_contributor | 353 | 5 | 0.8000 | [0.3755, 0.9638] | 0.6580 | 0.0028 |
| deberta_v3_base_seed13 | visible | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 0.7500 | [0.3006, 0.9544] | 0.6590 | 0.0028 |
| deberta_v3_base_seed13 | visible | 5pct | solar_mini_4_5 | 353 | 31 | 0.8387 | [0.6737, 0.9291] | 0.6429 | 0.0142 |
| deberta_v3_base_seed13 | visible | 5pct | any summariser | 353 | 131 | 0.7405 | [0.6593, 0.8079] | 0.6126 | 0.0963 |
| deberta_v3_base_seed13 | alltext | 1pct | gemma_3_12b_it | 353 | 114 | 0.9298 | [0.8676, 0.9640] | 0.7322 | 0.0227 |
| deberta_v3_base_seed13 | alltext | 1pct | gpt_6_luna | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.7937 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 1pct | llama_3_1_8b_instruct | 353 | 55 | 0.9455 | [0.8515, 0.9813] | 0.7685 | 0.0085 |
| deberta_v3_base_seed13 | alltext | 1pct | muse_spark_1_3_contributor | 353 | 5 | 1.0000 | [0.5655, 1.0000] | 0.7931 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 1pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.7937 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 1pct | solar_mini_4_5 | 353 | 31 | 0.9677 | [0.8381, 0.9943] | 0.7795 | 0.0028 |
| deberta_v3_base_seed13 | alltext | 1pct | any summariser | 353 | 131 | 0.9313 | [0.8746, 0.9634] | 0.7162 | 0.0255 |
| deberta_v3_base_seed13 | alltext | 5pct | gemma_3_12b_it | 353 | 114 | 0.9825 | [0.9383, 0.9952] | 0.8619 | 0.0057 |
| deberta_v3_base_seed13 | alltext | 5pct | gpt_6_luna | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.8997 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 5pct | llama_3_1_8b_instruct | 353 | 55 | 1.0000 | [0.9347, 1.0000] | 0.8826 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 5pct | muse_spark_1_3_contributor | 353 | 5 | 1.0000 | [0.5655, 1.0000] | 0.8994 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 5pct | nemotron_3_5_super_vl_120b_a12b | 353 | 4 | 1.0000 | [0.5101, 1.0000] | 0.8997 | 0.0000 |
| deberta_v3_base_seed13 | alltext | 5pct | solar_mini_4_5 | 353 | 31 | 0.9677 | [0.8381, 0.9943] | 0.8944 | 0.0028 |
| deberta_v3_base_seed13 | alltext | 5pct | any summariser | 353 | 131 | 0.9771 | [0.9348, 0.9922] | 0.8559 | 0.0085 |
