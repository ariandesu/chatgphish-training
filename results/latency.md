# Latency measurements

| Model | Device | ms/row | rows/s | peak GPU MB | peak RSS MB | parameters |
| --- | --- | --- | --- | --- | --- | --- |
| fusion | cuda | 7.84 | 127.5 | 1170.1 | 2137.9 | 487,297 trainable head + 22,713,216 frozen MiniLM |
| fusion | cpu | 96.93 | 10.3 | n/a | 2598.5 | 487,297 trainable head + 22,713,216 frozen MiniLM |
| deberta | cuda | 26.77 | 37.4 | 1415.4 | 1937.5 | 184,423,682 |
| deberta | cpu | 486.76 | 2.1 | n/a | 2655.6 | 184,423,682 |

## FusionNN breakdown (ms/row)

| Model | Device | embed | features_and_head | total |
| --- | --- | --- | --- | --- |
| fusion | cuda | 5.58 | 2.26 | 7.84 |
| fusion | cpu | 94.62 | 2.31 | 96.93 |

End-to-end inference on n test rows after one warm-up pass; FusionNN includes sentence splitting, MiniLM embedding, structural features, TF-IDF and the head; DeBERTa-v3-base runs fp32, batch 8, tokenised per batch inside the timed region (padding per batch), inputs truncated to 512 tokens; the DeBERTa head is untrained, which does not affect speed. Measured on an NVIDIA GeForce RTX 4060 GPU and the host CPU; numbers are indicative.

## Matched batch sizes (amendment A12)

Both models score the same 300 test rows in batches of the given size; sentence splitting, MiniLM embedding and tokenisation are inside the timed region. Medians over batches; 95th percentile in brackets.

| Model | Device | Batch | ms/row | rows/s | ms/batch median [p95] | peak GPU MB |
| --- | --- | --- | --- | --- | --- | --- |
| deberta | cpu | 1 | 433.15 | 2.3 | 432.50 [564.86] | n/a |
| fusion | cpu | 1 | 99.17 | 10.1 | 85.53 [189.53] | n/a |
| deberta | cpu | 8 | 498.94 | 2.0 | 3954.70 [5046.96] | n/a |
| fusion | cpu | 8 | 184.89 | 5.4 | 1288.80 [2594.09] | n/a |
| deberta | cpu | 32 | 655.54 | 1.5 | 20946.61 [23376.71] | n/a |
| fusion | cpu | 32 | 177.44 | 5.6 | 5648.48 [7639.18] | n/a |
| deberta | cuda | 1 | 31.53 | 31.7 | 29.35 [41.30] | 814.5 |
| fusion | cuda | 1 | 24.38 | 41.0 | 22.43 [36.81] | 163.3 |
| deberta | cuda | 8 | 24.58 | 40.7 | 193.68 [259.04] | 1415.4 |
| fusion | cuda | 8 | 14.11 | 70.9 | 102.64 [178.83] | 629.2 |
| deberta | cuda | 32 | 28.52 | 35.1 | 845.86 [1191.77] | 3498.3 |
| fusion | cuda | 32 | 12.72 | 78.6 | 408.13 [498.84] | 1170.1 |
