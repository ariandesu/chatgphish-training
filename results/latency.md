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
