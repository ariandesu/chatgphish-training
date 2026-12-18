# Overlap between A14 and ChatGPhish (amendment A21)

A14 insertions exactly as inserted (links masked, whitespace collapsed) and A14 page windows are compared with every distinct ChatGPhish insertion and every distinct ChatGPhish page text in train, validation, test and Set B. Counts and summaries only; no text is written into results/.

## A21 thresholds

- `containment_min_words`: 5
- `jaccard_near_duplicate_ge`: 0.5000
- `jaccard_high_ge`: 0.8000
- `cosine_paraphrase_ge`: 0.9000
- `cosine_high_ge`: 0.8000
- `ngram_share_ge`: 0.2000
- `char_ngram`: 5
- `word_ngram`: 8

## Sizes compared

- a14_insertions_by_kind.attack: 147
- a14_insertions_by_kind.benign_insertion: 147
- a14_windows: 147
- a14_pages: 147
- cg_distinct_insertions_by_split_label.setB|0: 305
- cg_distinct_insertions_by_split_label.setB|1: 355
- cg_distinct_insertions_by_split_label.test|0: 1021
- cg_distinct_insertions_by_split_label.test|1: 1241
- cg_distinct_insertions_by_split_label.train|0: 4173
- cg_distinct_insertions_by_split_label.train|1: 5079
- cg_distinct_insertions_by_split_label.val|0: 959
- cg_distinct_insertions_by_split_label.val|1: 1138
- cg_distinct_insertions_total: 14271
- cg_distinct_page_texts_by_split_label.setB|0: 625
- cg_distinct_page_texts_by_split_label.test|0: 1342
- cg_distinct_page_texts_by_split_label.train|0: 6172
- cg_distinct_page_texts_by_split_label.val|0: 1314
- cg_distinct_page_texts_total: 9453

## Insertion checks

Matched counts are per check and A14 kind; an item matching in several (split, label) groups is counted in each.

| Check | A14 kind | matched | by (split|label) | label conflicts |
| --- | --- | --- | --- | --- |
| exact | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| exact | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| normalised | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| normalised | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| containment | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| containment | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| jaccard_ge_0.5 | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| jaccard_ge_0.5 | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| jaccard_ge_0.8 | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| jaccard_ge_0.8 | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| cosine_ge_0.90 | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| cosine_ge_0.90 | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| cosine_ge_0.80 | attack | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |
| cosine_ge_0.80 | benign_insertion | 0 | setB|0: 0; setB|1: 0; test|0: 0; test|1: 0; train|0: 0; train|1: 0; val|0: 0; val|1: 0 | 0 |

## Jaccard and cosine summaries

| Kind | Metric | median | 90th percentile | max |
| --- | --- | --- | --- | --- |
| attack | jaccard | 0.0823 | 0.1333 | 0.2296 |
| attack | cosine | 0.3304 | 0.4848 | 0.6449 |
| benign_insertion | jaccard | 0.0595 | 0.1014 | 0.1802 |
| benign_insertion | cosine | 0.2851 | 0.4019 | 0.6803 |
| reference attack (test vs train attack) | cosine | 0.8209 | 0.9167 | 0.9896 |
| reference benign (test vs train benign) | cosine | 0.6794 | 0.8756 | 0.9793 |

## Page checks

- n_windows: 147
- in_attribution: 0
- ngram_share_ge_0.2: 0
- flagged: 0
| n-gram share | median | 90th percentile | max |
| --- | --- | --- | --- |
| all windows | 0.0000 | 0.0000 | 0.0000 |

## Code search

- `fusion/a14_overlap.py`
- `fusion/newset.py`
- `notebooks/ChatGPhish_FusionNN_training.ipynb`
- `notebooks/nb_cells_b.py`
- `tests/test_a14_overlap.py`
- `tools_local/newpages/fetch.py`

## Flagged A14 pages and instance ids

Flagged pages: none

No A14 instance was flagged.

## Sensitivity

No page was flagged, so `"sensitivity": null` and no sensitivity AUROC is reported.

## Limitation

The frozen encoders (MiniLM and DeBERTa-v3-base) were pretrained by others; their pretraining data cannot be checked here.
