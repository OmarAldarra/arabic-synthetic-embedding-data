# Dataset statistics

## Counts

| Item | Value |
|---|---|
| documents_extracted | 240 |
| documents_after_cleaning | 194 |
| chunks | 691 |
| queries_generated | 2064 |
| empty_answers | 9 |
| queries_kept | 1201 |
| pairs_by_split | {'train': 952, 'dev': 112, 'test': 137} |
| documents_by_split | {'train': 156, 'dev': 19, 'test': 19} |
| train_queries_with_negatives | 939 |
| train_triplets | 2814 |
| dialect_flagged | 83 |

## Rejected queries by reason

| Reason | Count |
|---|---|
| copied_from_passage | 243 |
| judge_not_answerable | 237 |
| roundtrip | 179 |
| near_duplicate | 151 |
| duplicate | 48 |
| empty | 9 |
| not_arabic | 5 |

## Query types

| Type | Generated | Kept | Kept share | Median words | p95 words |
|---|---|---|---|---|---|
| factual_question | 684 | 398 | 58% | 9 | 13 |
| keyword_query | 691 | 371 | 54% | 5 | 7 |
| paraphrase | 689 | 432 | 63% | 12 | 17 |

## Lengths

| Measure | Count | Mean | Min | p5 | Median | p95 | Max |
|---|---|---|---|---|---|---|---|
| document_chars | 194 | 3310.2 | 1477 | 1552 | 2842 | 6674 | 7682 |
| chunk_tokens | 691 | 289.9 | 70 | 141 | 315 | 348 | 350 |
| query_words | 1201 | 8.8 | 2 | 3 | 9 | 15 | 26 |

**chunk_tokens_histogram**

| Bucket | Count |
|---|---|
| 0-99 | 12 |
| 100-199 | 76 |
| 200-299 | 171 |
| 300-399 | 432 |
| 400+ | 0 |

**query_words_histogram**

| Bucket | Count |
|---|---|
| 0-2 | 4 |
| 3-5 | 317 |
| 6-9 | 360 |
| 10-14 | 433 |
| 15-19 | 84 |
| 20+ | 3 |

## Round-trip filter

| Measure | Value |
|---|---|
| rank_1_share | 0.674 |
| rank_le_3_share | 0.977 |
| rejected | 179 |
| pass_rate | 0.87 |
