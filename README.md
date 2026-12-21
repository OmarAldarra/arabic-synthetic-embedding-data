# Arabic Synthetic Embedding Data

A pipeline that turns any folder of Arabic documents (PDF, DOCX, TXT) into synthetic
training and evaluation data for embedding models.

Steps: extract → clean → chunk → generate queries with an LLM → filter → mine hard negatives →
split by document → export (Sentence-Transformers and BEIR / MTEB) → statistics.

## Setup (Ubuntu / WSL)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then put your OPENAI_API_KEY in .env
pytest -q
```

## Usage

Put your documents (PDF, DOCX, TXT, MD) in `data/raw/`, then:

```bash
arsynth run --to chunk                           # extract, clean, chunk; inspect outputs/run1/chunks.jsonl
arsynth generate --set generation.max_chunks=5   # try the prompts on 5 chunks first
arsynth run --from generate                      # generate for all chunks, filter, mine negatives, export, stats
```

Each step can also run alone: `arsynth <step>` or `python -m arsynth.<step>`, with
steps `dialect` (optional, see below), `extract`, `clean`, `chunk`, `generate`, `filter`, `negatives`, `export`, `stats`.
Generation is resumable: rerunning it only sends the requests that are missing.
The LLM judge (`filtering.llm_judge.enabled`) keeps its verdicts in `judge_cache.jsonl`, so a
stopped run does not ask again.
Delete `outputs/run1/queries_raw.jsonl` to generate again from scratch (e.g. after editing a prompt).

| Step | Output in `output_dir` |
|---|---|
| dialect | the files that pass, copied to `input_dir`, with `dialect_labels.tsv` (off unless `dialect_filter.enabled`) |
| extract | `documents.jsonl` |
| clean | `documents_clean.jsonl` |
| chunk | `chunks.jsonl` |
| generate | `queries_raw.jsonl` |
| filter | `queries.jsonl`, `queries_rejected.jsonl`, `filter_stats.json`, `splits.json` |
| negatives | `negatives.jsonl` |
| export | `export/train/{pairs,triplets}.jsonl`, `export/{dev,test}/pairs.jsonl`, `export/beir/{corpus,queries}.jsonl`, `export/beir/qrels/{dev,test}.tsv` |
| stats | `stats.json`, `stats.md` |

Every run also saves its settings to `config_used.yaml`.

**Rate limits.** Requests to the LLM are spaced to stay under `generation.requests_per_minute`
(default 50; set it to your server's limit, or `null` for none). Requests that still fail are
logged and left out; rerun the step to send only those.

## Sample dataset (Arabic Wikipedia)

```bash
pip install -e ".[sample]"
python scripts/download_wikipedia.py --n 240          # -> data/wikipedia/*.txt + SOURCES.tsv
arsynth run --config configs/wikipedia.yaml --to chunk
arsynth generate --config configs/wikipedia.yaml --set generation.max_chunks=5   # check the queries
arsynth run --config configs/wikipedia.yaml --from generate                      # all chunks + stats
arsynth review --config configs/wikipedia.yaml        # -> outputs/wikipedia/review_sample.csv
```

Fill in `review_sample.csv` (1 or 0 in `answerable`, `natural`, `type_ok`), then
`arsynth review --score outputs/wikipedia/review_sample.csv`. The published sample is in
`sample/wikipedia_ar/` (see its README). Wikipedia text is CC BY-SA 4.0.

To have a person review every evaluation query instead of a sample:

```bash
arsynth review --config configs/wikipedia.yaml --set review.splits=[dev,test] --set review.sample_size=null --set review.file=human_review_eval.csv
```

The scores of a sheet other than `review_sample.csv` go to `<sheet>_quality.md`. The sheet for
the published sample is `sample/wikipedia_ar/human_review_eval.csv`, with a guide for the
reviewer in `REVIEW_GUIDE_AR.md`.

Result of the published run (240 articles, generator and judge `qwen3.6-35b-a3b`):

| | |
|---|---|
| documents after cleaning | 194 |
| passages (chunks) | 691 |
| queries generated | 2,064 |
| query–passage pairs kept after filtering | **1,201** |
| **human review**, 60 dev/test queries (20 per type), passing all three criteria | **83.3%** (95% CI 72–91%; factual 85%, keyword 90%, paraphrase 75%) |
| model review (Claude), 99 queries from all splits, passing all three criteria | 84.8% (factual 97%, keyword 94%, paraphrase 64%) |

Full numbers: `sample/wikipedia_ar/stats.md`, `human_review_eval_60_quality.md` (human review)
and `quality.md` (model review). In the human review, answerable 91.7%, natural 91.7%,
type_ok 98.3%. The main problems found: questions that depend on the passage ("this dessert",
"last academic year"), and paraphrases that drift from what the passage says.

## Dialect datasets (Najdi and Hijazi)

The same pipeline, on text written by people in Najdi or Hijazi, with queries in the same dialect.

**Source.** The `ars_Arab` subset of [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
(ODC-By 1.0): Saudi web pages from Common Crawl 2013–2024, mostly forums. FineWeb2 has no
Hijazi subset. Its language classifier puts Najdi, Hijazi, other Gulf dialects and much MSA
under `ars_Arab`, so an LLM reads every page and keeps only the wanted dialect.

```bash
pip install -e ".[sample]"
python scripts/download_dialect.py               # -> data/dialect/candidates/*.txt + SOURCES.tsv
arsynth run --config configs/najdi.yaml --to chunk
arsynth run --config configs/najdi.yaml --from generate
arsynth run --config configs/hijazi.yaml         # same candidates; their labels are cached
```

1. `download_dialect.py` keeps pages of 400–5,000 characters that use at least two different
   Saudi dialect words, drops forum furniture (dates, "رد:", user titles), and samples 1% of the
   pages across the whole subset.
2. The `dialect` step asks the LLM (`prompts/dialect/classify.txt`) for each page's dialect
   (najdi, hijazi, other_gulf, other_dialect, msa, mixed, not_arabic), the share of dialect text,
   and the kind of content. A page passes if it is the wanted dialect, at least 50% dialect, and
   ordinary text (not poetry, ads, lists, broken or offensive). Labels are cached in
   `data/dialect/dialect_labels_cache.jsonl`, so the Hijazi run does not pay again.
3. The other steps run as before, with the prompts in `prompts/dialect/`: factual, keyword and
   paraphrase queries written in the passage's dialect (`generation.prompt_values`).

Pages are public forum posts: they can hold names and opinions of their authors. Keep the URL
in `SOURCES.tsv` with every file. A person who speaks the dialect must review the evaluation
queries, as for the Wikipedia sample.

Sources checked and not used: the FSI *Urban Hijazi* course (public domain, but a textbook for English
speakers, not running text), Socin and Snouck Hurgronje (public domain, but scans that need OCR and few
pages), and SADA, MADAR, SUAR (licences that forbid commercial use or changes).

## Configuration

All settings live in `configs/default.yaml`. Any value can be overridden on the
command line with `--set key.sub=value`, for example `--set generation.model=gpt-4o`.
Secrets (API keys) go in `.env`, never in the YAML or the code.

## Roadmap

1. [x] Project skeleton and configuration
2. [x] Text extraction (PDF, DOCX, TXT)
3. [x] Arabic text cleaning
4. [x] Chunking
5. [x] Prompt files and LLM query generation
6. [x] Filtering (language, length, overlap, dedup, round-trip)
7. [x] Hard negative mining
8. [x] Export by split (Sentence-Transformers, BEIR / MTEB) with leakage check
9. [x] Command-line pipeline
10. [x] Sample dataset from Arabic Wikipedia, with statistics and review sample
11. [ ] Report
