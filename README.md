# Arabic Synthetic Embedding Data

A pipeline that turns any folder of Arabic documents (PDF, DOCX, TXT) into synthetic
training and evaluation data for embedding models.

> Work in progress. Built step by step; see the roadmap below.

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
arsynth run --from generate                      # generate for all chunks, filter, mine negatives, export
```

Each step can also run alone: `arsynth <step>` or `python -m arsynth.<step>`, with
steps `extract`, `clean`, `chunk`, `generate`, `filter`, `negatives`, `export`.
Generation is resumable: rerunning it only sends the requests that are missing.
Delete `outputs/run1/queries_raw.jsonl` to generate again from scratch (e.g. after editing a prompt).

| Step | Output in `output_dir` |
|---|---|
| extract | `documents.jsonl` |
| clean | `documents_clean.jsonl` |
| chunk | `chunks.jsonl` |
| generate | `queries_raw.jsonl` |
| filter | `queries.jsonl`, `queries_rejected.jsonl`, `filter_stats.json`, `splits.json` |
| negatives | `negatives.jsonl` |
| export | `export/train/{pairs,triplets}.jsonl`, `export/{dev,test}/pairs.jsonl`, `export/beir/{corpus,queries}.jsonl`, `export/beir/qrels/{dev,test}.tsv` |

Every run also saves its settings to `config_used.yaml`.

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
10. [ ] Sample dataset from Arabic Wikipedia, with statistics and review sample
11. [ ] Report
