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
7. [ ] Hard negative mining
8. [ ] Train / dev / test split by document
9. [ ] Export (Sentence-Transformers, BEIR / MTEB)
10. [ ] Command-line pipeline
11. [ ] Sample dataset from Arabic Wikipedia, with statistics
12. [ ] Report
