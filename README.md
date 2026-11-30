# Production RAG Service

Upload your own PDF and DOCX documents, ask questions in plain language, and get answers with citations to the retrieved chunks. The service refuses when the documents do not contain the answer.

See `DESIGN.md` for the decisions and `EVAL.md` for the measured results.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then set ANTHROPIC_API_KEY
```

## Run the service

```bash
uvicorn app.main:app --reload
```

- Frontend: http://127.0.0.1:8000
- Swagger / OpenAPI docs: http://127.0.0.1:8000/docs

## Tests

```bash
pytest -m "not integration"        # unit and API tests, no model or API key needed
pytest                             # also runs end-to-end tests (downloads the embedding model)
```

## Evaluation

Put your corpus (PDF and DOCX files) in `evals/corpus/` and copy `evals/golden_set.example.json` to `evals/golden_set.json`, then fill it with at least 25 questions.

```bash
python -m evals.run_eval --corpus evals/corpus --tag baseline --judge
python -m evals.run_eval --corpus evals/corpus --tag chunk400 --chunk-size 400 --chunk-overlap 60 --judge
```

Each run writes `evals/results/<tag>.json`. Compare the summaries and record the winner in `EVAL.md`.

## Configuration

All settings live in `app/config.py` and are read from environment variables or `.env`. Secrets are never hard-coded. See `.env.example` for the list.

## Project layout

```
app/
  config.py          settings and constants
  errors.py          exception types, each mapped to an HTTP status
  schemas.py         Pydantic request and response models
  ingestion/         extract.py (PDF/DOCX), chunker.py, pipeline.py (validate, dedupe, store, delete)
  vector_store.py    embedding model and Chroma index
  retrieval.py       query embedding, search, threshold
  generation.py      prompt building, LLM call, citation parsing
  guardrails.py      input, upload and output checks, rate limiter
  rag.py             one question end to end
  container.py       shared service instances
  main.py            API routes only
frontend/            HTML, CSS and vanilla JS
evals/               golden set, evaluation script, saved results
tests/               pytest unit, API and integration tests
notebooks/           pipeline notebooks (extraction, chunking, embedding, retrieval, answering)
```

## Known limitations

- DOCX files have no page numbers, so citations for them point to the whole document.
- Scanned PDFs are rejected because there is no OCR step.
- The rate limiter and document registry are in-memory or JSON files, so they work for one process only.
