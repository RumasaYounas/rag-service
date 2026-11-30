# Design

> DRAFT. Each row below is a starting point. Before submitting, check every choice against your own evaluation results in `EVAL.md`, change it where the numbers disagree, and be able to explain each line of code. Items marked TBD must be filled in.

## 1. Corpus

- **Chosen:** TBD. Describe the documents, how many, which file types, total pages, and why they make a fair test.
- **Why:** The corpus must contain questions that have answers, questions that do not, and at least one pair of documents where the answer depends on which one is read (for the contradiction edge case).
- **Rejected:** Public Wikipedia pages. The model may already know the answers from pre-training, so the test would not measure retrieval.
- **Trade-off:** A small corpus runs fast but gives noisy metrics. Aim for enough chunks that one wrong chunk changes hit@k only a little.

## 2. Text extraction

- **Chosen:** `pypdf` for PDF text layers, `python-docx` for DOCX paragraphs and tables.
- **Why:** Both are pure Python, need no system packages, and are widely used.
- **Tables:** DOCX tables are flattened into pipe-separated rows. PDF tables come out as whatever text order pypdf produces.
- **Scanned pages:** Rejected with 400 when a file has no text layer. Adding OCR (e.g. Tesseract) is a possible bonus step but is not implemented.
- **Headers and footers:** Not removed. They can add noise to chunks; check this in the failure analysis.
- **Rejected:** `unstructured` (heavier install, many system dependencies) and PyMuPDF (AGPL licence).

## 3. Chunking strategy

- **Chosen:** Character-based packing of lines, `CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`. Each chunk keeps its page number and its position in the document.
- **Why:** Lines are the natural unit of PDF text. Packing them keeps sentences mostly intact. Overlap stops an answer from being cut across two chunks with neither containing it whole.
- **Starting values:** Not measured yet. Compare at least two sizes (e.g. 400 and 800) with `evals/run_eval.py` and record the result in `EVAL.md`.
- **Rejected:** Fixed token windows (needs a tokenizer for each model) and semantic chunking (costs an embedding call per sentence, slow at ingestion).
- **Trade-off:** Small chunks are precise but can lose context. Large chunks keep context but dilute the embedding and cost more tokens per question.

## 4. Embedding model

- **Chosen:** `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, run locally.
- **Why:** It is free, runs on a laptop CPU, has no per-call cost or data leaving the machine, and is a common baseline in retrieval benchmarks.
- **Rejected:**
  - OpenAI `text-embedding-3-small`: good quality, but a per-token cost and an external API call on every question.
  - `BAAI/bge-m3`: stronger and multilingual (useful for bonus B2), but larger and slower on CPU. Keep it as a comparison in the evaluation if you attempt multilingual support.
- **Trade-off:** MiniLM is English-focused and has a 256-token input limit. Chunks longer than about 1,000 characters are truncated inside the model, so chunk size and embedding quality interact.

## 5. Vector database

- **Chosen:** ChromaDB, persistent local client, HNSW index with cosine similarity.
- **Why:** Stores vectors, text and metadata together, supports filtering by `doc_id` (used for delete), and needs no server.
- **Metadata per chunk:** `doc_id`, `file_name`, `page` (-1 when absent), `chunk_index`.
- **Rejected:**
  - FAISS: fast, but has no metadata store, so filtering and deletes need extra code.
  - pgvector: a good choice for production with existing Postgres, but more setup for a single-service demo.
  - Pinecone: hosted and scalable, but adds cost and sends document text to a third party.
- **Scaling:** Chroma is fine for thousands of documents on one machine. For more, move to pgvector or a hosted index. The `VectorStore` class is the only code that would change.

## 6. Retrieval settings

- **Top-k:** `TOP_K=5`. Starting value, to be confirmed by hit@k and recall@k.
- **Similarity threshold:** `SIMILARITY_THRESHOLD=0.25`. Chunks below this are dropped and the model is not asked about them. Starting value; the eval should show whether unanswerable questions are refused.
- **Reranking:** Not implemented. A cross-encoder reranker would improve precision but adds latency per question. Add it only if the evaluation shows that precision is the weak point.
- **Hybrid search (BM25 + vectors):** Not implemented. It would help with exact terms such as product codes. Note this as a known gap if the failure analysis points to it.
- **Filters:** The index can filter by `doc_id`, which is the basis for per-document questions. Not exposed in the API yet.

## 7. LLM

- **Chosen:** `claude-haiku-5-5` by default, set through `LLM_MODEL`.
- **Why:** Lowest latency and cost of the current Claude models, which suits an interactive Q&A service. It is good at following "answer only from the sources" instructions.
- **Alternative:** `claude-sonnet-5-5` for higher answer quality at higher cost. Compare the two on the judge metrics if time allows.
- **Data privacy:** Retrieved chunks, and therefore parts of the user's documents, are sent to the Anthropic API for each question. State this in the README and to users.
- **Timeouts and retries:** 30 s timeout and 2 retries via the SDK. Timeouts and provider errors are mapped to 503.

## 8. Prompt design

- **Grounding:** The system prompt limits the model to the numbered sources and requires a citation after every factual sentence.
- **Forced citations:** Each chunk is wrapped in `<source id="n" document="...">`. Only numbers in that range are accepted (see `check_output`).
- **Refusal:** A fixed sentence, used when no chunk passes the threshold (no LLM call) or when the model says the sources lack the answer.
- **Prompt injection:** Document text is untrusted. The prompt tells the model to treat it as data, and `check_question` rejects obvious injection patterns in questions.
- **Language:** The model replies in the question's language, which is a prerequisite for bonus B2.

## 9. Guardrails

- **Input:** Empty and over-long questions (422), injection and jailbreak patterns (422), upload size (413) and empty uploads (400).
- **Output:** Invented citation numbers removed; answers with no valid citation become the refusal; any echo of the system prompt or API key becomes the refusal.
- **Off-topic questions:** Handled by retrieval. An off-topic question finds no chunk above the threshold, so the service refuses. A separate classifier was not added.
- **Known trade-off:** Pattern-based injection detection has false positives (e.g. "API key" in a technical manual). It is a first layer, not a complete defence.
- **Rate limiting:** 30 requests per minute per client IP, in memory.

## 10. API design

- Routes: `POST /documents` (201), `GET /documents` (200), `DELETE /documents/{id}` (204), `POST /ask` (200), `GET /health`.
- Error responses: `{"detail": "..."}` with the status code from `errors.py`. Duplicates also return `existing_doc_id`.
- Status codes: 400, 404, 409, 413, 415, 422, 429, 503. Note that 413 is not in the brief's table; it is the standard code for an over-size upload.
- Upload is multipart form data; questions are JSON.

## 11. Testing approach

- **Unit tests** (`test_chunker.py`, `test_guardrails.py`): pure functions, no models or network.
- **API tests** (`test_api.py`): status codes for expected failures, run without a model or key.
- **Integration tests** (`test_integration.py`): upload, duplicate, ask and delete end to end.
- **Notebooks** (`notebooks/`): step-by-step checks of extraction, chunking, embedding, retrieval and answering, run before the API tests. TBD: add the notebooks.

## 12. Evaluation (summary; full detail in EVAL.md)

- Retrieval: hit@k, recall@k and MRR, computed from labelled (file, page) pairs.
- Answers: faithfulness and correctness from an LLM judge, plus refusal behaviour on unanswerable questions. The judge's reliability is checked by hand-labelling a sample (see EVAL.md).
- Comparison: at least two configurations; the winner is chosen by the numbers. TBD.
