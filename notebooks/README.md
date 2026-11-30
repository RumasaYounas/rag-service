# Notebooks

Required by the brief. Create one notebook per pipeline stage and run each cell so the outputs are saved:

1. `01_extraction.ipynb`: extract text from each corpus file; check tables, headers and a scanned or empty file.
2. `02_chunking.ipynb`: compare chunk sizes; show chunk length and overlap.
3. `03_embedding_retrieval.ipynb`: embed chunks, query them, print scores.
4. `04_answering.ipynb`: build the prompt and call the LLM with a few questions.
5. `05_api_tests.ipynb`: call the running API with `requests` or `httpx` and show status codes.

Commit the notebooks with their outputs. Do not commit `.env`.
