"""Embedding model and vector index. Chroma keeps vectors, text and metadata on local disk.

Embeddings are L2-normalised, so Chroma's cosine distance equals 1 - cosine similarity.
"""
import asyncio
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "chunks"


class VectorStore:
    def __init__(self, persist_path: str, embedding_model: str):
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_path)
        self._col = self._client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        self._model_name = embedding_model
        self._model: SentenceTransformer | None = None  # loaded lazily; first use downloads the model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        # Encoding is CPU-bound, so run it in a worker thread to keep the event loop free.
        return await asyncio.to_thread(self._encode, texts)

    async def add_chunks(self, ids: list[str], texts: list[str], metadatas: list[dict[str, Any]]) -> None:
        if not texts:
            return
        vectors = await self.embed(texts)
        self._col.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)

    async def query(self, text: str, k: int) -> list[tuple[str, str, dict[str, Any], float]]:
        """Return (chunk_id, text, metadata, similarity) for the k nearest chunks, best first."""
        total = self.count()
        if total == 0:
            return []
        qvec = (await self.embed([text]))[0]
        res = self._col.query(
            query_embeddings=[qvec],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        rows = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            rows.append((cid, doc, meta, 1.0 - float(dist)))
        return rows

    def delete_document(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._col.count()
