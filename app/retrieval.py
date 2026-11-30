"""Retrieval: embed the question, search the index, and keep chunks above the similarity threshold."""
from app.config import get_settings
from app.schemas import ChunkHit
from app.vector_store import VectorStore


async def retrieve(
    store: VectorStore,
    question: str,
    k: int | None = None,
    threshold: float | None = None,
) -> list[ChunkHit]:
    """Return up to k chunks whose similarity is at least `threshold`, best first.

    Evaluation passes threshold=-1.0 to see every top-k result, including weak ones.
    """
    settings = get_settings()
    k = k or settings.top_k
    threshold = settings.similarity_threshold if threshold is None else threshold

    rows = await store.query(question, k)
    hits: list[ChunkHit] = []
    for chunk_id, text, meta, score in rows:
        if score < threshold:
            continue
        hits.append(
            ChunkHit(
                chunk_id=chunk_id,
                doc_id=meta["doc_id"],
                file_name=meta["file_name"],
                page=meta["page"] if meta["page"] >= 0 else None,
                chunk_index=meta["chunk_index"],
                score=round(score, 4),
                text=text,
            )
        )
    return hits
