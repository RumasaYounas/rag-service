"""Creates each shared service once per process. Routes get their dependencies from here."""
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.guardrails import SlidingWindowLimiter
from app.ingestion.pipeline import DocumentRegistry, IngestionService
from app.vector_store import VectorStore


@lru_cache
def get_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(str(Path(settings.data_dir) / "chroma"), settings.embedding_model)


@lru_cache
def get_registry() -> DocumentRegistry:
    return DocumentRegistry(Path(get_settings().data_dir) / "documents.json")


@lru_cache
def get_ingestion() -> IngestionService:
    return IngestionService(get_registry(), get_store(), get_settings())


@lru_cache
def get_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(get_settings().rate_limit_per_min)
