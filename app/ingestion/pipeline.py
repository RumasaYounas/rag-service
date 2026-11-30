"""Ingestion service: validate, hash, dedupe, extract, chunk, embed, store, and delete documents."""
import hashlib
import json
import threading
import uuid
from pathlib import Path

from app.config import Settings
from app.errors import DocumentNotFoundError, DuplicateDocumentError, UnsupportedFileTypeError
from app.ingestion.chunker import chunk_pages
from app.ingestion.extract import SUPPORTED_EXTENSIONS, extract_text
from app.schemas import DocumentInfo
from app.vector_store import VectorStore


class DocumentRegistry:
    """Small JSON-backed record of uploaded documents. Good enough for one process; use a database to scale."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._docs: dict[str, DocumentInfo] = {}
        if path.exists():
            raw = json.loads(path.read_text())
            self._docs = {k: DocumentInfo(**v) for k, v in raw.items()}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps({k: v.model_dump() for k, v in self._docs.items()}, indent=2))

    def all(self) -> list[DocumentInfo]:
        return list(self._docs.values())

    def get(self, doc_id: str) -> DocumentInfo | None:
        return self._docs.get(doc_id)

    def find_by_hash(self, file_hash: str) -> DocumentInfo | None:
        return next((d for d in self._docs.values() if d.file_hash == file_hash), None)

    def add(self, info: DocumentInfo) -> None:
        with self._lock:
            self._docs[info.doc_id] = info
            self._save()

    def remove(self, doc_id: str) -> None:
        with self._lock:
            self._docs.pop(doc_id, None)
            self._save()


class IngestionService:
    def __init__(self, registry: DocumentRegistry, store: VectorStore, settings: Settings):
        self.registry = registry
        self.store = store
        self.settings = settings
        self.upload_dir = Path(settings.data_dir) / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def ingest(self, filename: str, content: bytes) -> DocumentInfo:
        name = Path(filename).name  # drop any directory parts the client sent
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(suffix or "(none)")

        # Same bytes, same hash: refuse rather than store the content twice.
        file_hash = hashlib.sha256(content).hexdigest()
        existing = self.registry.find_by_hash(file_hash)
        if existing:
            raise DuplicateDocumentError(existing.doc_id)

        doc_id = uuid.uuid4().hex[:12]
        path = self.upload_dir / f"{doc_id}{suffix}"
        path.write_bytes(content)
        try:
            pages = extract_text(path)
            chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            ids = [f"{doc_id}:{c.index}" for c in chunks]
            metas = [
                {
                    "doc_id": doc_id,
                    "file_name": name,
                    "page": c.page if c.page is not None else -1,  # Chroma metadata cannot hold None
                    "chunk_index": c.index,
                }
                for c in chunks
            ]
            await self.store.add_chunks(ids, [c.text for c in chunks], metas)
        except Exception:
            # Roll back partial work so a failed upload leaves no orphans.
            self.store.delete_document(doc_id)
            path.unlink(missing_ok=True)
            raise

        info = DocumentInfo(doc_id=doc_id, file_name=name, file_hash=file_hash, pages=len(pages), chunks=len(chunks))
        self.registry.add(info)
        return info

    def delete(self, doc_id: str) -> None:
        if self.registry.get(doc_id) is None:
            raise DocumentNotFoundError(doc_id)
        self.store.delete_document(doc_id)  # vectors go first, so deleted text can never be retrieved
        for stored in self.upload_dir.glob(f"{doc_id}.*"):
            stored.unlink(missing_ok=True)
        self.registry.remove(doc_id)
