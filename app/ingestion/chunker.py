"""Splits page text into chunks of at most `size` characters with a small overlap, keeping page numbers."""
import re
from dataclasses import dataclass

from app.ingestion.extract import PageText


@dataclass
class Chunk:
    text: str
    page: int | None
    index: int  # position of the chunk within the whole document


def chunk_pages(pages: list[PageText], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split_text(page.text, size, overlap):
            chunks.append(Chunk(text=piece, page=page.page, index=len(chunks)))
    return chunks


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack lines into chunks. Each new chunk starts with the last `overlap` characters of the previous one."""
    units = [u.strip() for u in re.split(r"\n+", text) if u.strip()]
    chunks: list[str] = []
    current = ""
    for unit in units:
        for piece in _hard_wrap(unit, size):
            if not current:
                current = piece
                continue
            if len(current) + 1 + len(piece) <= size:
                current = f"{current}\n{piece}"
                continue
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            candidate = f"{tail}\n{piece}" if tail else piece
            current = candidate if len(candidate) <= size else piece  # never exceed size
    if current:
        chunks.append(current)
    return chunks


def _hard_wrap(text: str, size: int) -> list[str]:
    """Cut a single over-long line into pieces no longer than `size`."""
    return [text[i:i + size] for i in range(0, len(text), size)]
