"""Text extraction for PDF and DOCX. Keeps page numbers when the format has them."""
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.errors import InvalidDocumentError, UnsupportedFileTypeError

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@dataclass
class PageText:
    page: int | None  # None for formats without pages (DOCX)
    text: str


def extract_text(path: Path) -> list[PageText]:
    """Return the non-empty text units of a file. Raises InvalidDocumentError if nothing usable is found."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(suffix or "(none)")
    try:
        pages = _extract_pdf(path) if suffix == ".pdf" else _extract_docx(path)
    except Exception as exc:  # corrupt or encrypted files raise many library-specific errors
        raise InvalidDocumentError(f"Could not read '{path.name}'. The file may be corrupt.") from exc

    pages = [p for p in pages if p.text.strip()]
    if not pages:
        # Usually a scanned PDF: pypdf reads text layers only, and this service does no OCR.
        raise InvalidDocumentError(f"'{path.name}' has no extractable text. Scanned PDFs need OCR, which this service does not do.")
    return pages


def _extract_pdf(path: Path) -> list[PageText]:
    reader = PdfReader(str(path))
    return [PageText(page=i, text=page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def _extract_docx(path: Path) -> list[PageText]:
    doc = DocxDocument(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:  # flatten tables into pipe-separated rows so their content is searchable
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [PageText(page=None, text="\n".join(parts))]
