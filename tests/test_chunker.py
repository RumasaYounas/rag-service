"""Unit tests for chunking: size limit, page preservation, and overlap."""
from app.ingestion.chunker import chunk_pages
from app.ingestion.extract import PageText


def test_chunks_never_exceed_size_and_keep_page_number():
    text = "\n".join(f"Sentence {i} about refunds and the returns policy." for i in range(200))
    chunks = chunk_pages([PageText(page=3, text=text)], size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page == 3 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    text = "\n".join(f"Line {i:03d} with some words to fill space." for i in range(100))
    chunks = chunk_pages([PageText(page=1, text=text)], size=200, overlap=40)
    # The start of chunk n+1 should repeat some of the end of chunk n.
    tail = chunks[0].text[-40:].strip().split("\n")[-1]
    assert tail in chunks[1].text


def test_long_single_line_is_hard_wrapped():
    chunks = chunk_pages([PageText(page=None, text="x" * 1000)], size=300, overlap=0)
    assert all(len(c.text) <= 300 for c in chunks)
    assert sum(len(c.text) for c in chunks) == 1000
