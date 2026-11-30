"""End-to-end tests. They download the embedding model on first run. Skip with: pytest -m "not integration"."""
import io

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

client = TestClient(app)
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def make_docx(text: str) -> bytes:
    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


@pytest.mark.integration
def test_upload_duplicate_ask_and_delete_flow():
    content = make_docx("The refund window is 30 days from delivery.")

    created = client.post("/documents", files={"file": ("policy.docx", content, DOCX_TYPE)})
    assert created.status_code == 201
    doc_id = created.json()["doc_id"]

    duplicate = client.post("/documents", files={"file": ("policy.docx", content, DOCX_TYPE)})
    assert duplicate.status_code == 409
    assert duplicate.json()["existing_doc_id"] == doc_id

    if get_settings().anthropic_api_key:  # the answer step needs the LLM key
        ask = client.post("/ask", json={"question": "How long is the refund window?"}).json()
        assert ask["retrieved_count"] >= 1
        assert all(c["ref"] >= 1 for c in ask["citations"])

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
