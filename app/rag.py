"""Orchestrates one question: guardrails, then retrieval, then generation, then output checks."""
from openai import APIConnectionError, APIStatusError

from app.config import get_settings
from app.errors import UpstreamError
from app.generation import REFUSAL, SYSTEM_PROMPT, extract_citations, generate_answer
from app.guardrails import check_output, check_question
from app.retrieval import retrieve
from app.schemas import AskResponse
from app.vector_store import VectorStore

NO_DOCUMENTS_MSG = "No documents have been uploaded yet. Upload a PDF or DOCX first."


async def answer_question(question: str, store: VectorStore) -> AskResponse:
    q = check_question(question)
    if store.count() == 0:
        return AskResponse(answer=NO_DOCUMENTS_MSG, refused=True, citations=[], retrieved=[], retrieved_count=0)

    hits = await retrieve(store, q)
    try:
        raw = await generate_answer(q, hits)
    except (APIConnectionError, APIStatusError) as exc:  # includes timeouts and rate limits
        raise UpstreamError() from exc

    settings = get_settings()
    leak_markers = [SYSTEM_PROMPT.splitlines()[0]]
    if settings.gemini_api_key:
        leak_markers.append(settings.gemini_api_key)
    answer = check_output(raw, len(hits), leak_markers, REFUSAL)

    return AskResponse(
        answer=answer,
        refused=answer == REFUSAL,
        citations=extract_citations(answer, hits),
        retrieved=hits,
        retrieved_count=len(hits),
    )