"""FastAPI entry point. Routes only: they validate, call a service, and return. No business logic here."""
from pathlib import Path

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.container import get_ingestion, get_limiter, get_store
from app.errors import AppError, DuplicateDocumentError, GuardrailError
from app.guardrails import check_upload
from app.rag import answer_question
from app.schemas import AskRequest, AskResponse, DocumentInfo

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="Production RAG Service",
    version="1.0.0",
    description="Upload PDF or DOCX documents and ask questions. Answers cite the retrieved chunks, or refuse when the documents do not contain the answer.",
)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    body: dict = {"detail": exc.message}
    if isinstance(exc, DuplicateDocumentError):
        body["existing_doc_id"] = exc.existing_doc_id
    return JSONResponse(status_code=exc.status_code, content=body)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.post(
    "/documents",
    status_code=201,
    response_model=DocumentInfo,
    tags=["documents"],
    summary="Upload a PDF or DOCX",
    responses={
        400: {"description": "Empty file, corrupt file, or no extractable text"},
        409: {"description": "Duplicate of an existing document"},
        413: {"description": "File larger than the limit"},
        415: {"description": "Unsupported file type"},
    },
)
async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
    content = await file.read()
    check_upload(len(content))
    return await get_ingestion().ingest(file.filename or "upload", content)


@app.get("/documents", response_model=list[DocumentInfo], tags=["documents"], summary="List uploaded documents")
def list_documents() -> list[DocumentInfo]:
    return get_ingestion().registry.all()


@app.delete(
    "/documents/{doc_id}",
    status_code=204,
    tags=["documents"],
    summary="Delete a document and all its vectors",
    responses={404: {"description": "Document does not exist"}},
)
def delete_document(doc_id: str) -> Response:
    get_ingestion().delete(doc_id)
    return Response(status_code=204)


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["qa"],
    summary="Ask a question about the uploaded documents",
    responses={
        422: {"description": "Empty, too long, or injection-like question"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "LLM or embedding service unavailable"},
    },
)
async def ask(body: AskRequest, request: Request) -> AskResponse:
    client_id = request.client.host if request.client else "anonymous"
    if not get_limiter().allow(client_id):
        raise GuardrailError("Rate limit exceeded. Try again in a minute.", 429)
    return await answer_question(body.question, get_store())
