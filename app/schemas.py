"""Pydantic request and response models shared by the API and the services."""
from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    file_name: str
    file_hash: str
    pages: int
    chunks: int


class ChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    file_name: str
    page: int | None
    chunk_index: int
    score: float = Field(description="Cosine similarity between query and chunk, higher is closer")
    text: str


class Citation(BaseModel):
    ref: int = Field(description="The [n] marker used in the answer text")
    doc_id: str
    file_name: str
    page: int | None
    chunk_index: int


class AskRequest(BaseModel):
    question: str = Field(description="Plain-language question about the uploaded documents", examples=["What is the refund window?"])


class AskResponse(BaseModel):
    answer: str
    refused: bool = Field(description="True when the documents do not contain the answer")
    citations: list[Citation]
    retrieved: list[ChunkHit] = Field(description="Every chunk above the similarity threshold, with its score")
    retrieved_count: int
