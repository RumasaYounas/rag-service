"""Application exceptions. Each one carries the HTTP status code the API returns."""


class AppError(Exception):
    """Base class. main.py turns it into a JSON response with this status code."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class GuardrailError(AppError):
    """A question or upload was rejected by a guardrail."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message, status_code)


class DocumentNotFoundError(AppError):
    def __init__(self, doc_id: str):
        super().__init__(f"Document '{doc_id}' does not exist.", 404)


class UnsupportedFileTypeError(AppError):
    def __init__(self, extension: str):
        super().__init__(f"File type '{extension}' is not supported. Upload a PDF or DOCX.", 415)


class InvalidDocumentError(AppError):
    """File parsed badly, is corrupt, or contains no extractable text."""

    def __init__(self, message: str):
        super().__init__(message, 400)


class DuplicateDocumentError(AppError):
    def __init__(self, existing_doc_id: str):
        super().__init__("This file has already been uploaded.", 409)
        self.existing_doc_id = existing_doc_id


class UpstreamError(AppError):
    """The LLM or embedding provider is down, timing out, or rate limiting us."""

    def __init__(self, message: str = "The AI service is unavailable right now. Please try again shortly."):
        super().__init__(message, 503)
