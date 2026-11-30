"""Settings and constants. Secrets and tunable values come from environment variables or a .env file."""
from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Secrets (never hard-code these)
    llm_provider: str = "gemini"
   
    gemini_api_key: str = ""
    # Models
    llm_model: str = "gemini-2.0-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Storage locations
    data_dir: str = "./data"

    # Chunking, measured in characters
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.25

    # Limits and external-call policy
    max_upload_mb: int = 20
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    rate_limit_per_min: int = 30

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
