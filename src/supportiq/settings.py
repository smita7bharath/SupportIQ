from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "SupportIQ"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    request_timeout_seconds: float = 20.0
    max_request_bytes: int = 10_000

    kb_path: Path = Path("data/sample_kb")
    index_dir: Path = Path("data/index")
    chunk_size: int = 500
    chunk_overlap: int = 80

    retrieval_top_k: int = 5
    bm25_candidates: int = 12
    vector_candidates: int = 12
    rerank_top_n: int = 8
    enable_reranker: bool = True

    similarity_threshold: float = 0.25
    confidence_threshold: float = 0.45
    faithfulness_threshold: float = 0.60

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_embed_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    supportiq_fast_embeddings: bool = False

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b-instruct-q4_K_M"

    redis_url: str | None = None
    cache_ttl_seconds: int = 1800


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
