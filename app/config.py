"""Application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Spec2Quote"
    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"
    # Optional bearer token. Empty = auth disabled (local dev / CI); set it in any
    # shared or internet-facing deployment to protect quotation & ingest endpoints.
    api_token: str = ""

    # Database
    database_url: str = "sqlite:///./data/spec2quote.db"

    # Retrieval & Models
    retrieval_mode: Literal["bm25", "faiss", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    embedding_backend: Literal["bge", "hash"] = "bge"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    reranker_backend: Literal["bge", "lexical"] = "bge"
    reranker_model: str = "BAAI/bge-reranker-base"
    hf_endpoint: str = "https://hf-mirror.com"
    index_dir: Path = Path("./data/index")
    spec_dir: Path = Path("./data/specs")
    # Images with |skew| above this threshold are rejected (external component).
    image_max_skew_deg: float = 1.0

    # LLM & Agent
    llm_mode: Literal["mock", "openai"] = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3
    circuit_breaker_threshold: int = 5
    circuit_breaker_reset_seconds: float = 30.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
