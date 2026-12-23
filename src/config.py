"""Centralized configuration for DocuBench AI using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "DocuBench AI"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Security & Access Control
    auth_enabled: bool = True
    api_keys: str = "docubench-dev-key,docubench-admin-key"
    max_upload_size_mb: int = 25

    # LLM Gateway (LiteLLM)
    primary_llm_model: str = "gemini/gemini-2.5-flash"
    fallback_llm_model: str = "openai/gpt-4o-mini"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    allow_offline_llm_fallback: bool = True
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 2

    # Embeddings & Reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    allow_offline_model_fallback: bool = True
    tesseract_cmd: str = ""

    # Chunking & Retrieval Defaults
    chunk_size: int = 500
    chunk_overlap: int = 75
    retrieval_top_k: int = 5
    rrf_k: int = 60

    # Storage paths
    database_url: str = "sqlite:///./data/docubench.db"
    chroma_persist_dir: Path = Field(default=Path("./data/chroma_db"))
    upload_dir: Path = Field(default=Path("./data/uploads"))
    data_dir: Path = Field(default=Path("./data"))

    # Frontend
    backend_url: str = "http://localhost:8000"
    backend_api_key: str = "docubench-dev-key"

    # Optional Monitoring
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def api_key_list(self) -> List[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
