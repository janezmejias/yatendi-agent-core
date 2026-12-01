"""Configuration, read once from the environment.

Secrets have no defaults on purpose. A signing key that silently falls back to
a value in the source code is a key anyone can forge tokens with; failing at
startup is the better behavior.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- database -----------------------------------------------------------
    database_url: str
    """Connection for the application role. Row-level security applies to it."""

    admin_database_url: str | None = None
    """Owner connection. Only migrations, the seed and key management use it."""

    app_db_password: SecretStr | None = None
    """Password the migration runner sets on the application role."""

    migrations_dir: Path = Path("migrations")
    db_pool_max_size: int = 10

    # --- identity -----------------------------------------------------------
    session_signing_key: SecretStr
    session_ttl_seconds: int = 3600

    # --- model --------------------------------------------------------------
    chat_model: Literal["anthropic", "scripted"] = "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high"] = "low"
    anthropic_max_tokens: int = 4096
    anthropic_timeout_seconds: float = 60.0
    anthropic_max_retries: int = 2

    # --- retrieval ----------------------------------------------------------
    embedder: Literal["fastembed", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker: Literal["cross-encoder", "lexical-overlap", "none"] = "cross-encoder"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    knowledge_mode: Literal["retrieval", "prompt"] = "retrieval"
    model_cache_dir: Path = Path(".models")

    # --- limits -------------------------------------------------------------
    turn_max_steps: int = Field(default=6, ge=1, le=20)
    turn_lease_seconds: int = 90
    tool_timeout_seconds: float = 10.0
    max_message_chars: int = 4000
    history_window_messages: int = 40

    # --- http ---------------------------------------------------------------
    host: str = "0.0.0.0"  # noqa: S104 - the container's port is published by compose
    port: int = 8080
    public_base_url: str = "http://localhost:8080"
    log_level: str = "INFO"
