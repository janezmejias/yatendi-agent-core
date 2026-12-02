"""Configuration, read once from the environment.

Secrets have no defaults on purpose. A signing key that silently falls back to
a value in the source code is a key anyone can forge tokens with; failing at
startup is the better behavior.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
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
    session_signing_key: SecretStr = Field(min_length=32)
    session_ttl_seconds: int = 3600

    # --- model --------------------------------------------------------------
    chat_model: Literal["auto", "anthropic", "scripted"] = "auto"
    """`auto` uses the Anthropic API when a key is set, and otherwise the
    scripted stand-in, so the service runs end to end without one."""

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high"] | None = None
    """How much the model thinks before answering. Unset leaves the model's default."""

    anthropic_max_tokens: int = 16000
    """A cap on one model call, reasoning included. Only what is used is billed."""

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
    turn_deadline_seconds: float = 75.0
    tool_timeout_seconds: float = 10.0
    tool_calls_per_minute: int = Field(default=120, ge=1)
    """Per caller (an API key, a signed-in customer), across chat, MCP and A2A."""

    history_window_turns: int = Field(default=20, ge=1)

    # --- http ---------------------------------------------------------------
    host: str = "0.0.0.0"  # noqa: S104 - the container's port is published by compose
    port: int = 8080
    public_base_url: str = "http://localhost:8080"
    mcp_allowed_origins: frozenset[str] = frozenset()
    """Browser origins that may call the MCP endpoint, as a JSON list. Callers
    that are not browsers send no Origin header and are not affected."""

    log_level: str = "INFO"

    @field_validator("anthropic_api_key", "anthropic_effort", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Compose passes unset variables as empty strings."""
        return None if value == "" else value

    @model_validator(mode="after")
    def _consistent(self) -> Settings:
        if self.chat_model == "anthropic" and self.anthropic_api_key is None:
            raise ValueError("CHAT_MODEL=anthropic needs ANTHROPIC_API_KEY")
        if self.turn_deadline_seconds >= self.turn_lease_seconds:
            # A turn must give up before its lease does, or two could overlap.
            raise ValueError("TURN_DEADLINE_SECONDS must be shorter than TURN_LEASE_SECONDS")
        return self
