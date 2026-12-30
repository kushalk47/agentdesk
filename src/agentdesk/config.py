"""Settings from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "fake"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    vector_store: str = "memory"
    database_url: str = "postgresql://agentdesk:agentdesk@localhost:5432/agentdesk"
    docs_dir: str = "docs/sample_policies"
    max_tool_rounds: int = 3

    @classmethod
    def from_env(cls) -> Settings:
        e = os.environ.get
        return cls(
            llm_provider=e("LLM_PROVIDER", "fake"),
            gemini_api_key=e("GEMINI_API_KEY", ""),
            gemini_model=e("GEMINI_MODEL", "gemini-2.0-flash"),
            openai_api_key=e("OPENAI_API_KEY", ""),
            openai_base_url=e("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_model=e("OPENAI_MODEL", "gpt-4o-mini"),
            vector_store=e("VECTOR_STORE", "memory"),
            database_url=e("DATABASE_URL", cls.database_url),
            docs_dir=e("DOCS_DIR", "docs/sample_policies"),
            max_tool_rounds=int(e("MAX_TOOL_ROUNDS", "3")),
        )
