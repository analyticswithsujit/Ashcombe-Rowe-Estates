"""All settings in one place. Secrets come only from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str = field(repr=False)  # repr=False: never printed in logs
    llm_base_url: str
    embedding_provider: str
    embedding_model: str
    embedding_api_key: str = field(repr=False)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def load_settings() -> Settings:
    """Read .env (if present) and return the settings.

    Real environment variables win over values in .env.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    llm_provider = _env("LLM_PROVIDER", "gemini").lower()
    llm_api_key = _env("LLM_API_KEY")
    embedding_provider = _env("EMBEDDING_PROVIDER", "gemini").lower()
    embedding_api_key = _env("EMBEDDING_API_KEY")
    if not embedding_api_key and embedding_provider == llm_provider:
        embedding_api_key = llm_api_key          # one key is enough for both
    return Settings(
        llm_provider=llm_provider,
        llm_model=_env("LLM_MODEL"),
        llm_api_key=llm_api_key,
        llm_base_url=_env("LLM_BASE_URL"),
        embedding_provider=embedding_provider,
        embedding_model=_env("EMBEDDING_MODEL"),
        embedding_api_key=embedding_api_key,
    )
