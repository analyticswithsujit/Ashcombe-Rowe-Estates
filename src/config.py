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
    return Settings(
        llm_provider=_env("LLM_PROVIDER", "gemini").lower(),
        llm_model=_env("LLM_MODEL"),
        llm_api_key=_env("LLM_API_KEY"),
        llm_base_url=_env("LLM_BASE_URL"),
        embedding_provider=_env("EMBEDDING_PROVIDER", "gemini").lower(),
        embedding_model=_env("EMBEDDING_MODEL"),
        embedding_api_key=_env("EMBEDDING_API_KEY"),
    )
