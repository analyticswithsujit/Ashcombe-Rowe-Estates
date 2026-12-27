"""Build the chat model and the embedding model from the settings.

Changing provider means editing .env only. No other file knows which one is used.
"""

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel

from src.config import Settings

# These providers all accept OpenAI-style requests, at different addresses
OPENAI_COMPATIBLE = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "ollama": "http://localhost:11434/v1",
}
EMBEDDING_CAPABLE = {"openai", "openrouter", "mistral", "ollama"}

LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TIMEOUT_SECONDS = 30
MAX_RETRIES = 2          # the client waits and retries on rate limits (429) and 5xx


class ModelConfigError(Exception):
    """The .env settings are missing or not supported."""


def _require(value: str, name: str) -> str:
    if not value:
        raise ModelConfigError(f"{name} is not set. Add it to your .env file.")
    return value


def _key(value: str, provider: str, name: str) -> str:
    # A local Ollama server needs no real key
    return value or ("ollama" if provider == "ollama" else _require(value, name))


def get_chat_model(settings: Settings):
    provider = settings.llm_provider
    model = _require(settings.llm_model, "LLM_MODEL")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            api_key=_require(settings.llm_api_key, "LLM_API_KEY"),
            timeout=TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )

    if provider in OPENAI_COMPATIBLE:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=_key(settings.llm_api_key, provider, "LLM_API_KEY"),
            base_url=settings.llm_base_url or OPENAI_COMPATIBLE[provider],
            timeout=TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )

    raise ModelConfigError(f"Unsupported LLM_PROVIDER: {provider!r}")


class LocalEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 on this computer, using the copy built into Chroma.

    No key and no large extra install. The model downloads once, on first use.
    """

    model = LOCAL_EMBEDDING_MODEL    # part of the vector collection's name

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._embed = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vector] for vector in self._embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings(settings: Settings):
    provider = settings.embedding_provider
    if provider == "local":
        if settings.embedding_model not in ("", LOCAL_EMBEDDING_MODEL):
            raise ModelConfigError(
                f"With EMBEDDING_PROVIDER=local, EMBEDDING_MODEL must be {LOCAL_EMBEDDING_MODEL}.")
        return LocalEmbeddings()

    model = _require(settings.embedding_model, "EMBEDDING_MODEL")

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model,
            api_key=_require(settings.embedding_api_key, "EMBEDDING_API_KEY"),
        )

    if provider in EMBEDDING_CAPABLE:
        from langchain_openai import OpenAIEmbeddings

        same_server = provider == settings.llm_provider and settings.llm_base_url
        return OpenAIEmbeddings(
            model=model,
            api_key=_key(settings.embedding_api_key, provider, "EMBEDDING_API_KEY"),
            base_url=settings.llm_base_url if same_server else OPENAI_COMPATIBLE[provider],
            # Only OpenAI itself accepts pre-split tokens
            check_embedding_ctx_length=provider == "openai",
        )

    raise ModelConfigError(f"Unsupported EMBEDDING_PROVIDER: {provider!r}")


def structured(chat_model, schema: type[BaseModel], provider: str):
    """A model that must reply in the shape of `schema`."""
    if provider in OPENAI_COMPATIBLE:
        # Tool calling is supported more widely than OpenAI's JSON-schema mode
        return chat_model.with_structured_output(schema, method="function_calling")
    return chat_model.with_structured_output(schema)
