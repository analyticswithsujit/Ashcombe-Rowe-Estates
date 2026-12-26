from dataclasses import replace

import pytest

from src.config import Settings, load_settings
from src.llm import ModelConfigError, get_chat_model, get_embeddings

BASE = Settings(llm_provider="gemini", llm_model="m", llm_api_key="k", llm_base_url="",
                embedding_provider="gemini", embedding_model="e", embedding_api_key="k")


@pytest.mark.parametrize("provider, class_name", [
    ("gemini", "ChatGoogleGenerativeAI"),
    ("openai", "ChatOpenAI"),
    ("groq", "ChatOpenAI"),
    ("ollama", "ChatOpenAI"),
])
def test_provider_is_chosen_from_settings(provider, class_name):
    assert type(get_chat_model(replace(BASE, llm_provider=provider))).__name__ == class_name


@pytest.mark.parametrize("change", [
    {"llm_provider": "unknown"}, {"llm_api_key": ""}, {"llm_model": ""}])
def test_bad_settings_give_a_clear_error(change):
    with pytest.raises(ModelConfigError):
        get_chat_model(replace(BASE, **change))


def test_provider_without_embeddings_is_rejected():
    with pytest.raises(ModelConfigError):
        get_embeddings(replace(BASE, embedding_provider="groq"))


def test_one_key_is_reused_for_embeddings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_API_KEY", "abc")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    assert load_settings().embedding_api_key == "abc"
