"""Shared test helpers. No test calls a real model or needs a key."""

import hashlib

import pytest
from langchain_core.embeddings import Embeddings

from src.data_loader import load_faqs


class FakeEmbeddings(Embeddings):
    """Turns words into a small vector. Good enough to test the plumbing."""

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 64
        for word in text.lower().split():
            vector[hashlib.md5(word.encode()).digest()[0] % 64] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(scope="session")
def faqs():
    return load_faqs()


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()
