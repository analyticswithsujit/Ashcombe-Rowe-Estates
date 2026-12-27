"""The HTTP API, with no key and no network."""

import pytest
from fastapi.testclient import TestClient

from api import create_app
from src.chat import ChatBot
from src.data_loader import load_faqs, load_properties, load_seller_postcodes
from src.graph import Deps
from src.rag import FaqIndex


@pytest.fixture
def client(tmp_path):
    deps = Deps(load_properties(), load_seller_postcodes(), FaqIndex(load_faqs()),
                leads_path=tmp_path / "leads.jsonl")
    with TestClient(create_app(ChatBot(deps, trace_path=tmp_path / "traces.jsonl"))) as client:
        yield client


def test_a_conversation_over_http(client, tmp_path):
    session = client.post("/session").json()
    assert session["greeting"] == "How may I help you?"
    body = client.post("/chat", json={"session_id": session["session_id"], "message": "Hi"}).json()
    assert body["reply"] == "Can I get your name?" and body["step"] == "name" and not body["ended"]
    trace = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert '"step": "name"' in trace and "Hi" not in trace      # no visitor text


def test_unknown_session_and_huge_message_are_refused(client):
    assert client.post("/chat", json={"session_id": "made-up", "message": "Hi"}).status_code == 404
    session = client.post("/session").json()["session_id"]
    too_long = {"session_id": session, "message": "a" * 2001}
    assert client.post("/chat", json=too_long).status_code == 422
    assert client.get("/health").json() == {"status": "ok"}
