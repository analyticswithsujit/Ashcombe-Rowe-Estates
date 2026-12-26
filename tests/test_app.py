"""The web page works end to end, with no key and no network."""

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT


@pytest.fixture
def app(monkeypatch):
    # An empty value wins over .env, so the test never calls a real model
    for name in ("LLM_MODEL", "EMBEDDING_MODEL"):
        monkeypatch.setenv(name, "")
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()


def say(app, *messages):
    for message in messages:
        app.chat_input[0].set_value(message).run()
    assert not app.exception
    return app.session_state["history"][-1][1]


def test_greets_and_asks_name(app):
    assert app.session_state["history"][0][1] == "How may I help you?"
    assert say(app, "Hi") == "Can I get your name?"


def test_ended_chat_blocks_input_and_can_restart(app):
    reply = say(app, "Hi", "Asha", "buy", "no", "new build", "500k")
    assert "under £1 million" in reply and app.chat_input[0].disabled
    app.button[0].click().run()
    assert len(app.session_state["history"]) == 1 and not app.chat_input[0].disabled
