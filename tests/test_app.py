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


def click(app, key):
    app.button(key=key).click().run()
    assert not app.exception


def test_quick_reply_buttons_walk_the_flow_and_show_cards(app):
    say(app, "Hi", "Asha")
    for key in ("quick_I want to buy", "quick_no", "quick_new build"):
        click(app, key)
    say(app, "2m", "GU5 7AQ")
    assert len(app.session_state["history"][-1][3]) == 5      # five property cards
    assert any("£1,070,000" in m.value for m in app.markdown)


def test_common_question_button_keeps_the_current_step(app):
    say(app, "Hi", "Asha")
    click(app, "faq_When was the company founded?")
    reply = app.session_state["history"][-1][1]
    assert "2004" in reply and "buy or sell" in reply


def test_side_panel_masks_contact_details(app):
    say(app, "Hi", "Asha", "sell", "GU1 3YD", "07700 900123", "asha@example.com")
    shown = " ".join(t.value for t in app.sidebar.text)
    assert "Name: Asha" in shown and "••••• 0123" in shown and "a•••@example.com" in shown
    assert "07700 900123" not in shown and "asha@example.com" not in shown
