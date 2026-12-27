"""Problems found in the audit, each with a test so it stays fixed."""

import pytest

from src import nlu
from src.chat import ChatBot
from src.data_loader import load_faqs, load_properties, load_seller_postcodes
from src.graph import Deps
from src.leads import Lead, save_lead
from src.parsers import mask_pii
from src.rag import FaqIndex

@pytest.fixture
def deps(tmp_path):
    return Deps(load_properties(), load_seller_postcodes(), FaqIndex(load_faqs()),
                leads_path=tmp_path / "leads.jsonl")


def talk(bot, *messages):
    session = bot.new_session()
    replies = [bot.send(session, m) for m in messages]
    return session, replies[-1]


@pytest.mark.parametrize("name", ["Imran", "Imogen", "Hiroshi", "Heyden", "Isabel", "May", "Will Smith"])
def test_real_names_are_kept_whole(name):
    assert nlu.name(name) == name


@pytest.mark.parametrize("text", ["good morning", "not telling", "I don't know", "who are you", "new build"])
def test_replies_that_are_not_names(text):
    assert nlu.name(text) is None


@pytest.mark.parametrize("text, expected", [("I'm Priya", "Priya"), ("Priya Sharma here", "Priya Sharma"),
                                            ("good morning, I am Asha", "Asha"), ("my name is Sam House", "Sam House")])
def test_ways_of_saying_a_name(text, expected):
    assert nlu.name(text) == expected


@pytest.mark.parametrize("message", ["GU5 7AQ, it is next to the cricket club",
                                     "I want to sell my house near the football ground"])
def test_a_home_near_a_sports_ground_is_not_off_topic(deps, message):
    _, reply = talk(ChatBot(deps), "hello", "Sam", "sell", message)
    assert "only help with" not in reply


def test_off_topic_is_still_refused(deps):
    _, reply = talk(ChatBot(deps), "hello", "Sam", "what is the weather today?")
    assert "only help with" in reply


@pytest.mark.parametrize("number", ["07700.900.123", "7700 900 123", "07700 900123", "+44 (0)7700 900123"])
def test_phone_numbers_are_hidden_from_the_model(number):
    assert "900" not in mask_pii(f"call me on {number} please")


def test_budgets_are_not_mistaken_for_phones():
    for text in ["between 1500000 and 2000000", "1 200 000", "£1,200,000 to £2,000,000"]:
        assert mask_pii(text) == text


def test_a_damaged_line_does_not_block_new_leads(tmp_path):
    path = tmp_path / "leads.jsonl"
    path.write_text('{"name": "half', encoding="utf-8")
    lead = Lead(name="Sam", phone="07700900123", email="a@b.com", journey="seller")
    assert save_lead(lead, path) and not save_lead(lead, path)


def test_a_message_naming_a_property_is_not_off_topic(deps):
    name = deps.properties[0].property_name
    _, reply = talk(ChatBot(deps), "hello", "Sam", "buy", f"{name}, the one near the weather station")
    assert "only help with" not in reply
