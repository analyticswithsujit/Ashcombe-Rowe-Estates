import pytest

from src.parsers import parse_budget, parse_email, parse_phone, parse_postcode


@pytest.mark.parametrize("text, expected", [
    ("£1.5m", 1_500_000),
    ("1,200,000", 1_200_000),
    ("1.2 million", 1_200_000),
    ("950k", 950_000),
    ("£ 2 M please", 2_000_000),
    ("about 800000", 800_000),
    ("a million", 1_000_000),
    ("1 to 2 million", 2_000_000),
    ("under £1m", 999_999),
    ("no less than 1m", 1_000_000),
    ("2m, near SW3 3RB", 2_000_000),
])
def test_budget(text, expected):
    assert parse_budget(text) == expected


@pytest.mark.parametrize("text", ["3 bedrooms", "not sure", "1.5", "07700 900123", "10 min"])
def test_not_a_budget(text):
    assert parse_budget(text) is None


@pytest.mark.parametrize("text, expected", [
    ("gu5 7aq", "GU5 7AQ"),
    ("GU57AQ", "GU5 7AQ"),
    ("my postcode is sw10  9rr.", "SW10 9RR"),
    ("not SW3 3RB, I meant OX1 1WN", "OX1 1WN"),
])
def test_postcode(text, expected):
    assert parse_postcode(text) == expected


@pytest.mark.parametrize("text", ["SW3", "Guildford", "12345"])
def test_not_a_postcode(text):
    assert parse_postcode(text) is None


def test_email():
    assert parse_email("it's Asha.K@Example.co.uk.") == "asha.k@example.co.uk"
    for bad in ["asha@", "asha@example", "a..b@example.com", "asha at example.com"]:
        assert parse_email(bad) is None


@pytest.mark.parametrize("text, expected", [
    ("07700 900123", "07700900123"),
    ("(020) 7946-0100", "02079460100"),
    ("+44 (0)7700 900123", "+447700900123"),
    ("my number is +91 98765 43210", "+919876543210"),
    ("9876543210", "9876543210"),
])
def test_phone(text, expected):
    assert parse_phone(text) == expected


@pytest.mark.parametrize("text", ["12345", "0000000000", "call me", "077009001234567"])
def test_not_a_phone(text):
    assert parse_phone(text) is None


@pytest.mark.parametrize("text,amount", [
    ("1 200 000", 1_200_000), ("950 000", 950_000), ("two million", 2_000_000), ("a couple of million", 2_000_000),
    ("one and a half million", 1_500_000), ("a million and a half", 1_500_000),
    ("two point five million", 2_500_000), ("nine hundred thousand", 900_000),
    ("around three million pounds", 3_000_000), ("07700 900 000", None),
])
def test_budget_in_words_or_with_spaces(text, amount):
    assert parse_budget(text) == amount
