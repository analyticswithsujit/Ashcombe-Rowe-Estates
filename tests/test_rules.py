from datetime import date

import pytest

from src.data_loader import Property, load_properties, load_seller_postcodes
from src.leads import Lead, save_lead
from src.lookups import find_property
from src.rules import (
    Outcome,
    closing_message,
    qualify_new_build,
    qualify_resale,
    qualify_seller,
)


@pytest.fixture(scope="module")
def properties():
    return load_properties()


@pytest.fixture(scope="module")
def covered():
    return load_seller_postcodes()


def test_new_build_below_minimum_is_m1(properties):
    assert qualify_new_build(properties, 999_999, "SW3 3RB").outcome is Outcome.M1


def test_exactly_one_million_passes_the_budget_check(properties):
    assert qualify_new_build(properties, 1_000_000, "SW3 3RB").outcome is not Outcome.M1


def test_uncovered_postcode_is_m2(properties):
    assert qualify_new_build(properties, 2_000_000, "GU1 3YD").outcome is Outcome.M2
    assert qualify_resale(properties, "GU1 3YD").outcome is Outcome.M2


def test_all_sold_is_m3_not_m2(properties):
    assert qualify_new_build(properties, 5_000_000, "GU5 5EG").outcome is Outcome.M3
    assert qualify_resale(properties, "GU1 9QZ").outcome is Outcome.M3


def test_nothing_within_budget_is_m3(properties):
    # Cheapest available new-build at GU5 7AQ is £1,070,000
    assert qualify_new_build(properties, 1_000_000, "GU5 7AQ").outcome is Outcome.M3


def test_matches_are_available_in_budget_and_sorted(properties):
    decision = qualify_new_build(properties, 1_700_000, "SW3 3RB")
    prices = [p.price_gbp for p in decision.matches]
    assert decision.qualified
    assert prices == sorted(prices) and max(prices) <= 1_700_000
    assert all(p.status == "available" for p in decision.matches)


def test_under_offer_is_never_offered(properties):
    matches = qualify_new_build(properties, 9_000_000, "SW3 3RB").matches
    assert "AR-0005" not in {p.property_id for p in matches}


def test_at_most_five_matches():
    homes = [Property(
        property_id=f"T-{i}", property_name=f"Home {i}", address="1 Test Road",
        town="London", postcode="SW3 3RB", listing_category="resale",
        property_type="Cottage", bedrooms=2, bathrooms=1, price_gbp=100_000 + i,
        status="available", description="", branch="Chelsea", listed_date=date(2026, 1, 1),
    ) for i in range(8)]
    assert len(qualify_resale(homes, "SW3 3RB").matches) == 5


def test_buyer_and_seller_use_different_files(properties, covered):
    # GU1 1FU has a new-build for sale but is not in the seller list
    assert qualify_new_build(properties, 2_000_000, "GU1 1FU").qualified
    assert qualify_seller(covered, "GU1 1FU").outcome is Outcome.M2
    # GU1 3YD is in the seller list but has no listings
    assert qualify_seller(covered, "GU1 3YD").qualified


def test_closing_message_has_reason_number_and_goodbye():
    message = closing_message(Outcome.M2)
    assert "postcode you provided" in message
    assert "020 7946 0100" in message and message.endswith("Goodbye.")


def test_two_homes_with_the_same_name(properties):
    assert len(find_property(properties, "I like the Old Rectory")) == 2
    one = find_property(properties, "The Old Rectory on Sheen Road")
    assert [p.postcode for p in one] == ["TW9 5FL"]


def test_find_by_name_development_and_typo(properties):
    one = find_property(properties, "tell me about apartment 1, aldermoor place")
    assert [p.property_id for p in one] == ["AR-0001"]
    assert len(find_property(properties, "anything at Aldermoor Place?")) == 5
    assert len(find_property(properties, "Aldermor Place")) == 5


@pytest.mark.parametrize("text", ["Buckingham Palace", "house", ""])
def test_unknown_property(properties, text):
    assert find_property(properties, text) == []


def test_lead_is_saved_as_one_line(tmp_path):
    path = tmp_path / "output" / "leads.jsonl"
    lead = Lead(name="Asha", phone="07700900123", email="asha@example.com", journey="seller")
    save_lead(lead, path)
    save_lead(lead.model_copy(update={"email": "asha2@example.com"}), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and Lead.model_validate_json(lines[0]) == lead
