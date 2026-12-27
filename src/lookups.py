"""Exact look-ups in the property data. No vector search: facts must be exact."""

import re
from difflib import SequenceMatcher

from src.data_loader import Property

_GENERIC_WORDS = {"apartment", "penthouse", "townhouse", "cottage", "house",
                  "detached", "terraced", "street", "road", "flat", "lane"}
_FUZZY_CUTOFF = 0.88


def listings_at(properties: list[Property], postcode: str, category: str) -> list[Property]:
    """All listings (any status) of one category at one full postcode."""
    return [p for p in properties
            if p.postcode == postcode and p.listing_category == category]


def describe(prop: Property) -> str:
    """One line for a list of matches: name, bedrooms, price."""
    return f"{prop.property_name} · {prop.bedrooms} bed · £{prop.price_gbp:,}"


def full_address(prop: Property) -> str:
    """Name, street and postcode, without repeating a name the address starts with."""
    street = prop.address
    if not street.lower().startswith(prop.property_name.lower()):
        street = f"{prop.property_name}, {street}"
    return f"{street} ({prop.postcode})"


def _simplify(text: str) -> str:
    """Lower case, no punctuation, single spaces."""
    text = text.lower().replace("'", "").replace("\u2019", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _contains(haystack: str, needle: str) -> bool:
    """Whole-word match, so 'apartment 1' does not match 'apartment 11'."""
    return f" {needle} " in f" {haystack} "


def _keys(prop: Property) -> set[str]:
    """Ways a visitor might refer to a property."""
    name = _simplify(prop.property_name)
    keys = {name, name.removeprefix("the ")}
    if "," in prop.property_name:                    # "Apartment 1, Aldermoor Place"
        keys.add(_simplify(prop.property_name.split(",", 1)[1]))
    return keys


def _narrow(matches: list[Property], query: str) -> list[Property]:
    """If the visitor also gave the street or postcode, use it to choose."""
    if len(matches) < 2:
        return matches
    narrowed = [
        p for p in matches
        if _contains(query, _simplify(p.postcode))
        or any(_contains(query, _simplify(part)) for part in p.address.split(",")[1:])
    ]
    return narrowed or matches


def _fuzzy(properties: list[Property], query: str) -> list[Property]:
    """Small spelling mistakes. House numbers must still be exactly right."""
    words = query.split()
    best_score, best = 0.0, []
    for prop in properties:
        for key in _keys(prop):
            size = len(key.split())
            for start in range(len(words) - size + 1):
                window = " ".join(words[start:start + size])
                if re.findall(r"\d+", window) != re.findall(r"\d+", key):
                    continue
                score = SequenceMatcher(None, window, key).ratio()
                if score > best_score:
                    best_score, best = score, [prop]
                elif score == best_score and prop not in best:
                    best.append(prop)
    return best if best_score >= _FUZZY_CUTOFF else []


def find_property(properties: list[Property], text: str) -> list[Property]:
    """Find a property by name or address.

    Returns [] (not found), one property, or several (ask "which one?").
    """
    query = _simplify(text)
    if not query:
        return []

    # 1. A full property name appears in what the visitor typed
    exact = [p for p in properties if _contains(query, _simplify(p.property_name))]
    if exact:
        return _narrow(exact, query)

    # 2. A short name or development name appears in it
    partial = [p for p in properties if any(_contains(query, key) for key in _keys(p))]
    if partial:
        return _narrow(partial, query)

    # 3. The visitor typed only a piece of a name or address
    if len(query) >= 6 and query not in _GENERIC_WORDS:
        inside = [p for p in properties
                  if _contains(_simplify(f"{p.property_name} {p.address}"), query)]
        if inside:
            return inside

    return _narrow(_fuzzy(properties, query), query)


def choose_from(candidates: list[Property], text: str) -> list[Property]:
    """The visitor says which one they mean, by name, street or postcode."""
    named = find_property(candidates, text)
    if len(named) == 1:
        return named
    located = _narrow(candidates, _simplify(text))
    return located if len(located) < len(candidates) else named
