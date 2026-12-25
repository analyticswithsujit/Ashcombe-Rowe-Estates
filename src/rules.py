"""The qualification rules from the brief and flowchart.

Only this file decides whether a visitor is a qualified lead. The LLM never does.
"""

from dataclasses import dataclass
from enum import Enum

from src.data_loader import Property
from src.lookups import listings_at

NEW_BUILD_MIN_BUDGET = 1_000_000
MAX_MATCHES = 5
OFFICE_NUMBER = "020 7946 0100"


class Outcome(Enum):
    QUALIFIED = "qualified"
    M1 = "M1"    # new-build budget below £1m
    M2 = "M2"    # postcode not catered to
    M3 = "M3"    # nothing available that fits


_REASONS = {
    Outcome.M1: "Sorry, we don't cater to new-build properties under £1 million.",
    Outcome.M2: "Sorry, we don't cater to the postcode you provided.",
    Outcome.M3: "Sorry, we have no available homes matching your requirements right now.",
}


def closing_message(outcome: Outcome) -> str:
    """The exact M1/M2/M3 wording, then the office number and goodbye."""
    return f"{_REASONS[outcome]} You can call our office on {OFFICE_NUMBER}. Goodbye."


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    matches: tuple[Property, ...] = ()

    @property
    def qualified(self) -> bool:
        return self.outcome is Outcome.QUALIFIED


def meets_new_build_minimum(budget: int) -> bool:
    """A2: exactly £1,000,000 passes."""
    return budget >= NEW_BUILD_MIN_BUDGET


def is_available(prop: Property) -> bool:
    """'under_offer' and 'sold' both count as not available."""
    return prop.status == "available"


def _offer(candidates: list[Property]) -> Decision:
    """Show up to five matches, cheapest first. None left means M3."""
    if not candidates:
        return Decision(Outcome.M3)
    cheapest = sorted(candidates, key=lambda p: (p.price_gbp, p.property_id))
    return Decision(Outcome.QUALIFIED, tuple(cheapest[:MAX_MATCHES]))


def qualify_new_build(properties: list[Property], budget: int, postcode: str) -> Decision:
    """Lane A: budget (M1), then listed at postcode (M2), then available in budget (M3)."""
    if not meets_new_build_minimum(budget):
        return Decision(Outcome.M1)
    listed = listings_at(properties, postcode, "new_build")
    if not listed:
        return Decision(Outcome.M2)
    return _offer([p for p in listed if is_available(p) and p.price_gbp <= budget])


def qualify_resale(properties: list[Property], postcode: str) -> Decision:
    """Lane B: no budget filter. Listed at postcode (M2), then available (M3)."""
    listed = listings_at(properties, postcode, "resale")
    if not listed:
        return Decision(Outcome.M2)
    return _offer([p for p in listed if is_available(p)])


def qualify_seller(covered: frozenset[str], postcode: str) -> Decision:
    """Lane D: uses the seller coverage file only."""
    return Decision(Outcome.QUALIFIED if postcode in covered else Outcome.M2)
