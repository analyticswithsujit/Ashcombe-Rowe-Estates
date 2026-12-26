"""What the bot remembers about one conversation (LangGraph state)."""

from enum import Enum
from typing import TypedDict


class Step(str, Enum):
    """The question the bot is waiting on. Names match the flowchart."""

    __str__ = str.__str__      # str(step) gives the value (works on Python 3.10 too)

    OPENING = "opening"              # "How may I help you?"
    NAME = "name"
    BUY_SELL = "buy_sell"
    SPECIFIC = "specific_property"
    CATEGORY = "category"
    A_BUDGET = "a1_budget"
    A_POSTCODE = "a3_postcode"
    B_BUDGET = "b1_budget"
    B_POSTCODE = "b2_postcode"
    C_PROPERTY = "c1_property"
    C_WHICH = "c2_which_one"
    C_BUDGET = "c5_budget"
    D_POSTCODE = "d1_postcode"
    PHONE = "e1_phone"
    EMAIL = "e2_email"
    ANYTHING_ELSE = "e3_anything_else"
    ENDED = "ended"


class ChatState(TypedDict, total=False):
    # this turn
    message: str                 # what the visitor just typed
    answer: str                  # the part of it that is not a side question
    replies: list[str]           # what the bot says back
    stop: bool                   # nothing more to do this turn
    qualified: bool              # a lane passed, go to contact details
    # remembered
    step: Step
    name: str
    intent: str                  # "buy" | "sell"
    specific: bool               # has a specific property in mind
    category: str                # "new_build" | "resale"
    budget: int
    postcode: str
    property_id: str             # lane C: the property they asked about
    candidate_ids: list[str]     # lane C: several matches, waiting for a choice
    misses: int                  # lane C: times not found
    shown_ids: list[str]         # homes shown to them
    journey: str
    phone: str
    email: str
