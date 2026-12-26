"""Tools the model can call for side questions, and the fallback extraction.

The model only chooses a tool or fills fields. Our own code runs the look-up,
and the reply is built from the data files.
"""

import logging
from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.llm import structured
from src.prompts import EXTRACT_SYSTEM, ROUTER_SYSTEM

logger = logging.getLogger(__name__)


@tool
def search_faq(question: str) -> str:
    """Answer a question about the company, branches, opening hours, fees or process."""
    return question


@tool
def lookup_property(name_or_address: str) -> str:
    """Get the details of one property the visitor names by name or address."""
    return name_or_address


@dataclass(frozen=True)
class ToolChoice:
    name: str            # "search_faq", "lookup_property" or "none"
    argument: str = ""


class Extracted(BaseModel):
    name: str | None = Field(None, description="The visitor's own name")
    intent: Literal["buy", "sell"] | None = None
    category: Literal["new_build", "resale"] | None = None
    yes_no: bool | None = Field(None, description="True for yes, False for no")
    budget_gbp: int | None = Field(None, description="Budget in whole pounds")


def make_router(chat_model):
    """question -> which tool to use."""
    model = chat_model.bind_tools([search_faq, lookup_property])

    def route(question: str) -> ToolChoice:
        reply = model.invoke([("system", ROUTER_SYSTEM), ("human", question)])
        if not reply.tool_calls:
            return ToolChoice("none")
        call = reply.tool_calls[0]
        return ToolChoice(call["name"], str(next(iter(call["args"].values()), question)))

    return route


def make_extractor(chat_model, provider: str):
    """(text, question the bot asked) -> fields the plain rules could not read."""
    model = structured(chat_model, Extracted, provider)

    def extract(text: str, asked: str) -> Extracted:
        return model.invoke([("system", EXTRACT_SYSTEM.format(asked=asked)), ("human", text)])

    return extract
