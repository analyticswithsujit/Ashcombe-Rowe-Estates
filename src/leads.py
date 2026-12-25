"""Hand qualified leads to the sales team by saving them to a file.

The file holds personal data, so output/ is listed in .gitignore.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT

LEADS_FILE = PROJECT_ROOT / "output" / "leads.jsonl"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Lead(BaseModel):
    name: str = Field(min_length=1)
    phone: str = Field(min_length=8)
    email: str = Field(min_length=5)
    journey: Literal["new_build", "resale", "specific_property", "seller"]
    postcode: str | None = None
    budget: int | None = None
    property_ids: list[str] = Field(default_factory=list)   # homes shown to them
    created_at: datetime = Field(default_factory=_now)


def save_lead(lead: Lead, path: Path = LEADS_FILE) -> None:
    """Add one lead as one JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(lead.model_dump_json() + "\n")
