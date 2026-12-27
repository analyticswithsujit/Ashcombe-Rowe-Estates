"""Hand qualified leads to the sales team by saving them to a file.

The file holds personal data, so output/ is listed in .gitignore.
"""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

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


_lock = threading.Lock()     # web visitors can finish at the same moment


def _identity(lead: dict) -> tuple:
    """What makes two leads the same. The time they were saved does not count."""
    phone = lead["phone"]
    if phone.startswith("+44"):              # +44 7700... is the same as 07700...
        phone = "0" + phone[3:].lstrip("0")
    return (lead["name"].casefold(), phone, lead["email"].casefold(), lead["journey"],
            lead.get("postcode"), lead.get("budget"), tuple(lead.get("property_ids") or []))


def _same(line: str, identity: tuple) -> bool:
    """A damaged line is reported and skipped, so it cannot block new leads."""
    try:
        return _identity(json.loads(line)) == identity
    except (ValueError, KeyError, TypeError, AttributeError):
        logger.warning("Skipped a damaged line in the lead file")
        return False


def save_lead(lead: Lead, path: Path = LEADS_FILE) -> bool:
    """Add one lead as one JSON line, unless the same one is already there.

    Returns False for an exact repeat. Any changed detail is saved as a new lead.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        new = _identity(lead.model_dump())
        if any(_same(line, new) for line in text.splitlines() if line.strip()):
            return False
        with path.open("a", encoding="utf-8") as handle:
            if text and not text.endswith("\n"):
                handle.write("\n")          # never join onto a half-written line
            handle.write(lead.model_dump_json() + "\n")
    return True
