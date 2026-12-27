"""Time, model calls, tokens and cost for each turn. No visitor text is stored."""

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

TRACE_FILE = PROJECT_ROOT / "output" / "traces.jsonl"


@dataclass
class TurnMetrics:
    latency_ms: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None      # None until prices are set in .env


def turn_cost(metrics: TurnMetrics) -> float | None:
    """Chat model cost, from LLM_PRICE_INPUT and LLM_PRICE_OUTPUT (USD per 1M tokens)."""
    try:
        price_in = float(os.getenv("LLM_PRICE_INPUT", ""))
        price_out = float(os.getenv("LLM_PRICE_OUTPUT", ""))
    except ValueError:
        return None
    cost = metrics.input_tokens * price_in + metrics.output_tokens * price_out
    return round(cost / 1_000_000, 8)


def write_trace(path: Path, session_id: str, step: str, metrics: TurnMetrics) -> None:
    """One JSON line per turn. A logging problem must never break the chat."""
    record = {"time": datetime.now(timezone.utc).isoformat(), "session": session_id,
              "step": step, **asdict(metrics)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError as error:
        logger.warning("Could not write trace: %s", type(error).__name__)


class UsageCounter(BaseCallbackHandler):
    """LangChain calls this after every model reply."""

    def __init__(self) -> None:
        self.metrics = TurnMetrics()

    def on_llm_end(self, response, **kwargs) -> None:
        self.metrics.llm_calls += 1
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if usage:
                    self.metrics.input_tokens += usage.get("input_tokens", 0)
                    self.metrics.output_tokens += usage.get("output_tokens", 0)
