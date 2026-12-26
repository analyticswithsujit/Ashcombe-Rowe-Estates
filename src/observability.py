"""Time, model calls and tokens for each turn. No visitor text is stored."""

from dataclasses import dataclass

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class TurnMetrics:
    latency_ms: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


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
