"""The one object the CLI, API and UI use."""

import logging
import os
import time
import uuid
from pathlib import Path

from src.config import Settings, load_settings
from src.data_loader import load_faqs, load_properties, load_seller_postcodes
from src.graph import GREETING, Deps, build_graph
from src.llm import get_chat_model, get_embeddings
from src.observability import TurnMetrics, UsageCounter, turn_cost, write_trace
from src.rag import FaqIndex, make_selector
from src.state import Step
from src.tools import make_extractor, make_router

logger = logging.getLogger(__name__)


def build_deps(settings: Settings | None = None) -> Deps:
    """Load the data and connect the models. Works, with less skill, without a key."""
    settings = settings or load_settings()
    # If LangSmith tracing is switched on, never send message text (it holds phone and email)
    os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
    os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")
    embeddings = chat_model = None
    try:
        embeddings = get_embeddings(settings)
    except Exception as error:
        logger.warning("No embeddings: %s", error)
    try:
        chat_model = get_chat_model(settings)
    except Exception as error:
        logger.warning("No chat model, using plain rules only: %s", error)

    deps = Deps(load_properties(), load_seller_postcodes(), FaqIndex(load_faqs(), embeddings))
    if chat_model is not None:
        provider = settings.llm_provider
        deps.select_faq = make_selector(chat_model, provider)
        deps.route = make_router(chat_model)
        deps.extract = make_extractor(chat_model, provider)
    return deps


class ChatBot:
    """One bot can hold many conversations, each with its own session id."""

    def __init__(self, deps: Deps, trace_path: Path | None = None):
        self._trace_path = trace_path          # None: keep metrics in memory only
        self._graph = build_graph(deps)
        self.last_metrics = TurnMetrics()
        self.listings = {p.property_id: p for p in deps.properties}   # read by the web page

    @staticmethod
    def new_session() -> str:
        return uuid.uuid4().hex

    greeting = GREETING

    def send(self, session_id: str, message: str) -> str:
        return self.turn(session_id, message)[0]

    def turn(self, session_id: str, message: str) -> tuple[str, TurnMetrics]:
        """The reply, and what this turn cost."""
        counter = UsageCounter()
        config = {"configurable": {"thread_id": session_id}, "callbacks": [counter]}
        started = time.perf_counter()
        state = self._graph.invoke({"message": message[:1000]}, config)
        counter.metrics.latency_ms = round((time.perf_counter() - started) * 1000)
        counter.metrics.cost_usd = turn_cost(counter.metrics)
        self.last_metrics = counter.metrics
        if self._trace_path:
            write_trace(self._trace_path, session_id, str(state.get("step", "")), counter.metrics)
        return "\n".join(state["replies"]), counter.metrics

    def step(self, session_id: str) -> Step:
        values = self._graph.get_state({"configurable": {"thread_id": session_id}}).values
        return values.get("step", Step.OPENING)

    def ended(self, session_id: str) -> bool:
        return self.step(session_id) is Step.ENDED

    def details(self, session_id: str) -> dict:
        """A copy of what the bot remembers, for showing on screen. Read only."""
        return dict(self._graph.get_state({"configurable": {"thread_id": session_id}}).values)
