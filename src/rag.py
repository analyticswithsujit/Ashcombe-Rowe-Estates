"""Answer company questions from faq.csv (retrieval-augmented generation).

1. Retrieve: vector search (meaning) and keyword search (exact words), merged.
2. Select: the model only chooses which retrieved entry answers the question.
3. Reply: the answer text is copied from the CSV, so nothing can be invented.
"""

import hashlib
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT
from src.data_loader import Faq
from src.llm import structured
from src.parsers import mask_pii
from src.prompts import FAQ_SELECT_SYSTEM, faq_select_user
from src.rules import OFFICE_NUMBER

logger = logging.getLogger(__name__)

VECTOR_DIR = PROJECT_ROOT / ".vector_store"
TOP_K = 6
_RRF_K = 60
_STRICT_THRESHOLD = 0.75         # used when no model is available

NOT_FOUND = f"I don't have that information. Please call our office on {OFFICE_NUMBER}."

_STOPWORDS = frozenset(
    "a an and are am at be can could do does for from get have how i in is it me "
    "my of on or our please tell the there to us we what when where which who will "
    "with would you your about any much many need hello hi hey thanks thank yes no ok okay whats".split())


def _tokens(text: str) -> set[str]:
    """Important words only, with a simple plural rule: 'fees' -> 'fee'."""
    text = re.sub(r"\S+@\S+", " ", text.lower())      # "hello@..." is not the word "hello"
    words = re.findall(r"[a-z0-9]+", text.replace("'", ""))
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in _STOPWORDS}


@dataclass(frozen=True)
class FaqAnswer:
    text: str
    faq_ids: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return bool(self.faq_ids)


class FaqIndex:
    def __init__(self, faqs: list[Faq], embeddings=None, persist_dir: Path | None = VECTOR_DIR):
        self.faqs = {faq.faq_id: faq for faq in faqs}
        self._question_words = {f.faq_id: _tokens(f.question) for f in faqs}
        self._all_words = {f.faq_id: _tokens(f"{f.question} {f.answer}") for f in faqs}
        self._store = None
        if embeddings is not None:
            try:
                self._store = self._build_store(embeddings, persist_dir)
            except Exception as error:   # bad key, no network, rate limit
                logger.warning("Vector search is off, using keywords only: %s: %.200s",
                               type(error).__name__, error)

    @property
    def uses_vectors(self) -> bool:
        return self._store is not None

    def _build_store(self, embeddings, persist_dir: Path | None):
        from chromadb.config import Settings as ChromaSettings
        from langchain_chroma import Chroma

        # A new name whenever the FAQ text or embedding model changes,
        # so old vectors are never mixed with new ones
        model_name = getattr(embeddings, "model", type(embeddings).__name__)
        content = str(model_name) + "".join(
            f.question + f.answer for f in self.faqs.values())
        name = "faq-" + hashlib.sha256(content.encode()).hexdigest()[:16]

        store = Chroma(
            collection_name=name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir) if persist_dir else None,
            client_settings=ChromaSettings(
                anonymized_telemetry=False, is_persistent=persist_dir is not None),
        )
        if len(store.get()["ids"]) != len(self.faqs):
            store.add_texts(
                texts=[f"{f.question}\n{f.answer}" for f in self.faqs.values()],
                ids=list(self.faqs),
                metadatas=[{"faq_id": f.faq_id} for f in self.faqs.values()],
            )
        return store

    def keyword_scores(self, query: str, question_only: bool = False) -> list[tuple[str, float]]:
        """Share of the question's words found in each FAQ. Rare words count more."""
        words = _tokens(query)
        if not words:
            return []
        total = len(self.faqs)
        weight = {w: math.log((total + 1) / (1 + sum(w in s for s in self._all_words.values())))
                  for w in words}
        best_possible = sum(weight.values()) or 1.0

        scores = []
        for faq_id, all_words in self._all_words.items():
            # A word in the FAQ's question counts fully; only in its answer, a bit less
            in_answer = 0.0 if question_only else 0.7
            score = sum(
                weight[w] * (1.0 if w in self._question_words[faq_id] else in_answer)
                for w in words if w in all_words) / best_possible
            if score:
                scores.append((faq_id, score))
        return sorted(scores, key=lambda item: (-item[1], item[0]))

    def search(self, query: str, k: int = TOP_K) -> list[Faq]:
        """Merge both rankings with Reciprocal Rank Fusion."""
        rankings = [[faq_id for faq_id, _ in self.keyword_scores(query)]]
        if self._store is not None:
            try:
                hits = self._store.similarity_search(query, k=k * 2)
                rankings.append([doc.metadata["faq_id"] for doc in hits])
            except Exception as error:
                logger.warning("Vector search failed: %s: %.200s", type(error).__name__, error)

        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, faq_id in enumerate(ranking, start=1):
                fused[faq_id] = fused.get(faq_id, 0.0) + 1 / (_RRF_K + rank)
        best = sorted(fused, key=lambda faq_id: (-fused[faq_id], faq_id))[:k]
        return [self.faqs[faq_id] for faq_id in best]


class _Selection(BaseModel):
    faq_ids: list[str] = Field(default_factory=list, description="Ids that answer the question")


Selector = Callable[[str, list[Faq]], list[str]]


def make_selector(chat_model, provider: str) -> Selector:
    """Let the model choose among the retrieved entries."""
    model = structured(chat_model, _Selection, provider)

    def select(question: str, candidates: list[Faq]) -> list[str]:
        entries = "\n".join(f"{f.faq_id}: Q: {f.question} A: {f.answer}" for f in candidates)
        result = model.invoke([
            ("system", FAQ_SELECT_SYSTEM),
            ("human", faq_select_user(question, entries)),
        ])
        return result.faq_ids

    return select


_EVERYDAY_WORDS = (
    (re.compile(r"\bhow long (?:have|has) .*?\b(?:trading|in business|been going|been around)\b", re.I),
     "when was the company founded"),
    (re.compile(r"\bhome ?loans?\b", re.I), "mortgage"),
)


def reword(question: str) -> str:
    """'how long have you been trading' -> the wording the FAQ file uses."""
    for pattern, plain in _EVERYDAY_WORDS:
        question = pattern.sub(plain, question)
    return question


# A fee question that does not say whether it is about buying or selling
_ANY_FEE = re.compile(
    r"\b(?:what(?:'s| is| are)? (?:your|the) (?:fees?|commission|charges)"
    r"|how much (?:are your (?:fees|charges)|is your (?:fee|commission)"
    r"|(?:do|will|would) you (?:charge|take))"
    r"|what (?:do|will|would) you charge"
    r"|do you charge (?:a |any )?(?:fees?|commission))"
    r"(?: me)?\s*[?.!]*$", re.I)


def for_seller(question: str) -> str:
    """A seller asking about "your fees" means the selling fees, not the buyer's."""
    return "What are your selling fees?" if _ANY_FEE.search(question.strip()) else question


def answer_faq(question: str, index: FaqIndex, select: Selector | None = None) -> FaqAnswer:
    safe_question = reword(mask_pii(question))
    candidates = index.search(safe_question)

    chosen: list[str] | None = None
    if select is not None and candidates:
        try:
            allowed = {f.faq_id for f in candidates}
            # Ids the model made up are dropped
            chosen = [i for i in select(safe_question, candidates) if i in allowed][:2]
        except Exception as error:
            logger.warning("Model unavailable for FAQ: %s: %.200s", type(error).__name__, error)

    if chosen is None:
        # No model: be strict. A wrong answer is worse than "please call us".
        top = index.keyword_scores(safe_question, question_only=True)[:1]
        chosen = [top[0][0]] if top and top[0][1] >= _STRICT_THRESHOLD else []

    if not chosen:
        return FaqAnswer(NOT_FOUND)
    return FaqAnswer(" ".join(index.faqs[i].answer for i in chosen), tuple(chosen))
