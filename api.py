"""HTTP API for the bot.

    uvicorn api:app --port 8000        then open http://localhost:8000/docs

This file only handles requests. All decisions stay in src/.
"""

import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.chat import ChatBot, build_deps
from src.observability import TRACE_FILE

MAX_SESSIONS = 10_000


class Session(BaseModel):
    session_id: str
    greeting: str


class ChatRequest(BaseModel):
    session_id: str = Field(max_length=64)
    message: str = Field(max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    step: str
    ended: bool
    latency_ms: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


def create_app(bot: ChatBot | None = None) -> FastAPI:
    sessions: OrderedDict[str, threading.Lock] = OrderedDict()   # only ids we issued

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bot = bot or ChatBot(build_deps(), trace_path=TRACE_FILE)
        yield

    app = FastAPI(title="Ashcombe & Rowe chatbot", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/session", response_model=Session)
    def new_session() -> Session:
        session_id = app.state.bot.new_session()
        sessions[session_id] = threading.Lock()
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)                         # forget the oldest
        return Session(session_id=session_id, greeting=app.state.bot.greeting)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        lock = sessions.get(request.session_id)
        if lock is None:
            raise HTTPException(404, "Unknown session. Create one with POST /session.")
        with lock:                                               # one turn at a time per visitor
            reply, metrics = app.state.bot.turn(request.session_id, request.message)
            step = app.state.bot.step(request.session_id)
        return ChatResponse(reply=reply, step=str(step), ended=step == "ended",
                            **vars(metrics))

    return app


app = create_app()
