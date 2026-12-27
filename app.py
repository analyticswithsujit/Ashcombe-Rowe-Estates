"""Web chat for the bot.

    streamlit run app.py

This file only draws the screen. All decisions stay in src/.
"""

import streamlit as st

from src.chat import ChatBot, build_deps
from src.observability import TRACE_FILE

st.set_page_config(page_title="Ashcombe & Rowe Estates", page_icon="🏡")


@st.cache_resource
def load_bot() -> ChatBot:
    """Built once: data, models and FAQ index are shared by all visitors."""
    return ChatBot(build_deps(), trace_path=TRACE_FILE)


def new_chat(bot: ChatBot) -> None:
    st.session_state.session = bot.new_session()       # its own memory in the graph
    st.session_state.history = [("assistant", bot.greeting, "")]


def show(role: str, text: str, debug: str, show_debug: bool) -> None:
    with st.chat_message(role):
        if role == "user":
            st.text(text)                              # never render visitor input
        else:
            # two spaces keep line breaks; "$" would otherwise start a formula
            st.markdown(text.replace("$", "\\$").replace("\n", "  \n"))
        if show_debug and debug:
            st.caption(debug)


bot = load_bot()
if "session" not in st.session_state:
    new_chat(bot)

st.title("🏡 Ashcombe & Rowe Estates")
with st.sidebar:
    st.button("New chat", on_click=new_chat, args=(bot,), use_container_width=True)
    show_debug = st.toggle("Show debug", help="Step, time, model calls and tokens")

session = st.session_state.session
ended = bot.ended(session)
message = st.chat_input("This chat has ended" if ended else "Type your message", disabled=ended)

if message:
    reply = bot.send(session, message)
    m = bot.last_metrics
    debug = (f"step={bot.step(session)} · {m.latency_ms} ms · model calls={m.llm_calls} · "
             f"tokens={m.input_tokens}+{m.output_tokens} · cost=\\${m.cost_usd}")
    st.session_state.history += [("user", message, ""), ("assistant", reply, debug)]
    if bot.ended(session):
        st.rerun()                                     # redraw with the input switched off

for role, text, debug in st.session_state.history:
    show(role, text, debug, show_debug)

if ended:
    st.info("Chat ended. Press **New chat** in the sidebar to start again.")
