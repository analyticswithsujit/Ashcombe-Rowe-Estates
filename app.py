"""Web chat for the bot.

    streamlit run app.py

This file only draws the screen. All decisions stay in src/: a button sends the same text a
visitor could type, and the side panel only reads what the bot already remembers.
"""

import streamlit as st

from src.chat import ChatBot, build_deps
from src.observability import TRACE_FILE
from src.rules import OFFICE_NUMBER
from src.state import Step

st.set_page_config(page_title="Ashcombe & Rowe Estates", page_icon="🏡", layout="centered")

# Which part of the flowchart each question belongs to (for the progress bar)
STAGES = ["About you", "Your goal", "Your requirements", "Contact details", "All done"]
STAGE_OF = {
    Step.OPENING: 0, Step.NAME: 0,
    Step.BUY_SELL: 1, Step.SPECIFIC: 1, Step.CATEGORY: 1,
    Step.A_BUDGET: 2, Step.A_POSTCODE: 2, Step.B_BUDGET: 2, Step.B_POSTCODE: 2,
    Step.C_PROPERTY: 2, Step.C_WHICH: 2, Step.C_BUDGET: 2, Step.D_POSTCODE: 2,
    Step.PHONE: 3, Step.EMAIL: 3,
    Step.ANYTHING_ELSE: 4,
}
# Button label -> the text it sends
QUICK_REPLIES = {
    Step.OPENING: {"🔑 I want to buy": "I want to buy", "🏷️ I want to sell": "I want to sell"},
    Step.BUY_SELL: {"🔑 Buy": "I want to buy", "🏷️ Sell": "I want to sell"},
    Step.SPECIFIC: {"Yes, I have one in mind": "yes", "No, help me search": "no"},
    Step.CATEGORY: {"🏗️ New-build": "new build", "🏡 Resale": "resale"},
    Step.ANYTHING_ELSE: {"Yes, one more thing": "yes", "No, that's all": "no"},
}
HINTS = {
    Step.NAME: "Type your name",
    Step.A_BUDGET: "Your budget, e.g. £1.5m or 950k",
    Step.B_BUDGET: "Your budget, e.g. £1.5m or 950k",
    Step.C_BUDGET: "Your budget, e.g. £1.5m or 950k",
    Step.A_POSTCODE: "Full postcode, e.g. GU5 7AQ",
    Step.B_POSTCODE: "Full postcode, e.g. GU5 7AQ",
    Step.D_POSTCODE: "Full postcode, e.g. GU5 7AQ",
    Step.C_PROPERTY: "Property name or address",
    Step.PHONE: "Your phone number",
    Step.EMAIL: "Your email address",
}
COMMON_QUESTIONS = [
    "Where is your head office?",
    "What are your selling fees?",
    "Do you charge buyers a fee?",
    "When was the company founded?",
]


# Fixed text only. Nothing a visitor types is ever put into this HTML.
HERO = f"""
<div style="background:linear-gradient(135deg,#0F5C4C,#123A31);border-radius:14px;
     padding:18px 22px;margin-bottom:8px;border-bottom:4px solid #C9A44C">
  <div style="color:#FFFFFF;font-size:1.6rem;font-weight:700">🏡 Ashcombe &amp; Rowe Estates</div>
  <div style="color:#D9E7E2;font-size:.9rem;margin-top:4px">
    Buy or sell with confidence · London, Surrey and Oxford</div>
  <div style="display:inline-block;margin-top:10px;padding:4px 12px;border-radius:999px;
       border:1px solid #C9A44C;color:#F3DC9B;font-size:.82rem">📞 {OFFICE_NUMBER}</div>
</div>
"""


@st.cache_resource
def load_bot() -> ChatBot:
    """Built once: data, models and FAQ index are shared by all visitors."""
    return ChatBot(build_deps(), trace_path=TRACE_FILE)


def new_chat(bot: ChatBot) -> None:
    st.session_state.session = bot.new_session()       # its own memory in the graph
    st.session_state.history = [("assistant", bot.greeting, "", [])]
    st.session_state.totals = {"turns": 0, "calls": 0, "tokens": 0, "ms": 0}
    st.session_state.pending = None


def queue(text: str) -> None:
    """A button was clicked: handle its text like a typed message."""
    st.session_state.pending = text


def answer(bot: ChatBot, session: str, message: str) -> None:
    before = bot.details(session)
    reply = bot.send(session, message)
    after = bot.details(session)
    m = bot.last_metrics

    # Homes that appeared in this turn are also drawn as cards
    cards = []
    if after.get("shown_ids") and after.get("shown_ids") != before.get("shown_ids"):
        cards = after["shown_ids"]
    elif after.get("property_id") and after.get("property_id") != before.get("property_id"):
        cards = [after["property_id"]]

    cost = "not set" if m.cost_usd is None else f"\\${m.cost_usd:.6f}"
    debug = (f"step={bot.step(session)} · {m.latency_ms} ms · model calls={m.llm_calls} · "
             f"tokens={m.input_tokens}+{m.output_tokens} · cost={cost}")
    st.session_state.history += [("user", message, "", []), ("assistant", reply, debug, cards)]
    totals = st.session_state.totals
    totals["turns"] += 1
    totals["calls"] += m.llm_calls
    totals["tokens"] += m.input_tokens + m.output_tokens
    totals["ms"] += m.latency_ms


def show_cards(bot: ChatBot, ids: list[str]) -> None:
    """Property cards, filled only from the property file."""
    homes = [bot.listings[i] for i in ids if i in bot.listings]
    for start in range(0, len(homes), 3):
        for column, home in zip(st.columns(3), homes[start:start + 3]):
            with column, st.container(border=True):
                st.markdown(f"**{home.property_name}**")
                st.markdown(f"#### £{home.price_gbp:,}")
                st.caption(f"🛏️ {home.bedrooms} bed · 🛁 {home.bathrooms} bath · {home.property_type}")
                st.caption(f"📍 {home.town}, {home.postcode}")
                status = home.status.replace("_", " ")
                colour = "green" if home.status == "available" else "orange"
                st.markdown(f":{colour}-badge[{status}]")
                with st.popover("Details", use_container_width=True):
                    st.write(home.description)


def write(lines: list[str]) -> None:
    """Bot text. Two spaces keep line breaks; "$" would otherwise start a formula."""
    if lines:
        st.markdown("  \n".join(lines).replace("$", "\\$"))


def show(bot: ChatBot, role: str, text: str, debug: str, cards: list[str], show_debug: bool) -> None:
    with st.chat_message(role, avatar="🏡" if role == "assistant" else "🙂"):
        if role == "user":
            st.text(text)                              # never render visitor input
        else:
            lines = text.split("\n")
            listed = [i for i, line in enumerate(lines) if line.startswith("• ")]
            if cards and listed:       # cards replace the list, and the next question stays below
                write(lines[:listed[0]])
                show_cards(bot, cards)
                write(lines[listed[-1] + 1:])
            else:
                write(lines)
                if cards:
                    show_cards(bot, cards)
        if show_debug and debug:
            st.caption(debug)


def mask(value: str) -> str:
    """Show only the end of a phone number, or the domain of an email."""
    if "@" in value:
        return value[0] + "•••@" + value.split("@", 1)[1]
    return "••••• " + value[-4:]


def show_stages(current: int, finished: bool) -> None:
    """The five stages of an enquiry, with the current one highlighted."""
    st.subheader("🧭 Progress")
    lines = []
    for number, name in enumerate(STAGES):
        if number < current or (finished and number == current):
            lines.append(f"✅ {name}")
        elif number == current:
            lines.append(f"🟢 **{name}**")
        else:
            lines.append(f"⚪ :gray[{name}]")
    st.markdown("  \n".join(lines))


def show_enquiry(bot: ChatBot, details: dict) -> None:
    """What the bot has understood so far."""
    home = bot.listings.get(details.get("property_id"))
    rows = {
        "Name": details.get("name"),
        "Goal": {"buy": "Buying", "sell": "Selling"}.get(details.get("intent")),
        "Home type": {"new_build": "New-build", "resale": "Resale"}.get(details.get("category")),
        "Budget": f"£{details['budget']:,}" if details.get("budget") else None,
        "Postcode": details.get("postcode"),
        "Property": home.property_name if home else None,
        "Phone": mask(details["phone"]) if details.get("phone") else None,
        "Email": mask(details["email"]) if details.get("email") else None,
    }
    st.subheader("📋 Your enquiry")
    filled = {label: value for label, value in rows.items() if value}
    if not filled:
        st.caption("Your details appear here as we chat.")
    if filled:                                         # st.text: visitor input is never rendered
        with st.container(border=True):
            st.text("\n".join(f"{label}: {value}" for label, value in filled.items()))


bot = load_bot()
if "session" not in st.session_state:
    new_chat(bot)
session = st.session_state.session

typed = st.chat_input(
    "This chat has ended" if bot.ended(session) else HINTS.get(bot.step(session), "Type your message"),
    disabled=bot.ended(session), key="message",
)
message = typed or st.session_state.pending
st.session_state.pending = None

st.markdown(HERO, unsafe_allow_html=True)
progress = st.empty()

for item in st.session_state.history:
    show(bot, *item, show_debug=st.session_state.get("show_debug", False))

if message and not bot.ended(session):
    with st.chat_message("user", avatar="🙂"):
        st.text(message)
    with st.spinner("Typing..."):
        answer(bot, session, message)
    st.rerun()                                         # redraw with the new step

step = bot.step(session)
details = bot.details(session)
ended = step is Step.ENDED

if ended:
    qualified = bool(details.get("email"))
    progress.progress(1.0, text="✅ Enquiry sent to our team" if qualified else "Chat closed")
    st.info("Chat ended. Press **Start new chat** to begin again.")
    st.button("Start new chat", type="primary", on_click=new_chat, args=(bot,), key="restart")
else:
    stage = STAGE_OF[step]
    progress.progress((stage + 1) / len(STAGES),
                      text=f"Step {stage + 1} of {len(STAGES)} · {STAGES[stage]}")
    options = QUICK_REPLIES.get(step, {})
    if step is Step.C_WHICH:                           # one button per matching home
        options = {f"{n}. {bot.listings[i].property_name.split(',')[0]}": str(n)
                   for n, i in enumerate(details.get("candidate_ids") or [], 1)}
    if options:
        for column, (label, text) in zip(st.columns(len(options)), options.items()):
            column.button(label, on_click=queue, args=(text,), key=f"quick_{text}",
                          use_container_width=True)

with st.sidebar:
    st.button("➕ New chat", on_click=new_chat, args=(bot,), use_container_width=True, key="new")
    if not ended:
        show_stages(STAGE_OF[step], finished=step is Step.ANYTHING_ELSE)
    elif details.get("email"):
        show_stages(len(STAGES) - 1, finished=True)
    show_enquiry(bot, details)
    if not ended:
        st.subheader("💬 Ask us anything")
        for question in COMMON_QUESTIONS:
            st.button(question, on_click=queue, args=(question,), use_container_width=True,
                      key=f"faq_{question}")
    st.divider()
    if st.toggle("Developer view", key="show_debug", help="Step, time, model calls and tokens"):
        totals = st.session_state.totals
        left, right = st.columns(2)
        left.metric("Turns", totals["turns"])
        right.metric("Model calls", totals["calls"])
        left.metric("Tokens", f"{totals['tokens']:,}")
        right.metric("Avg time", f"{totals['ms'] // max(totals['turns'], 1)} ms")
