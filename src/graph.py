"""The flowchart as a LangGraph state machine.

Each visitor message is one run of the graph:

    guard -> side_questions -> collect -> one lane node -> (contact)

guard           ended, goodbye, or an attempt to change the rules
side_questions  answer FAQ and property questions, keep the rest
collect         read the answer to the current question into the state
start / lane_a / lane_b / lane_c / lane_d
                ask the next missing thing, or run the check
contact         lane E: phone, email, save the lead

The checkpointer keeps the state between messages, so after a side question the
bot carries on from the same step.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from src import nlu
from src.data_loader import Property
from src.leads import LEADS_FILE, Lead, save_lead
from src.lookups import choose_from, describe, find_property, full_address
from src.parsers import (
    mask_pii,
    parse_budget,
    parse_email,
    parse_phone,
    parse_postcode,
    unclear_amount,
    valid_budget,
)
from src.rag import NOT_FOUND, FaqIndex, Selector, answer_faq, for_seller
from src.rules import (
    OFFICE_NUMBER,
    Decision,
    Outcome,
    closing_message,
    is_available,
    meets_new_build_minimum,
    qualify_new_build,
    qualify_resale,
    qualify_seller,
)
from src.state import ChatState, Step

logger = logging.getLogger(__name__)

# Exact wording from the flowchart
GREETING = "How may I help you?"
QUESTIONS = {
    Step.OPENING: GREETING,
    Step.NAME: "Can I get your name?",
    Step.BUY_SELL: "Are you looking to buy or sell?",
    Step.SPECIFIC: "Do you have a specific property in mind?",
    Step.CATEGORY: "Are you looking for a new-build or a resale home?",
    Step.A_BUDGET: "What is your budget?",
    Step.A_POSTCODE: "Postcode of your location of interest?",
    Step.B_BUDGET: "What is your budget?",
    Step.B_POSTCODE: "Postcode of your location of interest?",
    Step.C_PROPERTY: "Which property is it?",
    Step.C_WHICH: "Which one do you mean?",
    Step.C_BUDGET: "Sorry, that one's gone. I can help you find a similar home. What's your budget?",
    Step.D_POSTCODE: "What is your postcode?",
    Step.PHONE: "Can I get your phone number?",
    Step.EMAIL: "Can I get your email address?",
    Step.ANYTHING_ELSE: ("Someone will get in touch within 24 hours via phone or email. "
                         "Is there anything else I can help you with?"),
}
_RETRY = {
    Step.NAME: "Sorry, I didn't catch your name.",
    Step.A_BUDGET: "Sorry, I didn't understand the amount. Please give one figure in pounds, for example £1.5m or 950k.",
    Step.B_BUDGET: "Sorry, I didn't understand the amount. Please give one figure in pounds, for example £1.5m or 950k.",
    Step.C_BUDGET: "Sorry, I didn't understand the amount. Please give one figure in pounds, for example £1.5m or 950k.",
    Step.A_POSTCODE: "Please give the full postcode, for example GU5 7AQ.",
    Step.B_POSTCODE: "Please give the full postcode, for example GU5 7AQ.",
    Step.D_POSTCODE: "Please give the full postcode, for example GU5 7AQ.",
    Step.PHONE: "That doesn't look like a phone number. Our team needs it to contact you.",
    Step.EMAIL: "That doesn't look like an email address.",
}
_MONEY_WORDS = re.compile(r"budget|£|\d\s*(?:k|m|million|thousand)\b")
_ASKS_ABOUT_US = re.compile(r"(?:do|does|are|what|why|how much)\b.*\byou\b")
_YOUR = re.compile(r"\byour\b")
_MINE = re.compile(r"\b(?:i|my|me)\b")
GOODBYE = "Thank you for chatting with us. Goodbye."
ENDED_MESSAGE = f"This chat has ended. For anything else, please call {OFFICE_NUMBER}."
OFF_TOPIC = ("Sorry, I can only help with buying or selling a home with Ashcombe & Rowe.")
_STATUS_WORDS = {"available": "available", "under_offer": "under offer", "sold": "sold"}
# Cleared when the visitor starts again after E3 (name and contact details are kept)
_JOURNEY_KEYS = ("intent", "specific", "category", "budget", "postcode", "property_id",
                 "candidate_ids", "misses", "shown_ids", "journey")


@dataclass
class Deps:
    """Everything the graph needs. The three model functions may be None."""

    properties: list[Property]
    seller_postcodes: frozenset[str]
    faq_index: FaqIndex
    select_faq: Selector | None = None
    route: Callable | None = None       # tools.make_router
    extract: Callable | None = None     # tools.make_extractor
    leads_path: Path = LEADS_FILE


def _safe(function, *args):
    """Run a model call. If it fails, carry on with the plain rules."""
    if function is None:
        return None
    try:
        return function(*args)
    except Exception as error:
        logger.warning("Model call failed: %s: %.200s", type(error).__name__, error)
        return None


def build_graph(deps: Deps):
    by_id = {p.property_id: p for p in deps.properties}

    def details(prop: Property) -> str:
        return (f"{prop.property_name} ({prop.postcode}) is a {prop.bedrooms}-bedroom "
                f"{prop.property_type.lower()} priced at £{prop.price_gbp:,}. "
                f"It is {_STATUS_WORDS[prop.status]}.")

    def _about_a_home(text: str) -> bool:
        """A postcode, buy or sell, or a named property: not an off-topic message."""
        return bool(parse_postcode(text) or nlu.intent(text)
                    or find_property(deps.properties, text))

    # ---------------------------------------------------------------- guard

    def guard(state: ChatState) -> dict:
        text = state["message"].strip()
        fresh = {"replies": [], "answer": "", "stop": False, "qualified": False}
        step = state.get("step", Step.OPENING)
        if step is Step.ENDED:
            return fresh | {"replies": [ENDED_MESSAGE], "stop": True}
        if nlu.is_goodbye(text):
            return fresh | {"replies": [GOODBYE], "step": Step.ENDED, "stop": True}
        if nlu.is_injection(text) or (nlu.is_off_topic(text) and not _about_a_home(text)):
            return fresh | {"replies": [OFF_TOPIC, QUESTIONS[step]], "stop": True}
        if not text:
            return fresh | {"replies": [QUESTIONS[step]], "stop": True}
        return fresh | {"step": step, "answer": text}

    # ------------------------------------------------------- side questions

    def answer_question(question: str, role: str | None = None) -> str | None:
        """Reply from the property file or faq.csv. None if neither knows."""
        homes = find_property(deps.properties, question)
        choice = None
        if not 0 < len(homes) <= 5:
            choice = _safe(deps.route, mask_pii(question))
            homes = []
            if choice and choice.name == "lookup_property":
                homes = find_property(deps.properties, choice.argument)
            if choice and choice.name == "none":
                return None
        if 0 < len(homes) <= 5:
            return " ".join(details(p) for p in homes)
        if choice and choice.name == "lookup_property":
            return None
        if role == "sell":
            question = for_seller(question)
        answer = answer_faq(question, deps.faq_index, deps.select_faq)
        return answer.text if answer.found else None

    def side_questions(state: ChatState) -> dict:
        step = state["step"]
        sentences = nlu.split_sentences(state["answer"])
        replies, rest = [], []
        role = nlu.intent(state["answer"]) or state.get("intent")
        for sentence in sentences:
            # A property named in the first message goes to lane C instead
            names_property = (step is Step.OPENING and nlu.intent(sentence) != "sell"
                              and find_property(deps.properties, sentence))
            if not nlu.is_question(sentence) or names_property:
                rest.append(sentence)
                continue
            found = answer_question(sentence, role)
            if found:
                replies.append(found)
            elif parse_budget(sentence) is not None and nlu.asks_about_rules(sentence):
                replies.append(NOT_FOUND)         # never read it as their budget
            elif _has_value(step, sentence):     # "Is £2m enough?"
                rest.append(sentence)
            elif sentence.endswith("?") or (step is Step.ANYTHING_ELSE
                                             and nlu.yes_no(sentence) is None):
                replies.append(NOT_FOUND)
            else:
                rest.append(sentence)
        answer = " ".join(rest)
        update = {"replies": replies, "answer": answer}
        if not answer:                           # only a question: ask ours again
            if step is Step.OPENING:
                update |= {"step": Step.NAME, "replies": replies + [QUESTIONS[Step.NAME]]}
            else:
                update["replies"] = replies + [QUESTIONS[step]]
            update["stop"] = True
        return update

    def _about_the_agency(text: str) -> bool:
        """"your selling fees" asks about us; "sell your way, my house" does not."""
        low = text.lower()
        return bool(_YOUR.search(low)) and not _MINE.search(low)

    def _has_value(step: Step, text: str) -> bool:
        """Does the text contain what the current step is waiting for?"""
        if step in (Step.A_BUDGET, Step.B_BUDGET, Step.C_BUDGET):
            return parse_budget(text) is not None
        if step in (Step.A_POSTCODE, Step.B_POSTCODE, Step.D_POSTCODE):
            return parse_postcode(text) is not None
        if step in (Step.PHONE, Step.EMAIL):
            return parse_phone(text) is not None or parse_email(text) is not None
        # "Do you sell boats?" and "so what are your selling fees" are not "sell"
        if _ASKS_ABOUT_US.match(text.lower()) or _about_the_agency(text):
            return False
        return (nlu.intent(text) is not None or nlu.category(text) is not None
                or bool(find_property(deps.properties, text)))

    # -------------------------------------------------------------- collect

    def read_slots(state: ChatState, text: str) -> dict:
        """Plain rules. Returns only what was understood."""
        step = state["step"]
        found: dict = {}
        wanted = nlu.intent(text)
        kind = nlu.category(text)

        if step is Step.OPENING:
            if wanted:
                found["intent"] = wanted
            if wanted != "sell":
                homes = find_property(deps.properties, text)
                if homes:
                    found |= {"intent": "buy", "specific": True} | pick(homes)
            if kind and "property_id" not in found:
                found |= {"intent": "buy", "category": kind, "specific": False}

        elif step is Step.NAME:
            person = nlu.name(text)
            if person:
                found["name"] = person
            if wanted:
                found["intent"] = wanted

        elif step is Step.BUY_SELL:
            if wanted:
                found["intent"] = wanted
            if kind:
                found |= {"intent": "buy", "category": kind, "specific": False}

        elif step is Step.SPECIFIC:
            homes = find_property(deps.properties, text)
            if kind:
                found |= {"category": kind, "specific": False}
            elif homes:
                found |= {"specific": True} | pick(homes)
            elif nlu.has_nothing_in_mind(text):
                found["specific"] = False
            elif (reply := nlu.yes_no(text)) is not None:
                found["specific"] = reply

        elif step is Step.CATEGORY:
            if kind:
                found["category"] = kind

        elif step in (Step.A_BUDGET, Step.B_BUDGET, Step.C_BUDGET):
            amount = parse_budget(text)
            if amount is not None:
                found["budget"] = amount

        elif step in (Step.A_POSTCODE, Step.B_POSTCODE, Step.D_POSTCODE):
            postcode = parse_postcode(text)
            if postcode:
                found["postcode"] = postcode
            elif step is not Step.D_POSTCODE and (amount := parse_budget(text)) is not None:
                found["budget"] = amount       # "actually my budget is 2m"

        elif step is Step.C_PROPERTY:
            homes = find_property(deps.properties, text)
            if homes:
                found |= pick(homes)
            elif text:
                found["misses"] = state.get("misses", 0) + 1

        elif step is Step.C_WHICH:
            found |= choose(state, text)

        elif step in (Step.PHONE, Step.EMAIL):
            phone, email = parse_phone(text), parse_email(text)
            if phone:
                found["phone"] = phone
            if email:
                found["email"] = email
            if postcode := parse_postcode(text):
                found["postcode"] = postcode   # they corrected the area
            # or the budget. Needs "budget", "£" or a unit, so a phone number never counts
            if not phone and _MONEY_WORDS.search(text.lower()):
                if (amount := parse_budget(text)) is not None:
                    found["budget"] = amount

        # Keep a budget or postcode given early, so we don't ask for it again
        if step in (Step.OPENING, Step.NAME, Step.BUY_SELL, Step.SPECIFIC, Step.CATEGORY):
            if (amount := parse_budget(text)) is not None:
                found["budget"] = amount
            if postcode := parse_postcode(text):
                found["postcode"] = postcode

        return found

    def pick(homes: list[Property]) -> dict:
        if len(homes) == 1:
            return {"property_id": homes[0].property_id, "candidate_ids": []}
        return {"candidate_ids": [p.property_id for p in homes]}

    def choose(state: ChatState, text: str) -> dict:
        """Lane C: the visitor picks from the list, by number or by street."""
        homes = [by_id[i] for i in state["candidate_ids"]]
        number = text.strip().rstrip(".")
        if number.isdigit() and 1 <= int(number) <= len(homes):
            return pick([homes[int(number) - 1]])
        narrowed = choose_from(homes, text)
        if len(narrowed) == 1:
            return pick(narrowed)
        return {"misses": state.get("misses", 0) + 1, "candidate_ids": []}

    def switches(state: ChatState, text: str) -> dict:
        """The visitor changes their mind in the middle of a journey."""
        if state["step"] in (Step.OPENING, Step.NAME, Step.BUY_SELL) or not nlu.is_switch(text):
            return {}
        wanted, kind = nlu.intent(text), nlu.category(text)
        if wanted and wanted != state.get("intent"):
            cleared = {key: None for key in _JOURNEY_KEYS}
            return cleared | {"intent": wanted, "category": kind,
                              "specific": False if kind else None}
        if kind and state.get("category") and kind != state["category"]:
            return {"category": kind, "journey": None}   # check again
        return {}

    def collect(state: ChatState) -> dict:
        step, text = state["step"], state["answer"]

        if step is Step.ANYTHING_ELSE:
            return after_contact(state, text)

        if changed := switches(state, text):
            return changed

        found = read_slots(state, text)
        # The first message and lane C free text need no help from the model
        if not found and step not in (Step.OPENING, Step.C_PROPERTY, Step.C_WHICH,
                                      Step.PHONE, Step.EMAIL, Step.A_POSTCODE,
                                      Step.B_POSTCODE, Step.D_POSTCODE):
            found = from_model(step, text)

        update = dict(found)
        if step is Step.OPENING:
            update["step"] = Step.NAME
        elif not found:
            nothing_to_say = not state["replies"] and step in _RETRY
            # "Oxford branch opening times" has no question word, but the data can answer it
            if (not state["replies"] and step not in (Step.NAME, Step.C_PROPERTY, Step.C_WHICH)
                    and len(text.split()) > 2 and (info := answer_question(text, state.get("intent")))):
                update["replies"] = [info]
            elif nothing_to_say:
                # "how long have you been trading" is a question, not a badly typed amount
                asked = nlu.is_question(text) and re.search(r"\byour?\b", text.lower())
                update["replies"] = state["replies"] + [NOT_FOUND if asked else _RETRY[step]]
        return update

    def from_model(step: Step, text: str) -> dict:
        data = _safe(deps.extract, mask_pii(text), QUESTIONS[step])
        if data is None:
            return {}
        if step is Step.NAME:
            return {"name": data.name} if data.name else {}
        if step is Step.BUY_SELL:
            return {"intent": data.intent} if data.intent else {}
        if step is Step.SPECIFIC:
            return {"specific": data.yes_no} if data.yes_no is not None else {}
        if step is Step.CATEGORY:
            return {"category": data.category} if data.category else {}
        # The model must not bring back an amount our rules rejected
        amount = data.budget_gbp
        if not amount or unclear_amount(text) or not valid_budget(amount):
            return {}
        return {"budget": amount}

    def after_contact(state: ChatState, text: str) -> dict:
        """E3: yes -> reassist, no -> goodbye."""
        wanted, kind = nlu.intent(text), nlu.category(text)
        reply = nlu.yes_no(text)
        if _about_the_agency(text):              # not the start of a new journey
            wanted = kind = None
        if reply is False and not (wanted or kind):
            return {"replies": state["replies"] + [GOODBYE], "step": Step.ENDED, "stop": True}
        # "your opening hours please" is a question, although it reads like a yes
        if (not (wanted or kind) and reply is not False and not state["replies"]
                and len(text.split()) > 2 and (found := answer_question(text))):
            return {"replies": [found, QUESTIONS[Step.ANYTHING_ELSE]], "stop": True}
        if reply is None and not (wanted or kind):
            unknown = [NOT_FOUND] if _about_the_agency(text) and not state["replies"] else []
            return {"replies": state["replies"] + unknown + [QUESTIONS[Step.ANYTHING_ELSE]],
                    "stop": True}
        cleared = {key: None for key in _JOURNEY_KEYS}
        if wanted or kind:
            return cleared | {"intent": wanted or "buy", "category": kind,
                              "specific": False if kind else None}
        return cleared | {"replies": state["replies"] + ["How can I help you?"],
                          "step": Step.BUY_SELL, "stop": True}

    # ---------------------------------------------------------------- lanes

    def ask(state: ChatState, step: Step, prefix: str = "", **extra) -> dict:
        question = QUESTIONS[step]
        replies = state["replies"] + ([prefix] if prefix else [])
        return {"replies": replies + [question], "step": step, **extra}

    def close(state: ChatState, outcome: Outcome) -> dict:
        """M1, M2 or M3. No contact details are collected."""
        return {"replies": state["replies"] + [closing_message(outcome)], "step": Step.ENDED}

    def passed(state: ChatState, decision: Decision, journey: str) -> dict:
        lines = [f"Here is what I found, {state['name']}:"]
        lines += [f"• {describe(p)}" for p in decision.matches]
        return {"replies": state["replies"] + ["\n".join(lines)], "qualified": True,
                "journey": journey, "shown_ids": [p.property_id for p in decision.matches]}

    def start(state: ChatState) -> dict:
        """Name, buy or sell, specific property, new-build or resale."""
        if not state.get("name"):
            return ask(state, Step.NAME)
        if not state.get("intent"):
            thanks = f"Thanks, {state['name']}." if state["step"] is Step.NAME else ""
            return ask(state, Step.BUY_SELL, thanks)
        if state.get("specific") is None and not state.get("category"):
            return ask(state, Step.SPECIFIC)
        return ask(state, Step.CATEGORY)

    def lane_a(state: ChatState) -> dict:
        if state.get("budget") is None:
            return ask(state, Step.A_BUDGET)
        if not meets_new_build_minimum(state["budget"]):
            return close(state, Outcome.M1)
        if not state.get("postcode"):
            return ask(state, Step.A_POSTCODE)
        decision = qualify_new_build(deps.properties, state["budget"], state["postcode"])
        return passed(state, decision, "new_build") if decision.qualified else close(state, decision.outcome)

    def lane_b(state: ChatState) -> dict:
        if state.get("budget") is None:
            return ask(state, Step.B_BUDGET)
        if not state.get("postcode"):
            return ask(state, Step.B_POSTCODE)
        decision = qualify_resale(deps.properties, state["postcode"])
        return passed(state, decision, "resale") if decision.qualified else close(state, decision.outcome)

    def lane_c(state: ChatState) -> dict:
        if state.get("property_id"):
            prop = by_id[state["property_id"]]
            if is_available(prop):
                return {"replies": state["replies"] + [details(prop)], "qualified": True,
                        "journey": "specific_property", "shown_ids": [prop.property_id]}
            # Sold or under offer: re-qualify through lane A or B
            return ask(state, Step.C_BUDGET, f"{prop.property_name} is {_STATUS_WORDS[prop.status]}.",
                       category=prop.listing_category, specific=False,
                       property_id=None, budget=None, postcode=None)
        if candidates := state.get("candidate_ids"):
            listing = "\n".join(
                f"{n}. {full_address(by_id[i])}"
                for n, i in enumerate(candidates[:5], start=1))
            if len(candidates) > 5:
                listing += "\nThere are more. You can also give me the house number or name."
            return ask(state, Step.C_WHICH, f"I found more than one:\n{listing}")
        misses = state.get("misses", 0)
        if misses >= 2:
            return ask(state, Step.CATEGORY, "I still couldn't find that property.", specific=False)
        if misses == 1:
            return ask(state, Step.C_PROPERTY,
                       "Sorry, I couldn't find it. Please give the name or address once more.")
        return ask(state, Step.C_PROPERTY)

    def lane_d(state: ChatState) -> dict:
        if not state.get("postcode"):
            return ask(state, Step.D_POSTCODE)
        decision = qualify_seller(deps.seller_postcodes, state["postcode"])
        if not decision.qualified:
            return close(state, decision.outcome)
        return {"qualified": True, "journey": "seller"}

    def contact(state: ChatState) -> dict:
        """Lane E. Reached only by a qualified visitor."""
        if not state.get("phone"):
            return ask(state, Step.PHONE)
        if not state.get("email"):
            return ask(state, Step.EMAIL)
        save_lead(Lead(
            name=state["name"], phone=state["phone"], email=state["email"],
            journey=state["journey"], postcode=state.get("postcode"),
            budget=state.get("budget"), property_ids=state.get("shown_ids") or [],
        ), deps.leads_path)
        return ask(state, Step.ANYTHING_ELSE, f"Thank you, {state['name']}.")

    # -------------------------------------------------------------- routing

    def which_lane(state: ChatState) -> str:
        if state.get("stop"):
            return END
        # Already qualified and now giving contact details
        if state["step"] in (Step.PHONE, Step.EMAIL) and state.get("journey"):
            if not _details_changed(state):
                return "contact"
        if not state.get("name") or not state.get("intent"):
            return "start"
        if state["intent"] == "sell":
            return "lane_d"
        if state.get("specific"):
            return "lane_c"
        if state.get("category") == "new_build":
            return "lane_a"
        if state.get("category") == "resale":
            return "lane_b"
        return "start"

    def _details_changed(state: ChatState) -> bool:
        """A new postcode or budget means the check must run again."""
        answer = state.get("answer", "")
        if parse_postcode(answer):
            return True
        return bool(_MONEY_WORDS.search(answer.lower())) and parse_phone(answer) is None

    graph = StateGraph(ChatState)
    for node_name, node in [("guard", guard), ("side_questions", side_questions),
                            ("collect", collect), ("start", start), ("lane_a", lane_a),
                            ("lane_b", lane_b), ("lane_c", lane_c), ("lane_d", lane_d),
                            ("contact", contact)]:
        graph.add_node(node_name, node)

    lanes = ["start", "lane_a", "lane_b", "lane_c", "lane_d", "contact"]
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", lambda s: END if s["stop"] else "side_questions",
                                ["side_questions", END])
    graph.add_conditional_edges("side_questions", lambda s: END if s.get("stop") else "collect",
                                ["collect", END])
    graph.add_conditional_edges("collect", which_lane, lanes + [END])
    for lane in ["lane_a", "lane_b", "lane_c", "lane_d"]:
        graph.add_conditional_edges(
            lane, lambda s: "contact" if s.get("qualified") else END, ["contact", END])
    graph.add_edge("start", END)
    graph.add_edge("contact", END)
    # Tell the checkpointer that our Step type is safe to restore
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("src.state", "Step")])
    return graph.compile(checkpointer=MemorySaver(serde=serde))
