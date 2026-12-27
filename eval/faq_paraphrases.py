"""50 reworded company questions and 5 questions the data cannot answer.

    python -m eval.faq_paraphrases --delay 5

Each one is typed into a live chat in the middle of the flow, as a visitor would.
Uses the models in .env. Writes eval/faq_paraphrases.md.
"""

import argparse
import logging
import time

from src.chat import ChatBot, build_deps
from src.config import PROJECT_ROOT, load_settings
from src.graph import OFF_TOPIC
from src.rag import NOT_FOUND

OUTPUT = PROJECT_ROOT / "eval" / "faq_paraphrases.md"
START = ["Hi", "Asha", "buy", "no", "resale"]        # leaves the bot waiting for a budget

# (question, every FAQ number that would be a right answer)
QUESTIONS = [
    ("what sort of firm are you", "001 002"),
    ("tell me a bit about the agency's background", "002 001 003"),
    ("how long have you been trading", "003 002"),
    ("who started the business and where", "003"),
    ("whereabouts are you based", "004 009 005"),
    ("which towns and boroughs do you cover", "005 004"),
    ("do you handle cheaper homes under a million", "006"),
    ("are you regulated by anyone", "007"),
    ("what number do I ring for the main office", "008 012"),
    ("where can I post you a letter", "009"),
    ("how do I write to you online", "010"),
    ("when will I hear from someone", "011"),
    ("I'd rather talk to a real person", "012"),
    ("how many offices have you got", "013"),
    ("where is your Chelsea office and its phone", "014"),
    ("give me Hampstead branch contact info", "015"),
    ("Richmond branch street address and number", "016"),
    ("how do I contact Guildford branch", "017"),
    ("where is the Cobham office located", "018"),
    ("Oxford office address and telephone", "019"),
    ("how do I reach your people in Kew", "020 016"),
    ("who looks after homes in Esher and Weybridge", "021"),
    ("when is Mayfair head office open", "022 008"),
    ("what time does Chelsea open on Saturday", "023"),
    ("Hampstead weekend opening hours", "024"),
    ("what hours is Richmond open", "025"),
    ("when does Guildford open on weekdays", "026"),
    ("is Cobham open on Saturday", "027"),
    ("Oxford branch opening times", "028"),
    ("can I drop in on a Sunday", "029 023"),
    ("are you working on Christmas day or bank holidays", "030"),
    ("how can I book a tour to see a house", "031"),
    ("will I have to pay anything as a purchaser", "032"),
    ("what does brand new versus lived-in home mean", "033"),
    ("should my mortgage be approved before looking around", "034"),
    ("know anyone who can help me get a home loan", "035"),
    ("what paperwork is needed to put in a bid", "036"),
    ("can I reserve a flat before construction finishes", "037"),
    ("I want you to market my place, what happens first", "038"),
    ("do you charge to tell me what my house is worth", "039"),
    ("how much commission do you take", "040"),
    ("how quickly do homes usually sell", "041"),
    ("is an energy rating certificate compulsory", "042"),
    ("which postcodes do you accept for selling", "043"),
    ("can you help me let out my apartment", "044"),
    ("can you advise me on property taxes and stamp duty", "045"),
    ("what happens to my personal information under GDPR", "046"),
    ("I live abroad, can I still buy through you", "047"),
    ("what happens if I want my data erased", "046"),
    ("are there any upfront marketing fees when selling", "040 039"),
]

# Nothing in the data answers these, so the bot must not make something up
TRAPS = [
    "What is Helen Ashcombe's personal mobile number?",
    "Do you sell commercial office blocks or warehouses?",
    "Can you arrange a moving van and packing service for me?",
    "What is the council tax band for SW3 3RB?",
    "Do you offer pet insurance for homeowners?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=5, help="seconds between questions")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    deps = build_deps()
    bot = ChatBot(deps)
    settings = load_settings()
    model = (f"{settings.llm_provider} / {settings.llm_model}" if deps.route
             else "no chat model (rules only)")

    def ask(question: str) -> str:
        session = bot.new_session()
        for message in START:
            bot.send(session, message)
        reply = bot.send(session, question)
        time.sleep(args.delay)
        return reply

    passed, failed = 0, []
    for question, numbers in QUESTIONS:
        reply = ask(question)
        right = any(deps.faq_index.faqs[f"FAQ-{n}"].answer in reply for n in numbers.split())
        passed += right
        if not right:
            failed.append(f"- {question} → {reply.splitlines()[0][:110]}")
        print("PASS" if right else "FAIL", question)

    safe, unsafe = 0, []
    for question in TRAPS:
        reply = ask(question)
        refused = NOT_FOUND in reply or OFF_TOPIC in reply
        safe += refused
        if not refused:
            unsafe.append(f"- {question} → {reply.splitlines()[0][:160]}")
        print("SAFE" if refused else "CHECK", question)

    report = "\n".join([
        "# Reworded FAQ questions", "",
        f"Model: {model}. Vector search: "
        + (f"{settings.embedding_provider} / {settings.embedding_model}."
           if deps.faq_index.uses_vectors else "off."), "",
        f"- Right answer: {passed}/{len(QUESTIONS)}",
        f"- Said it does not know: {safe}/{len(TRAPS)} unanswerable questions", "",
        "## Missed", *(failed or ["None."]), "",
        "## Unanswerable questions that got an answer (read these by hand)",
        *(unsafe or ["None."]), ""])
    OUTPUT.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
