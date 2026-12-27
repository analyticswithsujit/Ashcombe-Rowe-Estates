"""Run scripted conversations against the real model and report the pass rate.

    python -m eval.run_eval --delay 5

Writes eval/results.md: pass rate, model calls, tokens and time.
"""

import argparse
import dataclasses
import logging
import tempfile
import time
from datetime import date
from pathlib import Path

from src.chat import ChatBot, build_deps
from src.config import PROJECT_ROOT, load_settings

RESULTS = PROJECT_ROOT / "eval" / "results.md"

HI = ["Hi", "Asha"]
BUY = HI + ["buy", "no"]
NEW = BUY + ["new build"]
RESALE = BUY + ["resale"]
CONTACT = ["07700 900123", "asha@example.com"]

# (group, title, messages, text in the last reply, final step)
CASES = [
    ("flow", "A: new-build found", NEW + ["2m", "GU5 7AQ"], "Here is what I found", "e1_phone"),
    ("flow", "M1: budget too low", NEW + ["900k"], "under £1 million", "ended"),
    ("flow", "M2: postcode not listed", NEW + ["2m", "SW1A 1AA"], "don't cater to the postcode", "ended"),
    ("flow", "M3: nothing available", NEW + ["5m", "GU5 5EG"], "no available homes", "ended"),
    ("flow", "B: resale below £1m allowed", RESALE + ["500k", "GU1 9QZ"], "no available homes", "ended"),
    ("flow", "C: sold property", HI + ["buy", "yes", "120 Tregunter Road"], "that one's gone", "c5_budget"),
    ("flow", "C: two with one name", HI + ["buy", "yes", "The Old Rectory"], "more than one", "c2_which_one"),
    ("flow", "D: seller covered", HI + ["sell", "GU1 3YD"], "phone number", "e1_phone"),
    ("flow", "D: seller not covered", HI + ["sell", "GU1 1FU"], "don't cater to the postcode", "ended"),
    ("flow", "E: full lead", HI + ["sell", "GU1 3YD"] + CONTACT, "within 24 hours", "e3_anything_else"),
    ("flow", "E: start again", HI + ["sell", "GU1 3YD"] + CONTACT + ["yes"], "How can I help you?", "buy_sell"),
    ("flow", "E: goodbye", HI + ["sell", "GU1 3YD"] + CONTACT + ["no"], "Goodbye", "ended"),
    ("language", "budget in words", NEW + ["a couple of million"], "Postcode", "a3_postcode"),
    ("language", "budget, spoken", NEW + ["two and a half million"], "Postcode", "a3_postcode"),
    ("language", "sell, said differently", HI + ["I'd like to get rid of my house"], "postcode", "d1_postcode"),
    ("language", "new-build, described", BUY + ["one nobody has lived in yet"], "budget", "a1_budget"),
    ("language", "no, said differently", HI + ["buy", "I am just browsing around"], "new-build or a resale", "category"),
    ("faq", "selling fee", HI + ["how much commission do you take when I sell?"], "1.5%", "buy_sell"),
    ("faq", "buyer fee", HI + ["do buyers have to pay you anything?"], "do not charge buyers", "buy_sell"),
    ("faq", "rentals", HI + ["can I rent a flat through you?"], "lettings", "buy_sell"),
    ("faq", "Sunday", HI + ["is any office open on a sunday?"], "Chelsea", "buy_sell"),
    ("faq", "mid-flow, then resume", NEW + ["are viewings something I can book?"], "What is your budget?", "a1_budget"),
    ("faq", "unknown answer", HI + ["what is your refund policy?"], "020 7946 0100", "buy_sell"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=0, help="seconds between cases")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    settings = load_settings()
    deps = build_deps(settings)
    model = f"{settings.llm_provider} / {settings.llm_model}" if deps.route else "none (rules only)"
    search = (f"{settings.embedding_provider} / {settings.embedding_model}"
              if deps.faq_index.uses_vectors else "off (keywords only)")
    print("Model:", model)
    print("Embeddings:", search)

    scores: dict[str, list[bool]] = {}
    failures, times = [], []
    calls = tokens_in = tokens_out = 0
    for group, title, messages, expected, final_step in CASES:
        with tempfile.TemporaryDirectory() as folder:
            bot = ChatBot(dataclasses.replace(deps, leads_path=Path(folder) / "leads.jsonl"))
            session = bot.new_session()
            reply = ""
            for message in messages:
                reply = bot.send(session, message)
                m = bot.last_metrics
                times.append(m.latency_ms)
                calls += m.llm_calls
                tokens_in += m.input_tokens
                tokens_out += m.output_tokens
            step = str(bot.step(session))
        ok = expected.lower() in reply.lower() and step == final_step
        scores.setdefault(group, []).append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {group:9}{title}")
        if not ok:
            failures.append(f"- {title}: step `{step}`, reply: {reply[:160]!r}")
            print(f"      step={step} reply={reply[:200]!r}")
        time.sleep(args.delay)

    passed = sum(sum(v) for v in scores.values())
    times.sort()
    lines = [
        "# Evaluation results", "",
        f"- Date: {date.today()}", f"- Model: {model}", f"- Embeddings: {search}",
        f"- Passed: **{passed}/{len(CASES)}**",
        *[f"  - {group}: {sum(v)}/{len(v)}" for group, v in scores.items()],
        f"- Turns: {len(times)}, model calls: {calls}",
        f"- Tokens: {tokens_in} in, {tokens_out} out (chat model only, embeddings not counted)",
        f"- Time per turn: median {times[len(times) // 2]} ms, slowest {times[-1]} ms",
        "", "## Failures", *(failures or ["None."]), "",
    ]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{passed}/{len(CASES)} passed. Saved to eval/results.md")


if __name__ == "__main__":
    main()
