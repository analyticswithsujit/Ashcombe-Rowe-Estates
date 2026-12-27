"""Gemini embeddings against the local model, on the same questions.

    python -m eval.compare_embeddings --delay 5

Part 1: for reworded questions, does search find the right FAQ entry?
Part 2: the full evaluation, once with each.
Writes eval/embedding_comparison.md. Gemini runs last, so eval/results.md holds its result.
"""

import argparse
import dataclasses
import logging
import os
import re
import subprocess
import sys
import time

from src.config import PROJECT_ROOT, load_settings
from src.data_loader import load_faqs
from src.llm import get_embeddings
from src.rag import TOP_K, FaqIndex

OUTPUT = PROJECT_ROOT / "eval" / "embedding_comparison.md"
CHOICES = {"local": "all-MiniLM-L6-v2", "gemini": "gemini-embedding-001"}

# Worded differently from faq.csv on purpose. The set holds every acceptable entry.
QUESTIONS = [
    ("what sort of firm are you", {"001", "002"}),
    ("how long have you been trading", {"003", "002"}),
    ("whereabouts are you based", {"004", "009", "005"}),
    ("do you handle cheaper homes", {"006"}),
    ("are you regulated by anyone", {"007"}),
    ("what number do I ring for the main office", {"008", "012"}),
    ("where can I post you a letter", {"009"}),
    ("how do I write to you online", {"010"}),
    ("when will I hear from someone", {"011"}),
    ("I'd rather talk to a real person", {"012"}),
    ("how many offices have you got", {"013"}),
    ("how do I reach your people in Kew", {"020", "016"}),
    ("who looks after homes in Esher", {"021"}),
    ("can I drop in at the weekend", {"029", "022", "023"}),
    ("are you working on Christmas day", {"030"}),
    ("how can I go and see a house", {"031"}),
    ("will I have to pay anything as a purchaser", {"032"}),
    ("what does off the shelf brand new versus lived in mean", {"033"}),
    ("should my loan be approved before I look around", {"034"}),
    ("know anyone who can help me borrow", {"035"}),
    ("what paperwork is needed to put in a bid", {"036"}),
    ("can I reserve a flat before it is built", {"037"}),
    ("I want you to market my place, what happens first", {"038"}),
    ("do you charge to tell me what my house is worth", {"039"}),
    ("how much commission do you take", {"040"}),
    ("how quickly do homes usually go", {"041"}),
    ("is an energy rating certificate compulsory", {"042"}),
    ("can you help me let out my apartment", {"044"}),
    ("can you advise me on property taxes", {"045"}),
    ("what happens to my information", {"046"}),
    ("I live abroad, can you still help me", {"047"}),
]


def retrieval(name: str, delay: float) -> dict | None:
    settings = load_settings()
    settings = dataclasses.replace(
        settings, embedding_provider=name, embedding_model=CHOICES[name],
        embedding_api_key=settings.embedding_api_key or settings.llm_api_key)
    try:
        index = FaqIndex(load_faqs(), get_embeddings(settings))
    except Exception as error:
        print(f"{name}: could not start ({type(error).__name__}: {error})")
        return None
    if not index.uses_vectors:
        print(f"{name}: vector search could not start")
        return None

    score = {"first": 0, "meaning": 0, "combined": 0, "missed": [], "seconds": 0.0}
    for question, wanted in QUESTIONS:
        ids = {f"FAQ-{number}" for number in wanted}
        try:
            started = time.perf_counter()
            hits = index._store.similarity_search(question, k=TOP_K)    # meaning only
            score["seconds"] += time.perf_counter() - started
        except Exception as error:
            print(f"{name}: search failed ({type(error).__name__}). Try a bigger --delay.")
            return None
        found = [doc.metadata["faq_id"] for doc in hits]
        score["first"] += bool(found) and found[0] in ids
        score["meaning"] += any(i in ids for i in found)
        time.sleep(delay / 5)
        if any(f.faq_id in ids for f in index.search(question)):       # what the bot uses
            score["combined"] += 1
        else:
            score["missed"].append(question)
        time.sleep(delay / 5)
    return score


def full_eval(name: str, delay: float) -> str:
    env = os.environ | {"EMBEDDING_PROVIDER": name, "EMBEDDING_MODEL": CHOICES[name]}
    run = subprocess.run([sys.executable, "-m", "eval.run_eval", "--delay", str(delay)],
                         cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    text = run.stdout + run.stderr
    print(text)
    result = re.search(r"(\d+/\d+) passed", text)
    if not result:
        return "did not finish"
    warned = "Vector search" in text or "No embeddings" in text
    return result.group(1) + (" (vector search was off, so not valid)" if warned else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    total = len(QUESTIONS)
    rows, missed = [], []
    for name, model in CHOICES.items():
        print(f"\n===== {name}: retrieval =====")
        r = retrieval(name, args.delay)
        print(f"\n===== {name}: full evaluation =====")
        passed = full_eval(name, args.delay)
        if r:
            rows.append(f"| {model} | {r['first']}/{total} | {r['meaning']}/{total} | "
                        f"{r['combined']}/{total} | {1000 * r['seconds'] / total:.0f} ms | {passed} |")
            missed += [f"- {name}: {question}" for question in r["missed"]]
        else:
            rows.append(f"| {model} | not run | not run | not run | - | {passed} |")

    report = "\n".join([
        "# Embedding comparison", "",
        f"{total} reworded FAQ questions, then the full evaluation.", "",
        f"| Model | Right entry first | Right entry in top {TOP_K} (meaning only) | "
        f"In top {TOP_K} (with keywords) | Search time | Evaluation |",
        "|---|---|---|---|---|---|", *rows, "",
        "## Questions where the bot's search missed", *(missed or ["None."]), ""])
    OUTPUT.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
