"""Check FAQ search with your real keys.

    python -m eval.check_faq          retrieval only (embedding calls)
    python -m eval.check_faq --llm    full answers (one model call per question)
"""

import argparse
import time

from src.config import load_settings
from src.data_loader import load_faqs
from src.llm import get_chat_model, get_embeddings
from src.rag import FaqIndex, answer_faq, make_selector

# (question in a visitor's own words, FAQ id that answers it; None = not in the data)
CASES = [
    ("How long have you been in business?", "FAQ-003"),
    ("Are you regulated by anyone?", "FAQ-007"),
    ("I'd rather talk to a real person", "FAQ-012"),
    ("Where is your Oxford office?", "FAQ-019"),
    ("Which office looks after Weybridge?", "FAQ-021"),
    ("Can I drop in on a Sunday?", "FAQ-029"),
    ("Do buyers have to pay you anything?", "FAQ-032"),
    ("What commission do you take when I sell?", "FAQ-040"),
    ("Do you help people find a flat to rent?", "FAQ-044"),
    ("What do you do with my details?", "FAQ-046"),
    ("Do you sell cars?", None),
    ("What will house prices do next year?", None),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also let the model choose")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds between model calls")
    args = parser.parse_args()

    settings = load_settings()
    index = FaqIndex(load_faqs(), get_embeddings(settings))
    print(f"Vector search: {'on' if index.uses_vectors else 'OFF (check your key)'}")
    select = make_selector(get_chat_model(settings), settings.llm_provider) if args.llm else None

    passed = total = 0
    for question, expected in CASES:
        if args.llm:
            result = answer_faq(question, index, select)
            ok = (expected in result.faq_ids) if expected else not result.found
            shown = ",".join(result.faq_ids) or "not found"
            time.sleep(args.delay)          # stay inside free-tier rate limits
        else:
            if expected is None:
                continue
            ids = [f.faq_id for f in index.search(question)]
            ok, shown = expected in ids, ",".join(ids)
        passed, total = passed + ok, total + 1
        print(f"{'PASS' if ok else 'FAIL'}  {question:45} -> {shown}")
    print(f"\n{passed}/{total} passed")


if __name__ == "__main__":
    main()
