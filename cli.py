"""Chat with the bot in the terminal.

    python cli.py            normal chat
    python cli.py --debug    also show the step, time, model calls and tokens
"""

import argparse
import logging

from src.chat import ChatBot, build_deps
from src.observability import TRACE_FILE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")

    bot = ChatBot(build_deps(), trace_path=TRACE_FILE)
    session = bot.new_session()
    print(f"Bot: {bot.greeting}   (type 'bye' to stop)")
    while not bot.ended(session):
        try:
            message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        print(f"Bot: {bot.send(session, message)}")
        if args.debug:
            m = bot.last_metrics
            print(f"     [step={bot.step(session)} {m.latency_ms}ms calls={m.llm_calls} "
                  f"tokens={m.input_tokens}+{m.output_tokens} cost=${m.cost_usd}]")


if __name__ == "__main__":
    main()
