"""Command-line interface for the Amity University Bengaluru College LLM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from amity_llm import CollegeLLM, Settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amity University Bengaluru — College LLM CLI"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="",
        help="Run a single question and exit.",
    )
    args = parser.parse_args()

    assistant = CollegeLLM(Settings.from_env())
    print(
        f"[{assistant.settings.college_name} | provider={assistant.backend.provider_name} | "
        f"chunks={len(assistant.chunks)}]"
    )

    if args.query:
        res = assistant.ask(args.query)
        print("\n" + res.answer)
        if res.citations:
            print("\nSources:")
            for c in res.citations:
                print(f"  - {c.source_file} :: {c.section} (score={c.score})")
        return

    print("Type 'exit' or 'quit' to stop.\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        res = assistant.ask(user_input, history=history)
        print(f"\nAssistant:\n{res.answer}")
        if res.citations:
            print("\nSources: " + ", ".join(f"{c.source_file} ({c.section})" for c in res.citations))
        print()
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": res.answer})


if __name__ == "__main__":
    main()
