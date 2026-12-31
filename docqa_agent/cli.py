"""Command-line interface: ask, list, stats, demo and interactive chat."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import detect_provider
from .documents import DocumentStore, load_directory, sample_store
from .graph import DocQAAgent

DEMO_QUESTIONS = [
    "How many books can a member borrow at one time, and for how long?",
    "What is the fine for a late book?",
    "How much is the weekend course fee and can it be paid in instalments?",
    "What is the best month to visit the hill town?",
    "Does the library sell train tickets?",
]


def build_store(docs_dir: str | None) -> DocumentStore:
    if docs_dir:
        return DocumentStore(documents=load_directory(Path(docs_dir)))
    return sample_store()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docqa-agent",
        description="Ask questions about local documents, with citations.",
    )
    parser.add_argument(
        "--docs",
        metavar="DIR",
        help="Directory of .md/.txt documents (default: seeded demo documents)",
    )
    parser.add_argument(
        "--thread",
        default="default",
        help="Conversation thread id for memory (default: default)",
    )
    subparsers = parser.add_subparsers(dest="command")

    ask = subparsers.add_parser("ask", help="Ask one question and print the answer")
    ask.add_argument("question", nargs="+", help="The question to ask")

    subparsers.add_parser("list", help="List the loaded documents")
    subparsers.add_parser("stats", help="Show document and chunk counts")
    subparsers.add_parser("demo", help="Run the seeded demo questions")
    subparsers.add_parser("chat", help="Interactive chat; type 'quit' to stop")
    return parser


def _print_answer(agent: DocQAAgent, question: str, thread_id: str) -> None:
    result = agent.ask(question, thread_id=thread_id)
    print(result.answer)


def run_demo(agent: DocQAAgent, thread_id: str = "demo") -> list[str]:
    answers = []
    for question in DEMO_QUESTIONS:
        print(f"Q: {question}")
        result = agent.ask(question, thread_id=thread_id)
        print(f"A: {result.answer}")
        print()
        answers.append(result.answer)
    return answers


def run_chat(agent: DocQAAgent, thread_id: str, input_fn=input) -> int:
    print("Ask a question about the documents. Type 'quit' to stop.")
    while True:
        try:
            line = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.strip().lower() in {"quit", "exit", "q"}:
            return 0
        if not line.strip():
            continue
        _print_answer(agent, line.strip(), thread_id)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "demo"

    try:
        store = build_store(args.docs)
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    choice = detect_provider()
    agent = DocQAAgent(store=store)
    print(f"Model: {choice.describe()}", file=sys.stderr)

    if command == "ask":
        _print_answer(agent, " ".join(args.question), args.thread)
        return 0
    if command == "list":
        _print_answer(agent, "List the documents", args.thread)
        return 0
    if command == "stats":
        _print_answer(agent, "Show document stats", args.thread)
        return 0
    if command == "chat":
        return run_chat(agent, args.thread)
    run_demo(agent, thread_id=args.thread)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
