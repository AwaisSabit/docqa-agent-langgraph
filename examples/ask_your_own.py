"""Ask questions about your own documents from Python.

Usage:
    python examples/ask_your_own.py ./my-documents "When does the office open?"

With no arguments it uses the seeded demo documents. Set GOOGLE_API_KEY,
GROQ_API_KEY or OPENROUTER_API_KEY in your environment to use a real model
instead of the built-in mock.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docqa_agent import DocQAAgent, DocumentStore  # noqa: E402
from docqa_agent.documents import load_directory  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) >= 3:
        store = DocumentStore(documents=load_directory(argv[1]))
        question = argv[2]
        agent = DocQAAgent(store=store)
    else:
        question = "How many books can a member borrow at one time?"
        agent = DocQAAgent()
    result = agent.ask(question, thread_id="example")
    print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
