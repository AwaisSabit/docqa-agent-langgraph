"""Prompt text for the answering step.

The format is deliberately plain and parseable: context blocks headed by
their citation marker, then the question last. A real model reads it as
instructions; the mock model reads the same structure back out, so both
paths exercise identical plumbing.
"""

from __future__ import annotations

from .retrieval import SearchResult

SYSTEM_PROMPT = (
    "You answer questions using only the document excerpts provided. "
    "Cite every fact with the marker shown above its excerpt, for example "
    "[library-guide.md#chunk-1]. If the excerpts do not contain the answer, "
    "say plainly that the documents do not cover it. Never invent facts, "
    "numbers, dates or names that are not in the excerpts."
)

FALLBACK_ANSWER = (
    "I could not find that in the documents I have. "
    "Try rephrasing with words from the document, or ask what documents are available."
)

GREETING_ANSWER = (
    "Hello. Ask me a question about the documents I have loaded, "
    "or ask me to list them."
)


def format_context(results: list[SearchResult]) -> str:
    blocks = []
    for result in results:
        body = " ".join(result.chunk.text.split())
        blocks.append(f"{result.citation}\n{body}")
    return "\n\n".join(blocks)


def build_answer_prompt(question: str, results: list[SearchResult], history: str = "") -> str:
    parts = [SYSTEM_PROMPT, ""]
    if history.strip():
        parts.extend(["Earlier in this conversation:", history.strip(), ""])
    parts.extend(
        [
            "Document excerpts:",
            format_context(results),
            "",
            f"Question: {question}",
        ]
    )
    return "\n".join(parts)


def format_history(turns: list[dict]) -> str:
    """Render recent turns compactly for follow-up context."""
    lines = []
    for turn in turns[-3:]:
        lines.append(f"Q: {turn.get('question', '')}")
        lines.append(f"A: {turn.get('answer', '')}")
    return "\n".join(lines)
