"""A deterministic mock chat model for testing without an API key.

This is not a language model and does not pretend to be one. It reads the
retrieved context blocks out of the prompt, picks the sentences that share
the most content words with the question, and returns them with their
citation markers. That is enough to prove the graph flow, the retrieval,
the citation plumbing and the conversation memory end to end. It proves
nothing about real model answer quality — that needs a free API key (see
the README) and a live run.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .retrieval import content_tokens

_CONTEXT_BLOCK = re.compile(
    r"\[(?P<citation>[^\]]+#chunk-\d+)\]\s*\n(?P<body>.*?)(?=\n\[[^\]]+#chunk-\d+\]|\nQuestion:|\Z)",
    re.DOTALL,
)
_QUESTION = re.compile(r"Question:\s*(.+?)\s*$", re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def extract_question(prompt: str) -> str:
    match = _QUESTION.search(prompt)
    return match.group(1).strip() if match else prompt.strip()


def extract_context_blocks(prompt: str) -> list[tuple[str, str]]:
    """Return ``(citation, text)`` pairs from a prompt built by prompts.py."""
    return [
        (match.group("citation"), " ".join(match.group("body").split()))
        for match in _CONTEXT_BLOCK.finditer(prompt)
    ]


def best_sentences(question: str, blocks: list[tuple[str, str]], limit: int = 2) -> list[str]:
    """Pick the sentences most relevant to the question, with citations."""
    question_terms = set(content_tokens(question))
    scored: list[tuple[float, int, str]] = []
    order = 0
    for citation, body in blocks:
        for sentence in _SENTENCE.split(body):
            sentence = sentence.strip()
            if not sentence:
                continue
            terms = set(content_tokens(sentence))
            overlap = len(question_terms & terms)
            if overlap:
                # Prefer more matched terms, then denser matches, then order.
                score = overlap + overlap / max(len(terms), 1)
                scored.append((score, -order, f"{sentence} [{citation}]"))
            order += 1
    if not scored:
        return []
    # Only keep sentences close to the best match, so a stray shared word
    # in an unrelated sentence does not pad the answer.
    best_overlap = max(score for score, _, _ in scored)
    scored = [item for item in scored if item[0] >= best_overlap - 1.0]
    scored.sort(reverse=True)
    chosen = [text for _, _, text in scored[:limit]]
    # Keep the answer in reading order rather than score order.
    chosen.sort(key=lambda text: [item[2] for item in scored].index(text))
    return chosen


class ExtractiveMockChatModel(BaseChatModel):
    """A fake chat model that answers extractively from the prompt context."""

    max_sentences: int = 2

    @property
    def _llm_type(self) -> str:
        return "extractive-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = "\n".join(str(message.content) for message in messages)
        question = extract_question(prompt)
        blocks = extract_context_blocks(prompt)
        sentences = best_sentences(question, blocks, limit=self.max_sentences)
        if sentences:
            content = " ".join(sentences)
        elif blocks:
            citation, body = blocks[0]
            content = f"{body} [{citation}]"
        else:
            content = "I could not find that in the documents."
        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, **kwargs: Any):  # noqa: ANN401 - mirrors base API
        """Accept tool bindings and ignore them; routing here is deterministic."""
        return self
