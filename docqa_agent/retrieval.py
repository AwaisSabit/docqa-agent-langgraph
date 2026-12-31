"""BM25 retrieval over document chunks, standard library only.

BM25 is a good fit here: it needs no embedding model, no API key and no
extra dependency, it ranks exact terms well (names, numbers, codes), and
its scores are explainable. The trade-off is honest too — it matches words,
not meaning, so a question phrased with completely different vocabulary
than the document may retrieve nothing and the agent will say so.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .documents import Chunk, DocumentStore

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")

STOPWORDS = frozenset(
    """
    a an the and or but if then else of at by for with about into through
    after over between out against during without before under around among
    is are was were be been being have has had do does did will would shall
    should can could may might must i you he she it we they me him her us
    them my your his its our their this that these those what which who whom
    when where why how all any both each few more most other some such no
    nor not only own same so than too very just as to from in on off up down
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, punctuation stripped."""
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed; falls back to all tokens if empty."""
    tokens = tokenize(text)
    kept = [token for token in tokens if token not in STOPWORDS]
    return kept or tokens


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...] = ()

    @property
    def citation(self) -> str:
        return self.chunk.citation

    @property
    def coverage(self) -> float:
        """Share of distinct query terms this chunk matched, set by search."""
        return getattr(self, "_coverage", 0.0)


class BM25Index:
    """A small BM25 index rebuilt whenever the store changes."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_counts: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for chunk in self.chunks:
            counts = Counter(content_tokens(chunk.text))
            self._term_counts.append(counts)
            self._doc_lengths.append(sum(counts.values()))
            document_frequency.update(counts.keys())
        self._average_length = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )
        total = len(self.chunks)
        self._idf: dict[str, float] = {}
        for term, frequency in document_frequency.items():
            # Robertson-style idf, floored so common terms never go negative.
            self._idf[term] = max(
                0.0,
                math.log(1 + (total - frequency + 0.5) / (frequency + 0.5)),
            )

    @classmethod
    def from_store(cls, store: DocumentStore) -> "BM25Index":
        return cls(store.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def idf(self, term: str) -> float:
        return self._idf.get(term.lower(), 0.0)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        """Return the best-matching chunks, highest score first.

        Chunks scoring zero (no shared content term) are never returned,
        which is what lets the agent honestly say a topic is not covered.
        """
        if top_k <= 0 or not self.chunks:
            return []
        query_terms = content_tokens(query)
        if not query_terms:
            return []
        distinct_query_terms = set(query_terms)

        results: list[SearchResult] = []
        for position, chunk in enumerate(self.chunks):
            counts = self._term_counts[position]
            length = self._doc_lengths[position] or 1
            score = 0.0
            matched: list[str] = []
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                if term not in matched:
                    matched.append(term)
                idf = self._idf.get(term, 0.0)
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / (self._average_length or 1)
                )
                score += idf * (frequency * (self.k1 + 1)) / denominator
            if score > 0:
                result = SearchResult(chunk=chunk, score=score, matched_terms=tuple(matched))
                object.__setattr__(
                    result,
                    "_coverage",
                    len(matched) / len(distinct_query_terms) if distinct_query_terms else 0.0,
                )
                results.append(result)

        results.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return results[:top_k]


def grade_results(
    results: list[SearchResult],
    min_score: float = 0.5,
    min_coverage: float = 0.2,
) -> list[SearchResult]:
    """Keep only results strong enough to ground an answer.

    A chunk must clear a small absolute score and match at least a fifth of
    the distinct question terms. One shared rare word is not evidence.
    """
    return [
        result
        for result in results
        if result.score >= min_score and result.coverage >= min_coverage
    ]
