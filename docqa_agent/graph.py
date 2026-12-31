"""The LangGraph state graph that drives the document Q&A agent.

Flow, as nodes in a real ``StateGraph``:

    classify ── greeting ──────────────┐
             ── tool (list/stats/calc) ┤
             ── retrieve ── grade ── answer ───┤
                               └── fallback ───┤
                                               ▼
                                            remember ── END

Conversation memory is the graph checkpointer (``MemorySaver``): state is
kept per ``thread_id``, so a follow-up such as "what about on Sunday?"
expands its search with the previous question on the same thread, while a
different thread starts clean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TypedDict

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .config import build_chat_model, detect_provider
from .documents import DocumentStore, sample_store
from .prompts import FALLBACK_ANSWER, GREETING_ANSWER, build_answer_prompt, format_history
from .retrieval import BM25Index, SearchResult, grade_results
from .tools import create_tools, tool_by_name

GREETING = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|salam|assalam\w*)\b[\s!.]*$",
    re.IGNORECASE,
)
LIST_REQUEST = re.compile(
    r"\b(list|show|which|what)\b.*\b(documents?|files?|sources?)\b"
    r"|\bdocuments?\s+(do you have|are loaded|available)\b",
    re.IGNORECASE,
)
STATS_REQUEST = re.compile(
    r"\b(stats|statistics|how many (documents|chunks|words)|document count)\b",
    re.IGNORECASE,
)
CALCULATE_REQUEST = re.compile(
    r"^\s*(calculate|compute|what is|what's)\s+([0-9][0-9\s+\-*/().%]*[0-9)])\s*\??\s*$",
    re.IGNORECASE,
)
# A follow-up leans on the previous turn: it opens with a linker or uses a
# pronoun whose referent only exists earlier. A plain "and" mid-question
# ("fee and instalments") is not a follow-up.
FOLLOW_UP_MARKERS = re.compile(
    r"^\s*(and|also|what about|how about|then)\b"
    r"|\b(it|that|they|them|those|these)\b",
    re.IGNORECASE,
)


class AgentState(TypedDict, total=False):
    question: str
    search_query: str
    route: str
    tool_name: str
    tool_argument: str
    results: list[dict]
    relevant: bool
    answer: str
    citations: list[str]
    history: list[dict]
    last_question: str
    is_follow_up: bool


@dataclass
class AgentAnswer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    route: str = "document"
    results: list[dict] = field(default_factory=list)
    is_follow_up: bool = False

    def __str__(self) -> str:
        return self.answer


def classify_question(question: str) -> tuple[str, str, str]:
    """Return ``(route, tool_name, tool_argument)`` for a question."""
    text = question.strip()
    if GREETING.match(text):
        return "greeting", "", ""
    # Stats first: "show document stats" also matches the list pattern.
    if STATS_REQUEST.search(text):
        return "tool", "document_stats", ""
    if LIST_REQUEST.search(text):
        return "tool", "list_documents", ""
    calculation = CALCULATE_REQUEST.match(text)
    if calculation:
        return "tool", "calculator", calculation.group(2).strip()
    return "document", "", ""


def looks_like_follow_up(question: str) -> bool:
    words = question.split()
    if FOLLOW_UP_MARKERS.match(question.strip()):
        return True
    # A short question leaning on a pronoun ("How long is it?") needs the
    # previous turn; a long question with "it" usually names its own topic.
    if len(words) <= 6 and re.search(r"\b(it|that|they|them|those|these)\b", question, re.I):
        return True
    return len(words) <= 3


def expand_follow_up(question: str, last_question: str) -> str:
    """Blend the previous question into a follow-up search query."""
    if not last_question:
        return question
    return f"{last_question} {question}"


def result_to_dict(result: SearchResult) -> dict:
    return {
        "citation": result.citation,
        "document": result.chunk.document_name,
        "chunk_id": result.chunk.chunk_id,
        "chunk_index": result.chunk.index,
        "text": result.chunk.text,
        "score": round(result.score, 4),
        "coverage": round(result.coverage, 4),
        "matched_terms": list(result.matched_terms),
    }


class DocQAAgent:
    """A document Q&A agent with retrieval, citations and thread memory."""

    def __init__(
        self,
        store: DocumentStore | None = None,
        model=None,
        top_k: int = 4,
        min_score: float = 0.5,
        min_coverage: float = 0.34,
    ) -> None:
        self.store = store if store is not None else sample_store()
        self.model = model if model is not None else build_chat_model()
        self.model_choice = detect_provider()
        self.top_k = top_k
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.tools = create_tools(self.store)
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    # -- graph construction -------------------------------------------------

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("classify", self._classify_node)
        builder.add_node("greeting", self._greeting_node)
        builder.add_node("use_tool", self._tool_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade", self._grade_node)
        builder.add_node("answer", self._answer_node)
        builder.add_node("fallback", self._fallback_node)
        builder.add_node("remember", self._remember_node)

        builder.add_edge(START, "classify")
        builder.add_conditional_edges(
            "classify",
            lambda state: state.get("route", "document"),
            {
                "greeting": "greeting",
                "tool": "use_tool",
                "document": "retrieve",
            },
        )
        builder.add_edge("retrieve", "grade")
        builder.add_conditional_edges(
            "grade",
            lambda state: "answer" if state.get("relevant") else "fallback",
            {"answer": "answer", "fallback": "fallback"},
        )
        for node in ("greeting", "use_tool", "answer", "fallback"):
            builder.add_edge(node, "remember")
        builder.add_edge("remember", END)
        return builder.compile(checkpointer=self.checkpointer)

    # -- nodes ---------------------------------------------------------------

    def _classify_node(self, state: AgentState) -> dict:
        question = (state.get("question") or "").strip()
        route, tool_name, tool_argument = classify_question(question)
        last_question = state.get("last_question", "")
        follow_up = bool(last_question) and looks_like_follow_up(question)
        search_query = expand_follow_up(question, last_question) if follow_up else question
        return {
            "route": route,
            "tool_name": tool_name,
            "tool_argument": tool_argument,
            "search_query": search_query,
            "is_follow_up": follow_up,
            "results": [],
            "citations": [],
            "relevant": False,
        }

    def _greeting_node(self, state: AgentState) -> dict:
        return {"answer": GREETING_ANSWER, "citations": []}

    def _tool_node(self, state: AgentState) -> dict:
        name = state.get("tool_name", "")
        argument = state.get("tool_argument", "")
        chosen = tool_by_name(self.tools, name)
        if chosen is None:
            return {"answer": FALLBACK_ANSWER, "citations": []}
        if name == "calculator":
            output = chosen.invoke({"expression": argument})
            return {"answer": f"{argument} = {output}", "citations": []}
        if name == "list_documents":
            output = chosen.invoke({})
            return {"answer": f"Documents loaded:\n{output}", "citations": []}
        output = chosen.invoke({})
        return {"answer": f"Document statistics:\n{output}", "citations": []}

    def _retrieve_node(self, state: AgentState) -> dict:
        index = BM25Index.from_store(self.store)
        results = index.search(state.get("search_query", ""), top_k=self.top_k)
        return {"results": [result_to_dict(result) for result in results]}

    def _grade_node(self, state: AgentState) -> dict:
        # Grade from the stored scores so the checkpointer state stays plain
        # data; the same thresholds are applied by retrieval.grade_results.
        kept = []
        for item in state.get("results", []):
            matched = len(item.get("matched_terms", []))
            needed = 1 if item["coverage"] >= 0.99 and matched == 1 else 2
            if (
                item["score"] >= self.min_score
                and item["coverage"] >= self.min_coverage
                and matched >= needed
            ):
                kept.append(item)
        # Three strong excerpts ground an answer; more mostly adds noise
        # to the prompt and to the Sources line.
        kept = kept[:3]
        return {"results": kept, "relevant": bool(kept)}

    def _answer_node(self, state: AgentState) -> dict:
        results = state.get("results", [])
        # Rebuild lightweight result objects for the prompt formatter.
        prompt_results = _dicts_to_results(results)
        history_text = format_history(state.get("history", []))
        prompt = build_answer_prompt(
            state.get("question", ""), prompt_results, history=history_text
        )
        response = self.model.invoke([HumanMessage(content=prompt)])
        answer = str(getattr(response, "content", response)).strip()
        citations = [item["citation"] for item in results]
        sources = ", ".join(citations)
        if sources and "Sources:" not in answer:
            answer = f"{answer}\n\nSources: {sources}"
        return {"answer": answer, "citations": citations}

    def _fallback_node(self, state: AgentState) -> dict:
        return {"answer": FALLBACK_ANSWER, "citations": [], "results": []}

    def _remember_node(self, state: AgentState) -> dict:
        history = list(state.get("history", []))
        history.append(
            {
                "question": state.get("question", ""),
                "answer": state.get("answer", ""),
                "citations": state.get("citations", []),
                "route": state.get("route", "document"),
            }
        )
        return {"history": history, "last_question": state.get("question", "")}

    # -- public API ------------------------------------------------------------

    def ask(self, question: str, thread_id: str = "default") -> AgentAnswer:
        if not question or not question.strip():
            raise ValueError("Question must not be empty")
        config = {"configurable": {"thread_id": thread_id}}
        final = self.graph.invoke({"question": question.strip()}, config=config)
        return AgentAnswer(
            question=question.strip(),
            answer=final.get("answer", ""),
            citations=list(final.get("citations", [])),
            route=final.get("route", "document"),
            results=list(final.get("results", [])),
            is_follow_up=bool(final.get("is_follow_up", False)),
        )

    def history(self, thread_id: str = "default") -> list[dict]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if snapshot is None or not snapshot.values:
            return []
        return list(snapshot.values.get("history", []))

    def reset_thread(self, thread_id: str = "default") -> None:
        delete = getattr(self.checkpointer, "delete_thread", None)
        if callable(delete):
            delete(thread_id)


def _dicts_to_results(items: list[dict]) -> list[SearchResult]:
    from .documents import Chunk

    results = []
    for item in items:
        chunk = Chunk(
            document_name=item["document"],
            index=item["chunk_index"],
            text=item["text"],
        )
        result = SearchResult(
            chunk=chunk,
            score=item["score"],
            matched_terms=tuple(item.get("matched_terms", [])),
        )
        object.__setattr__(result, "_coverage", item.get("coverage", 0.0))
        results.append(result)
    return results


# Re-exported so callers can grade raw results with the agent's thresholds.
__all__ = [
    "AgentAnswer",
    "AgentState",
    "DocQAAgent",
    "classify_question",
    "expand_follow_up",
    "grade_results",
    "looks_like_follow_up",
    "result_to_dict",
]
