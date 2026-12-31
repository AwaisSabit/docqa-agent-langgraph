"""Tools the agent can call, built over a document store.

Each tool is a real LangChain tool (``@tool``), so a live model can be bound
to them, and each one is also a plain callable the graph's deterministic
routing can invoke directly. The calculator evaluates arithmetic with the
``ast`` module against a whitelist — never ``eval``.
"""

from __future__ import annotations

import ast
import json
import operator
from typing import Callable

from langchain_core.tools import BaseTool, tool

from .documents import DocumentStore
from .retrieval import BM25Index

_BINARY_OPERATORS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPONENT = 12


def safe_calculate(expression: str) -> float:
    """Evaluate a simple arithmetic expression, rejecting anything else."""
    tree = ast.parse(expression.strip(), mode="eval")
    return _evaluate(tree.body)


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numbers are allowed in a calculation")
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("Exponent is too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("That expression is not simple arithmetic")


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6g}"


def create_tools(store: DocumentStore) -> list[BaseTool]:
    """Build the tool set bound to one document store."""

    @tool
    def search_documents(query: str, top_k: int = 4) -> str:
        """Search the loaded documents and return matching excerpts with citations."""
        index = BM25Index.from_store(store)
        results = index.search(query, top_k=top_k)
        if not results:
            return "No matching excerpts found in the documents."
        lines = []
        for result in results:
            excerpt = " ".join(result.chunk.text.split())
            lines.append(f"{result.citation} (score {result.score:.2f}) {excerpt}")
        return "\n\n".join(lines)

    @tool
    def list_documents() -> str:
        """List the documents currently loaded, with their sizes."""
        if not store.documents:
            return "No documents are loaded."
        lines = []
        for document in store.documents:
            chunks = len(store.chunks_for(document.name))
            lines.append(
                f"- {document.name}: {document.word_count} words, {chunks} chunks"
            )
        return "\n".join(lines)

    @tool
    def document_stats() -> str:
        """Report counts of documents, chunks, words and characters loaded."""
        return json.dumps(store.stats(), indent=2)

    @tool
    def calculator(expression: str) -> str:
        """Calculate a simple arithmetic expression such as '12 * 450 + 300'."""
        try:
            return format_number(safe_calculate(expression))
        except (ValueError, SyntaxError) as error:
            return f"Could not calculate that: {error}"

    return [search_documents, list_documents, document_stats, calculator]


def tool_by_name(tools: list[BaseTool], name: str) -> BaseTool | None:
    for item in tools:
        if item.name == name:
            return item
    return None
