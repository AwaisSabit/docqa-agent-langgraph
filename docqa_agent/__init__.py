"""DocQA Agent: document question answering with LangGraph and citations."""

from .config import ModelChoice, build_chat_model, detect_provider
from .documents import Chunk, Document, DocumentStore, sample_store
from .graph import AgentAnswer, DocQAAgent
from .mock_model import ExtractiveMockChatModel
from .retrieval import BM25Index, SearchResult
from .tools import create_tools

__version__ = "0.1.0"

__all__ = [
    "AgentAnswer",
    "BM25Index",
    "Chunk",
    "DocQAAgent",
    "Document",
    "DocumentStore",
    "ExtractiveMockChatModel",
    "ModelChoice",
    "SearchResult",
    "__version__",
    "build_chat_model",
    "create_tools",
    "detect_provider",
    "sample_store",
]
