"""Loading local documents and splitting them into overlapping chunks.

Only plain-text formats are read (``.md`` and ``.txt``). That keeps the core
install light: no PDF parser, no OCR, no network access. A document is a
name plus its full text; a chunk is a slice of that text with a stable id
that answers can cite, for example ``library-guide.md#chunk-2``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt", ".markdown"}

_WHITESPACE = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Document:
    """One source document, exactly as loaded from disk or supplied in code."""

    name: str
    text: str
    source: str = ""

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a document.

    ``chunk_id`` is stable for a given document and chunking setting, which
    is what makes citations checkable: a reader can open the named document
    and find the numbered chunk.
    """

    document_name: str
    index: int
    text: str
    start_char: int = 0

    @property
    def chunk_id(self) -> str:
        return f"{self.document_name}#chunk-{self.index}"

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}]"

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def normalise_text(text: str) -> str:
    """Tidy whitespace without changing the words themselves."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
    # Markdown headings name the document; they are not answerable content.
    lines = [line for line in lines if not line.startswith("#")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def split_paragraphs(text: str) -> list[str]:
    """Split text on blank lines, dropping empty paragraphs."""
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split an over-long paragraph on sentence ends, then hard-wrap."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def chunk_document(
    document: Document,
    max_chars: int = 700,
    overlap_chars: int = 120,
) -> list[Chunk]:
    """Split a document into chunks of at most ``max_chars`` characters.

    Paragraphs are packed together where they fit. Consecutive chunks share
    roughly ``overlap_chars`` characters of trailing context so a fact that
    straddles a boundary is still retrievable from at least one chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must not be negative")
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    text = normalise_text(document.text)
    if not text:
        return []

    pieces: list[str] = []
    for paragraph in split_paragraphs(text):
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long_paragraph(paragraph, max_chars))

    packed: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            packed.append(current)
            current = piece
    if current:
        packed.append(current)

    chunks: list[Chunk] = []
    search_from = 0
    for index, body in enumerate(packed):
        if index == 0 or overlap_chars == 0:
            chunk_text = body
        else:
            tail = packed[index - 1][-overlap_chars:]
            # Start the overlap at a word boundary so chunks read cleanly.
            boundary = tail.find(" ")
            if boundary != -1:
                tail = tail[boundary + 1 :]
            chunk_text = f"{tail}\n\n{body}" if tail else body
        start = text.find(body[:60], search_from)
        if start == -1:
            start = search_from
        else:
            search_from = start + 1
        chunks.append(
            Chunk(
                document_name=document.name,
                index=index,
                text=chunk_text,
                start_char=start,
            )
        )
    return chunks


@dataclass
class DocumentStore:
    """An in-memory collection of documents and their chunks."""

    documents: list[Document] = field(default_factory=list)
    max_chars: int = 700
    overlap_chars: int = 120
    _chunks: list[Chunk] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._rebuild()

    def _rebuild(self) -> None:
        self._chunks = [
            chunk
            for document in self.documents
            for chunk in chunk_document(document, self.max_chars, self.overlap_chars)
        ]

    def add_document(self, document: Document) -> None:
        """Add a document, replacing any existing one with the same name."""
        self.documents = [doc for doc in self.documents if doc.name != document.name]
        self.documents.append(document)
        self._rebuild()

    def add_text(self, name: str, text: str, source: str = "") -> Document:
        document = Document(name=name, text=text, source=source)
        self.add_document(document)
        return document

    def remove_document(self, name: str) -> bool:
        before = len(self.documents)
        self.documents = [doc for doc in self.documents if doc.name != name]
        if len(self.documents) == before:
            return False
        self._rebuild()
        return True

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def chunks_for(self, document_name: str) -> list[Chunk]:
        return [chunk for chunk in self._chunks if chunk.document_name == document_name]

    def get_document(self, name: str) -> Document | None:
        for document in self.documents:
            if document.name == name:
                return document
        return None

    def document_names(self) -> list[str]:
        return [document.name for document in self.documents]

    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self._chunks),
            "words": sum(document.word_count for document in self.documents),
            "characters": sum(document.char_count for document in self.documents),
            "per_document": [
                {
                    "name": document.name,
                    "words": document.word_count,
                    "chunks": len(self.chunks_for(document.name)),
                }
                for document in self.documents
            ],
        }

    def __len__(self) -> int:
        return len(self.documents)

    def __bool__(self) -> bool:
        return bool(self.documents)


def load_document(path: str | Path) -> Document:
    path = Path(path)
    return Document(
        name=path.name,
        text=path.read_text(encoding="utf-8", errors="replace"),
        source=str(path),
    )


def load_directory(path: str | Path, recursive: bool = False) -> list[Document]:
    """Load every supported text file in a directory, sorted by name."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"No such directory: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    candidates = root.rglob("*") if recursive else root.glob("*")
    files = sorted(
        (item for item in candidates if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES),
        key=lambda item: item.name.lower(),
    )
    return [load_document(file) for file in files]


def sample_documents_dir() -> Path:
    return Path(__file__).resolve().parent / "sample_documents"


def load_sample_documents() -> list[Document]:
    """Load the seeded generic documents shipped with the package."""
    return load_directory(sample_documents_dir())


def sample_store(max_chars: int = 700, overlap_chars: int = 120) -> DocumentStore:
    return DocumentStore(
        documents=load_sample_documents(),
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
