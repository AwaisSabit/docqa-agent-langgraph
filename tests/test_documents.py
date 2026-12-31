import pytest

from docqa_agent.documents import (
    Document,
    DocumentStore,
    chunk_document,
    load_directory,
    load_sample_documents,
    normalise_text,
    split_paragraphs,
)


def test_document_counts_words_and_characters():
    document = Document(name="a.md", text="one two three")
    assert document.word_count == 3
    assert document.char_count == 13


def test_normalise_text_tidies_whitespace():
    assert normalise_text("a   b\r\n\r\n\r\nc  ") == "a b\n\nc"


def test_normalise_text_drops_markdown_headings():
    assert normalise_text("# Title\n\nBody text.") == "Body text."


def test_split_paragraphs_drops_empty_parts():
    assert split_paragraphs("one\n\n\ntwo\n\n") == ["one", "two"]


def test_chunk_ids_are_stable_and_citable():
    document = Document(name="guide.md", text="First para.\n\nSecond para.")
    chunks = chunk_document(document, max_chars=20, overlap_chars=0)
    assert [chunk.chunk_id for chunk in chunks] == [
        "guide.md#chunk-0",
        "guide.md#chunk-1",
    ]
    assert chunks[0].citation == "[guide.md#chunk-0]"


def test_empty_document_produces_no_chunks():
    assert chunk_document(Document(name="e.md", text="   ")) == []


def test_chunks_respect_max_chars_for_paragraphs():
    text = "\n\n".join(f"Paragraph number {i} with some words in it." for i in range(10))
    chunks = chunk_document(Document(name="x.md", text=text), max_chars=120, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_long_paragraph_is_split_on_sentences():
    text = " ".join(f"Sentence {i} says something useful here." for i in range(30))
    chunks = chunk_document(Document(name="x.md", text=text), max_chars=150, overlap_chars=0)
    assert len(chunks) > 2
    assert all(len(chunk.text) <= 150 for chunk in chunks)


def test_overlap_shares_trailing_context():
    text = ("Alpha bravo charlie delta echo foxtrot golf hotel india juliet. " * 4) + (
        "\n\nKilo lima mike november oscar papa quebec romeo sierra tango."
    )
    chunks = chunk_document(Document(name="x.md", text=text), max_chars=200, overlap_chars=60)
    assert len(chunks) >= 2
    tail_words = set(chunks[0].text.split()[-5:])
    assert tail_words & set(chunks[1].text.split())


def test_invalid_chunk_settings_raise():
    document = Document(name="x.md", text="hello")
    with pytest.raises(ValueError):
        chunk_document(document, max_chars=0)
    with pytest.raises(ValueError):
        chunk_document(document, max_chars=100, overlap_chars=100)
    with pytest.raises(ValueError):
        chunk_document(document, max_chars=100, overlap_chars=-1)


def test_store_add_replace_and_remove():
    store = DocumentStore()
    store.add_text("a.md", "first version")
    store.add_text("a.md", "second version replaces the first")
    assert len(store) == 1
    assert store.get_document("a.md").text.startswith("second")
    assert store.remove_document("a.md") is True
    assert store.remove_document("a.md") is False
    assert not store


def test_store_stats_report_counts(small_store):
    stats = small_store.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] == len(small_store.chunks)
    assert stats["words"] > 0
    assert {item["name"] for item in stats["per_document"]} == {"office.md", "garden.md"}


def test_load_directory_reads_supported_files_sorted(tmp_path):
    (tmp_path / "b.txt").write_text("bee", encoding="utf-8")
    (tmp_path / "a.md").write_text("aye", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"%PDF-fake")
    documents = load_directory(tmp_path)
    assert [document.name for document in documents] == ["a.md", "b.txt"]


def test_load_directory_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "nope")


def test_sample_documents_are_seeded():
    documents = load_sample_documents()
    names = {document.name for document in documents}
    assert names == {"library-guide.md", "course-handbook.md", "travel-notes.md"}
    assert all(document.word_count > 100 for document in documents)
