from docqa_agent.documents import Document, DocumentStore
from docqa_agent.retrieval import BM25Index, content_tokens, grade_results, stem, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Books, BOOKS! 12,000 rupees.") == ["books", "books", "12", "000", "rupees"]


def test_content_tokens_remove_stopwords():
    assert content_tokens("What is the fine for a late book?") == ["fine", "late", "book"]


def test_stem_matches_plurals():
    assert stem("books") == "book"
    assert stem("months") == "month"
    assert stem("libraries") == "library"
    assert stem("class") == "class"


def test_search_ranks_the_relevant_chunk_first(store):
    index = BM25Index.from_store(store)
    results = index.search("fine for a late book")
    assert results
    assert results[0].chunk.document_name == "library-guide.md"
    assert "fine" in results[0].chunk.text.lower()


def test_search_finds_course_fee_in_handbook(store):
    index = BM25Index.from_store(store)
    results = index.search("weekend course fee instalments")
    assert results[0].chunk.document_name == "course-handbook.md"


def test_search_returns_nothing_for_unrelated_terms(store):
    index = BM25Index.from_store(store)
    assert index.search("submarine telescope volcano") == []


def test_search_respects_top_k(store):
    index = BM25Index.from_store(store)
    assert len(index.search("library book member", top_k=2)) <= 2
    assert index.search("library", top_k=0) == []


def test_search_scores_are_sorted_descending(store):
    index = BM25Index.from_store(store)
    scores = [result.score for result in index.search("book library member borrow")]
    assert scores == sorted(scores, reverse=True)


def test_matched_terms_and_coverage_are_reported(store):
    index = BM25Index.from_store(store)
    result = index.search("late book fine")[0]
    assert set(result.matched_terms) <= {"late", "book", "fine"}
    assert 0 < result.coverage <= 1


def test_document_name_helps_ranking():
    store = DocumentStore(
        documents=[
            Document(name="alpha-notes.md", text="General words about many topics here."),
            Document(name="beta-notes.md", text="General words about many topics here."),
        ]
    )
    results = BM25Index.from_store(store).search("alpha general words")
    assert results[0].chunk.document_name == "alpha-notes.md"


def test_grade_rejects_single_shared_word(store):
    index = BM25Index.from_store(store)
    results = index.search("library sell train tickets")
    assert grade_results(results) == []


def test_grade_keeps_strong_matches(store):
    index = BM25Index.from_store(store)
    results = index.search("fine for a late book per day")
    kept = grade_results(results)
    assert kept
    assert kept[0].chunk.document_name == "library-guide.md"


def test_empty_index_searches_cleanly():
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("anything") == []
