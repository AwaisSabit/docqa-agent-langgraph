import pytest
from langchain_core.messages import HumanMessage

from docqa_agent.config import build_chat_model, detect_provider
from docqa_agent.mock_model import (
    ExtractiveMockChatModel,
    best_sentences,
    extract_context_blocks,
    extract_question,
)
from docqa_agent.prompts import build_answer_prompt
from docqa_agent.retrieval import BM25Index


def test_no_keys_means_mock_provider():
    choice = detect_provider({})
    assert choice.provider == "mock"
    assert choice.is_mock
    assert "mock" in choice.describe()


def test_blank_keys_are_ignored():
    assert detect_provider({"GROQ_API_KEY": "   "}).provider == "mock"


def test_gemini_key_selects_gemini():
    choice = detect_provider({"GOOGLE_API_KEY": "test-value"})
    assert choice.provider == "gemini"
    assert choice.env_var == "GOOGLE_API_KEY"


def test_groq_key_selects_groq():
    assert detect_provider({"GROQ_API_KEY": "test-value"}).provider == "groq"


def test_openrouter_key_selects_openrouter():
    choice = detect_provider({"OPENROUTER_API_KEY": "test-value"})
    assert choice.provider == "openrouter"
    assert choice.model_name.endswith(":free")


def test_provider_priority_is_gemini_then_groq_then_openrouter():
    env = {
        "OPENROUTER_API_KEY": "a",
        "GROQ_API_KEY": "b",
        "GOOGLE_API_KEY": "c",
    }
    assert detect_provider(env).provider == "gemini"
    del env["GOOGLE_API_KEY"]
    assert detect_provider(env).provider == "groq"


def test_model_override_is_respected():
    choice = detect_provider({"GROQ_API_KEY": "x", "DOCQA_MODEL": "custom-model"})
    assert choice.model_name == "custom-model"


def test_build_chat_model_without_keys_returns_mock():
    model = build_chat_model({})
    assert isinstance(model, ExtractiveMockChatModel)


def test_key_without_package_gives_install_hint(monkeypatch):
    # The provider packages are optional and absent from the core install;
    # if one happens to be installed this behaviour cannot be observed.
    try:
        import langchain_groq  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="pip install langchain-groq"):
            build_chat_model({"GROQ_API_KEY": "test-value"})
    else:
        pytest.skip("langchain-groq is installed in this environment")


def test_mock_answers_extractively_with_citation(store):
    results = BM25Index.from_store(store).search("fine for a late book")
    prompt = build_answer_prompt("What is the fine for a late book?", results)
    response = ExtractiveMockChatModel().invoke([HumanMessage(content=prompt)])
    assert "10 rupees per day" in response.content
    assert "[library-guide.md#chunk-" in response.content


def test_mock_without_context_says_not_found():
    response = ExtractiveMockChatModel().invoke(
        [HumanMessage(content="Question: anything at all?")]
    )
    assert "could not find" in response.content.lower()


def test_extract_question_and_blocks_round_trip(store):
    results = BM25Index.from_store(store).search("course fee instalments")
    prompt = build_answer_prompt("How much is the course fee?", results)
    assert extract_question(prompt) == "How much is the course fee?"
    blocks = extract_context_blocks(prompt)
    assert blocks
    assert all("#chunk-" in citation for citation, _ in blocks)


def test_best_sentences_prefers_relevant_sentence():
    blocks = [
        ("a.md#chunk-0", "The office opens at nine. Lunch is at one."),
        ("b.md#chunk-0", "Parking is behind the building."),
    ]
    chosen = best_sentences("When does the office open?", blocks)
    assert chosen
    assert "opens at nine" in chosen[0]
    assert "[a.md#chunk-0]" in chosen[0]
