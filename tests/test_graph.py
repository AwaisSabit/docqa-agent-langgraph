import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from docqa_agent.documents import DocumentStore
from docqa_agent.graph import DocQAAgent, classify_question, looks_like_follow_up


def test_library_question_answered_with_citation(agent):
    result = agent.ask("How many books can a member borrow at one time?")
    assert "five books" in result.answer
    assert result.citations
    assert all(citation.startswith("[library-guide.md#chunk-") for citation in result.citations)
    assert "Sources:" in result.answer
    assert result.route == "document"


def test_course_question_answered_from_handbook(agent):
    result = agent.ask("How much is the weekend course fee?")
    assert "12,000 rupees" in result.answer
    assert any("course-handbook.md" in citation for citation in result.citations)


def test_travel_question_answered_from_notes(agent):
    result = agent.ask("What is the best month to visit the hill town?")
    assert "March" in result.answer
    assert any("travel-notes.md" in citation for citation in result.citations)


def test_uncovered_question_falls_back_honestly(agent):
    result = agent.ask("Does the library sell train tickets?")
    assert "could not find" in result.answer.lower()
    assert result.citations == []
    assert result.results == []


def test_completely_unrelated_question_falls_back(agent):
    result = agent.ask("How do submarines navigate under polar ice?")
    assert "could not find" in result.answer.lower()


def test_greeting_route(agent):
    result = agent.ask("Hello")
    assert result.route == "greeting"
    assert "Ask me" in result.answer


def test_list_documents_route_uses_tool(agent):
    result = agent.ask("List the documents you have")
    assert result.route == "tool"
    assert "library-guide.md" in result.answer


def test_stats_route_uses_tool(agent):
    result = agent.ask("Show document stats")
    assert result.route == "tool"
    assert '"documents": 3' in result.answer


def test_calculation_route_uses_calculator(agent):
    result = agent.ask("What is 12 * 450 + 300?")
    assert result.route == "tool"
    assert result.answer.endswith("= 5700")


def test_empty_question_raises(agent):
    with pytest.raises(ValueError):
        agent.ask("   ")


def test_empty_store_falls_back():
    agent = DocQAAgent(store=DocumentStore())
    result = agent.ask("When does the office open?")
    assert "could not find" in result.answer.lower()


def test_fake_list_model_flows_through_graph(store):
    model = FakeListChatModel(responses=["A canned answer about borrowing."])
    agent = DocQAAgent(store=store, model=model)
    result = agent.ask("How many books can a member borrow?")
    assert "canned answer" in result.answer
    # Citations are appended even when the model omits them.
    assert "Sources:" in result.answer
    assert result.citations


def test_classify_question_routes():
    assert classify_question("hi")[0] == "greeting"
    assert classify_question("which documents do you have?")[1] == "list_documents"
    assert classify_question("how many documents are loaded?")[1] == "document_stats"
    route, tool, argument = classify_question("calculate 6 * 7")
    assert (route, tool, argument) == ("tool", "calculator", "6 * 7")
    assert classify_question("When does the library open?")[0] == "document"


def test_follow_up_detection():
    assert looks_like_follow_up("What about on Sunday?")
    assert looks_like_follow_up("And the fine?")
    assert looks_like_follow_up("How long is it?")
    assert not looks_like_follow_up(
        "How much is the course fee and can it be paid in instalments?"
    )


def test_answers_cite_at_most_three_sources(agent):
    result = agent.ask("How many books can a member borrow at one time?")
    assert 1 <= len(result.citations) <= 3
