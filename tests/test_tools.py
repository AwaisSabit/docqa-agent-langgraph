import json

import pytest

from docqa_agent.tools import create_tools, format_number, safe_calculate, tool_by_name


@pytest.fixture()
def tools(store):
    return create_tools(store)


def test_tool_set_has_the_four_tools(tools):
    assert [tool.name for tool in tools] == [
        "search_documents",
        "list_documents",
        "document_stats",
        "calculator",
    ]


def test_search_tool_returns_cited_excerpts(tools):
    output = tool_by_name(tools, "search_documents").invoke({"query": "late book fine"})
    assert "library-guide.md#chunk-" in output
    assert "score" in output


def test_search_tool_reports_no_match(tools):
    output = tool_by_name(tools, "search_documents").invoke({"query": "submarine volcano"})
    assert "No matching" in output


def test_list_tool_names_every_document(tools):
    output = tool_by_name(tools, "list_documents").invoke({})
    for name in ("library-guide.md", "course-handbook.md", "travel-notes.md"):
        assert name in output


def test_stats_tool_returns_json_counts(tools):
    stats = json.loads(tool_by_name(tools, "document_stats").invoke({}))
    assert stats["documents"] == 3
    assert stats["chunks"] > 3


def test_calculator_tool_evaluates_arithmetic(tools):
    calculator = tool_by_name(tools, "calculator")
    assert calculator.invoke({"expression": "12 * 450 + 300"}) == "5700"
    assert calculator.invoke({"expression": "(6 + 4) / 2"}) == "5"


def test_calculator_tool_rejects_code(tools):
    output = tool_by_name(tools, "calculator").invoke(
        {"expression": "__import__('os').system('echo hi')"}
    )
    assert "Could not calculate" in output


def test_safe_calculate_supports_operators():
    assert safe_calculate("2 ** 8") == 256
    assert safe_calculate("17 % 5") == 2
    assert safe_calculate("-3 + 10") == 7
    assert safe_calculate("7 // 2") == 3


def test_safe_calculate_rejects_division_by_zero():
    with pytest.raises(ValueError):
        safe_calculate("1 / 0")


def test_safe_calculate_rejects_huge_exponents():
    with pytest.raises(ValueError):
        safe_calculate("9 ** 999")


def test_safe_calculate_rejects_names_and_calls():
    with pytest.raises(ValueError):
        safe_calculate("open('file')")
    with pytest.raises(ValueError):
        safe_calculate("x + 1")


def test_format_number_trims_whole_floats():
    assert format_number(5700.0) == "5700"
    assert format_number(2.5) == "2.5"
