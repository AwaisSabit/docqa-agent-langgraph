from docqa_agent.cli import DEMO_QUESTIONS, build_parser, main, run_chat, run_demo
from docqa_agent.graph import DocQAAgent
from docqa_agent.mock_model import ExtractiveMockChatModel


def test_parser_defaults_to_demo():
    args = build_parser().parse_args([])
    assert args.command is None
    assert args.thread == "default"


def test_parser_reads_ask_question_words():
    args = build_parser().parse_args(["ask", "when", "does", "it", "open"])
    assert args.command == "ask"
    assert args.question == ["when", "does", "it", "open"]


def test_cli_ask_prints_cited_answer(capsys):
    assert main(["ask", "What", "is", "the", "fine", "for", "a", "late", "book?"]) == 0
    output = capsys.readouterr().out
    assert "10 rupees per day" in output
    assert "[library-guide.md#chunk-" in output


def test_cli_list_and_stats(capsys):
    assert main(["list"]) == 0
    assert "course-handbook.md" in capsys.readouterr().out
    assert main(["stats"]) == 0
    assert '"documents": 3' in capsys.readouterr().out


def test_cli_demo_runs_seeded_questions(capsys):
    assert main(["demo"]) == 0
    output = capsys.readouterr().out
    for question in DEMO_QUESTIONS:
        assert question in output
    # The last demo question is deliberately uncovered.
    assert "could not find" in output.lower()


def test_cli_missing_docs_dir_returns_error(capsys, tmp_path):
    assert main(["--docs", str(tmp_path / "missing"), "list"]) == 2
    assert "Error" in capsys.readouterr().err


def test_cli_custom_docs_dir(capsys, tmp_path):
    (tmp_path / "notes.md").write_text(
        "The workshop opens at eight in the morning on weekdays.",
        encoding="utf-8",
    )
    code = main(["--docs", str(tmp_path), "ask", "When does the workshop open?"])
    assert code == 0
    output = capsys.readouterr().out
    assert "eight" in output
    assert "[notes.md#chunk-0]" in output


def test_run_demo_returns_answers(store, capsys):
    agent = DocQAAgent(store=store, model=ExtractiveMockChatModel())
    answers = run_demo(agent)
    assert len(answers) == len(DEMO_QUESTIONS)
    assert "five books" in answers[0]


def test_run_chat_answers_then_quits(store, capsys):
    agent = DocQAAgent(store=store, model=ExtractiveMockChatModel())
    replies = iter(["What is the fine for a late book?", "quit"])
    assert run_chat(agent, "chat", input_fn=lambda prompt: next(replies)) == 0
    assert "10 rupees" in capsys.readouterr().out
