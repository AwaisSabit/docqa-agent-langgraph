def test_history_records_each_turn(agent):
    agent.ask("What is the fine for a late book?", thread_id="t1")
    agent.ask("How many books can a member borrow?", thread_id="t1")
    history = agent.history("t1")
    assert len(history) == 2
    assert history[0]["question"].startswith("What is the fine")
    assert history[0]["citations"]


def test_threads_keep_separate_history(agent):
    agent.ask("What is the fine for a late book?", thread_id="one")
    assert len(agent.history("one")) == 1
    assert agent.history("two") == []


def test_follow_up_uses_previous_question(agent):
    agent.ask("When does the library open on Saturday?", thread_id="chat")
    result = agent.ask("What about on Sunday?", thread_id="chat")
    assert result.is_follow_up
    assert "Sunday" in result.answer
    assert "11" in result.answer


def test_follow_up_without_history_is_not_expanded(agent):
    result = agent.ask("What about on Sunday?", thread_id="fresh")
    assert not result.is_follow_up


def test_new_topic_after_history_is_not_a_follow_up(agent):
    agent.ask("What is the fine for a late book?", thread_id="chat")
    result = agent.ask(
        "How much is the weekend course fee and can it be paid in instalments?",
        thread_id="chat",
    )
    assert not result.is_follow_up
    assert "12,000 rupees" in result.answer


def test_reset_thread_clears_history(agent):
    agent.ask("What is the fine for a late book?", thread_id="t1")
    agent.reset_thread("t1")
    assert agent.history("t1") == []
