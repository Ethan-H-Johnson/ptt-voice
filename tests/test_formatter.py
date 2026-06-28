from ptt_voice._formatter import voice_format


def test_prose_passthrough():
    text = "I've applied a 5mm hole to the top face."
    assert voice_format(text) == text


def test_empty():
    assert voice_format("") == ""


def test_whitespace_stripped():
    assert voice_format("  hello  ") == "hello"


def test_react_last_observation():
    text = (
        "Thought: I need to check status.\n"
        "Observation: none\n"
        "Thought: Now running.\n"
        "Observation: Done processing.\n"
        "Next: respond"
    )
    assert voice_format(text) == "Done processing."


def test_react_skips_none_observation():
    text = "Thought: thinking\nObservation: none\nPlan: fallback"
    assert voice_format(text) == "fallback"


def test_react_plan_fallback():
    text = "Thought: analysing\nPlan: Execute the task now"
    assert voice_format(text) == "Execute the task now"


def test_react_thought_last_fallback():
    text = "Thought: Processing complete"
    assert voice_format(text) == "Processing complete"


def test_no_exception_on_arbitrary():
    result = voice_format("some completely random string !!!@##")
    assert isinstance(result, str)
