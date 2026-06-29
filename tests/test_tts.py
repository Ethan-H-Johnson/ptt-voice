from ptt_voice.tts import SentenceChunker, TTSEngine


# --- SentenceChunker ---

def test_feed_below_min_chars_false():
    c = SentenceChunker()
    assert c.feed("Hello") is False


def test_feed_boundary_triggers_true():
    c = SentenceChunker()
    c._buf = "This is a sentence"
    result = c.feed(". Next one begins.")
    assert result is True


def test_feed_max_chars_triggers_true():
    c = SentenceChunker()
    assert c.feed("a" * 501) is True


def test_flush_splits_at_boundary():
    c = SentenceChunker()
    c._buf = "First sentence. Second sentence."
    result = c.flush()
    assert result == "First sentence."
    assert c._buf == "Second sentence."


def test_flush_returns_all_when_no_boundary():
    c = SentenceChunker()
    c._buf = "No boundary here"
    result = c.flush()
    assert result == "No boundary here"
    assert c._buf == ""


def test_flush_empty_buffer():
    c = SentenceChunker()
    assert c.flush() == ""


def test_remainder_drains_buffer():
    c = SentenceChunker()
    c._buf = "Some leftover text"
    result = c.remainder()
    assert result == "Some leftover text"
    assert c._buf == ""


def test_has_boundary_decimal_not_split():
    c = SentenceChunker()
    c._buf = "Use a 5.5mm drill bit for"
    assert c._has_boundary() is False


def test_has_boundary_abbreviation_not_split():
    c = SentenceChunker()
    c._buf = "Consult with Dr. Smith about"
    assert c._has_boundary() is False


def test_has_boundary_true_on_sentence_end():
    c = SentenceChunker()
    c._buf = "This is a sentence. Next one"
    assert c._has_boundary() is True


# --- TTSEngine._chunk_sentences ---

def _engine():
    # Instantiate without __init__ to avoid requiring API keys
    return TTSEngine.__new__(TTSEngine)


def test_chunk_empty_returns_empty():
    assert _engine()._chunk_sentences("") == []


def test_chunk_single_sentence():
    result = _engine()._chunk_sentences("Hello world.")
    assert result == ["Hello world."]


def test_chunk_two_long_sentences():
    result = _engine()._chunk_sentences(
        "This is the first sentence here. This is the second sentence here."
    )
    assert len(result) == 2
    assert result[0] == "This is the first sentence here."
    assert result[1] == "This is the second sentence here."


def test_chunk_abbreviation_not_split():
    result = _engine()._chunk_sentences("Ask Dr. Smith tomorrow. He will help you.")
    assert len(result) == 2
    assert "Dr. Smith" in result[0]


def test_chunk_decimal_not_split():
    result = _engine()._chunk_sentences("Drill a 5.5mm hole. Then sand it smooth.")
    assert len(result) == 1
    assert "5.5mm" in result[0]


def test_chunk_short_merged_into_next():
    # "Hi." (3 chars) is below 20 — accumulates into pending until combined >= 20
    result = _engine()._chunk_sentences("Hi. This is the longer second sentence here.")
    assert result == ["Hi. This is the longer second sentence here."]


def test_chunk_short_final_flushed():
    # Short last chunk goes to pending then flushed after the loop
    result = _engine()._chunk_sentences("This is a long first sentence here. Hi.")
    assert result == ["This is a long first sentence here.", "Hi."]
