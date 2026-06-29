import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock
from ptt_voice import VoiceConfig
from ptt_voice.pipeline import VoicePipeline


def _pipeline(handler=None, **cfg_kwargs):
    config = VoiceConfig(**cfg_kwargs)
    p = VoicePipeline(config, handler=handler or (lambda t: f"echo: {t}"))
    p._ptt = MagicMock()
    p._no_tts = True   # suppress actual TTS
    p._debug_stt = False
    return p


async def _run(pipeline, *transcriptions):
    """Feed transcriptions then 'quit'. Capture all _say() calls."""
    spoken: list[str] = []
    seq = list(transcriptions) + ["quit"]
    idx = 0

    async def next_transcription():
        nonlocal idx
        val = seq[idx]
        idx += 1
        if callable(val):
            return await val()
        return val

    pipeline._ptt.next_transcription = next_transcription

    async def capture_say(text: str) -> None:
        spoken.append(text)

    pipeline._say = capture_say
    await pipeline.run()
    return spoken


# --- Basic run loop ---

async def test_empty_transcription_says_didnt_catch():
    p = _pipeline()
    spoken = await _run(p, "")
    assert any("didn't catch" in s for s in spoken)


async def test_quit_word_exits_loop():
    p = _pipeline()
    spoken = await _run(p)  # immediately hits quit
    assert any("Goodbye" in s for s in spoken)


async def test_handler_response_spoken():
    p = _pipeline(handler=lambda t: "handler reply")
    spoken = await _run(p, "hello there world")
    assert any("handler reply" in s for s in spoken)


async def test_handler_exception_spoken_as_error():
    def bad_handler(t):
        raise ValueError("boom")

    p = _pipeline(handler=bad_handler)
    spoken = await _run(p, "trigger error")
    assert any("Error" in s for s in spoken)


# --- Safety gate ---

async def test_safety_affirmative_calls_handler():
    called_with = []

    def handler(t):
        called_with.append(t)
        return "done"

    p = _pipeline(
        handler=handler,
        safety_commands={"approve": "Say yes or no."},
    )
    spoken = await _run(p, "approve", "yes")
    assert called_with == ["approve"]


async def test_safety_negative_skips_handler():
    called_with = []

    def handler(t):
        called_with.append(t)
        return "done"

    p = _pipeline(
        handler=handler,
        safety_commands={"approve": "Say yes or no."},
    )
    spoken = await _run(p, "approve", "no")
    assert called_with == []
    assert any("Cancelled" in s for s in spoken)


async def test_safety_ambiguous_response_cancels():
    p = _pipeline(safety_commands={"approve": "Say yes or no."})
    spoken = await _run(p, "approve", "maybe")
    assert any("didn't understand" in s for s in spoken)


async def test_safety_timeout_cancels():
    async def slow():
        await asyncio.sleep(0.2)
        return "yes"

    p = _pipeline(
        safety_commands={"approve": "Say yes or no."},
        confirmation_timeout_s=0.05,
    )
    spoken = await _run(p, "approve", slow)
    assert any("timed out" in s for s in spoken)
