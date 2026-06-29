# ptt-voice Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add test coverage for all untested pipeline logic and fix three latent code issues.

**Architecture:** Four new test modules using `unittest.mock` and `pytest-asyncio` — no audio hardware required. Three targeted code fixes in `pipeline.py` and `tts.py`.

**Tech Stack:** Python 3.11+, pytest, pytest-asyncio, unittest.mock

## Global Constraints

- All tests must pass without audio hardware, API keys, or a running Ollama instance
- `pytest-asyncio` asyncio_mode is already set to `"auto"` in `pyproject.toml`
- Python 3.11+ target
- Run tests with: `pytest -v`

---

### Task 1: STT unit tests

**Files:**
- Create: `tests/test_stt.py`

**Interfaces:**
- Consumes: `ptt_voice.stt.TranscriptionResult`, `ptt_voice.stt.STTEngine`
- Produces: nothing (test-only)

- [ ] **Step 1: Write `tests/test_stt.py`**

```python
import sys
import numpy as np
import pytest
from ptt_voice.stt import TranscriptionResult, STTEngine


def _result(logprob, no_speech):
    return TranscriptionResult(text="hi", language="en", avg_logprob=logprob, no_speech_prob=no_speech)


def test_is_confident_true():
    assert _result(-0.5, 0.1).is_confident is True


def test_is_confident_false_low_logprob():
    assert _result(-1.5, 0.1).is_confident is False


def test_is_confident_false_high_no_speech():
    assert _result(-0.5, 0.7).is_confident is False


def test_is_confident_boundary_logprob_inclusive():
    # avg_logprob == -1.0 satisfies >= -1.0
    assert _result(-1.0, 0.1).is_confident is True


def test_is_confident_boundary_no_speech_exclusive():
    # no_speech_prob == 0.6 fails < 0.6
    assert _result(-0.5, 0.6).is_confident is False


def test_denoise_passthrough_without_noisereduce(monkeypatch):
    monkeypatch.setitem(sys.modules, "noisereduce", None)
    engine = STTEngine()
    audio = np.zeros(16000, dtype=np.float32)
    result = engine._denoise(audio)
    np.testing.assert_array_equal(result, audio)
```

- [ ] **Step 2: Run tests to verify they pass**

```
pytest tests/test_stt.py -v
```

Expected: 6 passed

- [ ] **Step 3: Commit**

```bash
git add tests/test_stt.py
git commit -m "test: add STT TranscriptionResult and denoise unit tests"
```

---

### Task 2: TTS unit tests (SentenceChunker + _chunk_sentences)

**Files:**
- Create: `tests/test_tts.py`

**Interfaces:**
- Consumes: `ptt_voice.tts.SentenceChunker`, `ptt_voice.tts.TTSEngine`
- Produces: nothing (test-only)

- [ ] **Step 1: Write `tests/test_tts.py`**

```python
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
    assert len(result) == 2
    assert "5.5mm" in result[0]


def test_chunk_short_merged_into_next():
    # "Hi." (3 chars) is below 20 — accumulates into pending until combined >= 20
    result = _engine()._chunk_sentences("Hi. This is the longer second sentence here.")
    assert result == ["Hi. This is the longer second sentence here."]


def test_chunk_short_final_flushed():
    # Short last chunk goes to pending then flushed after the loop
    result = _engine()._chunk_sentences("This is a long first sentence here. Hi.")
    assert result == ["This is a long first sentence here.", "Hi."]
```

- [ ] **Step 2: Run tests**

```
pytest tests/test_tts.py -v
```

Expected: 17 passed

- [ ] **Step 3: Commit**

```bash
git add tests/test_tts.py
git commit -m "test: add SentenceChunker and TTSEngine._chunk_sentences unit tests"
```

---

### Task 3: Device selector unit tests

**Files:**
- Create: `tests/test_devices.py`

**Interfaces:**
- Consumes: `ptt_voice.devices.AudioDeviceSelector`
- Produces: nothing (test-only)

- [ ] **Step 1: Write `tests/test_devices.py`**

```python
from ptt_voice.devices import AudioDeviceSelector


def _sel():
    return AudioDeviceSelector.__new__(AudioDeviceSelector)


def test_parse_valid_response():
    text = '{"input_index": 1, "output_index": 2, "rationale": "USB mic preferred"}'
    assert _sel()._parse_response(text, device_count=5) == (1, 2, "USB mic preferred")


def test_parse_no_rationale_defaults_empty():
    text = '{"input_index": 1, "output_index": 2}'
    assert _sel()._parse_response(text, device_count=5) == (1, 2, "")


def test_parse_no_json_returns_none():
    assert _sel()._parse_response("No JSON at all here", device_count=5) is None


def test_parse_input_index_out_of_bounds():
    text = '{"input_index": 99, "output_index": 1, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_output_index_out_of_bounds():
    text = '{"input_index": 1, "output_index": 99, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_malformed_json():
    assert _sel()._parse_response("{bad: json}", device_count=5) is None


def test_parse_missing_required_key():
    # Missing output_index — KeyError caught → None
    text = '{"input_index": 1, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_zero_indices_valid():
    text = '{"input_index": 0, "output_index": 0, "rationale": "default"}'
    assert _sel()._parse_response(text, device_count=5) == (0, 0, "default")
```

- [ ] **Step 2: Run tests**

```
pytest tests/test_devices.py -v
```

Expected: 8 passed

- [ ] **Step 3: Commit**

```bash
git add tests/test_devices.py
git commit -m "test: add AudioDeviceSelector._parse_response unit tests"
```

---

### Task 4: Pipeline run loop tests

**Files:**
- Create: `tests/test_pipeline_run.py`

**Interfaces:**
- Consumes: `ptt_voice.VoiceConfig`, `ptt_voice.pipeline.VoicePipeline`
- Produces: nothing (test-only)

- [ ] **Step 1: Write `tests/test_pipeline_run.py`**

```python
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
```

- [ ] **Step 2: Run tests**

```
pytest tests/test_pipeline_run.py -v
```

Expected: 8 passed

- [ ] **Step 3: Commit**

```bash
git add tests/test_pipeline_run.py
git commit -m "test: add pipeline run loop edge case tests"
```

---

### Task 5: Code fixes (get_event_loop, print→logger, chunk identity)

**Files:**
- Modify: `src/ptt_voice/pipeline.py`
- Modify: `src/ptt_voice/tts.py`

**Interfaces:**
- Consumes: nothing new
- Produces: same public API, behaviorally identical

#### Fix 1 — `asyncio.get_event_loop()` → `asyncio.get_running_loop()`

- [ ] **Step 1: Fix `pipeline.py` — two call sites**

In `src/ptt_voice/pipeline.py`, find and replace both occurrences:

Line ~70 inside `start()`:
```python
# Before
loop = asyncio.get_event_loop()
# After
loop = asyncio.get_running_loop()
```

Line ~157 inside `run()`:
```python
# Before
loop = asyncio.get_event_loop()
# After
loop = asyncio.get_running_loop()
```

- [ ] **Step 2: Fix `tts.py` — one call site**

In `src/ptt_voice/tts.py` inside `_stream_chunk()` (~line 93):
```python
# Before
loop = asyncio.get_event_loop()
# After
loop = asyncio.get_running_loop()
```

#### Fix 2 — `print()` → `logger.debug()` in `pipeline.py`

- [ ] **Step 3: Replace three print() calls**

In `src/ptt_voice/pipeline.py`, replace all three debug prints:

```python
# Before (line ~141, inside run()):
if self._debug_stt:
    print(f"[STT] {text!r}")

# After:
logger.debug("[STT] %r", text)
```

```python
# Before (line ~166, inside run()):
if self._debug_stt or self._no_tts:
    print(f"[Response] {formatted}")

# After:
logger.debug("[Response] %s", formatted)
```

```python
# Before (line ~182, inside _say()):
if self._debug_stt or self._no_tts:
    print(f"[TTS] {text}")

# After:
logger.debug("[TTS] %s", text)
```

Note: remove the `if self._debug_stt` / `if self._debug_stt or self._no_tts` guards around the replaced prints — `logger.debug()` is a no-op unless the caller enables DEBUG level logging, which is a better gating mechanism.

#### Fix 3 — Dead identity check in `tts._chunk_sentences()`

- [ ] **Step 4: Fix the identity comparison in `tts.py`**

In `src/ptt_voice/tts.py`, `_chunk_sentences` method, replace the loop:

```python
# Before:
for chunk in raw_chunks:
    chunk = chunk.replace("\x00", ".").strip()
    if not chunk:
        continue
    combined = (pending + " " + chunk).strip() if pending else chunk
    if len(combined) < 20 and chunk is not raw_chunks[-1]:
        pending = combined
    else:
        chunks.append(combined)
        pending = ""

# After:
for i, chunk in enumerate(raw_chunks):
    chunk = chunk.replace("\x00", ".").strip()
    if not chunk:
        continue
    combined = (pending + " " + chunk).strip() if pending else chunk
    if len(combined) < 20 and i < len(raw_chunks) - 1:
        pending = combined
    else:
        chunks.append(combined)
        pending = ""
```

- [ ] **Step 5: Run full test suite**

```
pytest -v
```

Expected: all tests pass (39+ total)

- [ ] **Step 6: Commit**

```bash
git add src/ptt_voice/pipeline.py src/ptt_voice/tts.py
git commit -m "fix: get_running_loop(), logger.debug() for debug output, enumerate in chunk loop"
```
