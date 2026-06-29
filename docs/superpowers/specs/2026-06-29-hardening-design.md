# ptt-voice Hardening Design

**Date:** 2026-06-29
**Goal:** Personal robustness — add test coverage for untested pipeline logic and fix three latent code issues.

## Context

The ptt-voice pipeline has solid core logic but untested edge cases in the run loop, TTS chunking, STT confidence, and device selection. Three latent code issues exist that don't cause visible bugs yet but will degrade gracefully or error on Python 3.12+.

## Scope

Two areas of work:
1. Four new test modules covering previously untested logic (no hardware required, all mocked)
2. Three targeted code fixes

---

## Tests

### `tests/test_stt.py`

`TranscriptionResult.is_confident`:
- High `avg_logprob` + low `no_speech_prob` → `True`
- Boundary values (logprob = -1.0, no_speech = 0.6)
- High `no_speech_prob` alone → `False`
- Very low `avg_logprob` alone → `False`

`STTEngine._denoise`:
- Returns input array unchanged when `noisereduce` not installed

### `tests/test_tts.py`

`SentenceChunker`:
- `feed()` returns `False` when buffer below `_MIN_CHARS`
- `feed()` returns `True` when sentence boundary reached
- `feed()` returns `True` when buffer hits `_MAX_CHARS`
- `flush()` splits at sentence boundary, leaves remainder in buffer
- `flush()` returns full buffer when no boundary (final drain)
- `remainder()` drains and clears buffer
- `_has_boundary()` does not trigger on decimal (`5.5`)
- `_has_boundary()` does not trigger on abbreviations (`Dr.`, `Mr.`)

`TTSEngine._chunk_sentences`:
- Basic multi-sentence split
- Abbreviations (`Dr. Smith`) not split
- Decimals (`5.5mm`) not split
- Short chunks (< 20 chars) merged with next
- Empty string → empty list

### `tests/test_pipeline_run.py`

Mock `PTTHandler.next_transcription()` with controlled async sequences.
Mock `TTSEngine.speak()` as an async no-op. Run `pipeline.run()` in an asyncio test.

Cases:
- Empty transcription → says "I didn't catch that", continues loop
- Quit word → says "Goodbye", loop exits cleanly
- Handler raises exception → says error string (`"Error: ..."`)
- Safety match + affirmative response → handler called with original text
- Safety match + negative response → handler not called, says "Cancelled"
- Safety match + timeout → says "Confirmation timed out. Command cancelled."
- Safety match + ambiguous response → says "I didn't understand. Command cancelled."

### `tests/test_devices.py`

`AudioDeviceSelector._parse_response(text, device_count)`:
- Valid JSON with in-bounds indices → returns `(in_idx, out_idx, rationale)`
- String with no JSON → `None`
- JSON with `input_index` out of range → `None`
- JSON with `output_index` out of range → `None`
- Malformed JSON → `None`

---

## Code Fixes

### Fix 1 — `asyncio.get_event_loop()` → `asyncio.get_running_loop()`

`get_event_loop()` is deprecated since 3.10 and can raise in Python 3.12+ when no current event loop policy is set. All three call sites are inside `async` functions where a loop is already running, so `get_running_loop()` is correct.

Files/lines:
- `src/ptt_voice/pipeline.py:70` (inside `start()`)
- `src/ptt_voice/pipeline.py:157` (inside `run()`)
- `src/ptt_voice/tts.py:93` (inside `_stream_chunk()`)

### Fix 2 — `print()` → `logger.debug()` in `pipeline.py`

Three `print()` calls used for debug output in the run loop. Replace with `logger.debug()` so users control verbosity through standard logging config rather than the `debug_stt` flag-gated print. The `debug_stt` flag can remain as a way to set log level programmatically if desired, but the output should go through the logger.

Lines: 141, 166, 182 in `src/ptt_voice/pipeline.py`.

### Fix 3 — Dead identity check in `tts._chunk_sentences()`

`chunk is not raw_chunks[-1]` (line 163) is always `True` because `chunk = chunk.replace(...).strip()` creates a new string object, breaking identity. Behavior is accidentally correct (pending is flushed after the loop), but the code is misleading. Fix: use `enumerate` and compare index: `i < len(raw_chunks) - 1`.

---

## Verification

Run the full test suite: `pytest -v`

All tests must pass without audio hardware. Tests for the pipeline run loop use mocks and `pytest-asyncio`. No external services or API keys required.

Check Python 3.12 compatibility: `python -c "import asyncio; asyncio.run(main())"` with a simple pipeline (no hardware) should emit no DeprecationWarnings.
