# RNNoise + Medium Model + Initial Prompt Upgrade Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade ptt-voice to use RNNoise for noise suppression, switch default STT model to medium.en, and add a configurable initial prompt pre-seeded with technical jargon.

**Architecture:** Three focused changes — config defaults + new fields, STT initial_prompt wiring, and RNNoise integration in PTTHandler (record at 48kHz → RNNoise → downsample to 16kHz → STT). All new functionality is opt-in or backward-compatible.

**Tech Stack:** `rnnoise-python>=0.1`, `scipy>=1.10` (resampling), faster-whisper `initial_prompt` param

## Global Constraints

- `rnnoise_enabled` must default to `False` — existing behavior unchanged unless opted in
- RNNoise requires `[rnnoise]` optional extra; gracefully skip (log warning) if not installed
- Recording at 48kHz only when `rnnoise_enabled=True`; 16kHz otherwise (no regression)
- `stt_initial_prompt` must be configurable in `VoiceConfig` with a meaningful default
- `stt_model` default changes from `"base.en"` to `"medium.en"` — existing override still works
- All tests pass without audio hardware or API keys
- Python 3.11+

---

### Task 1: Config + pyproject.toml

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/ptt_voice/config.py`

**Interfaces:**
- Produces: `VoiceConfig.stt_initial_prompt: str`, `VoiceConfig.rnnoise_enabled: bool`, `VoiceConfig.stt_model` default `"medium.en"`

- [ ] **Step 1: Add rnnoise optional extra to `pyproject.toml`**

```toml
[project.optional-dependencies]
# FISH Audio TTS support
tts = ["httpx>=0.27.0"]
# Spectral noise reduction in STT (improves accuracy in noisy environments)
denoise = ["noisereduce>=3.0.0"]
# RNNoise ML-based noise suppression (better than spectral; requires scipy for resampling)
rnnoise = ["rnnoise-python>=0.1", "scipy>=1.10"]
# LLM-assisted audio device selection (requires a running Ollama instance)
device-llm = ["openai>=1.0.0"]
# Everything
all = [
    "httpx>=0.27.0",
    "noisereduce>=3.0.0",
    "rnnoise-python>=0.1",
    "scipy>=1.10",
    "openai>=1.0.0",
]
```

- [ ] **Step 2: Update `src/ptt_voice/config.py`**

Replace the `stt_model` default and add two new fields. Full updated dataclass:

```python
from __future__ import annotations

import os
from dataclasses import dataclass, field

_DEFAULT_INITIAL_PROMPT = (
    "ROS, URDF, servo, actuator, stepper motor, inverse kinematics, end effector, "
    "SLAM, IMU, LiDAR, odometry, PID controller, torque, velocity, waypoint, "
    "PCB, GPIO, I2C, SPI, PWM, FPGA, firmware, bootloader, interrupt, "
    "Arduino, Raspberry Pi, STM32, ESP32, microcontroller, oscilloscope, JTAG, "
    "API, SDK, async, mutex, thread, callback, websocket, Docker, Kubernetes, "
    "CI/CD, refactor, deploy, git, diff, commit, "
    "arc reactor, repulsor, Jarvis, FRIDAY, exoskeleton, nanobot, heads-up display"
)


@dataclass
class VoiceConfig:
    """All configuration for the ptt-voice pipeline."""

    # --- STT (faster-whisper) ---
    stt_model: str = "medium.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "en"
    stt_beam_size: int = 5
    stt_initial_prompt: str = _DEFAULT_INITIAL_PROMPT

    # --- PTT ---
    ptt_key: str = "scroll_lock"
    max_recording_s: float = 30.0

    # --- RNNoise ML noise suppression (opt-in, requires [rnnoise] extra) ---
    # Records at 48kHz, applies RNNoise, downsamples to 16kHz before STT.
    rnnoise_enabled: bool = False

    # --- TTS: FISH Audio (disabled by default, requires API key) ---
    tts_enabled: bool = False
    fish_api_key: str = ""
    fish_reference_id: str = ""
    fish_api_url: str = "https://api.fish.audio/v1/tts"
    fish_format: str = "wav"
    fish_sample_rate: int = 44100

    # --- Audio devices (None = system default) ---
    audio_input_device: int | None = None
    audio_output_device: int | None = None

    # --- LLM-assisted device selection (opt-in, requires [device-llm] extra) ---
    device_selector_enabled: bool = False
    device_selector_model: str = "qwen2.5:7b-instruct"
    local_llm_endpoint: str = "http://localhost:11434/v1"

    # --- Safety confirmation gate ---
    safety_commands: dict[str, str] = field(default_factory=dict)
    safety_patterns: list[tuple[str, str]] = field(default_factory=list)

    # --- Session control ---
    quit_words: frozenset[str] = field(
        default_factory=lambda: frozenset(
            ["quit", "exit", "goodbye", "bye", "stop listening"]
        )
    )
    confirmation_timeout_s: float = 10.0

    @classmethod
    def from_env(cls, **overrides: object) -> "VoiceConfig":
        """Build config reading FISH_AUDIO_API_KEY and FISH_VOICE_REFERENCE_ID from env."""
        return cls(
            fish_api_key=os.environ.get("FISH_AUDIO_API_KEY", ""),
            fish_reference_id=os.environ.get("FISH_VOICE_REFERENCE_ID", ""),
            **overrides,  # type: ignore[arg-type]
        )
```

- [ ] **Step 3: Run existing tests to confirm no regression**

```
pytest tests/test_config.py -v
```

Expected: all existing config tests pass. Note: `test_defaults` checks `stt_model == "base.en"` — update that assertion to `"medium.en"`.

- [ ] **Step 4: Fix `test_config.py` default assertion**

In `tests/test_config.py`, line `assert c.stt_model == "base.en"` → `assert c.stt_model == "medium.en"`.

- [ ] **Step 5: Run all tests**

```
pytest -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/ptt_voice/config.py tests/test_config.py
git commit -m "feat: medium.en default model, stt_initial_prompt, rnnoise_enabled config"
```

---

### Task 2: STT initial_prompt wiring

**Files:**
- Modify: `src/ptt_voice/stt.py`
- Modify: `src/ptt_voice/pipeline.py`
- Modify: `tests/test_stt.py`

**Interfaces:**
- Consumes: `VoiceConfig.stt_initial_prompt` (from Task 1)
- Produces: `STTEngine.__init__(initial_prompt: str = "")`, `STTEngine.transcribe()` passes it to faster-whisper

- [ ] **Step 1: Add `initial_prompt` to `STTEngine`**

In `src/ptt_voice/stt.py`, update `__init__` and `transcribe()`:

```python
class STTEngine:
    def __init__(
        self,
        model_name: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        beam_size: int = 5,
        initial_prompt: str = "",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._beam_size = beam_size
        self._initial_prompt = initial_prompt
        self._sample_rate = 16000
        self._model = None
```

In `transcribe()`, add `initial_prompt` to both `model.transcribe()` call sites (the normal path and the CUDA fallback path):

```python
segments_gen, info = self._model.transcribe(
    audio_np,
    language=self._language,
    beam_size=self._beam_size,
    vad_filter=True,
    initial_prompt=self._initial_prompt or None,
)
```

Note: pass `None` when empty string so faster-whisper uses no prompt (empty string may behave differently than None in some versions).

- [ ] **Step 2: Wire `initial_prompt` in `pipeline.py`**

In `src/ptt_voice/pipeline.py`, in `start()`, update `STTEngine` construction:

```python
from .stt import STTEngine
self._stt = STTEngine(
    model_name=self._config.stt_model,
    device=self._config.stt_device,
    compute_type=self._config.stt_compute_type,
    language=self._config.stt_language,
    beam_size=self._config.stt_beam_size,
    initial_prompt=self._config.stt_initial_prompt,
)
```

- [ ] **Step 3: Add test for initial_prompt passthrough**

In `tests/test_stt.py`, add:

```python
from unittest.mock import MagicMock, patch


def test_initial_prompt_passed_to_model():
    engine = STTEngine(initial_prompt="ROS, servo, SLAM")
    engine._model = MagicMock()
    # mock transcribe to return empty segments
    engine._model.transcribe.return_value = (iter([]), MagicMock(language="en"))

    import numpy as np
    audio = np.zeros(16000, dtype=np.float32)
    engine.transcribe(audio)

    call_kwargs = engine._model.transcribe.call_args.kwargs
    assert call_kwargs.get("initial_prompt") == "ROS, servo, SLAM"


def test_empty_initial_prompt_passes_none():
    engine = STTEngine(initial_prompt="")
    engine._model = MagicMock()
    engine._model.transcribe.return_value = (iter([]), MagicMock(language="en"))

    import numpy as np
    audio = np.zeros(16000, dtype=np.float32)
    engine.transcribe(audio)

    call_kwargs = engine._model.transcribe.call_args.kwargs
    assert call_kwargs.get("initial_prompt") is None
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_stt.py -v
```

Expected: all pass (8 total, including 2 new).

- [ ] **Step 5: Commit**

```bash
git add src/ptt_voice/stt.py src/ptt_voice/pipeline.py tests/test_stt.py
git commit -m "feat: wire stt_initial_prompt through STTEngine to faster-whisper"
```

---

### Task 3: RNNoise integration in PTTHandler

**Files:**
- Modify: `src/ptt_voice/ptt.py`
- Modify: `src/ptt_voice/pipeline.py`

**Interfaces:**
- Consumes: `VoiceConfig.rnnoise_enabled` (from Task 1)
- Produces: `PTTHandler.__init__(rnnoise_enabled: bool = False)` — when True, records at 48kHz, applies RNNoise, downsamples to 16kHz before STT

- [ ] **Step 1: Add `rnnoise_enabled` to `PTTHandler.__init__`**

In `src/ptt_voice/ptt.py`, update `PTTHandler.__init__`:

```python
def __init__(
    self,
    stt_engine: "STTEngine",
    ptt_key: str = "scroll_lock",
    sample_rate: int = 16000,
    input_device: int | None = None,
    max_recording_s: float = 30.0,
    rnnoise_enabled: bool = False,
) -> None:
    self._stt = stt_engine
    self._ptt_key_str = ptt_key.lower()
    self._rnnoise_enabled = rnnoise_enabled
    self._sample_rate = 48000 if rnnoise_enabled else sample_rate
    self._input_device = input_device
    self._max_recording_s = max_recording_s
    self._is_recording = False
    self._loop: asyncio.AbstractEventLoop | None = None
    self._queue: asyncio.Queue[str] = asyncio.Queue()
    self._listener = None
    self._evdev_devices: list = []
    self._evdev_thread: threading.Thread | None = None
    self._evdev_stop = threading.Event()
```

- [ ] **Step 2: Add `_apply_rnnoise` and `_downsample_48k_to_16k` methods**

Add these two private methods to `PTTHandler`:

```python
def _apply_rnnoise(self, audio_48k: "np.ndarray") -> "np.ndarray":
    """Apply RNNoise frame-by-frame. Gracefully skips if rnnoise-python not installed."""
    try:
        import rnnoise as _rnnoise
    except ImportError:
        logger.warning("rnnoise-python not installed; skipping RNNoise (pip install ptt-voice[rnnoise])")
        return audio_48k

    try:
        denoiser = _rnnoise.RNNoise()
        frame_size = 480  # 10ms at 48kHz
        output = audio_48k.copy()
        n_frames = len(audio_48k) // frame_size
        for i in range(n_frames):
            start = i * frame_size
            frame = audio_48k[start : start + frame_size].astype("float32")
            result = denoiser.process_frame(frame)
            # process_frame may return (vad_prob, filtered) or just filtered
            if isinstance(result, tuple):
                _, filtered = result
            else:
                filtered = result
            output[start : start + frame_size] = filtered
        return output
    except Exception as exc:
        logger.warning("RNNoise processing failed, skipping: %s", exc)
        return audio_48k

def _downsample_48k_to_16k(self, audio_48k: "np.ndarray") -> "np.ndarray":
    """Resample from 48kHz to 16kHz using scipy polyphase filter."""
    from scipy.signal import resample_poly
    return resample_poly(audio_48k, 1, 3).astype("float32")
```

- [ ] **Step 3: Apply RNNoise + downsample in `_record_and_transcribe`**

In `_record_and_transcribe`, after the recording block and before STT, add:

```python
audio = np.concatenate(frames, axis=0).flatten()

if self._rnnoise_enabled:
    audio = self._apply_rnnoise(audio)
    audio = self._downsample_48k_to_16k(audio)

try:
    result = self._stt.transcribe(audio)
    # ... rest unchanged
```

- [ ] **Step 4: Wire `rnnoise_enabled` in `pipeline.py`**

In `src/ptt_voice/pipeline.py`, in `start()`, update `PTTHandler` construction:

```python
from .ptt import PTTHandler
self._ptt = PTTHandler(
    stt_engine=self._stt,
    ptt_key=self._config.ptt_key,
    sample_rate=16000,
    input_device=input_device,
    max_recording_s=self._config.max_recording_s,
    rnnoise_enabled=self._config.rnnoise_enabled,
)
```

- [ ] **Step 5: Run full test suite**

```
pytest -v
```

Expected: all existing tests pass. No new PTTHandler tests needed here — the `_apply_rnnoise` and `_downsample_48k_to_16k` methods have graceful fallback and are exercised by integration use.

- [ ] **Step 6: Commit**

```bash
git add src/ptt_voice/ptt.py src/ptt_voice/pipeline.py
git commit -m "feat: RNNoise integration in PTTHandler (48kHz record, denoise, downsample to 16kHz)"
```

---

### Task 4: PTTHandler unit tests for RNNoise path

**Files:**
- Create: `tests/test_ptt.py`

**Interfaces:**
- Consumes: `PTTHandler._apply_rnnoise`, `PTTHandler._downsample_48k_to_16k` (from Task 3)
- Produces: nothing (test-only)

- [ ] **Step 1: Write `tests/test_ptt.py`**

```python
import sys
import numpy as np
import pytest
from unittest.mock import MagicMock
from ptt_voice.ptt import PTTHandler


def _handler(rnnoise_enabled=False):
    stt = MagicMock()
    return PTTHandler(
        stt_engine=stt,
        rnnoise_enabled=rnnoise_enabled,
    )


def test_sample_rate_16k_when_rnnoise_disabled():
    p = _handler(rnnoise_enabled=False)
    assert p._sample_rate == 16000


def test_sample_rate_48k_when_rnnoise_enabled():
    p = _handler(rnnoise_enabled=True)
    assert p._sample_rate == 48000


def test_downsample_48k_to_16k_correct_length():
    p = _handler(rnnoise_enabled=True)
    audio_48k = np.zeros(48000, dtype=np.float32)  # 1 second at 48kHz
    result = p._downsample_48k_to_16k(audio_48k)
    assert len(result) == 16000


def test_downsample_output_is_float32():
    p = _handler(rnnoise_enabled=True)
    audio = np.zeros(4800, dtype=np.float32)
    result = p._downsample_48k_to_16k(audio)
    assert result.dtype == np.float32


def test_apply_rnnoise_falls_back_without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "rnnoise", None)
    p = _handler(rnnoise_enabled=True)
    audio = np.zeros(4800, dtype=np.float32)
    result = p._apply_rnnoise(audio)
    np.testing.assert_array_equal(result, audio)
```

- [ ] **Step 2: Run tests**

```
pytest tests/test_ptt.py -v
```

Expected: 5 passed. Note: `test_downsample_*` tests require `scipy` — install with `pip install ptt-voice[rnnoise]` if not present.

- [ ] **Step 3: Run full suite**

```
pytest -v
```

Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_ptt.py
git commit -m "test: PTTHandler RNNoise path — sample rate, downsample, graceful fallback"
```
