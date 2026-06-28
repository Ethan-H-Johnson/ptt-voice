from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class VoiceConfig:
    """All configuration for the ptt-voice pipeline.

    Minimal working example (no TTS, CPU STT):
        config = VoiceConfig()
        pipeline = VoicePipeline(config, handler=my_fn)

    Enable TTS:
        config = VoiceConfig(tts_enabled=True, fish_api_key="...", fish_reference_id="...")

    Enable GPU STT:
        config = VoiceConfig(stt_device="cuda", stt_compute_type="float16")
    """

    # --- STT (faster-whisper) ---
    stt_model: str = "base.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "en"
    stt_beam_size: int = 5

    # --- PTT ---
    ptt_key: str = "scroll_lock"
    max_recording_s: float = 30.0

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
    # Exact phrases (case-insensitive) that require spoken yes/no before handler runs.
    # { "approve": "This will apply permanently. Say yes to confirm or no to cancel." }
    safety_commands: dict[str, str] = field(default_factory=dict)

    # Regex-based safety patterns for multi-phrase matching.
    # [ (r"^(delete|remove)\s+all$", "This deletes everything. Say yes or no.") ]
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
