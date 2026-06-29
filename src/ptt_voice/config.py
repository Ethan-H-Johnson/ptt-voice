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
    # Integers are sounddevice indices (sd:N from enumerate_devices()).
    # Can also be set via AUDIO_INPUT_DEVICE / AUDIO_OUTPUT_DEVICE env vars.
    audio_input_device: int | None = None
    audio_output_device: int | None = None

    # --- LLM-assisted device selection (opt-in, requires [device-llm] extra) ---
    device_selector_enabled: bool = False
    device_selector_model: str = "qwen2.5:7b-instruct"
    local_llm_endpoint: str = "http://localhost:11434/v1"

    # --- Diagnostics ---
    # When True, VoicePipeline.start() logs enumerate_devices() output at INFO
    # before device selection — useful for debugging device mismatches.
    device_log_on_start: bool = False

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
        """Build config from environment variables.

        Reads:
          FISH_AUDIO_API_KEY       → fish_api_key
          FISH_VOICE_REFERENCE_ID  → fish_reference_id
          AUDIO_INPUT_DEVICE       → audio_input_device  (integer)
          AUDIO_OUTPUT_DEVICE      → audio_output_device (integer)

        Explicit kwargs override env vars.
        """
        kwargs: dict[str, object] = {
            "fish_api_key": os.environ.get("FISH_AUDIO_API_KEY", ""),
            "fish_reference_id": os.environ.get("FISH_VOICE_REFERENCE_ID", ""),
        }
        for env_var, field_name in [
            ("AUDIO_INPUT_DEVICE", "audio_input_device"),
            ("AUDIO_OUTPUT_DEVICE", "audio_output_device"),
        ]:
            raw = os.environ.get(env_var)
            if raw is not None:
                try:
                    kwargs[field_name] = int(raw)
                except ValueError:
                    pass  # non-integer value ignored; field keeps its default
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]
