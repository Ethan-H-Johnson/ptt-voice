from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
from typing import Callable, TYPE_CHECKING

from ._formatter import voice_format as _default_format

if TYPE_CHECKING:
    from .config import VoiceConfig

logger = logging.getLogger(__name__)

_AFFIRMATIVES = frozenset([
    "yes", "yeah", "yep", "confirm", "go", "do it", "proceed",
    "ok", "okay", "affirm", "correct", "right",
])
_NEGATIVES = frozenset([
    "no", "cancel", "stop", "abort", "nope", "don't",
    "wait", "hold on", "not yet", "negative",
])


class VoicePipeline:
    """Async PTT → STT → handler → TTS coordinator.

    Args:
        config:    VoiceConfig instance.
        handler:   Sync callable (str) -> str. Called in a thread pool — safe to block.
        formatter: Optional (str) -> str to rewrite handler output before TTS.
                   Defaults to ReAct-aware passthrough.
    """

    def __init__(
        self,
        config: "VoiceConfig",
        handler: Callable[[str], str],
        formatter: Callable[[str], str] | None = None,
    ) -> None:
        self._config = config
        self._handler = handler
        self._formatter = formatter if formatter is not None else _default_format
        self._interrupt_event: asyncio.Event = asyncio.Event()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="ptt-voice"
        )
        self._stt = None
        self._tts = None
        self._ptt = None
        self._no_tts = False
        self._debug_stt = False

        # Compile safety patterns once at init
        self._compiled_safety: list[tuple[re.Pattern[str], str]] = []
        for phrase, prompt in config.safety_commands.items():
            self._compiled_safety.append(
                (re.compile(rf"^\s*{re.escape(phrase)}\s*$", re.I), prompt)
            )
        for raw_pattern, prompt in config.safety_patterns:
            self._compiled_safety.append(
                (re.compile(raw_pattern, re.I), prompt)
            )

    async def start(self, no_tts: bool = False, debug_stt: bool = False) -> None:
        """Load models, start PTT listener, play ready chime."""
        self._no_tts = no_tts
        self._debug_stt = debug_stt
        loop = asyncio.get_running_loop()

        input_device = self._config.audio_input_device
        output_device = self._config.audio_output_device

        if self._config.device_log_on_start:
            from .devices import enumerate_devices
            device_info = await loop.run_in_executor(self._executor, enumerate_devices)
            logger.info("Device inventory:\n%s", device_info)

        if self._config.device_selector_enabled and (input_device is None or output_device is None):
            logger.info("Running LLM audio device selection...")
            from .devices import AudioDeviceSelector
            selector = AudioDeviceSelector(
                self._config.local_llm_endpoint,
                self._config.device_selector_model,
            )
            pair = await loop.run_in_executor(self._executor, selector.select)
            logger.info(
                "Selected: input=%s (%s), output=%s (%s) — %s",
                pair.input_index, pair.input_name,
                pair.output_index, pair.output_name,
                pair.rationale,
            )
            if input_device is None:
                input_device = pair.input_index
            if output_device is None:
                output_device = pair.output_index

        from .stt import STTEngine
        self._stt = STTEngine(
            model_name=self._config.stt_model,
            device=self._config.stt_device,
            compute_type=self._config.stt_compute_type,
            language=self._config.stt_language,
            beam_size=self._config.stt_beam_size,
            initial_prompt=self._config.stt_initial_prompt,
        )
        logger.info("Loading STT model %s...", self._config.stt_model)
        await loop.run_in_executor(self._executor, self._stt._load)

        if not no_tts and self._config.tts_enabled:
            if not self._config.fish_api_key:
                logger.warning("tts_enabled=True but fish_api_key is empty — TTS disabled.")
            else:
                from .tts import TTSEngine
                self._tts = TTSEngine(
                    api_key=self._config.fish_api_key,
                    reference_id=self._config.fish_reference_id,
                    api_url=self._config.fish_api_url,
                    output_device=output_device,
                    sample_rate=self._config.fish_sample_rate,
                    fmt=self._config.fish_format,
                )

        from .ptt import PTTHandler
        self._ptt = PTTHandler(
            stt_engine=self._stt,
            ptt_key=self._config.ptt_key,
            sample_rate=16000,
            input_device=input_device,
            max_recording_s=self._config.max_recording_s,
            rnnoise_enabled=self._config.rnnoise_enabled,
        )
        self._ptt.start(loop)

        ptt_label = self._config.ptt_key.replace("_", " ").title()
        await self._say(f"Voice pipeline ready. Press {ptt_label} to speak.")

    async def run(self) -> None:
        """Main loop: listen → transcribe → handle → speak. Runs until quit word or KeyboardInterrupt."""
        if self._ptt is None:
            raise RuntimeError("call start() before run()")

        while True:
            text = await self._ptt.next_transcription()

            logger.debug("[STT] %r", text)

            if not text:
                await self._say("I didn't catch that.")
                continue

            if text.lower().strip() in self._config.quit_words:
                await self._say("Goodbye.")
                break

            confirmation_prompt = self._check_safety(text)
            if confirmation_prompt is not None:
                confirmed = await self._confirmation_gate(confirmation_prompt)
                if not confirmed:
                    continue

            loop = asyncio.get_running_loop()
            try:
                response = await loop.run_in_executor(self._executor, self._handler, text)
            except Exception as exc:
                response = f"Error: {exc}"

            self._interrupt_event.clear()
            formatted = self._formatter(response)
            logger.debug("[Response] %s", formatted)
            await self._say(formatted)

    async def stop(self) -> None:
        if self._ptt is not None:
            self._ptt.stop()
        self._executor.shutdown(wait=False)

    def _check_safety(self, text: str) -> str | None:
        for pattern, prompt in self._compiled_safety:
            if pattern.match(text.strip()):
                return prompt
        return None

    async def _say(self, text: str) -> None:
        if self._no_tts or self._tts is None:
            logger.debug("[TTS] %s", text)
            return
        self._interrupt_event.clear()
        await self._tts.speak(text, self._interrupt_event)

    async def _confirmation_gate(self, prompt: str) -> bool:
        await self._say(prompt)
        try:
            confirmation = await asyncio.wait_for(
                self._ptt.next_transcription(),
                timeout=self._config.confirmation_timeout_s,
            )
        except asyncio.TimeoutError:
            await self._say("Confirmation timed out. Command cancelled.")
            return False

        logger.debug("[Confirm STT] %r", confirmation)

        normalized = confirmation.lower().strip()
        if normalized in _AFFIRMATIVES:
            return True
        if normalized in _NEGATIVES:
            await self._say("Cancelled.")
            return False
        await self._say("I didn't understand. Command cancelled.")
        return False
