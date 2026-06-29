from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    avg_logprob: float
    no_speech_prob: float

    @property
    def is_confident(self) -> bool:
        return self.avg_logprob >= -1.0 and self.no_speech_prob < 0.6


class STTEngine:
    """faster-whisper STT engine. Synchronous; call via run_in_executor from async code."""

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

    def _load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper not installed. Run: pip install faster-whisper"
            ) from exc
        logger.info(
            "Loading Whisper model %s on %s (%s)",
            self._model_name, self._device, self._compute_type,
        )
        self._model = WhisperModel(
            self._model_name,
            device=self._device,
            compute_type=self._compute_type,
        )
        logger.info("Whisper model loaded")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe(self, audio: "bytes | Path | np.ndarray") -> TranscriptionResult:
        """Transcribe audio. Accepts raw float32 PCM bytes at 16kHz, a WAV path, or a numpy array."""
        import numpy as np

        if self._model is None:
            self._load()

        if isinstance(audio, bytes):
            audio_np = np.frombuffer(audio, dtype=np.float32)
        elif isinstance(audio, Path):
            import soundfile
            audio_np, _ = soundfile.read(str(audio), dtype="float32")
        else:
            audio_np = audio

        audio_np = self._denoise(audio_np)

        try:
            segments_gen, info = self._model.transcribe(
                audio_np,
                language=self._language,
                beam_size=self._beam_size,
                vad_filter=True,
                initial_prompt=self._initial_prompt or None,
            )
            segments = list(segments_gen)
        except RuntimeError as exc:
            # Catches CUDA/cuBLAS errors on both Linux (libcublas) and Windows (cublas64_12.dll)
            if "libcublas" in str(exc) or "CUDA" in str(exc) or "cublas" in str(exc).lower():
                logger.warning("CUDA unavailable (%s); reloading on CPU", exc)
                self._device = "cpu"
                self._compute_type = "int8"
                self._model = None
                self._load()
                segments_gen, info = self._model.transcribe(
                    audio_np,
                    language=self._language,
                    beam_size=self._beam_size,
                    vad_filter=True,
                    initial_prompt=self._initial_prompt or None,
                )
                segments = list(segments_gen)
            else:
                raise

        text = " ".join(s.text.strip() for s in segments).strip()

        if segments:
            avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
            no_speech_prob = sum(s.no_speech_prob for s in segments) / len(segments)
        else:
            avg_logprob = -2.0
            no_speech_prob = 1.0

        return TranscriptionResult(
            text=text,
            language=info.language,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
        )

    def _denoise(self, audio_np: "np.ndarray") -> "np.ndarray":
        """Spectral gating noise reduction. Gracefully skips if noisereduce not installed."""
        try:
            import noisereduce as nr
            stationary = len(audio_np) < self._sample_rate // 2
            return nr.reduce_noise(
                y=audio_np,
                sr=self._sample_rate,
                stationary=stationary,
                prop_decrease=0.75,
            )
        except Exception as exc:
            logger.debug("noisereduce failed, skipping: %s", exc)
            return audio_np
