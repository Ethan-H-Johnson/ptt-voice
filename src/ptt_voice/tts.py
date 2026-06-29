from __future__ import annotations

import asyncio
import io
import logging
import re
import time

logger = logging.getLogger(__name__)

_DECIMAL = re.compile(r"\d\.\d")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Jr|Sr)\.", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class SentenceChunker:
    """Accumulates streaming tokens and emits complete sentences."""

    _MIN_CHARS = 20
    _MAX_CHARS = 500

    def __init__(self) -> None:
        self._buf: str = ""

    def feed(self, token: str) -> bool:
        self._buf += token
        return self._has_boundary() or len(self._buf) >= self._MAX_CHARS

    def flush(self) -> str:
        if not self._buf:
            return ""
        if len(self._buf) >= self._MAX_CHARS:
            text = self._buf.strip()
            self._buf = ""
            return text
        parts = _SENTENCE_END.split(self._buf, maxsplit=1)
        if len(parts) == 2:
            sentence, remainder = parts
            self._buf = remainder
            return sentence.strip()
        text = self._buf.strip()
        self._buf = ""
        return text

    def remainder(self) -> str:
        text = self._buf.strip()
        self._buf = ""
        return text

    def _has_boundary(self) -> bool:
        if len(self._buf) < self._MIN_CHARS:
            return False
        test = _DECIMAL.sub("X.X", self._buf)
        test = _ABBREV.sub(lambda m: m.group().replace(".", "\x00"), test)
        return bool(_SENTENCE_END.search(test))


class TTSEngine:
    """FISH Audio TTS engine. Sentence-chunked, interrupt-aware async streaming.

    Requires the [tts] extra: pip install ptt-voice[tts]
    """

    def __init__(
        self,
        api_key: str,
        reference_id: str,
        api_url: str = "https://api.fish.audio/v1/tts",
        output_device: int | None = None,
        sample_rate: int = 44100,
        fmt: str = "wav",
    ) -> None:
        self._api_key = api_key
        self._reference_id = reference_id
        self._api_url = api_url
        self._output_device = output_device
        self._sample_rate = sample_rate
        self._fmt = fmt

    async def speak(self, text: str, interrupt_event: asyncio.Event) -> None:
        chunks = self._chunk_sentences(text)
        for chunk in chunks:
            if interrupt_event.is_set():
                return
            await self._stream_chunk(chunk, interrupt_event)

    async def _stream_chunk(self, text_chunk: str, interrupt_event: asyncio.Event) -> None:
        if not text_chunk:
            return
        audio_bytes = await self._fetch_audio_bytes(text_chunk, interrupt_event)
        if audio_bytes is None or interrupt_event.is_set():
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._play_audio, audio_bytes, interrupt_event)

    async def _fetch_audio_bytes(self, text_chunk: str, interrupt_event: asyncio.Event) -> bytes | None:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError("httpx required for TTS. Run: pip install ptt-voice[tts]") from exc

        payload = {
            "text": text_chunk,
            "reference_id": self._reference_id,
            "format": self._fmt,
            "streaming": True,
            "normalize": True,
            "latency": "normal",
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        buffer = io.BytesIO()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                async with client.stream("POST", self._api_url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes(chunk_size=4096):
                        if interrupt_event.is_set():
                            return None
                        buffer.write(chunk)
        except Exception as exc:
            logger.warning("FISH Audio request failed: %s", exc)
            return None
        return buffer.getvalue()

    def _play_audio(self, audio_bytes: bytes, interrupt_event: asyncio.Event) -> None:
        import sounddevice
        import soundfile

        buf = io.BytesIO(audio_bytes)
        try:
            audio_np, sr = soundfile.read(buf, dtype="float32")
        except Exception as exc:
            logger.warning("Audio decode failed: %s", exc)
            return

        sounddevice.play(audio_np, sr, device=self._output_device)
        try:
            while sounddevice.get_stream().active:
                if interrupt_event.is_set():
                    sounddevice.stop()
                    return
                time.sleep(0.05)
            sounddevice.wait()
        except Exception:
            pass

    def _chunk_sentences(self, text: str) -> list[str]:
        if not text:
            return []
        protected = _DECIMAL.sub(lambda m: m.group().replace(".", "\x00"), text)
        protected = _ABBREV.sub(lambda m: m.group().replace(".", "\x00"), protected)
        raw_chunks = _SENTENCE_END.split(protected)
        chunks: list[str] = []
        pending = ""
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
        if pending:
            chunks.append(pending)
        return [c for c in chunks if c]
