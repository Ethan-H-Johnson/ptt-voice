"""Minimal ptt-voice example: PTT → STT → echo handler → print output.

No TTS, no API keys required. Just press Scroll Lock and speak.

Run:
    pip install ptt-voice
    python examples/minimal.py
"""
import asyncio
from ptt_voice import VoicePipeline, VoiceConfig


config = VoiceConfig(
    ptt_key="scroll_lock",
    # tts_enabled=True,
    # fish_api_key="your-key",
    # fish_reference_id="your-voice-id",
)


def handle(text: str) -> str:
    print(f"[Handler] received: {text!r}")
    return f"You said: {text}"


async def main() -> None:
    pipeline = VoicePipeline(config, handler=handle)
    await pipeline.start(no_tts=True, debug_stt=True)
    try:
        await pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        await pipeline.stop()


asyncio.run(main())
