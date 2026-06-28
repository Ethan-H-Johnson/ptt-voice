"""ptt-voice with FISH Audio TTS enabled.

Requires: pip install ptt-voice[tts]
Set env vars: FISH_AUDIO_API_KEY, FISH_VOICE_REFERENCE_ID

Run:
    python examples/with_tts.py
"""
import asyncio
from ptt_voice import VoicePipeline, VoiceConfig


config = VoiceConfig.from_env(
    ptt_key="scroll_lock",
    tts_enabled=True,
    # fish_api_key and fish_reference_id loaded from env
)


def handle(text: str) -> str:
    return f"I heard: {text}"


async def main() -> None:
    pipeline = VoicePipeline(config, handler=handle)
    await pipeline.start()
    try:
        await pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        await pipeline.stop()


asyncio.run(main())
