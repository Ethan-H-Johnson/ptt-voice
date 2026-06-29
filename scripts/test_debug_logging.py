"""Enables DEBUG logging to verify logger.debug() calls appear (not print)."""
import asyncio
import logging
from ptt_voice import VoiceConfig, VoicePipeline

logging.basicConfig(level=logging.DEBUG)


async def main():
    config = VoiceConfig(
        audio_input_device=4,
        audio_output_device=4,
    )
    pipeline = VoicePipeline(config, handler=lambda t: f"got: {t}")
    await pipeline.start(no_tts=True)
    try:
        await pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        await pipeline.stop()


asyncio.run(main())
