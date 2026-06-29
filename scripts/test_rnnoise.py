"""Same as test_minimal but with RNNoise enabled (requires pip install ptt-voice[rnnoise])."""
import asyncio
from ptt_voice import VoiceConfig, VoicePipeline


async def main():
    config = VoiceConfig(
        rnnoise_enabled=True,
        audio_input_device=4,
        audio_output_device=4,
    )
    pipeline = VoicePipeline(config, handler=lambda t: t)
    await pipeline.start(no_tts=True, debug_stt=True)
    try:
        await pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        await pipeline.stop()


asyncio.run(main())
