from ptt_voice import VoiceConfig

c = VoiceConfig()
print("model:", c.stt_model)
print("prompt:", c.stt_initial_prompt[:60])
print("rnnoise:", c.rnnoise_enabled)
