import os
import pytest
from ptt_voice import VoiceConfig


def test_defaults():
    c = VoiceConfig()
    assert c.stt_model == "medium.en"
    assert c.stt_device == "cpu"
    assert c.stt_compute_type == "int8"
    assert c.tts_enabled is False
    assert c.device_selector_enabled is False
    assert c.ptt_key == "scroll_lock"


def test_from_env(monkeypatch):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", "test-key-123")
    monkeypatch.setenv("FISH_VOICE_REFERENCE_ID", "ref-abc")
    c = VoiceConfig.from_env()
    assert c.fish_api_key == "test-key-123"
    assert c.fish_reference_id == "ref-abc"


def test_from_env_override(monkeypatch):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", "env-key")
    c = VoiceConfig.from_env(tts_enabled=True, ptt_key="f1")
    assert c.fish_api_key == "env-key"
    assert c.tts_enabled is True
    assert c.ptt_key == "f1"


def test_safety_commands():
    c = VoiceConfig(safety_commands={"approve": "Say yes or no.", "delete all": "This is permanent."})
    assert "approve" in c.safety_commands
    assert c.safety_commands["delete all"] == "This is permanent."


def test_safety_patterns():
    c = VoiceConfig(safety_patterns=[(r"^delete\s+all$", "This deletes everything.")])
    assert len(c.safety_patterns) == 1


def test_quit_words_default():
    c = VoiceConfig()
    assert "quit" in c.quit_words
    assert "exit" in c.quit_words
    assert "goodbye" in c.quit_words


def test_quit_words_custom():
    c = VoiceConfig(quit_words=frozenset(["done", "finish"]))
    assert "done" in c.quit_words
    assert "quit" not in c.quit_words


def test_device_log_on_start_default():
    assert VoiceConfig().device_log_on_start is False


def test_from_env_audio_devices(monkeypatch):
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "3")
    monkeypatch.setenv("AUDIO_OUTPUT_DEVICE", "7")
    c = VoiceConfig.from_env()
    assert c.audio_input_device == 3
    assert c.audio_output_device == 7


def test_from_env_invalid_audio_device(monkeypatch):
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "notanint")
    c = VoiceConfig.from_env()
    assert c.audio_input_device is None  # default preserved, no exception


def test_from_env_audio_device_override(monkeypatch):
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "3")
    c = VoiceConfig.from_env(audio_input_device=9)
    assert c.audio_input_device == 9  # explicit kwarg beats env var
