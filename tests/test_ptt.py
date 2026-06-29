import sys
import numpy as np
import pytest
from unittest.mock import MagicMock
from ptt_voice.ptt import PTTHandler


def _handler(rnnoise_enabled=False):
    stt = MagicMock()
    return PTTHandler(
        stt_engine=stt,
        rnnoise_enabled=rnnoise_enabled,
    )


def test_sample_rate_16k_when_rnnoise_disabled():
    p = _handler(rnnoise_enabled=False)
    assert p._sample_rate == 16000


def test_sample_rate_48k_when_rnnoise_enabled():
    p = _handler(rnnoise_enabled=True)
    assert p._sample_rate == 48000


def test_downsample_48k_to_16k_correct_length():
    p = _handler(rnnoise_enabled=True)
    audio_48k = np.zeros(48000, dtype=np.float32)  # 1 second at 48kHz
    result = p._downsample_48k_to_16k(audio_48k)
    assert len(result) == 16000


def test_downsample_output_is_float32():
    p = _handler(rnnoise_enabled=True)
    audio = np.zeros(4800, dtype=np.float32)
    result = p._downsample_48k_to_16k(audio)
    assert result.dtype == np.float32


def test_apply_rnnoise_falls_back_without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "rnnoise", None)
    p = _handler(rnnoise_enabled=True)
    audio = np.zeros(4800, dtype=np.float32)
    result = p._apply_rnnoise(audio)
    np.testing.assert_array_equal(result, audio)
