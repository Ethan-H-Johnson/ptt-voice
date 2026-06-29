import sys
import numpy as np
import pytest
from ptt_voice.stt import TranscriptionResult, STTEngine


def _result(logprob, no_speech):
    return TranscriptionResult(text="hi", language="en", avg_logprob=logprob, no_speech_prob=no_speech)


def test_is_confident_true():
    assert _result(-0.5, 0.1).is_confident is True


def test_is_confident_false_low_logprob():
    assert _result(-1.5, 0.1).is_confident is False


def test_is_confident_false_high_no_speech():
    assert _result(-0.5, 0.7).is_confident is False


def test_is_confident_boundary_logprob_inclusive():
    # avg_logprob == -1.0 satisfies >= -1.0
    assert _result(-1.0, 0.1).is_confident is True


def test_is_confident_boundary_no_speech_exclusive():
    # no_speech_prob == 0.6 fails < 0.6
    assert _result(-0.5, 0.6).is_confident is False


def test_denoise_passthrough_without_noisereduce(monkeypatch):
    monkeypatch.setitem(sys.modules, "noisereduce", None)
    engine = STTEngine()
    audio = np.zeros(16000, dtype=np.float32)
    result = engine._denoise(audio)
    np.testing.assert_array_equal(result, audio)
