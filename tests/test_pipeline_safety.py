import re
import pytest
from ptt_voice import VoiceConfig
from ptt_voice.pipeline import VoicePipeline, _AFFIRMATIVES, _NEGATIVES


def _make_pipeline(**cfg_kwargs):
    config = VoiceConfig(**cfg_kwargs)
    return VoicePipeline(config, handler=lambda t: t)


def test_safety_exact_match():
    p = _make_pipeline(safety_commands={"approve": "Confirm?"})
    assert p._check_safety("approve") == "Confirm?"
    assert p._check_safety("  Approve  ") == "Confirm?"
    assert p._check_safety("APPROVE") == "Confirm?"


def test_safety_no_match():
    p = _make_pipeline(safety_commands={"approve": "Confirm?"})
    assert p._check_safety("approv") is None
    assert p._check_safety("approved") is None


def test_safety_pattern_regex():
    p = _make_pipeline(safety_patterns=[(r"^\s*(delete|remove)\s+all\s*$", "This is permanent.")])
    assert p._check_safety("delete all") == "This is permanent."
    assert p._check_safety("remove all") == "This is permanent."
    assert p._check_safety("delete one") is None


def test_no_safety_commands():
    p = _make_pipeline()
    assert p._check_safety("anything") is None


def test_affirmatives_set():
    assert "yes" in _AFFIRMATIVES
    assert "confirm" in _AFFIRMATIVES


def test_negatives_set():
    assert "no" in _NEGATIVES
    assert "cancel" in _NEGATIVES
