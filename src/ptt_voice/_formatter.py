from __future__ import annotations

import re

_REACT_OBSERVATION = re.compile(r"^Observation:\s*(.+)$", re.M)
_REACT_PLAN = re.compile(r"^Plan:\s*(.+)$", re.M)
_REACT_THOUGHT = re.compile(r"^Thought:\s*(.+)$", re.M)
_REACT_MARKERS = re.compile(r"^(Thought|Plan|Observation|Next):", re.M)


def _is_react(text: str) -> bool:
    return bool(_REACT_MARKERS.search(text))


def _extract_react_speech(text: str) -> str:
    obs = [m.group(1).strip() for m in _REACT_OBSERVATION.finditer(text)]
    meaningful = [o for o in obs if o.lower() not in ("none", "")]
    if meaningful:
        return meaningful[-1]
    plan = _REACT_PLAN.search(text)
    if plan:
        return plan.group(1).strip()
    thought = _REACT_THOUGHT.search(text)
    if thought:
        return thought.group(1).strip()
    return text


def voice_format(text: str) -> str:
    """Default formatter: extracts spoken content from ReAct traces; passes prose through unchanged."""
    try:
        text = text.strip()
        if not text:
            return text
        if _is_react(text):
            return _extract_react_speech(text)
        return text
    except Exception:
        return text
