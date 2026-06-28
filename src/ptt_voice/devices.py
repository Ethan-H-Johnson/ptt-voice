from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an audio device selector for a voice assistant application.

Given a JSON list of audio devices, select:
1. The best MICROPHONE INPUT for capturing clear voice
2. The best SPEAKER/HEADPHONE OUTPUT for voice assistant replies

Selection criteria:
- PREFER inputs: USB microphones, headsets, devices named "Yeti", "Blue", "Rode", "AT", "Scarlett", "Focusrite", "Microphone", "Headset"
- PREFER outputs: headphones, speakers, devices named "Headphone", "Speaker", "Realtek", "USB Audio"
- AVOID for either: "HDMI", "DisplayPort", "Virtual", "Loopback", "Stereo Mix", "What U Hear", "Monitor"
- If no USB mic found, prefer the default system microphone over array/far-field mics

Respond ONLY with valid JSON, no explanation, no markdown:
{"input_index": <integer>, "output_index": <integer>, "rationale": "<one sentence>"}\
"""


@dataclass
class AudioDevicePair:
    input_index: int
    output_index: int
    input_name: str
    output_name: str
    rationale: str


class AudioDeviceSelector:
    """LLM-assisted audio device selector. Requires the [device-llm] extra and a running Ollama instance.

    Falls back to system defaults if the LLM call fails.
    """

    def __init__(self, local_llm_endpoint: str, model: str = "qwen2.5:7b-instruct") -> None:
        self._endpoint = local_llm_endpoint
        self._model = model

    def select(self) -> AudioDevicePair:
        import sounddevice

        all_devices = sounddevice.query_devices()
        device_list = [
            {
                "index": i,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "max_output_channels": d["max_output_channels"],
                "default_samplerate": int(d["default_samplerate"]),
            }
            for i, d in enumerate(all_devices)
        ]

        inputs = [d for d in device_list if d["max_input_channels"] > 0]
        outputs = [d for d in device_list if d["max_output_channels"] > 0]

        if not inputs or not outputs:
            return self._fallback(all_devices)

        parsed = self._query_llm(device_list, len(all_devices))
        if parsed is None:
            return self._fallback(all_devices)

        in_idx, out_idx, rationale = parsed
        return AudioDevicePair(
            input_index=in_idx,
            output_index=out_idx,
            input_name=all_devices[in_idx]["name"],
            output_name=all_devices[out_idx]["name"],
            rationale=rationale,
        )

    def _query_llm(self, device_list: list[dict], device_count: int) -> tuple[int, int, str] | None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package required for device selection. Run: pip install ptt-voice[device-llm]"
            ) from exc

        try:
            client = OpenAI(base_url=self._endpoint, api_key="ollama")
            resp = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Available audio devices:\n{json.dumps(device_list, indent=2)}"
                            "\n\nSelect the best input and output device."
                        ),
                    },
                ],
                max_tokens=200,
            )
            text = resp.choices[0].message.content or ""
            return self._parse_response(text, device_count)
        except Exception as exc:
            logger.warning("Device LLM query failed: %s", exc)
            return None

    def _parse_response(self, text: str, device_count: int) -> tuple[int, int, str] | None:
        match = re.search(r"\{[^}]+\}", text, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group())
            in_idx = int(data["input_index"])
            out_idx = int(data["output_index"])
            if not (0 <= in_idx < device_count and 0 <= out_idx < device_count):
                return None
            return (in_idx, out_idx, data.get("rationale", ""))
        except (KeyError, ValueError, json.JSONDecodeError):
            return None

    def _fallback(self, all_devices: object) -> AudioDevicePair:
        import sounddevice

        default_in, default_out = sounddevice.default.device
        if default_in is None:
            default_in = 0
        if default_out is None:
            default_out = 0
        devices = sounddevice.query_devices()
        return AudioDevicePair(
            input_index=int(default_in),
            output_index=int(default_out),
            input_name=devices[default_in]["name"],
            output_name=devices[default_out]["name"],
            rationale="Fallback: using system defaults (LLM selection failed or no devices found)",
        )
