from __future__ import annotations

import json
import logging
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an audio device selector for a voice assistant application.

Given a JSON list of audio devices, select:
1. The best MICROPHONE INPUT for capturing clear voice
2. The best SPEAKER/HEADPHONE OUTPUT for voice assistant replies

Notes on the device list:
- Pre-filtered: virtual monitors, loopbacks, and ALSA duplicate nodes are already excluded.
- On Linux, names may appear as "Human Description [node.name]" (PipeWire enrichment) — prefer the human description when choosing.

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


@dataclass
class AudioDeviceInfo:
    sd_index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: int
    is_default_input: bool
    is_default_output: bool
    host_api_name: str


@dataclass
class DisplayInfo:
    index: int
    name: str
    width: int
    height: int
    x: int
    y: int
    is_primary: bool


@dataclass
class CameraInfo:
    index: int
    name: str
    path: str | None = None  # /dev/videoX on Linux, None on Windows


@dataclass
class BluetoothDeviceInfo:
    mac: str
    name: str
    icon: str           # e.g. "audio-headset", "input-keyboard" — from BlueZ
    connected: bool
    paired: bool
    battery_pct: int | None  # None if device doesn't report battery


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

_ALWAYS_SKIP = re.compile(
    r"(\.monitor$"                                       # PulseAudio loopback monitors
    r"|^(default|sysdefault|null|pulse|pipewire)$"       # pure virtual names
    r"|^Default (Sink|Source)$"                          # PulseAudio virtual aggregates
    r"|^(dmix|dsnoop|surround|iec958|upmix|vdownmix):)", # ALSA virtual nodes
    re.IGNORECASE,
)
_ALSA_HW = re.compile(r"^(hw:|plughw:)", re.IGNORECASE)


def _preferred_host_api_name(host_apis: list[dict]) -> str | None:
    """Return preferred host API name to deduplicate physical devices.

    Windows → WASAPI (avoids MME/DirectSound copies).
    Linux → PulseAudio when present (deduplicates hw: nodes, includes Bluetooth).
    """
    if sys.platform == "win32":
        for api in host_apis:
            if "WASAPI" in api["name"]:
                return api["name"]
    elif sys.platform == "linux":
        for api in host_apis:
            if "pulse" in api["name"].lower():
                return api["name"]
    return None


def _should_skip_audio(name: str, preferred_api: str | None) -> bool:
    if _ALWAYS_SKIP.search(name):
        return True
    # When PulseAudio is active, raw hw:/plughw: are duplicates
    if preferred_api and "pulse" in preferred_api.lower() and _ALSA_HW.match(name):
        return True
    return False


def _pipewire_audio_descriptions() -> dict[str, str]:
    """Return map of PipeWire node name → human description via pw-dump JSON.

    Falls back to pactl-style parsing if pw-dump is unavailable.
    """
    # pw-dump (PipeWire native, most accurate)
    try:
        r = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            data = json.loads(r.stdout)
            result: dict[str, str] = {}
            for node in data:
                if node.get("type") != "PipeWire:Interface:Node":
                    continue
                props = node.get("info", {}).get("props", {})
                media_class = props.get("media.class", "")
                if not media_class.startswith("Audio/"):
                    continue
                name = props.get("node.name")
                desc = props.get("node.description")
                if name and desc and name != desc:
                    result[name] = desc
            return result
    except Exception:
        pass

    # pactl fallback (PulseAudio or PipeWire PulseAudio compat)
    try:
        result = {}
        for kind in ("sources", "sinks"):
            r = subprocess.run(
                ["pactl", "list", kind], capture_output=True, text=True, timeout=5
            )
            if r.returncode != 0:
                continue
            current_name: str | None = None
            for line in r.stdout.splitlines():
                stripped = line.strip()
                if stripped.startswith("Name:"):
                    current_name = stripped.split(":", 1)[1].strip()
                elif stripped.startswith("Description:") and current_name:
                    result[current_name] = stripped.split(":", 1)[1].strip()
                    current_name = None
        return result
    except Exception:
        return {}


def _gather_audio() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    import sounddevice as sd

    host_apis = list(sd.query_hostapis())
    devices = sd.query_devices()

    try:
        default_in_raw, default_out_raw = sd.default.device
        default_in = int(default_in_raw) if default_in_raw is not None else None
        default_out = int(default_out_raw) if default_out_raw is not None else None
    except Exception:
        default_in = default_out = None

    preferred_api = _preferred_host_api_name(host_apis)

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    for i, d in enumerate(devices):
        api_name: str = host_apis[d["hostapi"]]["name"]

        # Windows: skip non-WASAPI host APIs to deduplicate physical devices
        if preferred_api and api_name != preferred_api:
            continue

        name = d["name"].strip()

        if sys.platform != "win32" and _should_skip_audio(name, preferred_api):
            continue

        info = AudioDeviceInfo(
            sd_index=i,
            name=name,
            max_input_channels=d["max_input_channels"],
            max_output_channels=d["max_output_channels"],
            default_samplerate=int(d["default_samplerate"]),
            is_default_input=(default_in is not None and i == default_in),
            is_default_output=(default_out is not None and i == default_out),
            host_api_name=api_name,
        )
        if d["max_input_channels"] > 0:
            inputs.append(info)
        if d["max_output_channels"] > 0:
            outputs.append(info)

    # Enrich cryptic PulseAudio/PipeWire names with human descriptions
    if sys.platform == "linux" and preferred_api and "pulse" in preferred_api.lower():
        descs = _pipewire_audio_descriptions()
        for d in inputs + outputs:
            if d.name in descs:
                d.name = f"{descs[d.name]} [{d.name}]"

    return inputs, outputs


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _gather_displays() -> list[DisplayInfo]:
    # screeninfo handles both X11 and Wayland via /sys/class/drm backend
    try:
        from screeninfo import get_monitors  # type: ignore[import-untyped]

        result = []
        for i, m in enumerate(get_monitors()):
            result.append(DisplayInfo(
                index=i,
                name=getattr(m, "name", None) or f"Display {i + 1}",
                width=m.width or 0,
                height=m.height or 0,
                x=m.x or 0,
                y=m.y or 0,
                is_primary=bool(getattr(m, "is_primary", i == 0)),
            ))
        return result
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("screeninfo failed: %s", exc)

    # X11 fallback via xrandr (may be incomplete under Wayland)
    if sys.platform == "linux":
        try:
            r = subprocess.run(
                ["xrandr", "--query"], capture_output=True, text=True, timeout=5
            )
            if r.returncode == 0:
                return _parse_xrandr(r.stdout)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return []


_XRANDR_RE = re.compile(
    r"^(\S+) connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)", re.MULTILINE
)


def _parse_xrandr(output: str) -> list[DisplayInfo]:
    displays = []
    for i, m in enumerate(_XRANDR_RE.finditer(output)):
        displays.append(DisplayInfo(
            index=i,
            name=m.group(1),
            width=int(m.group(3)),
            height=int(m.group(4)),
            x=int(m.group(5)),
            y=int(m.group(6)),
            is_primary=m.group(2) is not None,
        ))
    return displays


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def _gather_cameras() -> list[CameraInfo]:
    if sys.platform == "linux":
        return _gather_cameras_linux()
    if sys.platform == "win32":
        return _gather_cameras_windows()
    return []


def _parse_v4l2_output(text: str) -> list[CameraInfo]:
    """Parse `v4l2-ctl --list-devices`, taking only the first /dev/videoN per physical device."""
    cameras: list[CameraInfo] = []
    current_name: str | None = None
    current_path: str | None = None
    idx = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current_name and current_path:
                cameras.append(CameraInfo(index=idx, name=current_name, path=current_path))
                idx += 1
                current_name = current_path = None
            continue
        if not line[0].isspace():
            # New device header: "Name (bus):"
            if current_name and current_path:
                cameras.append(CameraInfo(index=idx, name=current_name, path=current_path))
                idx += 1
            current_name = re.sub(r"\s*\([^)]+\):?$", "", stripped).strip()
            current_path = None
        elif stripped.startswith("/dev/video") and current_path is None:
            current_path = stripped

    if current_name and current_path:
        cameras.append(CameraInfo(index=idx, name=current_name, path=current_path))

    return cameras


def _gather_cameras_linux() -> list[CameraInfo]:
    # v4l2-ctl groups metadata nodes correctly, so physical device count is accurate
    try:
        r = subprocess.run(
            ["v4l2-ctl", "--list-devices"], capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0 and r.stdout.strip():
            cameras = _parse_v4l2_output(r.stdout)
            if cameras:
                return cameras
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Sysfs fallback: group /dev/videoN nodes by physical parent to avoid metadata duplicates
    seen: dict[str, tuple[str, str]] = {}  # physical_sysfs_path -> (name, /dev/videoX)
    for video_dir in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            name = (video_dir / "name").read_text().strip()
            physical = str(video_dir.resolve().parent)
            if physical not in seen:
                seen[physical] = (name, "/dev/" + video_dir.name)
        except Exception:
            continue

    return [
        CameraInfo(index=i, name=name, path=path)
        for i, (name, path) in enumerate(seen.values())
    ]


def _gather_cameras_windows() -> list[CameraInfo]:
    # NOTE: untested on physical Windows hardware
    ps_cmd = (
        "Get-PnpDevice -Class Camera,Image | "
        "Where-Object Status -eq OK | "
        "Select-Object -ExpandProperty FriendlyName"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            names = [n.strip() for n in r.stdout.splitlines() if n.strip()]
            return [CameraInfo(index=i, name=name) for i, name in enumerate(names)]
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug("Windows camera enumeration failed: %s", exc)
    return []


# ---------------------------------------------------------------------------
# Bluetooth helpers
# ---------------------------------------------------------------------------

_BT_MAC_RE = re.compile(r"^Device ([0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}) (.+)$", re.MULTILINE)
_BT_BATTERY_RE = re.compile(r"\((\d+)\)")
_BT_ADAPTER_RE = re.compile(r"Controller ([0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5})", re.IGNORECASE)

_ICON_TO_TYPE: dict[str, str] = {
    "audio-headset": "audio headset (mic + speaker)",
    "audio-headphones": "headphones",
    "audio-card": "audio device",
    "input-keyboard": "keyboard",
    "input-mouse": "mouse",
    "input-gaming": "game controller",
    "input-tablet": "tablet",
    "phone": "phone",
    "computer": "computer",
    "printer": "printer",
    "camera-photo": "camera",
    "video-display": "display",
}


def _parse_btctl_kv(text: str) -> dict[str, str]:
    """Parse key: value lines from `bluetoothctl info` output, skipping UUID lines."""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("UUID") or stripped.startswith("Device "):
            continue
        if ":" in stripped:
            k, _, v = stripped.partition(":")
            kv[k.strip()] = v.strip()
    return kv


def _gather_bluetooth() -> tuple[list[BluetoothDeviceInfo], str | None]:
    """Return (paired devices, adapter description).

    On Linux: uses bluetoothctl (subprocess). Connected devices listed first.
    On Windows: enumerate-only via PowerShell — no connection status or battery.
    """
    if sys.platform == "linux":
        return _gather_bluetooth_linux()
    if sys.platform == "win32":
        return _gather_bluetooth_windows()
    return [], None


def _gather_bluetooth_linux() -> tuple[list[BluetoothDeviceInfo], str | None]:
    adapter_info: str | None = None

    # Adapter info
    try:
        r = subprocess.run(
            ["bluetoothctl", "show"], capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0:
            kv = _parse_btctl_kv(r.stdout)
            m = _BT_ADAPTER_RE.search(r.stdout)
            mac = m.group(1) if m else ""
            name = kv.get("Name", "")
            adapter_info = f"{mac} ({name})" if mac and name else mac or name or None
    except Exception as exc:
        logger.debug("bluetoothctl show failed: %s", exc)

    # All paired devices
    try:
        r = subprocess.run(
            ["bluetoothctl", "devices"], capture_output=True, text=True, timeout=5
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug("bluetoothctl devices failed: %s", exc)
        return [], adapter_info

    if r.returncode != 0 or not r.stdout.strip():
        return [], adapter_info

    devices: list[BluetoothDeviceInfo] = []
    for m in _BT_MAC_RE.finditer(r.stdout):
        mac, fallback_name = m.group(1), m.group(2).strip()
        try:
            ir = subprocess.run(
                ["bluetoothctl", "info", mac],
                capture_output=True, text=True, timeout=3,
            )
            kv = _parse_btctl_kv(ir.stdout) if ir.returncode == 0 else {}
        except Exception:
            kv = {}

        battery_raw = kv.get("Battery Percentage", "")
        bm = _BT_BATTERY_RE.search(battery_raw)

        devices.append(BluetoothDeviceInfo(
            mac=mac,
            name=kv.get("Name", fallback_name),
            icon=kv.get("Icon", ""),
            connected=kv.get("Connected", "no").lower() == "yes",
            paired=kv.get("Paired", "yes").lower() == "yes",
            battery_pct=int(bm.group(1)) if bm else None,
        ))

    # Connected first, then paired-only
    devices.sort(key=lambda d: (not d.connected, d.name.lower()))
    return devices, adapter_info


def _gather_bluetooth_windows() -> tuple[list[BluetoothDeviceInfo], str | None]:
    # NOTE: untested on physical Windows hardware.
    # Get-PnpDevice gives paired/known BT devices only — no connection status or battery.
    ps_cmd = (
        "Get-PnpDevice -Class Bluetooth | "
        "Where-Object Status -eq OK | "
        "Select-Object -ExpandProperty FriendlyName"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            names = [n.strip() for n in r.stdout.splitlines() if n.strip()]
            devices = [
                BluetoothDeviceInfo(
                    mac="", name=name, icon="", connected=False, paired=True, battery_pct=None
                )
                for name in names
            ]
            return devices, None
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug("Windows BT enumeration failed: %s", exc)
    return [], None


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def _render_audio(inputs: list[AudioDeviceInfo], outputs: list[AudioDeviceInfo]) -> str:
    lines = ["AUDIO INPUTS (microphones):"]
    if inputs:
        for d in inputs:
            tag = "  <- system default input" if d.is_default_input else ""
            lines.append(
                f"  [sd:{d.sd_index}] {d.name} — {d.max_input_channels}ch in, "
                f"{d.default_samplerate} Hz ({d.host_api_name}){tag}"
            )
    else:
        lines.append("  (none detected)")

    lines.append("")
    lines.append("AUDIO OUTPUTS (speakers/headphones):")
    if outputs:
        for d in outputs:
            tag = "  <- system default output" if d.is_default_output else ""
            lines.append(
                f"  [sd:{d.sd_index}] {d.name} — {d.max_output_channels}ch out, "
                f"{d.default_samplerate} Hz ({d.host_api_name}){tag}"
            )
    else:
        lines.append("  (none detected)")

    return "\n".join(lines)


def _render_displays(displays: list[DisplayInfo]) -> str:
    if not displays:
        return (
            "DISPLAYS:\n"
            "  (could not detect — install screeninfo: pip install ptt-voice[devices])"
        )
    lines = ["DISPLAYS:"]
    for d in displays:
        primary = ", primary" if d.is_primary else ""
        lines.append(
            f"  Display {d.index + 1} ({d.name}): {d.width}x{d.height}, "
            f"position ({d.x}, {d.y}){primary}"
        )
    return "\n".join(lines)


def _render_cameras(cameras: list[CameraInfo]) -> str:
    if not cameras:
        hint = " (install v4l-utils for better detection)" if sys.platform == "linux" else ""
        return f"CAMERAS:\n  (none detected{hint})"
    lines = ["CAMERAS:"]
    for c in cameras:
        path_str = f" ({c.path})" if c.path else ""
        lines.append(f"  Camera {c.index}: {c.name}{path_str}")
    return "\n".join(lines)


_BLUEZ_MAC_IN_NAME = re.compile(
    r"bluez_(?:input|output)\.([0-9A-Fa-f]{2}(?:[_:][0-9A-Fa-f]{2}){5})",
    re.IGNORECASE,
)


def _audio_sd_indices_by_mac(
    inputs: list[AudioDeviceInfo], outputs: list[AudioDeviceInfo]
) -> dict[str, tuple[list[int], list[int]]]:
    """Map uppercase MAC → ([input sd indices], [output sd indices]) from bluez_ PA names."""
    result: dict[str, tuple[list[int], list[int]]] = {}
    for d in inputs:
        m = _BLUEZ_MAC_IN_NAME.search(d.name)
        if m:
            mac = m.group(1).replace("_", ":").upper()
            result.setdefault(mac, ([], []))[0].append(d.sd_index)
    for d in outputs:
        m = _BLUEZ_MAC_IN_NAME.search(d.name)
        if m:
            mac = m.group(1).replace("_", ":").upper()
            result.setdefault(mac, ([], []))[1].append(d.sd_index)
    return result


def _render_bluetooth(
    devices: list[BluetoothDeviceInfo],
    adapter_info: str | None,
    audio_inputs: list[AudioDeviceInfo],
    audio_outputs: list[AudioDeviceInfo],
) -> str:
    if not devices and adapter_info is None:
        return "BLUETOOTH:\n  (no adapter detected)"

    lines = ["BLUETOOTH:"]
    if adapter_info:
        lines.append(f"  Adapter: {adapter_info}")

    if not devices:
        lines.append("  (no paired devices)")
        return "\n".join(lines)

    mac_to_sd = _audio_sd_indices_by_mac(audio_inputs, audio_outputs)

    connected = [d for d in devices if d.connected]
    paired_only = [d for d in devices if not d.connected]

    def _device_lines(d: BluetoothDeviceInfo) -> list[str]:
        type_str = _ICON_TO_TYPE.get(d.icon, d.icon or "unknown type")
        battery = f", battery {d.battery_pct}%" if d.battery_pct is not None else ""
        mac_str = f" ({d.mac})" if d.mac else ""
        result = [f"  {d.name}{mac_str} — {type_str}{battery}"]

        # Cross-ref to audio section entries
        ins, outs = mac_to_sd.get(d.mac.upper(), ([], []))
        if ins or outs:
            parts: list[str] = []
            if ins:
                parts.append("input " + "/".join(f"[sd:{i}]" for i in ins))
            if outs:
                parts.append("output " + "/".join(f"[sd:{i}]" for i in outs))
            result.append(f"    Audio: {', '.join(parts)}")
        return result

    if connected:
        lines.append("  Connected:")
        for d in connected:
            lines.extend(_device_lines(d))

    if paired_only:
        lines.append("  Paired (not connected):")
        for d in paired_only:
            lines.extend(_device_lines(d))

    if sys.platform == "win32":
        lines.append("  Note: Windows path reports paired devices only — no connection status or battery.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def enumerate_devices() -> str:
    """Return a natural-language description of all connected devices for LLM consumption.

    Covers audio inputs/outputs, displays, cameras, and Bluetooth. Each device type
    degrades independently — one failure does not suppress others.
    Actionable IDs (sounddevice index, /dev/ path, BT MAC) are preserved so a
    downstream LLM can make and act on a selection.
    """
    os_label = f"{platform.system()} {platform.release()}"
    sections: list[str] = [f"Connected Devices ({os_label})\n{'=' * 40}"]

    # Gather all first so BT can cross-reference audio sd: indices
    audio_inputs: list[AudioDeviceInfo] = []
    audio_outputs: list[AudioDeviceInfo] = []
    try:
        audio_inputs, audio_outputs = _gather_audio()
        sections.append(_render_audio(audio_inputs, audio_outputs))
    except Exception as exc:
        logger.warning("Audio enumeration failed: %s", exc)
        sections.append("AUDIO:\n  (detection failed)")

    try:
        displays = _gather_displays()
        sections.append(_render_displays(displays))
    except Exception as exc:
        logger.warning("Display enumeration failed: %s", exc)
        sections.append("DISPLAYS:\n  (detection failed)")

    try:
        cameras = _gather_cameras()
        sections.append(_render_cameras(cameras))
    except Exception as exc:
        logger.warning("Camera enumeration failed: %s", exc)
        sections.append("CAMERAS:\n  (detection failed)")

    try:
        bt_devices, bt_adapter = _gather_bluetooth()
        sections.append(_render_bluetooth(bt_devices, bt_adapter, audio_inputs, audio_outputs))
    except Exception as exc:
        logger.warning("Bluetooth enumeration failed: %s", exc)
        sections.append("BLUETOOTH:\n  (detection failed)")

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# LLM-assisted audio device selector (existing)
# ---------------------------------------------------------------------------

class AudioDeviceSelector:
    """LLM-assisted audio device selector. Requires the [device-llm] extra and a running Ollama instance.

    Falls back to system defaults if the LLM call fails.
    """

    def __init__(self, local_llm_endpoint: str, model: str = "qwen2.5:7b-instruct") -> None:
        self._endpoint = local_llm_endpoint
        self._model = model

    def select(self) -> AudioDevicePair:
        import sounddevice

        # Raw device list for two purposes:
        # 1. device_count for _parse_response bounds check (must be full sd table size)
        # 2. name fallback if LLM returns an index outside the filtered set
        all_devices = sounddevice.query_devices()
        device_count = len(all_devices)

        # Filtered, deduped, enriched list — what the LLM actually sees
        inputs, outputs = _gather_audio()

        if not inputs or not outputs:
            return self._fallback(all_devices)

        # Build per-sd_index lookup for enriched names; headsets appear in both
        # lists so merge by sd_index (last write wins, but names are identical)
        by_index: dict[int, AudioDeviceInfo] = {
            d.sd_index: d for d in inputs + outputs
        }
        device_list = [
            {
                "index": d.sd_index,       # key name matches _SYSTEM_PROMPT contract
                "name": d.name,
                "max_input_channels": d.max_input_channels,
                "max_output_channels": d.max_output_channels,
                "default_samplerate": d.default_samplerate,
            }
            for d in by_index.values()
        ]

        parsed = self._query_llm(device_list, device_count)
        if parsed is None:
            return self._fallback(all_devices)

        in_idx, out_idx, rationale = parsed
        names: dict[int, str] = {d.sd_index: d.name for d in by_index.values()}
        return AudioDevicePair(
            input_index=in_idx,
            output_index=out_idx,
            input_name=names.get(in_idx) or all_devices[in_idx]["name"],
            output_name=names.get(out_idx) or all_devices[out_idx]["name"],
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
