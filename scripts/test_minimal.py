"""Manual transcription test — VEC_CM2000_BT mic/speaker.

Hold Scroll Lock to speak. Shows transcription, word count, and session stats.
Ctrl+C to quit.
"""
import asyncio
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime

from ptt_voice import VoiceConfig, VoicePipeline

_TARGET_AUDIO_NAME = "VEC_CM2000_BT"
_DEVICE_LINE_RE = re.compile(
    r"^\s+\[sd:(?P<index>\d+)\]\s+(?P<name>.+?)\s+—\s+\d+ch\s+(?P<kind>in|out),",
    re.MULTILINE,
)

# ---------------------------------------------------------------------------
# Terminal helpers
# ---------------------------------------------------------------------------

_C = {
    "reset": "\033[0m",
    "bold":  "\033[1m",
    "dim":   "\033[2m",
    "red":   "\033[31m",
    "green": "\033[32m",
    "cyan":  "\033[36m",
    "yellow": "\033[33m",
    "gray":  "\033[90m",
}


def _line(char: str = "─", width: int = 68) -> None:
    print(_C["dim"] + char * width + _C["reset"])


def _header(text: str) -> None:
    _line("═")
    print(f"  {_C['bold']}{text}{_C['reset']}")
    _line("═")


def _enumerate_devices(timeout_s: float = 5.0) -> str:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from ptt_voice.devices import enumerate_devices; print(enumerate_devices())",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return f"Device enumeration timed out after {timeout_s:g}s; continuing."

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip() or "unknown error"
        return f"Device enumeration failed: {error}"
    return result.stdout.rstrip()


def _env_device(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _select_audio_devices(inventory: str) -> tuple[int | None, int | None]:
    input_device = _env_device("AUDIO_INPUT_DEVICE")
    output_device = _env_device("AUDIO_OUTPUT_DEVICE")

    for match in _DEVICE_LINE_RE.finditer(inventory):
        device_name = match.group("name")
        if _TARGET_AUDIO_NAME not in device_name:
            continue

        index = int(match.group("index"))
        if match.group("kind") == "in" and input_device is None:
            input_device = index
        elif match.group("kind") == "out" and output_device is None:
            output_device = index

    return input_device, output_device


class _PrettyLog(logging.Handler):
    """Route pipeline log messages to clean terminal output."""

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()

        # PTT state — intercept DEBUG messages from ptt_voice.ptt
        if record.name == "ptt_voice.ptt":
            if "PTT press" in msg:
                print(f"\n{_C['green']}● RECORDING ...{_C['reset']} ", end="", flush=True)
                return
            if "PTT release" in msg:
                print(f"\r{_C['gray']}○ Transcribing ...{_C['reset']}  ", end="", flush=True)
                return
            if msg.startswith("Recording captured"):
                print(f"\r{_C['gray']}{msg}{_C['reset']}")
                return

        # Show pipeline INFO (model loading, device selection, ready chime, errors)
        if record.levelno >= logging.INFO and record.name.startswith("ptt_voice"):
            ts = datetime.now().strftime("%H:%M:%S")
            color = _C["yellow"] if record.levelno >= logging.WARNING else _C["gray"]
            print(f"{color}[{ts}] {msg}{_C['reset']}")

        # Low-confidence discards (DEBUG from ptt_voice.ptt)
        if record.levelno == logging.DEBUG and "Low confidence" in msg:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"\r{_C['yellow']}[{ts}] ⚠  {msg}{_C['reset']}")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

_session_start = time.monotonic()
_transcription_count = 0


def handle(text: str) -> str:
    global _transcription_count
    _transcription_count += 1

    words = text.split()
    elapsed = int(time.monotonic() - _session_start)
    ts = datetime.now().strftime("%H:%M:%S")
    n = _transcription_count

    print(f"\r{' ' * 30}\r", end="")  # clear "Transcribing..." line
    _line()
    print(
        f"  {_C['bold']}#{n}  [{ts}]{_C['reset']}  {text}"
    )
    print(
        f"  {_C['gray']}{len(words)} word{'s' if len(words) != 1 else ''}  ·  "
        f"session {elapsed}s{_C['reset']}"
    )
    _line()

    return text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    # Logging: DEBUG so we see PTT press/release; filtered by _PrettyLog
    logging.root.setLevel(logging.DEBUG)
    logging.root.handlers.clear()
    logging.root.addHandler(_PrettyLog())

    _header("ptt-voice  ·  manual transcription test")

    print(f"\n{_C['bold']}Connected devices:{_C['reset']}\n")
    device_inventory = _enumerate_devices()
    print(device_inventory)
    print()

    audio_input_device, audio_output_device = _select_audio_devices(device_inventory)
    print(
        f"{_C['gray']}Using audio input sd:{audio_input_device}  ·  "
        f"output sd:{audio_output_device}{_C['reset']}"
    )
    print()

    config = VoiceConfig(
        ptt_key="scroll_lock",
        audio_input_device=audio_input_device,
        audio_output_device=audio_output_device,
    )

    pipeline = VoicePipeline(config, handler=handle)
    await pipeline.start(no_tts=True, debug_stt=True)

    _line("─")
    print(
        f"  {_C['bold']}Hold Scroll Lock to speak{_C['reset']}  ·  "
        f"{_C['gray']}Ctrl+C to quit{_C['reset']}"
    )
    _line("─")

    try:
        await pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        await pipeline.stop()
        elapsed = int(time.monotonic() - _session_start)
        print()
        _header(
            f"Session ended  ·  {_transcription_count} transcription(s)  ·  {elapsed}s"
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
