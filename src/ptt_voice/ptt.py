from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stt import STTEngine

logger = logging.getLogger(__name__)

# evdev keyname → Linux keycode name mapping for common PTT keys
_EVDEV_NAME_MAP: dict[str, str] = {
    "scroll_lock": "KEY_SCROLLLOCK",
    "f1": "KEY_F1",
    "f2": "KEY_F2",
    "f3": "KEY_F3",
    "f4": "KEY_F4",
    "f5": "KEY_F5",
    "f6": "KEY_F6",
    "f7": "KEY_F7",
    "f8": "KEY_F8",
    "f9": "KEY_F9",
    "f10": "KEY_F10",
    "f11": "KEY_F11",
    "f12": "KEY_F12",
    "insert": "KEY_INSERT",
    "pause": "KEY_PAUSE",
    "caps_lock": "KEY_CAPSLOCK",
    "num_lock": "KEY_NUMLOCK",
}


class PTTHandler:
    """Push-to-talk handler. Uses evdev on Linux (Wayland-safe) or pynput fallback (Windows/macOS/X11)."""

    def __init__(
        self,
        stt_engine: "STTEngine",
        ptt_key: str = "scroll_lock",
        sample_rate: int = 16000,
        input_device: int | None = None,
        max_recording_s: float = 30.0,
        rnnoise_enabled: bool = False,
    ) -> None:
        self._stt = stt_engine
        self._ptt_key_str = ptt_key.lower()
        self._rnnoise_enabled = rnnoise_enabled
        self._sample_rate = 48000 if rnnoise_enabled else sample_rate
        self._input_device = input_device
        self._max_recording_s = max_recording_s
        self._is_recording = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._listener = None
        self._evdev_devices: list = []
        self._evdev_thread: threading.Thread | None = None
        self._evdev_stop = threading.Event()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if self._start_evdev():
            logger.info("PTT evdev backend active (key=%s)", self._ptt_key_str)
        else:
            self._start_pynput()
            logger.info("PTT pynput backend active (key=%s)", self._ptt_key_str)

    def stop(self) -> None:
        self._evdev_stop.set()
        if self._listener is not None:
            self._listener.stop()

    async def next_transcription(self) -> str:
        return await self._queue.get()

    # --- evdev backend (Linux, Wayland-safe) ---

    def _start_evdev(self) -> bool:
        try:
            import evdev  # noqa: F401
        except ImportError:
            logger.debug("evdev not installed, skipping")
            return False

        try:
            key_code = self._parse_evdev_key(self._ptt_key_str)
        except ValueError as exc:
            logger.debug("evdev key parse failed: %s", exc)
            return False

        devices = self._find_keyboard_devices()
        if not devices:
            logger.debug("evdev: no accessible keyboard devices (not in input group?)")
            return False

        self._evdev_devices = devices
        self._evdev_key_code = key_code
        self._evdev_stop.clear()
        self._evdev_thread = threading.Thread(target=self._evdev_listen, daemon=True)
        self._evdev_thread.start()
        return True

    @staticmethod
    def _find_keyboard_devices() -> list:
        import evdev
        devices = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
                caps = dev.capabilities()
                if 1 in caps and 30 in caps[1]:  # EV_KEY + KEY_A = keyboard
                    devices.append(dev)
            except (PermissionError, OSError):
                pass
        return devices

    @staticmethod
    def _parse_evdev_key(key_str: str) -> int:
        from evdev import ecodes
        evdev_name = _EVDEV_NAME_MAP.get(key_str)
        if evdev_name is None:
            if len(key_str) == 1 and key_str.isalpha():
                evdev_name = f"KEY_{key_str.upper()}"
            else:
                raise ValueError(f"No evdev mapping for key {key_str!r}")
        code = getattr(ecodes, evdev_name, None)
        if code is None:
            raise ValueError(f"evdev has no attribute {evdev_name}")
        return int(code)

    def _evdev_listen(self) -> None:
        import select
        import evdev

        fds = {dev.fd: dev for dev in self._evdev_devices}
        while not self._evdev_stop.is_set():
            try:
                r, _, _ = select.select(list(fds), [], [], 0.5)
            except (OSError, ValueError):
                break
            for fd in r:
                dev = fds[fd]
                try:
                    for event in dev.read():
                        if event.type == evdev.ecodes.EV_KEY and event.code == self._evdev_key_code:
                            if event.value == 1:
                                self._trigger_press()
                            elif event.value == 0:
                                self._trigger_release()
                except (OSError, evdev.device.EvdevError):
                    logger.warning("evdev device lost, removing from poll")
                    del fds[fd]
                    if not fds:
                        break

    # --- pynput backend (Windows / macOS / X11) ---

    def _start_pynput(self) -> None:
        from pynput import keyboard

        parsed_key = self._parse_pynput_key(self._ptt_key_str)

        def on_press(key: object) -> None:
            if self._keys_match(key, parsed_key):
                self._trigger_press()

        def on_release(key: object) -> None:
            if self._keys_match(key, parsed_key):
                self._trigger_release()

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.daemon = True
        self._listener.start()

    @staticmethod
    def _parse_pynput_key(key_str: str) -> object:
        try:
            from pynput.keyboard import Key
            attr = getattr(Key, key_str, None)
            if attr is not None:
                return attr
            if len(key_str) == 1:
                return key_str
            logger.warning("Unknown PTT key %r, falling back to scroll_lock", key_str)
            return Key.scroll_lock
        except ImportError:
            return key_str

    @staticmethod
    def _keys_match(a: object, b: object) -> bool:
        if a == b:
            return True
        a_name = getattr(a, "name", None)
        b_name = getattr(b, "name", None)
        if a_name and b_name:
            return a_name == b_name
        a_vk = getattr(a, "vk", None)
        b_vk = getattr(b, "vk", None)
        if a_vk is not None and b_vk is not None:
            return a_vk == b_vk
        return False

    # --- Shared recording ---

    def _trigger_press(self) -> None:
        if self._is_recording:
            return
        logger.debug("PTT press")
        self._is_recording = True
        threading.Thread(target=self._record_and_transcribe, daemon=True).start()

    def _trigger_release(self) -> None:
        logger.debug("PTT release")
        self._is_recording = False

    def _record_and_transcribe(self) -> None:
        import numpy as np
        import sounddevice

        frames: list[np.ndarray] = []
        max_frames = int(self._max_recording_s * self._sample_rate / 1024)

        def callback(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
            frames.append(indata.copy())

        try:
            with sounddevice.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._input_device,
                blocksize=1024,
                callback=callback,
            ):
                while self._is_recording and len(frames) < max_frames:
                    time.sleep(0.02)
        except Exception as exc:
            logger.error("Recording failed: %s", exc)
            self._put_result("")
            return

        if not frames:
            logger.debug("Recording captured no frames (input_device=%s)", self._input_device)
            self._put_result("")
            return

        audio = np.concatenate(frames, axis=0).flatten()
        duration_s = len(audio) / float(self._sample_rate)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        logger.debug(
            "Recording captured %.2fs from input_device=%s (rms=%.5f, peak=%.5f)",
            duration_s,
            self._input_device,
            rms,
            peak,
        )

        if self._rnnoise_enabled:
            audio = self._apply_rnnoise(audio)
            audio = self._downsample_48k_to_16k(audio)

        try:
            result = self._stt.transcribe(audio)
            text = result.text if result.is_confident else ""
            if not result.is_confident:
                logger.debug(
                    "Low confidence discarded (logprob=%.2f, no_speech=%.2f)",
                    result.avg_logprob, result.no_speech_prob,
                )
        except Exception as exc:
            logger.error("STT failed: %s", exc)
            text = ""

        self._put_result(text)

    def _apply_rnnoise(self, audio_48k: "np.ndarray") -> "np.ndarray":
        """Apply RNNoise frame-by-frame. Gracefully skips if rnnoise-python not installed."""
        import ctypes
        import ctypes.util
        import numpy as np

        lib_name = ctypes.util.find_library("rnnoise")
        if lib_name is None:
            logger.warning(
                "librnnoise not found; skipping RNNoise "
                "(sudo add-apt-repository universe && sudo apt install librnnoise0)"
            )
            return audio_48k

        try:
            lib = ctypes.CDLL(lib_name)
            lib.rnnoise_create.restype = ctypes.c_void_p
            lib.rnnoise_create.argtypes = [ctypes.c_void_p]
            lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
            lib.rnnoise_process_frame.restype = ctypes.c_float
            lib.rnnoise_process_frame.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]

            frame_size = 480  # 10ms at 48kHz
            # RNNoise expects int16-scale floats [-32768, 32767]
            scaled = (audio_48k * 32768.0).astype("float32")
            output = scaled.copy()
            FloatArray = ctypes.c_float * frame_size
            state = lib.rnnoise_create(None)
            try:
                n_frames = len(scaled) // frame_size
                for i in range(n_frames):
                    start = i * frame_size
                    in_buf = FloatArray(*scaled[start : start + frame_size])
                    out_buf = FloatArray()
                    lib.rnnoise_process_frame(state, out_buf, in_buf)
                    output[start : start + frame_size] = np.frombuffer(out_buf, dtype=np.float32)
            finally:
                lib.rnnoise_destroy(state)

            return (output / 32768.0).astype("float32")
        except Exception as exc:
            logger.warning("RNNoise processing failed, skipping: %s", exc)
            return audio_48k

    def _downsample_48k_to_16k(self, audio_48k: "np.ndarray") -> "np.ndarray":
        """Resample from 48kHz to 16kHz using scipy polyphase filter."""
        from scipy.signal import resample_poly
        return resample_poly(audio_48k, 1, 3).astype("float32")

    def _put_result(self, text: str) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, text)
