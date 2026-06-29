"""Discover and display all connected devices.

Run:
    pip install ptt-voice[devices]   # adds screeninfo for display detection
    python examples/discover_devices.py

Audio and Bluetooth work without extras. [devices] extra needed for display info.
"""
from ptt_voice import enumerate_devices

if __name__ == "__main__":
    print(enumerate_devices())
