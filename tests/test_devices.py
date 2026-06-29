from ptt_voice.devices import (
    AudioDeviceSelector,
    AudioDeviceInfo,
    BluetoothDeviceInfo,
    _parse_btctl_kv,
    _parse_xrandr,
    _parse_v4l2_output,
    _audio_sd_indices_by_mac,
    _render_bluetooth,
)


def _sel():
    return AudioDeviceSelector.__new__(AudioDeviceSelector)


# ---------------------------------------------------------------------------
# AudioDeviceSelector._parse_response (existing 8)
# ---------------------------------------------------------------------------

def test_parse_valid_response():
    text = '{"input_index": 1, "output_index": 2, "rationale": "USB mic preferred"}'
    assert _sel()._parse_response(text, device_count=5) == (1, 2, "USB mic preferred")


def test_parse_no_rationale_defaults_empty():
    text = '{"input_index": 1, "output_index": 2}'
    assert _sel()._parse_response(text, device_count=5) == (1, 2, "")


def test_parse_no_json_returns_none():
    assert _sel()._parse_response("No JSON at all here", device_count=5) is None


def test_parse_input_index_out_of_bounds():
    text = '{"input_index": 99, "output_index": 1, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_output_index_out_of_bounds():
    text = '{"input_index": 1, "output_index": 99, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_malformed_json():
    assert _sel()._parse_response("{bad: json}", device_count=5) is None


def test_parse_missing_required_key():
    # Missing output_index — KeyError caught → None
    text = '{"input_index": 1, "rationale": "x"}'
    assert _sel()._parse_response(text, device_count=5) is None


def test_parse_zero_indices_valid():
    text = '{"input_index": 0, "output_index": 0, "rationale": "default"}'
    assert _sel()._parse_response(text, device_count=5) == (0, 0, "default")


# ---------------------------------------------------------------------------
# _parse_btctl_kv
# ---------------------------------------------------------------------------

def test_btctl_kv_normal():
    text = "\tName: My Headset\n\tConnected: yes\n\tIcon: audio-headset\n"
    kv = _parse_btctl_kv(text)
    assert kv["Name"] == "My Headset"
    assert kv["Connected"] == "yes"
    assert kv["Icon"] == "audio-headset"


def test_btctl_kv_uuid_line_skipped():
    text = "\tUUID: Audio Sink                (0000110b-0000-1000-8000-00805f9b34fb)\n"
    assert "UUID" not in _parse_btctl_kv(text)


def test_btctl_kv_device_header_skipped():
    text = "Device AA:BB:CC:DD:EE:FF MyDevice\n\tName: MyDevice\n"
    kv = _parse_btctl_kv(text)
    assert "Device AA" not in kv
    assert kv.get("Name") == "MyDevice"


def test_btctl_kv_battery_preserved_raw():
    text = "\tBattery Percentage: 0x4b (75)\n"
    kv = _parse_btctl_kv(text)
    assert kv["Battery Percentage"] == "0x4b (75)"


# ---------------------------------------------------------------------------
# _parse_xrandr
# ---------------------------------------------------------------------------

def test_xrandr_single_primary():
    output = "eDP-1 connected primary 1920x1080+0+0 (normal left inverted) 344mm x 194mm\n"
    displays = _parse_xrandr(output)
    assert len(displays) == 1
    d = displays[0]
    assert d.name == "eDP-1"
    assert d.width == 1920 and d.height == 1080
    assert d.x == 0 and d.y == 0
    assert d.is_primary is True
    assert d.index == 0


def test_xrandr_two_displays_second_not_primary():
    output = (
        "eDP-1 connected primary 1920x1080+0+0 (normal) 344mm x 194mm\n"
        "HDMI-1 connected 2560x1440+1920+0 (normal) 527mm x 296mm\n"
    )
    displays = _parse_xrandr(output)
    assert len(displays) == 2
    assert displays[0].is_primary is True
    assert displays[1].name == "HDMI-1"
    assert displays[1].is_primary is False
    assert displays[1].index == 1


def test_xrandr_disconnected_excluded():
    output = (
        "eDP-1 connected primary 1920x1080+0+0 (normal) 344mm\n"
        "DP-1 disconnected (normal left inverted)\n"
    )
    displays = _parse_xrandr(output)
    assert len(displays) == 1
    assert displays[0].name == "eDP-1"


# ---------------------------------------------------------------------------
# _parse_v4l2_output
# ---------------------------------------------------------------------------

def test_v4l2_single_device_first_node_only():
    text = (
        "Logitech HD Webcam C920 (usb-0000:00:14.0-2):\n"
        "\t/dev/video0\n"
        "\t/dev/video1\n"
    )
    cameras = _parse_v4l2_output(text)
    assert len(cameras) == 1
    assert cameras[0].name == "Logitech HD Webcam C920"
    assert cameras[0].path == "/dev/video0"
    assert cameras[0].index == 0


def test_v4l2_two_devices():
    text = (
        "Logitech HD Webcam C920 (usb-0000:00:14.0-2):\n"
        "\t/dev/video0\n"
        "\t/dev/video1\n"
        "\n"
        "Integrated Camera (usb-0000:00:14.0-5):\n"
        "\t/dev/video2\n"
        "\t/dev/video3\n"
    )
    cameras = _parse_v4l2_output(text)
    assert len(cameras) == 2
    assert cameras[0].index == 0 and cameras[0].path == "/dev/video0"
    assert cameras[1].index == 1 and cameras[1].path == "/dev/video2"


def test_v4l2_no_trailing_blank_line():
    # Device block at end of string without trailing blank line — flush-at-end path
    text = "Built-in Camera (usb-0000:00:14.0-1):\n\t/dev/video0"
    cameras = _parse_v4l2_output(text)
    assert len(cameras) == 1
    assert cameras[0].path == "/dev/video0"


# ---------------------------------------------------------------------------
# _audio_sd_indices_by_mac
# ---------------------------------------------------------------------------

def _make_audio(sd_index: int, name: str, is_input: bool) -> AudioDeviceInfo:
    return AudioDeviceInfo(
        sd_index=sd_index,
        name=name,
        max_input_channels=1 if is_input else 0,
        max_output_channels=0 if is_input else 2,
        default_samplerate=48000,
        is_default_input=False,
        is_default_output=False,
        host_api_name="PulseAudio",
    )


def test_mac_indices_underscore_form():
    # Enriched name: "Description [bluez_input.AA_BB_CC_DD_EE_FF]"
    inp = _make_audio(3, "My Headset [bluez_input.AA_BB_CC_DD_EE_FF]", True)
    result = _audio_sd_indices_by_mac([inp], [])
    assert result.get("AA:BB:CC:DD:EE:FF") == ([3], [])


def test_mac_indices_colon_form():
    out = _make_audio(7, "bluez_output.AA:BB:CC:DD:EE:FF", False)
    result = _audio_sd_indices_by_mac([], [out])
    assert result.get("AA:BB:CC:DD:EE:FF") == ([], [7])


def test_mac_indices_same_mac_both_directions():
    inp = _make_audio(3, "bluez_input.AA:BB:CC:DD:EE:FF", True)
    out = _make_audio(7, "bluez_output.AA:BB:CC:DD:EE:FF", False)
    result = _audio_sd_indices_by_mac([inp], [out])
    assert result["AA:BB:CC:DD:EE:FF"] == ([3], [7])


# ---------------------------------------------------------------------------
# _render_bluetooth
# ---------------------------------------------------------------------------

def _bt(mac: str, name: str, connected: bool, icon: str = "audio-headset",
        battery: int | None = None) -> BluetoothDeviceInfo:
    return BluetoothDeviceInfo(
        mac=mac, name=name, icon=icon,
        connected=connected, paired=True, battery_pct=battery,
    )


def test_render_bt_no_adapter_no_devices():
    result = _render_bluetooth([], None, [], [])
    assert result == "BLUETOOTH:\n  (no adapter detected)"


def test_render_bt_adapter_no_devices():
    result = _render_bluetooth([], "10:5B:AD:03:A5:9E (HostPC)", [], [])
    assert "Adapter: 10:5B:AD:03:A5:9E" in result
    assert "(no paired devices)" in result


def test_render_bt_connected_device_with_battery():
    device = _bt("AA:BB:CC:DD:EE:FF", "MyHeadset", connected=True, battery=75)
    result = _render_bluetooth([device], "adapter", [], [])
    assert "Connected:" in result
    assert "MyHeadset" in result
    assert "battery 75%" in result
    assert "Paired (not connected):" not in result


def test_render_bt_cross_links_audio():
    device = _bt("AA:BB:CC:DD:EE:FF", "MyHeadset", connected=True)
    inp = _make_audio(3, "bluez_input.AA:BB:CC:DD:EE:FF", True)
    out = _make_audio(7, "bluez_output.AA:BB:CC:DD:EE:FF", False)
    result = _render_bluetooth([device], "adapter", [inp], [out])
    assert "input [sd:3]" in result
    assert "output [sd:7]" in result
