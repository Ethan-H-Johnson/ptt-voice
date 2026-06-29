from ptt_voice.devices import AudioDeviceSelector


def _sel():
    return AudioDeviceSelector.__new__(AudioDeviceSelector)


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
