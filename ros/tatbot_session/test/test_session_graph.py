"""Unit tests for session_graph.last_json stdout parsing."""
from __future__ import annotations

import json

import pytest
import session_graph as sg


def test_last_json_parses_trailing_json_object():
    out = '12:00:00 [xarm] drawing complete (2 ops done)\n{"ok": true, "done": 2}\n'
    assert sg.last_json(out) == {"ok": True, "done": 2}


def test_last_json_skips_trailing_zenoh_shutdown_error():
    zenoh_err = (
        "\x1b[2m2026-12-25T06:52:54.548805Z\x1b[0m \x1b[31mERROR\x1b[0m rx-0 ThreadId(07) "
        "\x1b[2mzenoh::api::session\x1b[0m: Resource 17 not found"
    )
    out = (
        "06:52:54 [xarm] drawing complete (2 ops done)\n"
        '{"ok": true, "done": 2, "uncertain": []}\n'
        f"{zenoh_err}\n"
    )
    assert sg.last_json(out) == {"ok": True, "done": 2, "uncertain": []}


def test_last_json_skips_non_dict_and_malformed_lines():
    out = '{"ok": true, "done": 1}\n[1, 2, 3]\n{not-json\n'
    assert sg.last_json(out) == {"ok": True, "done": 1}


def test_last_json_rejects_empty_or_jsonless_output():
    with pytest.raises(AssertionError, match="no output"):
        sg.last_json("   \n\n")
    with pytest.raises(json.JSONDecodeError):
        sg.last_json("plain log line\n")
