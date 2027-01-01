"""Kiosk ultrasound status relay: exposure validation normalizes valid payloads and drops invalid ones."""

from __future__ import annotations

import math

import pytest
from tatbot_mcp.ui.ultrasound import SCHEMA, UltrasoundRelay, exposure_status


def _status(exposure):
    return {"schema": SCHEMA, "kind": "status", "link": "streaming", "exposure": exposure}


def test_exposure_status_normalizes_valid_payload_and_forces_advisory_true():
    raw = {"continuous_s": -3.5, "session_s": 120.46, "level": "check_face_temp",
           "guidance": "Check face", "advisory": False}
    payload = _status(raw)
    normalized = exposure_status(payload)
    assert normalized == {"continuous_s": 0.0, "session_s": 120.5, "level": "check_face_temp",
                          "guidance": "Check face", "advisory": True}

    relay = UltrasoundRelay()
    relay.put_status(payload)
    version, stored = relay.status_snapshot()
    assert version == 1
    assert stored is not None
    assert stored["exposure"] == normalized
    assert payload["exposure"]["advisory"] is False  # caller dict is not mutated


@pytest.mark.parametrize("guidance", [None, 123, False, ["Check face"]])
def test_non_string_guidance_becomes_empty(guidance):
    normalized = exposure_status(_status({"continuous_s": 1.0, "session_s": 2.0, "level": "ok",
                                          "guidance": guidance}))
    assert normalized["guidance"] == ""


@pytest.mark.parametrize("field", ["continuous_s", "session_s"])
@pytest.mark.parametrize("clock", [True, False])
def test_boolean_clocks_are_invalid(field, clock):
    exposure = {"continuous_s": 1.0, "session_s": 2.0, "level": "ok", field: clock}
    assert exposure_status(_status(exposure)) is None


@pytest.mark.parametrize("bad_exposure", [
    {"level": "bogus", "advisory": False, "continuous_s": 5.0, "session_s": 10.0},
    "x",
    123,
    None,
    {"level": "ok", "continuous_s": math.nan, "session_s": 1.0, "advisory": False},
    {"level": "ok", "continuous_s": 1.0, "session_s": math.nan},
    {"level": "ok", "continuous_s": math.inf, "session_s": 1.0},
    {"level": "ok", "continuous_s": 1.0, "session_s": -math.inf},
    {"level": "ok", "continuous_s": "not-a-number", "session_s": 1.0},
])
def test_put_status_drops_invalid_exposure_payloads(bad_exposure):
    payload = _status(bad_exposure)
    assert exposure_status(payload) is None

    relay = UltrasoundRelay()
    relay.put_status(payload)
    version, stored = relay.status_snapshot()
    assert version == 1
    assert stored is not None
    assert "exposure" not in stored
