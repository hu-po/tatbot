"""The kiosk ultrasound status wire format carries only validated advisory exposure data."""

from __future__ import annotations

import math

import pytest
from tatbot_contracts.kiosk_ultrasound import build_status_message


def _status(exposure):
    status = {
        "source": "probe",
        "link": {"state": "streaming"},
        "contact": {"fraction": 0.8, "reference": {"origin": "auto"}},
        "fps": 12.5,
        "head_mismatch": False,
        "mode": "b",
    }
    if exposure is not ...:
        status["exposure"] = exposure
    return build_status_message(stamp_s=123.45678, status=status)


def test_exposure_is_normalized_without_mutating_the_node_status():
    raw = {
        "continuous_s": -3.5,
        "session_s": 120.46,
        "level": "check_face_temp",
        "guidance": "Check face",
        "advisory": False,
    }
    message = _status(raw)
    assert message["exposure"] == {
        "continuous_s": 0.0,
        "session_s": 120.5,
        "level": "check_face_temp",
        "guidance": "Check face",
        "advisory": True,
    }
    assert raw["continuous_s"] == -3.5 and raw["advisory"] is False


@pytest.mark.parametrize("guidance", [None, 123, False, ["Check face"]])
def test_non_string_guidance_becomes_empty(guidance):
    message = _status({"continuous_s": 1.0, "session_s": 2.0, "level": "ok", "guidance": guidance})
    assert message["exposure"]["guidance"] == ""


@pytest.mark.parametrize("field", ["continuous_s", "session_s"])
@pytest.mark.parametrize("clock", [True, False])
def test_boolean_clocks_are_invalid(field, clock):
    exposure = {"continuous_s": 1.0, "session_s": 2.0, "level": "ok", field: clock}
    assert _status(exposure)["exposure"] is None


@pytest.mark.parametrize("level", ["ok", "check_face_temp", "long_session"])
def test_each_advisory_level_crosses_the_contract(level):
    message = _status({"continuous_s": 900, "session_s": 1800, "level": level, "guidance": "Advisory"})
    assert message["exposure"]["level"] == level
    assert message["exposure"]["advisory"] is True


@pytest.mark.parametrize("exposure", [
    ...,
    None,
    "streaming",
    123,
    {"level": "bogus", "continuous_s": 5.0, "session_s": 10.0},
    {"level": "ok", "continuous_s": math.nan, "session_s": 1.0},
    {"level": "ok", "continuous_s": 1.0, "session_s": math.nan},
    {"level": "ok", "continuous_s": math.inf, "session_s": 1.0},
    {"level": "ok", "continuous_s": 1.0, "session_s": -math.inf},
    {"level": "ok", "continuous_s": "not-a-number", "session_s": 1.0},
])
def test_missing_or_invalid_exposure_stays_out_of_the_wire_payload(exposure):
    assert _status(exposure)["exposure"] is None
