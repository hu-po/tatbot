"""Unit tests for the read-only head-pose bus parser (tatbot_bridge.head)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tatbot_bridge import head

FIXTURE = Path(__file__).resolve().parents[3] / "scripts/tests/fixtures/head_pose_v1.json"


def _envelope(**payload):
    base = {
        "head_id": "overhead",
        "frame": "world",
        "source": "measured",
        "world_from_head": np.eye(4).tolist(),
        "translation_sigma_m": 0.0012,
        "rotation_sigma_rad": 0.009,
        "motion_authority": False,
    }
    return json.dumps({
        "schema": head.SCHEMA,
        "stamp": {"wall_ns": 5_000_000_000},
        "payload": {**base, **payload},
    })


def test_parses_shared_head_pose_v1_fixture():
    parsed = head.parse(FIXTURE.read_bytes())
    assert parsed is not None
    assert parsed["stamp_ns"] == 123456789
    assert parsed["translation_sigma_m"] == pytest.approx(0.0012)
    assert parsed["rotation_sigma_rad"] == pytest.approx(0.009)
    np.testing.assert_allclose(parsed["world_from_head"][:3, 3], [0.05, -0.02, 0.62])


def test_base_from_head_transforms_through_adopted_registration():
    wfb = np.eye(4)
    wfb[:3, 3] = [0.1, -0.2, 0.3]
    wfh = np.eye(4)
    wfh[:3, 3] = [0.25, -0.15, 0.7]
    bfh = head.base_from_head(wfb, wfh)
    np.testing.assert_allclose(bfh[:3, 3], [0.15, 0.05, 0.4])
    np.testing.assert_allclose(bfh[:3, :3], np.eye(3))


@pytest.mark.parametrize("payload", [
    {"source": "lost", "world_from_head": None},
    {"frame": "camera"},
    {"motion_authority": True},
    {"world_from_head": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    {"world_from_head": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]]},
    {"translation_sigma_m": -0.01},
])
def test_rejects_lost_foreign_authority_or_malformed_head(payload):
    assert head.parse(_envelope(**payload)) is None


@pytest.mark.parametrize("data", ["", "{", "[]", '{"schema": "tatbot.body-pose/2"}', b"\xff"])
def test_rejects_junk_and_other_schemas(data):
    assert head.parse(data) is None
