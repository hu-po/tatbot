"""A registration supplies Cartesian targets, never joint commands."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import inclination, register


@pytest.mark.parametrize("axis,angle,yaw", [("x", -20., -17.), ("y", 15., 128.), ("x", 20., 180.)])
def test_remove_only_tilt(axis, angle, yaw):
    pose = register._hold_pose([.35, -.1, -.04], yaw, axis, angle)
    upright, _ = inclination.neutral(pose)
    np.testing.assert_allclose(upright, register._hold_pose(pose[:3, 3], yaw, axis, 0.), atol=1e-10)
    with pytest.raises(ValueError):
        inclination.neutral(upright)


def test_source_binding_and_replanned_route(tmp_path, monkeypatch):
    pose = register._hold_pose([.35, -.1, -.04], 45., "x", 20.)
    report = {"refused": [], "joint": {"site": {"binding": {"tool": "a"}}}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    row = {"hold": 2, "reached": True, "tcp_target": pose.tolist(), "q": [0.] * 7, "still_rad": 0.}
    (tmp_path / "holds.jsonl").write_text(json.dumps(row))
    kin = SimpleNamespace(fk=lambda q: pose, n=7)
    cal = SimpleNamespace(kin=kin, world_parts=lambda: [1], say=lambda msg: None)
    exp = SimpleNamespace(binding={"tool": "a"}, cal=cal)
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 0.)
    monkeypatch.setattr(inclination.plan, "check_pose", lambda *args: None)
    calls = []

    def checked(cal, seed, target):
        calls.append(seed)
        if len(calls) == 1:
            raise ValueError("large step")
        return seed + 1

    monkeypatch.setattr(inclination.plan, "checked", checked)
    start = np.ones(7)
    steps = inclination.route(exp, start, str(tmp_path), "2")
    assert steps[0].sample is None
    assert [step.sample["phase"] for step in steps[1:]] == list(inclination.PHASES)
    assert [step.q[0] for step in steps] == [2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError, match="missing still"):
        inclination.route(exp, start, str(tmp_path), "0")
    exp.binding["tool"] = "b"
    with pytest.raises(ValueError, match="same arm"):
        inclination.route(exp, start, str(tmp_path), "2")


def test_summary_requires_a_common_sticker_and_preserves_misses():
    rows = [{"phase": phase, "source_hold": 1, "tags_px": {2: 1., i + 3: 2.}, "median_px": 1.5}
            for i, phase in enumerate(inclination.PHASES)]
    result = inclination.summary(rows)
    assert result["ok"] and result["blocks"][0]["common_tags_px"] == {2: [1.] * 5}
    rows[1].update(tags_px={}, median_px=None)
    result = inclination.summary(rows)
    assert not result["ok"] and result["blocks"][0]["median_px"][1] is None
    with pytest.raises(ValueError, match="incomplete"):
        inclination.summary(rows[:-1])


@pytest.mark.parametrize("extra", [["--adopt"], ["--verify", "run"], ["--prior", "rest"],
                                   ["--approach-test", "upright"], ["--palette-headings", "0", "30"]])
def test_inclination_never_fits(extra):
    with pytest.raises(SystemExit):
        register.main(["--joint", "--inclination-test", "run", "1", *extra])
