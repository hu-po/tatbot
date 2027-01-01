"""The D555 registration's solve and tour, without the stack or a camera: tag sightings synthesised from forward
kinematics and a known camera give that camera back, with a bad sighting dropped."""
from __future__ import annotations

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tatbot_calib import geometry, register  # noqa: E402


def _target():
    repo = register.Path(__file__).resolve().parents[3]
    register._lib(repo)
    from fiducials import load_inventory

    return load_inventory(repo / "config" / "fiducials.json").target("xarm_hub")


def _synthetic(kin, arm, camera_from_base, k, dist, rng, holds=16, one_pose=False):
    from fiducials import tag_model_corners

    sightings = []
    q = np.zeros(7)
    target = _target()
    for hold in range(holds):
        if hold == 0 or not one_pose:
            q = np.zeros(7)
            q[:6] = rng.uniform(-0.4, 0.4, 6)
        for tag in target.ids:
            points = register.corner_points(kin, arm, q, tag, target.edge_of(tag))
            pixels = register._project(camera_from_base, points, k, dist) + rng.normal(0.0, 0.3, (4, 2))
            sightings.append({"hold": hold, "tag": tag, "points": points, "pixels": pixels, "tcp": kin.fk(q)})
    assert tag_model_corners(0.047).shape == (4, 3)
    return sightings


K = np.array([[322.2, 0.0, 323.4], [0.0, 321.7, 181.4], [0.0, 0.0, 1.0]])
DIST = np.array([-0.0527, 0.057, -0.0008, -0.0001, -0.0179])


def _kin():
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    register._lib(register.Path(__file__).resolve().parents[3])
    return Kinematics(robot_description(None, arms=("xarm",)), "xarm")


def _camera():
    camera_from_base = np.eye(4)
    camera_from_base[:3, :3] = cv2.Rodrigues(np.array([2.6, 0.3, -0.2]))[0]
    camera_from_base[:3, 3] = [0.05, 0.10, 0.75]
    return camera_from_base


def test_the_solve_gives_back_a_known_camera_and_drops_a_bad_sighting():
    kin, rng, camera_from_base, k, dist = _kin(), np.random.default_rng(7), _camera(), K, DIST
    sightings = _synthetic(kin, "xarm", camera_from_base, k, dist, rng)
    sightings[5] = dict(sightings[5], pixels=sightings[5]["pixels"] + 25.0)   # one tag misread
    solved, kept = register.solve(sightings, k, dist)
    assert len(kept) == len(sightings) - 1 and all(s is not sightings[5] for s in kept)
    assert np.linalg.norm(solved[:3, 3] - camera_from_base[:3, 3]) < 0.002
    assert geometry.turn_deg(solved, camera_from_base) < 0.1
    out = register.hold_out(kept, solved, k, dist)
    assert out["views"] == 16 and out["max_mm"] < 2.0
    assert out["corners"] == 4 * len(kept)
    assert 0 < out["median_px"] < out["p95_px"] < 2.0


def _bundle():
    optics = {"intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]},
              "distortion": {"coefficients": DIST.tolist()}}
    return {"bundle_id": "synthetic", "cameras": {register.COLOR: optics}}


def test_register_keeps_the_rigs_keepouts_as_a_real_stack_does(tmp_path):
    """The installed stack.yaml says mock, but a registration drives the rig's arm, whose real stack refuses every way
    into the rig's keep-outs: register plans with the same ones (collision.keepouts_spec on hardware real) and the
    table they measured. stack.yaml `keepouts` still decides, none included; a spec in another arm's base raises."""
    import yaml
    from tatbot_calib import cli

    repo = register.Path(__file__).resolve().parents[3]
    stack = cli._stack(repo)
    assert stack["hardware"] == "mock" and "keepouts" not in stack
    room = register.Path(stack["on_rig"].pop("keepouts"))   # the room the rig stands in now, before the calibrated rig's
    assert register.workspace_keepouts(repo, {**stack, "on_rig": {"keepouts": str(room)}}, "xarm")[2].endswith(f"({room.name})")
    parts, table, text = register.workspace_keepouts(repo, stack, "xarm")
    spec = yaml.safe_load((repo / "config/sim2/rig-scene-obstacles.yaml").read_text())
    assert len(parts) > len(spec["obstacles"]) and text == f"{len(parts)} workspace keep-outs (rig-scene-obstacles.yaml)"
    assert {"d555_housing", "touchscreen"} <= {part[0] for part in parts}
    assert table == spec["table_top_z_m"] < stack["page"]["fixed"]["xarm"]["xyz"][2]
    assert register.workspace_keepouts(repo, {**stack, "keepouts": None}, "xarm")[:2] == ([], None)
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({**spec, "frame": "left/base_link"}))
    with pytest.raises(ValueError, match="left arm's base, not the xarm arm's"):
        register.workspace_keepouts(repo, {**stack, "keepouts": str(other)}, "xarm")


@pytest.mark.parametrize(("reason", "said"), [("estop", "the emergency stop was pressed"),
                                              ("tool_collision", "the arm stopped itself and is latched (tool collision)")])
def test_a_latched_arm_ends_the_tour_at_once(tmp_path, monkeypatch, capsys, reason, said):
    """2026-12-28: 48 holds were each refused in turn for three minutes while the e-stop was in."""
    from types import SimpleNamespace

    from tatbot_bridge import capture

    asked, landed = [], []

    def goal(pose, **_):
        asked.append(pose)
        raise RuntimeError(f"the Touch goal ended with status 6, not succeeded: 'error: move: latched: {reason}'")

    rig = SimpleNamespace(goal=goal, land=lambda: landed.append(1) or "landed and idle",
                          safety=SimpleNamespace(estop_ok=reason != "estop"))
    monkeypatch.setattr(capture, "Camera", lambda repo: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(register, "capture_poses", lambda poses, *_: poses)
    monkeypatch.setattr(register, "bundle_for", lambda *_: pytest.fail("fitted a tour that was stopped"))
    ns = SimpleNamespace(arm="xarm", dry_run=False, adopt=True)
    assert register._run(ns, tmp_path, None, None, None, _target(), None, range(48), (.3, 0), 0., None, rig) == 1
    assert len(asked) == 1 and len(landed) == (reason != "estop")   # the driver lands no arm while the e-stop is in
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["why"] == [said]


def _palette_site(camera, dx):
    from fiducials import tag_model_corners

    center = np.array([dx, 0., -0.1])
    corners = tag_model_corners(0.046) + center
    return {"binding": {"bundle": "synthetic"}, "measured_utc": "2026-01-01T12:00:00Z",
            "optical_center": (camera @ np.r_[center, 1.])[:3].tolist(), "depth_z": center[2],
            "corners": corners.tolist(), "pixels": register._project(camera, corners, K, DIST).tolist()}


def test_stationary_tour_adopts_only_after_independent_checks(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from tatbot_calib import drift_reference, joint_registration

    kin, camera, bundle = _kin(), _camera(), _bundle()
    bundle["cameras"][register.COLOR]["intrinsics"]["width"] = 640
    installed = camera.copy()
    installed[0, 3] += .01
    rows = _synthetic(kin, "xarm", camera, K, DIST, np.random.default_rng(42), holds=24)
    rows.append(dict(rows[0], hold=24))
    training, withheld, count = joint_registration.split_views(rows)
    assert count == 5
    assert (0 in {s["hold"] for s in withheld}) == (24 in {s["hold"] for s in withheld})
    assert {s["hold"] for s in training}.isdisjoint(s["hold"] for s in withheld)
    opening, closing = (_palette_site(camera, .3) for _ in range(2))
    for site in (opening, closing):
        site["binding"]["arm"] = "xarm"
        site["depth_center"] = site["optical_center"]
    closing["measured_utc"] = "2026-01-01T12:12:00Z"
    experiment = SimpleNamespace(installed=installed, finish=lambda *, split: (opening, closing) if split else None)
    ns = SimpleNamespace(arm="xarm", dry_run=False, adopt=False, experiment=experiment)
    installs = []
    holds = [{"reached": True, "calibration_id": "synthetic"}]
    monkeypatch.setattr(register, "capture_holds", lambda *_: (rows, {}, holds))
    monkeypatch.setattr(register, "bundle_for", lambda *_: (bundle, True))
    monkeypatch.setattr(register, "chain_report", lambda *_: {})
    monkeypatch.setattr(register, "adopt", lambda *args: installs.append(args) or ["installed"])
    (tmp_path / "calibration.json").write_text(json.dumps(bundle))

    def run():
        return register._run(ns, tmp_path, None, kin, np.eye(4), _target(), None, range(25), (.3, 0), 0., None, None)

    assert run() == 0
    assert not installs
    ns.adopt = True
    assert run() == 0
    assert installs == [(tmp_path, "xarm", True)]
    record = json.loads((tmp_path / "arm-registration-xarm.json").read_text())
    assert drift_reference.verified(record) == closing
    assert record["joint"]["verification"]["mode"] == "stationary"
    assert record["withheld"]["observations"] == len(withheld)
    assert record["withheld"]["span_mm"] >= 100
    assert "move the palette" not in capsys.readouterr().out.lower()

    closing["depth_z"] += .010
    assert run() == 3
    assert "height error" in capsys.readouterr().out
    closing["depth_z"] -= .010
    for row in withheld:
        row["pixels"] = row["pixels"] + 30.
    assert run() == 3
    report = json.loads((tmp_path / "report.json").read_text())
    assert "withheld hub corner residuals exceed registration limits" in report["refused"]
    assert report["camera_from_base"] == record["world_from_arm_base"]
    holds[0]["calibration_id"] = "changed"
    with pytest.raises(ValueError, match="optics changed"):
        run()
    assert len(installs) == 1
