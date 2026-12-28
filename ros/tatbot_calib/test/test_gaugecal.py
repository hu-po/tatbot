"""The wrist gauge on the probe body's top (tatbot_calib.gaugecal): the known height along the palette's up, and
the installed tip moved along its ray from the camera until its height changes by the holds' mean correction."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from palette_fixtures import observed_record
from tatbot_calib import gaugecal, station


def test_the_known_height_is_along_the_palettes_up_from_the_body_top():
    palette = np.eye(4)
    ball = np.array([0.30, 0.20, 0.0856])
    tcp = ball - [0.0, 0.0, station.BODY_TOP_BELOW_BALL_M] + [0.014, 0.0, 0.012]
    assert gaugecal.known_height(tcp, palette, ball) == pytest.approx(0.012)
    poses = gaugecal.hold_poses(ball, palette, 180.0, 0.0)
    assert [gaugecal.known_height(p[:3, 3], palette, ball) for p in poses] == pytest.approx(list(gaugecal.HEIGHTS_M))
    assert all(np.hypot(*(p[:2, 3] - ball[:2])) == pytest.approx(gaugecal.OFFSET_M) for p in poses)


def test_hold_geometry_preserves_the_precision_of_the_palette_axes():
    palette = np.eye(4, dtype=np.float32)
    palette[1:3, 1:3] = [[0.8, -0.6], [0.6, 0.8]]
    ball = np.array([0.3, 0.2, 0.08], dtype=np.float32)
    up = palette[:3, 2]
    top = ball.astype(float) - station.BODY_TOP_BELOW_BALL_M * up
    assert gaugecal.known_height(ball, palette, ball) == (ball - top) @ up
    for pose, height in zip(gaugecal.hold_poses(ball, palette, 0, 0), gaugecal.HEIGHTS_M, strict=True):
        np.testing.assert_array_equal(pose[:3, 3], top + height * up + gaugecal.OFFSET_M * palette[:3, 0])


def test_the_tip_moves_by_the_mean_correction_along_the_normal():
    rows = [{"known_m": 0.006, "read_m": 0.0052, "normal_cam": [0.0, 0.0, -1.0]},
            {"known_m": 0.008, "read_m": 0.0071, "normal_cam": [0.0, 0.0, -1.0]}]
    delta, spread, normal = gaugecal.correction(rows)
    assert delta == pytest.approx(0.00085) and spread == pytest.approx(0.00005)
    cal = {"tip_cam_m": [0.0, 0.0, 0.15], "cone_end_cam_m": [0.0, 0.0, 0.145], "axis_cam": [0.0, 0.0, 1.0],
           "tool": "lutin-11rl-wormhole", "note": "another cartridge's fit"}
    out = gaugecal.corrected(cal, delta, normal, "lutin-11rl-wormhole", "run", spread, 2)
    assert out["tip_cam_m"][2] == pytest.approx(0.15 - 0.00085)    # farther from the surface: toward the camera
    assert out["measured_with"] == "lutin-11rl-wormhole" and "note" not in out
    assert out["tip_length_m"] == pytest.approx(0.005 - 0.00085)


def test_off_the_camera_axis_the_tip_moves_along_its_ray_keeping_its_pixel():
    """The xArm's wrist_2 sees its tip 47.5 deg off the plane's normal (2026-11-10): moved along the normal, a -1.73 mm
    correction set the height right but put the tip 1.9 mm sideways, the ink's way on every lab cell."""
    normal = np.array([-0.7287, 0.2207, -0.6483])
    normal /= np.linalg.norm(normal)
    cal = {"tip_cam_m": [0.00606, -0.00036, 0.15559], "cone_end_cam_m": [0.00166, 0.00097, 0.15168],
           "axis_cam": (-normal).tolist(), "measured_with": "lutin-3rl-bugpin", "source": "a wristcam fit"}
    out = gaugecal.corrected(cal, -0.00173, normal, "lutin-3rl-bugpin", "run", 0.0001, 11)
    before, after = np.asarray(cal["tip_cam_m"]), np.asarray(out["tip_cam_m"])
    assert (after - before) @ normal == pytest.approx(-0.00173)                  # the height moves by the correction
    assert after / np.linalg.norm(after) == pytest.approx(before / np.linalg.norm(before))   # on the same pixel
    along_normal = before - 0.00173 * normal                                    # where the old rule put it
    sideways = after - along_normal
    assert np.linalg.norm(sideways) == pytest.approx(0.00173 * math.tan(math.radians(47.5)), rel=0.05)
    with pytest.raises(ValueError, match="grazing"):
        gaugecal.corrected(cal, -0.00173, np.cross(before / np.linalg.norm(before), [0.0, 1.0, 0.0]), "t", "r", 0.0, 3)


def test_an_adopted_gauge_is_rederived_from_its_own_holds_along_its_ray(tmp_path):
    normal = np.array([-0.7287, 0.2207, -0.6483])
    normal /= np.linalg.norm(normal)
    rows = [{"known_m": 0.011 + k * 0.002, "read_m": 0.011 + k * 0.002 + 0.0017 + 0.0001 * (-1) ** k,
             "normal_cam": normal.tolist()} for k in range(4)]
    run = tmp_path / "a-gauge-run"
    run.mkdir()
    (run / "candidate.json").write_text(json.dumps({"rows": rows}))
    delta, _, mean_normal = gaugecal.correction(rows)
    start = {"tip_cam_m": [0.00606, -0.00036, 0.15559], "measured_with": "lutin-3rl-bugpin", "source": "a wristcam fit"}
    installed = {**start, "tip_cam_m": (np.asarray(start["tip_cam_m"]) + delta * mean_normal).tolist(),
                 "run": run.name, "utc": "2026-11-10T17:04:21Z", "source": "known heights"}   # the old rule's adoption
    out = gaugecal.rederive(installed, run)
    expected = gaugecal.corrected(start, delta, mean_normal, "lutin-3rl-bugpin", run.name, 0.0, 4)["tip_cam_m"]
    assert out["tip_cam_m"] == pytest.approx(expected) and out["run"] == run.name and out["source"] == "known heights"
    already_converted = {key: value for key, value in out.items() if key != "ray_shift_on_normal_m"}
    assert gaugecal.rederive(already_converted, run) == already_converted
    with pytest.raises(ValueError, match="adopted by"):
        gaugecal.rederive({**installed, "run": "another"}, run)


def test_a_hold_is_tried_where_the_camera_looks_across_the_probe_not_past_the_pen():
    """2026-10-22: holds whose wrist camera stood 18-63 deg round the probe from the hold read its metal top 2-7 mm
    deep or not at all; 103-156 deg round, within ~1 mm."""
    import math

    top, up = np.zeros(3), np.array([0.0, 0.0, 1.0])
    pose = np.eye(4)
    pose[:3, 3] = (0.014, 0.0, 0.02)                         # the hold, 14 mm toward +x over the top
    behind, across = np.eye(4), np.eye(4)
    behind[:3, 3] = (0.10, 0.0, 0.10)                        # the camera out past the hold's side
    turned = math.radians(155.0)
    across[:3, 3] = (0.11 * math.cos(turned) - 0.014, 0.11 * math.sin(turned), 0.10)
    assert gaugecal.view_round_deg(pose, behind, top, up) < 1.0 < gaugecal.VIEW_ROUND_DEG
    assert gaugecal.view_round_deg(pose, across, top, up) == pytest.approx(155.0, abs=0.5)



def test_a_tight_correction_past_three_mm_is_not_adopted(tmp_path):
    """2026-10-22: a setup left on the wrist tags' registration read the station's height ~9 mm off, and its gauge
    holds agreed on +8.75 +- 0.09 mm, which was adopted: the known heights were wrong, not the gauge."""
    from types import SimpleNamespace

    said = []
    cal = SimpleNamespace(say=said.append, run=SimpleNamespace(dir=tmp_path), tip0=None)
    rows = [{"known_m": 0.011 + d, "read_m": 0.011 - 0.00875, "normal_cam": [0.0, 0.0, -1.0]}
            for d in (0.0, 0.0001, -0.0001, 0.00005)]
    installed = tmp_path / "wrist-gauge-xarm.json"
    installed.write_text('{"tip_cam_m": [0.0, 0.0, 0.15]}')
    assert gaugecal.finish(cal, rows, {"tip_cam_m": [0.0, 0.0, 0.15]}, installed, "a-tool", adopt=True) == 3
    assert "not adopted" in said[-1] and installed.read_text() == '{"tip_cam_m": [0.0, 0.0, 0.15]}'


def test_a_loose_correction_from_few_holds_is_adopted_with_its_error(tmp_path):
    """2026-11-09: the xArm's D405-1 read the probe's top from 3 holds, -1.87 +- 0.27 mm; the mounts are as rigid
    as they can be, so the best estimate is adopted and its error recorded, not refused."""
    import json
    from types import SimpleNamespace

    said = []
    cal = SimpleNamespace(say=said.append, run=SimpleNamespace(dir=tmp_path), tip0=np.array([0.001, -0.002, 0.07]))
    rows = [{"known_m": 0.013, "read_m": 0.013 + d, "normal_cam": [0.0, 0.0, -1.0]} for d in (0.00158, 0.00241, 0.00161)]
    installed = tmp_path / "wrist-gauge-xarm-wrist_1.json"
    installed.write_text('{"tip_cam_m": [0.0, 0.0, 0.15]}')
    derived = {"tip_cam_m": [0.0, 0.0, 0.15], "derived": [{"run": "a-sweep"}], "tip_mount_m": [0.0, 0.0, 0.07]}
    assert gaugecal.finish(cal, rows, derived, installed, "a-tool", adopt=True) == 0
    assert "adopted" in said[-1] and "known to 0.27" in said[-1]
    adopted = json.loads(installed.read_text())
    assert adopted["tip_cam_m"] != [0.0, 0.0, 0.15]
    # measured, so no longer derived from the cartridge's tip, and it stands for the tip the holds were commanded with
    assert "derived" not in adopted and adopted["tip_mount_m"] == [0.001, -0.002, 0.07]


def test_gauge_correction_requires_the_installed_file_at_adoption(tmp_path):
    from types import SimpleNamespace

    cal = SimpleNamespace(say=lambda text: None, run=SimpleNamespace(dir=tmp_path), tip0=np.zeros(3))
    rows = [{"known_m": 0.013, "read_m": 0.014, "normal_cam": [0.0, 0.0, -1.0]}] * gaugecal.MIN_HOLDS
    path = tmp_path / "missing-gauge.json"
    with pytest.raises(FileNotFoundError):
        gaugecal.finish(cal, rows, {"tip_cam_m": [0.0, 0.0, 0.15]}, path, "a-tool", adopt=True)
    assert not path.exists()


def test_the_gauge_reads_the_balls_height_and_is_never_fitted_against_its_own(tmp_path):
    """2026-11-21, the palette camera down: holds placed by the overhead fix's ball height, the gauge reads the top
    4.6 mm further under the tip than the arm puts it, so the touch's ball goes 4.6 mm lower; a gauge fitted with another
    cartridge reads nothing, and a height the gauge set never fits the gauge."""
    from types import SimpleNamespace

    gauge = tmp_path / "wrist-gauge-xarm-wrist_1.json"
    gauge.write_text(json.dumps({"measured_with": "lutin-7rl"}))
    fix, touched = SimpleNamespace(ball=np.array([0.617, 0.028, 0.0261])), object()
    wrist = SimpleNamespace(height_source="the wrist gauge wrist_1, a run (9 holds, +-0.21 mm; "
                                          "the palette camera could not read); carried over touch t")
    camera = SimpleNamespace(height_source="the palette camera, a run; carried over touch t")
    assert gaugecal.start_refusal(touched, fix, wrist, gauge, "lutin-7rl", ball_height=True) == ""
    assert "fitted with lutin-7rl" in gaugecal.start_refusal(touched, fix, wrist, gauge, "lutin-3rl-bugpin", True)
    assert "never against one the gauge read" in gaugecal.start_refusal(touched, fix, wrist, gauge, "lutin-7rl", False)
    assert gaugecal.start_refusal(touched, fix, camera, gauge, "lutin-7rl", False) == ""
    assert "not touched" in gaugecal.start_refusal(fix, fix, camera, gauge, "lutin-7rl", False)

    written = []
    touch = SimpleNamespace(ball=np.array([0.6171, 0.0257, 0.0215]), height_source="",
                            write=lambda path=None: written.append(path))
    placed = SimpleNamespace(ball=np.array([0.6171, 0.0257, 0.0261]), base_from_palette=np.eye(4))
    said = []
    cal = SimpleNamespace(say=said.append, run=SimpleNamespace(dir=tmp_path))
    rows = [{"known_m": h, "read_m": h + 0.0046 + e, "normal_cam": [0.0, 0.0, -1.0]}
            for h, e in ((0.011, 0.0001), (0.013, -0.0001), (0.015, 0.0))]
    assert gaugecal.measure_ball(cal, rows, placed, touch, fix, "wrist_1") == 0
    assert touch.ball[2] == pytest.approx(0.0215) and touch.ball[:2].tolist() == [0.6171, 0.0257]
    assert "top -4.60 +- 0.06 mm along the palette's normal" in said[0]   # the top as much lower as the ball
    assert touch.height_source.startswith(station.WRIST_GAUGE + " wrist_1") and len(written) == 2
    assert "palette camera" not in touch.height_source
    assert "never against one the gauge read" in gaugecal.start_refusal(touched, fix, touch, gauge, "lutin-7rl", False)
    far = [{**row, "read_m": row["read_m"] + 0.010} for row in rows]   # 14.6 mm under the fix: a misread
    assert gaugecal.measure_ball(cal, far, placed, touch, fix, "wrist_1") == 3 and "refused" in said[-1]


def test_measure_ball_stores_the_balls_z_in_the_touchs_tcp_frame_when_the_tip_moved(tmp_path):
    """When the station touch carries over a changed tip length (within TOUCH_TCP_CHANGE_M), measure_ball measures z
    through cal.tip0 and must undo the carry offset before writing touch.ball[2] so touched_palette recovers z."""
    from types import SimpleNamespace

    from tatbot_calib import halo
    from tatbot_description import repo_root

    urdf = repo_root(None) / "urdf" / "merged_palette_v9.urdf"
    ball_in_p = station.ball_in_palette(urdf)
    palette = np.eye(4)
    palette[:3, 3] = np.array([0.617, 0.028, 0.0261]) - ball_in_p
    fix = station.StationFix("xarm", palette, np.array([0.617, 0.028, 0.0261]), "2026-11-21T18:00:00Z", "overhead_tag")
    rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    tip_old = np.array([0.0, 0.0, 0.070])
    tip_now = np.array([0.0, 0.0, 0.073])
    touch = station.StationTouch("xarm", "lutin-7rl", np.array([0.6171, 0.0257, 0.0261]), rotation, tip_old, [0.0] * 7,
                                 fix, "touch", "2026-11-21T18:05:00Z")
    placed = fix.posed(palette, np.array([0.6171, 0.0257, 0.0261]))
    cal = SimpleNamespace(say=lambda text: None, run=SimpleNamespace(dir=tmp_path), tip0=tip_now)
    rows = [{"known_m": h, "read_m": h + 0.0046, "normal_cam": [0.0, 0.0, -1.0]} for h in (0.011, 0.013, 0.015)]
    touch.write = lambda path=None: None
    assert gaugecal.measure_ball(cal, rows, placed, touch, fix, "wrist_1") == 0
    carried = station.touched_palette(touch, fix, tool_id="lutin-7rl", tcp_m=tip_now, joint_offsets=[0.0] * 7,
                                      palette_urdf=urdf)
    carried_ball = (carried @ np.append(ball_in_p, 1.0))[:3]
    assert carried_ball[2] == pytest.approx(0.0215, abs=1e-6)


def test_gaugecal_run_refuses_cleanly_when_no_station_touch_exists(tmp_path, monkeypatch, capsys):
    """When no station touch exists yet, touched_fix returns fix and gaugecal.run must reach start_refusal cleanly
    instead of crashing in station.load_touch before finalizing the run log."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, sweep
    from tatbot_motion import station as model

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(model, "touch_path", lambda arm: tmp_path / "missing-touch.json")
    monkeypatch.setattr(gaugecal, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(program, "wrist_camera", lambda repo, arm, cam: ("123", "frame", tmp_path / "gauge.json"))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, camera="", adopt=False,
                           ball_height=True)
    assert gaugecal.run(args) == 1
    assert finalized == [(1, "fail")]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False


def test_disc_gauge_sets_cal_heading_to_each_candidate_yaw_before_approaching(tmp_path, monkeypatch):
    """DiscGauge.run checks approach at each candidate yaw, not the initial 0 deg heading."""
    from types import SimpleNamespace

    from tatbot_calib import program

    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    seen_headings = []
    rig = SimpleNamespace(joints=lambda: np.zeros(7), spin=lambda s: None)
    cam_pose = np.eye(4)
    cam_pose[:3, 3] = [0.0, 0.12, 0.05]   # stands round the probe from side 225 / 315
    kin = SimpleNamespace(fk=lambda q: np.eye(4), frame=lambda q, frame: cam_pose)
    cal = SimpleNamespace(arm="xarm", ball=np.array([0.3, 0.2, 0.08]), floor_z=-math.inf, heading=0.0, rig=rig,
                          kin=kin, say=lambda text: None, log=lambda name, row: None,
                          run=SimpleNamespace(dir=tmp_path))

    def approach(prior):
        seen_headings.append(cal.heading)
        if abs(cal.heading) < 1e-6:
            raise RuntimeError("heading 0 blocked by post")

    cal.approach = approach
    touched = SimpleNamespace(base_from_palette=np.eye(4))
    sw = SimpleNamespace(yaws=lambda: [-45.0], move=lambda label, pose: None)
    disc = gaugecal.DiscGauge(cal, sw, touched, None, {}, frame="xarm/realsense1_color_optical_frame")
    disc.read = lambda label, q: {"read_m": 0.015, "frames": 15, "frame_spread_m": 0.0002,
                                  "normal_cam": [0.0, 0.0, -1.0]}
    rows = disc.run()
    assert len(rows) >= gaugecal.MIN_HOLDS
    assert seen_headings and all(h == pytest.approx(math.radians(-45.0)) for h in seen_headings)


def test_gaugecal_run_closes_camera_and_finalizes_when_rig_fails(tmp_path, monkeypatch, capsys):
    """If Rig() fails after open_wrist_camera() succeeded, gaugecal.run must still close the camera and finalize."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, sweep
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    gauge_file = tmp_path / "gauge.json"
    gauge_file.write_text(json.dumps({"measured_with": "lutin-7rl", "tip_cam_m": [0.0, 0.0, 0.15]}))
    touch = station.StationTouch("xarm", "lutin-7rl", np.array([0.3, 0.2, 0.08]), np.eye(3), np.zeros(3), [0.0] * 7,
                                 fix, "touch", "2026-11-21T18:05:00Z", height_source="the palette camera, run")
    monkeypatch.setattr(gaugecal, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(program, "touched_fix", lambda cal, fix, tid, camera_height=False: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "wrist_camera", lambda repo, arm, cam: ("123", "frame", gauge_file))
    monkeypatch.setattr(program, "place_station", lambda cal, touched: None)
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    closed = []
    monkeypatch.setattr(ins, "open_wrist_camera", lambda serial, depth=True: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, camera="", adopt=False,
                           ball_height=True)
    assert gaugecal.run(args) == 1
    assert closed == [True] and finalized == [(1, "fail")]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False


def test_gaugecal_run_finalizes_run_log_when_camera_lookup_fails(tmp_path, monkeypatch):
    """If program.wrist_camera fails after open_run_log, gaugecal.run must still finalize the run log."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, sweep

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(gaugecal, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a: None)
    monkeypatch.setattr(program, "touched_fix", lambda *a, **k: fix)
    monkeypatch.setattr(program, "wrist_camera", lambda *a: (_ for _ in ()).throw(ValueError("no wrist camera")))
    finalized = []
    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file), run_started=station.parse_utc(fix.measured_utc),
                           max_age_s=1e12, camera="bogus", adopt=False, ball_height=False)
    with pytest.raises(ValueError, match="no wrist camera"):
        gaugecal.run(args)
    assert finalized == [(1, "fail")]


@pytest.mark.parametrize(("ink", "reuses"), [(None, True), ({"mode": "none"}, True), ({"mode": "cartridge"}, True),
                                              ({"mode": "dip"}, False)])
def test_gaugecal_run_places_a_non_dipping_tool_on_the_prior_station_touch(tmp_path, monkeypatch, ink, reuses):
    """No touch speaks for the fitted tool: a tool that never dips takes the station's prior touch (its tool and tcp),
    while a dipping tool keeps the bare fix and so must touch the station itself first."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, sweep

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    prior_tcp = np.array([0.0, 0.0, 0.21])
    touch = station.StationTouch("xarm", "lutin-7rl", np.array([0.3, 0.2, 0.08]), np.eye(3), prior_tcp, [0.0] * 7,
                                 fix, "touch", "2026-11-21T18:05:00Z")
    raw = {} if ink is None else {"ink": ink}
    monkeypatch.setattr(gaugecal, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="uv-paint-stick", raw=raw),
                                                             halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a: None)
    placed = []

    def touched_fix(cal, fix, tool_id, camera_height=False, tcp_m=None):
        placed.append((tool_id, tcp_m))
        return fix if tool_id == "uv-paint-stick" else fix.posed(np.eye(4), fix.ball)

    monkeypatch.setattr(program, "touched_fix", touched_fix)
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    monkeypatch.setattr(program, "wrist_camera", lambda *a: (_ for _ in ()).throw(ValueError("stop here")))
    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": None)
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file), run_started=station.parse_utc(fix.measured_utc),
                           max_age_s=1e12, camera="", adopt=False, ball_height=False)
    with pytest.raises(ValueError, match="stop here"):
        gaugecal.run(args)
    assert placed[0] == ("uv-paint-stick", None)
    if reuses:
        assert len(placed) == 2 and placed[1][0] == "lutin-7rl" and np.array_equal(placed[1][1], prior_tcp)
    else:
        assert len(placed) == 1


def test_corrected_absorbs_nonzero_offset_m_when_zeroing_it():
    """corrected() resets offset_m to 0.0, so a non-zero prior offset_m must be absorbed into the tip shift."""
    from tatbot_session import gauge

    normal = np.array([-0.7287, 0.2207, -0.6483])
    normal /= np.linalg.norm(normal)
    frame = gauge.Frame(np.zeros((0, 3)), np.array([0.0, 0.0, 0.17]), normal, 0.0)
    cal = {"tip_cam_m": [0.00606, -0.00036, 0.15559], "offset_m": 0.002,
           "cone_end_cam_m": [0.00166, 0.00097, 0.15168], "axis_cam": (-normal).tolist(),
           "measured_with": "lutin-3rl-bugpin", "source": "a gauge with offset"}
    read_m = gauge.height(frame, cal)
    known_m = read_m + 0.0008
    out = gaugecal.corrected(cal, known_m - read_m, normal, "lutin-3rl-bugpin", "run", 0.0001, 4)
    assert out["offset_m"] == 0.0
    assert gauge.height(frame, out) == pytest.approx(known_m, abs=1e-9)


def test_disc_gauge_read_flushes_queued_frames_before_measuring_a_hold(tmp_path, monkeypatch):
    """DiscGauge keeps the wrist camera open across holds, so read() must pass fresh=True to drain stale frames."""
    from types import SimpleNamespace

    from pen_frames import queued_wrist_camera
    from tatbot_session import gauge

    cam = queued_wrist_camera(
        (np.full((8, 8, 3), 50, np.uint8), np.full((8, 8), 50, np.uint16)),
        (np.full((8, 8, 3), 150, np.uint8), np.full((8, 8), 150, np.uint16)),
        10,
    )
    monkeypatch.setattr(gauge, "measure", lambda d, c, meta, cal, near_m=None: gauge.Frame(
        np.zeros((0, 3)), np.array([0.0, 0.0, 0.015 if int(d[0, 0]) == 150 else 0.025]), np.array([0.0, 0.0, -1.0]), 0.0))
    cal = SimpleNamespace(run=SimpleNamespace(dir=tmp_path))
    disc = gaugecal.DiscGauge(cal, None, None, cam, {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0})
    got = disc.read("side000-yaw+0-h15", np.zeros(7))
    assert got is not None
    assert got["read_m"] == pytest.approx(0.015) and got["frame_spread_m"] == pytest.approx(0.0)


def test_report_and_replay_of_an_adopted_ray_fit_with_a_prior_offset(tmp_path, monkeypatch):
    from types import SimpleNamespace

    normal = np.array([0.6, 0.0, -0.8])
    prior = {"tip_cam_m": [0.0, 0.0, 0.15], "offset_m": 0.002}
    rows = [{"known_m": 0.0158, "read_m": 0.015, "normal_cam": normal.tolist()}] * gaugecal.MIN_HOLDS
    path = tmp_path / "installed.json"
    path.write_text(json.dumps(prior))
    cal = SimpleNamespace(say=lambda line: None, run=SimpleNamespace(dir=tmp_path), tip0=None)
    assert gaugecal.finish(cal, rows, prior, path, "test-tool", adopt=True) == 0
    installed = json.loads(path.read_text())
    shift_m = (np.subtract(installed["tip_cam_m"], prior["tip_cam_m"])) @ normal
    assert shift_m == pytest.approx(-0.0012)
    report = (tmp_path / "report.md").read_text()
    assert "+0.80" in report and f"{shift_m * 1000:+.2f} mm along the normal" in report
    monkeypatch.setattr(gaugecal.program, "wrist_camera", lambda *args: ("", "", path))
    backups = list(tmp_path.glob("installed.json.replaced-*"))
    assert len(backups) == 1
    assert gaugecal.main(["--from-run", str(tmp_path), "--adopt"]) == 0
    assert json.loads(path.read_text()) == installed
    assert json.loads(backups[0].read_text()) == prior
    assert list(tmp_path.glob("installed.json.replaced-*")) == backups


def test_depth_pinned_gauge_refuses_adoption_without_force_and_adopts_with_force(tmp_path):
    """A gauge carrying depth_seen_m keeps its installed file and returns 0 when force=False, and adopts while
    stripping depth_seen_m when force=True."""
    from types import SimpleNamespace

    said = []
    cal = SimpleNamespace(say=said.append, run=SimpleNamespace(dir=tmp_path), tip0=np.array([0.0, 0.0, 0.07]))
    rows = [{"known_m": 0.013, "read_m": 0.014, "normal_cam": [0.0, 0.0, -1.0]}] * gaugecal.MIN_HOLDS
    prior = {"tip_cam_m": [0.0, 0.0, 0.155], "depth_seen_m": 0.15586, "measured_with": "lutin-3rl-bugpin"}
    path = tmp_path / "wrist-gauge-xarm-wrist_2.json"
    path.write_text(json.dumps(prior))

    assert gaugecal.finish(cal, rows, prior, path, "lutin-3rl-bugpin", adopt=True, force=False) == 0
    assert json.loads(path.read_text()) == prior
    assert "not adopted" in said[-1]

    said.clear()
    assert gaugecal.finish(cal, rows, prior, path, "lutin-3rl-bugpin", adopt=True, force=True) == 0
    adopted = json.loads(path.read_text())
    assert "depth_seen_m" not in adopted
    assert adopted["tip_cam_m"] != prior["tip_cam_m"]
    assert "adopted" in said[-1]


def test_gaugecal_run_reports_adopted_flag_in_json_output(tmp_path, monkeypatch, capsys):
    """gaugecal.run() emits `adopted` in its JSON stdout for both depth-pinned (False) and --force (True)."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, sweep
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    prior = {"tip_cam_m": [0.0, 0.0, 0.155], "depth_seen_m": 0.15586, "measured_with": "lutin-3rl-bugpin"}
    gauge_file = tmp_path / "wrist-gauge-xarm-wrist_2.json"
    gauge_file.write_text(json.dumps(prior))
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", np.array([0.3, 0.2, 0.08]), np.eye(3), np.zeros(3),
                                 [0.0] * 7, fix, "touch", "2026-11-21T18:05:00Z",
                                 height_source="the palette camera, run")
    monkeypatch.setattr(gaugecal, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-3rl-bugpin"),
                                                   halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(program, "touched_fix",
                        lambda cal, fix, tid, camera_height=False: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "wrist_camera", lambda repo, arm, cam: ("123", "frame", gauge_file))
    monkeypatch.setattr(program, "place_station", lambda cal, touched: None)
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    monkeypatch.setattr(ins, "open_wrist_camera", lambda serial, depth=True: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(program, "Rig", lambda arm: SimpleNamespace(
        spin=lambda s: None, close=lambda: None, safety=SimpleNamespace(latched=False, estop_ok=True)))
    monkeypatch.setattr(program, "retreat", lambda rig, kin, cal: None)
    monkeypatch.setattr(sweep, "Sweep", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(gaugecal.DiscGauge, "run", lambda self: [
        {"known_m": 0.013, "read_m": 0.014, "normal_cam": [0.0, 0.0, -1.0]}] * gaugecal.MIN_HOLDS)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": None)
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))

    args_no_force = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                                    run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12,
                                    camera="wrist_2", adopt=True, ball_height=False, force=False)
    assert gaugecal.run(args_no_force) == 0
    out1 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out1["ok"] is True and out1["adopted"] is False
    assert json.loads(gauge_file.read_text()) == prior

    args_force = SimpleNamespace(**{**vars(args_no_force), "force": True})
    assert gaugecal.run(args_force) == 0
    out2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out2["ok"] is True and out2["adopted"] is True
    assert "depth_seen_m" not in json.loads(gauge_file.read_text())
