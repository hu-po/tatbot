"""A cartridge swap's calibration (tatbot_calib.swap): the pen's end each wrist camera sees moves the tcp across its
axis through that camera's hand-eye, its length kept, and each gauge records its own end. A camera
that moved on the bracket, an end not made out, or halves of the frames that disagree adopt nothing."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from palette_fixtures import observed_record
from pen_frames import CONE, END, K, color_frames, depth_shots
from tatbot_calib import halo, seen, swap, wristcam
from tatbot_description import arm_model

pytest.importorskip("cv2")

DIST = np.zeros(5)
TCP = np.array([0.0031, -0.0026, 0.0733])   # the installed tcp in the mount, a 3RL's
TOOL = "lutin-3rl-bugpin"


def looking(eye, target) -> np.ndarray:
    """mount <- camera for a camera at `eye` (mount frame) whose optical axis meets `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return out


# the bracket's two D405s across the pen from each other, each ~154 mm from the tip
MOUNTS = {"wrist_2": looking(np.array([0.08, 0.0, -0.06]), TCP), "wrist_1": looking(np.array([-0.08, 0.0, -0.06]), TCP)}
GAUGES = {role: wristcam.gauge_record(mount, TCP, "xarm", TOOL) for role, mount in MOUNTS.items()}


def reading(role: str, end_mount, camera: np.ndarray | None = None) -> dict:
    """What read_end gives for a pen's end at `end_mount` seen by the camera that stands at `camera` (its gauge's by
    default)."""
    camera = MOUNTS[role] if camera is None else camera
    tip_cam = (np.linalg.inv(camera) @ np.append(end_mount, 1.0))[:3]
    return {"pixel": seen.image([tip_cam], K, DIST)[0].tolist(),
            "was_px": seen.image([GAUGES[role]["tip_cam_m"]], K, DIST)[0].tolist(),
            "apart_px": 0.3, "depth_m": float(tip_cam[2]), "tip_cam_m": tip_cam.tolist()}


def test_the_tcp_moves_across_to_where_the_cameras_see_the_end_and_keeps_its_length():
    end = TCP + [0.0004, -0.0003, 0.0005]   # the new tube's end: across, and 0.5 mm longer
    tcp, tips, lines = swap.measure(GAUGES, {role: reading(role, end) for role in MOUNTS}, TCP)
    assert tcp == pytest.approx([end[0], end[1], TCP[2]], abs=1e-9)
    assert all(tip == pytest.approx(end, abs=1e-9) for tip in tips.values())
    assert "(+0.40, -0.30) mm across" in lines[-1] and "+0.50 mm from the tcp" in lines[-1]


def test_a_camera_moved_on_its_bracket_is_refused():
    """A degree on the bracket puts that camera's tip 2.7 mm off across: nothing is adopted."""
    turned = MOUNTS["wrist_1"].copy()   # turned a degree about the mount's y, where it stands
    turned[:3, :3] = halo.axis_rotation(np.array([0.0, 1.0, 0.0]), np.radians(1.0)) @ turned[:3, :3]
    readings = {"wrist_2": reading("wrist_2", TCP), "wrist_1": reading("wrist_1", TCP, turned)}
    with pytest.raises(swap.RefusedError, match="a camera moved on its bracket"):
        swap.measure(GAUGES, readings, TCP)


def test_a_camera_that_made_out_no_end_is_named():
    readings = {"wrist_2": reading("wrist_2", TCP), "wrist_1": {"why": "the pen's end was not made out"}}
    with pytest.raises(swap.RefusedError, match="the wrist_1 camera: the pen's end was not made out"):
        swap.measure(GAUGES, readings, TCP)


def test_legacy_swap_keeps_the_tip_anchor_for_the_next_swap():
    end = TCP + [0.0004, -0.0003, 0.0005]
    role = "wrist_1"
    tcp = np.array([*end[:2], TCP[2]])
    record = swap.swapped_gauge(GAUGES[role], reading(role, end), tcp, K, DIST, arm="xarm",
                                tool=TOOL, run="a-run", holds=24)
    assert not record.get("independent_hand_eye")
    assert swap.in_mount(record, record["tip_cam_m"]) == pytest.approx(tcp)


def test_swap_preserves_scene_hand_eye_and_observes_the_tip_separately():
    end = TCP + [0.0004, -0.0003, 0.0005]
    readings = {role: reading(role, end) for role in MOUNTS}
    tcp, _, _ = swap.measure(GAUGES, readings, TCP)
    for role, mount in MOUNTS.items():
        previous = dict(GAUGES[role], independent_hand_eye=True, serial="camera")
        record = swap.swapped_gauge(previous, readings[role], tcp, K, DIST, arm="xarm", tool=TOOL, run="a-run", holds=24)
        assert record["tip_cam_m"] == pytest.approx(readings[role]["tip_cam_m"], abs=1e-9)
        assert np.array_equal(record["mount_from_camera"], mount)
        assert record["independent_hand_eye"] and record["serial"] == "camera"
        assert record["tip_mount_m"] == pytest.approx(tcp) and record["measured_with"] == TOOL
        assert record["depth_seen_m"] == readings[role]["depth_m"] and record["hand_eye_run"] is None
        assert swap.in_mount(record, record["tip_cam_m"]) == pytest.approx(tcp)
        assert swap.in_mount(record, readings[role]["tip_cam_m"] + np.array([0, 0, .001])) == pytest.approx(
            tcp + mount[:3, 2] * .001)


def test_the_touch_carries_as_far_as_the_cartridge_status_says():
    """ros_cartridge names the station touch from the same limit the dips carry it by."""
    from tatbot_description import repo_root
    from tatbot_motion import station

    sys.path.insert(0, str(repo_root(None) / "scripts" / "lib"))
    from tatbot_cli import ros_cartridge

    assert ros_cartridge.TOUCH_CARRIES_M == station.TOUCH_TCP_CHANGE_M


# --- the pen's end in a camera's frames ------------------------------------------------------------------------------
LAST = [5.0, -4.0]               # the last cartridge's end, this far off in the image


def last_gauge() -> dict:
    """A gauge whose tip and cone images where the last cartridge's did, its tip 0.5 mm nearer than the new end."""
    return {"tip_cam_m": seen.point(END + LAST, K, DIST, 0.1565).tolist(),
            "cone_end_cam_m": seen.point(CONE + LAST, K, DIST, 0.1600).tolist()}


def test_the_new_end_is_read_in_pixel_and_depth_from_the_last_ones_gauge():
    got = swap.read_end(last_gauge(), color_frames(24, seed=1), depth_shots(24), K, DIST)
    assert "why" not in got and np.linalg.norm(np.asarray(got["pixel"]) - END) < 2.0
    assert got["apart_px"] <= swap.SEEN_APART_PX and got["was_px"] == pytest.approx(END + LAST)
    assert got["depth_m"] == pytest.approx(0.157, abs=3e-4)
    assert got["tip_cam_m"] == pytest.approx(seen.point(got["pixel"], K, DIST, got["depth_m"]).tolist())


def test_too_few_frames_or_halves_read_no_end():
    assert "not made out" in swap.read_end(last_gauge(), color_frames(6, seed=1), depth_shots(6), K, DIST)["why"]
    assert "a half of its 23 frames" in swap.read_end(last_gauge(), color_frames(23, seed=1), depth_shots(23), K, DIST)["why"]


# --- the pass -----------------------------------------------------------------------------------------------------
class Camera:
    def __init__(self, shade: int):
        self.shade, self.raw_depth, self.depth_metadata = shade, [], {"width": 4, "height": 4}

    def grab_both(self, n, fresh=False):
        assert n == 1 and fresh
        self.raw_depth = [np.zeros((4, 4), np.uint16)]
        return [np.full((4, 4, 3), self.shade, np.uint8)], []


def test_the_pass_takes_every_camera_at_each_hold_and_drops_one_where_the_arm_moved(monkeypatch, tmp_path):
    from tatbot_calib import program, reach

    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    monkeypatch.setattr(reach, "_turn", lambda kin, pose, q: 0.0)   # the holds in the pool's order
    reads = iter([0.0] * 6 + [0.01] + [0.0] * 200)   # the third hold's second joint reading: the arm moved

    def joints():
        return np.full(7, next(reads))

    def go_to(label, pose):   # the second hold's way is refused
        if label == "hold01":
            raise RuntimeError(f"{label}: refused")

    rig = SimpleNamespace(spin=lambda s: None, joints=joints)
    logged = []
    cal = SimpleNamespace(kin=SimpleNamespace(revolute=arm_model.load("ufactory-xarm7").arm_index), rig=rig,
                          go_to=go_to, say=lambda text: None, log=lambda name, row: logged.append(row["label"]),
                          run=SimpleNamespace(dir=tmp_path))
    pool = [halo.tool_pose([0.2, 0.3, 0.1 + 1e-3 * i], 0.0) for i in range(swap.HOLDS_WANTED + swap.SPARES)]
    hand = SimpleNamespace(candidates=lambda wanted: pool[:wanted])
    holds = swap.Pass(cal, hand, {"wrist_2": Camera(10), "wrist_1": Camera(20)})
    assert holds.run() == swap.HOLDS_WANTED
    assert "hold01" not in logged and logged[:2] == ["hold00", "hold03"], "a refused way, then a hold that moved"
    for role, shade in (("wrist_2", 10), ("wrist_1", 20)):
        assert len(holds.frames[role]) == len(holds.shots[role]) == swap.HOLDS_WANTED
        assert int(holds.frames[role][0][0, 0, 0]) == shade
        assert len(list((tmp_path / "frames" / role).glob("*.jpg"))) == swap.HOLDS_WANTED


def test_a_held_tcp_stays_each_reading_checks_it_and_a_camera_with_no_end_keeps_its_mount():
    """calib cartridge's wrist pass: the palette camera's tcp stays; wrist_2's flat end not made out (the 7RL,
    2026-11-20) leaves its mount and carries its gauge to the tcp; a reading 2 mm across from the tcp is refused."""
    tcp = TCP + [0.0003, -0.0002, 0.0]
    readings = {"wrist_1": reading("wrist_1", tcp + [0.0004, 0.0, 0.0]),
                "wrist_2": {"why": "each half of its frames puts the pen's end up to 3.8 px from where all of them do"}}
    held, tips, lines = swap.measure(GAUGES, readings, tcp, held=True)
    assert held == pytest.approx(tcp) and set(tips) == {"wrist_1"}
    assert "(+0.40, +0.00) mm across from the tcp" in lines[1] and "its mount is kept" in lines[2]
    kept = swap.held_gauge(GAUGES["wrist_2"], tcp, arm="xarm", tool=TOOL, run="a-run", why=readings["wrist_2"]["why"])
    assert np.allclose(kept["mount_from_camera"], MOUNTS["wrist_2"]) and kept["tip_mount_m"] == pytest.approx(tcp)
    with pytest.raises(swap.RefusedError, match="across from the palette camera's tcp"):
        swap.measure(GAUGES, {**readings, "wrist_1": reading("wrist_1", tcp + [0.002, 0.0, 0.0])}, tcp, held=True)
    with pytest.raises(swap.RefusedError, match="no wrist camera made out the pen's end"):
        swap.measure(GAUGES, {role: {"why": "not made out"} for role in MOUNTS}, tcp, held=True)


def test_a_held_tcp_reports_each_cameras_axial_offset_along_the_pen():
    """The camera on each side reports its own signed mount-Z difference from the held TCP."""
    tcp = TCP + [0.0, 0.0, -0.0024]
    readings = {"wrist_1": reading("wrist_1", tcp + [0.00025, 0.00059, 0.00256]),
                "wrist_2": reading("wrist_2", tcp + [0.00060, -0.00004, -0.00224])}
    held, _, lines = swap.measure(GAUGES, readings, tcp, held=True)
    assert held == pytest.approx(tcp)
    assert any("wrist_1:" in line and "+2.56 mm along" in line for line in lines)
    assert any("wrist_2:" in line and "-2.24 mm along" in line for line in lines)
    assert any("positive points from the mount toward the tube end" in line for line in lines)


@pytest.mark.parametrize("fault", ["rig", "unexpected"])
def test_swap_run_closes_cameras_and_finalizes_on_rig_or_unexpected_failure(tmp_path, monkeypatch, capsys, fault):
    """If Rig() fails or an unexpected exception occurs in swap.run, open cameras must be closed and run_log finalized."""
    import json

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import program, station, sweep
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(swap, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id=TOOL), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(swap, "tip_measured", lambda repo, arm: None)
    before = {"wrist_1": ("s1", "f1", tmp_path / "g1.json", GAUGES["wrist_1"]),
              "wrist_2": ("s2", "f2", tmp_path / "g2.json", GAUGES["wrist_2"])}
    monkeypatch.setattr(swap, "gauges_before", lambda repo, arm: before)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(program, "touched_fix", lambda cal, fix, tid: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "place_station", lambda cal, touched: None)
    monkeypatch.setattr(program, "wrist_camera", lambda repo, arm, role="": ("s1", "f1", tmp_path / "g1.json"))
    closed = []
    monkeypatch.setattr(ins, "open_wrist_camera",
                        lambda serial, depth=True: SimpleNamespace(close=lambda s=serial: closed.append(s)))
    rig_closed = []
    if fault == "rig":
        monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    else:
        monkeypatch.setattr(program, "Rig", lambda arm: SimpleNamespace(close=lambda: rig_closed.append(True)))
        monkeypatch.setattr(program, "_latched", lambda cal: True)
        monkeypatch.setattr(swap, "Pass", lambda *a, **k: SimpleNamespace(
            run=lambda: (_ for _ in ()).throw(ValueError("bad frame"))))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, keep_tcp=False)
    if fault == "rig":
        assert swap.run(args) == 1
        assert set(closed) == {"s1", "s2"} and finalized == [(1, "fail")]
        assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False
    else:
        with pytest.raises(ValueError, match="bad frame"):
            swap.run(args)
        assert set(closed) == {"s1", "s2"} and rig_closed == [True] and finalized == [(1, "fail")]


@pytest.mark.parametrize(("fault", "code"), [("startup", 1), ("camera_close", 3), ("measured_camera", 1),
                                           ("measured_retreat", 1), ("measured_rig", 1), ("ok", 0)])
def test_swap_run_finalizes_on_startup_failure_and_closes_all_cameras_if_one_close_raises(tmp_path, monkeypatch, capsys, fault, code):
    """Startup errors after open_run_log must finalize, and a failing camera.close() must not skip later cleanup."""
    import json

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import program, station, sweep
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(swap, "fitted_tool", lambda *a: (SimpleNamespace(tool_id=TOOL), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(swap, "tip_measured", lambda *a: None)
    before = {r: (f"s{i}", f"f{i}", tmp_path / f"g{i}.json", GAUGES[r]) for i, r in enumerate(("wrist_1", "wrist_2"), 1)}
    monkeypatch.setattr(swap, "gauges_before", lambda *a: before)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a: None)
    monkeypatch.setattr(program, "touched_fix", lambda *a: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "place_station", lambda *a: None)
    events = []
    measured = fault.startswith("measured") or fault == "ok"
    if fault == "startup":
        monkeypatch.setattr(program, "wrist_camera", lambda *a: (_ for _ in ()).throw(ValueError("no session camera")))
    else:
        monkeypatch.setattr(program, "wrist_camera", lambda *a: ("s1", "f1", tmp_path / "g1.json"))

        def close_cam(s):
            events.append(s)
            if s == "s1" and fault in ("camera_close", "measured_camera"):
                raise RuntimeError("usb disconnect on close")

        def at_teardown(step):
            events.append(step)
            if fault == f"measured_{step}":
                raise RuntimeError(f"{step} failed")

        monkeypatch.setattr(ins, "open_wrist_camera", lambda serial, depth=True: SimpleNamespace(
            close=lambda: close_cam(serial), k=None, dist=None))
        monkeypatch.setattr(program, "Rig", lambda arm: SimpleNamespace(close=lambda: at_teardown("rig")))
        monkeypatch.setattr(program, "_latched", lambda cal: False)
        monkeypatch.setattr(program, "retreat", lambda *args: at_teardown("retreat"))
        frames = dict.fromkeys(before)
        monkeypatch.setattr(swap, "Pass", lambda *a, **k: SimpleNamespace(
            run=lambda: swap.HOLDS_WANTED if measured else 0, frames=frames, shots=frames))
        monkeypatch.setattr(swap, "read_end", lambda *args: {})
        monkeypatch.setattr(swap, "adoptable", lambda *args: {"lines": ["measured"]})

    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": events.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file), run_started=station.parse_utc(fix.measured_utc),
                           max_age_s=1e12, keep_tcp=False)
    if fault == "startup":
        with pytest.raises(ValueError, match="no session camera"):
            swap.run(args)
        assert events == [(1, "fail")]
        return
    if fault == "ok":
        assert swap.run(args) == 0
    else:
        message = "usb disconnect" if fault in ("camera_close", "measured_camera") else "failed"
        with pytest.raises(RuntimeError, match=message):
            swap.run(args)
    result = (code, "fail" if code else "ok")
    assert set(events[:2]) == {"s1", "s2"}
    assert events[2:] == ["retreat", "rig", result]
    assert (tmp_path / "candidate.json").exists() == (fault == "ok")
    assert ('"ok": true' in capsys.readouterr().out) == (fault == "ok")
