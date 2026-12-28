"""The wrist hand-eye's holds (tatbot_calib.wristcam): which poses over the palette tag it tries and in what
order, what hides the tag from the wrist camera, and how far the run goes past ways the checks refuse. The station
is a live station snapshot where 15 of 30 holds were refused on their way and 6 saw no tag."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from palette_fixtures import observed_record
from tatbot_calib import halo, program, reach, wristcam
from tatbot_description import arm_model

tatbot_motion = pytest.importorskip("tatbot_motion")

# 2026-10-19 in xarm/base_link: the roof tag through the station touch, the overhead camera's post, the e-stop's
# keep-out (40 mm about it); the wrist D405's colour intrinsics; the tag's 46 mm black square.
TAG = np.array([[0.5954, 0.8034, 0.0, 0.2425], [-0.8034, 0.5954, 0.0, 0.3350], [0.0, 0.0, 1.0, 0.0345],
                [0.0, 0.0, 0.0, 1.0]])
POST = reach.overhead_post([0.1012, 0.3944, 0.5771])
ESTOP = np.array([0.2268, 0.2706, 0.0321])
K = np.array([[651.08, 0.0, 650.44], [0.0, 650.32, 358.05], [0.0, 0.0, 1.0]])
MODEL = np.array([[-0.023, 0.023, 0.0], [0.023, 0.023, 0.0], [0.023, -0.023, 0.0], [-0.023, -0.023, 0.0]])


@pytest.fixture(scope="module")
def kin():
    from tatbot_description import robot_description

    return tatbot_motion.Kinematics(robot_description(None, arms=("xarm",)), "xarm")


class Cal:
    """What the hand-eye asks of program.Calibration; rows_check here refuses only the wrist on the post."""
    arm = "xarm"

    def __init__(self, kin):
        self.kin, self.refused = kin, 0
        self.bodies = reach.wrist_bodies(kin, "xarm") if kin is not None else []

    def zones(self):
        return [("palette_estop", ESTOP, 0.040, False)]

    def station_now(self):
        return np.eye(4)

    def rows_check(self, label, rows):
        if reach.wrist_clearance(self.kin, rows[-1], self.bodies, [POST]) < reach.CLEARANCE_M:
            self.refused += 1
            raise RuntimeError(f"{label}: the wrist on the post")


def hand_eye(cal) -> wristcam.HandEye:
    camera = SimpleNamespace(k=K, dist=np.zeros(5), size=(1280, 720))
    return wristcam.HandEye(cal, TAG, camera, None, MODEL, "xarm/realsense1_color_optical_frame")


def looking_at(eye, target) -> np.ndarray:
    """camera <- base for a camera at `eye` whose optical axis meets `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3], base_from_camera[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return np.linalg.inv(base_from_camera)


def test_candidates_stand_clear_of_what_rows_check_refuses_and_see_the_tag_most_varied_first(kin, monkeypatch):
    from tatbot_session import ready

    for name, value in (("HEIGHTS_M", (0.08,)), ("OFFSETS_M", (0.0, 0.05)), ("AZIMUTHS", 4),
                        ("HEADINGS_DEG", (-75, -45, 15, 30)), ("TILTS_DEG", ((0, 0), (15, 90)))):
        monkeypatch.setattr(wristcam, name, value)
    cal = Cal(kin)
    hand = hand_eye(cal)
    found = hand.candidates()
    assert found and cal.refused and np.array_equal(found, hand.candidates())   # the post refused some; same list
    cad = hand.cad_mount()
    tcp_from_mount = np.linalg.inv(kin.fk(np.zeros(7))) @ kin.frame(np.zeros(7), "xarm/tool_mount")
    for pose in found:   # the arm where candidates() stood it
        q = ready.solve_ik_seeded(kin, pose, reach.rest(kin))
        assert reach.wrist_clearance(kin, q, cal.bodies, [POST]) >= reach.CLEARANCE_M
        assert hand.unseen(np.linalg.inv(pose @ tcp_from_mount @ cad), None, None) is None
    headings = {round(math.degrees(math.atan2(p[1, 0], p[0, 0]))) for p in found}
    # The session's D405 rides the hub's +Y camera module: -75 turns joint 7 to its limit to show it the tag, inside
    # the margin, and -45 shows it none here. The post refused a hold at +30: the D405 on the -Y camera module stands in
    # it there, upright over the tag's centre.
    assert headings == {15, 30}
    assert wristcam.spread(found) == list(range(len(found)))


def test_candidates_keep_every_joint_a_working_margin_inside_its_guarded_limits(kin, monkeypatch):
    """The swap's pass of 2026-11-20 took 9 of its 24 holds with joint 7 at its guarded 1.4502 rad, the last of them
    too, and the retreat's lift from there was refused every run: each candidate's joints, IK from rest as the pass
    would reach them, stand HOLD_MARGIN_RAD inside those limits, where without the margin some stand at them. On the
    hub the session's D405 rides the +Y camera module, and at -90 and -45 deg joint 7 stands at its guarded limit to
    show it the tag 25 mm off its centre, clear of the post."""
    from tatbot_session import ready

    for name, value in (("HEIGHTS_M", (0.08,)), ("OFFSETS_M", (0.0, 0.025)), ("AZIMUTHS", 4),
                        ("HEADINGS_DEG", (-90, -45, 0, 30)), ("TILTS_DEG", ((0, 0), (15, 0), (15, 90), (15, 180),
                                                                             (15, 270)))):
        monkeypatch.setattr(wristcam, name, value)

    def rooms(found):
        return [wristcam.limit_room(kin, ready.solve_ik_seeded(kin, pose, reach.rest(kin))) for pose in found]

    kept = hand_eye(Cal(kin)).candidates()
    assert kept and min(rooms(kept)) >= wristcam.HOLD_MARGIN_RAD
    monkeypatch.setattr(wristcam, "HOLD_MARGIN_RAD", 0.0)
    every = hand_eye(Cal(kin)).candidates()
    assert len(every) > len(kept) and min(rooms(every)) < 1e-3


def test_wanted_candidates_are_the_most_varied_views_that_pass_their_checks_and_stop_there(kin, monkeypatch):
    """calib swap's pass asks for a few: the poses that see the tag, most varied first, checked until that many pass;
    each is one the whole grid's candidates hold too."""
    for name, value in (("HEIGHTS_M", (0.08,)), ("OFFSETS_M", (0.0, 0.05)), ("AZIMUTHS", 4),
                        ("HEADINGS_DEG", (-75, -45, 15, 30)), ("TILTS_DEG", ((0, 0), (15, 90)))):
        monkeypatch.setattr(wristcam, name, value)

    class Counted(Cal):
        def rows_check(self, label, rows):
            self.checks = getattr(self, "checks", 0) + 1
            super().rows_check(label, rows)

    whole, wanted = Counted(kin), Counted(kin)
    every, few = hand_eye(whole).candidates(), hand_eye(wanted).candidates(3)
    assert len(few) == 3 and all(any(np.array_equal(pose, other) for other in every) for pose in few)
    assert wanted.checks < whole.checks, "the checks stop once three pass"


def test_spread_takes_the_farthest_next_and_breaks_ties_by_order():
    poses = [halo.tool_pose([x, 0.0, 0.1], 0.0) for x in (0.0, 0.01, 0.02, 0.03)]
    assert wristcam.spread(poses) == [0, 3, 1, 2]
    turned = [halo.tool_pose([0.0, 0.0, 0.1], 0.0), halo.tool_pose([0.015, 0.0, 0.1], 0.0),
              halo.tool_pose([0.0, 0.0, 0.1], 1.0)]   # a radian of turn counts 50 mm, over 15 mm across
    assert wristcam.spread(turned) == [0, 2, 1]
    assert wristcam.spread([]) == []


@pytest.mark.parametrize("has_hand_eye", [True, False])
def test_the_gauge_mount_puts_the_tip_and_axis_where_the_gauge_has_them(has_hand_eye):
    mount = halo.tool_pose([0.03, -0.01, 0.05], 0.4, 0.3, 1.0)
    tip = np.array([0.0005, -0.007, 0.0745])
    gauge = wristcam.gauge_record(mount, tip, "xarm", "x")
    assert np.allclose(wristcam.gauge_mount(gauge, mount, tip), mount)
    if not has_hand_eye:
        del gauge["mount_from_camera"]
    gauge["tip_cam_m"] = (np.asarray(gauge["tip_cam_m"]) * 1.01).tolist()  # a later height correction along its ray
    off = mount @ halo.tool_pose([0.004, 0.006, -0.010], 0.05, 0.05, 0.3)
    back = wristcam.gauge_record(wristcam.gauge_mount(gauge, off, tip), tip, "xarm", "x")
    assert np.allclose(back["tip_cam_m"], gauge["tip_cam_m"]) and np.allclose(back["axis_cam"], gauge["axis_cam"])


def test_a_gauge_derived_from_a_moved_tip_is_the_hand_eyes_gauge_for_that_tip():
    """`calib apply --derive-gauges` moves a gauge's tip through the hand-eye its file records (gauge_derive, on the
    ROS owner): the same file a hand-eye run would have written with the new tip."""
    import sys

    from tatbot_description import repo_root

    sys.path.insert(0, str(repo_root(None) / "scripts" / "lib"))
    import gauge_derive

    mount = halo.tool_pose([0.03, -0.01, 0.05], 0.4, 0.3, 1.0)
    then, now = np.array([0.0005, -0.007, 0.0745]), np.array([0.0024, -0.0066, 0.0762])
    gauge = wristcam.gauge_record(mount, then, "xarm", "a-tool")
    derived = gauge_derive.derive(gauge, gauge_derive.tip_before(gauge, "b-tool", [0.0, 0.0, 0.0], None), now.tolist(),
                                  gauge_derive.hand_eye(gauge, Path("no-runs")), tool_id="b-tool", run="a-sweep",
                                  utc="2026-11-11T00:00:00Z")
    want = wristcam.gauge_record(mount, now, "xarm", "b-tool")
    for key in ("tip_cam_m", "axis_cam", "normal_cam", "tip_mount_m", "mount_from_camera"):
        assert np.allclose(derived[key], want[key], atol=1e-12), key
    # cone_end_cam_m stays anchored on the stationary collet cone (gauge_derive.derive).
    assert np.allclose(derived["cone_end_cam_m"], gauge["cone_end_cam_m"], atol=1e-12), "cone_end_cam_m"
    assert derived["measured_with"] == "b-tool" and derived["derived"][0]["run"] == "a-sweep"


def test_a_gauge_measured_on_another_mount_does_not_plan_the_holds():
    """A camera moved to another mount (the dual-D405 bracket to the hub's camera modules, 2026-12-18) keeps the old
    mount's gauge until wristcam measures it again: a gauge standing OTHER_MOUNT_M or OTHER_MOUNT_DEG off the robot
    model's mount is not used to plan holds, and one within them is."""
    from scipy.spatial.transform import Rotation

    cad = np.eye(4)
    cad[:3, 3] = [0.009, 0.09, -0.034]
    near = cad.copy()
    near[:3, 3] += [0.004, -0.003, 0.002]
    near[:3, :3] = Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
    assert wristcam.on_another_mount({"mount_from_camera": near.tolist()}, cad) is None
    moved = cad.copy()
    moved[:3, 3] = [0.142, -0.033, 0.0]
    why = wristcam.on_another_mount({"mount_from_camera": moved.tolist()}, cad)
    assert why is not None and "another mount" in why
    turned = cad.copy()
    turned[:3, :3] = Rotation.from_euler("x", 20.0, degrees=True).as_matrix()
    assert wristcam.on_another_mount({"mount_from_camera": turned.tolist()}, cad) is not None
    assert wristcam.on_another_mount({"tip_cam_m": [0.0, 0.0, 0.14]}, cad) is None   # no hand-eye recorded: kept

def test_the_tag_is_hidden_by_the_image_edge_a_steep_view_the_pen_and_the_e_stops_cap():
    hand, centre = hand_eye(Cal(None)), TAG[:3, 3]
    over = looking_at(centre + [0.0, 0.0, 0.2], centre)
    assert hand.unseen(over, None, None) is None
    assert hand.unseen(looking_at(centre + [0.18, 0.0, 0.2], centre + [0.18, 0.0, 0.0]), None, None) == \
        "the image's edge"
    slant = math.radians(50)
    assert hand.unseen(looking_at(centre + 0.25 * np.array([math.sin(slant), 0.0, math.cos(slant)]), centre),
                       None, None) == "too steep"
    across = np.linspace([650.0, 358.0], [300.0, 700.0], 21)   # a pen through the tag's image
    assert hand.unseen(over, across, None) == "the pen"
    assert hand.unseen(over, across - [500.0, -300.0], None) is None
    assert hand.unseen(over, None, centre + [0.05, 0.0, 0.0]) == "the e-stop's cap"   # its image on the border
    assert hand.unseen(over, None, centre + [0.12, 0.0, 0.0]) is None


@pytest.mark.parametrize("sees", [True, False])
def test_a_refused_way_costs_a_check_not_a_hold_and_the_run_stops_after_tries(monkeypatch, sees):
    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    monkeypatch.setattr(reach, "_turn", lambda kin, pose, q: 0.0)   # the holds in the pool's order
    sent = []
    rig = SimpleNamespace(goal=lambda pose, move: sent.append(pose), spin=lambda s: None, joints=lambda: np.zeros(7))

    def go_to(label, pose):   # every other way refused
        if int(label[4:]) % 2:
            raise RuntimeError(f"{label}: refused")
        rig.goal(pose, move=True)

    cal = SimpleNamespace(kin=SimpleNamespace(revolute=arm_model.load("ufactory-xarm7").arm_index), arm="xarm", rig=rig,
                          go_to=go_to, say=lambda text: None,
                          log=lambda name, row: None)
    hand = hand_eye(cal)
    hand.candidates = lambda wanted: [halo.tool_pose([0.2, 0.3, 0.1 + 1e-3 * i], 0.0) for i in range(500)]
    hand.grab = lambda label, q: {"label": label, "q": [0.0] * 7, "frames": 5, "camera_from_tag": np.eye(4)} \
        if sees else None
    holds = hand.run()
    if sees:
        assert len(holds) == wristcam.HOLDS_WANTED and len(sent) == wristcam.HOLDS_WANTED
    else:
        assert holds == [] and len(sent) == wristcam.TRIES // 2


def test_the_fit_solves_the_tag_with_the_camera_where_the_touch_put_it_off():
    """The xArm rig's tag stood 2-3 mm and 1.2 deg from where the touch and the overhead's yaw put it (2026-11-09):
    holds seen through a true mount and tag, upright and tilted 10-15 deg as the run holds, fit both from that wrong
    tag and a mount 5 mm off."""
    import cv2
    from scipy.spatial.transform import Rotation

    k, dist = np.array([[651.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]]), np.zeros(5)
    model = np.array([[-0.023, 0.023, 0.0], [0.023, 0.023, 0.0], [0.023, -0.023, 0.0], [-0.023, -0.023, 0.0]])
    mount = wristcam._pose(Rotation.from_euler("xyz", [170.0, 5.0, 30.0], degrees=True).as_matrix(),
                           [0.06, -0.02, 0.03])
    tag = wristcam._pose(Rotation.from_euler("z", 20.0, degrees=True).as_matrix(), [0.33, 0.28, 0.0])
    touched = wristcam._pose(Rotation.from_euler("z", 21.2, degrees=True).as_matrix(), [0.332, 0.282, 0.002])
    holds = []
    for tilt, heading in ((0, 0), (15, 0), (15, 90), (15, 180), (15, 270), (0, 60), (10, 135), (10, 315)):
        turn = Rotation.from_euler("zx", [heading, tilt], degrees=True).as_matrix()
        camera = wristcam._pose(turn @ Rotation.from_euler("x", 180.0, degrees=True).as_matrix(),
                                tag[:3, 3] + turn @ [0.0, 0.0, 0.22])
        base_from_mount = camera @ np.linalg.inv(mount)
        pts = (np.linalg.inv(camera) @ tag @ np.c_[model, np.ones(4)].T).T[:, :3]
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), k, dist)
        holds.append({"label": f"hold{len(holds)}", "base_from_mount": base_from_mount,
                      "pixels": uv.reshape(-1, 2).tolist()})
    seed = mount @ wristcam._pose(np.eye(3), [0.003, -0.002, 0.004])
    fitted, median_px, per_hold, solved = wristcam.fit_mount(holds, touched, model, k, dist, seed)
    assert np.linalg.norm(fitted[:3, 3] - mount[:3, 3]) < 1e-5 and np.linalg.norm(solved[:3, 3] - tag[:3, 3]) < 1e-5
    assert median_px < 0.01 and per_hold.max() < 0.01


def test_a_sticker_turned_on_its_seat_reads_as_its_turn_and_shift():
    """The station fix reads the palette's yaw from the palette tag, so a sticker turned e on its seat turns the touch's
    palette e about the ball: the measured tag then stands turned -e about the ball from the touch's (2026-11-09:
    1.29 deg, 3.6 mm aside). The seat gives back the turn and the shift."""
    from scipy.spatial.transform import Rotation

    turn, shift = math.radians(1.29), np.array([0.00064, -0.00062])
    palette = wristcam._pose(Rotation.from_euler("z", -6.5, degrees=True).as_matrix(), [0.329, 0.280, -0.042])
    ball_p = np.array([0.0, 0.0, 0.0556])
    cad_tag = wristcam._pose(np.eye(3), [0.1145, -0.1115, -0.007])
    true_tag = cad_tag.copy()
    true_tag[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
    true_tag[:2, 3] += shift
    ball = (palette @ np.append(ball_p, 1.0))[:3]
    about_ball = np.eye(4)
    about_ball[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
    about_ball[:3, 3] = ball - about_ball[:3, :3] @ ball
    touched = about_ball @ palette    # the fix's yaw off by the sticker's turn, anchored at the touched ball
    seat = wristcam.tag_seat(touched, ball, touched @ cad_tag, palette @ true_tag)
    assert seat["turn_deg"] == pytest.approx(1.29, abs=0.01)
    assert seat["shift_mm"] == pytest.approx([0.64, -0.62], abs=0.05) and abs(seat["rise_mm"]) < 1e-6
    assert seat["against"]["xyz_m"] == pytest.approx(cad_tag[:3, 3]) and seat["against"]["yaw_deg"] == pytest.approx(0.0)


def test_wristcam_run_closes_camera_and_finalizes_when_rig_fails(tmp_path, monkeypatch, capsys):
    """If Rig() fails after open_wrist_camera() succeeded, wristcam.run must still close the camera and finalize."""
    import json
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import station, sweep
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(wristcam, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    equipped = []
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion, inflate=False: equipped.append(inflate))
    monkeypatch.setattr(program, "touched_fix", lambda cal, fix, tid: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "place_station", lambda cal, touched: None)
    monkeypatch.setattr(program, "wrist_camera", lambda repo, arm, cam: ("123", "frame", tmp_path / "missing-gauge.json"))
    closed = []
    monkeypatch.setattr(ins, "open_wrist_camera", lambda serial, depth=True: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, camera="", adopt=False)
    assert wristcam.run(args) == 1
    assert equipped == [True]   # its ways keep each keep-out's safety margin as well
    assert closed == [True] and finalized == [(1, "fail")]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False


def test_wristcam_run_finalizes_run_log_when_camera_lookup_fails(tmp_path, monkeypatch):
    """If program.wrist_camera fails after open_run_log, wristcam.run must still finalize the run log."""
    import json
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import station, sweep

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(wristcam, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a, **k: None)
    monkeypatch.setattr(program, "touched_fix", lambda *a: fix.posed(np.eye(4), fix.ball))
    monkeypatch.setattr(program, "place_station", lambda *a: None)
    monkeypatch.setattr(program, "wrist_camera", lambda *a: (_ for _ in ()).throw(ValueError("no wrist camera")))
    finalized = []
    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file), run_started=station.parse_utc(fix.measured_utc),
                           max_age_s=1e12, camera="bogus", adopt=False)
    with pytest.raises(ValueError, match="no wrist camera"):
        wristcam.run(args)
    assert finalized == [(1, "fail")]


def test_hand_eye_grab_flushes_queued_frames_before_reading_a_hold(tmp_path):
    """HandEye keeps the wrist camera open across holds, so grab() must pass fresh=True to drain stale transit frames."""
    import cv2
    from pen_frames import queued_wrist_camera

    cam = queued_wrist_camera(
        (np.full((8, 8, 3), 10, np.uint8), np.full((8, 8), 100, np.uint16)),
        (np.full((8, 8, 3), 200, np.uint8), np.full((8, 8), 2000, np.uint16)),
        wristcam.FRAMES,
    )
    cam.k, cam.dist, cam.size = K, np.zeros(5), (1280, 720)
    settled_px = cv2.projectPoints(MODEL, np.zeros(3), np.array([0.0, 0.0, 0.25]), K, np.zeros(5))[0].reshape(4, 2)
    stale_px = settled_px + 25.0
    detector = SimpleNamespace(detect=lambda cam_name, img, ts: [
        SimpleNamespace(tag_id=0, corners_px=stale_px if int(img[0, 0, 0]) < 100 else settled_px)])
    cal = SimpleNamespace(arm="xarm", run=SimpleNamespace(dir=tmp_path),
                          kin=SimpleNamespace(frame=lambda q, name: np.eye(4)))
    hand = wristcam.HandEye(cal, TAG, cam, detector, MODEL, "xarm/realsense1_color_optical_frame", tag_ids=(0,))
    row = hand.grab("hold00", np.zeros(7))
    assert row is not None
    assert int(hand.frames[0][0, 0, 0]) == 200 and int(hand.shots[0][0][0, 0]) == 2000
    assert np.allclose(row["pixels"], settled_px)


def test_a_wide_ends_gauge_keeps_its_ring_and_body_radii_and_a_pens_keeps_none():
    """The wand's gauge finds its wall by its ring's radius and keeps its body out of the skin; pinned to the end its
    frames showed, its mount had moved 12.8 mm onto the ring's near side (2026-11-27)."""
    wand = SimpleNamespace(hole_takes_ball=True, wall_radius_m=0.009, widest_m=lambda up_to: 0.027)
    assert wristcam.wide_end(wand) == {"end_radius_m": 0.009, "body_radius_m": 0.027}
    assert wristcam.wide_end(SimpleNamespace(hole_takes_ball=False)) == {}
    record = wristcam.gauge_record(np.eye(4), [0.006, -0.004, 0.137], "xarm", "a-wand", wristcam.wide_end(wand))
    assert record["end_radius_m"] == 0.009 and record["body_radius_m"] == 0.027
    assert "end_radius_m" not in wristcam.gauge_record(np.eye(4), [0.0, 0.0, 0.07], "xarm", "a-pen")


def _wristcam_flags(reference, mount_only, rig_only, tmp_path, fix, monkeypatch):
    if reference:
        from tatbot_session import gauge

        monkeypatch.setattr(gauge, "CALIB", tmp_path)
        fix.measured_utc = "2026-01-01T00:00:00Z"
        fix.detail.update(registration_sha256="reg", palette_identity="small")
        monkeypatch.setattr(wristcam.convex_reference.time, "time", lambda: wristcam.station.parse_utc(fix.measured_utc))
        flag = ["--ball-reference"]
    else:
        flag = ["--mount-only"] if mount_only else ["--rig-only"] if rig_only else []
    return flag


@pytest.mark.parametrize(("apart", "depth", "kind", "reason"), [
    (0.5, None, "pen", "depth"),
    (6.1, 0.1553, "pen", "6.1 px"),
    (None, 0.1553, "pen", "halves"),
    (0.5, 0.1553, "pen", ""),
    (1.5, 0.1553, "pen", ""),
    (None, None, "ring", ""),
    (None, None, "lens", ""),
    (None, None, "optical-lens", ""),
    (None, None, "ball-reference", ""),
    (0.5, 0.1553, "marker", ""),
])
def test_wristcam_adopt_preserves_or_replaces_installed_gauge(tmp_path, monkeypatch, capsys, apart, depth, kind, reason):
    import json

    from tatbot_calib import sweep
    from tatbot_session import inspect as ins

    path = tmp_path / "installed.json"
    path.write_text("{}\n")
    tip = np.array([0.0, 0.0, 0.15144])
    reference = kind == "ball-reference"
    mount_only = reference or kind == "optical-lens"
    kind = "lens" if mount_only else kind
    rig_only = kind in ("lens", "marker")
    tool = halo.Halo(0.009, 0.006 if kind == "ring" else 0.0003, 0.001, 0.002)
    if kind == "lens":
        tool = wristcam.convex_lens.ConvexLens(.045, .038, .014, .025, .015)
    fix = wristcam.station.StationFix("xarm", np.eye(4), np.zeros(3), "now", "overhead_tag")
    touched = SimpleNamespace(base_from_palette=np.eye(4), ball=np.array([0.0, 0.0, 0.05]))
    monkeypatch.setattr(wristcam, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="tool", kind=kind), tool))
    monkeypatch.setattr(program, "opening_fix", lambda args, hover=False: fix)
    monkeypatch.setattr(program, "open_run_log", lambda *a: SimpleNamespace(dir=tmp_path))
    monkeypatch.setattr(program, "Calibration", lambda *a: SimpleNamespace(run=a[1], repo=a[2], arm=a[3],
                                                                        tip0=tip, kin=None, say=print,
                                                                        world_parts=lambda: [object()]))
    monkeypatch.setattr(sweep, "equip", lambda *a, **k: None)

    def touch(*a):
        assert kind != "marker" and not mount_only
        return touched

    monkeypatch.setattr(program, "touched_fix", touch)
    monkeypatch.setattr(program, "place_station", lambda *a: None)
    monkeypatch.setattr(program, "wrist_camera", lambda *a: ("serial", "", path))
    monkeypatch.setattr(ins, "open_wrist_camera", lambda *a, **kw: SimpleNamespace(k=K, dist=np.zeros(5), depth_metadata={}))
    monkeypatch.setattr(program, "Rig", lambda *a: None)
    monkeypatch.setattr(program, "close_run", lambda *a: None)
    holds = [{"base_from_mount": np.eye(4), "pixels": np.zeros((4, 2))} for _ in range(wristcam.MIN_HOLDS)]
    holds[0]["base_from_mount"][:3, :3] = halo.axis_rotation(np.array([1., 0., 0.]), 0.2)
    def tour(self, opening=None):
        if reference:
            assert opening is not None and self.cal.ball_reference
            self.cal.reference_schedule = [[0, 100, 12]]
        return holds

    monkeypatch.setattr(wristcam.HandEye, "run", tour)
    monkeypatch.setattr(wristcam.HandEye, "cad_mount", lambda self: np.eye(4))
    monkeypatch.setattr(wristcam, "solve", lambda holds, *a: (holds, {
        "base_from_tag": TAG.tolist(), "mount_from_camera": np.eye(4).tolist(), "tip_spread_m": 0.00052,
        "median_px": 0.45, "held_out_rms_px": 0.55}, []))
    end = np.array([680., 355.])
    halves = [end, None if apart is None else end + [apart, 0.]]
    monkeypatch.setattr(wristcam.seen, "read", lambda *a: (end, halves))
    monkeypatch.setattr(wristcam.seen, "depth", lambda *a: depth)

    args = ["--station", "station.json", "--run-started", "0", "--camera", "wrist_2", "--adopt"]
    flag = _wristcam_flags(reference, mount_only, rig_only, tmp_path, fix, monkeypatch)
    code = wristcam.main(args + flag)

    assert code == (3 if reason else 0)
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["final_alignment"]["held_out_rms_px"] == 0.55
    if reference:
        assert "hand_eye" not in candidate and "gauge" not in candidate
        assert path.read_text() == "{}\n" and not wristcam.hand_eye_path(path).exists()
        row = json.loads((tmp_path / "optical-ball-xarm-wrist_2.json").read_text())
        assert row == candidate["reference"] and row["measured_with"] == "tool"
        assert row["optical_ball"]["serial"] == "serial" and "mount_from_camera" not in row
        return
    saved = candidate["hand_eye" if kind == "lens" else "gauge"]
    assert saved["independent_hand_eye"] and saved["serial"] == "serial"
    assert np.array_equal(saved["mount_from_camera"], np.eye(4))
    if depth and kind in ("marker", "pen") and not reason:
        assert saved["tip_cam_m"] == pytest.approx(wristcam.seen.point(end, K, np.zeros(5), depth))
        assert candidate["final_alignment"]["tip_residual_px"] > 0
    if rig_only:
        assert json.loads((tmp_path / "optics.json").read_text())["role"] == "wrist_2"
        assert ("tag_seat" in candidate) == (kind == "lens" and not mount_only)
        assert (candidate["rig_check"]["touch_minus_overhead_m"] is None) == (kind == "marker" or mount_only)
    _check_install(path, candidate, kind, reason, capsys, depth, end)


def _check_install(path, candidate, kind, reason, capsys, depth, end):
    import json

    tmp_path = path.parent
    if kind == "lens":
        assert path.read_text() == "{}\n"
        assert json.loads(wristcam.hand_eye_path(path).read_text()) == candidate["hand_eye"]
        assert "tip_seen_depth_m" not in candidate
    elif reason:
        assert path.read_text() == "{}\n"
        assert not list(tmp_path.glob("installed.json.replaced-*"))
        for output in (capsys.readouterr().out, (tmp_path / "report.md").read_text()):
            assert reason in output and "refused" in output and "opaque" in output
    else:
        assert json.loads(path.read_text()) == candidate["gauge"]
        gauge = candidate["gauge"]
        if kind == "marker":
            assert gauge["optical_ball"]["serial"] == "serial"
            assert gauge["optical_ball"]["role"] == "wrist_2"
            assert len(gauge["optical_ball"]["pixels"]) == wristcam.MIN_HOLDS
        if kind == "ring":
            assert np.array_equal(gauge["mount_from_camera"], np.eye(4))
        else:
            assert gauge["tip_cam_m"][2] == pytest.approx(depth)
            assert gauge["depth_seen_m"] == depth
            assert wristcam.seen.image([gauge["tip_cam_m"]], K, np.zeros(5))[0] == pytest.approx(end)


def test_rig_comparison_keeps_optical_and_station_references_separate():
    fix = SimpleNamespace(base_from_palette=np.eye(4), ball=np.zeros(3), measured_utc="now",
                          detail={"registration_sha256": "camera"})
    measured = TAG.copy()
    measured[:3, 3] += [0.003, 0.004, 0]
    check = wristcam.rig_comparison(fix, fix, TAG, measured)
    assert check["distance_m"] == pytest.approx(.005)
    assert check["touch_minus_overhead_m"] is None
    touched = SimpleNamespace(ball=np.array([.001, 0, .002]))
    assert wristcam.rig_comparison(fix, touched, TAG, measured)["touch_minus_overhead_m"] == [.001, 0, .002]


def test_unchanged_inclination_cannot_measure_mount_and_tag_height():
    holds = [{"base_from_mount": np.eye(4)}] * wristcam.MIN_HOLDS
    with pytest.raises(RuntimeError, match="inclination"):
        wristcam._rig_fit_check(holds, {}, None)


def test_lens_mount_does_not_replace_or_inherit_pen_depth(tmp_path):
    import json

    path = tmp_path / "wrist-gauge.json"
    path.write_text('{"measured_with":"pen"}')
    cal = SimpleNamespace(run=SimpleNamespace(dir=tmp_path), say=lambda *a: None)
    record = {"mount_only": True, "measured_with": "lens", "mount_from_camera": np.eye(4).tolist()}
    assert wristcam._finish(cal, path, {"tip_spread_m": 0.0002}, record, [], True) == 0
    assert json.loads(path.read_text()) == {"measured_with": "pen"}
    assert json.loads(wristcam.hand_eye_path(path).read_text()) == record
    assert np.array_equal(wristcam.gauge_mount(record, None, [1, 2, 3]), np.eye(4))
    assert "gauge" not in json.loads((tmp_path / "candidate.json").read_text())

def test_full_turn_reaches_views_outside_the_old_sector(kin, monkeypatch):
    assert sorted(h % 360 for h in wristcam.HEADINGS_DEG) == list(range(0, 360, 15))
    monkeypatch.setattr(wristcam, "HEIGHTS_M", (0.08,))
    monkeypatch.setattr(wristcam, "OFFSETS_M", (0.0, 0.05))
    hand = hand_eye(Cal(kin))
    # Simulate a setup where only the other side of the palette is clear.
    checked = []
    def available(pose):
        heading = math.degrees(math.atan2(pose[1, 0], pose[0, 0]))
        checked.append(heading)
        return 60 < heading < 135
    monkeypatch.setattr(hand, "holds_at", available)
    poses = hand.candidates(wanted=3)
    assert len(poses) == 3
    assert sum(60 < h < 135 for h in checked) == 3
    assert all(60 < math.degrees(math.atan2(p[1, 0], p[0, 0])) < 135 for p in poses)


def test_final_projection_scores_use_camera_record_not_tip_observation():
    hand = hand_eye(Cal(None))
    tag = np.eye(4)
    tag[2, 3] = .2
    pixels = wristcam.seen.image(MODEL + tag[:3, 3], K, np.zeros(5))
    hold = {"pixels": pixels, "base_from_mount": np.eye(4)}
    other = dict(hold, pixels=pixels + 2.)
    tip = [0., 0., .15]
    record = wristcam.gauge_record(np.eye(4), tip, "xarm", "pen", observed_tip=[.002, 0., .151])
    record["independent_hand_eye"] = True
    result = {"base_from_tag": tag, "held_out_rms_px": .7, "tip_seen_depth_m": .151, "tip_seen_px": [1, 2], "tip_fit_px": [4, 6]}
    wristcam.final_alignment([hold, other], [hold], hand, result, record, [])
    check = result["final_alignment"]
    assert check["tip_residual_px"] == 5.
    assert check["tip_minus_tcp_mount_m"] == pytest.approx([.002, 0., .001])
    assert check["retained_rms_px"] == pytest.approx(0., abs=1e-8)
    assert check["all_rms_px"] == pytest.approx(np.sqrt(2.))
    assert np.array_equal(wristcam.gauge_mount(record, None, tip), np.eye(4))


def test_mount_only_skips_blocked_views_and_stops_on_trip(monkeypatch):
    from tatbot_calib import approach_plan

    rig = SimpleNamespace(joints=lambda: np.zeros(7), safety=SimpleNamespace(machine_off=True))
    hand = object.__new__(wristcam.HandEye)
    hand.cal = SimpleNamespace(rig=rig, say=lambda line: None)
    monkeypatch.setattr(wristcam.reach, "rest", lambda kin: np.zeros(7))
    hand.cal.kin = None
    monkeypatch.setattr(wristcam.station, "require_fresh", lambda *a: 0.)

    def blocked(*args):
        raise RuntimeError("blocked landing")

    monkeypatch.setattr(approach_plan, "checked", blocked)
    assert not hand._move("test", np.eye(4), (None, 0.))
    monkeypatch.setattr(approach_plan, "checked", lambda *a: np.zeros(7))
    rig.goal = lambda pose, view: {"tripped": view}
    with pytest.raises(RuntimeError, match="probe trip"):
        hand._move("test", np.eye(4), (None, 0.))
