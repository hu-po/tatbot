"""Fit the xArm tool tip from synthetic sweep stills and test detection on recorded palette-camera crops."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from palette_fixtures import observed_record
from tatbot_calib import halo, reach, station, sweep
from tatbot_description import repo_root, robot_description
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import Kinematics
from tatbot_session import ready
from test_program import datasheet_halo

DATA = Path(__file__).parent / "data"
PALETTE = rpy_matrix([0.17439, 0.36087, 0.03475], [0.0, 0.0, math.atan2(0.883072, -0.469238)])   # the fix
TIP0 = np.array([0.00002, -0.002674, 0.074495])   # synthetic nominal tip in the xArm tool mount
TURNS = sweep.ON_AXIS_TURNS_DEG


@pytest.fixture(autouse=True)
def v9_camera(monkeypatch):
    """These recorded-camera cases are merged palette v9's probe-ball camera, whichever palette is fitted."""
    from palette_fixtures import V9

    nominal_camera = sweep.nominal_camera
    monkeypatch.setattr(sweep, "nominal_camera", lambda pose, _: nominal_camera(pose, V9))


@pytest.fixture(scope="module")
def kin():
    """The xArm with the same nominal tip in each test regardless of the fitted tool."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(robot_description(None, arms=("xarm",)))
    for joint in root.iter("joint"):
        if joint.get("name") == "xarm/tcp_joint":
            joint.find("origin").set("xyz", " ".join(f"{v:.9f}" for v in TIP0))
    return Kinematics(ET.tostring(root, encoding="unicode"), "xarm")


def test_the_turns_keep_a_pen_off_the_joints_axis_in_view_and_span_the_window_of_one_on_it(kin):
    assert sweep.turn_set(kin, TIP0) == TURNS == tuple(range(-60, 61, 12))
    assert sweep.turn_set(kin, [0.0005, 0.0, 0.073]) == TURNS
    assert sweep.turn_set(kin, [0.015, 0.0, 0.073]) == sweep.TURNS_DEG == tuple(range(-30, 31, 6))


def _joints(kin, yaw_deg: float = 30.0, tilts: bool = False) -> np.ndarray:
    """The run's holds as joints: the park, its four shifts, the turns, and with `tilts` the tilts about the tip."""
    ball = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3]
    park = halo.tool_pose(ball + [0.0, 0.0, halo.BALL_RADIUS_M + sweep.PARK_OVER_M], math.radians(yaw_deg))
    q = ready.solve_ik_seeded(kin, park, reach.rest(kin))
    rows = [q]
    for step in (PALETTE[:3, 1], -PALETTE[:3, 1], [0.0, 0.0, 1.0], -PALETTE[:3, 0]):
        pose = park.copy()
        pose[:3, 3] += sweep.SHIFT_M * np.asarray(step)
        rows.append(ready.solve_ik_seeded(kin, pose, q))
    rows += [sweep.turn_tool(kin.arm_model, q, deg) for deg in TURNS]
    if tilts:
        tilting = SimpleNamespace(fix=SimpleNamespace(base_from_palette=PALETTE))
        rows += [ready.solve_ik_seeded(kin, sweep.Sweep.tilted(tilting, park, deg), q) for deg in sweep.TILTS_DEG]
    return np.array(rows)


def _stills(kin, true_tip, seed=0, tilts=False):
    """(mounts, detected tips, the nominal camera, the true one): each hold's tip through a camera 1.1 deg and a few
    mm off the nominal one, its focal length 5 % longer and its centre 30 px off, with 0.7 px of detection noise."""
    nominal = sweep.nominal_camera(PALETTE, repo_root(None) / "urdf" / "merged_palette_v9.urdf")
    truth = nominal.moved([0.012, -0.008, 0.012, 0.002, -0.001, 0.004])
    truth = sweep.Camera(truth.R, truth.T, nominal.f * 1.05, nominal.c + [30.0, -20.0])
    mounts = np.array([kin.frame(q, "xarm/tool_mount") for q in _joints(kin, tilts=tilts)])
    uv = truth.project(mounts[:, :3, :3] @ true_tip + mounts[:, :3, 3])
    return mounts, uv + np.random.default_rng(seed).normal(0.0, 0.7, uv.shape), nominal, truth


def test_the_fit_finds_the_tip_across_its_axis_to_a_tenth_of_a_millimetre(kin):
    true_tip = TIP0 + [0.0004, -0.0007, 0.0]
    mounts, uv, nominal, _ = _stills(kin, true_tip)
    tip, camera, miss, sigma = sweep.fit(mounts, uv, TIP0, nominal)
    assert np.linalg.norm(tip[:2] - true_tip[:2]) < 1e-4
    assert tip[2] == TIP0[2]
    assert np.sqrt(np.mean(miss ** 2)) < 1.5 and np.all(sigma < 1e-4)


def test_the_fit_leaves_a_nominal_tip_that_fk_puts_a_hair_off_the_mounts_axis(kin):
    """2026-11-27: the wand's nominal tip came through FK as (-2.8e-17, 8.2e-18) m across, and the fit returned it
    with the stills missing by 11 mm, where a start 1 um aside found the tip 12 mm off the axis."""
    start = np.array([-2.8e-17, 8.2e-18, TIP0[2]])
    true_tip = start + [0.0082, -0.0087, 0.0]
    mounts, uv, nominal, _ = _stills(kin, true_tip)
    tip, _, miss, _ = sweep.fit(mounts, uv, start, nominal)
    assert np.linalg.norm(tip[:2] - true_tip[:2]) < 2e-4 and np.sqrt(np.mean(miss ** 2)) < 1.5


def test_the_tilts_measure_the_tips_length(kin):
    true_tip = TIP0 + [0.0004, -0.0007, -0.0126]
    mounts, uv, nominal, _ = _stills(kin, true_tip)
    held, *_ = sweep.fit(mounts, uv, TIP0, nominal)
    assert held[2] == TIP0[2] and abs(held[2] - true_tip[2]) > 0.010
    assert np.linalg.norm(held[:2] - true_tip[:2]) < 1e-4
    mounts, uv, nominal, _ = _stills(kin, true_tip, tilts=True)
    tip, _, miss, sigma = sweep.fit(mounts, uv, TIP0, nominal, length=True)
    assert np.linalg.norm(tip - true_tip) < 2e-4, (tip - true_tip) * 1000
    assert len(sigma) == 3 and sigma[2] < 2e-4 and np.sqrt(np.mean(miss ** 2)) < 1.5


RING = 0.009   # the removal wand's chrome ring about its tip


def test_a_wide_end_shows_its_axis_across_and_its_rims_far_side_from_under_it(kin):
    """2026-11-27: the palette camera looked up into the wand's ring 20 mm over the ball, and its 6 mm step moved the
    silhouette's end 342 px, the scale of a point 131 mm away: the ring's far side, 9 mm past its axis."""
    nominal = sweep.nominal_camera(PALETTE, repo_root(None) / "urdf" / "merged_palette_v9.urdf")
    mounts = np.array([kin.frame(q, "xarm/tool_mount") for q in _joints(kin)])
    high = mounts[:1].copy()
    high[0, 2, 3] += 0.020                       # the lens stands near the ball's height: now it looks up at the end
    tip_px, tip_m = sweep.seen_end(nominal, high, TIP0)
    assert np.allclose(tip_px, nominal.project(tip_m)) and np.allclose(tip_m[0], high[0, :3, :3] @ TIP0 + high[0, :3, 3])
    px, point = sweep.seen_end(nominal, high, TIP0, RING)
    down = tip_px[0] - nominal.project(tip_m - 0.005 * high[:, :3, 2])[0]
    off = px[0] - tip_px[0]
    assert abs(off @ [down[1], -down[0]]) < 1e-6 * np.linalg.norm(down)   # its axis across
    assert off @ down > 0.0                                                 # lower in the still than its middle
    assert np.isclose(np.linalg.norm(point[0] - tip_m[0]), RING)
    assert np.isclose(nominal.depth(point[0]) - nominal.depth(tip_m[0]), RING, atol=2e-4)   # the far side
    assert np.isclose(point[0, 2], tip_m[0, 2], atol=1e-5)                 # in the end plane of an upright tool
    low = mounts[:1].copy()
    low[0, 2, 3] -= 0.030                        # from over the end plane the near side hides the far one
    _, point = sweep.seen_end(nominal, low, TIP0, RING)
    assert np.isclose(nominal.depth(point[0]) - nominal.depth(low[0, :3, :3] @ TIP0 + low[0, :3, 3]), -RING, atol=2e-4)


def test_the_fit_finds_a_wide_ends_tip_and_length_from_its_silhouette(kin):
    true_tip = TIP0 + [0.0021, -0.0013, -0.0068]
    mounts, _, nominal, truth = _stills(kin, true_tip, tilts=True)
    uv = sweep.seen_end(truth, mounts, true_tip, RING)[0] + np.random.default_rng(1).normal(0.0, 0.7, (len(mounts), 2))
    tip, _, miss, _ = sweep.fit(mounts, uv, TIP0, nominal, length=True, rim_m=RING)
    assert np.linalg.norm(tip - true_tip) < 3e-4, (tip - true_tip) * 1000
    assert np.sqrt(np.mean(miss ** 2)) < 1.5
    as_a_point, *_ = sweep.fit(mounts, uv, TIP0, nominal, length=True)   # read as a tip, the ring's far side is in it
    assert np.linalg.norm(as_a_point - true_tip) > np.linalg.norm(tip - true_tip)


def _ring_still(end_xy, half_px: int, sag_px: int, backdrop: np.ndarray) -> np.ndarray:
    """A still with a mirror ring's end: a band `half_px` to each side whose end bows `sag_px` down in its middle,
    its face patchy as polished metal showing the room."""
    image = backdrop.copy()
    x, y = (int(v) for v in end_xy)
    rng = np.random.default_rng(3)
    for dx in range(-half_px, half_px + 1):
        bottom = y - sag_px + round(sag_px * math.sqrt(max(0.0, 1.0 - (dx / half_px) ** 2)))
        image[:bottom, x + dx] = 40 + 30 * ((dx // 40) % 3)
    image[y - 700:y - 200, x - 60:x + 60] = backdrop[y - 700:y - 200, x - 60:x + 60]   # the room, in the metal
    return np.clip(image.astype(float) + rng.normal(0.0, 2.0, image.shape), 0, 255).astype(np.uint8)


def test_a_wide_ends_silhouette_is_found_by_its_end_row_and_the_middle_of_its_sides():
    """In focus and changed against the lifted still. On 2026-11-27 a person moving behind the station joined the
    ring's change (three turns unread), and a tripod's blurred edge joined what was in focus, 2.5 mm under its end."""
    px = 60000.0
    backdrop = np.full((2600, 3000, 3), 170, np.uint8)
    backdrop[:, 1500:] = (150, 120, 90)
    backdrop = cv2.GaussianBlur(backdrop, (0, 0), 40.0)       # the room: never sharp
    end, down = np.array([1420.0, 1500.0]), np.array([0.0, 1.0])
    still = _ring_still(end, round(RING * px), 60, backdrop)
    for near in (end + [150.0, 240.0], end + [-200.0, -300.0]):   # the prediction 2.5-5 mm off either way
        found = sweep.find_end_wide(still, backdrop, near, down, px, RING)
        assert found is not None and abs(found[0] - end[0]) < 4.0, (near, found)
        assert abs(found[1] - end[1]) < 0.00025 * px, (near, found)
    assert sweep.find_end_wide(backdrop, backdrop, end, down, px, RING) is None                         # no tool
    far = end + [RING * px + sweep.MOVED_WINDOW_M[2] * px + 80.0, 0.0]
    assert sweep.find_end_wide(still, backdrop, far, down, px, RING) is None                            # a side cut off
    person = backdrop.copy()
    person[:, :1300] = cv2.GaussianBlur(np.full((2600, 1300, 3), 60, np.uint8), (0, 0), 40.0)   # moved since the lifted still
    moved = sweep.find_end_wide(_ring_still(end, round(RING * px), 60, person), backdrop, end, down, px, RING)
    assert moved is not None and np.linalg.norm(moved - found) < 6.0
    tripod = backdrop.copy()
    tripod[1560:1600, 900:1900] = 20                              # an edge just under the end, there in both stills
    behind = sweep.find_end_wide(_ring_still(end, round(RING * px), 60, tripod), tripod, end, down, px, RING)
    assert behind is not None and np.linalg.norm(behind - found) < 6.0


def test_a_ball_under_a_wide_end_stands_its_drop_off_it():
    """2026-11-27: the wand's park 6 mm over the ball was refused as 3 mm inside its 9 mm ring."""
    def gap(radius_m, ball):
        run = SimpleNamespace(cal=SimpleNamespace(ball=np.asarray(ball, float),
                                                  halo=SimpleNamespace(radius_at=lambda h: radius_m)))
        return sweep.Sweep.ball_gap(run, halo.tool_pose(np.array([0.3, 0.1, 0.08]), 0.0))

    under = [0.3, 0.1, 0.08 - sweep.PARK_OVER_M - halo.BALL_RADIUS_M]
    assert np.isclose(gap(RING, under), sweep.PARK_OVER_M) and np.isclose(gap(0.001, under), sweep.PARK_OVER_M)
    assert np.isclose(gap(RING, [0.3 + RING + 0.004, 0.1, 0.085]), 0.003)   # beside its wall, 5 mm up it
    assert gap(RING, [0.3 + 0.004, 0.1, 0.08]) < 0.0                        # its end plane through the ball


def test_a_runs_stills_make_a_candidate_calib_apply_adopts(kin, tmp_path):
    """The run's records (the park, four shifts, the turns) through Sweep.write: the tip, each turn left out, and the
    tip's height over the ball's top from the park's still, into a candidate the adoption takes."""
    import sys

    true_tip = TIP0 + [0.0004, -0.0007, 0.0]
    mounts, uv, _, truth = _stills(kin, true_tip)
    joints = _joints(kin)
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-02T20:00:00Z",
                             "overhead_tag")
    cal = SimpleNamespace(kin=kin, repo=repo_root(None), tip0=TIP0, arm="xarm", run=SimpleNamespace(dir=tmp_path),
                          halo=datasheet_halo("lutin-3rl-bugpin"))
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin", "station.json")
    kinds = ["park"] + ["shift"] * 4 + ["turn"] * len(TURNS)
    run.holds = [{"label": f"{kind} {i}", "kind": kind, "q": q.tolist(), "tip_px": p.tolist(), "tip_by": "focus",
                  "shift_px": [0.0, 0.0]} for i, (kind, q, p) in enumerate(zip(kinds, joints, uv, strict=True))]
    run.q_park = joints[0]
    run.top = truth.project(mounts[0, :3, :3] @ true_tip + mounts[0, :3, 3] - [0.0, 0.0, 0.0065])[0]
    assert run.write() == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert np.linalg.norm(np.subtract(candidate["fit"]["tip_m"][:2], true_tip[:2])) < 1e-4
    assert candidate["fit"]["gap_m"] == pytest.approx(0.0065, abs=1e-4)
    assert set(candidate["held_out_rms_m"]) == {f"turn {i}" for i in range(5, 5 + len(TURNS))}
    sys.path.insert(0, str(repo_root(None) / "scripts" / "lib"))
    import probe_calibration_adopt
    import tool_spec

    section = {**tool_spec.read_workspace(repo_root(None))["xarm"], "tool_id": "lutin-3rl-bugpin"}  # whatever is fitted
    tip, why = probe_calibration_adopt.apply(candidate, section)
    assert why == [] and tip["touchoff"]["method"] == sweep.METHOD
    assert "length error of 1 mm reads here as" in (tmp_path / "report.md").read_text()
    assert tip["pen_tip_offset_z"] == section["pen_tip_offset_z"]


def test_a_runs_tilts_make_a_candidate_whose_length_calib_apply_adopts(kin, tmp_path):
    """With the tilts in, the candidate carries the measured length, the report says so, and the adoption sets the
    arm's pen_tip_offset_z to it."""
    import sys

    true_tip = TIP0 + [0.0004, -0.0007, -0.0126]
    _, uv, _, _ = _stills(kin, true_tip, tilts=True)
    joints = _joints(kin, tilts=True)
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-02T20:00:00Z",
                             "overhead_tag")
    cal = SimpleNamespace(kin=kin, repo=repo_root(None), tip0=TIP0, arm="xarm", run=SimpleNamespace(dir=tmp_path),
                          halo=datasheet_halo("lutin-3rl-bugpin"))
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin", "station.json")
    kinds = ["park"] + ["shift"] * 4 + ["turn"] * len(TURNS) + ["tilt"] * len(sweep.TILTS_DEG)
    run.holds = [{"label": f"{kind} {i}", "kind": kind, "q": q.tolist(), "tip_px": p.tolist(), "tip_by": "focus",
                  "shift_px": [0.0, 0.0]} for i, (kind, q, p) in enumerate(zip(kinds, joints, uv, strict=True))]
    run.q_park = joints[0]
    assert run.write() == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["fit"]["length_measured"] and len(candidate["held_out_rms_m"]) == len(kinds) - 5
    assert np.linalg.norm(np.subtract(candidate["fit"]["tip_m"], true_tip)) < 2e-4
    assert "measured by the tilts" in (tmp_path / "report.md").read_text()
    sys.path.insert(0, str(repo_root(None) / "scripts" / "lib"))
    import probe_calibration_adopt
    import tool_spec

    section = {**tool_spec.read_workspace(repo_root(None))["xarm"], "tool_id": "lutin-3rl-bugpin"}
    tip, why = probe_calibration_adopt.apply(candidate, section)
    assert why == [] and tip["pen_tip_offset_z"] == pytest.approx(candidate["fit"]["tip_m"][2], abs=1e-6)


class FakeRig:
    """The arm at the joints the IK gives each goal's pose from where it stands; every goal recorded."""

    def __init__(self, kin):
        self.kin, self.q, self.goals, self.views = kin, reach.rest(kin), [], []
        self.safety = SimpleNamespace(estop_ok=True, latched=False, probe_triggered=False)

    def spin(self, seconds):
        pass

    def joints(self):
        return self.q.copy()

    def goal(self, start, *, move=False, view=False, **_):
        self.goals.append(start.copy())
        self.views.append(view)
        self.q = ready.solve_ik_seeded(self.kin, start, self.q)
        return {"tripped": False, "joints": self.q.tolist(), "run_dir": "", "message": "", "contact": []}


def _sweep(kin, tmp_path, monkeypatch, true_tip, top_dz=0.0, tip_by=None, ball_off_m=0.0):
    """A whole run on FakeRig, the stills simulated: the true tip, and the ball's top `top_dz` over the fix's and
    `ball_off_m` from it along the camera's line of sight, through the camera _stills uses. The tip is found `tip_by`,
    else in focus within DEPTH_OF_FIELD_M of the ball's plane along that line and by its change past it; the way checks
    the planner makes are the calibration's own tests'."""
    from tatbot_calib import program
    from tatbot_motion import load_motion
    from test_program import datasheet_halo

    *_, truth = _stills(kin, true_tip)
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-02T20:00:00Z",
                             "overhead_tag")
    cal = program.Calibration(FakeRig(kin), SimpleNamespace(dir=tmp_path), repo_root(None), "xarm",
                              datasheet_halo("lutin-3rl-bugpin"), 0.0, kin)
    cal.motion, cal.bodies, cal.posts, cal.guard, cal.world_from_base, cal.tip0 = load_motion(), [], [], None, None, TIP0
    program.place_station(cal, fix)
    monkeypatch.setattr(cal, "way_check", lambda label, poses, q=None: None)
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin", ask=lambda path: None)
    line = PALETTE[:3, 0]
    top = fix.ball + [0.0, 0.0, halo.BALL_RADIUS_M + top_dz] + ball_off_m * line

    def look(self, path, q):
        if not self.holds:
            self.top = truth.project(top)[0]
        tip = self.tip(q, true_tip)
        how = tip_by or ("focus" if abs((tip - top) @ line) < DEPTH_OF_FIELD_M else "change")
        return {"tip_px": truth.project(tip)[0].tolist(), "tip_by": how, "shift_px": [0.0, 0.0]}

    def step_seen(self, rows):   # the pen's detail moves as the true tip does
        q0, q1 = (np.asarray(row["q"], float) for row in rows)
        return truth.project(self.tip(q1, true_tip))[0] - truth.project(self.tip(q0, true_tip))[0]

    monkeypatch.setattr(sweep.Sweep, "look", look)
    monkeypatch.setattr(sweep.Sweep, "step_seen", step_seen)
    return run


def _true_gap(run, true_tip, top_dz=0.0) -> float:
    """How far the true tip stood over the ball's true top at the park."""
    top = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[2] + halo.BALL_RADIUS_M + top_dz
    return float(run.tip(sweep.parked(run.holds)["q"], true_tip)[2] - top)


SIGHTINGS = 4   # goals before the park: over the sighting, the reference still over it and back, the sighting
DEPTH_OF_FIELD_M = 0.0032   # the tube stood sharp 3 mm off the ball's plane (the "away" shift) and blurred 3.5 mm
                            # off it (2026-11-09)


def _park_visibility(run):
    """Score each feasible heading at the opening fix. FakeRig has no obstacles, so only IK and joint travel limit it."""
    kin = run.kin
    margin = run.cal.motion["clik"]["joint_limit_margin_rad"]
    joints = kin.revolute
    scores = {}
    for yaw in sweep.YAWS_DEG:
        try:
            park = ready.solve_ik_seeded(kin, run.park_pose(yaw), reach.rest(kin))
        except ValueError:
            continue
        turns = np.array([sweep.turn_tool(kin.arm_model, park, deg) for deg in TURNS])[:, joints]
        if np.all(turns >= kin.lower[joints] + margin) and np.all(turns <= kin.upper[joints] - margin):
            scores[yaw] = run.seen(park)
    return scores


def test_park_visibility_ties_use_circular_distance_and_keep_distinct_scores_in_order():
    # +165 is closer to -180 than -150. At equal distances the larger yaw wins, for either input order.
    scored = [(0.5, -165), (0.5 - 2e-9, 165), (0.5 - 9e-8, -150), (0.5 - 1.1e-7, -180)]
    for candidates in (scored, scored[::-1]):
        assert sweep._rank_yaws(candidates, -180) == [165, -165, -150, -180]


@pytest.mark.parametrize("requested", [None, -105, "eligible"])
def test_a_run_parks_where_the_camera_sees_best_shifts_turns_about_joint_7_and_tilts(
        kin, tmp_path, monkeypatch, requested):
    """Noise-free, the camera's own error (its focal length 5 % off the nominal, its centre 30 px) costs 0.01 mm; the
    sightings bring the tip down to PARK_OVER_M over the ball's top through that error, and the tilts hold the
    installed tip where the park put it and measure the length."""
    true_tip = TIP0 + [0.0004, -0.0007, -0.0030]
    roll = kin.arm_model.wrist[-1]
    run = _sweep(kin, tmp_path, monkeypatch, true_tip)
    visibility = _park_visibility(run)
    detour = requested == "eligible"
    if detour:
        requested = min(visibility, key=lambda yaw: abs(yaw - 30))
        check = run.cal.rows_check

        def refuse_first_direct_turn(label, rows):
            if label == f"turn {min(TURNS):+d}":
                raise RuntimeError("the direct turn crosses the post")
            check(label, rows)

        monkeypatch.setattr(run.cal, "rows_check", refuse_first_direct_turn)
    run.stated_yaw = requested
    assert run.run() == 0
    goals = run.cal.rig.goals
    assert len(goals) == SIGHTINGS + 1 + 4 + len(TURNS) + len(sweep.TILTS_DEG)
    best = max(visibility.values())
    tied = [yaw for yaw, score in visibility.items() if best - score <= 1e-7]
    near = requested or 0
    closest = min(tied, key=lambda yaw: (abs(math.remainder(yaw - near, 360)), -yaw))
    assert run.yaw == (requested if requested in visibility else closest)
    top = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3] + [0.0, 0.0, halo.BALL_RADIUS_M]
    assert np.allclose(goals[0][:3, 3], top + [0.0, 0.0, sweep.SIGHT_OVER_M + sweep.SIGHT_STEP_M])
    park = goals[SIGHTINGS]
    assert np.allclose(park, run.park_pose(run.yaw))
    assert _true_gap(run, true_tip) == pytest.approx(sweep.PARK_OVER_M, abs=1e-4)
    tilted = goals[-len(sweep.TILTS_DEG):]
    assert np.allclose([pose[:3, 3] for pose in tilted], park[:3, 3])
    assert np.allclose([math.degrees(math.acos((np.trace(pose[:3, :3] @ park[:3, :3].T) - 1.0) / 2.0))
                        for pose in tilted], np.abs(sweep.TILTS_DEG))
    turns = goals[SIGHTINGS + 5:-len(sweep.TILTS_DEG)]
    targets = [sweep.turn_tool(kin.arm_model, run.q_park, deg) for deg in TURNS]
    np.testing.assert_allclose(turns, [kin.fk(q) for q in targets], atol=1e-9)
    margin = run.cal.motion["clik"]["joint_limit_margin_rad"]
    assert all(kin.lower[roll] + margin <= q[roll] <= kin.upper[roll] - margin for q in targets)
    views = [False] * (SIGHTINGS + 1) + [True] * (len(goals) - SIGHTINGS - 1)
    if detour:
        views[SIGHTINGS + 5] = False   # the first turn goes by the checked station route
    assert run.cal.rig.views == views
    fitted = json.loads((tmp_path / "candidate.json").read_text())["fit"]
    assert fitted["length_measured"] and np.linalg.norm(np.subtract(fitted["tip_m"], true_tip)) < 2e-5
    assert fitted["gap_m"] == pytest.approx(_true_gap(run, true_tip), abs=2e-5)


def test_sweep_refuses_turns_outside_the_settled_parks_joint_window(kin, tmp_path, monkeypatch):
    """A park that settles with joint 7 near its guarded lower limit sends the turns that fit and skips the lowest.
    The park's last joint is put there after it settles, so the case holds for any unit's factory kinematics (a
    cable window chosen to make one arm's solve land there did not survive another arm's)."""
    roll = kin.arm_model.wrist[-1]
    run = _sweep(kin, tmp_path, monkeypatch, TIP0 + [0.0004, -0.0007, -0.0030])
    margin = run.cal.motion["clik"]["joint_limit_margin_rad"]
    settle = run.settle_park

    def settled_near_lower(over, sighting):
        park = settle(over, sighting)
        run.q_park[roll] = kin.lower[roll] + margin + math.radians(-min(TURNS) - 6)   # 6 deg short of the lowest turn
        return park

    monkeypatch.setattr(run, "settle_park", settled_near_lower)
    assert run.run() == 0
    low, high = kin.lower[roll] + margin, kin.upper[roll] - margin
    allowed = [deg for deg in TURNS if low <= run.q_park[roll] + math.radians(deg) <= high]
    assert min(TURNS) not in allowed
    assert [row["label"] for row in run.holds if row["kind"] == "turn"] == [f"turn {deg:+d}" for deg in allowed]
    assert len(run.cal.rig.goals) == SIGHTINGS + 5 + len(allowed) + len(sweep.TILTS_DEG)


def test_sweep_refuses_a_lopsided_turn_window_at_the_settled_park(kin, tmp_path, monkeypatch):
    """If the settled park leaves turns only on one side of 0 deg, turns() refuses before moving or fitting."""
    roll = kin.arm_model.wrist[-1]
    run = _sweep(kin, tmp_path, monkeypatch, TIP0 + [0.0004, -0.0007, -0.0030])
    settle = run.settle_park

    def settled_near_upper(over, sighting):
        park = settle(over, sighting)
        run.q_park[roll] = math.radians(106.0)   # inside guarded +106.09 deg: leaves only -60..0 deg
        return park

    monkeypatch.setattr(run, "settle_park", settled_near_upper)
    with pytest.raises(RuntimeError, match="on each side; no turn sent"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS + 5
    assert not any(row["kind"] in ("turn", "tilt") for row in run.holds)
    assert not (tmp_path / "candidate.json").exists()


@pytest.mark.parametrize("subset", [(-60, -48, -36, -24, -12, 0), (-12, 0, 12)])
def test_sweep_write_refuses_one_sided_or_narrow_fitted_turns(kin, tmp_path, subset):
    """Even with >= 3 turns in focus, write() refuses a one-sided arc or a span under half the nominal sweep."""
    true_tip = TIP0 + [0.0004, -0.0007, 0.0]
    _, uv, _, _ = _stills(kin, true_tip)
    joints = _joints(kin)
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-02T20:00:00Z",
                             "overhead_tag")
    cal = SimpleNamespace(kin=kin, repo=repo_root(None), tip0=TIP0, arm="xarm", run=SimpleNamespace(dir=tmp_path),
                          halo=datasheet_halo("lutin-3rl-bugpin"), say=lambda text: None)
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin", "station.json")
    run.q_park = joints[0]
    keep = list(range(5)) + [5 + TURNS.index(deg) for deg in subset]
    kinds = ["park"] + ["shift"] * 4 + ["turn"] * len(subset)
    run.holds = [{"label": f"{kind} {i}", "kind": kind, "q": joints[idx].tolist(), "tip_px": uv[idx].tolist(),
                  "tip_by": "focus", "shift_px": [0.0, 0.0]}
                 for i, (kind, idx) in enumerate(zip(kinds, keep, strict=True))]
    assert run.write() == 1
    assert not (tmp_path / "candidate.json").exists()


def test_a_tool_reseated_lower_parks_over_the_ball_not_on_it_and_the_tilts_measure_it(kin, tmp_path, monkeypatch):
    """The 3RL re-seated in R7's cradle stood ~7 mm lower than installed, and a park by the installed tool put it 1 mm
    under the ball's top (2026-11-08): the sightings bring it down to PARK_OVER_M over it, and the tilts find the
    whole 7 mm."""
    true_tip = TIP0 + [0.0004, -0.0007, 0.0070]
    run = _sweep(kin, tmp_path, monkeypatch, true_tip, top_dz=0.0015)
    assert run.run() == 0
    assert _true_gap(run, true_tip, 0.0015) == pytest.approx(sweep.PARK_OVER_M, abs=1e-4)
    fitted = json.loads((tmp_path / "candidate.json").read_text())["fit"]
    assert np.linalg.norm(np.subtract(fitted["tip_m"], true_tip)) < 1e-4


def test_a_sighting_that_leaves_too_little_over_the_ball_comes_no_lower(kin, tmp_path, monkeypatch):
    """A tool 16 mm longer than installed stands 4 mm over the ball's top at the sighting: under PARK_OVER_M, so the
    arm comes no lower and the run stops."""
    run = _sweep(kin, tmp_path, monkeypatch, TIP0 + [0.0, 0.0, 0.016])
    with pytest.raises(RuntimeError, match="it comes down only"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS and [row["kind"] for row in run.holds] == ["sight", "sight"]


def test_a_tip_the_sightings_do_not_find_in_focus_brings_the_arm_no_lower(kin, tmp_path, monkeypatch):
    """A tip found by its change can be the cartridge's grip 13 mm up the pen, at both sightings alike, so the step
    passes (2026-11-09, the probe tripped): the arm steps along the camera's line of sight for focus, finds none, and
    comes no lower than the sighting."""
    run = _sweep(kin, tmp_path, monkeypatch, TIP0, tip_by="change")
    with pytest.raises(RuntimeError, match="into focus"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS + len(sweep.FOCUS_STEPS_M)
    assert min(pose[2, 3] for pose in run.cal.rig.goals) == pytest.approx(run.cal.rig.goals[SIGHTINGS - 1][2, 3])


def test_a_sighting_off_the_balls_plane_steps_into_focus_and_parks_on_the_ball(kin, tmp_path, monkeypatch):
    """The station placed 5 mm off the ball along the camera's line of sight (3.5 mm by the overhead, 2026-11-09):
    the lower sighting's tube is blurred, the arm steps along that line until it is sharp, the station's place moves
    with it, and the park stands in focus PARK_OVER_M over the ball's top."""
    true_tip = TIP0 + [0.0004, -0.0007, -0.0030]
    run = _sweep(kin, tmp_path, monkeypatch, true_tip, ball_off_m=0.005)
    assert run.run() == 0
    assert sweep.parked(run.holds)["tip_by"] == "focus"
    assert any(row["label"].startswith("focus") for row in run.holds)
    top = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3] + [0.0, 0.0, halo.BALL_RADIUS_M] + 0.005 * PALETTE[:3, 0]
    tip = run.tip(sweep.parked(run.holds)["q"], true_tip)
    assert abs((tip - top) @ PALETTE[:3, 0]) < DEPTH_OF_FIELD_M
    assert tip[2] - top[2] == pytest.approx(sweep.PARK_OVER_M, abs=1.5e-4)


def _misread(monkeypatch, which: int, up_m: float, how: str) -> None:
    """The run's sighting `which` (0 the upper, 1 the lower) takes the tip `up_m` up the pen, found `how`."""
    look = sweep.Sweep.look

    def misread(self, path, q):
        row = look(self, path, q)
        if len(self.holds) == which:
            row["tip_px"], row["tip_by"] = (np.array(row["tip_px"]) - [0.0, up_m * 60000.0]).tolist(), how
        return row

    monkeypatch.setattr(sweep.Sweep, "look", misread)


def test_an_upper_sightings_end_misread_leaves_the_park_where_the_step_puts_it(kin, tmp_path, monkeypatch):
    """The upper sighting's end read 1.5 mm up the pen, by its change (on 2026-11-20 the two sightings' ends on
    different backdrops set the scale 12 % low): the step is the pen's detail found again, which no end enters, so the
    arm parks PARK_OVER_M over the ball's top."""
    true_tip = TIP0 + [0.0004, -0.0007, -0.0030]
    run = _sweep(kin, tmp_path, monkeypatch, true_tip)
    _misread(monkeypatch, 0, 0.0015, "change")
    assert run.run() == 0
    assert _true_gap(run, true_tip) == pytest.approx(sweep.PARK_OVER_M, abs=1e-4)


def test_a_lower_sightings_end_misread_stops_the_run_at_the_park(kin, tmp_path, monkeypatch):
    """The lower sighting's end read 2 mm up the pen, in focus: the arm comes 2 mm too far, still over the ball, where
    the park's still sees the drop off the step's scale and stops."""
    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    _misread(monkeypatch, 1, 0.002, "focus")
    with pytest.raises(RuntimeError, match="a sighting misread"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS + 1 and _true_gap(run, TIP0) > 0.0


def test_the_fit_leaves_out_a_tip_found_only_by_its_change(kin, tmp_path, monkeypatch):
    """A turn whose change against the lifted still ended 3.3 mm under the tube's end (2026-11-09): the fit takes
    the stills found in focus, which hold the other turns and every tilt, and finds the tip as if it were not there."""
    true_tip = TIP0 + [0.0004, -0.0007, -0.0030]
    run = _sweep(kin, tmp_path, monkeypatch, true_tip)
    look = sweep.Sweep.look

    def shadow(self, path, q):
        row = look(self, path, q)
        if path.stem.endswith("turn-24"):
            row["tip_px"], row["tip_by"] = (np.array(row["tip_px"]) + [0.0, 0.0033 * 60000.0]).tolist(), "change"
        return row

    monkeypatch.setattr(sweep.Sweep, "look", shadow)
    assert run.run() == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["left_out"] >= 1 and "turn -24" not in candidate["held_out_rms_m"]
    assert sum(label.startswith("turn ") for label in candidate["held_out_rms_m"]) == len(TURNS) - 1
    assert np.linalg.norm(np.subtract(candidate["fit"]["tip_m"], true_tip)) < 2e-5


def test_no_tilt_is_sent_when_the_parks_still_leaves_too_little_room_for_one(kin, tmp_path, monkeypatch):
    # A 6 mm park clears the axial turns but cannot cover the worst-case tilt and a 4 mm clearance.
    monkeypatch.setattr(sweep, "TURN_CLEAR_M", 0.004)
    # The turns it took are fitted without them: the tip across its axis, its length as installed.
    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    assert run.run() == 0
    assert len(run.cal.rig.goals) == SIGHTINGS + 5 + len(TURNS) and not any(row["kind"] == "tilt" for row in run.holds)
    fitted = json.loads((tmp_path / "candidate.json").read_text())["fit"]
    assert not fitted["length_measured"] and fitted["tip_m"][2] == pytest.approx(TIP0[2])
    assert np.linalg.norm(np.subtract(fitted["tip_m"], TIP0)) < 2e-5


def test_no_turn_is_sent_when_the_parks_still_shows_the_ball_too_near(kin, tmp_path, monkeypatch):
    # An observed 6 mm park is too close to send any turn when the clearance is 7 mm.
    monkeypatch.setattr(sweep, "TURN_CLEAR_M", 0.007)
    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    with pytest.raises(RuntimeError, match="no turn sent"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS + 5 and not any(row["kind"] == "turn" for row in run.holds)


@pytest.mark.parametrize("fix_up_m, code", [(0.0, 0), (0.012, 3)])
def test_a_height_the_overhead_fix_refutes_is_refused_and_the_touch_kept(kin, tmp_path, monkeypatch, fix_up_m, code):
    """The ball's top 1 mm under the fix's reads so at the scale the sightings measured (the camera's focal length is
    5 % off the nominal) and is written. Under a fix 12 mm higher no reader of the touch would take it (a misread tip
    set it 12.1 mm low on 2026-10-22, and only the gauge after it refused): refused, the touch as it was."""
    from tatbot_motion import station as model

    run = _sweep(kin, tmp_path, monkeypatch, TIP0, top_dz=-0.001)
    path = tmp_path / "station-touch-xarm.json"
    monkeypatch.setattr(model, "touch_path", lambda arm: path)
    model.StationTouch("xarm", "lutin-3rl-bugpin", np.asarray(run.fix.ball, float), np.eye(3), TIP0, [0.0] * 7,
                       run.fix, "touch", "2026-10-22T20:00:00Z").write()
    before = path.read_text()
    run.overhead = dataclasses.replace(run.fix, ball=np.asarray(run.fix.ball, float) + [0.0, 0.0, fix_up_m])
    assert run.height() == code
    touch = model.load_touch("xarm")
    if code:
        assert path.read_text() == before
    else:
        assert touch.ball[2] - (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[2] == pytest.approx(-0.001, abs=1e-4)
        assert touch.height_source.startswith("the palette camera") and "in focus" in touch.height_source


def test_height_preserves_a_touch_replaced_during_the_park(kin, tmp_path, monkeypatch):
    from tatbot_motion import station as model

    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    monkeypatch.setattr(model, "touch_path", lambda arm: tmp_path / "live.json")
    touch = model.StationTouch("xarm", "lutin-3rl-bugpin", run.fix.ball, np.eye(3), TIP0, [0.0] * 7,
                               run.fix, "touch", "2026-10-22T20:00:00Z")
    touch.write()
    newer = dataclasses.replace(touch, ball=touch.ball + [0.0, 0.0, 0.001], height_source=model.WRIST_GAUGE)
    park = run.park

    def park_and_replace():
        park()
        newer.write()

    monkeypatch.setattr(run, "park", park_and_replace)
    with pytest.raises(model.StaleStationError, match="touch changed"):
        run.height()
    assert model.load_touch("xarm").as_dict() == newer.as_dict()


def test_height_stores_the_balls_z_in_the_touchs_tcp_frame_when_the_tip_moved(kin, tmp_path, monkeypatch):
    """After calib apply changes the tip length within TOUCH_TCP_CHANGE_M, calib height measures the ball through the
    new tip; touched_palette carries touch.ball by (tip_now - touch.tcp_m), so writing the new-tip z raw into
    touch.ball would double-apply the length change on every dip."""
    from tatbot_motion import station as model

    tip_now = TIP0 + [0.0, 0.0, 0.003]
    run = _sweep(kin, tmp_path, monkeypatch, tip_now, top_dz=-0.001)
    run.cal.tip0 = run.tip0 = tip_now
    path = tmp_path / "station-touch-xarm.json"
    monkeypatch.setattr(model, "touch_path", lambda arm: path)
    rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    model.StationTouch("xarm", "lutin-3rl-bugpin", np.asarray(run.fix.ball, float), rotation, TIP0, [0.0] * 7,
                       run.fix, "touch", "2026-10-22T20:00:00Z").write()
    assert run.height() == 0
    touch = model.load_touch("xarm")
    urdf = repo_root(None) / "urdf" / "merged_palette_v9.urdf"
    palette = model.touched_palette(touch, run.overhead, tool_id="lutin-3rl-bugpin", tcp_m=tip_now,
                                    joint_offsets=[0.0] * 7, palette_urdf=urdf)
    carried_ball = (palette @ np.append(model.ball_in_palette(urdf), 1.0))[:3]
    assert carried_ball[2] - (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[2] == pytest.approx(-0.001, abs=1e-4)


@pytest.mark.parametrize("camera_height", [False, True])
def test_a_touch_no_camera_measured_places_the_sweeps_ball_across(kin, tmp_path, monkeypatch, camera_height):
    """S1's needle touches settle the ball's top a fixed depth under the overhead's (4.6 mm, 2026-11-09), past the 4
    mm a dip takes, so the touch is refused and the overhead's ball, 3.6 mm along the camera's line of sight, blurred
    the tube. The sweep measures the height itself: it takes the touch's place across at the overhead's height."""
    from tatbot_calib import program
    from tatbot_motion import station as model

    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    path = tmp_path / "station-touch-xarm.json"
    monkeypatch.setattr(model, "touch_path", lambda arm: path)
    ball = np.asarray(run.fix.ball, float) + [-0.0036, -0.0002, -0.0046]
    model.StationTouch("xarm", "lutin-3rl-bugpin", ball, np.eye(3), TIP0, station.joint_offsets(run.cal.repo, "xarm"),
                       run.fix, "touch", "2026-11-09T17:47:00Z").write()
    prior = program.touched_fix(run.cal, run.fix, "lutin-3rl-bugpin", camera_height=camera_height)
    if camera_height:
        assert np.allclose(prior.ball, [*ball[:2], run.fix.ball[2]], atol=1e-7)
        assert prior.base_from_palette[2, 3] - run.fix.base_from_palette[2, 3] == pytest.approx(0.0, abs=1e-7)
    else:
        assert prior is run.fix


def test_a_length_error_reads_across_the_axis_by_the_reported_factor(kin):
    """The xArm mount aligns with joint 7, so axial error does not read across it."""
    mounts, uv, nominal, _ = _stills(kin, TIP0 + [0.0, 0.0, 0.0005])
    tip, *_ = sweep.fit(mounts, uv, TIP0, nominal)
    q = _joints(kin)[0]
    a, b = kin.frame(q, "xarm/tool_mount"), kin.frame(sweep.turn_tool(kin.arm_model, q, 1.0), "xarm/tool_mount")
    n = a[:3, :3].T @ cv2.Rodrigues(b[:3, :3] @ a[:3, :3].T)[0].ravel()
    leak = -n[:2] / n[2]
    assert np.linalg.norm(tip[:2] - TIP0[:2] - 0.0005 * leak) < 1e-4
    assert np.linalg.norm(leak) < 1e-3


def test_the_turns_keep_joints_1_to_6_where_the_park_put_them(kin):
    q = _joints(kin)[0]
    for deg in TURNS:
        turned = sweep.turn_tool(kin.arm_model, q, deg)
        assert np.array_equal(turned[:6], q[:6])
        assert turned[6] - q[6] == pytest.approx(math.radians(deg))
        target = kin.fk(turned)
        solved = ready.solve_ik_seeded(kin, target, turned + 0.001)
        assert np.allclose(kin.fk(solved), target, atol=1e-4), deg


def _still(name):
    path = next(DATA.glob(f"palette-{name}-*.jpg"))
    x, y = (int(v) for v in path.stem.split("-")[-2:])
    return cv2.imread(str(path)), np.array([x, y], float)


@pytest.mark.parametrize("start", [(0, 0), (40, 0), (-60, 30), (0, -60), (60, 60)])
def test_the_tip_is_found_from_a_prediction_a_millimetre_off(start):
    """The pen held 30 mm over the ball (2026-10-02): the metal tip ends at (4669, 1606) whichever way the
    prediction is off and however it is tilted (by hand: 4667 +- 3, 1604 +- 3)."""
    image, origin = _still("pen-tip")
    for down in ((0.0, 1.0), (0.035, 1.0)):
        tip = sweep.find_tip(image, np.array([4626.0, 1617.0]) + start - origin, down, 60000.0)
        assert np.linalg.norm(tip + origin - [4669.0, 1605.8]) < 1.0


def test_the_tubes_end_is_found_in_focus_not_its_needle_nor_whoever_moves_behind():
    """The 3RL parked 8 mm over the ball (2026-10-22): a person moved behind the station between the lifted still
    and this one, and the pen's change against it ran out of its window. In focus, the pen ends at its tube's end
    (by hand the crust's foot at 4498 +- 8, 2958 +- 4), not at the needle standing 1 mm out of it."""
    image, origin = _still("3rl-park")
    for start in ((0, 0), (60, -40), (-60, 60)):
        near = np.array([4624.1, 3038.2]) + start - origin
        tip = sweep.find_tip_sharp(image, near, (0.0, 1.0), 62000.0, 0.0009)
        assert np.linalg.norm(tip + origin - [4498.0, 2958.0]) < 25.0, tip + origin
        needle = sweep.find_tip_sharp(image, near, (0.0, 1.0), 62000.0, 0.00015)
        assert needle[1] - tip[1] > 40.0


@pytest.mark.parametrize("name, near, needle, sharp_under", [
    ("dim", (4628.0, 3044.0), (4600.0, 3000.0), 2400.0),       # mean grey 45: the region in focus ends at the grip
    ("darker", (4628.0, 3040.0), (4505.0, 3050.0), 2700.0),    # 27: it ends mid-tube, where the change once did too
])
def test_a_dim_still_takes_the_pens_end_from_its_change_where_the_dark_tube_never_stands_sharp(name, near, needle,
                                                                                                 sharp_under):
    """The 3RL parked over the ball on the night of 2026-10-22: the dark tube against the dim room never stands
    sharp, and the region in focus ends 6-12 mm up; its change against the lifted still, grown through the weaker
    change, and the metal's contrast end at the needle (by hand, +- 8 px), so pick_end takes the change."""
    image, origin = _still(f"{name}-park")
    lifted, _ = _still(f"{name}-lifted")
    near, down, px = np.array(near) - origin, np.array([0.0, 1.0]), 62000.0
    sharp = sweep.find_tip_sharp(image, near, down, px, 0.0009)
    moved = sweep.find_tip_moved(image, lifted, near, down, px)
    contrast = sweep.find_park_tip(image, near, down, px)
    assert sharp[1] + origin[1] < sharp_under
    end, how = sweep.pick_end(sharp, moved, contrast, down, px)
    assert how == "change" and np.linalg.norm(end + origin - needle) < 15.0, end + origin


BOTTLE_END = np.array([4489.12, 1710.09])   # the upper sighting's end as the run read it (focus)
BOTTLE_STEP = np.array([-0.11, 371.77])     # the nominal camera's prediction of the 6 mm step
BOTTLE_PX = 61961.3


def test_the_sightings_step_is_the_pens_detail_not_its_ends_against_a_bright_backdrop():
    """A fresh clear 3RL's sightings on 2026-11-20: its end against a grey wall at the upper one and
    a white bottle behind the probe at the lower one, where the end in focus fell 0.4 mm short of the tube's. By the
    ends the 6 mm step was 326.8 px, 0.879 of the scale, and the run stopped at the park; the pen's detail found again
    puts it 364.5 px, 0.980, as every run of that day read by its detail (361.6-367.1 px)."""
    upper, at = _still("bottle-sightupper")
    lower, origin = _still("bottle-sightlower")
    moved, score = sweep.find_step(upper, lower, BOTTLE_END - at, BOTTLE_STEP + at - origin, (0.0, 1.0), BOTTLE_PX)
    step = moved - at + origin
    assert score >= sweep.STEP_MIN_SCORE and np.linalg.norm(step - [-6.7, 364.5]) < 1.0, (step, score)


def test_the_step_is_found_to_a_tenth_of_a_pixel_along_a_leaning_pen_and_not_where_the_pen_is_not():
    """The upper still moved by whole pixels, and by part pixels (its pixels interpolated, which blurs the moved one),
    the pen leaning 6 deg in the image: found again exactly, and within 0.3 px. With the pen 5 mm aside of the
    prediction, outside the search, the best match is no step."""
    upper, at = _still("bottle-sightupper")
    canvas = np.zeros((1400, 900, 3), np.uint8)
    canvas[100:100 + upper.shape[0], 200:200 + upper.shape[1]] = upper
    end = BOTTLE_END - at + [200.0, 100.0]
    for true, within in (([31.0, 363.0], 0.01), ([31.4, 362.7], 0.3), ([-2.3, 359.45], 0.3)):
        lower = cv2.warpAffine(canvas, np.float32([[1, 0, true[0]], [0, 1, true[1]]]), (900, 1400))
        moved, score = sweep.find_step(canvas, lower, end, [true[0] + 4.6, 372.0], (0.105, 1.0), BOTTLE_PX)
        assert np.linalg.norm(moved - true) < within and score > 0.95, (true, moved, score)
    aside = cv2.warpAffine(canvas, np.float32([[1, 0, 31.0 + 0.005 * BOTTLE_PX], [0, 1, 363.0]]), (900, 1400))
    _, score = sweep.find_step(canvas, aside, end, [36.0, 372.0], (0.105, 1.0), BOTTLE_PX)
    assert score < sweep.STEP_MIN_SCORE


def test_a_prediction_far_up_the_pen_steps_down_to_the_tubes_end_in_focus():
    """The xArm rig's sighting, 2026-11-09: the overhead's 8.9 mm put the prediction on the cartridge's grip, 13 mm
    over the tube's end, where the window's top met nothing in focus; stepped down the pen the finder meets the tube
    and takes its end (by hand: 4526 +- 3, 2593 +- 3)."""
    image, origin = _still("farup-sight")
    canvas = np.zeros((sweep.SIZE[1], sweep.SIZE[0], 3), np.uint8)
    x, y = (int(v) for v in origin)
    canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
    near = np.array([4530.0, 1800.0])
    assert sweep.find_tip_sharp(canvas, near, (0.0, 1.0), 60000.0, 0.0012) is None
    stepped, found = sweep.find_tip_sharp_down(canvas, near, (0.0, 1.0), 60000.0, 0.0012)
    assert np.linalg.norm(found - [4526.3, 2592.0]) < 3.0 and stepped[1] > near[1]


@pytest.mark.parametrize("moved, contrast, how", [
    ((100.0, 1060.0), None, "focus"),                # 1 mm under: its needle under the tube's end
    ((100.0, 1800.0), (102.0, 1795.0), "change"),    # the region in focus broke 13 mm up; the contrast agrees
    ((100.0, 1800.0), None, "change"),               # nothing to decide: the lower
    ((100.0, 300.0), None, "focus"),                 # the change broke at the grip: the lower
    ((100.0, 1800.0), (100.0, 1010.0), "focus"),     # the contrast stands with the one in focus, the change ran on
])
def test_the_pens_end_is_the_finders_agreed_one_else_the_lower(moved, contrast, how):
    sharp = np.array([100.0, 1000.0])
    end, chosen = sweep.pick_end(sharp, np.array(moved), None if contrast is None else np.array(contrast),
                                 (0.0, 1.0), 60000.0)
    assert chosen == how and np.allclose(end, sharp if how == "focus" else moved)


@pytest.mark.parametrize("name, on_ball", [("onball", True), ("dim", False)])
def test_a_sighting_whose_ball_top_moved_from_the_lifted_still_stops_the_run(kin, name, on_ball):
    """Under a station prior 9 mm off (2026-10-22) the park put the 3RL on the ball, and its top read 2.2 mm
    from the lifted still's; at night with the pen clear of it the two agree to 0.02 mm."""
    canvas = {}
    for which in ("park", "lifted"):
        image, (x, y) = _still(f"{name}-{which}")
        canvas[which] = np.zeros((3900, 5300, 3), np.uint8)
        canvas[which][int(y):int(y) + image.shape[0], int(x):int(x) + image.shape[1]] = image
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-22T20:00:00Z",
                             "overhead_tag")
    cal = SimpleNamespace(kin=kin, repo=repo_root(None), tip0=TIP0, arm="xarm", say=print,
                          halo=datasheet_halo("lutin-3rl-bugpin"))
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin")
    run.empty = canvas["lifted"]
    if on_ball:
        with pytest.raises(RuntimeError, match="the pen is on the ball or before it"):
            run.first(canvas["park"], np.zeros(2), 62000.0)
    else:
        run.first(canvas["park"], np.zeros(2), 62000.0)
        assert abs(run.top[1] - 3339.0) < 3.0


def test_no_tip_is_found_without_the_pen():
    image, origin = _still("nopen-tip")
    assert sweep.find_tip(image, np.array([4626.0, 1617.0]) - origin, (0.0, 1.0), 60000.0) is None


@pytest.mark.parametrize("name", ["pen-ball", "nopen-ball"])
def test_the_balls_top_is_found_under_the_screens_glow(name):
    image, origin = _still(name)
    for start in ((0, 0), (40, 30), (-50, -40)):
        top = sweep.find_ball_top(image, np.array([4624.0, 3472.0]) + start - origin, (0.0, 1.0), 62000.0)
        assert abs(top[1] + origin[1] - 3349.0) < 3.0 and abs(top[0] + origin[0] - 4656.0) < 10.0


def test_the_first_still_is_searched_where_the_nominal_camera_puts_the_tip(kin, tmp_path):
    """A full still rebuilt from the crops at their places, with the arm where it held the pen for them: FK and the
    fix's camera predict the tip within a millimetre, so the run finds it there, the ball's top under it, and no
    drift."""
    tip, (tx, ty) = _still("pen-tip")
    # Extend the tip crop's edges instead of zero-padding so find_tip_sharp_down does not read a black crop seam.
    canvas = cv2.copyMakeBorder(
        tip, int(ty), sweep.SIZE[1] - int(ty) - tip.shape[0],
        int(tx), sweep.SIZE[0] - int(tx) - tip.shape[1], cv2.BORDER_REPLICATE,
    )
    ball, (bx, by) = _still("pen-ball")
    canvas[int(by):int(by) + ball.shape[0], int(bx):int(bx) + ball.shape[1]] = ball
    path = tmp_path / "00-park.jpg"
    cv2.imwrite(str(path), canvas)
    q = ready.solve_ik_seeded(kin, rpy_matrix([0.1744, 0.3608, 0.1203], [math.pi, 0.0, -1.0472]), reach.rest(kin))
    fix = station.StationFix("xarm", PALETTE, (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3], "2026-10-02T20:00:00Z",
                             "overhead_tag")
    cal = SimpleNamespace(kin=kin, repo=repo_root(None), tip0=TIP0, arm="xarm", say=print,
                          halo=datasheet_halo("lutin-3rl-bugpin"))
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin")
    row = run.look(path, q)
    assert np.linalg.norm(np.subtract(row["tip_px"], [4669.0, 1605.8])) < 1.0
    assert np.linalg.norm(run.offset) < 62.0 and abs(run.top[1] - 3349.0) < 3.0
    assert np.allclose(row["shift_px"], 0.0, atol=0.05)


def test_the_balls_patch_measures_the_cameras_drift():
    image, origin = _still("pen-ball")
    top = np.array([4656.0, 3349.0]) - origin
    mark = sweep.BallMark(image, top, 62000.0)
    moved = cv2.warpAffine(image, np.array([[1.0, 0.0, 1.3], [0.0, 1.0, -0.7]]), image.shape[1::-1])
    assert np.allclose(mark.shift(image), 0.0, atol=0.05)
    assert np.allclose(mark.shift(moved), [1.3, -0.7], atol=0.15)
    # A wide handpiece or arm lowering into the blurred background behind the ball darkens pixels outside
    # the ball+stem mask without moving the ball itself; masked matching keeps the track.
    dark_bg = moved.copy()
    h, w = mark.patch.shape
    outside = mark.mask == 0
    dark_bg[mark.y:mark.y + h, mark.x:mark.x + w][outside] = 25
    assert np.allclose(mark.shift(dark_bg), [1.3, -0.7], atol=0.20)
    # An occluded/blank ball still fails to match.
    blank = np.full_like(image, 40)
    assert mark.shift(blank) is None


def test_a_calibration_checks_the_landings_way_home_and_lands_without_a_skin_lift_when_clear(kin, tmp_path,
                                                                                            monkeypatch):
    """program.retreat after a run: the lift, then the landing told its joint line home is clear when every step of it
    passes the calibration's checks; a line they refuse lands as the stack would (2026-11-20: a swap's last hold, the
    lift refused there, held the arm over the palette)."""
    from tatbot_calib import program

    run = _sweep(kin, tmp_path, monkeypatch, TIP0 + [0.0004, -0.0007, -0.0030])
    assert run.run() == 0
    rig, checked = run.cal.rig, []
    rig.land = lambda clear=False: rig.goals.append(("land", clear)) or "landed"
    check = run.cal.rows_check
    monkeypatch.setattr(run.cal, "rows_check", lambda label, rows: checked.append(np.asarray(rows)) or check(label, rows))
    program.retreat(rig, kin, run.cal)
    assert rig.goals[-1] == ("land", True)
    line = checked[-1]
    np.testing.assert_allclose(line[0], rig.q, atol=1e-12)
    np.testing.assert_allclose(line[-1], reach.rest(kin), atol=1e-12)
    assert float(np.max(np.abs(np.diff(line, axis=0)))) <= program.HOME_STEP_RAD + 1e-12

    def refuse(label, rows):
        raise RuntimeError(f"{label}: the wrist would pass 8 mm from the overhead camera's post")

    monkeypatch.setattr(run.cal, "rows_check", refuse)
    program.retreat(rig, kin, run.cal)
    assert rig.goals[-1] == ("land", False)



def test_a_landing_line_that_dips_parts_straight_up_first_then_lands_clear(kin, tmp_path, monkeypatch):
    """home: the landing line from where the arm stands refused (2026-11-20: from a swap's last hold it took the tip to
    z -15 mm), the arm parts PART_UP_M straight up by one checked joint move and lands along the line from there."""
    from tatbot_calib import program

    run = _sweep(kin, tmp_path, monkeypatch, TIP0 + [0.0004, -0.0007, -0.0030])
    assert run.run() == 0
    rig = run.cal.rig
    rig.land = lambda clear=False: rig.goals.append(("land", clear)) or "landed"
    hold = np.array(rig.q, float)
    start = kin.fk(hold)[2, 3]
    check = run.cal.rows_check

    def low_line_refused(label, rows):
        if np.allclose(rows[0], hold):   # the line from the hold dips; one parted from it is checked as ever
            raise RuntimeError(f"{label}: its way takes the tool under the floor")
        check(label, rows)

    monkeypatch.setattr(run.cal, "rows_check", lambda label, rows: low_line_refused(label, rows)
                        if len(rows) > 2 and np.allclose(rows[-1], reach.rest(kin)) else check(label, rows))
    assert program.home(run.cal)
    parted = rig.goals[-1]
    assert rig.views[-1] and parted[2, 3] == pytest.approx(start + program.PART_UP_M[0])


def test_camera_drift_shift_px_is_removed_from_gap_room_height_and_settle_park(tmp_path, monkeypatch):
    """BallMark measures camera drift relative to the first still where self.top was found; room(), solve() gap_m,
    height() and settle_park() must remove shift_px from tip_px so drift does not bias the measured ball height."""
    from tatbot_description import arm_model
    from tatbot_motion import station as model

    ball = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3]
    true_top = ball + [0.0, 0.0, halo.BALL_RADIUS_M]
    fix = station.StationFix("xarm", PALETTE, ball, "2026-10-02T20:00:00Z", "overhead_tag")
    nominal = sweep.nominal_camera(PALETTE, repo_root(None) / "urdf" / "merged_palette_v9.urdf")
    xarm = arm_model.load("ufactory-xarm7")
    # Synthetic kinematics: joints[:3] = mount translation, joints[6] = joint-7 roll about tool_mount z.
    base_rot = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]

    class FakeKin:
        arm = "xarm"
        arm_model = xarm
        revolute = xarm.arm_index

        def frame(self, q, name):
            q = np.asarray(q, float)
            c, s = math.cos(q[6]), math.sin(q[6])
            rot = base_rot @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            out = np.eye(4)
            out[:3, :3], out[:3, 3] = rot, q[:3]
            return out

        def fk(self, q):
            m = self.frame(q, "xarm/tool_mount")
            out = m.copy()
            out[:3, 3] = m[:3, 3] + m[:3, :3] @ TIP0
            return out

    fake_kin = FakeKin()
    cal = SimpleNamespace(kin=fake_kin, repo=repo_root(None), tip0=TIP0, arm="xarm", run=SimpleNamespace(dir=tmp_path),
                          halo=datasheet_halo("lutin-3rl-bugpin"), say=lambda text: None, log=lambda name, row: None)
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin")
    run.top = nominal.project(true_top)[0]
    run.scale = 1.0

    def q_for(tcp_xyz, roll=0.0):
        c, s = math.cos(roll), math.sin(roll)
        rot = base_rot @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return np.array([*(np.asarray(tcp_xyz, float) - rot @ TIP0), 0.0, 0.0, 0.0, roll])

    drift = np.array([12.0, 30.0])   # ~0.5 mm vertical camera drift between the first still and the park still
    park_tcp = true_top + [0.0, 0.0, sweep.PARK_OVER_M]
    q_park = q_for(park_tcp, 0.0)
    run.q_park = q_park
    park_row = {"label": "park", "kind": "park", "q": q_park.tolist(),
                "tip_px": (nominal.project(park_tcp)[0] + drift).tolist(),
                "tip_by": "focus", "shift_px": drift.tolist()}
    # 1) room() must recover PARK_OVER_M despite the 30 px drift
    run.holds = [park_row]
    assert run.room() == pytest.approx(sweep.PARK_OVER_M, abs=1e-4)

    # 2) solve() must report gap_m == PARK_OVER_M and ball_top_z_m == true_top[2] despite the park's drift
    rows = [park_row]
    for label, delta in (("+across", PALETTE[:3, 1]), ("-across", -PALETTE[:3, 1]),
                         ("up", np.array([0.0, 0.0, 1.0])), ("away", -PALETTE[:3, 0])):
        q = q_for(park_tcp + sweep.SHIFT_M * delta, 0.0)
        rows.append({"label": f"shift {label}", "kind": "shift", "q": q.tolist(),
                     "tip_px": (nominal.project(fake_kin.fk(q)[:3, 3])[0] + drift).tolist(),
                     "tip_by": "focus", "shift_px": drift.tolist()})
    for deg in (-36, -12, 12, 36):
        q = q_for(park_tcp, math.radians(deg))
        rows.append({"label": f"turn {deg:+d}", "kind": "turn", "q": q.tolist(),
                     "tip_px": (nominal.project(fake_kin.fk(q)[:3, 3])[0] + drift).tolist(),
                     "tip_by": "focus", "shift_px": drift.tolist()})
    out, _, _ = run.solve(rows)
    assert out["gap_m"] == pytest.approx(sweep.PARK_OVER_M, abs=1e-4)
    assert out["ball_top_z_m"] == pytest.approx(true_top[2], abs=1e-4)

    # 3) height() must write true ball z despite the park's drift
    touch_file = tmp_path / "station-touch-xarm.json"
    monkeypatch.setattr(model, "touch_path", lambda arm: touch_file)
    model.StationTouch("xarm", "lutin-3rl-bugpin", ball.copy(), base_rot, TIP0, [0.0] * 7,
                       fix, "touch", "2026-10-22T20:00:00Z").write()
    monkeypatch.setattr(sweep.program, "_preflight", lambda c: None)
    monkeypatch.setattr(run, "park", lambda: None)
    run.holds = [park_row]
    assert run.height() == 0
    assert model.load_touch("xarm").ball[2] == pytest.approx(ball[2], abs=1e-4)

    # 4) settle_park() must remove drift on lower sighting and park still so it parks at PARK_OVER_M and passes drop check
    run2 = sweep.Sweep(cal, fix, "lutin-3rl-bugpin")
    run2.top = nominal.project(true_top)[0]
    run2.cal.rig = SimpleNamespace(joints=lambda: q_park)
    sighting = halo.tool_pose(true_top + [0.0, 0.0, sweep.SIGHT_OVER_M], 0.0)
    over = sighting.copy()
    over[2, 3] += sweep.SIGHT_STEP_M
    stills = iter([
        {"label": "sight", "kind": "sight", "pose": over.tolist(), "q": q_for(over[:3, 3]).tolist(),
         "tip_px": nominal.project(over[:3, 3])[0].tolist(), "tip_by": "focus", "shift_px": [0.0, 0.0]},
        {"label": "sight", "kind": "sight", "pose": sighting.tolist(), "q": q_for(sighting[:3, 3]).tolist(),
         "tip_px": (nominal.project(sighting[:3, 3])[0] + drift).tolist(), "tip_by": "focus", "shift_px": drift.tolist()},
    ])
    monkeypatch.setattr(run2, "take_empty", lambda pose: None)
    monkeypatch.setattr(run2, "move", lambda label, pose: None)
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda k, p, q: q_for(p[:3, 3]))

    def fake_still(label, kind, pose):
        if kind == "park":
            return {"label": label, "kind": kind, "pose": pose.tolist(), "q": q_for(pose[:3, 3]).tolist(),
                    "tip_px": (nominal.project(pose[:3, 3])[0] + drift).tolist(),
                    "tip_by": "focus", "shift_px": drift.tolist()}
        return next(stills)

    monkeypatch.setattr(run2, "still", fake_still)
    # step_seen compares raw upper (drift 0) and lower (drift `drift`), so raw feature motion includes +drift
    monkeypatch.setattr(run2, "step_seen",
                        lambda r: nominal.project(sighting[:3, 3])[0] + drift - nominal.project(over[:3, 3])[0])
    parked_pose = run2.settle_park(over, sighting)
    assert run2.scale == pytest.approx(1.0, abs=1e-3)
    assert parked_pose[2, 3] == pytest.approx(true_top[2] + sweep.PARK_OVER_M, abs=1e-4)


@pytest.mark.parametrize("fault", ["upper", "lower", "park", "misread"])
def test_park_checks_the_ball_reference_and_the_measured_drop(fault, monkeypatch):
    # The pen stays in focus. A ball patch goes unread or the park tip is mislocated.
    run = sweep.Sweep.__new__(sweep.Sweep)
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda *args: None)
    camera = sweep.nominal_camera(PALETTE, repo_root(None) / "urdf" / "merged_palette_v9.urdf")
    ball = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3]
    run.camera, run.top = camera, camera.project(ball)[0]
    run.yaw = 0.0
    run.kin = None
    run.cal = SimpleNamespace(rig=SimpleNamespace(joints=lambda: None), say=lambda text: None)
    run.tip = lambda q: q
    moves = []
    run.take_empty = lambda pose: None
    run.move = lambda label, pose: moves.append(label)
    run.raise_station = lambda delta: setattr(run, "station_lift", delta)

    def at(height):
        return halo.tool_pose(ball + [0.0, 0.0, height], 0.0)

    lower, upper = at(sweep.SIGHT_OVER_M), at(sweep.SIGHT_OVER_M + sweep.SIGHT_STEP_M)
    run.park_pose = lambda yaw: at(sweep.PARK_OVER_M + run.station_lift)
    shifts = {"upper": [0.0, 28.0], "lower": [0.0, 12.0], "park": [0.0, 12.0]}
    labels = iter(shifts)

    def still(label, kind, pose):
        which = next(labels)
        tip = pose[:3, 3]
        # With the longer tool the lower sighting is already only 5.9 mm above the ball.
        actual_tip = tip - [0.0, 0.0, 0.0141] if fault == "upper" else tip
        if which == "park" and fault == "misread":
            actual_tip = tip + [0.0, 0.0, 0.0015]
        return {"label": label, "tip_px": (camera.project(actual_tip)[0] + shifts[which]).tolist(),
                "tip_by": "focus", "q": tip, "shift_px": None if which == fault else shifts[which]}

    run.still = still
    run.step_seen = lambda rows: np.subtract(rows[1]["tip_px"], rows[0]["tip_px"])
    reason = "sighting misread" if fault == "misread" else "ball.*not tracked"
    with pytest.raises(RuntimeError, match=reason):
        run.settle_park(upper, lower)
    assert moves == (["sight", "park"] if fault in ("park", "misread") else ["sight"])


def test_two_tilt_leave_one_out_keeps_length_free_instead_of_freezing_tip0(tmp_path):
    """When a sweep has two tilts (the minimum for length_measured), leaving one tilt out still leaves one tilt that
    determines tip length; freezing z at tip0 would report the whole length shift as leave-one-out error."""
    from tatbot_description import arm_model

    ball = (PALETTE @ [0.0, 0.0, 0.0556, 1.0])[:3]
    true_tip = TIP0 + np.array([0.0004, -0.0007, -0.0126])
    fix = station.StationFix("xarm", PALETTE, ball, "2026-10-02T20:00:00Z", "overhead_tag")
    nominal = sweep.nominal_camera(PALETTE, repo_root(None) / "urdf" / "merged_palette_v9.urdf")
    truth = nominal.moved([0.012, -0.008, 0.012, 0.002, -0.001, 0.004])
    truth = sweep.Camera(truth.R, truth.T, nominal.f * 1.05, nominal.c + [30.0, -20.0])
    xarm = arm_model.load("ufactory-xarm7")
    park = halo.tool_pose(ball + [0.0, 0.0, halo.BALL_RADIUS_M + sweep.PARK_OVER_M], math.radians(30.0))

    def mount_for(tcp_pose):
        m = tcp_pose.copy()
        m[:3, 3] = tcp_pose[:3, 3] - tcp_pose[:3, :3] @ TIP0
        return m

    mounts, specs = [mount_for(park)], [("park", "park")]
    for label, step in (("+across", PALETTE[:3, 1]), ("-across", -PALETTE[:3, 1]),
                        ("up", np.array([0.0, 0.0, 1.0])), ("away", -PALETTE[:3, 0])):
        p = park.copy()
        p[:3, 3] += sweep.SHIFT_M * np.asarray(step)
        mounts.append(mount_for(p))
        specs.append((f"shift {label}", "shift"))
    for deg in (-36, -12, 12, 36):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        m = mount_for(park).copy()
        m[:3, :3] = m[:3, :3] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        mounts.append(m)
        specs.append((f"turn {deg:+d}", "turn"))
    for deg in (-6, 6):
        p = sweep.Sweep.tilted(SimpleNamespace(fix=SimpleNamespace(base_from_palette=PALETTE)), park, deg)
        mounts.append(mount_for(p))
        specs.append((f"tilt {deg:+d}", "tilt"))

    class IndexedKin:
        arm = "xarm"
        arm_model = xarm
        revolute = xarm.arm_index

        def frame(self, q, name):
            if np.allclose(q, xarm.rest):
                return mount_for(park)
            if abs(q[6] - round(q[6])) > 1e-6:
                c, s = math.cos(q[6]), math.sin(q[6])
                m = mount_for(park).copy()
                m[:3, :3] = m[:3, :3] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                return m
            return mounts[int(round(q[0]))]

    cal = SimpleNamespace(kin=IndexedKin(), repo=repo_root(None), tip0=TIP0, arm="xarm",
                          run=SimpleNamespace(dir=tmp_path), halo=datasheet_halo("lutin-3rl-bugpin"))
    run = sweep.Sweep(cal, fix, "lutin-3rl-bugpin")
    run.q_park = np.zeros(7)
    uv = truth.project(np.array(mounts)[:, :3, :3] @ true_tip + np.array(mounts)[:, :3, 3])
    rows = [{"label": label, "kind": kind, "q": [float(i), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
             "tip_px": p.tolist(), "tip_by": "focus", "shift_px": [0.0, 0.0]}
            for i, ((label, kind), p) in enumerate(zip(specs, uv, strict=True))]
    out, held, moved = run.solve(rows)
    assert out["length_measured"] is True
    assert np.linalg.norm(np.subtract(out["tip_m"], true_tip)) < 1e-4
    assert max(held.values()) < 1e-4 and max(moved.values()) < 1e-4


def test_sweep_imports_the_selected_checkouts_logger_before_reading_station(tmp_path, monkeypatch):
    import sys

    lib = str(repo_root(None) / "scripts" / "lib")
    monkeypatch.syspath_prepend(lib)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "tatbot_runlog.py").write_text('raise ImportError("logger from another checkout")')
    monkeypatch.delitem(sys.modules, "tatbot_runlog", raising=False)
    monkeypatch.setattr(sweep, "fitted_tool", lambda *_: (SimpleNamespace(tool_id="test"), None))
    missing = tmp_path / "missing-station.json"
    args = SimpleNamespace(arm="xarm", tool=None, station=str(missing))

    with pytest.raises(FileNotFoundError) as error:
        sweep.run(args)
    assert error.value.filename == str(missing)


def test_sweep_run_finalizes_run_log_when_rig_fails(tmp_path, monkeypatch, capsys):
    """If Rig() fails after tatbot_runlog.init, sweep.run must finalize the run log and report ok=False."""
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import program

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(sweep, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(program, "touched_fix", lambda cal, fix, tid, camera_height=False: fix)
    monkeypatch.setattr(program, "place_station", lambda cal, fix: None)
    monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, height=False, yaw=None)
    assert sweep.run(args) == 1
    assert finalized == [(1, "fail")]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False


def test_sweep_run_finalizes_run_log_when_setup_fails(tmp_path, monkeypatch):
    """If equip/touched_fix/place_station raises after open_run_log, sweep.run must still finalize the run log."""
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import program

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(sweep, "fitted_tool",
                        lambda *a: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a: None)
    monkeypatch.setattr(program, "touched_fix", lambda *a, **k: (_ for _ in ()).throw(ValueError("corrupt touch")))
    finalized = []
    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, height=False, yaw=None)
    with pytest.raises(ValueError, match="corrupt touch"):
        sweep.run(args)
    assert finalized == [(1, "fail")]


def test_height_refuses_missing_station_touch_before_moving_the_arm(tmp_path, monkeypatch):
    """Sweep.height() must check for an existing station touch before preflight or parking the arm over the ball."""
    from tatbot_motion import station as model

    monkeypatch.setattr(model, "touch_path", lambda arm: tmp_path / "missing-touch.json")
    run = sweep.Sweep.__new__(sweep.Sweep)
    run.cal = SimpleNamespace(arm="xarm")
    monkeypatch.setattr(sweep.program, "_preflight", lambda cal: pytest.fail("preflight ran without a station touch"))
    run.park = lambda: pytest.fail("arm parked without a station touch")
    with pytest.raises(station.StaleStationError, match="has not been touched"):
        run.height()


def test_measure_needle_reach_detects_running_needle_extension_and_ignores_stopped():
    """Diffing a running park still against a stopped still cancels the tube and background and measures the needle
    extension past tip_px along down; identical stills (machine off) return None."""
    px = 60000.0   # 60 px/mm
    h, w = 800, 400
    tip_px = np.array([200.0, 200.0])
    down = np.array([0.0, 1.0])
    still_off = np.full((h, w, 3), 180, dtype=np.uint8)
    # Draw static plastic tube above tip_px
    still_off[:200, 170:230] = 60
    assert sweep.measure_needle_reach(still_off, still_off.copy(), tip_px, down, px) is None
    # Draw 2.2 mm stroking needle bundle below tip_px (2.2 mm * 60 px/mm = 132 px)
    still_on = still_off.copy()
    still_on[205:332, 190:210] = 40
    reach = sweep.measure_needle_reach(still_off, still_on, tip_px, down, px)
    assert reach is not None and reach == pytest.approx(0.0022, abs=0.00015)
    # Dark background below 1.0 mm masks dark steel needles: must return None rather than a truncated 1.0 mm reach.
    dark_bg_off = still_off.copy()
    dark_bg_off[260:, :] = 40
    dark_bg_on = dark_bg_off.copy()
    dark_bg_on[205:332, 190:210] = 40
    assert sweep.measure_needle_reach(dark_bg_off, dark_bg_on, tip_px, down, px) is None


def test_fit_soft_l1_resists_single_still_outlier_and_report_flags_it(kin):
    """A single 50-px clear-nozzle misread on one turn still must not pull sweep.fit past 0.25 mm, and _report flags
    any leave-one-out residual over 0.45 mm."""
    true_tip = np.array([0.0025, -0.0020, 0.074])
    cam = sweep.Camera(
        R=np.eye(3), T=np.array([0.0, 0.0, 0.125]), f=7500.0, c=np.array([2300.0, 1700.0]),
    )
    mounts = []
    for dx, dy, dz in ((0.0, 0.0, 0.0), (0.003, 0.0, 0.0), (-0.003, 0.0, 0.0), (0.0, 0.003, 0.0), (0.0, 0.0, 0.003)):
        m = np.eye(4)
        m[:3, 3] = [dx, dy, dz]
        mounts.append(m)
    for deg in (-30, -24, -18, -12, -6, 0, 6, 12, 18, 24, 30):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        m = np.eye(4)
        m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        mounts.append(m)
    for deg in (-12, -6, 6, 12):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        m = np.eye(4)
        m[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        mounts.append(m)
    uv = np.array([sweep.seen_end(cam, [m], true_tip, 0.0)[0][0] for m in mounts])
    uv_corrupt = uv.copy()
    uv_corrupt[14] += np.array([55.0, -5.0])   # single 55-px clear-nozzle glitch on turn +24
    tip_fit, _, _, _ = sweep.fit(mounts, uv_corrupt, np.array([0.0, 0.0, 0.074]), cam, length=True)
    assert np.linalg.norm(tip_fit - true_tip) < 0.00025
    rep = sweep._report(
        "test-run",
        {"tip_m": true_tip.tolist(), "sigma": {"tip_m": [0.0001, 0.0001, 0.0001]}, "length_leak": [0.0, 0.0],
         "length_measured": True, "stills": {"shift": 4, "turn": 11, "tilt": 4}, "yaw_deg": 0.0,
         "rms_m": {"image": 0.0002}, "px_per_m": 60000.0, "camera_m": 0.125, "joints_1_6_moved_rad": 0.0, "drift_px": 0.0,
         "park": {"gap_m": 0.005, "ball_top_z_m": 0.068}},
        {"turn +0": 0.0001, "turn +24": 0.00062},
        {"turn +0": 0.0001, "turn +24": 0.0008},
        np.array([0.0, 0.0, 0.074]),
    )
    assert "outliers (>0.45 mm, downweighted by soft_l1): turn +24 0.620 mm" in rep
