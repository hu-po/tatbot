"""Fit the xArm tool tip from synthetic sweep stills."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import halo, reach, ready, station, sweep
from tatbot_description import repo_root, robot_description
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import Kinematics
from test_program import datasheet_halo

PALETTE = rpy_matrix([0.17439, 0.36087, 0.03475], [0.0, 0.0, math.atan2(0.883072, -0.469238)])   # the fix
V9 = repo_root(None) / "urdf/merged_palette_v9.urdf"   # the palette with caps and the probe-ball camera
TIP0 = np.array([0.00002, -0.002674, 0.074495])   # synthetic nominal tip in the xArm tool mount
TURNS = sweep.ON_AXIS_TURNS_DEG


@pytest.fixture(autouse=True)
def v9_camera(monkeypatch):
    """These recorded-camera cases are merged palette v9's probe-ball camera, whichever palette is fitted."""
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
    cal.motion, cal.bodies, cal.posts, cal.guard, cal.world_from_here, cal.tip0 = load_motion(), [], [], None, None, TIP0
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


SIGHTINGS = 4   # goals before the park: over the sighting, the reference still over it and back, the sighting
DEPTH_OF_FIELD_M = 0.0032   # the tube stood sharp 3 mm off the ball's plane (the "away" shift) and blurred 3.5 mm


def test_no_turn_is_sent_when_the_parks_still_shows_the_ball_too_near(kin, tmp_path, monkeypatch):
    # An observed 6 mm park is too close to send any turn when the clearance is 7 mm.
    monkeypatch.setattr(sweep, "TURN_CLEAR_M", 0.007)
    run = _sweep(kin, tmp_path, monkeypatch, TIP0)
    with pytest.raises(RuntimeError, match="no turn sent"):
        run.run()
    assert len(run.cal.rig.goals) == SIGHTINGS + 5 and not any(row["kind"] == "turn" for row in run.holds)
