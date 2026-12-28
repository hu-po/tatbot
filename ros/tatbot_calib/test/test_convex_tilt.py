"""Guarded vertical contact simulation with an unknown lens seat and displaced station."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq
from tatbot_calib import convex_lens, convex_plan, convex_reference, convex_tilt, halo, program
from tatbot_motion import load_motion, probe_travel_m, station
from tatbot_motion.testing import fit_palette

REPO = Path(__file__).resolve().parents[3]
FIX = np.array([0.386, -0.161, -0.133])
TIP = np.array([0.002, -0.001, 0.088])


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(Bench, "run", SimpleNamespace(dir=tmp_path), raising=False)
    monkeypatch.setattr(convex_reference, "read_pair", lambda cal: cal.optical_ball)


class Bench:
    """Contact with the extruded circular scan arc at the current elevation.

    Synthetic q stores the mount transform. Find the first intersection on the
    commanded vertical line, without assuming it occurs at the requested offset.
    """
    def __init__(self, extension, *, noise=0., seed=0, bias=None, displacement=(-.005, -.0024, -.003)):
        raw = yaml.safe_load((REPO / "config/tools/eagleview-dual-convex.yaml").read_text())
        self.halo = convex_lens.ConvexLens.from_datasheet(raw["calibration"], raw["profile"])
        self.motion = load_motion()
        self.tip0, self.ball = TIP, FIX.copy()
        self.true_tip = TIP + [.0004, -.0003, extension]
        self.true_ball = FIX + displacement
        self.rx, self.ry = .0435, .025
        self.seed, self.noise, self.bias = np.random.default_rng(seed), noise, bias or {}
        self.heading = np.radians(-15)
        self.floor_z = FIX[2] - .007
        self.kin = SimpleNamespace(fk=self.fk, frame=lambda q, name: q)
        self.contacts = []
        self.arm, self.tool_id, self.say = "xarm", "eagleview-dual-convex", print
        self.fix = SimpleNamespace(ball=FIX.copy(), detail={}, as_dict=lambda: {})
        self.installed = {"source": "fixture"}
        self.optical_ball = {"unavailable": "no reference"}
        self.rig = SimpleNamespace(joints=lambda: halo.tool_pose(FIX + [0., 0., .2], self.heading))
        self.previews = []
        self.lateral_cap_m = self.motion["probe"]["lateral_cap_m"]
        self.clearance_m = self.motion["probe"]["clearance_m"]

    check_touch = program.Calibration.check_touch

    def way_check(self, label, poses, q):
        assert q is not None
        self.previews.append(poses)
        mount = poses[-1].copy()
        mount[:3, 3] -= mount[:3, :3] @ self.tip0
        return mount

    lowest = program.Calibration.lowest
    floor_check = program.Calibration.floor_check

    def wall_floor(self):
        return self.halo.wall_radius_m

    def zones(self):
        return []

    def fk(self, q):
        tcp = q.copy()
        tcp[:3, 3] += q[:3, :3] @ self.tip0
        return tcp

    def touch(self, plan, group, retries):
        assert retries == (0.,)
        np.testing.assert_array_equal(plan.direction, [0., 0., -1.])
        cap = probe_travel_m(plan.direction, plan.prior_m, self.motion)
        assert cap <= self.motion["touch"]["max_travel_m"] + 1e-9
        mount = plan.start.copy()
        rot = mount[:3, :3]
        mount[:3, 3] -= rot @ self.tip0
        rx, ry = self.rx + halo.BALL_RADIUS_M, self.ry + halo.BALL_RADIUS_M

        def local(d):
            return rot.T @ (self.true_ball - mount[:3, 3] - d * plan.direction) - self.true_tip

        def gap(d):
            x, y, z = local(d)
            return x*x + (z + self.rx + ry - np.sqrt(ry*ry - y*y))**2 - rx*rx

        assert gap(0.) > 0.
        if gap(cap) > 0.:
            return None
        travel = brentq(gap, 0., cap)
        x, y, _ = local(travel)
        assert abs(x) < self.halo.lens_chord_x_m / 2 and abs(y) < self.halo.lens_width_y_m / 2
        mount[2, 3] -= travel + self.seed.normal(0., self.noise) + self.bias.get(group, 0.)
        self.contacts.append(convex_lens.ApexContact(plan.kind, mount, group, plan.label))
        return {"tripped": True, "message": "touched", "joints": mount}


@pytest.mark.parametrize("extension", [.012, .017])
def test_recovers_shifted_apex_and_ball_without_height_prior(extension):
    bench = Bench(extension)
    result = convex_tilt.acquire(bench, lambda q: q)
    np.testing.assert_allclose(result.fit.tip, bench.true_tip, atol=1e-7)
    np.testing.assert_allclose(result.fit.ball, bench.true_ball, atol=1e-7)
    assert result.fit.lens_radius_x_m == pytest.approx(bench.rx, abs=1e-7)
    assert result.as_dict()["fit"]["length_measured"]
    assert len(result.moved) == 8 and max(result.held.values()) < 1e-7
    assert len(result.fit.residuals_m) == 48
    assert [group for group in dict.fromkeys(c.group for c in bench.contacts) if "/" in group] == [
        "convex +0/+0", "convex +0/+22", "convex -30/+0", "convex -30/-22",
        "convex +30/+0", "convex +30/+22", "convex +60/+0", "convex +60/-22"]
    upright = [c for c in bench.contacts if c.group.endswith("/+0")]
    with pytest.raises(ValueError, match="inclined"):
        convex_tilt.measure(bench.halo, upright, lambda q: q, tip0=TIP, ball0=FIX)
    assert not result.fit.as_dict()["length_measured"]  # no independent verification on a bare fit


def _stage(bench, tmp_path, monkeypatch, *, station_only=False, tilts=False, reversed_palette=False, verify=False):
    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    fit_palette(monkeypatch, "ultrasound_palette_v1")   # the convex probe's
    bench.repo = REPO
    bench.guard, bench.world_from_base, bench.mount_in_tcp = object(), np.eye(4), np.eye(3)
    bench.run, bench.arm, bench.say = SimpleNamespace(dir=tmp_path), "xarm", print
    bench.posts = [SimpleNamespace(xy=(0., 0.), top_m=1., radius_m=.02)]
    monkeypatch.setattr(Bench, "station_now", program.Calibration.station_now, raising=False)
    monkeypatch.setattr(Bench, "zones", program.Calibration.zones)
    offset = station.ball_in_palette(REPO / "urdf/ultrasound_palette_v1.urdf")
    orientation = np.eye(4) if reversed_palette else np.diag([-1., -1., 1., 1.])
    pose = station.anchored(orientation, FIX, offset)
    fix = station.StationFix(bench.arm, pose, FIX.copy(), "today", "overhead_tag", rinse=np.eye(4))
    args = SimpleNamespace(station="fix", tool="eagleview-dual-convex", touch_path=str(tmp_path / "live"),
                           station_only=station_only, convex_tilts=tilts, verify_convex=verify)
    return program._stages_convex_lens(bench, fix, args)


@pytest.mark.parametrize("station_only", [True, False])
def test_upright_uses_installed_length_and_complete_arcs(tmp_path, monkeypatch, station_only):
    bench = Bench(.003)
    assert _stage(bench, tmp_path, monkeypatch, station_only=station_only) == 0
    assert (tmp_path / "live").is_file()
    candidate = tmp_path / "candidate.json"
    assert candidate.exists() == (not station_only)
    assert len(bench.contacts) == 9 + (7 if station_only else 28)
    if not station_only:
        result = json.loads(candidate.read_text())
        assert not result["fit"]["length_measured"]
        np.testing.assert_allclose(result["fit"]["tip_m"], [*bench.true_tip[:2], TIP[2]], atol=.00005)


@pytest.mark.parametrize("station_only,tilts", [(True, False), (False, False), (False, True)])
def test_convex_places_every_obstacle_before_first_contact(tmp_path, monkeypatch, station_only, tilts):
    bench = Bench(.015)

    def early(*args):
        names = {part[0] for part in bench.zones()}
        assert "overhead_post" in names and len(names) > len(bench.holder) + 1
        assert bench.holder and all(part[0] in names for part in bench.holder)
        return {"tripped": True, "message": "touched before the slow leg"}

    bench.touch = early
    assert _stage(bench, tmp_path, monkeypatch, station_only=station_only, tilts=tilts) == 1
    assert not list(tmp_path.iterdir())


def test_incomplete_last_yaw_preserves_live_touch_and_writes_no_candidate(tmp_path, monkeypatch):
    bench = Bench(.003)
    touch = bench.touch
    bench.touch = lambda plan, group, retries: None if group == "convex +60/+0" else touch(plan, group, retries)
    live = tmp_path / "live"
    live.write_text("unchanged")
    assert _stage(bench, tmp_path, monkeypatch) == 1
    assert len(bench.contacts) == 9 + 3 * 7
    assert live.read_text() == "unchanged" and not (tmp_path / "candidate.json").exists()


def test_noise_and_independent_verification(tmp_path, monkeypatch):
    bench = Bench(.015, noise=.0001, seed=2)
    assert _stage(bench, tmp_path, monkeypatch, tilts=True) == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["fit"]["length_measured"]
    assert abs(candidate["fit"]["tip_m"][2] - bench.true_tip[2]) < .0015
    assert candidate["held_out_rms_m"]["verification"] < .0006
    assert not (tmp_path / "live").exists()


@pytest.mark.parametrize("group", ["convex +30/+22", "convex verification"])
def test_pose_dependent_error_cannot_pass(group, tmp_path):
    bench = Bench(.015, bias={group: .002})
    with pytest.raises(ValueError, match="held out|poorly determined|verification"):
        convex_tilt.acquire(bench, lambda q: q)
    audit = json.loads((tmp_path / "convex-poses.json").read_text())
    assert audit["diagnostic_only"] and len(audit["poses"]) == 8
    assert "convex verification" not in audit["poses"]
    assert not (tmp_path / "candidate.json").exists()


def test_early_strike_or_route_refusal_stops_collection():
    bench = Bench(.015)
    bench.touch = lambda *args: {"tripped": True, "message": "touched before the slow leg"}
    with pytest.raises(ValueError, match="expected slow"):
        convex_tilt.acquire(bench, lambda q: q)

    def refused(*args):
        raise RuntimeError("no plan")

    bench.touch = refused
    with pytest.raises(RuntimeError, match="no plan"):
        convex_tilt.acquire(bench, lambda q: q)


def test_no_wake_for_wrong_contact_model(monkeypatch):
    monkeypatch.setattr(program, "fitted_tool", lambda *args: (object(), object()))
    assert program.main(["check-tool", "--convex-tilts"]) == 3


def test_extension_check_accounts_for_lateral_swing():
    bench = Bench(.015)
    plans = convex_tilt.arc(bench.halo, bench.heading, 0., -22., FIX, [0., 0., .015])
    plan = plans[2]
    axis = plan.start[:3, 2]
    outward = np.array([*axis[:2], 0.])
    outward /= np.linalg.norm(outward)
    end = plan.start[:3, 3] + plan.prior_m * plan.direction
    obstacle = end + (bench.wall_floor() + .009) * outward
    bench.zones = lambda: [("test post", obstacle, .001, True)]
    convex_tilt._check_extension(bench, [plan], 0.)
    with pytest.raises(ValueError, match="test post"):
        convex_tilt._check_extension(bench, [plan], .015)


@pytest.mark.parametrize("direction", [[0., 0., -1.], [1., 0., 0.], [.8, 0., -.6]])
def test_plan_uses_executor_travel_and_retains_keep_out_margin(direction):
    motion = load_motion()
    plan = halo.TouchPlan("apex_arc", "test", np.eye(4), np.array(direction), .015)
    distance = probe_travel_m(plan.direction, .019, motion)
    assert plan.travel_m(motion, .004) == pytest.approx(distance)
    assert plan.envelope_m(motion, .004) == pytest.approx(max(.019 + halo.KEEP_OUT_CAP_M, distance))
    assert plan.travel_m(motion, .050) == motion["touch"]["max_travel_m"]


def test_reversed_palette_blocks_inclined_arc(tmp_path, monkeypatch, capsys):
    bench = Bench(.015)
    assert _stage(bench, tmp_path, monkeypatch, tilts=True, reversed_palette=True) == 1
    assert not bench.contacts
    assert "would meet palette_tag" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_station_after_adoption_can_find_ball_below_camera_prior():
    bench = Bench(0.)
    bench.true_tip = TIP.copy()
    located, candidate = convex_tilt.upright(bench, lambda q: q, station_only=True)
    assert candidate is None
    np.testing.assert_allclose(located.ball, bench.true_ball, atol=.00005)


def test_common_inclined_trigger_error_fails_arc_shape_check():
    bias = {convex_tilt.limits.group_name(y, t): .0003 for y, t in convex_tilt.limits.HEADINGS}
    with pytest.raises(ValueError, match="mean miss per pose"):
        convex_tilt.acquire(Bench(.015, bias=bias), lambda q: q)


@pytest.mark.parametrize("options", [{"verify": True}, {"station_only": True}, {}])
def test_height_mismatch_stops_at_first_hit(tmp_path, monkeypatch, options):
    bench = Bench(.015)
    assert _stage(bench, tmp_path, monkeypatch, **options) == 1
    assert len(bench.contacts) == 1
    report = json.loads((tmp_path / "convex-check.json").read_text())
    assert .011 < report["height_offset_m"] < .012
    assert "overhead" in report["refusal"] and not report["screen_passed"]
    assert not (tmp_path / "live").exists() and not (tmp_path / "candidate.json").exists()


def test_short_screen_only(tmp_path, monkeypatch):
    bench = Bench(0., displacement=(0., 0., 0.))
    bench.optical_ball = {"ball_m": bench.true_ball.tolist()}
    assert _stage(bench, tmp_path, monkeypatch, verify=True) == 0
    assert len(bench.contacts) == 3
    report = json.loads((tmp_path / "convex-check.json").read_text())
    assert report["screen_passed"]
    assert report["independent_check"]["length_m"] == pytest.approx(TIP[2], abs=1e-5)
    assert not (tmp_path / "live").exists() and not (tmp_path / "candidate.json").exists()


def test_wrist_reference_exposes_compensating_errors(tmp_path, monkeypatch):
    bench = Bench(.003, displacement=(0., 0., -.003))
    bench.optical_ball = {"ball_m": bench.true_ball.tolist()}
    assert _stage(bench, tmp_path, monkeypatch, verify=True) == 1
    report = json.loads((tmp_path / "convex-check.json").read_text())
    assert report["installed"]["source"]
    assert "wrist" in report["refusal"]
    assert report["independent_check"]["minus_installed_m"] == pytest.approx(.003, abs=1e-5)


def test_verification_arc_ik_failure_costs_no_contacts(tmp_path, monkeypatch):
    bench = Bench(.015)
    solve = bench.way_check

    def no_last_arc(label, poses, q):
        if np.isclose(poses[0][2, 2], -np.cos(np.radians(convex_tilt.limits.VERIFY_TILT_DEG))):
            raise RuntimeError("verification unreachable")
        return solve(label, poses, q)

    bench.way_check = no_last_arc
    assert _stage(bench, tmp_path, monkeypatch, tilts=True) == 1
    assert bench.preview_only and bench.previews and not bench.contacts


def test_verify_rejects_nonrepeatable_contacts(tmp_path, monkeypatch):
    bench = Bench(0., displacement=(0., 0., 0.))
    touch = bench.touch

    def inconsistent(plan, group, retries):
        if len(bench.contacts) == 2:
            bench.bias[group] = .001
        return touch(plan, group, retries)

    bench.touch = inconsistent
    assert _stage(bench, tmp_path, monkeypatch, verify=True) == 1
    report = json.loads((tmp_path / "convex-check.json").read_text())
    assert "repeat" in report["refusal"] and not report["screen_passed"]


def test_verify_requires_installed_fit_before_wake(monkeypatch):
    import tool_spec

    lens = Bench(0.).halo
    monkeypatch.setattr(program, "fitted_tool", lambda *args: (object(), lens))
    monkeypatch.setattr(tool_spec, "read_workspace", lambda repo: {"xarm": {}})
    assert program.main(["check-tool", "--verify-convex"]) == 3

def test_refused_rehearsal_lands_without_a_probe_lift(monkeypatch):
    actions = []
    rig = SimpleNamespace(land=lambda clear: actions.append(("land", clear)), close=lambda: actions.append("close"))
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    monkeypatch.setattr(program, "home", lambda cal: True)
    program.close_rig(SimpleNamespace(rig=rig, preview_only=True, stuck=False))
    assert actions == [("land", True), "close"]


def test_inclined_fit_with_unreachable_station_is_diagnostic_only(tmp_path, monkeypatch):
    bench = Bench(.017, displacement=(-.003, -.002, -.0065))
    assert _stage(bench, tmp_path, monkeypatch, tilts=True) == 1
    report = json.loads((tmp_path / "convex-station-replay.json").read_text())
    assert len(report["mount_z_rows"]) == 4
    assert report["offsets_m"]["fitted ball"] == pytest.approx(-.0065, abs=1e-6)
    assert all(d < -station.FIX_HEIGHT_M for d in report["offsets_m"].values())
    assert not (tmp_path / "candidate.json").exists() and not (tmp_path / "live").exists()


def test_station_replay_uses_mount_rotation_and_rounded_tip():
    limits = convex_tilt.limits
    row = [.01, 0., -float(np.sqrt(.9999)), -.05]
    replay = {"overhead_ball_z_m": -.130, "mount_z_rows": {
        limits.group_name(y, 0.): row for y, _ in limits.HEADINGS}}
    offsets = limits.station_offsets(replay, [.005, 0., .0800004], [.4, 0., -.13])
    assert offsets["convex +0/+0"] == pytest.approx(
        .01*.005 - np.sqrt(.9999)*.08 - .05 - halo.BALL_RADIUS_M + .130)


def test_each_descent_that_meets_nothing_lowers_the_palette_for_the_next(monkeypatch):
    """2026-12-27: with the palette kept at the higher of two readings, the way to the lower one met its tag plate."""
    bench = Bench(0.)
    bench.fix.detail["range_check"] = {"placement": "corners", "depth_minus_corners_m": [0., 0., -.011], "settled": False}
    seen = []
    monkeypatch.setattr(Bench, "check_touch", lambda self, plan, extra, q, preview: seen.append(self.ball[2]) or q)
    convex_plan.check_search(bench, "convex search", None)
    np.testing.assert_allclose(np.subtract(seen[-5:], FIX[2]), [0., 0., -.004, -.008, -.012], atol=1e-9)
    assert bench.ball[2] == FIX[2]     # the check moves nothing
    aimed = list(convex_plan.search(bench))
    assert aimed[-1].start[2, 3] - aimed[0].start[2, 3] < -.02 and bench.ball[2] == pytest.approx(FIX[2] - .015)
