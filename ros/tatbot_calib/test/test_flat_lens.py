"""The four light touches on a linear head's soft face, against a simulated ball, seat and lean."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tatbot_calib import convex_reference, flat_lens, halo, program
from tatbot_contracts import flat_calibration
from tatbot_motion import load_motion, probe_travel_m

REPO = Path(__file__).resolve().parents[3]
FIX = np.array([0.386, -0.161, -0.133])
TIP = np.array([0.0045, -0.0005, 0.1010])


class Bench:
    """The calibration runner's surface, over a ball that meets a flat face `length` out and leaned along the array."""
    lowest = program.Calibration.lowest
    floor_check = program.Calibration.floor_check
    check_touch = program.Calibration.check_touch

    def __init__(self, tmp_path, *, longer=0.0, lean=0.0, ball_off=(0.002, -0.001, -0.002), seen=True):
        raw = yaml.safe_load((REPO / "config/tools/eagleview-dual-linear.yaml").read_text())
        self.halo = flat_lens.FlatLens.from_datasheet(raw["calibration"], raw["profile"])
        self.motion, self.tip0, self.ball = load_motion(), TIP, FIX.copy()
        self.length, self.lean, self.true_ball = TIP[2] + longer, lean, FIX + ball_off
        self.heading, self.floor_z = np.radians(-15), FIX[2] - 0.007
        self.kin = SimpleNamespace(fk=self.fk, frame=lambda q, name: q)
        self.arm, self.tool_id, self.repo, self.said = "xarm", "eagleview-dual-linear", REPO, []
        self.say = self.said.append
        self.run = SimpleNamespace(dir=tmp_path)
        self.fix = SimpleNamespace(ball=FIX.copy(), detail={}, as_dict=lambda: {})
        self.rig = SimpleNamespace(joints=lambda: halo.tool_pose(FIX + [0.0, 0.0, 0.2], self.heading))
        self.lateral_cap_m = self.motion["probe"]["lateral_cap_m"]
        self.clearance_m = self.motion["probe"]["clearance_m"]
        self.pressed, self.overtravel, self.blocked = [], [], None
        self.optical_ball = {"ball_m": self.true_ball.tolist(), "height_sigma_m": 0.0015, "cameras_apart": 1.0,
                             "runs": ["a", "b"]} if seen else {"unavailable": "no reference"}

    def wall_floor(self):
        return self.halo.wall_radius_m

    def zones(self):
        return []

    def fk(self, q):
        out = q.copy()
        out[:3, 3] += q[:3, :3] @ self.tip0
        return out

    def way_check(self, label, poses, q=None):
        if self.blocked == label:
            raise RuntimeError(f"{label}: no way")
        mount = poses[-1].copy()
        mount[:3, 3] -= mount[:3, :3] @ self.tip0
        return mount

    def touch(self, plan, group, retries):
        assert retries == (0.0,)
        np.testing.assert_array_equal(plan.direction, [0.0, 0.0, -1.0])
        rot = plan.start[:3, :3]
        mount = plan.start.copy()
        mount[:3, 3] -= rot @ self.tip0
        x = (rot.T @ (self.true_ball - mount[:3, 3]))[0]
        at_contact = self.true_ball[2] + halo.BALL_RADIUS_M + self.length + np.tan(self.lean) * (x - TIP[0])
        travel = mount[2, 3] - at_contact
        assert travel > 0.0, "a touch starts above the ball"
        if travel > probe_travel_m(plan.direction, plan.prior_m, self.motion):
            return None
        mount[2, 3] = at_contact
        self.pressed.append(x)
        return {"tripped": True, "message": "touched", "joints": mount}


@pytest.fixture(autouse=True)
def record(monkeypatch):
    monkeypatch.setattr(convex_reference, "installed", lambda cal: {"source": f"fixture {cal.tool_id}"})


@pytest.mark.parametrize("longer", [-0.002, 0.0, 0.004])
@pytest.mark.parametrize("lean_deg", [-1.5, 0.0, 2.0])
def test_four_touches_give_the_length_and_the_lean(tmp_path, longer, lean_deg):
    bench = Bench(tmp_path, longer=longer, lean=np.radians(lean_deg))
    fit = flat_lens.acquire(bench)
    assert len(bench.pressed) == fit["contacts"] == flat_calibration.TOUCHES
    assert max(map(abs, bench.pressed)) < bench.halo.lens_chord_x_m / 2 + TIP[0]
    assert fit["lean_x_rad"] == pytest.approx(np.radians(lean_deg), abs=1e-6)
    # the middle touches met the ball where the station fix's error left it, up to 2.3 mm along a leaned face
    assert fit["length_m"] == pytest.approx(bench.length, abs=2.5e-3 * abs(np.tan(bench.lean)) + 1e-9)


def test_without_the_cameras_ball_only_the_lean_is_measured(tmp_path):
    fit = flat_lens.acquire(Bench(tmp_path, longer=0.002, lean=0.01, seen=False))
    assert "length_m" not in fit and fit["lean_x_rad"] == pytest.approx(0.01, abs=1e-6)


@pytest.mark.parametrize("label", ["x+12_y+0", "x-12_y+0"])
def test_a_blocked_end_costs_no_contact(tmp_path, label):
    bench = Bench(tmp_path)
    bench.blocked = label
    with pytest.raises(ValueError, match="no way"):
        flat_lens.acquire(bench)
    assert bench.pressed == []


class TaggedBench(Bench):
    """A palette whose tag plate stands beside the ball and moves with it."""

    def zones(self):
        return [("palette_tag", self.ball + [-0.0165, 0.0502, -0.0606], 0.045, False)]


def test_a_palette_of_two_heights_is_entered_from_its_own_contact(tmp_path):
    """2026-12-27: the ends of a palette at its higher reading were checked from the lens at its lower one."""
    bench = TaggedBench(tmp_path, ball_off=(0.0, 0.0, -0.009))
    bench.fix.detail["range_check"] = {"placement": "corners", "depth_minus_corners_m": [0.0, 0.0, -0.0106],
                                       "settled": False}
    bench.heading, bench.floor_z = np.pi / 2, FIX[2] - 0.0176
    assert flat_lens.acquire(bench)["contacts"] == flat_calibration.TOUCHES


def test_a_ball_out_of_the_search_presses_nothing(tmp_path):
    bench = Bench(tmp_path, ball_off=(0.0, 0.0, -0.040))
    with pytest.raises(ValueError, match="no contact"):
        flat_lens.acquire(bench)
    assert bench.pressed == []


def test_a_palette_the_overhead_ranges_two_ways_is_found_by_the_lens(tmp_path):
    """2026-12-27: the readings stood 11 mm apart and the ball at the lower one, past the search's end."""
    bench = Bench(tmp_path, ball_off=(0.0, 0.0, -0.011))
    with pytest.raises(ValueError, match="no contact"):
        flat_lens.acquire(bench)
    bench = Bench(tmp_path, ball_off=(0.0, 0.0, -0.011))
    bench.fix.detail["range_check"] = {"placement": "corners", "depth_minus_corners_m": [0., 0., -0.011], "settled": False}
    bench.floor_z -= 0.011   # program.place_station puts it under the lower reading
    assert flat_lens.acquire(bench)["contacts"] == flat_calibration.TOUCHES


def test_a_ball_the_cameras_place_far_off_is_refused(tmp_path):
    bench = Bench(tmp_path)
    bench.optical_ball["ball_m"][1] += 0.03
    with pytest.raises(ValueError, match="aside"):
        flat_lens.acquire(bench)
    assert bench.pressed == []


def test_the_touches_go_where_the_wrist_cameras_see_the_ball(tmp_path):
    """2026-12-28: aimed 9 mm aside, by the overhead's place for it, the third touch missed the face's end."""
    bench = Bench(tmp_path, ball_off=(0.0052, -0.0075, -0.0054))
    bench.fix.detail["range_check"] = {"placement": "corners", "depth_minus_corners_m": [0.0026, -0.0044, -0.0091], "settled": False}
    bench.floor_z -= 0.0091   # program.place_station puts it under the lower reading
    fit = flat_lens.acquire(bench)
    middle, low, high, again = np.array(bench.pressed) - TIP[0]
    assert [middle, again] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert [low, high] == pytest.approx(flat_lens.ends(bench.halo), abs=1e-9)
    assert fit["contacts"] == flat_calibration.TOUCHES and fit["length_m"] == pytest.approx(bench.length, abs=1e-9)


def _stage(bench, monkeypatch):
    bench.tool, bench.mount_in_tcp, bench.guard, bench.world_from_base = "eagleview-dual-linear", np.eye(3), object(), np.eye(4)
    del bench.tool_id   # a run's Calibration has none until its stage sets it
    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "place_station", lambda cal, fix: None)
    monkeypatch.setattr(convex_reference, "read_pair", lambda cal, wand_only: cal.optical_ball)
    return program._stages(bench, bench.fix, SimpleNamespace(tool="eagleview-dual-linear", station="s.json"))


def test_the_candidate_passes_the_owners_check_and_moves_only_the_length(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(REPO / "scripts/lib"))
    import probe_calibration_adopt

    bench = Bench(tmp_path, longer=0.003)
    assert _stage(bench, monkeypatch) == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    section = {"tool_id": bench.tool, "tool_fit": {"status": "nominal"},
               **{f"pen_tip_offset_{a}": float(v) for a, v in zip("xyz", TIP, strict=True)}}
    datasheet = yaml.safe_load((REPO / "config/tools/eagleview-dual-linear.yaml").read_text())["calibration"]
    tip, problems = probe_calibration_adopt.apply(candidate, section, datasheet)
    assert not problems and tip["mechanical_contact_reference"] == "lens_face"
    assert [tip[f"pen_tip_offset_{a}"] for a in "xyz"] == pytest.approx([TIP[0], TIP[1], TIP[2] + 0.003], abs=1e-6)
    candidate["contacts"] = 3
    assert probe_calibration_adopt.apply(candidate, section, datasheet)[0] == {}


def test_a_length_the_cameras_do_not_hold_leaves_no_candidate(tmp_path, monkeypatch):
    bench = Bench(tmp_path)
    bench.optical_ball["height_sigma_m"] = 0.0026
    assert _stage(bench, monkeypatch) == 1
    assert any("length_sigma_m" in line for line in bench.said) and not (tmp_path / "candidate.json").exists()


def test_a_face_that_is_not_flat_leaves_no_candidate(tmp_path, monkeypatch):
    bench = Bench(tmp_path)
    monkeypatch.setattr(flat_calibration, "MAX_LEAN_RAD", 0.001)
    bench.lean = 0.01
    assert _stage(bench, monkeypatch) == 1
    assert not (tmp_path / "candidate.json").exists()
