"""The four light touches on a linear head's soft face, against a simulated ball, seat and lean."""
from __future__ import annotations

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
        assert retries == ((0.0, flat_lens.LEAN_REACH_M) if plan.kind == "face" else (0.0,))
        np.testing.assert_array_equal(plan.direction, [0.0, 0.0, -1.0])
        rot = plan.start[:3, :3]
        mount = plan.start.copy()
        mount[:3, 3] -= rot @ self.tip0
        x = (rot.T @ (self.true_ball - mount[:3, 3]))[0]
        at_contact = self.true_ball[2] + halo.BALL_RADIUS_M + self.length + np.tan(self.lean) * (x - TIP[0])
        travel = mount[2, 3] - at_contact
        assert travel > 0.0, "a touch starts above the ball"
        if travel > max(probe_travel_m(plan.direction, plan.prior_m + extra, self.motion) for extra in retries):
            return None
        mount[2, 3] = at_contact
        self.pressed.append(x)
        return {"tripped": True, "message": "touched", "joints": mount}


@pytest.fixture(autouse=True)
def record(monkeypatch):
    monkeypatch.setattr(convex_reference, "installed", lambda cal: {"source": f"fixture {cal.tool_id}"})


@pytest.mark.parametrize(("longer", "lean_deg"), [(0.004, 2.0)])
def test_four_touches_give_the_length_and_the_lean(tmp_path, longer, lean_deg):
    bench = Bench(tmp_path, longer=longer, lean=np.radians(lean_deg))
    fit = flat_lens.acquire(bench)
    assert len(bench.pressed) == fit["contacts"] == flat_calibration.TOUCHES
    assert max(map(abs, bench.pressed)) < bench.halo.lens_chord_x_m / 2 + TIP[0]
    assert fit["lean_x_rad"] == pytest.approx(np.radians(lean_deg), abs=1e-6)
    # the middle touches met the ball where the station fix's error left it, up to 2.3 mm along a leaned face
    assert fit["length_m"] == pytest.approx(bench.length, abs=2.5e-3 * abs(np.tan(bench.lean)) + 1e-9)


def test_a_ball_out_of_the_search_presses_nothing(tmp_path):
    bench = Bench(tmp_path, ball_off=(0.0, 0.0, -0.040))
    with pytest.raises(ValueError, match="no contact"):
        flat_lens.acquire(bench)
    assert bench.pressed == []
