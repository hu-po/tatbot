"""Guarded vertical contact simulation with an unknown lens seat and displaced station."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq
from tatbot_calib import convex_lens, convex_reference, convex_tilt, halo, program
from tatbot_motion import load_motion, probe_travel_m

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
