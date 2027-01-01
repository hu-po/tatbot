"""A calibration over a palette that leans: the frame square to it, what crosses into the arm's base and back, and the
touches of a run whose lifts follow the real vertical while the stylus leans."""
from __future__ import annotations

import math

import numpy as np
import pytest
import test_program as flat
from scipy.spatial.transform import Rotation
from tatbot_calib import square, station
from tatbot_description import repo_root
from tatbot_motion import load_motion

PALETTE = repo_root() / "urdf" / "ultrasound_palette_v1.urdf"
BALL = np.array([0.302, 0.029, -0.077])
LEANS = [(12.0, 0.0, (0.0, 0.0)), (40.0, 315.0, (-0.010, 0.003))]


def leaning_fix(lean_deg, toward_deg, ball=BALL, yaw=0.7):
    """A station fix whose palette leans `lean_deg` toward the base's direction `toward_deg`, its probe's ball at `ball`."""
    axis = np.array([-math.sin(math.radians(toward_deg)), math.cos(math.radians(toward_deg)), 0.0])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(math.radians(lean_deg) * axis).as_matrix() @ Rotation.from_euler("z", yaw).as_matrix()
    pose[:3, 3] = ball - pose[:3, :3] @ station.ball_in_palette(PALETTE)
    return station.StationFix("xarm", pose, np.asarray(ball, float), "2026-12-29T03:00:00Z", "overhead_tag", {})


class LeaningRig(flat.FakeRig):
    """The simulated station of test_program, level in the run's frame, under an arm that lifts, crosses and comes down
    along the real vertical, which leans there."""

    up = np.array([0.0, 0.0, 1.0])

    def goal(self, start, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None, speed=0.0, travel=0.0):
        u, s, up = np.asarray(direction, float), start[:3, 3], self.up
        self.goals.append((s.copy(), u.copy(), prior))
        self.speeds = [*getattr(self, "speeds", []), speed]
        top = max(self.here @ up, s @ up + flat.CLEARANCE)
        over = [self.here + (top - self.here @ up) * up, s + (top - s @ up) * up]
        for a, b in zip([self.here, *over], [*over, s], strict=True):
            if np.linalg.norm(s - self.here) < 1e-6 or (move and np.linalg.norm(s - self.here) < 0.012):
                break                                                  # it stands there, or a back-out along its line
            if self._walk(a, b, travel_phase=False) is not None:
                self.here = s
                return {"tripped": False, "joints": [], "run_dir": "", "message": "error: met on the way",
                        "contact": [s.tolist()]}
        cap = flat.CAP_AXIAL if abs(u[2]) > 0.5 else flat.CAP_LATERAL
        end = s + min(prior + cap, travel or math.inf) * u
        met = self._walk(s, end, travel_phase=True)
        if met is not None and met[1]:
            at = met[0] + (flat.GIVE if abs(u[2]) < 0.5 else 0.0) * u
            self.here = at - 0.003 * u
            return {"tripped": True, "joints": np.concatenate([at, np.zeros(4)]).tolist(), "run_dir": "",
                    "message": "touched", "contact": [at.tolist()]}
        self.here = end if met is None else met[0]
        return {"tripped": False, "joints": [], "run_dir": "", "message": "no trip", "contact": [self.here.tolist()]}


@pytest.mark.parametrize("lean, toward, across", LEANS)
def test_s1_finds_the_ball_of_a_leaning_palette_and_drags_nothing_over_it(tmp_path, lean, toward, across):
    station_ = flat.Station(flat.TRUTH)
    rig, prior = LeaningRig(station_), flat.TRUTH + [*across, 0.001]
    cal = flat.calibration(tmp_path, rig, prior, flat.palette_at(prior))
    turn = station.square_to(leaning_fix(lean, toward, ball=flat.TRUTH))
    cal.kin.base_from_here = turn
    cal.rig = rig
    # the run's own settings; the simulated arm has no joints to plan with, so a way is checked against the floor alone
    cal.motion = load_motion()
    cal.way_check = lambda label, poses, q=None, stands_at=None: cal.floor_check(
        label, [None, *(pose[:3, 3] for pose in poses)], [pose[:3, 2] for pose in poses], stands_at=stands_at)
    rig.up = square.upward(cal.kin)
    assert rig.base_from_here is turn
    assert cal.s1(), station_.events
    assert np.linalg.norm(cal.ball[:2] - flat.TRUTH[:2]) < 2e-4 and abs(cal.ball[2] - flat.TRUTH[2]) < 8e-4
    bad = [event for event in station_.events if event[0] != "rode over"]
    assert not bad, bad
    assert not flat.under_the_floor(rig)
