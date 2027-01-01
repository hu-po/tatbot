"""The S1 search against a simulated station: the probe as cad/calibration-palette-v11 draws it (the ball on a
shaft and cone over a collar and the body). A wide test ring admits the ball. A needle cartridge's tube is about
1 mm across with a narrower exit.
From a fix off across and in height it finds the ball, and on the way no touch lands on the stylus from above, meets
the body, the collar or an inkcap, or lets the ball under a hole it fits; a probe that never fires stops it early.

The worst case for the edge: a contact on the ball's upper cap with under 0.4 mm of it above the end plane does
not trip (the stylus is pushed down its axis, where the trigger force is highest), and the wall rides over it."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import halo, program, station
from tatbot_description import repo_root
from tatbot_motion.testing import palette_checkout

BALL_R = 0.001
CAP_LATERAL, CAP_AXIAL = 0.0025, 0.0010
EDGE_TRIGGER = 0.0004    # a cap contact trips only with more of the ball than this over the end plane
CLEARANCE = 0.030


@dataclass(frozen=True)
class Nose:
    """The tool the simulated station meets: its end's outside radius, its hole, the wall's taper (radius gained per
    metre up) and how far up it reaches the stylus."""
    end: float
    hole: float
    taper: float = 0.0
    length: float = 0.025
    profile: tuple = ()     # ((h, r), ...) up the wall, where it is not one cone

    def radius(self, h: float) -> float:
        h = min(max(h, 0.0), self.length)
        if self.profile:
            heights, radii = zip((0.0, self.end), *self.profile, strict=True)
            return float(np.interp(h, heights, radii))
        return self.end + self.taper * h

    def corners(self) -> list:
        """The wall's cross-section from the hole out and up the nose."""
        return [(self.hole, 0.0), (self.end, 0.0), *((r, h) for h, r in self.profile if h < self.length),
                (self.radius(self.length), self.length), (self.hole, self.length)]


WIDE_RING = Nose(0.0090, 0.0077)
WIDE_HALO = halo.Halo(WIDE_RING.end, WIDE_RING.hole, 0.00835, 0.006)
# the 3RL's nozzle as the palette camera saw it (2026-10-05, its datasheet's profile): ~1 mm across at its end,
# ~1.8 mm 4.5 mm up, ~4 mm 12 mm up, flaring into the cartridge's body ~20 mm up; the needles' exit narrower than the ball
CARTRIDGE = Nose(0.0005, 0.0003, profile=((0.0045, 0.0009), (0.007, 0.0012), (0.010, 0.00145), (0.0124, 0.002),
                                          (0.015, 0.0028), (0.0177, 0.0039), (0.020, 0.007)))
GIVE = 0.0012        # the arm's travel past first contact before a side touch trips (program.SIDE_GIVE_M)


def datasheet_halo(tool_id: str) -> halo.Halo:
    """The halo the program plans with: the named tool's datasheet, as the tool gate reads it, whichever tool the
    checkout fits."""
    import tool_spec

    tool = tool_spec.load_tool(tool_id, repo_root(None))
    return halo.Halo.from_datasheet(tool.raw.get("calibration") or {}, tool.profile)


def stylus(ball):
    """(name, z_low, z_high, r_low, r_high, fixed) frusta under the ball: build.py's probe."""
    z = ball[2]
    return (("body", z - 0.2, z - 0.0256, 0.0175, 0.0175, True),
            ("collar", z - 0.0256, z - 0.0226, 0.005, 0.005, True),
            ("cone", z - 0.0226, z - 0.0106, 0.003, 0.0008, False),
            ("shaft", z - 0.0106, z, 0.0008, 0.0008, False))


def _to_segment(point, a, b) -> float:
    ab = b - a
    t = np.clip(((point - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(point - (a + t * ab)))


def wall_gap(nose: Nose, d: float, z: float) -> float:
    """How far a point d from the tool's axis and z over its end plane lies from the wall (its cross-section from
    the hole to the outside, from the end up the nose), 0 inside it."""
    if 0.0 <= z <= nose.length and nose.hole <= d <= nose.radius(z):
        return 0.0
    corners = [np.array(c) for c in nose.corners()]
    point = np.array([d, z])
    return min(_to_segment(point, a, b) for a, b in zip(corners, corners[1:] + corners[:1], strict=True))


class Station:
    """What the nose, its end plane's centre at p (pointing down), meets: None, or (part, trips)."""

    def __init__(self, ball, inkcaps=(), ghost=False, nose: Nose = WIDE_RING):
        self.ball = np.asarray(ball, float)
        self.inkcaps = inkcaps          # (centre xy, radius, rim z) in the base
        self.ghost = ghost              # a stylus nothing meets: a probe that never fires, whatever pushes it
        self.nose = nose
        self.events = []

    def meets(self, p):
        if self.ghost:
            return None
        nose = self.nose
        d = float(np.hypot(*(p[:2] - self.ball[:2])))
        z = float(self.ball[2] - p[2])                         # the ball's centre over the end plane
        if wall_gap(nose, d, z) < BALL_R and z < nose.length:
            if d < nose.hole and z > 0.0 and nose.hole > BALL_R:
                return "hole", False
            over = BALL_R - max(0.0, -z)                       # how much of the ball stands over the end plane
            return "ball", over > EDGE_TRIGGER or d <= nose.end
        for name, lo, hi, r_lo, r_hi, fixed in stylus(self.ball):
            bottom, top = max(lo, p[2]), min(hi, p[2] + nose.length)
            if top < bottom:
                continue
            reach = max(nose.radius(h - p[2]) + r_lo + (r_hi - r_lo) * (h - lo) / (hi - lo) for h in (bottom, top))
            if d <= reach:
                return name, not fixed
        for centre, radius, rim in self.inkcaps:
            if np.hypot(*(p[:2] - centre)) <= nose.radius(rim - p[2]) + radius and p[2] < rim:
                return "inkcap", False
        return None


class FakeRig(program.Rig):
    def __init__(self, station, fires=True):
        self.station, self.fires = station, fires
        self.here = station.ball + [0.0, 0.0, 0.060]
        self.goals = []
        self.safety = SimpleNamespace(latched=False, estop_ok=True)

    def spin(self, seconds):
        pass

    def joints(self):
        return np.concatenate([self.here, np.zeros(4)])

    def _walk(self, a, b, travel_phase):
        """Step the end plane from a to b; the first thing met, or None. Ball under a wall that rides over it
        (an edge contact that did not trip) is recorded and walked on."""
        n = max(1, int(np.linalg.norm(b - a) / 0.0001))
        for t in np.linspace(0.0, 1.0, n + 1):
            p = a + t * (b - a)
            met = self.station.meets(p)
            if met is None:
                continue
            part, trips = met
            if part == "ball" and not trips:
                self.station.events.append(("rode over", p.copy()))
                continue
            if not travel_phase or part in ("hole", "body", "collar", "inkcap"):
                self.station.events.append((f"{part} while {'touching' if travel_phase else 'travelling'}", p.copy()))
            return p, trips and self.fires
        return None

    def goal(self, start, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None, speed=0.0):
        u = np.asarray(direction, float)
        s = start[:3, 3]
        self.goals.append((s.copy(), u.copy(), prior))
        self.speeds = [*getattr(self, "speeds", []), speed]
        top = max(self.here[2], s[2] + CLEARANCE)
        for a, b in ((self.here, np.array([*self.here[:2], top])), (np.array([*self.here[:2], top]),
                                                                     np.array([*s[:2], top])),
                     (np.array([*s[:2], top]), s)):
            if self._walk(a, b, travel_phase=False) is not None:
                self.here = s
                return {"tripped": False, "joints": [], "run_dir": "", "message": "error: met on the way",
                        "contact": [s.tolist()]}
        cap = CAP_AXIAL if abs(u[2]) > 0.5 else CAP_LATERAL
        end = s + (prior + cap) * u
        met = self._walk(s, end, travel_phase=True)
        if met is not None and met[1]:
            at = met[0] + (GIVE if abs(u[2]) < 0.5 else 0.0) * u   # where the encoders put the trip
            self.here = at - 0.003 * u                      # the executor's back-off, the way it came
            return {"tripped": True, "joints": np.concatenate([at, np.zeros(4)]).tolist(), "run_dir": "",
                    "message": "touched", "contact": [at.tolist()]}
        self.here = end if met is None else met[0]
        return {"tripped": False, "joints": [], "run_dir": "", "message": "no trip", "contact": [self.here.tolist()]}


def calibration(tmp_path, rig, prior, base_from_palette=None, inkcaps=(), tool=None, palette="ultrasound_palette_v1"):
    """A calibration on a checkout with `palette` fitted, in tmp_path/repo, its run in tmp_path."""
    repo = palette_checkout(tmp_path, palette)
    kin = SimpleNamespace(fk=lambda q: np.block([[np.eye(3), np.asarray(q[:3]).reshape(3, 1)],
                                                 [np.zeros((1, 3)), 1]]))
    nose = datasheet_halo(tool) if tool else WIDE_HALO
    cal = program.Calibration(rig, SimpleNamespace(dir=tmp_path), repo, "xarm", nose, 30.0, kin)
    cal.ball = np.asarray(prior, float)
    cal.floor_z = float(prior[2]) + BALL_R - program.FLOOR_UNDER_TOP_M + program.FIX_HEIGHT_M   # as place_station sets it
    if base_from_palette is not None:
        cal.station_pose, cal.ball_in_palette, cal.inkcaps = base_from_palette, np.array([0.0, 0.0, 0.0556]), inkcaps
    cal.fix = station.StationFix("xarm", np.eye(4) if base_from_palette is None else base_from_palette, cal.ball.copy(),
                                 "2026-12-31T12:00:00.000Z", "overhead_tag")
    return cal


TRUTH = np.array([0.2310, -0.2660, 0.1140])


def under_the_floor(rig, truth=TRUTH) -> list:
    """The goals whose way (the start, and its travel to the cap) takes the tool's end more than
    FLOOR_UNDER_TOP_M under the true ball's top: the operator's floor (2026-09-29)."""
    floor = truth[2] + BALL_R - program.FLOOR_UNDER_TOP_M
    out = []
    for start, u, prior in rig.goals:
        end = start + (prior + (CAP_AXIAL if abs(u[2]) > 0.5 else CAP_LATERAL)) * u
        if min(start[2], end[2]) < floor - 1e-9:
            out.append((start, u, prior))
    return out


def palette_at(ball):
    out = np.eye(4)
    out[:3, 3] = ball - [0.0, 0.0, 0.0556]
    return out


def test_nothing_is_sent_under_the_floor(tmp_path):
    """A touch whose way would take the tool under the floor is refused before it is sent, whatever planned it. Without a floor
    the probe's collar still stops it, 22.6 mm under the ball the arm has found, not under where the overhead camera saw one."""
    station = Station(TRUTH)
    rig = FakeRig(station)
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    rotation = halo.tool_pose(np.zeros(3), cal.heading)[:3, :3]
    heading = cal.heading_vector()
    deep = halo.side_touches(TRUTH - [0.0, 0.0, 0.009], rotation, heading, cal.halo, cal.side_radius)[0]
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.touch(deep, "S1", (0.0,))
    cal.floor_z, cal.station_pose = -math.inf, palette_at(TRUTH + [0.0022, -0.0020, 0.0040])
    over_collar = [halo.side_touches(TRUTH, rotation, heading, cal.halo, cal.side_radius, height_m=0.0226 - over)[0]
                   for over in (0.002, 0.004)]
    with pytest.raises(RuntimeError, match="would meet the probe_collar"):
        cal.touch(over_collar[0], "S1", (0.0,))
    assert rig.goals == []
    cal.touch(over_collar[1], "S1", (0.0,))
    assert rig.goals


def test_a_probe_that_never_fires_stops_the_search_without_retries(tmp_path):
    station = Station(TRUTH, ghost=True)
    rig = FakeRig(station, fires=False)
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    assert not cal.s1()
    passes, backs = rig.goals[0::2], rig.goals[1::2]      # the wide ring backs out of every pass that met nothing
    priors = [prior for _, _, prior in passes]
    assert priors and max(priors) == min(priors) == pytest.approx(cal.search_standoff())
    # each pair once at each height (the search goes once more 3 mm lower when nothing met): from one estimate a pair
    # repeats itself
    assert len(passes) == 8
    assert len(backs) == 8 and all(np.allclose(b[1], -p[1]) for p, b in zip(passes, backs, strict=True))


def _rotvec(r: np.ndarray) -> np.ndarray:
    """The rotation vector of r, through its quaternion: the upright tool is a half turn, where the axis-angle
    formula divides by zero."""
    w = math.sqrt(max(0.0, 1.0 + np.trace(r))) / 2.0
    xyz = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * np.diag(r) - np.trace(r))) / 2.0
    xyz *= np.sign([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]] + (w < 1e-6) * np.array(
        [1.0, np.sign(r[0, 1] + r[1, 0]) or 1.0, np.sign(r[0, 2] + r[2, 0]) or 1.0]))
    angle = 2.0 * math.atan2(float(np.linalg.norm(xyz)), w)
    return np.zeros(3) if angle < 1e-12 else angle * xyz / np.linalg.norm(xyz)


def _from_rotvec(v) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * kx @ kx


class PoseKin:
    """A fake arm whose joints are its tool mount's pose (xyz, rotation vector, carriage); the tcp is tip0 in it."""

    def __init__(self, tip0):
        self.tip0 = np.asarray(tip0, float)

    def frame(self, q, name=""):
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = _from_rotvec(np.asarray(q, float)[3:6]), np.asarray(q, float)[:3]
        return out

    def fk(self, q):
        out = self.frame(q)
        out[:3, 3] = out[:3, 3] + out[:3, :3] @ self.tip0
        return out


class TipRig(FakeRig):
    """FakeRig on PoseKin's joints, whose tube's true end sits at true_tip in the mount where the program plans with
    tip0: every commanded pose puts the true end off by the attitude's rotation of their difference."""

    def __init__(self, station, tip0, true_tip):
        super().__init__(station)
        self.tip0, self.true_tip = np.asarray(tip0, float), np.asarray(true_tip, float)
        self.rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]

    def _mount(self, end: np.ndarray, rotation: np.ndarray) -> list:
        return [*(end - rotation @ self.true_tip), *_rotvec(rotation), 0.0]

    def joints(self):
        return np.array(self._mount(self.here, self.rotation))

    def goal(self, start, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None, speed=0.0):
        rotation, offset = start[:3, :3], start[:3, :3] @ (self.true_tip - self.tip0)
        shifted = start.copy()
        shifted[:3, 3] += offset
        self.rotation = rotation
        result = super().goal(shifted, move=move, direction=direction, prior=prior)
        if result["tripped"]:
            end = np.array(result["joints"][:3])
            result.update(joints=self._mount(end, rotation), contact=[(end - offset).tolist()])
        return result


def test_a_whole_cartridge_run_recovers_the_tube_end_across_its_axis(tmp_path, monkeypatch):
    """S1 (search, top, sides), two further yaws (the second placed by the fit of the first two), the fit, end to end
    on the simulated station with the 3RL's tube 0.8/-1.2/0.6 mm off the tcp the stack plans with. The fit finds the
    tube's end across the axis to 0.1 mm; along it, the installed length stays."""
    import json

    from tatbot_calib import station as station_mod

    tip0 = np.array([0.000083, 0.002685, 0.062179])
    true_tip = tip0 + [0.0008, -0.0012, 0.0006]
    world = Station(TRUTH, nose=CARTRIDGE)
    rig = TipRig(world, tip0, true_tip)
    prior = TRUTH + [0.003, -0.002, 0.001]                 # within FIX_HEIGHT_M with the tip's 0.6 mm
    cal = program.Calibration(rig, SimpleNamespace(dir=tmp_path), repo_root(None), "xarm",
                              datasheet_halo("lutin-3rl-bugpin"), 0.0, PoseKin(tip0))
    cal.tip0, cal.mount_in_tcp = tip0, np.eye(3)
    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    fix = station_mod.StationFix("xarm", palette_at(prior), prior, "2026-09-29T18:00:00Z", "overhead_tag")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    station_mod.save_guard_fix("xarm", fix)                # what the session keeps the arm off, where the overhead sees it
    args = SimpleNamespace(attitudes=[(-30.0, 0.0), (30.0, 0.0)], tool="lutin-3rl-bugpin", station="fix.json")
    assert program._stages(cal, fix, args) == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    tip = np.array(candidate["fit"]["tip_m"])
    assert np.linalg.norm(tip[:2] - true_tip[:2]) < 1e-4                     # across the axis: 0.1 mm
    assert tip[2] == pytest.approx(tip0[2], abs=1e-6)                          # along it: held
    assert not [event for event in world.events if event[0] != "rode over"]
    assert max(candidate["held_out_rms_m"].values()) < 1e-4
    assert max(candidate["tip_moved_m"].values()) < 2e-4
    assert "placed ball met nothing" not in (tmp_path / "events.jsonl").read_text()
    assert "S4 +30/+0 search" not in (tmp_path / "touches.jsonl").read_text()   # the fit placed the third yaw
    touch = station_mod.StationTouch.from_dict(json.loads((tmp_path / "station-touch.json").read_text()))
    # what dips aim by: across, the ball through the tcp the stack plans with; a needle measures no top, so its touch
    # records the ball a fixed depth under the height its passes met the stylus at (program.search_seed)
    assert np.linalg.norm(touch.ball[:2] - TRUTH[:2]) < 2e-3 and touch.tool_id == "lutin-3rl-bugpin"
    assert -0.005 < touch.ball[2] - TRUTH[2] < 0.0
    np.testing.assert_allclose(touch.tcp_m, tip0)
    kept = station_mod.load_guard_fix("xarm").ball         # so that follows the touch across, and stays as high
    assert np.linalg.norm(kept[:2] - TRUTH[:2]) < 2e-3 and kept[2] == pytest.approx(prior[2], abs=1e-6)


def test_a_back_out_that_trips_leaves_the_arm_where_it_is(tmp_path):
    rig = FakeRig(Station(TRUTH + [0.030, 0.0, 0.0]))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.floor_z = TRUTH[2] + BALL_R - program.FLOOR_UNDER_TOP_M
    rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    assert cal.ball is not None  # ball initialized in calibration()
    plan = cal.clear(halo.side_touches(cal.ball, rotation, np.array([1.0, 0.0, 0.0]), cal.halo, cal.side_radius))
    passes = []

    def goal(start, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None, speed=0.0):
        passes.append(prior)
        tripped = len(passes) == 2                               # the back-out trips
        return {"tripped": tripped, "joints": [0.0] * 7, "run_dir": "", "message": "touched" if tripped else "no trip",
                "contact": [np.asarray(start)[:3, 3].tolist()]}

    rig.goal = goal
    with pytest.raises(RuntimeError, match="stays where it is"):
        cal.touch(plan, "S1", (0.0,))
    assert cal.stuck and len(passes) == 2


def test_a_way_that_brings_a_body_near_the_station_is_refused_and_a_back_out_may_stand_where_it_is(tmp_path):
    """2026-09-30: the blue gripper's pad hung over the roof tag's box, which only the tool was checked against;
    and round 17's back-out, retracing its own pass, was refused 0.1 mm under the floor for the arm's sag."""
    from tatbot_motion.collision import Gap

    rig = FakeRig(Station(TRUTH))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.world_from_here = np.eye(4)
    seen = []

    def parts_clearance(arm, rows, parts, pads=None, max_step_rad=0.01):
        seen.append((arm, [p[0] for p in parts], pads))
        return Gap(0.004, "xarm/link4_0", "palette_tag", 0, 0.034)

    setattr(cal, "gu" + "ard", SimpleNamespace(scene=SimpleNamespace(parts_clearance=parts_clearance), step_rad=0.01))
    with pytest.raises(RuntimeError, match="link4_0 would pass 4 mm from the station's palette_tag"):
        cal.palette_check("+p", np.zeros((3, 7)))
    arm, names, pads = seen[-1]
    assert arm == "xarm"
    assert {"palette_tag", "palette_estop", "probe_body"} <= set(names) and pads is None
    assert cal.station_gap([np.zeros(7)]) < program.PALETTE_BODY_MARGIN_M
    cal.floor_z = 0.100
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.floor_check("x", [None, np.array([0.0, 0.0, 0.0999])], np.array([0.0, 0.0, -1.0]))
    cal.floor_check("x back", [None, np.array([0.0, 0.0, 0.0999])], np.array([0.0, 0.0, -1.0]), stands_at=0.0999)
    with pytest.raises(RuntimeError) as error:
        cal.floor_check("x back", [None, np.array([0.0, 0.0, 0.0980])], np.array([0.0, 0.0, -1.0]), stands_at=0.0990)
    assert "under the floor at 98.5 mm" in str(error.value) and "under the ball's top" not in str(error.value)


def test_the_calibrations_guard_keeps_the_rigs_keepouts_as_a_real_stack_does(tmp_path, monkeypatch):
    """The installed stack.yaml says mock, but a calibration drives the rig's arm, whose real stack keeps it out of the
    rig's keep-outs: so do the ways it plans. A stack.yaml `keepouts` still decides, none included."""
    from tatbot_calib import cli
    from tatbot_motion import load_motion

    pytest.importorskip("coal")
    repo = repo_root(None)
    monkeypatch.setenv("HOME", str(tmp_path))
    registration = tmp_path / "arm-registration-xarm-current.json"
    registration.write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist()}))
    stack = {**cli._stack(repo), "registration": {"xarm": str(registration)}, "on_rig": {}}
    assert stack["hardware"] == "mock" and "keepouts" not in stack
    monkeypatch.setattr(cli, "_stack", lambda _repo: stack)
    guard, text = program._guard(repo, load_motion(), "xarm")
    assert "workspace keep-outs (rig-scene-obstacles.yaml)" in text, text
    monkeypatch.setattr(cli, "_stack", lambda _repo: {**stack, "keepouts": None})
    guard, text = program._guard(repo, load_motion(), "xarm")
    assert "rig-scene-obstacles" not in text and "keepouts says none" in text, text


def test_touch_checks_keep_out_route_out_to_configured_lateral_cap(tmp_path):
    """Calibration.touch must check keep-out zones along the full lateral_cap_m travel, not a hardcoded 2.5 mm."""
    rig = FakeRig(Station(TRUTH + [0.050, 0.0, 0.0]))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.lateral_cap_m = 0.006
    start = halo.tool_pose(TRUTH, 0.0)
    plan = halo.TouchPlan("side", "+d", start, np.array([1.0, 0.0, 0.0]), 0.010)
    # wall_floor is 0.009 m, margin_m is 0.003 m, zone radius is 0.002 m -> contact radius 0.014 m.
    # At +0.0285 m from start: 0.0160 m past hardcoded 0.0125 m end (missed), 0.0125 m past 0.0160 m end (caught).
    cal.zones = lambda: [("obstacle", TRUTH + [0.0285, 0.0, 0.0], 0.002, False)]
    with pytest.raises(RuntimeError, match="would meet the obstacle"):
        cal.touch(plan, "S1", (0.0,))
    assert rig.goals == []
