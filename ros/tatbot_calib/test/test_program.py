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
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from palette_fixtures import observed_record
from tatbot_calib import halo, program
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


@pytest.mark.parametrize("dz", [-0.002, -0.001, 0.0, 0.001, 0.002])
@pytest.mark.parametrize("across", [(0.0, 0.0), (-0.010, 0.003), (0.0085, 0.0085), (0.0, -0.012), (-0.006, -0.010)])
def test_s1_finds_the_ball_from_a_fix_off_across_and_in_height(tmp_path, dz, across):
    """A fix up to 12 mm off across and FIX_HEIGHT_M in height: the search finds the stylus, and no goal takes the
    tool more than 10 mm under the true ball's top."""
    station = Station(TRUTH)
    rig = FakeRig(station)
    prior = TRUTH + [*across, dz]
    cal = calibration(tmp_path, rig, prior, palette_at(prior))
    assert cal.s1(), station.events
    assert cal.ball is not None  # s1() succeeded and set cal.ball
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 2e-4
    assert abs(cal.ball[2] - TRUTH[2]) < 8e-4
    bad = [event for event in station.events if event[0] != "rode over"]
    assert not bad, bad                                   # nothing from above, no body, collar or hole
    assert not under_the_floor(rig)
    # the floor from S1's own top: never deeper than the operator's 10 mm under the true top (round 8, 2026-09-29: the
    # edge passes read the top short and the floor stood 11 mm under it), and within 1.5 mm of it
    true_floor = TRUTH[2] + BALL_R - program.FLOOR_UNDER_TOP_M
    assert true_floor - 1e-9 <= cal.floor_z <= true_floor + 0.0015, (cal.floor_z, true_floor)


def test_nothing_is_sent_under_the_floor(tmp_path):
    """A touch whose way would take the tool under the floor is refused before it is sent, whatever planned it."""
    station = Station(TRUTH)
    rig = FakeRig(station)
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    rotation = halo.tool_pose(np.zeros(3), cal.heading)[:3, :3]
    heading = cal.heading_vector()
    deep = halo.side_touches(TRUTH - [0.0, 0.0, 0.009], rotation, heading, cal.halo, cal.side_radius)[0]
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.touch(deep, "S1", (0.0,))
    assert rig.goals == []


def test_further_yaws_start_from_s1s_measured_ball_and_stay_clear(tmp_path):
    station = Station(TRUTH)
    rig = FakeRig(station)
    prior = TRUTH + [-0.006, 0.004, 0.004]
    cal = calibration(tmp_path, rig, prior, palette_at(prior))
    assert cal.s1()
    assert cal.ball is not None  # s1() succeeded and set cal.ball
    measured = cal.ball.copy()
    for yaw in (-30.0, 30.0, 60.0):
        cal.ball = measured.copy()
        assert cal.attitude(yaw, f"S4 {yaw:+.0f}/+0"), station.events
        assert cal.ball is not None  # attitude() updated cal.ball
        assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 2e-4
    assert {c.group for c in cal.contacts} == {"S1", "S4 -30/+0", "S4 +30/+0", "S4 +60/+0"}
    assert all(c.kind == "side" for c in cal.contacts)
    assert not [event for event in station.events if event[0] != "rode over"]


def test_a_ball_ridden_over_never_reaches_the_hole(tmp_path):
    # the fix 3.5 mm high: the search's end plane stands right at the ball's equator, the worst height
    station = Station(TRUTH)
    rig = FakeRig(station)
    prior = TRUTH + [0.004, -0.003, 0.0035]
    cal = calibration(tmp_path, rig, prior, palette_at(prior))
    cal.s1()
    assert not [event for event in station.events if event[0].startswith("hole")]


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


def test_the_search_starts_clear_of_the_inkcaps_and_the_camera(tmp_path):
    from tatbot_calib import station as station_mod

    palette_urdf, caps = station_mod.palette_files(repo_root(None), "merged_palette_v9")
    inkcaps = station_mod.inkcap_rims(palette_urdf, caps)
    assert len(inkcaps) == 17 and {round(rim[2], 6) for _, rim, _ in inkcaps} == {0.0095, 0.0085, 0.006}   # merged v9, large and medium seat_m up
    base_from_palette = palette_at(TRUTH)
    caps = [((base_from_palette @ np.append(rim, 1.0))[:2], radius, (base_from_palette @ np.append(rim, 1.0))[2])
            for _, rim, radius in inkcaps]
    world = Station(TRUTH, caps)
    rig = FakeRig(world)
    prior = TRUTH + [-0.006, 0.004, 0.004]               # high: the search goes lowest over the caps
    cal = calibration(tmp_path, rig, prior, palette_at(prior), inkcaps, palette="merged_palette_v9")
    assert cal.s1(), world.events
    assert not [event for event in world.events if event[0] != "rode over"]


def run_s1_cartridge(tmp_path, across, dz, inkcaps=()):
    station = Station(TRUTH, inkcaps, nose=CARTRIDGE)
    rig = FakeRig(station)
    prior = TRUTH + [*across, dz]
    cal = calibration(tmp_path, rig, prior, palette_at(prior), tool="lutin-3rl-bugpin")
    return cal, station, cal.s1()


# A needle measures no top (it sends no edge passes), so from a fix FIX_HEIGHT_M low S1 takes the ball's top from
# where its search met the stylus, 6 mm under the true one, and its side touches stand 0.6 mm under the operator's
# floor. A tool whose edge passes trip measures the top, and passes this case.
LOW_FIX = pytest.param(-0.002, marks=pytest.mark.xfail(strict=True, reason="a needle's S1 under a low fix goes under the floor"))


@pytest.mark.parametrize("dz", [LOW_FIX, 0.0, 0.002])
@pytest.mark.parametrize("across", [(0.0, 0.0), (0.005, 0.0), (0.006, 0.006), (-0.008, 0.002), (0.0, -0.0115)])
def test_s1_finds_the_ball_with_a_cartridge_tube_as_the_halo(tmp_path, dz, across):
    """The 3RL's tube, 1.5 mm across where the sides touch: its reach across a search line is a few millimetres, so
    lines offset across find a fix up to 12 mm off; its needles' exit is narrower than the ball, which never enters it."""
    cal, station, found = run_s1_cartridge(tmp_path, across, dz)
    assert found, station.events
    assert cal.ball is not None  # s1() succeeded and set cal.ball
    # across to 0.1 mm; a needle sends no edge passes, so S1 measures no top (its height stays the search's)
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 1e-4
    assert not [event for event in station.events if event[0] != "rode over"]
    assert not under_the_floor(cal.rig)
    assert 0.0004 < cal.side_radius < 0.0007          # the tube's 0.75 mm and the ball, less the give


def test_s1_refuses_a_top_whose_edge_passes_went_by_the_ball(tmp_path):
    """A search centre 2 mm off the stylus across the edge passes' line (a search touch that tripped off it) sends
    every pass by the ball: none trips, and the bisection settles on the search's height, mm under the true top. The
    side pairs then centre the stylus out of the passes' reach, and S1 refuses before a touch is written."""
    import json

    station = Station(TRUTH, nose=CARTRIDGE)
    cal = calibration(tmp_path, FakeRig(station), TRUTH, palette_at(TRUTH), tool="lutin-3rl-bugpin")
    search = cal.search

    def off_the_stylus(rotation, heading, group="S1 search"):
        found = search(rotation, heading, group)
        assert cal.ball is not None  # search set cal.ball
        cal.ball = cal.ball + 0.002 * halo._across(rotation[:, 2], cal.heading_vector())[1]
        return found

    cal.search = off_the_stylus
    with pytest.raises(RuntimeError, match="its top is unmeasured"):
        cal.s1()
    edges = [row for row in map(json.loads, (tmp_path / "touches.jsonl").open()) if row["kind"] == "edge"]
    assert edges and not any(row["tripped"] for row in edges)
    assert cal.ball is not None  # search set cal.ball
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 1e-4 and cal.ball[2] < TRUTH[2] - 0.001   # centred, the top low
    assert not [event for event in station.events if event[0] != "rode over"]


def test_a_cartridge_searches_offset_lines_only_when_its_own_line_meets_nothing(tmp_path):
    near, far = tmp_path / "near", tmp_path / "far"
    near.mkdir(), far.mkdir()
    assert run_s1_cartridge(near, (0.0, 0.0), 0.0)[2] and "across it" not in (near / "events.jsonl").read_text()
    assert run_s1_cartridge(far, (0.0, 0.0115), 0.0)[2] and "across it" in (far / "events.jsonl").read_text()
    assert program.SEARCH_LINE_SPACING * (WIDE_HALO.wall_radius_m + halo.BALL_RADIUS_M) > program.SEARCH_ACROSS_M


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


def test_a_fit_from_one_attitude_leaves_the_side_radius_s1_measured(tmp_path, monkeypatch):
    """2026-09-30, the XARM at v11: after S1 alone the fit put the tip 12.8 mm off, and its side radius so fattened the
    tool that a touch straight down over the ball read as meeting the palette camera. S1's half-span stands until
    two attitudes are in."""
    from tatbot_calib import solve

    cal = program.Calibration(FakeRig(Station(TRUTH)), SimpleNamespace(dir=tmp_path), repo_root(None), "xarm",
                              datasheet_halo("lutin-3rl-bugpin"), 0.0, PoseKin(np.zeros(3)))
    cal.s1_side_radius = cal.side_radius = 0.0023
    cal.tip0 = np.zeros(3)
    fitted = SimpleNamespace(side_radius=0.0412, rms_m={"side": 0.0009}, tip=np.zeros(3))
    monkeypatch.setattr(solve, "fit", lambda *a, **k: fitted)
    cal.contacts = [solve.Contact("side", np.zeros(7), "S1") for _ in range(4)]
    program._fit(cal)
    assert cal.side_radius == 0.0023
    cal.contacts.append(solve.Contact("side", np.zeros(7), "-30/+0"))
    program._fit(cal)
    assert cal.side_radius == 0.0412


def test_a_search_pass_refused_on_its_way_is_skipped_and_its_opposite_sent(tmp_path, monkeypatch):
    """2026-09-30, round 13: the -4.2 mm line's +d pass would have brought the wrist within 14 mm of the camera's
    post, and the refusal ended the run with its -d pass, from the post's far side, unsent. A search pass the checks
    refuse is skipped as a miss; outside the search a refusal still stops."""
    rig = FakeRig(Station(TRUTH))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    said, sent = [], []
    cal.say = lambda text: said.append(text)

    def touch(plan, group, retries):
        if plan.label == "+d":
            raise RuntimeError("+d: the wrist would pass 14 mm from the overhead camera's post; not sent")
        sent.append(plan.label)
        return None

    cal.touch = touch
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    rotation, heading = np.eye(3), np.array([1.0, 0.0, 0.0])
    assert cal.pair(rotation, "S1 search", heading, "d", search=True) is None
    assert sent == ["-d"] and any("+d: not sent" in text for text in said)
    with pytest.raises(RuntimeError, match="not sent"):
        cal.pair(rotation, "S1", heading, "d")


def test_a_rings_pass_that_met_nothing_backs_out_along_its_line_before_anything_lifts(tmp_path):
    """2026-09-29, round 10: the wide ring ended a side pass over the stylus, pressing it untripped, and the next
    way's lift dragged it. After a ring's pass meets nothing, the arm backs straight out along the pass first."""
    rig = FakeRig(Station(TRUTH + [0.030, 0.0, 0.0]))       # the stylus far off: every pass meets nothing
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.floor_z = TRUTH[2] + BALL_R - program.FLOOR_UNDER_TOP_M   # S1's floor, under the measured top
    rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    heading = np.array([1.0, 0.0, 0.0])
    assert cal.ball is not None  # ball initialized in calibration()
    plan = cal.clear(halo.side_touches(cal.ball, rotation, heading, cal.halo, cal.side_radius))
    assert cal.touch(plan, "S1", (0.0,)) is None
    (start, u, _), (back_start, back_u, back_prior) = rig.goals
    assert np.allclose(back_u, -u) and back_prior > 0.0
    assert np.linalg.norm(back_start - (start + (plan.prior_m + cal.lateral_cap_m) * u)) < 1e-3   # from where it ended
    assert abs(rig.here[2] - start[2]) < 1e-9                  # no lift: back along the line, at the pass's height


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


def test_before_s1_places_the_ball_the_station_stands_where_the_fix_puts_it(tmp_path):
    """2026-09-30, v11: S1 plans its way in before it has a ball; anchored to none, every part stood at NaN, every
    body read -inf mm from it, and no way in or staging pose was planned."""
    from tatbot_motion.collision import Gap

    rig = FakeRig(Station(TRUTH))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.world_from_base = np.eye(4)
    cal.ball = None
    seen = []

    def parts_clearance(arm, rows, parts, pads=None, max_step_rad=0.01):
        seen.append(parts)
        return Gap(0.05, "xarm/link_6", parts[0][0], 0, 0.05)

    setattr(cal, "gu" + "ard", SimpleNamespace(scene=SimpleNamespace(parts_clearance=parts_clearance), step_rad=0.01))
    assert cal.station_gap([np.zeros(7)]) >= program.PALETTE_BODY_MARGIN_M
    assert all(np.all(np.isfinite(part[2])) for part in seen[-1])
    ball = (palette_at(TRUTH) @ np.append(cal.ball_in_palette, 1.0))[:3]
    probe = next(part for part in seen[-1] if part[0] == "probe_body")
    assert np.allclose(probe[2][:2], ball[:2], atol=1e-9)


def test_a_way_that_brings_a_body_near_the_station_is_refused_and_a_back_out_may_stand_where_it_is(tmp_path):
    """2026-09-30: the blue gripper's pad hung over the roof tag's box, which only the tool was checked against;
    and round 17's back-out, retracing its own pass, was refused 0.1 mm under the floor for the arm's sag."""
    from tatbot_motion.collision import Gap

    rig = FakeRig(Station(TRUTH))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.world_from_base = np.eye(4)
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


def test_the_way_in_takes_a_staging_pose_only_when_the_direct_way_is_refused(tmp_path):
    """2026-09-30, v11: the joint move from rest swept the XARM's wrist under the guard's margin from the landed blue
    wrist, while a stop between them cleared both legs. With neither planned, nothing moves."""
    sent = []

    class DummyRig(program.Rig):
        def __init__(self, goal_fn):
            self.goal_fn = goal_fn

        def spin(self, seconds: float):
            pass

        def joints(self) -> np.ndarray:
            return np.zeros(7)

        def goal(self, start: np.ndarray, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None, speed=0.0) -> dict:
            return self.goal_fn(start, move=move)

    rig = DummyRig(lambda pose, move=False: sent.append((pose, move)) or {"message": "holding"})
    here = np.eye(4)
    here[:3, 3] = [0.30, 0.0, 0.17]
    kin = SimpleNamespace(fk=lambda q: here, frame=lambda q, name: np.eye(4))
    cal = program.Calibration(rig, SimpleNamespace(dir=tmp_path), repo_root(None), "xarm",
                              datasheet_halo("lutin-3rl-bugpin"), 0.0, kin)
    prior = np.array([0.16, 0.37, 0.083])
    cal.way_check = lambda label, poses, q=None: np.zeros(7)
    cal.approach(prior)
    assert sent == []                                           # the direct way is planned: nothing extra
    checked = []

    def way_check(label, poses, q=None):
        checked.append(label)
        if "over the ball" in label and len(checked) < 6:
            raise RuntimeError(f"{label}: the right arm's way comes 116 mm from the other arm")
        return np.zeros(7)

    cal.way_check = way_check
    cal.approach(prior)
    assert len(sent) == 1 and sent[0][1] is True
    assert np.allclose(sent[0][0][:3, 3], [0.23, 0.185, 0.17]) and np.allclose(sent[0][0][:3, 2], [0.0, 0.0, -1.0])
    cal.way_check = lambda label, poses, q=None: (_ for _ in ()).throw(RuntimeError("refused"))
    with pytest.raises(RuntimeError, match="no way over the ball"):
        cal.approach(prior)
    assert len(sent) == 1


def test_a_search_with_no_touch_for_now_starts_where_the_last_touch_met_the_ball_from_its_fix(monkeypatch):
    """2026-10-12: a new registration staled the XARM's touch, and S1 searched from the overhead fix, 9 mm across from
    where the 3RL had met the ball a week earlier and the 11RL met it again: 7 empty lines, 8 of 17 minutes."""
    from tatbot_calib import station

    heading = -30.0
    rotation = halo.tool_pose(np.zeros(3), heading)[:3, :3]
    old_fix = station.StationFix("xarm", np.eye(4), np.array([0.290, 0.330, 0.086]), "2026-10-05T20:00:00Z",
                                 "overhead_tag")
    touch = station.StationTouch("xarm", "lutin-11rl-wormhole", old_fix.ball + [0.003, 0.009, -0.005], rotation,
                                 np.zeros(3), [0.0] * 7, old_fix, "old-touch", "2026-10-05T20:10:00Z")
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    said = []
    cal = SimpleNamespace(arm="xarm", heading=heading, repo=repo_root(None), say=said.append)
    new_fix = station.StationFix("xarm", np.eye(4), np.array([0.2887, 0.3279, 0.0856]), "2026-10-12T18:09:00Z",
                                 "overhead_tag")
    seed = program.search_seed(cal, new_fix, "lutin-11rl-wormhole")
    assert np.allclose(seed, new_fix.ball + [0.003, 0.009, 0.0])   # across; the height stays the fix's
    cal.tip0 = np.array([0.0, 0.001, 0.0])         # a tip adopted since: the ball stands a rotation of it further
    assert np.allclose(program.search_seed(cal, new_fix, "lutin-11rl-wormhole"),
                       new_fix.ball + [0.003, 0.009, 0.0] + [*(rotation @ [0.0, 0.001, 0.0])[:2], 0.0])
    del cal.tip0
    assert program.search_seed(cal, new_fix, "other-machine") is None            # another machine
    assert program.search_seed(SimpleNamespace(**{**vars(cal), "heading": 0.0}), new_fix,
                               "lutin-11rl-wormhole") is None                            # another heading
    other = station.StationFix("xarm", np.eye(4), new_fix.ball, new_fix.measured_utc, "overhead_tag",
                               {"registration_sha256": "w" * 64})
    assert program.search_seed(cal, other, "lutin-11rl-wormhole") is None               # another registration


def test_a_search_under_another_registration_starts_where_the_arm_last_touched_the_ball(monkeypatch):
    """2026-10-25: every setup re-registers, staling the touch, and the search through the fix (the ball 3 mm across
    from it) met nothing for ~1.8 min; the touched ball, by FK, stood within 0.1 mm of the 10-23 setup's."""
    from tatbot_calib import station

    heading = -30.0
    rotation = halo.tool_pose(np.zeros(3), heading)[:3, :3]
    ball = np.array([0.3019, 0.2909, 0.0909])
    old_fix = station.StationFix("xarm", np.eye(4), ball + [-0.0015, 0.0029, 0.0046], "2026-10-23T02:47:00Z",
                                 "overhead_tag", {"registration_sha256": "a" * 64})
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", ball, rotation, np.zeros(3), [0.0] * 7, old_fix,
                                 "old-touch", "2026-10-23T02:54:00Z")
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    said = []
    cal = SimpleNamespace(arm="xarm", heading=heading, repo=repo_root(None), say=said.append,
                          halo=SimpleNamespace(edges_trip=False), search_below=0.004)
    fix = station.StationFix("xarm", np.eye(4), ball + [0.0012, 0.0028, 0.0046], "2026-10-25T23:33:00Z",
                             "overhead_tag", {"registration_sha256": "b" * 64})
    assert program.search_seed(cal, fix, "lutin-3rl-bugpin") is None              # its offset carries the old error
    assert np.allclose(program.across_seed(cal, fix, "lutin-3rl-bugpin"), [*ball[:2], fix.ball[2]])
    assert "under another registration" in said[-1]
    far = station.StationFix("xarm", np.eye(4), ball + [0.006, 0.002, 0.0], fix.measured_utc, "overhead_tag",
                             fix.detail)
    assert program.across_seed(cal, far, "lutin-3rl-bugpin") is None              # moved since: the fix's search
    assert program.across_seed(cal, fix, "other-machine") is None          # another machine


def test_a_needle_cartridge_sends_no_edge_passes_and_still_finds_the_ball(tmp_path):
    """2026-10-12: the 3RL's and 11RL's passes over the ball never tripped (0 of 41), so S1 settles on the side
    touches' height without them; the ball is still found and nothing goes under the floor."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    rig = FakeRig(station)
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH), tool="lutin-11rl-wormhole")
    assert not cal.halo.edges_trip
    assert cal.s1(), station.events
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 1e-4
    assert "top" not in (tmp_path / "events.jsonl").read_text().replace("the ball's top", "")
    assert not under_the_floor(cal.rig)


def test_a_fix_reading_the_station_6_mm_high_is_found_one_step_lower(tmp_path):
    """2026-10-12: a registration put the fix 6.2 mm over the ball, and every search pass went over its top."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    rig = FakeRig(station)
    prior = TRUTH + [0.0, 0.0, 0.0065]
    cal = calibration(tmp_path, rig, prior, palette_at(prior), tool="lutin-11rl-wormhole")
    assert cal.s1(), station.events
    assert "lower" in (tmp_path / "events.jsonl").read_text()
    assert not under_the_floor(cal.rig)   # 10 mm under the true top, though the fix stood 6.5 mm high
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 1e-4


def test_a_seeded_search_tries_the_lower_height_before_any_line_across(tmp_path):
    """2026-10-13: from a seed 0.7 mm off across, four lines across ran for 7 min before the lower height found it."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    rig = FakeRig(station)
    prior = TRUTH + [0.0005, 0.0, 0.0065]
    cal = calibration(tmp_path, rig, prior, palette_at(prior), tool="lutin-11rl-wormhole")
    cal.seeded = True
    assert cal.s1(), station.events
    events = (tmp_path / "events.jsonl").read_text()
    assert "lower" in events and "across it" not in events
    assert not under_the_floor(cal.rig)


def test_a_needle_seed_takes_the_height_its_last_touch_met_the_stylus_at(monkeypatch):
    """2026-10-17: the overhead put the ball 7.6-7.9 mm over the 3RL's touches, so every search from the fix's height
    went over the stylus (8-14 empty passes a station touch) before stepping down. A needle's seed takes its last
    touch's height too, so its passes run again where they met the stylus."""
    from tatbot_calib import station

    heading = -30.0
    rotation = halo.tool_pose(np.zeros(3), heading)[:3, :3]
    old_fix = station.StationFix("xarm", np.eye(4), np.array([0.3073, 0.2912, 0.0879]), "2026-10-16T19:25:00Z",
                                 "overhead_tag")
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", old_fix.ball + [0.001, 0.008, -0.0076], rotation,
                                 np.zeros(3), [0.0] * 7, old_fix, "old-touch", "2026-10-17T14:43:00Z")
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    needle = SimpleNamespace(edges_trip=False)
    cal = SimpleNamespace(arm="xarm", heading=heading, repo=repo_root(None), say=lambda text: None, halo=needle,
                          search_below=0.004)
    new_fix = station.StationFix("xarm", np.eye(4), np.array([0.3053, 0.2911, 0.0879]), "2026-10-17T15:40:00Z",
                                 "overhead_tag")
    seed = program.search_seed(cal, new_fix, "lutin-3rl-bugpin")
    passes_at = touch.ball[2] - old_fix.ball[2] + new_fix.ball[2] + halo.BALL_RADIUS_M - program.TOP_RESOLUTION_M / 2
    assert np.isclose(seed[2] - cal.search_below, passes_at)
    assert np.allclose(seed[:2], new_fix.ball[:2] + [0.001, 0.008])
    cal.halo = SimpleNamespace(edges_trip=True)        # a tool whose edge passes measure the top: the fix's height
    assert np.isclose(program.search_seed(cal, new_fix, "lutin-3rl-bugpin")[2], new_fix.ball[2])


def test_another_tools_camera_measured_touch_seeds_the_search_at_its_ball(monkeypatch):
    """2026-11-27: the removal wand replaced the 3RL, whose touch that morning stood 7.8 mm across and 6.2 mm under
    the overhead's fix. The wand's search starts at that ball, height too; a touch whose height no camera measured,
    one of the same machine, or one under another registration seeds nothing here."""
    from tatbot_calib import station

    detail = {"registration_sha256": "a" * 64}
    old_fix = station.StationFix("xarm", np.eye(4), np.array([0.2389, 0.1757, 0.0719]), "2026-11-27T19:17:00Z",
                                 "overhead_tag", detail)
    offset = np.array([0.0073, -0.0007, -0.0062])
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", old_fix.ball + offset, np.eye(3), np.zeros(3), [0.0] * 7,
                                 old_fix, "old-touch", "2026-11-27T19:25:40Z",
                                 f"{station.PALETTE_CAMERA}, a-run (the tip, in focus)")
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    said = []
    cal = SimpleNamespace(arm="xarm", heading=0.0, repo=repo_root(None), say=said.append)
    fix = station.StationFix("xarm", np.eye(4), old_fix.ball + [0.0005, -0.0004, 0.0], "2026-11-27T23:20:56Z",
                             "overhead_tag", detail)
    assert np.allclose(program.other_tool_seed(cal, fix, "picosecond-laser-pen"), fix.ball + offset)
    assert "lutin-3rl-bugpin met the ball" in said[-1]
    assert program.other_tool_seed(cal, fix, "lutin-7rl") is None              # the same machine: search_seed's
    moved = station.StationFix("xarm", np.eye(4), fix.ball, fix.measured_utc, "overhead_tag",
                               {"registration_sha256": "b" * 64})
    assert program.other_tool_seed(cal, moved, "picosecond-laser-pen") is None   # another registration
    swapped = replace(fix, detail={**detail, "palette_identity": {"target": "inkcap_palette"}})
    assert program.other_tool_seed(cal, swapped, "picosecond-laser-pen") is None
    touch.height_source = ""
    assert program.other_tool_seed(cal, fix, "picosecond-laser-pen") is None     # its height is the overhead's


def test_a_needle_run_seeded_from_its_last_touch_finds_the_stylus_at_once_and_does_not_walk(tmp_path):
    """The first run searches from a fix 6.5 mm high and steps down; the next, seeded as search_seed seeds a needle,
    meets the stylus with its first pair, records the same ball, and keeps its floor."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    prior = TRUTH + [0.0, 0.0, 0.0065]
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    first = calibration(tmp_path / "1", FakeRig(station), prior, palette_at(prior), tool="lutin-11rl-wormhole")
    assert first.s1(), station.events
    assert "lower" in (tmp_path / "1" / "events.jsonl").read_text()
    recorded = first.ball.copy()
    rig = FakeRig(station)
    second = calibration(tmp_path / "2", rig, prior, palette_at(prior), tool="lutin-11rl-wormhole")
    seed = recorded + [0.0, 0.0, halo.BALL_RADIUS_M - program.TOP_RESOLUTION_M / 2 + second.search_below]
    second.ball, second.seeded = seed.copy(), True
    second.floor_z = min(second.floor_z, seed[2] + halo.BALL_RADIUS_M - program.FLOOR_UNDER_TOP_M + program.FIX_HEIGHT_M)
    assert second.s1(), station.events
    events = (tmp_path / "2" / "events.jsonl").read_text()
    assert "lower" not in events and "across it" not in events
    assert abs(second.ball[2] - recorded[2]) < program.TOP_RESOLUTION_M   # held: no 4 mm walk a run
    assert not under_the_floor(rig)


def test_search_passes_run_at_the_search_speed_and_side_touches_at_the_probes(tmp_path):
    """2026-10-17: every touch spent ~13 s at 1 mm/s; a search pass only finds the stylus, at 3 mm/s."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    rig = FakeRig(station)
    prior = TRUTH + [0.0, 0.0, 0.0065]
    cal = calibration(tmp_path, rig, prior, palette_at(prior), tool="lutin-11rl-wormhole")
    cal.search_speed_m_s = 0.003
    assert cal.s1(), station.events
    rows = [json.loads(line) for line in (tmp_path / "touches.jsonl").open()]
    kinds = [row["kind"] for row in rows if row["kind"] != "back"]
    assert len(kinds) == len(rig.speeds)
    assert {speed for kind, speed in zip(kinds, rig.speeds, strict=True) if kind == "search"} == {0.003}
    assert {speed for kind, speed in zip(kinds, rig.speeds, strict=True) if kind != "search"} == {0.0}


@pytest.mark.parametrize("dz", [0.0030, 0.0035, 0.0038, 0.0042])
def test_a_search_grazing_the_balls_top_goes_lower_and_keeps_its_floor(tmp_path, dz):
    """10-13: from a fix ~4 mm high the search plane grazed the ball's top; passes tripped now and then, never an
    opposed pair, and the search ended there. It steps down from where it started, the floor still 10 mm under."""
    station = Station(TRUTH, (), nose=CARTRIDGE)
    rig = FakeRig(station)
    prior = TRUTH + [0.0005, 0.0, dz]
    cal = calibration(tmp_path, rig, prior, palette_at(prior), tool="lutin-11rl-wormhole")
    cal.seeded = True
    assert cal.s1(), station.events
    assert np.linalg.norm(cal.ball[:2] - TRUTH[:2]) < 1e-4
    assert not under_the_floor(cal.rig)


def test_the_guard_is_the_calibrated_arms_own_and_reads_the_palette_round_it(tmp_path, monkeypatch):
    """2026-11-08: built from the installed stack.yaml's arms (another arm), the xArm's run had no guard of its own
    and stopped at its first plan (KeyError 'xarm')."""
    from tatbot_calib import cli
    from tatbot_motion import load_motion

    repo = repo_root(None)
    monkeypatch.setenv("HOME", str(tmp_path))
    registration = tmp_path / "arm-registration-xarm-current.json"
    registration.write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist()}))
    stack = cli._stack(repo)
    monkeypatch.setattr(cli, "_stack", lambda _repo: {**stack, "registration": {"xarm": str(registration)}})
    guard, text = program._guard(repo, load_motion(), "xarm")
    assert guard is not None and "xarm" in text, text
    rest = np.array(guard.rest["xarm"], float)
    far = guard.scene.parts_clearance("xarm", [rest], [("ball", "sphere", [0.29, 0.22, 0.016], 0.001)])
    near = guard.scene.parts_clearance("xarm", [rest], [("ball", "sphere", [0.40, 0.0, 0.40], 0.001)])
    assert far.distance_m > 0.05 and near.distance_m < far.distance_m   # link7 stands at (0.4, 0, 0.4) at rest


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
    stack = {**cli._stack(repo), "registration": {"xarm": str(registration)}}
    assert stack["hardware"] == "mock" and "keepouts" not in stack
    monkeypatch.setattr(cli, "_stack", lambda _repo: stack)
    guard, text = program._guard(repo, load_motion(), "xarm")
    assert "overhead/panel_back" in {p[0] for p in guard._keepouts}
    assert "workspace keep-outs (rig-scene-obstacles.yaml)" in text, text
    monkeypatch.setattr(cli, "_stack", lambda _repo: {**stack, "keepouts": None})
    guard, text = program._guard(repo, load_motion(), "xarm")
    assert guard._keepouts == [] and "keepouts says none" in text, text


@pytest.mark.parametrize("source, camera", [("the palette camera, run (the tip)", True), ("", False), (None, False)])
def test_s1_searches_at_a_touch_height_only_the_palette_camera_measured(monkeypatch, source, camera):
    """A needle's touches settle a fixed depth under the prior's top, so S1 uses the overhead height unless the
    touch carries a height measured by the palette camera or wrist gauge. On the xArm rig the overhead height
    stood 8.9 mm below the measured height and the passes met the stylus (2026-11-09)."""
    from tatbot_calib import station

    def load(arm):
        if source is None:
            raise station.StaleStationError("the station has not been touched")
        return SimpleNamespace(height_source=source)

    monkeypatch.setattr(program.station, "load_touch", load)
    assert program._camera_height(SimpleNamespace(arm="xarm")) is camera


def test_the_heading_is_scored_on_the_rinse_cup_as_on_the_caps_and_with_the_tool_and_needle_aside():
    """A rinse goes at the touch's heading as a dip does (tatbot_session.cap), so the station scene the heading is
    chosen in holds the rinse cup among the caps, where the fix placed the holder; its bodies are a dip's: the tool
    and its needle ride the axis, as near the probe at one heading as at another."""
    from tatbot_calib import station as station_mod
    from tatbot_motion import rinse
    from tatbot_motion.collision import Gap

    seen = []

    def parts_clearance(arm, rows, parts, pads=None, skip=("tool",), max_step_rad=0.01):
        seen.append((arm, skip, [p[0] for p in parts]))
        return Gap(0.05, "xarm/link6_0", parts[0][0], 0, 0.05)

    guard = SimpleNamespace(scene=SimpleNamespace(parts_clearance=parts_clearance), step_rad=0.01)
    holder = palette_at(TRUTH)
    holder[:3, 3] += [0.0, 0.25, 0.0]
    fix = station_mod.StationFix("xarm", palette_at(TRUTH), TRUTH, "2026-11-21T18:34:16Z", "overhead_tag", {},
                                 holder)
    gap, caps = program.station_scene(repo_root(None), "xarm", fix, [], guard, np.eye(4))
    assert caps[-1].slot == rinse.SLOT and caps[-1].slot not in [cap.slot for cap in caps[:-1]]
    assert np.linalg.norm(caps[-1].base_from_cap[:2, 3] - holder[:2, 3]) < 0.1
    assert gap([np.zeros(7)]) == 0.05
    arm, skip, names = seen[-1]
    assert arm == "xarm" and skip == ("tool", "tattoo_needle") and {rinse.SLOT, "probe_body"} <= set(names)
    assert rinse.SLOT not in [cap.slot for cap in program.station_scene(
        repo_root(None), "xarm", replace(fix, rinse=None), [], guard, np.eye(4))[1]]
    assert program.station_scene(repo_root(None), "xarm", fix, [], None, np.eye(4)) == (None, [])


def test_seeded_find_stylus_stops_when_step_down_refuses_a_stuck_or_latched_arm(tmp_path, monkeypatch):
    """When a seeded search's step_down refuses because the arm is stuck or latched, find_stylus must return None
    instead of falling through to a full search."""
    rig = FakeRig(Station(TRUTH))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.seeded = True
    searched = []

    def fail_and_latch(*a, **k):
        cal.stuck = True
        return None

    cal.sides = fail_and_latch
    cal.search = lambda *a, **k: searched.append(True) or None
    monkeypatch.setattr(program, "_latched", lambda c: False)
    assert cal.find_stylus(halo.tool_pose(np.zeros(3), 0.0)[:3, :3]) is None
    assert searched == []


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


@pytest.mark.parametrize("cap,offset", [
    (0.006, [0.0125, 0.013998, 0.0]),  # grazing the existing route between the longer route's samples
    (0.001, [0.026, 0.0, 0.0]),         # an executor still using its 2.5 mm cap can reach this keep-out
])
def test_touch_preserves_the_existing_keep_out_when_its_configured_cap_changes(tmp_path, cap, offset):
    rig = FakeRig(Station(TRUTH + [0.050, 0.0, 0.0]))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.lateral_cap_m = cap
    plan = halo.TouchPlan("side", "+d", halo.tool_pose(TRUTH, 0.0), np.array([1.0, 0.0, 0.0]), 0.010)
    cal.zones = lambda: [("obstacle", TRUTH + offset, 0.002, False)]
    with pytest.raises(RuntimeError, match="would meet the obstacle"):
        cal.touch(plan, "S1", (0.0,))
    assert rig.goals == []


def test_rows_check_applies_each_waypoints_own_tilt_to_the_floor(tmp_path):
    """rows_check and way_check(motion=None) must evaluate the ring hang from each waypoint's own axis, not one pose's."""
    upright = halo.tool_pose(np.array([0.2, 0.0, 0.102]), 0.0)
    tilted_low = halo.tool_pose(np.array([0.2, 0.0, 0.102]), 0.0, tilt_rad=math.radians(45.0))
    tilted_high = halo.tool_pose(np.array([0.2, 0.0, 0.180]), 0.0, tilt_rad=math.radians(45.0))
    poses = [upright, tilted_low, tilted_high]
    kin = SimpleNamespace(fk=lambda q: poses[int(q[0])])
    cal = program.Calibration(SimpleNamespace(joints=lambda: np.zeros(7)), SimpleNamespace(dir=tmp_path),
                              repo_root(None), "xarm", WIDE_HALO, 0.0, kin)
    cal.floor_z = 0.100   # tilted_low hangs 9 mm * sin(45 deg) = 6.4 mm -> z = 0.0956 < 0.100; upright is 0.102 >= 0.100

    # Intermediate tilted row dips under floor while final pose is upright: must refuse.
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.rows_check("home", [np.array([0.0]), np.array([1.0]), np.array([0.0])])

    # Intermediate upright row clears floor while final pose is tilted high above it: must pass.
    cal.rows_check("view", [np.array([0.0]), np.array([0.0]), np.array([2.0])])

    # Motionless way_check with a tilted second pose dipping under floor: must refuse.
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.way_check("tilt", [upright, tilted_low])


@pytest.mark.parametrize("fail_at", ["heading", "rig"])
def test_program_run_finalizes_run_log_when_heading_or_rig_fails(tmp_path, monkeypatch, fail_at):
    """When base_heading or Rig fails after tatbot_runlog.init, program.run must still finalize the run log."""
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import station as station_mod

    fix = station_mod.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(program, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), WIDE_HALO))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics",
                        lambda *a, **k: SimpleNamespace(n=7, fk=lambda q: np.eye(4), frame=lambda q, f: np.eye(4)))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {"probe": {"lateral_cap_m": 0.0025, "clearance_m": 0.03}})
    monkeypatch.setattr(program, "_guard", lambda repo, motion, arm: (None, "no guard"))
    monkeypatch.setattr(program, "world_from_base", lambda repo, arm: None)
    if fail_at == "heading":
        monkeypatch.setattr(program, "base_heading",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no heading qualifies")))
    else:
        monkeypatch.setattr(program, "base_heading", lambda *a, **k: (0.0, [], []))
        monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station_mod.parse_utc(fix.measured_utc), max_age_s=1e12, heading_deg=None,
                           attitudes=[], touch_path=None, station_only=True)
    with pytest.raises(RuntimeError):
        program.run(args)
    assert finalized == [(1, "fail")]


def test_stated_base_heading_does_not_claim_unchecked_attitudes_are_reachable():
    """With --heading-deg stated, base_heading does not run reach.choose_heading and must not print 'out of the arm's
    reach there: none'."""
    from tatbot_calib import station as station_mod

    fix = station_mod.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    args = SimpleNamespace(arm="xarm", heading_deg=-30.0, attitudes=[(-60.0, 0.0)], station_only=False)
    heading, unreached, said = program.base_heading(repo_root(None), args, None, {}, fix, [], None, None)
    assert heading == -30.0 and unreached == []
    assert any("unchecked against the station" in line and "keep unchecked" not in line for line in said)
    assert any("-30 deg, as stated" in line for line in said)
    assert not any("out of the arm's reach" in line for line in said)


@pytest.mark.parametrize("with_motion", [False, True])
def test_back_out_honors_stands_at_through_way_check_and_still_refuses_deeper_dip(tmp_path, monkeypatch, with_motion):
    """Arm sag 0.1 mm under floor_z must back out level through way_check/rows_check, while a deeper dip is refused."""
    from tatbot_calib import reach
    from tatbot_session import ready

    rig = FakeRig(Station(TRUTH + [0.030, 0.0, 0.0]))
    cal = calibration(tmp_path, rig, TRUTH, palette_at(TRUTH))
    cal.floor_z = 0.100
    start = halo.tool_pose(np.array([TRUTH[0], TRUTH[1], 0.0999]), 0.0)
    plan = halo.TouchPlan("side", "+d", start, np.array([1.0, 0.0, 0.0]), 0.010)
    rig.here = start[:3, 3] + [0.012, 0.0, 0.0]
    if with_motion:
        cal.motion = {"probe": {"clearance_m": 0.03}}
        monkeypatch.setattr(reach, "planned_path", lambda kin, m, q, t: np.vstack([q, np.r_[t[:3, 3], np.zeros(4)]]))
        monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, p, q: np.r_[p[:3, 3], np.zeros(4)])
    cal.back_out(plan, "S1")
    assert not cal.stuck and len(rig.goals) == 1

    rig.here = start[:3, 3] + [0.012, 0.0, 0.0]
    if with_motion:
        monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, p, q: np.r_[p[:3, 3] - [0.0, 0.0, 0.002], np.zeros(4)])
        failing = plan
    else:
        failing = halo.TouchPlan("side", "+d", start, np.array([1.0, 0.0, 0.2]), 0.010)
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.back_out(failing, "S1")
    assert cal.stuck


@pytest.mark.parametrize(("start_z", "planner_z"), [(0.100, 0.100), (0.1001, 0.1001), (0.0999, 0.1001)])
def test_a_back_out_starting_at_or_above_the_floor_cannot_plan_a_dip(tmp_path, monkeypatch, start_z, planner_z):
    from tatbot_calib import reach
    from tatbot_session import ready

    rig = FakeRig(Station(TRUTH + [0.030, 0.0, 0.0]))
    cal = calibration(tmp_path, rig, TRUTH)
    cal.floor_z = 0.100
    cal.motion = {}
    start = halo.tool_pose(np.array([*TRUTH[:2], start_z]), 0.0)
    rig.here = start[:3, 3] + [0.012, 0.0, 0.0]
    plan = halo.TouchPlan("side", "+d", start, np.array([1.0, 0.0, 0.0]), 0.010)
    measured = rig.joints()
    planned_from = measured.copy()
    planned_from[2] = planner_z
    readings = iter([measured, planned_from])
    monkeypatch.setattr(rig, "joints", lambda: next(readings))
    monkeypatch.setattr(reach, "planned_path", lambda kin, motion, q, pose: np.vstack([q, q]))
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, pose, q: np.r_[pose[:2, 3], 0.0998, np.zeros(4)])
    with pytest.raises(RuntimeError, match="under the floor"):
        cal.back_out(plan, "S1")
    assert cal.stuck and not rig.goals


def test_search_and_across_seed_handle_uninitialized_tip0_without_nan(tmp_path, monkeypatch):
    """Calibration.__init__ sets tip0=None; _last_touch must fall back to touch.tcp_m instead of returning NaN seeds."""
    from tatbot_calib import station

    rotation = halo.tool_pose(np.zeros(3), math.radians(-30.0))[:3, :3]
    ball = np.array([0.30, 0.29, 0.09])
    old_fix = station.StationFix("xarm", np.eye(4), ball - [0.002, 0.003, 0.0], "2026-10-23T02:47:00Z",
                                 "overhead_tag", {"registration_sha256": "a" * 64})
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", ball, rotation, np.array([0.0, 0.0, 0.07]), [0.0] * 7,
                                 old_fix, "old-touch", "2026-10-23T02:54:00Z")
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    cal = program.Calibration(None, SimpleNamespace(dir=tmp_path), repo_root(None), "xarm",
                              datasheet_halo("lutin-3rl-bugpin"), -30.0, None)
    assert cal.tip0 is None
    same = station.StationFix("xarm", np.eye(4), ball - [0.002, 0.003, 0.0], "2026-10-25T23:33:00Z",
                              "overhead_tag", {"registration_sha256": "a" * 64})
    seed = program.search_seed(cal, same, "lutin-3rl-bugpin")
    assert seed is not None and np.isfinite(seed).all() and np.allclose(seed[:2], ball[:2])
    other = station.StationFix("xarm", np.eye(4), ball - [0.001, 0.002, 0.0], "2026-10-25T23:33:00Z",
                               "overhead_tag", {"registration_sha256": "b" * 64})
    across = program.across_seed(cal, other, "lutin-3rl-bugpin")
    assert across is not None and np.isfinite(across).all() and np.allclose(across, [*ball[:2], other.ball[2]])

    swapped = replace(same, detail={**same.detail, "palette_identity": {"target": "inkcap_palette"}})
    assert program.search_seed(cal, swapped, touch.tool_id) is None
    assert program.across_seed(cal, swapped, touch.tool_id) is None
    with pytest.raises(station.StaleStationError, match="observed palette"):
        station.touched_palette(touch, swapped, tool_id=touch.tool_id, tcp_m=touch.tcp_m,
                                joint_offsets=touch.joint_offsets, palette_urdf=station.fitted_palette_urdf(cal.repo))
    for dx in (0.021, np.nan):
        touch.ball = old_fix.ball + [dx, 0.0, 0.0]
        assert program.search_seed(cal, same, touch.tool_id) is None
    for dx in (0.0061, np.nan):
        touch.ball = other.ball + [dx, 0.0, 0.0]
        assert program.across_seed(cal, other, touch.tool_id) is None


@pytest.mark.parametrize("fail_at", ["camera", "retreat"])
def test_close_run_closes_rig_and_finalizes_when_camera_or_retreat_fails(monkeypatch, fail_at):
    """If camera.close() or retreat() raises during teardown, close_run must still close the rig and finalize."""
    events = []
    cal = SimpleNamespace(rig=SimpleNamespace(close=lambda: events.append("rig.close")), kin=None, stuck=False)
    run_log = SimpleNamespace(finalize=lambda code, status="ok": events.append(("finalize", code, status)))
    boom = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))  # noqa: E731
    camera = SimpleNamespace(close=(lambda: boom("camera close")) if fail_at == "camera" else (lambda: None))
    monkeypatch.setattr(program, "_latched", lambda c: False)
    monkeypatch.setattr(program, "retreat",
                        (lambda r, k, c: boom("land server")) if fail_at == "retreat" else (lambda r, k, c: None))
    with pytest.raises(RuntimeError):
        program.close_run(cal, run_log, 0, camera)
    assert "rig.close" in events and ("finalize", 1, "fail") in events


def test_program_run_closes_rig_and_finalizes_when_retreat_fails(tmp_path, monkeypatch):
    """If retreat() fails in program.run's finally block, cal.rig.close() and run_log.finalize() must still run."""
    import sys

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import reach
    from tatbot_calib import station as station_mod

    fix = station_mod.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(program, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="lutin-7rl"), WIDE_HALO))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics",
                        lambda *a, **k: SimpleNamespace(n=7, fk=lambda q: np.eye(4), frame=lambda q, f: np.eye(4)))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {"probe": {"lateral_cap_m": 0.0025, "clearance_m": 0.03}})
    monkeypatch.setattr(program, "_guard", lambda *a: (None, "no guard"))
    monkeypatch.setattr(program, "world_from_base", lambda *a: None)
    monkeypatch.setattr(program, "base_heading", lambda *a: (0.0, [], []))
    monkeypatch.setattr(reach, "wrist_bodies", lambda *a: [])
    events = []
    monkeypatch.setattr(program, "Rig", lambda arm: SimpleNamespace(close=lambda: events.append("rig.close")))
    monkeypatch.setattr(program, "_stages", lambda *a: events.append("stages") or 0)
    monkeypatch.setattr(program, "_latched", lambda c: False)
    monkeypatch.setattr(program, "retreat", lambda *a: (_ for _ in ()).throw(RuntimeError("no /tatbot/land server")))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": events.append(("finalize", code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station_mod.parse_utc(fix.measured_utc), max_age_s=1e12, heading_deg=None,
                           attitudes=[], touch_path=None, station_only=True)
    with pytest.raises(RuntimeError, match="land server"):
        program.run(args)
    assert events == ["stages", "rig.close", ("finalize", 1, "fail")]


@pytest.mark.parametrize(("status", "landed"), [(4, [True]), (4, [False]), (4, []), (6, [True])])
def test_calibration_checks_the_land_actions_result(monkeypatch, status, landed):
    import sys

    monkeypatch.setitem(sys.modules, "action_msgs.msg", SimpleNamespace(GoalStatus=SimpleNamespace(STATUS_SUCCEEDED=4)))
    monkeypatch.setitem(sys.modules, "tatbot_interfaces.action", SimpleNamespace(Land=SimpleNamespace(Goal=SimpleNamespace)))
    response = SimpleNamespace(status=status, result=SimpleNamespace(landed=landed, message="controller result"))
    handle = SimpleNamespace(accepted=True, get_result_async=lambda: SimpleNamespace(result=lambda: response))
    client = SimpleNamespace(wait_for_server=lambda timeout_sec: True,
                             send_goal_async=lambda goal: SimpleNamespace(result=lambda: handle))
    ros = SimpleNamespace(spin_until_future_complete=lambda *args: None,
                          action=SimpleNamespace(ActionClient=lambda *args: client))
    rig = SimpleNamespace(node=None, arm="xarm", names=SimpleNamespace(LAND_ACTION="land"), rclpy=ros,
                          safety=SimpleNamespace(estop_ok=True))
    if status == 4 and landed == [True]:
        assert program.Rig.land(rig) == "controller result"
    else:
        with pytest.raises(RuntimeError, match="controller result"):
            program.Rig.land(rig)


def test_no_landing_is_asked_of_an_arm_a_pressed_stop_holds():
    """The driver refuses it, and the action then waits out its whole budget."""
    rig = SimpleNamespace(arm="xarm", safety=SimpleNamespace(estop_ok=False))
    with pytest.raises(RuntimeError, match="the emergency stop is pressed"):
        program.Rig.land(rig)


@pytest.mark.parametrize("fault", ["stuck", "latched", "shutdown"])
def test_calibration_closes_the_rig_and_records_its_shutdown(tmp_path, monkeypatch, fault):
    events = []

    def shutdown():
        events.append("shutdown")
        if fault == "shutdown":
            raise RuntimeError("shutdown failed")

    rig = program.Rig.__new__(program.Rig)
    rig.node = SimpleNamespace(destroy_node=lambda: events.append("close"))
    rig.rclpy = SimpleNamespace(try_shutdown=shutdown)
    cal = program.Calibration(rig, None, tmp_path, "xarm", WIDE_HALO, 0.0, None)
    cal.stuck = fault == "stuck"
    monkeypatch.setattr(program, "_latched", lambda cal: fault == "latched")
    monkeypatch.setattr(program, "retreat", lambda *args: events.append("retreat"))
    log = SimpleNamespace(finalize=lambda code, status: events.append((code, status)))
    if fault == "shutdown":
        with pytest.raises(RuntimeError, match="shutdown failed"):
            program.close_run(cal, log, 0)
        assert events == ["retreat", "close", "shutdown", (1, "fail")]
    else:
        program.close_run(cal, log, 1)
        assert events == ["close", "shutdown", (1, "fail")]


def test_world_from_base_reads_the_registration_beside_the_stack(tmp_path, monkeypatch):
    """A relative stack.yaml registration is read beside that stack.yaml; none, or a missing file, places no base."""
    from tatbot_calib import cli

    pose = np.eye(4)
    pose[:3, 3] = [0.1, -0.2, 0.3]
    (tmp_path / "overhead-registration.json").write_text(json.dumps({"world_from_arm_base": pose.tolist()}))
    stack = {"config_path": str(tmp_path / "stack.yaml"), "registration": {"xarm": "overhead-registration.json"}}
    monkeypatch.setattr(cli, "_stack", lambda repo: stack)
    assert np.allclose(program.world_from_base(tmp_path, "xarm"), pose)
    stack["registration"] = {"xarm": "gone.json"}
    assert program.world_from_base(tmp_path, "xarm") is None
    stack.pop("registration")
    assert program.world_from_base(tmp_path, "xarm") is None


def test_opening_fix_requires_current_palette_and_seat(tmp_path):
    from tatbot_calib import station

    stamp = "2026-11-21T18:00:00Z"
    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), stamp, "overhead_tag")
    path = tmp_path / "station.json"
    args = SimpleNamespace(station=path, run_started=station.parse_utc(stamp), max_age_s=1e12)
    legacy = fix.as_dict()
    path.write_text(json.dumps(legacy))
    with pytest.raises(station.StaleStationError, match="palette ID"):
        program.opening_fix(args)
    record = observed_record(fix)
    path.write_text(json.dumps(record))
    assert program.opening_fix(args).detail == fix.detail
    record["detail"]["range_check"] = {"placement": "corners", "depth_minus_corners_m": [0., 0., -.011], "settled": False}
    path.write_text(json.dumps(record))
    with pytest.raises(station.StaleStationError, match="or a lens"):
        program.opening_fix(args)
    assert station.unsettled(program.opening_fix(args, hover=True))
    record["detail"].pop("range_check")
    record["detail"]["palette_identity"]["seat"][0][3] += .001
    path.write_text(json.dumps(record))
    with pytest.raises(station.StaleStationError, match="tag seat"):
        program.opening_fix(args)
