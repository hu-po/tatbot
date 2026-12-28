"""A roll that looks for the angle the ultrasound probe sees deepest at, and the op that taps there."""
from __future__ import annotations

import collections
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_motion import plan
from tatbot_session import aim, state
from tatbot_session.executor import ArmExecutor
from tatbot_session.ledger import Ledger

BAND = [55, 87]


def _turned(rock, fan=0.0):
    return plan._local_rot("y", np.radians(rock)) @ plan._local_rot("x", np.radians(fan))


def _roll(best, *, strength=80.0, lo=-20.0, hi=20.0):
    """A 30 s roll out and back at 12 pictures a second, its far wall on the most lines at `best`."""
    t = np.arange(0.0, 30.0, 0.02)
    tilt = np.interp(t, [0.0, 7.0, 22.0, 30.0], [0.0, lo, hi, 0.0])
    echoes = []
    for when in np.arange(0.0, 30.0, 0.08):
        wall = strength * np.exp(-0.5 * ((np.interp(when, t, tilt) - best) / 9.0) ** 2)
        heard = [0b1 | (1 << 12 if line < wall else 0) for line in range(160)]   # all hear the skin, some the wall at 60 mm
        echoes.append((float(when), heard, 5.0))
    return [(when, rock, 0.0) for when, rock in zip(t.tolist(), tilt.tolist(), strict=True)], echoes


def _look_round(rock, fan, *, strength=80.0, reach=20.0):
    """A 60 s look round as plan_probe_fan flies it, the roll and then the sideways tilt, the far wall on the most lines
    at (`rock`, `fan`)."""
    t = np.arange(0.0, 60.0, 0.02)
    turn = np.interp(t % 30.0, [0.0, 7.0, 22.0, 30.0], [0.0, -reach, reach, 0.0])
    rows = np.column_stack([t, np.where(t < 30.0, turn, 0.0), np.where(t < 30.0, 0.0, turn)])
    echoes = []
    for when in np.arange(0.0, 60.0, 0.08):
        _, r, f = rows[min(len(rows) - 1, round(when / 0.02))]
        wall = strength * np.exp(-0.5 * (((r - rock) / 9.0) ** 2 + ((f - fan) / 5.0) ** 2))
        echoes.append((float(when), [1 << 12 if line < wall else 0 for line in range(160)], 5.0))
    return [tuple(row) for row in rows.tolist()], echoes


def test_a_look_round_finds_the_tilt_whichever_way_it_lies():
    sideways = aim.best_tilt(*_look_round(0.0, -14.0), BAND)    # a calf scanned along it: no roll shows the far wall
    assert (sideways["rock_deg"], sideways["fan_deg"]) == (0.0, pytest.approx(-14.0, abs=1.0)) and not sideways["edge"]
    assert sideways["lines"] > 50 and sideways["lines_level"] < 8
    rolled = aim.best_tilt(*_look_round(12.0, 0.0), BAND)
    assert (rolled["rock_deg"], rolled["fan_deg"]) == (pytest.approx(12.0, abs=1.0), 0.0) and not rolled["edge"]
    past = aim.best_tilt(*_look_round(0.0, 26.0), BAND)
    assert past["edge"] and past["rock_deg"] == 0.0 and 18.0 <= past["fan_deg"] <= 20.0
    between = aim.best_tilt(*_look_round(10.0, 5.0), BAND)       # it never stood there: one of the two it did stand at
    assert 0.0 in (between["rock_deg"], between["fan_deg"])


def test_a_tilt_reads_back_as_the_planner_turned_it():
    level = _turned(7.0, -4.0)
    for rock, fan in ((0.0, 0.0), (12.0, 0.0), (0.0, -15.0), (-20.0, 30.0)):
        assert aim.tilt_deg(level, level @ _turned(rock, fan)) == pytest.approx((rock, fan), abs=1e-9)


def test_the_best_angle_is_where_the_most_lines_hear_the_far_wall():
    tilts, echoes = _roll(12.0)
    found = aim.best_tilt(tilts, echoes, BAND)
    assert found["rock_deg"] == pytest.approx(12.0, abs=1.0) and not found["edge"]
    assert found["lines"] > found["lines_level"]


def test_a_best_at_the_end_of_the_range_says_so_and_never_leaves_it():
    found = aim.best_tilt(*_roll(28.0), BAND)
    assert found["edge"] and 18.0 <= found["rock_deg"] <= 20.0


def test_no_echo_or_no_pictures_is_no_angle():
    tilts, echoes = _roll(12.0, strength=0.0)
    assert aim.best_tilt(tilts, echoes, BAND)["rock_deg"] is None
    assert aim.best_tilt(tilts, [], BAND)["rock_deg"] is None
    assert aim.best_tilt(tilts, [(t + 1000.0, p, b) for t, p, b in echoes], BAND)["rock_deg"] is None


def _executor(tmp_path):
    ex = state.bare(ArmExecutor)
    ex.arm, ex.said, ex.echo_profiles = "xarm", [], collections.deque(maxlen=4096)
    ex.event = lambda kind, text, *a: ex.said.append(text)
    ex.now = [0.0]
    ex.clock = SimpleNamespace(utc=lambda: ex.now[0], now=lambda: ex.now[0])
    ex.kin = SimpleNamespace(fk=lambda q: np.block([[_turned(*q), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]]))
    return ex, Ledger(tmp_path / "ledger.jsonl", ex.clock)


def _fly(ex, finder, tilts, echoes, ledger):
    """Run a finder through the executor's own hooks: its ticks, the pictures that came, and the pick."""
    traj = SimpleNamespace(q=np.array([row[1:] for row in tilts]), arc_m=np.zeros(len(tilts)),
                           phase=np.full(len(tilts), plan.PHASE_DRAW))
    tick, ticks = ex._tilt_ticks(finder, lambda i: None)
    for i, (t, *_) in enumerate(tilts):
        ex.now[0] = t
        tick(i)
    ex.echo_profiles.extend(echoes)
    ex._find_aim(finder, traj, ticks, ledger)


def test_the_next_op_taps_at_the_sideways_tilt_a_look_round_found(tmp_path):
    ex, ledger = _executor(tmp_path)
    finder = {"id": "f0001", "rock_deg": [-20.0, 20.0], "fan_deg": [-20.0, 20.0], "find_band_mm": BAND}
    taps = {"id": "f0002", "motion": "roll", "rock_deg": [0.0, 0.0], "fan_deg": [0.0, 0.0], "aim_from": "f0001"}
    _fly(ex, finder, *_look_round(0.0, -14.0), ledger)
    aimed = ex._aimed(taps, ledger)
    assert aimed["rock_deg"] == [0.0, 0.0] and aimed["fan_deg"] == pytest.approx([-14.0, -14.0], abs=1.0)
    assert "deg sideways" in ex.said[0] and "deg sideways" in ex.said[1]
    assert aim.aimed({**taps, "fan_deg": [40.0, 40.0]}, -40.0, 15.0) == {**taps, "rock_deg": [-30.0] * 2, "fan_deg": [45.0] * 2}


def test_a_roll_finds_its_angle_and_the_next_op_taps_there(tmp_path):
    ex, ledger = _executor(tmp_path)
    finder = {"id": "f0001", "rock_deg": [-20.0, 20.0], "find_band_mm": BAND}
    taps = {"id": "f0002", "rock_deg": [0.0, 0.0], "aim_from": "f0001"}
    assert ex._aimed(taps, ledger)["rock_deg"] == [0.0, 0.0]                       # nothing found yet: as written
    tilts, echoes = _roll(12.0)
    ex.echo_profiles.append((0.0, [1 << 12] * 160, 5.0))                              # an earlier op's picture
    _fly(ex, finder, tilts, echoes, ledger)
    assert ex._aimed(taps, ledger)["rock_deg"] == pytest.approx([12.0, 12.0], abs=1.0)
    assert taps["rock_deg"] == [0.0, 0.0] and "the most at" in " ".join(ex.said)


def test_a_tilt_counts_from_its_own_station_and_only_on_the_skin():
    q = np.array([[0.0], [10.0], [50.0], [5.0], [15.0]])
    traj = SimpleNamespace(q=q, arc_m=np.array([0.0, 0.0, np.nan, 1.0, 1.0]),
                           phase=np.array([plan.PHASE_DRAW, plan.PHASE_DRAW, plan.PHASE_TRAVEL, plan.PHASE_DRAW, plan.PHASE_DRAW]))
    got = aim.tilts([(float(i), i) for i in range(5)], traj, lambda row: _turned(row[0]))
    assert [t for t, *_ in got] == [0.0, 1.0, 3.0, 4.0]
    assert [rock for _, rock, _ in got] == pytest.approx([0.0, 10.0, 0.0, 10.0])


def _roll_confidence(best, *, peak=0.45, lo=-20.0, hi=20.0):
    t = np.arange(0.0, 30.0, 0.02)
    tilt = np.interp(t, [0.0, 7.0, 22.0, 30.0], [0.0, lo, hi, 0.0])
    echoes = []
    for when in np.arange(0.0, 30.0, 0.08):
        score = peak * np.exp(-0.5 * ((np.interp(when, t, tilt) - best) / 8.0) ** 2)
        echoes.append((float(when), [0] * 160, 5.0, {"depth_score": float(score), "mean": float(score)}))
    return [(when, rock, 0.0) for when, rock in zip(t.tolist(), tilt.tolist(), strict=True)], echoes


def test_band_free_confidence_aim_finds_best_window_and_refuses_weak_scans(tmp_path):
    tilts, echoes = _roll_confidence(-9.0)
    found = aim.best_tilt(tilts, echoes, "auto")
    assert found["mode"] == "confidence" and found["rock_deg"] == pytest.approx(-9.0, abs=1.0)
    assert found["score"] > found["score_level"] and not found["edge"]
    assert aim.best_tilt(*_roll_confidence(-9.0, peak=0.05), "auto")["rock_deg"] is None
    assert aim.best_tilt(tilts, [(t, h, b) for t, h, b, _ in echoes], "auto")["rock_deg"] is None

    ex, ledger = _executor(tmp_path)
    finder = {"id": "f0001", "rock_deg": [-20.0, 20.0], "find_band_mm": "auto"}
    taps = {"id": "f0002", "rock_deg": [0.0, 0.0], "aim_from": "f0001"}
    _fly(ex, finder, tilts, echoes, ledger)
    assert ex._aimed(taps, ledger)["rock_deg"] == pytest.approx([-9.0, -9.0], abs=1.0)
    assert "best acoustic window at" in " ".join(ex.said)
