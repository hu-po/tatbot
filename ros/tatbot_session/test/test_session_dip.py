"""A whole palette dip through tatbot_session.cap on fake arm I/O: the real xarm-arm kinematics and planner, the
palette where the overhead camera placed it on 2026-10-05, the station touch 7 mm from that fix, a cap declared
with ink. The arm "moves" to each goal's last knot; every tick is checked. No ROS graph, no driver."""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import Kinematics, load_motion, station
from tatbot_session import rules
from tatbot_session.executor import ArmExecutor, Landed
from tatbot_session.ledger import Ledger
from test_ports import StepClock

REPO = Path(__file__).resolve().parents[3]
# a station fix of 2026-10-05: the palette in the right arm's base, and the ball the overhead fix puts there
FIX_POSE = rpy_matrix([0.38, 0.20, 0.115], [0.0, 0.0, 0.0])
TOUCH_OFFSET = np.array([-0.0025, 0.0067, -0.0026])   # where S1 found the ball from such a fix (2026-10-03)
# the touch's heading there, -60 deg (the tool upright): the arm's dips at that station dwelt at it
TOUCH_ROTATION = np.diag([1.0, -1.0, -1.0])
PAGE = rpy_matrix([0.40, -0.08, 0.150], [0.0, 0.0, 0.0])


class Scene:
    def base_pose(self, arm):
        return np.eye(4)

    def parts_clearance(self, arm, rows, parts, pads=None, skip=(), max_step_rad=None):
        return SimpleNamespace(distance_m=1.0, body_a="tool", body_b="")


class IO:
    """The arm follows each goal knot by knot to its end; a script of outcomes can stop one early. `settle`, per goal
    in order: (joint 1's offset, readings) the arm stands off the goal's end for after it, None for none."""

    def __init__(self, q):
        self.q, self.latched, self.goals, self.script = np.asarray(q, float), False, [], []
        self.settle, self.ringing = [], (0.0, 0)

    def measured(self):
        offset, reads = self.ringing
        self.ringing = (offset, reads - 1)
        return self.q + (np.eye(len(self.q))[0] * offset if reads > 0 else 0.0)

    def execute(self, traj, *, on_tick=None, should_stop=None, **_):
        self.goals.append(traj)
        status, stop = self.script.pop(0) if self.script else ("ok", None)
        stop = len(traj.t) - 1 if stop is None else stop(traj) if callable(stop) else stop
        for i in range(stop + 1):
            self.q = traj.q[i].copy()   # the arm where the goal has it at this knot
            if on_tick:
                on_tick(i)
            if should_stop and should_stop():
                status, stop = "cancelled", i
                break
        self.q = traj.q[stop].copy()
        settle = self.settle.pop(0) if self.settle else None
        self.ringing = settle or (0.0, 0)
        return status, stop, ""

    def unlatch(self):
        self.latched = False
        return True, "unlatched"

    arm, estop_ok = "xarm", True

    def flag(self, name):
        return False

    def latch_text(self):
        return "latched"


class Executor:
    """The parts of ArmExecutor a dip uses."""

    def __init__(self, repo, run_dir, kin, q, *, machine=True):
        self.repo, self.run_dir, self.arm, self.kin, self.motion = repo, run_dir, "xarm", kin, load_motion()
        self.io, self.clock = IO(q), StepClock()
        self.station_parts = []   # each set the guard was given (collision.Guard.set_station), in order
        self.node = SimpleNamespace(guard=SimpleNamespace(_lock=threading.Lock(), scene=Scene(), step_rad=0.01,
                                                          set_station=self.station_parts.append))
        self.stack = {"registration": {"xarm": str(repo / "registration.json")}}
        self.machine = object() if machine else None
        self.events, self.machine_log, self.decisions, self.snag_log = [], [], [], []
        self.cup_return = self.rinse_keepout = None
        self.moved = ""   # what moved_off_work says: the overhead read no move while the arm was at the palette

    def used(self):
        return PAGE

    def moved_off_work(self):
        return self.moved

    def knots(self, traj):
        from tatbot_motion import to_knots

        return to_knots(traj, 100.0)

    def event(self, kind, text="", op_id=""):
        self.events.append(text)

    def feedback(self, **_):
        pass

    def stop_preplan(self):
        pass

    def snag_guard(self, on):
        self.snag_log.append((on, len(self.io.goals)))

    land_requested = False

    def stopping(self):
        return self.land_requested

    def cancelled(self):
        return False

    def require_off(self, activity):
        self.machine_log.append("off")

    def machine_off(self):
        self.machine_log.append("off")

    def machine_start(self, op_id, index, ledger, *, again, land=True):
        self.machine_log.append("on")
        return "ok", ""

    def wait_decision(self, kind, op_id, index, ledger):
        from tatbot_session import rules

        self.decisions.append(kind)
        return rules.CONTINUE

    def land(self):
        raise AssertionError("not landing")


def _reach(sheet: Path, value: str) -> None:
    sheet.write_text(re.sub(r"(?m)^needle_reach_mm: .*$", f"needle_reach_mm: {value}", sheet.read_text()))


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(arm="xarm")


@pytest.fixture
def rig(tmp_path, kin, monkeypatch):
    """A checkout with the needle cartridge fitted, cap L2 declared 70% full, the station touched."""
    from tatbot_bridge.station import observe
    from tatbot_session import cap, lease

    repo = tmp_path / "repo"
    shutil.copytree(REPO / "config", repo / "config")
    shutil.copytree(REPO / "urdf", repo / "urdf")
    (repo / "registration.json").write_text("{}")
    depth = 0.0135
    (repo / "config/palette_load.yaml").write_text(yaml.safe_dump({"schema_version": 1, "utc": None, "slots": {
        "inkcap_large_2": {"ink": "nighthawk_black", "cap_present": True, "level_lower_bound_m": 0.7 * depth}}}))
    sheet = repo / "config/tools/lutin-3rl-bugpin.yaml"
    _reach(sheet, "2.0")
    monkeypatch.setattr(lease, "IN_CAP_DIR", tmp_path / "state")
    fix = station.StationFix("xarm", FIX_POSE, (FIX_POSE @ [0, 0, 0.0556, 1])[:3], "2026-10-05T01:08:32Z",
                             "overhead_tag", {"registration_sha256": "r" * 64})
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *a, **k: fix)
    start = PAGE.copy()
    start[:3, :3] = PAGE[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    start[:3, 3] += PAGE[:3, 2] * 0.010
    q = kin.solve(start, np.array(kin.arm_model.rest))   # from rest
    tcp_m = (np.linalg.inv(kin.frame(q, "xarm/tool_mount")) @ kin.fk(q))[:3, 3]
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", fix.ball + TOUCH_OFFSET, TOUCH_ROTATION,
                                 tcp_m, station.joint_offsets(repo, "xarm"), fix, "ros-calib-test", fix.measured_utc)
    path = touch.write(tmp_path / "station-touch-xarm.json")
    monkeypatch.setattr(station, "touch_path", lambda arm: path)
    resource = {"id": "black", "slot": "inkcap_large_2", "ink_id": "nighthawk_black",
                "tool": {"id": "lutin-3rl-bugpin"}, "dip": {"above_ink_m": 0.0005, "dwell_s": 0.5, "hover_m": 0.008,
                                                            "speed_m_s": 0.01, "wall_margin_m": 0.0015, "mm_per_dip": 40.0}}
    ex = Executor(repo, tmp_path / "run", kin, q)
    return SimpleNamespace(ledger=Ledger(tmp_path / "ledger.jsonl", ex.clock), ex=ex, resource=resource, touch=touch, fix=fix, observe=observe, cap=cap, lease=lease, q=q, start=start)


def test_a_dip_aims_by_the_touch_dwells_with_the_machine_on_and_returns_to_the_page(rig, kin):
    from tatbot_session import config

    assert config.tool_datasheet(rig.ex.repo, "lutin-3rl-bugpin").raw["needle_reach_mm"] == 2.0
    ledger = rig.ledger
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger) is True
    phases = [(row["phase"], row["status"]) for row in ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [(p, "ok") for p in ("approach", "descend", "dwell", "retract", "return")]
    goals = rig.ex.io.goals
    # the dwell held the tool's end over the ink at the cap the touch places, not where the fix put it
    dwell = kin.fk(goals[2].q[-1])
    touched = station.anchored(FIX_POSE, rig.touch.ball, station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"))
    from tatbot_motion.dip import read_cap

    cap = read_cap(rig.ex.repo, "inkcap_large_2", touched)
    local = np.linalg.inv(cap.base_from_cap) @ np.append(dwell[:3, 3], 1.0)
    assert np.hypot(*local[:2]) < 3e-4
    assert local[2] == pytest.approx(0.0025 + 0.0005 + 0.7 * 0.0135 + 0.0005, abs=3e-4)   # the cap seat_m up
    # the machine ran for the dwell alone, and the snag guard was off before the first goal: a cap is not the work
    assert rig.ex.machine_log == ["off", "off", "off", "on", "off", "off", "off"]
    assert rig.ex.snag_log == [(False, 0)]
    # back at the page standoff it left, out of the cap, the marker gone
    np.testing.assert_allclose(kin.fk(rig.ex.io.q)[:3, 3], rig.start[:3, 3], atol=1e-3)
    assert rig.lease.in_cap("xarm") is None
    assert any("dip inkcap_large_2 at heading +0 deg, the touch's" in text and "from the overhead fix" in text
               for text in rig.ex.events)


def test_a_dip_lowers_its_caps_declared_level_by_what_the_cartridge_takes(rig):
    """The level was declared once and never moved, so a 7RL's dips held over a medium cap's sinking ink (owner,
    2026-11-21). Each dip that ran its machine takes the datasheet's dip.uptake_ul out of the cap: the declared level
    falls by it over the bore's area, never under the lowest level the cartridge can dip at."""
    import ink_spec

    def level():
        return ink_spec.load_palette_load(rig.ex.repo)["inkcap_large_2"].level_lower_bound_m
    sheet = rig.ex.repo / "config/tools/lutin-3rl-bugpin.yaml"
    assert "  uptake_ul: 10.0 " in sheet.read_text()
    before = level()
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    assert before - level() == pytest.approx(10e-9 / (np.pi * 0.007 ** 2), abs=1e-6)   # 0.065 mm of a large cap
    assert any("inkcap_large_2 took 10 ul" in text for text in rig.ex.events)
    sheet.write_text(sheet.read_text().replace("  uptake_ul: 10.0 ", "  uptake_ul: 2000.0 "))
    assert rig.cap.dip(rig.ex, rig.resource, "d1", 2, rig.ledger) is True
    assert level() == pytest.approx(0.002 - 0.0005 + 0.0005, abs=2e-5)   # the 2 mm reach less above_ink_m, FLOOR_CLEAR_M over
    assert any("fill the cap" in text for text in rig.ex.events)
    assert rig.cap.dip(rig.ex, rig.resource, "d2", 3, rig.ledger) is True   # and it still dips there
    # a station the caller supplies (the simulator's) keeps its own levels: the checkout's file is not written
    sheet.write_text(sheet.read_text().replace("  uptake_ul: 2000.0 ", "  uptake_ul: 10.0 "))
    load = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load.read_text())
    slots["slots"]["inkcap_large_2"]["level_lower_bound_m"] = 0.009
    load.write_text(yaml.safe_dump(slots))
    before, loads = load.read_text(), ink_spec.load_palette_load(rig.ex.repo)
    rig.ex.station_reader = lambda ex, directory: (rig.fix, rig.touch, loads)
    assert rig.cap.dip(rig.ex, rig.resource, "d3", 4, rig.ledger) is True and load.read_text() == before


def test_a_sheet_moved_while_the_arm_was_at_the_palette_keeps_the_tool_clear_over_its_cap(rig, kin):
    """The simulator (2026-11-19): a mount moved during a rinse, and the dip's return took the tool back to its page
    standoff from before the move, 15.8 mm from the moved skin, before the next stroke's check saw it. The dip ends
    over its cap, out of it, and does not go back; the next stroke's own check sets the page up afresh from there."""
    rig.ex.moved = "the print's markers read the sheet 39.6 mm, -14.0 deg from where the page has it"
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    phases = [(row["phase"], row["status"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [(p, "ok") for p in ("approach", "descend", "dwell", "retract")]
    assert np.linalg.norm(kin.fk(rig.ex.io.q)[:3, 3] - rig.start[:3, 3]) > 0.050   # nowhere near the old standoff
    assert rig.lease.in_cap("xarm") is None
    assert any("not back to the page standoff from before the move" in text for text in rig.ex.events)


def test_a_draining_dip_holds_over_the_rim_with_the_machine_still_running_before_it_retracts(rig, kin):
    """A resource whose dip has a drain_s: after the dwell the tool's end rises to drain_above_rim_m over the rim and
    holds, the machine on from the dwell through the drain and off before the retract."""
    from tatbot_motion.dip import read_cap

    rig.resource["dip"] = {**rig.resource["dip"], "drain_s": 1.0, "drain_above_rim_m": 0.003}
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    phases = [(row["phase"], row["status"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [(p, "ok") for p in ("approach", "descend", "dwell", "drain", "retract", "return")]
    touched = station.anchored(FIX_POSE, rig.touch.ball, station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"))
    cap = read_cap(rig.ex.repo, "inkcap_large_2", touched)
    drain = rig.ex.io.goals[3]
    local = np.linalg.inv(cap.base_from_cap) @ np.append(kin.fk(drain.q[-1])[:3, 3], 1.0)
    assert np.hypot(*local[:2]) < 3e-4 and local[2] == pytest.approx(cap.rim_m + 0.003, abs=3e-4)
    assert drain.duration_s >= 1.0
    # off for the approach and descent, on at the dwell and again (already running) at the drain, off after it
    assert rig.ex.machine_log == ["off", "off", "off", "on", "on", "off", "off", "off"]
    assert any("a 1 s drain 3.0 mm over the rim" in text for text in rig.ex.events)
    assert rig.lease.in_cap("xarm") is None


def test_a_dwell_that_ends_off_its_place_stops_the_machine_before_the_drain(rig, monkeypatch):
    rig.resource["dip"] = {**rig.resource["dip"], "drain_s": 1.0, "drain_above_rim_m": 0.003}
    ended, seen = rig.cap.Cycle.ended, []

    def off_once(self, phase):
        if phase == "dwell" and not seen:
            seen.append(phase)
            return "off", "the tool's end is +1.50 mm from its dwell height"
        return ended(self, phase)
    monkeypatch.setattr(rig.cap.Cycle, "ended", off_once)
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    phases = [(row["phase"], row["status"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases[:5] == [("approach", "ok"), ("descend", "ok"), ("dwell", "off"), ("retract", "ok"), ("return", "ok")]
    assert phases[5:] == [(p, "ok") for p in ("approach", "descend", "dwell", "drain", "retract", "return")]
    log = rig.ex.machine_log
    assert log[log.index("on") + 1] == "off"   # the missed dwell's machine stopped before the withdrawal


def test_a_dip_goes_only_at_the_touchs_heading_and_refuses_a_cap_it_does_not_reach(rig):
    """2026-10-08: the 3RL's tip read ~10 mm off across its axis, which a turn away from the touches' heading carries
    off the cap's axis (~8 mm at 45 deg). Touched at a heading from which the arm cannot reach the cap, the dip is
    refused before anything moves, and no other heading is tried."""
    import dataclasses

    dataclasses.replace(rig.touch, rotation=np.diag([-1.0, 1.0, -1.0])).write(station.touch_path("xarm"))   # 180
    ledger = rig.ledger
    with pytest.raises(RuntimeError, match=r"the touch's heading \+180 deg does not reach cap inkcap_large_2"):
        rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger)
    assert rig.ex.io.goals == []
    assert [(row["phase"], row["status"]) for row in ledger.rows()] == [("approach", "unplanned")]
    assert any("dip inkcap_large_2 at heading +180 deg, the touch's" in text for text in rig.ex.events)


def test_a_descent_that_cannot_be_planned_leaves_no_in_cap_marker(rig, monkeypatch):
    """2026-10-24: the descent into L2 was refused by the station check before anything moved, the tool still at the
    hover, but the marker written before it was planned refused every landing until the run was resumed."""
    plan = rig.cap.Cycle.plan

    def refuse(self, phase, q):
        if phase == "descend":
            raise RuntimeError("dip: xarm/link4_0 cannot clear station part palette_estop")
        return plan(self, phase, q)
    monkeypatch.setattr(rig.cap.Cycle, "plan", refuse)
    with pytest.raises(RuntimeError, match="dip descend"):
        rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger)
    assert [(row["phase"], row["status"]) for row in rig.ledger.rows()] == [("approach", "ok"), ("descend", "unplanned")]
    assert rig.lease.in_cap("xarm") is None


def test_a_dip_its_approach_cannot_reach_from_the_pen_goes_from_over_the_page_centre(rig, monkeypatch):
    """2026-10-25: from a stroke's end at the tile's corner joint 3 met its guarded limit on the way to cap L1 and the
    run ended. The approach is planned again from over the page's centre, and the dip says so."""
    from tatbot_motion import dip as cap_motion

    plan, tried = cap_motion.plan_approach, []

    def corner(dip, **kw):
        tried.append(kw.get("via_xy"))
        if kw.get("via_xy") is None:
            raise RuntimeError("joint xarm/joint4 reaches its guarded limit (-1.5381) at sample 552")
        return plan(dip, **kw)
    monkeypatch.setattr(cap_motion, "plan_approach", corner)
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    assert tried == [None, (0.0, 0.0)]
    assert any("from where the pen stands" in text and "over the page's centre" in text for text in rig.ex.events)


def test_without_a_recorded_needle_reach_the_dwell_holds_with_the_machine_off(rig):
    sheet = rig.ex.repo / "config/tools/lutin-3rl-bugpin.yaml"
    _reach(sheet, "null")
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    assert "on" not in rig.ex.machine_log
    assert any("machine off (no needle reach recorded)" in text for text in rig.ex.events)


def test_a_rehearsals_dry_dip_flies_to_the_caps_hover_and_back_never_into_it_the_machine_off(rig, kin):
    """A hover resource (ros_program.rehearsal with dip_slot) dips dry: the approach to the cap's hover, its drop
    included, and the return, no descent into what the cap holds and the machine off throughout; a cap that is not
    there, or not declared, refuses before anything moves."""
    from tatbot_motion.dip import read_cap

    load = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load.read_text())
    slots["slots"]["inkcap_medium_1"] = {"ink": "water", "cap_present": True, "level_lower_bound_m": 0.0075}
    slots["slots"]["inkcap_medium_2"] = {"ink": None, "cap_present": False, "level_lower_bound_m": None}
    load.write_text(yaml.safe_dump(slots))
    dry = {**rig.resource, "pen_mode": "hover", "slot": "inkcap_medium_1"}
    assert rig.cap.dip(rig.ex, dry, "d0", 1, rig.ledger) is True
    phases = [(row["phase"], row["status"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [("approach", "ok"), ("return", "ok")] and "on" not in rig.ex.machine_log
    assert any("machine off (a dry dip: to the hover and back, not into the cap)" in text for text in rig.ex.events)
    touched = station.anchored(FIX_POSE, rig.touch.ball, station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"))
    cap = read_cap(rig.ex.repo, "inkcap_medium_1", touched)
    local = np.array([np.linalg.inv(cap.base_from_cap) @ np.append(kin.fk(q)[:3, 3], 1.0)
                      for goal in rig.ex.io.goals for q in goal.q])
    over = local[np.hypot(local[:, 0], local[:, 1]) < cap.bore_radius_m + 0.010]   # over the cap's opening
    assert over[:, 2].min() == pytest.approx(cap.rim_m + rig.resource["dip"]["hover_m"], abs=3e-4)   # the hover, no lower
    assert rig.lease.in_cap("xarm") is None
    np.testing.assert_allclose(kin.fk(rig.ex.io.q)[:3, 3], rig.start[:3, 3], atol=1e-3)
    goals = len(rig.ex.io.goals)
    for slot, why in (("inkcap_medium_2", "no cap"), ("inkcap_small_1", "not declared")):
        with pytest.raises(RuntimeError, match=f"a dry dip flies to a cap that stands there: {slot} is {why}"):
            rig.cap.dip(rig.ex, {**dry, "slot": slot}, "d1", 2, rig.ledger)
    assert len(rig.ex.io.goals) == goals


def test_a_rehearsals_real_dip_goes_into_its_cap_with_the_machine_off(rig):
    """A hover resource marked dip_in_cap (ros_program.rehearsal real_dips) dips as with ink, into the cap it is
    declared in and out again, but the machine stays off: the dips practised over empty caps (2026-10-28)."""
    real = {**rig.resource, "pen_mode": "hover", "dip_in_cap": True}
    assert rig.cap.dip(rig.ex, real, "d0", 1, rig.ledger) is True
    phases = [row["phase"] for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases[0] == "approach" and phases[-1] == "return" and len(phases) > 2 and "on" not in rig.ex.machine_log
    assert any("machine off (a rehearsal: into the cap)" in text for text in rig.ex.events)


def test_an_interrupted_descent_withdraws_along_the_axis_and_dips_again(rig, kin):
    rig.ex.io.script = [("ok", None), ("latched", 30)]   # the approach ends; the descent latches part way down
    ledger = rig.ledger
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger) is False   # withdrew; the executor dips again
    phases = [(row["phase"], row["status"]) for row in ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [("approach", "ok"), ("descend", "latched"), ("retract", "ok"), ("return", "ok")]
    assert rig.ex.decisions == ["latched"] and rig.lease.in_cap("xarm") is None
    retract = rig.ex.io.goals[2]
    np.testing.assert_allclose(kin.fk(retract.q[-1])[:2, 3], kin.fk(retract.q[0])[:2, 3], atol=2e-3)
    np.testing.assert_allclose(kin.fk(rig.ex.io.q)[:3, 3], rig.start[:3, 3], atol=1e-3)


@pytest.fixture
def dip_executor(rig, monkeypatch):
    """Use the session's switch, interruption and landing paths with the dip fixture's arm and station."""
    from test_session_executor import Switch

    fake = rig.ex
    stack = dict(fake.stack, session={"knot_rate_hz": 100}, safety={"landing": {"budget_s": 45}})
    ex = ArmExecutor(fake.node, fake.io, fake.kin, fake.motion, stack, fake.repo)
    ex.run_dir, ex.used, ex.moved_off_work = fake.run_dir, fake.used, fake.moved_off_work
    ex.event, ex.snag_guard, ex.machine = fake.event, fake.snag_guard, Switch()
    monkeypatch.setattr(rig.cap.Cycle, "look", lambda *args: None)
    ex._lift_clear = lambda asked: None
    ex.io.land = lambda budget: (True, "desk landing")
    return ex


def interrupted_dip(rig, ex, decision, phase):
    """The operator decides only after the stopped phase has been recorded, with power already off."""
    waits = []

    def decide(kind, op, index, ledger):
        waits.append(kind)
        row = ledger.rows()[-1]
        assert (row["event"], row["phase"], row["status"]) == ("dip_phase", phase, "latched")
        assert not ex.machine.on
        if decision == rules.CONTINUE:
            ex.io.unlatch()
        return decision

    ex.wait_decision = decide
    if decision == rules.LAND:
        with pytest.raises(Landed, match="desk landing"):
            rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    else:
        assert rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger) is False
    assert waits == ["latched"] and rig.lease.in_cap("xarm") is None
    return [(row["phase"], row["status"]) for row in rig.ledger.rows() if row.get("op") == "d1"]


@pytest.mark.parametrize("decision", [rules.CONTINUE, rules.LAND])
@pytest.mark.parametrize("phase", ["dwell", "drain"])
def test_dip_withdraws_once_when_the_arm_trips_during_power_confirmation(rig, dip_executor, phase, decision):
    ex = dip_executor
    rig.resource["dip"].update(drain_s=1.0, drain_above_rim_m=0.003)
    request = ex.machine.request
    starts = []

    def trip(on):
        reply = request(on)
        if on:
            starts.append(len(ex.io.goals))
            if len(starts) == (1 if phase == "dwell" else 2):
                assert rig.lease.in_cap("xarm") is not None
                ex.io.latched = True
        return reply

    ex.machine.request = trip
    load = ex.repo / "config/palette_load.yaml"
    before = load.read_bytes()
    phases = interrupted_dip(rig, ex, decision, phase)
    completed = ["approach", "descend"] if phase == "dwell" else ["approach", "descend", "dwell"]
    assert phases == [*((p, "ok") for p in completed), (phase, "latched"), ("retract", "ok"), ("return", "ok")]
    assert len(ex.io.goals) == len(completed) + 2
    assert starts == ([2] if phase == "dwell" else [2, 3]) and ex.machine.log == [True, False]
    assert load.read_bytes() == before


@pytest.mark.parametrize("decision", [rules.CONTINUE, rules.LAND])
def test_dip_interrupted_before_the_first_approach_needs_no_return(rig, dip_executor, decision):
    ex = dip_executor
    ex.io.latched = True
    assert interrupted_dip(rig, ex, decision, "approach") == [("approach", "latched")]
    assert ex.io.goals == [] and ex.machine.log == []
    if decision == rules.CONTINUE:
        assert rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger) is True


@pytest.mark.parametrize("decision", [rules.CONTINUE, rules.LAND])
@pytest.mark.parametrize("chained", [False, True], ids=["partway", "from-cap"])
def test_dip_interrupted_on_the_approach_uses_its_return_target(rig, dip_executor, chained, decision):
    ex = dip_executor
    if chained:
        assert rig.cap.dip(ex, rig.resource, "d0", 0, rig.ledger, onward=True)
        assert ex.cup_return is not None
        ex.io.latched = True
    else:
        ex.io.script = [("latched", 30)]
    phases = interrupted_dip(rig, ex, decision, "approach")
    assert phases == [("approach", "latched"), ("return", "ok")]
    np.testing.assert_allclose(ex.kin.fk(ex.io.q)[:3, 3], rig.start[:3, 3], atol=1e-3)


def test_dip_retries_a_healthy_switch_failure_in_place(rig, dip_executor):
    ex = dip_executor
    ex.machine.starts = False
    waits = []

    def decide(kind, *_):
        waits.append((kind, len(ex.io.goals)))
        ex.machine.starts = True
        return rules.CONTINUE

    ex.wait_decision = decide
    assert rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert waits == [("pause", 2)] and ex.machine.log == [True, False, True, False]
    assert [r["phase"] for r in rig.ledger.rows()] == ["approach", "descend", "dwell", "retract", "return"]


@pytest.mark.parametrize("phase", ["dwell", "drain"])
def test_dip_withdraws_before_landing_on_a_healthy_switch_failure(rig, dip_executor, phase):
    ex = dip_executor
    rig.resource["dip"].update(drain_s=1.0, drain_above_rim_m=0.003)
    request = ex.machine.request
    starts, waits = [], []

    def fail_on_phase(on):
        if on:
            starts.append(len(ex.io.goals))
            if len(starts) == (1 if phase == "dwell" else 2):
                ex.machine.starts = False
        return request(on)

    def decide(kind, *_):
        waits.append(kind)
        assert rig.lease.in_cap("xarm") is not None and not ex.machine.on
        return rules.LAND

    ex.machine.request, ex.wait_decision = fail_on_phase, decide
    load = ex.repo / "config/palette_load.yaml"
    before = load.read_bytes()
    with pytest.raises(Landed, match="desk landing"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    completed = ["approach", "descend"] if phase == "dwell" else ["approach", "descend", "dwell"]
    phases = [(r["phase"], r["status"]) for r in rig.ledger.rows() if r["event"] == "dip_phase"]
    assert waits == ["pause"] and rig.lease.in_cap("xarm") is None
    assert phases == [*((p, "ok") for p in completed), ("retract", "ok"), ("return", "ok")]
    assert load.read_bytes() == before


def test_dip_holds_in_cap_without_unlatching_on_controller_error(rig, dip_executor, monkeypatch):
    ex = dip_executor
    errored, unlatched = [False], []
    ex.io.flag = lambda name: errored[0] and name == "controller_error"
    monkeypatch.setattr(ex.io, "unlatch", lambda: unlatched.append(True) or (True, "unlatched"))
    execute = ex.io.execute

    def fault_after_descend(traj, **kw):
        res = execute(traj, **kw)
        if len(ex.io.goals) == 2:
            ex.io.latched, errored[0] = True, True
        return res

    ex.io.execute = fault_after_descend
    ex.wait_decision = lambda kind, *_: rules.LAND if kind == "latched" else pytest.fail(f"unexpected {kind}")
    with pytest.raises(RuntimeError, match="controller reports an error"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert unlatched == [] and ex.machine.log == [] and len(ex.io.goals) == 2
    assert rig.lease.in_cap("xarm") is not None
    phases = [(r["phase"], r["status"]) for r in rig.ledger.rows() if r["event"] == "dip_phase"]
    assert phases == [("approach", "ok"), ("descend", "ok"), ("dwell", "latched")]


def test_missing_off_reply_keeps_the_cap_marker_and_the_latch(rig, dip_executor):
    ex = dip_executor
    ex.machine.starts = False

    def decide(*_):
        ex.io.latched = True
        ex.machine.wait = lambda *args: False
        return rules.LAND

    ex.wait_decision = decide
    with pytest.raises(RuntimeError, match="current machine-off command"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert ex.io.latched and rig.lease.in_cap("xarm") and len(ex.io.goals) == 2


def test_land_accepted_before_the_switch_pause_allows_its_withdrawal(rig, dip_executor):
    ex = dip_executor
    assert ex.begin_goal()
    ex.machine.starts = False

    def event(kind, *_):
        if kind == "pause":
            assert ex.decide(rules.LAND)[0] and ex.land_requested

    ex.event = event
    try:
        with pytest.raises(Landed, match="desk landing"):
            rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    finally:
        ex.end_goal()
    assert rig.lease.in_cap("xarm") is None
    assert [r["phase"] for r in rig.ledger.rows()] == ["approach", "descend", "retract", "return"]


def test_controller_fault_supersedes_a_switch_pause_and_the_next_draw_can_withdraw(rig, dip_executor):
    ex = dip_executor
    ex.machine.starts = False
    ex.stack["session"]["resume_timeout_s"] = 120.0
    ex.io.flag = lambda name: ex.io.latched and name == "controller_error"

    def trip(kind, *_):
        if kind == "pause":
            ex.io.latched = True

    ex.event = trip
    # Bound a broken wait so the regression fails on the desk instead of hanging.
    until = time.monotonic() + 10
    ex.cancelled = lambda: time.monotonic() > until
    with pytest.raises(RuntimeError, match="controller reports an error"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    marker = rig.lease.in_cap("xarm")
    assert marker and len(ex.io.goals) == 2
    ex.io.flag = lambda name: False  # controller recovered, arm still latched
    rig.cap.withdraw_after_restart(ex, {}, marker, rig.ledger)
    assert not ex.io.latched and rig.lease.in_cap("xarm") is None
    assert [r["phase"] for r in rig.ledger.rows()][-2:] == ["retract", "return"]


@pytest.mark.parametrize("phase", ["retract", "return"])
@pytest.mark.parametrize("stop", ["latched", "estop", "controller_error", "cancel"])
def test_a_stop_during_withdrawal_planning_holds_at_the_last_verified_phase(rig, dip_executor, monkeypatch, phase, stop):
    ex = dip_executor
    ex.machine.starts = False
    ex.wait_decision = lambda *_: rules.LAND
    plan = rig.cap.Cycle.plan
    stopped = False

    def interrupt(cycle, name, q):
        nonlocal stopped
        traj = plan(cycle, name, q)
        if name == phase:
            stopped = True
            ex.io.latched = stop == "latched"
            ex.io.estop_ok = stop != "estop"
        return traj

    monkeypatch.setattr(rig.cap.Cycle, "plan", interrupt)
    ex.cancelled = lambda: stopped and stop == "cancel"
    ex.io.flag = lambda name: stopped and stop == name == "controller_error"
    with pytest.raises(rig.cap.Cancelled if stop == "cancel" else RuntimeError):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert stopped and len(ex.io.goals) == (2 if phase == "retract" else 3)
    assert (rig.lease.in_cap("xarm") is not None) == (phase == "retract")
    assert not ex.machine.on


def test_a_marked_descent_stopped_at_the_hover_can_land(rig, dip_executor):
    ex = dip_executor
    ex.io.script = [("ok", None), ("latched", 0)]
    ex.wait_decision = lambda *_: rules.LAND
    with pytest.raises(Landed, match="desk landing"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert rig.lease.in_cap("xarm") is None


def test_a_short_hover_cannot_clear_the_marker_with_the_needles_below_the_rim(rig, dip_executor):
    ex = dip_executor
    rig.resource["dip"]["hover_m"] = 0.001  # less than this cartridge's 2 mm reach
    ex.machine.starts = False
    ex.wait_decision = lambda *_: rules.LAND
    with pytest.raises(RuntimeError, match="not cleared the cap rim"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert rig.lease.in_cap("xarm") and len(ex.io.goals) == 3


def test_an_unmeasured_needle_cartridge_uses_its_stroke_for_rim_clearance(rig, dip_executor):
    ex = dip_executor
    _reach(ex.repo / "config/tools/lutin-3rl-bugpin.yaml", "null")   # stroke_mm is 4.0
    rig.resource["dip"]["hover_m"] = 0.001
    ex.io.script = [("ok", None), ("latched", 30)]
    ex.wait_decision = lambda *_: rules.LAND
    with pytest.raises(RuntimeError, match="not cleared the cap rim"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert rig.lease.in_cap("xarm") and len(ex.io.goals) == 3


def test_an_unmarked_short_hover_below_the_rim_cannot_land_after_a_sheet_move(rig, dip_executor):
    ex = dip_executor
    rig.resource["dip"]["hover_m"] = 0.001  # less than this cartridge's 2 mm reach
    ex.moved_off_work = lambda: "sheet moved"
    execute = ex.io.execute

    def latch_after_approach(traj, **kw):
        res = execute(traj, **kw)
        if len(ex.io.goals) == 1:
            ex.io.latched = True
        return res

    ex.io.execute = latch_after_approach
    ex.wait_decision = lambda *_: rules.LAND
    with pytest.raises(RuntimeError, match="not cleared the cap rim"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert len(ex.io.goals) == 2


def test_a_safety_stop_after_a_long_switch_pause_transfers_to_the_latched_wait(rig, dip_executor):
    import queue

    ex = dip_executor
    ex.clock = StepClock()
    ex.stack["session"]["resume_timeout_s"] = 60.0
    ex.machine.starts = False
    waits, orig_wait = [], ex.wait_decision

    def track_wait(kind, *args):
        waits.append(kind)
        if kind == "latched":
            return rules.LAND
        return orig_wait(kind, *args)

    ex.wait_decision = track_wait
    polls = [0]

    def advance_clock(block=True, timeout=None):
        if block:
            polls[0] += 1
            if polls[0] == 1:
                ex.clock.t += 65.0
                ex.io.latched = True
        raise queue.Empty()

    ex.decisions.get = advance_clock
    with pytest.raises(Landed, match="desk landing"):
        rig.cap.dip(ex, rig.resource, "d1", 1, rig.ledger)
    assert waits == ["pause", "latched"]
    phases = [(r["phase"], r["status"]) for r in rig.ledger.rows() if r["event"] == "dip_phase"]
    assert ("dwell", "latched") in phases and rig.lease.in_cap("xarm") is None


def lagging(kin, short_m):
    def stop(traj):   # the knot the arm has reached when the goal ends short_m under its last one
        z = np.array([kin.fk(q)[2, 3] for q in traj.q])
        return int(np.argmax(z >= z[-1] - short_m))

    return stop


@pytest.mark.parametrize(("short_m", "status"), [(0.003, "ok"), (0.005, "off")])
def test_a_retract_may_end_a_little_under_its_hover_as_the_arm_catches_up(rig, kin, short_m, status):
    """2026-10-05: a retract out of cap M2 ended 0.5 mm under its hover and the dip stopped for a decision, though
    the tool was 7.5 mm over the rim. Ending within HOVER_LAG_M (4 mm since the stops were doubled) goes on; one
    further short withdraws and dips again once with no key."""
    rig.ex.io.script = [("ok", None)] * 3 + [("ok", lagging(kin, short_m))]
    ledger = rig.ledger
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger) is True
    phases = [(row["phase"], row["status"]) for row in ledger.rows() if row["event"] == "dip_phase"]
    assert phases[3] == ("retract", status) and rig.ex.decisions == []
    if status == "off":   # out along the axis, back to the page, then the whole dip again
        assert phases[4:] == [("retract", "ok"), ("return", "ok")] + [
            (p, "ok") for p in ("approach", "descend", "dwell", "retract", "return")]
    assert rig.lease.in_cap("xarm") is None


def test_a_phase_off_its_place_twice_waits_for_a_decision(rig, kin):
    rig.ex.io.script = [("ok", None)] * 3 + [("ok", lagging(kin, 0.005))] + [("ok", None)] * 5 + [
        ("ok", lagging(kin, 0.005))]
    ledger = rig.ledger
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger) is False   # withdrew; the executor dips again
    assert rig.ex.decisions == ["latched"]
    assert [row["status"] for row in ledger.rows() if row.get("phase") == "retract"] == ["off", "ok", "off", "ok"]


@pytest.mark.parametrize(("settle", "returns"), [
    ([(0.008, 3)], 1),        # ~2.3 mm off for three readings, then on its place: no second goal
    ([(0.012, 99)], 2),       # ~3.5 mm off for good: planned again once from there, and on its place
    ([(0.012, 99)] * 2, 2),   # off after the second too: the dip is made, and goes on from where the arm is
])
def test_a_return_is_judged_once_the_arm_settles_and_a_miss_never_waits(rig, kin, settle, returns):
    """2026-10-20: two returns judged as their goals ended read 1.09, then 1.66 mm off the page standoff while joint 4
    rang after the quintic stop, and the second ended a tattoo with the arm holding."""
    rig.ex.io.settle = [None] * 4 + settle
    ledger = rig.ledger
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, ledger) is True
    statuses = [row["status"] for row in ledger.rows() if row["event"] == "dip_phase" and row["phase"] == "return"]
    assert len(statuses) == returns and statuses[-1] == ("missed" if len(settle) == 2 else "ok")
    assert rig.ex.decisions == [] and len(rig.ex.io.goals) == 4 + returns
    assert [phase for phase in (row.get("phase") for row in ledger.rows()) if phase == "approach"] == ["approach"]
    if returns == 1:
        assert rig.ex.clock.t == pytest.approx(0.15)   # three readings 50 ms apart
    else:
        assert any("planned again from where the arm stands" in text for text in rig.ex.events)


@pytest.mark.parametrize(("change", "message"), [
    ("tool", "touched with lutin-3rl-bugpin, and other-machine is fitted"),   # another machine
    ("moved", "the palette moved"),
    ("load", "must be declared with nighthawk_black"),
])
def test_a_dip_the_touch_or_the_cap_cannot_speak_for_is_refused_before_anything_moves(rig, monkeypatch, change, message):
    if change == "tool":
        (rig.ex.repo / "config/tools/other-machine.yaml").write_text("body: Other machine\n")
        rig.resource["tool"] = {"id": "other-machine"}
    elif change == "moved":
        moved = station.StationFix("xarm", FIX_POSE.copy(), rig.fix.ball + [0.004, 0, 0], rig.fix.measured_utc,
                                   "overhead_tag", rig.fix.detail)
        moved.base_from_palette[0, 3] += 0.004
        monkeypatch.setattr("tatbot_bridge.station.observe", lambda *a, **k: moved)
    else:
        (rig.ex.repo / "config/palette_load.yaml").write_text(yaml.safe_dump({"slots": {}}))
    with pytest.raises((station.StaleStationError, RuntimeError), match=message):
        rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger)
    assert rig.ex.io.goals == []


def test_the_touch_carries_a_small_tcp_change_with_it(rig):
    delta = np.array([0.0004, -0.0003, 0.0])
    placed = station.touched_palette(rig.touch, rig.fix, tool_id="lutin-3rl-bugpin", tcp_m=rig.touch.tcp_m + delta,
                                     joint_offsets=rig.touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf")
    ball = (placed @ np.append(station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"), 1.0))[:3]
    np.testing.assert_allclose(ball, rig.touch.ball + rig.touch.rotation @ delta, atol=1e-12)
    with pytest.raises(station.StaleStationError, match="the tcp moved"):
        station.touched_palette(rig.touch, rig.fix, tool_id="lutin-3rl-bugpin", tcp_m=rig.touch.tcp_m + [0.01, 0, 0],
                                joint_offsets=rig.touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf")
    assert json.loads(station.touch_path("xarm").read_text())["schema"] == station.TOUCH_SCHEMA


def test_another_cartridge_in_the_same_machine_carries_the_touch(rig):
    assert station.same_machine(REPO, "lutin-3rl-bugpin", "lutin-5rl-mast")
    assert not station.same_machine(REPO, "lutin-3rl-bugpin", "other-machine")
    delta = np.array([0.0, 0.0, 0.0012])      # the other cartridge 1.2 mm longer, as the wrist gauge's fits say
    placed = station.touched_palette(rig.touch, rig.fix, tool_id="lutin-5rl-mast", tcp_m=rig.touch.tcp_m + delta,
                                     joint_offsets=rig.touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf",
                                     same_body=True)
    ball = (placed @ np.append(station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"), 1.0))[:3]
    np.testing.assert_allclose(ball, rig.touch.ball + rig.touch.rotation @ delta, atol=1e-12)
    with pytest.raises(station.StaleStationError, match="the station was touched with"):
        station.touched_palette(rig.touch, rig.fix, tool_id="lutin-5rl-mast", tcp_m=rig.touch.tcp_m,
                                joint_offsets=rig.touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf")


@pytest.mark.parametrize("shift_m", [0.0005, 0.0015])
def test_a_palette_moved_under_twice_the_fixs_repeat_is_dipped_at_the_carried_ball(rig, kin, monkeypatch, shift_m):
    """Past the fix's 1 mm repeatability the touched ball is carried across by the fixes' own shift, up to twice it
    (2026-10-20: every stop doubled); within it the ball stays where the touches found it. 4 mm refuses."""
    moved = station.StationFix("xarm", FIX_POSE.copy(), rig.fix.ball + [shift_m, 0, 0], rig.fix.measured_utc,
                               "overhead_tag", rig.fix.detail)
    moved.base_from_palette[0, 3] += shift_m
    placed = station.touched_palette(rig.touch, moved, tool_id="lutin-3rl-bugpin", tcp_m=rig.touch.tcp_m,
                                     joint_offsets=rig.touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf")
    ball = (placed @ np.append(station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"), 1.0))[:3]
    carried = shift_m if shift_m > station.MOVED_M["overhead_tag"] else 0.0
    np.testing.assert_allclose(ball, rig.touch.ball + [carried, 0, 0], atol=1e-9)
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *a, **k: moved)
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True


@pytest.mark.parametrize("holder_shift_m, carried_m", [(0.0015, 0.0), (0.0, 0.0011), (None, 0.0011)])
def test_a_shift_the_rinse_holder_shares_is_the_cameras_and_is_not_carried(rig, holder_shift_m, carried_m):
    """The overhead's fixes of the palette stepped 1.04 mm overnight and the rinse holder's 1.4-1.6 mm the same way;
    the dips followed, 1.1 mm off the ball a touch then found (ros-calib run 76dc, 2026-11-22). A shift the holder
    shares is not carried; one it does not share, or with no holder placed, is."""
    holder = rpy_matrix([0.30, 0.22, FIX_POSE[2, 3] - 0.013], [0.0, 0.0, 0.4])
    touch = dataclasses.replace(rig.touch, fix=dataclasses.replace(
        rig.touch.fix, rinse=None if holder_shift_m is None else holder))
    moved = station.StationFix("xarm", FIX_POSE.copy(), rig.fix.ball + [0.0011, 0, 0], rig.fix.measured_utc,
                               "overhead_tag", rig.fix.detail)
    moved.base_from_palette[0, 3] += 0.0011
    if holder_shift_m is not None:
        moved.rinse = holder.copy()
        moved.rinse[0, 3] += holder_shift_m
    placed = station.touched_palette(touch, moved, tool_id="lutin-3rl-bugpin", tcp_m=touch.tcp_m,
                                     joint_offsets=touch.joint_offsets, palette_urdf=REPO / "urdf/merged_palette_v9.urdf")
    ball = (placed @ np.append(station.ball_in_palette(REPO / "urdf/merged_palette_v9.urdf"), 1.0))[:3]
    np.testing.assert_allclose(ball, touch.ball + [carried_m, 0, 0], atol=1e-9)


def test_a_rinse_dips_into_the_cup_in_its_holder_carried_to_the_touched_palette(rig, kin):
    """The rinse cup stands off the palette: the fix places its holder by its own tag, and the dip aims at it as that
    fix has it against the palette, moved as the touch moved the palette (tatbot_motion.rinse)."""
    holder = rpy_matrix([0.30, 0.22, FIX_POSE[2, 3] - 0.013], [0.0, 0.0, 0.4])   # on the palette's table
    rig.fix.rinse = holder
    rig.fix.detail["rinse"] = {"gap_mm": 190.0, "rise_mm": 19.0}
    load = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load.read_text())
    slots["slots"]["rinse_cup"] = {"ink": "water", "cap_present": True, "level_lower_bound_m": 0.020}
    load.write_text(yaml.safe_dump(slots))
    water = {**rig.resource, "slot": "rinse_cup", "ink_id": "water",
             "dip": {**rig.resource["dip"], "above_ink_m": 0.0, "dwell_s": 0.5}}
    assert rig.cap.dip(rig.ex, water, "t0", 1, rig.ledger) is True
    phases = [(row["phase"], row["status"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [(p, "ok") for p in ("approach", "descend", "dwell", "retract", "return")]
    carried = holder.copy()
    carried[:3, 3] += TOUCH_OFFSET
    local = np.linalg.inv(carried) @ np.append(kin.fk(rig.ex.io.goals[2].q[-1])[:3, 3], 1.0)
    assert np.hypot(*local[:2]) < 3e-4                                  # on the cup's axis
    assert local[2] == pytest.approx(0.004 + 0.001 + 0.020, abs=3e-4)    # the pocket's floor, the cup's, the water
    assert any("dip rinse_cup" in text and "the holder's tag 190 mm from the palette's root" in text
               for text in rig.ex.events)


def test_a_rinse_before_a_dip_drains_and_goes_from_its_cup_to_the_ink_never_back_over_the_page(rig, kin):
    """A rinse made `onward` ends over its cup once it has drained, and the ink's dip leaves from there and returns
    to the page standoff the rinse left: the arm crossed back over the skin between them (owner, 2026-11-16)."""
    from tatbot_contracts.dip import rinse_drain

    holder = rpy_matrix([0.30, 0.22, FIX_POSE[2, 3] - 0.013], [0.0, 0.0, 0.4])
    rig.fix.rinse = holder
    rig.fix.detail["rinse"] = {"gap_mm": 190.0, "rise_mm": 19.0}
    load = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load.read_text())
    slots["slots"]["rinse_cup"] = {"ink": "water", "cap_present": True, "level_lower_bound_m": 0.020}
    load.write_text(yaml.safe_dump(slots))
    water = {**rig.resource, "slot": "rinse_cup", "ink_id": "water",
             "dip": {**rig.resource["dip"], "above_ink_m": 0.0, "dwell_s": 0.5, **rinse_drain({})}}
    assert rig.cap.dip(rig.ex, water, "t0", 1, rig.ledger, onward=True) is True
    carried = holder.copy()
    carried[:3, 3] += TOUCH_OFFSET
    over_cup = np.linalg.inv(carried) @ np.append(kin.fk(rig.ex.io.q)[:3, 3], 1.0)
    assert np.hypot(*over_cup[:2]) < 1e-3 and over_cup[2] > 0.020         # at the cup's hover, not the page
    np.testing.assert_allclose(rig.ex.cup_return[:3, 3], rig.start[:3, 3], atol=1e-3)
    assert rig.cap.dip(rig.ex, rig.resource, "d1", 2, rig.ledger) is True
    phases = [(row["op"], row["phase"]) for row in rig.ledger.rows() if row["event"] == "dip_phase"]
    assert phases == [*(("t0", p) for p in ("approach", "descend", "dwell", "drain", "retract")),
                      *(("d1", p) for p in ("approach", "descend", "dwell", "retract", "return"))]
    assert rig.ex.cup_return is None
    np.testing.assert_allclose(kin.fk(rig.ex.io.q)[:3, 3], rig.start[:3, 3], atol=1e-3)   # the page it left
    # between the cup and the cap the tool never came down to the page's standoff
    crossing = rig.ex.io.goals[5]
    assert min(np.linalg.norm(kin.fk(q)[:2, 3] - rig.start[:2, 3]) for q in crossing.q) > 0.050


def test_a_rinse_is_refused_when_the_fix_did_not_place_the_holder_and_an_ink_dip_goes_on(rig):
    rig.fix.detail["rinse"] = {"why": "placed in 0 of 8 shots (the rinse holder's tag unseen)"}
    water = {**rig.resource, "slot": "rinse_cup", "ink_id": "water"}
    with pytest.raises(station.StaleStationError, match="did not place the rinse holder: placed in 0 of 8 shots"):
        rig.cap.dip(rig.ex, water, "t0", 1, rig.ledger)
    assert not rig.ex.io.goals
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True



def test_batch_station_snapshot_and_marker_are_run_local(rig):
    import ink_spec

    directory = rig.ex.run_dir / "station"
    rig.ex.cap_state_dir = directory
    rig.lease.mark_in_cap("xarm", {"run": "other"})
    reads = []

    def snapshot(ex, where):
        reads.append(where.parent)
        return rig.fix, rig.touch, ink_spec.load_palette_load(ex.repo)

    rig.ex.station_reader = snapshot
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 0, rig.ledger)
    assert reads == [directory]
    assert rig.lease.in_cap("xarm", directory) is None
    assert rig.lease.in_cap("xarm") == {"run": "other"}


@pytest.fixture
def water(rig):
    rig.fix.rinse = rpy_matrix([0.30, 0.22, FIX_POSE[2, 3] - 0.013], [0.0, 0.0, 0.4])
    rig.fix.detail["rinse"] = {"gap_mm": 190.0, "rise_mm": 19.0}
    load = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load.read_text())
    slots["slots"]["rinse_cup"] = {"ink": "water", "cap_present": True, "level_lower_bound_m": 0.020}
    load.write_text(yaml.safe_dump(slots))
    return {**rig.resource, "slot": "rinse_cup", "ink_id": "water",
            "dip": {**rig.resource["dip"], "above_ink_m": 0.0}}


def _next_holder_fix(rig, monkeypatch, *, holder=None, disagree=False):
    """Use the bridge's own result for a burst of missing or inconsistent holder observations."""
    from fiducials import load_inventory
    from tatbot_bridge.station import _RinseView

    detail = rig.fix.detail["rinse"]
    if holder is None:
        target = load_inventory(rig.ex.repo / "config/fiducials.json").target("rinse")
        view = _RinseView(rig.ex.repo, target, {"world_from_arm_base": np.eye(4)})
        if disagree:
            moved = rig.fix.rinse.copy()
            moved[0, 3] += 0.010
            rows = [{"base_from_rinse": pose} for pose in (rig.fix.rinse, moved)] * 4
        else:
            rows = view.solve([view.look({"stamp_ns": i}, []) for i in range(8)])
        holder, detail = view.fix(rows, rig.fix.base_from_palette)
        assert holder is None
    fix = dataclasses.replace(rig.fix, rinse=holder, detail={**rig.fix.detail, "rinse": detail})
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args: fix)
    return fix


@pytest.mark.parametrize("loss", ["registration", "palette", "holder", "disagreement"])
def test_restart_requires_a_fresh_target_even_with_an_old_marker_fix(rig, water, monkeypatch, loss):
    from tatbot_bridge.station import UnmeasuredError

    resource = water if loss in ("holder", "disagreement") else rig.resource
    rig.ex.io.script = [("ok", None), ("ok", None), ("cancelled", 10)]
    monkeypatch.setattr(rig.ex, "cancelled", lambda: True)
    with pytest.raises(rig.cap.Cancelled):
        rig.cap.dip(rig.ex, resource, "d0", 1, rig.ledger)
    written = rig.lease.in_cap("xarm")
    marker = {**written, "fix": rig.fix.as_dict()}   # a marker written by the earlier executor
    rig.lease.mark_in_cap("xarm", marker)
    marker = rig.lease.in_cap("xarm")
    rig.ex.io.goals.clear()
    monkeypatch.setattr(rig.ex, "cancelled", lambda: False)
    if loss == "registration":
        (rig.ex.repo / "registration.json").unlink()
        monkeypatch.setattr("tatbot_bridge.station.observe", rig.observe)
        error, message = UnmeasuredError, "no adopted registration"
    elif loss == "palette":
        def unseen_palette(*args):
            raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots")

        monkeypatch.setattr("tatbot_bridge.station.observe", unseen_palette)
        error, message = UnmeasuredError, "palette tag in 0 of 24 shots"
    else:
        _next_holder_fix(rig, monkeypatch, disagree=loss == "disagreement")
        error, message = station.StaleStationError, "did not place the rinse holder"
    with pytest.raises(error, match=message):
        rig.cap.withdraw_after_restart(rig.ex, {}, marker, rig.ledger)
    assert rig.ex.io.goals == []
    assert rig.lease.in_cap("xarm") == marker
    assert "fix" not in written


@pytest.fixture
def rinse_posts(rig, water, monkeypatch):
    """Capture the holder posts passed to collision checking, including their top, radius, height and axis."""
    posts = {}
    scene = rig.ex.node.guard.scene
    clearance = scene.parts_clearance

    def record(arm, rows, parts, **kwargs):
        if kwargs["skip"]:  # body check, before the tool's active-cap exclusion
            posts.clear()
            for part in parts:
                if part[0] in ("rinse_cup", "rinse_tag"):
                    name, _, at, radius, height, up = part
                    assert name not in posts
                    posts[name] = np.r_[at, radius, height, up]
        return clearance(arm, rows, parts, **kwargs)

    monkeypatch.setattr(scene, "parts_clearance", record)
    assert rig.cap.dip(rig.ex, water, "t0", 0, rig.ledger, onward=True)
    assert posts.keys() == {"rinse_cup", "rinse_tag"}
    return posts


def test_onward_ink_uses_the_rinses_base_frame_posts_once(rig, rinse_posts, monkeypatch):
    before = rinse_posts.copy()
    fix = _next_holder_fix(rig, monkeypatch)
    # A small palette shift is within the touch's allowance. The collision world's origin also changes.
    shift = np.array([0.0015, 0.0, 0.0])
    fix.base_from_palette = FIX_POSE.copy()
    fix.base_from_palette[:3, 3] += shift
    fix.ball = rig.fix.ball + shift
    world_offset = np.array([0.10, -0.15, 0.30])
    monkeypatch.setattr(rig.ex.node.guard.scene, "base_pose", lambda arm: rpy_matrix(world_offset, [0, 0, 0]))
    assert rig.cap.dip(rig.ex, rig.resource, "d1", 1, rig.ledger)
    assert rinse_posts.keys() == before.keys()
    for name, post in before.items():
        np.testing.assert_allclose(rinse_posts[name][:3], post[:3] + world_offset, atol=1e-12)
        np.testing.assert_allclose(rinse_posts[name][3:], post[3:], atol=1e-12)
    assert rig.cap.dip(rig.ex, rig.resource, "d2", 2, rig.ledger)
    assert not rinse_posts


def test_onward_ink_prefers_the_fresh_holder_pose(rig, rinse_posts, monkeypatch):
    before = rinse_posts.copy()
    shift = np.array([0.009, -0.006, 0.0])
    holder = rig.fix.rinse.copy()
    holder[:3, 3] += shift
    _next_holder_fix(rig, monkeypatch, holder=holder)
    assert rig.cap.dip(rig.ex, rig.resource, "d1", 1, rig.ledger)
    for name, post in before.items():
        np.testing.assert_allclose(rinse_posts[name][:3], post[:3] + shift, atol=1e-12)


def test_onward_ink_discards_the_posts_when_holder_shots_disagree(rig, rinse_posts, monkeypatch):
    _next_holder_fix(rig, monkeypatch, disagree=True)
    assert rig.cap.dip(rig.ex, rig.resource, "d1", 1, rig.ledger)
    assert not rinse_posts


def test_a_refused_cycle_consumes_the_onward_keepout(rig, rinse_posts, monkeypatch):
    _next_holder_fix(rig, monkeypatch)
    with pytest.raises(RuntimeError, match="must be declared"):
        rig.cap.dip(rig.ex, {**rig.resource, "ink_id": "wrong"}, "d1", 1, rig.ledger)
    assert rig.cap.dip(rig.ex, rig.resource, "d2", 2, rig.ledger)
    assert not rinse_posts


@pytest.mark.parametrize("phase", ["dwell", "drain"])
def test_dip_phase_turns_machine_off_if_planning_dwell_or_drain_fails(phase):
    """Cycle.phase starts the tattoo machine before planning dwell/drain; a planning failure must turn it off."""
    from types import SimpleNamespace

    from tatbot_session import cap

    machine_log, rows = [], []

    def machine_start(*args, **kwargs):
        machine_log.append("on")
        return "ok", ""

    ex = SimpleNamespace(
        arm="xarm",
        io=SimpleNamespace(measured=lambda: np.zeros(7)),
        machine_start=machine_start,
        machine_off=lambda: machine_log.append("off"),
        require_off=lambda why: machine_log.append(f"require_off:{why}"),
        knots=lambda traj: traj,
    )
    ledger = SimpleNamespace(append=lambda *args, **kwargs: rows.append((args, kwargs)))

    cycle = cap.Cycle.__new__(cap.Cycle)
    cycle.ex = ex
    cycle.dip = SimpleNamespace(cap=SimpleNamespace(slot="inkcap_small_1"))
    cycle.op_id = "d0"
    cycle.index = 0
    cycle.machine = True
    cycle.ledger = ledger
    cycle.plan = lambda ph, q: (_ for _ in ()).throw(RuntimeError("cannot solve phase"))

    with pytest.raises(RuntimeError, match=f"dip {phase}: cannot solve phase"):
        cycle.phase(phase)
    assert machine_log == ["on", "off"]
    assert len(rows) == 1 and rows[0][1]["status"] == "unplanned"


def test_retract_needs_the_stopped_needle_group_above_the_measured_rim(rig):
    _reach(rig.ex.repo / "config/tools/lutin-3rl-bugpin.yaml", "4.0")
    cycle = rig.cap.Cycle(rig.ex, rig.resource, "d0", 0, rig.ledger)
    pose = cycle.dip.at(cycle.dip.cap.rim_m + 0.0041)
    with pytest.raises(RuntimeError, match="needles.*rim"):
        cycle.at_end("retract", pose)


def test_departure_checks_the_needles_again_at_the_previous_rim(rig, water, monkeypatch):
    origin = rig.cap.Cycle(rig.ex, water, "t0", 0, rig.ledger, onward=True)
    _next_holder_fix(rig, monkeypatch)   # the ink fix carries the rinse posts when it cannot see the holder
    dest = rig.cap.Cycle(rig.ex, rig.resource, "d1", 1, rig.ledger, rinse_keepout=origin.rinse_keepout)
    pose = origin.dip.at(origin.dip.hover_height_m)
    q_clear = rig.ex.kin.solve(pose, rig.q)
    origin.at_end("retract", rig.ex.kin.fk(q_clear))
    pose[:3, 3] -= (origin.dip.settings["hover_m"] - 0.0021) * origin.dip.cap.axis
    q_low = rig.ex.kin.solve(pose, q_clear, tol=1e-10)
    # Both departures start clear. A later joint row loses the separation at the rinse cup.
    for cycle, stage in ((origin, "cap_exit"), (dest, "page_lift")):
        with pytest.raises(RuntimeError, match="needles.*rim of rinse_cup"):
            cycle.check(stage, [q_clear, q_low])
    origin.check("retract", [q_low, q_clear])   # the active bore stays open during withdrawal


def test_tilted_magnum_must_clear_with_its_outer_needles(rig, monkeypatch):
    import tool_spec
    from tatbot_motion.timelaw import align_rotation

    workspace = tool_spec.read_workspace(rig.ex.repo)
    workspace["xarm"].update(tool_id="lutin-9m-ex", pen_tip_offset_x=0.0044,
                             pen_tip_offset_y=-0.0044, pen_tip_offset_z=0.071)
    monkeypatch.setattr(tool_spec, "read_workspace", lambda repo: workspace)
    rig.resource["tool"]["id"] = "lutin-9m-ex"
    kin = rig.ex.kin = Kinematics.from_repo(arm="xarm")
    cycle = rig.cap.Cycle(rig.ex, rig.resource, "d0", 0, rig.ledger)
    pose = cycle.dip.at(cycle.dip.cap.rim_m + 0.0044)
    # At the dip attitude the mount points down, but the outer needles of the tilted magnum hang lower.
    with pytest.raises(RuntimeError, match="needles.*rim"):
        cycle.at_end("retract", pose)
    axis_tcp = kin.fk(rig.q)[:3, :3].T @ kin.frame(rig.q, "xarm/tattoo_pen")[:3, 2]
    pose[:3, :3] = align_rotation(pose[:3, :3] @ axis_tcp, -cycle.dip.cap.axis) @ pose[:3, :3]
    cycle.at_end("retract", pose)   # same tube height, group upright


def test_measure_meniscus_reads_bore_and_rejects_rim_and_dropout():
    from tatbot_motion.dip import Cap
    from tatbot_session.cap import measure_meniscus

    # Cap sitting upright at origin: floor 1 mm, rim 12 mm, bore radius 7 mm.
    cap = Cap("L2", np.eye(4), inner_floor_m=0.001, rim_m=0.012, bore_radius_m=0.007)
    # Camera 120 mm above cap looking straight down (+z_cam = -z_base, +x_cam = +x_base, +y_cam = -y_base).
    base_from_cam = np.eye(4)
    base_from_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    base_from_cam[:3, 3] = [0.0, 0.0, 0.120]
    h, w, f = 120, 120, 600.0
    meta = {
        "depth_units_m": 0.0001,
        "intrinsics": {"fx": f, "fy": f, "ppx": w / 2.0, "ppy": h / 2.0},
        "color_from_depth": {"rotation": np.eye(3).flatten(order="F").tolist(), "translation_m": [0.0, 0.0, 0.0]},
        "color_intrinsics": {"k": [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]]},
    }
    yy, xx = np.mgrid[0:h, 0:w]
    # True meniscus at 6.5 mm above inner_floor_m -> z_cap = 7.5 mm -> depth = 120 - 7.5 = 112.5 mm.
    depth_m = np.zeros((h, w), float)
    r_m = np.hypot(xx - w / 2.0, yy - h / 2.0) * (0.1125 / f)
    depth_m[r_m < 0.0065] = 0.1125                   # liquid meniscus inside bore
    depth_m[(r_m >= 0.0065) & (r_m < 0.009)] = 0.108  # cap rim at z = 12 mm (must be excluded)
    depth_raw = np.round(depth_m / meta["depth_units_m"]).astype(np.uint16)

    level_m, info = measure_meniscus(depth_raw, meta, (h, w, 3), cap, base_from_cam)
    assert level_m is not None
    assert abs(level_m - 0.0065) < 0.0002
    assert info["points"] > 100

    # Glossy black ink dropout: depth == 0 inside bore, rim still visible -> returns None cleanly.
    dropout = depth_raw.copy()
    dropout[r_m < 0.0065] = 0
    level_none, info_none = measure_meniscus(dropout, meta, (h, w, 3), cap, base_from_cam)
    assert level_none is None and "pts" in info_none["why"]

    # Noisy / specular bore (high MAD > 1.2 mm) -> rejected cleanly.
    rng = np.random.default_rng(7)
    noisy = depth_raw.copy()
    mask = r_m < 0.0065
    noisy[mask] = np.round((0.1125 + rng.uniform(-0.004, 0.004, int(mask.sum()))) / meta["depth_units_m"]).astype(np.uint16)
    level_noisy, info_noisy = measure_meniscus(noisy, meta, (h, w, 3), cap, base_from_cam)
    assert level_noisy is None and "mad" in info_noisy["why"]


def test_primed_palette_fix_reused_when_arm_hides_tag_and_refreshed_when_visible(rig, monkeypatch):
    from tatbot_bridge.station import UnmeasuredError

    program = {"ops": [{"op": "dip", "id": "d0"}], "resources": [rig.resource]}
    rig.cap.prime_station(rig.ex, program, rig.ledger)
    assert rig.ex._station_fix is rig.fix

    # Lower the declared level on disk after priming: a fallback dip must still reload fresh cap levels.
    load_path = rig.ex.repo / "config/palette_load.yaml"
    slots = yaml.safe_load(load_path.read_text())
    slots["slots"][rig.resource["slot"]]["level_lower_bound_m"] = 0.008
    load_path.write_text(yaml.safe_dump(slots))

    def occluded(*args):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots "
                              "(the tag unseen (is the arm over the palette?))")

    monkeypatch.setattr("tatbot_bridge.station.observe", occluded)
    rig.ex.clock.t += rig.cap.STATION_CACHE_FRESH_S + 1.0   # past the prime's one-shot reuse: the dip reads the overhead
    cycle = rig.cap.Cycle(rig.ex, rig.resource, "d0", 0, rig.ledger)
    assert cycle.level_m == pytest.approx(0.008)
    assert any("palette tag unseen while the arm is over the work" in text for text in rig.ex.events)
    assert not any("without a new overhead read" in text for text in rig.ex.events)

    # A later unobstructed read refreshes the run's cached fix.
    refreshed_pose = rig.fix.base_from_palette.copy()
    refreshed_pose[0, 3] += 0.0004
    refreshed = dataclasses.replace(rig.fix, base_from_palette=refreshed_pose,
                                    ball=rig.fix.ball + np.array([0.0004, 0.0, 0.0]))
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args: refreshed)
    rig.cap.Cycle(rig.ex, rig.resource, "d1", 1, rig.ledger)
    assert rig.ex._station_fix is refreshed


def test_unseen_palette_still_fails_without_prior_fix_or_on_restart(rig, monkeypatch):
    from tatbot_bridge.station import UnmeasuredError

    def occluded(*args):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots "
                              "(the tag unseen (is the arm over the palette?))")

    monkeypatch.setattr("tatbot_bridge.station.observe", occluded)
    with pytest.raises(UnmeasuredError, match="tag unseen"):
        rig.cap.Cycle(rig.ex, rig.resource, "d0", 0, rig.ledger)

    # Even with a cached fix in memory, post-restart withdrawal requires a fresh unobstructed read.
    rig.ex._station_fix = rig.fix
    marker = {"run": "prior", "op": "d0", "slot": rig.resource["slot"], "resource": rig.resource,
              "return_tcp": PAGE[:3, 3].tolist()}
    with pytest.raises(UnmeasuredError, match="tag unseen"):
        rig.cap.withdraw_after_restart(rig.ex, {}, marker, rig.ledger)


def test_prime_station_clears_view_only_when_arm_moves(rig, monkeypatch):
    from tatbot_bridge.station import UnmeasuredError

    program = {"ops": [{"op": "dip", "id": "d0"}], "resources": [rig.resource]}
    cleared = {"moved": False, "calls": 0}

    def observe_when_clear(*args):
        if not cleared["moved"]:
            raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")
        return rig.fix

    def clear_view_noop(ledger):
        cleared["calls"] += 1

    monkeypatch.setattr("tatbot_bridge.station.observe", observe_when_clear)
    rig.ex.clear_view = clear_view_noop
    rig.cap.prime_station(rig.ex, program, rig.ledger)
    assert cleared["calls"] == 1
    assert getattr(rig.ex, "_station_fix", None) is None

    def clear_view_move(ledger):
        cleared["calls"] += 1
        cleared["moved"] = True
        rig.ex.io.q = rig.ex.io.q + 0.1

    rig.ex.clear_view = clear_view_move
    rig.cap.prime_station(rig.ex, program, rig.ledger)
    assert cleared["calls"] == 2
    assert rig.ex._station_fix is rig.fix


def _mount(rig, mount: str) -> None:
    """The rig's overhead camera held as `mount` says (station.overhead_mount): on a post, or from a boom."""
    path = rig.ex.repo / "config/sim2/rig-scene-obstacles.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["overhead_mount"] = mount
    path.write_text(yaml.safe_dump(spec))


@pytest.mark.parametrize("mount", ["post", "boom"])
def test_each_station_read_and_each_dip_replace_the_guards_station_parts_never_stack_them(rig, mount):
    """The read before page setup gives the guard the palette's parts where the fix placed them; a dip then gives
    it its own (placed by the touch, with the post under the overhead camera when a post holds it), the very parts it
    checks its ways against, so the guard never refuses a dip its own check passes. Each is a replacement: no part is
    held twice."""
    _mount(rig, mount)
    program = {"ops": [{"op": "dip", "id": "d0"}], "resources": [rig.resource]}
    rig.cap.prime_station(rig.ex, program, rig.ledger)
    primed = [part[0] for part in rig.ex.station_parts[-1]]
    assert "palette_estop" in primed and sum(n.startswith("inkcap_") for n in primed) == 17
    cycle = rig.cap.Cycle(rig.ex, rig.resource, "d0", 0, rig.ledger)
    assert rig.ex.station_parts[-1] is cycle.parts
    rig.cap.Cycle(rig.ex, rig.resource, "d1", 1, rig.ledger)
    for parts in rig.ex.station_parts:
        names = [part[0] for part in parts]
        assert len(names) == len(set(names))
    post = {"overhead_post"} if mount == "post" else set()
    assert {part[0] for part in rig.ex.station_parts[-1]} - set(primed) == post
    assert len(rig.ex.station_parts[-1]) == len(primed) + len(post)


@pytest.mark.parametrize("mount", ["post", "boom"])
def test_a_real_guard_given_a_dips_parts_sends_every_goal_the_dips_own_check_passes(rig, kin, mount):
    """The dip installs the parts it checks its ways against (Cycle.check) in the collision guard; on a real
    collision.Guard, every goal of a dip that Cycle.check passed also passes the guard (ArmIO.execute's check), from
    approach to return: the guard's 10 mm start-relative rule over the bodies but the base and tool never refuses a
    way Cycle's absolute 10 mm over the bodies but the tool allows."""
    pytest.importorskip("coal")
    from tatbot_motion.collision import Guard
    from test_transit import WORLD_FROM_BASE

    _mount(rig, mount)
    rest = {"xarm": np.asarray(kin.arm_model.rest)}
    guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), rest)   # the rig's placement
    rig.ex.node.guard = guard
    sent, execute = [], rig.ex.io.execute

    def checked(traj, **kwargs):
        sent.append(guard.refusal("xarm", traj.q))
        return execute(traj, **kwargs)

    rig.ex.io.execute = checked
    assert rig.cap.dip(rig.ex, rig.resource, "d0", 1, rig.ledger) is True
    assert any(part[0] == "palette_estop" for part in guard._station)
    assert any(part[0] == "overhead_post" for part in guard._station) == (mount == "post")
    assert len(sent) == 5 and sent == [None] * 5
