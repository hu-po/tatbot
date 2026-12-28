"""A contact scan whose ultrasound probe stops sending pictures: it stops, lifts off and ends."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_description import repo_root
from tatbot_motion import plan
from tatbot_session import state
from tatbot_session.executor import ArmExecutor
from tatbot_session.ledger import Ledger

FAN = {"op": "probe_fan", "id": "f0001", "resource_id": "pass", "points_m": [[0.0, 0.0]]}
PRESS = {"id": "pass", "pen_mode": "press", "tool": {"id": "eagleview-dual-convex"}}


def _executor(tmp_path, *, alive_until: float, sends: bool = True, pen_mode: str = "press", hardware: str = "real"):
    """An executor with a clock that polls of the arm advance, whose probe sends pictures up to `alive_until`, and whose
    ultrasound node goes on with its status."""
    ex = state.bare(ArmExecutor)
    now, done, link = [0.0], [], {"state": "connected", "heard_s_ago": 0.02, "frame_s_ago": None}

    def sleep(s):
        now[0] += s
        if ex.status_on:
            ex.ultrasound_status = (now[0], {"source": "probe", "fitted": {"tool_id": "probe"}, "link": link})
        if sends and now[0] <= alive_until:
            ex.pictured_at = now[0]

    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: now[0], sleep=sleep)
    ex.arm, ex.now, ex.done, ex.said, ex.link, ex.status_on = "xarm", now, done, [], link, True
    ex.stack, ex.land_requested, ex.repo = {"hardware": hardware}, False, repo_root()
    ex.cancelled = lambda: False
    ex.event = lambda kind, text, *a: ex.said.append(text)
    ex.resource, ex._draw_goal = {**PRESS, "pen_mode": pen_mode}, True
    ex.ultrasound_status = (0.0, {"source": "probe", "fitted": {"tool_id": "probe"}, "link": link})
    if sends:
        ex.pictured_at = 0.0
    traj = SimpleNamespace(t=np.arange(0.0, 20.0, 0.1), q=np.zeros((200, 7)), tip=np.zeros((200, 3)),
                           arc_m=np.zeros(200), phase=np.full(200, plan.PHASE_DRAW, np.uint8),
                           info={"trim": SimpleNamespace(value=lambda t: 0.0)})

    def execute(sent, *, should_stop, on_tick, retarget):
        done.append("down")
        for i in range(len(traj.t)):
            sleep(0.1)
            if should_stop():
                return "cancelled", i, ""
        return "ok", len(traj.t) - 1, ""

    ex.io = SimpleNamespace(execute=execute, active=traj, latched=False)
    ex._prepare_stroke = lambda *a: ("ready", traj, traj)
    ex._ticker = lambda *a: (lambda i: None)
    ex._retarget = lambda *a: None
    ex._record_goal_done = lambda *a, **k: None
    ex._carry_gap_lift = ex._finish_depth_stop = lambda *a, **k: None
    ex._ended_short = lambda op, index, traj, reached, start, reason, ledger: (done.append(reason), (0.0, False))[1]
    ex._finish_stroke_ok = lambda *a: done.append("finished")
    ex._correction_row, ex._ends_text = dict, lambda traj: ""
    ex.machine_off = lambda: None
    ex.clear_view = lambda ledger=None: done.append("lifted off")
    ex.lift = lambda what, ledger=None: done.append("lifted")
    return ex, Ledger(tmp_path / "ledger.jsonl", ex.clock)


def test_a_probe_that_dies_mid_roll_stops_the_scan_and_lifts_off(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=5.0)
    with pytest.raises(RuntimeError, match="picture is frozen.*stopped and the arm lifted off"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done[0] == "down" and ex.done[-2:] == ["lifted", "lifted off"] and "finished" not in ex.done
    assert "picture is frozen" in ex.done[1]
    assert 7.0 <= ex.now[0] <= 7.4                                        # PICTURE_LOST_S after the last picture


def test_a_live_probe_finishes_and_so_does_a_pause_as_long_as_a_wake(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]
    ex.now[0] += 1.7                                                      # its Wi-Fi dropped out and came back
    assert ex._blind() == ""


def test_a_dead_probe_never_goes_down(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False)
    with pytest.raises(RuntimeError, match="picture is frozen"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["lifted off"] and ex.now[0] >= ex.PICTURE_WAIT_S   # it had its time to wake


def test_a_probe_that_wakes_in_time_is_waited_for(tmp_path):
    ex, _ = _executor(tmp_path, alive_until=0.0, sends=False)
    sleep = ex.clock.sleep

    def waking(s):
        sleep(s)
        if ex.now[0] > 3.0:
            ex.pictured_at = ex.now[0]

    ex.clock.sleep = waking
    assert ex._await_pictures() == "" and ex.now[0] < 3.5


def test_a_rehearsal_scans_without_pictures(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False, pen_mode="hover")
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]


def _no_node(ex):
    ex.status_on = False
    del ex.ultrasound_status


def test_no_ultrasound_node_refuses_a_real_scan_and_not_a_simulated_one(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False)
    _no_node(ex)
    with pytest.raises(RuntimeError, match="ultrasound software is not running"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert "down" not in ex.done
    ex, ledger = _executor(tmp_path / "sim", alive_until=0.0, sends=False, hardware="sim")
    _no_node(ex)
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]


def test_a_simulated_probe_is_live_while_it_sends_pictures_and_only_then(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=100.0, hardware="sim")
    ex.link.clear()
    ex.link["state"] = "streaming"                                        # a phantom's whole link
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]
    ex.now[0] += 200.0
    ex.clock.sleep(0.1)
    assert "frozen" in ex._blind()
    ex.ultrasound_status = (ex.now[0], {"source": "mirror"})
    assert "mirrored" in ex._blind()
    ex.now[0] += 200.0                                                    # its node was stopped since
    assert ex._blind() == ""


@pytest.mark.parametrize("link, age, said", [
    ({"state": "connected", "heard_s_ago": 0.02, "frame_s_ago": 2.1}, 0.5, "picture is frozen"),
    ({"state": "streaming", "heard_s_ago": 0.02, "frame_s_ago": 1.3}, 0.9, "picture is frozen"),
    ({"state": "connected", "heard_s_ago": 0.02, "frame_s_ago": None}, 0.5, "picture is frozen"),
    ({"state": "connected", "heard_s_ago": 2.0, "frame_s_ago": 2.1}, 0.5, "not linked"),   # silent, its sockets still open
    ({"state": "streaming", "heard_s_ago": 0.4, "frame_s_ago": 1.1}, 0.9, "not linked"),   # its last word after its frame
    ({"state": "not joined", "heard_s_ago": None, "frame_s_ago": None}, 0.5, "not linked"),
    ({"state": "connecting", "heard_s_ago": 9.0, "frame_s_ago": 9.9}, 0.5, "not linked"),
    ({"state": "no model", "last_error": "?"}, 0.5, "not linked"),
    ({"state": "connected", "heard_s_ago": None, "frame_s_ago": None}, 0.5, "not linked"),   # one of its two sockets open
    ({"state": "streaming", "heard_s_ago": 0.02, "frame_s_ago": 0.05}, 2.1, "software is not running"),    # it died since
])
def test_each_way_to_have_no_picture_is_said(tmp_path, link, age, said):
    ex, _ = _executor(tmp_path, alive_until=0.0, sends=False)
    ex.now[0], ex.pictured_at = 100.0, 97.0
    ex.ultrasound_status = (100.0 - age, {"source": "probe", "link": link})
    assert said in ex._blind()


def test_only_a_pressed_probe_is_ever_blind(tmp_path):
    ex, _ = _executor(tmp_path, alive_until=0.0, sends=False)
    assert ex._blind()
    for other in ({**PRESS, "tool": {"id": "lutin-7rl"}}, {**PRESS, "pen_mode": "hover"}, None):   # a marker flies fans too
        ex.resource = other
        assert ex._blind() == ""


def test_a_pressed_probe_always_lifts_between_ops_and_never_chains(tmp_path):
    ex, _ = _executor(tmp_path, alive_until=0.0)
    ops = [{**FAN, "op": "stroke"}, {**FAN, "op": "stroke", "id": "f0002", "continues": True}]
    ex.io.cancel_handoff, ex.tracker, ex._hover_on = lambda: None, None, lambda: False
    ex._ridden_for, ex._dips_before = lambda op: None, lambda *a: False
    after = {**ops[1], "continues": False}
    assert ex.lift_at_end({"ops": ops}, ops[0], []) is True and ex._fly_chain_allowed({}, ops[0], after) is False
    ex.resource = {**PRESS, "tool": {"id": "lutin-7rl"}}                  # a marker goes on as ever
    assert ex.lift_at_end({"ops": ops}, ops[0], []) is False and ex._fly_chain_allowed({}, ops[0], after) is True


def test_an_older_reason_does_not_end_a_healthy_goal(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    prepare = ex._prepare_stroke
    ex._prepare_stroke = lambda *a: setattr(ex, "_blind_why", "from before a latch") or prepare(*a)
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]


@pytest.mark.parametrize("ended", ["ok", "cancelled"])
def test_a_scan_whose_goal_ends_as_its_pictures_have_stopped_is_not_done(tmp_path, ended):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    execute = ex.io.execute

    def ends(sent, **k):
        out = execute(sent, **k)
        ex.pictured_at -= 4.0                                             # no poll saw it
        return ended, *out[1:]

    ex.io.execute = ends
    with pytest.raises(RuntimeError, match="picture is frozen.*lifted off"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert "finished" not in ex.done


def test_pictures_that_stopped_and_came_again_on_the_skin_end_the_scan_and_in_the_air_do_not(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    ex.pictures_back_at = 0.05                                            # over the start, before it goes down
    ex.now[0] = ex.pictured_at = 0.1
    ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done == ["down", "finished"]
    execute = ex.io.execute

    def rolls(sent, *, should_stop, **k):                                 # and again as it rolls
        def poll():
            ex.pictures_back_at = ex.now[0]
            return should_stop()
        return execute(sent, should_stop=poll, **k)

    ex.io.execute = rolls
    with pytest.raises(RuntimeError, match="stopped on the skin.*lifted off"):
        ex.stroke({"ops": [FAN]}, 0, ledger)


def test_the_probes_datasheets_say_they_are_ultrasound(tmp_path):
    from tatbot_session import config

    repo = repo_root()
    assert config.ultrasound_tool(repo, "eagleview-dual-convex") and config.ultrasound_tool(repo, "eagleview-dual-linear")
    assert not config.ultrasound_tool(repo, "lutin-7rl") and not config.ultrasound_tool(repo, "made-up")


def test_a_probe_takes_no_ink_depth(tmp_path):

    ex, _ = _executor(tmp_path, alive_until=0.0)
    ex.pen = SimpleNamespace(mode="press", machine=False)
    ex.resource = {**PRESS, "tool": {"id": "eagleview-dual-convex"}}
    assert ex._holds({"depth_hold": True}, {}) is False
    ex.resource = {**PRESS, "tool": {"id": "lutin-7rl"}}
    assert ex._holds({"depth_hold": True}, {}) is True


def _touch(ex, monkeypatch, *, trips_at: float | None):
    """`ex` set up to touch one spot of a page with its real page_touches and guarded: a descent of 6 s that trips on the
    skin at `trips_at` s, or on nothing."""
    import tatbot_motion

    n = 60
    traj = SimpleNamespace(t=np.arange(n) * 0.1, phase=np.full(n, plan.PHASE_TOUCH, np.uint8))
    monkeypatch.setattr(tatbot_motion, "plan_touch", lambda **k: ex.done.append("planned") or traj)
    ex.camera, ex.prior_correction, ex.page_record = np.eye(4), np.eye(4), {}
    ex.motion = {"touch": {"max_travel_m": 0.025}}
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4))
    ex.tcp, ex.knots, ex.feedback = lambda: np.eye(4), lambda made: made, lambda **k: None
    ex._ungaugeable, ex._gauge_point = lambda: True, lambda *a: None
    ex._face_start, ex._touch_start = lambda prior: 0.01, lambda *a: (0.01, np.eye(4))
    ex._spot_met, ex._trip_snapshot = lambda *a: True, lambda *a: None
    ex._record_touch = lambda *a: ex.done.append("touched") or "contact"

    def execute(sent, *, should_stop, on_tick):
        ex.done.append("down")
        for i in range(n):
            ex.clock.sleep(0.1)
            on_tick(i)
            if trips_at is not None and traj.t[i] >= trips_at:
                ex.io.latched = True
                return "latched", i, "guard_tip_lag"
            if should_stop():
                return "cancelled", i, ""
        return "ok", n - 1, ""

    def unlatch():
        ex.io.latched = False
        return True, ""

    from tatbot_description import names

    ex.io = SimpleNamespace(execute=execute, seed=lambda: np.zeros(7), measured=lambda: np.zeros(7), latched=False,
                            latch_reason=names.LATCH_GUARD_TIP_LAG, trip_joints=lambda: None, write=lambda **k: None,
                            unlatch=unlatch, record=lambda on: [], latch_text=lambda: "")


def test_pictures_lost_on_the_way_down_to_a_touch_lift_it_off_and_end_the_scan(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=1.0)
    _touch(ex, monkeypatch, trips_at=None)
    with pytest.raises(RuntimeError, match="touch 0: .*picture is frozen.*lifted off"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert ex.done == ["planned", "down", "lifted", "lifted off"] and 3.0 <= ex.now[0] <= 3.4


def test_pictures_lost_as_the_wrist_takes_its_own_of_a_trip_are_no_touch(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=3.6)
    _touch(ex, monkeypatch, trips_at=3.0)
    ex._trip_snapshot = lambda *a: ex.clock.sleep(5.0)
    with pytest.raises(RuntimeError, match="lifted off"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert "touched" not in ex.done


def test_pictures_that_stopped_as_the_wrist_took_its_own_and_came_again_are_no_touch(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    _touch(ex, monkeypatch, trips_at=3.0)
    ex._trip_snapshot = lambda *a: ex.clock.sleep(3.2) or setattr(ex, "pictures_back_at", ex.now[0])
    with pytest.raises(RuntimeError, match="stopped on the skin.*lifted off"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert "touched" not in ex.done


def test_a_touch_never_starts_without_pictures_and_waits_for_a_probe_that_wakes(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False)
    _touch(ex, monkeypatch, trips_at=1.0)
    with pytest.raises(RuntimeError, match="picture is frozen"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert ex.done == ["planned", "lifted off"] and ex.now[0] >= ex.PICTURE_WAIT_S


def test_a_picture_lost_as_the_skin_is_met_is_no_touch(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=1.0)
    _touch(ex, monkeypatch, trips_at=3.0)
    with pytest.raises(RuntimeError, match="lifted off"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert ex.done[-2:] == ["lifted", "lifted off"] and "touched" not in ex.done


@pytest.mark.parametrize("gap", [(0.0, 0.0), (0.5, 2.1)])
def test_a_touch_goes_on_over_a_short_gap(tmp_path, monkeypatch, gap):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    _touch(ex, monkeypatch, trips_at=4.0)
    sleep = ex.clock.sleep

    def gapped(s):
        before = ex.pictured_at
        sleep(s)
        if gap[0] < ex.now[0] <= gap[1]:
            ex.pictured_at = before

    ex.clock.sleep = gapped
    assert ex.page_touches([[0.0, 0.0]], ledger) == ["contact"]


def test_a_rehearsals_touch_and_a_cancel_are_as_ever(tmp_path, monkeypatch):
    from tatbot_session.executor_common import Cancelled

    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False, pen_mode="hover")
    _touch(ex, monkeypatch, trips_at=4.0)
    assert ex.page_touches([[0.0, 0.0]], ledger) == ["contact"]
    ex, ledger = _executor(tmp_path / "c", alive_until=100.0)
    _touch(ex, monkeypatch, trips_at=None)
    ex.cancelled = lambda: ex.now[0] > 1.0
    with pytest.raises(Cancelled):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert "lifted off" not in ex.done


def test_the_node_dates_each_picture_by_its_acquisition(tmp_path):
    pytest.importorskip("rclpy")
    from tatbot_session.node import SessionNode

    ex, _ = _executor(tmp_path, alive_until=0.0, sends=False)
    node = SimpleNamespace(executors={"xarm": ex}, clock=SimpleNamespace(now=lambda: 50.0))

    def picture(ago, traced=True):
        body = {"frame_id": "xarm/ultrasound", "stamp_ns": time.time_ns() - int(ago * 1e9), "traced": traced, "surfaces": []}
        SessionNode._on_ultrasound_bone(node, SimpleNamespace(data=json.dumps(body)))

    picture(4.5)
    assert ex.pictures_back_at == -np.inf                                 # the first of all
    picture(3.0)                                                          # it waited on its way
    assert ex.pictures_back_at == -np.inf                                 # 1.5 s after the last
    assert ex.pictured_at == pytest.approx(47.0, abs=0.1)
    picture(0.0, traced=False)                                            # a mirrored screen's
    assert ex.pictured_at == pytest.approx(47.0, abs=0.1)
    picture(0.0)
    assert ex.pictures_back_at == 50.0                                    # 3 s after the last
    picture(9.0)
    assert ex.pictured_at == pytest.approx(50.0, abs=0.1)                 # an older one takes nothing back


def test_a_latch_or_a_land_is_answered_as_ever_though_the_pictures_stopped(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=0.0)
    ex._blind_why = "the ultrasound probe sends no pictures"
    ex._end_blind(FAN, ledger, "latched")
    ex.land_requested = True
    ex._end_blind(FAN, ledger)
    assert ex.done == []


@pytest.mark.parametrize("reached, why, finished", [(50, "no pictures", False), (199, "no pictures", False), (50, "", True), (199, "", True)])
def test_a_roll_that_lost_its_pictures_is_not_recorded_as_done(tmp_path, reached, why, finished):
    ex, ledger = _executor(tmp_path, alive_until=0.0)
    ex.io.active.phase[190:] = plan.PHASE_DRAW + 1                        # the final lift
    ex.io.active.info = {}
    ex._blind_why, ex.inked_m, ex.motion = why, 0.0, {"resume_reapproach_m": 0.0005}
    ex._drawn_row, ex.tcp = lambda *a: {}, lambda: np.eye(4)
    assert ArmExecutor._ended_short(ex, FAN, 0, ex.io.active, reached, 0.0, why, ledger) == (0.0, finished)
    row = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert row["event"] == ("done" if finished else "aborted")


@pytest.mark.parametrize("why, arc", [("no pictures", 0.010), ("", 0.016)])
def test_a_sweep_that_lost_its_pictures_is_scanned_again_from_where_it_began(tmp_path, why, arc):
    ex, ledger = _executor(tmp_path, alive_until=0.0)
    sweep = {**FAN, "points_m": [[0.0, 0.0], [0.040, 0.0]]}
    active = ex.io.active
    active.arc_m, active.info = np.linspace(0.010, 0.040, 200), {}
    active.tip = np.c_[active.arc_m, np.zeros((200, 2))]
    reached = int(np.searchsorted(active.arc_m, 0.016))
    ex._blind_why, ex.inked_m, ex.motion = why, 0.0, {"resume_reapproach_m": 0.0005}
    here = np.eye(4)
    here[:3, 3] = active.tip[reached]
    ex._drawn_row, ex.tcp = lambda *a: {}, lambda: here
    at, finished = ArmExecutor._ended_short(ex, sweep, 0, active, reached, 0.010, "stopped", ledger)
    row = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert not finished and row["event"] == "aborted"
    assert at == row["arc_m"] == pytest.approx(arc, abs=2e-4)


def test_a_rehearsal_never_touches_the_skin_again_without_pictures(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=0.0, pen_mode="hover")
    ex._force_probe_hold = False
    ex._ask_probe_touch(FAN, ledger, "far from the last touch")
    assert ex._force_probe_hold
    ex._force_probe_hold = False
    ex.clock.sleep(6.0)
    with pytest.raises(RuntimeError, match="picture is frozen"):
        ex._ask_probe_touch(FAN, ledger, "far from the last touch")
    assert not ex._force_probe_hold
    for status in (None, (ex.now[0], {"source": "mirror", "fitted": {"tool_id": "probe"}})):   # no real probe: as ever
        ex.ultrasound_status, ex._force_probe_hold = status, False
        ex._ask_probe_touch(FAN, ledger, "far from the last touch")
        assert ex._force_probe_hold


def test_a_trip_is_judged_by_the_picture_it_came_with(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    _touch(ex, monkeypatch, trips_at=1.0)
    reads, judged = [False], []
    ex._picture_skin = lambda: reads[0]
    ex._trip_snapshot = lambda *a: reads.__setitem__(0, True)             # skin only as the wrist took its own
    ex._spot_met = lambda i, trips, seen, paper, shown, prior: judged.append({k: len(v) for k, v in shown.items()}) or True
    ex.page_touches([[0.0, 0.0]], ledger)
    assert judged == [{True: 0, False: 1}]


@pytest.mark.parametrize("source", ["sim", "fake"])
def test_a_real_arm_never_presses_by_simulated_pictures(tmp_path, source):
    for hardware, pen_mode, goes in (("real", "press", False), ("real", "hover", True), ("mock", "press", True), ("sim", "press", True)):
        ex, ledger = _executor(tmp_path, alive_until=100.0, hardware=hardware, pen_mode=pen_mode)
        ex.status_on, ex.ultrasound_status = False, (0.0, {"source": source, "link": {"state": "streaming"}})
        if goes:
            ex.stroke({"ops": [FAN]}, 0, ledger)
            assert ex.done == ["down", "finished"]
            continue
        with pytest.raises(RuntimeError, match="set to simulated pictures, not the real probe"):
            ex.stroke({"ops": [FAN]}, 0, ledger)
        assert "down" not in ex.done


def test_a_touch_of_its_own_after_a_scan_asks_for_no_pictures(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=0.0, sends=False)
    _touch(ex, monkeypatch, trips_at=1.0)
    state.reset(ex, state.GOAL)                                           # begin_goal's; the scan's resource stays
    assert ex.resource["pen_mode"] == "press"
    assert ex.page_touches([[0.0, 0.0]], ledger) == ["contact"]


@pytest.mark.parametrize("hardware, pen_mode, fitted, mismatch, active", [
    ("real", "press", "convex", True, "linear"), ("real", "press", "linear", True, "convex"),
    ("real", "press", "convex", False, None), ("real", "press", "convex", None, None),   # the end fitted; not said yet
    ("real", "hover", "convex", True, None), ("mock", "press", "convex", True, None)])
def test_a_real_arm_never_presses_by_the_pictures_of_the_probes_other_end(tmp_path, hardware, pen_mode, fitted, mismatch, active):
    ex, ledger = _executor(tmp_path, alive_until=100.0, hardware=hardware, pen_mode=pen_mode)
    ex.status_on, ex.ultrasound_status = False, (0.0, {"source": "probe", "fitted": {"head": fitted}, "head_mismatch": mismatch})
    if active is None:
        ex.stroke({"ops": [FAN]}, 0, ledger)
        assert ex.done == ["down", "finished"]
        return
    with pytest.raises(RuntimeError, match=f"{active} end is active, but its {fitted} end is the one fitted.*about 3 s to switch"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert "down" not in ex.done


def test_a_probe_switched_to_its_other_end_mid_scan_lifts_off(tmp_path):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    sleep = ex.clock.sleep

    def switched(s):
        sleep(s)
        ex.ultrasound_status[1].update(fitted={"head": "convex"}, head_mismatch=ex.now[0] > 3.0)

    execute, ex.clock.sleep = ex.io.execute, switched

    def polled(sent, *, should_stop, **k):
        return execute(sent, should_stop=lambda: switched(0.0) or should_stop(), **k)

    ex.io.execute = polled
    with pytest.raises(RuntimeError, match="linear end is active, but its convex end"):
        ex.stroke({"ops": [FAN]}, 0, ledger)
    assert ex.done[0] == "down" and ex.done[-2:] == ["lifted", "lifted off"] and 3.0 <= ex.now[0] <= 3.4


def test_a_probe_switched_to_its_other_end_on_the_way_down_is_no_touch(tmp_path, monkeypatch):
    ex, ledger = _executor(tmp_path, alive_until=100.0)
    _touch(ex, monkeypatch, trips_at=3.0)
    sleep = ex.clock.sleep

    def switched(s):
        sleep(s)
        ex.ultrasound_status[1].update(fitted={"head": "convex"}, head_mismatch=ex.now[0] > 1.0)

    ex.clock.sleep = switched
    with pytest.raises(RuntimeError, match="linear end is active, but its convex end"):
        ex.page_touches([[0.0, 0.0]], ledger)
    assert "touched" not in ex.done and ex.done[-2:] == ["lifted", "lifted off"]
