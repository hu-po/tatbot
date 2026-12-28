"""PlanSlowdowns: the executor's count of what tatbot_motion's CLIK slow-downs did to the plans it knotted."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tatbot_motion import Trajectory
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_common import PlanSlowdowns


def _info(scales, speed, lag):
    return {"slowdowns": scales, "speed_tries": speed, "lag_tries": lag}


def _plan(scales, speed, lag):
    return SimpleNamespace(info=_info(scales, speed, lag))


def test_counts_slowed_plans_by_kind_the_most_re_solves_and_the_lowest_scale():
    tally = PlanSlowdowns()
    assert tally.summary() == {"plans": 0, "speed_slowed": 0, "lag_slowed": 0, "max_speed_tries": 0,
                               "max_lag_tries": 0, "min_scale": None}
    tally.add(_plan({}, 0, 0))
    tally.add(_plan({"travel": 0.6}, 2, 0))
    tally.add(_plan({"draw": 0.3, "travel": 0.9}, 1, 3))
    tally.add(SimpleNamespace(info={"duration_s": 1.0}))   # not solved by _solve (a joint move): not counted
    tally.add(np.zeros(7))                                   # no Trajectory at all: not counted
    assert tally.summary() == {"plans": 3, "speed_slowed": 2, "lag_slowed": 1, "max_speed_tries": 2,
                               "max_lag_tries": 3, "min_scale": 0.3}


def test_every_plan_the_executor_knots_is_counted():
    n = 5
    traj = Trajectory(("j1",), np.linspace(0.0, 0.04, n), np.zeros((n, 1)), np.zeros((n, 1)), np.zeros((n, 3)),
                      np.full(n, np.nan), np.zeros(n, np.uint8), info=_info({"lift": 0.5}, 0, 1))
    ex = SimpleNamespace(knot_rate=100.0, plan_slowdowns=PlanSlowdowns())
    knots = ArmExecutor.knots(ex, traj)
    assert knots.info["lag_tries"] == 1
    assert ex.plan_slowdowns.summary()["lag_slowed"] == 1 and ex.plan_slowdowns.summary()["min_scale"] == 0.5


def _traj(scales, speed, lag):
    n = 5
    return Trajectory(("j1",), np.linspace(0.0, 0.04, n), np.zeros((n, 1)), np.zeros((n, 1)), np.zeros((n, 3)),
                      np.full(n, np.nan), np.zeros(n, np.uint8), info=_info(scales, speed, lag))


def test_each_goal_counts_only_the_plans_it_knotted():
    """A long-lived executor draws goal after goal: each goal's count starts at none (begin_goal)."""
    ex = SimpleNamespace(_lock=threading.Lock(), busy=threading.Lock(), knot_rate=100.0, plan_slowdowns=PlanSlowdowns())
    assert ArmExecutor.begin_goal(ex)
    ArmExecutor.knots(ex, _traj({"draw": 0.4}, 2, 1))
    ArmExecutor.knots(ex, _traj({}, 0, 0))
    assert ex.plan_slowdowns.summary()["plans"] == 2
    ex.busy.release()
    assert ArmExecutor.begin_goal(ex)
    assert ex.plan_slowdowns.summary() == PlanSlowdowns().summary()
    ArmExecutor.knots(ex, _traj({"travel": 0.8}, 1, 0))
    assert ex.plan_slowdowns.summary() == {"plans": 1, "speed_slowed": 1, "lag_slowed": 0, "max_speed_tries": 1,
                                           "max_lag_tries": 0, "min_scale": 0.8}


def test_a_goals_arms_are_counted_together():
    one, two = PlanSlowdowns(), PlanSlowdowns()
    one.add(_plan({"draw": 0.5}, 2, 0))
    two.add(_plan({"lift": 0.7}, 0, 3))
    two.add(_plan({}, 0, 0))
    assert PlanSlowdowns.combined([one.summary(), two.summary()]) == {
        "plans": 3, "speed_slowed": 1, "lag_slowed": 1, "max_speed_tries": 2, "max_lag_tries": 3, "min_scale": 0.5}
    assert PlanSlowdowns.combined([]) == PlanSlowdowns().summary()


def test_a_draw_run_records_its_slowdowns_in_meta_run_jsonl_and_the_console(tmp_path):
    """ros-draw's goal end (node._draw): the attempt's count in meta.json and run.jsonl, and one console line."""
    from tatbot_session import config, drawrun

    rl = config.runlog(Path(__file__).resolve().parents[3])
    run = rl.RunLog(tmp_path, "ros-draw", "test-run")
    (tmp_path / "meta.json").write_text(json.dumps({"status": "running"}))
    tally = PlanSlowdowns()
    tally.add(_plan({"draw": 0.25}, 3, 1))
    tally.add(_plan({}, 0, 0))
    line = drawrun.record_plan_slowdowns(run, [SimpleNamespace(plan_slowdowns=tally)])
    want = {"plans": 2, "speed_slowed": 1, "lag_slowed": 1, "max_speed_tries": 3, "max_lag_tries": 1,
            "min_scale": 0.25}
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["plan_slowdowns"] == want and meta["status"] == "running"
    rows = [json.loads(row) for row in (tmp_path / "run.jsonl").read_text().splitlines()]
    assert [{k: r[k] for k in want} for r in rows if r["kind"] == "plan_slowdowns"] == [want]
    assert line == ("plan slow-downs (diagnostic): 1 of 2 plans slowed for joint speed (at most 3 re-solves), "
                    "1 for tracking lag (at most 1), lowest group scale 0.25")
    assert (tmp_path / "console.log").read_text().splitlines()[-1].endswith(" " + line)


def test_words_omit_the_lowest_scale_when_no_plan_was_slowed():
    """min_scale is None with no plan counted, or none slowed: the line names no group scale."""
    assert PlanSlowdowns.words(PlanSlowdowns().summary()) == (
        "0 of 0 plans slowed for joint speed (at most 0 re-solves), 0 for tracking lag (at most 0)")
    unslowed = PlanSlowdowns()
    unslowed.add(_plan({}, 0, 0))
    assert unslowed.summary()["min_scale"] is None
    assert PlanSlowdowns.words(unslowed.summary()) == (
        "0 of 1 plans slowed for joint speed (at most 0 re-solves), 0 for tracking lag (at most 0)")


def test_a_snapshot_keeps_the_count_as_it_was_taken():
    tally = PlanSlowdowns()
    tally.add(_plan({"draw": 0.4}, 2, 1))
    snap = tally.snapshot()
    tally.add(_plan({"travel": 0.2}, 5, 5))
    assert snap.summary() == {"plans": 1, "speed_slowed": 1, "lag_slowed": 1, "max_speed_tries": 2,
                              "max_lag_tries": 1, "min_scale": 0.4}


def test_a_goals_end_records_its_own_count_when_the_next_goal_takes_the_arm_at_once(tmp_path):
    """node._draw's teardown (drawrun.release_arms): end_goal frees the arm, and a client whose goal takes it at
    once resets plan_slowdowns and ready_postures (begin_goal) before the ending goal's run records them."""
    from tatbot_session import config, drawrun

    ex = SimpleNamespace(arm="xarm", _lock=threading.Lock(), busy=threading.Lock(), knot_rate=100.0,
                         plan_slowdowns=PlanSlowdowns(), pipeline_trace=object(), io=SimpleNamespace(pipeline_trace=1))
    assert ArmExecutor.begin_goal(ex)
    ArmExecutor.knots(ex, _traj({"draw": 0.4}, 2, 1))
    ex.ready_postures.append("go_ready (10 mm): j1=0.0")
    skin_entry = {"setup_index": 0, "touch": 0, "skin_saturated_share": 0.42, "skin_no_depth_share": 0.15}
    ex.wrist_gauge_skin.append(skin_entry)

    def end_goal():   # the arm is free; the next goal takes it and knots its first plan before this run records
        ex.busy.release()
        assert ArmExecutor.begin_goal(ex)
        ArmExecutor.knots(ex, _traj({}, 0, 0))

    ex.end_goal = end_goal
    rl = config.runlog(Path(__file__).resolve().parents[3])
    run = rl.RunLog(tmp_path, "ros-draw", "test-run")
    (tmp_path / "meta.json").write_text(json.dumps({"status": "running"}))
    goal = drawrun.release_arms([ex])
    assert ex.busy.locked() and ex.plan_slowdowns.summary()["plans"] == 1 and ex.ready_postures == []
    assert ex.wrist_decodes == [] and goal[0].wrist_decodes == []
    assert ex.wrist_gauge_skin == [] and goal[0].wrist_gauge_skin == [skin_entry]
    assert ex.pipeline_trace is None and ex.io.pipeline_trace is None
    drawrun.record_plan_slowdowns(run, goal)
    assert json.loads((tmp_path / "meta.json").read_text())["plan_slowdowns"] == {
        "plans": 1, "speed_slowed": 1, "lag_slowed": 1, "max_speed_tries": 2, "max_lag_tries": 1, "min_scale": 0.4}
    assert drawrun.record_ready_posture(run, goal) == "ready posture: xarm go_ready (10 mm): j1=0.0"
