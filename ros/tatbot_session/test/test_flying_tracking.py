"""Regression coverage for wrist references and timed dose on the dispatched curved stroke."""
import json
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import tatbot_motion
from tatbot_session import executor as ex_mod
from tatbot_session import geometry
from test_session_executor import LINE, XARM, Ticking, _fit_read, line_traj
from test_session_executor import setup as setup
from test_session_executor import watched as watched


@pytest.fixture(scope="module")
def flown_flank():
    """The actual flying plan and fitted print on a cylindrical flank, observed without hardware."""
    from tatbot_motion import plan
    from tatbot_motion.surface import PageSurface, fit_height

    page = geometry.translation([0.4, 0., 0.15])
    xy = np.stack(np.meshgrid(np.linspace(-.022, .022, 23), np.linspace(-.03, .03, 21)), -1).reshape(-1, 2)
    surface = PageSurface(page, fit_height(np.c_[xy, np.sqrt(.040 ** 2 - xy[:, 0] ** 2) - .040]))
    kin = tatbot_motion.Kinematics.from_repo(arm="xarm")
    seed = np.array(kin.arm_model.rest)
    tcp = page.copy()
    tcp[:3, :3] = plan.pen_rotation(page, kin.fk(seed)[:3, :3])
    tcp[2, 3] += .02
    motion = tatbot_motion.load_motion()
    motion["draw"]["ends"] = "fly"
    op = {**LINE, "points_m": [[.001, -.004], [.013, -.004]], "resource_id": "ink"}
    def knots(ends):
        cfg = {**motion, "draw": {**motion["draw"], "ends": ends}}
        path = plan.plan_op(op, base_from_page=page, q_seed=kin.solve(tcp, seed), kin=kin, motion=cfg,
                            pen=plan.PenDown(tatbot_motion.HOVER, .006, 0.), surface=surface, speed_m_s=.0035)
        return plan.to_knots(path, 100.)

    traj, stopped = knots("fly"), knots("stop")
    assert traj.info["ends"] == {"start": "fly", "end": "fly", "why": []}
    assert "ends" not in stopped.info
    return SimpleNamespace(surface=surface, kin=kin, traj=traj, stopped=stopped, op=op, motion=motion)


@pytest.fixture
def flank_goal(flown_flank, watched, monkeypatch):
    flank, (ex, _) = flown_flank, watched
    ex.camera, ex.kin, ex.io.active = flank.surface.base, flank.kin, flank.traj
    ex.io.active_start_s = 10.
    monkeypatch.setattr(ex, "surface", lambda: flank.surface)
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    return ex, flank


@pytest.mark.parametrize("end", ["fly", "stop", None], ids=["flown", "fallback", "stopping"])
def test_flank_lift_uses_the_dispatched_end_even_when_the_encoders_disagree(flank_goal, setup, monkeypatch, end):
    import dataclasses

    ex, flank = flank_goal
    traj, op = flank.traj if end == "fly" else flank.stopped, flank.op
    expected = np.asarray(op["points_m"][-1])
    if end == "fly":
        pose = ex.kin.fk(traj.q[-1])
        expected = flank.surface.along(pose[:3, 3], pose[:3, 2])[0]
        assert np.linalg.norm(expected - op["points_m"][-1]) > .002
    info = {} if end is None else {"ends": {"start": "stop", "end": end}}
    ex.io.active = dataclasses.replace(traj, info=info)
    ex.io.q = traj.q[0]   # a measured position must never stand in for the commanded reference
    offset = np.array([.0002, -.0001])

    def grab(name, op_id, reference):
        row = {**_fit_read(0, moving=False), "tip_m": [*(expected + offset), 0.]}
        ex.tracker._log(name, op_id, reference, expected + offset, ex.clock.now(), row)

    monkeypatch.setattr(ex.tracker, "_grab", grab)
    for sid in ("one", "two"):
        stroke = {**op, "id": sid}
        ex._track_lift({"draw_ends": "fly", "ops": [stroke]}, stroke, setup.ledger)
    np.testing.assert_allclose([off for _, off in ex.tracker.ends], [offset, offset], atol=1e-10)
    assert ex.tracker.off_plan() is None
    # A consistent, genuine error on the same stationary run-out must still reach the off-plan decision.
    offset = np.array([.004, 0.])
    for sid in ("three", "four"):
        stroke = {**op, "id": sid}
        ex._track_lift({"ops": [stroke]}, stroke, setup.ledger)
    np.testing.assert_allclose(ex.tracker.off_plan()[0], offset, atol=1e-10)


@pytest.mark.parametrize("moved", [False, True], ids=["still", "moved-during-draw"])
@pytest.mark.parametrize("delay", [0., XARM.command_delay_s], ids=["immediate", "controller-delay"])
def test_flank_air_frames_skip_page_filter_while_draw_frames_watch_and_score(flank_goal, setup, monkeypatch, moved, delay):
    from tatbot_session.ports import Phase

    ex, flank = flank_goal
    traj, op, tracker = flank.traj, flank.op, ex.tracker
    monkeypatch.setitem(ex.stack["safety"], "command_delay_s", delay)
    drawing = np.flatnonzero(traj.phase == Phase.PHASE_DRAW)
    descend = np.flatnonzero(traj.phase == Phase.PHASE_DESCEND)
    air = descend[:len(descend)//2:20][:3]
    assert len(air) == 3
    tracker._grabber.shutdown(wait=True)
    tracker._grabber = SimpleNamespace(submit=lambda fn: _completed(fn()), shutdown=lambda **kw: None)
    tracker._grabbed, tracker.stroke_s, tracker.lift_reading = -np.inf, .001, False
    capture_s = None

    def grab():
        knot = traj.t.searchsorted(capture_s - delay, side="right") - 1
        q, t = traj.q[knot], ex.io.active_start_s + capture_s
        return None, None, {}, q, (t, t), None

    def submit(name, end, bgr, depth, meta, q, *, op_id, at, **kw):
        pose = ex.kin.fk(q)
        tcp = flank.surface.along(pose[:3, 3], pose[:3, 2])[0]
        at_boundary = at[0] == ex.io.active_start_s + boundary_s
        at_draw = at[0] == ex.io.active_start_s + draw_capture_s
        # Shift both the descent boundary frame (must be skipped by on_draw) and the PHASE_DRAW frame (must stop).
        tip = tcp + [0.006 if moved and (not delay or at_boundary or at_draw) else 0., 0.]
        row = {**_fit_read(0), "tip_m": [*tip, 0.], "skin_gap_m": 0.}
        tracker.pending.append((name, op_id, end, tcp, at[0], np.eye(3), 0, _completed(row)))

    monkeypatch.setattr(tracker, "_grab_moving", grab)
    monkeypatch.setattr(tracker, "_submit", submit)
    tick = ex._ticker({"ops": [op]}, 0, op, traj, setup.ledger)
    # Last descent request arrives on the line; last draw request arrives out in the glide.
    # With controller lag, a frame received 10 ms into commanded draw still sees the descent.
    boundary_s = traj.t[drawing[0]] + (.010 if delay else -.001)
    draw_capture_s = traj.t[drawing[4]] + .001 + delay
    requests = [(i, traj.t[i] + .001 + delay) for i in air]
    requests += [(descend[-2], boundary_s), (drawing[2] if delay else descend[-1], draw_capture_s),
                 (drawing[-1], traj.t[drawing[-1] + 12] + .001 + delay)]
    for request, capture in requests:
        capture_s = capture
        # The action poll reports the next knot index, even a fraction of a knot before its time.
        ex.clock.t, ex.io.q = ex.io.active_start_s + traj.t[request] - .002, traj.q[request]
        tick(request)
        if moved and ex._stop_why:
            tracker.flush_track_log()
            rows_so_far = [json.loads(s) for s in (ex.run_dir / "track.jsonl").read_text().splitlines()]
            assert [r["phase"] for r in rows_so_far] == [Phase.PHASE_DESCEND] * 4 + [Phase.PHASE_DRAW]
            assert [r["field"] for r in rows_so_far[:-1]] == [None] * 4
            assert rows_so_far[-1]["phase"] == Phase.PHASE_DRAW
            assert "page.track.stop_m 5 mm" in ex._stop_why and ("moved " in ex._stop_why or "6.0 mm" in ex._stop_why)
            return
    assert not moved, "a move caught by a PHASE_DRAW frame must stop the stroke"
    tracker.finish()
    assert [r.on_line for r in tracker.drawing[op["id"]]] == [False] * 4 + [True, False]
    tracker.after_lift(op)
    tracker.flush_track_log()
    rows = [json.loads(s) for s in (ex.run_dir / "track.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows] == [Phase.PHASE_DESCEND] * 4 + [Phase.PHASE_DRAW, Phase.PHASE_LIFT]
    assert max(np.linalg.norm(r["off_plan_m"]) for r in rows) < .0001
    assert [r["field"] for r in rows] == [None, None, None, None, "added", None]
    assert all(row["skin_gap_m"] == 0. for row in rows)
    assert any("1 readings while it drew, 1 taken" in text and "0.00 mm off" in text
               for _, _, text in setup.node.events)


def test_frame_before_first_answered_knot_uses_first_wrist_reference(flank_goal, monkeypatch):
    ex, flank = flank_goal
    monkeypatch.delitem(ex.stack["safety"], "command_delay_s", raising=False)
    flight = ex_mod._FlyingStroke(ex, flank.op)
    captured = ex.io.active_start_s + flank.traj.t[0] + .010
    phase, xy = flight.frame_at(flank.traj, ex.io.active_start_s, captured)
    assert phase is None
    np.testing.assert_allclose(xy, flight.wrist_xy(flank.traj.q[0]))


def test_corrected_flying_and_stopping_lines_map_once_from_page_to_print(setup, monkeypatch):
    from tatbot_contracts.ros_scene import DrawState

    ex, ledger = setup.ex, setup.ledger
    shift = np.array([.005, 0.])
    ex._correction = (shift, .005, np.c_[np.eye(2), shift])
    ex.camera, ex.clock = np.eye(4), Ticking(10.)
    monkeypatch.setitem(ex.stack["safety"], "command_delay_s", 0.)
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    page_points = np.asarray(LINE["points_m"]) - shift
    traj = line_traj({**LINE, "points_m": page_points}, n=2)
    flight = ex_mod._FlyingStroke(ex, LINE)
    np.testing.assert_allclose([flight.wrist_xy(q) for q in traj.q], LINE["points_m"], atol=1e-12)

    program = {"ops": [LINE]}
    for end in ("stop", "fly"):
        ex.io.active_start_s = ex.clock.now()
        traj.info["ends"] = {"start": end, "end": end}
        ledger.append("sent", ex.arm, op=LINE["id"], **ex._correction_row())
        tick = ex._ticker(program, 0, LINE, traj, ledger)
        for i, t in enumerate(traj.t):
            ex.clock.t, ex.io.q = ex.io.active_start_s + t, traj.q[i]
            tick(i)
        ledger.append("done", ex.arm, op=LINE["id"], **ex._drawn_row(LINE["id"], traj))
    scene = DrawState(ledger.path.parent, program, ex.arm)
    scene.poll()
    for line in scene.lines[LINE["id"]]:
        np.testing.assert_allclose(line, LINE["points_m"], atol=1e-12)
    stopping, flying = [row["line"] for row in scene.rows if row["event"] == "done"]
    np.testing.assert_allclose(stopping, page_points, atol=1e-12)
    np.testing.assert_array_equal(flying, stopping)


def _completed(value):
    future = Future()
    future.set_result(value)
    return future


@pytest.mark.parametrize("delay", [0., XARM.command_delay_s], ids=["immediate", "controller-delay"])
def test_flank_dose_pairs_measured_print_points_with_the_draw_knots_they_answer(flank_goal, setup, monkeypatch, delay):
    from tatbot_contracts import ros_drawn
    from tatbot_ink import dose
    from tatbot_session.ports import Phase

    ex, flank = flank_goal
    traj, op = flank.traj, flank.op
    program = {"ops": [op], "resources": [{"id": "ink", "tool": {"id": "pen", "line_width_m": .001}}],
               "page": {"clear_m": [.1, .1], "size_m": [.1, .1]}, "draw_speed_m_s": .0035, "draw_ends": "fly"}
    ex.tracker = None
    monkeypatch.setitem(ex.stack["safety"], "command_delay_s", delay)
    tick = ex._ticker(program, 0, op, traj, setup.ledger)
    draw = np.flatnonzero(traj.phase == Phase.PHASE_DRAW)
    for i in range(draw[0] - 30, draw[-1] + 80, 2):
        ex.clock.t = 10. + traj.t[i]
        answered = traj.t.searchsorted(traj.t[i] - delay)
        ex.io.q = traj.q[answered]
        tick(i)
    row = setup.ledger.append("done", ex.arm, op=op["id"], arc_m=.012, **ex._drawn_row(op["id"], traj))
    line, arcs = np.asarray(row["line"]), np.asarray(row["line_arc"])
    assert np.max(np.abs(line[:, 0] - (op["points_m"][0][0] + arcs))) < .0001
    assert np.linalg.norm(line[-1] - op["points_m"][-1]) < .0002
    record = dose.drawn(program, flank.motion, ros_drawn.timed_from_rows([row], ex.arm))
    for side in ("start_per_mm", "end_per_mm"):
        assert record["drawn"][side]["median"] == pytest.approx(record["sent"][side]["median"], rel=.07)


@pytest.mark.parametrize("fallback", [False, True])
def test_curved_stopping_samples_keep_the_plane_coordinates_times_and_final_lift_poll(flank_goal, setup, fallback):
    import dataclasses

    ex, flank = flank_goal
    traj, op = flank.stopped, flank.op
    if fallback:
        traj = dataclasses.replace(traj, info={**traj.info, "ends": {"start": "stop", "end": "stop"}})
    ex.io.active, ex.tracker = traj, None
    tick = ex._ticker({"ops": [op]}, 0, op, traj, setup.ledger)
    draw = np.flatnonzero(traj.phase == ex_mod.P.PHASE_DRAW)
    polls = np.array([draw[0] - 1, draw[0], draw[0] + 1, draw[0] + 8, draw[-1] + 3])
    for i in polls:
        ex.clock.t, ex.io.q = 10. + traj.t[i], traj.q[i]
        tick(i)
    # Stopping strokes historically take the first poll past the last draw knot, at the last observed arc.
    line = ex._drawn_row(op["id"], traj)
    kept = polls[[1, 3, 4]]
    inv_page = np.linalg.inv(ex.used())
    expected = [(inv_page @ np.r_[ex.kin.fk(traj.q[i])[:3, 3], 1.])[:2] for i in kept]
    np.testing.assert_array_equal(line["line"], expected)
    np.testing.assert_array_equal(line["line_t"], np.round(traj.t[kept] - traj.t[kept[0]], 3))
    np.testing.assert_array_equal(line["line_arc"], np.round(traj.arc_m[kept[[0, 1, 1]]], 7))
