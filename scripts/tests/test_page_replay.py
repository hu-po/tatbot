"""Offline parity of the page replay with the session's recorded filter inputs."""

import json

import numpy as np
import pytest
from tatbot_session.page_filter import PageFilter
from test_evidence_replay import REPO, _load

SCRIPT = "internal/evidence/page_replay.py"
if not (REPO / SCRIPT).is_file():
    pytest.skip("page_replay is private evidence tooling", allow_module_level=True)
replay = _load("page_replay", SCRIPT)
EPOCH = 1_900_000_000
OP = {"op": "stroke", "id": "s1", "points_m": [[-.02, 0.], [.02, 0.]]}


def lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def pose(x=0):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix.tolist()


def page(t, **fields):
    return {"event": "page", "t": EPOCH + t, "t_clock": t, "page": {"used": pose(), **fields}}


def fit(name, residual, **fields):
    return {"op": name, "op_id": "s1", "accepted": True, "inliers": 4, "residual_m": [residual, 0.],
            "fit_s": .25, "rms_m": .0004, "tcp_page_m": [0., 0.], "cam_from_print": pose(residual), **fields}


def reading(t, row, frame="wrist_1", **fields):
    return {"ran": "session", "tracker": "wrist_tags", "mode": "fused", "t": t, "count": row["inliers"],
            "value": {"frame": frame, "matrix": row["cam_from_print"]}, **fields}


def event(t, text, **fields):
    return {"kind": "ros_event", "event": "page", "t_clock": t, "t": EPOCH + t, "text": text, **fields}


def draw(tmp_path):
    path = tmp_path / "batch/draw"
    path.mkdir(parents=True)
    (path / "page.json").write_text(json.dumps({"pattern_id": "tile"}))
    (path / "program.json").write_text(json.dumps({"ops": [OP]}))
    (tmp_path / "tile").mkdir()
    (tmp_path / "tile/tile.json").write_text(json.dumps({"family": "synthetic", "tile_mm": [40, 50], "markers": []}))
    return path


def test_batch_dispatch_replays_shadow_with_curved_holds_and_capped_corrections(tmp_path):
    path = draw(tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    params = {"cap_m": .001, "floor_m": .0002, "hold_m": .0001}
    (inputs / "stack.yaml").write_text(json.dumps({"page": {"track": {
        "filter": params, "trackers": {"overhead_tags": "shadow"}}}}))
    lines(path / "ledger.jsonl", [page(1, setup_index=2), page(4, setup_index=2, used=pose(.02)),
                                  page(11, setup_index=3)])
    first = fit("gauge-a", .014, yaw_rad=.21, inliers=3, ids=[0, 1, 2, 3, 4])
    second = fit("gauge-b", .013, tcp_page_m=[.008, 0.], yaw_rad=-.30, inliers=2, ids=[0, 1, 2, 3, 4])
    apart = fit("gauge-outlier", -.05, field="apart", yaw_rad=-.4)
    end = fit("s1", .014, plan_end_m=OP["points_m"][-1], off_plan_m=[.0001, 0])
    lines(path / "track.jsonl", [first, apart, second, end])
    lines(path / "track-readings.jsonl", [
        reading(1.5, first, ran="sim_model"), reading(2.125, first),
        {"ran": "session", "tracker": "overhead_tags", "t": 3., "mode": "shadow", "count": 8,
         "value": {"frame": "setup_page", "slide_m": [.020, 0.], "turn_rad": .15}},
        reading(4.5, second), reading(8.25, end)])
    # The stopped event for the second hold arrives after the corrected event. Fit timestamps determine parity.
    lines(path / "run.jsonl", [event(2.9, "track gauge-a: read"), event(3.2, "track gauge-outlier: apart"),
                               event(6., "track: s1 corrected +1.00 +0.00 mm"), event(7.5, "track gauge-b: read"),
                               event(8.75, "track s1: read"), event(9., "track: s1 corrected +9 +9 mm", event="plan"),
                               event(12., "track: s1 corrected +9 +9 mm", kind="other")])

    run = replay.Run(path, tmp_path)
    assert run.live == "wrist"
    assert [(r["op"], r["t"]) for r in run.rows] == [("gauge-a", 2.125), ("gauge-b", 4.5), ("s1", 8.25)]
    assert [s["t0"] for s in run.segs] == [1., 11.]
    assert run.dispatch["s1"][0] == 6.
    expected = PageFilter(centre=(0., 0.), **params)
    expected.turn(2.125, first["yaw_rad"], np.eye(3))
    for t, row in [(2.125, first), (4.5, second)]:
        expected.add(t, row["tcp_page_m"], row["residual_m"], False, rms=row["rms_m"], markers=row["inliers"])
    corr = expected.snapshot().corrected(OP)[1]
    assert np.linalg.norm(corr, axis=1) == pytest.approx([.001, .001])
    scores = replay.replay(run, replay.makers())
    [(op, logged, actual)] = scores["live"]
    assert op == "s1"
    np.testing.assert_allclose(actual, corr.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(logged, [.001, 0.])
    assert scores["wrist"]["ink"] == pytest.approx([np.linalg.norm(end["off_plan_m"] + logged - actual)])
    assert not np.allclose(actual, scores["filter"]["corr"][0][1])
    assert np.linalg.norm(replay.replay(run, replay.makers({"cap_m": .02}))["live"][0][2]) > .001


@pytest.mark.parametrize("exact", [False, True])
def test_bag_event_precedence_legacy_timing_and_default_live(tmp_path, exact):
    path = draw(tmp_path)
    lines(path / "ledger.jsonl", [page(1)])
    a = fit("same", .002)
    b = fit("moving", -.002, moving=True, utc=EPOCH+6.)
    lines(path / "track.jsonl", [a, b])
    lines(path / "events.jsonl", [
        {"kind": "page", "stamp": EPOCH+5., "text": "track same: read"},
        {"kind": "page", "stamp": EPOCH+7., "text": "track: s1 corrected +1 +0 mm"}])
    lines(path / "run.jsonl", [event(15., "track same: read")])
    if exact:
        lines(path / "track-readings.jsonl", [reading(2.125, a)])
    run = replay.Run(path, tmp_path)
    base = 0 if exact else EPOCH
    assert [row["t"] for row in run.rows] == [2.125 if exact else base+4.75, base+6.]
    assert run.segs[0]["t0"] == base+1
    assert run.dispatch["s1"][0] == base+7
    assert run.live == "filter" and len(replay.replay(run, replay.makers())["live"]) == 1
    (path / "stack.yaml").write_text("page: {track: {estimator: field}}")
    legacy = replay.Run(path, tmp_path, stops=True)
    assert len(legacy.rows) == 1 and legacy.live == "field"
    assert replay.replay(legacy, replay.makers())["live"] == []


def test_partial_session_log_and_simulation_clock_fallback(tmp_path):
    path = draw(tmp_path)
    (path.parent / "inputs").mkdir()
    (path.parent / "inputs/stack.yaml").write_text("page: {track: {cameras: [wrist_2]}}")
    first = fit("retry", .001)
    second = {**first, "op": "retry-wrist_2", "camera": "wrist_2"}
    third = fit("moving", -.001, moving=True, utc=EPOCH+5.)
    lines(path / "ledger.jsonl", [page(0.)])
    lines(path / "track.jsonl", [first, first, second, third])
    # The primary fits are identical, and one exact stamp is missing. Each keeps its own event estimate.
    # The other camera can match even without an event, despite the identical pose.
    lines(path / "track-readings.jsonl", [reading(2., first), reading(4.25, second, "wrist_2"),
                                          reading(33., third, ran="sim_model")])
    lines(path / "run.jsonl", [event(2.75, "track retry: read"), event(4., "track retry: read")])
    run = replay.Run(path, tmp_path)
    assert [(r["cam"], r["t"]) for r in run.rows] == [(0, 2.5), (0, 3.75), (1, 4.25), (0, 5.)]


@pytest.mark.parametrize("key", ["setup_index", "camera_at_setup", "overhead"])
def test_setup_identity_and_filter_lifecycle(tmp_path, key, monkeypatch):
    path = draw(tmp_path)
    identity = {key: 3 if key == "setup_index" else pose(.001)}
    changed = {key: 4 if key == "setup_index" else pose(.002)}
    carry = {"t": EPOCH+6., "move": [[1, 0, .04], [0, 1, 0], [0, 0, 1]]}
    rows = [page(1, **identity), page(2, **identity, used=pose(.003)),
            page(3, **identity, followed=[{"t": EPOCH+3.}], slid=pose(.005)),
            page(4, **identity, followed=[{"t": EPOCH+3.}]),
            page(6, **identity, retracked=[carry]), page(7, **identity, retracked=[carry]),
            page(8, **identity, retracked=[{**carry, "located": [.002, 0., 0.]}]), page(9, **changed)]
    lines(path / "ledger.jsonl", rows)
    lines(path / "run.jsonl", [event(4.01, "track: recovered: its watch starts from the sheet as it reads it now")])
    run = replay.Run(path, tmp_path)
    assert [s["t0"] for s in run.segs] == [1, 9]
    rebases, retracks = [], []
    monkeypatch.setattr(PageFilter, "rebased", lambda self, follow: rebases.append(follow))
    monkeypatch.setattr(PageFilter, "retracked", lambda self, m, rad: retracks.append((m, rad)))
    replay.replay(run, {"filter": replay.FilterEstimator})
    assert len(rebases) == 1 and rebases[0][0, 2] == pytest.approx(.005)
    assert retracks == [(.006, .05), (.003, .05)]


def test_supported_yaw_then_position_use_same_follow_and_view(tmp_path, monkeypatch):
    path = draw(tmp_path)
    lines(path / "ledger.jsonl", [page(0), page(1, followed=[{"t": 1}], slid=pose(.01))])
    run = replay.Run(path, tmp_path)
    run.views = ["wrist_2"]
    calls = []

    def turn(self, t, yaw, follow):
        calls.append(("turn", t, yaw, follow[0, 2]))

    def add(self, t, tcp, residual, check, *, rms, markers, follow, camera, moving):
        calls.append(("add", t, markers, follow[0, 2], camera))

    monkeypatch.setattr(PageFilter, "turn", turn)
    monkeypatch.setattr(PageFilter, "add", add)
    track = replay.makers()["wrist"](run, run.segs[0])
    for t, n, yaw in [(2., 3, .23), (3., 2, .41), (4., 6, None)]:
        row = {**fit("hover", .004), "t": EPOCH+t, "n": n, "yaw_rad": yaw, "cam": 1, "moving": False, "hold": False}
        track.wrist(row)
    replay.makers()["upper"](run, run.segs[0]).wrist(row)
    assert calls == [("turn", EPOCH+2., .23, .01), ("add", EPOCH+2., 3, .01, 1),
                     ("add", EPOCH+3., 2, .01, 1), ("add", EPOCH+4., 6, .01, 1)]


def test_legacy_bag_uses_the_reference_current_at_each_exposure(tmp_path, monkeypatch):
    from tatbot_session import geometry

    path = draw(tmp_path)

    def marks(x):
        return {"1": [[x, 0., 1.]] * 4}

    lines(path / "ledger.jsonl", [page(1, camera_at_setup=pose(), overhead=pose(), overhead_marks=marks(1)),
                                  {**page(3, camera_at_setup=pose(), overhead=pose(.02), overhead_marks=marks(2)),
                                   "op": "s1"}, page(5, camera_at_setup=pose(), overhead=pose(.03))])
    lines(path / "overhead.jsonl", [{"source": 1, "stamp": EPOCH+t, "ids": [], "anchor_points_m": []}
                                    for t in [2., 4., 6.]])
    monkeypatch.setattr(geometry, "marks_moved",
                        lambda reference, measured, printed: (0., 0., np.eye(3), 0., 0., reference[1][0, 0]))
    run = replay.Run(path, tmp_path)
    assert [s["t0"] for s in run.segs] == [EPOCH+1, EPOCH+5]
    assert [(t, n) for t, _, n in run.segs[0]["moves"]] == [(EPOCH+2, 1), (EPOCH+4, 2)]
    assert run.segs[1]["moves"] == []
