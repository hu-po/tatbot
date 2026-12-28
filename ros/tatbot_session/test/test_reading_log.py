"""Compare each observation with the inputs, verdicts and events of the same session without its writer."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tatbot_bridge import capture
from tatbot_session import track

REPO = Path(__file__).resolve().parents[3]


def _run(directory, writer, monkeypatch):
    directory.mkdir()
    (directory / "program.json").write_text(json.dumps({"substrate": "silicon_skin"}))
    # t=5 falls between overhead_at and marked_at. The fit translates its origin and turns about it.
    fit = np.array([[0.0, -1.0, 0.012], [1.0, 0.0, -0.007], [0.0, 0.0, 1.0]])
    moves = [(t, (0.2, 0.1, fit, None, None, n)) for t, n in [(4.5, 1), (5., 2), (8., 5)]]
    trace = []
    ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=directory, overhead_at=4., marked_at=5.5,
                         sensing=SimpleNamespace(wrist="real"), _settle=lambda: None, take_camera=Mock,
                         _curved=lambda: False, _print_tile=lambda: SimpleNamespace(record={"layout": "mini-36h11"}),
                         pen=SimpleNamespace(mode="ride"), tool_id="lutin-3rl-bugpin", surface=lambda: None,
                         event=lambda *args: trace.append(("event", args)),
                         _timed_moves=lambda since: [(t, m) for t, m in moves if t > since])
    monkeypatch.setattr(track.Tracker, "_views", lambda *args: [{"role": "wrist_1", "cal": {}}])
    calibration = directory / "wrist-gauge-xarm-wrist_2.json"
    calibration.write_text(json.dumps({"tip_cam_m": [0., 0., .1]}))
    monkeypatch.setattr(track.gauge, "calibration_path", lambda arm: calibration)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda *args, **kwargs: Mock())
    filters = {"k": 1.7, "floor_m": 0.00042, "moving_m": 0.002, "hold_m": 0.001, "turn_rad": 0.04,
               "overhead_p": 1.3, "overhead_m": 0.0012, "overhead_rad": 0.007}
    ex.stack = {"page": {"track": {"mode": "log", "filter": filters,
                                   "trackers": {"wrist_tags": "fused", "overhead_tags": "fused"}}}}
    tracker = _start(ex, writer, monkeypatch)
    log = tracker.readings

    def spy(name):
        original = getattr(tracker.field, name)

        def call(*args, **kwargs):
            trace.append((name, json.dumps([args, kwargs], default=lambda a: a.tolist())))
            return original(*args, **kwargs)
        return call

    for name in ("add", "turn", "overhead"):
        monkeypatch.setattr(tracker.field, name, spy(name))

    u, follow, pose = np.array([.01, -.01]), np.eye(3), np.eye(4)
    pose[:3, 3] = [.005, .003, .15]
    row = {"fit": "markers", "tip_m": [*u, .01], "cam_from_print": pose.tolist(), "rms_m": .00073,
           "inliers": 6, "yaw_rad": .02, "accepted": True}

    def sample(name, end, t, reading, camera=0):
        return tracker._log(name, "stroke", end, u, t, reading, follow, camera)

    verdicts = [sample("hold", None, 6., row)]
    ex.pen.mode, ex.tool_id = "hover", ""
    verdicts.append(sample("moving", u, 7., {**row, "inliers": 2, "moving": True}, camera=1))
    verdicts.append(sample("outlier", u, 9., {**row, "tip_m": [.5, .3, .01], "yaw_rad": None}))
    verdicts.append(sample("rejected", u, 10., {**row, "accepted": False}))
    tracker.seed_apart = {"apart"}
    verdicts.append(sample("apart", None, 11., row))
    tracker.close()
    tracker.cam.close.assert_called_once()
    tracker.pool.pool.shutdown.assert_called_once_with(wait=True)   # the spawned pool, inside its frame slots
    if writer == "exception":
        log.write.assert_called_once()
    if writer in ("exception", "unwritable"):
        assert log.failed
    return trace, verdicts, tracker.field.x.tolist(), tracker.field.P.tolist(), (directory / "track.jsonl").read_bytes()


def test_readings_match_the_filter_inputs_and_preserve_the_session(tmp_path, monkeypatch):
    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    baseline = _run(tmp_path / "off", "off", monkeypatch)
    for writer in ("enabled", "unavailable", "unwritable", "exception", "shutdown"):
        assert _run(tmp_path / writer, writer, monkeypatch) == baseline
    trace, verdicts, *_ = baseline
    assert verdicts == ["added", "added", "held", None, "apart"]
    inputs = [(name, *json.loads(data)) for name, data in trace if name != "event"]
    assert [name for name, *_ in inputs] == ["overhead", "overhead", "add", "turn", "add", "overhead", "add"]
    with (tmp_path / "enabled" / "track-readings.jsonl").open() as stream:
        rows = list(read_readings(stream, load(), allow_truncated_tail=False))
    expected = [(name, args, kw) for name, args, kw in inputs if name == "add" or name == "overhead" and args[2] >= 2]
    assert len(rows) == len(expected) == 5
    wrist_sigmas = [0.04, None, None]   # a turn offered even below its gate, too few markers, no yaw
    frames = ["wrist_2", "wrist_1", "wrist_2"]
    for row, (name, args, kw) in zip(rows, expected, strict=True):
        assert (row["mode"], row["ran"], row["t"]) == ("fused", "session", args[0])
        context = {"surface": "silicon_skin", "site": "mount",
                   "tool": "rotary_pen" if args[0] <= 6 else None, "contact": "ink" if args[0] <= 6 else "hover"}
        assert row["context"] == context
        if name == "overhead":
            t, _, count = args
            assert row["tracker"] == "overhead_tags" and row["count"] == count
            assert row["value"] == {"frame": "setup_page", "t0": 4., "t1": t,
                                    "slide_m": [.012, -.007], "turn_rad": np.pi / 2}
            scale = (4. / count) ** 1.3
            assert [row["sigma_m"], row["sigma_rad"]] == pytest.approx([.0012 * scale, .007 * scale])
        else:
            assert row["tracker"] == "wrist_tags" and row["count"] == kw["markers"]
            pose = np.eye(4)
            pose[:3, 3] = [.005, .003, .15]
            assert row["value"] == {"frame": frames.pop(0), "matrix": pose.tolist()}
            variance = .00042 ** 2 + (1.7 * kw["rms"]) ** 2 / kw["markers"]
            variance += (0 if args[3] else .001 ** 2) + (.002 ** 2 if kw["moving"] else 0)
            assert row["sigma_m"] == pytest.approx(variance ** .5)
            assert row["sigma_rad"] == wrist_sigmas.pop(0)


def test_a_busy_writer_keeps_the_capture_context_and_leaves_the_tick_free(tmp_path):
    from threading import Event

    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, wrist_port=SimpleNamespace(session_role="wrist_2"),
                         pen=SimpleNamespace(mode="press"), tool_id="", overhead_at=6., _print_tile=lambda: None)
    # The program's location can be known even when the tool is unknown.
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "human_skin", "placement": {"site": "forearm"}}))
    log = track.ReadingLog.start(ex, Path("wrist-gauge-xarm-wrist_1.json"), [])
    entered, release = Event(), Event()
    write = log.write

    def slow_write(*args):
        entered.set()
        assert release.wait(3)
        write(*args)

    log.write = slow_write
    try:
        field = track.PageFilter()
        row = {"inliers": 5, "rms_m": .001, "cam_from_print": np.eye(4).tolist()}
        log.wrist(field, 7., row, True, False, False, 0)
        assert entered.wait(3)
        ex.pen.mode, ex.tool_id = "hover", "lutin-3rl-bugpin"
        log.overhead(field, 8., np.eye(3), 5)
        ex.overhead_at = 9.   # next setup while the old row is still queued
    finally:
        release.set()
        log.close()
    with log.path.open() as stream:
        wrist, overhead = read_readings(stream, load())
    assert wrist["value"]["frame"] == "wrist_2"
    assert wrist["context"] == {"surface": "human_skin", "site": "forearm", "contact": "ink", "tool": None}
    assert overhead["value"]["t0"] == 6. and overhead["t"] == 8.
    assert overhead["context"] == {**wrist["context"], "contact": "hover", "tool": "rotary_pen"}


def _start(ex, writer, monkeypatch):
    with monkeypatch.context() as init:
        if writer == "off":
            init.setattr(track.ReadingLog, "start", lambda *args: None)
        elif writer == "unavailable":
            init.setattr(track.ReadingLog, "__init__", Mock(side_effect=OSError("writer unavailable")))
        tracker = track.Tracker.start(ex, centre=(.02, .01))
    if writer == "unwritable":
        tracker.readings.path.mkdir()   # EISDIR also fails under a privileged test runner
    elif writer == "exception":
        tracker.readings.write = Mock(side_effect=RuntimeError("writer fault"))
    elif writer == "shutdown":
        close = tracker.readings.close

        def failed_close():
            close()
            raise OSError("flush failed at shutdown")

        tracker.readings.close = failed_close
    return tracker


def test_sigmas_recover_the_covariance_at_filter_update(tmp_path):
    # A single camera and small innovations expose the input covariance directly in _update.
    tracker = track.Tracker.__new__(track.Tracker)
    tracker.ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, pen=SimpleNamespace(mode="hover"),
                                 overhead_at=0., _timed_moves=lambda since: [], _print_tile=lambda: None)
    field = tracker.field = track.PageFilter()
    field._update = Mock(wraps=field._update)
    tracker._fed = 0.
    tracker.readings = track.ReadingLog.start(tracker.ex, tmp_path / "wrist-gauge-xarm-wrist_1.json", [])
    pose = np.eye(4).tolist()
    row = {"inliers": 4, "rms_m": .0009, "cam_from_print": pose, "yaw_rad": .2}
    tracker.ex._timed_moves = lambda since: [(0.5, (0., 0., np.eye(3), 0., 0., 5))] if since < 0.5 else []
    tracker._feed(0.5)
    overhead_cov = field._update.call_args.args[2]
    field._update.reset_mock()
    wrist_cov = []
    for t, check, moving in [(1., False, False), (2., True, True), (3., True, False)]:
        stop = {**row, "moving": moving, "yaw_rad": row["yaw_rad"] if t == 1 else None}
        assert tracker._sample(t, np.zeros(2), np.zeros(2), stop, None, check) == "added"
        wrist_cov.append(field._update.call_args.args[2])
    turn_cov = field._update.call_args_list[0].args[2]
    tracker.readings.close()
    rows = [json.loads(line) for line in tracker.readings.path.read_text().splitlines()]
    for reading, cov in zip(rows[1:], wrist_cov, strict=True):
        np.testing.assert_allclose(np.eye(2) * reading["sigma_m"] ** 2, cov, rtol=1e-14, atol=0)
    assert rows[1]["sigma_rad"] ** 2 == turn_cov[0, 0]
    head = rows[0]
    np.testing.assert_allclose(np.diag(np.square([head["sigma_m"], head["sigma_m"], head["sigma_rad"]])),
                               overhead_cov, rtol=1e-14, atol=0)


def test_second_wrist_reports_the_variance_before_the_filter_splits_the_shared_stop(tmp_path):
    tracker = track.Tracker.__new__(track.Tracker)
    tracker.ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, pen=SimpleNamespace(mode="hover"),
                                 overhead_at=0., _timed_moves=lambda since: [])
    tracker._fed = 0.
    field = tracker.field = track.PageFilter(cameras=2)
    field._at_stop = Mock(wraps=field._at_stop)
    tracker.readings = track.ReadingLog.start(tracker.ex, tmp_path / "wrist-gauge-xarm-wrist_1.json",
                                              [{"role": "wrist_2"}])
    row = {"inliers": 5, "rms_m": .0008, "cam_from_print": np.eye(4).tolist()}
    for camera in (0, 1):
        assert tracker._sample(1., np.zeros(2), np.zeros(2), row, None, False, camera) == "added"
    tracker.readings.close()
    first, second = map(json.loads, tracker.readings.path.read_text().splitlines())
    assert [first["value"]["frame"], second["value"]["frame"]] == ["wrist_1", "wrist_2"]
    for reading, call in zip([first, second], field._at_stop.call_args_list, strict=True):
        assert reading["sigma_m"] ** 2 == pytest.approx(call.args[1], rel=1e-14, abs=0.)


def test_correcting_tracker_records_its_seed_and_continues_after_an_incomplete_row(tmp_path, monkeypatch):
    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    # Exercise selection through the port and a nonstandard symlink to the calibration stored under its role.
    cal = {"tip_cam_m": [0., 0., .1]}
    installed = tmp_path / "wrist-gauge-xarm-wrist_2.json"
    installed.write_text(json.dumps(cal))
    link = tmp_path / "selected.json"
    link.symlink_to(installed)
    monkeypatch.setattr(track.gauge, "calibration_path", lambda arm: link)
    port = SimpleNamespace(readers=lambda ex: Mock(), calibration=lambda arm: cal)
    ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, wrist_port=port, _settle=lambda: None,
                         take_camera=Mock, sensing=SimpleNamespace(wrist="batch"), _curved=lambda: False, overhead_at=0., _timed_moves=lambda since: [],
                         pen=SimpleNamespace(mode="hover"), tool_id="missing-test-tool",
                         _print_tile=Mock(side_effect=KeyError("no layout")), event=Mock(),
                         stack={"page": {"track": {"mode": "correct"}}})
    updates = []

    def seed(tracker, since):
        assert tracker.correcting
        real_add = tracker.field.add
        tracker.field.add = Mock(wraps=real_add)
        row = {"inliers": 5, "rms_m": .0006, "cam_from_print": np.eye(4).tolist()}
        # A missing matrix fails at capture. A nonrigid matrix reaches the writer and fails schema validation.
        nonrigid = np.diag([2., 1., 1., 1.]).tolist()
        for t, reading in [(1., row), (2., {"inliers": 5, "rms_m": .0006}),
                           (3., {**row, "cam_from_print": nonrigid}), (4., row)]:
            updates.append(tracker._sample(t, np.zeros(2), np.zeros(2), reading, None, False))
        assert tracker.field.add.call_count == 4

    monkeypatch.setattr(track.Tracker, "_seed", seed)
    tracker = track.Tracker.start(ex)
    tracker.close()
    assert updates == ["added"] * 4
    with tracker.readings.path.open() as stream:
        rows = list(read_readings(stream, load(), allow_truncated_tail=False))
    assert [r["t"] for r in rows] == [1., 4.]
    assert all(r["value"]["frame"] == "wrist_2" for r in rows)
    assert rows[0]["context"] == {"surface": "unknown", "site": "unknown", "contact": "hover", "tool": None}


def test_stalled_writer_bounds_queue_and_teardown_and_unwinds_start(tmp_path, monkeypatch):
    from threading import Event

    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    cal = tmp_path / "wrist-gauge-xarm-wrist_1.json"
    cal.write_text(json.dumps({"tip_cam_m": [0., 0., .1]}))
    entered, release = Event(), Event()
    ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, pen=None, overhead_at=0.,
                         _print_tile=lambda: None)
    log = track.ReadingLog.start(ex, cal, [])
    log._limit, log._close_timeout = 2, 0.05
    real_write = log.write

    def wedged(*args):
        entered.set()
        release.wait(5)
        real_write(*args)

    log.write = wedged
    field = track.PageFilter()
    matrix = np.eye(4).tolist()
    row = {"inliers": 3, "rms_m": .0008, "cam_from_print": matrix}
    log.wrist(field, 1., row, True, False, True, 0)
    assert entered.wait(3)
    matrix[0][3] = 9.0   # mutating the caller's matrix after enqueue cannot alter the queued row
    for t in (2., 3., 4., 5.):   # queue limit=2 drops rows 4 and 5 instead of growing unboundedly
        log.wrist(field, t, {"inliers": 3, "rms_m": .0008, "cam_from_print": np.eye(4)}, True, False, True, 0)
    with log._cv:
        assert len(log._pending) == 2
    log.close()   # bounded timeout returns without waiting on the wedged write
    assert log.failed
    release.set()
    log.worker.join(3)
    with log.path.open() as stream:
        rows = list(read_readings(stream, load(), allow_truncated_tail=False))
    assert len(rows) == 1 and rows[0]["value"]["matrix"] == np.eye(4).tolist()
    assert rows[0]["context"]["contact"] == "ink" and rows[0]["sigma_rad"] == field.turn_sd

    # Tracker.start BaseException unwinds without waiting on a wedged writer; Tracker.close frees cam before readings.
    order = []
    cam = SimpleNamespace(close=lambda: order.append("cam"))
    pool = SimpleNamespace(shutdown=lambda **kw: order.append(("pool", kw)))
    monkeypatch.setattr(track.gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda *a, **kw: pool)
    ex_start = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, sensing=SimpleNamespace(wrist="real"),
                               _settle=lambda: None, take_camera=lambda: cam, _curved=lambda: False,
                               _print_tile=lambda: None, pen=None, overhead_at=0., event=Mock(),
                               _timed_moves=lambda since: [],
                               stack={"page": {"track": {"mode": "correct"}}})
    stuck = Event()
    abort_log = []

    def abort_seed(tracker, since):
        abort_log.append(tracker.readings)
        tracker.readings.write = lambda *a: stuck.wait(5)
        tracker._sample(1., np.zeros(2), np.zeros(2), {"inliers": 3, "rms_m": .001, "cam_from_print": np.eye(4)},
                        None, False)
        raise KeyboardInterrupt("aborted")

    monkeypatch.setattr(track.Tracker, "_seed", abort_seed)
    with pytest.raises(KeyboardInterrupt):
        track.Tracker.start(ex_start)
    assert order == ["cam", ("pool", {"wait": False, "cancel_futures": True})]
    assert abort_log[0]._closed and abort_log[0].failed
    stuck.set()
    abort_log[0].worker.join(3)

    order.clear()
    ex_start.stack = {"page": {"track": {"mode": "log"}}}
    tracker = track.Tracker.start(ex_start)
    real_close = tracker.readings.close
    tracker.readings.close = lambda *a, **kw: (order.append("readings"), real_close(*a, **kw))
    tracker.readings.failed = True
    submit_spy = Mock(wraps=track.ReadingLog.wrist)
    tracker._record(submit_spy, 1., row, True, False, True, 0)
    submit_spy.assert_not_called()
    tracker.close()
    assert order == [("pool", {"wait": True}), "cam", "readings"]


def test_turn_markers_boundary_and_ndarray_matrix(tmp_path):
    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    tracker = track.Tracker.__new__(track.Tracker)
    tracker.ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=tmp_path, pen=SimpleNamespace(mode="hover"),
                                 overhead_at=0., _timed_moves=lambda since: [], _print_tile=lambda: None)
    tracker.field = track.PageFilter()
    tracker._fed = 0.
    tracker.readings = track.ReadingLog.start(tracker.ex, tmp_path / "wrist-gauge-xarm-wrist_1.json", [])
    at_boundary = {"inliers": track.TURN_MARKERS, "rms_m": .0007, "cam_from_print": np.eye(4), "yaw_rad": .01}
    below_boundary = {"inliers": track.TURN_MARKERS - 1, "rms_m": .0007, "cam_from_print": np.eye(4), "yaw_rad": .01}
    assert tracker._sample(1., np.zeros(2), np.zeros(2), at_boundary, None, True) == "added"
    assert tracker._sample(2., np.zeros(2), np.zeros(2), below_boundary, None, True) == "added"
    tracker.readings.close()
    with tracker.readings.path.open() as stream:
        first, second = list(read_readings(stream, load(), allow_truncated_tail=False))
    assert first["sigma_rad"] == tracker.field.turn_sd and second["sigma_rad"] is None
    assert first["value"]["matrix"] == np.eye(4).tolist()


def test_session_honours_shadow_and_off_tracker_modes(tmp_path, monkeypatch):
    """TRK7: shadow logs to track-readings.jsonl without feeding PageFilter; off neither feeds nor logs."""
    capture._lib(REPO)
    from track_reading import read_readings
    from tracker_catalogue import load

    fit = np.array([[1.0, 0.0, 0.005], [0.0, 1.0, -0.003], [0.0, 0.0, 1.0]])
    moves = [(5.0, (0.2, 0.1, fit, None, None, 4))]
    row = {"inliers": 5, "rms_m": 0.0007, "cam_from_print": np.eye(4), "yaw_rad": 0.01}

    def run_case(name, modes):
        d = tmp_path / name
        d.mkdir()
        (d / "program.json").write_text(json.dumps({"substrate": "silicon_skin"}))
        cal = d / "wrist-gauge-xarm-wrist_1.json"
        cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.1]}))
        monkeypatch.setattr(track.gauge, "calibration_path", lambda arm: cal)
        monkeypatch.setattr(track.Tracker, "_views", lambda *a: [])
        monkeypatch.setattr(track, "ProcessPoolExecutor", lambda *a, **kw: Mock())
        ex = SimpleNamespace(repo=REPO, arm="xarm", run_dir=d, overhead_at=4.0,
                             sensing=SimpleNamespace(wrist="real"), _settle=lambda: None, take_camera=Mock,
                             _curved=lambda: False, pen=SimpleNamespace(mode="hover"),
                             tool_id="lutin-3rl-bugpin", surface=lambda: None, event=Mock(),
                             _timed_moves=lambda since: [(t, m) for t, m in moves if t > since],
                             stack={"page": {"track": {"mode": "log", "trackers": modes}}})
        tracker = track.Tracker.start(ex)
        verdict = tracker._sample(6.0, np.zeros(2), np.array([0.002, 0.001]), row, None, True)
        tracker.close()
        path = d / "track-readings.jsonl"
        if not path.exists():
            return tracker, verdict, []
        with path.open() as stream:
            rows = list(read_readings(stream, load(), allow_truncated_tail=False))
        return tracker, verdict, rows

    t_shadow, v_shadow, rows_shadow = run_case("shadow", {"overhead_tags": "shadow", "wrist_tags": "shadow"})
    assert v_shadow is None
    assert np.allclose(t_shadow.field.x, 0.0)
    assert [(r["tracker"], r["mode"]) for r in rows_shadow] == [("overhead_tags", "shadow"), ("wrist_tags", "shadow")]

    t_off, v_off, rows_off = run_case("off", {"overhead_tags": "off", "wrist_tags": "off"})
    assert v_off is None
    assert np.allclose(t_off.field.x, 0.0)
    assert rows_off == []


def test_overhead_tags_off_skips_timed_moves_evaluation():
    """TRK7 B6: overhead_tags=off returns before calling ex._timed_moves()."""
    timed_moves = Mock(side_effect=AssertionError("should not evaluate _timed_moves when overhead_tags is off"))
    tracker = track.Tracker.__new__(track.Tracker)
    tracker.ex = SimpleNamespace(_timed_moves=timed_moves)
    tracker.tracker_modes = {"overhead_tags": "off", "wrist_tags": "fused"}
    tracker._fed = 0.0
    tracker.readings = None
    tracker._feed(10.0)
    timed_moves.assert_not_called()


@pytest.mark.parametrize("wrist_mode, expect_skin_alone", [
    ("shadow", False),
    ("off", False),
    ("fused", True),
])
def test_wrist_tags_shadow_or_off_does_not_trip_skin_alone(wrist_mode, expect_skin_alone):
    """TRK7 B2: wrist_tags in shadow/off leaves verdict=None and field.samples empty without tripping _skin_alone."""
    from tatbot_session.executor_track import _TrackMixin

    skin_alone = Mock()
    unread_hover = Mock(return_value=(None, True))

    class StubExec(_TrackMixin):
        _skin_only = False
        _peel_reacquire_why = ""

        def __init__(self):
            self.tracker = SimpleNamespace(
                tracker_modes={"wrist_tags": wrist_mode, "overhead_tags": "fused"},
                field=SimpleNamespace(samples=[]),
                constellation=None,
            )

        def _is_constellation_active(self, program):
            return False

        def _skin_alone(self, *args):
            skin_alone(*args)

        def _unread_hover(self, *args):
            return unread_hover(*args)

    ex = StubExec()
    verdict, done = ex._after_hover_measure({}, {"id": "s0001"}, 0, np.zeros(3), 0.0, None, None)
    assert verdict is None
    assert done is expect_skin_alone
    assert skin_alone.called is expect_skin_alone
    unread_hover.assert_not_called()


@pytest.mark.parametrize("wrist_mode, expect_loose", [
    ("shadow", False),
    ("off", False),
    ("fused", True),
])
def test_watch_fallback_honors_wrist_tags_mode(wrist_mode, expect_loose):
    """TRK7: watch-only fallback cameras must not trip field.loose when wrist_tags is shadow or off."""
    from tatbot_session.page_filter import PageFilter

    tracker = track.Tracker.__new__(track.Tracker)
    tracker.tracker_modes = {"wrist_tags": wrist_mode, "overhead_tags": "off"}
    tracker.field = PageFilter(centre=(0.0, 0.0), stroke_stop_m=0.005)
    tracker.ex = SimpleNamespace(stack={"page": {"track": {"stop_m": 0.005}}})
    tracker._fallback_offset = lambda role: (np.zeros(2), 0.0)
    tracker._feed = lambda t: None

    row = {"fit": "print", "accepted": True, "inliers": 5, "rms_m": 0.0005, "yaw_rad": 0.0}
    xy_off, note = tracker._watch_fallback(row, "s0001", 10.0, np.zeros(2), np.array([0.05, 0.0]), None, "wrist_2")
    if expect_loose:
        assert xy_off is not None
        assert row["field"] == "held"
        assert tracker.field.loose is not None
    else:
        assert xy_off is None
        assert row["field"] is None
        assert tracker.field.loose is None
        assert f"({wrist_mode})" in note


@pytest.mark.parametrize("wrist_mode, expect_end", [
    ("shadow", False),
    ("off", False),
    ("fused", True),
])
def test_log_does_not_record_stroke_end_when_wrist_tags_not_fused(tmp_path, wrist_mode, expect_end):
    """TRK7: shadow/off wrist_tags must not populate tracker.ends (which drives off_plan)."""
    from tatbot_session.page_filter import PageFilter

    tracker = track.Tracker.__new__(track.Tracker)
    tracker.tracker_modes = {"wrist_tags": wrist_mode, "overhead_tags": "off", "constellation": "off"}
    tracker.field = PageFilter(centre=(0.0, 0.0))
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=Mock(), wrist_decodes=[])
    tracker.views, tracker._draw_views = (), ()
    tracker.ends, tracker._drawn_end = [], {}
    tracker.print_held, tracker.printed = [], []
    tracker.seed_apart = frozenset()
    tracker.constellation = None
    tracker.readings = None
    tracker._viewing = False
    tracker.skin, tracker.wide = None, []
    tracker._feed = lambda t: None

    row = {
        "fit": "print",
        "accepted": True,
        "tip_m": [0.004, 0.0, 0.0],
        "inliers": 5,
        "rms_m": 0.0005,
        "yaw_rad": 0.0,
    }
    tracker._log("s0001", "s0001", np.zeros(2), np.zeros(2), 5.0, row)
    assert bool(tracker.ends) is expect_end


def test_wrist_tags_off_skips_views_seeds_and_flat_grabs(tmp_path, monkeypatch):
    """TRK7 B6: wrist_tags=off (without constellation) skips extra views, gauge seeding, and flat-page frame grabs,
    while curved pages still grab hover frames for skin depth."""
    cal = {"tip_cam_m": [0.0, 0.0, 0.1]}
    (tmp_path / "touches").mkdir()
    (tmp_path / "touches" / "gauge-000.npz").write_bytes(b"unused")

    views_spy = Mock(side_effect=AssertionError("should not open extra views when wrist_tags is off"))
    fallback_spy = Mock(side_effect=AssertionError("should not open fallback views when wrist_tags is off"))
    monkeypatch.setattr(track.Tracker, "_views", views_spy)
    monkeypatch.setattr(track.Tracker, "_fallback_views", fallback_spy)

    ex = SimpleNamespace(
        run_dir=tmp_path,
        overhead_at=0.0,
        _curved=lambda: False,
        event=Mock(),
        clock=SimpleNamespace(now=lambda: 10.0, utc=lambda: 10.0),
        stack={"page": {"track": {"mode": "correct", "stroke_s": 0.2, "cameras": ["wrist_2"],
                                  "fallback_cameras": ["wrist_2"],
                                  "trackers": {"wrist_tags": "off", "overhead_tags": "off", "constellation": "off"}}}},
    )
    tracker = track.Tracker(ex, Mock(), Mock(), cal, ex.stack["page"]["track"])
    assert tracker.views == []
    assert tracker._draw_views == []
    views_spy.assert_not_called()
    fallback_spy.assert_not_called()

    submit_spy = Mock(side_effect=AssertionError("should not submit seed or flat frames when wrist_tags is off"))
    grab_spy = Mock(side_effect=AssertionError("should not grab flat frames when wrist_tags is off"))
    monkeypatch.setattr(tracker, "_submit", submit_spy)
    monkeypatch.setattr(tracker, "_grab", grab_spy)
    tracker._seed(0.0)
    submit_spy.assert_not_called()

    assert tracker.at_hover("s0001-hover", "s0001", np.zeros(2)) is None
    grab_spy.assert_not_called()

    op = {"id": "s0001", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
    assert tracker._queue_full_grab(op, 0.0, None) is None
    tracker.after_lift(op)
    grab_spy.assert_not_called()

    # On a curved page, at_hover still grabs for skin depth even when wrist_tags is off.
    ex._curved = lambda: True
    curved_grab = Mock()
    monkeypatch.setattr(tracker, "_grab", curved_grab)
    tracker.at_hover("s0001-hover", "s0001", np.zeros(2))
    curved_grab.assert_called_once()
    tracker.close()


def test_constellation_off_skips_constellation_ids_in_submit(tmp_path):
    """TRK7 B6: when constellation mode is off, _submit does not pass constellation_ids to the worker."""
    submitted = []

    class FakePool:
        def submit(self, fn, job):
            submitted.append(job)
            fut = Mock()
            fut.add_done_callback = Mock()
            return fut

    tracker = track.Tracker.__new__(track.Tracker)
    tracker.tracker_modes = {"wrist_tags": "fused", "overhead_tags": "off", "constellation": "off"}
    tracker.constellation = SimpleNamespace(
        active_marker_ids=Mock(side_effect=AssertionError("should not query constellation ids when off")),
    )
    tracker.ex = SimpleNamespace(
        run_dir=tmp_path,
        stack={"page": {"size_m": [0.1, 0.1], "clear_m": 0.01, "track": {}}},
        used=lambda: np.eye(4),
        kin=SimpleNamespace(fk=lambda q: np.eye(4), frame=lambda q, f: np.eye(4)),
        surface=lambda: None,
        _curved=lambda: False,
        skin_tilt=lambda: np.zeros(2),
        _followed=lambda: None,
        clock=SimpleNamespace(now=lambda: 1.0),
    )
    tracker.views = ()
    tracker.tip_cam = np.array([0.0, 0.0, 0.1])
    tracker.cal = {"tip_cam_m": [0.0, 0.0, 0.1]}
    tracker._camera_frame = "cam"
    tracker._camera_turn = None
    tracker._session_role = "wrist_1"
    tracker._overhead = lambda used: None
    tracker._camera = lambda q: np.eye(4)
    tracker.pool = FakePool()
    tracker.pending = []
    tracker._pending_meta = {}
    tracker._pending_attempt = {}
    tracker._evidence = None
    tracker.cam = Mock()

    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    depth = np.zeros((16, 16), dtype=np.uint16)
    tracker._submit("s0001", np.zeros(2), bgr, depth, {}, np.zeros(7), keep=False, op_id="s0001")
    assert len(submitted) == 1
    assert "constellation_ids" not in submitted[0]


