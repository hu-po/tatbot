"""track.Tracker: the pen tip on the print, read in the wrist's frames and logged into the filter (ros/README.md 4.4,
constellation tracking)."""
import json

import numpy as np
import pytest
from tatbot_session.page_filter import PageFilter
from tatbot_session.track import Tracker, consistently_off

GAUGE = [[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02], [0.0, 0.0]]


def test_the_overheads_prior_is_the_runs_page_moved_in_its_own_plane_as_the_sheet_moved():
    """The wrist fit's retry prior: the run's page moved by the sheet's slide since setup that it has not followed
    (ArmExecutor.sheet_slide, in-plane: by the print's markers when kept), never the overhead pose's tilt or height."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    used, slide = np.eye(4), np.eye(4)
    used[:3, 3] = [0.3, 0.0, 0.002]
    slide[:3, 3] = [0.0, 0.047, 0.0]
    tracker.ex = SimpleNamespace(sheet_slide=lambda: slide, slid=np.eye(4))
    np.testing.assert_allclose(tracker._overhead(used)[:3, 3], [0.3, 0.047, 0.002])
    tracker.ex.slid = slide                                              # the page followed it already
    assert tracker._overhead(used) is None
    tracker.ex.slid, slide[:3, 3] = np.eye(4), [0.0, 0.001, 0.0]         # under 2 mm: the same prior
    assert tracker._overhead(used) is None
    tracker.ex.sheet_slide = lambda: None                                # no reading since setup
    assert tracker._overhead(used) is None


def test_a_gauge_miss_is_held_to_where_the_holds_read_the_print(tmp_path):
    """The camera's FK pose puts the print ~5 mm off the page at the holds and the hovers alike, so a hover's gauge
    miss is judged by where the holds read it there (their median), with its own op's readings only: a sheet slid
    15 mm reads 15 mm."""
    from types import SimpleNamespace

    from tatbot_session import track

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.rigid = PageFilter(), 0.0, [], None
    tracker.tracker_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "fused"}
    tracker.print_held, tracker.printed, events = [], [], []
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": events.append(text),
                                 _timed_moves=lambda since: [])

    def hold(fit):
        return {"fit": "markers", "tip_m": [0.0, 0.0, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 6,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True, "print_fit": fit, "print_at": [0, 0]}

    def miss(fit, at=(0.004, -0.004)):
        return {"fit": None, "surface": False, "error": "gauge read no surface; print ...", "print_fit": fit,
                "print_at": list(at)}
    for k, fit in enumerate(([-0.0055, -0.0045, 0.002], [-0.0056, -0.0042, 0.0], [-0.0054, -0.0054, 0.001])):
        tracker._log(f"gauge-{k}", "", None, np.zeros(2), 0.0, hold(fit))     # the setup's holds (end None)
    assert tracker.print_moved("s0001") == []
    still = [-0.0060, -0.0040, 0.01]
    slid = [still[0] - np.cos(still[2]) * 0.015, still[1] - np.sin(still[2]) * 0.015, still[2]]   # 15 mm along x
    tracker._viewing = True   # the hovers' own views, as at_hover logs them
    tracker._log("s0001-hover", "s0001", np.zeros(2), np.zeros(2), 1.0, miss(still))
    tracker._log("s0001-hover2", "s0001", np.zeros(2), np.zeros(2), 2.0, miss(slid))
    near, far = tracker.print_moved("s0001")
    assert near < 0.001 and abs(far - 0.015) < 0.001
    assert np.isclose(far, track.print_offset(tracker.print_held, slid, [0.004, -0.004]))
    tracker._log("s0002-hover", "s0002", np.zeros(2), np.zeros(2), 3.0, miss([-0.0055, -0.0045, 0.001]))
    assert tracker.print_moved("s0001") == [] and len(tracker.print_moved("s0002")) == 1
    # When print_held is empty (e.g. cleared after followed()), print_moved falls back to print_off_m so _print_stays
    # avoids pointless retract-and-rehover loops when markers still confirm the print is in place.
    tracker.print_held, tracker.printed = [], []
    tracker._log("s0003-hover", "s0003", np.zeros(2), np.zeros(2), 4.0,
                 {**miss([-0.0055, -0.0045, 0.001]), "print_off_m": [-0.0002, 0.0038]})
    assert tracker.print_moved("s0003") == pytest.approx([np.hypot(-0.0002, 0.0038)])
    assert events[3] == "track s0001-hover: gauge read no surface; print ..."
    assert len(tracker.field.samples) == 3                               # a miss adds nothing to the field


def test_two_strokes_ending_off_the_plan_one_way_are_consistently_off():
    """The incident's s0157 and s0158 ended 2.3 and 2.0 mm from the plan, one way; scattered or small ends are not."""
    s0157, s0158 = np.array([-0.00100, -0.00209]), np.array([-0.00093, -0.00172])
    assert consistently_off([s0157], 0.0015, 2) is None                      # one stroke is not a pattern
    assert np.allclose(consistently_off([np.zeros(2), s0157, s0158], 0.0015, 2), (s0157 + s0158) / 2)
    assert consistently_off([s0157, [0.0004, -0.0011]], 0.0015, 2) is None   # one under the limit
    assert consistently_off([[0.0018, 0.0], [-0.0018, 0.0]], 0.0015, 2) is None   # each past it, opposite ways
    assert consistently_off([s0157, s0158], 0.0015, 0) is None


def test_only_stroke_ends_count_toward_the_off_plan_pause(tmp_path):
    """A hover's reading carries its travel's older correction and a held one may be a misread: neither counts."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.tracker_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "fused"}
    tracker.off_m, tracker.off_count = 0.0015, 2
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": None, _timed_moves=lambda since: [])

    def read(tip):
        return {"fit": "markers", "tip_m": [*tip, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 9,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True}
    plan, tcp = np.zeros(2), np.zeros(2)
    assert tracker._log("s0001-hover", "s0001", plan, tcp, 1.0, read([0.0, 0.0020])) == "added"
    assert tracker._log("s0001", "s0001", plan, tcp, 2.0, read([0.0, 0.0021])) == "added"
    assert tracker.off_plan() is None                                         # the hover did not count
    assert tracker._log("s0002", "s0002", plan, tcp, 3.0, read([0.0, -0.0025])) == "held"
    assert tracker.off_plan() is None                                         # nor did a held reading
    assert tracker._log("s0003", "s0003", plan, tcp, 4.0, read([0.0002, 0.0019])) == "added"
    mean, ends = tracker.off_plan()
    assert [op for op, _ in ends] == ["s0001", "s0003"] and np.allclose(mean, [0.0001, 0.002])


def test_tracker_corrects_in_correct_mode_and_logs_only_in_log_mode(tmp_path):
    from types import SimpleNamespace

    def tracker(mode, curved, **surface):
        stack = {"page": {"surface": surface}}
        ex = SimpleNamespace(run_dir=tmp_path, stack=stack, _curved=lambda: curved, overhead_at=0.0)
        return Tracker(ex, None, None, {"tip_cam_m": [0.0, 0.0, 0.15]}, {"mode": mode})

    assert tracker("correct", False).correcting
    assert tracker("correct", True).correcting and tracker("correct", True).hover_frames == 5
    assert not tracker("log", False).correcting and not tracker("log", True).correcting


def test_moving_and_lift_frames_are_not_hovers_print(tmp_path):
    """A frame taken while a stroke drew or at its lift is never a hover's print (print_moved); a hover's first view
    starts its prints again (hover_begins)."""
    from types import SimpleNamespace

    from tatbot_motion.surface import PageSurface

    stack = {"page": {"surface": {}, "track": {"stop_m": 0.005}}}
    cal, cfg, tcp = {"tip_cam_m": [0.0, 0.0, 0.15]}, {"mode": "correct", "stroke_s": 0.5, "lift_reading": False}, np.array([0.005, 0.0])
    ex = SimpleNamespace(run_dir=tmp_path, stack=stack, _curved=lambda: True, overhead_at=0.0,
                         surface=lambda: PageSurface(np.eye(4)), event=lambda kind, text, op_id="": None,
                         _timed_moves=lambda since: [], _followed=lambda: np.eye(3))
    made = Tracker(ex, None, None, cal, cfg)
    try:
        for k, u in enumerate(GAUGE):
            made._log(f"gauge-{k}", "", None, np.asarray(u), 0.0, {
                "fit": "markers", "tip_m": [*u, 0.011], "inliers": 9, "rms_m": 0.0008, "accepted": True,
                "print_fit": [0.0, 0.0, 0.0]})
        drawn = {"fit": "markers", "tip_m": [*(tcp + [0.003, 0.0]), 0.011], "inliers": 9, "rms_m": 0.0008,
                 "accepted": True, "moving": True, "utc": 1e9}
        for k, op_id in enumerate(("s0001", "s0002")):
            assert made._log(f"{op_id}-draw-1", op_id, tcp, tcp, 1.0 + k, dict(drawn), follow=np.eye(3)) == "added"
        assert sorted(made._drawn_end) == ["s0001", "s0002"]
        miss = {"fit": None, "surface": False, "error": "gauge read no surface", "print_fit": [0.0, 0.0, 0.0],
                "print_at": [0.0, 0.0]}
        made._log("s0003-draw-1", "s0003", tcp, tcp, 3.0, {**miss, "moving": True, "utc": 1e9})
        assert made.print_moved("s0003") == []
        made._log("s0003", "s0003", tcp, tcp, 3.5, dict(miss))
        assert made.print_moved("s0003") == []
        made._viewing = True
        made._log("s0003-hover", "s0003", tcp, tcp, 4.0, dict(miss))
        made._viewing = False
        assert made.print_moved("s0003") == [0.0]
        made.hover_begins()
        assert made.print_moved("s0003") == []
    finally:
        if made._grabber is not None:
            made._grabber.shutdown(wait=True)


def test_a_frame_taken_while_a_stroke_drew_at_utc_zero_is_still_one(monkeypatch):
    """A frame's utc said whether it was taken while its stroke drew, by its truth: at a clock reading 0.0 (a
    simulator's, or a port's own epoch) the frame's skin was not read and its row was a reading at rest, which the
    constellation tracker took as its own held reading. Whether a utc is there says it, whatever it reads."""
    from tatbot_session import track

    monkeypatch.setattr(track, "_moving_skin", lambda job, gauged: (0.1, 0.002))
    job = {"used": np.eye(4), "curved": True, "tcp": None, "surface": np.eye(4), "move_tcp": np.eye(4)}
    drawn = track._read({**job, "utc": 0.0})
    assert drawn["moving"] is True and drawn["utc"] == 0.0
    assert drawn["skin_tilt_rad"] == 0.1 and drawn["skin_gap_m"] == 0.002   # its skin read as a moving frame's
    rest = track._read({**job, "utc": None, "surface": None})
    assert "moving" not in rest and "skin_tilt_rad" not in rest


def test_the_tracker_takes_the_setups_camera_and_logs_its_readings_in_the_order_taken(tmp_path, monkeypatch):
    """The tracker opened its own wrist D405 (~2 s) after the setup's had closed, and read the holds' 9-11 frames one at
    a time in one worker (6 s, 2026-10-20). It takes the setup's camera, open already, once the holds' frames are
    written, and reads in three workers; whichever finishes first, the readings are logged in the order taken."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    pools, done, cam = [], [], SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: pools.append(n) or SimpleNamespace())

    def opened(serial):
        raise AssertionError("a second camera opened")
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: done.append("settled"), take_camera=lambda: cam, wrist_camera=opened,
                         event=lambda kind, text, op_id="": None, overhead_at=0.0)
    tracker = Tracker.start(ex)
    assert tracker.cam is cam and done == ["settled"] and pools == [3]
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or name)

    def future(ready):
        return SimpleNamespace(done=lambda: ready[0], result=lambda: {})
    first, second = [False], [True]
    tracker.pending = [("a", "", None, None, 0.0, None, 0, future(first)),   # (..., follow, camera, future)
                      ("b", "", None, None, 0.0, None, 0, future(second))]
    assert tracker.drain() is None and logged == []                         # b is done, a is not: neither yet
    first[0] = True
    assert tracker.drain() == "b" and logged == ["a", "b"] and tracker.pending == []


def test_a_set_ups_hold_read_apart_from_its_others_is_left_out_of_the_filter():
    """2026-11-14: a skin pushed before a set-up's last check hold. That hold read the print 34 mm from where the
    others did and went into the filter unchecked, as a hold does; the next hover's reading of the same push was
    judged against what the filter then predicted, and the page followed 64.6 mm for a 35 mm move. A hold past
    page.track.stop_m from the median of the set-up's holds is not the filter's; under three holds none is judged."""
    import concurrent.futures
    from types import SimpleNamespace

    def waiting(name, tcp, tip, accepted=True):
        future = concurrent.futures.Future()
        future.set_result({"fit": {"markers": 4}, "accepted": accepted, "tip_m": [*tip, 0.01]} if tip is not None
                          else {"fit": None})
        return (name, "", None, np.asarray(tcp, float), 0.0, np.eye(3), 0, future)
    tracker = Tracker.__new__(Tracker)
    tracker.ex = SimpleNamespace(stack={"page": {"track": {"stop_m": 0.005}}})
    still = [waiting(f"gauge-{k}", (0.01 * k, 0.0), (0.01 * k - 0.0005, 0.0003)) for k in range(4)]
    tracker.pending = [*still, waiting("gauge-111", (0.0, -0.011), (0.0344, -0.0096)), waiting("gauge-110", (0, 0), None),
                       waiting("gauge-105", (0.0, 0.0), (0.03, 0.0), accepted=False)]
    assert tracker._seeds_apart() == {"gauge-111"}
    tracker.pending = still[:1] + tracker.pending[4:5]
    assert tracker._seeds_apart() == set()
    tracker.ex.stack["page"]["track"]["stop_m"] = 0.0
    tracker.pending = [*still, waiting("gauge-111", (0.0, -0.011), (0.0344, -0.0096))]
    assert tracker._seeds_apart() == set()


def test_without_a_lift_reading_a_strokes_last_reading_while_it_drew_stands_for_its_end(tmp_path):
    """page.track.lift_reading false: after_lift grabs no frame; the stroke's newest reading while it drew (not a held
    one, nor a hover's) is its end's offset for off_plan, so the page still follows strokes that land off it."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.off_m, tracker.off_count, tracker.lift_reading, tracker._drawn_end = 0.0015, 2, False, {}
    tracker.drawing, tracker._grabs, tracker._grabber = {}, [], None
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": None, _timed_moves=lambda since: [])
    tracker._grab = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a frame grabbed at the lift"))

    def read(tip):
        return {"fit": "markers", "tip_m": [*tip, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 9,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True}
    plan, tcp = np.zeros(2), np.zeros(2)
    op = {"id": "s0001", "points_m": [[0.0, 0.0], [0.001, 0.0]]}
    assert tracker._log("s0001-hover", "s0001", plan, tcp, 1.0, read([0.0, 0.0020])) == "added"
    assert tracker._log("s0001-draw-1", "s0001", plan, tcp, 1.5, read([0.0, 0.0019])) == "added"
    assert tracker._log("s0001-draw-2", "s0001", plan, tcp, 2.0, read([0.0, 0.0021])) == "added"
    tracker.after_lift(op)
    assert [o for o, _ in tracker.ends] == ["s0001"] and np.allclose(tracker.ends[0][1], [0.0, 0.0021])
    assert tracker._log("s0002-draw-1", "s0002", plan, tcp, 3.0, read([0.0002, 0.0019])) == "added"
    tracker.after_lift({**op, "id": "s0002"})
    mean, ends = tracker.off_plan()
    assert [o for o, _ in ends] == ["s0001", "s0002"] and np.allclose(mean, [0.0001, 0.002])
    tracker.after_lift({**op, "id": "s0003"})   # a stroke that read nothing while it drew adds no end
    assert len(tracker.ends) == 2


def test_the_arms_tip_is_taken_down_its_own_axis_as_the_reading_takes_the_cameras():
    """Tracker.tcp_on_print, the arm's side of a reading: where the TCP's z meets the page, on a curved one its skin
    (PageSurface.along), not the normal's foot under it. Over 25 survey holds on the curved mount the two normals'
    feet of one 10 mm hover stood 2.2 mm rms apart, the axis's 0.9 mm (2026-11-19)."""
    from tatbot_description.transforms import rpy_matrix
    from tatbot_motion.surface import PageSurface, fit_height

    tilt = 0.35   # 20 deg about the page's y
    tcp = rpy_matrix([0.005, -0.002, 0.010], [np.pi, tilt, 0.0])   # +z into the page, leaning
    d = tcp[:3, 2]
    assert np.allclose(Tracker.tcp_on_print(np.eye(4), tcp), (tcp[:3, 3] - d * tcp[2, 3] / d[2])[:2])
    xy = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 31), np.linspace(-0.03, 0.03, 31)), -1).reshape(-1, 2)
    skin = PageSurface(np.eye(4), fit_height(np.c_[xy, -xy[:, 0] ** 2 / (2 * 0.06)]))
    got = Tracker.tcp_on_print(np.eye(4), tcp, skin)
    assert np.allclose(got, skin.along(tcp[:3, 3], d)[0])
    assert np.linalg.norm(got - skin.foot(tcp[:3, 3])[0]) > 0.002   # the normal's foot stands aside


def test_closed_stroke_point_at_and_after_lift_include_closing_segment(tmp_path):
    """A closed stroke returns from its last vertex to its first: point_at and after_lift off-line must include that edge."""
    from types import SimpleNamespace

    from tatbot_session import track

    square = {"id": "sq", "op": "stroke", "closed": True,
              "points_m": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.02], [0.0, 0.02]]}
    assert np.allclose(track.point_at(square, 0.07), [0.0, 0.01])
    assert np.allclose(track.point_at(square, 0.08), [0.0, 0.0])

    events = []
    tracker = Tracker.__new__(Tracker)
    tracker.drawing, tracker.drawing_tilt, tracker._grabs, tracker._grabber = (
        {"sq": [track.StrokeReading(0., True, np.array([0.0, 0.01]))]}, {}, [], None)
    tracker.pending, tracker.lift_reading, tracker._drawn_end = [], False, {}
    tracker.ex = SimpleNamespace(event=lambda kind, text, op_id="": events.append(text))
    tracker.after_lift(square)
    assert events == ["track sq: 1 readings while it drew, 1 taken, the tip 0.00 mm off the plan's line (median)"]


@pytest.mark.parametrize("gap", [0.0, 0.5e-9, 1e-9, 2e-9, 0.01])
def test_closed_stroke_vertices_and_length_match_the_unblended_plan(gap):
    from tatbot_motion import timelaw
    from tatbot_motion.plan import page_points
    from tatbot_session import geometry

    op = {"points_m": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.01], [0.0, gap]], "closed": True}
    planned = page_points(op, np.eye(4), height_m=0.0)
    np.testing.assert_array_equal(geometry.stroke_points(op), planned[:, :2])
    assert geometry.stroke_length(op["points_m"], closed=True) == timelaw.polyline_length(planned)


def test_resolve_modes_reads_page_context_without_fallback(tmp_path):
    """Tracker._resolve_modes calls reading_log._page_context without raising AttributeError."""
    from pathlib import Path
    from types import SimpleNamespace

    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin"}))
    events = []

    class FakeEx:
        repo = Path(__file__).resolve().parents[3]
        run_dir = tmp_path
        pen = SimpleNamespace(mode="hover")
        sensing = SimpleNamespace(wrist="sim")
        tool_id = None

        def event(self, kind, message):
            events.append((kind, message))

    context, rule_name, resolved = Tracker._resolve_modes(FakeEx(), {})
    assert not any("fallback" in msg for _, msg in events), f"unexpected fallback: {events}"
    assert context is not None and context["surface"] == "silicon_skin" and context["site"] == "mount"
    assert resolved.get("constellation") == "fused" and rule_name


def test_moving_gaugeless_frame_falls_back_to_print_off_m_when_print_held_is_empty():
    """After followed()/retracked() clears print_held, a gauge-less moving frame with print_off_m still records
    print_moved_m so _print_under does not falsely abort the stroke."""
    tr = Tracker.__new__(Tracker)
    tr.drawing, tr.drawing_tilt, tr.drawing_gap, tr.print_held = {}, None, None, []
    tr._say({"moving": True, "surface": False, "fit": None, "print_off_m": [0.0003, 0.0031]}, "err", "s0062", 10.0)
    assert tr.drawing["s0062"][-1].print_moved_m == pytest.approx(np.hypot(0.0003, 0.0031))
    # When print_held is populated, print_offset relative to the holds takes precedence (cancelling FK offset).
    tr.print_held = [[0.0, -0.003, 0.0]]
    tr._say({"moving": True, "surface": False, "fit": None,
             "print_fit": [0.0, -0.0032, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0032]},
            "err", "s0062", 10.5)
    assert tr.drawing["s0062"][-1].print_moved_m == pytest.approx(0.0002, abs=1e-6)


def test_moving_gaugeless_frames_seed_per_stroke_print_baseline_after_follow():
    """After followed() clears print_held on a live limb, gauge-less moving frames seeing >= 3 agreeing markers within
    15 mm seed a per-stroke print_fit baseline so constant FK offset does not abort the stroke, while a real mid-stroke
    shift or a >15 mm jump still trips stop_m."""
    tr = Tracker.__new__(Tracker)
    tr.drawing, tr.drawing_tilt, tr.drawing_gap, tr.print_held, tr._stroke_print = {}, None, None, [], {}
    # Frame 1: 7 markers at 9.2 mm raw FK offset -> seeds baseline for s0008.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 7,
             "print_fit": [0.0, -0.0092, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0092]},
            "err", "s0008", 10.0)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.0, abs=1e-6)
    # Frame 2: steady print (0.14 mm from Frame 1) -> stays well under stop_m.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 5,
             "print_fit": [0.0, -0.00934, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.00934]},
            "err", "s0008", 10.5)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.00014, abs=1e-6)
    # Frame 3: real 8 mm mid-stroke limb move -> reports 8 mm so _print_under aborts.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 6,
             "print_fit": [0.0, -0.0172, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0172]},
            "err", "s0008", 11.0)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.008, abs=1e-6)
    # A stroke whose first frame is already >15 mm off does not seed a baseline and reports the raw offset.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 6,
             "print_fit": [0.0, -0.025, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.025]},
            "err", "s0009", 12.0)
    assert tr.drawing["s0009"][-1].print_moved_m == pytest.approx(0.025, abs=1e-6)


def test_skin_falls_back_to_wide_ring_when_tight_ring_drops_out(monkeypatch):
    """When glossy ink drops depth inside the 8-20 mm ring (<50 pts) while the 8-40 mm support ring still has >=50 pts,
    _skin falls back to the wide ring instead of returning (None, None)."""
    from tatbot_session import track

    wide_pts = np.ones((80, 3))
    monkeypatch.setattr(track.gauge, "ring",
                        lambda frame, outer_m=None: wide_pts if outer_m is not None else np.zeros((10, 3)))
    monkeypatch.setattr(track, "_carry_skin", lambda job, pts, tcp, most: pts[:most])
    skin, wide = track._skin({"tcp": np.eye(4)}, lambda: object())
    assert skin is not None and len(skin) == 80 and wide is not None and len(wide) == 80


def test_unbound_tracker_say_works_on_duck_typed_stub():
    """Unbound Tracker._say(stub, ...) works on duck-typed test stubs without inheriting Tracker methods/constants."""
    from types import SimpleNamespace

    stub = SimpleNamespace(ex=SimpleNamespace(SKIN_TILT_RAD=np.radians(15.0)), drawing={}, drawing_tilt={})
    Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25.0)}, "", "s1", 1.0)
    assert stub.drawing["s1"][-1].print_moved_m is None
    assert stub.drawing_tilt["s1"] == (1.0, pytest.approx(np.radians(25.0)))

    stub_print = SimpleNamespace(drawing={}, drawing_tilt=None, drawing_gap=None, print_held=[], _stroke_print={})
    Tracker._say(stub_print, {"moving": True, "print_markers": 4,
                              "print_fit": [0.0, -0.005, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.005]},
                 "", "s2", 2.0)
    assert stub_print.drawing["s2"][-1].print_moved_m == pytest.approx(0.0, abs=1e-6)


def test_moving_skin_matches_two_pass(monkeypatch):
    """Single-pass `_moving_skin` matches `(curved.skin_tilt, curved.skin_gap)` with one `heights_over` evaluation."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, track

    rng = np.random.default_rng(42)
    xy = rng.uniform(-0.025, 0.025, size=(120, 2))
    zz = 0.002 + 0.04 * xy[:, 0] - 0.02 * xy[:, 1]
    pts = np.column_stack((xy, zz))
    field = HeightField(extent=(-0.05, -0.05, 0.05, 0.05), coeffs=np.zeros((4, 4)))
    surface = PageSurface(np.eye(4), field)
    eval_count = [0]
    orig_heights = surface.heights_over

    def counted_heights(p):
        eval_count[0] += 1
        return orig_heights(p)

    monkeypatch.setattr(surface, "heights_over", counted_heights)
    job = {"surface": surface, "used": np.eye(4), "move_tcp": np.eye(4), "base_from_camera": np.eye(4),
           "cal": {"tip_cam_m": [0.0, 0.0, 0.0]}, "tilt": None}
    monkeypatch.setattr(track.gauge, "ring", lambda f: pts)
    monkeypatch.setattr(track, "_carry_skin", lambda j, ring, tcp, most: pts)
    tilt_fast, gap_fast = track._moving_skin(job, lambda: SimpleNamespace())
    assert eval_count[0] == 1
    tilt_ref = curved.skin_tilt(surface, pts)
    gap_ref = curved.skin_gap(surface, pts)
    assert tilt_fast == pytest.approx(tilt_ref, abs=1e-12)
    assert gap_fast == pytest.approx(gap_ref, abs=1e-12)


def _paired_holds(xy_offsets, turn_deltas=None, *, primary_accepted=True, role="wrist_2", unused=False):
    """Build synthetic page_record['gauge'] entries with paired session + fallback print_cameras."""
    holds = []
    for k, xy in enumerate(xy_offsets):
        t0 = [0.010 * k, -0.020, 0.011]
        t1 = [t0[0] + float(xy[0]), t0[1] + float(xy[1]), 0.011]
        c0 = {"accepted": primary_accepted, "tip_m": t0, "turn_rad": 0.01}
        c1 = {"accepted": True, "tip_m": t1}
        if turn_deltas is not None:
            # turn_rad = -yaw_rad, so yaw_role - yaw_primary = turn_primary - turn_role = delta_yaw
            c1["turn_rad"] = 0.01 - float(turn_deltas[k])
        holds.append({
            "unused": unused,
            "print_support": [{"role": "wrist_1"}, {"role": role}],
            "print_cameras": [c0, c1],
        })
    return holds


def test_while_drawing_falls_back_to_wrist_2_only_on_unaccepted_primary_and_aligns_offset(tmp_path, monkeypatch):
    """Observable-only opt-in wrist_2 fallback in Tracker.while_drawing: never polled when wrist_1 succeeds, polled
    when wrist_1 yields no accepted pose and >= 2 paired holds agree within 1.0 mm, uses wrist_2's own calibration and
    frame without moving skin untilt, aligns XY+yaw without PageFilter.add, logs activation once, and prevents
    UNREAD_STOP with zero false moves."""
    import concurrent.futures
    from types import SimpleNamespace

    from tatbot_session import track

    now = [10.0]
    clock = SimpleNamespace(now=lambda: now[0], utc=lambda: 1e9 + now[0])

    class FakeCam:
        def __init__(self, serial, preview=None):
            self.serial, self.preview = serial, preview
            self.raw_depth = [np.zeros((4, 4), np.uint16)]
            self.depth_metadata = {"serial": serial}
            self.stamp_ns, self.capture_timestamps, self.calls = None, [], 0

        def grab_both(self, n, observe=None, fresh=False):
            self.calls += 1
            self.capture_timestamps = [{"joints": observe()}]
            return [np.zeros((4, 4, 3), np.uint8)], []

    class ImmediatePool:
        def __init__(self, handler):
            self.handler, self.jobs = handler, []

        def submit(self, fn, *args, **kwargs):
            fut = concurrent.futures.Future()
            if fn is track._measure:
                self.jobs.append(args[0])
                fut.set_result(self.handler(args[0]))
            else:
                fut.set_result(fn(*args, **kwargs))
            return fut

        def shutdown(self, wait=True, cancel_futures=False):
            return None

    w2_cam = FakeCam("s-w2")
    w1_cam = FakeCam("s-w1", preview=SimpleNamespace(cameras=[w2_cam]))
    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.01, -0.02, 0.14], "axis_cam": [0.0, 0.0, 1.0]},
               "tip_cam": np.array([0.01, -0.02, 0.14])}
    w2_offset = np.array([0.0020, -0.0035])   # synthetic 4.0 mm inter-camera offset on paired holds
    w2_yaw_bias = np.radians(2.0)
    page_record = {"setup_index": 0, "gauge": _paired_holds(
        [w2_offset + np.array([-0.0002, 0.0001]), w2_offset + np.array([0.0002, -0.0001]), w2_offset],
        [w2_yaw_bias, w2_yaw_bias + 0.002, w2_yaw_bias - 0.002],
    )}
    frames_seen = []
    kin = SimpleNamespace(
        fk=lambda q: np.eye(4),
        frame=lambda q, name: frames_seen.append(name) or np.eye(4),
    )
    events = []
    ex = SimpleNamespace(
        stack={"page": {"size_m": [0.1, 0.1], "clear_m": [0.08, 0.08],
                        "locate": {"cameras": ["wrist_2"]},
                        "track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        arm="xarm", repo=tmp_path, run_dir=tmp_path, overhead_at=0.0, clock=clock,
        io=SimpleNamespace(q=np.zeros(7)), kin=kin, page_record=page_record,
        used=lambda: np.eye(4), _curved=lambda: True, surface=lambda: None,
        skin_tilt=lambda: [0.015, -0.010], sheet_slide=lambda: None, slid=np.eye(4),
        _followed=lambda: np.eye(3), _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append(text),
    )

    primary_ok = [True]

    def fake_measure(job):
        if job.get("camera_role") == "wrist_2":
            return {"fit": "markers", "tip_m": [w2_offset[0] + 0.0002, w2_offset[1] - 0.0001, 0.011],
                    "inliers": 6, "rms_m": 0.001, "accepted": True, "yaw_rad": float(w2_yaw_bias),
                    "moving": True, "utc": job["utc"]}
        if primary_ok[0]:
            return {"fit": "markers", "tip_m": [0.0001, 0.0, 0.011], "inliers": 9, "rms_m": 0.0007,
                    "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": job["utc"]}
        return {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": job["utc"]}

    pool = ImmediatePool(fake_measure)
    ex.wrist_port = SimpleNamespace(grabber=lambda: ImmediatePool(fake_measure), turn=None)
    monkeypatch.setattr(Tracker, "_views", lambda self, roles: [w2_view] if roles == ["wrist_2"] else [])
    tracker = Tracker(ex, w1_cam, pool, {"tip_cam_m": [0.0, 0.0, 0.15]},
                      {"mode": "correct", "stroke_s": 0.5, "fallback_cameras": ["wrist_2"]})
    assert tracker.views == [] and len(tracker._draw_views) == 1 and tracker._draw_views[0][2] is True
    # Seed one hold so field.samples is non-empty and record baseline filter state.
    tracker._log("gauge-0", "", None, np.zeros(2), 0.0,
                 {"fit": "markers", "tip_m": [0.0, 0.0, 0.011], "inliers": 9, "rms_m": 0.0007, "accepted": True})
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}

    # Tick 1 & 2: primary wrist_1 succeeds -> wrist_2 is never polled.
    assert tracker.while_drawing(op, 0.002) is False
    now[0] = 10.1
    assert tracker.while_drawing(op, 0.003) is False
    assert w1_cam.calls == 1 and w2_cam.calls == 0

    # Tick 3..5: primary wrist_1 returns 0 markers -> triggers wrist_2 fallback on next tick.
    x_before, p_before = tracker.field.x.copy(), tracker.field.P.copy()
    primary_ok[0] = False
    now[0] = 10.6
    assert tracker.while_drawing(op, 0.008) is False   # grabs wrist_1
    now[0] = 10.7
    assert tracker.while_drawing(op, 0.009) is False   # submits & drains wrist_1 (fails) -> grabs wrist_2
    assert w1_cam.calls == 2 and w2_cam.calls == 1
    now[0] = 10.8
    assert tracker.while_drawing(op, 0.010) is False   # submits & drains wrist_2 (succeeds)
    w2_job = pool.jobs[-1]
    assert w2_job["camera_role"] == "wrist_2" and w2_job["move_tcp"] is None
    assert np.allclose(w2_job["tip_cam"], w2_view["tip_cam"])
    assert frames_seen[-1] == "xarm/wrist_2_color_optical_frame"
    # No PageFilter.add, zero false move, accepted aligned StrokeReading appended to prevent UNREAD_STOP.
    np.testing.assert_array_equal(tracker.field.x, x_before)
    np.testing.assert_array_equal(tracker.field.P, p_before)
    assert tracker.field.loose is None
    assert [r.accepted for r in tracker.drawing["s0005"]] == [True, False, True]
    assert np.linalg.norm(tracker.drawing["s0005"][-1].tip_xy - np.array([0.0002, -0.0001])) < 1e-6
    assert sum("wrist_2 draw-time fallback active" in e for e in events) == 1
    rows = [json.loads(line) for line in (tmp_path / "track.jsonl").read_text().splitlines()]
    assert rows[-1]["camera"] == "wrist_2" and rows[-1]["fallback"] is True and rows[-1]["field"] == "added"
    assert np.linalg.norm(rows[-1]["moved_m"]) < 0.0005


def test_while_drawing_fallback_stops_on_real_move_yaw_alignment_and_far_behind(tmp_path):
    """With a real paired-hold XY and yaw offset in page_record: a still biased fallback frame is added, a real slide
    (> stop_m) or turn (> turn_gate after yaw alignment) trips field.loose (or drawn_far under RigidWatch), unread
    fallback frames do not double-count UNREAD_STOP, and _far_behind applies the paired-hold offset."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    w2_off = np.array([0.0060, -0.0035])   # 6.9 mm inter-camera offset (> stop_m 5 mm) to exercise alignment
    w2_yaw = np.radians(3.5)               # 3.5 deg mount yaw bias (eats most of 4.6 deg turn_gate if unaligned)
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005}}}, run_dir=tmp_path,
        page_record={"setup_index": 0, "gauge": _paired_holds(
            [w2_off, w2_off + np.array([0.0003, -0.0002])], [w2_yaw, w2_yaw],
        )},
        event=lambda *a, **k: None, _timed_moves=lambda since: [],
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [[0.0, 0.0, 0.0]], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._fallback_announced, tracker._pending_meta = {}, {}
    x0 = tracker.field.x.copy()

    # Unread primary + unread fallback -> only 1 unread StrokeReading recorded (no double count).
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 1.0}
    tracker._log("s0005-draw-1", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(miss), follow=np.eye(3))
    tracker._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.1, dict(miss), follow=np.eye(3),
                 fallback=(w2_view, True, 0))
    assert len(tracker.drawing["s0005"]) == 1 and tracker.drawing["s0005"][0].accepted is False

    # Still reading carrying the 6.9 mm XY offset and 3.5 deg + 2.0 deg (< 4.6 deg) yaw -> aligned and added (no false stop).
    still = {"fit": "markers", "tip_m": [float(w2_off[0] + 0.0004), float(w2_off[1] - 0.0002), 0.011],
             "inliers": 6, "rms_m": 0.0009, "accepted": True, "yaw_rad": float(w2_yaw + np.radians(2.0)),
             "moving": True, "utc": 1.5}
    assert tracker._log("s0005-draw-2b-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.5, dict(still),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) == "added"
    assert tracker.field.loose is None

    # Real 25 mm slide over the offset -> trips field.loose without mutating field.x.
    slid = {**still, "tip_m": [float(w2_off[0] + 0.025), float(w2_off[1]), 0.011], "yaw_rad": float(w2_yaw), "utc": 2.0}
    verdict = tracker._log("s0005-draw-3-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(slid),
                           follow=np.eye(3), fallback=(w2_view, True, 0))
    assert verdict == "held" and tracker.field.jump() == pytest.approx(0.025, abs=5e-4)
    np.testing.assert_array_equal(tracker.field.x, x0)

    # Real 12 deg rotation (> turn_gate 0.08 rad beyond yaw bias) with small aligned translation -> trips field.loose.
    tracker.field.loose = None
    turned = {**still, "tip_m": [float(w2_off[0] + 0.001), float(w2_off[1]), 0.011],
              "yaw_rad": float(w2_yaw + np.radians(12.0)), "utc": 3.0}
    assert tracker._log("s0005-draw-4-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.0, dict(turned),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) == "held"
    assert tracker.field.jump() > 0.005

    # Without paired holds, _log ignores accepted watch-only row.
    ex.page_record = {"setup_index": 1, "gauge": []}
    assert tracker._log("s0005-draw-8-wrist_2", "s0005", np.zeros(2), np.zeros(2), 6.0, dict(slid),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) is None
    assert all(r.captured_at != 6.0 for r in tracker.drawing["s0005"])


def test_b1_unaccepted_watch_only_fallback_does_not_count_as_print_present(tmp_path):
    """B1: a 10 mm-off gauge-less watch-only fallback frame must not self-seed _stroke_print or count as print
    present, and a found-but-unaccepted (1-marker / unaligned) fallback frame must not be appended to drawing."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005}}}, run_dir=tmp_path,
        page_record={"setup_index": 0, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]])},
        event=lambda *a, **k: None, _timed_moves=lambda since: [],
        _stop_m=lambda: 0.005,
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [[0.0, 0.0, 0.0]], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._fallback_announced = {}
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}

    # (a) 10 mm-off gauge-less watch-only fallback frame must neither self-seed _stroke_print nor append.
    gl_10mm = {"moving": True, "surface": False, "fit": None, "error": "gauge read no surface",
               "print_markers": 5, "print_fit": [0.0, -0.010, 0.0], "print_at": [0.0, 0.0],
               "print_off_m": [0.0, 0.010]}
    tracker._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(gl_10mm),
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker.drawing.get("s0005", []) == []
    assert tracker._stroke_print == {}

    # (b) Found-but-unaccepted (1-marker, raw unaligned tip_xy near stroke) must not be appended or count as present.
    one_marker = {"moving": True, "fit": "markers", "tip_m": [0.001, 0.001, 0.011], "inliers": 1,
                  "rms_m": 0.001, "accepted": False, "utc": 2.0}
    tracker._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(one_marker),
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker.drawing.get("s0005", []) == []
    # 3 consecutive unread session-camera frames remain unread for UNREAD_STOP despite interleaved fallback rows.
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 3.0}
    for k in range(3):
        tracker._log(f"s0005-draw-p{k}", "s0005", np.zeros(2), np.zeros(2), 3.0 + k, dict(miss), follow=np.eye(3))
        tracker._log(f"s0005-draw-f{k}-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.1 + k, dict(gl_10mm),
                     follow=np.eye(3), fallback=(w2_view, True, 0))
        tracker._log(f"s0005-draw-u{k}-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.2 + k, dict(one_marker),
                     follow=np.eye(3), fallback=(w2_view, True, 0))
    assert len(tracker.drawing["s0005"]) == 3
    assert not any(ArmExecutor._print_under(ex, op, r) for r in tracker.drawing["s0005"])


def test_b2_fallback_offset_requires_two_paired_holds_within_spread_and_logs_once(tmp_path):
    """B2 + N8: watch-only fallback requires >= 2 used paired accepted holds with pairwise XY spread <= 1.0 mm;
    0 pairs, 1 pair, unaccepted primary, unused holds, and > 1.0 mm spread disable polling and emit one log event."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    events = []
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        run_dir=tmp_path, page_record={"setup_index": 0, "gauge": []},
        event=lambda kind, text, op_id="": events.append(text), _timed_moves=lambda since: [],
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._grabs, tracker._grabber, tracker._fallback_req = [], None, None
    tracker._fallback_announced = {}
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 1.0}

    # 1) 0 paired holds -> disabled, never queued, logged once.
    assert tracker._fallback_offset("wrist_2") is None
    tracker._queue_fallback(miss, "s0005", 0, None)
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req is None
    assert sum("wrist_2 draw-time fallback inactive (0 paired holds" in e for e in events) == 1

    # 2) 1 paired hold -> disabled, not polled.
    ex.page_record = {"setup_index": 1, "gauge": _paired_holds([[0.002, -0.004]])}
    assert tracker._fallback_offset("wrist_2") is None
    assert tracker._fallback_ready("wrist_2") is False
    assert any("1 paired hold" in e for e in events)

    # 3) Primary unaccepted at holds (even with 2 holds) -> disabled.
    ex.page_record = {"setup_index": 2, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]], primary_accepted=False)}
    assert tracker._fallback_offset("wrist_2") is None

    # 4) Unused holds ignored; stepped-down retries sharing one touch index count as only 1 hold.
    ex.page_record = {"setup_index": 3, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]], unused=True)}
    assert tracker._fallback_offset("wrist_2") is None
    stepped = [{**h, "touch": 0} for h in _paired_holds([[0.002, -0.004], [0.002, -0.004], [0.002, -0.004]])]
    ex.page_record = {"setup_index": 30, "gauge": stepped}
    assert tracker._fallback_offset("wrist_2") is None

    # 5) >= 2 paired holds with max_dist_to_median > 1.0 mm (2.4 mm apart -> 1.20 mm from median) -> disabled.
    ex.page_record = {"setup_index": 4, "gauge": _paired_holds([[0.0020, -0.0040], [0.0044, -0.0040]])}
    assert tracker._fallback_offset("wrist_2") is None
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req is None
    assert any("max_dist_to_median 1.20 mm > 1.00 mm" in e for e in events)

    # 6) >= 2 paired holds (3 holds) within 1.0 mm pairwise spread -> active, median XY and median yaw applied.
    ex.page_record = {"setup_index": 5, "gauge": _paired_holds(
        [[0.0020, -0.0040], [0.0026, -0.0040], [0.0022, -0.0036]],
        [np.radians(1.0), np.radians(2.0), np.radians(1.5)],
    )}
    align = tracker._fallback_offset("wrist_2")
    assert align is not None
    np.testing.assert_allclose(align[0], [0.0022, -0.0040], atol=1e-9)
    assert align[1] == pytest.approx(np.radians(1.5), abs=1e-9)
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req == ("s0005", 0)
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 1
    # Re-calling on same setup_index does not duplicate the active event; drop_skin resets for next page.
    tracker._announce_fallbacks()
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 1
    tracker.drop_skin()
    tracker._announce_fallbacks()
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 2


def test_b3_explicit_opt_in_fallback_cameras_and_filter_camera_path(tmp_path, monkeypatch):
    """B3: page.locate.cameras alone never enables draw-time fallback; page.track.fallback_cameras enables watch-only
    fallback, while page.track.cameras enables filter-backed (watch_only=False) fallback without duplication."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    monkeypatch.setattr(Tracker, "_views", lambda self, roles: [w2_view] if "wrist_2" in roles else [])
    def base_ex(track_cfg):
        return SimpleNamespace(
            stack={"page": {"size_m": [0.1, 0.1], "clear_m": [0.08, 0.08],
                            "locate": {"cameras": ["wrist_2"]}, "track": track_cfg}},
            arm="xarm", repo=tmp_path, run_dir=tmp_path, overhead_at=0.0,
            io=SimpleNamespace(q=np.zeros(7)), kin=SimpleNamespace(), page_record={},
            _curved=lambda: False, _timed_moves=lambda since: [], event=lambda *a, **k: None,
        )
    # Default rig config: locate.cameras=[wrist_2], track.cameras=[], track.fallback_cameras=[] -> no fallback views.
    t_default = Tracker(base_ex({"mode": "correct", "cameras": [], "fallback_cameras": []}),
                        None, None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                        {"mode": "correct", "cameras": [], "fallback_cameras": []})
    assert t_default.views == [] and t_default._draw_views == []

    # Opt-in filter camera (page.track.cameras) deduplicated against fallback_cameras -> watch_only=False, feeds filter.
    t_filter = Tracker(base_ex({"mode": "correct", "cameras": ["wrist_2"], "fallback_cameras": ["wrist_2"]}),
                       None, None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                       {"mode": "correct", "cameras": ["wrist_2"], "fallback_cameras": ["wrist_2"]})
    assert len(t_filter.views) == 1 and t_filter._draw_views == [(1, w2_view, False)]
    # Accepted watch_only=False fallback feeds PageFilter.add(camera=1, moving=True) and appends StrokeReading.
    accepted = {"fit": "markers", "tip_m": [0.001, -0.001, 0.011], "inliers": 6, "rms_m": 0.0008,
                "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": 1.0}
    verdict = t_filter._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(accepted),
                            follow=np.eye(3), camera=1, fallback=(w2_view, False, 0))
    assert verdict == "added" and len(t_filter.field.samples) == 1
    assert len(t_filter.drawing["s0005"]) == 1 and t_filter.drawing["s0005"][0].accepted is True
    # Unaccepted watch_only=False fallback does NOT append to drawing.
    unacc = {**accepted, "inliers": 1, "accepted": False, "utc": 2.0}
    t_filter._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(unacc),
                  follow=np.eye(3), camera=1, fallback=(w2_view, False, 0))
    assert len(t_filter.drawing["s0005"]) == 1


def test_fallback_timing_provenance_exception_isolation_and_lifecycle_resets(tmp_path):
    """N1 (timing applied=False for watch-only), N6 (fallback grab exception does not kill session grabber),
    N7 + N9 (_fallback_req cleared on lifecycle transitions and ignored on op-id mismatch)."""
    import concurrent.futures
    import itertools
    from types import SimpleNamespace

    from tatbot_session.timing import pipeline

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    emitted, events = [], []
    trace = SimpleNamespace(
        domain="host_monotonic",
        emit=lambda kind, **kw: emitted.append((kind, kw)) or f"m-{len(emitted)}",
    )
    now = [10.0]
    ex = SimpleNamespace(
        arm="xarm", pipeline_trace=trace, run_dir=tmp_path,
        clock=SimpleNamespace(now=lambda: now[0], utc=lambda: 1e9 + now[0]),
        stack={"page": {"track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        page_record={"setup_index": 0, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]])},
        _followed=lambda: np.eye(3), _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append((kind, text)),
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [], [], {}
    tracker._timing_applied = {0: "m-session-1"}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._grabs, tracker._grab_meta, tracker._pending_meta = [], {}, {}
    tracker._fallback_announced, tracker._fallback_req = {}, None
    tracker.stroke_s, tracker._grabbed, tracker._count = 0.5, -np.inf, itertools.count(1)
    tracker.lift_reading, tracker._drawn_end = False, {}

    # N1: watch-only accepted fallback must emit applied=False and NOT overwrite _timing_applied[0].
    fb_row = {"fit": "markers", "tip_m": [0.002, -0.004, 0.011], "inliers": 6, "rms_m": 0.0008,
              "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": 1.0,
              pipeline.INFO: {"measurement": "m-w2-1", "submitted_host_mono_s": 1.0}}
    tracker._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, fb_row,
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker._timing_applied[0] == "m-session-1"
    assert emitted[-1][0] == "measurement_applied" and emitted[-1][1]["applied"] is False

    # N6: synchronous exception in _view_camera inside _submit_fallback_grab must NOT kill _grabber.
    session_submits = []

    class DummyGrabber:
        def submit(self, fn, *args, **kwargs):
            session_submits.append((fn, args))
            fut = concurrent.futures.Future()
            fut.set_result(None)
            return fut

    tracker._grabber = DummyGrabber()
    tracker._view_camera = lambda view: (_ for _ in ()).throw(RuntimeError("preview closed"))
    tracker._fallback_req = ("s0005", 0)
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}
    assert tracker.while_drawing(op, 0.005) is False
    assert tracker._grabber is not None   # session camera grabber stays alive
    assert len(session_submits) == 1      # fell through cleanly to normal session grab
    assert any("fallback grab failed: preview closed" in text for _, text in events)

    # N7 + N9: op-id mismatch skips fallback without polling; lifecycle methods clear _fallback_req.
    tracker._grabs.clear()
    view_calls = []
    tracker._view_camera = lambda view: view_calls.append(view["role"]) or None
    tracker._grabbed = now[0]   # suppress normal timed grab
    tracker._fallback_req = ("s0004", 0)
    assert tracker.while_drawing(op, 0.005) is False
    assert tracker._fallback_req is None and view_calls == []

    for method, args in (
        (tracker.drop_skin, ()),
        (tracker.after_lift, (op,)),
        (tracker.log_ready, ()),
        (tracker.followed, ()),
        (tracker.rebased, ()),
        (tracker.retracked, (0.01, 0.05)),
    ):
        tracker._fallback_req = ("s0005", 0)
        method(*args)
        assert tracker._fallback_req is None, method.__name__

    # at_hover also clears _fallback_req before and after drain.
    tracker._grab = lambda *a, **k: None
    tracker._fallback_req = ("s0005", 0)
    tracker.at_hover("s0005-hover", "s0005", [0.0, 0.0])
    assert tracker._fallback_req is None


def test_a_frame_in_flight_as_a_move_stops_the_stroke_is_dropped_before_the_wait_not_logged_after_it(tmp_path, monkeypatch):
    """A stroke's frame (0.2 s apart) still with the workers when the overhead read the print 28.9 mm off was left for
    Tracker.close, which ran after the arm's retract and the ~9.5 s wait for the sheet to be still: its tip on the
    print was logged then, on a page the arm had left (sim2, 2026-12-05). The retract drops what was not yet logged."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track
    from tatbot_session.executor_track import _TrackMixin

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: SimpleNamespace())
    events = []
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: None, take_camera=lambda: SimpleNamespace(close=lambda: None),
                         event=lambda kind, text, op_id="": events.append((kind, text)), overhead_at=0.0)
    tracker = Tracker.start(ex)
    events.clear()   # the start's own lines
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or "held")
    cancelled = []

    class _Future:
        def __init__(self, name):
            self.name = name

        def done(self):
            return False

        def result(self):
            return {}

        def cancel(self):
            cancelled.append(self.name)
            return False

    fit_fut, grab_fut = _Future("fit"), _Future("grab")
    tracker.pending = [("s0002-draw-7", "s0002", None, None, 36.0, None, 0, fit_fut)]
    tracker._grabs = [("s0002-draw-8", "s0002", None, grab_fut)]
    tracker._pending_meta = {fit_fut: ({"role": "wrist_2"}, True)}
    tracker._grab_meta = {grab_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 0)

    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))   # as the arm retracts
    tracker._take(wait=True)   # what close then reads, after the wait
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._grabs == []
    assert tracker._pending_meta == {} and tracker._grab_meta == {} and tracker._fallback_req is None
    assert sorted(cancelled) == ["fit", "grab"]
    assert events == [(track.Event.KIND_PAGE, "track: 2 frame(s) taken before the stop dropped unread")]
    assert tracker.drop_unread() == 0 and len(events) == 1   # nothing left: nothing said


def test_drop_unread_handles_futures_without_cancel_and_clears_state_before_cancelling(tmp_path, monkeypatch):
    """Sim futures (e.g. WristPort readers/grabber without .cancel()) drop unread cleanly with zero error events,
    and queues/fallback metadata are cleared before cancelling so a failing cancel never leaves frames for close."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track
    from tatbot_session.executor_track import _TrackMixin

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: SimpleNamespace())
    events = []
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: None, take_camera=lambda: SimpleNamespace(close=lambda: None),
                         event=lambda kind, text, op_id="": events.append((kind, text)), overhead_at=0.0)
    tracker = Tracker.start(ex)
    events.clear()
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or "held")

    class _NoCancelFuture:
        def __init__(self, value):
            self._value = value

        def done(self):
            return False

        def result(self):
            return self._value

    fit_fut, grab_fut = _NoCancelFuture({}), _NoCancelFuture(())
    assert not hasattr(fit_fut, "cancel") and not hasattr(grab_fut, "cancel")
    tracker.pending = [("s0002-draw-7", "s0002", None, None, 36.0, None, 0, fit_fut)]
    tracker._grabs = [("s0002-draw-8", "s0002", None, grab_fut)]
    tracker._pending_meta = {fit_fut: ({"role": "wrist_2"}, True)}
    tracker._grab_meta = {grab_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 0)

    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))
    tracker._take(wait=True)
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._grabs == []
    assert tracker._pending_meta == {} and tracker._grab_meta == {} and tracker._fallback_req is None
    assert events == [(track.Event.KIND_PAGE, "track: 2 frame(s) taken before the stop dropped unread")]
    assert not any(kind == track.Event.KIND_ERROR for kind, _ in events)

    # Even if a future's cancel() raises, queues and fallback metadata are already cleared before cancel runs.
    class _BrokenCancelFuture(_NoCancelFuture):
        def cancel(self):
            raise RuntimeError("cancel boom")

    bad_fut = _BrokenCancelFuture({})
    tracker.pending = [("s0002-draw-9", "s0002", None, None, 37.0, None, 0, bad_fut)]
    tracker._pending_meta = {bad_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 1)
    events.clear()
    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))
    tracker._take(wait=True)
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._pending_meta == {} and tracker._fallback_req is None
    assert events == [(track.Event.KIND_ERROR, "track: unread frames not dropped: cancel boom")]


def test_detect_constellation_markers_suppresses_cross_pass_duplicates():
    """Cross-pass duplicate detections separated by > 12 px are dropped, while close detections merge cleanly."""
    import cv2
    from tatbot_session.track import _detect_constellation_markers, _merge_constellation_pass

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    marker = draw_marker(dictionary, 101, 40)
    img = np.full((200, 300, 3), 240, np.uint8)
    for x0 in (40, 200):
        img[60:100, x0:x0 + 40] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    assert 101 not in _detect_constellation_markers(img, {101})

    c0 = np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]])
    c_near = c0 + [3.0, 0.0]
    c_far = c0 + [25.0, 0.0]
    out, dups = {}, set()
    _merge_constellation_pass([c0[None, ...]], np.array([102]), {102, 103}, out, dups)
    _merge_constellation_pass([c_near[None, ...]], np.array([102]), {102, 103}, out, dups)
    assert 102 in out and 102 not in dups

    _merge_constellation_pass([c0[None, ...]], np.array([103]), {102, 103}, out, dups)
    _merge_constellation_pass([c_far[None, ...]], np.array([103]), {102, 103}, out, dups)
    assert 103 in dups


def test_corner_depths_and_lift_constellation_corners_handle_depth_none():
    """Missing depth returns NaNs in _corner_depths and {} in lift_constellation_corners without raising."""
    from tatbot_session.track import _corner_depths, lift_constellation_corners

    bgr = np.zeros((100, 100, 3), np.uint8)
    k = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]])
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}, "depth_units_m": 1e-4}
    rays = np.zeros((4, 2))
    depths = _corner_depths({"bgr": bgr, "depth": None, "meta": meta}, rays, k)
    assert len(depths) == 4 and all(np.isnan(d) for d in depths)
    assert lift_constellation_corners(bgr, None, meta, {100: np.zeros((4, 2))}, np.eye(4)) == {}


def test_views_warns_and_falls_back_on_mismatched_or_missing_gauge(tmp_path, monkeypatch):
    """track.views checks measured_with == fitted_tool and falls back cleanly instead of failing setup."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    (tmp_path / "wrist-gauge-xarm-wrist_2.json").write_text(json.dumps({
        "measured_with": "old-tool", "tip_cam_m": [0.0, 0.0, 0.15],
    }))
    events = []
    ex = SimpleNamespace(
        repo=Path(__file__).resolve().parents[3],
        arm="xarm",
        tool_id="lutin-3rl-bugpin",
        io=SimpleNamespace(q=np.zeros(7)),
        kin=SimpleNamespace(frame=lambda q, f: np.eye(4)),
        event=lambda kind, text: events.append((kind, text)),
    )
    res = track.views(ex, ["wrist_2"], {})
    assert len(res) == 1 and res[0]["role"] == "wrist_2"
    assert "no wrist gauge calibration" in res[0]["cal"]["source"]
    assert res[0]["tip_cam"] is None
    assert any("measured with old-tool" in text for _, text in events)


def test_views_carries_mount_from_camera_without_180_flip_and_blocks_stale_primary_cal(tmp_path, monkeypatch):
    """Calibrated wrist_1 + uncalibrated/mismatched wrist_2 must transform mount_from_camera through inv(view_from_cam)
    and fall back cleanly when ex.io.q is None or primary cal measured_with mismatches."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    t_tcp = np.eye(4, dtype=float)
    t_tcp[:3, 3] = [0.35, 0.0, 0.10]
    t_mount = np.eye(4, dtype=float)
    t_mount[:3, 3] = [0.35, 0.0, 0.17]

    # wrist_1 faces +Z in mount; wrist_2 is rotated 180 deg around Z relative to wrist_1
    t_w1 = np.eye(4, dtype=float)
    t_w1[:3, 3] = [0.40, 0.02, 0.15]
    t_w2 = np.eye(4, dtype=float)
    t_w2[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    t_w2[:3, 3] = [0.30, -0.02, 0.15]

    mount_from_w1 = np.linalg.inv(t_mount) @ t_w1
    tip_mount = (t_tcp[:3, 3] - t_mount[:3, 3]).tolist()
    tip_w1 = (np.linalg.inv(t_w1)[:3, :3] @ (t_tcp[:3, 3] - t_w1[:3, 3])).tolist()
    cal_w1 = {
        "measured_with": "lutin-3rl-bugpin",
        "mount_from_camera": mount_from_w1.tolist(),
        "tip_mount_m": tip_mount,
        "tip_cam_m": tip_w1,
        "cone_end_cam_m": [0.0, 0.0, 0.02],
    }

    # io has no .q attribute (falls back to .measured())
    ex = SimpleNamespace(
        repo=Path(__file__).resolve().parents[3],
        arm="xarm",
        tool_id="lutin-3rl-bugpin",
        io=SimpleNamespace(measured=lambda: np.zeros(7)),
        kin=SimpleNamespace(frame=lambda q, f: t_w2 if "realsense2" in f else t_w1),
        event=lambda kind, text: None,
    )
    res = track.views(ex, ["wrist_2"], cal_w1)
    assert len(res) == 1
    pose = track._constellation_camera_pose({"tcp": t_tcp, "cal": res[0]["cal"], "base_from_camera": t_w2})
    assert pose is not None
    np.testing.assert_allclose(pose[:3, :3], t_w2[:3, :3], atol=1e-9)
    np.testing.assert_allclose(pose[:3, 3], t_w2[:3, 3], atol=1e-9)

    # Stale primary cal measured_with != fitted_tool must NOT be carried onto wrist_2
    stale_w1 = {**cal_w1, "measured_with": "stale-tool"}
    res_stale = track.views(ex, ["wrist_2"], stale_w1)
    assert "no wrist gauge calibration" in res_stale[0]["cal"]["source"]
    assert res_stale[0]["tip_cam"] is None


def test_resolve_modes_promotes_constellation_fused_and_respects_override(tmp_path):
    """_resolve_modes resolves default constellation=='fused' on silicon_skin, promotes shadow->fused when
    page.source=='constellation' on human_skin, and honours explicit trackers overrides."""
    from pathlib import Path
    from types import SimpleNamespace

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "forearm"}}))
    ex_const = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="ink"),
        tool_id="lutin-3rl-bugpin", sensing=SimpleNamespace(wrist="real"),
        stack={"page": {"source": "constellation"}}, page_record={}, event=lambda *a, **k: None,
    )
    _, _, modes_const = Tracker._resolve_modes(ex_const, {})
    assert modes_const["constellation"] == "fused"

    _, _, modes_forced_off = Tracker._resolve_modes(ex_const, {"trackers": {"constellation": "off"}})
    assert modes_forced_off["constellation"] == "off"

    ex_default = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="ink"),
        tool_id="lutin-3rl-bugpin", sensing=SimpleNamespace(wrist="real"),
        stack={"page": {"source": "fixed"}}, page_record={}, event=lambda *a, **k: None,
    )
    _, _, modes_default = Tracker._resolve_modes(ex_default, {})
    assert modes_default["constellation"] == "fused"

    (tmp_path / "program.json").write_text(json.dumps({"substrate": "human_skin", "placement": {"site": "forearm"}}))
    _, _, modes_human = Tracker._resolve_modes(ex_const, {})
    assert modes_human["constellation"] == "fused"


def _make_constellation_tracker_fixture(tmp_path, profile: str = "rigid"):
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import (
        CameraIntrinsics,
        ConstellationReference,
        fit_constellation_frame,
        project_points,
    )
    from tatbot_session.reading_log import ReadingLog

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "scalp"}}))
    (tmp_path / "track").mkdir(exist_ok=True)
    corners = {
        414: np.array([[0.34, 0.06, 0.05], [0.352, 0.06, 0.05], [0.352, 0.072, 0.05], [0.34, 0.072, 0.05]]),
        415: np.array([[0.30, 0.13, 0.05], [0.312, 0.13, 0.05], [0.312, 0.142, 0.05], [0.30, 0.142, 0.05]]),
        444: np.array([[0.34, 0.10, 0.05], [0.352, 0.10, 0.05], [0.352, 0.112, 0.05], [0.34, 0.112, 0.05]]),
        445: np.array([[0.27, 0.08, 0.05], [0.282, 0.08, 0.05], [0.282, 0.092, 0.05], [0.27, 0.092, 0.05]]),
    }
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    base_frame = fit_constellation_frame(corners)
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]

    events = []
    ex = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", tool_id=None, pen=SimpleNamespace(mode="hover"),
        stack={"page": {"source": "constellation", "trim": {"xarm": [0.0, 0.0]},
                        "track": {"mode": "correct", "stop_m": 0.008}}},
        camera=base_frame.copy(), overhead=base_frame.copy(), overhead_at=0.0,
        slid=np.eye(4), correction=np.eye(4), _constellation_warp=None,
        used=lambda: ex.camera @ ex.correction,
        _followed=lambda: (np.linalg.inv(ex.used()) @ ex.slid @ ex.used())[np.ix_([0, 1, 3], [0, 1, 3])],
        _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append((kind, op_id, text)),
    )
    trk = Tracker.__new__(Tracker)
    trk.ex = ex
    trk.field = PageFilter()
    trk._fed = 0.0
    trk.pending = []
    trk.ends, trk.print_held, trk.printed, trk._stroke_print = [], [], [], {}
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk.views, trk._draw_views = (), ()
    trk._pending_meta, trk._fallback_req, trk._fallback_announced = {}, None, {}
    trk._drawn_end, trk._viewing, trk.lift_reading, trk.hover_print_gap = {}, False, True, None
    trk.skin, trk.wide, trk.drawn_far = None, [], None
    trk.seed_apart = frozenset()
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.constellation = None
    trk._constellation_t0 = 0.0
    trk.set_constellation(ref, profile=profile, t0=0.0)
    trk.readings = ReadingLog(ex, "wrist-gauge-xarm-wrist_1.json", [])

    def obs_row(live_corners: dict[int, np.ndarray], tcp_xy_page=(0.0, 0.0)):
        tcp_3d = ex.used().copy()
        tcp_3d[:3, 3] = tcp_3d[:3, :3] @ np.array([tcp_xy_page[0], tcp_xy_page[1], 0.01]) + tcp_3d[:3, 3]
        tcp_3d[:3, 2] = -ex.used()[:3, 2]
        shown = {m: project_points(c4, t_bc, intr) for m, c4 in live_corners.items()}
        meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}
        return {
            "fit": None, "error": "no fiducial-tile print installed for the page",
            "_constellation_obs": (t_bc, meta, shown), "_constellation_tcp": tcp_3d,
        }

    return ex, trk, corners, obs_row


def test_active_constellation_tracker_drives_page_filter_with_tile_none(tmp_path, monkeypatch):
    """With _TILE=None, fused ConstellationTracker drives PageFilter without double-shifting after follow."""
    from scipy.spatial.transform import Rotation
    from tatbot_session import track

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="rigid")
    try:
        # 1) Setup pose -> added
        v0 = trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(corners))
        assert v0 == "added" and len(trk.field.samples) == 1

        # 2) Shifted (+5 mm X, +3 deg Z) -> two agreeing readings shift PageFilter cleanly
        r_s = Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
        ctr = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
        t_s = np.array([0.005, 0.0, 0.0]) - (r_s - np.eye(3)) @ ctr
        shifted = {m: c @ r_s.T + t_s for m, c in corners.items()}
        v1 = trk._log("s0002-hover", "s0002", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 2.0, obs_row(shifted))
        v2 = trk._log("s0002-hover2", "s0002", np.array([0.005, 0.0]), np.array([0.005, 0.0]), 2.5,
                      obs_row(shifted, tcp_xy_page=(0.005, 0.0)))
        assert v1 in ("added", "held", "moved") and v2 in ("added", "moved")
        op = {"id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
        corr_op, corr = trk.field.snapshot(ex._followed()).corrected(op)
        np.testing.assert_allclose(corr_op["points_m"][0], [0.005, 0.0], atol=8e-4)
        np.testing.assert_allclose(corr[0], [-0.005, 0.0], atol=8e-4)

        # 3) Simulate _follow_sheet updating correction & slid (camera invariant): next read has ~0 residual
        step = np.eye(4, dtype=float)
        step[:3, :3], step[:3, 3] = r_s, t_s
        ex.correction = np.linalg.inv(ex.camera) @ step @ ex.camera @ ex.correction
        ex.slid = step
        trk.followed()
        v3 = trk._log("s0003-hover", "s0003", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 3.0,
                      obs_row(shifted), follow=ex._followed())
        assert v3 in ("added", "moved")
        corr_after = trk.field.snapshot(ex._followed()).corrected(op)[1]
        np.testing.assert_allclose(corr_after[0], [0.0, 0.0], atol=8e-4)
    finally:
        trk.readings.close()

    rows = [json.loads(line) for line in (tmp_path / "track-readings.jsonl").read_text().splitlines()]
    assert rows and all(r["tracker"] == "constellation" and r["mode"] == "fused" for r in rows)


def test_active_constellation_compliant_surface_plans_warped_strokes(tmp_path, monkeypatch):
    """Non-rigid constellation warp updates ex.surface() -> WarpedSurface and ex.plan lifts/tilts strokes."""
    from pathlib import Path

    from tatbot_motion import Kinematics, PenDown, load_motion, plan_op
    from tatbot_session import track
    from tatbot_session.curved import WarpedSurface

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="forearm_medium")
    try:
        warped_corners = {m: c + (np.array([0.0, 0.0, 0.0025]) if m == 414 else np.zeros(3))
                          for m, c in corners.items()}
        trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(warped_corners))
        assert ex._constellation_warp is not None and ex._constellation_warp.locked
        from tatbot_motion.surface import PageSurface

        surf = WarpedSurface(PageSurface(ex.used()), ex._constellation_warp)
        assert not surf.flat
        kin = Kinematics.from_repo(Path(__file__).resolve().parents[3], "xarm")
        motion = load_motion()
        op = {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[-0.01, 0.0], [0.01, 0.0]]}
        traj = plan_op(op, base_from_page=ex.used(), q_seed=np.asarray(kin.arm_model.rest, float),
                       kin=kin, motion=motion, speed_m_s=0.005, surface=surf, pen=PenDown("hover", 0.005, 0.0))
        assert len(traj.t) > 2
    finally:
        trk.readings.close()


def test_submit_includes_fk_tcp_for_moving_fallback_constellation_camera_pose():
    """_constellation_camera_pose uses fk_tcp when tcp and move_tcp are absent on moving fallback jobs."""
    from tatbot_session import track

    t_tcp = np.eye(4, dtype=float)
    t_tcp[:3, 3] = [0.35, 0.05, 0.02]
    cal = {
        "mount_from_camera": np.array([[1, 0, 0, 0.04], [0, 1, 0, -0.01], [0, 0, 1, 0.02], [0, 0, 0, 1]], float),
        "tip_mount_m": [0.0, 0.0, 0.08],
        "tip_cam_m": [-0.04, 0.01, 0.06],
    }
    pose = track._constellation_camera_pose({
        "tcp": None, "move_tcp": None, "fk_tcp": t_tcp, "cal": cal, "base_from_camera": np.eye(4),
    })
    np.testing.assert_allclose(pose[:3, :3] @ np.array(cal["tip_cam_m"]) + pose[:3, 3], t_tcp[:3, 3], atol=1e-9)


def test_executor_surface_propagates_oop_se3_and_correction_and_warp_changed(tmp_path, monkeypatch):
    """End-to-end ex.surface() propagates rigid Z/pitch/roll (rigid & compliant), reconciles ex.correction,
    and _warp_changed_m catches uniform normal swell without false-firing on None -> rigid WarpField."""
    from pathlib import Path
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation
    from tatbot_session import track
    from tatbot_session.constellation import (
        ConstellationReference,
        OverheadObservation,
        fit_constellation_frame,
        project_points,
    )
    from tatbot_session.curved import WarpedSurface
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.page_filter import PageFilter
    from tatbot_session.reading_log import ReadingLog

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    _, _, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="forearm_medium")
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    base_frame = fit_constellation_frame(corners)
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = track.CameraIntrinsics(k)
    t_bc = np.eye(4)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]

    ex = ArmExecutor.__new__(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.run_dir = tmp_path
    ex.arm = "xarm"
    ex.tool_id = None
    ex.pen = SimpleNamespace(mode="hover")
    ex.stack = {"page": {"source": "constellation", "trim": {"xarm": [0.0, 0.0]},
                         "surface": {"mode": "fitted", "source_replan_m": 0.0005},
                         "track": {"mode": "correct", "stop_m": 0.008}}}
    ex.camera = base_frame.copy()
    ex.overhead = base_frame.copy()
    ex.overhead_at = 0.0
    ex.slid = np.eye(4)
    # Non-identity gauge hold correction (+2.5 mm Z, +2 mm X)
    ex.correction = np.eye(4)
    ex.correction[:3, 3] = [0.002, -0.001, 0.0025]
    ex.surface_field = None
    ex._surface_chart = None
    ex.surface_source = None
    ex.marks = None
    ex._constellation_warp = None
    ex._constellation_ref = ref
    ex._constellation_profile = "rigid"
    ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: None, event=lambda *a, **k: None)
    ex.event = lambda *a, **k: None

    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.field = PageFilter()
    trk._fed = 0.0
    trk.pending = []
    trk.ends, trk.print_held, trk.printed, trk._stroke_print = [], [], [], {}
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk.views, trk._draw_views = (), ()
    trk._pending_meta, trk._fallback_req, trk._fallback_announced = {}, None, {}
    trk._drawn_end, trk._viewing, trk.lift_reading, trk.hover_print_gap = {}, False, True, None
    trk.skin, trk.wide, trk.drawn_far = None, [], None
    trk.seed_apart = frozenset()
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.constellation = None
    trk._constellation_t0 = 0.0
    trk.set_constellation(ref, profile="rigid", t0=0.0)
    trk.readings = ReadingLog(ex, "wrist-gauge-xarm-wrist_1.json", [])
    try:
        # 1) Identity constellation + non-identity ex.correction: _constellation_ref_frame reconciles with used()
        np.testing.assert_allclose(trk._constellation_ref_frame(), ex.used(), atol=1e-12)
        row0 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in corners.items()})}
        assert trk._log("h0", "s0", None, np.zeros(2), 1.0, row0) == "added"
        np.testing.assert_allclose(trk.field.samples[-1][2], [0.0, 0.0], atol=2e-4)
        assert ex.surface() is None  # rigid identity: no out-of-plane delta -> flat None
        op = {"id": "s0", "points_m": [[-0.01, 0.0], [0.01, 0.0]]}
        assert ex._warp_changed_m(None, ex._constellation_warp, op) == pytest.approx(0.0, abs=1e-9)

        # 2) Combined rigid +3 mm Z, +2.5 deg pitch, -2 deg roll + in-plane +5 mm X on "rigid" profile
        w_id = ex._constellation_warp
        ctr = base_frame[:3, 3]
        r_oop = Rotation.from_euler("xyz", [-2.0, 2.5, 0.0], degrees=True).as_matrix()
        t_oop = np.array([0.005, 0.0, 0.003]) - (r_oop - np.eye(3)) @ ctr
        moved = {m: c @ r_oop.T + t_oop for m, c in corners.items()}
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, **k: OverheadObservation(moved, captured_at=2.0),
            event=lambda *a, **k: None,
        )
        row1 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in moved.items()})}
        trk._log("h1", "s1", None, np.zeros(2), 2.0, row1)
        surf_rigid_oop = ex.surface()
        assert isinstance(surf_rigid_oop, WarpedSurface) and not surf_rigid_oop.flat
        pts_lifted, nrm_lifted = surf_rigid_oop.lift(np.array([[0.005, 0.0]]))
        # Out-of-plane Z = +3 mm and tilted normal preserved; in-plane XY shift (+5 mm) NOT double-applied at uv=[0.005, 0]
        assert pts_lifted[0, 2] - ex.used()[2, 3] == pytest.approx(0.003, abs=4e-4)
        np.testing.assert_allclose(nrm_lifted[0], r_oop @ ex.used()[:3, 2], atol=0.01)
        assert ex._warp_changed_m(w_id, ex._constellation_warp, op) >= 0.0025

        # 3) Compliant forearm_medium with +2 mm uniform normal swell + local GP warp through ex.surface()
        trk.set_constellation(ref, profile="forearm_medium", t0=0.0)
        swelled = {m: c + np.array([0.0, 0.0, 0.002 + (0.0015 if m == 414 else 0.0)]) for m, c in corners.items()}
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, **k: OverheadObservation(swelled, captured_at=3.0),
            event=lambda *a, **k: None,
        )
        row2 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in swelled.items()})}
        trk._log("h2", "s2", None, np.zeros(2), 3.0, row2)
        surf_comp = ex.surface()
        assert isinstance(surf_comp, WarpedSurface) and not surf_comp.flat
        pts_c, _ = surf_comp.lift(np.array([[0.0, 0.0]]))
        assert pts_c[0, 2] - ex.used()[2, 3] > 0.0018
        assert ex._warp_changed_m(w_id, ex._constellation_warp, op) > 0.0015
    finally:
        trk.readings.close()


def test_cold_start_constellation_tracker_without_touches_routes_initial_move_to_sheet(tmp_path, monkeypatch):
    """Cold-start _seed without touches/gauge-*.npz seeds PageFilter ARM covariance so a 14.4 mm initial rigid move
    resolves into x[SHEET] (held -> moved) instead of being absorbed into x[ARM]."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.constellation import OverheadObservation

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="rigid")
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex._followed = lambda: np.eye(3)
    trk.correcting = True
    try:
        (tmp_path / "touches").mkdir(exist_ok=True)
        trk._seed(0.0)  # no gauge-*.npz files on disk -> constellation anchor seeding
        assert len(trk.field.samples) >= 4

        shifted = {m: c + np.array([0.0144, 0.0, 0.0]) for m, c in corners.items()}
        ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: OverheadObservation(shifted, captured_at=1.0))
        v1 = trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(shifted))
        assert v1 == "held"
        assert np.linalg.norm(trk.field.x[3:5]) < 1e-4

        v2 = trk._log("s0001-hover2", "s0001", np.array([0.0144, 0.0]), np.array([0.0144, 0.0]), 1.5,
                      obs_row(shifted, tcp_xy_page=(0.0144, 0.0)))
        assert v2 == "moved"
        np.testing.assert_allclose(trk.field.x[:2], [0.0144, 0.0], atol=1e-3)
        assert np.linalg.norm(trk.field.x[3:5]) < 1e-3
    finally:
        trk.readings.close()


def test_empty_wrist_with_stale_or_unstamped_overhead_is_not_accepted_for_unread_stop(tmp_path, monkeypatch):
    """Empty wrist frame (0 markers) with stale (>1.5s) or unstamped overhead must yield accepted=False so UNREAD_STOP fires."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.constellation import OverheadObservation

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    ex, trk, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    t_bc = np.eye(4)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]
    empty_row = {
        "fit": None, "moving": True,
        "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}, {}),
    }
    try:
        # 1) Unstamped cached overhead_obs -> accepted=False -> UNREAD_STOP sees accepted=False
        ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: OverheadObservation(corners))
        trk._log("s0001-draw-1", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is False

        # 2) Stale overhead_obs (4.0 s old) -> accepted=False
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, max_age_s=5.0: (
                None if max_age_s < 4.0 else OverheadObservation(corners, captured_at=6.0)
            )
        )
        trk._log("s0001-draw-2", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is False

        # 3) Strictly fresh overhead_obs (0.4 s old) -> accepted=True
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, max_age_s=5.0: OverheadObservation(corners, captured_at=9.6)
        )
        trk._log("s0001-draw-3", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is True
    finally:
        trk.readings.close()


def test_tracker_set_constellation_propagates_existing_exclusions(tmp_path):
    """Tracker.set_constellation inherits excluded markers from ex._constellation_tracker and page_record."""
    from tatbot_session.constellation import ConstellationTracker

    ex, trk, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    ref = trk.constellation.reference
    try:
        ex._constellation_tracker = ConstellationTracker(ref, profile="scalp_rigid")
        ex._constellation_tracker.exclude_markers([414])
        ex.page_record = {"excluded_markers": [445]}
        trk.set_constellation(ref, profile="scalp_rigid", t0=1.0)
        assert trk.constellation._excluded == {414, 445}
        assert trk.constellation.active_marker_ids() == [415, 444]
    finally:
        trk.readings.close()


def test_moving_skin_fit_returns_finite_tilt_gap_slope_on_warped_surface_and_sim_node_signature(tmp_path, monkeypatch):
    """_moving_skin_fit returns finite (tilt, gap, slope) on WarpedSurface, and SimNode accepts active_ids/min_markers."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, gauge, track
    from tatbot_session.constellation import WarpField
    from tatbot_session.sim import SimNode

    page = np.eye(4)
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.03, 0.03, 0.0], [-0.03, 0.03, 0.0], [0.03, -0.03, 0.0], [-0.03, -0.03, 0.0]])
    k_gp = (0.008 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.06 ** 2))
    alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.zeros((4, 3)))
    warp = WarpField(
        rot=np.eye(3), trans=np.zeros(3), warps_m={}, peel_flags={}, modalities_used=("wrist_1",),
        locked=True, reproj_rms_px=0.2, _centers_ref=centers, _alpha=alpha,
        _sigma_warp_m=0.008, _ell_warp_m=0.06,
    )
    warped = curved.WarpedSurface(base_surf, warp)
    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    tilted_ring = np.column_stack([xs.ravel(), ys.ravel(), np.tan(np.radians(25.0)) * ys.ravel() + 0.001])

    monkeypatch.setattr(gauge, "ring", lambda frame: tilted_ring)
    job = {
        "surface": warped,
        "used": np.eye(4),
        "cal": {"tip_cam_m": np.zeros(3)},
        "base_from_camera": np.eye(4),
        "move_tcp": np.eye(4),
        "tilt": None,
    }
    tilt, gap, slope = track._moving_skin_fit(job, lambda: object())
    assert tilt is not None and np.degrees(tilt) == pytest.approx(25.0, abs=0.5)
    assert gap is not None and gap == pytest.approx(0.001, abs=1e-4)
    assert slope is not None and slope[1] == pytest.approx(np.tan(np.radians(25.0)), abs=0.02)

    sim_node = SimNode({}, tmp_path, SimpleNamespace(now=lambda: 0.0, utc=lambda: 0.0))
    assert sim_node.constellation_last_seen_at(0.0, active_ids={414, 415}, min_markers=2) is None


def test_watch_skin_job_survives_spawn_process_pool_with_warped_surface():
    """Tracker._watch_skin_job runs cleanly across multiprocessing spawn with rigid and non-rigid WarpedSurface."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, track
    from tatbot_session.constellation import WarpField

    page = np.eye(4, dtype=float)
    page[:3, 3] = [0.35, 0.02, 0.05]
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.38, 0.05, 0.05], [0.32, 0.05, 0.05], [0.38, -0.01, 0.05], [0.32, -0.01, 0.05]])
    k_gp = (0.002 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.05 ** 2))
    alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.array([[0.0, 0.0, 0.0015]] * 4))

    rigid = curved.WarpedSurface(
        base_surf,
        WarpField(np.eye(3), np.zeros(3), {}, {}, ("wrist_1",), True, 0.3, centers, None, 0.0, 0.05),
        page_base=page,
    )
    forearm = curved.WarpedSurface(
        base_surf,
        WarpField(np.eye(3), np.zeros(3), {}, {}, ("wrist_1",), True, 0.3, centers, alpha, 0.002, 0.05),
        page_base=page,
    )

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for surf in (rigid, forearm):
            job = {
                "depth": None,
                "bgr": None,
                "meta": {},
                "cal": {},
                "curved": True,
                "surface": surf,
                "used": page,
                "base_from_camera": np.eye(4),
                "move_tcp": np.eye(4),
                "tilt": None,
            }
            assert pool.submit(track._watch_skin_job, job).result(timeout=30) == (None, None)


def test_gauged_fitted_pen_fallback_requires_pen_confirmed_and_recovers_clear_nozzle(tmp_path, monkeypatch):
    """Clear-nozzle dropout (`pen_cnt < PEN_MIN_POINTS`) in `track._gauged` / `after_lift` / moving curved reads /
    `skin_here` falls back to `fitted_pen=True` ONLY once setup holds or `WristGauge` have seen a real pen, never
    before (so an empty grip still fails closed), and logs `fitted_pen` and `skin_gap_m` in `track.jsonl`."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, track
    from test_gauge import _forearm_frame

    raw_clear, colour_clear, meta, cal = _forearm_frame(0.040, clear=True)
    raw_seen, colour_seen, _, _ = _forearm_frame(0.040, clear=False)
    native = gauge.measure(raw_seen, colour_seen, meta, cal, curved=True)
    assert native is not None
    assert gauge.measure(raw_clear, colour_clear, meta, cal, curved=True) is None

    # 1. Without pen_confirmed, _gauged fails closed on a clear-nozzle frame.
    base_job = {"depth": raw_clear, "bgr": colour_clear, "meta": meta, "cal": cal, "curved": True}
    g_unconfirmed = track._gauged(base_job)
    assert g_unconfirmed() is None and not getattr(g_unconfirmed, "fitted_pen", False)
    assert track._gauged({**base_job, "pen_confirmed": False})() is None

    # 2. With pen_confirmed=True, native-pen frames succeed without invoking fitted_pen=True.
    seen_calls = []
    orig_measure = gauge.measure

    def spy_measure(*args, **kwargs):
        seen_calls.append(bool(kwargs.get("fitted_pen", False)))
        return orig_measure(*args, **kwargs)

    monkeypatch.setattr(gauge, "measure", spy_measure)
    g_native = track._gauged({"depth": raw_seen, "bgr": colour_seen, "meta": meta, "cal": cal,
                              "curved": True, "pen_confirmed": True})
    assert g_native() is not None and g_native.fitted_pen is False
    assert seen_calls == [False]

    # 3. With pen_confirmed=True, clear-nozzle frames try native first then recover via fitted_pen=True.
    seen_calls.clear()
    g_recovered = track._gauged({**base_job, "pen_confirmed": True})
    recovered = g_recovered()
    assert recovered is not None and g_recovered.fitted_pen is True and len(recovered.pen) == 0
    assert seen_calls == [False, True]
    assert gauge.height(recovered, cal) == pytest.approx(gauge.height(native, cal), abs=1e-4)
    monkeypatch.setattr(gauge, "measure", orig_measure)

    # 4. Tracker._submit (after_lift + moving) & skin_here respect gauge.pen_confirmed(ex) invariant:
    #    - empty gauge / pen_seen=False only -> no skin recovered (fails closed)
    #    - setup hold saw pen OR WristGauge._pen_seen_in_run (persisting across mid-run re-setup) -> succeeds.
    surface = PageSurface(np.eye(4), HeightField((-0.05, -0.05, 0.05, 0.05), np.zeros((4, 4))))
    events = []
    cam_pose = np.eye(4)
    cam_pose[:3, 3] = [0.0, 0.0, -float(cal["tip_cam_m"][2])]

    class _SyncPool:
        def submit(self, fn, *args, **kwargs):
            res = fn(*args, **kwargs)
            return SimpleNamespace(done=lambda: True, result=lambda: res)

    class _StubCam:
        def __init__(self):
            self.raw_depth = [raw_clear]
            self.depth_metadata = meta

        def grab_both(self, n, fresh=True):
            return [colour_clear], [raw_clear]

    def _make_tracker(ex):
        tr = Tracker.__new__(Tracker)
        tr.ex, tr.cam, tr.pool, tr.cal = ex, _StubCam(), _SyncPool(), cal
        tr.tip_cam = np.asarray(cal["tip_cam_m"], float)
        tr.views, tr._draw_views, tr._fallback_req, tr._fallback_announced = (), (), None, {}
        tr._grab_meta, tr._pending_meta, tr._grabs, tr._grabber = {}, {}, [], None
        tr.pending, tr.ends, tr.print_held, tr.printed, tr._stroke_print = [], [], [], [], {}
        tr.drawing, tr.drawing_tilt, tr.drawing_gap = {}, {}, {}
        tr.drawing_tilt_step, tr._tilt_prev = {}, {}
        tr.wide, tr.skin, tr.hover_frames, tr.lift_reading, tr._drawn_end = [], None, 1, True, {}
        tr.field, tr._fed, tr.correcting, tr._port = PageFilter(), 0.0, True, None
        tr._timing_applied, tr.readings = {}, None
        tr.constellation = SimpleNamespace(active_marker_ids=lambda: {414, 415, 444, 445})
        tr._constellation_t0 = 0.0
        tr.tracker_modes = {"constellation": "fused"}
        tr._camera = lambda q: cam_pose
        tr._overhead = lambda used: None
        tr._solve_constellation_for_log = lambda t, row, role, tcp_2d: row.update(
            tip_m=[0.0, 0.0, 0.012], inliers=4, rms_m=0.0002, accepted=True, fit="constellation",
        )
        return tr

    def _make_ex(page_record, *, pen_seen_in_run=False):
        wg = gauge.WristGauge(None)
        wg._pen_seen_in_run = pen_seen_in_run
        ex = SimpleNamespace(
            run_dir=tmp_path,
            stack={"page": {"source": "constellation", "size_m": [0.083, 0.127],
                            "clear_m": [0.07, 0.11], "track": {}}},
            used=lambda: np.eye(4), _curved=lambda: True, surface=lambda: surface,
            kin=SimpleNamespace(fk=lambda q: np.eye(4)), io=SimpleNamespace(q=np.zeros(7)),
            skin_tilt=lambda: None, _followed=lambda: np.eye(3),
            clock=SimpleNamespace(now=lambda: 10.0), _timed_moves=lambda since: [],
            event=lambda kind, text, op_id="": events.append((kind, text)),
            page_record=page_record, sensing=wg, SKIN_TILT_RAD=np.radians(15.0),
        )
        wg.ex = ex
        return ex

    (tmp_path / "track").mkdir(exist_ok=True)

    # Unconfirmed cases: empty gauge and pen_seen=False-only must both fail closed on skin recovery.
    for unconfirmed_record in ({"gauge": []}, {"gauge": [{"touch": 0, "pen_seen": False}]}):
        tr_bad = _make_tracker(_make_ex(unconfirmed_record, pen_seen_in_run=False))
        assert tr_bad.skin_here() is None
        tr_bad.after_lift({"id": "s0001", "points_m": [[0.0, 0.0], [0.01, 0.0]]})
        tr_bad.drain(wait=True)
        row_bad = json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])
        assert row_bad.get("skin_gap_m") is None and "fitted_pen" not in row_bad

    # Confirmed via setup hold OR via WristGauge._pen_seen_in_run after mid-run re-setup (empty page_record).
    for page_rec, in_run in (({"gauge": [{"touch": 0}]}, False), ({"gauge": []}, True)):
        events.clear()
        tr_ok = _make_tracker(_make_ex(page_rec, pen_seen_in_run=in_run))
        skin = tr_ok.skin_here()
        assert skin is not None and len(skin) >= 50 and tr_ok._look_fitted_pen is True
        tr_ok.after_lift({"id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]})
        tr_ok.drain(wait=True)
        row_lift = json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])
        assert row_lift.get("accepted") is True and row_lift.get("fitted_pen") is True
        assert row_lift.get("skin_gap_m") is not None
        assert any("(fitted pen)" in text for _, text in events)
        # Moving curved frame also recovers via fitted_pen=True and records skin_gap_m.
        tr_ok._submit("s0002-draw-1", np.zeros(2), colour_clear, raw_clear, meta, np.zeros(7),
                      keep=False, op_id="s0002", at=(10.5, 100.5))
        tr_ok.drain(wait=True)
        row_mov = json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])
        assert row_mov.get("accepted") is True and row_mov.get("fitted_pen") is True
        assert row_mov.get("skin_gap_m") is not None and "s0002" in tr_ok.drawing_gap


def _render_constellation_bgr(corners_base: dict[int, np.ndarray], t_bc: np.ndarray, k: np.ndarray,
                              size_hw: tuple[int, int] = (720, 1280)) -> np.ndarray:
    import cv2
    from tatbot_session.constellation import CameraIntrinsics, project_points

    h, w = size_hw
    bgr = np.full((h, w, 3), 230, dtype=np.uint8)
    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary") else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    intr = CameraIntrinsics(k)
    src_pts = np.array([[-0.5, -0.5], [119.5, -0.5], [119.5, 119.5], [-0.5, 119.5]], dtype=np.float32)
    for mid, c4 in corners_base.items():
        tag = np.zeros((120, 120), dtype=np.uint8)
        if hasattr(aruco, "generateImageMarker"):
            aruco.generateImageMarker(dictionary, int(mid), 120, tag, 1)
        else:
            aruco.drawMarker(dictionary, int(mid), 120, tag, 1)
        tag_bgr = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        dst_pts = project_points(c4, t_bc, intr).astype(np.float32)
        homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst_pts).astype(np.int32), 255)
        warped = cv2.warpPerspective(tag_bgr, homography, (w, h))
        bgr[mask > 0] = warped[mask > 0]
    return bgr


def test_constellation_here_confirms_look_height_and_offset_from_last_look_job(tmp_path):
    """Tracker.constellation_here detects constellation stickers in skin_here's frame, solves their 3D pose, and
    reports median height gap over `surface` and lateral offset from `used` (or None with < 2 markers)."""
    from types import SimpleNamespace

    from tatbot_session.constellation import ConstellationReference

    ex, trk, raw_corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    try:
        corners = {m: c[[3, 2, 1, 0]] for m, c in raw_corners.items()}
        ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
        trk.set_constellation(ref, profile="scalp_rigid", t0=0.0)

        k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
        t_bc = np.eye(4)
        t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
        t_bc[:3, 3] = [0.315, 0.095, 0.22]
        meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}
        surface = SimpleNamespace(heights_over=lambda pts: np.asarray(pts)[:, 2] - ex.used()[2, 3])

        # 1) Unshifted constellation at setup height -> confirms with ~0 gap and ~0 lateral offset
        trk._look_job = {
            "bgr": _render_constellation_bgr(corners, t_bc, k),
            "depth": None, "meta": meta, "cal": {}, "used": ex.used(), "base_from_camera": t_bc,
        }
        seen0 = trk.constellation_here(surface)
        assert seen0 is not None
        assert seen0["markers"] == 4
        assert seen0["gap_m"] == pytest.approx(0.0, abs=1e-3)
        assert seen0["off_m"] == pytest.approx(0.0, abs=5e-4)

        # 2) Shifted +3 mm X laterally and +6 mm Z normal -> reports matching lateral offset and height gap
        moved = {m: c + np.array([0.003, 0.0, 0.006]) for m, c in corners.items()}
        trk._look_job["bgr"] = _render_constellation_bgr(moved, t_bc, k)
        seen1 = trk.constellation_here(surface)
        assert seen1 is not None
        assert seen1["markers"] == 4
        assert seen1["gap_m"] == pytest.approx(0.006, abs=1e-3)
        assert seen1["off_m"] == pytest.approx(0.003, abs=8e-4)

        # 3) Blank frame (< 2 markers) -> returns None
        trk._look_job["bgr"] = np.full((720, 1280, 3), 230, dtype=np.uint8)
        assert trk.constellation_here(surface) is None
    finally:
        trk.readings.close()


def test_fit_skin_plane_rejects_grazing_outliers():
    """MAD-trimmed plane fitting resists grazing-angle / sticker-edge depth outliers on curved limbs."""
    from tatbot_session import curved

    rng = np.random.default_rng(7)
    angles = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    radii = rng.uniform(0.008, 0.015, size=len(angles))
    xy = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    # Clean flat residual (0.5 deg slope + 0.1 mm noise) plus 12% rim outliers (+6 mm on +x edge).
    h = 0.001 + 0.0087 * xy[:, 0] + rng.normal(0.0, 0.0001, size=len(xy))
    outlier_mask = (xy[:, 0] > 0.010) & (np.arange(len(xy)) % 2 == 0)
    h[outlier_mask] += 0.006
    # Unweighted OLS is pulled past 4 deg; MAD-trimmed _fit_skin_plane recovers the true ~0.5 deg slope.
    ols = np.linalg.lstsq(np.column_stack((np.ones(len(xy)), xy)), h, rcond=None)[0]
    assert np.degrees(np.arctan(np.hypot(ols[1], ols[2]))) > 4.0
    slope = curved._fit_skin_plane(xy, h)
    assert slope is not None
    assert np.degrees(np.arctan(np.hypot(slope[0], slope[1]))) == pytest.approx(0.5, abs=0.4)


def test_tilt_step_ignores_settling_into_level_band():
    """A noisy descend frame (5.0 deg) settling into the level band (<= 2.5 deg) does not false-trip,
    while real outward tilts and sign-reversing tilts still trip immediately."""
    from types import SimpleNamespace

    trk = Tracker.__new__(Tracker)
    trk.ex = SimpleNamespace(SKIN_TILT_STEP_RAD=np.radians(4.0), MOVED_RAD=np.radians(5.0))
    trk.stroke_s = 0.5
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}

    # Forearm descend signature: 4.99 deg -> 1.75 deg (settling into level band <= 2.5 deg).
    Tracker._record_tilt_step(trk, "s0002", 10.0, np.radians(4.99), (0.01154, -0.08652))
    Tracker._record_tilt_step(trk, "s0002", 10.5, np.radians(1.75), (0.03061, 0.00142))
    assert "s0002" not in trk.drawing_tilt_step

    # Real outward tilt from 1.75 deg -> 7.2 deg still trips.
    Tracker._record_tilt_step(trk, "s0002", 11.0, np.radians(7.2), (0.03061, 0.122))
    assert "s0002" in trk.drawing_tilt_step

    # Sign-reversing +2.5 deg -> -2.5 deg (tilt == prev, not settling) still trips.
    Tracker._record_tilt_step(trk, "s0003", 20.0, np.radians(2.5), (float(np.tan(np.radians(2.5))), 0.0))
    Tracker._record_tilt_step(trk, "s0003", 20.5, np.radians(2.5), (-float(np.tan(np.radians(2.5))), 0.0))
    assert "s0003" in trk.drawing_tilt_step

    # With an accepted >=2-marker constellation lock, single-frame 6.5 deg D405 jitter does not false-trip,
    # while a > 8.0 deg jump still stops immediately.
    Tracker._record_tilt_step(trk, "s0004", 30.0, np.radians(0.6), (0.0, -0.011), constellation_locked=True)
    Tracker._record_tilt_step(trk, "s0004", 30.5, np.radians(6.1), (-0.025, -0.103), constellation_locked=True)
    assert "s0004" not in trk.drawing_tilt_step
    Tracker._record_tilt_step(trk, "s0004", 31.0, np.radians(15.0), (-0.025, -0.268), constellation_locked=True)
    assert "s0004" in trk.drawing_tilt_step


def test_tracker_sample_does_not_leak_turn_on_held_reading_and_applies_on_confirm():
    """Tracker._sample must not leak PageFilter.x[2] via turn() when add() holds an unconfirmed reading,
    and must apply turn cleanly once a second view confirms the move (or leave x[2] clean if still)."""
    import copy
    from types import SimpleNamespace

    from tatbot_session.page_filter import PageFilter

    def make_tracker():
        trk = Tracker.__new__(Tracker)
        trk.tracker_modes = {"constellation": "fused", "wrist_tags": "off", "overhead_tags": "off"}
        trk.field = PageFilter(centre=(0.00012, 0.00005), hold_m=0.0015)
        trk.readings = None
        trk.ex = SimpleNamespace()
        trk._feed = lambda t: None
        return trk

    u1 = np.array([-0.022317, -0.017689])
    r1 = np.array([-0.023651, -0.023754])
    u2 = np.array([-0.022287, -0.010041])
    r2 = np.array([-0.023524, -0.023807])

    trk = make_tracker()
    row1 = {"fit": "constellation", "yaw_rad": -0.20545, "inliers": 5, "rms_m": 0.000206}
    assert trk._sample(17.125, u1, r1, row1, np.eye(3), True) == "held"
    assert "turned" not in row1
    assert trk.field.x[2] == pytest.approx(0.0, abs=1e-12)

    # Confirming second view applies the turn and reports turned=True.
    trk_move = make_tracker()
    trk_move.field = copy.deepcopy(trk.field)
    row2 = {"fit": "constellation", "yaw_rad": -0.20966, "inliers": 4, "rms_m": 0.00019}
    assert trk_move._sample(19.120, u2, r2, row2, np.eye(3), True) == "moved"
    assert row2.get("turned") is True
    assert trk_move.field.x[2] == pytest.approx(-0.21, abs=0.02)

    # Single-frame outlier on a still skin leaves x[2] near 0 when hover2 reads still.
    row_still = {"fit": "constellation", "yaw_rad": 0.001, "inliers": 5, "rms_m": 0.0002}
    assert trk._sample(19.0, u2, np.array([0.0001, -0.0001]), row_still, np.eye(3), True) == "added"
    assert "turned" not in row_still
    assert abs(trk.field.x[2]) < 1e-3


def _roll_about_frame_x(frame: np.ndarray, deg: float) -> np.ndarray:
    """Rigid 4x4 transform rolling `deg` about `frame`'s local x axis through its origin."""
    from scipy.spatial.transform import Rotation

    r_local = Rotation.from_euler("x", deg, degrees=True).as_matrix()
    m_local = np.eye(4, dtype=float)
    m_local[:3, :3] = r_local
    return frame @ m_local @ np.linalg.inv(frame)


def test_moving_skin_watch_uses_unwarped_setup_surface_and_does_not_veto_overhead(tmp_path, monkeypatch):
    """Moving-frame skin-tilt fitting must use the unwarped setup PageSurface rather than live WarpedSurface so a
    mid-stroke roll split across frames still trips SKIN_TILT_STEP_RAD and never installs a ~0 deg _skin_level veto
    against overhead tilt, while non-moving hovers keep ex.surface() (WarpedSurface)."""
    from concurrent.futures import Future
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, track
    from tatbot_session.constellation import (
        ConstellationReference,
        OverheadObservation,
        fit_constellation_frame,
        project_points,
    )
    from tatbot_session.curved import WarpedSurface
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.page_filter import PageFilter
    from tatbot_session.reading_log import ReadingLog

    monkeypatch.setattr(track, "_TILE", None, raising=False)
    _, _, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    base_frame = fit_constellation_frame(corners)
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = track.CameraIntrinsics(k)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = base_frame[:3, 3] + np.array([0.0, 0.0, 0.22])
    t_tcp = base_frame.copy()
    t_tcp[:3, 2] = -base_frame[:3, 2]
    t_tcp[:3, 3] = base_frame[:3, 3] + base_frame[:3, 2] * 0.002
    cal = {"tip_cam_m": (np.linalg.inv(t_bc) @ np.r_[t_tcp[:3, 3], 1.0])[:3].tolist()}
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}

    now_box = [10.0]
    ov_poses: list[tuple[float, np.ndarray]] = []
    ov_obs_box = [None]
    ex = ArmExecutor.__new__(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.run_dir = tmp_path
    ex.arm = "xarm"
    ex.tool_id = None
    ex.pen = SimpleNamespace(mode="ink")
    ex.stack = {"page": {"source": "constellation", "size_m": [0.083, 0.127], "clear_m": [0.07, 0.11],
                         "trim": {"xarm": [0.0, 0.0]}, "surface": {"mode": "fitted"},
                         "track": {"mode": "correct", "stop_m": 0.005, "stroke_s": 0.5}}}
    ex.camera = base_frame.copy()
    ex.overhead = base_frame.copy()
    ex.overhead_at = 0.0
    ex.inked_at = 0.0
    ex._hover_at = 0.0
    ex._skin_since = 0.0
    ex._skin_level = (-np.inf, 0.0)
    ex.slid = np.eye(4, dtype=float)
    ex.correction = np.eye(4, dtype=float)
    ex.surface_field = HeightField((-0.05, -0.05, 0.05, 0.05))
    ex._surface_chart = None
    ex.surface_source = None
    ex.marks = None
    ex._constellation_warp = None
    ex._constellation_ref = ref
    ex._constellation_profile = "scalp_rigid"
    ex.page_record = {"source": "constellation", "gauge": [{"touch": 0}]}
    ex._sensing = SimpleNamespace(wrist="sim")
    ex._stack_sensing = None
    ex.clock = SimpleNamespace(now=lambda: now_box[0], utc=lambda: 100.0 + now_box[0])
    ex.kin = SimpleNamespace(fk=lambda q: t_tcp.copy(), frame=lambda q, frame: t_bc.copy())
    ex.node = SimpleNamespace(
        constellation_overhead=lambda *a, **kw: ov_obs_box[0],
        event=lambda *a, **kw: None,
    )
    ex.event = lambda *a, **kw: None
    ex._constellation_overhead_poses = lambda since: [(t, p) for t, p in ov_poses if t >= since]

    submitted_surfaces: list[tuple[bool, object]] = []

    class _SyncPool:
        def submit(self, fn, job):
            submitted_surfaces.append((job.get("utc") is not None, job.get("surface")))
            fut = Future()
            fut.set_result(fn(job))
            return fut

    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.cal = cal
    trk.tip_cam = np.asarray(cal["tip_cam_m"], float)
    trk.pool = _SyncPool()
    trk.field = PageFilter()
    trk._fed = 0.0
    trk.stroke_s = 0.5
    trk.correcting = True
    trk.pending = []
    trk.ends, trk.print_held, trk.printed, trk._stroke_print = [], [], [], {}
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk.views, trk._draw_views = (), ()
    trk._pending_meta, trk._fallback_req, trk._fallback_announced = {}, None, {}
    trk._drawn_end, trk._viewing, trk.lift_reading, trk.hover_print_gap = {}, False, True, None
    trk.skin, trk.wide, trk.drawn_far = None, [], None
    trk.seed_apart = frozenset()
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.constellation = None
    trk._constellation_t0 = 0.0
    trk.set_constellation(ref, profile="scalp_rigid", t0=0.0)
    trk.readings = ReadingLog(ex, "wrist-gauge-xarm-wrist_1.json", [])
    trk._port = SimpleNamespace(turn=None)
    ex.tracker = trk

    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    ring_local = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size), np.ones(xs.size)])
    inv_t_bc = np.linalg.inv(t_bc)
    roll_state = [0.0]

    def _ring_for_roll(_frame, **_kw):
        m_roll = _roll_about_frame_x(base_frame, roll_state[0])
        pts_base = (m_roll @ base_frame @ ring_local.T)[:3].T
        return (inv_t_bc @ np.c_[pts_base, np.ones(len(pts_base))].T)[:3].T

    def _detect_rolled(_bgr, allowed_ids):
        m_roll = _roll_about_frame_x(base_frame, roll_state[0])
        out = {}
        for m, c4 in corners.items():
            if m in allowed_ids:
                moved_c4 = (m_roll @ np.c_[c4, np.ones(len(c4))].T)[:3].T
                out[m] = project_points(moved_c4, t_bc, intr)
        return out

    monkeypatch.setattr(gauge, "measure", lambda *a, **kw: object())
    monkeypatch.setattr(gauge, "ring", _ring_for_roll)
    monkeypatch.setattr(track, "_detect_constellation_markers", _detect_rolled)
    (tmp_path / "track").mkdir(exist_ok=True)

    def _step_moving(op_id: str, idx: int, t_s: float, deg: float):
        now_box[0] = t_s
        roll_state[0] = deg
        m_roll = _roll_about_frame_x(base_frame, deg)
        moved = {m: (m_roll @ np.c_[c4, np.ones(len(c4))].T)[:3].T for m, c4 in corners.items()}
        ov_obs_box[0] = OverheadObservation(moved, captured_at=t_s)
        trk._submit(f"{op_id}-draw-{idx}", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                    keep=False, op_id=op_id, at=(t_s, 100.0 + t_s))
        trk.drain(wait=True)
        return json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])

    try:
        # 1) Exact vh1 split-phase roll (0 -> 3.25 -> 8.0 -> 8.0 deg): frame 1 warps ex._constellation_warp to 3.25 deg;
        #    frame 2 must still measure cumulative 8.0 deg against unwarped setup surface (not incremental 4.75 deg)
        #    and record constellation_oop_tilt (> MOVED_RAD = 5 deg); frame 3 must still measure 8.0 deg (never ~0 deg
        #    settling_level / overhead veto!).
        r0 = _step_moving("s0002", 0, 10.0, 0.0)
        assert np.degrees(r0["skin_tilt_rad"]) == pytest.approx(0.0, abs=0.1)
        r1 = _step_moving("s0002", 1, 10.5, 3.25)
        assert np.degrees(r1["skin_tilt_rad"]) == pytest.approx(3.25, abs=0.2)
        assert ex._constellation_warp is not None and ex._constellation_warp.locked
        assert isinstance(ex.surface(), WarpedSurface)
        assert "s0002" not in trk.drawing_tilt_step
        assert trk.constellation_oop_tilt is None

        r2 = _step_moving("s0002", 2, 11.0, 8.0)
        assert np.degrees(r2["skin_tilt_rad"]) == pytest.approx(8.0, abs=0.3)
        assert trk.constellation_oop_tilt is not None
        assert np.degrees(trk.constellation_oop_tilt[1]) == pytest.approx(8.0, abs=0.3)
        assert isinstance(submitted_surfaces[-1][1], PageSurface)

        r3 = _step_moving("s0002", 3, 11.5, 8.0)
        assert np.degrees(r3["skin_tilt_rad"]) == pytest.approx(8.0, abs=0.3)
        ex._sync_skin_level("s0002")
        m_8 = _roll_about_frame_x(base_frame, 8.0)
        ov_poses[:] = [(10.8, m_8), (11.2, m_8), (11.6, m_8)]
        now_box[0] = 11.6
        seen = ex._seen_off_constellation(np.array([[-0.01, 0.0], [0.01, 0.0]]))
        assert seen is not None and "tilted" in seen

        # 1b) Under active constellation (2 * SKIN_TILT_STEP_RAD = 8.0 deg depth step gate), a 3.25 -> 12.0 deg split
        #     roll must still trip drawing_tilt_step (cumulative step 8.75 > 8.0 deg, whereas warped incremental step
        #     8.75 - 3.25 = 5.5 deg would miss).
        trk.start_stroke("s0002b")
        ex._constellation_warp = None
        trk.set_constellation(ref, profile="scalp_rigid", t0=0.0)
        trk.constellation_oop_tilt = None
        _step_moving("s0002b", 0, 15.0, 0.0)
        _step_moving("s0002b", 1, 15.5, 3.25)
        r2b = _step_moving("s0002b", 2, 16.0, 12.0)
        assert np.degrees(r2b["skin_tilt_rad"]) == pytest.approx(12.0, abs=0.4)
        assert "s0002b" in trk.drawing_tilt_step
        assert np.degrees(trk.drawing_tilt_step["s0002b"][1]) == pytest.approx(8.75, abs=0.4)

        # 2) Sub-step split (0 -> 3.8 -> 7.6 -> 7.6 deg, both steps < 4.0 deg): overhead tilt must NOT be vetoed.
        trk.start_stroke("s0003")
        ex._constellation_warp = None
        trk.set_constellation(ref, profile="scalp_rigid", t0=0.0)
        ex._skin_level = (-np.inf, 0.0)
        _step_moving("s0003", 0, 20.0, 0.0)
        _step_moving("s0003", 1, 20.5, 3.8)
        _step_moving("s0003", 2, 21.0, 7.6)
        r3_sub = _step_moving("s0003", 3, 21.5, 7.6)
        assert np.degrees(r3_sub["skin_tilt_rad"]) == pytest.approx(7.6, abs=0.3)
        ex._sync_skin_level("s0003")
        assert np.degrees(ex._skin_level[1]) > 5.0
        m_76 = _roll_about_frame_x(base_frame, 7.6)
        ov_poses[:] = [(20.8, m_76), (21.2, m_76), (21.6, m_76)]
        now_box[0] = 21.6
        seen_sub = ex._seen_off_constellation(np.array([[-0.01, 0.0], [0.01, 0.0]]))
        assert seen_sub is not None and "tilted" in seen_sub

        # 3) Non-moving hover _submit (at=None) keeps ex.surface() (WarpedSurface), while _skin_tilted uses
        #    unwarped setup_surface() so a rolled warp cannot cause _skin_tilted to install a ~0 deg level veto.
        trk._submit("s0003-hover", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                    keep=False, op_id="s0003", at=None)
        trk.drain(wait=True)
        assert submitted_surfaces[-1][0] is False
        assert isinstance(submitted_surfaces[-1][1], WarpedSurface)

        pts_rolled_base = (m_76 @ base_frame @ ring_local.T)[:3].T
        now_box[0] = 22.0
        ex._skin_tilted(pts_rolled_base)
        assert np.degrees(ex._skin_level[1]) == pytest.approx(7.6, abs=0.3)
        seen_after_hover = ex._seen_off_constellation(np.array([[-0.01, 0.0], [0.01, 0.0]]))
        assert seen_after_hover is not None and "tilted" in seen_after_hover

        # 4) Accepted constellation solve with >= TURN_MARKERS and OOP tilt > MOVED_RAD records
        #    constellation_oop_tilt and trips _take_skin_stop (catching lift/between-stroke rolls even when
        #    overhead is occluded), while <= MOVED_RAD or < TURN_MARKERS does not trip.
        trk.drawing_tilt_step.clear()
        trk.drawing_gap.clear()
        trk.constellation_oop_tilt = None
        ex._afresh = False
        roll_state[0] = 3.25
        m_325 = _roll_about_frame_x(base_frame, 3.25)
        ov_obs_box[0] = OverheadObservation(
            {m: (m_325 @ np.c_[c4, np.ones(len(c4))].T)[:3].T for m, c4 in corners.items()},
            captured_at=23.0,
        )
        now_box[0] = 23.0
        trk._submit("s0008", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                    keep=False, op_id="s0008", at=None)
        trk.drain(wait=True)
        assert trk.constellation_oop_tilt is None

        roll_state[0] = 8.0
        ov_obs_box[0] = OverheadObservation(
            {m: (m_8 @ np.c_[c4, np.ones(len(c4))].T)[:3].T for m, c4 in corners.items()},
            captured_at=24.0,
        )
        now_box[0] = 24.0
        trk._submit("s0008", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                    keep=False, op_id="s0008", at=None)
        trk.drain(wait=True)
        assert trk.constellation_oop_tilt is not None
        assert np.degrees(trk.constellation_oop_tilt[1]) == pytest.approx(8.0, abs=0.3)
        why_oop = ex._take_skin_stop(ahead="s0030")
        assert why_oop is not None and "out of plane" in why_oop
        assert trk.constellation_oop_tilt is None and ex._afresh is True
    finally:
        trk.readings.close()

