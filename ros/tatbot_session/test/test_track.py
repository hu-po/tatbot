"""track.Tracker: the pen tip on the print, read in the wrist's frames and logged into the filter (ros/README.md 4.4,
constellation tracking)."""
import json
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import state
from tatbot_session.page_filter import PageFilter
from tatbot_session.ports import Phase
from tatbot_session.track import Tracker, consistently_off
from test_session_executor import CONT, LINE, LINE2, Switch, _setup_constellation_exec, line_traj
from test_session_executor import setup as setup
from test_session_executor import watched as watched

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


def test_a_frames_stickers_are_decoded_beside_its_skin(monkeypatch):
    """_read decodes the constellation's stickers while the gauge reads the skin: here each half waits for the other,
    which only both running at once lets pass, and the row holds both readings."""
    import threading

    from tatbot_session import track

    met = threading.Barrier(2, timeout=5)

    def skin(job, gauged):
        met.wait()
        return 0.1, 0.002

    def decode(bgr, ids, full_frame_below=2, stats=None):
        assert full_frame_below == 1   # the read searches the whole frame only when it found no sticker
        met.wait()
        stats.update(decode_ms=12.5, stage="plain", crops=0, full_frame=False, full_passes=0, plain_found=1, found=1)
        return {7: np.zeros((4, 2))}

    monkeypatch.setattr(track, "_moving_skin", skin)
    monkeypatch.setattr(track, "_detect_constellation_markers", decode)
    job = {"used": np.eye(4), "curved": True, "tcp": None, "surface": np.eye(4), "move_tcp": np.eye(4), "utc": 1.0,
           "bgr": np.zeros((4, 4, 3), np.uint8), "constellation_ids": {7}, "base_from_camera": np.eye(4), "meta": {}}
    row = track._read(job)
    assert row["skin_tilt_rad"] == 0.1 and sorted(row["shown"]) == [7] and row["constellation_seen"] == [7]
    assert row["decode"] == {"decode_ms": 12.5, "stage": "plain", "crops": 0, "full_frame": False, "full_passes": 0,
                             "plain_found": 1, "found": 1}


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


def _vouching(tmp_path):
    """A tracker taking solved constellation readings into a filter seeded as a set-up's holds seed it (the arm's
    error known about the drawing), and the page events it says."""
    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    tracker.constellation, tracker.off_m, tracker.off_count, events = None, 0.0015, 2, []
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": events.append(text),
                                 _timed_moves=lambda since: [])
    for u in GAUGE:
        tracker.field.add(0.0, u, np.zeros(2), check=False, rms=0.0005, markers=5)
    return tracker, events


def _solved(tcp, off, held):
    """A constellation reading 5 markers strong of the tip `off` from `tcp`, its solve's overhead holding `held` of the
    reference's stickers (None: none recorded, a reading of the print's own markers)."""
    row = {"fit": "constellation", "tip_m": [*(np.asarray(tcp) + off), 0.011], "cam_from_print": np.eye(4).tolist(),
           "inliers": 5, "score": 1.0, "margin": 1.0, "rms_m": 0.0002, "accepted": True}
    return row if held is None else {**row, "overhead_markers": held}


def test_a_reading_the_overhead_does_not_vouch_for_is_left_out_of_the_filter(tmp_path):
    """On the silicone scalp (ros-draw run aff2, 2026-12-17) the arm hid all but one of the row of stickers from the
    overhead over a quarter of the crown, and there the wrist alone read the print up to 7 mm off; the readings
    agreed, the filter opened to a move the overhead's own view did not show, and the next stroke was planned 7 mm
    off. Two readings 5 mm off and 4 mm apart move the sheet when the overhead held two or more of the stickers; held
    by fewer, within OVERHEAD_VOUCH_S of one it vouched for, they are left out and the filter stands. Past that the
    overhead is blind and the wrist alone counts again; a reading of the print's own markers is as before."""
    off, tcp = np.array([0.0, -0.005]), [np.array([0.004 * k, 0.0]) for k in range(4)]
    tracker, _ = _vouching(tmp_path)
    assert tracker._log("s0001-hover", "s0001", np.zeros(2), np.zeros(2), 1.0, _solved(np.zeros(2), 0.0, 4)) == "added"
    assert [tracker._log(f"s0002-hover{k}", "s0002", np.zeros(2), tcp[k], 2.0 + k, _solved(tcp[k], off, 3))
            for k in range(2)] == ["held", "moved"]

    tracker, events = _vouching(tmp_path)
    assert tracker._log("s0001-hover", "s0001", np.zeros(2), np.zeros(2), 1.0, _solved(np.zeros(2), 0.0, 4)) == "added"
    x, samples = tracker.field.x.copy(), len(tracker.field.samples)
    assert [tracker._log(f"s0002-hover{k}", "s0002", np.zeros(2), tcp[k], 2.0 + k, _solved(tcp[k], off, held))
            for k, held in enumerate((1, 0, 1, 1))] == ["unvouched"] * 4
    assert np.array_equal(tracker.field.x, x) and len(tracker.field.samples) == samples
    assert events[-1].endswith("(the overhead held 1 of the stickers: left out of the filter)")

    blind = 5.0 + Tracker.OVERHEAD_VOUCH_S + 0.1   # no reading vouched for since 1.0 s: the overhead is blind
    assert tracker._log("s0003-hover", "s0003", np.zeros(2), tcp[0], blind, _solved(tcp[0], off, 1)) == "held"
    assert tracker._log("s0004-hover", "s0004", np.zeros(2), tcp[1], blind + 1.0, _solved(tcp[1], off, None)) == "moved"


def test_the_overhead_holds_only_the_references_stickers_and_a_strokes_line_counts_what_it_left_out():
    """A sticker the overhead reads that the reference does not hold (the forearm left on the table beside the head,
    2026-12-17) vouches for nothing; a stroke's line says how many of its readings the filter did not take."""
    from tatbot_session import track
    from tatbot_session.constellation import ConstellationReference, OverheadObservation, overhead_held

    ref = ConstellationReference(corners_base={m: np.zeros((4, 3)) for m in (420, 421, 423)})
    assert overhead_held(ref, None) == 0 and overhead_held(ref, OverheadObservation(corners_base={})) == 0
    assert overhead_held(ref, OverheadObservation(corners_base={423: np.zeros((4, 3)), 197: np.zeros((4, 3))})) == 1
    assert overhead_held(ref, OverheadObservation(corners_base={m: np.zeros((4, 3)) for m in (420, 421, 423)})) == 3
    reads = [track.StrokeReading(t, True, np.zeros(2), vouched=t != 1.0) for t in (0.0, 1.0, 2.0)]
    assert track._left_out(reads) == "; 1 left out of the filter, the overhead holding fewer than 2 of the stickers"
    assert track._left_out(reads[:1]) == ""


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
    """Single-pass `_moving_skin_fit` matches `curved.skin_tilt` and ring median `curved.skin_gap` while
    recovering the exact TCP-centered plane intercept with one `heights_over_extrapolated` evaluation."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, track
    from tatbot_session.ports import Phase

    rng = np.random.default_rng(42)
    xy = rng.uniform(-0.025, 0.025, size=(120, 2))
    zz = 0.002 + 0.04 * xy[:, 0] - 0.02 * xy[:, 1]
    pts = np.column_stack((xy, zz))
    field = HeightField(extent=(-0.05, -0.05, 0.05, 0.05), coeffs=np.zeros((4, 4)))
    surface = PageSurface(np.eye(4), field)
    eval_count = [0]
    orig_heights = surface.heights_over_extrapolated

    def counted_heights(p):
        eval_count[0] += 1
        return orig_heights(p)

    monkeypatch.setattr(surface, "heights_over_extrapolated", counted_heights)
    job = {"surface": surface, "used": np.eye(4), "move_tcp": np.eye(4), "base_from_camera": np.eye(4),
           "cal": {"tip_cam_m": [0.0, 0.0, 0.0]}, "tilt": None, "phase": Phase.PHASE_DRAW}
    monkeypatch.setattr(track.gauge, "ring", lambda f: pts)
    monkeypatch.setattr(track, "_carry_skin", lambda j, ring, tcp, most: pts)
    details: dict = {}
    tilt_fast, gap_fast, _ = track._moving_skin_fit(job, lambda: SimpleNamespace(), details=details)
    assert eval_count[0] == 1
    tilt_ref = curved.skin_tilt(surface, pts)
    gap_ref = curved.skin_gap(surface, pts)
    assert tilt_fast == pytest.approx(tilt_ref, abs=1e-12)
    assert details["skin_gap_ring_med_m"] == pytest.approx(gap_ref, abs=1e-12)
    assert gap_fast == pytest.approx(0.002, abs=1e-12)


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
        _is_constellation_active=lambda: False,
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
    tracker._grabs = [("s0002-draw-8", ("s0002", None), None, grab_fut)]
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
    tracker._grabs = [("s0002-draw-8", ("s0002", None), None, grab_fut)]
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


def test_constellation_dictionary_cut_to_its_ids_reads_what_the_whole_family_reads():
    """The detector cut to the constellation's ids finds, with the same corners and the family's own ids, exactly the
    allowed markers the whole 36h11 dictionary finds; stickers of other ids are not searched for."""
    import cv2
    from tatbot_session.track import _aruco_36h11_detector, _detect_constellation_markers

    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    img = np.full((240, 420, 3), 235, np.uint8)
    for k, mid in enumerate((101, 205, 330, 7, 412)):
        x0, y0 = 20 + 80 * k, 40 + 30 * (k % 2)
        img[y0:y0 + 48, x0:x0 + 48] = cv2.cvtColor(draw_marker(family, mid, 48), cv2.COLOR_GRAY2BGR)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
    allowed = {101, 205, 330}
    whole, cut = _aruco_36h11_detector(0.008), _aruco_36h11_detector(0.008, ids=allowed)
    for image in (gray, cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)):
        corners, ids, _ = whole(image)
        expected = {int(i): c for c, i in zip(corners, ids.ravel(), strict=True) if int(i) in allowed}
        corners, ids, _ = cut(image)
        got = {int(i): c for c, i in zip(corners, ids.ravel(), strict=True)}
        assert sorted(got) == sorted(expected) == [101, 205, 330]
        assert all(np.array_equal(got[i], expected[i]) for i in got)
    corners, ids, _ = _aruco_36h11_detector(0.008, ids=[330, 101, 205, 101, np.int64(205)])(gray)
    assert sorted(int(i) for i in ids.ravel()) == [101, 205, 330]
    assert _aruco_36h11_detector(0.008, ids={9999})(gray) == ((), None, ())
    assert sorted(_detect_constellation_markers(img, allowed | {9999})) == [101, 205, 330]
    assert _detect_constellation_markers(img, set()) == {}


def _sticker_frame(placed):
    """A BGR frame with 36h11 markers `(id, x0, y0, side)` on paper, slightly blurred."""
    import cv2

    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    gray = np.full((240, 480), 235, np.uint8)
    for mid, x0, y0, side in placed:
        gray[y0:y0 + side, x0:x0 + side] = draw_marker(family, mid, side)
    return cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), 0.8), cv2.COLOR_GRAY2BGR)


def _skin_frame(placed, shape=(240, 480)):
    """A grey (skin) frame with 36h11 stickers `(id, x0, y0, side, margin)`: each tag on a white margin, which the
    frame's edge clips, slightly blurred."""
    import cv2

    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    gray = np.full(shape, 120, np.uint8)
    for mid, x0, y0, side, margin in placed:
        gray[max(0, y0 - margin):y0 + side + margin, max(0, x0 - margin):x0 + side + margin] = 235
        gray[max(0, y0):y0 + side, max(0, x0):x0 + side] = draw_marker(family, mid, side)[max(0, -y0):, max(0, -x0):]
    return cv2.GaussianBlur(gray, (3, 3), 0.8)


# Tag 330 whole, its black square 9 px above the bottom edge and its white margin 2 px above it: under OpenCV 5
# the margin's quad and the tag's were grouped and dropped together by the candidates' frame-edge rule.
EDGE_STICKER = (330, 300, 240 - 9 - 48, 48, 7)


def test_inside_image_keeps_corners_3_px_inside_by_opencvs_border_rule():
    """A marker is kept when every corner lies within [3, w - 1 - 3] x [3, h - 1 - 3], OpenCV's minDistanceToBorder
    rule, and its id goes with it; with none kept the ids are None, as detectMarkers returns them."""
    from tatbot_session.track import _inside_image

    def quad(x, y):
        return np.array([[[x, y], [x + 20, y], [x + 20, y + 20], [x, y + 20]]], np.float32)

    shape = (100, 200)   # corners kept within [3, 196] x [3, 96]
    kept = (quad(3.0, 3.0), quad(196.0 - 20, 96.0 - 20))
    for corners in kept:
        assert len(_inside_image((corners,), np.array([[7]]), shape)[0]) == 1
    for corners in (quad(2.99, 50), quad(50, 2.99), quad(196.01 - 20, 50), quad(50, 96.01 - 20)):
        assert _inside_image((corners,), np.array([[7]]), shape) == ((), None)
    corners, ids = _inside_image((quad(50, 50), quad(1, 50), kept[1]), np.array([[4], [5], [6]]), shape)
    assert ids.ravel().tolist() == [4, 6] and np.array_equal(corners[1], kept[1])
    assert _inside_image((), None, shape) == ((), None)


@pytest.fixture
def opencv_only(monkeypatch):
    """Exercise the OpenCV stages even on workers that also have native AprilTag 3."""
    from tatbot_session import track

    monkeypatch.setattr(track, "_NATIVE_AT", False)


@pytest.mark.usefixtures("opencv_only")
def test_constellation_reads_a_whole_tag_whose_white_margin_reaches_the_frame_edge():
    """A tag 9 px inside the frame's bottom edge, its white margin 2 px inside it, is read by the plain passes
    beside two others (so no quad refinement runs), with its own corners; under OpenCV 5 its margin's quad grouped
    with it and the candidates' frame-edge rule dropped both."""
    import cv2
    from tatbot_session.track import _aruco_36h11_detector, _detect_constellation_markers

    frame = _skin_frame([(101, 40, 40, 48, 7), (205, 140, 60, 48, 7), EDGE_STICKER])
    stats = {}
    shown = _detect_constellation_markers(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), {101, 205, 330}, stats=stats)
    assert sorted(shown) == [101, 205, 330] and stats["stage"] == "plain"
    _, x0, y0, side, _ = EDGE_STICKER
    truth = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], float) - 0.5
    assert float(np.abs(shown[330] - truth).max()) <= 1.0
    corners, ids, _ = _aruco_36h11_detector(0.008, ids={330})(frame)
    assert ids.ravel().tolist() == [330] and float(corners[0][0][:, 1].max()) < 240 - 1 - 3


def _edge_tag(edge, gap, side=48):
    """`(x0, y0)` of a `side` px tag whose black square lies `gap` px inside the 240x480 frame's `edge`."""
    return {"top": (200, gap), "bottom": (200, 240 - gap - side), "left": (gap, 90), "right": (480 - gap - side, 90)}[edge]


@pytest.mark.parametrize("edge", ["top", "bottom", "left", "right"])
def test_constellation_drops_a_tag_with_a_corner_within_3_px_of_the_frame_edge(edge):
    """A tag whose black square lies 0-2 px inside any frame edge, which the candidates' frame-edge rule no longer
    stops, is dropped by the same rule on its accepted corners: the plain passes read none of them, and neither does
    the whole decode at 0 or 2 px. 8 px further in it reads."""
    import cv2
    from tatbot_session.track import _aruco_36h11_detector, _detect_constellation_markers

    detect = _aruco_36h11_detector(0.008, ids={330})
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    for gap in (0, 1, 2):
        frame = _skin_frame([(330, *_edge_tag(edge, gap), 48, 7)])
        assert detect(frame)[1] is None and detect(clahe.apply(frame))[1] is None
        if gap != 1:
            assert _detect_constellation_markers(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), {330}) == {}
    inside = _skin_frame([(330, *_edge_tag(edge, 10), 48, 7)])
    assert sorted(_detect_constellation_markers(cv2.cvtColor(inside, cv2.COLOR_GRAY2BGR), {330})) == [330]


@pytest.mark.parametrize("edge", ["bottom", "right"])
@pytest.mark.usefixtures("opencv_only")
def test_constellation_quad_stage_drops_a_tag_1_px_inside_the_frame_edge(edge, request):
    import cv2
    from tatbot_session.track import _detect_constellation_markers

    request.applymarker(pytest.mark.xfail(
        strict=cv2.__version__.startswith("5."),
        reason="the AprilTag2 quad stage fits a tag 1 px inside the bottom or right edge "
               "with its clipped side 3-4 px inward, so its corners pass the 3 px rule "
               "(as on main before the rule moved onto the corners)",
    ))
    frame = _skin_frame([(330, *_edge_tag(edge, 1), 48, 7)])
    assert _detect_constellation_markers(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), {330}) == {}


@pytest.fixture
def unreadable_plain(monkeypatch):
    """The plain passes find each sticker's quad but read none of its bits (a real oblique, bowed sticker): every
    decoded marker comes back as a rejected candidate, or nothing at all with `hide=True`. Records the shape of every
    image the quad refinement searches."""
    from tatbot_session import track

    real, quad_shapes, plain = track._aruco_36h11_detector, [], {"hide": False}

    def detector(min_perimeter=0.008, *, apriltag_quad=False, ids=None):
        detect = real(min_perimeter, apriltag_quad=apriltag_quad, ids=ids)
        if apriltag_quad:
            def quad(img):
                quad_shapes.append(img.shape)
                return detect(img)
            return quad

        def blind(img):
            corners, _, rejected = detect(img)
            return (), None, [] if plain["hide"] else list(rejected) + list(corners)
        return blind

    monkeypatch.setattr(track, "_NATIVE_AT", False)
    monkeypatch.setattr(track, "_aruco_36h11_detector", detector)
    return quad_shapes, plain


def test_constellation_quad_reads_crops_about_the_plain_candidates(unreadable_plain):
    """A sticker the plain passes only find as a candidate is read by the quad refinement on a crop about it, with the
    corners the whole frame's quad pass gives, and the whole frame is searched only below `full_frame_below`."""
    import cv2
    from tatbot_session import track

    quad_shapes, _ = unreadable_plain
    img = _sticker_frame([(101, 60, 80, 48), (205, 300, 60, 56)])
    shown = track._detect_constellation_markers(img, {101, 205, 330})
    assert sorted(shown) == [101, 205]
    assert quad_shapes and all(s[:2] != img.shape[:2] for s in quad_shapes)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = track._aruco_36h11_detector(apriltag_quad=True, ids={101, 205, 330})(
        cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray))
    for c, i in zip(corners, ids.ravel(), strict=True):
        assert float(np.abs(c[0] - shown[int(i)]).max()) <= 1.0

    one = _sticker_frame([(101, 60, 80, 48)])
    quad_shapes.clear()
    assert sorted(track._detect_constellation_markers(one, {101, 205}, full_frame_below=1)) == [101]
    assert all(s[:2] != one.shape[:2] for s in quad_shapes)
    quad_shapes.clear()
    assert sorted(track._detect_constellation_markers(one, {101, 205})) == [101]
    assert any(s[:2] == one.shape[:2] for s in quad_shapes)


def test_constellation_quad_crop_at_the_frame_edge_reads_in_frame_coordinates(unreadable_plain):
    """The quad refinement's crop about the edge sticker shares the frame's bottom edge, so the crop's own 3 px rule is
    the frame's there: the tag 9 px inside is read on the crop, with the corners the whole frame's quad pass gives,
    in the frame's coordinates. A crop's inner side bounds its reads as the frame's edge does: a tag 1 px inside it
    is not read, one 4 px inside it is (its corner 3 px inside)."""
    import cv2
    from tatbot_session import track

    quad_shapes, _ = unreadable_plain
    frame = _skin_frame([(101, 40, 40, 48, 7), EDGE_STICKER])
    _, x0, y0, side, _ = EDGE_STICKER
    sticker = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], np.float32) - 0.5
    other = np.array([[40, 40], [88, 40], [88, 88], [40, 88]], np.float32) - 0.5
    crops = track._quad_crops([other[None], sticker[None]], {}, frame.shape)
    assert len(crops) == 2 and crops[1][3] == frame.shape[0]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(track, "_aruco_36h11_detector", _fixed_candidates(track._aruco_36h11_detector, [other, sticker]))
        shown = track._detect_constellation_markers(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), {101, 330},
                                                    full_frame_below=2)
    assert sorted(shown) == [101, 330]
    assert quad_shapes and all(s[:2] != frame.shape[:2] for s in quad_shapes)
    corners, ids, _ = track._aruco_36h11_detector(apriltag_quad=True, ids={330})(
        cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(frame))
    assert ids.ravel().tolist() == [330] and float(np.abs(corners[0][0] - shown[330]).max()) <= 1.0
    assert 240 - 1 - 3 - 8 < float(shown[330][:, 1].max()) < 240 - 1 - 3

    quad = track._aruco_36h11_detector(apriltag_quad=True, ids={101})
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(frame)
    assert quad(np.ascontiguousarray(gray[20:110, 20:110]))[1].ravel().tolist() == [101]
    assert quad(np.ascontiguousarray(gray[20:110, 20:89]))[1] is None   # 101's right side 1 px inside the crop's
    corners, ids, _ = quad(np.ascontiguousarray(gray[20:110, 20:92]))
    assert ids.ravel().tolist() == [101] and float(corners[0][0][:, 0].max()) <= 72 - 1 - 3


def test_constellation_quad_searches_the_whole_frame_when_no_candidate_reads(unreadable_plain):
    """With no plain candidate to crop about, the quad refinement falls back to the whole frame and stops once
    `full_frame_below` unique stickers are found."""
    from tatbot_session import track

    quad_shapes, plain = unreadable_plain
    plain["hide"] = True
    img = _sticker_frame([(101, 60, 80, 48)])
    assert sorted(track._detect_constellation_markers(img, {101, 205}, full_frame_below=1)) == [101]
    assert [s[:2] for s in quad_shapes].count(img.shape[:2]) == 1


def test_constellation_quad_crops_keep_one_sticker_read_twice_and_drop_a_repeated_id(unreadable_plain, monkeypatch):
    """Two overlapping crops reading the same sticker keep it; two stickers of one id are dropped and do not suppress
    the whole-frame fallback for another unique sticker."""
    from tatbot_session import track

    quad_shapes, _ = unreadable_plain
    img = _sticker_frame([(101, 60, 80, 48)])
    q = np.array([[60, 80], [107, 80], [107, 127], [60, 127]], np.float32)
    shifted = q + [12.0, 12.0]
    assert len(track._quad_crops([q[None], shifted[None]], {}, img.shape)) == 2
    calls = []
    real_merge = track._merge_constellation_pass

    def merge(corners, ids_flat, allowed, out, dups):
        calls.append([int(i) for i in ids_flat])
        real_merge(corners, ids_flat, allowed, out, dups)

    with monkeypatch.context() as mp:
        mp.setattr(track, "_merge_constellation_pass", merge)
        mp.setattr(track, "_aruco_36h11_detector", _fixed_candidates(track._aruco_36h11_detector, [q, shifted]))
        assert sorted(track._detect_constellation_markers(img, {101, 205}, full_frame_below=1)) == [101]
    assert calls.count([101]) == 2

    twice = _sticker_frame([(101, 60, 80, 48), (101, 300, 60, 48)])
    quad_shapes.clear()
    assert track._detect_constellation_markers(twice, {101, 205}, full_frame_below=1) == {}
    assert any(s[:2] == twice.shape[:2] for s in quad_shapes)

    hidden = _sticker_frame([(101, 60, 80, 48), (101, 300, 60, 48), (205, 180, 140, 48)])
    q2 = np.array([[300, 60], [347, 60], [347, 107], [300, 107]], np.float32)
    with monkeypatch.context() as mp:
        mp.setattr(track, "_aruco_36h11_detector", _fixed_candidates(track._aruco_36h11_detector, [q, q2]))
        assert sorted(track._detect_constellation_markers(hidden, {101, 205}, full_frame_below=1)) == [205]


def test_constellation_decode_stats_say_how_far_the_search_went(unreadable_plain):
    """`stats` names the furthest stage that searched pixels, the crops and whole-frame passes searched, and the
    stickers the plain passes read: a log of the decode, whose result it leaves alone."""
    from tatbot_session import track

    quad_shapes, plain = unreadable_plain
    two = _sticker_frame([(101, 60, 80, 48), (205, 300, 60, 56)])
    stats = {}
    assert sorted(track._detect_constellation_markers(two, {101, 205, 330}, stats=stats)) == [101, 205]
    assert stats["stage"] == "quad_crop" and stats["crops"] >= 2 and not stats["full_frame"]
    assert stats["full_passes"] == 0 and stats["plain_found"] == 0 and stats["found"] == 2
    assert stats["decode_ms"] >= 0.0 and json.loads(json.dumps(stats)) == stats

    plain["hide"] = True   # no candidate to crop about: one whole-frame pass finds the one sticker and stops
    one, stats = _sticker_frame([(101, 60, 80, 48)]), {}
    quad_shapes.clear()
    assert sorted(track._detect_constellation_markers(one, {101, 205}, full_frame_below=1, stats=stats)) == [101]
    assert stats["stage"] == "quad_full" and stats["crops"] == 0 and stats["full_frame"]
    assert stats["full_passes"] == 1 == len(quad_shapes) and stats["found"] == 1

    stats = {}   # nothing to read: every whole-frame pass searched
    assert track._detect_constellation_markers(_sticker_frame([]), {101, 205}, full_frame_below=1, stats=stats) == {}
    assert stats["stage"] == "quad_full" and stats["full_passes"] == 4 and stats["found"] == 0


@pytest.mark.usefixtures("opencv_only")
def test_constellation_decode_stats_of_a_plain_read_and_of_no_ids():
    from tatbot_session import track

    stats = {}
    img = _sticker_frame([(101, 60, 80, 48), (205, 300, 60, 56)])
    assert sorted(track._detect_constellation_markers(img, {101, 205}, stats=stats)) == [101, 205]
    assert {k: v for k, v in stats.items() if k != "decode_ms"} == {
        "stage": "plain", "crops": 0, "full_frame": False, "full_passes": 0, "plain_found": 2, "found": 2}
    stats = {}
    assert track._detect_constellation_markers(img, set(), stats=stats) == {}
    assert stats["stage"] == "none" and stats["found"] == 0 and "decode_ms" in stats


def test_decode_summary_is_one_line_of_a_goals_sticker_decodes():
    """The goal's tail line: nothing without a decode, and the latency, stages and crops of those it made."""
    from tatbot_session import track

    def d(ms, stage, crops=0, passes=0):
        return {"decode_ms": ms, "stage": stage, "crops": crops, "full_frame": passes > 0, "full_passes": passes}

    assert track.decode_summary([]) is None and track.decode_stats([])["n"] == 0
    assert track.decode_summary([d(61.0, "plain")]) == (
        "wrist decode (diagnostic): N=1 p50=61.0ms p90=61.0ms max=61.0ms plain=1 crop=0 full=0/1 (0.0%) "
        "crops_p50=0 crops_max=0")
    mixed = [d(60.0, "plain"), d(100.0, "quad_crop", 12), d(120.0, "quad_crop", 14), d(480.0, "quad_full", 3, 4)]
    assert track.decode_summary(mixed) == (
        "wrist decode (diagnostic): N=4 p50=110.0ms p90=372.0ms max=480.0ms plain=1 crop=2 full=1/4 (25.0%) "
        "crops_p50=7.5 crops_max=14")
    assert track.decode_stats(mixed)["stages"] == {"plain": 1, "quad_crop": 2, "quad_full": 1}


def test_record_wrist_decode_writes_the_goals_tail_line_only_when_it_decoded(tmp_path):
    from types import SimpleNamespace

    from tatbot_session import drawrun

    events = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: events.append((kind, fields)))
    assert drawrun.record_wrist_decode(run, [SimpleNamespace(arm="xarm", wrist_decodes=[])]) is None
    assert drawrun.record_wrist_decode(run, [SimpleNamespace(arm="xarm")]) is None
    assert events == [] and not (tmp_path / "console.log").exists()
    decodes = [{"decode_ms": 90.0, "stage": "quad_crop", "crops": 5, "full_frame": False, "full_passes": 0}]
    line = drawrun.record_wrist_decode(run, [SimpleNamespace(arm="xarm", wrist_decodes=decodes)])
    assert line.startswith("wrist decode (diagnostic): N=1 p50=90.0ms") and "crop=1" in line
    assert events[0][0] == "wrist_decode" and events[0][1]["n"] == 1
    assert line in (tmp_path / "console.log").read_text(encoding="utf-8")


def test_a_logged_reading_keeps_its_decode_on_its_arm():
    from types import SimpleNamespace

    from tatbot_session import track

    ex = SimpleNamespace(wrist_decodes=[])
    track.Tracker._keep_decode(SimpleNamespace(ex=ex), {"decode": {"decode_ms": 5.0}})
    track.Tracker._keep_decode(SimpleNamespace(ex=ex), {"fit": False})   # a reading with no sticker decode
    track.Tracker._keep_decode(SimpleNamespace(ex=SimpleNamespace()), {"decode": {"decode_ms": 5.0}})
    assert ex.wrist_decodes == [{"decode_ms": 5.0}]


def _fixed_candidates(detector, candidates):
    """`detector` whose plain passes decode nothing and return exactly `candidates` as rejected."""
    def make(min_perimeter=0.008, *, apriltag_quad=False, ids=None):
        detect = detector(min_perimeter, apriltag_quad=apriltag_quad, ids=ids)
        return detect if apriltag_quad else (lambda img: ((), None, list(candidates)))
    return make


def test_quad_crops_clip_to_the_frame_and_skip_small_repeated_or_decoded_quads():
    """Crops stay inside the frame; quads under 8 px, out of frame, about a place already cropped or over a decoded
    marker give none."""
    from tatbot_session.track import _quad_crops

    q = np.array([[2, 3], [32, 3], [32, 33], [2, 33]], np.float32)
    far = q + [440, 200]
    crops = _quad_crops([q[None], (q + 2)[None], (q * 0.2)[None], far[None]], {}, (240, 480))
    assert crops[0][:2] == (0, 0) and len(crops) == 2
    assert crops[1][2:] == (480, 240)
    assert _quad_crops([q[None]], {7: q + 1}, (240, 480)) == []
    assert _quad_crops([(q - [200, 200])[None], (q + [600, 400])[None]], {}, (240, 480)) == []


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

    ex = state.bare(ArmExecutor)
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

        # 4) Once a wrist-depth HeightField (`surface_field`) is fitted on the skin, noisy rigid OOP SE(3) from
        #    constellation PnP must NOT shift the PageSurface base frame off `ex.used()` (wrist depth owns Z/tilt).
        from tatbot_motion.surface import HeightField

        ex.surface_field = HeightField((-0.05, -0.05, 0.05, 0.05), np.zeros((3, 3)))
        ex._surface_chart = None
        ex._constellation_warp = surf_rigid_oop.warp
        surf_fielded = ex.surface()
        assert isinstance(surf_fielded, WarpedSurface)
        np.testing.assert_allclose(surf_fielded.surface.base, ex.used(), atol=1e-12)
        pts_f, nrm_f = surf_fielded.lift(np.array([[0.005, 0.0]]))
        assert pts_f[0, 2] - ex.used()[2, 3] == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(nrm_f[0], ex.used()[:3, 2], atol=1e-6)
        assert ex._warp_changed_m(w_id, ex._constellation_warp, op) == pytest.approx(0.0, abs=1e-9)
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
        assert trk.skip_gauge_seed is False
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
        tr.field, tr._fed, tr.correcting = PageFilter(), 0.0, True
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
        assert row_mov.get("skin_gap_m") is not None and ("s0002", 0.) in tr_ok.drawing_gap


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
    against overhead tilt, while non-moving hovers without a constellation tracker keep ex.surface() (WarpedSurface)."""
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
    ex = state.bare(ArmExecutor)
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
    trk._camera_frame, trk._camera_turn = "wrist_1_optical", None
    ex.tracker = trk

    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    ring_local = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size), np.ones(xs.size)])
    inv_t_bc = np.linalg.inv(t_bc)
    roll_state = [0.0]

    def _ring_for_roll(_frame, **_kw):
        m_roll = _roll_about_frame_x(base_frame, roll_state[0])
        pts_base = (m_roll @ base_frame @ ring_local.T)[:3].T
        return (inv_t_bc @ np.c_[pts_base, np.ones(len(pts_base))].T)[:3].T

    def _detect_rolled(_bgr, allowed_ids, full_frame_below=2, stats=None):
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

        # 3) Non-moving constellation hover _submit (at=None) also uses unwarped setup_surface() (PageSurface,
        #    matching d46eca0be), while non-constellation hover keeps ex.surface() (WarpedSurface) and _skin_tilted
        #    uses unwarped setup_surface() so a rolled warp cannot install a ~0 deg level veto.
        trk._submit("s0003-hover", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                    keep=False, op_id="s0003", at=None)
        trk.drain(wait=True)
        assert submitted_surfaces[-1][0] is False
        assert isinstance(submitted_surfaces[-1][1], PageSurface)
        saved_constellation = trk.constellation
        trk.constellation = None
        try:
            trk._submit("s0003-hover-noconst", np.zeros(2), np.zeros((4, 4, 3), np.uint8), None, meta, np.zeros(7),
                        keep=False, op_id="s0003", at=None)
            trk.drain(wait=True)
            assert submitted_surfaces[-1][0] is False
            assert isinstance(submitted_surfaces[-1][1], WarpedSurface)
        finally:
            trk.constellation = saved_constellation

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



def _wrist_frame_1280():
    """A 1280x720 frame with two of a constellation's 36h11 stickers on it, and its depth."""
    import cv2

    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    img = np.full((720, 1280), 225, np.uint8)
    for mid, (y, x) in ((101, (200, 300)), (205, (420, 900))):
        img[y - 8:y + 72, x - 8:x + 72] = 255
        img[y:y + 64, x:x + 64] = draw_marker(family, mid, 64)
    depth = (1500 + np.arange(720 * 1280) % 7).astype(np.uint16).reshape(720, 1280)
    return {"bgr": cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "depth": depth, "meta": {}, "used": np.eye(4),
            "curved": False, "constellation_ids": {101, 205, 330}, "base_from_camera": np.eye(4), "utc": 1.0,
            "q": np.arange(6.0)}


def _frames_seen(job):
    """In a worker: what a job's frames hold when they reach it."""
    return {k: (job[k].dtype.str, job[k].shape, job[k].tobytes()) for k in ("bgr", "depth")}, list(job)


def _raises(job):
    raise ValueError("a read that fails")


def _dies(job):
    import os

    os._exit(3)


def _shm_left(prefix):
    import glob

    return glob.glob(f"/dev/shm/{prefix}*")


def _spawned(workers=1):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def _row(row):
    """A read's row without its own timings (fit_s, decode's decode_ms), as text: arrays as their lists."""
    kept = {k: v for k, v in row.items() if k != "fit_s"}
    kept["decode"] = {k: v for k, v in (row.get("decode") or {}).items() if k != "decode_ms"}
    return json.dumps(kept, sort_keys=True, default=lambda v: np.asarray(v).tolist() if hasattr(v, "__array__")
                      else repr(v))


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/shm"), reason="POSIX shared memory under /dev/shm")
def test_a_read_through_the_shared_memory_slots_is_the_read_of_the_frame_itself():
    """The spawned read pool carries a job's frames in shared memory: the worker sees the same bytes, dtype, shape and
    keys in the same order, its `_read` row (stickers, decode stats but their time) is the row of `_read` on the frame
    in process, and closing the pool leaves no segment under /dev/shm."""
    from tatbot_session import frame_slots, track

    job = _wrist_frame_1280()
    pool = frame_slots.FramePool(_spawned(), prefix="tatbot-test-same")
    try:
        frames, keys = pool.submit(_frames_seen, job).result(timeout=60)
        row = pool.submit(track._read, job).result(timeout=60)
        assert len(_shm_left(pool.prefix)) == 1 and pool.pickled == 0
    finally:
        pool.shutdown(wait=True)
    assert keys == list(job)
    assert frames == {k: (job[k].dtype.str, job[k].shape, job[k].tobytes()) for k in ("bgr", "depth")}
    direct = track._read(job)
    assert sorted(direct["shown"]) == [101, 205] and direct["decode"]["found"] == 2
    assert _row(row) == _row(direct)
    assert _shm_left(pool.prefix) == []


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/shm"), reason="POSIX shared memory under /dev/shm")
def test_a_slot_is_not_written_while_its_job_may_still_read_it(monkeypatch):
    """A slot is a job's until its future is done: with every slot taken the next job goes pickled (the frames in
    it), a finished or cancelled job's slot is the next one's, a larger frame replaces a free slot too small,
    structured dtypes and /dev/shm allocation failures fall back without corrupting frames, and closed pools do not
    inflate the pickled count."""
    from concurrent.futures import Future

    from tatbot_session import frame_slots

    class Held:   # an executor whose futures finish when the test says
        def __init__(self):
            self.calls, self.down, self.closed = [], None, False

        def submit(self, fn, *args):
            if self.closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self.calls.append((fn, args))
            future = Future()
            future.args = args
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            self.closed = True
            self.down = (wait, cancel_futures)

    held = Held()
    pool = frame_slots.FramePool(held, slots=2, prefix="tatbot-test-slots")
    frame = {"bgr": np.ones((4, 5, 3), np.uint8), "depth": np.full((4, 5), 7, np.uint16), "q": 1}
    replaced = None
    try:
        first, second, third = (pool.submit(len, frame) for _ in range(3))
        names = [first.args[1].name, second.args[1].name]
        assert len(set(names)) == 2 and first.args[2] == {"bgr": None, "depth": None, "q": 1}
        assert pool.pickled == 1 and held.calls[2] == (len, (frame,))   # no slot free: the frames pickled
        assert third.args == (frame,)
        first.set_result(0)
        fourth = pool.submit(len, frame)
        assert fourth.args[1].name == names[0] and pool.pickled == 1   # the finished job's slot, the next one's
        assert second.cancel() and pool.submit(len, frame).args[1].name == names[1]   # a cancelled one's too
        fourth.set_exception(RuntimeError("a read that failed"))
        big = {"bgr": np.ones((40, 50, 3), np.uint8)}
        replaced = pool.submit(len, big).args[1]
        assert replaced.name not in names and len(pool.made) == 2   # a free slot too small, replaced
        assert np.array_equal(frame_slots.unpack(replaced, {"bgr": None})["bgr"], big["bgr"])
        assert len(_shm_left(pool.prefix)) == 2
        assert pool.submit(len, {"bgr": None, "q": 2}).args == ({"bgr": None, "q": 2},)   # no frame: as it was
        structured = {"bgr": np.zeros((2, 2), dtype=[("r", "u1"), ("g", "u1"), ("b", "u1")])}
        assert pool.submit(len, structured).args == (structured,)   # structured dtype skipped, not collapsed to V3
        # /dev/shm allocation failure falls back to pickled without crashing
        def _enospc(*_a, **_kw):
            raise OSError("no space left on device")

        monkeypatch.setattr(frame_slots.shared_memory, "SharedMemory", _enospc)
        enospc_pool = frame_slots.FramePool(held, slots=1, prefix="tatbot-test-enospc")
        try:
            assert enospc_pool.submit(len, frame).args == (frame,) and enospc_pool.pickled == 1
        finally:
            enospc_pool.shutdown(wait=False)
    finally:
        if replaced is not None:
            opened = frame_slots._OPEN.pop(replaced.name, None)
            if opened is not None:
                opened.close()
        pool.shutdown(wait=False, cancel_futures=True)
    with pytest.raises(RuntimeError):
        pool.submit(len, frame)
    assert pool.pickled == 1   # closed pool does not inflate pickled count
    assert held.down == (False, True) and _shm_left(pool.prefix) == [] and pool.made == []


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/shm"), reason="POSIX shared memory under /dev/shm")
def test_shutdown_waits_for_an_in_flight_slot_copy_before_unmapping():
    """Concurrent `submit` and `shutdown(wait=False)` never unmap a slot while its frames are still being copied
    into shared memory (no SIGSEGV / BufferError / TypeError) and leave no /dev/shm segments behind."""
    import threading
    import time
    from concurrent.futures import Future

    from tatbot_session import frame_slots

    class Immediate:
        def __init__(self):
            self.closed = False

        def submit(self, fn, *args):
            if self.closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            future = Future()
            future.set_result(0)
            return future

        def shutdown(self, *_args, **_kwargs):
            self.closed = True

    big = {"bgr": np.ones((720, 1280, 3), np.uint8), "depth": np.ones((720, 1280), np.uint16)}
    for _ in range(12):
        pool = frame_slots.FramePool(Immediate(), slots=4, prefix="tatbot-test-race")
        stop = threading.Event()
        errors: list[BaseException] = []

        def _writer(p=pool, ev=stop, errs=errors):
            while not ev.is_set():
                try:
                    p.submit(len, big)
                except RuntimeError:
                    break
                except BaseException as exc:
                    errs.append(exc)
                    break

        t = threading.Thread(target=_writer)
        t.start()
        time.sleep(0.005)
        pool.shutdown(wait=False, cancel_futures=True)
        stop.set()
        t.join(timeout=10)
        assert not t.is_alive() and errors == [] and _shm_left(pool.prefix) == []


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/shm"), reason="POSIX shared memory under /dev/shm")
def test_the_slots_are_unlinked_after_a_read_raises_and_after_a_worker_dies():
    """A read that raises frees its slot and the pool reads on; a worker that dies breaks the pool, every job's slot
    freed with it, a submission to the broken pool frees the slot it took; and shutdown then leaves no segment."""
    from concurrent.futures.process import BrokenProcessPool

    from tatbot_session import frame_slots

    job = {"bgr": np.ones((720, 1280, 3), np.uint8), "depth": np.zeros((720, 1280), np.uint16)}
    pool = frame_slots.FramePool(_spawned(), slots=2, prefix="tatbot-test-crash")
    try:
        with pytest.raises(ValueError, match="a read that fails"):
            pool.submit(_raises, job).result(timeout=60)
        assert len(pool.free) == len(pool.made) == 1
        assert pool.submit(_frames_seen, job).result(timeout=60)[0]["bgr"][1] == (720, 1280, 3)
        with pytest.raises(BrokenProcessPool):
            pool.submit(_dies, job).result(timeout=60)
        assert len(pool.free) == len(pool.made)
        with pytest.raises(BrokenProcessPool):
            pool.submit(_frames_seen, job)
        assert len(pool.free) == len(pool.made) and len(_shm_left(pool.prefix)) == len(pool.made)
    finally:
        pool.shutdown(wait=True)
    assert _shm_left(pool.prefix) == []


class _Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    utc = now


class _Due:
    """A future due at `ready_s` on `clock` (a sim port's reading): its value computed when submitted."""

    def __init__(self, clock, ready_s, value):
        self.clock, self.ready_s, self.value, self.cancelled = clock, ready_s, value, False

    def done(self):
        return self.clock.now() >= self.ready_s - 1e-9

    def result(self, timeout=None):
        return self.value

    def cancel(self):
        self.cancelled = True
        return False


class _Delayed:
    def __init__(self, clock, delay_s):
        self.clock, self.delay_s, self.submitted = clock, delay_s, []

    def submit(self, fn, *args):
        self.submitted.append((self.clock.now(), getattr(fn, "__name__", "")))
        return _Due(self.clock, self.clock.now() + self.delay_s, fn(*args))

    def shutdown(self, wait=True):
        return None


def _depth_tracker(tmp_path, monkeypatch, gap_m, *, depth_s=0.1, read_s=0.3):
    """A drawing tracker with stroke_s 0.5 whose full read takes read_s and whose depth-only read takes depth_s."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    clock, events = _Clock(), []
    monkeypatch.setattr(track, "_watch_skin_job", lambda job: (0.0, gap_m))
    monkeypatch.setattr(gauge, "pen_confirmed", lambda ex: True)
    ex = SimpleNamespace(clock=clock, run_dir=tmp_path, used=lambda: np.eye(4), surface=lambda: object(),
                         setup_surface=lambda: object(), skin_tilt=lambda: None,
                         kin=SimpleNamespace(fk=lambda q: np.eye(4)),
                         event=lambda kind, text, op_id="": events.append((kind, text)))
    ex._writes = _Delayed(clock, 0.0)
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.cal, tracker.stroke_s = ex, {}, 0.5
    tracker._grabber, tracker.pool = _Delayed(clock, 0.0), _Delayed(clock, read_s)
    tracker._depth_reader = _Delayed(clock, depth_s)
    tracker._grabs, tracker.pending, tracker._grabbed, tracker._count = [], [], -np.inf, iter(range(1, 99))
    tracker.drawing_gap, tracker._fallback_req = {}, None
    payload = (np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint16), {}, np.zeros(7), (0.0, 0.0), None, [])
    monkeypatch.setattr(tracker, "_grab_moving", lambda: (*payload[:4], (clock.now(), 0.0), *payload[5:]))
    monkeypatch.setattr(tracker, "_camera", lambda q: np.eye(4))
    monkeypatch.setattr(tracker, "_take", lambda wait=False: tracker._grabs.clear())   # full reads never finish
    monkeypatch.setattr(tracker, "drain", lambda wait=False, best=False, max_items=None: None)
    return tracker, clock, events


def _draw_ticks(tracker, clock, until_s, op_id="s0030", dt=0.02):
    op = {"id": op_id, "points_m": [[0.0, 0.0], [0.01, 0.0]]}
    while clock.t <= until_s + 1e-9:
        tracker.while_drawing(op, 0.0)
        clock.t = round(clock.t + dt, 6)


def test_depth_hold_reads_the_print_between_stroke_reads(tmp_path, monkeypatch):
    tracker, clock, events = _depth_tracker(tmp_path, monkeypatch, 0.)
    tracker.ex.depth_holding = True
    _draw_ticks(tracker, clock, 0.)
    first = tracker._grabbed
    _draw_ticks(tracker, clock, 0.12)
    assert first < tracker._grabbed <= 0.12  # take a second exposure before the first fit is due
    assert tracker._depth_reader.submitted  # the skin-gap watch still gets the camera

    last = tracker._grabbed
    tracker.ex.depth_holding = False
    _draw_ticks(tracker, clock, last + 0.3)
    assert tracker._grabbed == last
    assert not events


def test_depth_only_skin_gap_reaches_the_stops_before_the_full_read(tmp_path, monkeypatch):
    """A skin risen under the pen is read without decoding stickers within DEPTH_EVERY_S plus its read, long before the full
    read's 0.30 s (sim2 Phase A descent lifts stopped past the lift's end, 2026-12-05). Its gap reaches
    _take_gap_stop, on its own clock: the full read's frames are grabbed at the stroke_s they were before."""
    tracker, clock, events = _depth_tracker(tmp_path, monkeypatch, 0.004)
    _draw_ticks(tracker, clock, 0.12)
    assert tracker.take_depth_gaps() == ("s0030", [0.004], 0.0)   # the frame at 0.0 read by 0.10, the full read's still out
    _draw_ticks(tracker, clock, 0.98)
    every = np.arange(0.0, 0.95, Tracker.DEPTH_EVERY_S)   # a read no slower than its clock: one each DEPTH_EVERY_S
    assert [t for t, _ in tracker._depth_reader.submitted] == pytest.approx(every)
    assert tracker.take_depth_gaps() == ("s0030", [0.004] * (len(every) - 2), 0.0) and not events   # the last still out at 0.98
    grabs = [round(t, 6) for t, _ in tracker._grabber.submitted]
    assert grabs == pytest.approx(every)   # the full reads at 0 and 0.5 share their exposures
    rows = [json.loads(line) for line in (tmp_path / "depth_gap.jsonl").read_text().splitlines()]
    assert {r["skin_gap_m"] for r in rows} == {0.004} and rows[0]["t"] == 0.0 and rows[0]["read_t"] == 0.1


def test_depth_only_read_drops_with_the_stop_and_never_ends_the_full_reads(tmp_path, monkeypatch):
    """A depth frame in flight at a stop is dropped unread (drop_unread): it was taken on the page before the stop. A
    failing depth read is said once and ends the depth-only reads, never the stroke's full-read frames."""
    from tatbot_session import track

    tracker, clock, events = _depth_tracker(tmp_path, monkeypatch, 0.004)
    tracker._depth_reader.delay_s = 10.0
    _draw_ticks(tracker, clock, 0.04)
    assert tracker._depth_read is not None and tracker.take_depth_gaps() is None
    reading = tracker._depth_read[-1]
    tracker.drop_unread()
    assert tracker._depth_read is None and tracker._depth_grab is None and reading.cancelled
    clock.t = 20.0
    _draw_ticks(tracker, clock, 20.04)
    assert tracker.take_depth_gaps() is None   # the dropped one never lands; a fresh one is out

    tracker, clock, events = _depth_tracker(tmp_path, monkeypatch, 0.004)
    monkeypatch.setattr(track, "_watch_skin_job", lambda job: (_ for _ in ()).throw(RuntimeError("no depth")))
    _draw_ticks(tracker, clock, 0.6)
    assert [text for _, text in events] == ["track s0030: depth-only skin read failed: no depth; the full reads "
                                            "alone read the skin from here"]
    grabs = [round(t, 6) for t, _ in tracker._grabber.submitted]
    assert tracker._depth_reader is None and grabs == [0.0, 0.5]   # the full read's frames go on


def test_depth_only_reads_off_for_a_port_without_a_depth_reader():
    """A port that offers no depth reader (a stencil watch's fakes) reads none; the rig's is its own thread."""
    from types import SimpleNamespace

    assert Tracker._open_depth_reader(SimpleNamespace(grabber=lambda: None)) == (None, True)
    rig, owns = Tracker._open_depth_reader(None)
    assert owns is True
    try:
        assert rig.submit(lambda: 7).result() == 7
    finally:
        rig.shutdown(wait=True)


def test_record_wrist_depth_writes_the_goals_tail_line_only_when_it_read(tmp_path):
    """A goal's depth-only skin reads are one diagnostic console line: how long a frame took to its gap, which a rig
    run reads against the sim's billed drive.DEPTH_READ_S, and the largest gap read."""
    from types import SimpleNamespace

    from tatbot_session import drawrun, track

    events = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: events.append((kind, fields)))
    assert drawrun.record_wrist_depth(run, [SimpleNamespace(arm="xarm", wrist_depth_reads=[])]) is None
    assert drawrun.record_wrist_depth(run, [SimpleNamespace(arm="xarm")]) is None
    assert events == [] and not (tmp_path / "console.log").exists()
    reads = [{"read_s": 0.07, "gap_m": 0.0004}, {"read_s": 0.12, "gap_m": None}, {"read_s": 0.09, "gap_m": -0.0002}]
    line = drawrun.record_wrist_depth(run, [SimpleNamespace(arm="xarm", wrist_depth_reads=reads)])
    assert line == ("wrist depth reads (diagnostic): N=3 capture-to-gap p50=90ms p90=114ms max=120ms; no gap 1; "
                    "gap max +0.4 mm")
    assert events[0][0] == "wrist_depth" and events[0][1]["n"] == 3
    assert line in (tmp_path / "console.log").read_text(encoding="utf-8")
    assert track.depth_summary([{"read_s": 0.1, "gap_m": None}]).endswith("no gap 1; no gap read")


def test_a_depth_only_read_keeps_its_latency_on_its_arm(tmp_path, monkeypatch):
    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, 0.003, depth_s=0.15)
    tracker.ex.wrist_depth_reads = []
    _draw_ticks(tracker, clock, 0.2)
    assert tracker.ex.wrist_depth_reads == [{"read_s": pytest.approx(0.16), "gap_m": 0.003}]   # due at 0.15: 0.16


@pytest.mark.parametrize("boundary", ["after_lift", "log_ready", "finish", "new stroke", "retry", "ride change"])
@pytest.mark.parametrize("stage", ["grab", "fit"])
def test_supplemental_read_belongs_to_one_attempt_and_ride(tmp_path, monkeypatch, boundary, stage):
    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, 0.0028)
    ex = tracker.ex
    ex.wrist_depth_reads = []
    ex._ride = ("s0002", 0.0014)
    tracker.lift_reading = False
    tracker._grabber.delay_s = 1.0 if stage == "grab" else 0.0
    _draw_ticks(tracker, clock, 0, op_id="s0002")
    assert (tracker._depth_grab if stage == "grab" else tracker._depth_read) is not None
    next_id = "s0002" if boundary in ("retry", "ride change") else "s0003"
    if boundary == "after_lift":
        tracker.after_lift({"id": "s0002"})
    elif boundary in ("log_ready", "finish"):
        getattr(tracker, boundary)()
    elif boundary != "ride change":
        tracker.start_stroke(next_id)
    ex._ride = (next_id, 0.0005)
    clock.t = 8.0
    _draw_ticks(tracker, clock, 8.0, op_id=next_id)
    assert not ex.wrist_depth_reads and tracker.take_depth_gaps() is None
    if stage == "grab":
        assert tracker._depth_reader.submitted == []


def test_delayed_grab_keeps_its_setup_and_uses_the_sampled_joints(tmp_path, monkeypatch):
    from tatbot_session import track

    t, clock, _ = _depth_tracker(tmp_path, monkeypatch, .004)
    first_surface, first_tilt = object(), [.01, .02]
    t.ex.setup_surface = lambda: first_surface
    t.ex.skin_tilt = lambda: first_tilt
    pose = np.eye(4)
    pose[0, 3] = .17
    t.ex.used = lambda: pose.copy()
    t._grabbed, t._grabber.delay_s = 0., .08   # only the supplemental grab is due
    joints = np.arange(7)
    monkeypatch.setattr(t, "_grab_moving", lambda: (None, None, {}, joints, (.05, 0.)))
    monkeypatch.setattr(t, "_camera", lambda q: q.copy())
    jobs = []
    monkeypatch.setattr(track, "_watch_skin_job", lambda job: jobs.append(job) or (0., .004))
    _draw_ticks(t, clock, 0.)
    t.ex.setup_surface, t.ex.skin_tilt = object, lambda: [.3, .4]
    pose[0, 3] = .24
    clock.t = .08
    _draw_ticks(t, clock, .08)
    job, = jobs
    assert job["surface"] is first_surface and job["tilt"] == first_tilt and job["used"][0, 3] == .17
    np.testing.assert_array_equal(job["base_from_camera"], joints)
    assert t._depth_read[1] == .05


def test_supplemental_capture_requires_a_fitted_setup_surface(tmp_path, monkeypatch):
    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, 0.004)
    tracker.ex.setup_surface = lambda: None
    _draw_ticks(tracker, clock, 0.18)
    assert len(tracker._grabber.submitted) == 1  # only the due full frame
    assert not tracker._depth_reader.submitted


def test_supplemental_and_full_reads_due_together_get_the_first_fresh_exposure(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, 0.004)
    entered, release = Event(), Event()
    frames = []
    capture = tracker._grab_moving

    def grab():
        frames.append(len(frames) + 1)
        entered.set()
        assert release.wait(2)
        return (frames[-1], *capture()[1:])

    monkeypatch.setattr(tracker, "_grab_moving", grab)
    with ThreadPoolExecutor(1) as tracker._grabber:
        try:
            _draw_ticks(tracker, clock, 0)
            assert entered.wait(2)
            full = tracker._grabs[0][-1]
        finally:
            release.set()
        assert full.result(timeout=2)[0] == 1


def test_supplemental_direct_hover_and_moving_grab_keep_exposures_together():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    from types import SimpleNamespace

    from tatbot_session import inspect as ins
    from test_session_inspect import _fake_wrist_pipe

    tracker = Tracker.__new__(Tracker)
    cam = tracker.cam = ins.WristCamera.__new__(ins.WristCamera)
    cam.pipe, cam.lock, cam.align = _fake_wrist_pipe(), Lock(), None
    cam.pipe.poll_for_frames = lambda: False
    cam.depth, cam.depth_scale, cam.depth_metadata = True, 1e-4, {}
    published, release = Event(), Event()

    def publish(color, depth, stamp):
        if color[0, 0, 0] == 1:
            published.set()
            assert release.wait(2)

    cam.tap = SimpleNamespace(put=publish)
    tracker.ex = SimpleNamespace(io=SimpleNamespace(q=np.zeros(7)), clock=SimpleNamespace(now=lambda: 1, utc=lambda: 2))
    rows = []
    tracker._submit = lambda name, end, bgr, depth, meta, q, **kw: rows.append(
        (bgr[0, 0, 0], depth[0, 0], kw["capture"][-1]["color_frame_number"]))
    with ThreadPoolExecutor(2) as pool:
        hover = pool.submit(tracker._grab, "hover", "s0002", np.zeros(2))
        try:
            assert published.wait(2)
            moving = pool.submit(tracker._grab_moving).result(timeout=2)
        finally:
            release.set()
        hover.result(timeout=2)
    assert rows == [(1, 1001, 1)]
    assert (moving[0][0, 0, 0], moving[1][0, 0], moving[-1][0]["depth_frame_number"]) == (2, 1002, 2)


def test_supplemental_capture_is_joined_after_full_reader_error(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, 0.004)
    tracker._grabbed = 0.0  # only the depth capture is due
    entered, release, finished, joining = Event(), Event(), Event(), Event()
    captured = tracker._grab_moving
    closed = []

    class Grabber(ThreadPoolExecutor):
        def shutdown(self, wait=True):
            joining.set()
            super().shutdown(wait=wait)

    def grab():
        entered.set()
        assert release.wait(3)
        finished.set()
        return captured()

    tracker.cam = SimpleNamespace(close=lambda: closed.append(finished.is_set()))
    monkeypatch.setattr(tracker, "_grab_moving", grab)
    with Grabber(1) as pool, ThreadPoolExecutor(1) as shutdown:
        tracker._grabber = pool
        try:
            _draw_ticks(tracker, clock, 0)
            assert entered.wait(2)
            tracker.drain = lambda **kw: (_ for _ in ()).throw(ValueError("full read"))
            _draw_ticks(tracker, clock, 0.02)
            tracker.drop_unread()
            tracker.drain = lambda **kw: None
            closing = shutdown.submit(tracker.close)
            assert joining.wait(1) and not closed
        finally:
            release.set()
        closing.result(timeout=2)
    assert closed == [True]


def test_supplemental_read_survives_diagnostic_io_errors(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tatbot_session.executor import ArmExecutor

    tracker, clock, _ = _depth_tracker(tmp_path / "absent", monkeypatch, 0.004)
    arm = state.bare(ArmExecutor)
    arm.stack, arm.tracker = {"page": {}}, tracker
    tracker.ex.wrist_depth_reads = []
    with ThreadPoolExecutor(1) as tracker.ex._writes:
        _draw_ticks(tracker, clock, 0.1)
        assert "4.0 mm over" in (arm._take_gap_stop() or "")
        _draw_ticks(tracker, clock, 0.2)
        assert "4.0 mm over" in (arm._take_gap_stop() or "")
    assert [r["gap_m"] for r in tracker.ex.wrist_depth_reads] == [0.004, 0.004]


def test_supplemental_camera_config_resolves_once_while_fk_uses_each_sample(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tatbot_session import curved
    from tatbot_session import inspect as ins

    calls = []
    for obj, name in [(ins, "session_role"), (ins, "camera_frame"), (curved, "load_turn")]:
        original = getattr(obj, name)

        def count(*args, _name=name, _fn=original, **kwargs):
            calls.append(_name)
            return _fn(*args, **kwargs)
        monkeypatch.setattr(obj, name, count)

    q_seen = []
    ex = SimpleNamespace(arm="xarm", run_dir=tmp_path, stack={"page": {}}, _curved=lambda: True, overhead_at=0.0,
                         kin=SimpleNamespace(frame=lambda q, frame: q_seen.append(q.copy()) or np.eye(4)))
    t = Tracker(ex, None, None, {"tip_cam_m": [0., 0., .1]}, {"mode": "correct", "stroke_s": .5})
    try:
        assert calls.count("camera_frame") == calls.count("load_turn") == calls.count("session_role") == 1
        startup = list(calls)
        t._depth_owner = ("s0002", None)
        t.ex.kin.fk = lambda q: np.eye(4)
        jobs = []
        monkeypatch.setattr(t._depth_reader, "submit", lambda fn, job: jobs.append(job) or Future())
        for i in range(4):
            frame = Future()
            frame.set_result((None, None, {}, np.full(7, i), (i * .1, 0.0)))
            t._depth_grab = ({}, frame)
            t._depth_submit()
        assert len(jobs) == 4 and t._depth_read[1] == pytest.approx(.3)
        assert calls == startup and [q[0] for q in q_seen] == list(range(4))
    finally:
        t._grabber.shutdown()
        t._depth_reader.shutdown()


@pytest.mark.parametrize("next_op", [CONT, LINE2], ids=["pen-down-join", "lifted-end"])
@pytest.mark.parametrize("gap,stops", [(0.0028, False), (0.0041, True), (-0.006, True)])
def test_ready_supplemental_gap_is_judged_before_leaving_the_ride(watched, setup, monkeypatch, next_op, gap, stops):
    ex, _ = watched
    t = ex.tracker
    ex._ride = (LINE["id"], 0.0014)
    t.lift_reading = False
    t.start_stroke(LINE["id"])
    future = Future()
    future.set_result((0.0, gap))
    t._depth_read = (LINE["id"], ex.clock.now() - 0.16, future)
    reasons = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reasons.append((why, op_id)))
    ex._track_lift({"ops": [LINE, next_op]}, LINE, setup.ledger)
    assert bool(reasons) == stops
    if stops:
        assert reasons[0][1] == LINE["id"] and ex._afresh
    assert t._depth_read is None
    assert ex._take_gap_stop() is None


@pytest.mark.parametrize("overhead", [True, False], ids=["aligned-markers", "missing-overhead"])
def test_supplemental_gap_requires_a_new_constellation_setup(setup, monkeypatch, tmp_path, overhead):
    from copy import deepcopy

    setup.ex.stack = deepcopy(setup.ex.stack)
    ex, program, corners = _setup_constellation_exec(setup)
    op = program["ops"][0]
    ex.run_dir = tmp_path
    t = ex.tracker = Tracker(ex, None, None, {"tip_cam_m": [0., 0., 0.1]}, {"mode": "correct"})
    t.start_stroke(op["id"])
    future = Future()
    future.set_result((0.0, 0.005))
    t._depth_read = (op["id"], ex.clock.now() - 0.16, future)
    ex.machine = Switch()
    ex.machine.set(True)
    ex._read_under(op, SimpleNamespace(t=[0.], arc_m=[0.]), 0, {"moved": 0.}, read=lambda *_: t._depth_gap_read())
    assert not ex.machine.on and ex._stop_why
    ex._patches = {"old": object()}
    ex.page_record["touches"] = ["old"]
    calls = []
    monkeypatch.setattr(ex, "_retract_for_setup", lambda *_: calls.append("retract and wait"))
    monkeypatch.setattr(ex, "_stop_tracking", lambda: setattr(ex, "tracker", None))
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **kw: corners if overhead else {})
    previous = ex._constellation_ref
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: False)
    monkeypatch.setattr(ex, "clear_view", lambda *_: None)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    monkeypatch.setattr(ex, "_start_tracking", lambda *_: calls.append("new tracker"))
    if overhead:
        ex._leave_stopped(program, op, 0., False, setup.ledger)
        assert calls == ["retract and wait", "new tracker"]
        assert ex._constellation_ref is not previous
        assert not ex._patches and not ex.page_record["touches"]
    else:
        with pytest.raises(RuntimeError, match="no overhead constellation stickers"):
            ex._leave_stopped(program, op, 0., False, setup.ledger)
        assert calls == ["retract and wait"]


@pytest.mark.parametrize("ready", [False, True])
def test_supplemental_work_at_the_first_lift_tick(watched, setup, monkeypatch, ready):
    ex, _ = watched
    t = ex.tracker
    traj = line_traj(LINE)
    traj.phase[-1] = Phase.PHASE_LIFT
    monkeypatch.setattr(ex, "preplan", lambda *_: None)
    tick = ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)
    future = Future()
    if ready:
        future.set_result((0., .005))
    t._depth_read = (LINE["id"], ex.clock.now() - .16, future)
    tick(len(traj.phase) - 1)
    assert t.depth_pending != ready
    assert bool(ex._stop_why) == ready
    assert not future.cancelled()
    ex.clock.sleep(.16)
    tick(len(traj.phase) - 1)
    assert not t.depth_pending and future.cancelled() != ready


@pytest.mark.parametrize("ready_after,observed_at,stops", [(.12, .12, True), (.15, .15, True),
                                                          (.16, .15, False), (.16, .18, False),
                                                          (.149, .16, True)])
def test_first_lift_polls_the_outgoing_fit_through_its_deadline(watched, setup, monkeypatch,
                                                                ready_after, observed_at, stops):
    ex, _ = watched
    traj = line_traj(LINE)
    traj.phase[-1] = Phase.PHASE_LIFT
    monkeypatch.setattr(ex, "preplan", lambda *_: None)
    tick = ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)
    start = ex.clock.now()

    class Fit(_Due):
        def result(self, timeout=None):
            assert self.done(), "the motion poll blocked on an unfinished fit"
            return super().result(timeout)

    fit = Fit(ex.clock, start + ready_after, (0., .005))
    ex.tracker._depth_read = (LINE["id"], start - .01, fit)
    lift = len(traj.phase) - 1
    for elapsed in (0., .04, .08):
        ex.clock.t = start + elapsed
        tick(lift)
        assert ex.clock.now() == start + elapsed
        assert ex.tracker.depth_pending and ex._stop_why is None
    ex.clock.t = start + observed_at
    tick(lift)
    assert not ex.tracker.depth_pending
    assert bool(ex._stop_why) == stops
    if stops:
        assert "5.0 mm over" in ex._stop_why and ex._afresh
    ex.clock.t = start + 1.
    tick(lift)
    assert ex._finish_depth_stop() is None


@pytest.mark.parametrize("completes,stops", [(.149, True), (.151, False)])
def test_lift_observes_worker_completion_between_motion_polls(watched, completes, stops):
    ex, _ = watched
    t = ex.tracker
    t.start_stroke(LINE["id"])
    future = Future()
    assert future.set_running_or_notify_cancel()
    start = ex.clock.now()
    t._depth_read = (LINE["id"], start, future)
    traj = SimpleNamespace(phase=[Phase.PHASE_LIFT])
    ex._read_stroke_phase(LINE, traj, 0, {}, None, -1)
    ex.clock.t = start + completes
    future.set_result((0., .005))
    ex.clock.t = start + .16
    ex._read_stroke_phase(LINE, traj, 0, {}, None, -1)
    assert not t.depth_pending and bool(ex._stop_why) == stops


@pytest.mark.parametrize("boundary", ["ride", "equal new ride", "next stroke", "same stroke retry", "interrupted", "stop reason"])
def test_lift_wait_retires_at_owner_and_stop_boundaries(watched, boundary):
    ex, _ = watched
    t = ex.tracker
    ex._ride = (LINE["id"], .001)
    t.start_stroke(LINE["id"])
    fit = Future()
    assert fit.set_running_or_notify_cancel()
    t._depth_read = (LINE["id"], ex.clock.now(), fit)
    traj, state = SimpleNamespace(phase=[Phase.PHASE_LIFT]), {}
    ex._read_stroke_phase(LINE, traj, 0, state, None, -1)
    assert t.depth_pending and ex._stop_why is None
    if boundary == "ride":
        ex._ride = (CONT["id"], .002)
    elif boundary == "equal new ride":
        retired = ex._ride
        ex._ride = (retired[0], retired[1])
        assert ex._ride == retired and ex._ride is not retired
    elif boundary == "interrupted":
        assert ex._finish_depth_stop() is None
    elif boundary == "stop reason":
        ex._stop_why = "earlier stop"
    else:
        t.start_stroke(CONT["id"] if boundary == "next stroke" else LINE["id"])
    fit.set_result((0., .009))
    ex._read_stroke_phase(LINE, traj, 0, state, None, -1)
    assert not t.depth_pending
    assert ex._stop_why == ("earlier stop" if boundary == "stop reason" else None)
    assert t.take_depth_gaps() is None


def test_known_gap_stops_at_lift_while_another_fit_is_out(watched):
    ex, _ = watched
    t = ex.tracker
    t.start_stroke(LINE["id"])
    t._depth_read = (LINE["id"], ex.clock.now(), Future())
    # The full reader published this breach before the first lift tick.
    t._say({"moving": True, "skin_gap_m": .009}, "", LINE["id"], ex.clock.now())
    ex.machine = Switch()
    ex.machine.set(True)
    ex._read_stroke_phase(LINE, SimpleNamespace(phase=[Phase.PHASE_LIFT]), 0, {}, None, -1)
    assert "9.0 mm over" in ex._stop_why and not ex.machine.on and ex._afresh


@pytest.mark.parametrize("lane", ["full", "late full", "supplemental"])
@pytest.mark.parametrize("gap,stops", [(.0028, False), (.0041, True), (-.006, True)])
def test_pen_down_continuation_uses_the_chain_ride_for_both_reads(watched, monkeypatch, lane, gap, stops):
    from tatbot_session import track

    ex, _ = watched
    t = ex.tracker
    ex._ride = (LINE["id"], .0014)
    monkeypatch.setattr(ex, "_rides_measured", lambda: True)
    monkeypatch.setattr(ex, "_joins", lambda op, arc: op["continues"])
    ex._ride_over({"ops": [LINE, CONT]}, 1, 0.)
    assert ex._ride == (LINE["id"], .0014)
    t.start_stroke(CONT["id"])
    if lane == "supplemental":
        fit = Future()
        fit.set_result((0., gap))
        t._depth_read = (CONT["id"], ex.clock.now(), fit)
        t.finish_depth()
    else:
        t._grabber.shutdown()
        t._grabber = _Delayed(ex.clock, 0.)
        t.pool = _Delayed(ex.clock, .3)
        monkeypatch.setattr(t, "_grab_moving", lambda: (None, None, {}, ex.io.seed(), (10., 10.), None))
        monkeypatch.setattr(t, "_camera", lambda q: np.eye(4))
        monkeypatch.setattr(track, "_gauged", lambda job: lambda: None)
        monkeypatch.setattr(track, "_attach_constellation", lambda *args: None)
        monkeypatch.setattr(track, "_moving_skin_fit", lambda *args, **kwargs: (None, gap, None))
        monkeypatch.setattr(ex, "setup_surface", lambda: object())
        monkeypatch.setattr(t, "tcp_on_print", lambda *args: np.zeros(2))
        t._grabbed = -np.inf
        t._queue_full_grab(CONT, 0., None)
        t._take()
        if lane == "late full":
            # A retry of the same op has measured a new ride before the old fit returns.
            ex._ride = (CONT["id"], .004)
            t.start_stroke(CONT["id"])
        ex.clock.sleep(.3)
        t.drain()
    why = ex._take_gap_stop()
    assert bool(why) == stops
    if stops:
        assert CONT["id"] in why and ex._afresh
        if gap > 0:
            assert "net of +1.4 mm ride" in why
        else:
            assert "6.0 mm under" in why


def test_full_grab_crossing_rides_cannot_credit_either_lift(tmp_path, monkeypatch):
    t, clock, _ = _depth_tracker(tmp_path, monkeypatch, .004)
    t.ex._ride = ("head", .003)
    t._grabber.delay_s = .05
    t._queue_full_grab(CONT, 0., None)
    t.ex._ride = ("retry", .005)
    clock.t = .05
    submitted = []
    monkeypatch.setattr(t, "_submit", lambda *args, **kwargs: submitted.append(kwargs))
    Tracker._take(t)
    assert len(submitted) == 1 and submitted[0]["ride_m"] == 0.


@pytest.mark.parametrize("stage", ["shared grab", "depth grab", "depth fit"])
def test_supplemental_drop_counts_each_outstanding_frame_once(tmp_path, monkeypatch, stage):
    tracker, clock, events = _depth_tracker(tmp_path, monkeypatch, .004)
    tracker._grabbed = -np.inf if stage == "shared grab" else clock.now()
    tracker._grabber.delay_s = 0.0 if stage == "depth fit" else 1.0
    _draw_ticks(tracker, clock, 0.0)
    work = tracker._depth_read if stage == "depth fit" else tracker._depth_grab
    assert tracker.drop_unread() == 1
    assert work[-1].cancelled and "1 frame(s)" in events[-1][1]
    assert tracker.drop_unread() == 0


@pytest.mark.parametrize("stamp,expected", [
    ({"exposure_start_ns": 999_999_999, "received_monotonic_s": 1.01}, 2),
    ({"exposure_start_ns": 1_000_000_000}, 1),
    ({"received_monotonic_s": .99}, 2),
    ({"received_monotonic_s": 1.01}, 1),
])
def test_full_read_shares_an_inflight_depth_capture_only_if_fresh(tmp_path, monkeypatch, stamp, expected):
    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, .004)
    tracker._grabbed = .5
    tracker._depth_owner = ("s0030", None)
    pending = _Due(clock, 1.1, (1, None, None, None, (1.01, 1.01), None, [stamp]))
    tracker._depth_grab = ({}, pending)
    clock.t = 1.
    monkeypatch.setattr(tracker, "_grab_moving", lambda: (2,))
    op = {"id": "s0030", "points_m": [[0., 0.], [.01, 0.]]}
    assert tracker._queue_full_grab(op, 0., None).result()[0] == expected


def test_supplemental_gap_is_published_while_diagnostic_writer_is_blocked(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    from tatbot_session import track

    tracker, clock, _ = _depth_tracker(tmp_path, monkeypatch, .004)
    entered, release, writer_ids = Event(), Event(), []
    poll = get_ident()

    def write(path, row):
        writer_ids.append(get_ident())
        entered.set()
        assert release.wait(2)

    monkeypatch.setattr(track, "_write_depth_gap", write)
    with ThreadPoolExecutor(1) as tracker.ex._writes:
        try:
            _draw_ticks(tracker, clock, .1)
            assert entered.wait(2)
            assert tracker.take_depth_gaps()[1] == [.004]
            _draw_ticks(tracker, clock, .2)
            assert tracker.take_depth_gaps()[1] == [.004]
        finally:
            release.set()
    assert len(writer_ids) == 2 and poll not in writer_ids


def test_after_lift_advances_wrist_led_on_constellation_with_accepted_reads():
    """Accepted wrist readings during a constellation stroke advance _wrist_led so stale arm-occluded overhead poses
    captured while drawing do not trigger a false move retract before the next stroke."""
    from types import SimpleNamespace

    from tatbot_session import track

    events = []
    ex = SimpleNamespace(
        _is_constellation_active=lambda: True,
        _wrist_led=-np.inf,
        clock=SimpleNamespace(now=lambda: 42.5),
        SKIN_TILT_RAD=0.35,
        event=lambda kind, text, op_id="": events.append(text),
    )
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk._fallback_req = None
    trk._grabber = None
    trk._depth_grab = None
    trk._depth_owner = None
    trk._take = lambda **kw: None
    trk.drain = lambda **kw: None
    trk.drawing_tilt = {}
    trk._tilt_prev = {}
    trk.lift_reading = False
    trk._drawn_end = {}
    trk.ends = []
    trk.drawing = {"s0002": [track.StrokeReading(0.0, True, np.array([0.005, 0.0]))]}

    trk.after_lift({"id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]})
    assert ex._wrist_led == pytest.approx(42.5)
    assert any("1 readings while it drew, 1 taken" in e for e in events)


def test_begin_goal_clears_stale_hop_from():
    """A new goal starts with _hop_from cleared so touch 0 never tries to lift off a previous run's touch hold."""
    import threading

    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex._lock = threading.Lock()
    ex.busy = threading.Lock()
    ex._hop_from = (2, np.array([0.3, 0.1, -0.17]))
    ex.guard = None
    assert ex.begin_goal()
    try:
        assert ex._hop_from is None
    finally:
        ex.busy.release()


def test_inspect_views_stops_after_pose0_when_unreachable(monkeypatch, tmp_path):
    """When pose 0 finds no reachable wide-view camera pose (best is None), _inspect_views breaks instead of
    repeating the identical search for poses 1..N."""
    from types import SimpleNamespace

    pytest.importorskip("rclpy")
    from tatbot_session import client
    from tatbot_session import inspect as ins

    calls = []
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm: None)
    monkeypatch.setattr(ins, "aim", lambda *a, **k: (calls.append(1), None)[1])
    io = SimpleNamespace(measured=lambda: np.zeros(7))
    args = SimpleNamespace(arm="xarm", poses=3, side_margin=0.0, clearance=0.015)
    views, poses = client._inspect_views(io, None, None, np.eye(4), np.zeros(2), (-0.01, -0.01, 0.01, 0.01),
                                         "cam", tmp_path, args)
    assert views == [] and poses == []
    assert len(calls) == 1


def test_starts_with_dip_and_dip_return_tcp():
    """_starts_with_dip detects programs whose first motion op is a dip; _dip_return_tcp aims above the next stroke."""
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    assert ex._starts_with_dip({"ops": [{"op": "tool_change", "initial": True}, {"op": "dip"}, {"op": "stroke"}]})
    assert not ex._starts_with_dip({"rinse_first": True,
                                    "ops": [{"op": "tool_change", "initial": True}, {"op": "dip"}]})
    assert not ex._starts_with_dip({"ops": [{"op": "stroke"}]})

    ex.cup_return = None
    ex.camera = np.eye(4)
    ex.correction = np.eye(4)
    ex._approach_high = True
    ex.READY_HIGH_M = 0.060
    ex.motion = {"approach": {"standoff_m": 0.010}}
    ex.used = lambda: np.eye(4)
    ex.pen_heading = lambda: np.eye(4)
    ops = [{"op": "dip", "id": "d0"}, {"op": "stroke", "id": "s1", "points_m": [[0.012, -0.008], [0.02, 0.0]]}]
    ret = ex._dip_return_tcp(ops, 0)
    assert ret is not None
    np.testing.assert_allclose(ret[:3, 3], [0.012, -0.008, 0.060], atol=1e-9)


def test_off_print_uses_constellation_program_clear_m():
    """Constellation programs check against their own clear_m instead of stack.yaml's paper print border."""
    from tatbot_session import geometry

    stack_page = {"size_m": [0.128, 0.172], "clear_m": [0.090, 0.134]}
    prog = {
        "page": {"kind": "constellation", "size_m": [0.170, 0.080], "clear_m": [0.130, 0.068]},
        "ops": [{"op": "stroke", "points_m": [[-0.060, -0.020], [-0.050, 0.020]]}],
    }
    assert geometry.off_print(prog, stack_page) is None
    prog_out = {**prog, "ops": [{"op": "stroke", "points_m": [[-0.060, 0.045], [-0.050, 0.045]]}]}
    assert "program.page" in (geometry.off_print(prog_out, stack_page) or "")


def test_warm_track_pool_reused_across_trackers_and_closed_on_node_exit():
    """ArmExecutor.track_pool keeps the worker pool alive across Tracker.close() until _close_track_pool()."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    shutdowns = []

    class FakePool:
        _closed = False

        def shutdown(self, wait=True, **kwargs):
            self._closed = True
            shutdowns.append((wait, kwargs))

    ex._track_pool = FakePool()
    p1 = ex.track_pool()
    assert p1 is ex._track_pool
    assert ex.track_pool() is p1

    # A Tracker that borrows the warm pool does NOT shut it down on close().
    trk = object.__new__(track.Tracker)
    trk.ex = ex
    trk.pool = p1
    trk._owns_pool = False
    trk.cam = SimpleNamespace(close=lambda: None)
    trk.readings = None
    trk.pending = []
    trk._grabber = trk._retired_grabber = trk._depth_reader = None
    trk.finish_watch = lambda: None
    trk._take = lambda wait=True: None
    trk.drain = lambda wait=True: None
    trk._retire_far = lambda *a, **k: None
    trk.close()
    assert shutdowns == [] and not p1._closed

    # Node shutdown closes and clears the warm pool.
    ex._close_track_pool()
    assert len(shutdowns) == 1 and p1._closed and ex._track_pool is None


def test_aruco_detector_cached_per_config():
    """_aruco_36h11_detector returns the same cached callable for identical (min_perimeter, apriltag_quad, ids)."""
    from tatbot_session import track

    track._ARUCO_CACHE.clear()
    d1 = track._aruco_36h11_detector(0.008, apriltag_quad=False, ids={411, 412})
    d2 = track._aruco_36h11_detector(0.008, apriltag_quad=False, ids=[412, 411])
    d3 = track._aruco_36h11_detector(0.008, apriltag_quad=True, ids={411, 412})
    assert d1 is d2
    assert d1 is not d3


def test_project_constellation_roi_frustum_skip_and_tight_crop():
    """_project_constellation_roi skips markers outside the frustum and crops tightly when markers occupy a small region."""
    from tatbot_session import track

    k = [[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]
    meta = {"color_intrinsics": {"k": k}}
    cam_pose = np.eye(4)  # camera at origin looking down +Z
    shape = (720, 1280, 3)

    # Missing pose or intrinsics -> None (full-frame fallback).
    assert track._project_constellation_roi({}, cam_pose, meta, shape) is None
    assert track._project_constellation_roi({411: np.zeros((4, 3))}, None, meta, shape) is None
    assert track._project_constellation_roi({411: np.zeros((4, 3))}, cam_pose, {}, shape) is None

    # Sticker behind camera or far outside frustum -> empty expected_ids (frustum skip).
    behind = {411: np.array([[0.0, 0.0, -0.2], [0.01, 0.0, -0.2], [0.01, 0.01, -0.2], [0.0, 0.01, -0.2]])}
    assert track._project_constellation_roi(behind, cam_pose, meta, shape) == (set(), None)

    far_off = {411: np.array([[1.0, 1.0, 0.2], [1.01, 1.0, 0.2], [1.01, 1.01, 0.2], [1.0, 1.01, 0.2]])}
    assert track._project_constellation_roi(far_off, cam_pose, meta, shape) == (set(), None)

    # Single sticker near top-left at z=0.4 m -> tight ROI (< 65% of frame).
    small_sq = np.array([[-0.20, -0.10, 0.40], [-0.19, -0.10, 0.40], [-0.19, -0.09, 0.40], [-0.20, -0.09, 0.40]])
    proj = track._project_constellation_roi({411: small_sq, 412: far_off[411]}, cam_pose, meta, shape)
    assert proj is not None
    expected_ids, roi = proj
    assert expected_ids == {411}
    assert roi is not None
    x0, y0, x1, y1 = roi
    assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720
    assert (x1 - x0) * (y1 - y0) < 0.65 * 1280 * 720


def test_detect_constellation_markers_roi_matches_full_frame_and_read_skips_empty_frustum():
    """ROI-cropped decode matches full-frame coordinates, and _read skips decode when frustum has 0 markers."""
    import cv2
    from tatbot_session import track

    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary") else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    marker_id = 411
    tag_img = (aruco.generateImageMarker(dictionary, marker_id, 80)
               if hasattr(aruco, "generateImageMarker") else aruco.drawMarker(dictionary, marker_id, 80))

    canvas = np.full((720, 1280, 3), 255, dtype=np.uint8)
    canvas[120:200, 220:300] = cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR)

    full = track._detect_constellation_markers(canvas, {marker_id})
    stats: dict = {}
    cropped = track._detect_constellation_markers(canvas, {marker_id}, stats=stats, roi=(160, 60, 360, 260))
    assert marker_id in full and marker_id in cropped
    np.testing.assert_allclose(cropped[marker_id], full[marker_id], atol=1.5)
    assert stats["roi"] == [160, 60, 360, 260]

    # _read with all constellation corners outside the camera frustum -> frustum_skip, 0 ms decode.
    k = [[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]
    far_sq = np.array([[2.0, 2.0, 0.3], [2.01, 2.0, 0.3], [2.01, 2.01, 0.3], [2.0, 2.01, 0.3]])
    job = {
        "bgr": canvas,
        "depth": None,
        "meta": {"color_intrinsics": {"k": k}},
        "cal": {},
        "base_from_camera": np.eye(4),
        "constellation_ids": {marker_id},
        "constellation_corners_base": {marker_id: far_sq},
        "curved": False,
    }
    res = track._read(job)
    assert res["shown"] == {}
    assert res["decode"]["stage"] == "frustum_skip"
    assert res["decode"]["decode_ms"] == 0.0


def test_native_apriltag_primary_corner_order_and_opencv_fallback(monkeypatch):
    """Native AprilTag 3 primary returns OpenCV corner order and skips OpenCV on hits, falling back on misses."""
    from types import SimpleNamespace

    import cv2
    from tatbot_session import track

    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary") else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    marker_id = 411
    tag_img = (aruco.generateImageMarker(dictionary, marker_id, 80)
               if hasattr(aruco, "generateImageMarker") else aruco.drawMarker(dictionary, marker_id, 80))
    canvas = np.full((300, 300, 3), 255, dtype=np.uint8)
    canvas[100:180, 110:190] = cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR)

    # 1) Native hit: AprilTag C order [TR, TL, BL, BR] is normalized to OpenCV [TL, TR, BR, BL] and OpenCV is skipped.
    at_corners = np.array([[189.0, 100.0], [110.0, 100.0], [110.0, 179.0], [189.0, 179.0]], dtype=np.float64)
    fake_hit = SimpleNamespace(tag_id=marker_id, hamming=0, corners=at_corners)
    monkeypatch.setattr(track, "_NATIVE_AT", SimpleNamespace(detect=lambda img: [fake_hit]))
    monkeypatch.setattr(track, "_aruco_36h11_detector", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should skip OpenCV")))
    stats: dict = {}
    shown = track._detect_constellation_markers(canvas, {marker_id}, full_frame_below=1, stats=stats)
    assert stats["stage"] == "native"
    assert marker_id in shown
    expected_ocv = np.array([[110.0, 100.0], [189.0, 100.0], [189.0, 179.0], [110.0, 179.0]], dtype=np.float32)
    np.testing.assert_allclose(shown[marker_id], expected_ocv, atol=1e-5)

    # 2) Native miss: falls back cleanly to OpenCV ArUco plain/crop and still decodes the marker.
    monkeypatch.undo()
    monkeypatch.setattr(track, "_NATIVE_AT", SimpleNamespace(detect=lambda img: []))
    stats_fb: dict = {}
    shown_fb = track._detect_constellation_markers(canvas, {marker_id}, full_frame_below=1, stats=stats_fb)
    assert stats_fb["stage"] in ("plain", "quad_crop")
    assert not stats_fb["full_frame"]
    assert marker_id in shown_fb
    np.testing.assert_allclose(shown_fb[marker_id], expected_ocv, atol=1.5)

    # 3) Empty frame when native already ran: skips expensive 4-pass OpenCV quad_full.
    blank = np.full((300, 300, 3), 200, dtype=np.uint8)
    stats_empty: dict = {}
    assert track._detect_constellation_markers(blank, {marker_id}, full_frame_below=1, stats=stats_empty) == {}
    assert not stats_empty["full_frame"] and stats_empty["full_passes"] == 0


def test_after_lift_overlaps_still_capture_with_drain():
    """after_lift starts fresh lifted-frame capture on _grabber before drain(wait=True) so camera I/O
    overlaps with draining in-stroke worker fits, while still logging drawn readings before submitting."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from tatbot_session import track

    order = []
    capture_started = threading.Event()
    drain_entered = threading.Event()
    submitted = []

    tracker = object.__new__(track.Tracker)
    tracker.lift_reading = True
    tracker._grabs = []
    tracker._grab_meta = {}
    tracker._fallback_req = None
    tracker.drawing = {}
    tracker.drawing_tilt = {}
    tracker._tilt_prev = {}
    tracker._drawn_end = {}
    tracker._depth_future = None
    tracker.ex = SimpleNamespace(SKIN_TILT_RAD=0.5, event=lambda *a, **k: None)
    tracker._grabber = ThreadPoolExecutor(max_workers=1)

    def fake_capture():
        capture_started.set()
        # Wait briefly for drain to enter concurrently — proves real overlap, not serial execution.
        assert drain_entered.wait(timeout=1.0), "drain did not run concurrently with _capture_still"
        order.append("capture_done")
        return ("frames", "depth", np.zeros(7), [])

    def fake_drain(wait=False):
        assert wait is True
        drain_entered.set()
        assert capture_started.wait(timeout=1.0), "_capture_still did not start before drain"
        order.append("drain_done")

    def fake_submit_still(name, op_id, end, captured):
        order.append("submit_still")
        submitted.append((name, op_id, end.tolist(), captured[0]))

    tracker._capture_still = fake_capture
    tracker.drain = fake_drain
    tracker._submit_still = fake_submit_still

    op = {"id": "s0001", "points_m": [[0.0, 0.0], [0.02, 0.0]]}
    try:
        tracker.after_lift(op)
    finally:
        tracker._grabber.shutdown(wait=True)

    assert order[-1] == "submit_still"
    assert "drain_done" in order and "capture_done" in order
    assert submitted == [("s0001", "s0001", [0.02, 0.0], "frames")]


def test_adaptive_lift_reading_skips_grab_when_in_stroke_reading_exists_and_falls_back_otherwise():
    """lift_reading='adaptive' uses the accepted in-stroke reading when present (skipping the ~500 ms
    stationary _grab), and falls back to _grab when while_drawing produced no accepted reading."""
    from types import SimpleNamespace

    from tatbot_session import track

    grabbed = []
    tracker = object.__new__(track.Tracker)
    tracker.lift_reading = "adaptive"
    tracker._grabs = []
    tracker._grab_meta = {}
    tracker._fallback_req = None
    tracker.drawing = {}
    tracker.drawing_tilt = {}
    tracker._tilt_prev = {}
    tracker._drawn_end = {}
    tracker.ends = []
    tracker._depth_future = None
    tracker._grabber = None
    tracker.ex = SimpleNamespace(SKIN_TILT_RAD=0.5, event=lambda *a, **k: None)
    tracker.drain = lambda wait=False: None
    tracker._grab = lambda name, op_id, end: grabbed.append((name, op_id, end.tolist()))

    op1 = {"id": "s0001", "points_m": [[0.0, 0.0], [0.02, 0.0]]}
    op2 = {"id": "s0002", "points_m": [[0.0, 0.01], [0.02, 0.01]]}

    # s0001 got an accepted in-stroke reading -> recorded in ends, _grab NOT called
    tracker._stroke_end("s0001-draw-1", "s0001", np.array([0.001, -0.002]))
    tracker.after_lift(op1)
    assert grabbed == []
    assert len(tracker.ends) == 1 and tracker.ends[0][0] == "s0001"
    np.testing.assert_allclose(tracker.ends[0][1], [0.001, -0.002])

    # s0002 had 0 accepted in-stroke readings -> falls back to stationary _grab
    tracker.after_lift(op2)
    assert grabbed == [("s0002", "s0002", [0.02, 0.01])]


def test_shutdown_detaches_native_families_once_before_releasing_detector(monkeypatch):
    from tatbot_session import track

    detached = []

    def clear(pointer):
        assert track._NATIVE_AT is detector
        detached.append(pointer)

    detector = SimpleNamespace(tag_detector_ptr=object(), libc=SimpleNamespace(apriltag_detector_clear_families=clear))
    monkeypatch.setattr(track, "_NATIVE_AT", detector)
    track._cleanup_detectors()
    track._cleanup_detectors()
    assert detached == [detector.tag_detector_ptr]
    assert track._NATIVE_AT is False


def test_moving_skin_fit_uses_whole_ring_when_mostly_outside_fitted_extent(monkeypatch):
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, track

    # Flat fitted field on [-0.02, 0.02]^2 at z=0.
    hf = HeightField(extent=(-0.02, -0.02, 0.02, 0.02), coeffs=np.zeros((4, 4)))
    surf = PageSurface(np.eye(4), hf)
    # 120 ring points mostly outside extent (x in [-0.04, -0.022], 6 mm below field) + 20 points inside (z=0).
    rng = np.random.default_rng(7)
    out_pts = np.column_stack([rng.uniform(-0.04, -0.022, 100), rng.uniform(-0.01, 0.01, 100), np.full(100, -0.006)])
    in_pts = np.column_stack([rng.uniform(-0.019, -0.010, 20), rng.uniform(-0.01, 0.01, 20), np.zeros(20)])
    ring_pts = np.vstack([out_pts, in_pts])
    monkeypatch.setattr(gauge, "ring", lambda frame: ring_pts)
    job = {
        "surface": surf,
        "used": np.eye(4),
        "base_from_camera": np.eye(4),
        "move_tcp": np.eye(4),
        "cal": {"tip_cam_m": [0.0, 0.0, 0.0]},
        "tilt": None,
    }
    tilt, gap, _ = track._moving_skin_fit(job, lambda: object())
    assert gap is not None
    assert gap == pytest.approx(-0.006, abs=0.0005)
    assert tilt is not None


def test_while_drawing_depth_gap_not_blocked_by_drain_and_bounds_per_tick(tmp_path):
    """while_drawing publishes finished depth_gap before drain() runs and drains at most 1 pending item per tick."""
    import concurrent.futures
    import time

    from tatbot_session.track import Tracker

    events = []
    reads = []
    order = []
    t0 = time.monotonic()

    class _RealClock:
        def now(self):
            return time.monotonic() - t0

        def utc(self):
            return 1000.0 + self.now()

    clock = _RealClock()
    ex = SimpleNamespace(
        clock=clock,
        run_dir=tmp_path,
        used=lambda: np.eye(4),
        surface=lambda: object(),
        setup_surface=lambda: object(),
        skin_tilt=lambda: None,
        kin=SimpleNamespace(fk=lambda q: np.eye(4)),
        event=lambda kind, text, op_id="": events.append((kind, text)),
        wrist_depth_reads=reads,
        _writes=concurrent.futures.ThreadPoolExecutor(1),
        _ride=None,
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.cal, tracker.stroke_s = ex, {}, 0.5
    tracker._grabber, tracker.pool = None, None
    tracker._depth_reader = concurrent.futures.ThreadPoolExecutor(1)
    tracker._grabs, tracker.pending, tracker._grabbed, tracker._count = [], [], -np.inf, iter(range(1, 99))
    tracker._pending_meta, tracker._pending_attempt = {}, {}
    tracker.drawing_gap, tracker._fallback_req = {}, None
    tracker._depth_owner, tracker._depth_attempt, tracker._depth_at = ("s0030", None), 0, clock.now()
    tracker._depth_grab, tracker._depth_gaps, tracker._depth_deadline = None, [], None

    def slow_log(name, op_id, end, tcp, t, row, **kw):
        order.append(("log", name))
        time.sleep(0.2)
        return "added"

    tracker._log = slow_log

    # Queue 3 already-completed pending futures in FIFO order.
    for i in range(3):
        fut = concurrent.futures.Future()
        fut.set_result({"fit": "constellation", "accepted": True})
        tracker.pending.append((f"s0030-draw-{i}", "s0030", np.zeros(2), np.zeros(2), float(i), None, 0, fut))

    # Submit a fast 10 ms depth-gap read and wait for it to finish before the tick.
    cap_at = clock.now()
    depth_fut = tracker._depth_reader.submit(lambda: (time.sleep(0.01), (0.0, 0.0035))[1])
    depth_fut.result()
    tracker._depth_read = ("s0030", cap_at, depth_fut)

    orig_depth_gap_read = tracker._depth_gap_read

    def traced_depth_gap_read(**kw):
        if tracker._depth_read is not None and tracker._depth_read[2].done():
            order.append(("depth_gap_read", tracker._depth_read[0]))
        return orig_depth_gap_read(**kw)

    tracker._depth_gap_read = traced_depth_gap_read

    try:
        op = {"id": "s0030", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
        assert tracker.while_drawing(op, 0.0) is False

        # (a) depth_gap published BEFORE slow drain() ran, with read_s < 0.05 s (not delayed by 0.2 s _log)
        assert order == [("depth_gap_read", "s0030"), ("log", "s0030-draw-0")]
        assert len(reads) == 1
        assert reads[0]["gap_m"] == pytest.approx(0.0035)
        assert reads[0]["read_s"] < 0.05, f"depth_gap read_s={reads[0]['read_s']:.3f}s blocked behind drain"
        assert tracker.take_depth_gaps() == ("s0030", [0.0035], 0.0)

        # (b) single tick drained exactly 1 item, leaving the remaining 2 in FIFO order without dropping them
        assert [item[0] for item in tracker.pending] == ["s0030-draw-1", "s0030-draw-2"]

        # Subsequent 2 ticks drain the remaining 2 items in FIFO order
        assert tracker.while_drawing(op, 0.002) is False
        assert [item[0] for item in tracker.pending] == ["s0030-draw-2"]
        assert tracker.while_drawing(op, 0.004) is False
        assert tracker.pending == []
        assert [name for kind, name in order if kind == "log"] == [
            "s0030-draw-0", "s0030-draw-1", "s0030-draw-2",
        ]
    finally:
        tracker._depth_reader.shutdown(wait=True)
        ex._writes.shutdown(wait=True)


def test_tracker_camera_uses_mount_from_camera_with_wrist_turn_precedence_and_fallback():
    """`Tracker._camera(q)` uses explicit `wrist-turn` first, else calibrated `cal['mount_from_camera']` via
    `<arm>/tool_mount` FK (exact even when TCP rotation differs), else URDF CAD fallback (including invalid
    `mount_from_camera`). `_constellation_camera_pose` respects `base_from_mount` and rejects invalid matrices."""
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation
    from tatbot_session import curved, track

    mount_pose = np.eye(4, dtype=float)
    mount_pose[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.15, 0.3]).as_matrix()
    mount_pose[:3, 3] = [0.35, 0.02, 0.22]
    tcp_angled = mount_pose.copy()
    tcp_angled[:3, :3] = mount_pose[:3, :3] @ Rotation.from_euler("x", np.radians(15.0)).as_matrix()
    tcp_angled[:3, 3] = mount_pose[:3, 3] + mount_pose[:3, :3] @ np.array([0.0, 0.0, 0.085])

    mfc = np.eye(4, dtype=float)
    mfc[:3, :3] = Rotation.from_euler("xyz", [-0.5, 0.2, 0.1]).as_matrix()
    mfc[:3, 3] = [0.09, 0.03, -0.02]
    cad_cam = mount_pose @ mfc
    cad_cam[:3, :3] = cad_cam[:3, :3] @ curved.rotation(np.radians([1.8, -1.5, 0.2]))

    def fake_frame(q, name):
        return mount_pose if name == "xarm/tool_mount" else cad_cam

    tip_cam = np.array([0.0, 0.0, 0.15])
    cal_he = {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": mfc.tolist()}
    trk = Tracker.__new__(Tracker)
    trk.ex = SimpleNamespace(arm="xarm", kin=SimpleNamespace(frame=fake_frame, fk=lambda q: tcp_angled))
    trk.cal = cal_he
    trk.tip_cam = tip_cam
    trk._camera_frame = "xarm/realsense1_color_optical_frame"

    # 1. wrist-turn absent + valid mount_from_camera -> mount @ mfc
    trk._camera_turn = None
    np.testing.assert_allclose(trk._camera(np.zeros(7)), mount_pose @ mfc, atol=1e-12)

    # 2. explicit wrist-turn present -> explicit wrist-turn wins over mount_from_camera
    explicit_turn = np.radians([0.9, -0.7, 0.0])
    trk._camera_turn = explicit_turn
    np.testing.assert_allclose(
        trk._camera(np.zeros(7)), curved.camera_pose(cad_cam, tip_cam, explicit_turn), atol=1e-12,
    )

    # 3. missing or invalid mount_from_camera -> safely falls back to CAD
    trk._camera_turn = None
    for bad_cal in (
        {"tip_cam_m": tip_cam.tolist()},
        {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": np.full((4, 4), np.nan)},
        {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": np.diag([2.0, 1.0, 1.0, 1.0])},
    ):
        trk.cal = bad_cal
        np.testing.assert_allclose(trk._camera(np.zeros(7)), cad_cam, atol=1e-12)

    # 4. _constellation_camera_pose uses base_from_mount for angled tools and falls back on invalid mount_from_camera
    pose_angled = track._constellation_camera_pose({
        "tcp": tcp_angled, "base_from_mount": mount_pose, "cal": cal_he, "base_from_camera": cad_cam,
    })
    np.testing.assert_allclose(pose_angled[:3, :3], mount_pose[:3, :3] @ mfc[:3, :3], atol=1e-12)
    np.testing.assert_allclose(pose_angled @ np.r_[tip_cam, 1.0], tcp_angled[:, 3], atol=1e-12)
    bad_job = {
        "tcp": tcp_angled,
        "cal": {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085],
                "mount_from_camera": np.full((4, 4), np.nan)},
        "base_from_camera": cad_cam,
    }
    np.testing.assert_allclose(track._constellation_camera_pose(bad_job), cad_cam, atol=1e-12)


def test_moving_skin_fit_rim_and_uphill_asymmetry(monkeypatch):
    """One-sided uphill camera-side ring (~53% inside extent, ~19 deg residual slope, foot shifted (+2.4, +1.6) mm
    uphill on a synthetic curved rim): clipped in-extent median hides -5.5 mm as > -2.3 mm (or positive), while fixed
    _moving_skin_fit evaluates the full ring via heights_over_extrapolated and recovers -5.5 +/- 1.0 mm at TCP."""
    from tatbot_motion.surface import PageSurface, fit_height
    from tatbot_session import curved, gauge, track
    from tatbot_session.ports import Phase

    extent = (-0.0281, -0.0315, 0.0193, 0.0303)
    gx, gy = np.meshgrid(np.linspace(extent[0], extent[2], 15), np.linspace(extent[1], extent[3], 15))
    xy_grid = np.column_stack([gx.ravel(), gy.ravel()])
    field = fit_height(np.column_stack([xy_grid, np.full(len(xy_grid), 0.0025)]), extent=extent, stiffness=100.0)
    surf = PageSurface(np.eye(4), field)

    # TCP sits near the -x rim (-28.5 mm, 0.0); normal foot shifted uphill (+2.4, +1.6) mm;
    # one-sided camera-side ring spans ~53% inside extent with true residual slope (+0.24, +0.24) (~19 deg)
    # and true gap at TCP = -5.5 mm.
    tcp_xy = np.array([-0.0285, 0.0])
    foot_xy = tcp_xy + np.array([0.0024, 0.0016])
    rng = np.random.default_rng(7)
    # Build 200 ring points with ~53% inside extent (x >= -0.0281) and camera-side uphill weighting.
    n_in, n_out = 106, 94
    in_xy = np.column_stack([rng.uniform(-0.0280, -0.0110, n_in), rng.uniform(-0.006, 0.018, n_in)])
    out_xy = np.column_stack([rng.uniform(-0.0390, -0.0282, n_out), rng.uniform(-0.006, 0.018, n_out)])
    ring_xy = np.vstack([in_xy, out_xy])
    true_gap_tcp = -0.0055
    slope_true = np.array([0.24, 0.24])
    dxy = ring_xy - tcp_xy
    ring_z = 0.0025 + true_gap_tcp + dxy @ slope_true
    ring_pts = np.column_stack([ring_xy, ring_z])

    frame = gauge.Frame(None, np.array([*foot_xy, 0.0025 + true_gap_tcp]), np.array([0.0, 0.0, 1.0]), 0.0, ring_pts)
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)
    tcp = np.eye(4)
    tcp[:3, 3] = [tcp_xy[0], tcp_xy[1], 0.0025]
    job = {
        "surface": surf,
        "used": np.eye(4),
        "base_from_camera": np.eye(4),
        "move_tcp": tcp,
        "cal": {"tip_cam_m": tcp[:3, 3].tolist(), "offset_m": 0.0},
        "tilt": None,
        "phase": Phase.PHASE_DRAW,
    }

    # Naive clipped in-extent median (old >=50% branch) hides -5.5 mm as > -2.3 mm (actually near -1.5 mm).
    naive_clipped = curved.skin_gap(surf, ring_pts)
    assert naive_clipped is not None and naive_clipped > -0.0023

    out: dict = {}
    track._attach_moving_skin(job, lambda: frame, out)
    assert out["skin_gap_m"] == pytest.approx(true_gap_tcp, abs=0.0010)
    assert out["skin_gap_ring_med_m"] > out["skin_gap_m"] + 0.0015
    assert out["skin_in_extent_share"] == pytest.approx(n_in / 200.0, abs=0.02)
    assert out["skin_ring_offset_m"] > 0.002
    assert out["skin_tilt_rad"] == pytest.approx(np.arctan(np.hypot(*slope_true)), abs=0.02)


def test_moving_skin_fit_ill_conditioned_approach_guard(monkeypatch):
    """Ill-conditioned or non-PHASE_DRAW approach frames (extreme slope > 1.0, far centroid > 22 mm, or
    PHASE_TRAVEL/PHASE_DESCEND/PHASE_LIFT) fall back cleanly to ring median without TCP-plane blow-up."""
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, track
    from tatbot_session.ports import Phase

    surf = PageSurface(np.eye(4), HeightField((-0.03, -0.03, 0.03, 0.03), np.zeros((4, 4))))
    rng = np.random.default_rng(13)
    # 1. Extreme slope (> 1.0, e.g. noisy approach frame): must fall back to ring median.
    xy_steep = np.column_stack([rng.uniform(0.005, 0.025, 160), rng.uniform(-0.010, 0.010, 160)])
    z_steep = 0.0168 + 1.8 * (xy_steep[:, 0] - 0.015)
    ring_steep = np.column_stack([xy_steep, z_steep])
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)
    base_job = {
        "surface": surf,
        "used": np.eye(4),
        "base_from_camera": np.eye(4),
        "move_tcp": np.eye(4),
        "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0},
        "tilt": None,
        "phase": Phase.PHASE_DRAW,
    }
    frame_steep = gauge.Frame(None, np.array([0.0, 0.0, 0.0168]), np.array([0.0, 0.0, 1.0]), 0.0, ring_steep)
    details: dict = {}
    _, gap_steep, slope_steep = track._moving_skin_fit(base_job, lambda: frame_steep, details=details)
    assert slope_steep is not None and np.hypot(*slope_steep) > 1.0
    assert gap_steep == pytest.approx(details["skin_gap_ring_med_m"], abs=1e-9)

    # 2. Far centroid offset (> 22 mm): must fall back to ring median.
    xy_far = np.column_stack([rng.uniform(0.018, 0.038, 160), rng.uniform(-0.010, 0.010, 160)])
    ring_far = np.column_stack([xy_far, -0.002 + 0.35 * xy_far[:, 0]])
    frame_far = gauge.Frame(None, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, ring_far)
    details_far: dict = {}
    _, gap_far, _ = track._moving_skin_fit(base_job, lambda: frame_far, details=details_far)
    assert details_far["skin_ring_offset_m"] > 0.022
    assert gap_far == pytest.approx(details_far["skin_gap_ring_med_m"], abs=1e-9)

    # 3. Non-PHASE_DRAW (PHASE_TRAVEL / PHASE_DESCEND / PHASE_LIFT): must fall back to ring median even when well-conditioned.
    xy_ok = np.column_stack([rng.uniform(0.002, 0.018, 160), rng.uniform(-0.010, 0.010, 160)])
    ring_ok = np.column_stack([xy_ok, -0.004 + 0.30 * xy_ok[:, 0]])
    frame_ok = gauge.Frame(None, np.array([0.0, 0.0, -0.004]), np.array([0.0, 0.0, 1.0]), 0.0, ring_ok)
    for air_phase in (Phase.PHASE_TRAVEL, Phase.PHASE_DESCEND, Phase.PHASE_LIFT):
        details_air: dict = {}
        _, gap_air, _ = track._moving_skin_fit({**base_job, "phase": air_phase}, lambda: frame_ok, details=details_air)
        assert gap_air == pytest.approx(details_air["skin_gap_ring_med_m"], abs=1e-9)


def test_delta_clearance_phase_draw_only(monkeypatch):
    """PHASE_TRAVEL/DESCEND/LIFT frames (gauge.height = 14 mm) never attach tip_clearance_m, never trigger
    floating-tip advisories, and never corrupt _gap_reads, while 2 consecutive PHASE_DRAW frames with
    delta_clearance > +2.0 mm (or skin_gap < -2.5 mm or skin_tilt > 15 deg) emit a non-blocking advisory."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import executor_ops, gauge, state, track
    from tatbot_session.ports import Event, Phase

    # 1. Verify _attach_moving_skin gates tip_clearance_m / delta_clearance_m strictly on PHASE_DRAW.
    surf = PageSurface(np.eye(4), HeightField((-0.03, -0.03, 0.03, 0.03), np.zeros((4, 4))))
    rng = np.random.default_rng(19)
    ring = np.column_stack([rng.uniform(-0.015, 0.015, 160), rng.uniform(-0.015, 0.015, 160), np.zeros(160)])
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)
    cal = {"tip_cam_m": [0.0, 0.0, 0.014], "offset_m": 0.0}
    frame_high = gauge.Frame(None, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, ring)
    base_job = {
        "surface": surf,
        "used": np.eye(4),
        "base_from_camera": np.eye(4),
        "move_tcp": np.eye(4),
        "cal": cal,
        "tilt": None,
        "hold_tip_clearance_m": 0.0028,
    }
    for air_phase in (Phase.PHASE_TRAVEL, Phase.PHASE_DESCEND, Phase.PHASE_LIFT):
        out_air: dict = {}
        track._attach_moving_skin({**base_job, "phase": air_phase}, lambda: frame_high, out_air)
        assert "tip_clearance_m" not in out_air
        assert "delta_clearance_m" not in out_air

    out_draw: dict = {}
    track._attach_moving_skin({**base_job, "phase": Phase.PHASE_DRAW}, lambda: frame_high, out_draw)
    assert out_draw["tip_clearance_m"] == pytest.approx(0.014, abs=1e-6)
    assert out_draw["delta_clearance_m"] == pytest.approx(0.0112, abs=1e-6)

    # 2. Verify Tracker._say + _OpsMixin._take_gap_stop:
    #    - Air phases (TRAVEL/DESCEND/LIFT) never trigger advisories or pollute _gap_reads;
    #    - Protective skin_stop_m during PHASE_DESCEND remains active;
    #    - 2 consecutive PHASE_DRAW frames past threshold emit non-blocking Event.KIND_PAGE advisory.
    events: list[tuple] = []

    class DummyExec(executor_ops._OpsMixin):
        SKIN_TILT_RAD = float(np.radians(20.0))

        def event(self, kind, text="", op_id=""):
            events.append((kind, op_id, text))

        def _curved(self):
            return True

        def _hold_mode(self):
            return "tactile"

        def _depth_advisory(self, base):
            return ""

        @staticmethod
        def _finite_rise(gap):
            return float(gap) if np.isfinite(gap) and float(gap) > 0.0 else None

    ex = state.bare(DummyExec)
    ex.arm = "xarm"
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex.stack = {"page": {"surface": {"mode": "fitted", "rigid": {
        "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 1, "skin_follow_m": 0.001,
    }}}}
    ex.motion = {"pen": {"trim": {"step_m": 0.00025, "limit_m": 0.004, "hold": {"draw_offset_m": 0.0}}}}
    ex.resource = {"id": "black", "tool": {"id": "brush"}}
    ex.tracker = SimpleNamespace(
        ex=ex,
        drawing={},
        drawing_tilt={},
        drawing_gap={},
        _gap_attempts={},
        _gap_on_draw={},
        _advisory_streak={},
        _advisory_said=set(),
        _hold_clearances=[],
        take_hold_clearance=lambda trim, *, cartridge_id, attempt: track.Tracker.take_hold_clearance(
            ex.tracker, trim, cartridge_id=cartridge_id, attempt=attempt
        ),
    )

    # Verify _depth_take records hold_tip_clearance_m from sample rows (and _depth_kept for 1-sample).
    ledger_rows: list[dict] = []
    ledger = SimpleNamespace(append=lambda event, arm, **kw: ledger_rows.append({"event": event, "arm": arm, **kw}))
    ex._depth_take(
        {"id": "s0001"},
        [
            {"trim_m": 0.003, "held_m": 0.003, "xy_m": [0.0, 0.0], "hold_tip_clearance_m": 0.0026},
            {"trim_m": 0.003, "held_m": 0.003, "xy_m": [0.01, 0.0], "hold_tip_clearance_m": 0.0030},
        ],
        ledger,
    )
    assert ex.hold_tip_clearance_m == pytest.approx(0.0028, abs=1e-9)
    assert ledger_rows[-1]["hold_tip_clearance_m"] == pytest.approx(0.0028, abs=1e-6)

    events.clear()
    # Air phases: TRAVEL/DESCEND/LIFT excluded from _gap_reads, none emit advisory.
    for k, air_phase in enumerate((Phase.PHASE_TRAVEL, Phase.PHASE_DESCEND, Phase.PHASE_LIFT)):
        track.Tracker._say(
            ex.tracker,
            {"moving": True, "phase": air_phase, "skin_gap_m": 0.0035, "delta_clearance_m": 0.0112},
            "", "s0015", 10.0 + 0.1 * k,
        )
    assert ex._take_gap_stop(active="s0015") is None
    assert ex._gap_reads == []
    assert not any("advisory" in txt for _, _, txt in events)

    # Protective skin_stop_m during PHASE_DESCEND still stops immediately (never weakened).
    track.Tracker._say(
        ex.tracker,
        {"moving": True, "phase": Phase.PHASE_DESCEND, "skin_gap_m": 0.0075},
        "", "s0015", 10.5,
    )
    stop_why = ex._take_gap_stop(active="s0015")
    assert stop_why is not None and "skin_stop_m" in stop_why

    # Single PHASE_DRAW bad frame followed by clean frame resets streak -> no advisory.
    track.Tracker._say(
        ex.tracker,
        {"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": -0.0030, "delta_clearance_m": 0.0025},
        "", "s0016", 11.0,
    )
    track.Tracker._say(
        ex.tracker,
        {"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": 0.0001, "delta_clearance_m": 0.0002},
        "", "s0016", 11.2,
    )
    assert not any("advisory" in txt for _, _, txt in events)

    # 2 consecutive PHASE_DRAW frames with delta_clearance > +2.0 mm emit non-blocking Event.KIND_PAGE advisory.
    for dt in (0.4, 0.6):
        track.Tracker._say(
            ex.tracker,
            {"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": -0.0035, "delta_clearance_m": 0.0026},
            "", "s0016", 11.0 + dt,
        )
    adv = [(kind, op_id, txt) for kind, op_id, txt in events if "advisory" in txt]
    assert len(adv) == 1
    assert adv[0][0] == Event.KIND_PAGE and adv[0][1] == "s0016"
    assert "tip clearance +2.6 mm above depth hold" in adv[0][2]
    assert "skin -3.5 mm under field" in adv[0][2]
    assert ex._stop_why is None
    assert ex._take_gap_stop(active="s0016") is None
    assert len(ex._gap_reads) == 3  # only PHASE_DRAW frames entered _gap_reads (not TRAVEL/DESCEND/LIFT)


def test_b1_late_skin_gaps_preserve_protective_stops_across_all_phases_and_readers(tmp_path):
    """B1: Valid skin-gap displacements from both readers reach protective skin_stop_m / skin_stop_under_m
    checks across DESCEND, SETTLE, DRAW, LIFT, TRAVEL, and unknown phase (including multi-frame debounce),
    while only PHASE_DRAW readings enter draw-follow (_gap_reads)."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    from tatbot_session import state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    def make_exec(min_hits: int):
        ex = state.bare(ArmExecutor)
        state.reset(ex, state.DRAW)
        state.reset(ex, state.SKIN)
        ex.run_dir = tmp_path
        ex.clock = SimpleNamespace(now=lambda: 100.0, utc=lambda: 100.0)
        ex._writes = SimpleNamespace(submit=lambda *a, **k: None)
        ex.wrist_depth_reads = []
        ex._ride = ("s0010", 0.0)
        ex.stack = {"page": {"surface": {"rigid": {
            "skin_stop_m": 0.006, "skin_stop_under_m": 0.006,
            "skin_stop_frames": min_hits, "skin_follow_m": 0.001,
        }}}}
        trk = track.Tracker.__new__(track.Tracker)
        trk.ex = ex
        trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
        trk._gap_attempts = {}
        trk._attempt = 1
        trk._depth_owner, trk._depth_attempt = ("s0010", ex._ride), 1
        trk._depth_gaps, trk._depth_read, trk._depth_read_phase = [], None, None
        trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
        ex.tracker = trk
        return ex, trk

    # 1. Both signs (+8 mm, -8 mm) and both readers (full & supplemental) trigger 1-hit stop in every phase.
    for reader in ("full", "supplemental"):
        for phase in (Phase.PHASE_DESCEND, Phase.PHASE_SETTLE, Phase.PHASE_DRAW,
                      Phase.PHASE_LIFT, Phase.PHASE_TRAVEL, None):
            for gap, expected_key in ((0.008, "skin_stop_m"), (-0.008, "skin_stop_under_m")):
                ex, trk = make_exec(min_hits=1)
                if reader == "full":
                    trk._say({"moving": True, "phase": phase, "skin_gap_m": gap}, "", "s0010", 10.0, attempt=1)
                else:
                    fut = Future()
                    fut.set_result((None, gap))
                    trk._depth_read_phase = phase
                    trk._depth_read = ("s0010", 10.0, fut)
                    trk._depth_gap_read(wait=True)
                why = ex._take_gap_stop(active="s0010")
                assert why is not None and expected_key in why, (reader, phase, gap, why)

    # 2. Multi-frame debounce (skin_stop_frames=2) spanning a phase boundary (DRAW -> LIFT / TRAVEL / None):
    # identical duplicate readings (< 2e-6 m) are deduplicated, while a distinct exposure trips.
    for late_phase in (Phase.PHASE_LIFT, Phase.PHASE_TRAVEL, None):
        for gap, expected_key in ((0.008, "skin_stop_m"), (-0.008, "skin_stop_under_m")):
            ex, trk = make_exec(min_hits=2)
            trk._say({"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": gap}, "", "s0010", 10.0, attempt=1)
            assert ex._take_gap_stop(active="s0010") is None
            fut_dup = Future()
            fut_dup.set_result((None, gap))
            trk._depth_read_phase = late_phase
            trk._depth_read = ("s0010", 10.05, fut_dup)
            trk._depth_gap_read(wait=True)
            assert ex._take_gap_stop(active="s0010") is None
            gap2 = gap + (0.0001 if gap > 0 else -0.0001)
            fut = Future()
            fut.set_result((None, gap2))
            trk._depth_read_phase = late_phase
            trk._depth_read = ("s0010", 10.1, fut)
            trk._depth_gap_read(wait=True)
            why = ex._take_gap_stop(active="s0010")
            assert why is not None and expected_key in why, (late_phase, gap, why)


def test_b2_supported_hard_tilt_vote_preserved_over_flat_outer_ring(monkeypatch):
    """B2: A 15 mm ring during DESCEND with 109/200 points over the measured extent where skin slopes 25 deg
    under TCP up to x=+2 mm and levels off outside extent preserves the ~25 deg supported tilt vote and fires
    the 20 deg protective hard tilt stop (with per-exposure debounce)."""
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    # Measured support extent ends at x = +0.002 m; grid covers wider region so points outside x=+2 mm are flat.
    field = HeightField(
        extent=(-0.030, -0.030, 0.030, 0.030),
        coeffs=np.zeros((4, 4)),
        support_extent=(-0.030, -0.030, 0.002, 0.030),
    )
    surf = PageSurface(np.eye(4), field)
    angles = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    r = 0.015
    xy = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    in_ext = xy[:, 0] <= 0.002
    assert int(np.count_nonzero(in_ext)) == 109
    slope_25 = float(np.tan(np.radians(25.0)))
    # Continuous piecewise height: 25 deg slope up to x = +0.002, then flat beyond x = +0.002.
    z = np.where(in_ext, slope_25 * (xy[:, 0] - 0.002), 0.0)
    ring_pts = np.column_stack([xy, z])
    frame = gauge.Frame(None, np.array([0.0, 0.0, -slope_25 * 0.002]), np.array([0.0, 0.0, 1.0]), 0.0, ring_pts)
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)

    job = {
        "surface": surf, "used": np.eye(4), "base_from_camera": np.eye(4), "move_tcp": np.eye(4),
        "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0}, "tilt": None, "phase": Phase.PHASE_DESCEND,
    }
    tilt, _, _ = track._moving_skin_fit(job, lambda: frame)
    assert tilt is not None and np.degrees(tilt) == pytest.approx(25.0, abs=0.2)

    ex = state.bare(ArmExecutor)
    state.reset(ex, state.DRAW)
    state.reset(ex, state.SKIN)
    ex.SKIN_TILT_RAD = float(np.radians(20.0))
    ex.stack = {"page": {"surface": {"rigid": {"skin_stop_frames": 2}}}}
    # Per-exposure debounce: same timestamp twice does not confirm; two distinct timestamps confirm.
    assert ex._tilt_confirmed("s0001", (1.0, tilt)) is False
    assert ex._tilt_confirmed("s0001", (1.0, tilt)) is False
    assert ex._tilt_confirmed("s0001", (1.2, tilt)) is True


def test_b3_narrow_diagonal_strip_falls_back_to_ring_median_preserving_gap_stops(monkeypatch):
    """B3: A 16 x 0.8 mm strip rotated 45 deg, centered 14 mm from TCP, fails 2D principal-axis support
    guards and falls back to ring median (+/-8.00 mm), preserving the 6 mm protective stop for both signs."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    surf = PageSurface(np.eye(4), HeightField((-0.04, -0.04, 0.04, 0.04), np.zeros((4, 4))))
    u = np.linspace(-0.008, 0.008, 200)
    v = np.linspace(-0.0004, 0.0004, 200)
    v = np.where((np.arange(200) % 2) == 0, 0.0004, -0.0004)
    c, s = np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)
    # Strip centered 14 mm from TCP along the narrow axis (-s, c).
    center = 0.014 * np.array([-s, c])
    xy = np.column_stack([c * u - s * v, s * u + c * v]) + center
    # Axis-aligned span exceeds TILT_SPAN_M on both axes despite 0.8 mm narrow width.
    assert float(np.min(np.ptp(xy, axis=0))) > 0.011

    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)
    for sign in (1.0, -1.0):
        # Level +/-8 mm surface with small 0.068 mm cross-strip bias that previously produced a 9.65 deg slope.
        z = sign * (0.008 + 0.17 * v)
        ring_pts = np.column_stack([xy, z])
        assert not track._tcp_support_ok(xy)
        # Even if a plausible slope is passed directly, _tcp_centered_gap still rejects narrow-axis leverage.
        plausible = (sign * (-0.17 * s), sign * (0.17 * c))
        assert track._tcp_centered_gap(z, xy, plausible, float(np.median(z)), 0.014, True) == pytest.approx(
            sign * 0.008, abs=1e-4
        )
        frame = gauge.Frame(None, np.array([0.0, 0.0, sign * 0.008]), np.array([0.0, 0.0, 1.0]), 0.0, ring_pts)
        job = {
            "surface": surf, "used": np.eye(4), "base_from_camera": np.eye(4), "move_tcp": np.eye(4),
            "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0}, "tilt": None, "phase": Phase.PHASE_DRAW,
        }
        details: dict = {}
        _, gap, _ = track._moving_skin_fit(job, lambda f=frame: f, details=details)
        assert gap == pytest.approx(sign * 0.008, abs=1e-4)
        ex = state.bare(ArmExecutor)
        state.reset(ex, state.DRAW)
        state.reset(ex, state.SKIN)
        ex.stack = {"page": {"surface": {"rigid": {
            "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 1,
        }}}}
        ex.tracker = SimpleNamespace(drawing_gap={("s0001", 0.0): [track.GapSample(gap, phase=Phase.PHASE_DRAW)]})
        why = ex._take_gap_stop(active="s0001")
        assert why is not None and ("skin_stop_m" if sign > 0 else "skin_stop_under_m") in why


def test_b4_non_flying_phase_bound_to_originating_goal_with_delay_and_logged(tmp_path, monkeypatch):
    """B4: Non-flying captures bind originating goal timing at queue time, apply arm command delay,
    preserve None outside the goal interval, resist dwell-window replacement, and publish phase to track.jsonl."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.ports import Phase

    goal_a = SimpleNamespace(
        t=np.array([0.0, 0.5, 1.0]),
        phase=np.array([Phase.PHASE_DESCEND, Phase.PHASE_DRAW, Phase.PHASE_LIFT]),
        info={},
    )
    goal_b = SimpleNamespace(
        t=np.array([0.0, 1.0]),
        phase=np.array([Phase.PHASE_DRAW, Phase.PHASE_DRAW]),
        info={},
    )
    ex = SimpleNamespace(
        run_dir=tmp_path,
        stack={"page": {"size_m": [0.1, 0.1], "clear_m": 0.01}, "safety": {"command_delay_s": 0.095}},
        io=SimpleNamespace(active=goal_a, active_start_s=10.0),
        kin=SimpleNamespace(fk=lambda q: np.eye(4), arm_model=SimpleNamespace(command_delay_s=0.095)),
        clock=SimpleNamespace(now=lambda: 10.2, utc=lambda: 10.2),
        used=lambda: np.eye(4),
        setup_surface=lambda: None,
        surface=lambda: None,
        _curved=lambda: False,
        _followed=lambda: np.eye(3),
        skin_tilt=lambda: None,
        overhead_at=0.0,
        event=lambda *a, **k: None,
        _writes=SimpleNamespace(submit=lambda fn, *a: fn(*a)),
        wrist_depth_reads=[],
    )
    (tmp_path / "track").mkdir(exist_ok=True)
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex, trk.cal, trk.tip_cam, trk.views = ex, {"tip_cam_m": [0, 0, 0.1]}, np.array([0, 0, 0.1]), []
    trk._draw_views, trk._grab_meta, trk._pending_meta = [], {}, {}
    trk._grab_attempt, trk._grab_ctx, trk._pending_attempt = {}, {}, {}
    trk._sent_by_start, trk._attempt = {}, 1
    trk._grabs, trk.pending, trk._grabbed, trk._count = [], [], -np.inf, iter(range(1, 20))
    trk._depth_owner, trk._depth_attempt, trk._depth_gaps = ("s0001", None), 1, []
    trk._depth_grab, trk._depth_read, trk._depth_ctx, trk._depth_read_phase = None, None, None, None
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    trk._timing_applied, trk._session_role, trk.constellation = {}, "wrist_1", None
    trk.tracker_modes = {"wrist_tags": "off", "constellation": "off"}
    trk.print_held, trk.printed, trk._stroke_print = [], [], {}
    trk._viewing, trk.seed_apart, trk._fallback_req = False, frozenset(), None
    trk._camera = lambda q: np.eye(4)
    trk._overhead = lambda used: None
    trk.tcp_on_print = lambda used, fk, surf=None: np.zeros(2)
    trk._attach_mount_pose = lambda job, q: None
    trk._constellation_active = lambda: False

    # Out-of-interval timestamps (9.9, 10.05 before 10.0+0.095, and 11.15 after 11.0+0.095) yield None (not DRAW).
    ctx_a = trk._make_capture_ctx(None)
    assert trk._capture_phase(None, 9.9, ctx_a) is None
    assert trk._capture_phase(None, 10.05, ctx_a) is None
    assert trk._capture_phase(None, 11.15, ctx_a) is None
    # Inside goal_a with 95 ms delay: 10.30 -> elapsed 0.205 (DESCEND); 10.65 -> elapsed 0.555 (DRAW).
    assert trk._capture_phase(None, 10.30, ctx_a) == Phase.PHASE_DESCEND
    assert trk._capture_phase(None, 10.65, ctx_a) == Phase.PHASE_DRAW

    # Queue grab during goal_a, then replace io.active with goal_b (all DRAW) before _take/_submit runs.
    grab_fut = Future()
    grab_fut.set_result((None, None, {}, np.zeros(7), (10.30, 10.30), None, []))
    trk._grabber = SimpleNamespace(submit=lambda *a, **k: grab_fut)
    trk._wrist_pose_active = lambda: True
    trk.stroke_s = 0.2
    submitted_jobs = []

    class _ImmediatePool:
        def submit(self, fn, job):
            submitted_jobs.append(job)
            f = Future()
            out = {"accepted": False, "fit": False}
            track._attach_moving_meta(job, out)
            f.set_result(out)
            return f

    trk.pool = _ImmediatePool()
    trk._queue_full_grab({"id": "s0001", "points_m": [[0.0, 0.0], [0.01, 0.0]]}, 0.0, None)
    # Replace active trajectory with a new dwell window (goal_b, all PHASE_DRAW) before _take() runs.
    ex.io.active, ex.io.active_start_s = goal_b, 12.0
    trk._take(wait=True)
    trk.drain(wait=True)
    assert submitted_jobs[0]["phase"] == Phase.PHASE_DESCEND
    logged = json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])
    assert logged["phase"] == Phase.PHASE_DESCEND

    # Supplemental depth reader also binds originating goal_a and logs phase into depth_gap.jsonl.
    ex.io.active, ex.io.active_start_s = goal_a, 10.0
    monkeypatch.setattr(ex, "setup_surface", lambda: object())
    depth_fut = Future()
    depth_fut.set_result((None, None, {}, np.zeros(7), (10.30, 10.30), None, []))
    trk._start_depth_grab(10.0, depth_fut, plan_at=None)
    ex.io.active, ex.io.active_start_s = goal_b, 12.0
    depth_read_jobs = []
    trk._depth_reader = SimpleNamespace(submit=lambda fn, job: (
        depth_read_jobs.append(job) or (lambda f: (f.set_result((None, 0.001)), f)[1])(Future())
    ))
    trk._depth_submit()
    trk._depth_gap_read(wait=True)
    assert depth_read_jobs[0]["phase"] == Phase.PHASE_DESCEND
    drow = json.loads((tmp_path / "depth_gap.jsonl").read_text().splitlines()[-1])
    assert drow["phase"] == Phase.PHASE_DESCEND


def test_b5_page_retirement_never_turns_descend_gaps_into_draw_follow():
    """B5: DESCEND readings surviving drop_skin() never enter _gap_reads / _follow_gap on a retry of the same op."""
    from types import SimpleNamespace

    from tatbot_session import executor_ops, state, track
    from tatbot_session.ports import Phase

    ex = state.bare(executor_ops._OpsMixin)
    state.reset(ex, state.DRAW)
    state.reset(ex, state.SKIN)
    now = [100.0]
    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: now[0])
    ex.stack = {"page": {"surface": {"rigid": {
        "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 1, "skin_follow_m": 0.001,
    }}}}
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk._gap_attempts, trk._attempt = {}, 1
    trk._grabs, trk.pending, trk._grab_meta, trk._pending_meta = [], [], {}, {}
    trk._grab_attempt, trk._grab_ctx, trk._pending_attempt = {}, {}, {}
    trk._depth_gaps, trk._depth_grab, trk._depth_read, trk._depth_owner, trk._depth_attempt = [], None, None, None, None
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    trk.drawn_far, trk._fallback_req, trk._fallback_announced = None, None, {}
    trk._take = lambda wait=False: None
    trk.drain = lambda wait=False: None
    ex.tracker = trk

    # Queue two DESCEND readings (+3.0, +3.1 mm) on attempt 1, then retire page with drop_skin().
    trk._say({"moving": True, "phase": Phase.PHASE_DESCEND, "skin_gap_m": 0.0030}, "", "s0005", 10.0, attempt=1)
    trk._say({"moving": True, "phase": Phase.PHASE_DESCEND, "skin_gap_m": 0.0031}, "", "s0005", 10.1, attempt=1)
    trk.drop_skin()
    trk.start_stroke("s0005")  # retry of the same op_id (new attempt)
    assert ex._take_gap_stop(active="s0005") is None
    assert ex._gap_reads == []

    # Even a fresh PHASE_DRAW reading on the active retry attempt enters _gap_reads cleanly.
    trk._say({"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": 0.0032}, "", "s0005", 11.0, attempt=trk._attempt)
    assert ex._take_gap_stop(active="s0005") is None
    assert len(ex._gap_reads) == 1 and ex._gap_reads[0][1] == pytest.approx(0.0032, abs=1e-9)


def test_b6_hold_baseline_binds_applied_trim_cartridge_attempt_retirement_and_rows(tmp_path):
    """B6 + N2: Hold baseline binds holding/cartridge/attempt at capture, samples applied trajectory trim,
    preserves late reads across retirement, returns None on trim mismatch or clearance-less multi-point rows,
    and treats the newest taken ledger row as authoritative on resume."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    from tatbot_motion import Trim
    from tatbot_session import executor_ops, state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    ex = state.bare(executor_ops._OpsMixin)
    state.reset(ex, state.DRAW)
    state.reset(ex, state.SKIN)
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    (tmp_path / "track").mkdir(exist_ok=True)
    ex.resource = {"id": "black", "tool": {"id": "cart-a"}}
    ex.motion = {"pen": {"trim": {"step_m": 0.00025, "limit_m": 0.004, "hold": {"mode": "touch"}}}}
    ex.stack = {"page": {"size_m": [0.1, 0.1], "clear_m": 0.01}, "safety": {"command_delay_s": 0.0}}
    ex.clock = SimpleNamespace(now=lambda: 20.0, utc=lambda: 20.0)
    ex.used = lambda: np.eye(4)
    ex.setup_surface = lambda: None
    ex.surface = lambda: None
    ex._curved = lambda: False
    ex._followed = lambda: np.eye(3)
    ex.skin_tilt = lambda: None
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4), arm_model=SimpleNamespace(command_delay_s=0.0))
    events = []
    ex.event = lambda kind, text, op_id="": events.append((kind, op_id, text))

    # Trajectory easing from +4 mm at t=0..0.5 to 0 mm at t=1.5..2.0.
    trim_curve = Trim(0.004, ((0.5, 1.0, 0.004, 0.0),))
    hold_traj = SimpleNamespace(
        t=np.array([0.0, 0.5, 1.5, 2.0]),
        phase=np.array([Phase.PHASE_DRAW] * 4),
        info={"trim": trim_curve},
    )
    ex.io = SimpleNamespace(active=hold_traj, active_start_s=10.0)

    trk = track.Tracker.__new__(track.Tracker)
    trk.ex, trk.cal, trk.tip_cam, trk.views = ex, {"tip_cam_m": [0, 0, 0.1]}, np.array([0, 0, 0.1]), []
    trk._draw_views, trk._grab_meta, trk._pending_meta = [], {}, {}
    trk._grab_attempt, trk._grab_ctx, trk._pending_attempt = {}, {}, {}
    trk._sent_by_start, trk._attempt = {}, 1
    trk._grabs, trk.pending, trk._grabbed, trk._count = [], [], -np.inf, iter(range(1, 30))
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    trk._timing_applied, trk._session_role, trk.constellation = {}, "wrist_1", None
    trk.tracker_modes = {"wrist_tags": "off", "constellation": "off"}
    trk.print_held, trk.printed, trk._stroke_print = [], [], {}
    trk._viewing, trk.seed_apart, trk._fallback_req = False, frozenset(), None
    trk._camera = lambda q: np.eye(4)
    trk._overhead = lambda used: None
    trk.tcp_on_print = lambda used, fk, surf=None: np.zeros(2)
    trk._attach_mount_pose = lambda job, q: None
    trk._constellation_active = lambda: False
    trk._wrist_pose_active = lambda: True
    trk.stroke_s = 0.1
    ex.tracker = trk

    # Queue two grabs while depth_holding=True: one captured at t=10.2 (applied +4 mm, clr=8 mm)
    # and one late grab captured at t=11.8 (applied 0 mm, clr=2.4 mm) that drains AFTER depth_holding becomes False.
    ex.depth_holding = True
    ex.trim_in_use = lambda: 0.0  # target trim already changed to 0 mm while arm is still at +4 mm!
    op = {"id": "s0003", "points_m": [[0.0, 0.0], [0.01, 0.0]]}

    def run_grab(cap_t: float, clr_m: float):
        fut = Future()
        fut.set_result((None, None, {}, np.zeros(7), (cap_t, cap_t), None, []))
        trk._grabber = SimpleNamespace(submit=lambda *a, **k: fut)
        trk._grabbed = -np.inf
        trk._queue_full_grab(op, 0.0, None)

        class _ClrPool:
            def submit(self, fn, job):
                f = Future()
                out = {"accepted": False, "fit": False, "tip_clearance_m": clr_m, "delta_clearance_m": 0.005}
                track._attach_moving_meta(job, out)
                f.set_result(out)
                return f

        trk.pool = _ClrPool()

    # 1. Early grab at +4 mm applied trim (even though trim_in_use target is already 0 mm).
    run_grab(10.2, 0.0080)
    trk._take(wait=True)
    trk.drain(wait=True)
    # Accepting 0.0 mm when only +4 mm samples exist must return None (NOT 8 mm!).
    assert ex._take_hold_tip_clearance(0.0, cartridge_id="cart-a", attempt=1) is None
    assert ex._take_hold_tip_clearance(0.004, cartridge_id="cart-a", attempt=1) == pytest.approx(0.0080, abs=1e-9)
    # Wrong cartridge, wrong attempt, or omitted/None identity must return None (never wildcard).
    assert ex._take_hold_tip_clearance(0.004, cartridge_id="cart-b", attempt=1) is None
    assert ex._take_hold_tip_clearance(0.004, cartridge_id="cart-a", attempt=2) is None
    assert ex._take_hold_tip_clearance(0.004, cartridge_id=None, attempt=1) is None
    assert ex._take_hold_tip_clearance(0.004, cartridge_id="cart-a", attempt=None) is None
    # Unrelated TypeError inside take_hold_clearance must propagate rather than falling back to a wildcard call.
    bad_ex = state.bare(executor_ops._OpsMixin)
    bad_ex.tracker = SimpleNamespace(take_hold_clearance=lambda *a, **k: (_ for _ in ()).throw(TypeError("boom")))
    with pytest.raises(TypeError, match="boom"):
        bad_ex._take_hold_tip_clearance(0.004, cartridge_id="cart-a", attempt=1)

    # 2. Late grab queued while depth_holding=True, submitted & drained AFTER depth_holding=False (retirement).
    run_grab(11.8, 0.0024)
    ex.depth_holding = False
    ex.io.active, ex.io.active_start_s = None, None
    trk._take(wait=True)
    trk.drain(wait=True)
    # Late hold grab is preserved for accepted trim 0.0 mm AND never triggers a stroke advisory.
    assert not any("advisory" in txt for _, _, txt in events)
    clr_zero = ex._take_hold_tip_clearance(0.0, cartridge_id="cart-a", attempt=1)
    assert clr_zero == pytest.approx(0.0024, abs=1e-9)
    # Single-sample _depth_kept installs the taken baseline.
    ex._depth_kept(op, (1, 1), 0.0, 0.0, 1.0, hold_clearance_m=clr_zero)
    assert ex.hold_tip_clearance_m == pytest.approx(0.0024, abs=1e-9)

    # 3. Multi-point _rows_hold_clearance restores solely from saved rows (never unqualified tracker samples).
    assert ex._rows_hold_clearance([{"trim_m": 0.0, "held_m": 0.0, "xy_m": [0.0, 0.0]}]) is None

    # 4. N2: Behavioral resume test through ArmExecutor._draw_body confirming the newest eligible taken row
    # is authoritative for depth_clearances[cart] (including clearing it to absent when newest take lacks one).
    class _StopAfterRestoreError(Exception):
        pass

    def run_resume(ledger_rows: list[dict]) -> ArmExecutor:
        rex = state.bare(ArmExecutor)
        rex.arm = "xarm"
        rex.clock = SimpleNamespace(utc=lambda: 0.0)
        rex._start_trims = lambda prog, led: (_ for _ in ()).throw(_StopAfterRestoreError())
        led = SimpleNamespace(rows=lambda: list(ledger_rows))
        prog = {"ops": [], "resources": [{"id": "black", "tool": {"id": "cart-a"}}], "page": {}}
        with pytest.raises(_StopAfterRestoreError):
            rex._draw_body(prog, led, touch=False)
        return rex

    rex_keep = run_resume([
        {"event": "depth_hold", "arm": "xarm", "cartridge": "cart-a", "state": "taken", "hold_tip_clearance_m": 0.0028},
        {"event": "depth_hold", "arm": "other", "cartridge": "cart-a", "state": "taken"},
        {"event": "depth_hold", "arm": "xarm", "cartridge": "cart-a", "state": "sampled"},
        {"event": "depth_hold", "arm": "xarm", "cartridge": "cart-a", "state": "taken", "hold_tip_clearance_m": 0.0031},
    ])
    assert rex_keep.depth_clearances == {"cart-a": pytest.approx(0.0031, abs=1e-9)}

    rex_clear = run_resume([
        {"event": "depth_hold", "arm": "xarm", "cartridge": "cart-a", "state": "taken", "hold_tip_clearance_m": 0.0028},
        {"event": "depth_hold", "arm": "xarm", "cartridge": "cart-a", "state": "taken"},
    ])
    assert "cart-a" not in rex_clear.depth_clearances
    rex_clear.resource = {"id": "black", "tool": {"id": "cart-a"}}
    assert rex_clear.hold_tip_clearance_m is None


def test_b7_advisory_attempt_isolation_chained_lift_and_no_gauge_reset():
    """B7: Advisories key streak and emitted state by (op_id, attempt), survive chained lift without
    double-emitting, never combine frames across retries, and reset on missing-gauge primary DRAW frames."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.ports import Phase

    events = []
    ex = SimpleNamespace(
        event=lambda kind, text, op_id="": events.append((kind, op_id, text)),
        SKIN_TILT_RAD=float(np.radians(20.0)),
    )
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    trk._drawn_end, trk.ends, trk._fallback_req = {}, [], None
    trk._attempt = 1

    def bad():
        return {"moving": True, "phase": Phase.PHASE_DRAW, "skin_gap_m": -0.0035, "delta_clearance_m": 0.0030}

    def no_gauge():
        return {"moving": True, "phase": Phase.PHASE_DRAW}

    # (a) Two bad frames during attempt 1 emit once; after_chained_lift + 2 more drained bad frames do NOT repeat.
    trk._say(bad(), "", "s0001", 10.0, attempt=1)
    trk._say(bad(), "", "s0001", 10.2, attempt=1)
    assert len([e for e in events if "advisory" in e[2]]) == 1
    trk.after_chained_lift({"id": "s0001", "points_m": [[0.0, 0.0], [0.01, 0.0]]})
    trk._say(bad(), "", "s0001", 10.4, attempt=1)
    trk._say(bad(), "", "s0001", 10.6, attempt=1)
    assert len([e for e in events if "advisory" in e[2]]) == 1

    # (b) One delayed bad frame from attempt 2 + one bad frame from retry attempt 3 must NOT combine.
    events.clear()
    trk._say(bad(), "", "s0002", 20.0, attempt=2)
    trk._say(bad(), "", "s0002", 20.5, attempt=3)
    assert not any("advisory" in e[2] for e in events)

    # (c) bad -> no-gauge -> bad within attempt 4 resets the streak and does NOT emit.
    events.clear()
    trk._say(bad(), "", "s0003", 30.0, attempt=4)
    trk._say(no_gauge(), "", "s0003", 30.2, attempt=4)
    trk._say(bad(), "", "s0003", 30.4, attempt=4)
    assert not any("advisory" in e[2] for e in events)

    # (d) Duplicate exposure timestamp for the same (op_id, attempt) must not double-count.
    events.clear()
    trk._say(bad(), "", "s0004", 40.0, attempt=5)
    trk._say(bad(), "", "s0004", 40.0, attempt=5)
    assert not any("advisory" in e[2] for e in events)


def test_f1_supported_signed_gap_stop_preserved_at_descend_both_readers(tmp_path, monkeypatch):
    """F1: Carrying the qualified supported median into hard-stop judgment alongside the new estimate
    preserves signed 6 mm stops during DESCEND across both readers (counting each exposure at most once)
    while keeping the new estimate for logging and draw-follow."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    field = HeightField(
        extent=(-0.030, -0.030, 0.030, 0.030),
        coeffs=np.zeros((4, 4)),
        support_extent=(-0.030, -0.030, 0.002, 0.030),
    )
    surf = PageSurface(np.eye(4), field)
    angles = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    r = 0.015
    xy = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    assert int(np.count_nonzero(xy[:, 0] <= 0.002)) == 109
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)

    for sign, expected_key in ((1.0, "skin_stop_m"), (-1.0, "skin_stop_under_m")):
        h = sign * (0.008 - 0.0025 * (r / 0.015) ** 2 - 0.10 * xy[:, 0])
        ring_pts = np.column_stack([xy, h])
        frame = gauge.Frame(None, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, ring_pts)
        # Distinct second exposure shifted by 0.1 mm (past 2e-6 duplicate-exposure dedup, still <6 mm full / >6 mm supported).
        ring_pts2 = np.column_stack([xy, h + sign * 0.0001])
        frame2 = gauge.Frame(None, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, ring_pts2)
        frames = (frame, frame2)
        job = {
            "surface": surf, "used": np.eye(4), "base_from_camera": np.eye(4), "move_tcp": np.eye(4),
            "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0}, "tilt": None,
            "phase": Phase.PHASE_DESCEND, "ride_m": 0.0,
        }

        # (a) Primary reader: _attach_moving_skin -> _say -> _take_gap_stop (2-exposure debounce).
        ex = state.bare(ArmExecutor)
        state.reset(ex, state.DRAW)
        state.reset(ex, state.SKIN)
        ex.stack = {"page": {"surface": {"rigid": {
            "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 2,
        }}}}
        ex.SKIN_TILT_RAD = float(np.radians(20.0))
        ex.clock = SimpleNamespace(now=lambda: 10.0)
        ex.event = lambda *a, **k: None
        trk = track.Tracker.__new__(track.Tracker)
        trk.ex = ex
        trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
        trk.drawing_tilt_step, trk._tilt_prev = {}, {}
        trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
        trk._attempt = 1
        ex.tracker = trk

        out1: dict = {"moving": True, "phase": Phase.PHASE_DESCEND}
        track._attach_moving_skin(job, lambda f=frame: f, out1)
        assert out1["skin_gap_m"] == pytest.approx(sign * 0.0055, abs=1e-4)
        trk._say(out1, "", "s0001", 10.0, attempt=1)
        assert "_skin_gap_supported_m" not in out1
        # Single exposure must count at most once and NOT trip skin_stop_frames=2.
        assert ex._take_gap_stop(active="s0001") is None
        # Duplicate reading of the same exposure (within 2e-6 m) is deduplicated and does not trip.
        out_dup: dict = {"moving": True, "phase": Phase.PHASE_DESCEND}
        track._attach_moving_skin(job, lambda f=frame: f, out_dup)
        trk._say(out_dup, "", "s0001", 10.1, attempt=1)
        assert ex._take_gap_stop(active="s0001") is None

        out2: dict = {"moving": True, "phase": Phase.PHASE_DESCEND}
        track._attach_moving_skin(job, lambda f=frame2: f, out2)
        trk._say(out2, "", "s0001", 10.2, attempt=1)
        why = ex._take_gap_stop(active="s0001")
        assert why is not None and expected_key in why

        # (b) Positive ride (+1.0 mm) applies to supported gap too: +6.592 - 1.0 = +5.592 <= 6.0 (no over stop),
        # while -6.492 / -6.592 under-gap is unaffected by positive ride and still trips.
        ex._gap_stop_streak = (None, 0, None)
        job_ride = {**job, "ride_m": 0.001}
        for k, fr in enumerate(frames):
            out_r: dict = {"moving": True, "phase": Phase.PHASE_DESCEND}
            track._attach_moving_skin(job_ride, lambda f=fr: f, out_r)
            trk._say(out_r, "", "s0002", 11.0 + 0.2 * k, attempt=1)
        why_ride = ex._take_gap_stop(active="s0002")
        if sign > 0:
            assert why_ride is None
        else:
            assert why_ride is not None and "skin_stop_under_m" in why_ride

        # (c) Supplemental reader: _watch_skin_job -> _depth_gap_read -> _take_gap_stop.
        ex._gap_stop_streak = (None, 0, None)
        ex._ride = (None, 0.0)
        ex._writes = SimpleNamespace(submit=lambda *a, **k: None)
        ex.run_dir = tmp_path
        trk._depth_gaps = []
        trk._depth_owner = ("s0003", ex._ride)
        trk._depth_attempt = 1
        for k, fr in enumerate(frames):
            monkeypatch.setattr(track, "_gauged", lambda j, f=fr: (lambda: f))
            fut = Future()
            fut.set_result(track._watch_skin_job(job))
            trk._depth_read_phase = Phase.PHASE_DESCEND
            trk._depth_read = ("s0003", 12.0 + 0.2 * k, fut)
            trk._depth_gap_read(wait=True)
            why_sup = ex._take_gap_stop(active="s0003")
            if k == 0:
                assert why_sup is None
            else:
                assert why_sup is not None and expected_key in why_sup


def test_f2_narrow_diagonal_strip_preserves_long_axis_hard_tilt_and_guards_tcp_projection(monkeypatch):
    """F2: Keep main's qualifications for protective tilt (including curved.skin_tilt) so a real 25 deg
    slope along the long axis of a 45 deg narrow strip still trips the 20 deg stop, while applying the
    stricter 2D conditioning solely to TCP projection (noise-only strip falls back to ring median)."""
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, executor_ops, gauge, state, track
    from tatbot_session.ports import Phase

    surf = PageSurface(np.eye(4), HeightField((-0.04, -0.04, 0.04, 0.04), np.zeros((4, 4))))
    u = np.linspace(-0.008, 0.008, 200)
    v = np.where((np.arange(200) % 2) == 0, 0.0004, -0.0004)
    c, s = np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)
    center = 0.014 * np.array([-s, c])
    xy = np.column_stack([c * u - s * v, s * u + c * v]) + center
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)

    # (a) Long-axis 25 deg tilt strip (zero median height): preserves 25 deg tilt and trips 20 deg stop (1 exposure).
    z_tilt = np.tan(np.radians(25.0)) * u
    pts_tilt = np.column_stack([xy, z_tilt])
    st = curved.skin_tilt(surf, pts_tilt)
    assert st is not None and np.degrees(st) == pytest.approx(25.0, abs=0.05)

    frame_tilt = gauge.Frame(None, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, pts_tilt)
    job_tilt = {
        "surface": surf, "used": np.eye(4), "base_from_camera": np.eye(4), "move_tcp": np.eye(4),
        "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0}, "tilt": None, "phase": Phase.PHASE_DRAW,
    }
    out_tilt: dict = {"moving": True, "phase": Phase.PHASE_DRAW}
    track._attach_moving_skin(job_tilt, lambda: frame_tilt, out_tilt)
    assert np.degrees(out_tilt["skin_tilt_rad"]) == pytest.approx(25.0, abs=0.05)
    assert out_tilt["skin_gap_m"] == pytest.approx(0.0, abs=1e-4)

    ex = state.bare(executor_ops._OpsMixin)
    state.reset(ex, state.DRAW)
    state.reset(ex, state.SKIN)
    ex.SKIN_TILT_RAD = float(np.radians(20.0))
    ex.stack = {"page": {"track": {"stop_m": 0.006}, "surface": {"rigid": {"skin_stop_frames": 1}}}}
    ex.event = lambda *a, **k: None
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.correcting = True
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    ex.tracker = trk
    trk._say(out_tilt, "", "s0001", 10.0, attempt=1)
    why = ex._finished_tilt_stop(active=None)
    assert why is not None and "25.0 deg" in why

    # (b) Noise-only strip (+/-8 mm): TCP projection is still rejected and ring median is preserved.
    for sign in (1.0, -1.0):
        z_noise = sign * (0.008 + 0.17 * v)
        pts_noise = np.column_stack([xy, z_noise])
        frame_noise = gauge.Frame(None, np.array([0.0, 0.0, sign * 0.008]), np.array([0.0, 0.0, 1.0]), 0.0, pts_noise)
        _, gap_noise, _ = track._moving_skin_fit(job_tilt, lambda f=frame_noise: f)
        assert gap_noise == pytest.approx(sign * 0.008, abs=1e-4)


def test_f3_depth_outliers_cannot_authorize_tcp_projection_from_unsupported_inliers(monkeypatch):
    """F3: TCP projection guards evaluate the actual retained refit inlier set rather than raw points
    including rejected outliers, preserving the +/-8.00 mm ring median and firing the 6 mm hard stop."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge, state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    surf = PageSurface(np.eye(4), HeightField((-0.04, -0.04, 0.04, 0.04), np.zeros((4, 4))))
    c, s = np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)
    center = 0.014 * np.array([-s, c])
    u_main = np.linspace(-0.008, 0.008, 140)
    v_main = np.where((np.arange(140) % 2) == 0, 0.0004, -0.0004)
    uv_list = list(zip(u_main, v_main, strict=True))
    uv_list.extend([(0.0, 0.005), (0.008, -0.008)])
    pair_resids = [0.0] * len(uv_list)
    for u0 in np.linspace(-0.005, 0.005, 14):
        uv_list.append((u0 - 0.00008, 0.005))
        pair_resids.append(0.003)
        uv_list.append((u0 + 0.00008, 0.005))
        pair_resids.append(-0.003)
    for u0 in list(np.linspace(-0.008, -0.006, 7)) + list(np.linspace(0.006, 0.008, 7)):
        uv_list.append((u0 - 0.00008, -0.008))
        pair_resids.append(0.003)
        uv_list.append((u0 + 0.00008, -0.008))
        pair_resids.append(-0.003)
    uv = np.asarray(uv_list, float)
    res_arr = np.asarray(pair_resids, float)
    assert len(uv) == 198
    xy = np.column_stack([c * uv[:, 0] - s * uv[:, 1], s * uv[:, 0] + c * uv[:, 1]]) + center
    monkeypatch.setattr(gauge, "ring", lambda f: f.patch)

    for sign, expected_key in ((1.0, "skin_stop_m"), (-1.0, "skin_stop_under_m")):
        z = sign * (0.008 + 0.17 * uv[:, 1] + res_arr)
        pts = np.column_stack([xy, z])
        frame = gauge.Frame(None, np.array([0.0, 0.0, sign * 0.008]), np.array([0.0, 0.0, 1.0]), 0.0, pts)
        job = {
            "surface": surf, "used": np.eye(4), "base_from_camera": np.eye(4), "move_tcp": np.eye(4),
            "cal": {"tip_cam_m": [0.0, 0.0, 0.0], "offset_m": 0.0}, "tilt": None,
            "phase": Phase.PHASE_DRAW, "ride_m": 0.0,
        }
        out: dict = {"moving": True, "phase": Phase.PHASE_DRAW}
        track._attach_moving_skin(job, lambda f=frame: f, out)
        # Projection must be rejected so gap itself preserves the +/-8.00 mm ring median (not +/-5.62 mm).
        assert out["skin_gap_m"] == pytest.approx(sign * 0.008, abs=1e-4)

        ex = state.bare(ArmExecutor)
        state.reset(ex, state.DRAW)
        state.reset(ex, state.SKIN)
        ex.SKIN_TILT_RAD = float(np.radians(20.0))
        ex.stack = {"page": {"surface": {"rigid": {
            "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 1,
        }}}}
        ex.clock = SimpleNamespace(now=lambda: 10.0)
        ex.event = lambda *a, **k: None
        trk = track.Tracker.__new__(track.Tracker)
        trk.ex = ex
        trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
        trk.drawing_tilt_step, trk._tilt_prev = {}, {}
        trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
        trk._attempt = 1
        ex.tracker = trk
        trk._say(out, "", "s0001", 10.0, attempt=1)
        why = ex._take_gap_stop(active="s0001")
        assert why is not None and expected_key in why


def test_f4_non_flying_descend_and_settle_preserve_wrist_page_move_stop(tmp_path):
    """F4: Publishing true DESCEND/SETTLE phase in track.jsonl preserves the protective wrist
    displacement stop (`held` -> 30 mm move stop via _jumped) without fusing fast-motion frames."""
    from types import SimpleNamespace

    from tatbot_session import executor_ops, page_filter, state, track
    from tatbot_session.ports import Phase

    for phase in (Phase.PHASE_DESCEND, Phase.PHASE_SETTLE):
        pf = page_filter.PageFilter(stroke_stop_m=0.006)
        pf.add(1.0, np.zeros(2), np.zeros(2), check=False, rms=0.0003, markers=4)
        x_before, p_before = pf.x.copy(), pf.P.copy()

        events = []
        ex = state.bare(executor_ops._OpsMixin)
        state.reset(ex, state.DRAW)
        state.reset(ex, state.SKIN)
        ex.run_dir = tmp_path / f"p{int(phase)}"
        ex.run_dir.mkdir(exist_ok=True)
        ex.stack = {"page": {"track": {"stop_m": 0.006}}}
        ex.clock = SimpleNamespace(now=lambda: 2.5)
        ex.event = lambda kind, text, op_id="", ev=events: ev.append((kind, op_id, text))
        ex._chain_snap = pf.snapshot()
        ex._jump_seen = -np.inf

        trk = track.Tracker.__new__(track.Tracker)
        trk.ex = ex
        trk.field = pf
        trk.correcting = True
        trk.constellation = None
        trk.tracker_modes = {"wrist_tags": "fused", "constellation": "off"}
        trk._feed = lambda t: None
        trk._record = lambda *a, **k: None
        trk._viewing = False
        trk.seed_apart = frozenset()
        trk.views = []
        trk._draw_views = []
        trk._fallback_req = None
        trk.print_held, trk.printed, trk._stroke_print = [], [], {}
        trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
        trk.drawing_tilt_step, trk._tilt_prev = {}, {}
        trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
        trk._timing_applied = {}
        trk.ends, trk._drawn_end = [], {}
        ex.tracker = trk

        # (a) Benign small residual during DESCEND/SETTLE does NOT fuse into filter state x/P.
        small_row = {
            "fit": True, "accepted": True, "moving": True, "phase": phase,
            "tip_m": [0.0005, 0.0], "rms_m": 0.0004, "inliers": 4,
        }
        verdict_small = trk._log("s0001-draw-1", "s0001", np.zeros(2), np.zeros(2), 1.5, small_row)
        assert verdict_small is None
        np.testing.assert_allclose(pf.x, x_before)
        np.testing.assert_allclose(pf.P, p_before)
        assert ex._jumped({"id": "s0001"}) is None

        # (b) 30 mm lateral residual with 4 accepted markers yields `held` and trips the 6 mm move stop.
        far_row = {
            "fit": True, "accepted": True, "moving": True, "phase": phase,
            "tip_m": [0.030, 0.0], "rms_m": 0.0004, "inliers": 4,
        }
        verdict_far = trk._log("s0001-draw-2", "s0001", np.zeros(2), np.zeros(2), 2.0, far_row)
        assert verdict_far == "held"
        assert pf.jump() == pytest.approx(0.030, abs=1e-4)
        why = ex._jumped({"id": "s0001"})
        assert why is not None and "30.0 mm" in why and "stop_m" in why
        # True phase is preserved in track.jsonl.
        logged = [json.loads(line) for line in (ex.run_dir / "track.jsonl").read_text().splitlines()]
        assert logged[-1]["phase"] == int(phase)
        assert logged[-1]["field"] == "held"


def test_f5_early_take_cutoff_excludes_post_withdrawal_from_baseline_and_follow_keeps_stop(tmp_path):
    """F5: When a 100-110 s DRAW dwell window ends early at 102 s (take/cancel/lift superseding),
    a late-arriving pre-cutoff exposure (101.80 s) still qualifies for phase, trim, baseline, and follow,
    while a post-cutoff exposure (102.30 s) loses baseline/follow eligibility yet retains protective stops."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    from tatbot_motion import Trim
    from tatbot_session import state, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import Phase

    ex = state.bare(ArmExecutor)
    state.reset(ex, state.DRAW)
    state.reset(ex, state.SKIN)
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    (tmp_path / "track").mkdir(exist_ok=True)
    ex.resource = {"id": "black", "tool": {"id": "cart-a"}}
    ex.stack = {"page": {"size_m": [0.1, 0.1], "clear_m": 0.01, "surface": {"rigid": {
        "skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 1,
    }}}, "safety": {"command_delay_s": 0.0}}
    now_t = [101.8]
    ex.clock = SimpleNamespace(now=lambda: now_t[0], utc=lambda: now_t[0])
    ex.used = lambda: np.eye(4)
    ex.setup_surface = lambda: None
    ex.surface = lambda: None
    ex._curved = lambda: False
    ex._followed = lambda: np.eye(3)
    ex.skin_tilt = lambda: None
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4), arm_model=SimpleNamespace(command_delay_s=0.0))
    ex.event = lambda *a, **k: None
    ex._ride = (None, 0.0)
    ex._writes = SimpleNamespace(submit=lambda *a, **k: None)

    dwell_goal = SimpleNamespace(
        t=np.array([0.0, 10.0]),
        phase=np.array([Phase.PHASE_DRAW, Phase.PHASE_DRAW]),
        info={"trim": Trim(0.00175, ())},
    )
    lift_goal = SimpleNamespace(
        t=np.array([0.0, 2.0]),
        phase=np.array([Phase.PHASE_LIFT, Phase.PHASE_LIFT]),
        info={},
    )
    ex.io = SimpleNamespace(active=dwell_goal, active_start_s=100.0)
    ex.depth_holding = True

    trk = track.Tracker.__new__(track.Tracker)
    trk.ex, trk.cal, trk.tip_cam, trk.views = ex, {"tip_cam_m": [0, 0, 0.1]}, np.array([0, 0, 0.1]), []
    trk._draw_views, trk._grab_meta, trk._pending_meta = [], {}, {}
    trk._grab_attempt, trk._grab_ctx, trk._pending_attempt = {}, {}, {}
    trk._sent_by_start, trk._attempt = {}, 1
    trk._grabs, trk.pending, trk._grabbed, trk._count = [], [], -np.inf, iter(range(1, 30))
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk._advisory_streak, trk._advisory_said, trk._hold_clearances = {}, set(), []
    trk._timing_applied, trk._session_role, trk.constellation = {}, "wrist_1", None
    trk.tracker_modes = {"wrist_tags": "off", "constellation": "off"}
    trk.print_held, trk.printed, trk._stroke_print = [], [], {}
    trk._viewing, trk.seed_apart, trk._fallback_req = False, frozenset(), None
    trk._camera = lambda q: np.eye(4)
    trk._overhead = lambda used: None
    trk.tcp_on_print = lambda used, fk, surf=None: np.zeros(2)
    trk._attach_mount_pose = lambda job, q: None
    trk._constellation_active = lambda: False
    trk._wrist_pose_active = lambda: True
    trk.stroke_s = 0.1
    trk._depth_gaps, trk._depth_owner, trk._depth_attempt = [], ("s0001", ex._ride), 1
    ex.tracker = trk

    op = {"id": "s0001", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
    # Bind both grabs while the 100-110 s dwell is active: one acquires pre-cutoff (101.80)
    # and one acquires post-cutoff during withdrawal (102.30), both arriving/submitting AFTER early take at 102.0 s.
    f_pre, f_post = Future(), Future()
    f_pre.set_result((None, None, {}, np.zeros(7), (101.80, 101.80), None, []))
    f_post.set_result((None, None, {}, np.zeros(7), (102.30, 102.30), None, []))
    queued = []
    for fut in (f_pre, f_post):
        trk._grabs = []
        trk._grabber = SimpleNamespace(submit=lambda *a, f=fut, **k: f)
        trk._grabbed = -np.inf
        trk._queue_full_grab(op, 0.0, None)
        queued.extend(trk._grabs)
    trk._grabs = queued

    # Also queue a supplemental depth grab before take that resolves post-cutoff (102.30).
    trk._depth_ctx = trk._make_capture_ctx(None, attempt=1)
    trk._depth_grab = ({"surface": object()}, f_post)
    trk._depth_reader = SimpleNamespace(submit=lambda fn, job: (f := Future(), f.set_result((0.0, 0.0075)))[0])

    # Early take at 102.0 s cancels the dwell and starts the lift at 102.0 s.
    now_t[0] = 102.0
    trk._record_goal_sent(100.0, dwell_goal, end_s=102.0)
    ex.io.active, ex.io.active_start_s = lift_goal, 102.0

    # Pool records jobs and emits clearance 2.5 mm for pre-cutoff, 8.0 mm + 7.5 mm skin gap for post-cutoff.
    seen_jobs = []

    class _Pool:
        def submit(self, fn, job):
            seen_jobs.append(dict(job))
            f = Future()
            if job["utc"] == 101.80:
                out = {"accepted": False, "fit": False, "tip_clearance_m": 0.0025, "skin_gap_m": 0.0020}
            else:
                out = {"accepted": False, "fit": False, "tip_clearance_m": 0.0080, "skin_gap_m": 0.0075}
            track._attach_moving_meta(job, out)
            f.set_result(out)
            return f

    trk.pool = _Pool()
    now_t[0] = 102.5
    trk._take(wait=True)
    trk.drain(wait=True)

    # Pre-cutoff frame (101.80): labeled PHASE_DRAW, gets +1.75 mm trim, accepted as hold baseline & follow.
    assert seen_jobs[0]["phase"] == Phase.PHASE_DRAW
    assert seen_jobs[0]["hold_trim_m"] == pytest.approx(0.00175)
    # Post-cutoff frame (102.30): NOT PHASE_DRAW, trim is None, excluded from baseline & draw-follow.
    assert seen_jobs[1]["phase"] is None
    assert seen_jobs[1]["hold_trim_m"] is None

    # Hold baseline uses ONLY the pre-cutoff 2.5 mm sample (never the post-cutoff 8.0 mm withdrawal sample).
    clr = ex._take_hold_tip_clearance(0.00175, cartridge_id="cart-a", attempt=1)
    assert clr == pytest.approx(0.0025, abs=1e-9)

    # Draw-follow accepts ONLY the pre-cutoff sample (2.0 mm), never the post-cutoff sample (7.5 mm).
    gaps = trk.drawing_gap[("s0001", 0.0)]
    assert ex._draw_only_gaps(gaps) == pytest.approx([0.0020])
    # Protective gap stop STILL fires on the post-cutoff 7.5 mm gap!
    why = ex._take_gap_stop(active="s0001")
    assert why is not None and "skin_stop_m" in why

    # Supplemental reader also rejects post-cutoff phase (phase=None) while retaining protective stop.
    ex._gap_stop_streak = (None, 0)
    trk._depth_submit()
    assert trk._depth_read_phase is None
    trk._depth_gap_read(wait=True)
    why_sup = ex._take_gap_stop(active="s0001")
    assert why_sup is not None and "skin_stop_m" in why_sup

    # Also verify automatic superseding via _sync_active_goal (without calling _record_goal_sent explicitly).
    trk2 = track.Tracker.__new__(track.Tracker)
    ex2 = SimpleNamespace(
        io=SimpleNamespace(active=dwell_goal, active_start_s=200.0),
        stack={"safety": {"command_delay_s": 0.0}},
        kin=None,
        clock=SimpleNamespace(now=lambda: 202.0),
        depth_holding=True,
        resource={"id": "black", "tool": {"id": "cart-a"}},
    )
    trk2.ex, trk2._attempt = ex2, 1
    ctx2 = trk2._make_capture_ctx(None)
    ex2.io.active, ex2.io.active_start_s = lift_goal, 202.0
    assert trk2._capture_phase(None, 201.80, ctx2) == Phase.PHASE_DRAW
    assert trk2._capture_phase(None, 202.30, ctx2) is None
    end2 = trk2._lookup_goal_end(ctx2["start_s"])
    assert trk2._resolve_goal_trim(dwell_goal, 200.0, 0.0, 201.80, end_s=end2) == pytest.approx(0.00175)
    assert trk2._resolve_goal_trim(dwell_goal, 200.0, 0.0, 202.30, end_s=end2) is None



# --- review 3: protective decisions the moving skin-gap work must keep -------------------------------------------------
def _review3_setup(now=12.0):
    """A bare constellation executor and tracker with one locked four-marker wrist reading fused at t=1."""
    from tatbot_motion.surface import HeightField, PageSurface  # noqa: F401 - the caller's surface types
    from tatbot_session import track
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.clock = SimpleNamespace(now=lambda: now)
    ex.stack = {"page": {"source": "constellation", "track": {"stop_m": .006},
                         "surface": {"rigid": {"skin_stop_m": .0025, "skin_stop_under_m": .005}}}}
    ex._constellation_overhead_poses = lambda since: []
    ex._constellation_overhead_vouches = lambda *args, **kwargs: False
    ex.event = lambda *args: None
    tr = Tracker.__new__(Tracker)
    ex.tracker, tr.ex = tr, ex
    tr.field = PageFilter(stroke_stop_m=.006)
    tr.field.add(1., np.zeros(2), np.zeros(2), check=False, rms=.0003, markers=4)
    tr.snapshot = tr.snapshot_drawing = lambda: tr.field.snapshot()
    tr.drawing, tr.drawing_tilt, tr.drawing_gap = {}, {}, {}
    tr.drawing_tilt_step, tr._tilt_prev = {}, {}
    tr._advisory_streak, tr._advisory_said, tr._hold_clearances = {}, set(), []
    tr._attempt = 1
    tr.correcting, tr._viewing = True, False
    tr._feed = tr._record = lambda *args, **kwargs: None
    tr.tracker_modes = {"constellation": "fused", "wrist_tags": "fused"}
    ex._chain_snap = tr.field.snapshot()
    return ex, tr, track


REVIEW3_OP = {"id": "s0001", "points_m": [[0., 0.], [.025, 0.]]}


@pytest.mark.parametrize("phase", [Phase.PHASE_DESCEND, Phase.PHASE_SETTLE, Phase.PHASE_DRAW])
def test_review3_f4_a_turn_about_the_tip_stops_in_descend_and_settle_without_fusing(phase):
    """A locked four-marker solve turned 12 deg about the TCP, no lateral residual: the sheet-turn stop fires in
    DESCEND and SETTLE as it does in DRAW, and the fast phases leave the fused pose untouched."""
    ex, tr, _ = _review3_setup()
    field = tr.field
    before = (field.x.copy(), field.P.copy(), field.t, len(field.samples), list(field.recent), field.held)
    row = {"moving": True, "fit": "constellation", "inliers": 4, "rms_m": .0004, "yaw_rad": np.deg2rad(12.),
           "phase": phase}
    verdict = tr._sample(2., np.zeros(2), np.zeros(2), row, np.eye(3), True)
    why = ex._moved_under(REVIEW3_OP, 0.)
    assert why is not None and "turned" in why and "past 5 deg" in why
    if phase == Phase.PHASE_DRAW:
        assert np.degrees(field.x[2]) == pytest.approx(11.76, abs=0.05)
        return
    assert verdict == "held" and row.get("turned") is True
    np.testing.assert_array_equal(field.x, before[0])
    np.testing.assert_array_equal(field.P, before[1])
    assert (field.t, len(field.samples), list(field.recent), field.held) == before[2:]
    assert field.loose_turn is None   # judged once
    assert ex._moved_under(REVIEW3_OP, 0.) is None


@pytest.mark.parametrize("phase", [Phase.PHASE_DESCEND, Phase.PHASE_SETTLE])
def test_review3_f4_a_small_turn_in_descend_is_benign_and_unfused(phase):
    ex, tr, _ = _review3_setup()
    x0, p0 = tr.field.x.copy(), tr.field.P.copy()
    row = {"moving": True, "fit": "constellation", "inliers": 4, "rms_m": .0004, "yaw_rad": np.deg2rad(1.),
           "phase": phase}
    assert tr._sample(2., np.zeros(2), np.zeros(2), row, np.eye(3), True) is None
    assert ex._moved_under(REVIEW3_OP, 0.) is None
    np.testing.assert_array_equal(tr.field.x, x0)
    np.testing.assert_array_equal(tr.field.P, p0)
    assert getattr(tr.field, "loose_turn", None) is None and tr.field.loose is None


def _review3_ring():
    angles = np.arange(200) * 2 * np.pi / 200
    xy = .015 * np.column_stack([np.cos(angles), np.sin(angles)])
    assert np.count_nonzero(xy[:, 0] <= .002) == 109
    return xy


def _review3_skin_read(track, tr, xy, z, t):
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge

    field = HeightField(extent=(-.03, -.03, .03, .03), coeffs=np.zeros((4, 4)),
                        support_extent=(-.03, -.03, .002, .03))
    job = {"surface": PageSurface(np.eye(4), field), "used": np.eye(4), "base_from_camera": np.eye(4),
           "move_tcp": np.eye(4), "cal": {"tip_cam_m": [0., 0., 0.], "offset_m": 0.}, "tilt": None,
           "phase": Phase.PHASE_DESCEND, "ride_m": 0.}
    frame = gauge.Frame(None, np.array([0., 0., np.median(z)]), np.array([0., 0., 1.]), 0.,
                        np.column_stack((xy, z)))
    row = {"moving": True, "fit": False, "accepted": False, "phase": Phase.PHASE_DESCEND}
    track._attach_moving_skin(job, lambda: frame, row)
    tr._say(row, "", REVIEW3_OP["id"], t, attempt=1)
    assert not any(k.startswith("_") for k in row)   # the private votes never reach track.jsonl
    return row


def test_review3_f1_supported_gap_keeps_bare_skin_from_vouching_for_a_missing_print():
    """The 200/109 ring: ring median -3.750 mm (within WATCH_RISE_M), supported median -4.742 mm (past it). Three
    primary DESCEND reads with no print count 1, 2, 3 unread and stop, while the log keeps the new estimate."""
    ex, tr, track = _review3_setup()
    xy = _review3_ring()
    counts = []
    for i in range(3):
        row = _review3_skin_read(track, tr, xy, -(.00625 - .0025 - .10 * xy[:, 0]), 10 + .2 * i)
        assert row["skin_gap_m"] == pytest.approx(-.00375, abs=1e-6)   # logged and followed: the new estimate
        why = ex._moved_under(REVIEW3_OP, 0.)
        counts.append(len(ex._unread_frames(REVIEW3_OP)))
        assert bool(why) == (i == 2)
    assert counts == [1, 2, 3]
    assert "read no print under the pen" in why
    assert tr.drawing[REVIEW3_OP["id"]][-1].skin_gap_supported_m == pytest.approx(-.004742, abs=2e-6)


def test_review3_f1_bare_skin_still_vouches_when_both_estimates_lie_near_the_field():
    ex, tr, track = _review3_setup()
    xy = _review3_ring()
    for i in range(3):
        _review3_skin_read(track, tr, xy, np.full(len(xy), -.001), 10 + .2 * i)
        assert ex._moved_under(REVIEW3_OP, 0.) is None
    assert ex._unread_frames(REVIEW3_OP) == []


def test_review3_f2_a_supported_tilt_step_is_not_diluted_by_a_larger_full_ring_tilt():
    """b = 2 mm ring, ride mode, locked constellation (8 deg step limit): the supported skin tilts 0 -> 10 deg
    while the selected absolute tilt reads 9.53 -> 15.16 deg (5.63 deg). The step stop still fires."""
    ex, tr, track = _review3_setup()
    tr.constellation = SimpleNamespace()
    ex.motion = {"pen": {"mode": "ride"}}
    xy = _review3_ring()
    x = xy[:, 0]
    tilts = []
    for i, angle in enumerate((0., 10.)):
        z = np.tan(np.deg2rad(angle)) * np.minimum(x, .002) + np.tan(np.deg2rad(22.)) * np.maximum(x - .002, 0.)
        row = _review3_skin_read(track, tr, xy, z, 10 + .2 * i)
        tilts.append(np.degrees(row["skin_tilt_rad"]))
        why = ex._moved_under(REVIEW3_OP, 0.)
        assert bool(why) == (i == 1)
    assert tilts == pytest.approx([9.53, 15.16], abs=0.02)
    assert "in one step" in why and "(0.0 to 10.0 deg" in why


def _review3_hold(tr, ex, plan_t, take_s, track):
    """Run the real _hold_windows with a driver double that is taken at `take_s` and returns the drivers' ceiling
    knot; returns the capture context bound while the hold ran."""
    from tatbot_motion import Trim, compose

    ex.knot_rate, ex.depth_holding = 100, True
    ex.resource = {"id": "black", "tool": {"id": "cart-a"}}
    ex.stopping = lambda: False
    ex._approach_slide = lambda op: None
    ex._hold_ticker = ex._retarget = lambda *args: None
    ex._hold_mode = lambda: "touch"
    tr._drop_depth = lambda: None
    ex.trimmed = lambda plan, h: compose(plan, Trim(.00175, ()))
    now, bound = [100.], []
    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: now[0])

    def execute(plan, *, retarget, on_tick, should_stop):
        ex.io.active, ex.io.active_start_s = plan, 100.
        bound.append(tr._make_capture_ctx(None))
        now[0], ex._depth_keyed_m = take_s, .00175
        reached = int(np.searchsorted(plan.t, now[0] - 100.))   # arm.py / sim.py: the first knot at or after
        assert should_stop() and 100. + plan.t[reached] > take_s
        return "cancelled", reached, "stop requested"

    ex.io = SimpleNamespace(active=None, active_start_s=None, execute=execute)
    return ex._hold_windows({}, REVIEW3_OP, plan_t, 0, 10.), bound[0]


def _review3_capture(tr, ex, track, ctx, stamp):
    job = {"utc": stamp}
    tr._attach_moving_job_context(job, None, None, (stamp, stamp), None, None, REVIEW3_OP["id"], capture_ctx=ctx)
    row = {"moving": True, "fit": False, "tip_clearance_m": .008, "skin_gap_m": .003}
    track._attach_moving_meta(job, row)
    tr._hold_clearances.clear()
    tr.drawing_gap.clear()
    tr._say(row, "", REVIEW3_OP["id"], stamp, attempt=tr._attempt)
    baseline = ex._take_hold_tip_clearance(.00175, cartridge_id="cart-a", attempt=tr._attempt)
    gaps = next(iter(tr.drawing_gap.values()))
    return job, baseline, ex._draw_only_gaps(gaps), gaps


def test_review3_f5_a_100hz_take_records_its_observed_time_not_the_next_knot():
    """A real 100 Hz dwell taken at 102.001 s: the driver's ceiling index is knot 102.010, the next goal starts at
    102.050. The cutoff is 102.001: a queued exposure at 102.005 loses DRAW, trim, baseline and follow, and still
    reaches the protective gap judgment."""
    ex, tr, track = _review3_setup()
    (status, _), ctx = _review3_hold(tr, ex, line_traj(REVIEW3_OP), 102.001, track)
    assert status == "cancelled"
    assert tr._goal_end_by_start == {100.0: pytest.approx(102.001)}
    ex.io.active = SimpleNamespace(t=np.array([0., 2.]), phase=np.array([6, 6]), info={})
    ex.io.active_start_s = 102.050
    for stamp in (101.8, 102.001, 102.005, 102.020, 102.30):
        job, baseline, follow, gaps = _review3_capture(tr, ex, track, ctx, stamp)
        inside = stamp <= 102.001
        assert (job["phase"] == Phase.PHASE_DRAW) == inside
        assert (job.get("hold_trim_m") is not None) == inside
        assert (baseline, follow) == ((.008, [.003]) if inside else (None, []))
        assert [float(g) for g in gaps] == [.003]   # every exposure reaches the hard gap judgment


def test_review3_f5_a_two_knot_take_excludes_frames_before_a_later_lift(monkeypatch):
    """Planned 100-102.5 s, taken at 102.0, the lift starting at 102.5: a 102.30 exposure is not the hold's."""
    import tatbot_motion

    ex, tr, track = _review3_setup()
    plan = line_traj(REVIEW3_OP, n=2)
    plan.t = np.array([0., 2.5])
    monkeypatch.setattr(tatbot_motion, "dwell", lambda traj, *a, **k: traj)
    _, ctx = _review3_hold(tr, ex, plan, 102.0, track)
    assert tr._goal_end_by_start == {100.0: pytest.approx(102.0)}
    ex.io.active = SimpleNamespace(t=np.array([0., 2.]), phase=np.array([6, 6]), info={})
    ex.io.active_start_s = 102.5
    for stamp in (101.8, 102.30):
        job, baseline, follow, gaps = _review3_capture(tr, ex, track, ctx, stamp)
        assert (baseline, follow) == ((.008, [.003]) if stamp < 102.0 else (None, []))
        assert [float(g) for g in gaps] == [.003]


def test_review3_f5_a_chain_keeps_its_splice_knot():
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.clock = SimpleNamespace(now=lambda: 103.7)
    sent = SimpleNamespace(t=np.linspace(0., 10., 1001))
    assert ex._goal_end_s(100., sent, 250, status="chained") == pytest.approx(102.5)
    assert ex._goal_end_s(100., sent, 250, status="cancelled", stopped_s=102.493) == pytest.approx(102.493)
    assert ex._goal_end_s(100., sent, 250, status="latched") == pytest.approx(102.5)   # never past the knot
