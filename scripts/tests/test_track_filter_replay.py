"""The offline page-filter replay scorer on synthetic event streams: no recorded frame, arm or GPU."""
from __future__ import annotations

import json
import random
import sys
import types
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pytest
import track_filter_replay as scorer
from tatbot_session.page_filter import PageFilter

EPOCH = 1_900_000_000.0
TIP, AXIS = np.array([0.004, -0.002, 0.150]), np.array([0.05, -0.03, 1.0]) / np.linalg.norm([0.05, -0.03, 1.0])
OPS = [{"op": "stroke", "id": "s1", "points_m": [[-0.02, -0.01], [0.02, 0.01]]}]
FIT_S = 0.25
needs_replay = pytest.mark.skipif(not (scorer.REPO / "internal/evidence/page_replay.py").is_file(),
                                  reason="page_replay is private evidence tooling")


def foot(cam_from_print, tip=TIP, axis=AXIS):
    """Where the pen's axis through the tip meets the print's plane, written apart from the scorer's."""
    back = np.linalg.inv(cam_from_print)
    p, d = back[:3, :3] @ tip + back[:3, 3], back[:3, :3] @ axis
    return np.array([*(p[:2] - d[:2] * p[2] / d[2]), p[2]])


def tilted(deg_x: float, deg_y: float) -> np.ndarray:
    ax, ay = np.radians([deg_x, deg_y])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    return rx @ ry


def pose_reading(xy, tilt=(0.0, 0.0), tip=TIP, axis=AXIS) -> np.ndarray:
    """A print pose in the camera under which the pen's foot on the print is xy."""
    pose = np.eye(4)
    pose[:3, :3], pose[2, 3] = tilted(*tilt), 0.16
    base = foot(pose, tip, axis)[:2]
    slope = np.column_stack([foot(pose + step, tip, axis)[:2] - base for step in (_shift(0), _shift(1))])
    pose[:2, 3] = np.linalg.solve(slope, np.asarray(xy, float) - base)
    return pose


def _shift(axis: int) -> np.ndarray:
    step = np.zeros((4, 4))
    step[axis, 3] = 1.0
    return step


class World:
    """A run copy written a stop at a time, with the truth it was written from."""

    def __init__(self, path, views=(), session="wrist_1"):
        self.path, self.views, self.session = path, list(views), session
        self.track, self.ledger, self.events, self.stops, self.readings = [], [], [], {}, []
        (path / "track").mkdir(parents=True)

    def page(self, t, **fields):
        self.ledger.append({"event": "page", "t": EPOCH + t, "page": {"used": np.eye(4).tolist(), **fields}})

    def clocked(self, name, t, role=None):
        """The session's own track-readings.jsonl row of a stop's fit: its time on the session clock, its camera."""
        for row in self.ledger:
            row.setdefault("t_clock", row["t"] - EPOCH)
        stop = self.stops[name]
        self.readings.append({"ran": "session", "tracker": "wrist_tags", "mode": "fused", "t": t,
                              "count": stop.row["inliers"],
                              "value": {"frame": role or stop.camera, "matrix": stop.row["cam_from_print"]}})

    def overhead(self, t, slide):
        self.readings.append({"ran": "session", "tracker": "overhead_tags", "mode": "fused", "t": t, "count": 6,
                              "value": {"frame": "setup_page", "t0": 0.0, "t1": t, "slide_m": list(slide), "turn_rad": 0.0}})

    def stop(self, name, t, u, slid, err=(0.0, 0.0), *, tilt=(0.0, 0.0), markers=5, camera=None, frame=True,
             tip=TIP, axis=AXIS, logs_tip=True, hold=False, yaw=None, accepted=True, fit_s=FIT_S, **more):
        """One stopped reading at page point u: the print truly `slid` from the TCP there, read `err` off that.
        Its page event is logged `fit_s` after t, so a run without the session's own stamps times it at t."""
        u, slid, err = (np.asarray(v, float) for v in (u, slid, err))
        true, read = pose_reading(u + slid, tilt, tip, axis), pose_reading(u + slid + err, tilt, tip, axis)
        row = {"op": name, "op_id": "s1", "accepted": accepted, "fit": "markers", "inliers": markers, "yaw_rad": yaw,
               "ids": list(range(markers)), "rms_m": 0.0004, "fit_s": fit_s, "tcp_page_m": u.tolist(),
               "plan_end_m": None if hold else u.tolist(), "cam_from_print": read.tolist(),
               "residual_m": (slid + err).tolist(), **({"camera": camera} if camera else {}),
               **({"tip_m": foot(read, tip, axis).tolist()} if logs_tip else {}), **more}
        self.track.append(row)
        self.events.append({"kind": "page", "stamp": EPOCH + t + fit_s, "text": f"track {name}: read"})
        if frame:
            (self.path / "track" / f"{name}.png").touch()
        self.stops[name] = types.SimpleNamespace(t=EPOCH + t, u=u, true=true, read=read, row=row,
                                                 camera=camera or "wrist_1", tip=tip, axis=axis)

    def motion(self, a: str, b: str, *, camera=None, count=400, off=(0.0, 0.0, 0.0), tracker="skin_dense") -> dict:
        """The skin's true rigid motion in the camera between two stops' frames, `off` added to what it reports."""
        sa, sb = self.stops[a], self.stops[b]
        matrix = sb.true @ np.linalg.inv(sa.true)
        matrix[:3, 3] += off
        return {"tracker": tracker, "count": count, "ran": "post_run",
                "value": {"frame": camera or sa.camera, "t0": sa.t, "t1": sb.t, "matrix": matrix.tolist()}}

    def carried(self, a: str, b: str, off=(0.0, 0.0, 0.0)) -> np.ndarray:
        """The residual the anchor's reading gives at a later stop when the true motion carries its print pose."""
        sa, sb = self.stops[a], self.stops[b]
        move = sb.true @ np.linalg.inv(sa.true)
        move[:3, 3] += off
        return foot(move @ sa.read, sb.tip, sb.axis)[:2] - sb.u

    def write(self, motions=(), *, events="bag", stack=True, gauge=True, tip_in_gauge=True):
        def lines(name, rows):
            (self.path / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

        lines("track.jsonl", self.track)
        lines("ledger.jsonl", self.ledger)
        (self.path / "program.json").write_text(json.dumps({"ops": OPS}))
        if events == "bag":   # a run from before run.jsonl carried page events: its bag's, extracted
            lines("events.jsonl", self.events)
        else:   # the draw's own log: the rig stamps an ISO string, a simulator batch draw a number
            lines("run.jsonl", [{"kind": "ros_event", "event": "page", "text": e["text"], "t": e["stamp"] if events == "sim"
                                 else datetime.fromtimestamp(e["stamp"], timezone.utc).isoformat()} for e in self.events])
        if stack:   # the stack run's own: the session camera by role, and the filter's further views
            (self.path / "stack.yaml").write_text(json.dumps({"page": {
                "track": {"cameras": self.views}, **({"locate": {"camera": self.session}} if self.session else {})}}))
        if self.readings:
            lines("track-readings.jsonl", self.readings)
        out = self.path.parent / f"{self.path.name}-motions"
        out.mkdir(exist_ok=True)
        lines(out / "readings.jsonl", motions)
        (self.path.parent / "gauge.json").write_text(json.dumps(
            {"axis_cam": AXIS.tolist(), **({"tip_cam_m": TIP.tolist()} if tip_in_gauge else {})}))
        argv = [str(self.path), "--motions", str(out / "readings.jsonl"), "--out", str(self.path.parent / "out")]
        return argv + (["--gauge", str(self.path.parent / "gauge.json")] if gauge else [])


def score(argv) -> dict:
    assert scorer.main(argv) == 0
    return json.loads((scorer.Path(argv[argv.index("--out") + 1]) / scorer.OUTPUT).read_text())


def still_forearm(path) -> World:
    """One set-up of five hovers over a sheet that creeps, every reading a little off, the first the most."""
    world = World(path)
    world.page(0.0, setup_index=1)
    slides = [(0.0, 0.0), (0.0002, 0.0), (0.0004, 0.0001), (0.0006, 0.0001), (0.0008, 0.0002)]
    errors = [(0.0009, -0.0006), (0.0002, 0.0001), (-0.0003, 0.0002), (0.0001, -0.0002), (0.0002, 0.0003)]
    for k, (slid, err) in enumerate(zip(slides, errors, strict=True)):
        world.stop(f"s{k}-hover", 10.0 + 8.0 * k, (0.004 * k - 0.008, 0.002 * k), slid, err, tilt=(2.0 * k, -3.0),
                   markers=3 if k == 3 else 5, yaw={0: 0.2, 2: -0.2}.get(k))   # the tags' own read of a turn
    return world


# --- the arithmetic the scorer stands on ------------------------------------------------------------------------------
def test_tip_follows_the_pen_axis_and_a_run_gives_back_its_own_gauge_tip():
    rng = np.random.default_rng(3)
    poses = [pose_reading(rng.uniform(-0.02, 0.02, 2), rng.uniform(-12, 12, 2)) for _ in range(12)]
    for pose in poses:
        np.testing.assert_allclose(scorer.tip_on_print(pose, TIP, AXIS), foot(pose), atol=1e-12)
    normal_foot = scorer.tip_on_print(poses[0], TIP)   # without the axis: the print normal's foot, as the session's
    back = np.linalg.inv(poses[0])
    np.testing.assert_allclose(normal_foot, back[:3, :3] @ TIP + back[:3, 3], atol=1e-12)
    logged = np.array([foot(pose) for pose in poses])
    logged[4] += [0.01, -0.02, 0.0]   # one misread tip does not pull the recovered point
    tip, miss, far = scorer.gauge_tip(poses, logged, AXIS)
    assert np.linalg.norm(tip - TIP) < 2e-5 and miss < 0.01 and far < 0.05
    session = pytest.importorskip("tatbot_session.inspect")
    for axis in (AXIS, None, np.array([1.0, 0.0, 0.2])):   # the last lies past 60 deg of the normal: not followed
        np.testing.assert_allclose(scorer.tip_on_print(poses[1], TIP, axis),
                                   session.tip_on_print(poses[1], TIP, axis), atol=1e-12)


def held_copy(captures, views=("wrist_2",)) -> scorer.Copy:
    """A copy of nothing but its captures, [(stop, its row's camera, time)] in the order taken, by wrist_1."""
    taken = [scorer.Capture(place, stop, camera, t) for place, (stop, camera, t) in enumerate(captures)]
    return scorer.Copy(scorer.Path("run"), types.SimpleNamespace(views=list(views)), {}, [], Counter(), {}, {}, {},
                       taken, {}, {}, {}, "wrist_1")


def test_a_chain_runs_forward_in_time_within_one_camera_whatever_the_order_given():
    def move(camera, t0, t1, x, count=100):
        matrix = np.eye(4)
        matrix[0, 3] = x
        return scorer.Motion(camera, t0, t1, matrix, count)

    copy = held_copy([("s1", None, 1.0), ("v1", "wrist_2", 1.0), ("s2", None, 2.0), ("s3", None, 3.0),
                      ("v3", "wrist_2", 3.0), ("s4", None, 4.0)])
    at = {capture.op: capture.place for capture in copy.captures}
    given = [move("wrist_1", 1.0, 2.0, 0.001), move("wrist_1", 2.0, 3.0, 0.002), move("wrist_1", 1.0, 4.0, 0.010),
             move("wrist_1", 3.0, 4.0, 0.004), move("wrist_2", 1.0, 3.0, 0.500), move("wrist_1", 1.0, 2.0, 0.9, 5)]
    for seed in range(6):
        shuffled = given[:]
        random.Random(seed).shuffle(shuffled)
        bound, left = scorer.hops(copy, shuffled)
        carry = scorer.Carry(bound)
        assert not left and len(bound) == len(given)
        assert carry.between(at["s1"], at["s3"]) is None                       # no direct motion, one hop allowed
        found, hops = carry.between(at["s1"], at["s3"], max_hops=2)            # through the frame at 2, not wrist_2's
        assert hops == 2 and found[0, 3] == pytest.approx(0.003)
        found, hops = carry.between(at["s1"], at["s4"], max_hops=3)            # the direct one wins over a chain
        assert hops == 1 and found[0, 3] == pytest.approx(0.010)
        assert carry.between(at["s2"], at["s4"], max_hops=1) is None
        assert carry.between(at["s3"], at["s1"], max_hops=4) is None           # never backwards
        assert carry.between(at["v1"], at["v3"])[0][0, 3] == pytest.approx(0.5)
    bound, left = scorer.hops(copy, [move("wrist_1", 3.0, 1.0, 0.7), move("wrist_1", 2.0, 2.0, 0.7), *given,
                                     move("wrist_1", 1.0, 2.5, 0.7)])
    back = scorer.Carry(bound)
    assert left == {"not_forward_in_time": 2, "between_no_captures_of_a_copy": 1}
    assert back.between(at["s3"], at["s1"], max_hops=4) is None and back.between(at["s1"], at["s3"], max_hops=2)[1] == 2


def test_a_motion_is_bound_to_its_two_captures_and_runs_in_the_order_they_were_taken():
    """A motion's ends were a camera and two times, kept as a set: a capture taken later and timed where another
    stood gave that one its motion, and one timed between two earlier captures was a frame on the way from one
    to the other."""
    def move(t0, t1, x, count=100):
        matrix = np.eye(4)
        matrix[0, 3] = x
        return scorer.Motion("wrist_1", t0, t1, matrix, count)

    # `late` was captured last and is timed between the first two: its page event less a fit that ran long
    copy = held_copy([("s1", None, 1.0), ("s2", None, 2.0), ("s3", None, 3.0), ("late", None, 1.5)])
    at = {capture.op: capture.place for capture in copy.captures}
    bound, left = scorer.hops(copy, [move(1.0, 1.5, 0.3), move(1.5, 2.0, 0.3, 900), move(1.5, 3.0, 0.3, 900),
                                     move(1.0, 2.0, 0.001), move(2.0, 3.0, 0.002)])
    assert left == {"against_capture_order": 2}   # from `late` to s2 and to s3, each taken before it
    assert sorted((hop.a, hop.b) for hop in bound) == [(at["s1"], at["s2"]), (at["s1"], at["late"]), (at["s2"], at["s3"])]
    carry = scorer.Carry(bound)
    assert carry.between(at["s1"], at["s2"], max_hops=4)[0][0, 3] == pytest.approx(0.001)
    found, hops = carry.between(at["s1"], at["s3"], max_hops=4)   # through s2 alone
    assert hops == 2 and found[0, 3] == pytest.approx(0.003)
    assert carry.between(at["s1"], at["late"])[0][0, 3] == pytest.approx(0.3)   # to the late frame itself, its own
    # A hop handed over against the order is not followed either, whatever bound it.
    assert scorer.Carry([scorer.Hop(at["late"], at["s2"], move(1.5, 2.0, 0.3))]).between(at["late"], at["s2"]) is None
    # Two captures of one camera at one time: a motion there names neither, and is refused with both named.
    twice = held_copy([("s1", None, 1.0), ("s2", None, 2.0), ("s3", None, 3.0), ("again", None, 2.0),
                       ("v2", "wrist_2", 2.0)])
    for motion in (move(1.0, 2.0, 0.001), move(2.0, 3.0, 0.002)):
        with pytest.raises(ValueError, match=r"s2 and again are both wrist_1's captures at 2.000000 s \(track.jsonl "
                                             r"lines 2 and 4\).*not scored"):
            scorer.hops(twice, [motion])
    bound, left = scorer.hops(twice, [move(1.0, 3.0, 0.004)])   # a motion that names neither is bound as ever
    assert [(hop.a, hop.b) for hop in bound] == [(0, 2)] and not left
    other = scorer.Motion("wrist_2", 1.0, 2.0, np.eye(4), 100)   # the view's one capture at that time is no tie
    assert scorer.hops(twice, [other]) == ([], Counter(between_no_captures_of_a_copy=1))


def test_motion_rows_are_sorted_filtered_and_refused_when_malformed(tmp_path):
    world = still_forearm(tmp_path / "run")
    rows = [world.motion("s0-hover", "s2-hover"), world.motion("s0-hover", "s1-hover"),
            world.motion("s0-hover", "s3-hover", count=12), world.motion("s0-hover", "s4-hover", tracker="skin_sift"),
            {**world.motion("s2-hover", "s1-hover")}, {"tracker": "wrist_tags", "value": {"frame": "wrist_1"}}]
    path = tmp_path / "readings.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    motions, stars, left = scorer.load_motions([path], "skin_dense", 60)
    assert [(m.t0 - EPOCH, m.t1 - EPOCH) for m in motions] == [(10.0, 26.0), (10.0, 18.0)] and not stars
    assert left == {"below_min_matches": 1, "other_tracker_or_kind": 2, "not_forward_in_time": 1}
    bad = world.motion("s0-hover", "s1-hover")
    bad["value"]["matrix"] = [[1.0, 0.0], [0.0, 1.0]]
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="readings.jsonl:1: a motion needs"):
        scorer.load_motions([path], "skin_dense", 60)
    with pytest.raises(scorer.MissingInputError, match="no such motions file"):
        scorer.load_motions([tmp_path / "absent.jsonl"], "skin_dense", 60)


# --- the replay -------------------------------------------------------------------------------------------------------
@needs_replay
def test_each_stop_is_scored_before_anything_read_there_is_fed_and_the_summary_is_those_residuals(tmp_path, monkeypatch):
    world = still_forearm(tmp_path / "run")
    names = list(world.stops)
    argv = world.write([world.motion(names[0], name) for name in names[1:]])

    # The same replay by hand: the filter is asked for each stop before that stop's reading goes in.
    centre = np.mean(OPS[0]["points_m"], axis=0)
    kf, expected = PageFilter(centre, cameras=1), {"next": [], "next_few": []}
    for k, name in enumerate(names):
        stop = world.stops[name]
        kf.to(stop.t)
        miss = np.linalg.norm(kf.predict([stop.u], np.eye(3))[0][0] - stop.row["residual_m"])
        expected["next" if stop.row["inliers"] >= 4 else "next_few"].append(miss)
        fed = stop.row["residual_m"] if k == 0 else world.carried(names[0], name)
        # the anchor is the tags' reading whole, its turn too; a reading made from motion offers none
        yaw = stop.row["yaw_rad"] if k == 0 and stop.row["inliers"] >= 3 else None
        kf.add(stop.t, stop.u, fed, True, rms=0.0004, markers=stop.row["inliers"], follow=np.eye(3), camera=0,
               yaw=yaw)

    calls = []

    def spied(name, real):
        def spy(self, *args, **kw):
            calls.append((name, self.t if name == "predict" else args[0]))
            return real(self, *args, **kw)
        return spy

    for method in ("predict", "add"):
        monkeypatch.setattr(PageFilter, method, spied(method, getattr(PageFilter, method)))
    payload = score(argv)
    for stop in world.stops.values():
        asked = [i for i, call in enumerate(calls) if call == ("predict", stop.t)]
        taken = [i for i, call in enumerate(calls) if call == ("add", stop.t)]
        # the six variants and the run's own filter, replayed for the ink score
        assert len(asked) == len(scorer.VARIANTS) + 1 and taken and max(asked) < min(taken)

    run = payload["per_run"]["run"]
    assert run["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 4, "made": 4} and run["hops"] == {"1": 4}
    for metric, misses in expected.items():
        got = run["scores"]["skin_alone"][metric]
        mm = np.array(misses) * 1e3
        assert got["n"] == len(mm) and got["median_mm"] == pytest.approx(np.median(mm), abs=1e-9)
        assert got["rms_mm"] == pytest.approx(np.sqrt(np.mean(mm ** 2)), abs=1e-9)
        assert got["p90_mm"] == pytest.approx(np.percentile(mm, 90), abs=1e-9)
    assert payload["pooled"]["skin_alone"] == run["scores"]["skin_alone"]
    assert run["residuals_mm"]["skin"] == run["residuals_mm"]["skin_alone"]   # no overhead was recorded to tell them apart
    assert run["residuals_mm"]["skin_alone"]["next"] == pytest.approx(np.array(expected["next"]) * 1e3, abs=1e-9)
    assert payload["pooled"]["tags"]["next"]["n"] == 4 and payload["pooled"]["tags"]["next_few"]["n"] == 1
    assert payload["pooled"]["skin"]["ink"] == {"n": 0, "median_mm": None, "rms_mm": None, "p90_mm": None}
    # Every reading made from motion inherits the anchor's 1.1 mm misread; the tags' own readings do not.
    assert payload["pooled"]["skin_alone"]["next"]["median_mm"] > payload["pooled"]["tags"]["next"]["median_mm"]
    assert np.median(run["skin_vs_tag_mm"]) == pytest.approx(1.2, abs=0.3)
    gauge = run["gauge"]["wrist_1"]   # the tip the first anchor's reading gives, good for every later one
    assert gauge["tip_source"] == scorer.TIPS["prefix"] and gauge["tip_readings"] == 1
    assert gauge["tip_miss_p90_mm"] < 1e-6 and gauge["tip_later_p90_mm"] < 1e-6 and gauge["tip_from_file_mm"] < 1e-6
    assert not any("logged tips only to" in m for m in run["missing"])
    assert run["camera"] == "wrist_1" and run["camera_stated_by"] == {"wrist_1": ["stack.yaml's page.locate.camera"]}


@needs_replay
def test_a_stop_changes_no_score_but_its_own(tmp_path):
    residuals = []
    for name, off, read in (("true", (0.0, 0.0, 0.0), None), ("wild", (0.05, 0.0, 0.0), [0.03, -0.02])):
        world = still_forearm(tmp_path / name / "run")
        names = list(world.stops)
        if read:   # the last stop's tag reading and the motion to its frame are both far out
            world.track[-1]["residual_m"] = read
        motions = [world.motion(names[0], n, off=off if n == names[-1] else (0.0, 0.0, 0.0)) for n in names[1:]]
        residuals.append(score(world.write(motions))["per_run"]["run"]["residuals_mm"])
    for variant in scorer.VARIANTS:
        true, wild = residuals[0][variant], residuals[1][variant]
        assert len(true["next"]) == 4 and true["next"][:-1] == wild["next"][:-1] and true["next_few"] == wild["next_few"]
        assert wild["next"][-1] > 20.0 > 5.0 > true["next"][-1]   # the far tag reading is what the last score sees


@needs_replay
def test_a_retried_stop_is_its_final_capture_and_a_rejected_one_anchors_nothing(tmp_path):
    world = World(tmp_path / "run")
    world.page(0.0, setup_index=1)
    world.stop("a-hover", 10.0, (0.0, 0.0), (0.0, 0.0), accepted=False)     # its frame holds a rejected capture
    world.stop("b-hover", 20.0, (0.0, 0.0), (0.0, 0.0), (0.0030, 0.0))      # written over by the retry below
    first = world.stops["b-hover"]
    world.stop("b-hover", 24.0, (0.0, 0.0), (0.0, 0.0), (0.0005, 0.0))
    world.stop("c-hover", 30.0, (0.002, 0.0), (0.0001, 0.0))
    retry = world.stops["b-hover"]
    stale = {"tracker": "skin_dense", "count": 400, "value": {
        "frame": "wrist_1", "t0": first.t, "t1": world.stops["c-hover"].t,
        "matrix": (world.stops["c-hover"].true @ np.linalg.inv(first.true) + _shift(0) * 0.05).tolist()}}
    run = score(world.write([world.motion("b-hover", "c-hover"), stale]))["per_run"]["run"]
    assert run["left_out"] == {"rejected_final_capture": 1} and run["stored"] == {"wrist_1": 2}
    assert run["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 1, "made": 1}
    # c is carried from the retry's reading (0.5 mm off), at the retry's time: not the first try's 3 mm, nor its motion
    assert run["skin_vs_tag_mm"] == pytest.approx([np.linalg.norm(world.carried("b-hover", "c-hover")
                                                                 - world.stops["c-hover"].row["residual_m"]) * 1e3])
    assert run["skin_vs_tag_mm"][0] == pytest.approx(0.5, abs=0.01) and retry.t == EPOCH + 24.0


@needs_replay
def test_stop_times_come_from_the_bag_or_from_the_draws_own_log_alike(tmp_path):
    pooled = {}
    for events in ("bag", "rig", "sim"):
        world = still_forearm(tmp_path / events / "run")
        names = list(world.stops)
        payload = score(world.write([world.motion(names[0], name) for name in names[1:]], events=events))
        assert payload["per_run"]["run"]["counts"]["made"] == 4   # every motion found its two frames by their times
        held = payload["per_run"]["run"]["inputs"]
        assert (held["events.jsonl"], held["run.jsonl"]) == ((True, False) if events == "bag" else (False, True))
        pooled[events] = [payload["pooled"][v]["next"]["median_mm"] for v in scorer.VARIANTS]
    assert pooled["rig"] == pytest.approx(pooled["bag"], abs=1e-6) and pooled["sim"] == pytest.approx(pooled["bag"], abs=1e-6)


@needs_replay
def test_two_copies_on_one_clock_take_only_their_own_motions(tmp_path, capsys):
    worlds, rows = [], []
    for name, err in (("first", (0.0, 0.0)), ("second", (0.0, 0.0))):
        world = World(tmp_path / name)
        world.page(0.0, setup_index=1)
        for k in range(3):   # the second copy's skin moves 3 mm a stop more than the first's between the same times
            world.stop(f"s{k}-hover", 10.0 + 10.0 * k, (0.002 * k, 0.0), (0.003 * k * (name == "second"), 0.0), err)
        argv = world.write()
        rows += [{**world.motion("s0-hover", f"s{k}-hover", count=400 + 100 * (name == "second")), "run": name}
                 for k in (1, 2)]
        worlds.append(world)
    motions = tmp_path / "both.jsonl"
    motions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    argv = [str(tmp_path / "first"), str(tmp_path / "second"), "--motions", str(motions), "--gauge",
            str(tmp_path / "gauge.json"), "--out", str(tmp_path / "out")]
    for run in score(argv)["per_run"].values():   # each made reading agrees with its own run's tags
        assert run["counts"]["made"] == 2 and max(run["skin_vs_tag_mm"]) < 1e-6
    motions.write_text("".join(json.dumps({k: v for k, v in row.items() if k != "run"}) + "\n" for row in rows))
    capsys.readouterr()
    assert scorer.main(argv) == 1 and "name no run to tell them apart" in capsys.readouterr().err
    assert scorer.main([argv[0], *argv[2:]]) == 0   # one copy at a time, unnamed rows are matched by time as before


@needs_replay
def test_ink_is_scored_as_the_replay_scores_its_own_filter(tmp_path):
    world = still_forearm(tmp_path / "run")
    names = list(world.stops)
    world.events.append({"kind": "page", "stamp": EPOCH + 44.0, "text": "track: s1 corrected +0.40 -0.10 mm"})
    world.stop("s1", 60.0, OPS[0]["points_m"][-1], (0.0009, 0.0002), (0.0001, 0.0))
    world.track[-1]["off_plan_m"] = [0.0003, -0.0002]
    argv = world.write([world.motion(names[0], name) for name in names[1:]])
    residuals = score(argv)["per_run"]["run"]["residuals_mm"]
    pr, _ = scorer._modules(scorer.REPO)
    own = pr.replay(pr.Run(world.path, None), pr.makers())
    assert len(own["filter"]["ink"]) == 1 and residuals["tags"]["ink"] == pytest.approx(np.array(own["filter"]["ink"]) * 1e3)
    assert residuals["tags"]["next"] == pytest.approx(np.array(own["filter"]["next"]) * 1e3)
    assert residuals["anchor"]["ink"] != pytest.approx(residuals["tags"]["ink"])   # the variants' own corrections


def moved_forearm(path) -> World:
    """Two set-ups. In the first the sheet is carried (a retrack) and then followed; each stop reads its own error."""
    world = World(path)
    carry = {"t": EPOCH + 30.0, "move": [[1, 0, 0.004], [0, 1, 0], [0, 0, 1]], "located": [0.0, 0.0, 0.0]}
    slid = np.eye(4)
    slid[0, 3] = 0.002
    world.page(0.0, setup_index=1)
    world.stop("a1-hover", 10.0, (0.0, 0.0), (0.0, 0.0), (0.0010, 0.0))
    world.stop("a2-hover", 20.0, (0.004, 0.0), (0.0002, 0.0), (0.0, 0.0))
    world.page(30.0, setup_index=1, retracked=[carry])
    world.stop("b1-hover", 40.0, (0.0, 0.004), (0.004, 0.0), (0.0, -0.0020))
    world.stop("b2-hover", 50.0, (0.004, 0.004), (0.0041, 0.0), (0.0, 0.0))
    world.page(60.0, setup_index=1, retracked=[carry], followed=[{"t": EPOCH + 60.0}], slid=slid.tolist())
    world.stop("c1-hover", 70.0, (0.0, 0.008), (0.006, 0.0), (0.0, 0.0030))
    world.stop("c2-hover", 80.0, (0.004, 0.008), (0.0061, 0.0), (0.0, 0.0))
    world.page(90.0, setup_index=2)
    world.stop("d1-hover", 100.0, (0.0, 0.0), (0.0, 0.001), (-0.0040, 0.0))
    world.stop("d2-hover", 110.0, (0.004, 0.0), (0.0, 0.0011), (0.0, 0.0))
    return world


@needs_replay
@pytest.mark.parametrize("reset, anchors", [("move", {"b2": "b1", "c2": "c1", "d2": "d1", "a2": "a1"}),
                                            ("setup", {"b1": "a1", "b2": "a1", "c1": "a1", "c2": "a1", "a2": "a1",
                                                       "d2": "d1"})])
def test_the_anchor_starts_again_at_each_set_up_and_at_each_move(tmp_path, reset, anchors):
    world = moved_forearm(tmp_path / "run")
    names = list(world.stops)
    # Every forward pair is on offer, the ones across a move and across the set-ups too.
    motions = [world.motion(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    argv = [*world.write(motions), "--reset", reset]
    args = scorer.build_parser().parse_args(argv)
    copy = scorer.read_copy(world.path, *scorer._modules(scorer.REPO), args)
    copy.camera = scorer.session_camera(copy, None)
    run = copy.run
    stored, left = scorer.stored_readings(copy)
    spans = list(scorer.anchored(run, stored, reset, copy.moves))
    gauge, _ = scorer.camera_gauges(run, stored, {None: {"axis_cam": AXIS.tolist()}}, "prefix", spans)
    bound, against = scorer.hops(copy, scorer.load_motions(args.motions, "skin_dense", 60)[0])
    made, why, counts, _ = scorer.skin_readings(spans, scorer.Carry(bound), gauge, 1)
    assert not against
    rows = {r["op"].removesuffix("-hover"): r for r in run.rows}
    assert {name for name, r in rows.items() if id(r) in made} == set(anchors) and not left
    for name, anchor in anchors.items():   # carried from its own stretch's anchor, whose misread it inherits
        np.testing.assert_allclose(made[id(rows[name])], world.carried(f"{anchor}-hover", f"{name}-hover"), atol=1e-9)
    reasons = {name: why[id(r)] for name, r in rows.items() if id(r) in why}
    assert reasons == ({"a1": "setup", "b1": "retracked", "c1": "followed", "d1": "setup"} if reset == "move"
                       else {"a1": "setup", "d1": "setup"})
    payload = score(argv)
    assert payload["reset"] == reset and payload["per_run"]["run"]["setups"] == 2
    assert payload["per_run"]["run"]["counts"]["anchors"] == len(reasons)
    assert payload["per_run"]["run"]["counts"]["made"] == len(anchors)
    # Stopping at the moves keeps b1's 2 mm and c1's 3 mm misreads out of a1's stretch and a1's 1 mm out of theirs.
    assert payload["pooled"]["anchor"]["next"]["n"] == payload["pooled"]["skin"]["next"]["n"] == 8


@needs_replay
def test_two_cameras_keep_their_own_anchors_motions_and_gauges_in_any_row_order(tmp_path):
    other_tip = TIP + [0.03, 0.001, -0.004]
    payloads = []
    for seed in (None, 1, 2):
        world = World(tmp_path / str(seed) / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        for k, err in enumerate([(0.0008, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]):
            u, slid = (0.003 * k, 0.001 * k), (0.0001 * k, 0.0)
            world.stop(f"s{k}-hover", 10.0 + 10.0 * k, u, slid, err, tilt=(k, 2.0))
            world.stop(f"s{k}-hover-wrist_2", 10.3 + 10.0 * k, u, slid, (-err[0], 0.0005 if k == 0 else 0.0), tilt=(-2.0, k),
                       camera="wrist_2", tip=other_tip)
        one, two = [n for n in world.stops if "wrist" not in n], [n for n in world.stops if "wrist" in n]
        motions = [world.motion(one[0], one[1]), world.motion(one[1], one[2]), world.motion(one[0], one[3]),
                   *(world.motion(two[0], n) for n in two[1:]),
                   # wrist_2's motion offered between the session camera's frame times must not carry its print
                   {**world.motion(one[0], one[2], off=(0.2, 0.0, 0.0)), "value": {
                       **world.motion(one[0], one[2], off=(0.2, 0.0, 0.0))["value"], "frame": "wrist_2"}}]
        if seed is not None:
            random.Random(seed).shuffle(motions)
        argv = world.write(motions)
        gauge_2 = tmp_path / str(seed) / "gauge-2.json"
        gauge_2.write_text(json.dumps({"axis_cam": AXIS.tolist()}))
        argv += ["--gauge", f"wrist_2={gauge_2}", "--max-hops", "2"]
        payloads.append(score(argv))
        run = payloads[-1]["per_run"]["run"]
        assert run["stored"] == {"wrist_1": 4, "wrist_2": 4}
        assert run["counts"] == {"anchors": 2, "anchor_setup": 2, "framed": 6, "made": 6} and run["hops"] == {"1": 5, "2": 1}
        np.testing.assert_allclose(run["gauge"]["wrist_2"]["tip_cam_m"], other_tip, atol=1e-9)
        np.testing.assert_allclose(run["gauge"]["wrist_1"]["tip_cam_m"], TIP, atol=1e-9)
        # each made reading sits its own camera's anchor misread from the tag reading: 0.8 mm, and 0.94 for wrist_2
        assert sorted(np.round(run["skin_vs_tag_mm"], 2)) == pytest.approx([0.8] * 3 + [0.94] * 3, abs=0.02)
        assert run["scores"]["tags"]["next"]["n"] == 4   # the session camera's stops alone are scored
    assert payloads[0]["pooled"] == payloads[1]["pooled"] == payloads[2]["pooled"]
    assert payloads[0]["per_run"]["run"]["skin_vs_tag_mm"] == payloads[1]["per_run"]["run"]["skin_vs_tag_mm"]


# --- what a run copy may lack -----------------------------------------------------------------------------------------
@needs_replay
def test_missing_historical_inputs_are_named_and_cost_only_what_needs_them(tmp_path, capsys):
    world = still_forearm(tmp_path / "bare" / "run")
    names = list(world.stops)
    world.stop("s5-draw-1", 55.0, (0.0, 0.0), (0.0, 0.0), frame=False)   # read while drawing: no frame kept
    motions = [world.motion(names[0], name) for name in names[1:]]
    bare = [*world.write(motions, stack=False, gauge=False), "--camera", "wrist_1"]
    payload = score(bare)
    run = payload["per_run"]["run"]
    assert run["inputs"]["overhead"] is None and run["inputs"]["frames"] == 5 and not run["inputs"]["bag"]
    text = " | ".join(run["missing"])
    for phrase in ("no overhead marker feed", "no stack.yaml", "no track-readings.jsonl", "no gauge calibration"):
        assert phrase in text
    assert run["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 4, "no_gauge": 4}
    assert run["left_out"] == {"no_stored_frame": 1} and run["skin_vs_tag_mm"] == []
    assert run["scores"]["skin"] == run["scores"]["anchor"] == run["scores"]["anchor_alone"]
    assert run["scores"]["tags"]["next"]["n"] == 5 and run["scores"]["tags_framed"]["next"]["n"] == 5
    assert "missing: no gauge calibration" in capsys.readouterr().out
    for frame in (world.path / "track").iterdir():   # a copy without its frames cannot say which stops kept one
        frame.unlink()
    bare = score(bare)["per_run"]["run"]
    assert "no track/ frames" in " | ".join(bare["missing"]) and bare["stored"] == {"wrist_1": 6} and not bare["left_out"]

    # A gauge file's own tip stands in where a run's readings logged none; with neither, no reading is made.
    for held, source in ((True, "the calibration file"), (False, None)):
        world = still_forearm(tmp_path / f"tip-{held}" / "run")
        for row in world.track:
            del row["tip_m"]
        run = score(world.write([world.motion(names[0], n) for n in names[1:]], tip_in_gauge=held))["per_run"]["run"]
        assert run["counts"].get("made", 0) == (4 if held else 0)
        assert (run["gauge"]["wrist_1"]["tip_source"] == source) if held else ("log no tip_m" in run["missing"][-1])

    # Without a time for any stop, or a layout to read a bag's marker corners against, nothing is scored or written.
    for name, change, message in (
            ("no-events", lambda w: (w.path / "events.jsonl").unlink(), "neither run.jsonl nor events.jsonl"),
            ("no-ledger", lambda w: (w.path / "ledger.jsonl").unlink(), "no ledger.jsonl"),
            ("no-page", lambda w: (w.path / "overhead.jsonl").write_text("{}\n"), "page.json"),
            ("no-setup", lambda w: (w.path / "ledger.jsonl").write_text(""), "records no set-up")):
        world = still_forearm(tmp_path / name / "run")
        argv = world.write()
        change(world)
        assert scorer.main(argv) == 1 and message in capsys.readouterr().err
        assert not (tmp_path / name / "out" / scorer.OUTPUT).exists()
    # A further camera's readings with no stack.yaml to name it would be fed and scored as the session camera's.
    world = still_forearm(tmp_path / "view" / "run")
    world.stop("s0-hover-wrist_2", 10.3, (0.0, 0.0), (0.0, 0.0), camera="wrist_2")
    assert scorer.main(world.write(stack=False)) == 1 and "no stack.yaml here names" in capsys.readouterr().err
    # Malformed arguments and files end in one line, not a traceback.
    world = still_forearm(tmp_path / "bad" / "run")
    argv = world.write()
    for extra, message in ((["--filter", "[1]"], "JSON object"), (["--filter", '{"no_such_keyword": 1}'], "no_such_keyword")):
        assert scorer.main([*argv, *extra]) == 1 and message in capsys.readouterr().err
    rows = scorer.Path(argv[argv.index("--motions") + 1])
    for line in ("7", '{"tracker": "skin_dense", "value": 3}'):
        rows.write_text(line + "\n")
        assert scorer.main(argv) == 1 and "readings.jsonl:1: a reading row is an object" in capsys.readouterr().err
    rows.write_text("")
    (world.path / "stack.yaml").write_text("page: [unclosed")
    assert scorer.main(argv) == 1 and "cannot read this copy" in capsys.readouterr().err
    (world.path / "stack.yaml").unlink()
    (world.path / "ledger.jsonl").write_text(json.dumps({"event": "page", "t": EPOCH, "page": {}}) + "\n")
    assert scorer.main(argv) == 1 and "cannot read this copy (KeyError" in capsys.readouterr().err
    assert not (tmp_path / "bad" / "out" / scorer.OUTPUT).exists()
    # A page that logs the tip on its curved skin: the recovered tip no longer gives the tips back, and that is said.
    world = still_forearm(tmp_path / "curved" / "run")
    for k, row in enumerate(world.track):
        row["tip_m"][0] += 0.0008 * (-1) ** k
    argv = world.write([world.motion(names[0], n) for n in names[1:]])
    curved = score(argv)["per_run"]["run"]   # the tip frozen at the first anchor is off every later logged one
    assert curved["gauge"]["wrist_1"]["tip_miss_p90_mm"] < 1e-6 < scorer.TIP_MISS_MM < curved["gauge"]["wrist_1"]["tip_later_p90_mm"]
    assert "gives back the logged tips only to" in curved["missing"][-1]
    curved = score([*argv, "--tip", "run"])["per_run"]["run"]
    assert curved["gauge"]["wrist_1"]["tip_miss_p90_mm"] > scorer.TIP_MISS_MM
    assert "gives back the logged tips only to" in curved["missing"][-1]
    argv = still_forearm(tmp_path / "public" / "run").write()
    assert scorer.main([*argv, "--dev", str(tmp_path)]) == 1 and "private evidence tooling" in capsys.readouterr().err
    assert scorer.main(argv[:1] + argv[3:]) == 1 and "--motions" in capsys.readouterr().err
    assert scorer.main([*argv[:-4], "--out", str(scorer.REPO / "out")]) == 1 and "outside the checkout" in capsys.readouterr().err


@needs_replay
def test_the_recorded_overhead_feed_and_the_opencv_versions_reach_the_summary(tmp_path, monkeypatch):
    world = still_forearm(tmp_path / "run")
    names = list(world.stops)
    for row in world.ledger:
        row["t_clock"] = row["t"] - EPOCH
    argv = world.write([world.motion(names[0], name) for name in names[1:]])
    context = {"surface": "human_skin", "site": "forearm", "contact": "hover", "tool": None}
    (world.path / "track-readings.jsonl").write_text("".join(json.dumps({
        "ran": "session", "tracker": "overhead_tags", "mode": "fused", "t": 12.0 + 8.0 * k, "count": 6, "context": context,
        "value": {"frame": "setup_page", "t0": 0.0, "t1": 12.0 + 8.0 * k, "slide_m": [0.0002 * (k + 1), 0.0],
                  "turn_rad": 0.0}}) + "\n" for k in range(4)))
    (world.path.parent / "run-motions" / "scoreboard.json").write_text(json.dumps({"opencv_version": "4.10.0"}))
    session = (world.path / "track-readings.jsonl").read_text()
    (world.path / "track-readings.jsonl").write_text(session.replace('"session"', '"sim_model"'))
    modelled = score(argv)["per_run"]["run"]   # rows the session did not write are no feed the replay takes
    assert modelled["inputs"]["overhead"] is None and any("no overhead marker feed" in m for m in modelled["missing"])
    (world.path / "track-readings.jsonl").write_text(session)
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(__version__="5.0.0-test"))
    payload = score(argv)
    run = payload["per_run"]["run"]
    assert run["inputs"]["overhead"] == "track-readings.jsonl" and not any("overhead" in m for m in run["missing"])
    assert run["scores"]["anchor"]["next"] != run["scores"]["anchor_alone"]["next"]   # the overhead's moves were fed
    assert run["counts"]["made"] == 4
    motions = argv[argv.index("--motions") + 1]
    assert payload["opencv_version"] == {"runtime": "5.0.0-test", "motions": {motions: "4.10.0"}}
    assert payload["motion_source"] == [motions] and payload["seed"] is None
    assert payload["filter_revision"] == scorer._revision(scorer.REPO) and scorer._revision(tmp_path) is None
    monkeypatch.setitem(sys.modules, "cv2", None)   # no OpenCV here: the summary says so rather than guess
    assert score(argv)["opencv_version"]["runtime"] is None


@needs_replay
def test_frames_are_matched_from_each_anchor_and_the_star_scores_again_from_its_file(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    import track_replay
    from test_track_replay import _projected_dense_matcher, _write_synthetic_run

    run = tmp_path / "run"
    run.mkdir()
    m_true, cfp_a, cfp_b = _write_synthetic_run(cv2, run)
    rows = [json.loads(line) for line in (run / "track.jsonl").read_text().splitlines()]
    tip = np.array([0.0, 0.0, 0.150])
    for row, pose in zip(rows, (cfp_a, cfp_b), strict=True):
        at = foot(pose, tip, AXIS)
        row.update(op_id="s1", inliers=4, rms_m=0.0004, plan_end_m=[0.0, 0.0], tip_m=at.tolist(),
                   residual_m=at[:2].tolist())
    (run / "track.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "ledger.jsonl").write_text(json.dumps({"event": "page", "t": 900.0, "page": {"used": np.eye(4).tolist()}}) + "\n")
    (run / "program.json").write_text(json.dumps({"ops": OPS}))
    gauge = tmp_path / "gauge.json"
    gauge.write_text(json.dumps({"axis_cam": AXIS.tolist(), "tip_cam_m": tip.tolist()}))
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: _projected_dense_matcher(m_true))
    out = tmp_path / "out"
    star = score([str(run), "--frames", "--gauge", str(gauge), "--out", str(out), "--seed", "0"])
    kept, made = [json.loads(line) for line in (out / scorer.STAR).read_text().splitlines()]
    assert kept["run"] == "run" and kept["star"]["reset"] == "move" and len(kept["star"]["anchors"]) == 1
    assert set(kept["star"]["frames"].values()) == {"wrist_1"} and len(kept["star"]["frames"]) == 2
    assert made["run"] == "run" and made["count"] >= 300
    assert made["value"]["t0"] == pytest.approx(1000.0) and made["value"]["t1"] == pytest.approx(1015.0)
    np.testing.assert_allclose(made["value"]["matrix"], m_true, atol=2e-4)
    report = star["per_run"]["run"]
    assert report["counts"]["made"] == 1 and max(report["skin_vs_tag_mm"]) < 0.1
    assert star["motion_source"] == "frames" and star["opencv_version"]["runtime"] == cv2.__version__
    again = score([str(run), "--motions", str(out / scorer.STAR), "--gauge", str(gauge), "--out", str(tmp_path / "again")])
    assert again["pooled"] == star["pooled"]
    assert again["opencv_version"]["motions"] == {str(out / scorer.STAR): cv2.__version__}
    # no stack.yaml here: the frames' capture serials say whose they are, and a --camera against them is refused
    assert again["per_run"]["run"]["camera_stated_by"] == {"wrist_1": ["its frames' capture serials"]}
    assert scorer.main([str(run), "--motions", str(out / scorer.STAR), "--gauge", str(gauge), "--camera", "wrist_2",
                        "--out", str(tmp_path / "other")]) == 1


# --- what the cross-vendor review of the first scorer found ----------------------------------------------------------
def next_scores(argv) -> dict:
    """{variant: its `next` residuals in stop order}, as written."""
    return {name: got["next"] for name, got in score(argv)["per_run"]["run"]["residuals_mm"].items()}


@needs_replay
def test_a_later_logged_tip_changes_no_earlier_score(tmp_path, capsys):
    """The pen tip was fitted to every reading of the run, so a tip logged at the last stop moved earlier ones."""
    argv = {}
    for name, off in (("as-logged", 0.0), ("last-tip-moved", 0.00015)):
        world = still_forearm(tmp_path / name / "run")
        names = list(world.stops)
        world.track[-1]["tip_m"][0] += off          # the last stop's logged tip, and the residual it gave
        world.track[-1]["residual_m"][0] += off
        argv[name] = world.write([world.motion(names[0], n) for n in names[1:]])
    for tip in ((), ("--tip", "file")):   # frozen at the first anchor, or the calibration file's: bit for bit
        logged, moved = (next_scores([*argv[name], *tip]) for name in ("as-logged", "last-tip-moved"))
        for variant in scorer.VARIANTS:
            assert logged[variant][:-1] == moved[variant][:-1], (variant, tip)
        assert logged["tags"][-1] != moved["tags"][-1]   # the last stop's own
    # --tip run is the earlier fit, kept to reproduce it: it does leak, and every summary of it says so
    scores = {name: (score([*args, "--tip", "run"]),) for name, args in argv.items()}
    whole = [got["per_run"]["run"] for *_, got in scores.values()]
    assert whole[0]["residuals_mm"]["skin_alone"]["next"][:-1] != whole[1]["residuals_mm"]["skin_alone"]["next"][:-1]
    for run in whole:
        assert run["gauge"]["wrist_1"]["tip_source"] == scorer.TIPS["run"] and run["gauge"]["wrist_1"]["tip_readings"] == 5
        assert any("fitted to the readings it is scored against" in m for m in run["missing"])
    assert scores["as-logged"][0]["tip"] == "run" and "fitted to the readings it is scored against" in capsys.readouterr().out


def two_views(path, late=(0.0, 0.0), retry=(0.0, 0.0)) -> World:
    """Four stops read by two cameras without the session's own stamps. Each view's event is logged 10 ms after the
    session camera's and its fit took 20 ms longer, so it is timed 10 ms ahead of the reading it was taken after.
    The third stop is retried. `late` is the second stop's view's misread, `retry` the retry's view's."""
    world = World(path, views=["wrist_2"])
    world.page(0.0, setup_index=1)
    for k, t in enumerate((10.0, 20.0, 30.0, 34.0, 44.0)):
        name, u = f"s{min(k, 2) if k < 4 else 3}-hover", (0.003 * k, 0.001 * k)
        world.stop(name, t, u, (0.0001 * k, 0.0), tilt=(k, 2.0))
        world.stop(f"{name}-wrist_2", t - 0.01, u, (0.0001 * k, 0.0), {1: late, 3: retry}.get(k, (0.0, 0.0)),
                   tilt=(-2.0, k), camera="wrist_2", tip=TIP + [0.03, 0.001, -0.004], fit_s=FIT_S + 0.02)
    return world


@needs_replay
def test_a_view_timed_ahead_of_its_stop_is_fed_after_that_stop_is_scored(tmp_path):
    """A stop's view could be timed before the session camera's reading of the same capture and fed before it."""
    got = {name: next_scores(two_views(tmp_path / name / "run", **change).write())
           for name, change in (("clean", {}), ("late", {"late": (0.003, 0.0)}), ("retry", {"retry": (0.003, 0.0)}))}
    pr, _ = scorer._modules(scorer.REPO)
    rows = pr.Run(tmp_path / "late" / "run", None).rows
    assert [r["t"] < rows[2 * k]["t"] for k, r in enumerate(rows[1::2])] == [True] * 5   # each view timed ahead
    for variant in ("tags", "tags_framed"):
        clean, late, retry = (got[name][variant] for name in ("clean", "late", "retry"))
        assert len(clean) == 5
        assert late[:2] == clean[:2] and late[2] != clean[2]       # the second stop's view: not its own stop's score
        assert retry[:4] == clean[:4] and retry[4] != clean[4]     # nor the retry's view the retry's
    # The same by hand: each stop asked of a filter that has neither of its readings, then both fed at their times.
    kf, expected = PageFilter(np.mean(OPS[0]["points_m"], axis=0), cameras=2), []
    for first, view in zip(rows[::2], rows[1::2], strict=True):
        ahead = kf.snapshot()
        ahead.to(first["t"])
        expected.append(np.linalg.norm(ahead.predict([first["tcp_page_m"]], np.eye(3))[0][0] - first["residual_m"]) * 1e3)
        for row in (view, first):
            kf.add(row["t"], row["tcp_page_m"], row["residual_m"], True, rms=row["rms_m"], markers=row["n"],
                   follow=np.eye(3), camera=row["cam"])
    assert got["late"]["tags"] == pytest.approx(expected, abs=1e-12)


@needs_replay
def test_an_overhead_reading_at_a_stops_own_time_is_fed_after_that_stop_is_scored(tmp_path):
    """The harness orders an overhead reading ahead of a wrist reading of the same time."""
    got = {}
    for name, slide in (("still", (0.0, 0.0)), ("slid", (0.003, 0.0))):
        world = still_forearm(tmp_path / name / "run")
        names = list(world.stops)
        for k, stop in enumerate(names):
            world.clocked(stop, 10.0 + 8.0 * k)
        world.overhead(14.0, (0.0, 0.0))
        world.overhead(18.0, slide)   # as the second stop is read
        world.overhead(22.0, slide)
        got[name] = next_scores(world.write([world.motion(names[0], n) for n in names[1:]]))
    pr, _ = scorer._modules(scorer.REPO)
    run = pr.Run(tmp_path / "slid" / "run", None)
    assert [r["t"] for r in run.rows][1] == 18.0 == run.segs[0]["moves"][1][0]   # the tie itself
    for variant in ("tags", "tags_framed", "skin", "anchor"):
        still, slid = got[variant and "still"][variant], got["slid"][variant]
        assert slid[:2] == still[:2] and slid[2] != still[2], variant   # s3 is few-marker: next holds s0, s1, s2, s4
    assert got["slid"]["skin_alone"] == got["still"]["skin_alone"]


def apart_pair(tmp_path, times):
    """A still run and one whose skin moves 2 mm a stop, on one clock; the filter took none of the second's fits
    at those times, and one from before them (a copy the filter took no stop of is not scored at all)."""
    argv, rows = [], []
    for name, step in (("still", 0.0), ("moving", 0.002)):
        world = World(tmp_path / name)
        world.page(0.0, setup_index=1)
        if name == "moving":
            world.stop("first-hover", 5.0, (0.0, 0.0), (0.0, 0.0))
        mine = times if name == "moving" else (times[0], times[-1])
        for k, t in enumerate(mine):
            world.stop(f"s{k}-hover", t, (0.0, 0.0), (step * times.index(t), 0.0),
                       **({"field": "apart"} if name == "moving" else {}))
        argv = world.write()
        rows += [world.motion(f"s{k}-hover", f"s{k + 1}-hover") for k in range(len(mine) - 1)] if name == "moving" else []
    motions = tmp_path / "unnamed.jsonl"
    motions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return [str(tmp_path / "still"), str(tmp_path / "moving"), "--motions", str(motions), *argv[3:], "--max-hops", "2"]


@needs_replay
def test_a_motion_is_no_other_runs_though_the_filter_took_none_of_its_own_runs_fits(tmp_path, capsys):
    """Whose a motion was, was settled on the frames kept for scoring: a run whose fits stood apart kept none,
    and its unnamed motions carried the print of a still run on the same clock."""
    argv = apart_pair(tmp_path / "shared", (10.0, 40.0))   # both runs hold frames at both of the motion's times
    assert scorer.main(argv) == 1 and "name no run to tell them apart" in capsys.readouterr().err
    assert not (tmp_path / "shared" / "out" / scorer.OUTPUT).exists()
    argv = apart_pair(tmp_path / "hops", (10.0, 25.0, 40.0))   # the moving run's alone hold the frame between
    payload = score(argv)
    still = payload["per_run"]["still"]
    assert still["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 1, "no_motion": 1}
    assert still["skin_vs_tag_mm"] == [] and payload["per_run"]["moving"]["left_out"] == {"not_fed_to_the_filter": 3}
    named = tmp_path / "hops" / "named.jsonl"   # a row that names its run is that run's, wherever the times fall
    rows = [json.loads(line) for line in scorer.Path(argv[3]).read_text().splitlines()]
    named.write_text("".join(json.dumps({**row, "run": "still"}) + "\n" for row in rows))
    payload = score([*argv[:3], str(named), *argv[4:]])
    assert payload["motions_left_out"] == {"between_no_captures_of_a_copy": 2}
    assert payload["per_run"]["still"]["counts"]["no_motion"] == 1


@needs_replay
def test_the_session_camera_is_the_copys_own_word_and_never_taken_from_the_motions(tmp_path, capsys):
    """Without stack.yaml, motions of wrist_2 alone made the session camera's frames wrist_2's."""
    def copy(name, stack=False, clocked=None, session="wrist_1"):
        """(the world, argv with wrist_2's motion of the frames' times and 6 mm more, argv with the camera's own)."""
        world = World(tmp_path / name / "run", session=session)
        world.page(0.0, setup_index=1)
        world.stop("s0-hover", 10.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("s1-hover", 20.0, (0.0, 0.0), (0.0, 0.0))
        for k, role in enumerate(clocked or ()):
            world.clocked(f"s{k}-hover", 10.0 + 10.0 * k, role)
        argv = world.write([world.motion("s0-hover", "s1-hover")], stack=stack)
        other = tmp_path / name / "wrist_2.jsonl"
        other.write_text(json.dumps(world.motion("s0-hover", "s1-hover", camera="wrist_2", off=(0.006, 0.0, 0.0))) + "\n")
        return world, [argv[0], "--motions", str(other), *argv[3:]], argv

    _, theirs, own = copy("logged", clocked=("wrist_1", "wrist_1"))   # the session's rows name the camera of its fits
    assert scorer.main(theirs) == 1 and "no frame is relabelled" in capsys.readouterr().err
    run = score(own)["per_run"]["run"]
    assert run["camera"] == "wrist_1" and run["camera_stated_by"] == {"wrist_1": ["track-readings.jsonl's wrist_tags rows"]}
    assert run["counts"]["made"] == 1 and run["stored"] == {"wrist_1": 2}
    assert scorer.main([*own, "--camera", "wrist_2"]) == 1
    assert "wrist_1 by track-readings.jsonl's wrist_tags rows but wrist_2 by --camera" in capsys.readouterr().err

    _, theirs, own = copy("silent")   # nothing in the copy says: the motions do not get to
    for argv in (theirs, own):
        assert scorer.main(argv) == 1 and "name it with --camera" in capsys.readouterr().err
    assert score([*own, "--camera", "wrist_1"])["per_run"]["run"]["counts"]["made"] == 1
    said = score([*theirs, "--camera", "wrist_2"])["per_run"]["run"]   # said by the operator, not inferred
    assert said["stored"] == {"wrist_2": 2} and said["camera_stated_by"] == {}
    assert scorer.main([*theirs, "--camera", "wrist_1"]) == 1 and "no frame is relabelled" in capsys.readouterr().err

    world, _, own = copy("other", clocked=("wrist_1",))   # a wrist_tags row of a fit that is no session reading's
    world.readings[0]["value"].update(frame="wrist_2", matrix=np.eye(4).tolist())
    world.write([world.motion("s0-hover", "s1-hover")], stack=False)
    assert scorer.main(own) == 1 and "name it with --camera" in capsys.readouterr().err

    _, theirs, own = copy("stacked", stack=True, clocked=("wrist_2", "wrist_2"))   # the copy against itself
    assert scorer.main(own) == 1
    assert "wrist_1 by stack.yaml's page.locate.camera but wrist_2 by track-readings.jsonl" in capsys.readouterr().err
    world, _, own = copy("viewed", stack=True, session="wrist_2")
    world.views = ["wrist_2"]
    assert scorer.main(world.write([world.motion("s0-hover", "s1-hover")])) == 1
    assert "a further view by stack.yaml's page.track.cameras" in capsys.readouterr().err


@needs_replay
def test_a_recorded_follow_starts_a_new_anchor_though_the_page_projects_as_before(tmp_path, monkeypatch):
    """A follow was seen only as a change of the page's projected pose; the ledger records the follow itself."""
    world = World(tmp_path / "run")
    world.page(0.0, setup_index=1)
    world.stop("a1-hover", 10.0, (0.0, 0.0), (0.0, 0.0), (0.0010, 0.0))
    world.stop("a2-hover", 20.0, (0.004, 0.0), (0.0002, 0.0))
    world.page(30.0, setup_index=1, followed=[{"t": EPOCH + 30.0, "by": "wrist"}])   # no slide: the pose stands
    world.stop("b1-hover", 40.0, (0.0, 0.004), (0.0004, 0.0), (0.0, -0.0020))
    world.stop("b2-hover", 50.0, (0.004, 0.004), (0.0005, 0.0))
    names = list(world.stops)
    argv = world.write([world.motion(a, b) for i, a in enumerate(names) for b in names[i + 1:]])
    run = score(argv)["per_run"]["run"]
    assert run["counts"] == {"anchors": 2, "anchor_setup": 1, "anchor_followed": 1, "framed": 2, "made": 2}
    assert not any("--reset move" in m for m in run["missing"])
    setup = score([*argv, "--reset", "setup"])["per_run"]["run"]
    assert setup["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 3, "made": 3}
    # A rebase is the replay's own to find, from the page event that says so: an anchor under move, none under setup.
    based = World(tmp_path / "rebased" / "run")
    based.page(0.0, setup_index=1)
    based.stop("a1-hover", 10.0, (0.0, 0.0), (0.0, 0.0))
    based.stop("a2-hover", 20.0, (0.004, 0.0), (0.0002, 0.0))
    based.page(30.0, setup_index=1)
    based.events.append({"kind": "page", "stamp": EPOCH + 30.0, "text": "track: its watch starts from the sheet as it reads it now"})
    based.stop("b1-hover", 40.0, (0.0, 0.004), (0.0004, 0.0))
    based.stop("b2-hover", 50.0, (0.004, 0.004), (0.0005, 0.0))
    again = based.write([based.motion(a, b) for i, a in enumerate(names) for b in names[i + 1:]])
    assert score(again)["per_run"]["run"]["counts"] == {"anchors": 2, "anchor_setup": 1, "anchor_rebased": 1, "framed": 2, "made": 2}
    assert score([*again, "--reset", "setup"])["per_run"]["run"]["counts"]["anchors"] == 1
    # A ledger from before it listed its follows: the page's own slide still tells of one.
    slid = World(tmp_path / "slid" / "run")
    slid.page(0.0, setup_index=1)
    slid.stop("a1-hover", 10.0, (0.0, 0.0), (0.0, 0.0))
    slid.stop("a2-hover", 20.0, (0.004, 0.0), (0.0002, 0.0))
    slid.page(30.0, setup_index=1, slid=(np.eye(4) + _shift(0) * 0.002).tolist())
    slid.stop("b1-hover", 40.0, (0.0, 0.004), (0.002, 0.0))
    slid.stop("b2-hover", 50.0, (0.004, 0.004), (0.0021, 0.0))
    again = slid.write([slid.motion(a, b) for i, a in enumerate(names) for b in names[i + 1:]])
    assert score(again)["per_run"]["run"]["counts"] == {"anchors": 2, "anchor_setup": 1, "anchor_followed": 1, "framed": 2, "made": 2}
    # A replay from before it recorded retracks and rebases: --reset move says what it then cannot see.
    pr, tr = scorer._modules(scorer.REPO)
    real, parse = pr.Run._setups, scorer.build_parser().parse_args

    def anchors(args):
        copy = scorer.read_copy(world.path, pr, tr, args)
        copy.camera = scorer.session_camera(copy, None)
        spans = scorer.anchored(copy.run, scorer.stored_readings(copy)[0], args.reset, copy.moves)
        return [(why, first.row["op"]) for why, first, _ in spans], " | ".join(copy.missing)

    monkeypatch.setattr(pr.Run, "_setups", staticmethod(
        lambda *a: [{k: v for k, v in seg.items() if k != "changes"} for seg in real(*a)]))
    found, said = anchors(parse(argv))
    assert found == [("setup", "a1-hover"), ("followed", "b1-hover")] and "records no retrack or rebase of its own" in said
    assert "retrack" not in anchors(parse([*argv, "--reset", "setup"]))[1]
    monkeypatch.setattr(pr.Run, "_setups", staticmethod(   # nor one that keeps no time for each ledger row
        lambda *a: [{**seg, "follows": seg["follows"][:1]} for seg in real(*a)]))
    found, said = anchors(parse(argv))
    assert found == [("setup", "a1-hover")] and "only where the page's projected pose changed" in said


@needs_replay
def test_a_star_file_scores_as_the_frames_it_was_matched_from_did(tmp_path, monkeypatch):
    """A star file's replay took any stored PNG for a usable frame, so its anchors were not the matcher's."""
    import track_replay

    world = moved_forearm(tmp_path / "run")
    names = list(world.stops)
    argv = world.write()
    unusable = names[0]   # a1's depth could not be read: the matcher anchors the first stretch at a2

    def frames(run_dir, **_):
        fits = track_replay.logged_fits(run_dir, track_replay._read_jsonl(run_dir / "track.jsonl"), {})
        held = [types.SimpleNamespace(name=n, camera="wrist_1", t=fits[n].t) for n in names if n != unusable]
        return {"wrist_1": held}, fits, {"no_tag_depth": 1}

    def pair(fa, fb, *_, **__):
        move = world.stops[fb.name].true @ np.linalg.inv(world.stops[fa.name].true)
        return types.SimpleNamespace(fits={"skin": (move[:3, :3], move[:3, 3])}, counts={"skin": 400})

    monkeypatch.setattr(track_replay, "load_run_frames", frames)
    monkeypatch.setattr(track_replay, "evaluate_pair", pair)
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    common = [argv[0], "--gauge", argv[-1]]
    star = score([*common, "--frames", "--out", str(tmp_path / "star")])
    report = star["per_run"]["run"]
    assert report["left_out"] == {"no_usable_frame": 1, "no_tag_depth": 1}
    assert report["counts"] == {"anchors": 4, "anchor_setup": 2, "anchor_retracked": 1, "anchor_followed": 1,
                                "framed": 3, "made": 3}
    again = score([*common, "--motions", str(tmp_path / "star" / scorer.STAR), "--out", str(tmp_path / "again")])
    assert again["per_run"]["run"]["counts"] == report["counts"] and again["pooled"] == star["pooled"]
    kept = json.loads((tmp_path / "star" / scorer.STAR).read_text().splitlines()[0])["star"]
    assert kept == {"reset": "move", "frames": dict.fromkeys(names[1:], "wrist_1"),
                    "anchors": ["a2-hover", "b1-hover", "c1-hover", "d1-hover"]}
    assert again["per_run"]["run"]["left_out"] == {"no_usable_frame": 1}
    assert again["per_run"]["run"]["residuals_mm"] == report["residuals_mm"]
    # Under another --reset its anchors are not the star's, and the summary says no reading is made from them.
    other = score([*common, "--motions", str(tmp_path / "star" / scorer.STAR), "--reset", "setup",
                   "--out", str(tmp_path / "other")])["per_run"]["run"]
    assert other["counts"]["anchors"] == 2 and any("matched under --reset move from 4 anchors" in m for m in other["missing"])


@needs_replay
def test_the_strokes_baseline_is_the_recorded_filter_whatever_the_candidates_filter(tmp_path):
    """--filter reached the estimator that stands for the run's own corrections, moving every variant's ink."""
    world = still_forearm(tmp_path / "run")
    names = list(world.stops)
    world.events.append({"kind": "page", "stamp": EPOCH + 44.0, "text": "track: s1 corrected +0.40 -0.10 mm"})
    world.stop("s1", 60.0, OPS[0]["points_m"][-1], (0.0009, 0.0002), (0.0001, 0.0))
    world.track[-1]["off_plan_m"] = [0.0003, -0.0002]
    argv = world.write([world.motion(names[0], name) for name in names[1:]])
    capped = {"cap_m": 0.00005}
    pr, _ = scorer._modules(scorer.REPO)
    own = pr.replay(pr.Run(world.path, None), {"filter": lambda run, seg: pr.FilterEstimator(run, seg),
                                               "capped": lambda run, seg: pr.FilterEstimator(run, seg, **capped)})
    assert own["capped"]["ink"] != pytest.approx(own["filter"]["ink"], abs=1e-4)   # the cap is worth > 0.1 mm here
    payload = score([*argv, "--filter", json.dumps(capped)])
    assert payload["filter"] == capped
    assert payload["per_run"]["run"]["residuals_mm"]["tags"]["ink"] == pytest.approx(np.array(own["capped"]["ink"]) * 1e3)
    assert score(argv)["per_run"]["run"]["residuals_mm"]["tags"]["ink"] == pytest.approx(np.array(own["filter"]["ink"]) * 1e3)


@needs_replay
def test_stops_that_no_event_times_are_refused_or_counted_never_scored_as_nothing(tmp_path, capsys):
    """An event file that named no stop passed: five untimed stops, an empty score and exit 0."""
    world = still_forearm(tmp_path / "none" / "run")
    argv = world.write()
    (world.path / "events.jsonl").write_text("")
    assert scorer.main(argv) == 1 and "none of its 5 accepted stops has a time" in capsys.readouterr().err
    assert not (tmp_path / "none" / "out" / scorer.OUTPUT).exists()
    world = still_forearm(tmp_path / "one" / "run")
    del world.events[2]
    run = score(world.write())["per_run"]["run"]
    assert run["left_out"] == {"unmatched_stop_event": 1, "no_recoverable_time": 1} and run["readings"] == 4
    assert any("1 accepted stops have no recoverable time" in m for m in run["missing"])
    assert run["scores"]["tags"]["next"]["n"] + run["scores"]["tags"]["next_few"]["n"] == 4


# --- what the re-review of those fixes found --------------------------------------------------------------------------
def refused(argv, capsys) -> str:
    """What the scorer says of a batch it does not score: one line, exit 1 and no summary written."""
    capsys.readouterr()
    written = scorer.Path(argv[argv.index("--out") + 1]) / scorer.OUTPUT
    written.unlink(missing_ok=True)   # an earlier batch's, where a test scores into one directory twice
    assert scorer.main(argv) == 1 and not written.exists()
    return capsys.readouterr().err


@needs_replay
def test_a_pairs_fit_draws_from_its_own_stream_whatever_another_pair_matched(tmp_path, monkeypatch):
    """One RANSAC generator ran through every pair in turn, so a later pair's matches moved an earlier fit."""
    import track_replay

    monkeypatch.setattr(track_replay, "_contains_pen", lambda *_: True)   # OpenCV's hull test, no part of the fit

    def star(name, last_matches, *extra):
        world = World(tmp_path / name / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        for k, t in enumerate((10.0, 20.0, 30.0, 40.0)):
            for camera in (None, "wrist_2"):
                world.stop(f"s{k}-hover" + ("-wrist_2" if camera else ""), t + (0.1 if camera else 0.0),
                           (0.002 * k, 0.001 * k), (0.0001 * k, 0.0), camera=camera)
        argv = world.write()

        def decoded(run_dir, **_):
            fits = track_replay.logged_fits(run_dir, track_replay._read_jsonl(run_dir / "track.jsonl"), {})
            groups = {"wrist_1": [], "wrist_2": []}
            for stop, fit in fits.items():
                role = fit.camera or "wrist_1"
                groups[role].append(types.SimpleNamespace(
                    name=stop, camera=role, t=fit.t, run="run", on_skin=np.ones(1, bool), skin_mask=np.ones(1, bool),
                    ink=np.zeros(1, bool)))
            return groups, fits, {}

        def lift(fa, fb, *_):
            if fb.name == "s3-hover" and not last_matches:   # the session camera's last pair alone changes
                return np.empty((0, 3)), np.empty((0, 3))
            rng = np.random.default_rng(100)
            xa = rng.normal([0.0, 0.0, 0.16], [0.009, 0.009, 0.003], (220, 3))
            move = world.stops[fb.name].true @ np.linalg.inv(world.stops[fa.name].true)
            xb = xa @ move[:3, :3].T + move[:3, 3]
            return xa, xb + (rng.normal(0.0, 0.00054, xb.shape) if fb.camera == "wrist_2" else 0.0)

        monkeypatch.setattr(track_replay, "load_run_frames", decoded)
        monkeypatch.setattr(track_replay, "lift_matches", lift)
        monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: lambda *frames: ((), ()))
        out = tmp_path / name / "out"
        payload = score([argv[0], "--frames", "--gauge", f"wrist_2={argv[-1]}", "--out", str(out), *argv[5:], *extra])
        rows = [json.loads(line) for line in (out / scorer.STAR).read_text().splitlines()]
        made = {(r["value"]["frame"], round(r["value"]["t1"] - EPOCH, 3)): (r["count"], r["value"]["matrix"]) for r in rows[1:]}
        return made, payload["per_run"]["run"]["residuals_mm"]

    for tip in ("prefix", "file"):
        (short, few), (whole, all_) = (star(f"{name}-{tip}", last, "--tip", tip) for name, last in (("short", False), ("whole", True)))
        assert ("wrist_1", 40.0) in whole and ("wrist_1", 40.0) not in short       # the pair that changed
        assert {pair: fit for pair, fit in whole.items() if pair != ("wrist_1", 40.0)} == short   # bit for bit
        assert short["wrist_2", 20.1][0] < 220                                    # a fit RANSAC had to choose
        for variant in scorer.VARIANTS:
            assert few[variant]["next"][:3] == all_[variant]["next"][:3], (variant, tip)
    seeded = star("seeded", True, "--seed", "1")[0]   # the seed still chooses the streams
    assert seeded["wrist_2", 20.1] != whole["wrist_2", 20.1]


@needs_replay
def test_a_discarded_retry_gives_its_frame_to_no_earlier_reading_of_its_stop(tmp_path):
    """A stop's final capture was matched to a fed row by its pose, so a discarded retry that fitted the same pose
    took an earlier accepted reading's place, and its frame's motion moved a score from before the retry."""
    got = {}
    for off in (0.0, 0.003):
        world = World(tmp_path / str(off) / "run")
        world.page(0.0, setup_index=1)
        world.stop("a-hover", 5.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("b-hover", 10.0, (0.002, 0.0), (0.0, 0.0))
        world.stop("c-hover", 15.0, (0.004, 0.0), (0.0, 0.0))
        world.stop("b-hover", 20.0, (0.002, 0.0), (0.0, 0.0), field="apart")   # the frame on disk is this capture's
        world.stop("d-hover", 30.0, (0.006, 0.0), (0.0, 0.0))
        assert world.track[1]["cam_from_print"] == world.track[3]["cam_from_print"]
        argv = world.write([world.motion("a-hover", "b-hover", off=(off, 0.0, 0.0))])
        for tip in ("prefix", "file"):
            run = score([*argv, "--tip", tip])["per_run"]["run"]
            assert run["stored"] == {"wrist_1": 3} and run["left_out"] == {"not_fed_to_the_filter": 1}
            assert run["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 2, "no_motion": 2}
            got[off, tip] = run["residuals_mm"]
        pr, tr = scorer._modules(scorer.REPO)
        copy = scorer.read_copy(world.path, pr, tr, scorer.build_parser().parse_args(argv))
        copy.camera = scorer.session_camera(copy, None)
        kept = [(s.row["op"], s.row["t"] - EPOCH, s.t - EPOCH) for s in scorer.stored_readings(copy)[0][0]]
        assert kept == [("a-hover", 5.0, 5.0), ("c-hover", 15.0, 15.0), ("d-hover", 30.0, 30.0)]   # each row its own frame
    for tip in ("prefix", "file"):
        assert got[0.0, tip] == got[0.003, tip]   # the retry's motion, 3 mm out, moves no score: the 15 s stop's least


def silent(path, logged=None) -> tuple[World, list[str], list[str]]:
    """(a copy that says nothing of its session camera, or whose own wrist_tags rows name `logged`; a star file
    that calls its frames wrist_2's with a motion 6 mm out; the arguments)."""
    world = still_forearm(path)
    names = list(world.stops)
    for k, name in enumerate(names if logged else ()):
        world.clocked(name, 10.0 + 8.0 * k, logged)
    argv = world.write(stack=False)
    rows = [{"run": "run", "tracker": "skin_dense", "star": {
        "reset": "move", "frames": dict.fromkeys(names, "wrist_2"), "anchors": [names[0]]}},
        {**world.motion(names[0], names[1], camera="wrist_2", off=(0.006, 0.0, 0.0)), "run": "run"}]
    scorer.Path(argv[2]).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return world, names, argv


@needs_replay
def test_a_star_files_cameras_are_held_against_the_copys_and_never_taken_for_its_word(tmp_path, capsys):
    """A star file's own header counted as a statement of the session camera, so a copy that said nothing took
    whichever camera the file named, and that camera's motions with it."""
    _, names, argv = silent(tmp_path / "silent" / "run")
    assert "name it with --camera" in refused(argv, capsys)
    said = score([*argv, "--camera", "wrist_2"])["per_run"]["run"]   # the operator's word, which the file agrees with
    assert said["camera"] == "wrist_2" and said["camera_stated_by"] == {} and said["counts"]["made"] == 1
    err = refused([*argv, "--camera", "wrist_1"], capsys)
    assert "the star motions hold s0-hover as wrist_2's frame and the copy has it as wrist_1's" in err
    world, names, argv = silent(tmp_path / "stated" / "run", logged="wrist_1")   # nor against the copy's own word
    assert "as wrist_2's frame and the copy has it as wrist_1's" in refused(argv, capsys)
    rows = [json.loads(line) for line in scorer.Path(argv[2]).read_text().splitlines()]
    rows[0]["star"]["frames"] = {**dict.fromkeys(names, "wrist_1"), "s9-hover": "wrist_1"}
    scorer.Path(argv[2]).write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert "hold s9-hover as wrist_1's frame and the copy has no such stop" in refused(argv, capsys)


@needs_replay
def test_frames_and_motions_ask_the_same_of_a_copys_camera_and_a_truncated_capture_states_none(tmp_path, capsys, monkeypatch):
    """--frames took a copy that named no session camera and wrote a star file its own --motions then refused; a
    truncated depth file ended the replay in a traceback where the copy's cameras are read."""
    import zipfile

    import track_replay

    def no_depth(run_dir, **_):   # the decoder's own answer for a copy that kept its PNGs alone
        fits = track_replay.logged_fits(run_dir, track_replay._read_jsonl(run_dir / "track.jsonl"), {})
        return {}, fits, {"missing_rgb_or_depth": len(fits)}

    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    monkeypatch.setattr(track_replay, "load_run_frames", no_depth)
    world = still_forearm(tmp_path / "pngs" / "run")
    argv = world.write(stack=False)
    frames = [argv[0], "--frames", *argv[3:]]
    again = [argv[0], "--motions", str(scorer.Path(argv[4]) / scorer.STAR), "--out", str(tmp_path / "pngs" / "again"), *argv[5:]]
    assert "name it with --camera" in refused(frames, capsys)
    assert not (scorer.Path(argv[4]) / scorer.STAR).exists()
    made = score([*frames, "--camera", "wrist_1"])
    assert made["per_run"]["run"]["camera"] == "wrist_1"
    assert made["per_run"]["run"]["left_out"] == {"no_usable_frame": 5, "missing_rgb_or_depth": 5}
    assert "name it with --camera" in refused(again, capsys)            # its own star file, asked the same
    assert score([*again, "--camera", "wrist_1"])["pooled"] == made["pooled"]

    world = still_forearm(tmp_path / "cut" / "run")
    argv = world.write()
    (world.path / "track" / "s0-hover.npz").write_bytes(b"PK\x03\x04" + b"\0" * 30)
    with pytest.raises(zipfile.BadZipFile):
        np.load(world.path / "track" / "s0-hover.npz", allow_pickle=False)
    run = score(argv)["per_run"]["run"]   # with --motions no frame is decoded: the capture states no camera, no more
    assert run["camera_stated_by"] == {"wrist_1": ["stack.yaml's page.locate.camera"]} and run["stored"] == {"wrist_1": 5}


@needs_replay
def test_the_decoder_leaves_out_a_truncated_capture_and_frames_without_depth(tmp_path, monkeypatch):
    """The same two copies through tatbot track replay's own decoder: each unreadable frame counted, none fatal."""
    pytest.importorskip("cv2")
    import track_replay

    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    world = still_forearm(tmp_path / "run")
    argv = world.write()
    (world.path / "track" / "s0-hover.npz").write_bytes(b"PK\x03\x04" + b"\0" * 30)
    run = score([argv[0], "--frames", *argv[3:]])["per_run"]["run"]
    assert run["left_out"] == {"no_usable_frame": 5, "invalid_capture_data": 1, "missing_rgb_or_depth": 4}
    assert run["camera"] == "wrist_1" and run["counts"] == {}


@needs_replay
def test_the_strokes_baseline_is_the_harness_own_estimator_at_a_dispatch_inside_a_stop(tmp_path):
    """The estimator standing for the run's own corrections waited in the candidates' queue, so a stroke planned
    between a stop's view and its session reading was planned by a baseline that had not been fed the view."""
    world = two_views(tmp_path / "run", late=(0.003, 0.0003))
    world.events.append({"kind": "page", "stamp": EPOCH + 19.995, "text": "track: s1 corrected +0.40 -0.10 mm"})
    world.stop("s1", 60.0, OPS[0]["points_m"][-1], (0.0009, 0.0002), (0.0001, 0.0))
    world.track[-1]["off_plan_m"] = [0.0003, -0.0002]
    residuals = score(world.write())["per_run"]["run"]["residuals_mm"]
    pr, _ = scorer._modules(scorer.REPO)
    run = pr.Run(world.path, None)
    times = {row["op"]: row["t"] for row in run.rows}
    assert times["s1-hover-wrist_2"] < run.dispatch["s1"][0] < times["s1-hover"]   # planned inside the second stop
    own = pr.replay(run, pr.makers())["filter"]   # the harness alone, as it replays the run's own filter
    assert len(own["ink"]) == 1 and residuals["tags"]["ink"] == pytest.approx(np.array(own["ink"]) * 1e3, abs=1e-9)
    assert residuals["tags"]["ink"] == pytest.approx([1.102], abs=0.001)   # 0.762 mm when the view waited
    # A candidate's own plan against that baseline, the baseline being the harness's estimator and none of the scorer's.
    plain = pr.replay(run, {**scorer.makers(pr, set(), {}, {}, {}), "filter": pr.FilterEstimator})
    assert residuals["anchor"]["ink"] == pytest.approx(np.array(plain["anchor"]["ink"]) * 1e3, abs=1e-9)
    assert residuals["anchor"]["ink"] != pytest.approx(residuals["tags"]["ink"], abs=0.1)


@needs_replay
def test_a_copy_whose_session_stops_have_no_time_is_refused_though_its_views_have_one(tmp_path, capsys):
    """Timed views counted toward the stops that had a time: no session stop had one, nothing was scored, exit 0."""
    world = two_views(tmp_path / "views" / "run")
    world.events = [e for e in world.events if "-wrist_2:" in e["text"]]
    err = refused(world.write(), capsys)
    assert "none of its 5 accepted stops has a time" in err and "the 5 further views with a time time no stop" in err
    world = two_views(tmp_path / "some" / "run")   # one session stop without a time is counted, and its view fed
    world.events = [e for e in world.events if not e["text"].startswith("track s1-hover:")]
    run = score(world.write())["per_run"]["run"]
    assert run["left_out"]["no_recoverable_time"] == 1 and run["readings"] == 9
    assert run["scores"]["tags"]["next"]["n"] == 4


def fed_by_hand(rows, moves, cameras=2):
    """Each scored stop of `rows` asked of a filter fed, in time order, what was read before the stop's earliest
    reading: {stop: mm}. Written apart from the scorer, on the filter alone."""
    feeds = sorted([(t, 0, ("overhead", t, move, read)) for t, move, read in moves]
                   + [(row["t"], 1, ("wrist", row)) for row in rows], key=lambda e: e[:2])
    asked = {}
    for stop in (row for row in rows if not row["cam"]):
        cut = min([stop["t"]] + [row["t"] for row in rows if row["op"] == f"{stop['op']}-{row.get('camera')}"])
        kf = PageFilter(np.mean(OPS[0]["points_m"], axis=0), cameras=cameras)
        for t, _, (kind, *feed) in feeds:
            if t >= cut:
                break
            if kind == "overhead":
                kf.overhead(*feed)
            else:
                kf.add(t, feed[0]["tcp_page_m"], feed[0]["residual_m"], not feed[0]["hold"], rms=feed[0]["rms_m"],
                       markers=feed[0]["n"], follow=np.eye(3), camera=feed[0]["cam"])
        kf.to(stop["t"])
        asked[stop["op"]] = float(np.linalg.norm(kf.predict([stop["tcp_page_m"]], np.eye(3))[0][0] - stop["residual_m"])) * 1e3
    return asked


@needs_replay
def test_a_stop_is_scored_on_all_that_was_read_before_it_whatever_a_later_stops_view_took_to_fit(tmp_path, capsys):
    """Readings waited from the start of any stop still to be scored, so a later stop's view timed ahead of an
    earlier stop held back an overhead reading from before that stop, and the stop's own reading from the next."""
    def viewed(name, fit_s):
        world = World(tmp_path / name / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        world.ledger[0]["t_clock"] = 0.0
        world.stop("base", 10.0, (0.0, 0.0), (0.001, 0.0))
        world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("b", 20.7, (0.005, 0.0), (0.0, 0.0))
        world.stop("b-wrist_2", 21.0 - fit_s, (0.005, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=fit_s)   # its event at 21 s
        world.overhead(14.0, (0.0, 0.0))
        world.overhead(19.9, (0.003, 0.0))
        world.overhead(20.6, (0.004, 0.0))   # past b's cutoff wherever its view is timed ahead of this
        assert [round(e["stamp"] - EPOCH, 2) for e in world.events] == [10.25, 20.25, 20.95, 21.0]
        return world, world.write()

    pr, _ = scorer._modules(scorer.REPO)
    got = {}
    for name, fit_s in (("after", 0.25), ("inside", 0.5), ("ahead", 0.9)):   # b's view timed 20.75, 20.5 and 20.1 s
        world, argv = viewed(name, fit_s)
        got[name] = score(argv)["per_run"]["run"]["residuals_mm"]["tags"]["next"]
        run = pr.Run(world.path, None)
        by_hand = fed_by_hand(run.rows, run.segs[0]["moves"])
        assert got[name] == pytest.approx([by_hand[stop] for stop in ("base", "a", "b")], abs=1e-9), name
    assert got["after"][:2] == got["inside"][:2] == got["ahead"][:2]   # the 20 s stop has the overhead of 19.9 s
    assert got["inside"][2] != got["after"][2]   # b alone is scored without the overhead of 20.6 s, behind its view
    assert got["after"][1] == pytest.approx(0.628, abs=0.001)
    # Timed ahead of a stop that was read before it, the view cannot be kept out of that stop's score and still be
    # fed in its place: the copy's times contradict the order its readings were taken in, and it is not scored.
    _, argv = viewed("before", 1.2)   # 19.8 s, before `a` was read at 20 s
    err = refused(argv, capsys)
    assert "b-wrist_2 is timed 0.200 s before a, a stop read ahead of it" in err and "is not scored" in err


@needs_replay
def test_a_stop_is_scored_on_the_filter_and_the_page_as_both_stood_before_its_first_reading(tmp_path):
    """A rebase timed between a stop's view and its session reading waited behind the view while the page's
    follow, read at the stop's own time, was already cleared: the prediction was of neither side of the rebase."""
    got = {}
    for at in (19.98, 19.995, 20.02):
        world = World(tmp_path / str(at) / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        world.stop("base", 10.0, (0.0, 0.0), (0.0, 0.0))
        world.page(15.0, setup_index=1, slid=(np.eye(4) + 0.003 * _shift(0)).tolist())   # the sheet followed 3 mm
        world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("a-wrist_2", 19.99, (0.0, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=0.27)
        world.page(at, setup_index=1)
        world.events.append({"kind": "page", "stamp": EPOCH + at,
                             "text": "watch: its watch starts from the sheet as it reads it now"})
        world.events.sort(key=lambda row: row["stamp"])
        got[at] = score(world.write())["per_run"]["run"]["residuals_mm"]["tags"]["next"]
        pr, _ = scorer._modules(scorer.REPO)
        assert [kind for _, kind, _ in pr.Run(world.path, None).segs[0]["changes"]] == ["rebased"]
    # before the stop the rebase is in both the filter and the page; inside or after it, in neither
    assert got[19.995] == got[20.02] and [scores[-1] for scores in got.values()] == pytest.approx([3.0] * 3, abs=1e-9)


@needs_replay
def test_frames_match_bare_skin_and_refuse_a_tracker_they_do_not_make(tmp_path, capsys, monkeypatch):
    """--frames --tracker tattoo_ink_dense ran the bare-skin fit and wrote its motions and summary as the ink's."""
    import track_replay

    asked = []
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: asked.append("matcher"))
    monkeypatch.setattr(track_replay, "evaluate_pair", lambda *a, **kw: asked.append(kw["methods"]))
    argv = still_forearm(tmp_path / "run").write()
    err = refused([argv[0], "--frames", *argv[3:], "--tracker", "tattoo_ink_dense"], capsys)
    assert "--frames matches skin_dense" in err and "tattoo_ink_dense" in err and "--motions" in err
    assert not asked and not (scorer.Path(argv[4]) / scorer.STAR).exists()


@needs_replay
def test_a_tip_taken_from_the_file_for_want_of_readings_is_said_in_the_summary(tmp_path, capsys):
    """--tip run on a run of fewer than three logged tips used the calibration file's, and the terminal said neither."""
    world = World(tmp_path / "run")
    world.page(0.0)
    world.stop("a", 1.0, (0.0, 0.0), (0.0, 0.0))
    world.stop("b", 2.0, (0.001, 0.0), (0.0, 0.0))
    argv = world.write([world.motion("a", "b")])
    capsys.readouterr()
    payload = score([*argv, "--tip", "run"])
    said = capsys.readouterr().out
    gauge = payload["per_run"]["run"]["gauge"]["wrist_1"]
    assert payload["tip"] == "run" and gauge["tip_source"] == scorer.TIPS["file"] and gauge["tip_asked"] == "run"
    assert "--tip run fits a tip to 3 logged tips or more and the run logs 2" in said
    assert "pen tip of wrist_1: the calibration file" in said
    assert "fitted to the readings it is scored against" not in said
    score(argv)   # the default, which had its readings: the terminal names the source it used
    assert f"pen tip of wrist_1: {scorer.TIPS['prefix']} (1 logged)" in capsys.readouterr().out


# --- what the re-review of the second fixes found ---------------------------------------------------------------------
def late_capture(path, off, later=10.0, clocked=False) -> list[str]:
    """Three stops and a fourth capture logged after them whose fit ran 1.25 s: its page event less its fit times
    its frame at `later`, where the second stop's stands by default. The filter never took it, or with `clocked`
    took it at the session's own time of 11 s. `off` is added to the motion from the first stop to that capture."""
    world = World(path)
    world.page(0.0, setup_index=1)
    for name, x, t, fit_s in (("a", 0.0, 9.0, 0.125), ("b", 0.008, 10.0, 0.125), ("c", 0.004, 10.5, 0.125),
                              ("d", 0.0082, later, 1.25)):
        world.stop(name, t, (x, 0.0), (0.0, 0.0), fit_s=fit_s, field="added" if clocked or name != "d" else "apart")
        if clocked:
            world.clocked(name, 11.0 if name == "d" else t)
    assert [round(e["stamp"] - EPOCH, 3) for e in world.events][-2:] == [10.625, round(later + 1.25, 3)]
    return world.write([world.motion("a", "b", count=400), world.motion("a", "d", count=401, off=(off, 0.0, 0.0))])


@needs_replay
def test_a_capture_taken_later_and_timed_where_a_stop_stands_takes_no_motion_for_it(tmp_path, capsys):
    """A motion's two frames were a camera and two times in a set. A capture the filter never took, logged after
    the 10.5 s stop and timed at 10 s where an earlier stop's frame stood, was the same frame to it, and its
    motion, of one match more, carried the earlier stop's print: 0.8 mm on it moved the 10.5 s stop's score."""
    for clocked in (False, True):   # discarded, or taken by the filter at a session time that tells the two apart
        for off in (0.0, 0.0008):
            argv = late_capture(tmp_path / f"tied-{clocked}-{off}" / "run", off, clocked=clocked)
            for tip in ("prefix", "file"):
                err = refused([*argv, "--tip", tip], capsys)
                assert f"b and d are both wrist_1's captures at {EPOCH + 10.0:.6f} s (track.jsonl lines 2 and 4)" in err
                assert "nothing says which capture it was matched to" in err and "not scored" in err
    # Timed apart, each motion is its own capture's: the later capture's is on the way to no stop before it.
    got = {off: score(late_capture(tmp_path / f"apart-{off}" / "run", off, later=10.2)) for off in (0.0, 0.0008)}
    for payload in got.values():
        run = payload["per_run"]["run"]
        assert run["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 2, "made": 1, "no_motion": 1}
        assert run["left_out"] == {"not_fed_to_the_filter": 1} and not payload["motions_left_out"]
        assert run["residuals_mm"]["skin"]["next"][-1] < 1e-9   # the second stop carried by its own motion, exactly
    assert got[0.0]["per_run"]["run"]["residuals_mm"] == got[0.0008]["per_run"]["run"]["residuals_mm"]   # bit for bit


@needs_replay
def test_a_frame_taken_after_a_stop_is_no_hop_on_the_way_to_it(tmp_path):
    """With --max-hops 2 a discarded capture logged last and timed 9.8 s, between the anchor and the 10 s stop, was
    a frame between them: the chain through it carried the 10 s stop's print and moved the 10.5 s stop's score."""
    def chained(name, off, order):
        world = World(tmp_path / name / "run")
        world.page(0.0)
        spec = {"anchor": (9.0, 0.0, 0.05), "b": (10.0, 0.008, 0.05), "c": (10.5, 0.004, 0.05), "late": (9.8, 0.016, 1.0)}
        for stop in order:
            t, x, fit_s = spec[stop]
            world.stop(stop, t, (x, 0.0), (0.0, 0.0), fit_s=fit_s, field="apart" if stop == "late" else "added")
        argv = world.write([world.motion("anchor", "late", off=(off, 0.0, 0.0)), world.motion("late", "b")])
        return score([*argv, "--max-hops", "2", "--tip", "file"])

    after = {off: chained(f"after-{off}", off, ("anchor", "b", "c", "late")) for off in (0.0, 0.0015)}
    for payload in after.values():
        assert payload["motions_left_out"] == {"against_capture_order": 1}   # from the late frame back to b
        assert payload["per_run"]["run"]["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 2, "no_motion": 2}
        assert payload["per_run"]["run"]["hops"] == {}
    assert after[0.0]["per_run"]["run"]["residuals_mm"] == after[0.0015]["per_run"]["run"]["residuals_mm"]
    # The same frame taken where it is timed, between the two, is a frame on the way: the order is what is held.
    between = {off: chained(f"between-{off}", off, ("anchor", "late", "b", "c")) for off in (0.0, 0.0015)}
    for payload in between.values():
        assert not payload["motions_left_out"] and payload["per_run"]["run"]["hops"] == {"2": 1}
    scores = [payload["per_run"]["run"]["residuals_mm"]["skin"]["next"] for payload in between.values()]
    assert scores[0][:2] == scores[1][:2] and scores[0][2] < 1e-9 < 0.5 < scores[1][2]   # b's own reading moved c's


@needs_replay
@pytest.mark.parametrize("held", [False, True])
def test_two_stops_timed_alike_are_each_scored_at_their_own_cutoff(tmp_path, held):
    """A stop's cutoff was looked up by its time. Of two stops timed 20 s the first had a view timed 19.75 s, so
    the second was scored at 19.75 s too, without the overhead's reading of 19.9 s that it was read after."""
    world = World(tmp_path / "run", views=["wrist_2"])
    world.page(0.0, setup_index=1)
    world.ledger[0]["t_clock"] = 0.0
    world.stop("base", 10.0, (0.0, 0.0), (0.0, 0.0))
    world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0), hold=held)   # a hold is fed and never asked of: no stop's turn is lost
    world.stop("a-wrist_2", 19.75, (0.0, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=0.625)
    world.stop("b", 20.0, (0.001, 0.0), (0.0, 0.0), fit_s=0.75)
    world.overhead(14.0, (0.0, 0.0))
    world.overhead(19.9, (0.004, 0.0))
    got = score(world.write())["per_run"]["run"]["residuals_mm"]["tags"]["next"]
    pr, _ = scorer._modules(scorer.REPO)
    run = pr.Run(world.path, None)
    assert [(row["op"], row["t"]) for row in run.rows] == [("base", 10.0), ("a", 20.0), ("a-wrist_2", 19.75), ("b", 20.0)]
    by_hand = fed_by_hand(run.rows, run.segs[0]["moves"])
    assert got == pytest.approx([by_hand[stop] for stop in (("base", "b") if held else ("base", "a", "b"))], abs=1e-9)
    assert got[-1] == pytest.approx(1.962, abs=0.001)   # 0.000 at the first stop's cutoff, before the overhead moved
    assert held or got[1] == pytest.approx(0.0, abs=1e-9)   # the first stop's own: without that reading, as before


def depth_file(world, stop, meta) -> scorer.Path:
    path = world.path / "track" / f"{stop}.npz"
    np.savez_compressed(path, meta=json.dumps(meta), depth_raw=np.ones((1, 1), np.uint16))
    return path


@needs_replay
def test_every_stored_frames_serial_is_held_to_its_stops_camera_for_frames_and_motions_alike(tmp_path, capsys, monkeypatch):
    """Only the session camera's frames were asked their serial. A further view's frame captured by the session
    camera was refused by the decoder with --frames, and took wrist_2's motion from a star file with exit 0."""
    import track_replay
    import wrist_cameras

    serial = {c["role"]: c["serial"] for c in wrist_cameras.registry(scorer.REPO)}
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)

    def copy(name, captured):
        """(a star file's arguments, --frames') for a copy of two cameras whose depth files keep these serials."""
        world = two_views(tmp_path / name / "run")
        argv = world.write()
        for stop, by in captured.items():
            depth_file(world, stop, {"serial": by})
        star = {"run": "run", "tracker": "skin_dense", "star": {
            "reset": "move", "frames": {stop: at.camera for stop, at in world.stops.items()},
            "anchors": ["s0-hover", "s0-hover-wrist_2"]}}
        rows = [star, {**world.motion("s0-hover-wrist_2", "s1-hover-wrist_2"), "run": "run"}]
        scorer.Path(argv[2]).write_text("".join(json.dumps(row) + "\n" for row in rows))
        return argv, [argv[0], "--frames", *argv[3:]]

    for argv in copy("view", {"s0-hover": serial["wrist_1"], "s1-hover-wrist_2": serial["wrist_1"]}):
        err = refused(argv, capsys)
        assert f"run: s1-hover-wrist_2's stored frame was captured by wrist_1 (its depth file's serial {serial['wrist_1']})" in err
        assert "the copy has that stop as wrist_2's (a further view by its row of track.jsonl)" in err
    for argv in copy("session", {"s1-hover": serial["wrist_2"]}):   # the session camera's own, as before
        assert "wrist_1 by stack.yaml's page.locate.camera but wrist_2 by its frames' capture serials" in refused(argv, capsys)
    # Each frame its own camera's: scored, and a serial this checkout's registry does not know states no role.
    cache, _ = copy("own", {"s0-hover": serial["wrist_1"], "s1-hover-wrist_2": serial["wrist_2"],
                            "s3-hover-wrist_2": "no-such-serial"})
    run = score(cache)["per_run"]["run"]
    assert run["camera_stated_by"] == {"wrist_1": ["its frames' capture serials", "stack.yaml's page.locate.camera"]}
    assert run["stored"] == {"wrist_1": 4, "wrist_2": 4}


@needs_replay
def test_a_depth_file_that_does_not_inflate_or_holds_no_object_states_no_camera(tmp_path):
    """Where the copy's cameras are read, a member that failed to inflate ended the replay in a traceback."""
    import zlib

    import wrist_cameras
    from test_track_replay import spoil_member

    other = next(c["serial"] for c in wrist_cameras.registry(scorer.REPO) if c["role"] == "wrist_2")
    world = still_forearm(tmp_path / "run")
    argv = world.write()
    spoiled = depth_file(world, "s0-hover", {"serial": other})   # could it be read, it would say wrist_2
    spoil_member(spoiled)
    with np.load(spoiled) as archive, pytest.raises(zlib.error):
        archive["meta"]
    depth_file(world, "s1-hover", [{"serial": other}])
    depth_file(world, "s2-hover", {"serial": 7})
    depth_file(world, "s3-hover", "wrist_2")
    run = score(argv)["per_run"]["run"]
    assert run["camera_stated_by"] == {"wrist_1": ["stack.yaml's page.locate.camera"]} and run["stored"] == {"wrist_1": 5}


@needs_replay
def test_the_decoder_counts_a_capture_that_does_not_inflate_or_holds_no_object(tmp_path, monkeypatch):
    """With --frames the same two captures: the decoder asked a list for its serial, and inflated the other."""
    pytest.importorskip("cv2")
    import track_replay
    from test_track_replay import spoil_member

    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    world = still_forearm(tmp_path / "run")
    argv = world.write()
    spoil_member(depth_file(world, "s0-hover", {"serial": "any"}))
    depth_file(world, "s1-hover", [])
    spoil_member(depth_file(world, "s2-hover", {"serial": "any"}), "depth_raw.npy")
    run = score([argv[0], "--frames", *argv[3:]])["per_run"]["run"]
    assert run["left_out"] == {"no_usable_frame": 5, "invalid_capture_data": 3, "missing_rgb_or_depth": 2}
    assert run["camera"] == "wrist_1" and run["counts"] == {}


@needs_replay
def test_a_copy_the_filter_took_no_session_stop_of_is_refused_though_it_took_its_views(tmp_path, capsys):
    """The refusal for want of a timed stop asked first for an accepted one. Five rejected stops of the session
    camera, each with a view the filter took and timed, passed with nothing scored and exit 0."""
    for name, change in (("rejected", {"accepted": False}), ("apart", {"field": "apart"}), ("unread", {"residual_m": None})):
        world = two_views(tmp_path / name / "run")
        for row in world.track:
            if not row.get("camera"):
                row.update(change)
        err = refused(world.write(), capsys)
        assert "the filter took none of the session camera's 5 stopped readings" in err and "no stop is scored" in err
        assert "the 5 further views with a time time no stop" in err and "has a time:" not in err
    world = two_views(tmp_path / "one" / "run")   # one stop the filter took is a copy to score
    for row in world.track[2:]:
        if not row.get("camera"):
            row.update(accepted=False)
    run = score(world.write())["per_run"]["run"]
    assert run["scores"]["tags"]["next"]["n"] == 1 and run["readings"] == 6
    world = two_views(tmp_path / "untimed" / "run")   # accepted and without a time: said as that, as before
    world.events = [e for e in world.events if "-wrist_2:" in e["text"]]
    assert "none of its 5 accepted stops has a time" in refused(world.write(), capsys)
    world = World(tmp_path / "holds" / "run")   # taken and timed, and none of them a stop the replay scores
    world.page(0.0, setup_index=1)
    for k in range(3):
        world.stop(f"h{k}", 10.0 + k, (0.0, 0.0), (0.0, 0.0), hold=True)
    err = refused(world.write(), capsys)
    assert "scored none of its 3 timed stops of the session camera (3 are holds" in err and "nothing to report" in err


@needs_replay
def test_a_filter_set_aside_for_a_stop_is_dropped_once_that_stop_is_fed(tmp_path, monkeypatch):
    """Every copy of the filter set aside at a cutoff was kept to the end of its set-up: a run of n stops held n
    filters, each with every wrist reading up to its own."""
    world = World(tmp_path / "run", views=["wrist_2"])
    world.page(0.0, setup_index=1)
    world.ledger[0]["t_clock"] = 0.0
    for k in range(12):
        t, u = 10.0 + 2.0 * k, (0.001 * k, 0.0005 * (k % 3))
        world.stop(f"s{k}", t, u, (0.0001 * k, 0.0), (0.0002 * (-1) ** k, 0.0), hold=k == 5)
        if k % 4 == 1:   # a view timed ahead of its stop: the cutoff is not the stop's own time
            world.stop(f"s{k}-wrist_2", t - 0.3, u, (0.0001 * k, 0.0), camera="wrist_2", fit_s=FIT_S + 0.3)
        world.overhead(t + 1.0, (0.0001 * k, 0.0))
    world.stop("tied", 32.0, (0.002, 0.0), (0.0, 0.0), fit_s=0.5)   # timed with s11, each at its own cutoff
    argv = world.write()
    pr, tr = scorer._modules(scorer.REPO)
    copy = scorer.read_copy(world.path, pr, tr, scorer.build_parser().parse_args(argv))
    made, built, held = scorer.makers(pr, set(), {}, {}, {}, None, copy.cuts), [], []
    reached = scorer.StopOrder._reached

    def watched(self, *args, **kw):
        reached(self, *args, **kw)
        held.append((len(self.aside), sum(len(kf.samples) for kf in self.aside.values())))

    def kept(run, seg):
        built.append(made["tags"](run, seg))
        return built[-1]

    monkeypatch.setattr(scorer.StopOrder, "_reached", watched)
    out = pr.replay(copy.run, {"tags": kept})["tags"]
    (est,) = built
    assert len(est.kf.samples) == 16 and len(out["next"]) == 12   # every reading fed; s5 is a hold, never asked of
    assert not est.aside and not est.due and not any(est.claims.values()) and not any(est.unfed.values())
    assert max(n for n, _ in held) == 1   # 13 at the last stop before; 91 wrist readings held in them
    by_hand = fed_by_hand(copy.run.rows, copy.run.segs[0]["moves"])   # and each stop scored as before
    scored = [row["op"] for row in copy.run.rows if not row["cam"] and not row["hold"]]
    assert np.array(out["next"]) * 1e3 == pytest.approx([by_hand[stop] for stop in scored], abs=1e-9)


# --- what the re-review of the third fixes found ----------------------------------------------------------------------
@needs_replay
def test_a_capture_no_event_times_takes_no_motion_named_by_its_time_alone(tmp_path, capsys):
    """Only the captures a page event timed were held for a motion to name. With the late capture's event gone
    the 10 s stop was the one capture at its time, took the late capture's motion, and 0.8 mm on that motion moved
    the 10.5 s stop's score from 0.10 to 0.30 mm: the late capture's motion alone did the same."""
    for off in (0.0, 0.0008):
        argv = late_capture(tmp_path / f"untimed-{off}" / "run", off)
        events, motions = scorer.Path(argv[0]) / "events.jsonl", scorer.Path(argv[2])
        events.write_text("".join(line + "\n" for line in events.read_text().splitlines() if "track d:" not in line))
        both = motions.read_text().splitlines()
        for rows in (both, both[1:]):   # the two motions, and the late capture's alone
            motions.write_text("".join(row + "\n" for row in rows))
            for tip in ("prefix", "file"):
                err = refused([*argv, "--tip", tip], capsys)
                assert "run: d (track.jsonl line 4) is a capture of wrist_1 that the copy gives no time" in err
                assert f"a motion of wrist_1 from {EPOCH + 9.0:.6f} s to {EPOCH + 10.0:.6f} s" in err and "not scored" in err
        motions.write_text("")   # with no motion to bind the copy is scored as ever, its untimed stop counted
        run = score(argv)["per_run"]["run"]
        assert run["left_out"] == {"unmatched_stop_event": 1} and run["counts"]["anchors"] == 1


def test_an_untimed_capture_is_an_end_only_a_motion_of_its_camera_could_have():
    def move(camera, t0, t1, run=None):
        return scorer.Motion(camera, t0, t1, np.eye(4), 100, run)

    copy = held_copy([("s1", None, 1.0), ("s2", None, 2.0), ("lost", None, None), ("v1", "wrist_2", 1.0),
                      ("v2", "wrist_2", 2.0)])
    assert [(key, [c.op for c in held]) for key, held in sorted(copy.frames().items())] == [
        (("wrist_1", 1_000_000), ["s1"]), (("wrist_1", 2_000_000), ["s2"]),
        (("wrist_2", 1_000_000), ["v1"]), (("wrist_2", 2_000_000), ["v2"])]
    assert [c.op for c in copy.untimed("wrist_1")] == ["lost"] and not copy.untimed("wrist_2")
    for motion in (move("wrist_1", 1.0, 2.0), move("wrist_1", 2.0, 7.0), move("wrist_1", 0.5, 1.0)):
        with pytest.raises(ValueError, match=r"lost \(track.jsonl line 3\) is a capture of wrist_1 .* no time"):
            scorer.hops(copy, [motion])   # it may stand where a timed one does, or at the end no capture stands at
    bound, left = scorer.hops(copy, [move("wrist_2", 1.0, 2.0), move("wrist_1", 5.0, 6.0)])
    assert [(hop.a, hop.b) for hop in bound] == [(3, 4)]   # the view's own captures all have their times
    assert left == {"between_no_captures_of_a_copy": 1}    # one untimed capture is not both ends of a motion
    two = held_copy([("s1", None, 1.0), ("lost", None, None), ("gone", None, None)])
    with pytest.raises(ValueError, match="lost .* and gone .* are captures of wrist_1"):
        scorer.hops(two, [move("wrist_1", 5.0, 6.0)])
    # Between two copies a motion that names no run is the other's only where the untimed capture cannot be an end.
    other = held_copy([("o1", None, 5.0), ("o2", None, 6.0)])
    other.path = scorer.Path("other")
    owned, left = scorer.bind([move("wrist_1", 5.0, 6.0)], [copy, other])
    assert [len(owned[name]) for name in ("run", "other")] == [0, 1] and not left
    with pytest.raises(ValueError, match="run: lost .* is a capture of wrist_1"):
        scorer.bind([move("wrist_1", 2.0, 6.0)], [copy, other])
    owned, left = scorer.bind([move("wrist_1", 5.0, 6.0, "other"), move("wrist_1", 2.0, 6.0, "other")], [copy, other])
    assert len(owned["other"]) == 1 and left == {"between_no_captures_of_a_copy": 1}   # named: no other copy's


def chained_views(path, rejected: bool):
    """Four stops, each read by the session camera and then by wrist_2, the second stop's view rejected or not; a
    motion of wrist_2 from the first view to the second, 1.5 mm off, and one on from the second to the third."""
    world = World(path, views=["wrist_2"])
    world.page(0.0, setup_index=1)
    for k in range(4):
        world.stop(f"p{k}", 10.0 * (1 + k), (0.0002 * k, 0.0), (0.0, 0.0))
        world.stop(f"p{k}-wrist_2", 10.0 * (1 + k) + 0.125, (0.0002 * k, 0.0), (0.0, 0.0), camera="wrist_2",
                   accepted=k != 1 or not rejected)
    argv = world.write([world.motion("p0-wrist_2", "p1-wrist_2", off=(0.0015, 0.0, 0.0)),
                        world.motion("p1-wrist_2", "p2-wrist_2")])
    return world, [*argv, "--max-hops", "2", "--gauge", f"wrist_2={argv[-1]}"]


@needs_replay
def test_a_rejected_captures_serial_is_held_to_its_stops_camera_like_any_other(tmp_path, capsys, monkeypatch):
    """Only stops with a final logged fit were asked their frame's serial. A rejected view whose depth file kept
    the session camera's serial was still a frame between two of wrist_2's: the chain through it made a reading
    and moved the last stop's score by 1.13 mm, from a file or from the frames alike."""
    import track_replay
    import wrist_cameras

    serial = {c["role"]: c["serial"] for c in wrist_cameras.registry(scorer.REPO)}
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    world, argv = chained_views(tmp_path / "other" / "run", rejected=True)
    depth_file(world, "p1-wrist_2", {"serial": serial["wrist_1"]})
    for args in (argv, [argv[0], "--frames", *argv[3:]]):
        err = refused(args, capsys)
        assert f"run: p1-wrist_2's stored frame was captured by wrist_1 (its depth file's serial {serial['wrist_1']})" in err
        assert "the copy has that stop as wrist_2's (a further view by its row of track.jsonl)" in err
    # Its own camera's, the rejected view is a frame on the way as before: the chain is not what is refused.
    world, argv = chained_views(tmp_path / "own" / "run", rejected=True)
    depth_file(world, "p1-wrist_2", {"serial": serial["wrist_2"]})
    run = score(argv)["per_run"]["run"]
    assert run["hops"] == {"2": 1} and run["left_out"] == {"rejected_final_capture": 1}
    # A frame is its stop's final capture's. A stop of the session camera retried and then rejected keeps the
    # retry's frame, and a serial of wrist_2 in it says the session camera is not what the copy states.
    world, argv = chained_views(tmp_path / "retried" / "run", rejected=False)
    world.stop("p3", 41.0, (0.0006, 0.0), (0.0, 0.0), accepted=False)
    world.write()
    depth_file(world, "p3", {"serial": serial["wrist_2"]})
    assert "wrist_1 by stack.yaml's page.locate.camera but wrist_2 by its frames' capture serials" in refused(argv, capsys)


@needs_replay
@pytest.mark.parametrize("discarded", [{"field": "apart"}, {"accepted": False}, {"residual_m": None}])
def test_a_view_the_filter_never_took_still_starts_its_stop(tmp_path, capsys, discarded):
    """A stop's cutoff was the earliest reading the filter took. With the 20 s stop's view of 19.75 s standing
    apart the stop was scored at 20 s, on the overhead's reading of 19.9 s that its capture had begun before:
    2.16 mm for 0.00."""
    def tied(name, view):
        world = World(tmp_path / name / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        world.ledger[0]["t_clock"] = 0.0
        world.stop("base", 10.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("a-wrist_2", 19.75, (0.0, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=0.625)
        world.track[-1].update(view)
        world.stop("b", 20.0, (0.001, 0.0), (0.0, 0.0), fit_s=0.75)
        world.overhead(14.0, (0.0, 0.0))
        world.overhead(19.9, (0.004, 0.0))
        return world

    pr, tr = scorer._modules(scorer.REPO)
    got = {}
    for name, view in (("taken", {}), ("discarded", discarded)):
        world = tied(name, view)
        argv = world.write()
        got[name] = score(argv)["per_run"]["run"]["residuals_mm"]["tags"]["next"]
        copy = scorer.read_copy(world.path, pr, tr, scorer.build_parser().parse_args(argv))
        cuts = {row["op"]: copy.cuts[id(row)] for row in copy.run.rows if id(row) in copy.cuts}
        assert cuts == {"base": 10.0, "a": 19.75, "b": 20.0}, name
        assert ("a-wrist_2" in [row["op"] for row in copy.run.rows]) == (name == "taken")   # fed only where taken
    assert got["discarded"][1] == got["taken"][1] == pytest.approx(0.0, abs=1e-9)   # before the overhead of 19.9 s
    runs = {name: pr.Run(tmp_path / name / "run", None) for name in got}
    by_hand = {name: fed_by_hand(run.rows, run.segs[0]["moves"]) for name, run in runs.items()}
    assert got["taken"] == pytest.approx([by_hand["taken"][stop] for stop in ("base", "a", "b")], abs=1e-9)
    # The discarded view is in no row of the replay, so by hand `a` is cut where the taken one cuts it; `b`, read
    # after the overhead of 19.9 s, is scored with it either way.
    assert got["discarded"] == pytest.approx([by_hand["discarded"]["base"], by_hand["taken"]["a"],
                                              by_hand["discarded"]["b"]], abs=1e-9)
    assert got["discarded"][2] == pytest.approx(2.163, abs=0.001)
    # No page event for the view: no time can be recovered for it, and the stop starts at its own reading.
    world = tied("untimed", discarded)
    world.events = [e for e in world.events if "a-wrist_2" not in e["text"]]
    argv = world.write()
    copy = scorer.read_copy(world.path, pr, tr, scorer.build_parser().parse_args(argv))
    assert sorted(copy.cuts.values()) == [10.0, 20.0, 20.0]
    # Timed before a stop read ahead of it, it would have its own stop scored as of before that one: refused.
    world = tied("before", discarded)
    world.stop("b-wrist_2", 19.5, (0.001, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=1.5)
    world.track[-1].update(discarded)
    err = refused(world.write(), capsys)
    assert "b-wrist_2 is timed 0.250 s before a, a stop read ahead of it: the filter never took it" in err


@needs_replay
def test_a_reading_logged_after_the_first_anchor_and_stamped_with_it_moves_no_frozen_tip(tmp_path):
    """The prefix was the readings timed up to the first anchor. The session stamped the first two alike, so the
    tip was fitted to both: 0.8 mm on the second one's logged tip moved the fitted tip 0.4 mm and the third
    stop's score from 0.00 to 0.20 mm."""
    got = {}
    for dx in (0.0, 0.0008):
        world = World(tmp_path / str(dx) / "run")
        world.page(0.0, setup_index=1)
        for name, frame_t, t, x in (("a", 9.875, 10.0, 0.0), ("b", 10.0, 10.0, 0.008), ("c", 11.0, 11.0, 0.004)):
            world.stop(name, frame_t, (x, 0.0), (0.0, 0.0))
            world.clocked(name, t)
        world.track[1]["tip_m"][0] += dx
        argv = world.write([world.motion("a", "b")])
        got[dx] = {tip: score([*argv, "--tip", tip])["per_run"]["run"] for tip in ("prefix", "file")}
        gauge = got[dx]["prefix"]["gauge"]["wrist_1"]
        assert gauge["tip_readings"] == 1 and gauge["tip_cam_m"] == pytest.approx(TIP.tolist(), abs=1e-9)
        assert got[dx]["prefix"]["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 2, "made": 1, "no_motion": 1}
    for tip in ("prefix", "file"):   # bit for bit: the second reading's tip is in no fit
        assert got[0.0][tip]["residuals_mm"] == got[0.0008][tip]["residuals_mm"]
        assert got[0.0][tip]["gauge"]["wrist_1"]["tip_cam_m"] == got[0.0008][tip]["gauge"]["wrist_1"]["tip_cam_m"]
    assert got[0.0008]["prefix"]["gauge"]["wrist_1"]["tip_later_p90_mm"] > 0.5   # and is said to stand apart from it


@needs_replay
def test_a_fault_in_the_tag_reader_ends_the_replay_and_is_no_damaged_capture(tmp_path, capsys, monkeypatch):
    """Every exception a damaged depth file can raise was caught around the whole of a frame's decoding: a
    KeyError out of the tag reader, after the archive was read, was one more invalid capture and exit 0."""
    cv2 = pytest.importorskip("cv2")
    import track_replay
    import wrist_cameras

    serial = {c["role"]: c["serial"] for c in wrist_cameras.registry(scorer.REPO)}
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    world = still_forearm(tmp_path / "run")
    argv = world.write()
    frames = [argv[0], "--frames", *argv[3:]]
    depth_file(world, "s0-hover", {"serial": serial["wrist_1"]})
    cv2.imwrite(str(world.path / "track" / "s0-hover.png"), np.zeros((32, 32, 3), np.uint8))
    run = score(frames)["per_run"]["run"]   # read, and no tag in it: the frame is no use and the replay goes on
    assert run["left_out"] == {"no_usable_frame": 5, "no_tags": 1, "missing_rgb_or_depth": 4}
    for fault in (KeyError("fault in read_tags"), TypeError("fault in read_tags"), RuntimeError("fault in read_tags")):
        def broken(*_, fault=fault):
            raise fault

        monkeypatch.setattr(track_replay, "read_tags", broken)
        assert f"track filter-replay: {type(fault).__name__}: " in refused(frames, capsys)


@needs_replay
def test_frames_and_a_star_file_refuse_the_same_pairs_and_no_copy_without_one(tmp_path, capsys, monkeypatch):
    """With --frames every stored reading's time was asked for a second capture before any pair was matched. One
    usable anchor timed with a discarded capture, and no later frame to match it to, was refused, while the star
    file of that same copy, which holds no motion, scored its one stop."""
    import track_replay

    def copy(name, later):
        world = World(tmp_path / name / "run")
        world.page(0.0, setup_index=1)
        world.stop("p", 10.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("late", 10.0, (0.001, 0.0), (0.0, 0.0), fit_s=0.5, field="apart")
        for k in range(later):
            world.stop(f"q{k}", 12.0 + k, (0.002, 0.0), (0.0, 0.0))
        usable = [stop for stop in world.stops if stop != "late"]
        star = {"tracker": "skin_dense", "run": "run", "star": {
            "frames": dict.fromkeys(usable, "wrist_1"), "anchors": ["p"], "reset": "move"}}
        argv = world.write([star, *({**world.motion("p", stop), "run": "run"} for stop in usable[1:])])
        held = [types.SimpleNamespace(name=stop, camera="wrist_1", t=world.stops[stop].t) for stop in usable]
        monkeypatch.setattr(track_replay, "load_run_frames", lambda *_, **__: ({"wrist_1": held}, {}, {}))
        return argv, [argv[0], "--frames", *argv[3:]]

    matched = []
    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    monkeypatch.setattr(track_replay, "evaluate_pair", lambda *pair, **_: matched.append(pair))
    cache, frames = copy("alone", later=0)
    got = [score(argv)["per_run"]["run"] for argv in (frames, cache)]
    assert got[0]["counts"] == got[1]["counts"] == {"anchors": 1, "anchor_setup": 1} and not matched
    assert got[0]["left_out"] == got[1]["left_out"] == {"not_fed_to_the_filter": 1}
    assert got[0]["residuals_mm"] == got[1]["residuals_mm"] and len(got[0]["residuals_mm"]["tags"]["next"]) == 1
    cache, frames = copy("paired", later=1)   # a pair to match from the tied anchor: refused alike, and unmatched
    said = [refused(argv, capsys) for argv in (frames, cache)]
    assert said[0] == said[1] and "p and late are both wrist_1's captures" in said[0] and not matched


# --- what the re-review of the fourth fixes found ---------------------------------------------------------------------
def page_event(stop, stamp) -> dict:
    return {"kind": "page", "stamp": stamp, "text": f"track {stop}: read"}


def test_a_page_event_times_only_the_capture_that_is_its_own():
    """The harness pairs the longest ordered run of stopped rows and page events. Where a retried stop is short
    of an event that is one of several pairings, and an event of the later retry was taken for the earlier one."""
    import track_replay as tr

    nan, inf = float("nan"), float("inf")
    rows = [{"op": "a", "fit_s": 0.25}, {"op": "v", "fit_s": 3.0}, {"op": "a", "fit_s": 0.25}, {"op": "v", "fit_s": 0.5},
            {"op": "b", "fit_s": 0.25}, {"op": "s1", "moving": True, "fit_s": 0.25}]
    whole = [page_event("a", 20.25), page_event("v", 20.5), page_event("a", 22.25), page_event("v", 22.5), page_event("b", 30.25)]
    assert scorer.event_times(tr, rows, whole) == {0: 20.0, 1: 17.5, 2: 22.0, 3: 22.0, 4: 30.0}
    # A stop with fewer events than captures: the harness still pairs the later view's event with the earlier view.
    partial = [whole[0], whole[3], whole[4]]
    assert tr.stop_timestamps(rows, partial) == {0: 20.25, 1: 22.5, 4: 30.25}
    assert scorer.event_times(tr, rows, partial) == {4: 30.0} and set(scorer.paired(tr, rows, partial)) == {4}
    # And one with more: an event too many, a duplicate, a stroke's own line that names no stop.
    drew = {"kind": "page", "stamp": 31.0, "text": "track s1: 4 readings while it drew, 3 taken"}
    assert set(scorer.event_times(tr, rows, [*whole, page_event("b", 31.0)])) == {0, 1, 2, 3}
    assert set(scorer.event_times(tr, rows, [*whole, drew, {"kind": "error", "stamp": 9.0, "text": "track b: lost"}])) == set(range(5))
    # Events out of the rows' order pair with what the order allows, each event still its own stop's.
    assert scorer.event_times(tr, rows, [whole[4], *whole[:4]]) == {0: 20.0, 1: 17.5, 2: 22.0, 3: 22.0}
    # A stamp that is no finite number times nothing, and neither does a fit time that is no duration.
    for stamp in (nan, inf, True, "30.25", None, [30.25]):
        assert set(scorer.event_times(tr, rows, [*whole[:4], page_event("b", stamp)])) == {0, 1, 2, 3}, stamp
    for fit_s in (-0.25, nan, inf, True, "0.25", None, [0.25]):
        assert set(scorer.event_times(tr, [*rows[:4], {"op": "b", "fit_s": fit_s}], whole)) == {0, 1, 2, 3}, fit_s
    assert set(scorer.event_times(tr, [*rows[:4], {"op": "b"}], whole)) == {0, 1, 2, 3}


def retried(path, later: float, complete: bool, view: dict, base=(0.002, 0.0)) -> World:
    """A stop read twice, each time by the session camera (stamped by the session at 20 and 22 s) and then by
    wrist_2, whose first fit ran 3 s on a frame of 17.5 s and whose second's page event is logged at `later`.
    `view` is what the filter made of both views. Without `complete` the copy has lost the first view's page
    event and the second primary's, so the stop's one view event is the second retry's."""
    world = World(path, views=["wrist_2"])
    world.page(0.0, setup_index=1)
    world.ledger[0]["t_clock"] = 0.0
    world.stop("base", 10.0, base, (0.0, 0.0))
    world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
    world.clocked("a", 20.0)
    world.stop("a-wrist_2", 17.5, (0.0, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=3.0, **view)
    world.stop("a", 22.0, (0.001, 0.0), (0.0, 0.0))
    world.clocked("a", 22.0)
    world.stop("a-wrist_2", later - 0.625, (0.001, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=0.625, **view)
    world.overhead(14.0, (0.0, 0.0))
    world.overhead(19.9, (0.004, 0.0))
    if not complete:
        world.events = [world.events[i] for i in (0, 1, 4)]
    return world


@needs_replay
@pytest.mark.parametrize("view, base", [({"field": "apart"}, (0.002, 0.0)), ({"accepted": False}, (0.002, 0.0)),
                                        ({"field": "apart"}, (0.0, 0.0)), ({}, (0.002, 0.0))])
def test_a_later_retrys_page_event_sets_no_earlier_retrys_cutoff(tmp_path, view, base):
    """A view the filter never took was timed by whichever page event the longest pairing gave it. With the first
    retry's view event lost, the second's was paired with the first: moving that one event from 22.375 to
    23.375 s moved the first retry's cutoff from 19.375 to 20 s, past the overhead's reading of 19.9 s, and its
    score from 0 to 2.16 mm. So did a view the filter took, fed by the harness at that same event less its fit.
    With `base` where the first retry stands the two fit one pose, the session's stamp is neither's, and the first
    retry's own time was that pairing's too."""
    pr, tr = scorer._modules(scorer.REPO)

    def scored(complete, later):
        world = retried(tmp_path / f"{complete}-{later}" / "run", later, complete, view, base)
        argv = world.write()
        copy = scorer.read_copy(world.path, pr, tr, scorer.build_parser().parse_args(argv))
        cuts = [copy.cuts[id(row)] for row in copy.run.rows if id(row) in copy.cuts]
        return cuts, [(row["op"], row["t"]) for row in copy.run.rows], score(argv)["per_run"]["run"]

    part = {later: scored(False, later) for later in (22.375, 23.375)}
    cuts, fed, run = part[22.375]
    assert part[23.375][:2] == (cuts, fed) and part[23.375][2]["residuals_mm"] == run["residuals_mm"]   # bit for bit
    stamped = base != (0.0, 0.0)   # the first retry has the session's own stamp, or no time the copy vouches for
    assert cuts == ([10.0, 20.0, 22.0] if stamped else [10.0, 22.0])   # no view event is either retry's own
    assert fed == [("base", 10.0), *([("a", 20.0)] if stamped else []), ("a", 22.0)]   # nor is a view fed by one
    assert run["left_out"].get("no_recoverable_time", 0) == (0 if view else 2) + (0 if stamped else 1)
    (said,) = [text for text in run["missing"] if "no time of their own" in text]   # and each such view is named
    assert said.startswith("2 views not fed to the filter have no time of their own (a-wrist_2, a-wrist_2: " if stamped
                           else "1 views not fed to the filter have no time of their own (a-wrist_2: ")
    # Every event there, each view is its own retry's capture and starts its stop: fed or not.
    whole = {later: scored(True, later) for later in (22.375, 23.375)}
    assert [got[0] for got in whole.values()] == [[10.0, 17.5, 21.75], [10.0, 17.5, 22.0]]
    assert all(got[2]["residuals_mm"]["tags"]["next"][1] == pytest.approx(0.0, abs=1e-9) for got in whole.values())


@needs_replay
def test_a_capture_the_copy_has_no_row_of_is_still_an_end_a_motion_could_have(tmp_path, capsys):
    """The captures a motion could name were the stopped rows of track.jsonl. With the late capture's row gone,
    and its page event and its frame still in the copy, the 10 s stop was the one capture at its time and took
    the late capture's motion: 0.8 mm on it moved the 10.5 s stop's score from 0.10 to 0.30 mm, exit 0."""
    def copy(name, off, keep):
        argv = late_capture(tmp_path / name / "run", off)
        run_dir = scorer.Path(argv[0])
        track, events = run_dir / "track.jsonl", run_dir / "events.jsonl"
        assert json.loads(track.read_text().splitlines()[-1])["op"] == "d"
        track.write_text("".join(line + "\n" for line in track.read_text().splitlines()[:-1]))
        if "event" not in keep:
            events.write_text("".join(line + "\n" for line in events.read_text().splitlines() if "track d:" not in line))
        if "frame" not in keep:
            (run_dir / "track" / "d.png").unlink()
        return argv

    shown = {("event", "frame"): "1 page event names it and track/ keeps a frame of it", ("event",): "1 page event names it",
             ("frame",): "track/ keeps a frame of it"}
    for keep, how in shown.items():
        for off in (0.0, 0.0008):
            argv = copy(f"{'-'.join(keep)}-{off}", off, keep)
            err = refused(argv, capsys)
            assert f"run: d (no stopped row of it in track.jsonl: {how}) is a capture that the copy gives no time" in err
            assert "may be wrist_1's" in err and "not scored" in err
            motions = scorer.Path(argv[2])
            motions.write_text(motions.read_text().splitlines()[-1] + "\n")   # the late capture's motion alone
            assert "run: d (no stopped row of it in track.jsonl: " in refused(argv, capsys)
            motions.write_text("")   # no motion to bind: scored, and the capture said
            run = score(argv)["per_run"]["run"]
            assert any(f"1 stopped captures have no row of track.jsonl (d (no stopped row of it in track.jsonl: {how}))"
                       in text for text in run["missing"])
    # A stop with one page event more than rows has a capture without a row too, and its rows' events are not theirs.
    argv = late_capture(tmp_path / "twice" / "run", 0.0, later=10.2)
    events = scorer.Path(argv[0]) / "events.jsonl"
    events.write_text(events.read_text() + json.dumps(page_event("c", EPOCH + 12.0)) + "\n")
    err = refused(argv, capsys)
    assert "run: c (track.jsonl line 3) and c (1 stopped row of it in track.jsonl: 2 page events name it) are captures" in err
    # A capture of a camera the motion is not of is an end of it all the same: nothing says whose a rowless one was.
    lone = held_copy([("s1", None, 1.0), ("s2", None, 2.0), ("v1", "wrist_2", 1.0), ("v2", "wrist_2", 2.0)])
    lone.captures.append(scorer.Capture(None, "x", None, None, "no stopped row of it in track.jsonl: track/ keeps a frame of it"))
    for camera in ("wrist_1", "wrist_2"):
        with pytest.raises(ValueError, match=rf"x \(no stopped row of it in track.jsonl: .*may be {camera}'s"):
            scorer.hops(lone, [scorer.Motion(camera, 1.0, 2.0, np.eye(4), 100)])
    assert scorer.hops(lone, [scorer.Motion("wrist_1", 5.0, 6.0, np.eye(4), 100)])[1] == {"between_no_captures_of_a_copy": 1}


@needs_replay
@pytest.mark.parametrize("fit_s", [-1.25, True, float("inf"), float("nan"), "1.25", None])
def test_a_fit_time_that_is_no_duration_times_no_capture(tmp_path, capsys, fit_s):
    """A capture was timed by its page event less whatever number its fit time made. A late capture whose fit
    time read -1.25 s was timed after its own page event, away from the 10 s stop it stood at, and that stop took
    its motion: 0.8 mm on it moved the 10.5 s stop's score from 0.10 to 0.30 mm with every row and event there."""
    for off in (0.0, 0.0008):
        argv = late_capture(tmp_path / str(off) / "run", off)
        track = scorer.Path(argv[0]) / "track.jsonl"
        rows = [json.loads(line) for line in track.read_text().splitlines()]
        rows[-1]["fit_s"] = fit_s
        track.write_text("".join(json.dumps(row) + "\n" for row in rows))
        err = refused(argv, capsys)
        assert "run: d (track.jsonl line 4) is a capture of wrist_1 that the copy gives no time" in err
        assert "no fit time that is a duration" in err and "not scored" in err
    # A stop the filter took, timed by its page event: fed at its capture's time or not at all, never after its event.
    world = still_forearm(tmp_path / "fed" / "run")
    world.track[2]["fit_s"] = fit_s
    run = score(world.write())["per_run"]["run"]
    assert run["readings"] == 4 and run["left_out"]["no_recoverable_time"] == 1
    assert len(run["residuals_mm"]["tags"]["next"]) + len(run["residuals_mm"]["tags"]["next_few"]) == 4


@needs_replay
def test_a_view_of_a_hold_that_the_filter_never_took_orders_no_stop(tmp_path, capsys):
    """A view the filter never took, timed before a stop read ahead of it, is refused: its own stop would be scored
    as of before that one. A hold is asked no prediction, and its rejected view of 19.75 s refused a copy whose
    two scored stops, of 20 and 24 s, it had no part in."""
    def ordered(name, hold, view, at=20.5):
        world = World(tmp_path / name / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        world.ledger[0]["t_clock"] = 0.0
        world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("b", at, (0.001, 0.0), (0.001, 0.0), hold=hold)
        if view is not None:
            world.stop("b-wrist_2", 19.75, (0.001, 0.0), (0.001, 0.0), camera="wrist_2", fit_s=1.25, hold=hold, **view)
        world.stop("c", 24.0, (0.002, 0.0), (0.001, 0.0))
        world.overhead(19.9, (0.004, 0.0))
        return world.write()

    control = score(ordered("control", True, None))["per_run"]["run"]
    assert len(control["residuals_mm"]["tags"]["next"]) == 2
    for name, view in (("rejected", {"accepted": False}), ("apart", {"field": "apart"}), ("unread", {"residual_m": None})):
        held = score(ordered(name, True, view))["per_run"]["run"]
        assert held["residuals_mm"] == control["residuals_mm"], name   # bit for bit: the view is in no score
        assert not any("no time of their own" in text for text in held["missing"])
        err = refused(ordered(f"{name}-scored", False, view), capsys)   # of a stop that is scored, as before
        assert "b-wrist_2 is timed 0.250 s before a, a stop read ahead of it: the filter never took it" in err
    # The hold's own reading is fed, and so is a view of it the filter took: each is held to the order as ever.
    err = refused(ordered("early", True, None, at=19.5), capsys)
    assert "b is timed 0.500 s before a, a stop read ahead of it: fed at that time it would be in that stop's score" in err
    err = refused(ordered("taken", True, {}), capsys)
    assert "b-wrist_2 is timed 0.250 s before a, a stop read ahead of it: fed at that time" in err


@needs_replay
def test_frames_ask_of_a_pair_what_a_file_asks_of_its_motion_and_in_that_order(tmp_path, capsys, monkeypatch):
    """--frames asked whether a pair's captures could be told apart before whether the pair ran forward in time,
    and a file's rows the other way round. Two usable frames observed at one time and fed at two were refused
    with --frames, while their star file left the row out as not forward in time and scored both stops."""
    import track_replay

    def copy(name, second, late=False, count=400):
        world = World(tmp_path / name / "run")
        world.page(0.0, setup_index=1)
        world.stop("a", 10.0, (0.0, 0.0), (0.0, 0.0), fit_s=0.125)
        world.clocked("a", 10.0)
        if late:   # a capture the filter never took, timed where the anchor stands
            world.stop("late", 10.0, (0.003, 0.0), (0.0, 0.0), fit_s=0.5, field="apart")
        world.stop("b", second, (0.001, 0.0), (0.0, 0.0), fit_s=0.625)
        world.clocked("b", 10.5)
        usable = ["a", "b"]
        star = {"tracker": "skin_dense", "run": "run", "star": {
            "frames": dict.fromkeys(usable, "wrist_1"), "anchors": ["a"], "reset": "move"}}
        argv = world.write([star, {**world.motion("a", "b", count=count), "run": "run"}])
        held = [types.SimpleNamespace(name=stop, camera="wrist_1", t=world.stops[stop].t) for stop in usable]
        monkeypatch.setattr(track_replay, "load_run_frames", lambda *_, **__: ({"wrist_1": held}, {}, {}))
        return argv, [argv[0], "--frames", *argv[3:]]

    matched = []

    def pair(*frames, **_):
        matched.append(frames)
        return types.SimpleNamespace(fits={}, counts={})

    monkeypatch.setattr(track_replay, "LoFTRMatcher", lambda **_: None)
    monkeypatch.setattr(track_replay, "evaluate_pair", pair)
    cache, frames = copy("equal", second=10.0)
    got = {name: score(argv) for name, argv in (("frames", frames), ("cache", cache))}
    runs = [payload["per_run"]["run"] for payload in got.values()]
    assert runs[0]["counts"] == runs[1]["counts"] == {"anchors": 1, "anchor_setup": 1, "framed": 1, "no_motion": 1}
    assert runs[0]["residuals_mm"] == runs[1]["residuals_mm"] and len(runs[0]["residuals_mm"]["tags"]["next"]) == 2
    assert not matched   # a pair that is not forward in time is matched by neither
    assert runs[0]["left_out"] == {"not_forward_in_time": 1} and got["cache"]["motions_left_out"] == {"not_forward_in_time": 1}
    cache, frames = copy("backward", second=9.5)   # the second frame observed before the anchor's: the same
    assert score(frames)["per_run"]["run"]["left_out"] == {"not_forward_in_time": 1} and not matched
    assert score(cache)["motions_left_out"] == {"not_forward_in_time": 1}
    cache, frames = copy("forward", second=10.25)   # a pair forward in time is matched once
    assert score(frames)["per_run"]["run"]["left_out"] == {"unsolved": 1} and len(matched) == 1
    assert score(cache)["per_run"]["run"]["counts"]["made"] == 1
    # Forward, and the anchor timed with another capture: refused alike, before a match is made or counted. A
    # file's row of too few matches is asked the same, as the pair is before its matches can be counted.
    for name, count in (("tied", 400), ("tied-weak", 12)):
        cache, frames = copy(name, second=10.25, late=True, count=count)
        said = [refused(argv, capsys) for argv in (frames, cache)]
        assert said[0] == said[1] and "a and late are both wrist_1's captures" in said[0] and len(matched) == 1
    # Not forward in time, the same tie refuses neither: the row is left out before its captures are asked after.
    cache, frames = copy("tied-equal", second=10.0, late=True)
    assert score(frames)["per_run"]["run"]["left_out"] == {"not_forward_in_time": 1, "not_fed_to_the_filter": 1}
    assert score(cache)["motions_left_out"] == {"not_forward_in_time": 1} and len(matched) == 1


def test_a_motion_of_too_few_matches_is_left_out_once_its_captures_are_told_apart():
    def move(t0, t1, count, run=None, camera="wrist_1"):
        return scorer.Motion(camera, t0, t1, np.eye(4), count, run)

    clear = held_copy([("s1", None, 1.0), ("s2", None, 2.0)])
    owned, left = scorer.bind([move(1.0, 2.0, 12), move(1.0, 2.0, 60), move(1.0, 7.0, 12), move(2.0, 1.0, 12)], [clear], 60)
    assert [hop.motion.count for hop in owned["run"]] == [60]
    assert left == {"below_min_matches": 2, "not_forward_in_time": 1}   # counted as when a file's rows were dropped unread
    twice = held_copy([("s1", None, 1.0), ("s2", None, 2.0), ("again", None, 2.0), ("lost", "wrist_2", None),
                       ("v1", "wrist_2", 1.0)])
    with pytest.raises(ValueError, match="s2 and again are both wrist_1's captures"):
        scorer.bind([move(1.0, 2.0, 12)], [twice], 60)
    with pytest.raises(ValueError, match=r"lost \(track.jsonl line 4\) is a capture of wrist_2"):
        scorer.bind([move(1.0, 2.0, 12, camera="wrist_2")], [twice], 60)
    assert scorer.bind([move(2.0, 2.0, 12), move(2.0, 1.0, 400)], [twice], 60)[1] == {"not_forward_in_time": 2}
    # A weak motion carries nothing, so it is refused for no other camera's frame and for no second holder of it.
    other = held_copy([("o1", None, 1.0), ("o2", None, 2.0)])
    other.path = scorer.Path("other")
    assert scorer.bind([move(1.0, 2.0, 12)], [clear, other], 60)[1] == {"below_min_matches": 1}
    assert scorer.bind([move(1.0, 2.0, 12, camera="wrist_9")], [clear], 60)[1] == {"below_min_matches": 1}
    with pytest.raises(ValueError, match="run and other hold frames of one camera at one time"):
        scorer.bind([move(1.0, 2.0, 60)], [clear, other], 60)
    with pytest.raises(ValueError, match="a motion of wrist_9, which is neither"):
        scorer.bind([move(1.0, 2.0, 60, camera="wrist_9")], [clear], 60)


@needs_replay
def test_what_is_no_number_or_no_object_in_an_input_is_refused_by_its_name(tmp_path, capsys):
    """A time written as a string, `true` for a count and a list for a log's row were read as numbers and rows:
    numpy and float() take the first two, and the third was an AttributeError's traceback."""
    world = still_forearm(tmp_path / "run")
    names = list(world.stops)
    good = world.motion(names[0], names[1])
    argv = world.write([good])
    motions = scorer.Path(argv[2])

    def changed(**value):
        row = json.loads(json.dumps(good))
        row["value"].update(value)
        return row

    inf = float("inf")
    eye = np.eye(4).tolist()
    for row, said in ((changed(t0=str(good["value"]["t0"])), "a motion needs a camera frame, finite t0 and t1"),
                      (changed(t1=True), "a motion needs"), (changed(t1=inf), "a motion needs"),
                      (changed(matrix=[["1", 0, 0, 0], *eye[1:]]), "a motion needs"),
                      (changed(matrix=[[True, 0, 0, 0], *eye[1:]]), "a motion needs"),
                      (changed(frame=["wrist_1"]), "a motion needs"),
                      ({**good, "count": True}, "a motion's count is a whole number"),
                      ({**good, "count": "400"}, "a motion's count"), ({**good, "count": inf}, "a motion's count"),
                      ({**good, "count": -1}, "a motion's count"), ({**good, "run": 7}, "a motion's count")):
        motions.write_text(json.dumps(row) + "\n")
        assert f"readings.jsonl:1: {said}" in refused(argv, capsys), row
    motions.write_text(json.dumps({**good, "count": None}) + "\n")   # no count is no matches: left out, not refused
    assert score(argv)["motions_left_out"] == {"below_min_matches": 1}
    star = {"tracker": "skin_dense", "run": "run", "star": {"reset": "move", "frames": dict.fromkeys(names, "wrist_1"),
                                                           "anchors": [names[0]]}}
    for frames, anchors in (({names[0]: ["wrist_1"]}, [names[0]]), (dict.fromkeys(names, "wrist_1"), [[names[0]]])):
        motions.write_text(json.dumps({**star, "star": {**star["star"], "frames": frames, "anchors": anchors}}) + "\n")
        assert "a star row names its run, its reset, its frames and its anchors" in refused(argv, capsys)
    motions.write_text(json.dumps(good) + "\n")
    gauge = scorer.Path(argv[-1])
    held = json.loads(gauge.read_text())
    for cal, said in (([held], "a gauge calibration is a JSON object"),
                      ({**held, "axis_cam": [str(v) for v in held["axis_cam"]]}, "axis_cam is three finite numbers"),
                      ({**held, "axis_cam": [0.0, 0.0, 0.0]}, "axis_cam is three finite numbers, not all zero"),
                      ({**held, "axis_cam": held["axis_cam"][:2]}, "axis_cam is three"),
                      ({**held, "tip_cam_m": [0.0, True, 0.15]}, "tip_cam_m is three finite numbers"),
                      ({**held, "tip_cam_m": [0.0, float("nan"), 0.15]}, "tip_cam_m is three finite numbers")):
        gauge.write_text(json.dumps(cal))
        assert f"gauge.json: {said}" in refused(argv, capsys)
    gauge.write_text(json.dumps(held))
    for log in ("track.jsonl", "ledger.jsonl", "events.jsonl"):
        path = world.path / log
        whole = path.read_text()
        for line, said in (("[]", f"{log}:2: a row of this log is a JSON object, not a list"),
                           ("7", f"{log}:2: a row of this log is a JSON object, not a int"),
                           ('{"op": ', f"{log}:2: not JSON")):
            first, _, rest = whole.partition("\n")
            path.write_text(f"{first}\n{line}\n{rest}")
            assert said in refused(argv, capsys)
        path.write_text(whole)
    assert score(argv)["per_run"]["run"]["counts"]["made"] == 1   # put back, the copy scores as before
    # A logged tip that is no point is in no fit of the pen tip, and a session stamp that is no number feeds no row.
    world.track[0]["tip_m"] = ["0.004", 0.0, 0.15]
    world.track[1]["tip_m"] = [0.004, 0.0]
    run = score(world.write([good]))["per_run"]["run"]
    assert run["gauge"]["wrist_1"]["tip_source"] == scorer.TIPS["file"] and run["counts"]["made"] == 1
    world = still_forearm(tmp_path / "stamped" / "run")
    for k, stop in enumerate(world.stops):
        world.clocked(stop, 10.0 + 8.0 * k)
    world.readings[2]["t"] = float("nan")
    run = score(world.write())["per_run"]["run"]
    assert run["readings"] == 4 and run["left_out"]["no_recoverable_time"] == 1


@needs_replay
def test_a_capture_is_a_camera_of_the_copys_and_a_view_its_own_stops(tmp_path, capsys):
    """Two more ways a capture's row could take it out of what it stood for. Naming a camera the copy does not have
    was asked only of the rows the filter took: on the late capture's row, which it never took, it left the 10 s
    stop the one capture of the session camera at its time, as losing the row did. And a view the filter never took
    set its stop's cutoff only when it was named after it: under another name it set none."""
    for camera in ("wrist_9", 7, ["wrist_1"]):
        for off in (0.0, 0.0008):
            argv = late_capture(tmp_path / f"{camera}-{off}" / "run", off)
            track = scorer.Path(argv[0]) / "track.jsonl"
            rows = [json.loads(line) for line in track.read_text().splitlines()]
            rows[-1]["camera"] = camera
            track.write_text("".join(json.dumps(row) + "\n" for row in rows))
            err = refused(argv, capsys)
            assert f"readings of {camera}, which no stack.yaml here names as a further view (page.track.cameras)" in err
    for change in ({"field": "apart"}, {"accepted": False}, {}):
        world = World(tmp_path / f"renamed-{len(change)}-{'field' in change}" / "run", views=["wrist_2"])
        world.page(0.0, setup_index=1)
        world.ledger[0]["t_clock"] = 0.0
        world.stop("base", 10.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
        world.stop("elsewhere", 19.75, (0.0, 0.0), (0.0, 0.0), camera="wrist_2", fit_s=0.625, **change)
        world.overhead(14.0, (0.0, 0.0))
        world.overhead(19.9, (0.004, 0.0))
        err = refused(world.write(), capsys)
        assert "run: elsewhere (track.jsonl line 3) is a stopped reading of wrist_2 and follows a (line 2)" in err
        assert "a further view is logged as <stop>-wrist_2 after its stop's own reading" in err and "not scored" in err
    world = World(tmp_path / "first" / "run", views=["wrist_2"])   # and one logged ahead of every stop
    world.page(0.0, setup_index=1)
    world.stop("a-wrist_2", 10.0, (0.0, 0.0), (0.0, 0.0), camera="wrist_2")
    world.stop("a", 10.1, (0.0, 0.0), (0.0, 0.0))
    assert "a-wrist_2 (track.jsonl line 1) is a stopped reading of wrist_2 and follows no stop" in refused(world.write(), capsys)


@needs_replay
def test_retry_row_index_and_boolean_stamps_do_not_leak(tmp_path, capsys):
    """A retry with an invalid fit duration cannot inherit a later retry's event by name, and JSON booleans in
    run.jsonl page events or track-readings.jsonl overhead_tags are never coerced to 1.0 s."""
    pr, tr = scorer._modules(scorer.REPO)
    for bad_fit in (-0.25, None, "0.25", True):
        for end in (22.0, 23.0):
            w = World(tmp_path / f"retry-{bad_fit}-{end}" / "run")
            w.page(0.0, setup_index=1)
            w.ledger[0]["t_clock"] = 0.0
            w.stop("base", 10.0, (0.002, 0.0), (0.0, 0.0))
            w.stop("a", 20.0, (0.0, 0.0), (0.0, 0.0))
            w.stop("a", 22.0, (0.001, 0.0), (0.0, 0.0))
            w.track[1]["fit_s"] = bad_fit
            w.events[-1]["stamp"] = EPOCH + end + 0.25
            w.overhead(14.0, (0.0, 0.0))
            w.overhead(22.6, (0.004, 0.0))
            argv = w.write()
            run = score(argv)["per_run"]["run"]
            copy = scorer.read_copy(w.path, pr, tr, scorer.build_parser().parse_args(argv))
            assert [r[scorer.ROW] for r in copy.run.rows] == [0, 2]
            assert run["left_out"] == {"no_recoverable_time": 1}
    # run.jsonl boolean timestamp refuses an ambiguous late capture just like events.jsonl.
    for dx in (0.0, 0.0008):
        argv = late_capture(tmp_path / f"run-bool-{dx}" / "run", dx)
        run_dir = scorer.Path(argv[0])
        ev_path = run_dir / "events.jsonl"
        events = [json.loads(line) for line in ev_path.read_text().splitlines()]
        ev_path.unlink()
        draw = [{"kind": "ros_event", "event": "page", "text": e["text"], "t": e["stamp"]} for e in events]
        draw[-1]["t"] = True
        (run_dir / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in draw))
        assert "gives no time" in refused(argv, capsys)
    # track-readings.jsonl boolean overhead_tags stamp is ignored rather than treated as t=1.0 s.
    out = {}
    for label, stamp in (("missing", None), ("bool", True)):
        w = World(tmp_path / f"ov-{label}" / "run")
        w.page(0.0, setup_index=1)
        w.ledger[0]["t_clock"] = 0.0
        w.stop("a", 0.1, (0.0, 0.0), (0.0, 0.0))
        w.clocked("a", 0.1)
        w.stop("b", 2.0, (0.0, 0.0), (0.0, 0.0))
        w.clocked("b", 2.0)
        w.overhead(0.05, (0.0, 0.0))
        if stamp is not None:
            w.overhead(1.0, (0.004, 0.0))
            w.readings[-1]["t"] = stamp
        out[label] = score(w.write())["per_run"]["run"]["residuals_mm"]["tags"]["next"]
    assert out["bool"] == out["missing"]
