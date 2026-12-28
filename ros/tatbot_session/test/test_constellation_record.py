"""A draw's constellation solves, written to its run's track/constellation.jsonl, replay offline to the same solve."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation
from tatbot_session import constellation_record
from tatbot_session.constellation import (
    CURVED_SOURCE,
    CameraIntrinsics,
    ConstellationReference,
    ConstellationTracker,
    OverheadObservation,
    WristObservation,
    project_points,
)

INTRINSICS = CameraIntrinsics(np.array([[430.0, 0.0, 424.0], [0.0, 430.0, 240.0], [0.0, 0.0, 1.0]]),
                              np.array([-0.05, 0.03, 0.0, 0.0, 0.0]))
OVERHEAD_BIAS = np.array([0.002, 0.012, -0.001])   # the overhead's offset from the wrist-built reference


def _square(centre, edge: float) -> np.ndarray:
    h = edge / 2
    return np.asarray(centre, float) + np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])


def _forearm() -> ConstellationReference:
    """Stickers at both ends of a 150 mm forearm: big ones the overhead reads, small ones only the wrist does."""
    corners = {
        197: _square((0.41, 0.165, 0.010), 0.015), 199: _square((0.39, 0.165, 0.020), 0.015),
        270: _square((0.415, 0.147, 0.002), 0.009), 198: _square((0.37, 0.0, 0.0), 0.015),
        271: _square((0.395, 0.017, -0.005), 0.009), 273: _square((0.387, 0.004, -0.002), 0.009),
    }
    bias = {m: np.tile(OVERHEAD_BIAS, (4, 1)) for m in (197, 198, 199, 270)}
    return ConstellationReference(corners, bias)


def _camera() -> np.ndarray:
    eye, look = np.array([0.39, 0.06, 0.18]), np.array([0.39, 0.08, 0.0])
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, np.cross(z, x), z, eye
    return pose


def _readings(ref: ConstellationReference, *, lifted: int | None = None):
    """The forearm moved 3 mm and turned 2 deg; `lifted` stands 6 mm off the skin, as a peeling sticker does."""
    turn = Rotation.from_euler("xyz", [2.0, -1.0, 1.5], degrees=True).as_matrix()
    centre = ref.centers().mean(axis=0)
    shift = np.array([0.003, -0.001, 0.001]) - (turn - np.eye(3)) @ centre
    moved = {m: c @ turn.T + shift + (np.array([0.0, 0.0, 0.006]) if m == lifted else 0.0)
             for m, c in ref.corners_base.items()}
    cam = _camera()
    wrist = WristObservation("wrist_1", cam, INTRINSICS,
                             {m: project_points(moved[m], cam, INTRINSICS) for m in (199, 270, 271, 273)})
    overhead = OverheadObservation({m: moved[m] + ref.overhead_bias[m] for m in (197, 198, 199)})
    return [wrist], overhead


def test_a_recorded_solve_replays_to_the_same_pose_and_peel_flags(tmp_path):
    ref = _forearm()
    trk = ConstellationTracker(ref, "forearm_medium")
    (tmp_path / "track").mkdir()
    recorder = constellation_record.Recorder(tmp_path)
    solved = []
    for t, lifted in ((1.0, None), (1.2, 197)):
        wrist, overhead = _readings(ref, lifted=lifted)
        start = constellation_record.seed(trk)
        warp = trk.update(wrist=wrist, overhead=overhead)
        recorder.solve(trk, t, "s0001", start, wrist, overhead, [], warp, peel_why="test" if warp.peel_flags else "")
        solved.append(warp)

    rows = constellation_record.load(tmp_path / "track" / constellation_record.FILE)
    assert [row["kind"] for row in rows] == ["reference", "solve", "solve"]   # the reference once, while unchanged
    assert not solved[0].peel_flags and 197 in solved[1].peel_flags   # the second solve has something to replay
    for (reference, row), want in zip(constellation_record.solves(rows), solved, strict=True):
        got = constellation_record.replay(reference, row)
        np.testing.assert_allclose(got.rot, want.rot, atol=1e-12)
        np.testing.assert_allclose(got.trans, want.trans, atol=1e-12)
        assert got.peel_flags == want.peel_flags
        assert row["peel_flags"] == {str(m): z for m, z in want.peel_flags.items()}


def test_a_changed_reference_is_written_again_before_the_solves_against_it(tmp_path):
    ref = _forearm()
    (tmp_path / "track").mkdir()
    recorder = constellation_record.Recorder(tmp_path)
    wrist, overhead = _readings(ref)
    for trk in (ConstellationTracker(ref, "forearm_medium"),
                ConstellationTracker(ref.transformed(np.eye(3), np.array([0.0, 0.01, 0.0])), "forearm_medium")):
        start = constellation_record.seed(trk)
        recorder.solve(trk, 2.0, "s0002", start, wrist, overhead, [], trk.update(wrist=wrist, overhead=overhead))
    rows = constellation_record.load(tmp_path / "track" / constellation_record.FILE)
    assert [row["kind"] for row in rows] == ["reference", "solve", "reference", "solve"]


def test_no_run_directory_writes_nothing():
    ref = _forearm()
    trk = ConstellationTracker(ref, "forearm_medium")
    wrist, overhead = _readings(ref)
    start = constellation_record.seed(trk)
    constellation_record.Recorder(None).solve(trk, 0.0, "", start, wrist, overhead, [], trk.update(wrist=wrist))


def _solved(ref, overhead, wrist=()):
    return ConstellationTracker(ref, "forearm_medium").update(wrist=list(wrist), overhead=overhead)


def _skin(ref, warp, m):
    return (ref.corners_base[m] @ warp.rot.T + warp.trans + warp.warps_m[m]).mean(axis=0)


def test_a_curved_reading_adds_to_the_solve_by_its_weight():
    """The model reads a sticker the detector missed: its place comes in, and more of it at a higher weight."""
    ref = _forearm()
    _, overhead = _readings(ref)
    skin_up = np.array([0.0, 0.0, 0.004])   # the skin under 198 has risen since set-up
    seen = {m: p for m, p in overhead.corners_base.items() if m != 198}
    curved = {198: overhead.corners_base[198] + skin_up}

    def rise(weight):
        obs = dataclasses.replace(overhead, corners_base=seen, curved_base=curved, curved_weight=weight)
        warp = _solved(ref, obs)
        return _skin(ref, warp, 198)[2] - (overhead.corners_base[198] - ref.overhead_bias[198]).mean(axis=0)[2], warp

    (none, unread), (some, light), (more, _) = rise(0.0), rise(0.1), rise(1.0)
    assert none < some < more
    assert more > 0.6 * skin_up[2]
    assert CURVED_SOURCE in light.modalities_used and CURVED_SOURCE not in unread.modalities_used


def test_a_curved_reading_far_from_the_last_solve_is_left_out():
    """The model alone reads the sticker at the elbow end: 2.8 mm off it is weighed in, 12 mm off it is refused."""
    ref = _forearm()
    wrist, overhead = _readings(ref)
    rest = {m: p for m, p in overhead.corners_base.items() if m != 198}

    def solve(offset, weight=0.1):
        obs = dataclasses.replace(overhead, corners_base=rest, curved_base={198: overhead.corners_base[198] + offset},
                                  curved_weight=weight)
        return _solved(ref, obs, wrist)

    without = solve(np.zeros(3), weight=0.0)
    near, far = solve(np.array([0.002, 0.0, 0.002])), solve(np.array([0.006, 0.0, 0.010]))
    assert 0.0005 < np.linalg.norm(_skin(ref, near, 198) - _skin(ref, without, 198)) < 0.0015
    for m in ref.corners_base:
        np.testing.assert_allclose(_skin(ref, far, m), _skin(ref, without, m), atol=1e-9)
    assert not near.peel_flags and not far.peel_flags


def test_a_light_reading_alone_never_reads_as_a_peel():
    ref = _forearm()
    trk = ConstellationTracker(ref, "forearm_medium")
    trk.update(overhead=_readings(ref)[1])
    wrist, lifted = _readings(ref, lifted=197)   # 6 mm off the skin
    only_the_model = dataclasses.replace(
        lifted, corners_base={m: p for m, p in lifted.corners_base.items() if m != 197},
        curved_base={197: lifted.corners_base[197]}, curved_weight=0.1)
    light = trk.update(wrist=wrist, overhead=only_the_model)
    assert CURVED_SOURCE in light.modalities_used and not light.peel_flags
    assert 197 in _solved(ref, lifted, wrist).peel_flags


def test_light_readings_alone_hold_no_solve():
    ref = _forearm()
    wrist, overhead = _readings(ref)
    only_the_model = dataclasses.replace(overhead, corners_base={}, curved_base=overhead.corners_base, curved_weight=0.1)
    assert not _solved(ref, only_the_model).locked
    assert CURVED_SOURCE in _solved(ref, only_the_model, wrist).modalities_used
    assert _solved(ref, dataclasses.replace(only_the_model, curved_weight=1.0)).locked   # earned the detector's weight


def test_each_overhead_readers_misses_are_judged_by_the_rest_of_the_solve(tmp_path):
    ref = _forearm()
    trk = ConstellationTracker(ref, "forearm_medium")
    (tmp_path / "track").mkdir()
    recorder = constellation_record.Recorder(tmp_path)
    wrist, overhead = _readings(ref)
    off = np.array([0.0, 0.0, 0.002])
    overhead = dataclasses.replace(overhead, curved_base={m: overhead.corners_base[m] + off for m in (197, 198)}, curved_weight=0.1)
    start = constellation_record.seed(trk)
    recorder.solve(trk, 1.0, "s0001", start, wrist, overhead, [], trk.update(wrist=wrist, overhead=overhead))

    misses = constellation_record.source_misses(constellation_record.load(tmp_path / "track" / constellation_record.FILE))
    assert [m["marker"] for m in misses] == [197, 198, 199]
    for miss in misses[:2]:
        np.testing.assert_allclose(np.subtract(miss["curved"], miss["detector"]), off, atol=1e-9)
        assert np.linalg.norm(miss["detector"]) < 0.0015
    assert misses[2]["curved"] is None
