"""page_filter.PageFilter: the print's offset from the wrist's fits and the overhead's marker moves (ros/README.md 4.4,
stencil tracking: what track.Tracker corrects each stroke by)."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session.page_filter import CAMERAS, PageFilter
from tatbot_session.track import Tracker

GAUGE = [[-0.006, -0.006], [0.006, -0.006], [0.006, 0.006], [-0.006, 0.006], [0.0, 0.0]]
ARM = np.array([-0.0015, 0.0004])
GRAD = np.array([[-0.25, 0.0], [0.0, 0.05]])   # the forearm heart's x gradient (2026-10-23)


def arm(u):
    return ARM + GRAD @ np.asarray(u, float)


def slid(dx, dy, turn=0.0):
    m = np.eye(3)
    m[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    m[:2, 2] = dx, dy
    return m


def residual(u, move, follow=None):
    """What a wrist reading at u on the page in use reads: the print point under the pen less u."""
    follow = np.eye(3) if follow is None else follow
    p = follow[:2, :2] @ u + follow[:2, 2]
    q = p + arm(p)
    return np.linalg.solve(move[:2, :2], q - move[:2, 2]) - u


def held(f, t0=0.0):
    for k, u in enumerate(GAUGE):
        assert f.add(t0 + 0.1 * k, u, arm(u), check=False, rms=0.0008, markers=6) == "added"
    return f


def test_the_holds_set_the_arms_error_and_the_strokes_readings_take_its_gradient_over():
    """On the forearm heart (2026-10-23) the gauge holds, read at the skin, showed no gradient across the arm where
    every hover and lift over it read -0.25 mm per mm: a hold weighs hold_m less than a stroke's reading."""
    f = PageFilter()
    for k, u in enumerate(GAUGE):
        f.add(0.1 * k, u, ARM, check=False, rms=0.0008, markers=6)          # the holds: the offset, no gradient
    assert np.linalg.norm(f.predict([[0.0, 0.0]])[0][0] - ARM) < 1e-3
    far = [[0.005, -0.003], [-0.005, 0.003]]
    assert all(np.linalg.norm(f.predict([u])[0][0] - arm(u)) > 1e-3 for u in far)   # the gradient not yet read
    for k, u in enumerate([[0.005, 0.004], [-0.006, 0.002], [0.002, -0.005], [-0.003, -0.004], [0.006, -0.001]] * 2):
        assert f.add(10.0 + 10 * k, u, arm(u), rms=0.0008, markers=5) == "added"
    for u in far:
        assert np.linalg.norm(f.predict([u])[0][0] - arm(u)) < 5e-4


def test_the_overheads_drift_moves_every_stroke_with_no_wrist_reading():
    """A forearm drifting 3 mm over a minute (2026-10-23, the heart's 4.4 mm in 6 min): the overhead's readings carry
    the correction there; the wrist only confirms it."""
    f = held(PageFilter())
    move = np.eye(3)
    for k in range(60):
        move = slid(-0.00005 * k, 0.0)
        f.overhead(1.0 + k, move, 6)
    u = np.array([0.004, 0.002])
    assert np.linalg.norm(f.predict([u])[0][0] - residual(u, move)) < 6e-4


def strokes(f, t0=10.0):
    """Stroke readings across the drawing after the holds: the filter's own once it has them."""
    for k, u in enumerate([[0.005, 0.004], [-0.006, 0.002], [0.002, -0.005], [-0.003, -0.004], [0.006, -0.001]] * 2):
        f.add(t0 + 10 * k, u, arm(u), rms=0.0008, markers=5)
    return f


def test_a_lone_misread_is_held_and_a_second_view_that_agrees_moves_the_sheet():
    f = strokes(held(PageFilter()))
    u, before = np.array([0.003, 0.003]), f.predict([[0.003, 0.003]])[0][0]
    jump = slid(0.006, 0.0)
    assert f.add(110.0, u, residual(u, jump), rms=0.0008, markers=5) == "held"
    assert np.allclose(f.predict([u])[0][0], before)                     # nothing taken from it
    assert f.add(111.0, u + 0.001, residual(u + 0.001, jump), rms=0.0008, markers=5) == "held"   # the same place again
    v = np.array([-0.004, 0.003])
    assert f.add(112.0, v, residual(v, jump), rms=0.0008, markers=5) == "moved"
    assert np.linalg.norm(f.predict([[0.0, 0.0]])[0][0] - residual(np.zeros(2), jump)) < 1e-3


@pytest.mark.parametrize("slide, markers", [(0.006, 2), (0.008, 21)])
def test_a_slide_over_the_stroke_stop_distance_holds_on_its_first_moving_frame(slide, markers):
    f = strokes(held(PageFilter(stroke_stop_m=0.005)))
    u = np.zeros(2)
    before = f.predict([u])[0]
    assert f.add(101.0, u, arm(u) + [0, slide], rms=0.00045, markers=markers, moving=True) == "held"
    assert f.jump() > 0.005
    np.testing.assert_allclose(f.predict([u])[0], before)


@pytest.mark.parametrize("stop_m, min_markers, markers, rms", [
    (0.0, 1, 6, 0.0002), (0.007, 1, 6, 0.0002), (0.005, 1, 1, 0.0002),
    (0.005, 3, 2, 0.0002), (0.005, 1, 6, 0.0015),
])
def test_an_ineligible_moving_frame_still_uses_the_original_gate(stop_m, min_markers, markers, rms):
    f = strokes(held(PageFilter(stroke_stop_m=stop_m, move_markers=min_markers)))
    u = np.zeros(2)
    assert f.add(101, u, arm(u) + [0.006, 0], rms=rms, markers=markers, moving=True) == "added"
    assert f.add(102, u, arm(u) + [0.020, 0], rms=rms, markers=markers, moving=True) == "held"


def test_moving_scatter_and_a_sparse_flank_offset_leave_no_held_jump():
    f = strokes(held(PageFilter(stroke_stop_m=0.005)))
    for k, noise in enumerate(np.random.default_rng(7).normal(0, 0.00035, (503, 2))):
        u = np.asarray(GAUGE[k % len(GAUGE)])
        assert f.add(101 + k * 0.5, u, arm(u) + noise, rms=0.0002, markers=7, moving=True) == "added"
    for k, u in enumerate(GAUGE[:2]):
        assert f.add(353 + k * 0.5, u, arm(u) + [0.004, 0], rms=0.0002, markers=2, moving=True) == "added"
    assert f.jump() == 0


def test_an_isolated_moving_fit_far_from_the_holds_keeps_its_moving_variance():
    # Two local holds place the offset near the start. The gradient out to the flank is still poorly known.
    f = PageFilter(stroke_stop_m=0.005)
    for k, u in enumerate(([0, 0], [0.001, 0])):
        f.add(k, u, [0, 0], rms=0.0002, markers=6)
    flank = [0, 0.020]
    assert f.add(5, flank, [0.007, -0.0095], rms=0.0002, markers=3, moving=True) == "added"
    assert f.jump() == 0


def test_readings_by_fewer_than_move_markers_never_move_the_sheet():
    """2026-11-15: a silicone print with a warped marker read 10 mm displaced wherever that marker was all the wrist
    saw; two such readings agreed and the page followed back and forth under a still skin. With move_markers 3 they
    are no evidence of a move, however many agree, while readings by three markers or more still move it."""
    f = strokes(held(PageFilter(move_markers=3)))
    u, v, jump = np.array([0.003, 0.003]), np.array([-0.004, 0.003]), slid(0.010, 0.0)
    before = f.predict([u])[0][0]
    for k, at in enumerate((u, v, u + 0.006, v - 0.006, u, v)):
        assert f.add(110.0 + k, at, residual(at, jump), rms=0.0008, markers=1 + k % 2) == "held"
    assert f.held is None and np.allclose(f.predict([u])[0][0], before)
    assert f.add(120.0, u, residual(u, jump), rms=0.0008, markers=3) == "held"
    assert f.add(121.0, v, residual(v, jump), rms=0.0008, markers=4) == "moved"


def test_readings_past_move_rms_m_never_move_the_sheet_and_still_track_a_still_one():
    """The stencil's fit takes readings up to 1.6 mm corner rms (32fd8a219); past the gate only one within move_rms_m
    (1.4 mm, the fit's cap before) decides a move: a 5-marker reading at 1.45 mm taken mid-shove had the page follow
    a sheet turned 5 deg short (sim2 xarm-mount-shove). Within the gate it is taken as any other."""
    f = strokes(held(PageFilter()))
    u, v, jump = np.array([0.003, 0.003]), np.array([-0.004, 0.003]), slid(0.010, 0.0)
    before = f.predict([u])[0][0]
    for k, at in enumerate((u, v, u + 0.006, v - 0.006)):
        assert f.add(110.0 + k, at, residual(at, jump), rms=0.0015, markers=5) == "held"
    assert f.held is None and np.allclose(f.predict([u])[0][0], before)
    assert f.jump(112.5) > 0.009 and f.jump(113.0) == 0.0   # no partner, yet the stroke under it stops
    assert f.add(120.0, u, residual(u, jump), rms=0.0013, markers=5) == "held"
    assert f.add(121.0, v, residual(v, jump), rms=0.0013, markers=5) == "moved"
    assert f.add(130.0, u, residual(u, jump), rms=0.0015, markers=5) == "added"


@pytest.mark.parametrize("moving", [False, True])
def test_readings_that_keep_pulling_one_way_move_the_sheet_and_a_stray_one_does_not(moving):
    """A bicep moved 6.5 mm while its stroke drew (2026-10-24): each reading, on one marker, weighs little, so the filter
    took the move a little at a time over some 17 s. wrist_n of them pulling one way past pull_gate open it at once,
    read at stops or while the stroke draws (moving_m leaves the pull to the stop's own noise)."""
    f, jump = strokes(held(PageFilter())), slid(0.0065, 0.0)
    verdicts = []
    for k in range(PageFilter().wrist_n):
        u = np.array([-0.001 + 0.0008 * k, 0.001])   # along a stroke: no two apart_m apart
        verdicts.append(f.add(110.0 + 0.5 * k, u, residual(u, jump), rms=0.0006, markers=1, moving=moving))
    assert "moved" in verdicts                            # within wrist_n readings, not ~30
    assert np.linalg.norm(f.predict([[0.0, 0.0]])[0][0] - residual(np.zeros(2), jump)) < 1e-3
    g, u = strokes(held(PageFilter())), np.array([0.001, 0.001])
    g.add(110.0, u, residual(u, slid(0.0015, 0.0)), rms=0.0006, markers=1, moving=moving)
    for k in range(1, PageFilter().wrist_n):
        v = np.array([0.001 * k, 0.0])
        assert g.add(110.0 + 0.5 * k, v, arm(v), rms=0.0006, markers=1, moving=moving) == "added"


# The owner's forearm, ros-draw run 6ba5 (2026-11-19): gauge-0, s0002's hover, its 23 readings while it drew and its
# lift, each (TCP on the page, residual, mm; rms mm; markers); then s0003's two hovers.
FOREARM = [([-2.75, -5.24], [-2.72, 1.59], 1.27, 11), ([-1.31, -4.80], [-2.66, 1.53], 1.16, 10),
           *[(u, r, 1.2, 9) for u, r in [([-1.31, -4.79], [-2.03, 1.49]), ([-1.14, -4.83], [-2.71, 1.59]),
                                         ([-1.12, -4.87], [-2.75, 1.67]), ([-1.11, -4.89], [-2.83, 1.74]),
                                         ([-1.11, -4.88], [-2.25, 1.55]), ([-1.12, -4.88], [-2.82, 1.60]),
                                         ([-1.11, -4.87], [-2.78, 1.69]), ([-2.02, -4.91], [-2.94, 1.79]),
                                         ([-2.71, -3.51], [-2.93, 1.76]), ([-1.59, -2.32], [-3.09, 1.72]),
                                         ([0.06, -2.61], [-3.15, 1.75]), ([0.85, -4.18], [-3.24, 1.90]),
                                         ([0.57, -5.61], [-3.08, 1.76]), ([-0.73, -6.73], [-2.84, 1.68]),
                                         ([-2.36, -6.80], [-2.93, 1.75]), ([-3.81, -5.91], [-3.02, 1.87]),
                                         ([-4.59, -4.36], [-2.99, 1.58]), ([-4.33, -2.46], [-3.10, 1.78]),
                                         ([-3.30, -1.22], [-3.15, 1.50]), ([-1.91, -0.40], [-3.22, 1.74]),
                                         ([-0.22, -0.41], [-2.58, 1.62]), ([1.39, -1.07], [-3.84, 2.07]),
                                         ([2.73, -1.91], [-3.25, 1.82])]],
           ([3.16, -2.24], [-2.12, 1.38], 1.49, 12)]
HOVER1 = ([7.37, -4.68], [-2.12 - 51.29, 1.38 + 68.29], 1.62, 7)   # "print -51.3 +68.3 mm off the page by 7 markers"
HOVER2 = ([3.46, -2.01], [15.77, -6.93], 0.78, 9)                   # +18.65 -8.55 mm from the plan


def forearm(f, *rows, t0=0.0):
    """The run's readings into f (the drawing's while it drew), then `rows` at s0003's hover: their verdicts."""
    for k, (u, r, rms, n) in enumerate(FOREARM):
        f.add(t0 + 0.5 * k, np.array(u) / 1e3, np.array(r) / 1e3, k > 0, rms=rms / 1e3, markers=n,
              moving=2 <= k < len(FOREARM) - 1)
    return [f.add(t0 + 20.0 + k, np.array(u) / 1e3, np.array(r) / 1e3, rms=rms / 1e3, markers=n)
            for k, (u, r, rms, n) in enumerate(rows)]


def test_a_lone_far_reading_after_still_ones_is_no_pull_and_two_that_agree_move_the_sheet():
    """s0003's hover on the owner's forearm (ros-draw run 6ba5, 2026-11-19): its first read no skin and the print 85 mm
    from where its second read it 17 mm off. The second, after s0002's still readings, made their mean a pull, and the
    arm stopped on one reading. Now a lone far one is held; two far ones agree only as one rigid move; a pull's
    readings agree with each other."""
    assert forearm(PageFilter(), HOVER2) == ["held"]                       # was 'moved': a pull of one
    assert forearm(PageFilter(), HOVER1, HOVER2) == ["held", "held"]      # a misread's (muted), then a lone far one
    sure = (HOVER1[0], HOVER1[1], 0.78, 9)                                 # had the misread been a sure fit
    assert forearm(PageFilter(), sure, HOVER2) == ["held", "held"]       # 85 mm apart: no second agreed
    f = PageFilter()
    again = ([HOVER2[0][0] - 5.0, HOVER2[0][1] + 3.0], [15.6, -6.8], 0.9, 8)   # the same move from 5.8 mm along
    assert forearm(f, HOVER2, again) == ["held", "moved"]
    assert np.linalg.norm(f.predict([np.array(HOVER2[0]) / 1e3])[0][0] - np.array(HOVER2[1]) / 1e3) < 1e-3
    g = PageFilter()                                                        # wrist_n readings of one move: a pull
    assert forearm(g, *[([HOVER2[0][0] + 0.8 * k, HOVER2[0][1]], [15.77, -6.93], 0.78, 9) for k in range(4)])[-1] \
        == "moved"


def test_a_reading_while_its_stroke_draws_weighs_moving_m_more_and_is_no_stops():
    """On the still holder of 2026-10-24 the readings taken while strokes drew scattered twice a stop's, and taken as
    stops they put the next stop's reading 0.33 mm off where stops alone put it 0.19: one moves the estimate less than
    a stop's reading alike, and with a further camera it neither joins the stop before it nor starts one."""
    u, jump = np.array([0.003, 0.002]), np.array([0.001, 0.0])
    moved = []
    for moving in (False, True):
        f = strokes(held(PageFilter()))
        assert f.add(110.0, u, arm(u) + jump, rms=0.0008, markers=5, moving=moving) == "added"
        moved.append(np.linalg.norm(f.predict([u])[0][0] - arm(u)))
    assert moved[1] < 0.5 * moved[0]
    same = strokes(held(PageFilter(moving_m=0.0)))
    same.add(110.0, u, arm(u) + jump, rms=0.0008, markers=5, moving=True)
    assert np.isclose(np.linalg.norm(same.predict([u])[0][0] - arm(u)), moved[0])   # moving_m 0: as a stop's
    two = strokes(held(PageFilter(cameras=2)))
    two.add(110.0, u, arm(u), rms=0.0008, markers=5)                                 # a stop: its error a state
    stop, error = two.stop, two.x[CAMERAS:two.views].copy()
    for k in (1, 3):                                                                 # 0.5 and 1.5 s on, along it
        v = u + np.array([0.0017 * k, 0.0])
        assert two.add(110.0 + 0.5 * k, v, arm(v), rms=0.0008, markers=5, moving=True) == "added"
        assert two.stop == stop                                                      # joined none, started none
    assert two.add(112.0, u, arm(u), rms=0.0008, markers=5) == "added"
    assert two.stop[0] == 112.0 and not np.allclose(two.stop[0], stop[0]) and error.shape == (2,)


def test_a_breath_the_overhead_reads_once_moves_the_correction_little():
    f = held(PageFilter())
    for k in range(20):
        f.overhead(1.0 + k, slid(0.0015 if k == 10 else 0.0, 0.0), 6)
    assert np.linalg.norm(f.predict([[0.0, 0.0]])[0][0] - arm([0.0, 0.0])) < 2e-4


def test_a_slide_the_overhead_holds_is_taken_whole_and_a_short_misread_is_not():
    """The 2026-10-23 move test: the mount slid ~22 mm, which the overhead read at once from 3-4 markers a second; weighed
    down as a misread, the filter had taken 74% of it by the wrist's next reading 15 s later."""
    u, jump, n = np.array([0.003, 0.002]), slid(-0.011, 0.019, 0.08), PageFilter().move[0]
    for slide in (False, True):
        f = held(PageFilter())
        for k in range(5):
            f.overhead(1.0 + k, np.eye(3), 6)
        for k in range(n if slide else n - 1):   # one reading short of move_n, then the sheet where it was
            f.overhead(6.0 + k, jump, 4)
        if not slide:
            f.overhead(6.0 + n, np.eye(3), 6)
        want = residual(u, jump) if slide else arm(u)
        assert np.linalg.norm(f.predict([u])[0][0] - want) < (5e-4 if slide else 3e-3)   # the slide: within 0.5 of 22 mm


def test_the_pages_follow_is_carried_and_a_corrected_stroke_lands_on_the_plan():
    """The page followed the sheet (ArmExecutor._followed): on the page in use the reading is the arm's again, and a
    stroke corrected by the filter inks on its planned points."""
    f = strokes(held(PageFilter()))
    move = slid(-0.003, 0.001, 0.01)
    for k in range(120):
        f.overhead(110.0 + k, move, 6)
        if k % 20 == 19:                                                 # the page followed: the readings are on it
            u = np.array([[0.004, 0.002], [-0.004, -0.002], [0.003, -0.004]][k // 40])
            f.add(110.0 + k, u, residual(u, move, move), rms=0.0008, markers=5, follow=move)
    op = {"points_m": [[0.0, 0.0], [0.004, 0.002]]}
    moved, corr = f.snapshot(move).corrected(op)
    for plan, sent in zip(op["points_m"], moved["points_m"], strict=True):
        landed = np.asarray(sent) + residual(np.asarray(sent), move, move)
        assert np.linalg.norm(landed - plan) < 5e-4
    assert np.allclose(np.asarray(op["points_m"]) - corr, moved["points_m"])


def test_a_rebase_keeps_what_the_filter_predicts_on_the_page_in_use():
    f = held(PageFilter())
    for k in range(30):
        f.overhead(1.0 + k, slid(0.002, 0.0), 6)
    follow = slid(0.001, 0.0)
    points = [[0.0, 0.0], [0.005, -0.004]]
    before = f.predict(points, follow)[0]
    f.rebased(follow)
    assert np.allclose(f.predict(points, np.eye(3))[0], before, atol=1e-6)
    assert np.allclose(f.x[:3], 0.0) and np.allclose(f.x[9:], 0.0)


def test_the_tracker_feeds_the_overheads_marker_moves_and_snapshots_on_the_page_in_use(tmp_path):
    """Each accepted reading goes into the filter after the overhead's readings up to it, and a
    stroke's snapshot carries the page's follows then."""
    move, fed = slid(-0.002, 0.0), []
    clock = SimpleNamespace(now=lambda: 100.0)

    def timed_moves(since):
        out = [(float(t), (0.002, 0.0, move, 0.0, 0.0, 6)) for t in range(1, 60) if t > since]
        fed.extend(t for t, _ in out)
        return out
    ex = SimpleNamespace(stack={}, overhead_at=0.0, clock=clock, _timed_moves=timed_moves,
                         _followed=lambda: np.eye(3), run_dir=tmp_path,
                         event=lambda kind, text, op_id="": None)
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.ends, tracker.pending, tracker.rigid = ex, [], [], None
    tracker.field, tracker._fed = held(PageFilter()), 0.0

    def read(tip):
        return {"fit": "markers", "tip_m": [*tip, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 5,
                "ids": [0, 4, 7, 8, 26], "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True}
    u = np.array([0.003, 0.001])
    assert tracker._log("s0002", "s0002", u, u, 30.0, read(u + residual(u, move)), follow=np.eye(3)) == "added"
    assert tracker._fed == 30.0 and max(fed) == 59.0                     # none past the reading went in
    row = json.loads((tmp_path / "track.jsonl").read_text().splitlines()[-1])
    assert np.allclose(row["residual_m"], residual(u, move))
    snap = tracker.snapshot()
    assert tracker._fed == 59.0 and np.allclose(snap.follow, np.eye(3))
    assert np.linalg.norm(snap.predict([[0.0, 0.0]])[0][0] - residual(np.zeros(2), move)) < 5e-4


def test_a_second_camera_reads_its_own_offset_and_steadies_the_first():
    """A further wrist camera (D405-1, its mount the URDF's until measured) reads the residual 2 mm off: the
    filter learns that offset where both cameras read and keeps the session camera's estimate on the truth, its sigma
    less than one camera's alone."""
    one, two = held(PageFilter()), held(PageFilter(cameras=2))
    offset = np.array([0.002, -0.001])
    for k, u in enumerate([[0.005, 0.004], [-0.006, 0.002], [0.002, -0.005], [-0.003, -0.004], [0.006, -0.001]] * 3):
        for f in (one, two):
            f.add(10.0 + 10 * k, u, arm(u), rms=0.0008, markers=5)
        two.add(10.2 + 10 * k, u, arm(u) + offset, rms=0.0008, markers=5, camera=1)
    assert np.allclose(two.x[two.views:two.views + 2], offset, atol=3e-4)
    for u in ([0.0, 0.0], [0.004, -0.003]):
        assert np.linalg.norm(two.predict([u])[0][0] - arm(u)) < 3e-4
    assert two.predict([[0.0, 0.0]])[1][0] < one.predict([[0.0, 0.0]])[1][0]


def test_a_stops_second_camera_does_not_count_that_stop_twice():
    """Two cameras reading one stop alike share its error (view_sd_m apart): the stop moves the estimate about as one
    reading does, not twice as far, as two independent readings would."""
    one, two = held(PageFilter()), held(PageFilter(cameras=2))
    u, jump = np.array([0.003, 0.002]), np.array([0.0015, 0.0])
    one.add(10.0, u, arm(u) + jump, rms=0.0008, markers=5)
    two.add(10.0, u, arm(u) + jump, rms=0.0008, markers=5)
    two.add(10.2, u, arm(u) + jump, rms=0.0008, markers=5, camera=1)
    moved = [np.linalg.norm(f.predict([u])[0][0] - arm(u)) for f in (one, two)]
    assert moved[1] < 1.2 * moved[0]


def test_a_stroke_is_read_while_it_draws_every_stroke_s_for_the_filter_alone(tmp_path):
    """page.track.stroke_s: while a stroke draws the tracker grabs a frame every stroke_s off the executor's thread, the
    joints as the frame arrived, one grab at a time; the workers read it like a stop's, but it keeps no skin and is no
    stroke end, and the stroke's readings are said in one line after its lift."""
    import threading

    now, release, events = [10.0], threading.Event(), []
    clock = SimpleNamespace(now=lambda: now[0], utc=lambda: 1e9 + now[0])

    class Cam:
        raw_depth, depth_metadata, stamp_ns, capture_timestamps = [np.zeros((4, 4), np.uint16)], {"m": 1}, None, []

        def grab_both(self, n, observe=None, fresh=False):
            release.wait(5.0)
            self.capture_timestamps = [{"joints": observe()}]
            return [np.zeros((4, 4, 3), np.uint8)], []
    ex = SimpleNamespace(stack={}, _curved=lambda: False, run_dir=tmp_path, overhead_at=0.0, clock=clock,
                         io=SimpleNamespace(q=np.arange(7.0)), event=lambda kind, text, op_id="": events.append(text),
                         _followed=lambda: np.eye(3), _timed_moves=lambda since: [])
    tracker = Tracker(ex, Cam(), None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                      {"mode": "correct", "stroke_s": 0.5})
    submitted = []
    tracker._submit = lambda name, end, bgr, depth, meta, q, **kw: submitted.append((name, end, q, kw))
    op = {"id": "s0005", "points_m": [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]}
    tracker.while_drawing(op, 0.004)
    now[0] = 10.6
    tracker.while_drawing(op, 0.006)                   # the first still out: no second
    assert len(tracker._grabs) == 1
    release.set()
    tracker._take(wait=True)
    name, end, q, kw = submitted[0]
    assert name == "s0005-draw-1" and np.allclose(end, [0.004, 0.0]) and np.allclose(q, np.arange(7.0))
    assert kw["keep"] is False and kw["op_id"] == "s0005" and kw["at"] == (10.6, 1e9 + 10.6)   # when it arrived
    tracker.while_drawing(op, 0.007)                   # 0.6 s since the last began
    now[0] = 10.7
    tracker._take(wait=True)
    tracker.while_drawing(op, 0.008)                   # 0.1 s since: none
    assert len(submitted) == 2 and not tracker._grabs
    row = {"fit": "markers", "tip_m": [0.0045, 0.0003, 0.011], "inliers": 5, "rms_m": 0.0008, "accepted": True,
           "moving": True, "utc": 1e9, "skin_base": [[0.0, 0.0, 0.0]]}   # 0.3 mm across the line, 0.5 along it
    u = np.array([0.004, 0.0])
    assert tracker._log("s0005-draw-1", "s0005", u, u, 10.6, dict(row), follow=np.eye(3)) == "added"
    assert events == [] and tracker.ends == [] and tracker.skin is None and len(tracker.field.samples) == 1
    tracker._grab = lambda *a: None
    tracker.after_lift(op)
    assert events == ["track s0005: 1 readings while it drew, 1 taken, the tip 0.30 mm off the plan's line (median)"]
    tracker._grabber.shutdown(wait=True)


def test_a_depth_hold_s_readings_vouch_for_no_stroke_after_it(tmp_path):
    """The depth hold reads the wrist as a stroke does, under the stroke's own id, to watch for a moved sheet (codex
    review B6, 2026-12-11). Its accepted frame stood in the stroke's readings after the hold was taken: the stroke
    then drew with no frame of its own, said one reading taken, and set the wrist's lead (_wrist_led) to its lift,
    which keeps older overhead exposures from vouching for the next approach. end_hold retires them."""
    events = []
    clock = SimpleNamespace(now=lambda: 10.0, utc=lambda: 1e9 + 10.0)

    class Cam:
        raw_depth, depth_metadata, stamp_ns, capture_timestamps = [np.zeros((4, 4), np.uint16)], {"m": 1}, None, []

    ex = SimpleNamespace(stack={}, _curved=lambda: False, run_dir=tmp_path, overhead_at=0.0, clock=clock,
                         io=SimpleNamespace(q=np.arange(7.0)), event=lambda kind, text, op_id="": events.append(text),
                         _followed=lambda: np.eye(3), _timed_moves=lambda since: [], _wrist_led=5.0,
                         _is_constellation_active=lambda: True)
    tracker = Tracker(ex, Cam(), None, {"tip_cam_m": [0.0, 0.0, 0.15]}, {"mode": "correct", "stroke_s": 0.5})
    op = {"id": "s0005", "points_m": [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]}
    tracker.start_stroke(op["id"])   # the hold
    row = {"fit": "markers", "tip_m": [0.0045, 0.0003, 0.011], "inliers": 5, "rms_m": 0.0008, "accepted": True,
           "moving": True, "utc": 1e9, "skin_base": [[0.0, 0.0, 0.0]]}
    u = np.array([0.004, 0.0])
    tracker._log("s0005-draw-1", "s0005", u, u, 9.6, dict(row), follow=np.eye(3))
    assert [read.accepted for read in tracker.drawing["s0005"]] == [True]   # it watched the hold
    tracker.end_hold(op["id"], wait=True)   # the depth taken
    tracker.start_stroke(op["id"])   # the stroke, with no frame of its own
    tracker._grab = lambda *a: None
    tracker.after_lift(op)
    assert not any("readings while it drew" in text for text in events)
    assert ex._wrist_led == 5.0
    tracker._grabber.shutdown(wait=True)


def test_a_large_move_two_readings_agree_on_is_taken_whole():
    """The sheet's covariance opens to the jump the two agree on: at open_m alone a 30 mm move was taken 23 mm (sim2
    xarm-mount-shove, 2026-11-12). A small one opens as before."""
    f = held(PageFilter())
    jump = slid(0.030, 0.006)
    u, v = np.array([0.003, 0.003]), np.array([-0.004, 0.003])
    assert f.add(110.0, u, residual(u, jump), rms=0.0008, markers=5) == "held"
    assert f.add(112.0, v, residual(v, jump), rms=0.0008, markers=5) == "moved"
    assert np.linalg.norm(f.predict([[0.0, 0.0]])[0][0] - residual(np.zeros(2), jump)) < 1.5e-3
    assert np.linalg.norm(f.sheet()[:2, 2] - [0.030, 0.006]) < 2e-3


def test_a_readings_own_turn_speaks_only_for_a_turn_past_its_gate_and_is_taken_at_once():
    """The rig, 2026-11-12: a holder pushed 17 mm and turned 13 deg was followed by its slide alone, and 30 mm of the
    stroke ran on a page turned 13 deg wrong until a second stop. A reading's markers say how the print is turned on
    the page in use: within the gate (a still sheet, the camera's mount and the wrist in it) nothing is taken; past it
    the sheet's turn is, net of the turn the page has followed."""
    f = strokes(held(PageFilter()))
    before = f.x.copy()
    assert not f.turn(120.0, 0.05) and np.allclose(f.x, before)
    assert f.turn(121.0, -0.22) and f.sheet()[1, 0] == pytest.approx(np.sin(-0.22), abs=0.01)
    assert not f.turn(122.0, -0.20)                                      # within the gate of it now
    followed = slid(0.0, 0.0, -0.22)                                    # the page turned with the sheet
    assert not f.turn(123.0, 0.01, followed) and f.turn(124.0, 0.15, followed)
    assert np.arctan2(f.sheet()[1, 0], f.sheet()[0, 0]) == pytest.approx(-0.07, abs=0.01)


def test_a_held_jump_is_said_by_its_size_and_time_and_the_sheets_move_as_a_page_move():
    """What the executor stops a stroke on and moves the page by (ArmExecutor._moved_under, _follow_filter): the held
    reading's distance from where the filter has the print, none once a second agrees or for one taken by the time
    asked; and the sheet's slide and turn about the drawing's centre as one in-plane move."""
    f = PageFilter(centre=(0.01, 0.0))
    assert f.jump() == 0.0 and np.allclose(f.sheet(), np.eye(3))
    assert f.add(5.0, [0.0, 0.0], [0.030, 0.0], rms=0.0005, markers=4) == "held"
    assert f.jump() == pytest.approx(0.030, abs=1e-4) and f.jump(after=4.9) == f.jump() and f.jump(after=5.0) == 0.0
    assert f.add(6.0, [0.005, 0.0], [0.030, 0.0], rms=0.0005, markers=4) == "moved"
    assert f.jump() == 0.0
    f.x[:3] = [0.030, -0.004, 0.1]
    move = f.sheet()
    assert np.allclose(move @ [0.01, 0.0, 1.0], [0.040, -0.004, 1.0])        # the centre slides, and nothing more
    assert np.allclose(move @ [0.02, 0.0, 1.0] - move @ [0.01, 0.0, 1.0], [0.01 * np.cos(0.1), 0.01 * np.sin(0.1), 0.0])


def test_a_retracked_page_starts_its_sheet_again_and_keeps_the_arm_and_the_cameras():
    """A carry (ArmExecutor._locate_carried) puts the page onto the moved sheet: the sheet and the overhead's error
    start again, the sheet within the carry's error; the arm's part (a 7 mm tool offset learned) and the further camera's offset stand.
    A reading 3 mm off the carried page is then taken nearly whole, where a set-up's sheet would hold it at the gate."""
    f = PageFilter(cameras=2)
    f.x[:3], f.x[3:5], f.x[9:12], f.x[14:16] = [0.03, -0.02, 0.05], [0.007, 0.0], [0.001, 0.0, 0.0], [-0.0045, 0.0018]
    f.P[3:9, 3:9] = np.eye(6) * 1e-10                      # the arm's part learned
    arm, views = f.P[3:9, 3:9].copy(), f.P[12:, 12:].copy()
    held = copy.deepcopy(f)
    held.x[:3], held.P[:3, :3] = 0.0, np.diag(held.setup)    # a set-up's sheet
    f.retracked(0.003, 0.05)
    assert np.allclose(f.x[:3], 0.0) and np.allclose(f.x[9:12], 0.0)
    assert np.allclose(f.x[3:5], [0.007, 0.0]) and np.allclose(f.x[14:16], [-0.0045, 0.0018])
    assert np.allclose(np.diag(f.P)[:3], [0.003 ** 2, 0.003 ** 2, 0.05 ** 2]) and np.allclose(f.P[3:9, 3:9], arm)
    assert np.allclose(f.P[12:, 12:], views) and np.allclose(f.P[:3, 3:], 0.0) and f.held is None
    r = np.array([0.010, 0.0])                                 # the tool's 7 mm, and 3 mm the carry missed
    assert held.add(1.0, [0.0, 0.0], r, rms=0.0005, markers=3) == "held"
    assert f.add(1.0, [0.0, 0.0], r, rms=0.0005, markers=3) == "added"
    assert np.allclose(f.predict([[0.0, 0.0]])[0][0], r, atol=0.0004)


def test_a_far_carry_s_own_error_lets_the_hover_s_reading_place_the_sheet():
    """A tilted mini stencil carried 67.5 mm stood 12.6 mm off at the hover (2026-11-18): past the gate of a 3 mm
    carry error the reading is held, and the page was set up afresh; within the carry's own error (15% of it) it is
    taken, the sheet moving to it."""
    for sheet_m, verdict in ((0.003, "held"), (0.15 * 0.0675, "added")):
        f = PageFilter(arm_prior_m=0.0005, grad_prior=0.01)
        f.to(0.0)
        f.retracked(sheet_m, 0.05)
        assert f.add(1.0, [0.0, 0.0], [0.0065, -0.0108], rms=0.00104, markers=6) == verdict
    assert np.allclose(f.x[:2], [-0.0065, 0.0108], atol=0.0005)


def test_overhead_move_agreement_wraps_yaw_across_pi():
    """Consecutive overhead move readings straddling +/-pi rad agree within move_rad and must open sheet covariance."""
    f = held(PageFilter())
    turns = [np.pi - 0.01, -np.pi + 0.01, np.pi - 0.01, -np.pi + 0.01]
    for k, turn in enumerate(turns):
        f.overhead(10.0 + k, slid(0.020, 0.0, turn), 6)
    assert f.far == []
    assert np.linalg.norm(f.x[:2] - [0.020, 0.0]) < 2e-3
    yaw_err = abs((f.x[2] - np.pi + np.pi) % (2 * np.pi) - np.pi)
    assert yaw_err < 0.05


def test_between_ties_anchored_sheet_state_across_motion():
    """PageFilter.between(t0, t1, move, cov) carries a sheet from an anchored t0 to t1 without feeding absolute pose."""
    f = strokes(held(PageFilter()))
    f.anchor(100.0)
    move = slid(0.004, -0.002, 0.03)
    cov = np.diag([0.0002 ** 2, 0.0002 ** 2, 0.002 ** 2])
    f.between(100.0, 160.0, move, cov)
    u = np.array([0.005, -0.003])
    assert np.linalg.norm(f.predict([u])[0][0] - residual(u, move)) < 6e-4
    with pytest.raises(KeyError):
        f.between(101.0, 160.0, move, cov)
    with pytest.raises(ValueError):
        f.between(100.0, 90.0, move, cov)
    f.retracked(0.003, 0.05)
    assert f.n == f._base_n


def test_add_with_yaw_does_not_leak_turn_when_held_and_applies_on_confirm():
    """A held reading past the gate must not mutate x[2] before a second view confirms the move;
    once confirmed (or accepted directly as added), the turn is applied before the residual update so
    sheet slide and turn stay consistent."""
    u1 = np.array([-0.022317, -0.017689])
    r1 = np.array([-0.023651, -0.023754])
    u2 = np.array([-0.022287, -0.010041])
    r2 = np.array([-0.023524, -0.023807])

    # 1) Held reading leaves x[2] untouched (no state leak into snapshot/second-look travel).
    f = PageFilter(centre=(0.00012, 0.00005), hold_m=0.0015)
    assert f.add(17.125, u1, r1, True, rms=0.000206, markers=5, yaw=-0.20545) == "held"
    assert not f.last_turned
    assert f.x[2] == pytest.approx(0.0, abs=1e-12)

    # 2) Single-frame outlier on a still skin: second view reads still -> added, x[2] stays ~0.
    f_still = copy.deepcopy(f)
    assert f_still.add(19.0, u2, [0.0001, -0.0001], True, rms=0.0002, markers=5, yaw=0.001) == "added"
    assert not f_still.last_turned
    assert abs(f_still.x[2]) < 1e-3 and f_still.held is None

    # 3) Confirming second view with yaw: moved, turn applied before 2-point update -> consistent slide & turn.
    f_confirm = copy.deepcopy(f)
    assert f_confirm.add(19.120, u2, r2, True, rms=0.00019, markers=4, yaw=-0.20966) == "moved"
    assert f_confirm.last_turned
    assert f_confirm.x[2] == pytest.approx(-0.21, abs=0.02)
    assert f_confirm.x[0] == pytest.approx(0.0255, abs=0.003)
    assert f_confirm.x[1] == pytest.approx(0.0119, abs=0.003)

    # 4) Confirming second view with fewer than TURN_MARKERS (yaw=None) still applies the held view's turn.
    f_fallback = copy.deepcopy(f)
    assert f_fallback.add(19.120, u2, r2, True, rms=0.00019, markers=2, yaw=None) == "moved"
    assert f_fallback.last_turned
    assert f_fallback.x[2] == pytest.approx(-0.205, abs=0.02)

    # 5) Pure turn in-place accepted directly as added still applies turn cleanly.
    f_turn = PageFilter(centre=(0.0, 0.0), hold_m=0.0015)
    assert f_turn.add(10.0, [0.0, 0.0], [0.0, 0.0], True, rms=0.0002, markers=4, yaw=-0.20) == "added"
    assert f_turn.last_turned
    assert f_turn.x[2] == pytest.approx(-0.20, abs=0.02)


def test_single_camera_non_moving_add_does_not_corrupt_anchored_sheet_state():
    """Bug B1 regression: with cameras=1, anchor() grows self.n past CAMERAS, but self._base_n stays CAMERAS;
    subsequent non-moving add() must not treat anchor columns x[12:14] as a shared stop error and zero them."""
    f = strokes(held(PageFilter(cameras=1)))
    shift = slid(0.004, -0.003, 0.02)
    u, v = np.array([0.003, -0.002]), np.array([-0.004, 0.003])
    assert f.add(110.0, u, residual(u, shift), rms=0.0005, markers=6) == "held"
    assert f.add(111.0, v, residual(v, shift), rms=0.0005, markers=6) == "moved"
    f.anchor(112.0)
    col = f._anchors[112.0]
    anchor_before = f.x[col:col + 3].copy()
    assert np.linalg.norm(anchor_before[:2]) > 0.003

    assert f.add(113.0, u, residual(u, shift), rms=0.0008, markers=5, moving=False) == "added"
    assert f.stop is None
    assert np.linalg.norm(f.x[col:col + 2]) > 0.003
    assert np.allclose(f.x[col:col + 3], anchor_before, atol=1e-3)

    step = slid(0.002, 0.001, 0.01)
    cov = np.diag([0.0002 ** 2, 0.0002 ** 2, 0.002 ** 2])
    assert f.between(112.0, 172.0, step, cov) is True
    total = step @ shift
    assert np.linalg.norm(f.predict([u])[0][0] - residual(u, total)) < 1e-3


def test_drop_anchor_and_window_cap_preserve_remaining_anchors():
    """Bug B3a: drop_anchor() marginalizes an anchor and shifts later indices; max_anchors drops oldest automatically."""
    f = strokes(held(PageFilter(max_anchors=2)))
    f.anchor(100.0)
    f.anchor(110.0)
    assert len(f._anchors) == 2 and f.n == f._base_n + 6

    # Adding a third anchor evicts the oldest (100.0) and keeps 110.0, 120.0.
    f.anchor(120.0)
    assert sorted(f._anchors) == [110.0, 120.0]
    assert f.n == f._base_n + 6
    assert f.drop_anchor(100.0) is False

    # Dropping 110.0 shifts 120.0's column down cleanly; 120.0 still works in between().
    x120_before = f.x[f._anchors[120.0]:f._anchors[120.0] + 3].copy()
    assert f.drop_anchor(110.0) is True
    assert list(f._anchors) == [120.0]
    assert f.n == f._base_n + 3
    assert np.allclose(f.x[f._anchors[120.0]:f._anchors[120.0] + 3], x120_before)

    move = slid(0.003, -0.001, 0.01)
    cov = np.diag([0.0002 ** 2, 0.0002 ** 2, 0.002 ** 2])
    assert f.between(120.0, 180.0, move, cov) is True
    u = np.array([0.004, 0.002])
    assert np.linalg.norm(f.predict([u])[0][0] - residual(u, move)) < 6e-4


def test_anchor_and_between_reject_backdated_timestamps():
    """Bug B3b: anchor(t) and between(t0, t1, ...) reject timestamps preceding self.t without mutating state."""
    f = strokes(held(PageFilter()))
    f.anchor(100.0)
    f.to(120.0)
    # Re-anchoring an already pinned timestamp is an idempotent no-op.
    f.anchor(100.0)
    with pytest.raises(ValueError, match="precedes filter time"):
        f.anchor(115.0)
    cov = np.diag([0.0002 ** 2, 0.0002 ** 2, 0.002 ** 2])
    with pytest.raises(ValueError, match="precedes filter time"):
        f.between(100.0, 115.0, np.eye(3), cov)
    assert f.t == 120.0


def test_between_gates_outliers_and_validates_inputs():
    """Bug B3c: between() rejects NIS outliers when gate=True and validates move and cov shapes/PD."""
    f = strokes(held(PageFilter()))
    f.anchor(100.0)
    cov = np.diag([0.0002 ** 2, 0.0002 ** 2, 0.002 ** 2])

    # Input validation errors
    with pytest.raises(ValueError, match="move"):
        f.between(100.0, 110.0, np.eye(2), cov)
    with pytest.raises(ValueError, match="cov"):
        f.between(100.0, 110.0, np.eye(3), [1e-6, 1e-6])
    with pytest.raises(ValueError, match="cov"):
        f.between(100.0, 110.0, np.eye(3), np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        f.between(100.0, 110.0, np.eye(3), [[1e-6, 1e-7, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]])
    with pytest.raises(ValueError, match="positive definite"):
        f.between(100.0, 110.0, np.eye(3), [1e-6, 0.0, 1e-6])
    with pytest.raises(ValueError, match="positive definite"):
        f.between(100.0, 110.0, np.eye(3), [1e-6, -1e-6, 1e-6])
    with pytest.raises(ValueError, match="finite"):
        f.between(100.0, 110.0, np.eye(3), [np.nan, 1e-6, 1e-6])

    # Huge 50 mm jump in 1 s is rejected by the NIS outlier gate; state is unchanged beyond propagation.
    x_before = f.x.copy()
    assert f.between(100.0, 101.0, slid(0.050, 0.0, 0.0), cov) is False
    assert np.allclose(f.x[:3], x_before[:3], atol=1e-12)

    # Disabling gate explicitly allows the update.
    assert f.between(100.0, 101.0, slid(0.050, 0.0, 0.0), cov, gate=False) is True
    assert f.x[0] > 0.01


