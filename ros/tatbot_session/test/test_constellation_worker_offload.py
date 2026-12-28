"""Regression tests for offloading ConstellationTracker.update() to the spawned worker process."""
from __future__ import annotations

import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from tatbot_session import track
from tatbot_session.constellation import (
    CameraIntrinsics,
    ConstellationReference,
    ConstellationTracker,
    OverheadObservation,
    project_points,
)
from tatbot_session.page_filter import PageFilter


def _make_ref():
    corners = {}
    for k, mid in enumerate((420, 421, 422, 423)):
        cx = 0.40 + 0.03 * (k % 2)
        cy = 0.02 + 0.03 * (k // 2)
        s = 0.008
        corners[mid] = np.array([
            [cx - s, cy + s, 0.05],
            [cx + s, cy + s, 0.05],
            [cx + s, cy - s, 0.05],
            [cx - s, cy - s, 0.05],
        ], dtype=float)
    return ConstellationReference(corners_base=corners, overhead_bias={m: np.zeros((4, 3)) for m in corners})


def test_worker_constellation_presolve_avoids_main_thread_update(tmp_path):
    """When _worker_constellation_solve produces a clean locked warp, _solve_constellation_for_log consumes it
    without calling self.constellation.update() on the main executor thread."""
    ref = _make_ref()
    ctrk = ConstellationTracker(ref, profile="forearm_medium")

    used = np.eye(4)
    used[:3, 3] = [0.415, 0.035, 0.05]
    cam = np.eye(4)
    cam[:3, 3] = [0.415, 0.035, 0.21]
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k, np.zeros(5))
    shown = {m: project_points(c, cam, intr) for m, c in ref.corners_base.items()}
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}
    ov = OverheadObservation(corners_base=ref.corners_base, captured_at=1.0)

    ex = SimpleNamespace(
        arm="xarm",
        run_dir=tmp_path,
        stack={"page": {"constellation": {"max_rms_px": 5.0}, "max_lost_s": 5.0}},
        used=lambda: used,
        slid=np.eye(4),
        camera=used,
        setup_surface=lambda: None,
        surface=lambda: None,
        node=SimpleNamespace(constellation_overhead=lambda arm, max_age_s=None: ov),
        event=Mock(),
        wrist_decodes=[],
        _constellation_warp=None,
    )
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.constellation = ctrk
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.field = PageFilter()
    trk._fed = 0.0
    trk._viewing = False
    trk.views, trk._draw_views = (), ()
    trk.ends, trk._drawn_end = [], {}
    trk.print_held, trk.printed = [], []
    trk.seed_apart = frozenset()
    trk.readings = None
    trk.skin, trk.wide = None, []
    trk._constellation_t0 = 0.0
    trk._peel_streak = 0
    trk._session_role = "wrist_1"

    spec = trk._constellation_solve_spec("wrist_1")
    assert spec is not None
    # Spec must be picklable for spawned ProcessPoolExecutor workers.
    spec = pickle.loads(pickle.dumps(spec))

    out = {"_constellation_obs": (cam, meta, shown)}
    track._worker_constellation_solve({"constellation_solve": spec}, out)
    assert "_constellation_presolve" in out
    # Presolve payload must be picklable back to the main process.
    out["_constellation_presolve"] = pickle.loads(pickle.dumps(out["_constellation_presolve"]))

    # Main-thread constellation.update must NOT be called when presolve is valid and peel-free.
    ctrk.update = Mock(side_effect=AssertionError("main-thread update should be skipped when worker presolved"))
    out["op_id"] = "s0001"
    trk._solve_constellation_for_log(2.0, out, "wrist_1", np.zeros(2))
    ctrk.update.assert_not_called()
    assert out["fit"] == "constellation"
    assert out["accepted"] is True
    assert out["constellation_worker"] is True
    assert isinstance(out["constellation_ms"], float)
    assert "_constellation_presolve" not in out


def test_a_solve_weighs_the_curved_models_reading_by_the_stacks_weight():
    square = {207: np.zeros((4, 3))}
    trk = track.Tracker.__new__(track.Tracker)
    for reading, stack, want in (
        (OverheadObservation(square, curved_base=square), {"page": {"track": {"curved_weight": 0.1}}}, 0.1),
        (OverheadObservation(square, curved_base=square), {"page": {"track": {}}}, 0.0),
        (OverheadObservation(square), {"page": {"track": {"curved_weight": 0.1}}}, 0.0),
    ):
        trk.ex = SimpleNamespace(arm="xarm", stack=stack, node=SimpleNamespace(
            constellation_overhead=lambda arm, max_age_s=None, obs=reading: obs))
        assert trk._constellation_overhead(1.5).curved_weight == want
    trk.ex = SimpleNamespace(arm="xarm", stack={}, node=None)
    assert trk._constellation_overhead(1.5) is None


def test_presolve_falls_back_inline_when_excluded_set_changes(tmp_path):
    """If excluded markers changed while the worker was in flight, _solve_constellation_for_log re-solves inline."""
    ref = _make_ref()
    ctrk = ConstellationTracker(ref, profile="forearm_medium")
    used = np.eye(4)
    used[:3, 3] = [0.415, 0.035, 0.05]
    cam = np.eye(4)
    cam[:3, 3] = [0.415, 0.035, 0.21]
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k, np.zeros(5))
    shown = {m: project_points(c, cam, intr) for m, c in ref.corners_base.items()}
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}

    ex = SimpleNamespace(
        arm="xarm",
        run_dir=tmp_path,
        stack={"page": {"constellation": {"max_rms_px": 5.0}, "max_lost_s": 5.0}},
        used=lambda: used,
        slid=np.eye(4),
        camera=used,
        setup_surface=lambda: None,
        surface=lambda: None,
        node=None,
        event=Mock(),
        _constellation_warp=None,
    )
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.constellation = ctrk
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.readings = None
    trk._constellation_t0 = 0.0
    trk._peel_streak = 0

    spec = trk._constellation_solve_spec("wrist_1")
    out = {"_constellation_obs": (cam, meta, shown), "op_id": "s0001"}
    track._worker_constellation_solve({"constellation_solve": spec}, out)
    # Exclude a marker on the main tracker before draining the in-flight worker result.
    ctrk.exclude_markers([423])
    trk._solve_constellation_for_log(2.0, out, "wrist_1", np.zeros(2))
    assert out["constellation_worker"] is False
    assert out["accepted"] is True
    assert 423 not in out["ids"]


def test_worker_constellation_tracker_cache_reuses_instance():
    """Repeated worker solves with the same ref/profile/excluded reuse the cached ConstellationTracker."""
    ref = _make_ref()
    spec = {
        "ref": ref.to_dict(),
        "profile": "forearm_medium",
        "excluded": [],
        "seed_rot": np.eye(3),
        "seed_trans": np.zeros(3),
        "anchor_rot": np.eye(3),
        "huber_scale": 1.5,
        "max_nfev": 30,
    }
    track._WORKER_CONSTELLATION_CACHE.clear()
    c1 = track._worker_constellation_tracker(spec)
    c2 = track._worker_constellation_tracker(spec)
    assert c1 is c2
    spec_excl = {**spec, "excluded": [423]}
    c3 = track._worker_constellation_tracker(spec_excl)
    assert c3 is not c1


def test_warm_depth_pool_borrowed_across_trackers_and_closed_on_node_exit():
    """Tracker borrows ArmExecutor.depth_pool() without shutting it down on close(); _close_track_pool() closes it."""
    import threading

    from tatbot_session.executor_page import _PageMixin

    shutdowns = []

    class FakePool:
        _closed = False

        def shutdown(self, wait=True):
            self._closed = True
            shutdowns.append(wait)

    class StubExec(_PageMixin):
        def __init__(self):
            self._cam_lock = threading.Lock()
            self._track_pool = None
            self._depth_pool = FakePool()
            self._plan_pool = None

    ex = StubExec()
    reader, owns = track.Tracker._open_depth_reader(None, ex)
    assert reader is ex._depth_pool
    assert owns is False

    # Closing a Tracker that borrowed depth_pool must NOT shut down the shared pool.
    trk = track.Tracker.__new__(track.Tracker)
    trk._depth_reader = reader
    trk._owns_depth_reader = owns
    trk._cancel_depth = lambda: 0
    trk.ex = SimpleNamespace(event=Mock())
    trk._depth_failed("s0001", RuntimeError("boom"))
    assert trk._depth_reader is None
    assert shutdowns == [] and not ex._depth_pool._closed

    # Node shutdown closes both warm pools.
    ex._close_track_pool()
    assert shutdowns == [True] and ex._depth_pool is None


def test_plan_op_knots_offloads_to_plan_pool_and_falls_back_on_clearance_refusal():
    """_plan_op_knots runs plan_op in plan_pool() when urdf_xml is available, checks clearance, and falls back inline."""
    import threading
    from concurrent.futures import Future

    from tatbot_session import state
    from tatbot_session.executor import ArmExecutor

    class FakePlanError(Exception):
        pass

    submitted = []
    fake_traj = SimpleNamespace(q=np.zeros((3, 7)), info={})
    inline_traj = SimpleNamespace(q=np.ones((3, 7)), info={})

    class FakePlanPool:
        _closed = False

        def submit(self, fn, *args):
            submitted.append((fn, args))
            f = Future()
            f.set_result(fake_traj)
            return f

        def shutdown(self, wait=True):
            self._closed = True

    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.kin = SimpleNamespace(urdf_xml="<robot name='xarm'/>")
    ex._sensing = SimpleNamespace(wrist="real")
    ex._cam_lock = threading.Lock()
    ex._plan_pool = FakePlanPool()
    ex.knot_rate = 100.0
    ex.plan_slowdowns = SimpleNamespace(add=Mock())
    ex.knots = lambda tr: tr

    inline_plan = Mock(return_value=inline_traj)
    checked = []

    def check_ok(q):
        checked.append(q)

    res = ex._plan_op_knots(
        {"id": "s0001"},
        {"kin": ex.kin, "check": check_ok, "speed_m_s": 0.005},
        {},
        {},
        {},
        inline_plan,
        FakePlanError,
    )
    assert res is fake_traj
    assert len(submitted) == 1
    assert "kin" not in submitted[0][1][3] and "check" not in submitted[0][1][3]
    assert len(checked) == 1
    inline_plan.assert_not_called()
    ex.plan_slowdowns.add.assert_called_once_with(fake_traj)

    # If clearance rejects the worker's flying trajectory, fall back inline with check preserved.
    def check_refuse(q):
        raise FakePlanError("clips station")

    res2 = ex._plan_op_knots(
        {"id": "s0002"},
        {"kin": ex.kin, "check": check_refuse, "speed_m_s": 0.005},
        {},
        {},
        {},
        inline_plan,
        FakePlanError,
    )
    assert res2 is inline_traj
    inline_plan.assert_called_once()

    # Node shutdown closes _plan_pool too.
    pool_ref = ex._plan_pool
    ex._close_track_pool()
    assert pool_ref._closed and ex._plan_pool is None


def test_presolve_accepts_below_gate_peel_flags_and_falls_back_above_gate(tmp_path):
    """Below-gate peel flags (e.g. 4.5 sigma under balanced pace's 8.0 gate) keep the worker presolve off the
    main thread, while above-gate peel flags still run the full inline peel evaluation."""
    from dataclasses import replace

    ref = _make_ref()
    ctrk = ConstellationTracker(ref, profile="scalp_rigid")
    used = np.eye(4)
    used[:3, 3] = [0.415, 0.035, 0.05]
    cam = np.eye(4)
    cam[:3, 3] = [0.415, 0.035, 0.21]
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k, np.zeros(5))
    shown = {m: project_points(c, cam, intr) for m, c in ref.corners_base.items()}
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}
    ov = OverheadObservation(corners_base=ref.corners_base, captured_at=1.0)

    def _active_peel_flags(raw_flags):
        return {m: z for m, z in raw_flags.items() if float(z) > 8.0}

    eval_peel = Mock(return_value=(None, "peel stop"))
    ex = SimpleNamespace(
        arm="xarm",
        run_dir=tmp_path,
        stack={"page": {"constellation": {"max_rms_px": 5.0, "peel_sigma_gate": 8.0}, "max_lost_s": 5.0}},
        used=lambda: used,
        slid=np.eye(4),
        camera=used,
        setup_surface=lambda: None,
        surface=lambda: None,
        node=SimpleNamespace(constellation_overhead=lambda arm, max_age_s=None: ov),
        event=Mock(),
        wrist_decodes=[],
        _constellation_warp=None,
        _active_peel_flags=_active_peel_flags,
        _evaluate_constellation_peel=eval_peel,
    )
    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.constellation = ctrk
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.field = PageFilter()
    trk._fed = 0.0
    trk._viewing = False
    trk.views, trk._draw_views = (), ()
    trk.ends, trk._drawn_end = [], {}
    trk.print_held, trk.printed = [], []
    trk.seed_apart = frozenset()
    trk.readings = None
    trk.skin, trk.wide = None, []
    trk._constellation_t0 = 0.0
    trk._peel_streak = 0
    trk._session_role = "wrist_1"

    spec = trk._constellation_solve_spec("wrist_1")
    out = {"_constellation_obs": (cam, meta, shown), "op_id": "s0001"}
    track._worker_constellation_solve({"constellation_solve": spec}, out)
    # Inject a below-gate peel flag (4.5 <= 8.0): presolve must still be accepted without main-thread update.
    out["_constellation_presolve"]["warp"] = replace(
        out["_constellation_presolve"]["warp"], peel_flags={420: 4.5}
    )
    ctrk.update = Mock(side_effect=AssertionError("below-gate peel flag must not trigger main-thread update"))
    trk._solve_constellation_for_log(2.0, out, "wrist_1", np.zeros(2))
    ctrk.update.assert_not_called()
    eval_peel.assert_not_called()
    assert out["constellation_worker"] is True

    # Inject an above-gate peel flag (9.5 > 8.0): must fall back to inline update + peel evaluation.
    out2 = {"_constellation_obs": (cam, meta, shown), "op_id": "s0002"}
    track._worker_constellation_solve({"constellation_solve": spec}, out2)
    flagged_warp = replace(out2["_constellation_presolve"]["warp"], peel_flags={420: 9.5})
    out2["_constellation_presolve"]["warp"] = flagged_warp
    ctrk.update = Mock(return_value=flagged_warp)
    trk._solve_constellation_for_log(3.0, out2, "wrist_1", np.zeros(2))
    ctrk.update.assert_called_once()
    eval_peel.assert_called_once()
    assert out2["constellation_worker"] is False


def test_huber_lm_matches_scipy_least_squares():
    """Pure-NumPy _huber_lm_solve matches scipy.optimize.least_squares(loss='huber') to < 1e-6."""
    from scipy.optimize import least_squares
    from tatbot_session.constellation import WristObservation, _huber_lm_solve

    ref = _make_ref()
    ctrk = ConstellationTracker(ref, profile="scalp_rigid")
    cam = np.eye(4)
    cam[:3, 3] = [0.415, 0.035, 0.21]
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k, np.zeros(5))
    rng = np.random.default_rng(19)
    shown = {m: project_points(c, cam, intr) + rng.normal(0, 1.4, (4, 2)) for m, c in ref.corners_base.items()}
    wobs = [WristObservation("wrist_1", cam, intr, shown, sigma_px=0.8)]
    dx0, res_fn, jac_fn, _, _ = ctrk._build_subset_problem(wobs, None, [], np.eye(3), np.zeros(3), 1.0, True)
    sol = least_squares(res_fn, dx0, jac=jac_fn, loss="huber", f_scale=ctrk.huber_scale, max_nfev=50)
    x_lm, cost_lm = _huber_lm_solve(res_fn, jac_fn, dx0, delta=ctrk.huber_scale, max_nfev=50)
    assert np.allclose(x_lm, sol.x, atol=1e-5)
    assert np.isclose(cost_lm, sol.cost, rtol=1e-6, atol=1e-9)


def test_constellation_gp_caches_invalidate_on_exclude():
    """GP subspace and marker-prediction caches populate on update and clear when markers are excluded."""
    ref = _make_ref()
    ctrk = ConstellationTracker(ref, profile="scalp_rigid")
    cam = np.eye(4)
    cam[:3, 3] = [0.415, 0.035, 0.21]
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k, np.zeros(5))
    rng = np.random.default_rng(11)
    shown = {m: project_points(c, cam, intr) + rng.normal(0, 1.5, (4, 2)) for m, c in ref.corners_base.items()}
    from tatbot_session.constellation import WristObservation

    wobs = [WristObservation("wrist_1", cam, intr, shown, sigma_px=0.8)]
    warp = ctrk.update(wrist=wobs)
    assert warp.locked
    assert ctrk._gp_subspace_cache or ctrk._gp_pred_cache
    ctrk.exclude_markers([423])
    assert ctrk._gp_subspace_cache == {}
    assert ctrk._gp_pred_cache == {}


def test_read_overlaps_worker_constellation_solve_with_moving_skin(monkeypatch):
    """_read runs _worker_constellation_solve on the beside thread concurrently with _moving_skin."""
    import threading

    met = threading.Barrier(2, timeout=5)

    def skin(_job, _gauged):
        met.wait()
        return 0.05, 0.001

    def decode(_bgr, _ids, full_frame_below=2, stats=None, **_kw):
        assert full_frame_below == 1
        return {420: np.zeros((4, 2))}

    def solve(_job, out):
        met.wait()
        out["_constellation_presolve"] = {"solve_ms": 1.0}

    monkeypatch.setattr(track, "_moving_skin", skin)
    monkeypatch.setattr(track, "_detect_constellation_markers", decode)
    monkeypatch.setattr(track, "_worker_constellation_solve", solve)
    job = {
        "used": np.eye(4), "curved": True, "tcp": None, "surface": np.eye(4),
        "move_tcp": np.eye(4), "utc": 1.0, "bgr": np.zeros((4, 4, 3), np.uint8),
        "constellation_ids": {420}, "base_from_camera": np.eye(4), "meta": {},
        "constellation_solve": {"dummy": True},
    }
    row = track._read(job)
    assert row["skin_gap_m"] == 0.001
    assert row["_constellation_presolve"] == {"solve_ms": 1.0}
    assert 420 in row["shown"]


def test_measure_skips_thread_pool_when_no_png(monkeypatch):
    """Moving frames (keep=False, no png) skip spawning a ThreadPoolExecutor in _measure."""
    monkeypatch.setattr(track, "_read", lambda _job: {"accepted": True, "fit_s": 0.01})
    monkeypatch.setattr(
        track, "ThreadPoolExecutor",
        Mock(side_effect=AssertionError("_measure must not spawn ThreadPoolExecutor without png")),
    )
    out = track._measure({"utc": 1.0})
    assert out["accepted"] is True


def test_rodrigues_matches_scipy_rotation():
    """Pure-NumPy _rodrigues matches scipy Rotation.from_rotvec across tiny, small, and large angles."""
    from scipy.spatial.transform import Rotation
    from tatbot_session.constellation import _rodrigues

    rng = np.random.default_rng(23)
    vecs = [
        np.zeros(3),
        np.array([1e-8, -2e-8, 3e-8]),
        np.array([1e-5, 2e-5, -1e-5]),
        *[rng.normal(0.0, scale, 3) for scale in (0.01, 0.2, 1.2) for _ in range(5)],
    ]
    for v in vecs:
        assert np.allclose(_rodrigues(v), Rotation.from_rotvec(v).as_matrix(), atol=1e-13)




