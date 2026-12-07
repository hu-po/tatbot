"""Replay and failure behaviour of optional wrist hold records. No camera or motion."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_motion.surface import HeightField, PageSurface
from tatbot_session import curved, drawrun, hold_record
from tatbot_session.executor import _placed_page
from tatbot_session.ledger import Ledger, next_index


def _points():
    x, y = np.meshgrid(np.linspace(-.009, .009, 19), np.linspace(-.009, .009, 19))
    return np.column_stack([x.ravel(), y.ravel(), (.002 + .10 * x).ravel()])


def test_first_patch_replays_in_the_judged_field_after_a_height_retry_and_a_refit(tmp_path, monkeypatch):
    from scipy.spatial import cKDTree

    # A field followed on the page between fit and read. The earlier hold and the new
    # hold's support have to be compared in their respective bases.
    base = np.eye(4)
    base[:2, 3] = [.01, -.02]
    field = HeightField(extent=(-.015, -.015, .015, .015))
    surface, fit_base = PageSurface(base, field), np.eye(4)
    turn = [.001, -.002]
    tip = np.eye(4)
    tip[:3, 3] = [.011, -.02, .010]
    earlier = {"xy": [-.005, 0.], "patch": _points() - [.005, 0., .002], "tip": np.array([-.005, 0., .01])}
    patch = _points() + base[:3, 3]
    record = {"setup_index": 3, "surface": {"field_index": 2, "field": field.as_dict()}}
    ex = SimpleNamespace(page_record=record, run_dir=tmp_path, surface_field=field,
                         used=lambda: surface.base, _surface_chart=surface.chart, _hold_fit=(fit_base, [earlier]),
                         _patches={1: patch}, skin_tilt=lambda: turn)
    read = {"t": 9., "touch": 1, "point": (base[:3, 3] + [.001, 0., .002]).tolist(), "tcp": tip.tolist()}
    finished, save = threading.Event(), hold_record._save

    def saved(*args):
        try:
            save(*args)
        finally:
            finished.set()
    monkeypatch.setattr(hold_record, "_save", saved)
    hold_record.observe(ex, read, 1, [.001, 0.], 0, 0)
    corrected = curved.untilt(base, patch, tip[:3, 3], turn)
    assert read["skin_tilt_rad"] == curved.skin_tilt(surface, corrected)
    assert read["skin_gap_m"] == curved.skin_gap(surface, corrected)
    foot = curved._local(base, curved.untilt(base, [read["point"]], tip[:3, 3], turn))[0, :2]
    assert read["nearest_hold_m"] == pytest.approx(np.linalg.norm(foot - earlier["xy"]))
    assert read["first_attempt"] and (read["setup_index"], read["field_index"]) == (3, 2)
    ex._patches[1] = patch + [0., 0., -.001]
    retry = {"t": 10., "touch": 1, "point": read["point"], "tcp": read["tcp"]}
    hold_record.observe(ex, retry, 1, [.001, 0.], 0, 1)
    assert not retry["first_attempt"] and "first_patch" not in retry
    assert retry["skin_gap_m"] != read["skin_gap_m"]
    ex.surface_field = HeightField()
    assert finished.wait(5)
    kept, distance = hold_record.load_patch(tmp_path / read["first_patch"])
    np.testing.assert_allclose(kept, patch, atol=1.01e-6, rtol=0)
    prior = curved._local(fit_base, curved.untilt(fit_base, earlier["patch"], earlier["tip"], turn))
    expected = cKDTree(prior[:, :2]).query(curved._local(base, corrected)[:, :2])[0]
    assert np.all(distance >= expected - 1e-14) and np.all(distance - expected < hold_record.RESOLUTION_M + 1e-14)
    np.testing.assert_array_equal(distance <= .005, expected <= .005)
    with np.load(tmp_path / read["first_patch"], allow_pickle=False) as archive:
        stored = json.loads(str(archive["read"]))
        assert stored["first_attempt"] and stored["base_from_page"] == read["base_from_page"]
        np.testing.assert_equal(archive["camera_tilt_rad"], turn)
        replay = PageSurface(np.array(stored["base_from_page"]), HeightField(
            tuple(archive["extent_m"]), archive["coeffs"], float(archive["stiffness"])))
    assert curved.skin_tilt(replay, curved.untilt(replay.base, kept, tip[:3, 3], turn)) == pytest.approx(
        read["skin_tilt_rad"], abs=1e-5)


def test_replay_keeps_samples_on_opposite_sides_of_the_field_edge(tmp_path):
    surface = PageSurface(np.eye(4), HeightField(extent=(-.01, -.01, .01, .01)))
    patch = np.array([[0., 0., 0.], [.0099998, 0., .002], [.0100002, 0., .003]])
    path = tmp_path / "edge.npz"
    hold_record._save(path, patch, surface, None, None, None)
    points, distance = hold_record.load_patch(path)
    np.testing.assert_array_equal(points[1:], patch[1:])
    assert distance is None


def test_unread_first_attempt_and_short_retry_are_distinct_from_a_zero_tilt():
    field = HeightField()
    surface = PageSurface(np.eye(4), field)
    ex = SimpleNamespace(clock=SimpleNamespace(now=lambda: 1.), page_record={"surface": {"field_index": 1}},
                         surface_field=field, used=lambda: surface.base, _surface_chart=surface.chart, _hold_fit=None, _patches={1: _points()[:3]},
                         skin_tilt=lambda: None, run_dir=None)
    hold_record.observe(ex, None, 1, [.01, 0.], 0, 0, prior=np.eye(4))
    (missing,) = ex.page_record["gauge_unread"]
    assert missing["prior"] == np.eye(4).tolist() and missing["t"] == 1.
    assert missing["first_attempt"] and missing["skin_tilt_rad"] is None and "gauge" not in ex.page_record
    read = {"point": [.014, 0., 0.], "touch": 1}
    hold_record.observe(ex, read, 1, [.014, 0.], 1, 0)
    assert read["side_step"] == 1 and read["height_step"] == 0 and not read["first_attempt"]
    assert read["skin_tilt_rad"] is read["skin_gap_m"] is read["nearest_hold_m"] is None


def test_stalled_and_full_patch_writes_cannot_block_the_next_read(tmp_path, monkeypatch):
    slot = threading.BoundedSemaphore(1)
    monkeypatch.setattr(hold_record, "_slots", slot)
    entered, release = threading.Event(), threading.Event()

    def full(*args):
        entered.set()
        release.wait(5.)
        raise OSError("disk full")
    monkeypatch.setattr(hold_record, "_save", full)
    read = {"setup_index": 1, "touch": 0, "t": 0.}
    try:
        assert hold_record._submit(tmp_path, read, _points(), None, None, None, None)
        assert entered.wait(2.)
        assert hold_record._submit(tmp_path, read, _points(), None, None, None, None) is None
    finally:
        release.set()
    assert slot.acquire(timeout=2.) and not list(tmp_path.rglob("*.npz"))


def test_patch_budget_keeps_earlier_reads_across_resumes(tmp_path, monkeypatch):
    one = tmp_path / "one.npz"
    args = (_points(), None, None, None, None)
    hold_record._save(one, *args)
    first = one.read_bytes()
    hold_record._save(one, _points() + .01, None, None, None, None)
    assert one.read_bytes() == first
    monkeypatch.setattr(hold_record, "MAX_PATCH_BYTES", len(first) * 2 - 1)
    hold_record._save(tmp_path / "two.npz", *args)
    assert one.read_bytes() == first and list(tmp_path.glob("*.npz")) == [one]


@pytest.mark.parametrize("terminal", [False, True])
def test_a_discarded_page_is_frozen_before_retract_and_never_resumed(tmp_path, terminal):
    clock = SimpleNamespace(utc=lambda: 100., now=lambda: 1.)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock)
    accepted = {"used": np.eye(4).tolist(), "holds": {"used": True}, "gauge": [{"touch": 0}]}
    ledger.append("page", "xarm", page=accepted)
    read = {"touch": 1, "height_step": 1, "skin_gap_m": -.002}
    ex = SimpleNamespace(page_record={"gauge": [read], "hold_apart": [{"touch": 1, "turn_rad": .1}]},
                         arm="xarm", clock=clock, _aborted_pages=[])
    hold_record.aborted(ex, "disagreement", "s1")
    assert [r["event"] for r in ledger.rows()] == ["page"]   # no abort-path disk access
    hold_record.after_retract(ex)
    read["touch"] = 99
    if terminal:
        after_goal = []
        drawrun.write_page_and_drawn(tmp_path, ex, {"ops": []}, False, terminal_aborts=after_goal)
        assert [r["event"] for r in ledger.rows()] == ["page"]
        assert ex._aborted_pages == []
        ((writer, lines),) = after_goal
        writer.flush_aborts(lines)
    else:
        ledger.append("page", "xarm", page={"used": np.eye(4).tolist()}, preceding=ex._aborted_pages)
    rows = ledger.rows()
    assert rows[1]["event"] == "page_aborted" and rows[1]["page"]["gauge"][0]["touch"] == 1
    assert rows[1]["page"]["hold_apart"] == [{"touch": 1, "turn_rad": .1}]
    assert _placed_page(rows, "xarm") == accepted
    assert next_index([{"op": "stroke", "id": "s1"}], rows, "xarm") == 0


def test_print_support_identifies_each_cameras_ids_span_and_flat_or_fitted_radius():
    tile = SimpleNamespace(corners={i: np.tile(xy, (4, 1)) for i, xy in enumerate(
        ((0., 0.), (.01, 0.), (.02, 0.), (0., .01), (.01, .01)))})
    across = hold_record.print_support("wrist_1", tile, {"ids": [0, 1, 3, 4], "lifted": True, "fit_radius_m": .035}, {0, 4})
    assert across == {"role": "wrist_1", "map_decoded_ids": [0, 4], "ids": [0, 1, 3, 4], "lifted": True,
                      "fit_radius_m": .035, "marker_span_m": pytest.approx(.01 / np.sqrt(3))}
    along = hold_record.print_support("wrist_2", tile, {"ids": [0, 1, 2], "lifted": True}, {})
    assert along["role"] == "wrist_2" and along["marker_span_m"] == 0. and along["fit_radius_m"] is None


def test_hold_record_never_unfolds_surface_chart(monkeypatch):
    from tatbot_motion import surface as surface_mod

    def fail_unfold(*args, **kwargs):
        raise AssertionError("hold recording must not unfold the surface chart")

    monkeypatch.setattr(surface_mod, "unfold", fail_unfold)
    coeffs = np.zeros((6, 6))
    coeffs[2, 2] = .003
    field = HeightField(extent=(-.015, -.015, .015, .015), coeffs=coeffs, stiffness=1e-3)
    patch = _points()
    ex = SimpleNamespace(page_record={"setup_index": 0, "surface": {"field_index": 0}}, run_dir=None,
                         surface_field=field, used=lambda: np.eye(4), _surface_chart=None, _hold_fit=None,
                         _patches={1: patch}, skin_tilt=lambda: None)
    read = {"t": 1., "touch": 1, "point": [0., 0., .002], "tcp": np.eye(4).tolist()}
    hold_record.observe(ex, read, 1, [0., 0.], 0, 0)
    assert read["skin_tilt_rad"] is not None and read["skin_gap_m"] is not None


def test_nearest_hold_uses_earlier_hold_point_in_fit_basis():
    # _hold_page shifted fit_base +8 mm in X relative to the prior where touch 0 was commanded at xy=(0, 0).
    fit_base = np.eye(4)
    fit_base[:2, 3] = [.008, 0.]
    # Touch 0's physical gauge point was at base (0, 0, 0), which sits at (-8 mm, 0) in fit_base.
    earlier = {"xy": [0., 0.], "point": [0., 0., 0.], "patch": _points(), "tip": np.array([0., 0., .010])}
    # Page later followed rigidly by (+10 mm, -20 mm); touch 1's gauge point sits at (+10 mm, 0) in base.
    base = fit_base.copy()
    base[:2, 3] += [.010, -.020]
    field = HeightField(extent=(-.02, -.02, .02, .02))
    ex = SimpleNamespace(page_record={"setup_index": 1, "surface": {"field_index": 0}}, run_dir=None,
                         surface_field=field, used=lambda: base, _surface_chart=None,
                         _hold_fit=(fit_base, [earlier]), _patches={1: _points() + base[:3, 3]},
                         skin_tilt=lambda: None)
    point = (base[:3, 3] + [.010, 0., 0.]).tolist()
    read = {"t": 2., "touch": 1, "point": point, "tcp": np.eye(4).tolist()}
    hold_record.observe(ex, read, 1, [.010, 0.], 0, 0)
    # In the field basis: foot is (+10 mm, 0), earlier hold is (-8 mm, 0) -> 18 mm, NOT 10 mm from stale prior xy=(0, 0).
    assert read["nearest_hold_m"] == pytest.approx(.018, abs=1e-6)


def test_non_finite_hold_diagnostics_record_as_null_for_strict_json(monkeypatch):
    field = HeightField(extent=(-.015, -.015, .015, .015))
    ex = SimpleNamespace(page_record={"setup_index": 0, "surface": {"field_index": 0}}, run_dir=None,
                         surface_field=field, used=lambda: np.eye(4), _hold_fit=None,
                         _patches={1: _points()}, skin_tilt=lambda: None)
    monkeypatch.setattr(curved, "skin_tilt", lambda *a: float("nan"))
    monkeypatch.setattr(curved, "skin_gap", lambda *a: float("inf"))
    read = {"t": 1., "touch": 1, "point": [float("nan"), 0., 0.], "tcp": np.eye(4).tolist()}
    hold_record.observe(ex, read, 1, [0., 0.], 0, 0)
    assert read["skin_tilt_rad"] is None and read["skin_gap_m"] is None and read["nearest_hold_m"] is None
    # A NaN tilt cached earlier on the read by _skin_tilted must also become null rather than invalid JSON.
    cached = {"t": 2., "touch": 1, "point": [0., 0., 0.], "tcp": np.eye(4).tolist(), "skin_tilt_rad": float("nan")}
    hold_record.observe(ex, cached, 1, [0., 0.], 0, 1)
    assert cached["skin_tilt_rad"] is None and cached["skin_gap_m"] is None
    assert json.dumps([cached], allow_nan=False)


def test_deferred_hold_record_freezes_exposure_basis_against_later_rebase():
    exposure_base = np.eye(4)
    post_rebase = np.eye(4)
    post_rebase[:3, 3] = [0., 0., .005]
    current = {"base": exposure_base}
    field = HeightField(extent=(-.015, -.015, .015, .015))
    patch = _points()
    ex = SimpleNamespace(page_record={"setup_index": 0, "surface": {"field_index": 0}}, run_dir=None,
                         surface_field=field, used=lambda: current["base"], _hold_fit=None,
                         _patches={1: patch}, skin_tilt=lambda: None)
    read = {"t": 1., "touch": 1, "point": [0., 0., .002], "tcp": np.eye(4).tolist()}
    pending = hold_record.observe(ex, read, 1, [0., 0.], 0, 0, defer=True)
    assert pending is not None and read["skin_gap_m"] is None
    # Simulate a rebase / refit happening before the deferred closure runs.
    current["base"] = post_rebase
    ex.surface_field = HeightField(extent=(-.001, -.001, .001, .001))
    ex._patches[1] = patch + [0., 0., .010]
    pending()
    assert read["base_from_page"] == exposure_base.tolist()
    assert read["skin_gap_m"] == pytest.approx(.002, abs=1e-4)
    assert read["skin_tilt_rad"] == pytest.approx(np.arctan(.10), abs=1e-4)
