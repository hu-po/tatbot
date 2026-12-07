"""Regression tests for internal/evidence replay scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _print_from_page(snap, centre) -> np.ndarray:
    on_print = np.asarray(centre, float) + np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]])
    on_page = np.asarray(snap.corrected({"points_m": on_print.tolist()})[0]["points_m"], float)
    return np.linalg.solve(np.c_[on_page, np.ones(3)], on_print).T


def _write_sheet_run(run_dir: Path, *, ledger: list[dict], track: list[dict], ops: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "program.json").write_text(json.dumps({"ops": ops}))
    (run_dir / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in ledger) + "\n")
    (run_dir / "track.jsonl").write_text("\n".join(json.dumps(r) for r in track) + "\n")


def test_sheet_replay_aimed_inverts_rotated_print_from_page(tmp_path):
    """Run._aimed must invert print_from_page instead of reflecting about print_m: a rotated
    correction otherwise errs by millimetres even when the stack aimed exactly."""
    from tatbot_session.page_filter import PageFilter

    sheet = _load("sheet_replay", "internal/evidence/sheet_replay.py")
    kf = PageFilter(centre=(0.0, 0.0))
    kf.x[0], kf.x[1], kf.x[2] = 0.020, -0.010, np.radians(15.0)
    snap = kf.snapshot()
    start = np.array([0.04, -0.03])
    expected_sent = np.asarray(snap.corrected({"points_m": [start.tolist()]})[0]["points_m"][0], float)
    pfp = _print_from_page(snap, (0.0, 0.0))

    _write_sheet_run(
        tmp_path,
        ledger=[
            {"event": "page", "t": 10.0, "page": {"used": np.eye(4).tolist()}},
            {"event": "sent", "t": 11.0, "op": "s1", "resource": "pen", "print_from_page": pfp.tolist()},
        ],
        track=[],
        ops=[{"op": "stroke", "id": "s1", "points_m": [start.tolist(), [0.05, -0.02]]}],
    )
    run = sheet.Run(tmp_path)
    _, _, _, aimed = run.starts[0]
    assert np.allclose(aimed, expected_sent, atol=1e-6)


def test_sheet_replay_scores_strokes_sent_after_last_reading(tmp_path):
    """score() must score strokes sent after the final accepted wrist reading instead of dropping them."""
    sheet = _load("sheet_replay", "internal/evidence/sheet_replay.py")
    eye_pfp = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    _write_sheet_run(
        tmp_path,
        ledger=[
            {"event": "page", "t": 0.0, "page": {"used": np.eye(4).tolist()}},
            {"event": "sent", "t": 5.0, "op": "s1", "resource": "pen", "print_from_page": eye_pfp},
            {"event": "done", "t": 7.0, "op": "s1"},
            {"event": "sent", "t": 20.0, "op": "s2", "resource": "pen", "print_from_page": eye_pfp},
        ],
        track=[
            {"op": "s1-draw-1", "op_id": "s1", "utc": 6.0, "accepted": True,
             "tip_m": [0.01, 0.0], "tcp_page_m": [0.01, 0.0], "yaw_rad": 0.0},
            {"op": "s1-draw-2", "op_id": "s1", "utc": 6.5, "accepted": True,
             "tip_m": [0.02, 0.0], "tcp_page_m": [0.02, 0.0], "yaw_rad": 0.0},
        ],
        ops=[
            {"op": "stroke", "id": "s1", "points_m": [[0.0, 0.0], [0.02, 0.0]]},
            {"op": "stroke", "id": "s2", "points_m": [[0.03, 0.0], [0.05, 0.0]]},
        ],
    )
    out = sheet.score(sheet.Run(tmp_path), gate_m=0.0012, count=3, forget_s=120.0, still=True)
    assert len(out["stack"]["aim"]) == 2
    assert len(out["reference"]["aim"]) == 1


def test_page_replay_timed_ignores_moving_summary_and_unmatched_events():
    """Run._timed must not consume an after_lift moving-readings summary as the lifted-end
    reading's timestamp, and an unmatched stopped row must not abort the rest of the run."""
    pr = _load("page_replay", "internal/evidence/page_replay.py")
    events = [
        {"kind": "page", "stamp": 105.0, "text": "track s0001: 3 readings while it drew, 2 taken, the tip 0.30 mm off"},
        {"kind": "page", "stamp": 106.2, "text": "track s0001: tip on print (+0.10, -0.20) mm"},
        {"kind": "page", "stamp": 110.5, "text": "track s0002-hover: tip on print (+0.05, +0.05) mm"},
    ]
    rows = [
        {"op": "s0001-hover", "op_id": "s0001", "accepted": True, "residual_m": [0.0, 0.0],
         "ids": [1, 2, 3, 4], "fit_s": 0.1},
        {"op": "s0001", "op_id": "s0001", "accepted": True, "residual_m": [0.0001, -0.0002],
         "ids": [1, 2, 3, 4], "fit_s": 0.2},
        {"op": "s0002-hover", "op_id": "s0002", "accepted": True, "residual_m": [0.0, 0.0],
         "ids": [1, 2, 3, 4], "fit_s": 0.1},
        {"op": "s0002-draw-1", "op_id": "s0002", "moving": True, "utc": 112.0, "accepted": True,
         "residual_m": [0.0, 0.0], "ids": [1, 2, 3, 4]},
    ]
    timed = pr.Run._timed(rows, events)
    assert [(r["op"], round(r["t"], 2)) for r in timed] == [
        ("s0001", 106.0),
        ("s0002-hover", 110.4),
        ("s0002-draw-1", 112.0),
    ]


def test_page_replay_missing_stamp_before_a_retry_keeps_the_intervening_stop():
    pr = _load("page_replay", "internal/evidence/page_replay.py")
    names = ["s0001-hover", "s0001-rehover", "s0001-hover"]
    rows = [{"op": name, "op_id": "s0001", "accepted": True, "residual_m": [n, 0], "inliers": 4}
            for n, name in enumerate(names)]
    events = [{"kind": "page", "stamp": n, "text": f"track {names[n]}: tip on print"} for n in (1, 2)]

    timed = pr.Run._timed(rows, events)
    assert [(r["residual_m"][0], r["t"]) for r in timed] == [(1, 1.0), (2, 2.0)]


def test_tile_forearm_frames_curved_fits_current_surface_api(monkeypatch):
    """read_back's curved branch must match tatbot_motion.surface.fit_height (no stale degree=4)."""
    pytest.importorskip("cv2")
    tff = _load("tile_forearm_frames", "internal/evidence/tile_forearm_frames.py")
    from fiducials import stencil

    tile = stencil.Tile("aruco_4x4_50", (0.04, 0.04), {0: np.zeros((4, 2))}, {0: 0.01}, frozenset(), {})
    h, w = 80, 80
    k = np.array([[400.0, 0.0, w / 2], [0.0, 400.0, h / 2], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    v, u = np.mgrid[:h, :w]
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones((h, w))], axis=-1)
    depth = np.full((h, w), 0.18, dtype=float)
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    cam_from_target = np.eye(4)
    cam_from_target[:3, 3] = [0.0, 0.0, 0.18]

    monkeypatch.setattr(tff.stencil, "rgbd_pose", lambda *a, **kw: {"found": True, "camera_from_target": cam_from_target})
    monkeypatch.setattr(tff.stencil, "fit", lambda *a, **kw: {
        "accepted": True, "markers": 3, "rms_m": 0.0005, "tx_m": 0.0, "ty_m": 0.0,
    })

    out = tff.read_back(bgr, depth, rays, k, dist, tile, np.random.default_rng(0))
    assert out is not None and set(out) == {"flat", "curved"}


def test_sheet_replay_truth_does_not_cross_cartridge_switch_for_moves():
    """Truth must not mix the next cartridge's readings into a move check for the previous cartridge."""
    sheet = _load("sheet_replay", "internal/evidence/sheet_replay.py")
    readings = [
        sheet.Reading(float(i), "draw", f"s{i}", "3rl", np.array([0.005 * i, 0.0]),
                      np.array([0.005 * i, 0.0]), 0.0)
        for i in range(6)
    ]
    # One noisy reading right before switching to a cartridge with a +4 mm tip offset on a still sheet.
    readings.append(sheet.Reading(6.0, "draw", "s6", "3rl", np.array([0.030, 0.0]),
                                  np.array([0.033, 0.0]), 0.0))
    readings.extend(
        sheet.Reading(float(7 + i), "draw", f"s{7 + i}", "7rl", np.array([0.005 * i, 0.0]),
                      np.array([0.005 * i + 0.004, 0.0]), 0.0)
        for i in range(5)
    )
    truth = sheet.Truth(readings, still=False)
    assert truth.moves == []
    assert len(truth.stretches) == 2


def test_sheet_replay_answers_measures_upper_window_from_first_post_move_reading():
    """A reaction shortly after the first post-move reading must answer a move across a long pause."""
    sheet = _load("sheet_replay", "internal/evidence/sheet_replay.py")
    false, missed, late = sheet._answers([(100.0, 170.0)], [172.0])
    assert (false, missed, late) == (0, 0, [2.0])


@pytest.mark.parametrize("enriched", [False, True])
def test_hold_diagnostics_preserve_offline_page_history_and_scoreboard(tmp_path, monkeypatch, enriched):
    for package in ("tatbot_sim2", "tatbot_site", "tatbot_surface"):
        monkeypatch.syspath_prepend(str(REPO / "python" / package / "src"))
    from tatbot_contracts.canonical import canonical_digest
    from tatbot_sim2.campaigns import rig
    from tatbot_sim2.reports import scoreboard
    from tatbot_site.records import io, standins

    hold = {"touch": 1, "xy": [.022, 0.]}
    page = {"stamp": 1002., "used": np.eye(4).tolist(), "gauge": [hold]}
    rows = [{"event": "page", "arm": "xarm", "t": 1003., "t_clock": 3., "page": page}]
    if enriched:
        hold.update(first_attempt=True, setup_index=1, field_index=0, height_step=0, side_step=0,
                    nearest_hold_m=.022, skin_tilt_rad=.09, skin_gap_m=-.0016)
        rows.append({"event": "page_aborted", "arm": "xarm", "op": "s1", "t": 1004., "t_clock": 4.,
                     "page": {"stamp": 1004., "used": np.eye(4).tolist(), "hold_apart": [{"touch": 2}]}})
    sent = {"event": "sent", "arm": "xarm", "op": "s1", "t": 1005., "t_clock": 5.}
    rows.append(sent)
    _write_sheet_run(tmp_path, ledger=rows, track=[], ops=[])
    replay = _load("page_replay", "internal/evidence/page_replay.py")
    assert [s["t0"] for s in replay.Run._setups(rows)] == [1003.]
    assert rig.page_rows(tmp_path) == [(1003., page)]
    assert scoreboard.pages(rows, 1000.).tolist() == [[3., 2.]]
    assert scoreboard.logged_dispatch(rows) == scoreboard.logged_dispatch([rows[0], sent])
    header = standins.episode().header
    header["page"] = page
    header["content_sha256"] = canonical_digest(header)
    io.validate_header(header)


def test_hold_overlap_trim_and_majority_floor():
    h = _load("hold_overlap", "internal/evidence/hold_overlap.py")
    grid = np.linspace(-0.03, 0.03, 50)
    xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    clean = xy[:, 1] * np.tan(np.radians(2.5))
    assert np.degrees(h.trimmed_angle(xy, clean)) == pytest.approx(2.5)

    damaged = clean.copy()
    damaged[-60:] += 0.0047  # contiguous 2.4% blob
    assert np.degrees(h.trimmed_angle(xy, damaged)) == pytest.approx(2.5)
    # Distributed large errors with opposite signs; the majority still measures the roll.
    order = np.random.default_rng(7).permutation(len(xy))
    damaged = clean.copy()
    damaged[order[:925]] += np.resize([-0.004, 0.004], 925)
    assert np.degrees(h.trimmed_angle(xy, damaged)) == pytest.approx(2.5)
    damaged[order[925:1050]] += 0.004
    assert h.trimmed_angle(xy, damaged) is None
    assert h.trimmed_angle(np.column_stack([grid, grid]), grid) is None


def test_hold_overlap_rotates_in_current_page_about_centroid():
    h = _load("hold_overlap", "internal/evidence/hold_overlap.py")
    page = np.eye(4)
    page[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    points = np.array([[1., 2., 3.], [2., 2., 3.]])
    rotated = h.rotate_patch(points, page, 0, 90.)
    np.testing.assert_allclose(rotated, [[1.5, 2., 3.5], [1.5, 2., 2.5]])


def test_hold_overlap_prefix_pages_stay_with_the_saved_setup(tmp_path):
    h = _load("hold_overlap", "internal/evidence/hold_overlap.py")

    def page(stamp, count):
        return {"stamp": stamp, "gauge": [{"touch": k} for k in range(count)],
                "surface": {"report": {"holds": count}}}

    # A failed re-setup replaced page.json without writing new patches.
    snapshots = [page(1, 2), page(1, 4), page(2, 2), page(2, 3), page(2, 4), page(3, 2)]
    (tmp_path / "ledger.jsonl").write_text("".join(json.dumps({"page": p}) + "\n" for p in snapshots))
    (tmp_path / "page.json").write_text(json.dumps({"stamp": 4}))
    final, prefix = h.setup_pages(tmp_path, 4)
    assert final == snapshots[4]
    assert prefix == snapshots[2:5]


@pytest.mark.parametrize("prefix", ["logged field", "refit with ledger bases", "refit with final-base proxy"])
def test_hold_overlap_scores_with_the_matching_prefix_field(tmp_path, monkeypatch, prefix):
    h = _load("hold_overlap", "internal/evidence/hold_overlap.py")
    from tatbot_motion.surface import HeightField

    class Executor:
        GAUGE_MIN_FRAMES = 2
        _surface_hold = staticmethod(lambda read: read["touch"])

    reads = [{"touch": i, "xy": [0, 0]} for i in range(3)]
    fit_base = np.eye(4)
    current_base = fit_base.copy()
    current_base[0, 3] = .005
    logged = HeightField(extent=(-.04, -.05, .04, .05), coeffs=np.ones((4, 4)))
    report = {"holds": 2, "points": 9002, "turn": "fitted", "camera_tilt_rad": [.001, .002]}
    before = {"stamp": 1, "used": fit_base.tolist(), "surface": {"report": report}}
    followed = {"stamp": 1, "used": current_base.tolist(), "surface": {"report": {"holds": 2}}}
    final = {"stamp": 1, "used": current_base.tolist(), "gauge": reads, "surface": {"report": {"holds": 3}}}
    snapshots = [before, followed]
    np.savez(tmp_path / "surface.npz", **{f"hold{i}": np.zeros((1, 3)) for i in range(3)})

    if prefix == "logged field":
        before["surface"].update(field=logged.as_dict(), base_from_page=fit_base.tolist())
        before["used"] = current_base.tolist()  # the first surviving snapshot already followed
        # The complete logged field needs neither a program size nor a fit.
        monkeypatch.setattr(h.curved, "fit", lambda *a, **kw: pytest.fail("refitted a logged field"))
    else:
        if prefix == "refit with final-base proxy":
            before["stamp"] = followed["stamp"] = 0
            before["surface"]["field"] = logged.as_dict()
        (tmp_path / "program.json").write_text(json.dumps({"page": {"size_m": [.042, .088]}}))

        def fit(base, holds, *, bounds, turned):
            assert holds == [0, 1]
            np.testing.assert_allclose(bounds, [.019, .042])
            return HeightField(), {"holds": 2, "points": 5511}

        monkeypatch.setattr(h.curved, "fit", fit)
    (tmp_path / "page.json").write_text(json.dumps(final))
    (tmp_path / "ledger.jsonl").write_text("".join(json.dumps({"page": p}) + "\n" for p in snapshots))

    (details, ex, read), = h.contexts(tmp_path, Executor)
    assert details["prefix"] == prefix
    assert read["touch"] == 2
    expected_base = current_base if prefix == "refit with final-base proxy" else fit_base
    np.testing.assert_array_equal(ex.page_record["surface"]["base_from_page"], expected_base)
    np.testing.assert_array_equal(ex.camera, current_base)
    if prefix == "logged field":
        assert ex.surface_field.as_dict() == logged.as_dict()
        assert ex.page_record["surface"]["report"] == report
    else:
        assert ex.surface_field.flat
        assert ex.page_record["surface"]["report"]["points"] == 5511


def test_hold_overlap_command_replays_with_checkout_executor(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(REPO / "ros/tatbot_bridge"))
    from tatbot_session.executor import ArmExecutor

    h = _load("hold_overlap", "internal/evidence/hold_overlap.py")
    (tmp_path / "surface.npz").touch()

    def replay(directory, cls, rolls):
        assert directory == tmp_path and cls is ArmExecutor and rolls
        yield {"run": directory.name}

    monkeypatch.setattr(h, "replay", replay)
    monkeypatch.setattr(sys, "argv", ["hold_overlap.py", str(tmp_path), "--rolls"])
    h.main()
    assert json.loads(capsys.readouterr().out) == {"run": tmp_path.name}
