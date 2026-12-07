"""Tests for scripts/vision/track_replay.py and `tatbot track replay`.

No real-person frames are committed: the synthetic-pair tests render a planar
textured forearm with AprilTag 36h11 markers, violet stencil pattern and dark ink
under a known rigid SE(3) motion and verify each tracker recovers it within its
stated per-axis sigma.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import track_reading
import track_replay as replay
import tracker_catalogue as catalogue
import wrist_cameras
from tracker_context import Context

REPO = Path(__file__).resolve().parents[2]
FX = FY = 650.0
CX, CY = 640.0, 360.0
IMG_W, IMG_H = 1280, 720
DEPTH_UNIT_M = 1e-4
SYNTH_T_TRUE = np.array([0.008, -0.005, 0.003], dtype=np.float64)
SYNTH_EULER_DEG = (0.5, -0.5, 2.5)


def _euler_xyz(deg_xyz: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in deg_xyz)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def _se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _synthetic_meta() -> dict:
    return {
        "serial": next(c["serial"] for c in wrist_cameras.registry(REPO) if c["role"] == "wrist_1"),
        "aligned_to_color": False,
        "depth_units_m": DEPTH_UNIT_M,
        "width": IMG_W,
        "height": IMG_H,
        "color_intrinsics": {
            "k": [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
            "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "model": "distortion.inverse_brown_conrady",
        },
        "color_from_depth": {
            "rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "translation_m": [0.0, 0.0, 0.0],
            "rotation_layout": "column_major",
        },
        "intrinsics": {
            "fx": FX, "fy": FY, "ppx": CX, "ppy": CY,
            "model": "distortion.brown_conrady", "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
    }


def _paint_skin_texture(cv2, width_px: int, height_px: int) -> np.ndarray:
    """Multi-scale warm skin canvas inside arm_masks HSV bounds for SIFT and LoFTR."""
    rng = np.random.default_rng(17)
    base = np.zeros((height_px, width_px, 3), dtype=np.float32)
    base[..., 0], base[..., 1], base[..., 2] = 148.0, 168.0, 206.0
    for grid, amp in (((40, 66), 10.0), ((120, 200), 14.0), ((360, 600), 16.0)):
        noise = rng.normal(0.0, amp, size=grid).astype(np.float32)
        layer = cv2.resize(noise, (width_px, height_px), interpolation=cv2.INTER_CUBIC)
        base += layer[..., None]
    for _ in range(900):
        cx = int(rng.integers(20, width_px - 20))
        cy = int(rng.integers(20, height_px - 20))
        rad = int(rng.integers(2, 6))
        delta = float(rng.choice((-18.0, 14.0)))
        cv2.circle(base, (cx, cy), rad, (148.0 + delta, 168.0 + delta, 206.0 + delta), -1, cv2.LINE_AA)
    return np.clip(base, 85.0, 240.0).astype(np.uint8)


def _paint_stencil_and_ink(cv2, canvas: np.ndarray, px_per_m: float, half_w_m: float, half_h_m: float) -> None:
    """Add two AprilTag 36h11 markers, a violet stencil design and a dark-ink patch."""
    def to_px(xm: float, ym: float) -> tuple[int, int]:
        return int(round((xm + half_w_m) * px_per_m)), int(round((ym + half_h_m) * px_per_m))

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    side_px = int(round(0.012 * px_per_m))
    violet = (178, 48, 170)
    light = (195, 210, 232)
    for tag_id, cx_m, cy_m in ((401, -0.015, -0.008), (402, 0.015, -0.008)):
        marker = cv2.aruco.generateImageMarker(aruco_dict, tag_id, side_px)
        tx, ty = to_px(cx_m, cy_m)
        pad = 22
        x0, y0 = tx - side_px // 2, ty - side_px // 2
        canvas[y0 - pad: y0 + side_px + pad, x0 - pad: x0 + side_px + pad] = light
        patch = canvas[y0: y0 + side_px, x0: x0 + side_px]
        patch[marker < 128] = violet
        patch[marker >= 128] = light

    # Violet stencil design (distinct from tags, inside print_mask).
    for k in range(8):
        ang = k * math.pi / 4.0
        p0 = to_px(-0.022 + 0.006 * k, 0.012 + 0.004 * math.sin(ang))
        p1 = to_px(-0.018 + 0.006 * k, 0.024 + 0.004 * math.cos(ang))
        cv2.line(canvas, p0, p1, violet, 4, cv2.LINE_AA)
        cv2.circle(canvas, p0, 8, violet, 3, cv2.LINE_AA)
    cv2.ellipse(canvas, to_px(0.0, 0.018), (180, 55), 0, 0, 360, violet, 4, cv2.LINE_AA)

    # Small dark non-violet ink patch 55 mm from origin (inside ink_mask).
    ix, iy = to_px(0.055, 0.004)
    dark = (22, 22, 22)
    for k in range(6):
        ang = k * math.pi / 3.0
        q0 = (ix + int(65 * math.cos(ang)), iy + int(65 * math.sin(ang)))
        q1 = (ix - int(65 * math.cos(ang)), iy - int(65 * math.sin(ang)))
        cv2.line(canvas, q0, q1, dark, 5, cv2.LINE_AA)
    cv2.circle(canvas, (ix, iy), 48, dark, 5, cv2.LINE_AA)
    cv2.rectangle(canvas, (ix - 30, iy - 30), (ix + 30, iy + 30), dark, 4)


def _render_plane_view(cv2, canvas: np.ndarray, cam_from_plane: np.ndarray, px_per_m: float, half_w_m: float, half_h_m: float):
    """Project a planar canvas at cam_from_plane into a 1280x720 RGB + Z16 depth pair."""
    u, v = np.meshgrid(np.arange(IMG_W, dtype=np.float64), np.arange(IMG_H, dtype=np.float64))
    rays = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u)], axis=-1)
    pfc = np.linalg.inv(cam_from_plane)
    origin_p = pfc[:3, 3]
    dirs_p = rays @ pfc[:3, :3].T
    lam = -origin_p[2] / dirs_p[..., 2]
    px = origin_p[0] + lam * dirs_p[..., 0]
    py = origin_p[1] + lam * dirs_p[..., 1]
    inside = (lam > 0.05) & (np.abs(px) < half_w_m - 1e-3) & (np.abs(py) < half_h_m - 1e-3)
    map_x = ((px + half_w_m) * px_per_m).astype(np.float32)
    map_y = ((py + half_h_m) * px_per_m).astype(np.float32)
    bgr = cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR, borderValue=(35, 35, 35))
    bgr[~inside] = (35, 35, 35)
    depth_raw = np.zeros((IMG_H, IMG_W), dtype=np.uint16)
    depth_raw[inside] = np.round(lam[inside] / DEPTH_UNIT_M).astype(np.uint16)
    return bgr, depth_raw


# Plane coordinates (metres). Each patch carries its own texture and marking.
# The ink moves down and the print moves right while the surrounding skin stays put.
PATCH_MOTIONS = {
    "print": ((-0.026, 0.004, 0.030, 0.034), (0.004, 0.0)),
    "ink": ((0.044, -0.007, 0.066, 0.015), (0.0, 0.003)),
}


def _shift_patches(marked, bare, px_per_m, half_w, half_h):
    shifted = marked.copy()
    for (left, top, right, bottom), (dx, dy) in PATCH_MOTIONS.values():
        x0, x1 = (round((x + half_w) * px_per_m) for x in (left, right))
        y0, y1 = (round((y + half_h) * px_per_m) for y in (top, bottom))
        u, v = round(dx * px_per_m), round(dy * px_per_m)
        shifted[y0:y1, x0:x1] = bare[y0:y1, x0:x1]
        shifted[y0+v:y1+v, x0+u:x1+u] = marked[y0:y1, x0:x1]
    return shifted


def _write_synthetic_run(cv2, run_dir: Path, *, use_run_jsonl: bool = False, shift_patches=False):
    """Render a 2-frame synthetic run copy with exact known rigid motion M_true."""
    px_per_m = 10_000.0
    half_w_m, half_h_m = 0.11, 0.065
    canvas = _paint_skin_texture(cv2, int(round(2 * half_w_m * px_per_m)), int(round(2 * half_h_m * px_per_m)))
    bare = canvas.copy()
    _paint_stencil_and_ink(cv2, canvas, px_per_m, half_w_m, half_h_m)

    rot_true = _euler_xyz(SYNTH_EULER_DEG)
    m_true = _se3(rot_true, SYNTH_T_TRUE)
    cfp_a = _se3(np.eye(3), np.array([0.0, 0.0, 0.16], dtype=np.float64))
    cfp_b = m_true @ cfp_a
    meta = _synthetic_meta()

    (run_dir / "track").mkdir(parents=True, exist_ok=True)
    second = _shift_patches(canvas, bare, px_per_m, half_w_m, half_h_m) if shift_patches else canvas
    for stem, cfp, texture in (("s0001-hover", cfp_a, canvas), ("s0002-hover", cfp_b, second)):
        bgr, depth = _render_plane_view(cv2, texture, cfp, px_per_m, half_w_m, half_h_m)
        cv2.imwrite(str(run_dir / "track" / f"{stem}.png"), bgr)
        np.savez_compressed(run_dir / "track" / f"{stem}.npz", depth_raw=depth, meta=json.dumps(meta))

    (run_dir / "meta.json").write_text(json.dumps({"tracking_context": dataclasses.asdict(
        Context("human_skin", "forearm", "hover")
    )}))
    track_rows = [
        {
            "op": "s0001-hover", "accepted": True, "moving": False, "ids": [401, 402, 403, 404],
            "cam_from_print": cfp_a.tolist(), "tcp_page_m": [0.0, 0.0], "fit_s": 0.4,
        },
        {
            "op": "s0002-hover", "accepted": True, "moving": False, "ids": [401, 402, 403, 404],
            "cam_from_print": cfp_b.tolist(), "tcp_page_m": [0.0, 0.0], "fit_s": 0.5,
        },
    ]
    (run_dir / "track.jsonl").write_text("\n".join(json.dumps(r) for r in track_rows) + "\n")
    if use_run_jsonl:
        ev_rows = [
            {"t": "2026-11-24T17:00:10.400Z", "kind": "ros_event", "event": "page", "text": "track s0001-hover: ok"},
            {"t": "2026-11-24T17:00:25.500Z", "kind": "ros_event", "event": "page", "text": "track s0002-hover: ok"},
        ]
        (run_dir / "run.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    else:
        ev_rows = [
            {"kind": "page", "stamp": 1000.4, "text": "track s0001-hover: tip on print (0, 0) mm"},
            {"kind": "page", "stamp": 1015.5, "text": "track s0002-hover: tip on print (0, 0) mm"},
        ]
        (run_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    return m_true, cfp_a, cfp_b


def _projected_dense_matcher(m_true: np.ndarray, noise_px: float = 0.0):
    """Exact projective dense correspondences for pipeline testing when torch is absent."""
    rng = np.random.default_rng(99)

    def _match(fa: replay.Frame, fb: replay.Frame) -> tuple[np.ndarray, np.ndarray]:
        # Generate correspondences from the independently prescribed patch motions.
        # Which of them to use is the production masks' job.
        ys, xs = np.nonzero(np.isfinite(fa.cloud[::8, ::8, 2]))
        ys, xs = ys * 8, xs * 8
        pts_a = fa.cloud[ys, xs].copy()
        for (left, top, right, bottom), delta in PATCH_MOTIONS.values():
            x, y = pts_a[:, 0], pts_a[:, 1]
            inside = (x >= left) & (x < right) & (y >= top) & (y < bottom)
            pts_a[inside, :2] += delta
        pts_b = pts_a @ m_true[:3, :3].T + m_true[:3, 3]
        ub = FX * pts_b[:, 0] / pts_b[:, 2] + CX
        vb = FY * pts_b[:, 1] / pts_b[:, 2] + CY
        pa = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        pb = np.column_stack([ub, vb])
        if noise_px > 0.0:
            pb = pb + rng.normal(0.0, noise_px, size=pb.shape)
        return pa, pb

    return _match


# --- pure numpy / stdlib tests (run in light, offline, and export-python) -------------


def test_kabsch_and_ransac_recover_rigid_motion_with_outliers():
    rng = np.random.default_rng(7)
    pts_a = rng.uniform(-0.05, 0.05, size=(60, 3))
    pts_a[:, 2] += 0.16
    rot_true = _euler_xyz(SYNTH_EULER_DEG)
    pts_b = pts_a @ rot_true.T + SYNTH_T_TRUE
    pts_b[:15] += rng.uniform(0.02, 0.05, size=(15, 3))  # 25% gross outliers
    fit, inl = replay.ransac_rigid(pts_a, pts_b, 0.001, rng)
    assert fit is not None
    assert int(inl.sum()) == 45
    rot_hat, t_hat = fit
    assert np.linalg.det(rot_hat) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(rot_hat, rot_true, atol=1e-6)
    assert np.allclose(t_hat, SYNTH_T_TRUE, atol=1e-6)
    # Fewer than 4 points refuses a fit.
    none_fit, none_inl = replay.ransac_rigid(pts_a[:3], pts_b[:3], 0.001, rng)
    assert none_fit is None and not none_inl.any()


def test_stop_timestamps_from_events_and_run_jsonl_and_missing_refusal(tmp_path):
    run_a = tmp_path / "run-events"
    run_a.mkdir()
    track_rows = [
        {"op": "s0001-hover", "accepted": True, "moving": False, "cam_from_print": np.eye(4).tolist(),
         "tcp_page_m": [0.0, 0.0], "ids": [1, 2, 3, 4], "fit_s": 0.4},
        {"op": "s0001-hover", "accepted": True, "moving": False, "cam_from_print": np.eye(4).tolist(),
         "tcp_page_m": [0.001, 0.0], "ids": [1, 2, 3, 4], "fit_s": 0.6},
        {"op": "s0002", "accepted": True, "moving": False, "cam_from_print": np.eye(4).tolist(),
         "tcp_page_m": [0.002, 0.0], "ids": [1, 2, 3, 4], "fit_s": 0.2},
    ]
    (run_a / "track.jsonl").write_text("\n".join(json.dumps(r) for r in track_rows) + "\n")
    events = [
        {"kind": "page", "stamp": 100.4, "text": "track s0001-hover: first attempt"},
        {"kind": "page", "stamp": 105.0, "text": "track s0001: 12 readings while it drew"},
        {"kind": "page", "stamp": 110.6, "text": "track s0001-hover: retry"},
        {"kind": "page", "stamp": 120.2, "text": "track s0002: ok"},
    ]
    (run_a / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    fits_a = replay.logged_fits(run_a, track_rows, {})
    assert fits_a["s0001-hover"].t == pytest.approx(110.0)
    assert fits_a["s0002"].t == pytest.approx(120.0)

    damaged = [*track_rows[:-1], {**track_rows[-1], "fit_s": "unreadable"}]
    reasons = {}
    assert set(replay.logged_fits(run_a, damaged, reasons)) == {"s0001-hover"}
    assert reasons == {"s0002": "invalid_fit_data"}

    # run.jsonl fallback when events.jsonl is absent (raw ros-draw directory).
    run_b = tmp_path / "run-log"
    run_b.mkdir()
    (run_b / "track.jsonl").write_text((run_a / "track.jsonl").read_text())
    run_log = [
        {"t": "2026-11-24T17:00:00.400Z", "kind": "ros_event", "event": "page", "text": "track s0001-hover: first"},
        {"t": "2026-11-24T17:00:10.600Z", "kind": "ros_event", "event": "page", "text": "track s0001-hover: retry"},
        {"t": "2026-11-24T17:00:20.200Z", "kind": "ros_event", "event": "page", "text": "track s0002: ok"},
    ]
    (run_b / "run.jsonl").write_text("\n".join(json.dumps(e) for e in run_log) + "\n")
    fits_b = replay.logged_fits(run_b, track_rows, {})
    assert fits_b["s0002"].t - fits_b["s0001-hover"].t == pytest.approx(10.0)

    # A simulator batch draw stamps its events with epoch seconds, not an ISO string.
    for row, stamp in zip(run_log, (100.4, 110.6, 120.2), strict=True):
        row.update(t=stamp, t_clock=stamp - 100.0)
    (run_b / "run.jsonl").write_text("\n".join(json.dumps(e) for e in run_log) + "\n")
    fits_sim = replay.logged_fits(run_b, track_rows, {})
    assert (fits_sim["s0001-hover"].t, fits_sim["s0002"].t) == pytest.approx((110.0, 120.0))
    # Its clock can start at zero: an event at 0.0 has a time, and only one with none is left out.
    run_log[0].update(t=0.0)
    run_log.append({"kind": "ros_event", "event": "page", "text": "track s0002: untimed"})
    (run_b / "run.jsonl").write_text("\n".join(json.dumps(e) for e in run_log) + "\n")
    assert [e["stamp"] for e in replay.load_page_events(run_b)] == [0.0, 110.6, 120.2]
    assert replay.stop_timestamps(track_rows, replay.load_page_events(run_b)) == {0: 0.0, 1: 110.6, 2: 120.2}

    # Missing both events.jsonl and run.jsonl refuses rather than falling back to mtime.
    run_c = tmp_path / "run-missing"
    run_c.mkdir()
    (run_c / "track.jsonl").write_text((run_a / "track.jsonl").read_text())
    with pytest.raises(FileNotFoundError, match=r"events\.jsonl.*run\.jsonl"):
        replay.logged_fits(run_c, track_rows, {})


def test_reading_rows_emit_only_catalogued_replay_trackers_and_round_trip(tmp_path):
    trackers = catalogue.load()
    ctx = Context("human_skin", "forearm", "hover")
    rot = _euler_xyz(SYNTH_EULER_DEG)
    result = replay.PairResult(
        camera="wrist_1",
        run="demo-run",
        a="s0001-hover",
        b="s0002-hover",
        t0=1000.0,
        t1=1015.0,
        at={
            "stack": np.array([0.01, 0.0, 0.16]),
            "tags1": np.array([0.01, 0.0, 0.16]),
            "print": np.array([0.01, 0.0, 0.16]),
            "skin": np.array([0.01, 0.0, 0.16]),
            "ink": None,  # unsolved
            "sift": np.array([0.01, 0.0, 0.16]),
        },
        fits={
            "print": (rot, SYNTH_T_TRUE),
            "skin": (rot, SYNTH_T_TRUE),
            "ink": None,  # unsolved must not emit a reading row
            "sift": (rot, SYNTH_T_TRUE),
        },
        counts={"skin": 420, "ink": 2, "sift": 14, "print": 40},
        reach_mm={"skin": 25.4},
        skin_contains_pen=True,
        skin_strain=0.005,
    )
    rows = replay.reading_rows_for_pair(result, ctx, trackers)
    assert [r["tracker"] for r in rows] == ["skin_dense", "skin_sift"]
    assert all(r["value"]["frame"] == "wrist_1" for r in rows)
    assert all(r["t"] == 1015.0 and r["value"]["t0"] == 1000.0 and r["value"]["t1"] == 1015.0 for r in rows)
    assert rows[0]["sigma_m"] == pytest.approx(0.0002)
    assert rows[1]["sigma_m"] is None
    outside = dataclasses.replace(result, skin_contains_pen=False)
    assert replay.reading_rows_for_pair(outside, ctx, trackers)[0]["sigma_m"] is None
    strained = dataclasses.replace(result, skin_strain=0.05)
    assert replay.reading_rows_for_pair(strained, ctx, trackers)[0]["sigma_m"] is None
    unmeasured_strain = dataclasses.replace(result, skin_strain=None)
    assert replay.reading_rows_for_pair(unmeasured_strain, ctx, trackers)[0]["sigma_m"] is None
    assert rows[0]["sigma_m"] is not None
    assert replay.reading_rows_for_pair(result, ctx, trackers, hide_print=True)[0]["sigma_m"] is None
    four = dataclasses.replace(result, fits=dict.fromkeys(("skin", "sift", "ink"), (rot, SYNTH_T_TRUE)),
                               counts=dict.fromkeys(("skin", "sift", "ink"), 4))
    four_rows = replay.reading_rows_for_pair(four, ctx, trackers)
    assert len(four_rows) == 3 and all(r["count"] == 4 and r["sigma_m"] is None for r in four_rows)
    # Low match count below min_count (300) drops sigma_m to None honestly.
    low_count = dataclasses.replace(result, counts={**result.counts, "skin": 120})
    assert replay.reading_rows_for_pair(low_count, ctx, trackers)[0]["sigma_m"] is None

    # Every row validates on write and read against the unmodified catalogue.
    out = tmp_path / "readings.jsonl"
    with out.open("w") as stream:
        for row in rows:
            track_reading.write_reading(stream, row, trackers)
    loaded = list(track_reading.read_readings(out.read_text().splitlines(keepends=True), trackers))
    assert len(loaded) == 2
    assert {r["tracker"] for r in loaded} == {"skin_dense", "skin_sift"}

    # Unsolved fits, frame names, reach_mm and skin_strain stay in scoreboard_row, never on reading rows.
    sb = replay.scoreboard_row(result)
    assert sb["a"] == "s0001-hover" and sb["b"] == "s0002-hover"
    assert sb["ink"] is None and sb["skin_reach_mm"] == pytest.approx(25.4)
    assert sb["skin_strain"] == pytest.approx(0.005)
    for row in loaded:
        assert not ({"a", "b", "skin_reach_mm", "ink_reach_mm", "skin_strain"} & set(row))


def test_scoreboard_tri_variance_recovers_known_per_axis_sigmas():
    rng = np.random.default_rng(123)
    sigmas = {"stack": 0.36e-3, "print": 0.08e-3, "skin": 0.20e-3, "sift": 0.39e-3, "tags1": 0.38e-3, "ink": 0.60e-3}
    n = 4000
    truth = np.zeros((n, 3))
    rows = []
    draws = {k: truth + rng.normal(0.0, s, size=(n, 3)) for k, s in sigmas.items()}
    for i in range(n):
        rows.append({
            "run": "sim", "a": f"f{i}", "b": f"f{i + 1}", "t0": float(i), "t1": float(i + 1),
            "skin_count": 700 if i % 2 == 0 else 450,
            **{k: draws[k][i].tolist() for k in sigmas},
        })
    summary = replay.summarize_scoreboard(rows)
    own = summary["own_sigma_mm"]["stack,print,skin"]
    assert own["stack"]["sigma_mm"] == pytest.approx(0.36, abs=0.03)
    assert own["skin"]["sigma_mm"] == pytest.approx(0.20, abs=0.03)
    assert own["print"]["sigma_mm"] == pytest.approx(0.08, abs=0.04)
    text = replay.format_scoreboard(summary)
    assert "pairs 4000" in text and "stack,print,skin" not in text and "stack " in text


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lift_matches_preserves_scalar_points_and_indices(dtype):
    # X encodes the patch ID, so even identical depths expose dropped or reordered matches.
    rng = np.random.default_rng(7)
    n = 26
    a = np.full((5, n * 6, 3), np.nan, dtype=dtype)
    for count in range(n):
        values = rng.uniform(-1, 1, (count, 3))
        values[:, 0] = count
        y, x = np.divmod(np.arange(count), 5)
        a[y, count * 6 + x] = values
    b = a[::-1, ::-1].copy()
    a[0, 12 * 6, 1] = np.nan  # finite Z plus a NaN lateral coordinate poisons its median
    b[-1, -(13 * 6 + 1), 2] = np.inf  # infinite Z removes just this sample
    pa = np.column_stack((np.arange(n) * 6 + 2.5, np.full(n, 2.5)))
    pb = np.column_stack((b.shape[1] - 3 - np.arange(n) * 6, np.full(n, 2)))
    mask_a = np.zeros(a.shape[:2], dtype=bool)
    mask_b = np.zeros(b.shape[:2], dtype=bool)
    mask_a[2, 2::6] = True
    mask_b[2, 3::6] = True
    mask_a[2, 9 * 6 + 2] = False
    mask_b[2, b.shape[1] - 3 - 11 * 6] = False

    # Half-pixel ties, corners, just outside either frame and a repeated match.
    corners = [[-0.5, -0.5], [a.shape[1] - 1, 4], [-0.51, 0], [a.shape[1], 4]]
    mask_a[0, 0] = mask_a[-1, -1] = True
    mask_b[0, 0] = mask_b[-1, -1] = True
    pa = np.vstack([pa, corners, corners[:2], pa[6]])
    pb = np.vstack([pb, pb[[6, 7, 8, 10]], corners[2:], pb[6]])
    order = rng.permutation(len(pa))
    pa, pb = pa[order], pb[order]

    expected_a, expected_b, indices = [], [], []
    for i, (qa, qb) in enumerate(zip(pa, pb, strict=True)):
        for q, mask in ((qa, mask_a), (qb, mask_b)):
            x, y = (round(float(v)) for v in q)
            if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
                break
        else:
            p = replay.patch_point(a, qa)
            q = replay.patch_point(b, qb)
            if np.isfinite([p, q]).all():
                expected_a.append(p)
                expected_b.append(q)
                indices.append(i)

    xa, xb = replay.lift_matches(SimpleNamespace(cloud=a), SimpleNamespace(cloud=b), pa, pb, mask_a, mask_b)
    for actual, expected in ((xa, expected_a), (xb, expected_b)):
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual.view(np.uint64), np.array(expected, dtype=np.float64).view(np.uint64))
    # Row identities from both frames, including the duplicate and the clipped bottom-right patch.
    ids = list(range(5, 9)) + [10] + list(range(13, 26)) + [27, 32]
    assert indices == np.flatnonzero(np.isin(order, ids)).tolist()


def test_lift_matches_empty_and_mismatched_endpoints():
    frame = SimpleNamespace(cloud=np.zeros((1, 1, 3)))
    mask = np.ones((1, 1), dtype=bool)
    for points in (np.empty((0, 2)), [[0, 0]]):
        a, b = replay.lift_matches(frame, frame, points, points, mask, mask)
        assert a.shape == b.shape == (0, 3)
        assert a.dtype == b.dtype == np.float64
    with pytest.raises(ValueError, match="counts differ"):
        replay.lift_matches(frame, frame, [[0, 0]], [], mask, mask)


@pytest.mark.parametrize(("device", "fp16"), [("cpu", False), ("cpu", True),
                                              ("cuda", False), ("cuda", True), ("cuda:1", True)])
def test_loftr_autocast_scope(monkeypatch, tmp_path, device, fp16):
    torch, kornia = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "kornia", kornia)
    monkeypatch.setitem(sys.modules, "kornia.feature", kornia.feature)
    torch.device.return_value.type = device.split(":")[0]
    torch.inference_mode.side_effect = nullcontext
    checkpoint = MagicMock(return_value=b"")
    monkeypatch.setattr(replay, "_checkpoint_bytes", checkpoint)
    options = {"fp16": True} if fp16 else {}
    if device == "cpu" and fp16:
        with pytest.raises(ValueError, match="requires a CUDA device"):
            replay.LoFTRMatcher(device=device, cache_dir=tmp_path, **options)
        checkpoint.assert_not_called()
        return
    matcher = replay.LoFTRMatcher(device=device, cache_dir=tmp_path, **options)
    active = False

    @contextmanager
    def autocast(*args, **kwargs):
        nonlocal active
        active = True
        yield
        active = False

    def forward(inputs):
        assert active == fp16
        return {"keypoints0": inputs["image0"], "keypoints1": inputs["image1"]}

    torch.autocast.side_effect = autocast
    kornia.feature.LoFTR.return_value.side_effect = forward
    matcher(SimpleNamespace(_tensor=MagicMock()), SimpleNamespace(_tensor=MagicMock()))
    assert not active
    if fp16:
        torch.autocast.assert_called_once_with("cuda", dtype=torch.float16)
    else:
        torch.autocast.assert_not_called()


def test_loftr_error_message_and_cli_dry_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "kornia", None)
    monkeypatch.setitem(sys.modules, "kornia.feature", None)
    with pytest.raises(RuntimeError, match=r"requirements-track-replay\.txt"):
        replay.LoFTRMatcher()

    base = [sys.executable, str(REPO / "scripts/lib/tatbot_cli"), "--json", "--dry-run",
            "track", "replay", "/tmp/run-a", "--out", "/tmp/out"]
    default_plan = json.loads(subprocess.check_output(base, text=True))
    no_dense_plan = json.loads(subprocess.check_output([*base, "--no-dense"], text=True))
    assert any("track_replay.py" in a for a in default_plan["argv"])
    assert any("requirements-track-replay.txt" in a for a in default_plan["argv"]) or any(
        "tatbot-track-replay" in a for a in default_plan["argv"]
    )
    explicit = json.loads(subprocess.check_output([*base, "--python", sys.executable], text=True))
    assert explicit["requirements"]["network"]
    assert "--fp16" not in explicit["argv"]
    plan = json.loads(subprocess.check_output([*base, "--device", "cuda", "--fp16"], text=True))
    assert replay.build_parser().parse_args(plan["argv"][plan["argv"].index("/tmp/run-a"):]).fp16
    offline = json.loads(subprocess.check_output([*base, "--python", sys.executable, "--no-dense"], text=True))
    assert not offline["requirements"]["network"]
    refusal = subprocess.run([*base, "--out", str(REPO)], capture_output=True, text=True)
    assert refusal.returncode and "outside the checkout" in refusal.stderr + refusal.stdout
    assert "--no-dense" in no_dense_plan["argv"]
    assert not any("torch" in a or "kornia" in a for a in no_dense_plan["argv"])


# --- synthetic textured pair tests (OpenCV required; runs in offline & export-python) -


def _assert_serialized_at_pen(rows, pair, m_true, cfp_a, *, shift_patches=False):
    pen = cfp_a[:, 3]
    for row in rows:
        method = {"skin_dense": "skin", "tattoo_ink_dense": "ink", "skin_sift": "sift"}[row["tracker"]]
        at_source = pen.copy()
        if shift_patches and method == "ink":
            at_source[:2] += PATCH_MOTIONS["ink"][1]
        truth = (m_true @ at_source)[:3]
        prediction = (np.array(row["value"]["matrix"]) @ pen)[:3]
        error = np.abs(prediction - truth)
        sigma = row["sigma_m"]
        if method == "skin":
            assert sigma == pytest.approx(0.0002)
            assert np.all(error <= sigma), (method, error, sigma)
        else:
            # The catalogue's benchmark at the pen is a fixture bound only.
            assert sigma is None
            assert np.all(error <= {"sift": 0.0004, "ink": 0.0006}[method]), (method, error)
        assert row["count"] == pair[f"{method}_count"]
        assert row["mode"] == "shadow" and row["ran"] == "post_run"
        assert row["context"] == dataclasses.asdict(Context("human_skin", "forearm", "hover"))


def test_synthetic_pair_classical_and_dense_pipeline_without_torch(tmp_path):
    cv2 = pytest.importorskip("cv2")
    run_dir = tmp_path / "synth-run"
    out_dir = tmp_path / "out"
    m_true, cfp_a, _ = _write_synthetic_run(cv2, run_dir, use_run_jsonl=True, shift_patches=True)

    payload = replay.replay_runs(
        [run_dir],
        out_dir,
        context=Context("human_skin", "forearm", "hover"),
        dense_matcher=_projected_dense_matcher(m_true, noise_px=0.15),
        seed=0,
    )
    assert payload["summary"]["pairs"] == 1
    pair = payload["pairs"][0]
    p_true = (m_true @ cfp_a[:, 3])[:3]
    print_true = p_true + m_true[:3, :2] @ PATCH_MOTIONS["print"][1]
    ink_true = p_true + m_true[:3, :2] @ PATCH_MOTIONS["ink"][1]
    # Every classical tracker and baseline recovers the known rigid motion within its stated sigma.
    assert np.max(np.abs(np.array(pair["tags1"]) - p_true)) * 1000.0 <= 0.38
    assert np.max(np.abs(np.array(pair["print"]) - print_true)) * 1000.0 <= 0.10
    assert pair["sift_count"] >= 4
    assert np.max(np.abs(np.array(pair["sift"]) - p_true)) * 1000.0 <= 0.40
    # Dense pipeline (skin_dense and tattoo_ink_dense) solves cleanly and writes valid reading rows.
    assert pair["skin_count"] >= 300
    assert np.max(np.abs(np.array(pair["skin"]) - p_true)) * 1000.0 <= 0.20
    assert pair["ink_count"] >= 4
    assert np.max(np.abs(np.array(pair["ink"]) - ink_true)) * 1000.0 <= 0.60

    trackers = catalogue.load()
    rows = list(track_reading.read_readings((out_dir / "readings.jsonl").read_text().splitlines(keepends=True), trackers))
    assert {r["tracker"] for r in rows} == {"skin_dense", "tattoo_ink_dense", "skin_sift"}
    assert all(r["value"]["frame"] == "wrist_1" and r["value"]["t0"] < r["value"]["t1"] for r in rows)
    assert all(r["t"] == r["value"]["t1"] for r in rows)
    _assert_serialized_at_pen(rows, pair, m_true, cfp_a, shift_patches=True)

    # --no-dense path also works end-to-end with zero torch/kornia involvement.
    out_nodense = tmp_path / "out-nodense"
    nodense = replay.replay_runs([run_dir], out_nodense, use_dense=False, seed=0)
    assert nodense["dense_enabled"] is False
    nodense_rows = list(
        track_reading.read_readings((out_nodense / "readings.jsonl").read_text().splitlines(keepends=True), trackers)
    )
    assert [r["tracker"] for r in nodense_rows] == ["skin_sift"]


@pytest.mark.skipif(
    not replay.dense_available() or not os.environ.get("TATBOT_LOFTR_TEST_CACHE"),
    reason="real LoFTR replay requires torch, kornia and TATBOT_LOFTR_TEST_CACHE",
)
def test_synthetic_pair_real_loftr_recovers_motion_within_catalogue_sigma(tmp_path, monkeypatch):
    import torch

    def no_download(*args, **kwargs):
        pytest.fail("real LoFTR test requires a preloaded local checkpoint")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_download)
    cache = Path(os.environ["TATBOT_LOFTR_TEST_CACHE"])
    cv2 = pytest.importorskip("cv2")
    run_dir = tmp_path / "synth-loftr"
    out_dir = tmp_path / "out-loftr"
    m_true, cfp_a, _ = _write_synthetic_run(cv2, run_dir)

    payload = replay.replay_runs(
        [run_dir],
        out_dir,
        context=Context("human_skin", "forearm", "hover"),
        use_dense=True,
        cache_dir=cache,
        seed=0,
    )
    assert payload["summary"]["pairs"] == 1
    pair = payload["pairs"][0]
    p_true = np.array(pair["stack"], dtype=np.float64)

    # skin_dense: 0.20 mm per axis, >= 300 agreeing matches.
    assert pair["skin_count"] >= 300
    assert np.max(np.abs(np.array(pair["skin"]) - p_true)) * 1000.0 <= 0.20

    # tattoo_ink_dense: 0.60 mm per axis at the pen (55 mm away) and 0.09 mm per axis at the ink.
    assert pair["ink_count"] >= 4
    assert np.max(np.abs(np.array(pair["ink"]) - p_true)) * 1000.0 <= 0.60

    trackers = catalogue.load()
    rows = list(track_reading.read_readings((out_dir / "readings.jsonl").read_text().splitlines(keepends=True), trackers))
    _assert_serialized_at_pen(rows, pair, m_true, cfp_a)
    by_tracker = {r["tracker"]: r for r in rows}
    assert set(by_tracker) == {"skin_dense", "tattoo_ink_dense", "skin_sift"}
    assert by_tracker["skin_dense"]["sigma_m"] == pytest.approx(0.0002)
    ink_mat = np.asarray(by_tracker["tattoo_ink_dense"]["value"]["matrix"], dtype=np.float64)
    ink_centre_a = (cfp_a @ np.array([0.055, 0.004, 0.0, 1.0]))[:3]
    ink_pred_b = (ink_mat @ np.array([*ink_centre_a, 1.0]))[:3]
    ink_true_b = (m_true @ np.array([*ink_centre_a, 1.0]))[:3]
    assert np.max(np.abs(ink_pred_b - ink_true_b)) * 1000.0 <= 0.09


def test_rejected_or_unmatched_retry_cannot_lend_its_predecessor_to_a_frame(tmp_path):
    rows = [{"op": "a", "accepted": ok, "cam_from_print": np.eye(4).tolist(), "fit_s": 0.25,
             "tcp_page_m": [0, 0]} for ok in (True, False)]
    events = [{"kind": "page", "text": "track a: retry", "stamp": t} for t in (11, 21)]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(map(json.dumps, events)))
    reasons = {}
    assert not replay.logged_fits(tmp_path, rows, reasons)
    assert reasons == {"a": "rejected_final_capture"}
    rows[-1]["accepted"] = True
    path.write_text(json.dumps(events[-1]))
    assert not replay.logged_fits(tmp_path, rows, reasons)
    assert reasons == {"a": "unmatched_stop_event"}


def test_cameras_and_unusable_stems(tmp_path):
    cv2 = pytest.importorskip("cv2")
    directory = tmp_path / "run"
    _write_synthetic_run(cv2, directory)
    source, target = "s0002-hover", "s0002-hover-wrist_2"
    for file in ("track.jsonl", "events.jsonl"):
        path = directory / file
        path.write_text(path.read_text().replace(source, target))
    track = directory / "track"
    for ext in (".png", ".npz"):
        (track / (source + ext)).rename(track / (target + ext))
    with pytest.raises(replay.CameraError, match="suffix"):
        replay.load_run_frames(directory)
    path = track / (target + ".npz")
    with np.load(path) as archive:
        depth, meta = archive["depth_raw"], json.loads(str(archive["meta"]))
    meta["serial"] = "unknown"
    np.savez(path, depth_raw=depth, meta=json.dumps(meta))
    with pytest.raises(replay.CameraError, match="unknown"):
        replay.load_run_frames(directory)
    meta["serial"] = next(c["serial"] for c in wrist_cameras.registry(REPO) if c["role"] == "wrist_2")
    np.savez(path, depth_raw=depth, meta=json.dumps(meta))
    (track / "unmatched.png").touch()
    groups, _, drops = replay.load_run_frames(directory)
    assert {k: len(v) for k, v in groups.items()} == {"wrist_1": 1, "wrist_2": 1}
    assert drops == {"no_stopped_capture": 1}
    payload = replay.replay_runs([directory], tmp_path / "out", use_dense=False)
    assert payload["pairs"] == []
    assert payload["dropped_frames"] == {"run": {"no_stopped_capture": 1}}
    # Let the primary itself be wrist_2. Both rows now describe one camera,
    # including the unqualified stem.
    primary = track / "s0001-hover.npz"
    with np.load(primary) as archive:
        primary_depth = archive["depth_raw"]
    np.savez(primary, depth_raw=primary_depth, meta=json.dumps(meta))
    out = tmp_path / "same-camera"
    replay.replay_runs([directory], out, use_dense=False)
    row = json.loads((out / "readings.jsonl").read_text())
    assert row["value"]["frame"] == "wrist_2"


def spoil_member(path: Path, member: str = "meta.npy") -> None:
    """Damage one compressed member of a depth file in place and leave its directory readable: the file still
    opens as a zip, and the member fails to inflate (a reserved DEFLATE block type)."""
    import struct
    import zipfile

    with zipfile.ZipFile(path) as archive:
        header = archive.getinfo(member).header_offset
    raw = bytearray(path.read_bytes())
    name, extra = struct.unpack_from("<HH", raw, header + 26)
    raw[header + 30 + name + extra] = 0x07
    path.write_bytes(raw)


def test_a_capture_that_does_not_inflate_or_whose_metadata_is_no_object_is_counted_and_left_out(tmp_path):
    """A depth file whose member failed to inflate, and one whose metadata was a JSON list, each ended the replay
    in a traceback (zlib.error is no OSError; a list has no serial to ask for)."""
    import zlib

    cv2 = pytest.importorskip("cv2")
    directory = tmp_path / "run"
    _write_synthetic_run(cv2, directory)
    listed, spoiled = (directory / "track" / f"{stem}.npz" for stem in ("s0001-hover", "s0002-hover"))
    with np.load(listed) as archive:
        depth, meta = archive["depth_raw"], json.loads(str(archive["meta"]))
    np.savez_compressed(listed, depth_raw=depth, meta=json.dumps([meta]))
    spoil_member(spoiled)
    with np.load(spoiled) as archive, pytest.raises(zlib.error):
        archive["meta"]
    groups, fits, drops = replay.load_run_frames(directory)
    assert not groups and len(fits) == 2 and drops == {"invalid_capture_data": 2}
    with np.load(listed) as archive, pytest.raises(ValueError, match="not a JSON object"):
        replay.capture_meta(archive)
    with pytest.raises(ValueError, match=r"no usable frame \(dropped: \{'invalid_capture_data': 2\}\)"):
        replay.replay_runs([directory], tmp_path / "none", use_dense=False)
    spoil_member(listed, "depth_raw.npy")   # the depth itself: read after the metadata, counted the same
    np.savez_compressed(spoiled, depth_raw=depth, meta=json.dumps(meta))
    groups, _, drops = replay.load_run_frames(directory)
    assert list(groups) == ["wrist_1"] and len(groups["wrist_1"]) == 1 and drops == {"invalid_capture_data": 1}
    payload = replay.replay_runs([directory], tmp_path / "out", use_dense=False)
    assert payload["pairs"] == [] and payload["dropped_frames"] == {"run": {"invalid_capture_data": 1}}
    # A damaged header flag reads as an encrypted member, a damaged .npy header as no Python literal: neither is
    # an OSError or a bad zip file, and each is counted the same.
    np.savez_compressed(listed, depth_raw=depth, meta=json.dumps(meta))
    raw = bytearray(listed.read_bytes())
    entry = raw.find(b"PK\x01\x02")
    while entry >= 0:
        raw[entry + 8] |= 0x01
        entry = raw.find(b"PK\x01\x02", entry + 4)
    listed.write_bytes(raw)
    with np.load(listed) as archive, pytest.raises(RuntimeError, match="encrypted"):
        archive["meta"]
    assert replay.load_run_frames(directory)[2] == {"invalid_capture_data": 1}
    np.savez(listed, depth_raw=depth, meta=json.dumps(meta))
    listed.write_bytes(listed.read_bytes().replace(b"{'descr'", b"{\x00descr'"))
    with np.load(listed) as archive, pytest.raises(replay.CAPTURE_ERRORS):
        archive["meta"]
    assert replay.load_run_frames(directory)[2] == {"invalid_capture_data": 1}


def test_a_captures_archive_and_optics_are_refused_where_each_is_read(tmp_path):
    """What a damaged capture can raise is caught at the two places a capture is parsed, and named as that."""
    path, meta, depth = tmp_path / "capture.npz", _synthetic_meta(), np.ones((IMG_H, IMG_W), np.uint16)
    np.savez_compressed(path, depth_raw=depth, meta=json.dumps(meta))
    read, raw = replay.read_capture(path)
    assert read == meta and raw.shape == (IMG_H, IMG_W)
    replay.capture_optics(read, raw, (IMG_H, IMG_W, 3))
    short = {**meta, "color_intrinsics": {**meta["color_intrinsics"], "coeffs": [0.0] * 4}}
    for held, image, shape in (
            ({k: v for k, v in meta.items() if k != "color_intrinsics"}, raw, raw.shape),   # no colour intrinsics
            (short, raw, raw.shape),                                                        # four of five coefficients
            ({**meta, "intrinsics": [1.0, 2.0]}, raw, raw.shape),                           # a list for an object
            ({**meta, "depth_units_m": "a millimetre"}, raw, raw.shape),                    # no number
            ({**meta, "depth_units_m": float("nan")}, raw, raw.shape),
            (meta, raw, (IMG_H + 1, IMG_W, 3)),                                             # not the colour image's size
            (meta, raw[0], raw.shape),                                                      # a row for an image
            (meta, raw.astype(str), raw.shape)):                                            # no numbers
        with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
            replay.capture_optics(held, image, shape)
    spoil_member(path)
    with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
        replay.read_capture(path)
    with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
        replay.read_capture(tmp_path / "none.npz")


def test_a_fault_past_the_archive_is_raised_and_a_capture_without_its_optics_is_counted(tmp_path, monkeypatch):
    """Everything a damaged depth file can raise was caught around the whole of a frame's decoding, so a KeyError,
    TypeError or RuntimeError out of the tag reader was counted as one more invalid capture and the replay went on."""
    cv2 = pytest.importorskip("cv2")
    directory = tmp_path / "run"
    _write_synthetic_run(cv2, directory)
    groups, _, drops = replay.load_run_frames(directory)
    assert len(groups["wrist_1"]) == 2 and not drops
    for fault in (KeyError("fault"), TypeError("fault"), RuntimeError("fault"), IndexError("fault"), cv2.error("fault")):
        def broken(*_, fault=fault):
            raise fault

        with monkeypatch.context() as patched:
            patched.setattr(replay, "read_tags", broken)
            with pytest.raises(type(fault), match="fault"):
                replay.load_run_frames(directory)
        with monkeypatch.context() as patched:   # the same out of the masks, after the cloud was made
            patched.setattr(replay, "arm_masks", broken)
            with pytest.raises(type(fault), match="fault"):
                replay.load_run_frames(directory)
    # Metadata without what the cloud is made from is the capture's own damage: counted, where it is parsed.
    listed = directory / "track" / "s0001-hover.npz"
    with np.load(listed) as archive:
        depth, meta = archive["depth_raw"], json.loads(str(archive["meta"]))
    for held, image in (({k: v for k, v in meta.items() if k != "color_from_depth"}, depth),
                        ({**meta, "intrinsics": {"fx": "wide"}}, depth), (meta, depth[:-1])):
        np.savez_compressed(listed, depth_raw=image, meta=json.dumps(held))
        groups, _, drops = replay.load_run_frames(directory)
        assert len(groups["wrist_1"]) == 1 and drops == {"invalid_capture_data": 1}


def test_context_from_run_before_flags_and_refusal_of_missing_or_mixed(tmp_path):
    fallback = {"surface": "silicon_skin", "contact": "hover", "tool": "unspecified", "stencil": "none"}
    sheet = next(p for p in sorted((REPO / "config/tools").glob("*.yaml"))
                 if "kind: rotary_pen" in p.read_text())
    tool = {"id": sheet.stem, "datasheet_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest()}
    (tmp_path / "meta.json").write_text(json.dumps({"tracking_context": {"site": "forearm"}}))
    (tmp_path / "program.json").write_text(json.dumps({
        "substrate": "human_skin",
        "resources": [{"pen_mode": "ride", "dip": {"dwell_s": 1.0}, "tool": tool}],
    }))
    assert replay.run_context(tmp_path, fallback) == Context("human_skin", "forearm", "ink", "none", "rotary_pen")
    assert replay._resource_context({"tool": {**tool, "datasheet_sha256": "0" * 64}}) == {}
    with pytest.raises(ValueError, match="supply --stencil"):
        replay.run_context(tmp_path, {})
    (tmp_path / "meta.json").write_text(json.dumps({"tracking_context": {"contact": "probe", "site": "forearm"}}))
    with pytest.raises(ValueError, match="conflicting recorded contact"):
        replay.run_context(tmp_path, fallback)

    program_path = tmp_path / "program.json"
    program = json.loads(program_path.read_text())
    program["resources"][0]["pen_mode"] = "press"
    program_path.write_text(json.dumps(program))
    assert replay.run_context(tmp_path, fallback).contact == "probe"
    (tmp_path / "meta.json").unlink()
    with pytest.raises(ValueError, match="supply --contact"):
        replay.run_context(tmp_path, {"stencil": "none"})

    # A dry ride (no dip profile, not a cartridge supply — e.g. contour contact or fitted diagnostic)
    # must not be assumed to be ink or override an explicit --contact probe flag.
    program["resources"][0] = {"pen_mode": "ride", "dip": None, "slot": None, "tool": {"kind": "rotary_pen", "ink": "dip"}}
    program_path.write_text(json.dumps(program))
    with pytest.raises(ValueError, match="supply --contact"):
        replay.run_context(tmp_path, {"stencil": "none"})
    assert replay.run_context(tmp_path, {**fallback, "contact": "probe", "site": "forearm"}).contact == "probe"


def test_run_order_preserves_fits_and_context_and_records_version(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from types import SimpleNamespace

    dirs = [tmp_path / name for name in ("first", "second")]
    for run, contact in zip(dirs, ("ink", "hover"), strict=True):
        run.mkdir()
        (run / "meta.json").write_text(json.dumps({"tracking_context": dataclasses.asdict(Context("human_skin", "forearm", contact))}))

    def load_frames(run, **_):
        frames = [SimpleNamespace(name=str(i), camera="wrist_1", run=run.name) for i in range(2)]
        return {"wrist_1": frames}, {f.name: None for f in frames}, {}

    def evaluate(a, b, fit_a, fit_b, rng, matcher, **_):
        motion = rng.normal(size=3)
        return replay.PairResult("wrist_1", a.run, a.name, b.name, 1, 2, {"skin": motion},
                                 {"skin": (np.eye(3), motion)}, {"skin": 300}, {"skin": 0.0}, True, 0.0)

    monkeypatch.setattr(replay, "load_run_frames", load_frames)
    monkeypatch.setattr(replay, "evaluate_pair", evaluate)
    outputs = []
    for i, runs in enumerate((dirs, dirs[::-1], dirs[1:])):
        out = tmp_path / str(i)
        payload = replay.replay_runs(runs, out, use_dense=False, seed=23)
        assert payload["seed"] == 23 and payload["opencv_version"] == cv2.__version__
        rows = (out / "readings.jsonl").read_text().splitlines()
        outputs.append(dict(zip(payload["runs"], rows, strict=True)))
    for run in dirs:
        (run / "meta.json").unlink()
    assert replay.main([*(str(run) for run in dirs), "--out", str(tmp_path / "legacy"),
                        "--site", "forearm", "--surface", "human_skin", "--contact", "hover",
                        "--stencil", "unspecified", "--tool", "unspecified",
                        "--run-context", "first", "contact=ink", "--no-dense"]) == 0
    saved = json.loads((tmp_path / "legacy/scoreboard.json").read_text())
    assert [saved["contexts"][run.name]["contact"] for run in dirs] == ["ink", "hover"]
    assert outputs[0] == outputs[1]
    assert outputs[0]["second"] == outputs[2]["second"]
    assert [json.loads(outputs[0][r.name])["context"]["contact"] for r in dirs] == ["ink", "hover"]


def test_cli_input_errors_leave_output_intact_before_matcher(tmp_path, capsys, monkeypatch):
    pytest.importorskip("cv2")
    def unexpected(**_):
        pytest.fail("constructed matcher before validating input")
    monkeypatch.setattr(replay, "LoFTRMatcher", unexpected)
    out = tmp_path / "out"
    out.mkdir()
    for name in ("readings.jsonl", "scoreboard.json"):
        (out / name).write_text("previous")
    run = tmp_path / "missing"
    for message in ("run directory does not exist", "no usable frame"):
        assert replay.main([str(run), "--out", str(out)]) != 0
        err = capsys.readouterr().err
        assert message in err and "Traceback" not in err
        assert all(p.read_text() == "previous" for p in out.iterdir())
        run.mkdir(exist_ok=True)
        (run / "track.jsonl").touch()
        (run / "events.jsonl").touch()
    assert replay.main([str(run), "--out", str(REPO / "out")]) != 0
    assert "outside the checkout" in capsys.readouterr().err


def test_publish_replaces_both_products_and_preserves_older_run_on_write_failure(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    run, out = tmp_path / "run", tmp_path / "out"
    _write_synthetic_run(cv2, run)
    replay.replay_runs([run], out, use_dense=False, seed=71)
    with monkeypatch.context() as m:
        def fail(*args):
            raise ValueError("injected writing error")
        m.setattr(track_reading, "write_reading", fail)
        with pytest.raises(ValueError, match="injected writing error"):
            replay.replay_runs([run], out, use_dense=False, seed=72)
    assert json.loads((out / "scoreboard.json").read_text())["seed"] == 71
    assert json.loads((out / "readings.jsonl").read_text())["tracker"] == "skin_sift"
    replay.replay_runs([run], out, use_dense=False, seed=72)
    assert json.loads((out / "scoreboard.json").read_text())["seed"] == 72
    assert set(tmp_path.iterdir()) == {run, out}



def test_corrupt_cached_checkpoint_is_refused_before_load(tmp_path):
    (tmp_path / replay.CHECKPOINT_NAME).write_bytes(b"corrupt weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay._checkpoint_bytes(None, tmp_path)


def test_capture_camera_refuses_unknown_serial_even_when_row_names_camera():
    roles = {"111": "wrist_1", "222": "wrist_2"}
    assert replay._capture_camera("s0001-wrist_2", "222", "wrist_2", roles) == "wrist_2"
    with pytest.raises(replay.CameraError, match="unknown"):
        replay._capture_camera("s0001-wrist_2", "unknown", "wrist_2", roles)
    with pytest.raises(replay.CameraError, match="conflicting"):
        replay._capture_camera("s0001-wrist_2", "111", "wrist_2", roles)


def test_contains_pen_rejects_outside_hull_off_plane_and_behind_camera():
    pytest.importorskip("cv2")
    xs, ys = np.meshgrid(np.linspace(-0.04, 0.04, 8), np.linspace(-0.04, 0.04, 8))
    matches = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.16)])
    assert replay._contains_pen(matches, np.array([0.0, 0.0, 0.16]))
    assert replay._contains_pen(matches, np.array([0.0, 0.0, 0.152]))
    assert not replay._contains_pen(matches, np.array([0.06, 0.0, 0.16]))
    assert not replay._contains_pen(matches, np.array([0.0, 0.0, 0.26]))
    assert not replay._contains_pen(matches, np.array([0.0, 0.0, -0.16]))
    assert not replay._contains_pen(matches, np.array([0.0, 0.0, 0.0]))


def _curved_forearm_correspondences(
    *,
    radius_m: float = 0.040,
    du_m: float = 0.0,
    dv_m: float = 0.0,
    stretch: float = 0.0,
    shear: float = 0.0,
    hole_m: float = 0.0,
    outlier_frac: float = 0.0,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric curved forearm skin patch matching the wrist FOV geometry."""
    rng = np.random.default_rng(seed)
    s_grid, t_grid = np.meshgrid(np.linspace(-0.032, 0.032, 26), np.linspace(-0.090, 0.050, 42))
    s_a, t_a = s_grid.ravel(), t_grid.ravel()
    xa = np.column_stack([radius_m * np.sin(s_a / radius_m), t_a, 0.16 - radius_m * (np.cos(s_a / radius_m) - 1.0)])
    p0 = np.array([0.0, 0.0, 0.16], dtype=np.float64)
    if hole_m > 0.0:
        keep = np.linalg.norm(xa - p0, axis=1) >= hole_m
        xa, s_a, t_a = xa[keep], s_a[keep], t_a[keep]
    s_b = (1.0 + stretch) * s_a + shear * t_a + du_m
    t_b = t_a + dv_m
    xb_local = np.column_stack([radius_m * np.sin(s_b / radius_m), t_b, 0.16 - radius_m * (np.cos(s_b / radius_m) - 1.0)])
    rot_cam = _euler_xyz(SYNTH_EULER_DEG)
    xb = xb_local @ rot_cam.T + SYNTH_T_TRUE
    p0_local_b = np.array([radius_m * math.sin(du_m / radius_m), dv_m, 0.16 - radius_m * (math.cos(du_m / radius_m) - 1.0)])
    p0_true_b = rot_cam @ p0_local_b + SYNTH_T_TRUE
    if outlier_frac > 0.0:
        n_out = int(outlier_frac * len(xb))
        out_idx = rng.choice(len(xb), n_out, replace=False)
        xb[out_idx] += rng.uniform(-0.025, 0.025, size=(n_out, 3))
    return xa, xb, p0, p0_true_b


def test_pen_local_ransac_and_strain_gate_on_curved_rigid_and_stretched_skin():
    # Pure rigid circumferential slide (10 mm across) + 20 mm stencil hole + 35% gross outliers:
    # pen-local RANSAC recovers exact rigid motion and tangent_strain stays well below SKIN_MAX_STRAIN.
    xa, xb, p0, p0_true = _curved_forearm_correspondences(du_m=0.010, hole_m=0.020, outlier_frac=0.35)
    fit, inl = replay.ransac_rigid(xa, xb, 0.001, np.random.default_rng(0), focus=p0, sigma_m=replay.PEN_LOCAL_SIGMA_M)
    assert fit is not None
    assert int(inl.sum()) >= 300
    assert float(np.linalg.norm(fit[0] @ p0 + fit[1] - p0_true) * 1000.0) < 0.05
    strain = replay.tangent_strain(xa, xb, fit, np.random.default_rng(0))
    assert strain is not None and strain < 0.01

    # Non-rigid 5% and 15% stretch+shear: pen-local RANSAC cuts P0 bias vs global RANSAC,
    # and tangent_strain exceeds SKIN_MAX_STRAIN so calibrated sigma_m is withheld.
    for warp, lo_strain in ((0.05, 0.045), (0.15, 0.14)):
        xa_w, xb_w, p0_w, p0_w_true = _curved_forearm_correspondences(stretch=warp, shear=warp)
        g_fit, _ = replay.ransac_rigid(xa_w, xb_w, 0.001, np.random.default_rng(0))
        l_fit, _ = replay.ransac_rigid(
            xa_w, xb_w, 0.001, np.random.default_rng(0), focus=p0_w, sigma_m=replay.PEN_LOCAL_SIGMA_M
        )
        assert g_fit is not None and l_fit is not None
        g_err = float(np.linalg.norm(g_fit[0] @ p0_w + g_fit[1] - p0_w_true) * 1000.0)
        l_err = float(np.linalg.norm(l_fit[0] @ p0_w + l_fit[1] - p0_w_true) * 1000.0)
        assert l_err < g_err
        w_strain = replay.tangent_strain(xa_w, xb_w, l_fit, np.random.default_rng(0))
        assert w_strain is not None and w_strain > replay.SKIN_MAX_STRAIN and w_strain > lo_strain


def test_tangent_strain_refuses_sparse_collinear_and_unsolved():
    rng = np.random.default_rng(0)
    t = np.linspace(-0.04, 0.04, 20)
    collinear = np.column_stack([t, np.zeros_like(t), np.full_like(t, 0.16)])
    eye = (np.eye(3), np.zeros(3))
    assert replay.tangent_strain(collinear, collinear, eye, rng) is None
    assert replay.tangent_strain(collinear[:5], collinear[:5], eye, rng) is None
    assert replay.tangent_strain(collinear, collinear, None, rng) is None


def test_reflected_correspondences_still_give_a_proper_rotation():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    rotation, _ = replay.kabsch(points, points * [-1, 1, 1])
    assert np.linalg.det(rotation) == pytest.approx(1)


def test_stopped_row_excludes_moving_namesakes_and_ambiguous_extra_event(tmp_path):
    row = {"op": "a", "accepted": True, "cam_from_print": np.eye(4).tolist(), "fit_s": 0.25,
           "tcp_page_m": [0, 0]}
    event = {"kind": "page", "text": "track a: stopped", "stamp": 10}
    (tmp_path / "events.jsonl").write_text(json.dumps(event))
    moving = {**row, "moving": True}
    assert replay.stop_timestamps([moving, row], [event]) == {1: 10}
    assert replay.logged_fits(tmp_path, [row, moving], {})["a"].t == 9.75
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, [event, {**event, "stamp": 12}])))
    reasons = {}
    assert replay.logged_fits(tmp_path, [row], reasons) == {}
    assert reasons == {"a": "unmatched_stop_event"}


def test_pair_below_four_mm_skips_matchers():
    fit = replay.LoggedFit(np.eye(4), np.array([0, 0, 0, 1]), 4, None, 0)
    pose = np.eye(4)
    pose[0, 3] = 0.00399
    assert replay.evaluate_pair(None, None, fit, dataclasses.replace(fit, cam_from_print=pose),
                                np.random.default_rng(0)) is None


def test_window_includes_sixth_neighbour_only(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from types import SimpleNamespace

    names = [str(i) for i in range(8)]
    frames = [SimpleNamespace(name=name) for name in names]
    context = Context("human_skin", "forearm", "hover")
    seen = []
    monkeypatch.setattr(replay, "load_run_frames", lambda *a, **kw: ({"wrist_1": frames}, dict.fromkeys(names), {}))
    monkeypatch.setattr(replay, "evaluate_pair", lambda a, b, *_, **kw: seen.append((a.name, b.name)))
    replay.replay_runs([tmp_path], tmp_path / "out", use_dense=False, context=context)
    assert ("0", "6") in seen and ("1", "7") in seen and ("0", "7") not in seen


def test_frame_marker_floor_time_order_and_hidden_input(tmp_path):
    cv2 = pytest.importorskip("cv2")
    _write_synthetic_run(cv2, tmp_path)
    rows = replay._read_jsonl(tmp_path / "track.jsonl")
    events = replay._read_jsonl(tmp_path / "events.jsonl")
    # The earliest capture sorts last by filename. A third stored stem has three markers.
    events[0]["stamp"], events[1]["stamp"] = events[1]["stamp"], events[0]["stamp"]
    rows.append({**rows[1], "op": "few", "ids": [1, 2, 3]})
    events.append({"kind": "page", "stamp": 1020, "text": "track few: stopped"})
    for name, records in (("track.jsonl", rows), ("events.jsonl", events)):
        (tmp_path / name).write_text("\n".join(map(json.dumps, records)))
    (tmp_path / "track/few.png").touch()
    groups, _, dropped = replay.load_run_frames(tmp_path, hide_print=True)
    first, second = groups["wrist_1"]
    assert [first.name, second.name] == [rows[1]["op"], rows[0]["op"]]
    assert dropped == {"below_marker_floor": 1}
    mask = first.print_mask
    assert mask.any()
    assert np.abs(first.seen_bgr[mask].astype(float) - first.bgr[mask]).mean() > 5


# --- a capture's metadata and a row's fit time, read as numbers where they are read -------------------------------------
def test_a_number_is_a_json_number_and_a_fit_time_a_duration():
    """float() took "1.5" and true for numbers, and a negative fit time timed a frame after its own page event."""
    nan, inf = float("nan"), float("inf")
    assert [replay.finite_number(v) for v in (2, 1.5, -0.0, np.float64(3.0))] == [2.0, 1.5, 0.0, 3.0]
    assert all(replay.finite_number(v) is None for v in (True, False, "1.5", None, [1.5], {"t": 1}, nan, inf, -inf, 10 ** 400))
    assert [replay.fit_seconds({"fit_s": v}) for v in (0, 0.4, 3)] == [0.0, 0.4, 3.0]
    assert all(replay.fit_seconds(row) is None for row in ({}, *({"fit_s": v} for v in (-0.4, nan, inf, True, "0.4", None, [0.4]))))
    assert replay.numbers([[1, 2.5], [3, 4]]).tolist() == [[1.0, 2.5], [3.0, 4.0]] and replay.numbers(7).shape == ()
    for value in ("7", True, None, [1, "2"], [1, True], [1, nan], [1, 10 ** 400], [[1, 2], [3]], {"x": 1}):
        with pytest.raises(ValueError):
            replay.numbers(value)
    # A stopped row is a logged fit only with a duration for its fit time, and a page event stamped with a number.
    pose = np.eye(4).tolist()
    row = {"op": "s1", "accepted": True, "cam_from_print": pose, "tcp_page_m": [0.0, 0.0], "fit_s": 0.5, "ids": [1, 2]}
    assert replay._logged_fit(row, 10.0).t == 9.5
    for change in ({"fit_s": -0.5}, {"fit_s": True}, {"fit_s": "0.5"}, {"fit_s": inf}, {"tcp_page_m": ["0", 0.0]},
                   {"tcp_page_m": [True, 0.0]}, {"cam_from_print": [["1"] * 4] * 4}, {"cam_from_print": pose[:3]}):
        with pytest.raises(ValueError):
            replay._logged_fit({**row, **change}, 10.0)

    def event(stamp):
        return {"kind": "page", "stamp": stamp, "text": "track s1: read"}

    assert replay.stop_timestamps([row], [event(10)]) == {0: 10.0}
    assert all(replay.stop_timestamps([row], [event(stamp)]) == {} for stamp in (nan, inf, True, "10.0", None, [10.0]))
    assert replay.stop_timestamps([row], [{"kind": "page", "text": "track s1: read"}]) == {}   # no stamp at all


def test_a_captures_optics_are_handed_on_as_the_numbers_they_were_read_as(tmp_path):
    """capture_optics checked float copies of the metadata and colour_cloud computed with the JSON itself: a focal
    length or one coefficient written as a string passed the check and was a TypeError in the arithmetic, and a
    list for a serial one in the camera's lookup. Either ended a replay of many frames."""
    meta, depth = _synthetic_meta(), np.ones((IMG_H, IMG_W), np.uint16)
    optics = replay.capture_optics(meta, depth, depth.shape)
    assert optics["intrinsics"] == {"fx": FX, "fy": FY, "ppx": CX, "ppy": CY} and optics["depth_units_m"] == DEPTH_UNIT_M
    assert all(type(v) is float for v in (*optics["intrinsics"].values(), optics["depth_units_m"]))
    held = [optics["color_intrinsics"]["k"], optics["color_intrinsics"]["coeffs"],
            optics["color_from_depth"]["rotation"], optics["color_from_depth"]["translation_m"]]
    assert [a.shape for a in held] == [(3, 3), (5,), (9,), (3,)] and all(a.dtype == np.float64 for a in held)

    def changed(path, value):
        out = json.loads(json.dumps(meta))
        at = out
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
        return out

    lens, colour = ("intrinsics", "fx"), ("color_intrinsics", "coeffs", 0)
    for path, value in ((lens, str(FX)), (colour, "0.0"), (lens, True), (colour, False), (lens, 10 ** 352),
                        (lens, None), (lens, [FX]), (lens, 0.0), (lens, -FX), (("depth_units_m",), 0),
                        (("depth_units_m",), [DEPTH_UNIT_M]), (("color_intrinsics", "k", 0, 0), "600"),
                        (("color_intrinsics", "k", 1, 1), 0.0), (("color_from_depth", "rotation", 4), None),
                        (("color_from_depth", "translation_m"), "0 0 0"), (("color_from_depth",), [1.0, 2.0])):
        with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
            replay.capture_optics(changed(path, value), depth, depth.shape)
    for n in (0, 1, 2):   # uniform list-wrapped intrinsics have shape (4, n) != (4,)
        wrapped = {**meta, "intrinsics": {k: [v] * n for k, v in meta["intrinsics"].items()}}
        with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
            replay.capture_optics(wrapped, depth, depth.shape)
    assert replay._iso_epoch(True) is None and replay._iso_epoch(False) is None
    path = tmp_path / "capture.npz"
    for serial in ([meta["serial"]], 7, {"serial": "x"}, True):   # no name: nothing to look a camera up by
        np.savez_compressed(path, depth_raw=depth, meta=json.dumps({**meta, "serial": serial}))
        with pytest.raises(replay.UnusableFrameError, match="^invalid_capture_data$"):
            replay.read_capture(path)
    for named in ({"serial": "no-such-camera"}, {"serial": None}):   # a name, or none: the camera's lookup answers
        np.savez_compressed(path, depth_raw=depth, meta=json.dumps({**meta, **named}))
        assert replay.read_capture(path)[0]["serial"] == named["serial"]
    np.savez_compressed(path, depth_raw=depth, meta=json.dumps({k: v for k, v in meta.items() if k != "serial"}))
    assert "serial" not in replay.read_capture(path)[0]


def test_metadata_that_is_no_number_or_names_no_serial_costs_its_own_frame_and_no_other(tmp_path, monkeypatch):
    """With the real decoder: each malformed field left the other frame usable before the catch was narrowed, and
    raised out of the whole batch after it."""
    cv2 = pytest.importorskip("cv2")
    directory = tmp_path / "run"
    _write_synthetic_run(cv2, directory)
    listed = directory / "track" / "s0001-hover.npz"
    with np.load(listed) as archive:
        depth, meta = archive["depth_raw"], json.loads(str(archive["meta"]))
    lens, colour = meta["intrinsics"], meta["color_intrinsics"]
    for held in ({**meta, "intrinsics": {**lens, "fx": str(lens["fx"])}},
                 {**meta, "intrinsics": {k: [v] for k, v in lens.items()}},
                 {**meta, "color_intrinsics": {**colour, "coeffs": ["0.0", *colour["coeffs"][1:]]}},
                 {**meta, "serial": [meta["serial"]]}, {**meta, "serial": 7},
                 {**meta, "intrinsics": {**lens, "fx": 10 ** 352}}, {**meta, "intrinsics": {**lens, "ppy": True}}):
        np.savez_compressed(listed, depth_raw=depth, meta=json.dumps(held))
        groups, _, drops = replay.load_run_frames(directory)
        assert [f.name for f in groups["wrist_1"]] == ["s0002-hover"] and drops == {"invalid_capture_data": 1}
    np.savez_compressed(listed, depth_raw=depth, meta=json.dumps(meta))
    rows = [json.loads(line) for line in (directory / "track.jsonl").read_text().splitlines()]
    rows.append({"op": "s0003-hover", "accepted": False, "ids": 7})   # a row whose ids are no list asks no detector
    rows.append({"op": "s0004-hover", "accepted": False, "ids": ["401", True, 2.5]})
    (directory / "track.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    groups, _, drops = replay.load_run_frames(directory)
    assert len(groups["wrist_1"]) == 2 and not drops
    def broken(*_, **__):
        raise TypeError("fault in read_tags")

    monkeypatch.setattr(replay, "read_tags", broken)
    with pytest.raises(TypeError, match="fault in read_tags"):   # and a fault past the metadata is still a fault
        replay.load_run_frames(directory)
