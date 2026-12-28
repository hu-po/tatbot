"""Unit tests for dome crown-first initial-hold ordering, local constellation/tangent seeding,
curved wrist-gauge nozzle masking & geometric bounds, and initial-setup hold-agreement gating.

Covers:
1. Crown-first initial-hold ordering on curved domes (off-center cap and wide 87-100 mm domes),
   including checking `reads[start_idx]` when `start` runs first.
2. Local constellation-sticker and conservative outward dome-tangent seeding:
   - Inward guard precedes `max_z >= 0` so crown-side holds never treat flank stickers as crown height.
   - Positive (`>= 0`) sticker seeds raise the hold while keeping the full 15 mm dome margin.
   - Lowering (`< 0`) sticker seeds stay local to the first hold and never leak via `_hold_low`.
   - Firm rim holds never carry a positive `_hold_low` inward toward a higher dome crown.
   - Stale constellation references on fixed pages and excluded/peeled stickers are ignored; `slid` is applied.
3. Curved wrist-gauge nozzle masking (ROI + full path, `measure` + `skin_patch_stats`) and `_curved`
   geometric invariants (>75 deg plane slant, >40 deg quadric turn, empty inner ring, |k0| slab bound),
   while preserving near-tip skin-rise detection.
4. Initial curved-page setup hold-agreement gating (pairwise chord-slope skipping invalid contacts and
   end-to-end `_place_by_holds` leave-one-out surface agreement).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import gauge, state
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_common import _SurfaceFit
from tatbot_session.executor_page import _PageMixin


def _stroke(op_id: str, pts: list[list[float]]) -> dict:
    return {"op": "stroke", "id": op_id, "closed": False, "points_m": pts}


def _square_corners(cx: float, cy: float, cz: float, half: float = 0.006) -> np.ndarray:
    return np.array([
        [cx - half, cy - half, cz], [cx + half, cy - half, cz],
        [cx + half, cy + half, cz], [cx - half, cy + half, cz],
    ])


def _make_executor(monkeypatch, *, warmup_holds: int = 4, allow_extrapolation: bool = False):
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.stack = {
        "hardware": "real",
        "page": {
            "source": "constellation",
            "size_m": [0.160, 0.160],
            "clear_m": [0.160, 0.160],
            "surface": {"mode": "fitted", "warmup_holds": warmup_holds},
            "height": {"gauge": "use", "gauge_spread_m": 0.0018},
            "allow_surface_extrapolation": allow_extrapolation,
        },
    }
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    ex.camera = np.eye(4)
    ex.correction = np.eye(4)
    ex.prior_correction = np.eye(4)
    ex.slid = np.eye(4)
    ex.page_record = {"source": "constellation", "gauge": [], "touches": []}
    ex.clock = SimpleNamespace(utc=lambda: 100.0, now=lambda: 100.0)
    events: list[tuple[str, str, str]] = []
    ex.node = SimpleNamespace(
        event=lambda kind, arm="", op_id="", text="": events.append((kind, op_id, text)),
        base_from_world=lambda arm: None,
    )
    ledger = SimpleNamespace(append=lambda *a, **k: None)
    placed: list[int] = []
    ex.tracker = SimpleNamespace(seed=lambda since, alone=(): None, drop_skin=lambda: None)
    monkeypatch.setattr(ex, "stop_preplan", lambda: None)
    monkeypatch.setattr(ex, "machine_off", lambda: None)
    monkeypatch.setattr(ex, "_joins", lambda op, from_arc: False)
    monkeypatch.setattr(ex, "_place_by_holds", lambda program, led, contacts, **kw: placed.append(len(contacts)))
    monkeypatch.setattr(ex, "workspace", lambda: {})
    return ex, ledger, events, placed


# --- 1. Crown-first ordering on curved domes ------------------------------------------------------


def test_order_initial_holds_visits_crown_side_before_far_rim_on_offcenter_cap():
    """On an off-center dome cap, the crown-side hold (-28.6, -5.8) at r=29.2 mm must be visited
    before the far rim (-39.6, -5.2) at r=39.9 mm so _skin_near seeds the rim hold 11 mm away, while
    keeping start (-29.9, +11.7) last so the arm finishes over the stroke start."""
    far_rim = np.array([-0.0396, -0.0052])
    crown_side = np.array([-0.0286, -0.0058])
    start = np.array([-0.0299, 0.0117])

    planned, start_idx = _PageMixin._order_initial_holds([far_rim, crown_side], start)

    assert start_idx == 2
    np.testing.assert_allclose(planned[0], crown_side)
    np.testing.assert_allclose(planned[1], far_rim)
    np.testing.assert_allclose(planned[2], start)
    assert float(np.linalg.norm(planned[1] - planned[0])) < _PageMixin.HOLD_NEAR_M


def test_order_initial_holds_puts_crown_start_first_on_wide_dome_and_checks_start_idx(monkeypatch):
    """On wide scalp domes (start near crown at r=14.6 mm or r=49.3 mm, all rim warmups at r~69-75 mm),
    start must precede the rim holds, _held_for clears when start is not last, and _stroke_hold must
    check reads[start_idx] (refusing when start fails even if the last rim warmup reads)."""
    rim_a = [np.array([-0.0735, 0.0105]), np.array([-0.0186, -0.0718]), np.array([0.0240, 0.0707])]
    start_a = np.array([0.0142, -0.0033])
    planned_a, idx_a = _PageMixin._order_initial_holds(rim_a, start_a)
    assert idx_a == 0
    np.testing.assert_allclose(planned_a[0], start_a)

    rim_b = [np.array([0.0687, -0.0032]), np.array([-0.0186, -0.0718]), np.array([0.0240, 0.0707])]
    start_b = np.array([-0.0460, -0.0177])
    planned_b, idx_b = _PageMixin._order_initial_holds(rim_b, start_b)
    assert idx_b == 0
    np.testing.assert_allclose(planned_b[0], start_b)

    ops = [
        _stroke("s0001", [[0.0142, -0.0033], [0.0180, -0.0020]]),
        _stroke("s0002", [[-0.0735, 0.0105], [-0.0186, -0.0718], [0.0240, 0.0707]]),
    ]

    # Happy path: all four holds read; start runs first and _held_for is cleared.
    ex, ledger, _, placed = _make_executor(monkeypatch, warmup_holds=4)
    visited: list[np.ndarray] = []

    def fake_hold_once(touch, xy, led):
        pt = np.asarray(xy, float)[:2]
        visited.append(pt)
        r = float(np.linalg.norm(pt))
        z = -(0.090 - np.sqrt(max(0.090**2 - r**2, 1e-6)))
        ex.page_record["gauge"].append({"touch": touch, "xy": pt.tolist(), "point": [float(pt[0]), float(pt[1]), z]})
        ex.page_record["touches"].append({"xy": pt.tolist(), "contact": [float(pt[0]), float(pt[1]), z],
                                          "method": "wrist gauge"})
        return [np.array([float(pt[0]), float(pt[1]), z])]

    monkeypatch.setattr(ex, "_hold_once", fake_hold_once)
    ex._stroke_hold({"ops": ops}, ops[0], 0.0, ledger)
    assert placed == [4]
    np.testing.assert_allclose(visited[0], start_a)
    assert ex._held_for == ""

    # Missing start hold (touch 0 fails while trailing rim holds read): must check reads[start_idx], not reads[-1].
    ex2, ledger2, _, placed2 = _make_executor(monkeypatch, warmup_holds=4)
    seen_calls = 0

    def hold_missing_start(touch, xy, led):
        nonlocal seen_calls
        idx = seen_calls
        seen_calls += 1
        if idx == 0:
            return []
        pt = np.asarray(xy, float)[:2]
        r = float(np.linalg.norm(pt))
        z = -(0.090 - np.sqrt(max(0.090**2 - r**2, 1e-6)))
        ex2.page_record["gauge"].append({"touch": idx, "xy": pt.tolist(), "point": [float(pt[0]), float(pt[1]), z]})
        ex2.page_record["touches"].append({"xy": pt.tolist(), "contact": [float(pt[0]), float(pt[1]), z],
                                           "method": "wrist gauge"})
        return [np.array([float(pt[0]), float(pt[1]), z])]

    monkeypatch.setattr(ex2, "_hold_once", hold_missing_start)
    with pytest.raises(RuntimeError, match=r"read no skin at its start"):
        ex2._stroke_hold({"ops": ops}, ops[0], 0.0, ledger2)
    assert not placed2


# --- 2. Constellation-sticker and dome-tangent seeding --------------------------------------------


def test_constellation_skin_seed_keeps_dome_margin_on_positive_seed_and_guards_inward(monkeypatch):
    """Fail-first safety invariants:
    1. A positive (+1 mm) sticker seed raises the hold AND preserves the full 15 mm dome margin.
    2. A crown-side hold inward of positive flank stickers is refused by the inward guard before `max_z >= 0`.
    3. A shallow negative sticker (-4 mm, within the 10 mm cushion) does not suppress the 15 mm dome margin.
    4. Only a valid lowering (< 0 after 10 mm cushion) flank seed suppresses the dome margin locally.
    5. `self.slid`, later-hold sticker seeding, fixed-page guard, and `excluded_markers` all work."""
    ex, _, _, _ = _make_executor(monkeypatch)
    prior = np.eye(4)

    # 1. Positive (+1 mm) sticker seed beside hold: raises hold by +1 mm AND keeps full +15 mm dome margin.
    ex._constellation_ref = SimpleNamespace(corners_base={430: _square_corners(0.0, 0.0, 0.001)})
    ex._hold_low = 0.0
    ex._seed_hold(prior, np.array([0.002, 0.002]))
    assert ex._hold_low == 0.0
    assert ex._overhead_height_margin() == pytest.approx(ex.CONSTELLATION_DOME_MARGIN_M)
    assert ex._overhead_height_margin() == pytest.approx(0.015)
    start_h = ex._hold_start(prior, np.array([0.002, 0.002]), 0.010, False, 0) + ex._overhead_height_margin()
    assert start_h == pytest.approx(0.010 + 0.001 + 0.015, abs=1e-4)

    # 2. Crown-side hold (12, 12) mm inward of positive flank sticker at r=35 mm (z=+3.5 mm): inward guard refuses.
    ex._constellation_ref = SimpleNamespace(corners_base={431: _square_corners(0.035, 0.0, 0.0035)})
    assert ex._constellation_skin_seed(prior, np.array([0.012, 0.012])) is None
    ex._seed_hold(prior, np.array([0.012, 0.012]))
    assert ex._overhead_height_margin() == pytest.approx(0.015)
    assert ex._hold_start(prior, np.array([0.012, 0.012]), 0.010, False, 0) == pytest.approx(0.010)

    # 3. Shallow negative sticker (-4 mm): cushion (+10 mm) >= 0 -> no lowering seed, full 15 mm dome margin kept.
    ex._constellation_ref = SimpleNamespace(corners_base={432: _square_corners(0.040, 0.0, -0.004)})
    assert ex._constellation_skin_seed(prior, np.array([0.042, 0.0])) is None
    ex._seed_hold(prior, np.array([0.042, 0.0]))
    assert ex._overhead_height_margin() == pytest.approx(0.015)

    # 4. Deep flank stickers (-37.7 / -41.1 mm): lowers rim hold locally to -27.7 mm and suppresses dome margin.
    ex._constellation_ref = SimpleNamespace(corners_base={
        420: _square_corners(0.0506, -0.0325, -0.0174),
        422: _square_corners(0.0689, -0.0196, -0.0377),
        423: _square_corners(0.0712, 0.0150, -0.0411),
    })
    rim_xy = np.array([0.0687, -0.0032])
    ex._hold_low = 0.0
    ex._seed_hold(prior, rim_xy)
    assert ex._hold_low == 0.0
    assert ex._overhead_height_margin() == 0.0
    assert ex._hold_start(prior, rim_xy, 0.010, False, 0) == pytest.approx(-0.0177, abs=1e-4)
    # Later hold on a deep flank (later=True, no nearby firm hold) also uses fresh flank stickers.
    assert ex._hold_start(prior, rim_xy, 0.010, True, 1) == pytest.approx(-0.0177, abs=1e-4)

    # 5. `self.slid` transforms sticker corners before distance & z checks.
    ex_slid, _, _, _ = _make_executor(monkeypatch)
    ex_slid._constellation_ref = SimpleNamespace(corners_base={440: _square_corners(0.040, 0.0, 0.0)})
    slid = np.eye(4)
    slid[:3, 3] = [0.025, 0.0, -0.035]
    ex_slid.slid = slid
    s_slid = ex_slid._constellation_skin_seed(prior, np.array([0.065, 0.0]))
    assert s_slid is not None and s_slid[0] == pytest.approx(-0.025, abs=1e-4)

    # 6. Excluded/peeled stickers are ignored; stale reference on a fixed page is ignored.
    ex.page_record["excluded_markers"] = [422, 423]
    assert ex._constellation_skin_seed(prior, rim_xy) is None
    ex.page_record["excluded_markers"] = []
    ex.stack["page"]["source"] = "fixed"
    ex.page_record = {"source": "fixed", "gauge": [], "touches": []}
    assert ex._constellation_skin_seed(prior, rim_xy) is None
    ex._seed_hold(prior, rim_xy)
    assert ex._hold_start(prior, rim_xy, 0.010, False, 0) + ex._overhead_height_margin() == pytest.approx(0.010)


def test_unread_sticker_seed_and_rim_hold_low_never_leak_inward_to_crown(monkeypatch):
    """Fail-first B2 + NB3 regression:
    - An unread sticker-lowered rim hold never pollutes `_hold_low` or lowers a later crown start hold.
    - A firm wide-rim hold never carries its positive `_hold_low` inward to a later crown-side hold,
      while a uniformly lowered limb clamps safely to the highest inner firm read."""
    ex, _, _, _ = _make_executor(monkeypatch)
    prior = np.eye(4)
    r_dome = 0.070

    def sphere_z(x: float, y: float) -> float:
        return float(np.sqrt(max(r_dome**2 - x * x - y * y, 1e-9)) - r_dome)

    def sticker_on(cx: float, cy: float) -> np.ndarray:
        return np.array([
            [cx + a * 0.006, cy + b * 0.006, sphere_z(cx + a * 0.006, cy + b * 0.006)]
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ])

    # B2: warm-ups at r=48-52 mm, start at crown (0, 0); first hold lowered by stickers and unread.
    extras = [np.array([0.048, 0.0]), np.array([0.0, 0.052]), np.array([0.0, -0.052])]
    start = np.array([0.0, 0.0])
    order, start_idx = ex._order_initial_holds(extras, start)
    assert start_idx == len(order) - 1
    ex._constellation_ref = SimpleNamespace(corners_base={
        1: sticker_on(0.056, -0.012),
        2: sticker_on(0.056, 0.012),
    })
    ex._seed_hold(prior, order[0])
    assert ex._hold_low == 0.0
    assert ex._hold_start(prior, order[0], 0.010, False, 0) < 0.005
    # Later crown hold (order[-1] = [0, 0]) must keep full +15.0 mm start height.
    h_crown = ex._hold_start(prior, order[-1], 0.010, True, 3)
    assert (h_crown - sphere_z(*order[-1])) == pytest.approx(0.015, abs=1e-4)

    # NB3: firm rim hold at r=73.6 mm (z=-32 mm, _hold_low=+32 mm) -> later crown hold at r=21.5 mm.
    ex2, _, _, _ = _make_executor(monkeypatch)
    ex2._hold_low = 0.032
    ex2.page_record["gauge"] = [{
        "touch": 3, "xy": [0.051, 0.053], "point": [0.051, 0.053, -0.032],
        "heights_m": [0.010] * 3, "height_m": 0.010, "spread_m": 0.0,
    }]
    h_inward = ex2._hold_start(prior, np.array([0.010, 0.019]), 0.010, True, 4)
    assert h_inward == pytest.approx(0.015, abs=1e-4)

    # Uniformly lowered limb: earlier crown read at z=-25 mm clamps inward fallback to -25 mm (not -35 mm).
    ex2.page_record["gauge"].insert(0, {
        "touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, -0.025],
        "heights_m": [0.010] * 3, "height_m": 0.010, "spread_m": 0.0,
    })
    ex2._hold_low = 0.035
    h_lowered = ex2._hold_start(prior, np.array([0.020, 0.020]), 0.010, True, 4)
    assert h_lowered == pytest.approx(0.010 - 0.025 + 0.005, abs=1e-4)


def test_skin_tangent_seed_lowers_outward_dome_hold_conservatively_and_respects_guards(monkeypatch):
    """On a 90 mm dome, an outward hold past a firm crown-side hold uses HOLD_TANGENT_FRAC (0.65)
    capped at HOLD_TANGENT_DROP_MAX_M (25 mm); inward and unsteady-normal holds are never lowered."""
    ex, _, _, _ = _make_executor(monkeypatch)
    prior = np.eye(4)
    r_dome = 0.090
    x0 = 0.025
    z0 = -(r_dome - np.sqrt(r_dome**2 - x0**2))
    n0 = np.array([x0 / r_dome, 0.0, np.sqrt(r_dome**2 - x0**2) / r_dome])
    ex.page_record["gauge"] = [{
        "touch": 0, "xy": [x0, 0.0], "point": [x0, 0.0, z0],
        "heights_m": [0.010, 0.0101, 0.0099], "height_m": 0.010, "spread_m": 0.0002,
        "normal": n0.tolist(), "normal_spread_deg": 1.2,
    }]

    # Outward rim hold at x1=65 mm (40 mm away > HOLD_NEAR_M=28 mm): exact 0.65 tangent fraction.
    x1 = 0.065
    z1_true = -(r_dome - np.sqrt(r_dome**2 - x1**2))
    dz_tan = -(n0[0] * (x1 - x0)) / n0[2]
    expected_hover = 0.010 + z0 + 0.65 * dz_tan + ex.HOLD_NEAR_SKIN_M
    hover = ex._hold_start(prior, np.array([x1, 0.0]), 0.010, True, 1)
    assert hover == pytest.approx(expected_hover, abs=1e-4)
    assert hover - z1_true >= 0.020
    assert hover - z1_true < gauge.SUPPORT_M

    # Steep flank where 0.65 * dz_tan exceeds HOLD_TANGENT_DROP_MAX_M (25 mm): capped at -25 mm drop.
    x_steep = 0.055
    z_steep = -(r_dome - np.sqrt(r_dome**2 - x_steep**2))
    n_steep = np.array([x_steep / r_dome, 0.0, np.sqrt(r_dome**2 - x_steep**2) / r_dome])
    ex.page_record["gauge"] = [{
        "touch": 0, "xy": [x_steep, 0.0], "point": [x_steep, 0.0, z_steep],
        "heights_m": [0.010] * 3, "height_m": 0.010, "spread_m": 0.0002,
        "normal": n_steep.tolist(), "normal_spread_deg": 1.0,
    }]
    tan_capped = ex._skin_tangent_seed(prior, np.array([0.115, 0.0]))
    assert tan_capped is not None
    assert tan_capped[0] == pytest.approx(z_steep - 0.025, abs=1e-4)

    # Inward hold toward crown (x=0): never lowered by tangent.
    assert ex._skin_tangent_seed(prior, np.array([0.0, 0.0])) is None

    # Unsteady normal (> 5 deg): refused.
    ex.page_record["gauge"][0]["normal_spread_deg"] = 8.0
    assert ex._skin_tangent_seed(prior, np.array([0.115, 0.0])) is None


# --- 3. False high-altitude wrist-gauge read rejection & nozzle masking ---------------------------


def _synthetic_marker_scene(skin_below_tip_m: float, *, add_nozzle: bool = True, skin_tilt_deg: float = 0.0,
                            only_far_edge: bool = False, nozzle_radius_m: float = 0.0022,
                            nozzle_bgr: tuple[int, int, int] = (220, 220, 220)):
    """Build a synthetic D405 frame with a 13.9 mm felt-marker nozzle standing `skin_below_tip_m` above pale skin."""
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    dx, dy = (u - 320.0) / f, (v - 240.0) / f
    tip = np.array([0.0, 0.0, 0.155])
    axis = np.array([0.0, 0.50, 0.8660254037844386])
    cone_end = tip - 0.0139 * axis
    cal = {
        "tip_cam_m": tip.tolist(),
        "cone_end_cam_m": cone_end.tolist(),
        "axis_cam": axis.tolist(),
        "offset_m": 0.0,
    }
    meta = {
        "depth_units_m": 0.0001,
        "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
        "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
        "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]},
    }
    n_skin = -axis.copy()
    if skin_tilt_deg:
        a = np.radians(skin_tilt_deg)
        rot = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
        n_skin = rot @ n_skin
    c_skin = tip + skin_below_tip_m * axis
    rays = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    denom = rays @ n_skin
    t_skin = np.where(np.abs(denom) > 1e-6, float(c_skin @ n_skin) / denom, 0.0)
    z = np.where((t_skin > 0.04) & (t_skin < 0.39), t_skin, 0.0)
    if only_far_edge:
        pts_s = rays * z[..., None]
        d_tip = pts_s - tip
        r_lat = np.linalg.norm(d_tip - (d_tip @ axis)[..., None] * axis, axis=-1)
        z = np.where((r_lat > 0.022) & (pts_s[..., 0] > 0.012), z, 0.0)

    colour = np.full((h, w, 3), 220, np.uint8)
    s_lo = -0.025
    s_hi = -0.001 if add_nozzle else -0.0135
    for s in np.linspace(s_lo, s_hi, 300):
        p = tip + s * axis
        r_here = nozzle_radius_m if (-0.0125 < s < -0.0060) else 0.0020
        pu, pv, rad = 320.0 + f * p[0] / p[2], 240.0 + f * p[1] / p[2], f * r_here / p[2]
        disc = (u - pu) ** 2 + (v - pv) ** 2 <= rad ** 2
        closer = disc & ((z == 0.0) | (z > p[2]))
        z[closer] = p[2]
        if -0.0125 < s < -0.0060:
            colour[closer] = nozzle_bgr

    raw = np.round(z / 0.0001).astype(np.uint16)
    return raw, colour, meta, cal


def test_curved_gauge_rejects_high_altitude_nozzle_and_grazing_rim_artifacts():
    """High-altitude hover (59 mm above skin with marker nozzle) and grazing far-edge sliver
    (36 mm below tip with empty inner ring) must return None instead of a false near-tip height."""
    raw_hi, col_hi, meta_hi, cal_hi = _synthetic_marker_scene(0.059, add_nozzle=True)
    assert gauge.measure(raw_hi, col_hi, meta_hi, cal_hi, curved=True) is None

    raw_rim, col_rim, meta_rim, cal_rim = _synthetic_marker_scene(0.036, add_nozzle=True, only_far_edge=True)
    assert gauge.measure(raw_rim, col_rim, meta_rim, cal_rim, curved=True) is None


def test_nozzle_mask_excludes_tapered_nozzle_in_measure_roi_and_full_skin_patch_stats():
    """Verify `_nozzle_mask` actively removes tapered nozzle pixels (off < 6 mm, s_tip < -3 mm) in
    both the ROI `_needle_body_mask` path and the full-frame `measure` / `skin_patch_stats` path."""
    raw, col, meta, cal = _synthetic_marker_scene(
        0.020, add_nozzle=True, nozzle_radius_m=0.0045, nozzle_bgr=(255, 255, 255),
    )
    # Full path (curved=False): nozzle must not leak into plane height or saturated skin_patch_stats pixels.
    fr_flat = gauge.measure(raw, col, meta, cal, curved=False)
    assert fr_flat is not None
    assert gauge.height(fr_flat, cal) == pytest.approx(0.020, abs=5e-4)
    tip = np.asarray(cal["tip_cam_m"], float)
    axis = np.asarray(cal["axis_cam"], float)
    stats_flat = gauge.skin_patch_stats(raw, col, meta, cal, fr_flat, curved=False)
    assert stats_flat is not None and stats_flat["saturated_px"] == 0

    # ROI path (`_needle_body_mask`): nozzle point at off=4.5 mm, s_tip=-7 mm is masked as body.
    roi = gauge._cached_curved_roi(raw.shape[:2], col.shape[:2], meta, cal)
    nozzle_pt = (tip - 0.007 * axis + np.array([0.0045, 0.0, 0.0]))[None, :]
    _, _, body_roi = gauge._needle_body_mask(nozzle_pt, roi)
    assert bool(body_roi[0])


def test_curved_direct_rejects_vertical_plane_empty_inner_ring_k0_and_quad_turn():
    """Direct unit checks isolating each gauge._curved invariant:
    1. >75 deg plane slant off pen axis.
    2. Empty inner ring (r_ab > core_m + RING_M).
    3. |k0| > max(10 mm, 0.6 * core_m) with moderate slope (< 40 deg quad turn).
    4. >40 deg quadric normal turn with |k0| == 0 (within slab bound)."""
    rng = np.random.default_rng(7)
    tip = np.array([0.0, 0.0, 0.15])
    axis = np.array([0.0, 0.0, 1.0])
    pen = np.zeros((10, 3))
    n_flat = np.array([0.0, 0.0, -1.0])

    # 1. Vertical plane (80 deg from pen axis) -> rejected by CURVED_MIN_AXIS_COS.
    n_vert = np.array([np.sin(np.radians(80.0)), 0.0, -np.cos(np.radians(80.0))])
    x_v = np.cross(n_vert, [0.0, 1.0, 0.0])
    y_v = np.cross(n_vert, x_v)
    a, b = rng.uniform(-0.025, 0.025, 1500), rng.uniform(-0.025, 0.025, 1500)
    pts_vert = tip + 0.010 * axis + np.outer(a, x_v) + np.outer(b, y_v)
    assert gauge._curved(pen, pts_vert, pts_vert.mean(axis=0), n_vert, tip, axis_cam=axis) is None

    # 2. Horizontal plane with ZERO points in inner ring (r_ab in [24, 34] mm only) -> rejected.
    rad = rng.uniform(0.024, 0.034, 1500)
    ang = rng.uniform(0.0, 2.0 * np.pi, 1500)
    pts_outer = tip + 0.015 * axis + np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros(1500)])
    assert gauge._curved(pen, pts_outer, tip + 0.015 * axis, n_flat, tip, axis_cam=axis) is None

    # 3. Isolated |k0| violation: k0 = +14 mm (> 10 mm), k1 = -0.55 (28.8 deg < 40 deg turn).
    rad_k0 = rng.uniform(0.010, 0.028, 2500)
    ang_k0 = rng.uniform(-0.30, 0.30, 2500)
    u_k, v_k = rad_k0 * np.cos(ang_k0), rad_k0 * np.sin(ang_k0)
    w_k = 0.014 - 0.55 * u_k - 10.0 * u_k * u_k
    keep_k = np.abs(w_k) < 0.0095
    pts_k0 = tip + 0.015 * axis + np.column_stack([u_k[keep_k], v_k[keep_k], -w_k[keep_k]])
    assert gauge._curved(pen, pts_k0, tip + 0.015 * axis, n_flat, tip, min_points=200, axis_cam=axis) is None

    # 4. Isolated quadric-turn violation: k0 = 0 mm (passes |k0|), k1 = -1.15 (49 deg > 40 deg turn).
    rad_qt = rng.uniform(0.009, 0.024, 2500)
    ang_qt = rng.uniform(-0.30, 0.30, 2500)
    u_q, v_q = rad_qt * np.cos(ang_qt), rad_qt * np.sin(ang_qt)
    w_q = -1.15 * u_q + 50.0 * u_q * u_q
    keep_q = np.abs(w_q) < 0.0095
    pts_qt = tip + 0.015 * axis + np.column_stack([u_q[keep_q], v_q[keep_q], -w_q[keep_q]])
    assert gauge._curved(pen, pts_qt, tip + 0.015 * axis, n_flat, tip, min_points=200, axis_cam=axis) is None


@pytest.mark.parametrize(("height_m", "tilt_deg"), [(0.002, 0.0), (0.000, 0.0), (0.012, 35.0), (0.028, 25.0)])
def test_curved_gauge_preserves_near_tip_skin_rise_and_steep_valid_holds(height_m, tilt_deg):
    """Safety invariant: real skin rising right up to the tip (2 mm or 0 mm) and valid 25-35 deg
    curved holds still read accurately with the nozzle mask and geometric checks enabled."""
    raw, col, meta, cal = _synthetic_marker_scene(height_m, add_nozzle=True, skin_tilt_deg=tilt_deg)
    fr = gauge.measure(raw, col, meta, cal, curved=True)
    assert fr is not None
    expected = height_m * float(np.cos(np.radians(tilt_deg)))
    assert gauge.height(fr, cal) == pytest.approx(expected, abs=8e-4)


# --- 4. Hold-agreement quorum & LOO surface agreement ---------------------------------------------


def test_setup_quorum_refuses_single_outlier_height_disagreement_and_skips_invalid_contacts(monkeypatch):
    """When 3 planned holds read but one (+14.3 mm) contradicts a neighbor (-2.4 mm) only 7.0 mm away,
    quorum fails closed; an extra touch with missing/non-finite contact is skipped rather than
    disabling the agreement check."""
    ex, _, events, placed = _make_executor(monkeypatch, warmup_holds=3)
    planned = [
        np.array([-0.0286, -0.0058]),
        np.array([-0.0356, -0.0052]),
        np.array([-0.0299, 0.0117]),
    ]
    touches = [
        {"xy": [-0.0356, -0.0052], "contact": [-0.0356, -0.0052, 0.0143], "method": "wrist gauge"},
        {"xy": [-0.0286, -0.0058], "contact": [-0.0286, -0.0058, -0.0024], "method": "wrist gauge"},
        {"xy": [-0.0299, 0.0117], "contact": [-0.0299, 0.0117, -0.0026], "method": "wrist gauge"},
    ]
    ex.page_record["touches"] = list(touches)
    ex._patches = {0: np.zeros((10, 3)), 1: np.zeros((10, 3)), 2: np.zeros((10, 3))}

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*disagree in height"):
        ex._check_setup_quorum("s0025", planned, touches)

    assert not placed
    assert ex.page_record["touches"] == []
    assert ex._patches == {}
    assert ex.page_record["refused_surface"]["disagreement_m"] == pytest.approx(0.0167, abs=1e-4)
    assert any("disagree in height" in text for _, _, text in events)

    # One touch with invalid/missing contact must be skipped instead of bypassing pairwise checks.
    touches_with_bad = [{"xy": [0.0, 0.0], "contact": None, "method": "wrist gauge"}, *touches[:2]]
    with pytest.raises(RuntimeError, match=r"holds 1 and 2 disagree in height"):
        ex._check_setup_hold_agreement("s0025", planned, touches_with_bad, 2)


def test_setup_quorum_accepts_valid_dome_and_steep_bottle_holds(monkeypatch):
    """Valid curved holds on a scalp dome (3-of-3 and 2-of-3) and a steep R=33 mm cylinder flank
    (~43 deg chord slope) all pass hold-agreement quorum cleanly."""
    ex, _, _, _ = _make_executor(monkeypatch, warmup_holds=3)
    planned = [np.array([-0.0286, -0.0058]), np.array([-0.0396, -0.0052]), np.array([-0.0299, 0.0117])]

    touches_three = [
        {"xy": [-0.0286, -0.0058], "contact": [-0.0286, -0.0058, -0.0024], "method": "wrist gauge"},
        {"xy": [-0.0396, -0.0052], "contact": [-0.0396, -0.0052, -0.0061], "method": "wrist gauge"},
        {"xy": [-0.0299, 0.0117], "contact": [-0.0299, 0.0117, -0.0030], "method": "wrist gauge"},
    ]
    ex._check_setup_quorum("s0025", planned, touches_three)

    touches_two = [
        {"xy": [-0.0286, -0.0058], "contact": [-0.0286, -0.0058, -0.0029], "method": "wrist gauge"},
        {"xy": [-0.0299, 0.0117], "contact": [-0.0299, 0.0117, -0.0043], "method": "wrist gauge"},
    ]
    ex._check_setup_quorum("s0025", planned, touches_two)

    bottle = [
        {"xy": [0.015, 0.0], "contact": [0.015, 0.0, -0.0036], "method": "wrist gauge"},
        {"xy": [0.028, 0.0], "contact": [0.028, 0.0, -0.0156], "method": "wrist gauge"},
    ]
    ex._check_setup_quorum("s0001", [np.array([0.015, 0.0]), np.array([0.028, 0.0])], bottle)


def test_setup_surface_agreement_refuses_loo_outlier_and_is_enforced_by_place_by_holds(monkeypatch):
    """Leave-one-out surface agreement catches wider-spaced single-hold outliers (+19.8 mm at 20 mm
    neighbor gap) and is enforced end-to-end inside `_place_by_holds` during initial placement."""
    ex, ledger, events, _ = _make_executor(monkeypatch, warmup_holds=3)
    base = np.eye(4)
    holds = [
        {"xy": [-0.050, 0.0], "point": np.array([-0.050, 0.0, 0.017])},
        {"xy": [-0.030, 0.0], "point": np.array([-0.030, 0.0, -0.0025])},
        {"xy": [-0.030, 0.020], "point": np.array([-0.030, 0.020, -0.0026])},
    ]
    bad_fit = _SurfaceFit(base, holds, field=None, report={"loo_m": [0.0198, 0.0004, 0.0008]})

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*hold 0 disagrees.*leave-one-out"):
        ex._check_setup_surface_agreement(bad_fit, base)

    assert ex.page_record["touches"] == []
    assert ex.page_record["refused_surface"]["outlier_hold"] == 0
    assert any("leave-one-out" in text for _, _, text in events)

    # Valid holds (max LOO 2.4 mm at 20 mm neighbor gap) pass cleanly.
    good_fit = _SurfaceFit(base, holds, field=None, report={"loo_m": [-0.0016, 0.0024, -0.0009]})
    ex._check_setup_surface_agreement(good_fit, base)

    # End-to-end enforcement inside `_place_by_holds` when `surface_field is None`.
    ex_p = state.bare(ArmExecutor)
    ex_p.arm = "xarm"
    ex_p.camera = base
    ex_p.correction = base
    ex_p.prior_correction = base
    ex_p.page_record = {"source": "constellation", "gauge": [], "touches": [{"xy": [0.0, 0.0]}]}
    ex_p.clock = SimpleNamespace(utc=lambda: 100.0, now=lambda: 100.0)
    ex_p.node = SimpleNamespace(event=lambda *a, **k: None, base_from_world=lambda arm: None)
    ex_p._placing = {"cam": base, "info": {}, "sources": [], "cfg": {}, "warn_m": 0.01, "prior": base,
                     "kept": None, "found": True}
    monkeypatch.setattr(ex_p, "_steady_overhead", lambda: None)
    monkeypatch.setattr(ex_p, "_page_plane", lambda *a, **k: (np.array([0.0, 0.0, 1.0]), 0.0))
    monkeypatch.setattr(ex_p, "_compare_planes", lambda *a, **k: None)
    monkeypatch.setattr(ex_p, "_hold_page", lambda *a, **k: SimpleNamespace(page=base, votes={}, install=lambda s: base))
    monkeypatch.setattr(ex_p, "used", lambda corr=None: base)
    monkeypatch.setattr(ex_p, "_fit_surface", lambda program, b: bad_fit)
    monkeypatch.setattr(ex_p, "_setup_watch", lambda *a, **k: None)

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*leave-one-out"):
        ex_p._place_by_holds({}, ledger, [h["point"] for h in holds])
