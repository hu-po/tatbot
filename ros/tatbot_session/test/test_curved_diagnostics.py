"""Tests for curved-page diagnostics in ArmExecutor._first_skin and ArmExecutor._page_plane."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_motion.surface import PageSurface, fit_height
from tatbot_session import inspect as ins
from tatbot_session import state
from tatbot_session.constellation import ConstellationReference
from tatbot_session.executor import ArmExecutor


def _sphere_patch(x0: float, y0: float, half_m: float, radius_m: float = 0.083, n: int = 21) -> np.ndarray:
    """Synthetic convex dome patch centered at (x0, y0) in page coordinates (z = sqrt(R^2 - r^2) - R)."""
    xs = np.linspace(x0 - half_m, x0 + half_m, n)
    ys = np.linspace(y0 - half_m, y0 + half_m, n)
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    z = np.sqrt(np.maximum(radius_m**2 - x**2 - y**2, 1e-6)) - radius_m
    return np.column_stack([x, y, z])


def _bare_first_skin_executor(skin, patch: np.ndarray, *, firm: bool = True):
    ex = state.bare(ArmExecutor)
    events: list[tuple[int, str]] = []
    ex.event = lambda kind, text: events.append((kind, text))
    ex._patches = {0: patch}
    ex._firm = lambda _read: firm
    ex._skin_of = lambda _prior, _patch, _point: skin
    ex._hull = lambda _prior, _patch: None
    return ex, events


def test_first_skin_queries_around_touch_xy_and_never_extrapolates_off_patch():
    """Off-origin touch 0 (+40, -6 mm) queries normals inside its measured patch, never at (+/-12, +/-12) mm."""
    seen_xy: list[np.ndarray] = []
    extent = (0.025, -0.020, 0.055, 0.008)

    class RecordingSkin:
        height = SimpleNamespace(extent=extent)

        def normals_page(self, xy):
            arr = np.atleast_2d(np.asarray(xy, float))
            seen_xy.append(arr.copy())
            # Gently sloped (8 deg) inside the patch, violently steep (60 deg) near page origin (0, 0)
            out = []
            for x, y in arr:
                deg = 8.0 if (extent[0] <= x <= extent[2] and extent[1] <= y <= extent[3]) else 60.0
                rad = np.radians(deg)
                out.append([np.sin(rad), 0.0, np.cos(rad)])
            return np.asarray(out, float)

    patch = _sphere_patch(0.040, -0.006, 0.015)
    ex, events = _bare_first_skin_executor(RecordingSkin(), patch)
    read = {"touch": 0, "xy": [0.040, -0.006], "point": patch[len(patch) // 2].tolist()}

    skin = ex._first_skin(np.eye(4), read)
    assert skin is not None
    queried = np.vstack(seen_xy)
    assert np.all((queried[:, 0] >= extent[0] - 1e-12) & (queried[:, 0] <= extent[2] + 1e-12))
    assert np.all((queried[:, 1] >= extent[1] - 1e-12) & (queried[:, 1] <= extent[3] + 1e-12))
    assert np.allclose(np.min(queried, axis=0), [0.028, -0.018], atol=1e-9)
    assert np.allclose(np.max(queried, axis=0), [0.052, 0.006], atol=1e-9)

    assert len(events) == 1
    msg = events[0][1]
    assert "touch 0: its skin turns up to 8.0 deg from the page 12 mm around touch 0" in msg
    assert "from the centre" not in msg
    assert "consider flattening the limb" not in msg


def test_first_skin_clamps_tight_extent_and_uses_neutral_steep_curvature_wording():
    """Patch narrower than 24 mm stays clamped inside extent, and >15 deg uses neutral curvature wording."""
    seen_xy: list[np.ndarray] = []
    # 10 mm x 8 mm extent around (+40, -6) mm
    extent = (0.035, -0.010, 0.045, -0.002)

    class SteepSkin:
        height = SimpleNamespace(extent=extent)

        def normals_page(self, xy):
            arr = np.atleast_2d(np.asarray(xy, float))
            seen_xy.append(arr.copy())
            rad = np.radians(22.5)
            return np.tile([np.sin(rad), 0.0, np.cos(rad)], (len(arr), 1))

    patch = _sphere_patch(0.040, -0.006, 0.005)
    ex, events = _bare_first_skin_executor(SteepSkin(), patch)
    read = {"touch": 0, "xy": [0.040, -0.006], "point": patch[len(patch) // 2].tolist()}

    ex._first_skin(np.eye(4), read)
    queried = np.vstack(seen_xy)
    assert np.all((queried[:, 0] >= extent[0] - 1e-12) & (queried[:, 0] <= extent[2] + 1e-12))
    assert np.all((queried[:, 1] >= extent[1] - 1e-12) & (queried[:, 1] <= extent[3] + 1e-12))
    assert np.allclose(np.min(queried, axis=0), [0.035, -0.010], atol=1e-9)
    assert np.allclose(np.max(queried, axis=0), [0.045, -0.002], atol=1e-9)

    msg = events[0][1]
    assert "22.5 deg" in msg
    assert "steep local curvature (>15 deg)" in msg
    assert "consider flattening the limb" not in msg
    assert "from the centre" not in msg


def test_first_skin_handles_missing_xy_and_real_page_surface():
    """Missing/None read['xy'] falls back safely inside skin.height.extent without extrapolating off-patch."""
    patch = _sphere_patch(0.040, -0.006, 0.015, radius_m=0.083, n=21)
    pt = patch[len(patch) // 2]
    field = fit_height(patch, np.ones(len(patch)), reject_m=0.001)
    skin = PageSurface(np.eye(4), field)
    ex, events = _bare_first_skin_executor(skin, patch)

    # read without 'xy' key
    ex._first_skin(np.eye(4), {"touch": 0, "point": pt.tolist()})
    # read with xy=None
    ex._first_skin(np.eye(4), {"touch": 0, "xy": None, "point": pt.tolist()})
    # skin without height.extent and without xy
    bare_skin = SimpleNamespace(normals_page=lambda xy: np.tile([0.0, 0.0, 1.0], (len(np.atleast_2d(xy)), 1)))
    ex2, events2 = _bare_first_skin_executor(bare_skin, patch)
    ex2._first_skin(np.eye(4), {"touch": 0, "xy": None, "point": pt.tolist()})

    assert len(events) == 2
    for _, msg in events:
        assert "12 mm around touch 0" in msg
        assert "consider flattening the limb" not in msg
    assert "0.0 deg" in events2[0][1]


def _plane_executor(*, curved: bool, constellation: bool):
    ex = state.bare(ArmExecutor)
    events: list[tuple[int, str]] = []
    ex.event = lambda kind, text: events.append((kind, text))
    ex._curved = lambda: curved
    ex._constellation_ref = (
        ConstellationReference({
            416: np.array([[0.37, -0.04, -0.05], [0.38, -0.04, -0.05], [0.38, -0.03, -0.05], [0.37, -0.03, -0.05]]),
            417: np.array([[0.37, 0.08, -0.05], [0.38, 0.08, -0.05], [0.38, 0.09, -0.05], [0.37, 0.09, -0.05]]),
        })
        if constellation
        else None
    )
    ex.stack = {"page": {"height": {}}, "touch": {"fit_tilt": False}}
    ex.page_record = {"touches": [], "gauge": []}
    return ex, events


def test_page_plane_curved_constellation_suppresses_false_disagreement_and_preserves_frame():
    """Curved rim holds spanning 6 mm dome sagitta keep exact numeric base frame and emit no disagreement warning."""
    ex, events = _plane_executor(curved=True, constellation=True)
    cam = np.eye(4)
    cam[:3, 3] = [0.37, 0.04, -0.05]
    # Rim touches with ~6 mm sagitta spread (like real scalp sticker-rim runs)
    offsets_m = [-0.0066, -0.0031, -0.0026, -0.0006]
    contacts = [cam[:3, 3] + np.array([0.040 - 0.005 * i, -0.006, z]) for i, z in enumerate(offsets_m)]
    ex.page_record["touches"] = [{"method": "wrist gauge"} for _ in contacts]

    measured: dict = {}
    normal, d = ex._page_plane(contacts, cam, [], {}, 0.002, measured)

    # Exact numeric equivalence to fuse_heights
    expected = ins.fuse_heights([(f"touch {i}", z, 0.002) for i, z in enumerate(offsets_m)], warn_m=0.002)
    np.testing.assert_allclose(normal, cam[:3, 2], atol=1e-12)
    assert d == pytest.approx(-(float(cam[:3, 2] @ cam[:3, 3]) + expected["offset_m"]), abs=1e-12)
    assert measured["height"]["offset_m"] == pytest.approx(expected["offset_m"], abs=1e-12)
    assert measured["height"]["sigma_m"] == pytest.approx(expected["sigma_m"], abs=1e-12)
    assert measured["height"]["warn"] == []

    texts = [msg for _, msg in events]
    assert len(texts) == 1
    assert "page height " in texts[0]  # scoreboard PAGE_HEIGHT_TEXT compatibility
    assert "curved holds" in texts[0]
    assert "-6.6..-0.6 mm relief" in texts[0]
    assert not any("page height sources disagree" in msg for msg in texts)


def test_page_plane_curved_keeps_overhead_vs_holds_and_non_hold_conflict_warnings():
    """Curved mode still warns when overhead disagrees with curved holds mean or when non-hold sources disagree."""
    cam = np.eye(4)
    cam[:3, 3] = [0.37, 0.04, -0.05]

    # Case 1: curved touches straddling overhead (mean 0 mm, spread 8 mm) -> no warning
    ex1, events1 = _plane_executor(curved=True, constellation=True)
    contacts_straddle = [cam[:3, 3] + np.array([-0.02, 0.0, -0.004]), cam[:3, 3] + np.array([0.02, 0.0, 0.004])]
    ex1.page_record["touches"] = [{"method": "wrist gauge"} for _ in contacts_straddle]
    m1: dict = {}
    ex1._page_plane(contacts_straddle, cam, [("overhead", 0.0, 0.002)], {}, 0.002, m1)
    assert m1["height"]["warn"] == []
    assert not any("page height sources disagree" in msg for _, msg in events1)

    # Case 2: overhead (0 mm) genuinely disagrees with curved holds mean (+8 mm) -> warning fires
    ex2, events2 = _plane_executor(curved=True, constellation=True)
    contacts_high = [cam[:3, 3] + np.array([-0.02, 0.0, 0.007]), cam[:3, 3] + np.array([0.02, 0.0, 0.009])]
    ex2.page_record["touches"] = [{"method": "wrist gauge"} for _ in contacts_high]
    m2: dict = {}
    n2, d2 = ex2._page_plane(contacts_high, cam, [("overhead", 0.0, 0.002)], {}, 0.002, m2)
    expected2 = ins.fuse_heights([("overhead", 0.0, 0.002), ("touch 0", 0.007, 0.002), ("touch 1", 0.009, 0.002)], warn_m=0.002)
    assert d2 == pytest.approx(-(float(n2 @ cam[:3, 3]) + expected2["offset_m"]), abs=1e-12)
    assert any("page height sources disagree:" in msg and "overhead" in msg for _, msg in events2)

    # Case 3: tight overhead sigma (0.5 mm) vs curved holds (+8 mm, 2 mm each) -> curved holds still warned
    ex3, events3 = _plane_executor(curved=True, constellation=True)
    ex3.page_record["touches"] = [{"method": "wrist gauge"} for _ in contacts_high]
    m3: dict = {}
    ex3._page_plane(contacts_high, cam, [("overhead", 0.0, 0.0005)], {}, 0.002, m3)
    assert any("page height sources disagree:" in msg and "curved holds" in msg for _, msg in events3)

    # Case 4: curved page with no contacts yet, non-hold sources disagree (overhead vs wrist depth) -> warning fires
    ex4, events4 = _plane_executor(curved=True, constellation=False)
    m4: dict = {}
    ex4._page_plane([], cam, [("overhead", 0.0, 0.002), ("wrist depth", 0.006, 0.0015)], {}, 0.002, m4)
    assert any("page height sources disagree:" in msg for _, msg in events4)


def test_page_plane_flat_page_still_warns_on_disagreeing_touches():
    """On a flat page, touches disagreeing by > warn_m still emit the flat-plane warning unchanged."""
    ex, events = _plane_executor(curved=False, constellation=False)
    cam = np.eye(4)
    cam[:3, 3] = [0.37, 0.04, -0.05]
    contacts = [cam[:3, 3] + np.array([0.0, 0.0, -0.0035]), cam[:3, 3] + np.array([0.02, 0.0, 0.0035])]
    ex.page_record["touches"] = [{"method": "touch"} for _ in contacts]

    measured: dict = {}
    normal, d = ex._page_plane(contacts, cam, [("overhead", 0.0, 0.002)], {}, 0.002, measured)

    expected = ins.fuse_heights([("overhead", 0.0, 0.002), ("touch 0", -0.0035, 0.002), ("touch 1", 0.0035, 0.002)], warn_m=0.002)
    assert d == pytest.approx(-(float(normal @ cam[:3, 3]) + expected["offset_m"]), abs=1e-12)
    assert any("over the overhead page" in msg for _, msg in events)
    assert any("page height sources disagree:" in msg and "touch 0" in msg and "touch 1" in msg for _, msg in events)
