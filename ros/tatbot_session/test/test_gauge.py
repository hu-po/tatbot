"""The wrist gauge's fit (tatbot_session.gauge): one pen tip fixed in the camera's frame and frames whose paper
planes turn by the tool's +-2 deg, as the trips of 2026-10-03 did; the contacts fit to zero, the trips in the air
read their own heights."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_session import gauge


def _turned(n, deg):
    axis = np.cross(n, [1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    a = np.radians(deg)
    return n * np.cos(a) + np.cross(axis, n) * np.sin(a) + axis * (axis @ n) * (1 - np.cos(a))


def test_the_fit_puts_the_contacts_at_zero_and_reads_the_air_trips():
    rng = np.random.default_rng(0)
    n0 = np.array([-0.727, 0.243, -0.642])
    n0 /= np.linalg.norm(n0)
    end = np.array([-0.018, 0.007, 0.160])        # the cone's end in the camera frame
    pen = end + np.outer(rng.uniform(0.0, 0.03, 4000), n0) + rng.normal(0.0, 0.0015, (4000, 3)) * [1, 1, 0]
    truth = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.003, 0.006, 0.010, 0.016]
    frames = []
    for k, h in enumerate(truth):
        n = _turned(n0, 2.0 if k % 2 else -2.0)
        lowest = pen[np.argmin(pen @ n0)]
        c = lowest - (h + 0.0025) * n + rng.normal(0.0, 0.00005, 3)   # the cone's end 2.5 mm over a contact
        frames.append(gauge.Frame(pen + rng.normal(0.0, 0.0002, pen.shape), c, n, 0.0004))
    cal, heights = gauge.fit(frames)
    assert cal["contacts"] == 6
    np.testing.assert_allclose(heights, truth, atol=4e-4)
    assert gauge.height(frames[8], cal) == pytest.approx(0.010, abs=4e-4)


def test_a_fitted_gauge_finds_a_pen_of_any_colour_on_its_axis():
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    z = np.full((h, w), 0.200)                          # the paper, square to the camera
    pen = (np.abs(u - 320) <= 20) & (v >= 240) & (v <= 400)
    z[pen] = 0.12 + (v[pen] - 240) * 0.0002             # a pink pen leaning toward the paper
    colour = np.full((h, w, 3), 230, np.uint8)
    colour[pen] = (140, 65, 235)
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    raw = np.round(z / 0.0001).astype(np.uint16)
    pts = np.stack([(u[pen] - 320) / f * z[pen], (v[pen] - 240) / f * z[pen], z[pen]], axis=1)
    m, a = gauge._axis(pts)
    a = a if a[2] > 0 else -a
    cal = {"cone_end_cam_m": (m + np.percentile((pts - m) @ a, 99.5) * a).tolist(), "axis_cam": a.tolist()}
    assert gauge.measure(raw, colour, meta) is None     # no fitted cone: no colour marks a cartridge
    frame = gauge.measure(raw, colour, meta, cal)
    assert frame is not None and len(frame.pen) >= 100
    np.testing.assert_allclose(frame.n, [0.0, 0.0, -1.0], atol=1e-3)
    assert frame.c[2] == pytest.approx(0.200, abs=2e-4)
    assert np.max(gauge._along(frame.pen, cal)[1]) < gauge.AXIS_M


def test_an_empty_grip_reads_no_pen_points_where_a_seated_one_reads_enough():
    """A run with no cartridge fitted read 0 of 100 points where the seated one read 652 (2026-11-24); the hold said
    only that it made out no pen and paper."""
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    z = np.full((h, w), 0.200)
    pen = (np.abs(u - 320) <= 20) & (v >= 240) & (v <= 400)
    z[pen] = 0.12 + (v[pen] - 240) * 0.0002
    colour = np.full((h, w, 3), 230, np.uint8)
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    raw = np.round(z / 0.0001).astype(np.uint16)
    empty = np.full((h, w), 0.200 / 0.0001, np.uint16)
    pts = np.stack([(u[pen] - 320) / f * z[pen], (v[pen] - 240) / f * z[pen], z[pen]], axis=1)
    m, a = gauge._axis(pts)
    a = a if a[2] > 0 else -a
    cal = {"cone_end_cam_m": (m + np.percentile((pts - m) @ a, 99.5) * a).tolist(), "axis_cam": a.tolist()}
    need = round(100 * (h * w) / gauge.FULL_FRAME_PX)
    assert gauge.pen_points(raw, colour, meta, cal)[0] >= need
    assert gauge.pen_points(empty, colour, meta, cal) == (0, need)
    shots = ([colour] * 2, [empty] * 2, meta)
    assert gauge.WristGauge._why_none(shots, cal) == (
        f"the depth shows 0 of the {need} points the pen needs on its axis: is a cartridge in the machine?")
    assert gauge.WristGauge._why_none(([colour], [raw], meta), cal) == ""       # the pen is there
    assert gauge.WristGauge._why_none(None, cal) == "" and gauge.WristGauge._why_none(shots, {"off": 0.0}) == ""


def test_pink_silicone_is_a_surface_beside_a_print_standing_off_it():
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    z = np.full((h, w), 0.200)
    pen = (np.abs(u - 320) <= 20) & (v >= 240) & (v <= 400)
    z[pen] = 0.12 + (v[pen] - 240) * 0.0002
    colour = np.full((h, w, 3), (166, 181, 232), np.uint8)   # practice skin's peach (BGR), S ~73
    colour[pen] = (60, 50, 190)                              # a red-inked cartridge
    stripe = (u < 100) & ~pen
    z[stripe] = 0.190                                        # a violet print 10 mm proud of the skin...
    colour[stripe] = (200, 40, 120)                          # ...too saturated to be surface
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    pts = np.stack([(u[pen] - 320) / f * z[pen], (v[pen] - 240) / f * z[pen], z[pen]], axis=1)
    m, a = gauge._axis(pts)
    a = a if a[2] > 0 else -a
    cal = {"cone_end_cam_m": (m + np.percentile((pts - m) @ a, 99.5) * a).tolist(), "axis_cam": a.tolist()}
    frame = gauge.measure(np.round(z / 0.0001).astype(np.uint16), colour, meta, cal)
    assert frame is not None and frame.c[2] == pytest.approx(0.200, abs=2e-4)


def test_only_what_the_depth_puts_on_the_paper_is_paper():
    h, w, f = 120, 160, 100.0
    z = np.full((h, w), 0.200)
    z[40:60, 70:90] = 0.150                              # a black pen 50 mm over the paper
    z[80:90, 20:30] = 0.0                                # and a hole in the depth
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 80.0, "ppy": 60.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 80.0], [0.0, f, 60.0], [0.0, 0.0, 1.0]]}}
    paper = gauge.Frame(np.zeros((1, 3)), np.array([0.0, 0.0, 0.200]), np.array([0.0, 0.0, -1.0]), 0.0)
    seen = gauge.on_paper(np.round(z / 0.0001).astype(np.uint16), meta, paper, (h, w, 3), close_px=3, trim_px=3)
    assert seen[10, 10] and seen[50, 110] and not seen[50, 80] and not seen[40, 70] and not seen[85, 25]


def _forearm_frame(radius_m: float | None, mat_m: float | None = None, clear: bool = False, tool_m: float = 0.002):
    """A depth frame of skin 150 mm from the camera, flat or a forearm of `radius_m` (its axis along the image's v,
    its crest at u = 320), and a pen leaning in from above whose tip stands 12 mm over the crest; with `mat_m`, a
    mat that far under the crest past the skin's edges (a raised holder); `clear`, a pen the depth does not read;
    `tool_m`, the tool's radius (a pen's 2 mm; a wide end's, as pale as the skin)."""
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    dx = (u - 320.0) / f
    z = np.full((h, w), 0.150)
    if radius_m is not None:
        for _ in range(8):   # the ray (dx z, dy z, z) on the cylinder z = z0 + R - sqrt(R^2 - x^2)
            z = 0.150 + radius_m - np.sqrt(np.maximum(radius_m ** 2 - (dx * z) ** 2, 0.0))
        z[np.abs(dx * z) > 0.95 * radius_m] = 0.0 if mat_m is None else 0.150 + mat_m
    tip, back = np.array([0.0, 0.0, 0.138]), np.array([0.0, -0.03, 0.095])
    for s in np.linspace(0.0, 1.0, 400):   # the pen: discs of 2 mm along its axis, nearest wins
        p = tip + s * (back - tip)
        pu, pv, rad = 320.0 + f * p[0] / p[2], 240.0 + f * p[1] / p[2], f * tool_m / p[2]
        disc = (u - pu) ** 2 + (v - pv) ** 2 <= rad ** 2
        z[disc] = 0.0 if clear else np.where((z[disc] == 0) | (z[disc] > p[2]), p[2], z[disc])
    colour = np.full((h, w, 3), 210, np.uint8)
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    axis = (tip - back) / np.linalg.norm(tip - back)
    cal = {"cone_end_cam_m": (tip - 0.001 * axis).tolist(), "axis_cam": axis.tolist(), "tip_cam_m": tip.tolist(),
           "offset_m": 0.0}
    return np.round(z / 0.0001).astype(np.uint16), colour, meta, cal


def test_on_a_forearm_the_curved_gauge_reads_the_skin_under_the_tip_where_a_plane_misses_it():
    """One plane through the gauge's skin on a 40 mm-radius forearm sits under the skin at the tip and puts the pen
    too high over it, so a ride would go too deep; the quadric over the same skin reads the 12 mm there."""
    raw, colour, meta, cal = _forearm_frame(0.040)
    plane = gauge.measure(raw, colour, meta, cal)
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert plane is not None and local is not None and len(local.patch) > gauge.CURVED_MIN_POINTS
    assert gauge.height(plane, cal) - 0.012 > 0.002                      # the plane: 2.5 mm too far (a ride too deep)
    # a quadric over +-40 mm of a 40 mm radius misses its quartic: 0.2 mm short, the pen that much shallower
    assert -0.00025 < gauge.height(local, cal) - 0.012 < 0.0
    np.testing.assert_allclose(local.n, [0.0, 0.0, -1.0], atol=0.01)     # the crest's normal, toward the camera


def test_on_a_flat_page_the_curved_gauge_reads_what_the_plane_does():
    raw, colour, meta, cal = _forearm_frame(None)
    plane = gauge.measure(raw, colour, meta, cal)
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert plane.patch is None and gauge.height(plane, cal) == pytest.approx(0.012, abs=1e-4)
    assert gauge.height(local, cal) == pytest.approx(gauge.height(plane, cal), abs=5e-5)


def test_on_a_raised_holder_the_curved_gauge_reads_the_skin_not_the_mat_beside_it():
    """A skin pinned over a holder of 50 mm radius whose crest stands 50 mm over the mat (2026-10-08): the mat fills
    the image box past the skin's edges, and window glare left half the skin's pixels unread: then most of the box
    was mat, and a fit over all of it read the mat (62 mm here). Only the surface within SUPPORT_M of the tip is read."""
    raw, colour, meta, cal = _forearm_frame(0.050, mat_m=0.050)
    skin = (raw >= 1490) & (raw < 1900)                  # nearer than the mat, past the pen
    raw[skin & (np.random.default_rng(0).random(raw.shape) < 0.5)] = 0
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert local is not None and gauge.height(local, cal) == pytest.approx(0.012, abs=2.5e-4)
    np.testing.assert_allclose(local.n, [0.0, 0.0, -1.0], atol=0.01)


def test_a_clear_nozzle_the_depth_misses_is_read_at_its_fitted_place_only_when_asked():
    """A clean 3RL's clear nozzle read 0-63 depth points against lit silicone where 100 are needed (2026-10-24), and
    a fifth of a set-up's holds read nothing. With fitted_pen the fitted pen stands for it: the same height as a pen
    the depth shows, no pen points (a fit never pools them), and nothing without a fitted tip."""
    raw, colour, meta, cal = _forearm_frame(0.040, clear=True)
    seen = gauge.measure(*_forearm_frame(0.040)[:3], cal, curved=True)
    assert gauge.measure(raw, colour, meta, cal, curved=True) is None
    fitted = gauge.measure(raw, colour, meta, cal, curved=True, fitted_pen=True)
    assert fitted is not None and len(fitted.pen) == 0
    assert gauge.height(fitted, cal) == pytest.approx(gauge.height(seen, cal), abs=1e-4)
    untipped = {key: value for key, value in cal.items() if key != "tip_cam_m"}
    assert gauge.measure(raw, colour, meta, untipped, fitted_pen=True) is None


def test_pen_confirmed_persists_across_mid_run_resetups():
    """Once a run has seen the pen on its axis, a fresh setup (empty page_record) still allows fitted_pen fallback."""
    from types import SimpleNamespace

    ex = SimpleNamespace(page_record={"gauge": []})
    g = gauge.WristGauge(ex)
    assert not g._pen_confirmed([None, None])          # never seen yet: empty mount still refused
    assert g._pen_confirmed([object(), None])          # first setup saw the pen
    ex.page_record = {"gauge": []}                     # mid-run re-setup resets page_record
    assert g._pen_confirmed([None, None])              # run still remembers pen was confirmed


def test_a_wide_ends_wall_is_the_tool_and_its_axis_runs_through_a_hole():
    """2026-11-27: the removal wand's first hold read 0 of the 100 points a pen needs: its axis runs through its
    ring's hole, and its end stood 190 mm from the camera, past a pen's 170. Its frames put 840 points between 3 and
    12 mm of the axis by its end."""
    rng = np.random.default_rng(0)
    axis, tip = np.array([-0.72, -0.24, 0.65]), np.array([-0.033, -0.006, 0.192])
    axis /= np.linalg.norm(axis)
    x = np.cross(axis, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    turn, along = rng.uniform(0.0, 2.0 * np.pi, 2000), rng.uniform(-0.015, 0.0, 2000)
    wall = tip + np.outer(along, axis) + 0.0092 * (np.outer(np.cos(turn), x) + np.outer(np.sin(turn), y))
    wand = {"cone_end_cam_m": (tip - 0.0043 * axis).tolist(), "axis_cam": axis.tolist(), "tip_cam_m": tip.tolist(),
            "end_radius_m": 0.009}
    pen = {key: value for key, value in wand.items() if key != "end_radius_m"}
    assert gauge._on_pen(wall, *gauge._along(wall, wand), wand).sum() > 1000
    assert gauge._on_pen(wall, *gauge._along(wall, pen), pen).sum() == 0          # read as a pen: nothing on its axis
    room = wall + 0.05 * np.array([0.0, 0.0, 1.0])                                # as far off the axis, behind the tip
    assert gauge._on_pen(room, *gauge._along(wall, wand), wand).sum() == 0


def test_a_wide_end_over_a_forearm_reads_the_skin_past_its_ring_and_none_of_its_own_body():
    """A pale 9 mm tool over a forearm: its body is the skin's colour, and the skin its ring hides and smears is left
    out a ring's radius farther than a pen's."""
    radius = 0.009
    raw, colour, meta, cal = _forearm_frame(0.040, tool_m=radius)
    cal = {**cal, "end_radius_m": radius, "body_radius_m": 0.012}
    seen, need = gauge.pen_points(raw, colour, meta, cal)
    assert seen >= need
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert local is not None and local.core_m == pytest.approx(gauge.CORE_M + radius)
    assert gauge.height(local, cal) == pytest.approx(0.012, abs=5e-4)
    d = local.patch - local.c
    lateral = np.linalg.norm(d - np.outer(d @ local.n, local.n), axis=1)
    assert lateral.min() > local.core_m - 0.0005   # about the plane's foot; measured here about the quadric's
    about = gauge.ring(local)
    d = about - local.c
    lateral = np.linalg.norm(d - np.outer(d @ local.n, local.n), axis=1)
    assert len(about) > 100 and lateral.min() > local.core_m - 0.0005 and lateral.max() < local.core_m + gauge.RING_M
    pen = gauge.measure(*_forearm_frame(0.040)[:3], _forearm_frame(0.040)[3], curved=True)
    assert pen.core_m == gauge.CORE_M and gauge.ring(pen).shape[0] > 0           # a pen's ring as before: 8-20 mm


def _wide_hold_frame(height_m: float, *, radius_m: float = 0.025, body_m: float = 0.035,
                     tip_z_m: float = 0.195, mat_m: float | None = None, empty: bool = False):
    """A synthetic depth frame of a wide, long-tip tool (tip_z_m > PEN_NEAR_M) held `height_m` over flat or raised
    skin, with the tool's wall on a cylinder of `radius_m` around its axis and a pale body of `body_m`."""
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    dx, dy = (u - 320.0) / f, (v - 240.0) / f
    skin_z = tip_z_m + height_m
    z = np.full((h, w), skin_z)
    if mat_m is not None:
        # A 50 mm radius forearm crest standing `mat_m` above the mat beside it.
        r_arm = 0.050
        for _ in range(8):
            z = skin_z + r_arm - np.sqrt(np.maximum(r_arm ** 2 - (dx * z) ** 2, 0.0))
        z[np.abs(dx * z) > 0.95 * r_arm] = skin_z + mat_m
    tip = np.array([0.0, 0.0, tip_z_m])
    axis = np.array([0.0, 0.55, 0.8351646544245033])
    axis /= np.linalg.norm(axis)
    if not empty:
        # Intersect each ray with the end wall (last 30 mm) and the next 40 mm of wider pale body.
        rays = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
        ray_dot = rays @ axis
        d_perp = rays - ray_dot[..., None] * axis
        o_perp = -tip - float((-tip) @ axis) * axis
        a_q = np.sum(d_perp * d_perp, axis=-1)
        b_q = 2.0 * np.sum(d_perp * o_perp, axis=-1)
        o2 = float(o_perp @ o_perp)
        for s_lo, s_hi, rad in ((-0.030, 0.0, radius_m), (-0.070, -0.030, body_m)):
            disc = b_q * b_q - 4.0 * a_q * (o2 - rad * rad)
            hit = (disc > 0.0) & (a_q > 1e-12)
            t = np.where(hit, (-b_q - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * np.maximum(a_q, 1e-12)), 0.0)
            pts = t[..., None] * rays
            s_val = (pts - tip) @ axis
            on_cyl = hit & (t > 0.04) & (s_val >= s_lo) & (s_val <= s_hi)
            z = np.where(on_cyl & ((z == 0.0) | (t < z)), t, z)
    colour = np.full((h, w, 3), 210, np.uint8)
    meta = {"depth_units_m": 0.0001, "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    cal = {"cone_end_cam_m": tip.tolist(), "axis_cam": axis.tolist(), "tip_cam_m": tip.tolist(), "offset_m": 0.0,
           "end_radius_m": radius_m, "body_radius_m": body_m}
    return np.round(z / 0.0001).astype(np.uint16), colour, meta, cal


@pytest.mark.parametrize(("radius_m", "height_m"), [(0.025, 0.018), (0.025, 0.055), (0.034, 0.018)])
def test_elevated_wide_end_reads_flat_skin(radius_m, height_m):
    raw, colour, meta, cal = _wide_hold_frame(height_m, radius_m=radius_m)
    seen, need = gauge.pen_points(raw, colour, meta, cal)
    assert seen >= need
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert local is not None and local.core_m == pytest.approx(gauge.CORE_M + radius_m)
    assert gauge.height(local, cal) == pytest.approx(height_m, abs=5e-4)


@pytest.mark.parametrize(("radius_m", "height_m", "max_error_mm"), [
    (0.025, 0.035, 1.0),   # +0.93 mm: the quadric extrapolates across the excluded 33 mm core.
    (0.034, 0.035, 2.3),   # +2.24 mm with a 42 mm core on the same 50 mm radius crest.
    (0.025, 0.010, 1.1),   # +1.02 mm at low hover with the flanks still in view.
])
def test_wide_end_reads_a_tight_crest_and_excludes_the_mat(radius_m, height_m, max_error_mm):
    mat_m = 0.050
    raw, colour, meta, cal = _wide_hold_frame(height_m, radius_m=radius_m, mat_m=mat_m)
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert local is not None
    mat_z = cal["tip_cam_m"][2] + height_m + mat_m
    assert local.patch[:, 2].max() < mat_z - meta["depth_units_m"]
    assert abs(gauge.height(local, cal) - height_m) * 1000 <= max_error_mm


@pytest.mark.parametrize("height_m", [0.005, 0.010])
@pytest.mark.parametrize("empty", [False, True], ids=["tool", "empty"])
def test_low_flat_hover_has_no_skin_behind_the_apparent_wall(height_m, empty):
    # Flat skin enters the tilted wall band. Its median depth is the plane itself, leaving no deeper skin to fit.
    raw, colour, meta, cal = _wide_hold_frame(height_m, empty=empty)
    assert gauge.measure(raw, colour, meta, cal, curved=True) is None


def test_empty_grip_at_18_mm_rejects_both_a_wide_end_and_a_needle_pen():
    raw_empty, colour_empty, meta_empty, cal_empty = _wide_hold_frame(0.018, radius_m=0.025, body_m=0.035, empty=True)
    assert gauge.pen_points(raw_empty, colour_empty, meta_empty, cal_empty)[0] == 0
    assert gauge.measure(raw_empty, colour_empty, meta_empty, cal_empty, curved=True) is None
    pen_cal = {k: v for k, v in cal_empty.items() if k not in ("end_radius_m", "body_radius_m")}
    assert gauge.pen_points(raw_empty, colour_empty, meta_empty, pen_cal)[0] == 0
    assert gauge.measure(raw_empty, colour_empty, meta_empty, pen_cal, curved=True) is None
    # And a needle pen without end_radius_m keeps the PEN_NEAR_M = 0.170 m cut unchanged.
    far_axis = np.array([cal_empty["tip_cam_m"]])
    assert gauge._on_pen(far_axis, *gauge._along(far_axis, pen_cal), pen_cal).sum() == 0


@pytest.mark.parametrize("radius_m", [None, 0.0, -0.009])
def test_nonpositive_end_radius_keeps_the_needle_mask_and_curved_patch(radius_m):
    raw, colour, meta, pen = _forearm_frame(0.040)
    cal = {**pen, "end_radius_m": radius_m, "distal_wall_radius_m": 0.038}
    assert gauge.end_radius_m(cal) == 0.0
    assert gauge.pen_points(raw, colour, meta, cal) == gauge.pen_points(raw, colour, meta, pen)
    needle = gauge.measure(raw, colour, meta, pen, curved=True)
    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert needle is not None and local is not None
    assert local.core_m == needle.core_m == gauge.CORE_M
    for field in ("pen", "patch", "n", "c", "rms"):
        np.testing.assert_array_equal(getattr(local, field), getattr(needle, field))
    flat, ref = (gauge.measure(raw, colour, meta, c) for c in (cal, pen))
    for field in ("pen", "n", "c", "rms"):
        np.testing.assert_array_equal(getattr(flat, field), getattr(ref, field))
    assert gauge.height(local, cal) == gauge.height(needle, pen)


def _halved(raw, colour, meta):
    """The frame at half its width and height, as a preview stream takes it: every other depth pixel, the colour
    resized, both intrinsics halved."""
    import cv2

    k = np.array(meta["color_intrinsics"]["k"], float)
    k[:2] /= 2
    small = {**meta, "intrinsics": {key: value / 2 for key, value in meta["intrinsics"].items()},
             "color_intrinsics": {"k": k.tolist()}}
    return raw[::2, ::2], cv2.resize(colour, (raw.shape[1] // 2, raw.shape[0] // 2)), small


def test_a_smaller_frame_reads_the_same_hold_with_its_counts_scaled_to_its_size(monkeypatch):
    """The gauge's point counts are a 1280x720 frame's. Halved, the forearm's pen shows 95 depth points, under the 100
    a full-size frame needs, and the hold still reads what the full frame does: the counts and the paper's box scale
    with the frame's pixels. D405-2's 480x270 preview read no hold at the full-size counts (2026-11-18)."""
    raw, colour, meta, cal = _forearm_frame(0.040)
    assert gauge._frame_scale(raw, colour) == pytest.approx((1 / 3, 3 ** -0.5))   # 640x480 of 1280x720
    full = gauge.measure(raw, colour, meta, cal, curved=True)
    small = _halved(raw, colour, meta)
    half = gauge.measure(*small, cal, curved=True)
    assert half is not None and gauge.height(half, cal) == pytest.approx(gauge.height(full, cal), abs=5e-5)
    monkeypatch.setattr(gauge, "FULL_FRAME_PX", small[0].size)   # the full-size counts on the small frame
    assert gauge.measure(*small, cal, curved=True) is None


def test_a_small_top_square_to_the_pen_is_read_along_it_and_a_wall_along_the_pen_is_not():
    """The probe body's top under the upright pen, 3.5 mm inside its edge (2026-10-22): from the sides where the pen
    hides the top, most of what lies near its axis is the body's wall, which runs along the pen; a plane through it
    read the top up to 13 mm low. The top is the densest band along the axis; a wall-filled support reads nothing."""
    rng = np.random.default_rng(1)
    axis = np.array([0.3, -0.2, 0.93])
    axis /= np.linalg.norm(axis)
    tip = np.array([-0.011, 0.006, 0.147])
    cal = {"tip_cam_m": tip.tolist(), "axis_cam": axis.tolist(), "offset_m": 0.0}
    side = np.cross(axis, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    disc = rng.uniform(-0.006, 0.006, (3000, 2))
    disc = disc[np.hypot(*disc.T) < 0.006]
    top = tip + 0.013 * axis + disc[:, :1] * side + disc[:, 1:] * other + rng.normal(0.0, 0.0003, (len(disc), 3))
    wall = (tip + 0.0035 * side + np.outer(rng.uniform(0.013, 0.040, 1500), axis)
            + np.outer(rng.uniform(-0.004, 0.004, 1500), other))
    c, n, spread = gauge._square(np.vstack([top, wall]), cal)
    assert gauge.height(gauge.Frame(top, c, n, spread), cal) == pytest.approx(0.013, abs=3e-4)
    np.testing.assert_allclose(n, -axis)
    assert gauge._square(np.vstack([top[:300], wall]), cal) is None


def test_pooled_depth_is_each_pixels_median_where_most_frames_read_it():
    frames = [np.array([[1000, 0, 2000]], np.uint16), np.array([[1002, 0, 0]], np.uint16),
              np.array([[1100, 1500, 0]], np.uint16), np.array([[1001, 0, 0]], np.uint16),
              np.array([[999, 1500, 2000]], np.uint16)]
    np.testing.assert_array_equal(gauge.pool(frames), [[1001, 0, 0]])   # a pixel read in 2 of 5 is a hole
    np.testing.assert_array_equal(gauge.pool(frames, need=0.4), [[1001, 1500, 2000]])


def test_pooled_depth_is_the_nanmedian_it_replaced_to_the_unit():
    """The sorted pool against its first definition (each read pixel's nanmedian, rounded) over 3, 4 and 5 frames:
    even counts' halves, holes, the deepest readings."""
    def reference(depths, need=0.6):
        stack = np.stack(depths).astype(np.float32)
        read = stack > 0
        stack[~read] = np.nan
        out = np.zeros(stack.shape[1:], np.float32)
        keep = read.mean(axis=0) >= need
        out[keep] = np.nanmedian(stack[:, keep], axis=0)
        return np.round(out).astype(depths[0].dtype)
    rng = np.random.default_rng(7)
    for count in (3, 4, 5):
        for _ in range(20):
            frames = [(rng.integers(0, 3, (30, 40)) > 0) * rng.integers(1, 65535, (30, 40)) for _ in range(count)]
            frames = [f.astype(np.uint16) for f in frames]
            for need in (0.4, 0.6):
                np.testing.assert_array_equal(gauge.pool(frames, need), reference(frames, need))


def test_a_pooled_reading_keeps_every_colour_frame_for_the_prints_markers():
    """A curved hold's frames read in pooled fives: each reading the first colour of its five and their pooled depth,
    and every colour frame kept beside them, which the print's markers are read in (inspect.hold_tip `every`)."""
    colours = [np.full((1, 3, 3), k, np.uint8) for k in range(10)]
    depths = [np.array([[1000 + k, 0, 2000]], np.uint16) for k in range(10)]
    shots = gauge.WristGauge._pooled((colours, depths, {"m": 1}), 5)
    assert [int(c[0, 0, 0]) for c in shots[0]] == [0, 5] and len(shots[1]) == 2 and shots[2] == {"m": 1}
    assert [int(c[0, 0, 0]) for c in shots[3]] == list(range(10))
    flat = (colours[:5], depths[:5], {})
    assert gauge.WristGauge._pooled(flat, 1) is flat                       # unpooled: the frames as taken


# Monk Skin Tone scale swatches 1-10 (sRGB), the scale's published hex values.
MONK = ["f6ede4", "f3e7db", "f7ead0", "eadaba", "d7bd96", "a07e56", "825c43", "604134", "3a312a", "292420"]


def test_the_surface_colour_takes_human_skin_and_a_violet_transfer_on_it():
    """The gauge's surface is not silicone's alone: Monk tones 1-6 in neutral and warm (3000 K-ish) light, and a
    half-strength violet stencil transfer on any of tones 1-9, read as surface; a saturated teal and tone 10 (too dark
    for the value floor) do not."""
    import cv2

    def hsv(rgb):
        return cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0]

    violet = np.array([110.0, 60.0, 140.0])
    for i, swatch in enumerate(MONK, 1):
        rgb = np.array([int(swatch[j:j + 2], 16) for j in (0, 2, 4)], float)
        for gain in ((1.0, 1.0, 1.0), (1.08, 1.0, 0.85)):
            lit = rgb * gain
            if i <= 6:
                assert gauge.surface_colour(hsv(lit)), (i, gain)
            if i <= 9:
                assert gauge.surface_colour(hsv(0.5 * lit + 0.5 * violet)), (i, gain)
    assert not gauge.surface_colour(hsv(np.array([int(MONK[9][j:j + 2], 16) for j in (0, 2, 4)], float)))
    assert not gauge.surface_colour(hsv(np.array([20.0, 170.0, 160.0])))   # a saturated teal


def test_gauge_fit_cli_ignores_non_trip_snapshots_and_sorts_numerically(tmp_path, monkeypatch, capsys):
    """In gauge check mode, touches/ holds both gauge-<k>.npz hold snapshots and <touch>-<trip>.npz
    trip snapshots. `gauge fit` must ignore non-trip snapshots instead of crashing on int('gauge')
    and process trip snapshots in numeric (touch, trip) order."""
    import json

    run = tmp_path / "run"
    touches = run / "touches"
    touches.mkdir(parents=True)
    for stem in ("gauge-0", "gauge-100", "0-1", "0-2", "0-10", "1-1"):
        (touches / f"{stem}.npz").write_bytes(b"")
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"cone_end_cam_m": [0, 0, 0.14], "axis_cam": [0, 0, 1]}))

    loaded = []
    n0 = np.array([0.0, 0.0, -1.0])
    pen = np.column_stack([np.zeros(100), np.zeros(100), np.linspace(0.11, 0.14, 100)])

    def fake_load(npz, cal):
        loaded.append(npz.stem)
        return gauge.Frame(pen, np.array([0.0, 0.0, 0.15]), n0, 0.0002)

    monkeypatch.setattr(gauge, "load_snapshot", fake_load)
    assert gauge.main(["fit", str(run), "--seed", str(seed)]) == 0
    assert loaded == ["0-1", "0-2", "0-10", "1-1"]
    out = capsys.readouterr().out
    assert json.loads(out.strip().splitlines()[-1])["ok"] is True


def test_surface_colour_bgr_matches_opencv_hsv_exactly():
    """`surface_colour_bgr` matches `surface_colour(cv2.cvtColor(bgr, BGR2HSV))` across sampled BGR space."""
    import cv2

    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    hsv_mask = gauge.surface_colour(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    bgr_mask = gauge.surface_colour_bgr(bgr)
    np.testing.assert_array_equal(bgr_mask, hsv_mask)


def test_stride1_curved_roi_gauge_matches_full_frame_for_aligned_and_unaligned_depth():
    """The stride=1 ROI-cropped curved depth gauge matches the uncropped plane+quadric path to sub-10 um
    and sub-0.1 mrad for both aligned-identity and rotated unaligned depth-to-color extrinsics."""
    for aligned in (True, False):
        raw, colour, meta, cal = _forearm_frame(0.045)
        if aligned:
            meta = {**meta, "aligned_to_color": True}
        else:
            th = 0.015
            rot = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
            meta = {**meta, "aligned_to_color": False,
                    "color_from_depth": {"rotation": rot.ravel(order="F").tolist(), "translation_m": [0.002, -0.001, 0.0]}}
        fast = gauge.measure(raw, colour, meta, cal, curved=True)
        pc, uc, vc = gauge._points(raw, meta, colour.shape)
        points, pixels = gauge._frame_scale(raw, colour)
        paper = gauge.surface_colour_bgr(colour)[vc, uc]
        s, off = gauge._along(pc, cal)
        pen = gauge._on_pen(pc, s, off, cal)
        paper &= ~((off < max(gauge.BODY_M, float(cal.get("body_radius_m", 0.0)))) & (s < 0.001))
        pp, bounds, behind = gauge._pen_place(pc, uc, vc, pen, None, meta, gauge.PEN_MIN_POINTS * points)
        u0, u1, v0, v1 = gauge._paper_box(bounds, cal, meta)
        margin = gauge.PAPER_BOX_PX * pixels
        box = (uc > u0 - margin) & (uc < u1 + margin) & (vc > v0 - margin) & (vc < v1 + margin)
        q = gauge._support(pc[paper & box & (pc[:, 2] > behind)], cal, True, None)
        c, n, _, _ = gauge._fit_plane(q)
        ref = gauge._curved(pp, q, c, n, np.asarray(cal["tip_cam_m"], float),
                            gauge.CURVED_MIN_POINTS * points, gauge.CORE_M + gauge.end_radius_m(cal))
        assert fast is not None and ref is not None
        assert abs(gauge.height(fast, cal) - gauge.height(ref, cal)) < 1e-12
        tilt_err = float(np.arctan2(np.linalg.norm(np.cross(fast.n, ref.n)), float(fast.n @ ref.n)))
        assert tilt_err < 1e-12
        assert len(fast.patch) == len(ref.patch)


@pytest.mark.parametrize("oblong", [False, True], ids=["ring", "oblong-housing"])
def test_stride1_curved_roi_gauge_bounds_and_matches_full_frame_for_wide_end(oblong):
    """The cone crop encloses the same wall and reads the same skin as the full frame."""
    if oblong:
        raw, colour, meta, cal = _wide_hold_frame(.018, radius_m=.034, body_m=.038, tip_z_m=.145, mat_m=.050)
        cal.update(end_radius_m=.020, distal_wall_radius_m=.038)
    else:
        raw, colour, meta, cal = _forearm_frame(0.040, tool_m=.009)
        cal.update(end_radius_m=.009, body_radius_m=.012)
    meta = {**meta, "aligned_to_color": True}
    fast = gauge.measure(raw, colour, meta, cal, curved=True)
    pc, uc, vc = gauge._points(raw, meta, colour.shape)
    points, pixels = gauge._frame_scale(raw, colour)
    paper = gauge.surface_colour_bgr(colour)[vc, uc]
    s, off = gauge._along(pc, cal)
    pen = gauge._on_pen(pc, s, off, cal)
    paper &= ~((off < max(gauge.BODY_M, float(cal.get("body_radius_m", 0.0)))) & (s < 0.001))
    pp, bounds, behind = gauge._pen_place(pc, uc, vc, pen, None, meta, gauge.PEN_MIN_POINTS * points)
    u0, u1, v0, v1 = gauge._paper_box(bounds, cal, meta)
    margin = gauge.PAPER_BOX_PX * pixels
    box = (uc > u0 - margin) & (uc < u1 + margin) & (vc > v0 - margin) & (vc < v1 + margin)
    q = gauge._support(pc[paper & box & (pc[:, 2] > behind)], cal, True, None)
    c, n, _, _ = gauge._fit_plane(q)
    ref = gauge._curved(pp, q, c, n, np.asarray(cal["tip_cam_m"], float),
                        gauge.CURVED_MIN_POINTS * points, gauge.CORE_M + gauge.end_radius_m(cal))
    assert fast is not None and ref is not None
    np.testing.assert_array_equal(fast.pen, ref.pen)
    np.testing.assert_array_equal(fast.patch, ref.patch)
    assert abs(gauge.height(fast, cal) - gauge.height(ref, cal)) < 1e-12
    assert float(np.arctan2(np.linalg.norm(np.cross(fast.n, ref.n)), float(fast.n @ ref.n))) < 1e-12
    assert len(fast.patch) == len(ref.patch)



def _tilted_empty_hold(end_m, body_m, tilt_deg, setback_m):
    """First ray intersection with a 50 mm cylinder, 10 mm beyond the tip along the tool axis."""
    raw, colour, meta, cal = _wide_hold_frame(0.010, radius_m=end_m, body_m=body_m, empty=True)
    tip, axis = np.array(cal["tip_cam_m"]), np.array(cal["axis_cam"])
    cal["cone_end_cam_m"] = (tip - setback_m * axis).tolist()
    v, u = np.indices(raw.shape)
    rays = np.stack(((u - 320) / 400, (v - 240) / 400, np.ones_like(u)), axis=-1)
    x = np.array([1., 0., 0.])
    tilt = np.radians(tilt_deg)
    normal = np.cos(tilt) * axis + np.sin(tilt) * x
    across = np.cross(axis, x)
    centre = tip + 0.010 * axis + 0.050 * normal
    n, b = rays @ normal, rays @ across
    a = n * n + b * b
    h = n * (centre @ normal) + b * (centre @ across)
    disc = h * h - a * ((centre @ normal)**2 + (centre @ across)**2 - 0.050**2)
    z = (h - np.sqrt(np.maximum(disc, 0))) / a
    raw = np.rint(np.where((disc > 0) & (z > 0.04) & (z < 0.39), z, 0) / meta["depth_units_m"]).astype(np.uint16)
    return raw, colour, meta, cal


@pytest.mark.parametrize(("end_m", "body_m", "tilt_deg", "setback_m"), [
    pytest.param(.020, .038, 15, 0, id="micrus-pro"),
    pytest.param(.0077, .0195, 27, 0, id="qc-02"),
    pytest.param(.025, .035, 14, 0, id="braun-pl7"),
    pytest.param(.009, .027, 30, .0043, id="datasheet"),
])
def test_tilted_skin_cannot_confirm_an_empty_grip(end_m, body_m, tilt_deg, setback_m):
    raw, colour, meta, cal = _tilted_empty_hold(end_m, body_m, tilt_deg, setback_m)
    if end_m == .020:
        cal["distal_wall_radius_m"] = .038
    assert gauge.pen_points(raw, colour, meta, cal) == (0, 33)
    frames = [gauge.measure(raw, colour, meta, cal, curved=curved) for curved in (False, True)]
    assert frames == [None, None]
    assert not gauge.WristGauge(None)._pen_confirmed(frames)


def test_oblong_housing_reads_axial_wall_and_rejects_the_empty_raised_crest():
    # The pale 34 mm wall and the raised skin have identical colour.
    for empty in (True, False):
        raw, colour, meta, cal = _wide_hold_frame(.018, radius_m=.020 if empty else .034, body_m=.038,
                                                  tip_z_m=.145, mat_m=.050, empty=empty)
        cal.update(end_radius_m=.020, distal_wall_radius_m=.038)
        seen, need = gauge.pen_points(raw, colour, meta, cal)
        if empty:
            assert seen == 0
        else:
            assert seen >= need
        for curved in (False, True):
            frame = gauge.measure(raw, colour, meta, cal, curved=curved)
            if empty:
                assert frame is None
            else:
                assert frame is not None
                # Only the wall contributes pen points. The depth is quantized in 0.1 mm units.
                np.testing.assert_allclose(gauge._along(frame.pen, cal)[1], .034, atol=.0001)
                if curved:
                    assert frame.core_m == pytest.approx(gauge.CORE_M + .020)
                    assert gauge.height(frame, cal) == pytest.approx(.018, abs=.001)


def test_outer_wall_boundary_pixel_is_excluded_by_both_depth_paths(monkeypatch):
    raw, colour, meta, cal = _wide_hold_frame(.010, radius_m=.038, body_m=.038, empty=True)
    tip = [-.0010262226380223852, .0006967274312781255, .1955280092340482]
    cal.update(cone_end_cam_m=tip, tip_cam_m=tip)
    meta["aligned_to_color"] = True
    raw[:] = 0
    raw[240, 404] = 1900   # Exactly end_radius_m + 3 mm using the perpendicular vector.
    assert gauge.pen_points(raw, colour, meta, cal)[0] == 0
    counts = []

    def observe(points, u, v, pen, *args):
        counts.append(pen.sum())

    monkeypatch.setattr(gauge, "_pen_place", observe)
    gauge.measure(raw, colour, meta, cal, curved=True)
    assert counts == [0]


def test_curved_gauge_rejects_outer_mount_edge_step_inside_support():
    """An off-crest wide-end hold whose 40 mm support reaches past a curved skin's edge onto a flat pale mount flange:
    unweighted outer-annulus leverage and inflated MAD let the mount shelf pull the quadric low and stay in the fitted
    patch; inner-ring weighting and seeding keep the tip height accurate and reject the outer mount shelf."""
    h, w, f = 480, 640, 400.0
    v, u = np.mgrid[0:h, 0:w]
    dx, dy = (u - 320.0) / f, (v - 240.0) / f
    x_off, x_edge, z0 = 0.015, 0.028, 0.145

    def skin_z(xw):
        # Smooth convex forearm-like arch dropping ~10 mm by |x_world| = 43 mm.
        t = np.clip(xw / 0.043, -1.2, 1.2)
        return z0 + 0.010 * (0.7 * t ** 2 + 0.3 * t ** 4)

    z_tip_skin = float(skin_z(x_off))
    tip = np.array([0.0, 0.0, z_tip_skin - 0.010])
    z = np.full((h, w), z_tip_skin)
    for _ in range(10):
        z = skin_z(dx * z + x_off)
    x_cam = dx * z
    z_edge = float(skin_z(x_off + x_edge))
    # Flat pale mount flange breaking off the curving flank inside SUPPORT_M = 40 mm.
    z[x_cam > x_edge] = z_edge - 0.002
    z[x_cam < -0.055] = z_edge + 0.0015
    z += np.random.default_rng(7).normal(0.0, 0.0005, z.shape)

    radius_m, body_m = 0.0077, 0.0195
    axis = np.array([0.45, 0.25, np.sqrt(1.0 - 0.45 ** 2 - 0.25 ** 2)])
    rays = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    d_perp = rays - (rays @ axis)[..., None] * axis
    o_perp = -tip - float((-tip) @ axis) * axis
    a_q = np.sum(d_perp * d_perp, axis=-1)
    b_q = 2.0 * np.sum(d_perp * o_perp, axis=-1)
    o2 = float(o_perp @ o_perp)
    for s_lo, s_hi, rad in ((-0.030, 0.0, radius_m), (-0.070, -0.030, body_m)):
        disc = b_q * b_q - 4.0 * a_q * (o2 - rad * rad)
        hit = (disc > 0.0) & (a_q > 1e-12)
        t = np.where(hit, (-b_q - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * np.maximum(a_q, 1e-12)), 0.0)
        s_val = (t[..., None] * rays - tip) @ axis
        on_cyl = hit & (t > 0.04) & (s_val >= s_lo) & (s_val <= s_hi)
        z = np.where(on_cyl & (t < z), t, z)

    raw = np.round(z / 0.0001).astype(np.uint16)
    colour = np.full((h, w, 3), 200, np.uint8)
    meta = {"depth_units_m": 0.0001, "aligned_to_color": True,
            "intrinsics": {"fx": f, "fy": f, "ppx": 320.0, "ppy": 240.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
            "color_intrinsics": {"k": [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]]}}
    cal = {"cone_end_cam_m": tip.tolist(), "axis_cam": axis.tolist(), "tip_cam_m": tip.tolist(),
           "offset_m": 0.0, "end_radius_m": radius_m, "body_radius_m": body_m}

    dzdx = float((skin_z(x_off + 1e-4) - skin_z(x_off - 1e-4)) / 2e-4)
    n_true = np.array([dzdx, 0.0, -1.0])
    n_true /= np.linalg.norm(n_true)
    h_true = float((tip - np.array([0.0, 0.0, z_tip_skin])) @ n_true)

    local = gauge.measure(raw, colour, meta, cal, curved=True)
    assert local is not None
    assert abs(gauge.height(local, cal) - h_true) < 0.0003
    mount_kept = int(np.sum(local.patch[:, 0] > x_edge + 0.0005))
    assert mount_kept < 0.02 * len(local.patch)

