"""A limb's constellation: enrolled while it moves, measured while it is still, used at a set-up."""

from __future__ import annotations

import numpy as np
import pytest
from tatbot_session import limb_constellation as lc

SIZES = [0.009, 0.012, 0.015, 0.020]
# The owner's left forearm on 2026-12-16 (mm in the arm base): the wrist-side patch and the elbow-side patch.
LIMB = {197: ([309.8, 64.7, 8.4], 15), 199: ([309.9, 39.7, 22.0], 15), 270: ([300.4, 72.4, 6.0], 9),
        274: ([319.6, 47.6, 10.0], 9), 198: ([484.7, 30.9, 0.1], 15), 273: ([473.2, 47.9, -3.8], 9)}
# A sheet on the table that the overhead also read (421-426), which stays put while the limb moves, and lies below the
# limb's top as anything beside a forearm does.
TABLE = {421: ([150.0, -120.0, -60.0], 12), 422: ([175.0, -120.0, -60.0], 12), 423: ([150.0, -95.0, -60.0], 12),
         426: ([175.0, -95.0, -60.0], 12)}


def _square(center_mm, side_mm):
    h = side_mm / 2000.0
    return np.array([[-h, -h, 0], [-h, h, 0], [h, h, 0], [h, -h, 0]]) + np.asarray(center_mm, float) / 1000.0


def _frame(shift_mm=(0, 0, 0), yaw_deg=0.0, *, hide=(), table=True, noise_mm=0.0, rng=None):
    yaw = np.radians(yaw_deg)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    pivot = np.array([0.40, 0.05, 0.0])
    out = {}
    for m, (c, s) in LIMB.items():
        if m not in hide:
            out[m] = ((_square(c, s) - pivot) @ rot.T + pivot + np.asarray(shift_mm) / 1000.0).tolist()
    for m, (c, s) in (TABLE.items() if table else ()):
        out[m] = _square(c, s).tolist()
    if noise_mm and rng is not None:
        out = {m: (np.asarray(v) + rng.normal(0, noise_mm / 1000.0, (4, 3))).tolist() for m, v in out.items()}
    return out


def _moving_frames(n=40):
    return [_frame((10 * np.sin(i), 15 * np.cos(i / 2), 0), yaw_deg=8 * np.sin(i / 3),
                   hide=((198, 273) if i % 5 == 0 else ())) for i in range(n)]


def _swept_about_the_elbow(n=60, *, flicker=True):
    """The forearm swept about a pivot just past its elbow patch, as a person resting the elbow moves it: the wrist's
    patch ranges ~60 mm, the elbow's ~10 mm. Stickers drop out of frames as the real overhead's do (270 read in a third
    of them, each of the elbow's two missing from some), and a sheet lies on the table by the elbow."""
    pivot = np.array([0.51, 0.03, 0.0])
    near_elbow = {430: ([520.0, 60.0, 0.0], 12), 431: ([540.0, 60.0, 0.0], 12)}
    frames = []
    for i in range(n):
        yaw = np.radians(10 * np.sin(i / 4))
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        hide = set()
        if flicker:
            hide |= {270} if i % 3 else set()
            hide |= ({198} if i % 3 == 0 else set()) | ({273} if i % 4 == 1 else set())
        out = {m: ((_square(c, s) - pivot) @ rot.T + pivot).tolist() for m, (c, s) in LIMB.items() if m not in hide}
        out.update({m: _square(c, s).tolist() for m, (c, s) in near_elbow.items()})
        frames.append(out)
    return frames


def test_enrolling_a_moving_forearm_keeps_its_two_patches_and_leaves_the_table_out():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    assert record["patches"] == [[197, 199, 270, 274], [198, 273]]
    assert record["ends"] == [197, 198] and record["strays"] == [421, 422, 423, 426]
    assert set(record["stickers"]) == {"197", "199", "270", "274", "198", "273"}
    assert record["stickers"]["270"]["edge_m"] == 0.009 and record["stickers"]["198"]["edge_m"] == 0.015
    assert 160.0 < record["span_mm"] < 182.0
    dropped = lc.enroll("forearm:left", _moving_frames(), SIZES, drop=[273])
    assert dropped["patches"] == [[197, 199, 270, 274], [198]] and dropped["dropped"] == [273]


def test_a_sticker_read_under_a_second_id_is_one_sticker():
    frames = _moving_frames()
    for i, frame in enumerate(frames):   # 274 read now and then as 356, in the same place
        if i % 4 == 0:
            frame[356] = frame[274]
    record = lc.enroll("forearm:left", frames, SIZES)
    assert 356 not in record["stickers"] and record["shadows"] == [356] and 356 not in record["strays"]
    assert record["patches"] == [[197, 199, 270, 274], [198, 273]]


def test_enrolling_nothing_in_view_says_where_to_put_the_limb():
    with pytest.raises(lc.RefusedError, match="put the limb under it"):
        lc.enroll("forearm:left", [{}, {}], SIZES)


def test_a_forearm_swept_about_its_resting_elbow_enrolls_though_its_stickers_drop_in_and_out():
    record = lc.enroll("forearm:left", _swept_about_the_elbow(), SIZES, limb=True)
    assert record["patches"] == [[197, 199, 270, 274], [198, 273]] and record["ends"] == [197, 198]
    assert record["strays"] == [430, 431]      # beside the elbow, a near constant distance from the wrist, but still
    assert 160.0 < record["span_mm"] < 182.0


def test_a_still_limb_enrolls_by_where_its_stickers_lie_and_motion_only_helps():
    still = lc.enroll("forearm:left", [_frame() for _ in range(10)], SIZES, limb=True)
    assert still["patches"] == [[197, 199, 270, 274], [198, 273]] and still["strays"] == [421, 422, 423, 426]
    elbow = np.array([0.479, 0.039, 0.0])   # the forearm turned about its resting elbow: its patch barely moves
    planted = []
    for i in range(20):
        yaw = np.radians(10.0 * np.sin(i / 3))
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        frame = _frame()
        planted.append({m: ((np.asarray(c) - elbow) @ rot.T + elbow).tolist() if m in LIMB else c
                        for m, c in frame.items()})
    assert max(lc._sticker_travel(planted, m) for m in (198, 273)) < lc.MIN_TRAVEL_M
    assert lc.enroll("forearm:left", planted, SIZES, limb=True)["patches"] == [[197, 199, 270, 274], [198, 273]]
    # The elbow's patch never in view: the table's sheet sits a forearm's length from the wrist's, but lies lower.
    elbow_hidden = [_frame((10 * np.sin(i), 15 * np.cos(i / 2), 0), hide=(198, 273)) for i in range(40)]
    with pytest.raises(lc.RefusedError, match=r"has not read a sticker patch at each end of the limb \(it reads "
                                               r"197, 199, 270, 274 \| 421, 422, 423, 426\): both patches"):
        lc.enroll("forearm:left", elbow_hidden, SIZES, limb=True)
    alone = lc.enroll("scalp", elbow_hidden, SIZES)
    assert alone["patches"] == [[197, 199, 270, 274]] and alone["ends"] == [] and alone["span_mm"] is None
    assert alone["strays"] == [421, 422, 423, 426]


def test_measuring_a_still_limb_keeps_its_stickers_in_its_own_frame_and_the_clear_skin_between_the_patches():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    rng = np.random.default_rng(3)
    measured = lc.measure(record, [_frame(noise_mm=0.3, rng=rng) for _ in range(12)])["measured"]
    assert set(measured["prior"]["stickers"]) == set(record["stickers"]) and max(measured["spread_mm"].values()) < 3.0
    assert 120.0 < measured["clear_mm"] < 160.0   # room for a 35 mm design between the patches
    assert "corners_base" not in measured        # no pose of the limb is kept: wherever it lies, its stickers place it
    ends = [np.mean(measured["prior"]["stickers"][str(m)], axis=0) for m in record["ends"]]
    assert abs(ends[0][1]) < 0.02 and abs(ends[1][1]) < 0.02 and ends[0][0] < 0 < ends[1][0]   # along x, either side


def test_a_measurement_that_misses_a_sticker_or_moves_is_refused_saying_what_to_do():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    with pytest.raises(lc.RefusedError, match="never saw a sticker of the patch 198, 273: turn the limb"):
        lc.measure(record, [_frame(hide=(198, 273)) for _ in range(10)])
    turned = lc.measure(record, [_frame(hide=(199, 273)) for _ in range(10)])["measured"]   # one of each patch will do
    assert turned["unseen"] == [199, 273] and set(turned["prior"]["stickers"]) == {"197", "198", "270", "274"}
    assert turned["clear_mm"] > 100
    with pytest.raises(lc.RefusedError, match="keep the limb still"):
        lc.measure(record, [_frame((3 * i, 0, 0)) for i in range(10)])


def _forearm_on_a_table(moved=None):
    """A forearm as a 40 mm round skin along the limb's axis, its stickers flat on it at the owner's sticker places,
    on a table 50 mm below its stickers; `moved` carries it all anywhere. (corners frames, skin points) in metres."""
    moved = np.eye(4) if moved is None else moved
    a, b = np.array([0.310, 0.056]), np.array([0.479, 0.039])
    axis = (b - a) / np.linalg.norm(b - a)

    def skin_z(xy):
        off = (np.asarray(xy) - a) @ np.array([-axis[1], axis[0]])
        return -0.030 + np.sqrt(np.clip(0.040 ** 2 - off ** 2, 0.0, None))

    corners = {}
    for m, (c, side) in LIMB.items():
        xy = np.array(c[:2]) / 1000.0
        corners[m] = _square([*(xy * 1000.0), skin_z(xy) * 1000.0], side)
    gx, gy = np.meshgrid(np.arange(0.24, 0.56, 0.001), np.arange(-0.04, 0.13, 0.001))
    xy = np.c_[gx.ravel(), gy.ravel()]
    off = (xy - a) @ np.array([-axis[1], axis[0]])
    on_skin = np.abs(off) < 0.039
    points = np.r_[np.c_[xy[on_skin], skin_z(xy[on_skin])], np.c_[xy[~on_skin], np.full((~on_skin).sum(), -0.04)]]
    move = lambda p: np.asarray(p) @ moved[:3, :3].T + moved[:3, 3]   # noqa: E731
    return [{m: move(c).tolist() for m, c in corners.items()} for _ in range(8)], move(points)


def test_a_limbs_prior_is_its_own_wherever_it_lies_and_its_stickers_sit_on_its_skin():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    frames, points = _forearm_on_a_table()
    here = lc.measure(record, frames, points_base=points)["measured"]["prior"]
    assert here["coverage"] > 0.95 and all(abs(r) < 1.5 for r in here["sticker_rise_mm"].values())
    assert abs(here["surface_shift_mm"]) < 1.0
    raised = lc.measure(record, frames, points_base=points + [0.0, 0.0, 0.0025])["measured"]["prior"]   # depth 2.5 mm high
    assert abs(raised["surface_shift_mm"] + 2.5) < 1.0 and all(abs(r) < 1.5 for r in raised["sticker_rise_mm"].values())
    # Turn, shift, and pitch about the forearm's transverse axis (an armrest slope): the same upward-facing crown gives
    # the same prior; rolling around the limb's axis before measuring intentionally turns a new crown up toward +z.
    a0, b0 = np.array([0.310, 0.056, 0.0]), np.array([0.479, 0.039, 0.0])
    y_arm = np.cross([0.0, 0.0, 1.0], (b0 - a0) / np.linalg.norm(b0 - a0))
    skew = np.array([[0.0, -y_arm[2], y_arm[1]], [y_arm[2], 0.0, -y_arm[0]], [-y_arm[1], y_arm[0], 0.0]])
    turn, tilt = np.radians(25.0), np.radians(10.0)
    r_pitch = np.eye(3) + np.sin(tilt) * skew + (1.0 - np.cos(tilt)) * (skew @ skew)
    moved = np.eye(4)
    moved[:3, :3] = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]) @ r_pitch
    moved[:3, 3] = [0.05, -0.03, 0.01]
    frames, points = _forearm_on_a_table(moved)
    there = lc.measure(record, frames, points_base=points)["measured"]["prior"]
    for m, c in here["stickers"].items():
        assert np.allclose(c, there["stickers"][m], atol=1e-4)
    for x, y in [(-0.04, 0.0), (0.0, 0.01), (0.03, -0.012)]:   # the skin between the patches, either way
        assert abs(lc.surface_at(here["surface"], x, y) - lc.surface_at(there["surface"], x, y)) < 0.001


def test_the_limbs_frame_takes_its_up_from_the_skin_not_the_stickers_rough_normals():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    frames, points = _forearm_on_a_table()
    rng = np.random.default_rng(7)
    rough = []
    for frame in frames:   # each sticker's corners 2 mm off in depth, as the overhead lifts them: its normal leans
        rough.append({m: (np.asarray(c) + np.c_[np.zeros((4, 2)), rng.normal(0, 0.002, 4)]).tolist()
                      for m, c in frame.items()})
    clean = lc.measure(record, frames, points_base=points)["measured"]["prior"]
    noisy = lc.measure(record, rough, points_base=points)["measured"]["prior"]
    assert noisy["coverage"] > 0.95
    for x, y in [(-0.04, 0.0), (0.0, 0.01), (0.03, -0.012)]:
        assert abs(lc.surface_at(clean["surface"], x, y) - lc.surface_at(noisy["surface"], x, y)) < 0.0015


def _curved_limb_scene(radius=0.036, pitch_deg=-7.4, centre=(0.40, 0.05, -0.025), *, noise_m=0.0, seed=1,
                       arc=(-31.0, 95.0)):
    """A curved cylinder limb seen from an off-vertical overhead (default arc [-31, +95] deg) above a horizontal table."""
    pitch = np.radians(pitch_deg)
    u = np.array([np.cos(pitch), 0.0, np.sin(pitch)])
    z_crown = np.array([-np.sin(pitch), 0.0, np.cos(pitch)])
    y_lat = np.array([0.0, 1.0, 0.0])
    c0 = np.asarray(centre, float)
    n_theta = max(140, int(round(140 * radius / 0.036)))
    aa, tt = np.meshgrid(np.linspace(-0.12, 0.12, 160), np.radians(np.linspace(arc[0], arc[1], n_theta)))
    cyl = (c0 + aa.ravel()[:, None] * u + radius * np.sin(tt.ravel())[:, None] * y_lat
           + radius * np.cos(tt.ravel())[:, None] * z_crown)
    tx, ty = np.meshgrid(np.linspace(0.25, 0.55, 50), np.linspace(-0.08, 0.18, 50))
    points = np.vstack([cyl, np.c_[tx.ravel(), ty.ravel(), np.full(tx.size, c0[2] - radius - 0.004)]])
    if noise_m > 0.0:
        rng = np.random.default_rng(seed)
        points = points + np.c_[np.zeros((len(points), 2)), rng.normal(0.0, noise_m, len(points))]

    def sticker(along_m, angle_deg, side_m):
        ang = np.radians(angle_deg)
        n_s = np.sin(ang) * y_lat + np.cos(ang) * z_crown
        t_s = np.cos(ang) * y_lat - np.sin(ang) * z_crown
        c, h = c0 + along_m * u + radius * n_s, side_m / 2.0
        return np.array([c - h * u - h * t_s, c - h * u + h * t_s, c + h * u + h * t_s, c + h * u - h * t_s])

    return points, c0, u, y_lat, z_crown, sticker


def test_a_still_limbs_up_does_not_tilt_when_a_flank_sticker_enters_or_leaves_the_record():
    """On a noisy curved forearm seen from an off-vertical overhead, adding or dropping flank stickers keeps the
    limb frame's up (`z`) anchored on the unbiased skin crown (< 2 deg spread) while keeping its origin at (a + b) / 2."""
    points, c0, _u, _y_lat, z_crown, sticker = _curved_limb_scene(noise_m=0.0015, seed=1)
    all_corners = {
        199: sticker(-0.088, 5.0, 0.015), 197: sticker(-0.088, 53.0, 0.015),
        270: sticker(-0.069, 67.0, 0.009), 274: sticker(-0.070, 31.0, 0.009),
        198: sticker(+0.088, 5.0, 0.015), 273: sticker(+0.075, 29.0, 0.009),
        271: sticker(+0.062, 48.0, 0.009),
    }

    subsets = ([[197, 199, 270], [198]], [[197, 199], [198]], [[199], [198]],
               [[197], [198]], [[270], [198]], [[197, 199, 270, 274], [198, 273, 271]])
    pages = []
    for patches in subsets:
        sub = {m: all_corners[m] for p in patches for m in p}
        a, b = (np.mean([sub[m].mean(axis=0) for m in p], axis=0) for p in patches)
        frame = lc.limb_frame(patches, sub, points)
        assert float(np.linalg.norm(frame[:3, 3] - 0.5 * (a + b))) < 1e-9
        pr = lc.prior(patches, sub, points)
        bfl, _, _ = lc.register(pr, sub)
        pages.append(lc.page_frame(pr, bfl))

    d_normal = np.degrees(np.arccos(np.clip(pages[0][:3, 2] @ pages[1][:3, 2], -1.0, 1.0)))
    d_x = np.degrees(np.arccos(np.clip(pages[0][:3, 0] @ pages[1][:3, 0], -1.0, 1.0)))
    assert d_normal < 1.0 and d_x < 1.0

    normals = [pg[:3, 2] for pg in pages]
    assert max(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))) for a in normals for b in normals) < 2.0
    for pg in pages:
        assert np.degrees(np.arccos(np.clip(pg[:3, 2] @ z_crown, -1.0, 1.0))) < 2.0

    # Rolling the limb before measuring turns a new skin crown up toward +z: z follows that new upward-facing skin.
    roll = np.radians(15.0)
    r_roll = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(roll), -np.sin(roll)], [0.0, np.sin(roll), np.cos(roll)]])
    rolled_pts = (points - c0) @ r_roll.T + c0
    rolled_corners = {m: (c - c0) @ r_roll.T + c0 for m, c in all_corners.items()}
    rolled_z = lc.limb_frame([[197, 199], [198]], {m: rolled_corners[m] for m in (197, 198, 199)}, rolled_pts)[:3, 2]
    assert np.degrees(np.arccos(np.clip(rolled_z @ z_crown, -1.0, 1.0))) < 2.0


def test_flank_sticker_chord_slope_bias_does_not_corrupt_pitched_curved_limb_normal():
    """When one end patch sits on a steep flank of a pitched limb, the sticker chord slope (b[2] - a[2]) / xh_norm
    differs from the true limb pitch by > 6 deg; initialising slope_x from the skin corridor keeps z within 1.5 deg."""
    cases = (
        (0.036, -15.0, (0.40, 0.05, -0.025), (67.0, 5.0)),
        (0.070, -15.0, (0.40, 0.05, -0.060), (67.0, 5.0)),
        (0.070, +20.0, (0.40, 0.05, -0.060), (67.0, 0.0)),
        (0.080, -10.0, (0.40, 0.05, -0.070), (67.0, 5.0)),
    )
    for radius, pitch_deg, centre, angles in cases:
        points, _c0, _u, _y_lat, z_crown, sticker = _curved_limb_scene(
            radius=radius, pitch_deg=pitch_deg, centre=centre, noise_m=0.0015, seed=2, arc=(-31.0, 95.0),
        )
        corners = {1: sticker(-0.070, angles[0], 0.012), 2: sticker(0.070, angles[1], 0.012)}
        a, b = corners[1].mean(axis=0), corners[2].mean(axis=0)
        chord_deg = float(np.degrees(np.arctan2(b[2] - a[2], np.hypot(b[0] - a[0], b[1] - a[1]))))
        assert abs(chord_deg - pitch_deg) > 6.0
        frame = lc.limb_frame([[1], [2]], corners, points)
        err_deg = float(np.degrees(np.arccos(np.clip(frame[:3, 2] @ z_crown, -1.0, 1.0))))
        assert err_deg < 1.5
        assert float(np.linalg.norm(frame[:3, 3] - 0.5 * (a + b))) < 1e-9


def test_a_noisy_tilted_flat_surface_keeps_its_midpoint_and_unbiased_normal():
    """A laterally tilted flat board under 1.5-2.0 mm depth noise keeps its origin at (a + b) / 2 and
    recovers its true tilted normal without height-cap flattening bias."""
    r, p = np.radians(15.0), np.radians(5.0)
    n_flat = np.array([np.sin(p), -np.sin(r), np.cos(r) * np.cos(p)])
    n_flat /= np.linalg.norm(n_flat)
    gx, gy = np.meshgrid(np.arange(0.24, 0.56, 0.0015), np.arange(0.005, 0.095, 0.0015))
    xy = np.c_[gx.ravel(), gy.ravel()]
    z_clean = -(n_flat[0] * (xy[:, 0] - 0.40) + n_flat[1] * (xy[:, 1] - 0.05)) / n_flat[2]
    tx, ty = np.meshgrid(np.arange(0.20, 0.60, 0.003), np.arange(-0.15, 0.25, 0.003))
    t = np.c_[tx.ravel(), ty.ravel()]
    t = t[np.abs(t[:, 1] - 0.05) > 0.045]

    def flat_sticker(xc, yc, side=0.015):
        h = side / 2.0
        q = np.array([[xc - h, yc - h], [xc - h, yc + h], [xc + h, yc + h], [xc + h, yc - h]])
        return np.c_[q, -(n_flat[0] * (q[:, 0] - 0.40) + n_flat[1] * (q[:, 1] - 0.05)) / n_flat[2]]

    corners = {1: flat_sticker(0.31, 0.05), 2: flat_sticker(0.49, 0.05)}
    mid = 0.5 * (corners[1].mean(axis=0) + corners[2].mean(axis=0))
    for seed, noise_m in ((101, 0.0015), (102, 0.002)):
        rng = np.random.default_rng(seed)
        pts = np.vstack([np.c_[xy, z_clean + rng.normal(0.0, noise_m, len(z_clean))],
                         np.c_[t, np.full(len(t), -0.06) + rng.normal(0.0, noise_m, len(t))]])
        frame = lc.limb_frame([[1], [2]], corners, pts)
        err_deg = float(np.degrees(np.arccos(np.clip(frame[:3, 2] @ n_flat, -1.0, 1.0))))
        assert err_deg < 1.0
        assert float(np.linalg.norm(frame[:3, 3] - mid)) < 1e-9


def test_elevated_off_axis_clutter_does_not_hijack_the_limbs_crown():
    """Elevated clutter beside the forearm inside the corridor is rejected without tilting z, while keeping origin at
    (a + b) / 2."""
    base, c0, _u, _y_lat, z_crown, sticker = _curved_limb_scene()
    corners = {199: sticker(-0.088, 5.0, 0.015), 197: sticker(-0.088, 53.0, 0.015), 198: sticker(+0.088, 5.0, 0.015)}
    a = np.mean([corners[197].mean(axis=0), corners[199].mean(axis=0)], axis=0)
    b = corners[198].mean(axis=0)
    mid = 0.5 * (a + b)
    top = c0 + 0.036 * z_crown
    for dy, dz, width in ((0.05, 0.015, 0.02), (-0.045, 0.010, 0.02), (0.03, 0.020, 0.015)):
        bx, by = np.meshgrid(np.arange(0.37, 0.43, 0.001), np.arange(top[1] + dy - width / 2, top[1] + dy + width / 2, 0.001))
        pts = np.vstack([base, np.c_[bx.ravel(), by.ravel(), np.full(bx.size, top[2] + dz)]])
        frame = lc.limb_frame([[197, 199], [198]], corners, pts)
        assert np.degrees(np.arccos(np.clip(frame[:3, 2] @ z_crown, -1.0, 1.0))) < 1.5
        assert float(np.linalg.norm(frame[:3, 3] - mid)) < 1e-9


def test_thick_limb_opposite_flank_patches_keep_unbiased_skin_normal():
    """On thick limbs (R = 66-90 mm) with patches on opposite flanks, the chord midpoint sits 25-36 mm under the skin;
    skin-corridor alignment and vertical window recentering keep z within 2 deg of the crown normal and origin at mid."""
    for radius, angles in ((0.066, (-45.0, 60.0)), (0.075, (-30.0, 75.0)),
                           (0.080, (-50.0, 50.0)), (0.090, (65.0, -40.0))):
        points, _c0, _u, _y_lat, z_crown, sticker = _curved_limb_scene(
            radius=radius, pitch_deg=-7.4, centre=(0.40, 0.05, -0.060), noise_m=0.0015, seed=3, arc=(-70.0, 95.0),
        )
        corners = {1: sticker(-0.085, angles[0], 0.015), 2: sticker(0.085, angles[1], 0.015)}
        mid = 0.5 * (corners[1].mean(axis=0) + corners[2].mean(axis=0))
        frame = lc.limb_frame([[1], [2]], corners, points)
        assert float(np.linalg.norm(frame[:3, 3] - mid)) < 1e-9
        assert np.degrees(np.arccos(np.clip(frame[:3, 2] @ z_crown, -1.0, 1.0))) < 2.0


def test_gentle_dome_falls_back_to_midpoint_and_unbiased_symmetric_normal():
    """A gentle dome (R = 150 mm, curvature below CROSS_CURVATURE_MIN) falls back cleanly to (a + b) / 2 and an
    unbiased symmetric plane normal without crown snapping."""
    radius = 0.150
    c0 = np.array([0.40, 0.05, -0.14])
    gx, gy = np.meshgrid(np.arange(0.24, 0.56, 0.0015), np.arange(-0.04, 0.14, 0.0015))
    xy = np.c_[gx.ravel(), gy.ravel()]
    r2 = (xy[:, 0] - c0[0]) ** 2 + (xy[:, 1] - c0[1]) ** 2
    z_dome = c0[2] + np.sqrt(np.clip(radius ** 2 - r2, 0.0, None))
    rng = np.random.default_rng(5)
    pts = np.c_[xy, z_dome + rng.normal(0.0, 0.001, len(z_dome))]

    def dome_sticker(xc, yc, side=0.015):
        h = side / 2.0
        q = np.array([[xc - h, yc - h], [xc - h, yc + h], [xc + h, yc + h], [xc + h, yc - h]])
        zq = c0[2] + np.sqrt(np.clip(radius ** 2 - (q[:, 0] - c0[0]) ** 2 - (q[:, 1] - c0[1]) ** 2, 0.0, None))
        return np.c_[q, zq]

    for y_off in (0.0, 0.025):
        corners = {1: dome_sticker(0.32, 0.05 + y_off), 2: dome_sticker(0.48, 0.05 + y_off)}
        a, b = corners[1].mean(axis=0), corners[2].mean(axis=0)
        mid = 0.5 * (a + b)
        detected = lc._skin_crown(pts, a, b)
        assert detected is not None and not detected[2]
        frame = lc.limb_frame([[1], [2]], corners, pts)
        n_true = np.array([0.0, y_off, np.sqrt(radius ** 2 - y_off ** 2)]) / radius
        assert float(np.linalg.norm(frame[:3, 3] - mid)) < 1e-9
        assert np.degrees(np.arccos(np.clip(frame[:3, 2] @ n_true, -1.0, 1.0))) < 2.0


def _turned_and_tilted():
    turn, pitch, roll = np.radians(-35.0), np.radians(8.0), np.radians(12.0)
    moved = np.eye(4)
    moved[:3, :3] = (np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
                     @ np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
                     @ np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]))
    moved[:3, 3] = [-0.04, 0.06, 0.02]
    return moved


def test_any_two_stickers_in_view_place_the_measured_limb_and_say_where_the_hidden_ones_are():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    frames, points = _forearm_on_a_table()
    prior = lc.measure(record, frames, points_base=points)["measured"]["prior"]
    moved = _turned_and_tilted()
    later, _ = _forearm_on_a_table(moved)
    in_view = {m: np.asarray(later[0][m]) for m in (199, 198)}       # one from each end; the rest turned away
    base_from_limb, rms, used = lc.register(prior, in_view)
    assert used == [198, 199] and rms < 1e-4
    hidden = lc.hidden_stickers(prior, base_from_limb, in_view)
    assert set(hidden) == {197, 270, 273, 274}
    for m, c in hidden.items():
        assert np.allclose(c, later[0][m], atol=5e-4)               # where they are, unseen
    assert lc.register(prior, {199: in_view[199]}) is None           # one sticker alone does not place it


def test_a_measured_limbs_page_lies_on_its_skin_midway_through_the_clear_stretch():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    frames, points = _forearm_on_a_table()
    prior = lc.measure(record, frames, points_base=points)["measured"]["prior"]
    frames_now, _ = _forearm_on_a_table(_turned_and_tilted())
    base_from_limb, _, _ = lc.register(prior, {int(m): np.asarray(c) for m, c in frames_now[0].items()})
    page = lc.page_frame(prior, base_from_limb)
    assert np.allclose(page[:3, :3].T @ page[:3, :3], np.eye(3), atol=1e-9)
    assert abs(page[:3, 0] @ base_from_limb[:3, 2]) < 1e-9 and page[:3, 2] @ base_from_limb[:3, 2] > 0.999
    in_limb = np.linalg.inv(base_from_limb) @ page[:, 3]
    near = max(np.asarray(prior["stickers"][str(m)])[:, 0].max() for m in (197, 199, 270, 274))
    far = min(np.asarray(prior["stickers"][str(m)])[:, 0].min() for m in (198, 273))
    assert abs(in_limb[0] - (near + far) / 2) < 1e-6 and abs(in_limb[1]) < 1e-9
    assert abs(in_limb[2] - lc.surface_at(prior["surface"], in_limb[0], 0.0)) < 1e-6   # on the skin


def test_a_set_up_places_the_measured_limb_guards_its_hidden_stickers_and_starts_the_skin_from_it():
    from tatbot_session import state
    from tatbot_session.constellation import ConstellationReference
    from tatbot_session.executor_page import _PageMixin

    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    frames, points = _forearm_on_a_table()
    record = lc.measure(record, frames, points_base=points)
    later, _ = _forearm_on_a_table(_turned_and_tilted())     # the limb moved since: no pose of it was kept
    in_view = {m: np.asarray(later[0][m]) for m in (197, 199, 198)}
    ex, said = state.bare(_PageMixin), []
    ex.event, ex.stack = (lambda _kind, text, *_a: said.append(text)), {"page": {}}

    measured = ex._measured_limb(record, in_view, resetup=False)
    assert measured is not None and said[-1].startswith("the limb's measured prior places the page: stickers 197, "
                                                         "198, 199 fit it to 0.0 mm rms; 270, 273, 274 out of view")
    cam = _PageMixin._first_page_frame(measured, in_view, (197, 198))
    ref = ConstellationReference(dict(in_view))
    ex._limb_prior = _PageMixin._limb_on_page(measured, ref, cam)

    hidden = np.linalg.inv(cam) @ np.r_[np.mean(later[0][273], axis=0), 1.0]   # sticker 273, no camera reading it
    over_it = {"ops": [{"op": "stroke", "id": "s0001", "points_m": [[hidden[0] - 0.001, hidden[1]],
                                                                    [hidden[0] + 0.001, hidden[1]]]}]}
    ex._limb_prior, kept = None, ex._limb_prior
    ex._refuse_strokes_on_stickers(over_it, ref, cam)                # unseen and unmeasured, the guard cannot know it
    ex._limb_prior = kept
    with pytest.raises(RuntimeError, match="stroke s0001 overlaps fiducial sticker 273"):
        ex._refuse_strokes_on_stickers(over_it, ref, cam)
    clear = {"ops": [{"op": "stroke", "id": "s0001", "points_m": [[-0.005, 0.0], [0.005, 0.0]]}]}
    ex._refuse_strokes_on_stickers(clear, ref, cam)                  # the page's middle is the clear skin

    site = ex._measured_site_prior()
    assert site is ex._measured_site_prior()                         # fitted once a page
    across = ex._limb_prior[1][:2, 1]                                # the limb's across, on the page
    middle, aside = site.evaluate(np.array([[0.0, 0.0], 0.02 * across]), np.array([0, 0, 0, 0, 1.0]))
    assert abs(middle) < 0.001                                       # the page lies on the skin
    assert abs((middle - aside) - (0.040 - np.sqrt(0.040 ** 2 - 0.02 ** 2))) < 0.0015   # the 40 mm round of the arm
    ex._limb_prior = None
    assert ex._measured_site_prior() is None


def test_a_watch_learns_a_limb_by_itself_and_measures_it_once_it_holds_still(tmp_path):
    frames, points = _forearm_on_a_table()
    still = {m: np.asarray(c) for m, c in frames[0].items()}
    still.update({m: _square(c, side) for m, (c, side) in TABLE.items()})   # a sheet on the table beside it
    watch, measures, said = lc.LimbWatch("forearm:left", SIZES, limb=True, store=tmp_path), [], []

    def skin():
        measures.append(len(measures))
        return points

    def visit(start_s, seconds, *, moving=False, arm_at_rest=True):
        out = []
        for i in range(int(seconds * 3)):          # the overhead's 3 frames a second
            t = start_s + i / 3
            shift = np.array([0.012 * np.sin(i), 0.008 * np.cos(i), 0.0]) if moving else np.zeros(3)
            watch.add_frame(t, {m: c + (shift if m in LIMB else 0.0) for m, c in still.items()})
            watch.add_rest(t, arm_at_rest)
            out.append(watch.step(t, skin, on_measuring=said.append))
        return out

    assert watch.step(0.0, skin)["state"] == "looking"
    moving = visit(0.0, 3.0, moving=True)
    assert moving[-1]["state"] == "settling" and moving[-1]["note"] == "hold still a moment"
    assert moving[-1]["stickers"] == [197, 198, 199, 270, 273, 274]   # the table's sheet stayed put: not the limb's
    away = visit(3.0, 3.0, arm_at_rest=False)
    assert away[-1]["state"] == "settling" and away[-1]["note"].startswith("waiting for the robot's arm") and not measures
    ready = visit(6.0, 3.0)
    assert ready[-1]["state"] == "ready" and ready[-1]["measured"] and measures == [0]   # measured once, then kept
    assert said[0]["state"] == "measuring" and ready[-1]["coverage"] > 0.9
    assert lc.load("forearm:left", tmp_path)["measured"]["prior"]["coverage"] > 0.9
    assert watch.step(30.0, skin)["state"] == "looking"                 # the limb gone from under the camera


def test_a_set_up_uses_the_enrolled_stickers_and_waits_for_a_missing_end():
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    seen, pair, missing = lc.setup_view(record, _frame(hide=(198, 273)))
    assert set(seen) == {197, 199, 270, 274} and pair == () and missing == [[198, 273]]
    seen, pair, missing = lc.setup_view(record, _frame(hide=(197,)))
    assert 421 not in seen and pair == (199, 198) and missing == []


def test_the_store_keeps_one_record_a_site(tmp_path):
    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    path = lc.save(record, tmp_path)
    assert path.name == "forearm-left.json" and lc.load("forearm:left", tmp_path)["ends"] == [197, 198]
    assert lc.forget("forearm:left", tmp_path) and lc.load("forearm:left", tmp_path) is None
    assert not lc.forget("forearm:left", tmp_path)


class _Setup:
    """The executor's share _enrolled_patches uses: a clock the overhead reads advance, events, a stop."""

    LIMB_PATCH_WAIT_S = 60.0

    def __init__(self, views):
        self.views, self.said = iter(views), []
        self.clock = type("Clock", (), {"t": 0.0, "now": lambda c: c.t})()

    def event(self, _kind, text, *_a):
        self.said.append(text)

    def stopping(self):
        return False

    def _capture_constellation_overhead(self, *_a, **_k):
        self.clock.t += 1.2
        return {int(m): np.asarray(c) for m, c in next(self.views).items()}


def test_a_set_up_on_an_enrolled_limb_waits_for_its_other_end_and_leaves_strays_out():
    from tatbot_session.executor_page import _PageMixin

    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    near = {int(m): np.asarray(c) for m, c in _frame(hide=(198, 273)).items()}
    setup = _Setup([_frame(hide=(198, 273)), _frame()])
    clustered, pair = _PageMixin._enrolled_patches(setup, record, {}, set(), SIZES, near)
    assert pair == (197, 198) and set(clustered) == {197, 199, 270, 274, 198, 273}
    assert setup.said[0].startswith("waiting for the limb's other sticker patch: the overhead sees 197, 199, 270, 274 "
                                    "but none of 198, 273")
    assert setup.said[-1] == "sticker patches in view: 197, 198, 199, 270, 273, 274, the page between 197 and 198"

    stranger = {500: _square([300, 50, 0], 15).tolist(), 501: _square([480, 40, 0], 15).tolist()}
    setup = _Setup([stranger] * 100)
    with pytest.raises(RuntimeError, match="is this another person's limb"):
        _PageMixin._enrolled_patches(setup, record, {"limb_patch_wait_s": 4.0}, set(), SIZES, stranger)


@pytest.mark.parametrize("flags", [(False, False), (True, True)], ids=["first", "after-a-move"])
def test_a_bumped_limb_is_set_up_again_from_both_its_ends(flags, monkeypatch):
    """A forearm with one 15 mm sticker at the wrist and one 12 mm at the elbow, 174 mm apart: the nearest cluster is
    the wrist's alone, and the overhead's two stickers never made a page after a bump (2026-12-26)."""
    from types import SimpleNamespace

    from tatbot_session import state
    from tatbot_session.constellation import ConstellationReference, scan_cluster
    from tatbot_session.executor_page import _PageMixin

    ends = {198: _square([0, 0, 0], 15), 199: _square([174, 0, 0], 12)}
    bumped = {m: c + [0.02, -0.03, 0.0] for m, c in ends.items()}
    record = {"site": "forearm:left", "patches": [[198], [199]],
              "stickers": {"198": {"edge_m": 0.015}, "199": {"edge_m": 0.012}}}
    assert set(scan_cluster(bumped, "forearm_medium", [0.128, 0.172], SIZES, None, limb=True)[0]) == {198}

    class ViewsError(Exception):
        """Reached the wrist views: the stickers they go to."""

    ex = state.bare(_PageMixin)
    ex.node, ex.camera, ex.overhead = SimpleNamespace(), np.eye(4), np.eye(4)
    ex._constellation_ref, ex._constellation_anchor, ex._limb_prior = ConstellationReference(ends), None, None
    ex.event = lambda *_a: None
    ex._constellation_fiducial_cfg = lambda: ({198, 199, 272}, SIZES, 0.012)
    ex._enrolled_constellation = lambda _program: record
    ex._clear_overhead_for_setup = lambda _ledger: None
    ex._capture_constellation_overhead = lambda *_a, **_k: bumped

    def views(_cam, clustered, *_a, **_k):
        raise ViewsError(sorted(clustered))

    ex._scan_constellation_views = views
    program = {"placement": {"site": "forearm:left"}, "page": {"size_m": [0.128, 0.172]}}
    with pytest.raises(ViewsError) as went:
        ex._scan_constellation_page(program, {}, "forearm_medium", *flags, None)
    assert went.value.args[0] == [198, 199]


def test_a_bumped_limb_with_one_sticker_in_view_waits_for_another():
    from tatbot_session.executor_page import _PageMixin

    record = lc.enroll("forearm:left", _moving_frames(), SIZES)
    one = {197: np.asarray(_frame()[197])}
    setup = _Setup([_frame(hide=(198, 273))])
    clustered, pair = _PageMixin._enrolled_patches(setup, record, {}, set(), SIZES, one, resetup=True)
    assert set(clustered) == {197, 199, 270, 274} and pair == ()     # one end's stickers carry the page it had
    assert "none of 198, 273" in setup.said[0] and setup.said[-1] == "sticker patches in view: 197, 199, 270, 274"
    with pytest.raises(RuntimeError, match="none of the limb's patch 198, 273"):
        _PageMixin._enrolled_patches(_Setup([one] * 9), record, {"limb_patch_wait_s": 4.0}, set(), SIZES, one,
                                     resetup=True)


def test_the_owner_side_command_enrolls_measures_shows_and_forgets(tmp_path, monkeypatch):
    import argparse
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    from tatbot_cli import ros_constellation as rc

    monkeypatch.setattr(lc, "STORE", tmp_path)
    reads = iter([_moving_frames(), [_frame(hide=(198, 273))] * 3])
    monkeypatch.setattr(rc, "collect", lambda seconds, allowed, bodies=None: next(reads))
    monkeypatch.setattr(rc, "collect_still", lambda seconds, allowed, repo: _forearm_on_a_table())

    def run(action, **kw):
        return rc.run(argparse.Namespace(action=action, site=kw.get("site", "forearm:left"), seconds=None,
                                         drop=kw.get("drop", "")), repo)

    enrolled = run("enroll")
    assert enrolled["ok"] and enrolled["record"]["ends"] == [197, 198] and enrolled["record"]["strays"] == [421, 422, 423, 426]
    measured = run("measure")
    assert measured["ok"] and measured["record"]["measured"]["clear_mm"] > 100
    assert measured["record"]["measured"]["prior"]["coverage"] > 0.95
    status = run("status")
    now = status["sites"]["forearm:left"]["now"]["patches"]
    assert now[0]["in_view"] == [197, 199, 270, 274] and now[1]["in_view"] == []
    assert run("forget")["forgot"] and not run("forget")["forgot"]
    assert run("measure")["code"] == rc.EXIT_GATE      # nothing enrolled any more
    assert run("enroll", site="")["code"] == rc.EXIT_USAGE



def test_a_watch_of_a_head_is_ready_once_its_one_patch_is_enrolled(tmp_path):
    """A head's stickers are one patch with no prior to measure: the watch measured it over and over, and the
    kiosk's chip said "Learning the shape…" for good (2026-12-22)."""
    watch, corners = lc.LimbWatch("scalp", SIZES, limb=False, store=tmp_path), _frame(hide=(198, 270, 273, 274))

    def skin():
        raise AssertionError("nothing of a head is measured")

    for i in range(12):
        watch.add_frame(i / 3, corners)
        watch.add_rest(i / 3, True)
        last = watch.step(i / 3, skin)
    assert last["state"] == "ready" and not last["measured"] and len(last["patches"]) == 1
