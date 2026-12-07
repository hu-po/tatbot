"""tatbot_session.curved: the wrist camera's turn (fit_turn, hold_patch) and the check holds' places."""
import numpy as np
import pytest
from tatbot_session import curved, geometry


def _rot(axis, deg):
    return curved.rotation(np.asarray(axis, float) * np.radians(deg))


def test_hold_patch_turns_the_skin_about_the_tip_in_the_cameras_frame():
    tip = np.array([0.0, 0.0, 0.15])
    patch = np.array([[0.02, 0.0, 0.15], [0.0, 0.02, 0.15]])

    class Frame:
        pass
    frame = Frame()
    frame.patch = patch
    base_from_camera, tcp = np.eye(4), np.eye(4)
    tcp[:3, 3] = tip
    plain = curved.hold_patch(frame, {"tip_cam_m": tip.tolist()}, base_from_camera, tcp)
    turned = curved.hold_patch(frame, {"tip_cam_m": tip.tolist()}, base_from_camera, tcp, turn=[0.0, 0.05, 0.0])
    assert np.allclose(plain, patch)
    assert np.allclose(turned - tip, (patch - tip) @ curved.rotation([0.0, 0.05, 0.0]).T)


def test_fit_turn_finds_the_cameras_turn_from_several_setups():
    """Holds over a 40 mm forearm from two setups whose camera stands at other headings; every patch turned by the
    same 40 mrad in the camera's frame. Its part square to the page normal comes back; about the normal, 0."""
    rng = np.random.default_rng(1)
    truth = np.array([0.03, -0.02, 0.025])
    runs = []
    for heading in (0.0, 25.0):
        page = np.eye(4)
        holds = []
        for x, y in ((0.0, 0.0), (-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012)):
            surface = np.array([x, y, np.sqrt(0.04 ** 2 - x ** 2) - 0.04])
            base_from_camera = np.eye(4)   # camera looking down -z at 0.15 m over the tip, turned by heading
            base_from_camera[:3, :3] = _rot([0, 0, 1], heading) @ _rot([1, 0, 0], 180.0)
            tip_base = surface + [0.0, 0.0, 0.010]
            tip_cam = np.array([0.0, 0.0, 0.15])
            base_from_camera[:3, 3] = tip_base - base_from_camera[:3, :3] @ tip_cam
            xy = rng.uniform(-0.025, 0.025, (800, 2)) + [x, y]
            skin = np.c_[xy, np.sqrt(0.04 ** 2 - np.clip(xy[:, 0], -0.039, 0.039) ** 2) - 0.04]
            cam = (skin - base_from_camera[:3, 3]) @ base_from_camera[:3, :3]
            seen = (cam - tip_cam) @ curved.rotation(-truth).T + tip_cam   # what a camera turned by truth reports
            tcp = np.eye(4)
            tcp[:3, 3] = tip_base
            holds.append({"patch_cam": seen + rng.normal(0, 0.0002, seen.shape), "tip_cam": tip_cam,
                          "base_from_camera": base_from_camera, "tcp": tcp, "point": surface})
        runs.append({"page": page, "holds": holds})
    found = curved.fit_turn(runs)
    normal_cam = np.array([0.0, 0.0, -1.0])            # the page normal in these cameras' frames
    square = truth - (truth @ normal_cam) * normal_cam
    assert np.allclose(found, square, atol=0.004)


def _forearm(radius=0.04, half=0.03):
    """A forearm measured out to `half` either side of its crest, and a flat page."""
    from tatbot_motion.surface import HeightField, PageSurface, fit_height

    xy = np.stack(np.meshgrid(np.linspace(-half, half, 31), np.linspace(-0.04, 0.04, 21)), -1).reshape(-1, 2)
    pts = np.c_[xy, np.sqrt(radius ** 2 - xy[:, 0] ** 2) - radius]
    return PageSurface(np.eye(4), fit_height(pts)), PageSurface(np.eye(4), HeightField())


def test_page_to_pixel_puts_print_points_on_the_skin_and_none_where_it_faces_away():
    """A camera 0.15 m over the crest looking down: a flat surface projects as the plane does; on the forearm a
    print point is the lifted skin point's pixel, and past the flank (the skin facing away) there is none."""
    from tatbot_session import inspect as ins

    forearm, flat = _forearm(half=0.039)   # measured round to the flank the last point lies on
    k, dist = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]]), np.zeros(5)
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
    camera[:3, 3] = [0.0, 0.0, 0.15]
    pts = np.array([[0.0, 0.0], [0.012, 0.01], [-0.02, -0.03]])
    assert np.allclose(ins.page_to_pixel(pts, np.eye(4), camera, k, dist, flat),
                       ins.page_to_pixel(pts, np.eye(4), camera, k, dist))
    on_skin = ins.page_to_pixel(pts, np.eye(4), camera, k, dist, forearm)
    lifted = forearm.lift(pts)[0]
    cam = (np.linalg.inv(camera) @ np.c_[lifted, np.ones(3)].T)[:3].T
    assert np.allclose(on_skin, np.c_[600 * cam[:, 0] / cam[:, 2] + 320, 600 * cam[:, 1] / cam[:, 2] + 240])
    side = forearm.chart.to_chart([[0.037, 0.0]])   # the far flank, ~68 deg round: off to the side, ~73 deg + away
    assert not np.isfinite(ins.page_to_pixel(side + [0.012, 0.0], np.eye(4), camera, k, dist, forearm)).all()


def test_grid_to_pixel_cache_matches_page_to_pixel_and_tracks_surface():
    from tatbot_session import inspect as ins

    forearm, _ = _forearm(half=0.035)
    k, dist = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]]), np.zeros(5)
    extent = (-0.02, -0.02, 0.02, 0.02)
    gx, gy = ins.page_grid(extent, 1.0)
    page = np.c_[gx.ravel(), gy.ravel()]
    for dx in (0.0, 0.012):
        cam = np.eye(4)
        cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
        cam[:3, 3] = [dx, -0.005, 0.16]
        expected = ins.page_to_pixel(page, np.eye(4), cam, k, dist, forearm)
        shape, got_page, got_uv = ins._grid_to_pixel(extent, 1.0, np.eye(4), cam, k, dist, forearm)
        assert shape == gx.shape
        np.testing.assert_array_equal(got_page, page)
        np.testing.assert_array_equal(got_uv, expected)
    # Ridden wraps PageSurface with an extra normal offset and must not reuse the plain surface's cache.
    ridden = curved.Ridden(forearm, np.array([[0.0, 0.0]]), np.array([0.005]))
    cam = np.eye(4)
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    cam[:3, 3] = [0.0, 0.0, 0.16]
    _, _, ridden_uv = ins._grid_to_pixel(extent, 1.0, np.eye(4), cam, k, dist, ridden)
    np.testing.assert_array_equal(ridden_uv, ins.page_to_pixel(page, np.eye(4), cam, k, dist, ridden))


def test_foot_gives_the_print_point_and_height_a_point_was_lifted_from():
    forearm, _ = _forearm()
    uv = np.array([[0.011, -0.007]])
    point, _ = forearm.lift(uv, offset_m=0.006)
    where, gap, normal = forearm.foot(point[0])
    assert np.allclose(where, uv[0], atol=1e-4) and gap == pytest.approx(0.006, abs=5e-5)   # the chart's 1 mm grid
    assert np.allclose(normal, forearm.lift(uv)[1][0], atol=1e-3)


# --- rigid fit and skin-depth defaults (curved.rigid_fit, curved.RIGID) ------------------------------------------


def test_a_turned_stencil_is_fitted_with_its_turn_once_the_readings_spread():
    src = np.array([[-0.012, -0.012], [0.012, -0.010], [0.0, 0.014]])
    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    dst = src @ np.array([[c, -s], [s, c]]).T + [0.001, 0.002]
    m = curved.rigid_fit(src, dst, spread_m=0.010)
    assert np.allclose(curved.moved_by(m, src), dst, atol=1e-12)
    near = curved.rigid_fit(src[:2] * 0.1, dst[:2] * 0.1, spread_m=0.010)   # 2.4 mm apart: a slide alone
    assert np.allclose(near[:2, :2], np.eye(2))


def test_rigid_defaults_and_overrides():
    cfg = curved.config({"page": {"surface": {"rigid": {"skin_m": 0.003}}}})
    assert cfg["rigid"]["skin_m"] == 0.003 and cfg["rigid"]["skin_stop_m"] == curved.RIGID["skin_stop_m"]


# --- a human forearm's curve under a small design (the field, its holds, the check gate) ---------------------------


def _arm(radius, taper=0.0, tilt_deg=0.0, axis_deg=0.0):
    """Skin height over the page: a cylinder of `radius` about an axis along page y turned axis_deg, its radius
    tapering by `taper` per metre along it, the axis tilting tilt_deg along the arm."""
    c, s, t = np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg)), np.tan(np.radians(tilt_deg))

    def h(xy):
        xy = np.atleast_2d(xy)
        across, along = c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]
        r = radius * (1.0 + taper * along)
        return np.sqrt(np.maximum(r ** 2 - across ** 2, 0.0)) - radius + t * along
    return h


def _hold(h, xy, rng, bias=0.0):
    """A hold's skin as the wrist camera sees it (curved.fit's input): within 40 mm of the tip, 8 mm about its foot
    left out, on a 40 x 60 mm print, facing a camera 60 mm along the arm and 120 mm up within 60 deg, 0.2 mm noise."""
    tip = np.r_[xy, h(xy)[0] + 0.010]
    g = rng.uniform(-0.04, 0.04, (5000, 2)) + xy
    g = g[(np.abs(g[:, 0]) <= 0.018) & (np.abs(g[:, 1]) <= 0.028)]
    p = np.c_[g, h(g)]
    e = 1e-5
    n = np.c_[-(h(g + [e, 0]) - h(g - [e, 0])) / (2 * e), -(h(g + [0, e]) - h(g - [0, e])) / (2 * e), np.ones(len(g))]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    view = tip + [0.0, -0.06, 0.12] - p
    facing = np.sum(n * view / np.linalg.norm(view, axis=1, keepdims=True), axis=1) > np.cos(np.radians(60.0))
    keep = (np.linalg.norm(p - tip, axis=1) < 0.04) & (np.linalg.norm(g - xy, axis=1) > 0.008) & facing
    p = p[keep][:1500]
    p[:, 2] += rng.normal(0.0, 0.0002, len(p)) + bias
    return {"xy": xy, "point": np.r_[xy, h(xy)[0] + bias], "patch": p, "tip": tip}


@pytest.mark.parametrize("radius, taper, tilt_deg, axis_deg, within", [
    (0.060, 0.0, 0.0, 0.0, 0.00035), (0.045, 3.0, 10.0, 0.0, 0.00035), (0.030, 3.0, 15.0, 20.0, 0.00035),
    (0.030, 0.0, 0.0, 90.0, 0.0006)])   # the camera looking across the arm: the far flank grazing (turn the arm)
def test_five_holds_carry_a_forearms_curve_under_a_30_mm_design(radius, taper, tilt_deg, axis_deg, within):
    """A human forearm (30-60 mm radius, tapering 3%/cm, its axis tilted along the arm, turned on its rest) under a
    30 x 30 mm design on a 40 x 60 mm print: from holds at the drawing's corners and centre (inside the print's clear
    centre) the field lies within 0.35 mm of it with each hold 0.2 mm off at random (0.6 with the camera looking across
    the arm), and readings at the edges' midpoints read it within 0.6 mm by their skin (ring_miss). Noise-free the
    field is within 0.1 mm in every case: the holds are not the limit."""
    h, rng = _arm(radius, taper, tilt_deg, axis_deg), np.random.default_rng(7)
    holds = np.array([[0.0, 0.0], [-0.012, -0.015], [0.012, -0.015], [0.012, 0.015], [-0.012, 0.015]])
    reads = [_hold(h, xy, rng, bias=rng.normal(0.0, 0.0002)) for xy in holds]
    field, report = curved.fit(np.eye(4), reads, bounds=(0.018, 0.028))
    grid = np.stack(np.meshgrid(np.linspace(-0.015, 0.015, 31), np.linspace(-0.015, 0.015, 31)), -1).reshape(-1, 2)
    assert np.max(np.abs(field(grid) - h(grid))) < within
    for xy in [(0.0, -0.015), (0.012, 0.0), (0.0, 0.015), (-0.012, 0.0)]:
        check = _hold(h, np.asarray(xy), rng)
        assert abs(curved.ring_miss(np.eye(4), field, check["patch"], check["point"])) < 0.0006


def test_the_relief_is_reported_along_the_strokes_not_over_the_forearms_flanks_the_holds_see():
    """A 14 x 13 mm heart on a thin forearm (25 mm radius, 3%/cm taper, crest along the drawing): its five holds read
    the skin within ~1 mm of one another, while their skin reaches the arm's flanks, where the field falls 10 mm and
    more. The tiny heart's setups logged 18-24 mm "of relief over the drawing" from that skin's extent where the field
    spanned 0.8 mm along their strokes (2026-10-21). The relief is now the field's along the strokes; the field there
    stays on the skin and within the gauge points' span but for the arm's own curve past the corner holds."""
    h, rng = _arm(0.025, 3.0), np.random.default_rng(3)
    heart = np.array([[-0.007, 0.002], [-0.0035, 0.0065], [0.0, 0.003], [0.0035, 0.0065], [0.007, 0.002],
                      [0.0, -0.0065], [-0.007, 0.002]])
    t = np.linspace(0.0, 1.0, 20)[:, None]
    points = np.concatenate([a + t * (b - a) for a, b in zip(heart[:-1], heart[1:], strict=True)])
    holds = np.array([[0.0, 0.0], [-0.007, -0.0065], [0.007, -0.0065], [0.007, 0.0065], [-0.007, 0.0065]])
    reads = [_hold(h, xy, rng, bias=rng.normal(0.0, 0.0002)) for xy in holds]
    field, report = curved.fit(np.eye(4), reads, bounds=(0.018, 0.028), drawing=points)
    gauged = [r["point"][2] for r in reads]
    assert report["relief_extent_m"] > 0.008 > 0.0015 > report["relief_m"]
    assert report["relief_m"] == pytest.approx(np.ptp(field(points)))
    assert report["gauged_m"] == pytest.approx([min(gauged), max(gauged)], abs=1e-5)   # the fitted camera turn
    assert np.max(np.abs(field(points) - h(points))) < 0.00035
    assert report["drawing_m"][0] > min(gauged) - 0.0005 and report["drawing_m"][1] < max(gauged) + 0.0005
    _, alone = curved.fit(np.eye(4), reads, bounds=(0.018, 0.028))
    assert alone["relief_m"] == alone["relief_extent_m"] == pytest.approx(report["relief_extent_m"])
    assert alone["drawing_m"] is None


def test_a_checks_skin_is_turned_by_the_camera_tilt_the_fit_took_out_of_the_holds():
    """The fit takes the wrist camera's turn out of the holds' skin, about each tip, in the page's frame (camera_tilt);
    a check's skin, seen through the same camera, carries the same turn and is read turned alike (check_miss,
    untilt). Unturned, a live forearm's check stood 0.16 mm higher, and the run refused at 1.01 mm (2026-10-20). Here
    the skin one side of the tip, turned 12 mrad: 0.17 mm off unturned, on the field turned."""
    from tatbot_motion.surface import fit_height

    page = geometry.translation([0.30, 0.10, 0.05])
    page[:3, :3] = _rot([0.0, 0.0, 1.0], 30.0) @ _rot([1.0, 0.0, 0.0], 8.0)
    grid = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 31), np.linspace(-0.03, 0.03, 31)), -1).reshape(-1, 2)
    field = fit_height(np.c_[grid, np.zeros(len(grid))])
    rng, tip, w = np.random.default_rng(0), np.array([0.0, 0.0, 0.010]), np.array([0.0, 0.012])
    side = np.c_[rng.uniform(0.008, 0.020, 400), rng.uniform(-0.005, 0.005, 400), np.zeros(400)]

    def base(local):
        return np.c_[local, np.ones(len(local))] @ page[:3, :].T
    seen, tip_b = base(curved._turned(side, tip, w)), base([tip])[0]
    raw, point = curved.check_miss(page, field, seen, base([[0.0, 0.0, 0.0]])[0])
    turned, _ = curved.check_miss(page, field, seen, base([[0.0, 0.0, 0.0]])[0], tip_b, -w)
    assert raw == pytest.approx(-0.012 * 0.014, abs=3e-5) and abs(turned) < 1e-6 and abs(point) < 1e-9
    assert np.allclose(curved.untilt(page, seen, tip_b, -w), base(side), atol=1e-9)
    assert np.array_equal(curved.untilt(page, seen, None, -w), seen) and np.array_equal(curved.untilt(page, seen, tip_b, None), seen)


# --- a stroke rides the skin its hover read along its own path (skin_along, ride_profile, Ridden) --------------------


def _tilted(surface, uv, skin_of, rng):
    """Skin points (base) over print points uv standing skin_of(uv) (m) off `surface` along its normals, 0.1 mm noise."""
    points, normals = surface.lift(uv)
    return points + (skin_of(uv) + rng.normal(0.0, 0.0001, len(uv)))[:, None] * normals


def _heart_surface():
    """A 25 mm forearm's field under a page turned and raised off the base."""
    from tatbot_motion.surface import PageSurface, fit_height

    h = _arm(0.025, 3.0)
    g = np.stack(np.meshgrid(np.linspace(-0.02, 0.02, 41), np.linspace(-0.02, 0.02, 41)), -1).reshape(-1, 2)
    page = geometry.translation([0.33, 0.02, 0.07])
    page[:3, :3] = _rot([0.0, 0.0, 1.0], 30.0) @ _rot([1.0, 0.0, 0.0], 5.0)
    return PageSurface(page, fit_height(np.c_[g, h(g)]))


@pytest.mark.parametrize("tilt_m", [0.0015, 0.0025])
def test_a_stroke_rides_its_skin_rising_freely_and_going_under_its_plan_at_most_a_millimetre(tilt_m):
    """The tiny heart's skin sank on one lobe against the other under one field (2026-10-21). A 14 mm stroke whose
    skin tilts from -tilt to +tilt along it: the ride follows its rise, goes at most profile_lower_m (1 mm) under the
    plan where it sank. Under profile_setup_m (4 mm) it is ridden, not a move: a 2.35 mm read set the snake's page up
    again at 2 mm and its re-fit tilted the pen into joint_3's limit (2026-10-23)."""
    rigid, rng, surface = curved.RIGID, np.random.default_rng(5), _heart_surface()
    path = np.c_[np.linspace(-0.007, 0.007, 29), np.full(29, 0.002)]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    def skin_of(uv):
        return tilt_m * np.clip(uv[:, 0] / 0.007, -1.0, 1.0)
    uv = np.c_[rng.uniform(-0.010, 0.010, 4000), rng.uniform(-0.002, 0.006, 4000)]
    read = curved.skin_along(surface, _tilted(surface, uv, skin_of, rng), path, rigid["profile_near_m"])
    assert np.isfinite(read).all() and np.allclose(read, skin_of(path), atol=0.0003)
    part, ride = curved.ride_profile(read, arc, 0.0, rigid)
    assert np.nanmax(np.abs(part)) < rigid["profile_setup_m"]
    assert ride.min() == pytest.approx(-rigid["profile_lower_m"], abs=1e-9)
    assert ride[-1] == pytest.approx(tilt_m, abs=0.0004)                      # the rise followed
    assert np.all(np.abs(np.diff(ride)) <= rigid["profile_slope"] * np.diff(arc) + 1e-9)
    assert np.all(ride >= np.maximum(part, -rigid["profile_lower_m"]) - 1e-9)   # never under the skin, clamped


def test_where_the_hover_read_no_skin_the_stroke_rides_as_before_and_never_lower():
    """Half a stroke inside the hover's blind 8 mm: its skin read under the field on the half seen goes under the plan
    there, at most a millimetre; the unread half rides the ring's ride (the fallback, never under the plan), and the
    change between them is raised to profile_slope, so no step goes into the skin. No skin read at all: no profile."""
    rigid, rng, surface = curved.RIGID, np.random.default_rng(6), _heart_surface()
    path = np.c_[np.linspace(-0.007, 0.007, 29), np.zeros(29)]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.c_[rng.uniform(-0.010, -0.001, 3000), rng.uniform(-0.003, 0.003, 3000)]
    read = curved.skin_along(surface, _tilted(surface, uv, lambda p: np.full(len(p), -0.0008), rng), path,
                             rigid["profile_near_m"])
    seen = np.isfinite(read)
    assert seen[:8].all() and not seen[-10:].any()
    part, ride = curved.ride_profile(read, arc, 0.0003, rigid)
    assert ride[:4] == pytest.approx(np.full(4, -0.0008), abs=0.0002) and np.all(ride[~seen] >= 0.0003 - 1e-12)
    assert np.all(np.abs(np.diff(ride)) <= rigid["profile_slope"] * np.diff(arc) + 1e-9)
    assert not np.isfinite(curved.skin_along(surface, np.zeros((0, 3)), path, 0.002)).any()


def test_a_ridden_surface_lifts_its_strokes_points_by_the_nearest_path_points_ride_and_nothing_else():
    """curved.Ridden: a stroke planned on it lifts each print point by its nearest path point's ride along the normal,
    on top of the pen's height; the surface's other answers (its pose, a point's height over it) are the field's."""
    surface = _heart_surface()
    path, extra = np.array([[0.0, 0.0], [0.005, 0.0], [0.010, 0.0]]), np.array([0.0, 0.0005, 0.001])
    ridden = curved.Ridden(surface, path, extra)
    uv = np.array([[0.0001, 0.0], [0.0049, 0.0002], [0.0102, 0.0]])
    (p0, n0), (p1, n1) = surface.lift(uv, 0.002), ridden.lift(uv, 0.002)
    assert np.allclose(n0, n1) and np.allclose(np.sum((p1 - p0) * n0, axis=1), extra)
    assert not ridden.flat and np.array_equal(ridden.base, surface.base)
    from tatbot_motion.surface import PageSurface
    assert not curved.Ridden(PageSurface(np.eye(4)), path, extra).flat and curved.Ridden(PageSurface(np.eye(4)), path,
                                                                                          0 * extra).flat
    assert ridden.height_over(p0[0])[0] == pytest.approx(surface.height_over(p0[0])[0])
    moved, plain = ridden.moved(np.eye(4)).lift(uv), surface.moved(np.eye(4)).lift(uv)
    assert np.allclose(np.sum((moved[0] - plain[0]) * plain[1], axis=1), extra)


def test_depth_samples_stand_on_the_resources_own_lines_and_their_lift_is_never_deeper_than_the_deepest():
    """depth_points: the place nearest the drawing's centre first, then the farthest from those chosen, only on the
    resource's strokes that start their own pen-down; depth_lift: each sample's lift at it, between theirs elsewhere."""
    ring = [[0.02 * np.cos(a), 0.02 * np.sin(a)] for a in np.linspace(0.0, 2 * np.pi, 73)]
    ops = [{"op": "stroke", "id": "s0", "resource_id": "black", "points_m": ring},
           {"op": "stroke", "id": "s1", "resource_id": "black", "points_m": [[-0.004, 0.0], [0.004, 0.0]]},
           {"op": "stroke", "id": "s2", "resource_id": "black", "continues": True, "points_m": [[0.0, 0.01], [0.0, 0.012]]},
           {"op": "stroke", "id": "s3", "resource_id": "red", "points_m": [[0.0, -0.04], [0.0, -0.05]]}]
    places = curved.depth_points({"ops": ops}, "black", 5)
    assert [(i, round(arc, 3)) for i, arc, _ in places[:1]] == [(1, 0.004)]   # the centre, on s1
    assert {i for i, *_ in places} == {0, 1} and len({tuple(np.round(xy, 4)) for *_, xy in places}) == 5
    assert all(abs(np.linalg.norm(xy) - 0.02) < 1e-3 for i, _, xy in places if i == 0)   # the outer limits, on the ring
    assert [p[:2] for p in curved.depth_points({"ops": ops}, "black", 1)] == [places[0][:2]]
    assert curved.depth_points({"ops": ops}, "blue", 3) == []
    assert all(np.linalg.norm(a[2] - b[2]) >= curved.DEPTH_APART_M for a in places for b in places if a is not b)
    # a 9 mm spiral is held once; a line twice DEPTH_APART_M long at its middle and its start (its last DEPTH_EDGE_M
    # holds none, so its end stands under DEPTH_APART_M from the middle)
    turns = np.linspace(0.0, 3 * np.pi, 120)
    spiral = np.c_[0.0005 * turns * np.cos(turns), 0.0005 * turns * np.sin(turns)].tolist()
    assert len(curved.depth_points({"ops": [{"op": "stroke", "resource_id": "black", "points_m": spiral}]},
                                   "black", 7)) == 1
    line = [[-curved.DEPTH_APART_M, 0.0], [curved.DEPTH_APART_M, 0.0]]
    assert len(curved.depth_points({"ops": [{"op": "stroke", "resource_id": "black", "points_m": line}]},
                                   "black", 7)) == 2
    at, lift = np.array([[0.0, 0.0], [0.02, 0.0], [-0.02, 0.0]]), np.array([0.0, 0.001, 0.0005])
    assert curved.depth_lift(at, lift, at) == pytest.approx(lift, abs=1e-6)
    between = curved.depth_lift(at, lift, np.random.default_rng(0).uniform(-0.03, 0.03, (200, 2)))
    assert between.min() >= 0.0 and between.max() <= 0.001


def test_skin_tilt_measures_out_of_plane_tilt_inside_extent_and_ignores_edge_extrapolation():
    """curved.skin_tilt: 0 deg on a still curved surface, ~8 deg when the skin rolls 8 deg (even with median gap ~0),
    and unaffected by points outside the field's fitted extent dropping off a curved mount's edge."""
    surface = _heart_surface()
    rng = np.random.default_rng(11)
    uv = np.c_[rng.uniform(-0.015, 0.015, 300), rng.uniform(-0.015, 0.015, 300)]
    still, normals = surface.lift(uv)
    assert np.degrees(curved.skin_tilt(surface, still)) < 0.2
    # Points outside the field's [-0.02, 0.02] page-plane extent dropping 8 mm do not bias the tilt inside the extent.
    edge_xy = np.c_[rng.uniform(0.022, 0.030, 80), rng.uniform(-0.010, 0.010, 80)]
    edge_local = np.c_[edge_xy, surface.height(edge_xy) - 0.008]
    edge_base = (np.c_[edge_local, np.ones(len(edge_local))] @ surface.base.T)[:, :3]
    with_edge = np.vstack([still, edge_base])
    assert np.degrees(curved.skin_tilt(surface, with_edge)) < 0.2
    # Roll the skin 8 deg about the page's x axis (y = 0): median gap stays ~0, tilt reads ~8 deg.
    rolled = (np.c_[still, np.ones(len(still))] @ np.linalg.inv(surface.base).T)[:, :3]
    rolled = rolled @ _rot([1.0, 0.0, 0.0], 8.0).T
    rolled_base = (np.c_[rolled, np.ones(len(rolled))] @ surface.base.T)[:, :3]
    assert abs(curved.skin_gap(surface, rolled_base)) < 0.0005
    assert np.degrees(curved.skin_tilt(surface, rolled_base)) == pytest.approx(8.0, abs=0.4)
    assert curved.skin_tilt(object(), still) is None


def test_depth_points_samples_closing_segment_of_closed_stroke():
    """depth_points includes the closing edge of a closed stroke when choosing spread depth-hold places."""
    # 40 mm square, closed=True: closing edge runs from (0, 0.04) back to (0, 0) at arc 0.12..0.16 m
    square = {"op": "stroke", "resource_id": "black", "closed": True,
              "points_m": [[0.0, 0.0], [0.04, 0.0], [0.04, 0.04], [0.0, 0.04]]}
    places = curved.depth_points({"ops": [square]}, "black", 16)
    assert any(arc > 0.12 + 1e-6 for _, arc, _ in places)


def test_skin_gap_requires_fifty_points_over_the_fitted_field():
    from tatbot_motion.surface import HeightField, PageSurface

    field = HeightField((-.010, -.010, .010, .010), np.full((4, 4), .004))
    surface = PageSurface(np.eye(4), field)
    y = np.linspace(-.009, .009, 200)
    outside = np.column_stack([np.full_like(y, .018), y, np.full_like(y, .004)])
    inside = outside[:50].copy()
    inside[:, 0] = .009
    assert curved.skin_gap(surface, outside) is None
    assert curved.skin_gap(surface, np.vstack([inside[:49], outside])) is None
    assert curved.skin_gap(surface, np.vstack([inside, outside])) == pytest.approx(0., abs=1e-9)
    inside[:, 2] -= .028
    assert curved.skin_gap(surface, np.vstack([inside, outside])) == pytest.approx(-.028)


def test_stopped_gaps_keep_whole_ring_and_fitted_support_separate():
    from tatbot_motion.surface import HeightField, PageSurface

    surface = PageSurface(np.eye(4), HeightField((-.01, -.01, .01, .01), np.full((4, 4), .004)))
    points = np.zeros((301, 3))
    points[:, 2] = .004
    points[49:, 0] = .018
    assert curved.stopped_gaps(surface, points) == (None, pytest.approx(.004))
    points[49, 0] = 0.
    assert curved.stopped_gaps(surface, points) == pytest.approx((0., .004))
    assert curved.stopped_gaps(surface, points[:50]) == (pytest.approx(0.), None)
    assert curved.stopped_gaps(surface, points[:49]) == (None, None)
    assert curved.skin_gap(surface, points) == pytest.approx(0.)  # the moving reader


def _tilted_holds(h, hold_xy, true_tilt, rng, noise: float = 0.0002, biases=None):
    """Curved holds whose patches carry a mounting turn (-true_tilt) about each hold's tip."""
    holds = []
    for k, (hx, hy) in enumerate(hold_xy):
        hz = float(h([[hx, hy]])[0])
        bias = 0.0 if biases is None else float(biases[k])
        tip = np.array([hx, hy, hz + 0.010])
        g = rng.uniform(-0.025, 0.025, (1500, 2)) + [hx, hy]
        r = np.linalg.norm(g - [hx, hy], axis=1)
        g = g[(r > 0.006) & (r < 0.025)][:400]
        p = np.c_[g, h(g) + rng.normal(0.0, noise, len(g)) + bias]
        holds.append({"xy": [hx, hy], "point": np.array([hx, hy, hz + bias]),
                      "patch": curved._turned(p, tip, -np.asarray(true_tilt, float)), "tip": tip})
    return holds


@pytest.mark.parametrize("angle_deg, n_holds", [(0.0, 2), (30.0, 2), (45.0, 2), (90.0, 2), (127.0, 3)])
def test_camera_tilt_regularizes_collinear_holds_at_arbitrary_orientation(angle_deg, n_holds):
    """On 2 or N collinear holds at any XY orientation, camera_tilt pins the rank-deficient tilt component along
    the hold line near zero instead of absorbing the skin's slope, while accurately recovering the orthogonal axis."""
    h = _arm(0.045, tilt_deg=10.0)
    true_tilt = np.array([-0.014, -0.008])
    th = np.radians(angle_deg)
    u = np.array([np.cos(th), np.sin(th)])
    v = np.array([-np.sin(th), np.cos(th)])
    offsets = np.linspace(-0.014, 0.014, n_holds)
    hold_xy = [(s * u).tolist() for s in offsets]
    holds = _tilted_holds(h, hold_xy, true_tilt, np.random.default_rng(7))
    field, report = curved.fit(np.eye(4), holds, turned=False)
    tilt = np.asarray(report["camera_tilt_rad"], float)
    assert abs(float(tilt @ u)) < 5e-5
    assert float(tilt @ v) == pytest.approx(float(true_tilt @ v), abs=0.0015)
    # On the 0-deg 10-deg-tilted forearm, preventing slope leakage into w_x avoids the ~0.8 mm unregularized error.
    if angle_deg == 0.0:
        grid = np.stack(np.meshgrid(np.linspace(-0.015, 0.015, 11), np.linspace(-0.015, 0.015, 11)), -1).reshape(-1, 2)
        assert float(np.max(np.abs(field(grid) - h(grid)))) < 0.00050
        assert float(np.percentile(np.abs(field(grid) - h(grid)), 90)) < 0.00035


def _run_camera_tilt(h, hold_xy, true_tilt, *, spread_m=curved.TILT_SPREAD_M, biases=None):
    holds = _tilted_holds(h, hold_xy, true_tilt, np.random.default_rng(7), biases=biases)
    pts = [np.asarray([r["point"]]) for r in holds]
    patches = [r["patch"] for r in holds]
    tips = [r["tip"] for r in holds]
    return curved.camera_tilt(pts, patches, tips, spread_m=spread_m)


def test_camera_tilt_near_collinear_and_coincident_holds():
    """Near-collinear holds suppress 1/span blow-up and release smoothly toward TILT_SPREAD_M; coincident holds
    yield zero tilt."""
    h = _arm(0.045, tilt_deg=10.0)
    true_tilt = np.array([-0.014, -0.003])

    # Near-collinear 0.3 mm perpendicular jitter with realistic 0.1 mm hold bias: unregularized blows up (>100 mrad),
    # while regularized stays cleanly damped near zero and preserves the well-spread y tilt.
    near_xy = [(-0.015, 0.010), (0.015, 0.010), (0.0, 0.0097)]
    biases = [0.0, 0.0, 0.0001]
    t_unreg = _run_camera_tilt(h, near_xy, true_tilt, spread_m=0.0, biases=biases)
    t_near = _run_camera_tilt(h, near_xy, true_tilt, biases=biases)
    assert abs(t_unreg[0] - true_tilt[0]) > 0.100
    assert abs(t_near[0]) < 0.002 and t_near[1] == pytest.approx(true_tilt[1], abs=0.0015)

    # Smooth release across the transition zone (0.3 mm -> 2.5 mm -> >= 4.0 mm) without bias.
    t_low = _run_camera_tilt(h, [(-0.015, 0.010), (0.015, 0.010), (0.0, 0.0097)], true_tilt)
    t_mid = _run_camera_tilt(h, [(-0.015, 0.010), (0.015, 0.010), (0.0, 0.0075)], true_tilt)
    assert abs(t_low[0]) < abs(t_mid[0]) < abs(true_tilt[0])

    # Coincident holds (zero span on both axes): both tilt components pinned near zero.
    t_same = _run_camera_tilt(h, [(0.0, 0.0), (0.0, 0.0)], true_tilt)
    assert np.allclose(t_same, [0.0, 0.0], atol=1e-5)


def test_camera_tilt_preserves_well_conditioned_2d_holds_exact():
    """Well-conditioned 2D holds (both principal tip spans >= TILT_SPREAD_M) match unregularized camera_tilt
    and curved.fit bit-for-bit."""
    h = _arm(0.045, tilt_deg=10.0)
    true_tilt = np.array([-0.014, -0.003])
    for holds_2d in (
        [(-0.015, 0.010), (0.015, 0.010), (0.0, 0.0055)],                     # 4.5 mm minor span (> 4 mm)
        [(-0.014, -0.014), (0.014, -0.014), (0.014, 0.014), (-0.014, 0.014)], # 28 x 28 mm corners
    ):
        np.testing.assert_array_equal(
            _run_camera_tilt(h, holds_2d, true_tilt),
            _run_camera_tilt(h, holds_2d, true_tilt, spread_m=0.0),
        )


def test_wide_body_flank_hold_rescues_1d_chord_shadow_and_recovers_both_tilt_axes():
    """With a 33 mm wide-body blind hole (33..43 mm visible annulus) and chorded tip-point outliers on two
    collinear holds along y = +22.2 mm, the stroke's centre sits in both holds' blind holes and w_x is
    unobservable; adding one off-line flanking hold 38 mm away at (0, -15.8 mm) fills the shadowed line with
    direct patch points, recovers both camera_tilt axes, and cuts stroke height error cleanly."""
    def h(xy):
        xy = np.atleast_2d(xy)
        x, y = xy[:, 0], xy[:, 1]
        return (np.sqrt(np.maximum(0.060 ** 2 - x ** 2, 0.0)) - 0.060
                + 0.0025 * np.exp(-((x / 0.012) ** 2) - (((y - 0.0222) / 0.012) ** 2)))

    true_tilt = np.array([-0.012, 0.015])
    rng = np.random.default_rng(7)

    def wide_hold(hx, hy, chord_bias):
        hz = float(h([[hx, hy]])[0])
        tip = np.array([hx, hy, hz + 0.018])
        g = rng.uniform(-0.044, 0.044, (12000, 2)) + [hx, hy]
        r = np.hypot(g[:, 0] - hx, g[:, 1] - hy)
        g = g[(r > 0.033) & (r < 0.043) & (np.abs(g[:, 0]) < 0.030) & (np.abs(g[:, 1]) < 0.040)][:1500]
        p = np.c_[g, h(g) + rng.normal(0.0, 0.0002, len(g))]
        return {"xy": [hx, hy], "point": np.array([hx, hy, hz + chord_bias]),
                "patch": curved._turned(p, tip, -true_tilt), "tip": tip}

    h_far = wide_hold(0.0182, 0.0222, -0.0025)
    h_start = wide_hold(-0.0182, 0.0222, +0.0025)
    h_flank = wide_hold(0.0, 0.0222 - 0.038, -0.0020)

    stroke = np.c_[np.linspace(-0.0182, 0.0182, 13), np.full(13, 0.0222)]
    f_two, r_two = curved.fit(np.eye(4), [h_far, h_start], turned=False, drawing=stroke)
    f_three, r_three = curved.fit(np.eye(4), [h_far, h_flank, h_start], turned=False, drawing=stroke)

    err_two = float(np.max(np.abs(f_two(stroke) - h(stroke))))
    err_three = float(np.max(np.abs(f_three(stroke) - h(stroke))))
    assert err_two > 0.0012 and abs(float(r_two["camera_tilt_rad"][0])) < 5e-4
    assert err_three < 0.00030 and err_three < 0.20 * err_two
    assert np.allclose(r_three["camera_tilt_rad"], true_tilt, atol=0.002)


def test_warped_surface_preserves_skin_tilt_and_refuses_depth_plunge():
    """curved.skin_tilt returns ~25 deg (not None) on WarpedSurface while check_depth_bound refuses -3 mm plunge."""
    from tatbot_motion import PlanError
    from tatbot_motion.plan import check_depth_bound
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session.constellation import WarpField

    page = np.eye(4)
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.03, 0.03, 0.0], [-0.03, 0.03, 0.0], [0.03, -0.03, 0.0], [-0.03, -0.03, 0.0]])
    k_gp = (0.008 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.06 ** 2))
    alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.array([[0.0, 0.0, 0.005]] * 4))
    warp = WarpField(
        rot=np.eye(3), trans=np.zeros(3), warps_m={}, peel_flags={}, modalities_used=("wrist_1",),
        locked=True, reproj_rms_px=0.2, _centers_ref=centers, _alpha=alpha,
        _sigma_warp_m=0.008, _ell_warp_m=0.06,
    )
    warped = curved.WarpedSurface(base_surf, warp)
    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    tilted_ring = np.column_stack([xs.ravel(), ys.ravel(), np.tan(np.radians(25.0)) * ys.ravel()])
    tilt = curved.skin_tilt(warped, tilted_ring)
    assert tilt is not None and np.degrees(tilt) == pytest.approx(25.0, abs=0.5)

    plunge_pts, _ = warped.lift(np.array([[0.0, 0.0]]), offset_m=-0.003)
    with pytest.raises(PlanError, match="below the surface"):
        check_depth_bound(plunge_pts, base_from_page=page, surface=warped, max_depth_m=0.002)


def _make_spawn_warped_surface(profile_nonrigid: bool):
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session.constellation import WarpField

    page = np.eye(4, dtype=float)
    page[:3, 3] = [0.35, 0.02, 0.05]
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.38, 0.05, 0.05], [0.32, 0.05, 0.05], [0.38, -0.01, 0.05], [0.32, -0.01, 0.05]])
    if profile_nonrigid:
        k_gp = (0.002 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.05 ** 2))
        alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.array([[0.0, 0.0, 0.0015]] * 4))
    else:
        alpha = None
    warp = WarpField(
        rot=np.eye(3), trans=np.zeros(3), warps_m={}, peel_flags={}, modalities_used=("wrist_1",),
        locked=True, reproj_rms_px=0.4, _centers_ref=centers, _alpha=alpha,
        _sigma_warp_m=0.002 if profile_nonrigid else 0.0, _ell_warp_m=0.05,
    )
    return curved.WarpedSurface(base_surf, warp, page_base=page)


def _spawn_probe_surface(surface, pts):
    assert getattr(surface, "height", None) is None
    return surface.base.copy(), tuple(surface.extent), surface.heights_over(pts)


def test_surface_wrappers_pickle_roundtrip_and_spawn_pool():
    """Ridden, Sampled, and WarpedSurface (rigid + forearm_medium) survive pickle and ProcessPoolExecutor(spawn)."""
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    rigid_warp = _make_spawn_warped_surface(profile_nonrigid=False)
    forearm_warp = _make_spawn_warped_surface(profile_nonrigid=True)
    ridden = curved.Ridden(rigid_warp.surface, np.array([[0.0, 0.0]]), np.array([0.001]))
    sampled = curved.Sampled(rigid_warp.surface, np.array([[0.0, 0.0]]), np.array([0.001]))

    for wrapper in (ridden, sampled, rigid_warp, forearm_warp):
        restored = pickle.loads(pickle.dumps(wrapper))
        assert restored.flat == wrapper.flat
        np.testing.assert_allclose(restored.base, wrapper.base)
        assert tuple(restored.height.extent if hasattr(restored, "height") else restored.extent) == tuple(
            wrapper.height.extent if hasattr(wrapper, "height") else wrapper.extent
        )
    assert getattr(pickle.loads(pickle.dumps(forearm_warp)), "height", None) is None
    assert getattr(curved.WarpedSurface(None, None), "missing_attr", "fallback") == "fallback"

    probe_pts = np.array([[0.35, 0.02, 0.052], [0.36, 0.03, 0.054]])
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for warp_surf in (rigid_warp, forearm_warp):
            base_out, ext_out, heights_out = pool.submit(_spawn_probe_surface, warp_surf, probe_pts).result(timeout=30)
            np.testing.assert_allclose(base_out, warp_surf.base)
            assert ext_out == tuple(warp_surf.extent)
            np.testing.assert_allclose(heights_out, warp_surf.heights_over(probe_pts))



