"""The wrist-camera inspect geometry: aiming, projection and page rectification."""
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_description import arm_model
from tatbot_session import geometry as g
from tatbot_session import inspect as ins

XARM = arm_model.load("ufactory-xarm7")
REST = np.array(XARM.rest)   # the landed sleep pose
# a stand-in's model, and the XARM wrist's frames its description lists (inspect.wrist_bodies, tag_frames)
ON_XARM = {"arm_model": XARM, "n": XARM.n, "revolute": XARM.arm_index,
           "model": SimpleNamespace(frames=[SimpleNamespace(name=f"xarm/{name}") for name in (
               "wrist_tag466", "wrist_tag467", "wrist_tag254", "realsense1_link", "realsense2_link", "tool_mount")])}

K = np.array([[640.0, 0, 640.0], [0, 640.0, 360.0], [0, 0, 1]])
PAGE = g.rpy_matrix([0.33, 0.06, 0.044], [0.02, -0.01, -1.5])


def look_down(base_from_page, xy, height_m):
    """ins.look_at straight down the page normal from height_m."""
    return ins.look_at(base_from_page, xy, tilt_rad=0.0, azimuth_rad=0.0, distance_m=height_m)


def test_look_down_is_a_rotation_looking_down_the_page_normal():
    cam = look_down(PAGE, (0.01, -0.02), 0.09)
    assert np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3)) and np.isclose(np.linalg.det(cam[:3, :3]), 1.0)
    assert np.allclose(cam[:3, 2], -PAGE[:3, 2]) and np.allclose(cam[:3, 0], PAGE[:3, 1])
    under = ins.page_to_pixel(np.array([[0.01, -0.02]]), PAGE, cam, K, np.zeros(5))
    assert np.allclose(under, [[640.0, 360.0]])
    # 10 mm along page y moves 640 * 10 / 90 px along image x
    along = ins.page_to_pixel(np.array([[0.01, -0.01]]), PAGE, cam, K, np.zeros(5))
    assert np.allclose(along - under, [[640.0 * 0.01 / 0.09, 0.0]], atol=1e-6)


def test_tcp_target_puts_the_camera_where_asked():
    tcp_from_cam = g.rpy_matrix([0.01, 0.0, -0.08], [0.0, 0.35, 0.0])
    cam = look_down(PAGE, (0.0, 0.0), 0.09)
    assert np.allclose(ins.tcp_target(cam, tcp_from_cam) @ tcp_from_cam, cam)


def test_rectify_maps_a_camera_image_back_onto_the_page():
    pytest.importorskip("cv2")
    cam = look_down(PAGE, (0.0, 0.0), 0.09)
    # a camera image of a page with one bright dot at page (5, 20) mm
    image = np.zeros((720, 1280), np.uint8)
    u, v = ins.page_to_pixel(np.array([[0.005, 0.020]]), PAGE, cam, K, np.zeros(5))[0]
    image[int(round(v)) - 2:int(round(v)) + 3, int(round(u)) - 2:int(round(u)) + 3] = 255
    extent = (-0.041, -0.066, 0.041, 0.066)
    page = ins.rectify(image, PAGE, cam, K, np.zeros(5), extent, 10.0)
    assert page.shape == (1320, 820)
    row, col = np.unravel_index(np.argmax(page), page.shape)
    x, y = ins.to_image_px([[0.005, 0.020]], extent, 10.0)[0]
    assert abs(col - x) <= 3 and abs(row - y) <= 3


def _forearm(crest_m, at_y_m, radius_m=0.03):
    """A forearm along page x as the overhead's depth reads it (page frame, 2 mm apart): its crest `crest_m` over
    the page at y `at_y_m`, the table 70 mm under the page, and the arm's own wrist 100 mm over it."""
    x, y = np.meshgrid(np.arange(-0.12, 0.12, 0.002), np.arange(-0.15, 0.15, 0.002))
    off = np.abs(y - at_y_m)
    z = np.where(off < radius_m, crest_m - (radius_m - np.sqrt(np.clip(radius_m ** 2 - off ** 2, 0.0, None))), -0.07)
    wrist = np.c_[np.full((60, 2), 0.01), np.full(60, 0.10)]
    return np.r_[np.c_[x.ravel(), y.ravel(), z.ravel()], wrist]


def test_a_wrist_search_aims_over_the_skin_the_overhead_depth_reads_each_view_over_its_own_highest_skin():
    """2026-10-21: the overhead read no marker of an inked forearm print and two locate views read none either; the
    set-up refused, its views and holds on the forearm's flank where the stale page stood. The search is centred on
    the skin the overhead's depth reads near the last page now (not the table, nor the arm): that centre first, then
    the points the print's extent from it with skin under them, each raised lift_m over its own highest skin (no
    surface fitted), never below the page."""
    half = (0.0325, 0.0415)   # a 45 x 63 mm print and its 10 mm round it
    aims = ins.skin_aims(_forearm(0.004, 0.05), half, lift_m=0.008)   # risen 4 mm and moved 50 mm along page y
    assert np.allclose(aims[0]["xy"], [0.0, 0.05], atol=0.002)       # centred on the skin now, not the last page
    assert aims[0]["rise_m"] == pytest.approx(0.012) and aims[0]["points"] >= ins.SEARCH_MIN_POINTS   # its crest, 8 mm up
    assert len(aims) == 9 and min(a["xy"][1] for a in aims) > 0.0 and all(0 < a["rise_m"] <= 0.0121 for a in aims)
    sunk = ins.skin_aims(_forearm(-0.04, 0.0), half, lift_m=0.008)      # a limb lowered: views stand on the page
    assert len(sunk) == 9 and np.allclose(sunk[0]["xy"], 0.0, atol=0.002) and all(a["rise_m"] == 0.0 for a in sunk)
    assert ins.skin_aims(np.zeros((0, 3)), half, lift_m=0.008) == []
    assert ins.skin_aims(_forearm(0.2, 0.0), half, lift_m=0.008) == []  # nothing within the band: no search


def test_a_wrist_search_with_no_skin_by_the_last_page_aims_over_the_skin_nearest_it_on_the_mat():
    """2026-10-21: a fresh run seeded from the last run's page; the forearm lay elsewhere, the overhead's depth read
    no skin within 50 mm of that page's plane about it, and no search ran. The mat about it is read for what stands
    15-120 mm over it (not the mat, nor the arm's wrist 170 mm up): the skin nearest the last page centres the
    search, each aim over its own highest skin; a bare mat aims nothing."""
    half = (0.0325, 0.0415)
    moved = _forearm(-0.02, 0.13)             # 130 mm along page y and its crest 20 mm under the last page
    assert ins.skin_aims(moved, half, lift_m=0.008) == []
    wide = ins.wide_aims(moved, half, lift_m=0.008)
    assert wide and all(a["wide"] for a in wide) and 0.095 < wide[0]["xy"][1] < 0.14 and abs(wide[0]["xy"][0]) < 0.01
    assert wide[0]["rise_m"] == pytest.approx(-0.02 + 0.008, abs=0.003)   # over its crest, under the last page
    assert all(a["xy"][1] > 0.05 for a in wide)                           # none over the arm's wrist by the page
    mat = _forearm(-0.07, 0.09)[:-60]
    mat[:, 2] = -0.07
    assert ins.wide_aims(mat, half, lift_m=0.008) == []


def test_look_at_tilts_toward_the_azimuth_and_keeps_looking_at_the_point():
    cam = ins.look_at(PAGE, (0.0, 0.01), tilt_rad=np.radians(45), azimuth_rad=np.radians(90), distance_m=0.15)
    assert np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3)) and np.isclose(np.linalg.det(cam[:3, :3]), 1.0)
    target = (PAGE @ [0.0, 0.01, 0.0, 1.0])[:3]
    assert np.allclose(cam[:3, 3] + 0.15 * cam[:3, 2], target)
    assert np.isclose(-cam[:3, 2] @ PAGE[:3, 2], np.cos(np.radians(45)))
    assert np.allclose(ins.page_to_pixel(np.array([[0.0, 0.01]]), PAGE, cam, K, np.zeros(5)), [[640.0, 360.0]])


CLEAR = (0.062, 0.112)


def test_a_tip_over_the_print_is_followed_down_the_pens_axis_when_it_is_known():
    """A hovering tip 10 mm over the print, the pen tilted 20 deg off its normal: the normal's foot lies 10 mm x
    tan(20 deg) = 3.6 mm aside of where the pen comes down (its axis's meeting with the print's plane); the reading
    takes the latter when the gauge calibration gives the axis, as the arm's own foot is taken (Tracker.tcp_on_print)."""
    cam_from_print = g.rpy_matrix([0.004, -0.003, 0.150], [3.1, 0.2, 0.4])
    tilt = np.radians(20.0)
    axis_print = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])   # down into the print, leaning along +x
    down = np.array([0.006, -0.002, 0.0])
    tip_print = down - 0.010 / np.cos(tilt) * axis_print       # 10 mm over the print, the pen through `down`
    tip_cam = (cam_from_print @ np.r_[tip_print, 1.0])[:3]
    axis_cam = cam_from_print[:3, :3] @ axis_print
    normal = ins.tip_on_print(cam_from_print, tip_cam)
    along = ins.tip_on_print(cam_from_print, tip_cam, axis_cam)
    assert np.allclose(along[:2], down[:2], atol=1e-9) and abs(along[2] - 0.010) < 1e-9
    assert abs(np.linalg.norm(normal[:2] - down[:2]) - 0.010 * np.tan(tilt)) < 1e-9
    assert np.allclose(ins.tip_on_print(cam_from_print, tip_cam, -axis_cam), along)   # either way along the axis


def test_holds_shift_is_the_median_of_where_the_tip_stood_less_where_it_was_sent():
    """Believed + shift = print; a hold whose fit jumped a band is dropped; fewer than three agreeing give none."""
    sent = [(-0.0175, -0.02), (0.0175, -0.02), (0.0175, 0.02), (0.0, 0.0), (-0.0175, 0.02)]
    off = [(-0.0016, -0.0035), (-0.0014, -0.0037), (-0.0015, -0.0036), (-0.0015, -0.0036), (-0.0015, 0.020)]
    holds = [{"xy": xy, "tip_m": [xy[0] + dx, xy[1] + dy, 0.012]} for xy, (dx, dy) in zip(sent, off, strict=True)]
    found = ins.holds_shift(holds)
    assert np.allclose(found["shift_m"], [-0.0015, -0.0036]) and (found["holds"], found["dropped"]) == (4, 1)
    assert ins.holds_shift(holds[:2]) is None
    assert ins.holds_shift(holds[:2] + holds[4:]) is None   # two agree, the third is a band off


def test_holds_shift_says_its_farthest_reading_and_the_places_two_markers_read():
    """off_m: the farthest from the shift of the holds kept and of every one by two markers or more, dropped or not;
    places: the kept ones' by two markers or more, a hold made again (nearer than span_m) one place."""
    sent = [(-0.0175, -0.02), (-0.0172, -0.02), (0.0175, 0.02), (0.0, 0.0), (-0.0175, 0.02)]
    off = [(0.001, 0.0), (0.0012, 0.0), (0.0018, 0.0), (0.001, 0.0), (0.012, 0.0)]
    holds = [{"xy": xy, "tip_m": [xy[0] + dx, xy[1] + dy, 0.01], "markers": m}
             for xy, (dx, dy), m in zip(sent, off, (3, 2, 1, 1, 1), strict=True)]
    found = ins.holds_shift(holds)
    assert found["dropped"] == 1 and found["off_m"] == pytest.approx(0.0007) and found["places"] == 1
    holds[4]["markers"] = 4                                  # a dropped reading by four markers counts
    assert ins.holds_shift(holds)["off_m"] == pytest.approx(0.0109)
    holds[2]["markers"] = 2
    assert ins.holds_shift(holds)["places"] == 2


def test_holds_shift_leaves_out_the_holds_the_track_would_not_take():
    """A hold whose markers were not accepted (margin 0) does not vote: four such holds agreeing on a misread no
    longer outvote three accepted ones, and the accepted ones alone are too few when only two remain."""
    sent = [(-0.022, 0.022), (-0.037, 0.039), (-0.006, 0.039), (-0.037, 0.004), (-0.006, 0.004), (-0.020, 0.004),
            (-0.022, 0.039)]
    off = [(0.001, -0.006)] * 3 + [(0.013, -0.006)] * 4
    margins = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    holds = [{"xy": xy, "tip_m": [xy[0] + dx, xy[1] + dy, 0.010], "margin": m}
             for xy, (dx, dy), m in zip(sent, off, margins, strict=True)]
    assert np.allclose(ins.holds_shift([{k: h[k] for k in ("xy", "tip_m")} for h in holds])["shift_m"], [0.013, -0.006])
    found = ins.holds_shift(holds)
    assert np.allclose(found["shift_m"], [0.001, -0.006]) and found["holds"] == 3
    assert ins.holds_shift(holds[1:]) is None


def test_holds_shift_on_a_curved_page_takes_the_holds_own_turn():
    """On a curved page the page turns by the median of each hold's own marker fit's turn (2026-10-19: 0.1-0.4 deg
    apart over a forearm's holds, the locate's views 0.4-0.8 deg apart) and shifts by each tip less where that turn
    puts where it was sent; a flat page's turn stays the locate's, and a wild marker turn leaves the page
    at its original yaw. The places still supply a diagnostic turn."""
    sent = [(-0.0175, -0.02), (0.0175, -0.02), (0.0175, 0.02), (0.0, 0.0), (-0.0175, 0.02)]
    turn, shift = np.radians(0.5), np.array([0.001, -0.002])
    rot = ins.correction_matrix(0.0, 0.0, turn)[:2, :2]
    holds = [{"xy": xy, "tip_m": [*(rot @ xy + shift), 0.01], "turn_rad": turn + np.radians(d)}
             for xy, d in zip(sent, (0.1, -0.1, 0.0, 0.2, -0.2), strict=True)]
    found = ins.holds_shift(holds, turned=True)
    assert np.isclose(found["turn_rad"], turn) and np.allclose(found["shift_m"], shift, atol=1e-9)
    assert ins.holds_shift(holds)["turn_rad"] == 0.0
    wild = [{**h, "turn_rad": np.radians(10.0)} for h in holds]
    assert ins.holds_shift(wild, turned=True)["turn_rad"] == 0.0
    assert ins.holds_shift(wild, turned=True)["fit_turn_rad"] == pytest.approx(turn)


HOLDS = np.array([(-0.0135, -0.0127), (0.0128, -0.0127), (0.0128, 0.0114), (-0.0135, 0.0114), (-0.0003, -0.0006)])


def _turned_holds(deg, sent=HOLDS, centre=(0.004, -0.002), slide=(0.0012, -0.0008)):
    """Holds of a print turned deg about `centre` and slid from the page believed: where each tip stands on it."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    tip = (sent - centre) @ np.array([[c, -s], [s, c]]).T + centre + slide
    return [{"xy": xy.tolist(), "tip_m": [*t, 0.010], "margin": 1.0} for xy, t in zip(sent, tip, strict=True)]


def test_holds_take_out_a_turned_pages_turn_with_its_shift():
    """2026-10-19, a forearm print: the five holds put the page 2-3 deg off the locate's (a spot read again later
    agreed to 0.04-0.23 mm), and a shift alone left 0.9 mm at the corner holds. A page truly turned 3 deg about a
    point off the holds' centre: the move carries every hold's believed point onto where its tip stood."""
    holds = [{**h, "turn_rad": np.radians(3.0)} for h in _turned_holds(3.0)]
    found = ins.holds_shift(holds, turned=True)
    assert np.isclose(np.degrees(found["turn_rad"]), 3.0) and found["holds"] == 5
    assert ins.holds_shift(holds)["turn_rad"] == 0.0                                # a flat page: the locate's
    move = ins.correction_matrix(*found["move"])
    for h in holds:
        assert np.allclose((move @ [*h["xy"], 0.0, 1.0])[:2], h["tip_m"][:2], atol=1e-9)
    shift_only = np.array([h["tip_m"][:2] for h in holds]) - HOLDS - np.median(
        [np.subtract(h["tip_m"][:2], h["xy"]) for h in holds], axis=0)
    assert np.linalg.norm(shift_only, axis=1).max() > 0.0009                       # what the shift alone left
    assert found["spread_m"] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_fifth_hold_with_shear_keeps_marker_yaw_and_reports_the_rotation_of_the_places():
    marks = np.radians(0.7)
    holds = _turned_holds(0.7)
    for hold in holds:
        hold["turn_rad"] = marks
        hold["tip_m"][0] += 0.04 * hold["xy"][1]
    four = ins.holds_shift(holds[:4], turned=True)
    five = ins.holds_shift(holds, turned=True)
    assert five["holds"] == 5 and abs(np.degrees(five["fit_turn_rad"] - marks)) > 0.7
    assert four["turn_rad"] == five["turn_rad"] == five["move"][2] == marks


def test_holds_without_marker_turns_only_shift_the_page():
    """Even five widely spaced places on a rotated print only supply a diagnostic turn."""
    again = [*_turned_holds(3.0)[:4], {**_turned_holds(3.0)[0], "xy": (HOLDS[0] + [0.0006, -0.0004]).tolist()}]
    for holds in (_turned_holds(3.0), _turned_holds(3.0)[:4], again, _turned_holds(3.0, sent=HOLDS * 0.1), _turned_holds(6.0)):
        found = ins.holds_shift(holds, turned=True)
        r = np.array([np.subtract(h["tip_m"][:2], h["xy"]) for h in holds])
        assert found["turn_rad"] == 0.0 and abs(found["fit_turn_rad"]) > 0.04
        assert np.allclose(found["shift_m"], np.median(r, axis=0)) and np.allclose(found["move"][:2], found["shift_m"])


def test_fuse_weights_by_inverse_variance():
    f = ins.fuse([((0.0, 0.0, 0.0), (0.004, 0.004, 0.02)), ((0.002, -0.004, 0.01), (0.002, 0.002, 0.02))])
    assert abs(f["tx_m"] - 0.0016) < 1e-9 and abs(f["ty_m"] + 0.0032) < 1e-9 and abs(f["theta_rad"] - 0.005) < 1e-9
    assert f["sigma"][0] < 0.002


def test_ink_alignment_finds_the_shift_and_coverage():
    pytest.importorskip("cv2")
    import cv2

    extent, ppm, clear = (-0.041, -0.066, 0.041, 0.066), 10.0, (0.062, 0.112)
    program = {"ops": [{"op": "stroke", "points_m": [[-0.01, 0.0], [0.01, 0.0], [0.01, 0.015]]}]}
    img = np.full(ins.page_grid(extent, ppm)[0].shape, 220, np.uint8)
    drawn = ins.to_image_px(np.array([[-0.01, 0.0], [0.01, 0.0]]) + [0.003, -0.002], extent, ppm)   # half drawn
    cv2.polylines(img, [np.round(drawn).astype(np.int32)], False, 30, 5)
    fit = ins.ink_alignment(img, program, extent, ppm, clear)
    assert fit is not None and abs(fit["dx_m"] - 0.003) < 0.0006 and abs(fit["dy_m"] + 0.002) < 0.0006
    assert 0.45 < fit["coverage"] < 0.7


def test_page_height_from_depth_finds_the_plane_under_clutter():
    rng = np.random.default_rng(3)
    page = g.rpy_matrix([0.30, 0.02, 0.040], [0.02, -0.01, 0.3])
    xy = rng.uniform([-0.05, -0.075], [0.05, 0.075], size=(4000, 2))
    paper = np.c_[xy, np.full(len(xy), 0.0012) + rng.normal(0, 0.0002, len(xy))]   # 1.2 mm over the prior
    cone = np.c_[rng.uniform(-0.02, 0.0, (300, 2)), rng.uniform(0.004, 0.012, 300)]   # the pen cone
    local = np.vstack([paper, cone])
    base = (page @ np.c_[local, np.ones(len(local))].T)[:3].T
    fit = ins.page_height_from_depth(base, page)
    assert fit is not None and abs(fit["offset_m"] - 0.0012) < 0.0002 and fit["rms_m"] < 0.0005


def test_depth_observation_distinguishes_a_missing_patch_from_a_wrong_height_prior():
    rng = np.random.default_rng(7)
    xy = rng.uniform([-.04, -.06], [.04, .06], (1000, 2))
    pts = np.c_[xy, np.full(len(xy), .035)]
    observation = {}
    assert ins.page_height_from_depth(pts, np.eye(4), diagnostics=observation) is None
    assert observation["reason"] == "depth_outside_prior_band"
    assert observation["page_xy_points"] == 1000 and observation["prior_band_points"] == 0
    assert np.allclose(observation["page_xy_height_quantiles_m"], [.035] * 3)
    # The saved observation exposes a plane excluded by the prior; the default fit stays unchanged.
    fit = ins.page_height_from_depth(pts, np.eye(4), band_m=.04)
    assert fit is not None and fit["offset_m"] == pytest.approx(.035)
    pts[:, 0] += .20
    assert ins.page_height_from_depth(pts, np.eye(4), diagnostics=observation) is None
    assert observation["reason"] == "insufficient_page_xy_depth"
    assert observation["page_xy_points"] == 0 and observation["page_xy_height_quantiles_m"] is None


def test_depth_observation_reports_unsupported_plane_and_empty_depth():
    rng = np.random.default_rng(9)
    xy = rng.uniform([-.01, -.01], [.01, .01], (1000, 2))
    observation = {}
    # A 45 degree plane has plenty of in-band points but disagrees with the expected page normal.
    assert ins.page_height_from_depth(np.c_[xy, xy[:, 0]], np.eye(4), diagnostics=observation) is None
    assert observation["reason"] == "no_supported_plane" and observation["prior_band_points"] == 1000
    assert ins.page_height_from_depth(np.empty((0, 3)), np.eye(4), diagnostics=observation) is None
    assert observation["reason"] == "insufficient_page_xy_depth" and observation["points"] == 0


def test_fuse_heights_weights_and_warns_without_dropping():
    f = ins.fuse_heights([("overhead", 0.0, 0.002), ("wrist depth", -0.003, 0.0015), ("touch 0", -0.0035, 0.002),
                          ("touch 1", -0.009, 0.002)], warn_m=0.002)
    assert -0.006 < f["offset_m"] < -0.002 and len(f["sources"]) == 4
    assert any(w.startswith("touch 1") for w in f["warn"])


def test_ink_alignment_reports_no_ink_when_the_plan_cannot_reach_it():
    pytest.importorskip("cv2")
    import cv2

    extent, ppm, clear = (-0.041, -0.066, 0.041, 0.066), 10.0, (0.062, 0.112)
    program = {"ops": [{"op": "stroke", "points_m": [[-0.01, 0.0], [0.01, 0.0]]}]}
    img = np.full(ins.page_grid(extent, ppm)[0].shape, 220, np.uint8)
    cv2.circle(img, tuple(np.round(ins.to_image_px([[0.02, 0.04]], extent, ppm)[0]).astype(int)), 6, 30, -1)   # a touch dot
    fit = ins.ink_alignment(img, program, extent, ppm, clear)
    assert fit is None or fit["found"] is False


def test_ink_alignment_ignores_a_neighbouring_drawing():
    """Two small drawings side by side: each is scored against its own ink only."""
    pytest.importorskip("cv2")
    import cv2

    extent, ppm, clear = (-0.041, -0.066, 0.041, 0.066), 10.0, (0.062, 0.112)
    plan = np.array([[-0.025, 0.030], [-0.005, 0.030], [-0.005, 0.045]])   # the left slot
    program = {"ops": [{"op": "stroke", "points_m": plan.tolist()}]}
    img = np.full(ins.page_grid(extent, ppm)[0].shape, 220, np.uint8)
    for shift in ([0.002, 0.001], [0.030, 0.0]):   # this drawing, drawn 2 mm off; its neighbour 30 mm right
        cv2.polylines(img, [np.round(ins.to_image_px(plan + shift, extent, ppm)).astype(np.int32)], False, 30, 5)
    fit = ins.ink_alignment(img, program, extent, ppm, clear)
    assert fit is not None and fit["found"]
    assert abs(fit["dx_m"] - 0.002) < 0.0006 and abs(fit["dy_m"] - 0.001) < 0.0006
    assert fit["coverage"] > 0.9 and fit["p95_gap_m"] < 0.001


def test_aim_rejects_each_bad_posture_and_takes_the_next_clear_view():
    """Joint margin, arm reach, pen tilt, wrist turn and range, tag height and side clearance each reject a cheaper view.
    The same chooser returns None when that is the only view; removing the arm cap restores the cheaper choice."""
    from types import SimpleNamespace

    def pose(deg=0.0, z=0.150, y=0.0):
        out = ins.rpy_matrix([0.0, y, z], [np.pi + np.radians(deg), 0.0, 0.0])
        return out

    clear = np.array([0.1, 0, 0, 0, 0, 0.6, 0.0])
    bad = np.array([0.7, 0, 0, 0, 0, 0, 0.0])
    # Give the range case a nearby reference so it isolates the range check.
    roll_lower = XARM.wrist_range_rad[-1][0]
    moved = {"joint limit": (1, -8.997), "wrist turn": (4, -1.2), "wrist range": (6, roll_lower - 0.1)}
    for reason in ("joint limit", "arm reach", "pen tilt", "wrist turn", "wrist range", "tags below mount",
                   "tags near table", "side"):
        rejected = bad.copy()
        if reason in moved:
            joint, value = moved[reason]
            rejected[joint] = value

        def frame(q, name, reason=reason, rejected=rejected):
            if "missing" in name:
                raise ValueError("URDF lacks frame")
            if name == "xarm/tool_mount":
                return pose(z=0.100)
            if name == "xarm/wrist_tag466" and np.array_equal(q, rejected):
                return pose(z={"tags below mount": 0.110, "tags near table": 0.033}.get(reason, 0.150),
                            y=0.200 if reason == "side" else 0.0)
            return pose()

        kin = SimpleNamespace(arm="xarm", lower=np.full(7, -9.0), upper=np.full(7, 9.0), frame=frame, **ON_XARM,
                              fk=lambda q, reason=reason, rejected=rejected: pose(60.0 if reason == "pen tilt" and np.array_equal(q, rejected) else 0.0))
        options = {"frame": "cam", "clearance_m": 0.015, "reference": np.zeros(7), "max_y": 0.100,
                   "max_arm_rad": 0.6 if reason == "arm reach" else None, "max_pen_tilt_deg": 45.0,
                   "tags_up_m": -1.0 if reason == "tags near table" else ins.TAGS_UP_M,
                   "tilts_deg": (20,), "distances_m": (0.18,), "rolls_deg": (0,)}
        if reason == "wrist range":
            options["reference"][6] = roll_lower + 0.1
            clear[6] = roll_lower + 0.5
        choices = iter([rejected, clear])
        got = ins.aim(kin, lambda *_, choices=choices: next(choices).copy(), np.eye(4), (0, 0), np.zeros(7),
                      azimuths=(0.0, 1.0), **options)
        assert got is not None and np.array_equal(got[0], clear), reason
        assert ins.aim(kin, lambda *_, rejected=rejected: rejected.copy(), np.eye(4), (0, 0), np.zeros(7),
                       azimuths=(0.0,), **options) is None, reason
        if reason == "arm reach":
            choices = iter([rejected, clear])
            got = ins.aim(kin, lambda *_, choices=choices: next(choices).copy(), np.eye(4), (0, 0), np.zeros(7),
                          azimuths=(0.0, 1.0), **{**options, "max_arm_rad": None})
            assert np.array_equal(got[0], rejected)
        clear[6] = 0.0
    assert ins.frames_of(kin, np.zeros(7), ("{arm}/wrist_tag466", "{arm}/missing_frame")) == ["xarm/wrist_tag466"]


def test_the_wrist_range_holds_rest_and_the_weeks_motion_and_leaves_out_the_turn_into_the_cables():
    def wrist(a, b, c):
        return np.array([0.0, 0.0, 0.0, a, b, c, 0.0])

    kin = SimpleNamespace(**ON_XARM)
    assert ins.wrist_in_range(kin, wrist(0.0, 0.0, 1.5708))    # rest
    assert ins.wrist_in_range(kin, wrist(-1.534, -1.045, -0.172)) and ins.wrist_in_range(kin, wrist(0.007, 0.951, 3.031))
    assert not ins.wrist_in_range(kin, wrist(-0.69, -0.64, -1.78))   # stopped by the e-stop on its way further


def test_the_lower_wrist_camera_is_a_wrist_body_kept_on_the_arms_side_and_over_the_page():
    """The lower wrist D405 (2026-10-23) is one of the wrist's bodies (wrist_bodies): a view whose lower camera crosses
    the side line, or stands under BODY_CLEARANCE_M over the page, is refused as one of the upper's would be."""
    from tatbot_session import inspect as ins

    at = {"xarm/realsense2_link": [0.3, -0.1, 0.2]}

    class Kin:
        arm, lower, upper = "xarm", np.full(7, -3.0), np.full(7, 3.0)
        arm_model, n, revolute = XARM, XARM.n, XARM.arm_index
        model = SimpleNamespace(frames=[SimpleNamespace(name=f"xarm/{name}") for name in (
            "link_6", "wrist_tag466", "wrist_tag467", "wrist_tag254", "realsense1_link", "realsense_link_joint",
            "realsense2_link", "tool_mount")])

        def frame(self, q, name):
            pose = np.eye(4)
            pose[:3, 3] = at.get(name, [0.3, -0.1, 0.2])
            return pose

        def fk(self, q):
            return self.frame(q, "xarm/tcp")

    kin = Kin()
    body = ins.wrist_bodies(kin)
    assert body == ["xarm/wrist_tag466", "xarm/wrist_tag467", "xarm/wrist_tag254", "xarm/realsense1_link",
                    "xarm/realsense2_link", "xarm/tool_mount"]
    assert "xarm/realsense2_link" in body and "xarm/realsense1_link" in body

    def clear():
        return ins.view_clear(kin, np.zeros(7), np.eye(4), margin_rad=0.0, clearance_m=0.015, body=body,
                              body_clearance_m=ins.BODY_CLEARANCE_M, side=body, max_y=0.0)
    assert clear()
    at["xarm/realsense2_link"] = [0.3, 0.02, 0.2]      # past the side line
    assert not clear()
    at["xarm/realsense2_link"] = [0.3, -0.1, 0.05]     # under the bodies' clearance
    assert not clear()


def test_an_over_centre_view_is_the_ready_pose_raised_square_to_the_page():
    """2026-10-24: the locate's first look stands the pen square to the page `height_m` over its centre at the ready
    move's heading, solved from the ready move's seed (inspect.over_centre); it keeps the
    joint margins, the pen's and the wrist bodies' clearance over the page and a way off the arm itself, and no side
    line (the ready pose under it has none); the markers it sees by `see`, None without."""
    from types import SimpleNamespace

    page = ins.rpy_matrix([0.30, -0.05, 0.10], [0.12, 0.0, 0.4])
    heading = ins.rpy_matrix([0.0, 0.0, 0.0], [np.pi, 0.0, 0.7])
    solved, at = [], {}

    def frame(q, name):   # the wrist's bodies 0.2 m over the page and 0.5 m past any side line
        pose = np.eye(4)
        pose[:3, 3] = at.get(name, page[:3, 3] + 0.2 * page[:3, 2] + [0.0, 0.5, 0.0])
        return pose
    kin = SimpleNamespace(arm="xarm", lower=np.full(7, -3.0), upper=np.full(7, 3.0), frame=frame, **ON_XARM,
                          fk=lambda q: solved[-1][0])

    def solve(kin, target, seed):
        solved.append((target, seed.copy()))
        return np.full(7, 0.1)
    here = np.r_[np.full(6, 0.5), 0.02]
    q, view = ins.over_centre(kin, solve, page, (0.0, 0.0), here, heading, frame="cam", clearance_m=0.015,
                              height_m=0.050, seed=REST)
    target, seed = solved[-1]
    assert np.allclose(target[:3, 3], page[:3, 3] + 0.050 * page[:3, 2]) and np.allclose(target[:3, 2], -page[:3, 2])
    assert target[:3, 0] @ heading[:3, 0] > 0.99 and np.allclose(seed, REST)
    assert np.allclose(q, 0.1) and view == {"over_m": 0.050, "seen": None}
    _, view = ins.over_centre(kin, solve, page, (0.0, 0.0), here, heading, frame="cam", clearance_m=0.015,
                              height_m=0.100, see=lambda base_from_camera: 4)
    assert view == {"over_m": 0.100, "seen": 4}
    assert ins.over_centre(kin, solve, page, (0.0, 0.0), here, heading, frame="cam", clearance_m=0.015,
                           height_m=0.050, self_gap=lambda q: -0.01) is None              # its way crosses the arm
    at["xarm/realsense2_link"] = page[:3, 3] + 0.03 * page[:3, 2]
    assert ins.over_centre(kin, solve, page, (0.0, 0.0), here, heading, frame="cam", clearance_m=0.015,
                           height_m=0.050) is None                                         # a body near the page

    def fails(*a):
        raise ValueError("no solution")
    assert ins.over_centre(kin, fails, page, (0.0, 0.0), here, heading, frame="cam", clearance_m=0.015,
                           height_m=0.050) is None


def test_a_view_is_chosen_by_the_markers_it_sees_before_its_joint_cost():
    """2026-10-22: the locate's cheapest views put the print behind the tool (75% of the markers in view read, 92% of
    those the tool left clear). With `see` the views seeing the most come first, and none seeing fewer is solved once
    one of them is reachable; without it the cheapest is taken as before."""
    from types import SimpleNamespace

    down = ins.rpy_matrix([0.0, 0.0, 0.15], [np.pi, 0.0, 0.0])
    kin = SimpleNamespace(arm="xarm", lower=np.full(7, -9.0), upper=np.full(7, 9.0), frame=lambda q, name: down, **ON_XARM,
                          fk=lambda q: down)
    options = {"frame": "cam", "clearance_m": 0.015, "reference": np.zeros(7), "max_arm_rad": None,
               "tilts_deg": (20,), "distances_m": (0.18,), "rolls_deg": (0,), "azimuths": (0.0, np.pi / 2),
               "tags_up_m": -1.0}
    cheap, dear, solved = np.zeros(7), np.array([0.3, 0, 0, 0, 0, 0, 0.0]), []

    def solve(kin, target, seed):   # the view toward +y (azimuth 90 deg) costs more
        solved.append(target[:3, 3].copy())
        return (dear if target[1, 3] > 0.01 else cheap).copy()

    assert np.array_equal(ins.aim(kin, solve, np.eye(4), (0, 0), np.zeros(7), **options)[0], cheap)
    solved.clear()
    q, view = ins.aim(kin, solve, np.eye(4), (0, 0), np.zeros(7), see=lambda cam: 3 if cam[1, 3] > 0.01 else 1,
                      **options)
    assert np.array_equal(q, dear) and view["seen"] == 3 and len(solved) == 1
    q, view = ins.aim(kin, solve, np.eye(4), (0, 0), np.zeros(7), around=((0.0, 0.0), (0.0, 0.05)), **options)
    assert view["aside_m"] == [0.0, 0.0] and len({tuple(t.round(4)) for t in solved}) == 4


def test_the_tools_footprint_is_its_datasheet_profile_moved_onto_the_measured_tip():
    """The tool rides the camera, so it covers the same pixels in every view: its profile of revolution about the
    mount's z, projected, moved so its tip lies on the gauge's measured tip (2026-10-22: the CAD mount put the tip
    11 mm off it, and the footprint then told which of 477 markers were read in 87% against 91%)."""
    from types import SimpleNamespace

    mount = np.eye(4)
    mount[:3, 3] = [0.0, 0.03, 0.05]   # 30 mm below the camera's axis, 50 mm out, along it
    kin = SimpleNamespace(arm="xarm", frame=lambda q, name: mount if name.endswith("tool_mount") else np.eye(4))
    k = np.array([[651.0, 0.0, 640.0], [0.0, 651.0, 360.0], [0.0, 0.0, 1.0]])
    profile = [(0.0, 0.01), (0.05, 0.01)]

    def at(x, y, z):
        return int(360 + 651 * y / z), int(640 + 651 * x / z)
    cad = ins.tool_footprint(kin, np.zeros(7), k, profile, "cam")
    moved = ins.tool_footprint(kin, np.zeros(7), k, profile, "cam", tip_cam=[0.02, 0.03, 0.1])
    assert cad[at(0.0, 0.03, 0.075)] and not cad[20, 1260] and 0.01 < cad.mean() < 0.5
    assert moved[at(0.02, 0.03, 0.075)] and not moved[at(-0.012, 0.03, 0.075)]


def test_view_targets_drop_a_tilted_pen_before_any_ik():
    page = np.eye(4)
    down = np.array([0.0, 0.0, -1.0])
    targets = list(ins.view_targets(page, (0.0, 0.0), np.eye(4), down, tilts_deg=(0, 45, 80), distances_m=(0.2,),
                                    azimuths=[0.0], rolls_deg=(0,), max_pen_tilt_deg=30.0))
    assert [t[0]["tilt_deg"] for t in targets] == [0.0]


def test_path_clear_refuses_a_way_that_passes_through_the_arm_itself():
    """The inspect moves bypass the session's guard; the view and the joint way to it are checked here."""
    def self_gap(q):  # the arm meets itself around joint_1 = 0.5 rad
        return abs(float(q[0]) - 0.5) - 0.1

    start = np.zeros(7)
    assert ins.path_clear(self_gap, start, np.array([0.3, 0, 0, 0, 0, 0, 0]))
    assert not ins.path_clear(self_gap, start, np.array([0.39, 0, 0, 0, 0, 0, 0]))  # 1 mm clear: under the margin
    assert not ins.path_clear(self_gap, start, np.array([1.0, 0, 0, 0, 0, 0, 0]))   # passes through it
    assert not ins.path_clear(self_gap, start, np.array([0.5, 0, 0, 0, 0, 0, 0]))   # ends inside it
    inside = np.array([0.45, 0, 0, 0, 0, 0, 0])
    assert ins.path_clear(self_gap, inside, np.array([0.0, 0, 0, 0, 0, 0, 0]))      # an arm inside backs out


def test_analyse_drops_views_far_from_the_expected_shift():
    """Two of three views matched ink 13 mm off (a misregistered view, or another drawing): the median
    alone reports their shift; the gate around the rig's known shift keeps the one good view."""
    pytest.importorskip("cv2")
    import cv2

    extent, ppm, clear = (-0.060, -0.085, 0.060, 0.085), 5.0, (0.110, 0.150)
    plan = np.array([[-0.025, 0.050], [-0.005, 0.050], [-0.005, 0.065]])
    program = {"ops": [{"op": "stroke", "points_m": plan.tolist()}]}
    h = round((extent[3] - extent[1]) * 1000 * ppm)
    w = round((extent[2] - extent[0]) * 1000 * ppm)

    def view(ink_shift):
        img = np.full((h, w), 200, dtype=np.uint8)
        px = ins.to_image_px(plan + np.asarray(ink_shift), extent, ppm)
        cv2.polylines(img, [np.round(px).astype(np.int32)], False, 30, 3)
        return img

    views = [view((-0.0065, -0.0005)), view((0.0065, 0.0)), view((0.0065, 0.0))]
    plain = ins.analyse(views, program, clear, extent, ppm)
    assert plain["ink"]["dx_m"] > 0.004   # the two bad views carry the median
    gated = ins.analyse(views, program, clear, extent, ppm, ink_prior_m=[-0.0065, -0.0005], ink_gate_m=0.003)
    assert gated["ink"]["views"] == 1 and gated["ink"]["used"] == [0] and gated["ink"]["gated"]
    assert abs(gated["ink"]["dx_m"] + 0.0065) < 0.001 and abs(gated["ink"]["dy_m"] + 0.0005) < 0.001
    assert "1 of 3 views" in ins.summary(gated)


def _fake_wrist_frame(data, num: int):
    from types import SimpleNamespace

    return SimpleNamespace(
        get_data=lambda: data,
        get_timestamp=lambda: float(num),
        get_frame_number=lambda: num,
        get_frame_timestamp_domain=lambda: "host",
    )


def _fake_wrist_pipe():
    from types import SimpleNamespace

    n = 0

    def wait_for_frames(timeout_ms):
        nonlocal n
        n += 1
        color = _fake_wrist_frame(np.full((4, 4, 3), n, np.uint8), n)
        depth = _fake_wrist_frame(np.full((4, 4), 1000 + n, np.uint16), n)
        return SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)

    return SimpleNamespace(wait_for_frames=wait_for_frames)


def _run_grab(cam, errors, observe=None):
    try:
        cam.grab_both(1, observe=observe)
    except BaseException as exc:
        errors.append(exc)


def test_wrist_camera_grab_both_keeps_depth_for_tap_under_lock():
    """A concurrent WristCamera.grab_both must not clear raw_depth before taking self.lock."""
    import threading
    import time
    from types import SimpleNamespace

    published, errors = [], []
    cam = ins.WristCamera.__new__(ins.WristCamera)
    cam.lock, cam.pipe, cam.align = threading.Lock(), _fake_wrist_pipe(), None
    cam.depth, cam.depth_scale = True, 1e-4
    cam.tap = SimpleNamespace(put=lambda c, d, s: published.append((int(c[0, 0, 0]), int(d[0, 0]), s)))
    cam.capture_timestamps, cam.raw_depth, cam.stamp_ns = [], [], None

    in_lock, release_lock = threading.Event(), threading.Event()

    def observe():
        in_lock.set()
        release_lock.wait(2.0)
        return [0.0]

    t1 = threading.Thread(target=_run_grab, args=(cam, errors, observe))
    t1.start()
    assert in_lock.wait(2.0)
    t2 = threading.Thread(target=_run_grab, args=(cam, errors))
    t2.start()
    time.sleep(0.05)
    release_lock.set()
    t1.join(3.0)
    t2.join(3.0)
    assert errors == []
    assert len(published) == 2
    assert {depth for _, depth, _ in published} == {1001, 1002}


@pytest.fixture(autouse=True)
def _cameras_on_usb(monkeypatch):
    """Every serial these fakes open is on USB: their pyrealsense2 lists no devices (test_an_absent_camera_...)."""
    monkeypatch.setattr(ins, "_on_usb", lambda rs, serial: True)


def test_an_absent_camera_is_refused_before_any_pipeline_starts(monkeypatch):
    """A D405 not on USB is refused at once: started for an absent camera, the pipeline waits for it at each rate
    WristCamera tries, about 30 s in all, and the session's safety state stopped publishing while its preview did."""
    import sys

    events: list[str] = []
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory(events))
    fake = _fake_realsense(events, fail_settle=False)
    other = SimpleNamespace(get_info=lambda _: "000000000002")
    fake.context = lambda: SimpleNamespace(query_devices=lambda: [other])
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    monkeypatch.undo()   # the autouse stub off: the real check reads the fake's devices
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory(events))
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    with pytest.raises(RuntimeError, match="No device connected: D405 000000000001 is not on USB"):
        ins.WristCamera(serial="000000000001", depth=False)
    assert events == ["claim_acquire", "claim_release"]
    assert ins._on_usb(fake, "000000000002")


def _fake_realsense(events: list, *, fail_settle: bool):
    intr = SimpleNamespace(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0, coeffs=[0.0] * 5,
                           model="brown_conrady", width=640, height=480)
    stream_profile = SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr))
    device = SimpleNamespace(supports=lambda _: False, get_info=lambda _: "000000000001")
    profile = SimpleNamespace(get_device=lambda: device, get_stream=lambda _: stream_profile)
    cfg = SimpleNamespace(enable_device=lambda s: None, enable_stream=lambda *a: None)

    def wait_for_frames(timeout_ms):
        if fail_settle:
            raise RuntimeError("Frame didn't arrive within 5000")
        return None

    pipe = SimpleNamespace(
        start=lambda c: events.append("pipe_start") or profile,
        wait_for_frames=wait_for_frames,
        stop=lambda: events.append("pipe_stop"),
    )
    return SimpleNamespace(
        pipeline=lambda: pipe, config=lambda: cfg, align=lambda s: None,
        stream=SimpleNamespace(color="color", depth="depth"),
        format=SimpleNamespace(bgr8="bgr8", z16="z16"),
        camera_info=SimpleNamespace(usb_type_descriptor="usb", serial_number="serial"),
    )


def _fake_claim_factory(events: list):
    return lambda: (events.append("claim_acquire") or SimpleNamespace(release=lambda: events.append("claim_release")))


def test_wrist_camera_init_failure_stops_pipeline_and_releases_claim(monkeypatch):
    """A failure during auto-exposure settle, tap/preview setup, or serial lookup must not leak the
    RealSense pipeline, tap, or wrist_claim lock."""
    import sys

    events: list[str] = []
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory(events))

    monkeypatch.setitem(sys.modules, "pyrealsense2", _fake_realsense(events, fail_settle=True))
    with pytest.raises(RuntimeError, match="Frame didn't arrive"):
        ins.WristCamera(serial="000000000001", depth=False)
    assert events == ["claim_acquire", "pipe_start", "pipe_stop", "claim_release"]

    events.clear()
    monkeypatch.setitem(sys.modules, "pyrealsense2", _fake_realsense(events, fail_settle=False))
    tap = SimpleNamespace(close=lambda: events.append("tap_close"))
    with pytest.raises(RuntimeError, match="preview failed"):
        ins.WristCamera(
            serial="000000000001", depth=False,
            tap=lambda cam: events.append("tap_open") or tap,
            preview=lambda: (_ for _ in ()).throw(RuntimeError("preview failed")),
        )
    assert events == ["claim_acquire", "pipe_start", "tap_open", "tap_close", "pipe_stop", "claim_release"]

    events.clear()
    monkeypatch.setattr(ins, "configured_serial", lambda: (_ for _ in ()).throw(RuntimeError("missing serial")))
    with pytest.raises(RuntimeError, match="missing serial"):
        ins.WristCamera(serial="", depth=False)
    assert events == ["claim_acquire", "claim_release"]


@pytest.mark.parametrize("failure, expected", [
    ("pipeline", ["claim_release"]),
    ("get_device", ["pipe_start", "pipe_stop", "claim_release"]),
    ("preview", ["pipe_start", "tap_close", "pipe_stop", "claim_release"]),
])
def test_camera_open_preserves_first_error_and_releases_acquired_resources(monkeypatch, failure, expected):
    import sys

    events = []
    original = RuntimeError(failure)

    def fail(*args):
        raise original

    def cleanup(name):
        events.append(name)
        if name == "tap_close":
            raise KeyboardInterrupt
        raise OSError(name)

    rs = _fake_realsense(events, fail_settle=False)
    pipe = rs.pipeline()
    start = pipe.start

    def start_pipe(config):
        profile = start(config)
        if failure == "get_device":
            profile.get_device = fail
        return profile

    pipe.start = start_pipe
    pipe.stop = lambda: cleanup("pipe_stop")
    if failure == "pipeline":
        rs.pipeline = fail
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", lambda: SimpleNamespace(release=lambda: cleanup("claim_release")))
    with pytest.raises(RuntimeError) as caught:
        ins.WristCamera(serial="test-camera", tap=lambda cam: SimpleNamespace(close=lambda: cleanup("tap_close")),
                        preview=fail)
    assert caught.value is original
    assert events == expected


def _timed_camera(samples):
    import threading

    stream = iter(samples)

    def read(timeout_ms):
        assert 0 < timeout_ms <= 5000
        color, depth, skew = next(stream)
        rgb = _fake_wrist_frame(np.full((1, 1, 3), color, np.uint8), color)
        z = _fake_wrist_frame(np.full((1, 1), depth, np.uint16), depth)
        z.get_timestamp = lambda: color + skew
        return SimpleNamespace(get_color_frame=lambda: rgb, get_depth_frame=lambda: z)

    cam = ins.WristCamera.__new__(ins.WristCamera)
    cam.lock, cam.pipe, cam.align = threading.Lock(), SimpleNamespace(wait_for_frames=read), None
    cam.depth, cam.depth_scale, cam.tap = True, 1e-4, None
    return cam


def test_wrist_retries_skew_and_duplicates_across_batches():
    cam = _timed_camera([(1, 15, -.54), (2, 15, -.54), (3, 17, 33), (4, 18, -.54), (5, 19, 0)])
    cam.grab_frames(1)
    calls = []
    frames = cam.grab_frames(2, observe=lambda: calls.append(1))
    assert len(calls) == 2
    assert [int(x[0, 0, 0]) for x in frames.colors] == [4, 5]
    assert [int(x[0, 0]) for x in frames.raw_depth] == [18, 19]
    assert [len(t["pair_rejections"]) for t in frames.timestamps] == [2, 0]


def test_wrist_bad_pairs_are_bounded_and_never_published():
    cam = _timed_camera([(1, 15, -100), (2, 16, float("nan")), (3, 17, 6)])
    cam.tap = SimpleNamespace(put=lambda *_: pytest.fail("published stale depth"))
    with pytest.raises(RuntimeError, match="no fresh wrist RGB-D pair"):
        cam.grab_both(1)


def test_wrist_skew_limit_follows_the_frame_rate():
    """At a USB 2 link's 5 fps a D405's depth stamps stand a steady 6 ms before its colour (the same exposure): taken.
    At 30 fps the 5 ms limit stands, and at any rate a pair a whole frame off is refused."""
    cam = _timed_camera([(1, 15, -6.03), (2, 16, -6.03)])
    cam.fps = 5
    frames = cam.grab_frames(2)
    assert [len(t["pair_rejections"]) for t in frames.timestamps] == [0, 0]
    cam = _timed_camera([(1, 15, -6.03), (2, 16, -6.03), (3, 17, -6.03)])
    cam.fps = 30
    with pytest.raises(RuntimeError, match="depth-color skew -6.030 ms"):
        cam.grab_frames(1)
    stamp = {"depth_domain": "Global Time", "color_domain": "Global Time", "depth_ms": 0.0, "color_ms": 200.0}
    assert ins._pair_error(stamp, None, 5) == "depth-color skew -200.000 ms"
    assert ins._max_skew_ms(None) == ins._max_skew_ms(30) == 5.0 and ins._max_skew_ms(5) == 25.0


def test_wrist_clock_domains_must_match():
    assert ins._pair_error({"depth_domain": "host", "color_domain": "device"}, None)


def test_wrist_exposure_config_validates_bounds_and_rejects_malformed_inputs():
    from tatbot_description import load_stack

    cfg = ins.wrist_exposure_config(ins.wrist_source(load_stack()).get("exposure"))
    assert cfg["auto_gain_limit"] == 34.0
    assert cfg["auto_exposure_limit_us"] is None
    assert cfg["roi"]["wrist_1"] == (0.35, 0.20, 0.55, 0.75)
    assert cfg["roi"]["wrist_2"] == (0.45, 0.20, 0.65, 0.75)
    assert cfg["roi"]["default"] == (0.30, 0.20, 0.70, 0.75)

    assert ins.wrist_exposure_config(None) == {
        "auto_gain_limit": None, "auto_exposure_limit_us": None,
        "auto_gain_limit_disable": False, "auto_exposure_limit_disable": False, "roi": {},
    }
    assert ins.wrist_exposure_config({"auto_gain_limit": 0, "auto_exposure_limit_us": None}) == {
        "auto_gain_limit": None, "auto_exposure_limit_us": None,
        "auto_gain_limit_disable": True, "auto_exposure_limit_disable": True, "roi": {},
    }

    for bad in [
        "bad",
        {"unknown_key": 1},
        {1: "x", "foo": 2},
        {"auto_gain_limit": True},
        {"auto_gain_limit": float("nan")},
        {"auto_gain_limit": float("inf")},
        {"auto_gain_limit": 10**401},
        {"auto_gain_limit": 15.0},
        {"auto_gain_limit": 249.0},
        {"auto_exposure_limit_us": False},
        {"auto_exposure_limit_us": -100.0},
        {"auto_exposure_limit_us": float("nan")},
        {"auto_exposure_limit_us": 10**401},
        {"roi": [0.1, 0.1, 0.9, 0.9]},
        {"roi": {"": [0.1, 0.1, 0.9, 0.9]}},
        {"roi": {"wrist_3": [0.1, 0.1, 0.9, 0.9]}},
        {"roi": {"wrist_1": None}},
        {"roi": {1: [0.1, 0.1, 0.9, 0.9]}},
        {"roi": {"wrist_1": [0.5, 0.2, 0.5, 0.7]}},
        {"roi": {"wrist_1": [-0.1, 0.2, 0.5, 0.7]}},
        {"roi": {"wrist_1": [0.1, 0.2, 1.1, 0.7]}},
        {"roi": {"wrist_1": [0.1, 0.2, float("nan"), 0.7]}},
        {"roi": {"wrist_1": [True, 0.2, 0.5, 0.7]}},
        {"roi": {"wrist_1": [0.1, 0.2, 0.5]}},
    ]:
        with pytest.raises(ValueError):
            ins.wrist_exposure_config(bad)


def test_roi_pixels_maps_normalized_boxes_to_inclusive_stream_bounds():
    assert ins.roi_pixels((0.35, 0.20, 0.55, 0.75), 1280, 720) == (448, 144, 703, 539)
    assert ins.roi_pixels((0.45, 0.20, 0.65, 0.75), 1280, 720) == (576, 144, 831, 539)
    assert ins.roi_pixels((0.35, 0.20, 0.55, 0.75), 640, 360) == (224, 72, 351, 269)
    assert ins.roi_pixels((0.35, 0.20, 0.55, 0.75), 480, 270) == (168, 54, 263, 202)
    assert ins.roi_pixels((0.125, 0.125, 0.625, 0.625), 20, 20) == (3, 3, 12, 12)
    assert ins.roi_pixels((0.0, 0.0, 1.0, 1.0), 2, 2) == (0, 0, 1, 1)
    with pytest.raises(ValueError):
        ins.roi_pixels((0.35, 0.20, 0.55, 0.75), 1, 720)
    with pytest.raises(ValueError):
        ins.roi_pixels((0.35, 0.20, 0.55, 0.75), True, 720)


class _FakeROI:
    min_x = min_y = max_x = max_y = 0


class _FakeExposureSensor:
    def __init__(self, opts, events: list, *, fail_roi_calls: int = 0):
        self.opts, self.events, self.fail_roi_calls = opts, events, fail_roi_calls
        self.values, self.roi, self.roi_attempts = {}, None, 0

    def get_depth_scale(self):
        return 1e-4

    def supports(self, opt):
        return opt in {self.opts.enable_auto_exposure, self.opts.auto_gain_limit_toggle, self.opts.auto_gain_limit,
                       self.opts.auto_exposure_limit_toggle, self.opts.auto_exposure_limit}

    def get_option_range(self, opt):
        if opt == self.opts.auto_gain_limit:
            return SimpleNamespace(min=16.0, max=248.0, step=1.0)
        return SimpleNamespace(min=1.0, max=200000.0, step=1.0)

    def set_option(self, opt, value):
        self.values[opt] = float(value)
        self.events.append(("set_option", opt, float(value)))

    def get_option(self, opt):
        return self.values.get(opt, 0.0)

    def is_roi_sensor(self):
        return True

    def as_roi_sensor(self):
        return self

    def set_region_of_interest(self, roi):
        self.roi_attempts += 1
        coords = (roi.min_x, roi.min_y, roi.max_x, roi.max_y)
        self.events.append(("set_roi", coords))
        if self.roi_attempts <= self.fail_roi_calls:
            raise RuntimeError("hwmon command 0x75 failed")
        self.roi = coords

    def get_region_of_interest(self):
        out = _FakeROI()
        out.min_x, out.min_y, out.max_x, out.max_y = self.roi
        return out


def _fake_exposure_realsense(events: list, *, serial: str, width: int = 1280, height: int = 720,
                             fail_roi_calls: int = 0, with_resolve: bool = True):
    opts = SimpleNamespace(
        enable_auto_exposure="enable_auto_exposure",
        auto_gain_limit_toggle="auto_gain_limit_toggle",
        auto_gain_limit="auto_gain_limit",
        auto_exposure_limit_toggle="auto_exposure_limit_toggle",
        auto_exposure_limit="auto_exposure_limit",
    )
    meta_keys = SimpleNamespace(
        actual_exposure="actual_exposure", gain_level="gain_level", auto_exposure="auto_exposure",
        exposure_roi_left="exposure_roi_left", exposure_roi_right="exposure_roi_right",
        exposure_roi_top="exposure_roi_top", exposure_roi_bottom="exposure_roi_bottom",
    )
    sensor = _FakeExposureSensor(opts, events, fail_roi_calls=fail_roi_calls)
    intr = SimpleNamespace(fx=650.0, fy=650.0, ppx=width / 2.0, ppy=height / 2.0, coeffs=[0.0] * 5,
                           model="brown_conrady", width=width, height=height)
    ext = SimpleNamespace(rotation=[1, 0, 0, 0, 1, 0, 0, 0, 1], translation=[0.0, 0.0, 0.0])
    vsp = SimpleNamespace(get_intrinsics=lambda: intr, get_extrinsics_to=lambda _: ext)
    sp = SimpleNamespace(as_video_stream_profile=lambda: vsp)
    device = SimpleNamespace(
        supports=lambda _: False,
        get_info=lambda _: serial,
        first_depth_sensor=lambda: sensor,
        query_sensors=lambda: [sensor],
    )
    profile = SimpleNamespace(get_device=lambda: device, get_stream=lambda _: sp)

    class Cfg:
        def enable_device(self, s):
            pass

        def enable_stream(self, *a):
            pass

    if with_resolve:
        Cfg.resolve = lambda self, pipe: (events.append(("resolve",)) or profile)

    wait_count = [0]

    def wait_for_frames(timeout_ms):
        wait_count[0] += 1
        if wait_count[0] <= 2:
            events.append(("wait_frame", wait_count[0]))
        return None

    pipe = SimpleNamespace(
        start=lambda c: (events.append(("pipe_start",)) or profile),
        wait_for_frames=wait_for_frames,
        stop=lambda: events.append(("pipe_stop",)),
    )
    rs = SimpleNamespace(
        pipeline=lambda: pipe, config=Cfg, align=lambda s: None,
        stream=SimpleNamespace(color="color", depth="depth"),
        format=SimpleNamespace(bgr8="bgr8", z16="z16"),
        camera_info=SimpleNamespace(usb_type_descriptor="usb", serial_number="serial"),
        option=opts, frame_metadata_value=meta_keys, region_of_interest=_FakeROI,
    )
    return rs, sensor, wait_count


def test_wrist_camera_sets_prestart_gain_limit_and_post_first_frame_role_roi(monkeypatch):
    """Auto-gain limit is applied pre-start (toggle before value) and role-specific AE ROI after the first frame,
    with 1-frame transient retry and full 30-frame settle."""
    import sys

    events = []
    rs, sensor, wait_count = _fake_exposure_realsense(events, serial="s-w1", fail_roi_calls=1, with_resolve=True)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory([]))
    monkeypatch.setattr(ins, "_camera_role", lambda serial: "wrist_1" if serial == "s-w1" else "wrist_2")

    exposure = {"auto_gain_limit": 48, "auto_exposure_limit_us": 25000,
                "roi": {"wrist_1": [0.35, 0.20, 0.55, 0.75], "wrist_2": [0.45, 0.20, 0.65, 0.75]}}
    cam = ins.WristCamera(serial="s-w1", width=1280, height=720, depth=True, exposure=exposure)
    cam.close()

    assert wait_count[0] == 30
    start_idx = events.index(("pipe_start",))
    assert events.index(("set_option", "auto_gain_limit_toggle", 1.0)) < events.index(("set_option", "auto_gain_limit", 48.0)) < start_idx
    assert events.index(("set_option", "auto_exposure_limit_toggle", 1.0)) < events.index(("set_option", "auto_exposure_limit", 25000.0)) < start_idx
    first_roi_idx = events.index(("set_roi", (448, 144, 703, 539)))
    assert events.index(("wait_frame", 1)) < first_roi_idx < events.index(("wait_frame", 2))
    assert sensor.roi_attempts == 2
    assert cam.exposure_applied == {
        "role": "wrist_1", "auto_gain_limit": 48.0, "auto_exposure_limit_us": 25000.0,
        "gain_limit_stage": "pre_start", "exposure_limit_stage": "pre_start", "limits_stage": "pre_start",
        "roi_requested_px": [448, 144, 703, 539], "roi_readback_px": [448, 144, 703, 539], "roi_confirmed": True,
    }
    assert cam.depth_metadata["exposure"] == cam.exposure_applied

    # wrist_2 gets the mirrored skin-patch ROI and falls back to post-start limits when cfg.resolve is absent.
    events2 = []
    rs2, _, wait_count2 = _fake_exposure_realsense(events2, serial="s-w2", width=640, height=360,
                                                   fail_roi_calls=0, with_resolve=False)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs2)
    cam2 = ins.WristCamera(serial="s-w2", width=640, height=360, depth=True, exposure=exposure)
    cam2.close()
    assert wait_count2[0] == 30
    assert cam2.exposure_applied["roi_readback_px"] == [288, 72, 415, 269]
    assert cam2.exposure_applied["auto_gain_limit"] == 48.0
    assert cam2.exposure_applied["limits_stage"] == "post_start_next_session"


def test_wrist_camera_continues_cleanly_when_roi_fails_after_retry(monkeypatch, capsys):
    import sys

    events = []
    rs, sensor, wait_count = _fake_exposure_realsense(events, serial="s-err", fail_roi_calls=5, with_resolve=True)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory([]))
    monkeypatch.setattr(ins, "_camera_role", lambda _: "")

    cam = ins.WristCamera(serial="s-err", width=1280, height=720, depth=True,
                          exposure={"auto_gain_limit": 48, "roi": {"default": [0.30, 0.20, 0.70, 0.75]}})
    cam.close()
    assert sensor.roi_attempts == 2 and wait_count[0] == 30
    assert "AE ROI [384, 144, 895, 539] not set" in capsys.readouterr().err
    assert cam.exposure_applied["auto_gain_limit"] == 48.0
    assert cam.exposure_applied["limits_stage"] == "pre_start"
    assert cam.exposure_applied["roi_requested_px"] == [384, 144, 895, 539]
    assert cam.exposure_applied["roi_readback_px"] is None
    assert cam.exposure_applied["roi_confirmed"] is False
    assert "hwmon" in cam.exposure_applied["roi_error"]


def test_exposure_metadata_summary_and_high_saturation_warning(tmp_path):
    from tatbot_session import drawrun, state
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import GaugeRead

    rs = SimpleNamespace(frame_metadata_value=SimpleNamespace(
        actual_exposure="exp", gain_level="gain", auto_exposure="ae",
        exposure_roi_left="l", exposure_roi_right="r", exposure_roi_top="t", exposure_roi_bottom="b",
    ))
    md = {"exp": 31979, "gain": 31, "ae": 1, "l": 448, "r": 703, "t": 144, "b": 539}
    frame = SimpleNamespace(supports_frame_metadata=lambda k: k in md, get_frame_metadata=md.__getitem__)
    assert ins._exposure(rs, frame) == {
        "actual_exposure": 31979, "gain_level": 31, "auto_exposure": 1,
        "exposure_roi_left": 448, "exposure_roi_right": 703, "exposure_roi_top": 144, "exposure_roi_bottom": 539,
    }

    s1 = ins.exposure_sample(
        {"exposure": {"role": "wrist_1", "roi_px": [448, 144, 703, 539], "auto_gain_limit": 48.0}},
        [{"depth_settings": {"gain_level": 28, "actual_exposure": 31979}}],
    )
    s2 = ins.exposure_sample(
        {"exposure": {"role": "wrist_1", "roi_readback_px": [448, 144, 703, 539], "auto_gain_limit": 48.0}},
        [{"depth_settings": {"gain_level": 33, "actual_exposure": 31979}}],
    )
    events = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: events.append((kind, fields)))
    assert drawrun.record_wrist_exposure(run, [SimpleNamespace(arm="xarm", wrist_exposure=[])]) is None
    line = drawrun.record_wrist_exposure(run, [SimpleNamespace(arm="xarm", wrist_exposure=[s1, s2, {"gain_min": float("nan")}])])
    assert line == "wrist exposure (diagnostic): role=wrist_1 roi=[448,144,703,539] gain_limit=48 gain=28..33 exp_us=31979"
    assert events == [("wrist_exposure", {
        "role": "wrist_1", "roi_px": [448, 144, 703, 539], "auto_gain_limit": 48.0,
        "gain_min": 28.0, "gain_max": 33.0, "exp_us_min": 31979.0, "exp_us_max": 31979.0,
    })]
    assert line in (tmp_path / "console.log").read_text(encoding="utf-8")

    # High-saturation warning fires at >= 35% and stays quiet below 35%; missing-depth warning fires at >= 60%.
    def run_hold(sat_share, no_depth_share=0.25):
        logged = []
        ex = state.bare(ArmExecutor)
        ex.arm = "xarm"
        ex.stack = {"page": {"surface": {"mode": "fitted", "frames": 3}, "height": {"gauge_spread_m": 0.0005}}}
        ex.motion = {"touch": {"settle_s": 0.0}}
        ex.clock = SimpleNamespace(now=lambda: 1.0, sleep=lambda s: None)
        ex.io = SimpleNamespace(measured=lambda: np.zeros(7))
        ex.kin = SimpleNamespace(fk=lambda q: np.eye(4))
        ex.node = SimpleNamespace(event=lambda *a, **k: logged.append(k.get("text", "")))
        ex.page_record = {"setup_index": 0, "gauge": []}
        ex._hold_travel = lambda *a, **k: None
        ex._hold_tip = lambda *a, **k: None
        ex._sensing = SimpleNamespace(
            wrist="real",
            gauge=lambda *a, **k: GaugeRead(
                [0.012, 0.012], np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.zeros((0, 3)),
                skin_saturated_share=sat_share, skin_no_depth_share=no_depth_share,
            ),
        )
        ex._gauge_hold(0, [0.0, 0.0], 0.012, np.eye(4), np.eye(4))
        return logged

    assert any("skin patch saturation 42.0% (>= 35%)" in msg for msg in run_hold(0.42))
    assert not any("skin patch saturation" in msg for msg in run_hold(0.20))
    assert any("skin patch missing depth 68.0% (>= 60%)" in msg for msg in run_hold(0.20, 0.68))
    assert not any("skin patch missing depth" in msg for msg in run_hold(0.20, 0.50))


def test_device_roi_unconfirmed_when_getter_fails_and_step_quantization(monkeypatch):
    """Failed ROI readback must never fabricate confirmed coordinates; frame metadata confirms independently;
    capability probe RuntimeError, setter TypeError, per-limit fallback and step quantization stay non-fatal."""
    import sys

    events = []
    rs, sensor, _ = _fake_exposure_realsense(events, serial="s-w1", width=1280, height=720, with_resolve=True)
    sensor.get_region_of_interest = lambda: (_ for _ in ()).throw(RuntimeError("getter unavailable"))
    # Step=2 quantization: requesting 49 clamps/quantizes to 50.
    sensor.get_option_range = lambda opt: (
        SimpleNamespace(min=16.0, max=248.0, step=2.0)
        if opt == sensor.opts.auto_gain_limit else SimpleNamespace(min=1.0, max=200000.0, step=1.0)
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory([]))
    monkeypatch.setattr(ins, "_camera_role", lambda _: "wrist_1")

    cam = ins.WristCamera(
        serial="s-w1", width=1280, height=720, depth=True,
        exposure={"auto_gain_limit": 49, "roi": {"wrist_1": [0.35, 0.20, 0.55, 0.75]}},
    )
    cam.close()
    assert cam.exposure_applied["auto_gain_limit"] == 50.0
    assert cam.exposure_applied["roi_requested_px"] == [448, 144, 703, 539]
    assert cam.exposure_applied["roi_readback_px"] is None
    assert cam.exposure_applied["roi_confirmed"] is False
    assert "getter unavailable" in cam.exposure_applied["roi_readback_error"]

    # Without frame ROI metadata, summary must report roi=unconfirmed, never the requested bounds.
    s_no_meta = ins.exposure_sample(cam.depth_metadata, [{"depth_settings": {"gain_level": 30}}])
    assert "roi_px" not in s_no_meta and s_no_meta["roi_unconfirmed"] is True
    line_unconf = ins.exposure_summary([s_no_meta])
    assert "roi=unconfirmed" in line_unconf and "[448,144,703,539]" not in line_unconf

    # With frame metadata reporting full-frame ROI, surface the actual camera ROI rather than requested bounds.
    s_full = ins.exposure_sample(
        cam.depth_metadata,
        [{"depth_settings": {"gain_level": 30, "exposure_roi_left": 0, "exposure_roi_top": 0,
                             "exposure_roi_right": 1279, "exposure_roi_bottom": 719}}],
    )
    assert s_full["roi_px"] == [0, 0, 1279, 719]
    assert s_full["frame_roi_px"] == [0, 0, 1279, 719]
    line_full = ins.exposure_summary([s_full])
    assert "roi=[0,0,1279,719]" in line_full and "[448,144,703,539]" not in line_full

    # Capability probe RuntimeError + setter TypeError + cfg.resolve RuntimeError must not abort startup.
    events2 = []
    rs2, sensor2, _ = _fake_exposure_realsense(events2, serial="s-probe", with_resolve=True)
    rs2.config.resolve = lambda self, pipe: (_ for _ in ()).throw(RuntimeError("resolve refused"))
    sensor2.supports = lambda opt: (_ for _ in ()).throw(RuntimeError("supports failed"))
    sensor2.set_region_of_interest = lambda roi: (_ for _ in ()).throw(TypeError("bad roi type"))
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs2)
    cam2 = ins.WristCamera(
        serial="s-probe", width=1280, height=720, depth=True,
        exposure={"auto_gain_limit": 48, "roi": {"default": [0.30, 0.20, 0.70, 0.75]}},
    )
    cam2.close()
    assert cam2.exposure_applied["roi_confirmed"] is False

    # Partial pre-start limit success (gain ok, exposure fails pre-start) still falls back for exposure post-start.
    events3 = []
    rs3, sensor3, _ = _fake_exposure_realsense(events3, serial="s-part", with_resolve=True)
    orig_set = sensor3.set_option
    exp_failed_once = [False]

    def set_opt(opt, val):
        if opt == sensor3.opts.auto_exposure_limit and not exp_failed_once[0]:
            exp_failed_once[0] = True
            raise RuntimeError("transient pre-start failure")
        return orig_set(opt, val)

    sensor3.set_option = set_opt
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs3)
    cam3 = ins.WristCamera(
        serial="s-part", width=1280, height=720, depth=True,
        exposure={"auto_gain_limit": 48, "auto_exposure_limit_us": 20000},
    )
    cam3.close()
    assert cam3.exposure_applied["auto_gain_limit"] == 48.0
    assert cam3.exposure_applied["auto_exposure_limit_us"] == 20000.0
    assert cam3.exposure_applied["gain_limit_stage"] == "pre_start"
    assert cam3.exposure_applied["exposure_limit_stage"] == "post_start_next_session"
    assert cam3.exposure_applied["limits_stage"] == "mixed"
    summary3 = ins.exposure_summary([ins.exposure_sample(cam3.depth_metadata, [])])
    assert "gain_limit=48 " in summary3 and "gain_limit=48(next_session)" not in summary3
    assert "exp_limit_us=20000(next_session)" in summary3

    # Reverse mixed stage: exposure succeeds pre-start, gain falls back post-start.
    events4 = []
    rs4, sensor4, _ = _fake_exposure_realsense(events4, serial="s-part2", with_resolve=True)
    orig_set4 = sensor4.set_option
    gain_failed_once = [False]

    def set_opt4(opt, val):
        if opt == sensor4.opts.auto_gain_limit and not gain_failed_once[0]:
            gain_failed_once[0] = True
            raise RuntimeError("transient gain failure")
        return orig_set4(opt, val)

    sensor4.set_option = set_opt4
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs4)
    cam4 = ins.WristCamera(
        serial="s-part2", width=1280, height=720, depth=True,
        exposure={"auto_gain_limit": 48, "auto_exposure_limit_us": 20000},
    )
    cam4.close()
    assert cam4.exposure_applied["gain_limit_stage"] == "post_start_next_session"
    assert cam4.exposure_applied["exposure_limit_stage"] == "pre_start"
    summary4 = ins.exposure_summary([ins.exposure_sample(cam4.depth_metadata, [])])
    assert "gain_limit=48(next_session)" in summary4
    assert "exp_limit_us=20000" in summary4 and "exp_limit_us=20000(next_session)" not in summary4


def test_explicit_opt_out_clears_firmware_limit_custom_stack_idle_opener_and_roi_enables_ae(monkeypatch):
    """Reopening with auto_gain_limit=0 clears the firmware toggle; custom stack without exposure never reloads
    checkout stack.yaml; idle_feed forwards effective exposure; ROI-only turns AE on from manual mode."""
    import sys

    from tatbot_session import state
    from tatbot_session.executor import ArmExecutor

    # Stateful sensor reused across two opens: 48 -> 0 must actively write toggle=0 pre-start.
    events = []
    rs, sensor, _ = _fake_exposure_realsense(events, serial="s-stateful", with_resolve=True)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory([]))
    monkeypatch.setattr(ins, "_camera_role", lambda _: "")

    cam1 = ins.WristCamera(serial="s-stateful", width=1280, height=720, depth=True, exposure={"auto_gain_limit": 48})
    cam1.close()
    assert sensor.values["auto_gain_limit_toggle"] == 1.0
    assert sensor.values["auto_gain_limit"] == 48.0

    events.clear()
    cam2 = ins.WristCamera(serial="s-stateful", width=1280, height=720, depth=True, exposure={"auto_gain_limit": 0})
    cam2.close()
    assert sensor.values["auto_gain_limit_toggle"] == 0.0
    assert events.index(("set_option", "auto_gain_limit_toggle", 0.0)) < events.index(("pipe_start",))
    assert cam2.exposure_applied == {}

    # Custom stack without exposure must NOT apply checkout stack.yaml defaults.
    events.clear()
    sensor.roi = None
    cam3 = ins.open_wrist_camera("s-unreg", stack={"wrist_source": {"mode": "device"}},
                                 width=1280, height=720, depth=True)
    cam3.close()
    assert cam3.exposure_applied == {}
    assert not any(ev[0] in ("set_option", "set_roi") for ev in events)

    # ROI-only on a previously manual sensor (auto_exposure=0) must turn auto_exposure on (1.0).
    events.clear()
    sensor.values["enable_auto_exposure"] = 0.0
    cam4 = ins.WristCamera(serial="s-stateful", width=1280, height=720, depth=True,
                           exposure={"roi": {"default": [0.30, 0.20, 0.70, 0.75]}})
    cam4.close()
    assert sensor.values["enable_auto_exposure"] == 1.0
    assert cam4.exposure_applied["roi_confirmed"] is True

    # Idle opener forwards effective exposure config from self.stack.
    captured_openers = []
    monkeypatch.setattr(ins.wrist_tap, "previews", lambda *a, open_camera=None, **kw: captured_openers.append(open_camera) or (lambda: None))
    monkeypatch.setattr(ins.wrist_claim, "IdleFeed", lambda start, **kw: SimpleNamespace(start=start, kw=kw))
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.repo = ins.repo_root()
    custom_exp = {"auto_gain_limit": 32, "roi": {"wrist_1": [0.35, 0.20, 0.55, 0.75]}}
    ex.stack = {
        "hardware": "real",
        "wrist_source": {"mode": "device", "exposure": custom_exp},
        "wrist_tap": {"enabled": True, "preview": {}, "idle": {"enabled": True, "cameras": ["wrist_1"]}},
    }
    assert ex.idle_feed() is not None
    assert captured_openers[-1].keywords["exposure"] == custom_exp


def test_owner_camera_partial_device_metadata_multi_camera_summary_and_further_frames(monkeypatch, tmp_path):
    """OwnerWristCamera forwards effective options and per-frame gain/exposure/ROI; device partial depth settings
    fall back per field to color; multi-camera summary groups per camera; _further_frames records samples."""
    import json
    import queue
    import time

    from tatbot_session import drawrun, state, track
    from tatbot_session import owner_camera as oc
    from tatbot_session.executor import ArmExecutor

    # End-to-end OwnerWristCamera.grab_frames(1) with wire exposure metadata.
    w, h = 8, 6
    now = time.time_ns()
    stamps = {"host_unix_ns": now + 3_000_000, "normalized_unix_ns": now, "source_domain": "RealSenseGlobal"}
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "fx": 400.0, "fy": 401.0, "ppx": 4.0, "ppy": 3.0,
                  "width": w, "height": h, "model": "brown_conrady", "distortion_coefficients": [0.0] * 5}
    eff_opts = {
        "requested": {"role": "wrist_1"},
        "sensors": [{
            "depth": True, "color": True,
            "options": {
                "auto_gain_limit_toggle": {"requested": 1.0, "effective": 1.0},
                "auto_gain_limit": {"requested": 48.0, "effective": 48.0, "prestart_status": "applied"},
                "auto_exposure_roi": {"requested": [448, 144, 703, 539], "effective": [448, 144, 703, 539], "status": "applied"},
            },
        }],
    }
    attrs = {
        "device_serial": "s-owner-w1", "frame_number": "1", "intrinsics": json.dumps(intrinsics),
        "actual_exposure_us": "31979", "gain_level": "31",
        "exposure_roi_left": "448", "exposure_roi_top": "144",
        "exposure_roi_right": "703", "exposure_roi_bottom": "539",
        "effective_sensor_options": json.dumps(eff_opts), "capture_epoch": "ep-1",
    }
    color = {"metadata": {"sensor_name": "realsense1_color", "sequence": 1, "timestamps": stamps,
                          "attributes": attrs,
                          "profile": {"width": w, "height": h, "fps_num": 15, "fps_den": 1, "format": "Bgr8"}},
             "payload": {"Video": {"format": "Bgr8", "width": w, "height": h, "bytes": w * h * 3}}}
    depth = {"metadata": {"sensor_name": "realsense1_depth", "sequence": 1, "timestamps": stamps,
                          "attributes": {**attrs, "aligned_to": "realsense1_color", "depth_units_m": "0.0001"},
                          "profile": {"width": w, "height": h, "fps_num": 15, "fps_den": 1, "format": "Z16"}},
             "payload": {"Depth": {"width": w, "height": h, "bytes": w * h * 2}}}
    header = {"magic": "tatbot-vision-frame-set", "version": 1, "sequence": 1,
              "timestamp_basis": "normalized_unix_ns", "timestamp_ns": now, "maximum_skew_ns": 0,
              "frames": [color, depth]}
    payloads = [np.zeros((h, w, 3), np.uint8).tobytes(), np.full((h, w), 1000, "<u2").tobytes()]

    q_sets: queue.Queue = queue.Queue()
    q_sets.put((header, payloads))
    reader = SimpleNamespace(
        receive_raw=lambda: q_sets.get(timeout=5),
        close=lambda: None,
    )
    stream = oc.OwnerStream("/nowhere.sock", keep=4, connect=lambda: reader)
    cam = oc.OwnerWristCamera("s-owner-w1", depth=True, stream=stream, wait_s=2.0)
    try:
        frames = cam.grab_frames(1)
        sample = ins.exposure_sample(frames.meta, frames.timestamps)
        assert sample is not None
        assert sample["role"] == "wrist_1"
        assert sample["roi_px"] == [448, 144, 703, 539]
        assert sample["frame_roi_px"] == [448, 144, 703, 539]
        assert sample["auto_gain_limit"] == 48.0
        assert sample["gain_min"] == 31 and sample["gain_max"] == 31
        assert sample["exp_us_min"] == 31979 and sample["exp_us_max"] == 31979
    finally:
        cam.close()
        stream.close()

    # Device-mode partial depth_settings (only auto_exposure) falls back per field to color_settings.
    partial = ins.exposure_sample(
        {"serial": "s-dev"},
        [{"depth_settings": {"auto_exposure": 1}, "color_settings": {"gain_level": 29, "actual_exposure": 15000}}],
    )
    assert partial["gain_min"] == 29 and partial["exp_us_min"] == 15000

    # Two-camera summary preserves camera identity with zero cross-attribution.
    w1_s = ins.exposure_sample(
        {"exposure": {"role": "wrist_1", "roi_readback_px": [448, 144, 703, 539]}},
        [{"depth_settings": {"gain_level": 70}}],
    )
    w2_s = ins.exposure_sample(
        {"exposure": {"role": "wrist_2"}},
        [{"depth_settings": {"gain_level": 20}}],
    )
    stats = ins.exposure_stats([w1_s, w2_s])
    assert stats == {"cameras": [
        {"role": "wrist_1", "roi_px": [448, 144, 703, 539], "gain_min": 70.0, "gain_max": 70.0},
        {"role": "wrist_2", "gain_min": 20.0, "gain_max": 20.0},
    ]}
    line = ins.exposure_summary([w1_s, w2_s])
    assert line == "wrist exposure (diagnostic): role=wrist_1 roi=[448,144,703,539] gain=70; role=wrist_2 gain=20"

    # Further-camera grabs record exposure samples tagged with that view's role.
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.stack = {"page": {"locate": {"cameras": ["wrist_2"]}}}
    ex._cam = SimpleNamespace()
    ex.run_dir = None
    ex._constellation_primary_cal = lambda: {}
    other_frames = ins.WristFrames(
        [np.zeros((2, 2, 3), np.uint8)], [np.zeros((2, 2), np.float32)], [np.zeros((2, 2), np.uint16)],
        {"serial": "s-w2"}, [{"depth_settings": {"gain_level": 24, "actual_exposure": 12000}}], 1,
    )
    other_cam = SimpleNamespace(grab_frames=lambda n, fresh=True: other_frames)
    monkeypatch.setattr(track, "views", lambda _ex, roles, cal: [{"role": "wrist_2"}])
    monkeypatch.setattr(track, "view_camera", lambda _cam, view: other_cam)
    out = ex._further_frames(None, np.zeros(7), 1, allow_uncalibrated=True)
    assert len(out) == 1
    assert len(ex.wrist_exposure) == 1
    assert ex.wrist_exposure[0]["role"] == "wrist_2"
    assert ex.wrist_exposure[0]["gain_min"] == 24
    # Suppress unused tmp_path lint while verifying record_wrist_exposure handles multi-camera cleanly.
    recorded = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: recorded.append((kind, fields)))
    assert drawrun.record_wrist_exposure(run, [SimpleNamespace(arm="xarm", wrist_exposure=[w1_s, w2_s])]) == line


def test_malformed_skin_shares_and_none_wrist_exposure_closeout(tmp_path):
    """Malformed skin shares must never raise or emit invalid warnings while preserving valid gauge heights;
    wrist_exposure=None on a partial executor must never interrupt release_arms or finalization."""
    from tatbot_session import drawrun, state
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.ports import GaugeRead

    for bad_sat in ("bad", float("inf"), True):
        logged = []
        ex = state.bare(ArmExecutor)
        ex.arm = "xarm"
        ex.stack = {"page": {"surface": {"mode": "fitted", "frames": 3}, "height": {"gauge_spread_m": 0.0005}}}
        ex.motion = {"touch": {"settle_s": 0.0}}
        ex.clock = SimpleNamespace(now=lambda: 1.0, sleep=lambda s: None)
        ex.io = SimpleNamespace(measured=lambda: np.zeros(7))
        ex.kin = SimpleNamespace(fk=lambda q: np.eye(4))
        ex.node = SimpleNamespace(event=lambda *a, _logged=logged, **k: _logged.append(k.get("text", "")))
        ex.page_record = {"setup_index": 0, "gauge": []}
        ex._hold_travel = lambda *a, **k: None
        ex._hold_tip = lambda *a, **k: None
        ex._sensing = SimpleNamespace(
            wrist="real",
            gauge=lambda *a, _sat=bad_sat, **k: GaugeRead(
                [0.012, 0.012], np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.zeros((0, 3)),
                skin_saturated_share=_sat, skin_no_depth_share=0.25,
            ),
        )
        read = ex._gauge_hold(0, [0.0, 0.0], 0.012, np.eye(4), np.eye(4))
        assert read is not None and read["height_m"] == pytest.approx(0.012)
        assert "skin_saturated_share" not in read
        assert ex.wrist_gauge_skin == []
        assert not any("skin patch saturation" in msg for msg in logged)

    # Two-executor closeout with wrist_exposure=None must release BOTH arms and finalize cleanly.
    ended = []

    def fake_ex(arm, exp):
        return SimpleNamespace(
            arm=arm,
            plan_slowdowns=SimpleNamespace(snapshot=lambda: None),
            wrist_exposure=exp,
            pipeline_trace="t",
            io=SimpleNamespace(pipeline_trace="t"),
            end_goal=lambda a=arm: ended.append(a),
        )

    ex1 = fake_ex("xarm_a", None)
    ex2 = fake_ex("xarm_b", [{"role": "wrist_1", "gain_min": 25.0, "gain_max": 25.0}])
    snaps = drawrun.release_arms([ex1, ex2])
    assert ended == ["xarm_a", "xarm_b"]
    assert snaps[0].wrist_exposure == []
    events = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: events.append((kind, fields)))
    line = drawrun.record_wrist_exposure(run, snaps)
    assert line == "wrist exposure (diagnostic): role=wrist_1 gain=25"
    # Direct call with wrist_exposure=None must also succeed.
    assert drawrun.record_wrist_exposure(run, [SimpleNamespace(arm="xarm_a", wrist_exposure=None)]) is None


def _wire_exposure_packet(serial: str, number: int, gain: int, limit: int, roi: list[int], epoch: str):
    import json
    import time

    w, h = 8, 6
    now = time.time_ns()
    stamps = {"host_unix_ns": now + 3_000_000, "normalized_unix_ns": now, "source_domain": "RealSenseGlobal"}
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "fx": 400.0, "fy": 401.0, "ppx": 4.0, "ppy": 3.0,
                  "width": w, "height": h, "model": "brown_conrady", "distortion_coefficients": [0.0] * 5}
    eff_opts = {
        "requested": {"role": "wrist_1"},
        "sensors": [{
            "depth": True, "color": True,
            "options": {
                "auto_gain_limit_toggle": {"requested": 1.0, "effective": 1.0, "prestart_status": "applied"},
                "auto_gain_limit": {"requested": float(limit), "effective": float(limit), "prestart_status": "applied"},
                "auto_exposure_roi": {"requested": roi, "effective": roi, "status": "applied"},
            },
        }],
    }
    attrs = {
        "device_serial": serial, "frame_number": str(number), "intrinsics": json.dumps(intrinsics),
        "actual_exposure_us": "31979", "gain_level": str(gain),
        "exposure_roi_left": str(roi[0]), "exposure_roi_top": str(roi[1]),
        "exposure_roi_right": str(roi[2]), "exposure_roi_bottom": str(roi[3]),
        "effective_sensor_options": json.dumps(eff_opts), "capture_epoch": epoch,
    }
    color = {"metadata": {"sensor_name": "realsense1_color", "sequence": number, "timestamps": stamps,
                          "attributes": attrs,
                          "profile": {"width": w, "height": h, "fps_num": 15, "fps_den": 1, "format": "Bgr8"}},
             "payload": {"Video": {"format": "Bgr8", "width": w, "height": h, "bytes": w * h * 3}}}
    depth = {"metadata": {"sensor_name": "realsense1_depth", "sequence": number, "timestamps": stamps,
                          "attributes": {**attrs, "aligned_to": "realsense1_color", "depth_units_m": "0.0001"},
                          "profile": {"width": w, "height": h, "fps_num": 15, "fps_den": 1, "format": "Z16"}},
             "payload": {"Depth": {"width": w, "height": h, "bytes": w * h * 2}}}
    header = {"magic": "tatbot-vision-frame-set", "version": 1, "sequence": number,
              "timestamp_basis": "normalized_unix_ns", "timestamp_ns": now, "maximum_skew_ns": 0,
              "frames": [color, depth]}
    payloads = [np.zeros((h, w, 3), np.uint8).tobytes(), np.full((h, w), 1000, "<u2").tobytes()]
    return header, payloads


def test_owner_roi_status_and_unconfirmed_or_failed_limit_reporting():
    """Owner ROI status takes precedence over stale effective coordinates; failed/skipped/unconfirmed limits
    never appear as bare active caps."""
    import json

    from tatbot_session import owner_camera as oc

    for status in ("unavailable", "unconfirmed", "error", "failed", "skipped", "applied", "ok"):
        out: dict = {}
        oc._extract_owner_roi({
            "auto_exposure_roi": {
                "requested": [224, 96, 351, 359],
                "effective": [0, 0, 639, 479],
                "status": status,
                "error": "first frameset wait failed: timeout",
            }
        }, out)
        assert out["roi_confirmed"] is False
        assert out["roi_readback_px"] is None
        assert out["roi_readback_error"] == "first frameset wait failed: timeout"
        line = ins.exposure_summary([ins.exposure_sample({"exposure": out}, [])])
        assert "roi=unconfirmed" in line and "[0,0,639,479]" not in line

    # Frame metadata remains independent evidence when owner ROI failed.
    failed_roi_meta = {"exposure": {"roi_requested_px": [224, 96, 351, 359], "roi_readback_px": None, "roi_confirmed": False}}
    stamps = [{"depth_settings": {"exposure_roi_left": 0, "exposure_roi_top": 0,
                                  "exposure_roi_right": 639, "exposure_roi_bottom": 479}}]
    assert "roi=[0,0,639,479]" in ins.exposure_summary([ins.exposure_sample(failed_roi_meta, stamps)])

    def owner_line(opts: dict) -> tuple[dict, str]:
        raw = json.dumps({"requested": {"role": "wrist_1"}, "sensors": [{"depth": True, "options": opts}]})
        meta = oc._owner_exposure_metadata({"effective_sensor_options": raw}, {}, "s-1")
        return meta, ins.exposure_summary([ins.exposure_sample({"exposure": meta}, [])])

    # Pre-start error with cached register readback and missing toggle -> failed, never bare gain_limit=48.
    m_err, l_err = owner_line({
        "auto_gain_limit": {"requested": 48, "effective": 48, "prestart_status": "error",
                            "prestart_applied": None, "prestart_error": "read only"},
        "auto_gain_limit_toggle": {"requested": 1, "effective": None},
    })
    assert "auto_gain_limit" not in m_err and m_err["gain_limit_stage"] == "failed"
    assert m_err["gain_limit_error"] == "read only"
    assert "gain_limit=failed" in l_err and "gain_limit=48" not in l_err

    # Pre-start skipped (unresolved profile) -> skipped, never bare gain_limit=48.
    m_skip, l_skip = owner_line({
        "auto_gain_limit": {"requested": 48, "effective": 48, "prestart_status": "skipped",
                            "prestart_applied": None, "prestart_error": "profile unresolved"},
        "auto_gain_limit_toggle": {"requested": 1, "effective": None, "prestart_status": "skipped"},
    })
    assert "auto_gain_limit" not in m_skip and m_skip["gain_limit_stage"] == "skipped"
    assert "gain_limit=skipped" in l_skip and "gain_limit=48" not in l_skip

    # Unavailable toggle with missing pre-start toggle confirmation -> unconfirmed, never bare gain_limit=48.
    m_unconf, l_unconf = owner_line({
        "auto_gain_limit": {"requested": 48, "effective": 48, "prestart_status": "applied"},
        "auto_gain_limit_toggle": {"requested": 1, "effective": None},
    })
    assert m_unconf["gain_limit_stage"] == "unconfirmed"
    assert "gain_limit=48(unconfirmed)" in l_unconf

    # Confirmed pre-start on both limit and toggle (even if toggle readback is None) -> confirmed bare gain_limit=48.
    m_ok, l_ok = owner_line({
        "auto_gain_limit": {"requested": 48, "effective": 48, "prestart_status": "applied"},
        "auto_gain_limit_toggle": {"requested": 1, "effective": None, "prestart_status": "applied"},
    })
    assert m_ok["auto_gain_limit"] == 48.0 and m_ok["gain_limit_stage"] == "pre_start"
    assert "gain_limit=48" in l_ok and "(" not in l_ok.split("gain_limit=48", 1)[1]


@pytest.mark.parametrize(("opt_status", "toggle_status", "toggle_readback", "expected"), [
    ("skipped", "applied", 0, "skipped"),
    ("applied", "skipped", 0, "skipped"),
    ("failed", "skipped", 0, "failed"),
    ("applied", "applied", None, "48(unconfirmed)"),
    ("applied", "applied", 1, "48"),
])
def test_owner_gain_cap_with_explicitly_null_prestart_toggle(opt_status, toggle_status, toggle_readback, expected):
    from tatbot_session import owner_camera as oc

    exposure = {}
    oc._extract_owner_limits({
        "auto_gain_limit": {"requested": 48, "effective": 48, "prestart_status": opt_status},
        "auto_gain_limit_toggle": {"requested": 1, "effective": toggle_readback,
                                   "prestart_status": toggle_status, "prestart_applied": None},
    }, exposure)
    sample = ins.exposure_sample({"exposure": exposure}, [])
    assert ins.exposure_summary([sample]) == f"wrist exposure (diagnostic): gain_limit={expected}"


def test_rollup_groups_gain_by_frame_metering_roi_when_getter_stays_fixed():
    getter = [1, 1, 4, 4]
    meta = {"exposure": {"roi_requested_px": getter, "roi_readback_px": getter, "roi_confirmed": True}}
    samples = []
    for roi, gain in ((getter, 31), ([0, 0, 7, 5], 70)):
        settings = {"exposure_roi_left": roi[0], "exposure_roi_top": roi[1], "exposure_roi_right": roi[2],
                    "exposure_roi_bottom": roi[3], "gain_level": gain}
        samples.append(ins.exposure_sample(meta, [{"depth_settings": settings}]))
    assert ins.exposure_summary(samples) == "wrist exposure (diagnostic): roi=[1,1,4,4] gain=31; roi=[0,0,7,5] gain=70"


def test_confirmed_getter_roi_survives_rollup_and_changed_settings_stay_coherent(monkeypatch):
    """Confirmed getter ROI without frame ROI metadata stays confirmed through exposure_summary; two captures
    with different settings on one camera never combine into a chimeric ROI+limit pair."""
    import sys

    # Exact fae7 reproducer 1: confirmed getter ROI, empty timestamps.
    s = ins.exposure_sample(
        {"exposure": {"roi_requested_px": [1, 1, 4, 4], "roi_readback_px": [1, 1, 4, 4], "roi_confirmed": True}},
        [],
    )
    line = ins.exposure_summary([s])
    assert line == "wrist exposure (diagnostic): roi=[1,1,4,4]"

    # Normal WristCamera open with confirmed getter and gain-only frame metadata.
    events = []
    rs, _, _ = _fake_exposure_realsense(events, serial="s-conf", with_resolve=True)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setattr(ins.wrist_claim, "Claim", _fake_claim_factory([]))
    monkeypatch.setattr(ins, "_camera_role", lambda _: "wrist_1")
    cam = ins.WristCamera(
        serial="s-conf", width=1280, height=720, depth=True,
        exposure={"auto_gain_limit": 48, "roi": {"default": [0.35, 0.20, 0.55, 0.75]}},
    )
    cam.close()
    s_dev = ins.exposure_sample(cam.depth_metadata, [{"depth_settings": {"gain_level": 30}}])
    line_dev = ins.exposure_summary([s_dev])
    assert "roi=[448,144,703,539]" in line_dev and "roi=unconfirmed" not in line_dev

    # Exact fae7 reproducer 2: changed settings across captures remain coherent epochs, never chimeric.
    s1 = ins.exposure_sample(
        {"exposure": {"role": "wrist_1", "roi_requested_px": [1, 1, 4, 4], "roi_readback_px": [1, 1, 4, 4],
                      "roi_confirmed": True, "auto_gain_limit": 48.0, "gain_limit_stage": "pre_start"}},
        [{"depth_settings": {"gain_level": 31, "exposure_roi_left": 1, "exposure_roi_top": 1,
                             "exposure_roi_right": 4, "exposure_roi_bottom": 4}}],
    )
    s2 = ins.exposure_sample(
        {"exposure": {"role": "wrist_1", "roi_requested_px": [2, 2, 5, 5], "roi_readback_px": [2, 2, 5, 5],
                      "roi_confirmed": True, "auto_gain_limit": 32.0, "gain_limit_stage": "pre_start"}},
        [{"depth_settings": {"gain_level": 20, "exposure_roi_left": 2, "exposure_roi_top": 2,
                             "exposure_roi_right": 5, "exposure_roi_bottom": 5}}],
    )
    stats = ins.exposure_stats([s1, s2])
    assert isinstance(stats, dict) and len(stats["cameras"]) == 2
    assert stats["cameras"][0]["roi_px"] == [1, 1, 4, 4] and stats["cameras"][0]["auto_gain_limit"] == 48.0
    assert stats["cameras"][1]["roi_px"] == [2, 2, 5, 5] and stats["cameras"][1]["auto_gain_limit"] == 32.0
    summary = ins.exposure_summary([s1, s2])
    assert "roi=[1,1,4,4] gain_limit=48 gain=31" in summary
    assert "roi=[2,2,5,5] gain_limit=32 gain=20" in summary
    assert "roi=[1,1,4,4] gain_limit=32" not in summary


def test_owner_restart_preserves_prior_capture_meta_and_mid_batch_epochs():
    """Owner restart never mutates previously returned WristFrames.meta, and a multi-frame batch crossing
    an owner restart associates each frame with its own settings epoch."""
    import queue

    from tatbot_session import owner_camera as oc

    q1: queue.Queue = queue.Queue()
    q2: queue.Queue = queue.Queue()
    q3: queue.Queue = queue.Queue()
    readers = iter([q1, q2, q3])

    def connect():
        q = next(readers)

        def recv():
            item = q.get(timeout=5)
            if isinstance(item, BaseException):
                raise item
            return item

        return SimpleNamespace(receive_raw=recv, close=lambda: None)

    q1.put(_wire_exposure_packet("s-restart", 500, 31, 48, [1, 1, 4, 4], "ep-1"))
    stream = oc.OwnerStream("/nowhere.sock", keep=4, connect=connect)
    cam = oc.OwnerWristCamera("s-restart", depth=True, stream=stream, wait_s=2.0)
    try:
        a = cam.grab_frames(1)
        q1.put(EOFError("owner restarted"))
        q2.put(_wire_exposure_packet("s-restart", 1, 20, 32, [2, 2, 5, 5], "ep-2"))
        b = cam.grab_frames(1)
        assert a.meta is not b.meta
        assert a.meta["exposure"]["auto_gain_limit"] == 48.0
        assert a.meta["exposure"]["roi_readback_px"] == [1, 1, 4, 4]
        assert b.meta["exposure"]["auto_gain_limit"] == 32.0
        assert b.meta["exposure"]["roi_readback_px"] == [2, 2, 5, 5]
        # Re-sampling capture `a` after `b` still reflects epoch 1.
        a_resamp = ins.exposure_sample(a.meta, a.timestamps)
        assert a_resamp["auto_gain_limit"] == 48.0 and a_resamp["roi_px"] == [1, 1, 4, 4]

        # Multi-frame batch crossing a restart preserves both epochs per frame.
        q2.put(_wire_exposure_packet("s-restart", 2, 22, 32, [2, 2, 5, 5], "ep-2"))
        q2.put(EOFError("owner restarted mid-batch"))
        q3.put(_wire_exposure_packet("s-restart", 1, 18, 24, [3, 3, 6, 6], "ep-3"))
        batch = cam.grab_frames(2)
        assert batch.timestamps[0]["exposure"]["auto_gain_limit"] == 32.0
        assert batch.timestamps[0]["exposure"]["roi_readback_px"] == [2, 2, 5, 5]
        assert batch.timestamps[1]["exposure"]["auto_gain_limit"] == 24.0
        assert batch.timestamps[1]["exposure"]["roi_readback_px"] == [3, 3, 6, 6]
        s_batch = ins.exposure_sample(batch.meta, batch.timestamps)
        line_batch = ins.exposure_summary([s_batch])
        assert "roi=[2,2,5,5] gain_limit=32 gain=22" in line_batch
        assert "roi=[3,3,6,6] gain_limit=24 gain=18" in line_batch
        assert "roi=[2,2,5,5] gain_limit=24" not in line_batch
    finally:
        q3.put(EOFError("done"))
        cam.close()
        stream.close()


def test_role_serial_attribution_and_decimal_tie_roi_parity(monkeypatch):
    """Serial-selected further views keep their view role even if owner advertises a mismatched role;
    distinct serials with the same role never merge; decimal ROI tie matches Rust f64 conversion."""
    from tatbot_session import state, track
    from tatbot_session.executor import ArmExecutor

    # Decimal tie parity with Rust f64 conversion on 480x270.
    assert ins.roi_pixels((0.2, 0.35, 0.8, 0.75), 480, 270) == (96, 95, 383, 202)

    # _further_frames preserves view role="wrist_2" and records owner_role disagreement.
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.stack = {"page": {"locate": {"cameras": ["wrist_2"]}}}
    ex._cam = SimpleNamespace()
    ex.run_dir = None
    ex._constellation_primary_cal = lambda: {}
    w1 = ins.exposure_sample({"serial": "primary", "exposure": {"role": "wrist_1"}}, [{"depth_settings": {"gain_level": 70}}])
    ex.wrist_exposure.append(w1)
    frame = ins.WristFrames([], [], [], {"serial": "secondary", "exposure": {"role": "wrist_1"}},
                            [{"depth_settings": {"gain_level": 20}}], 1)
    cam = SimpleNamespace(serial="secondary", grab_frames=lambda n, fresh=True: frame)
    ex._cam.preview = SimpleNamespace(cameras=[cam])
    monkeypatch.setattr(track, "views", lambda *args: [{"role": "wrist_2", "serial": "secondary"}])
    ex._further_frames(None, np.zeros(7), 1, allow_uncalibrated=True)
    summary = ins.exposure_summary(ex.wrist_exposure)
    assert "role=wrist_1 gain=70" in summary
    assert "role=wrist_2 owner_role=wrist_1 gain=20" in summary
    assert "gain=20..70" not in summary

    # Even without _further_frames, two distinct serials sharing the same role never merge.
    s_a = ins.exposure_sample({"serial": "primary", "exposure": {"role": "wrist_1"}}, [{"depth_settings": {"gain_level": 70}}])
    s_b = ins.exposure_sample({"serial": "secondary", "exposure": {"role": "wrist_1"}}, [{"depth_settings": {"gain_level": 20}}])
    line_same_role = ins.exposure_summary([s_a, s_b])
    assert "role=wrist_1 serial=primary gain=70" in line_same_role
    assert "role=wrist_1 serial=secondary gain=20" in line_same_role
    assert "gain=20..70" not in line_same_role
