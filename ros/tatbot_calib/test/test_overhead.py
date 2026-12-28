"""The overhead D555 through the wrist D405 (tatbot_calib.overhead): a known registration recovered from simulated
targets and depth through the D555's own optics, from a start turned like the cube's (2.5 deg, 6 mm); a bad tile read
left out; the wrist's views placing a tag and a tile's corners; the record and its installation."""
from __future__ import annotations

import json

import numpy as np
import pytest
from palette_fixtures import observed_record
from tatbot_calib import overhead, register

K = np.array([[645.7, 0.0, 647.3], [0.0, 644.8, 363.2], [0.0, 0.0, 1.0]])   # the D555's colour, 2026-10-18
DIST = np.array([-0.0527, 0.0570, -0.0008, -0.0001, -0.0179])
TRUE = np.array([[-0.0764, -0.8133, 0.5769, -0.0044], [-0.9701, -0.0731, -0.2314, 0.2606],
                 [0.2303, -0.5773, -0.7834, 0.6564], [0.0, 0.0, 0.0, 1.0]])   # the installed one, as the truth here
START = TRUE @ overhead.pose(np.r_[np.radians([1.5, -1.2, 1.5]), 0.004, -0.003, 0.003])
WRIST_K = np.array([[651.1, 0.0, 650.4], [0.0, 650.3, 358.1], [0.0, 0.0, 1.0]])
WRIST_DIST = np.zeros(5)
SQUARE = np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])


def corners(centre, half):
    return np.asarray(centre, float) + half * SQUARE


def scene_and_clouds(world_from_base, rng):
    """The table (z 0.03), the palette's block at the station (to 0.08) and the holder's (to 0.05): the D555's points
    of it and the wrist's, by region."""
    def box(x0, x1, y0, y1, top, step=0.003):
        x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        tops = np.c_[x.ravel(), y.ravel(), np.full(x.size, top)]
        return tops, np.tile([0.0, 0.0, 1.0], (len(tops), 1))

    parts = [box(0.15, 0.45, 0.0, 0.40, 0.03), box(0.26, 0.34, 0.26, 0.36, 0.08), box(0.25, 0.35, 0.05, 0.15, 0.05)]
    points = np.concatenate([p for p, _ in parts])
    normals = np.concatenate([n for _, n in parts])
    # the boxes' walls, so the depth sees across as well as up
    for x0, x1, y0, y1, top in ((0.26, 0.34, 0.26, 0.36, 0.08), (0.25, 0.35, 0.05, 0.15, 0.05)):
        z = np.linspace(0.031, top - 0.001, 12)
        for x in (x0, x1):
            y = np.linspace(y0, y1, 30)
            yy, zz = np.meshgrid(y, z)
            points = np.r_[points, np.c_[np.full(yy.size, x), yy.ravel(), zz.ravel()]]
            normals = np.r_[normals, np.tile([np.sign(x - (x0 + x1) / 2), 0.0, 0.0], (yy.size, 1))]
        for y in (y0, y1):
            x = np.linspace(x0, x1, 30)
            xx, zz = np.meshgrid(x, z)
            points = np.r_[points, np.c_[xx.ravel(), np.full(xx.size, y), zz.ravel()]]
            normals = np.r_[normals, np.tile([0.0, np.sign(y - (y0 + y1) / 2), 0.0], (xx.size, 1))]
    seen = points @ world_from_base[:3, :3].T + world_from_base[:3, 3]
    scene = overhead.Scene(seen, normals @ world_from_base[:3, :3].T, np.ones(len(seen), bool))
    near = {"station": np.linalg.norm(points[:, :2] - [0.30, 0.31], axis=1) < 0.08,
            "holder": np.linalg.norm(points[:, :2] - [0.30, 0.10], axis=1) < 0.08}
    clouds = [(region, points[rng.choice(np.flatnonzero(mask), 1500, replace=False)]
               + rng.normal(0.0, 0.0005, (1500, 3))) for region, mask in near.items()]
    return scene, clouds


def targets(world_from_base, rng, noise_px=0.3):
    """The palette tag at the station, 4 x 3 tile markers on the holder: their corners where the D555 sees them."""
    out = [overhead.Target("station", "palette tag", corners([0.30, 0.31, 0.081], 0.023), None)]
    for i, (x, y) in enumerate((x, y) for x in (0.27, 0.29, 0.31, 0.33) for y in (0.07, 0.10, 0.13)):
        out.append(overhead.Target("holder", f"tile {i}", corners([x, y, 0.051], 0.009), None, 0.8))
    for t in out:
        seen = t.base @ world_from_base[:3, :3].T + world_from_base[:3, 3]
        t.pixels = overhead.project(seen, K, DIST) + rng.normal(0.0, noise_px, (4, 2))
    return out


def turn_and_shift(a, b):
    return overhead.turn_deg(a, b), float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def test_a_registration_is_recovered_from_both_regions_tags_and_depth():
    rng = np.random.default_rng(0)
    scene, clouds = scene_and_clouds(TRUE, rng)
    fitted = overhead.fit(START, targets(TRUE, rng), clouds, scene, K, DIST)
    turn, shift = turn_and_shift(fitted, TRUE)
    assert turn < 0.05 and shift < 0.0005, (turn, shift)
    assert turn_and_shift(START, TRUE)[0] > 2.0


@pytest.mark.parametrize("offset_m", [-0.003, 0.003])
def test_signed_depth_miss_agrees_across_patches_with_opposite_normals(offset_m):
    # Both wrist points stand the same distance from the plane. A plane fit can return either normal.
    points = np.array([[0.01, 0.0, 0.5], [0.05, 0.0, 0.5]])
    toward_camera = np.array([0.0, 0.0, -1.0])
    scene = overhead.Scene(points, np.array([toward_camera, -toward_camera]), np.ones(2, bool))
    clouds = [("station", points + offset_m * toward_camera)]

    row = overhead.misses(np.eye(4), [], clouds, scene, K, DIST)["station"]
    assert row["depth_median_m"] == pytest.approx(offset_m)


def test_a_bad_tile_read_is_left_out_and_each_region_is_predicted_by_the_other():
    rng = np.random.default_rng(1)
    scene, clouds = scene_and_clouds(TRUE, rng)
    ts = targets(TRUE, rng)
    ts[3].pixels = ts[3].pixels + [9.0, -6.0]
    fitted, report = overhead.solve(START, ts, clouds, scene, K, DIST)
    assert report["dropped"] == ["tile 2"]
    assert turn_and_shift(fitted, TRUE)[0] < 0.05
    rows = report["variants"]
    assert set(rows) == {"installed", "fitted", "without the station", "without the holder", "tags alone", "depth alone"}
    assert rows["fitted"]["station"]["tags_m"] < 0.0005 and rows["fitted"]["holder"]["tags_m"] < 0.0005
    assert all(rows["installed"][r]["tags_m"] > 3 * rows["fitted"][r]["tags_m"] for r in ("station", "holder"))
    assert abs(rows["fitted"]["holder"]["depth_median_m"]) < 0.0005

    # The wrist fit replaces the cube registration and its error statistics.
    old_camera = {register.COLOR: {"fit_observations": 80, "median_px": 9.0, "max_px": 14.0}}
    installed = {"root_from_arm_base": np.eye(4).tolist(), "per_camera": old_camera}
    candidate = overhead.record(installed, fitted, report, "wrist-fit")
    kept = [t for t in ts if t.name != "tile 2"]
    errors = np.concatenate([np.linalg.norm(overhead.project(t.base @ fitted[:3, :3].T + fitted[:3, 3], K, DIST)
                                            - t.pixels, axis=1) for t in kept])
    assert candidate["fit"]["median_px"] == pytest.approx(np.median(errors))
    assert candidate["fit"]["p95_px"] == pytest.approx(np.percentile(errors, 95))
    assert candidate["fit"]["max_px"] == pytest.approx(np.max(errors))
    assert candidate["per_camera"][register.COLOR] == pytest.approx(
        {"fit_observations": len(kept), "median_px": np.median(errors), "max_px": np.max(errors)})


def test_a_small_tiles_markers_missed_alike_are_all_kept():
    """2026-10-25: the D555 shared 3 of the small tile's markers, all ~2 mm off the first fit (1.7-2.3 mm), and a
    fixed 2 mm bound left 2 of 3 out, the holder on one marker. Missed alike, they are the fit's error, not bad reads."""
    rng = np.random.default_rng(4)
    scene, clouds = scene_and_clouds(TRUE, rng)
    ts = [t for t in targets(TRUE, rng) if t.region == "station" or t.name in ("tile 0", "tile 5", "tile 10")]
    for t in ts[1:]:
        t.base = t.base + [0.0065, 0.0, 0.0]   # the tile's corners off where the holder's depth and the station put it
    fitted, report = overhead.solve(START, ts, clouds, scene, K, DIST)
    misses = list(report["first_misses_m"].values())
    assert report["dropped"] == [] and sum(m > overhead.OUTLIER_M for m in misses) == 2, misses


def test_a_holder_no_d555_read_places_is_fitted_by_the_wrists_depth_alone():
    """The forearm tile's 12 mm markers read 0 of 3 in the D555 (2026-10-22): the palette tag and both regions' depth
    still recover the registration the cube's start is 2.5 deg off."""
    rng = np.random.default_rng(2)
    scene, clouds = scene_and_clouds(TRUE, rng)
    roof = [t for t in targets(TRUE, rng) if t.region == "station"]
    assert overhead.unmeasured(roof, clouds[:1] + [clouds[1]] * 3) is None
    fitted, report = overhead.solve(START, roof, clouds, scene, K, DIST)
    turn, shift = turn_and_shift(fitted, TRUE)
    assert turn < 0.05 and shift < 0.0005 and report["holder_by"] == "depth alone", (turn, shift)


def test_page_bridge_places_the_wrists_tile_corners_where_the_d555_sees_them():
    """The forearm tile's corners in the base (the wrist's) against the page bridge's page in the world: under the true
    registration each lands where the D555 sees it; the page counts as one rigid observation kept whole when offset
    together, while a single wrist marker far off its median is left out."""
    from types import SimpleNamespace

    tile = SimpleNamespace(corners={i: np.array([[x - 0.006, y + 0.006], [x + 0.006, y + 0.006], [x + 0.006, y - 0.006],
                                                  [x - 0.006, y - 0.006]])
                                    for i, (x, y) in enumerate((x, y) for x in (-0.02, 0.0, 0.02) for y in (-0.03, 0.03))})
    base_from_page = overhead.pose(np.r_[0.0, 0.0, 0.4, 0.30, 0.10, 0.05])
    corners = {i: (base_from_page @ np.c_[c, np.zeros(4), np.ones(4)].T).T[:, :3] for i, c in tile.corners.items()}
    page = overhead.page_targets(tile, corners, TRUE @ base_from_page, 0.002, K, DIST)
    assert [t.name for t in page] == [f"page {i}" for i in range(6)]
    assert max(overhead.tag_misses(TRUE, [t], K, DIST)["tags_m"] for t in page) < 1e-6
    assert min(overhead.tag_misses(START, [t], K, DIST)["tags_m"] for t in page) > 0.002
    rng = np.random.default_rng(3)
    scene, clouds = scene_and_clouds(TRUE, rng)
    roof = [t for t in targets(TRUE, rng) if t.region == "station"]
    off = overhead.page_targets(tile, corners, TRUE @ overhead.pose(np.r_[0, 0, 0, 0.003, 0, 0]) @ base_from_page, 0.002,
                                K, DIST)   # page bridge 3 mm off: past OUTLIER_M, yet kept whole
    fitted, report = overhead.solve(START, roof + off, clouds, scene, K, DIST)
    assert report["dropped"] == [] and report["holder_by"] == "page"
    assert turn_and_shift(fitted, TRUE)[0] < 0.2
    off[4].base = off[4].base + [0.008, 0.0, 0.0175]   # a wrist read off the print (2026-10-23's marker 23)
    fitted, report = overhead.solve(START, roof + off, clouds, scene, K, DIST)
    assert report["dropped"] == ["page 4"] and turn_and_shift(fitted, TRUE)[0] < 0.2


@pytest.mark.parametrize("names, holder_views, why", [
    (["palette tag", "tile 0"], 0, None),
    (["palette tag"], 3, None),
    (["palette tag"], 2, "the holder has no tile marker"),
    (["tile 0"], 9, "no palette tag"),
])
def test_a_region_is_measured_by_its_shared_targets_or_the_holder_by_its_depth(names, holder_views, why):
    ts = [overhead.Target("holder" if n.startswith("tile") else "station", n, np.zeros((4, 3)), np.zeros((4, 2)))
          for n in names]
    clouds = [("station", np.zeros((10, 3)))] + [("holder", np.zeros((10, 3)))] * holder_views
    said = overhead.unmeasured(ts, clouds)
    assert said is None if why is None else why in said


@pytest.mark.parametrize("frame", ["world", "xarm/base_link"])
def test_the_bridges_page_is_placed_in_the_base(frame):
    from types import SimpleNamespace

    from tatbot_description.transforms import matrix_quat

    page_pose = overhead.pose(np.r_[0.0, 0.0, 0.4, 0.3, 0.1, 0.05])
    q = matrix_quat(page_pose)
    msg = SimpleNamespace(pose=SimpleNamespace(header=SimpleNamespace(frame_id=frame), pose=SimpleNamespace(
        pose=SimpleNamespace(position=SimpleNamespace(x=page_pose[0, 3], y=page_pose[1, 3], z=page_pose[2, 3]),
                             orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3])))))   # Page's nesting
    want = page_pose if frame.endswith("base_link") else np.linalg.inv(TRUE) @ page_pose
    assert np.allclose(overhead.page_in_base(msg, TRUE), want, atol=1e-9)


def look_down(at, height, aside):
    """base <- camera over `at`, `aside` off it, looking straight down (optical z down, x along the base's x)."""
    out = np.eye(4)
    out[:3, :3] = np.diag([1.0, -1.0, -1.0])
    out[:3, 3] = np.asarray(at, float) + [aside[0], aside[1], height]
    return out


def test_the_wrists_views_place_the_roof_tag_and_the_tiles_corners():
    rng = np.random.default_rng(2)
    model = 0.023 * SQUARE
    tag = np.eye(4)
    tag[:3, 3] = [0.30, 0.31, 0.081]
    views = []
    for aside in ((0.0, 0.0), (0.04, 0.0), (0.0, -0.04), (-0.03, 0.03)):
        b_c = look_down(tag[:3, 3], 0.22, aside)
        cam = (np.linalg.inv(b_c) @ tag @ np.c_[model, np.ones(4)].T).T[:, :3]
        views.append((b_c, WRIST_K, WRIST_DIST, overhead.project(cam, WRIST_K, WRIST_DIST) + rng.normal(0, 0.3, (4, 2))))
    prior = tag @ overhead.pose([0.02, -0.01, 0.03, 0.004, -0.003, 0.005])
    placed, per_view = overhead.tag_in_base(views, model, prior)
    assert np.linalg.norm(placed[:3, 3] - tag[:3, 3]) < 3e-4 and np.all(per_view < 1.0)

    truth = {i: corners([0.27 + 0.02 * (i % 4), 0.07 + 0.03 * (i // 4), 0.051 + 0.002 * (i % 3)], 0.009)
             for i in range(12)}
    tiles = []
    for aside in ((0.0, 0.0), (0.03, 0.03), (-0.03, 0.03), (0.03, -0.03), (-0.03, -0.03)):
        b_c = look_down([0.30, 0.10, 0.05], 0.25, aside)
        reads, depths = {}, {}
        for i, c in truth.items():
            cam = (np.linalg.inv(b_c)[:3, :3] @ c.T).T + np.linalg.inv(b_c)[:3, 3]
            reads[i] = overhead.project(cam, WRIST_K, WRIST_DIST) + rng.normal(0.0, 0.4, (4, 2))
            depths[i] = cam[:, 2] + rng.normal(0.0, 0.0005, 4)
        tiles.append((b_c, WRIST_K, WRIST_DIST, reads, depths))
    reads0 = tiles[0][3]
    reads0[5] = reads0[5] + 40.0   # a wrong read
    start = {i: c + rng.normal(0.0, 0.004, (4, 3)) for i, c in truth.items()}
    placed, rms, out = overhead.tile_in_base(tiles, start)
    assert out == 1 and rms < 1.0
    assert max(np.max(np.linalg.norm(placed[i] - truth[i], axis=1)) for i in truth) < 6e-4


def test_the_record_keeps_the_installed_cameras_and_adoption_updates_both_copies(tmp_path, monkeypatch):
    installed = {"schema": "tatbot.arm-registration/1", "arm": "xarm", "calibration_id": "c" * 64,
                 "camera_bundle_sha256": "b" * 64, "camera_bundle_path": "/bundle.json",
                 "root_from_arm_base": np.eye(4).tolist(), "world_from_arm_base": START.tolist(),
                 "world_from_root": START.tolist()}
    rng = np.random.default_rng(3)
    scene, clouds = scene_and_clouds(TRUE, rng)
    fitted, report = overhead.solve(START, targets(TRUE, rng), clouds, scene, K, DIST)
    candidate = overhead.record(installed, fitted, report, "20261022T160000Z-test")
    assert candidate["calibration_id"] == installed["calibration_id"] and candidate["rig"]["method"] == "wrist"
    np.testing.assert_allclose(candidate["world_from_root"], fitted, atol=1e-12)
    assert set(candidate["hold_out"]) == {"station", "holder"}
    monkeypatch.setattr(register, "VISION", tmp_path / "vision")
    monkeypatch.setattr(register, "STACK_CALIB", tmp_path / "calib")
    (tmp_path / "vision").mkdir()
    (tmp_path / "vision" / "arm-registration-xarm-current.json").write_text(json.dumps(installed))
    run = tmp_path / "run"
    run.mkdir()
    (run / "candidate.json").write_text(json.dumps(candidate))
    done = overhead.adopt(run, "xarm")
    assert len(done) == 2
    for directory in ("vision", "calib"):
        now = json.loads((tmp_path / directory / "arm-registration-xarm-current.json").read_text())
        assert now["rig"]["method"] == "wrist"
    assert json.loads((run / "replaced" / "vision" / "arm-registration-xarm-current.json").read_text()) == installed


@pytest.mark.parametrize("half", [2, 3])
def test_corner_depth_requires_at_least_half_the_full_patch(half):
    width = 2 * half + 1
    depth = np.zeros((width, width))
    corner = [(half, half)]
    depth.flat[:depth.size // 2] = 0.45
    assert np.isnan(overhead.corner_depths(depth, corner, half)[0])
    depth[half, half] = 0.45
    assert overhead.corner_depths(depth, corner, half)[0] == pytest.approx(0.45)


def test_corner_depth_does_not_sample_the_image_for_a_corner_outside_it():
    depth = np.full((16, 16), 0.45)
    corners = [(-5, 8), (8, -5)]
    assert np.isnan(overhead.corner_depths(depth, corners)).all()


def test_the_tiles_frame_is_the_pages_whatever_the_target_frame():
    pytest.importorskip("cv2")
    page = np.eye(4)
    page[:3, 3] = [0.30, 0.10, 0.05]
    page[:3, :3] = overhead.pose([0.0, 0.0, 0.4, 0, 0, 0])[:3, :3]
    target = page @ np.diag([1.0, -1.0, -1.0, 1.0])

    class Tile:
        corners = {i: np.array([[x - 0.009, y + 0.009], [x + 0.009, y + 0.009], [x + 0.009, y - 0.009],
                                [x - 0.009, y - 0.009]]) for i, (x, y) in enumerate(((-0.03, -0.04), (0.03, -0.04),
                                                                                    (0.0, 0.05)))}

    from fiducials import holder_tile

    world = TRUE
    depth = np.zeros((720, 1280), np.float32)
    reads = {}
    for i in Tile.corners:
        layout = holder_tile.target_corners(Tile, i)
        seen = (world @ target @ np.c_[layout, np.ones(4)].T).T[:, :3]
        reads[i] = overhead.project(seen, K, DIST)
        for (u, v), z in zip(np.round(reads[i]).astype(int), seen[:, 2], strict=True):
            depth[v - 2:v + 3, u - 2:u + 3] = z
    placed = overhead.tile_frame(Tile, reads, depth, K, DIST, world)
    assert overhead.turn_deg(placed, page) < 0.3 and np.linalg.norm(placed[:3, 3] - page[:3, 3]) < 0.001


def test_the_wrist_camera_stands_where_its_gauge_file_measured_it(tmp_path):
    """The xArm's D405s stood 4.4-5.6 mm off the robot model's mount (calib wristcam, 2026-11-09): with the gauge file
    the views, the tile's corners and the depth stand on the measured mount, without it on the model's."""
    from types import SimpleNamespace

    from tatbot_calib import wristcam
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    tip0 = np.array([0.001, -0.0032, 0.0709])
    cal = SimpleNamespace(kin=kin, arm="xarm", tip0=tip0, run=SimpleNamespace(dir=tmp_path))
    plain = overhead.Capture(cal, None, None, None, None)
    q = np.array(kin.arm_model.rest, float)
    assert np.allclose(plain.camera_pose(q), kin.frame(q, plain.frame), atol=1e-9)
    assert np.allclose(plain.depth_pose(q), kin.frame(q, plain.depth_frame), atol=1e-9)
    measured = plain.mount.copy()
    measured[:3, :3] = overhead.pose([0.0, 0.0, np.radians(2.0), 0, 0, 0])[:3, :3] @ measured[:3, :3]
    measured[:3, 3] += [0.003, -0.004, 0.002]
    gauge = wristcam.gauge_record(measured, tip0, "xarm", "lutin-3rl-bugpin")
    placed = overhead.Capture(cal, None, None, None, None, gauge)
    assert np.allclose(placed.camera_pose(q), kin.frame(q, "xarm/tool_mount") @ measured, atol=1e-9)
    assert np.allclose(np.linalg.inv(placed.camera_pose(q)) @ placed.depth_pose(q),
                       np.linalg.inv(plain.camera_pose(q)) @ plain.depth_pose(q), atol=1e-9)


def test_the_xarms_holder_views_look_at_the_tile_obliquely_where_none_looks_straight_down(tmp_path, monkeypatch):
    """The forearm18 tile at its 2026-11-09 place in the xArm's base: no straight-down view keeps the wrist in reach
    (the D405 stands 48 deg off the pen), so each view is the locate's oblique one, on the arm's side of the tile."""
    from types import SimpleNamespace

    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    rest = np.array(kin.arm_model.rest, float)
    cal = SimpleNamespace(kin=kin, arm="xarm", tip0=np.array([0.001, -0.0032, 0.0709]), run=SimpleNamespace(dir=tmp_path),
                          rig=SimpleNamespace(joints=lambda: rest), say=lambda text: None)
    capture = overhead.Capture(cal, None, None, None, None)
    sent = []
    monkeypatch.setattr(capture, "hold", lambda label, region, tcp: sent.append((label, tcp)))
    monkeypatch.setattr(overhead, "TILE_VIEWS", overhead.TILE_VIEWS[:3])
    tile = np.eye(4)
    tile[:3, 3] = [0.4788, -0.0147, -0.0195]
    capture.holder(tile)
    assert len(sent) == 3
    for _, tcp in sent:
        assert tcp[2, 3] > tile[2, 3] + 0.015


def test_targets_from_returns_unmeasured_when_the_wrist_sees_no_roof_tag(tmp_path):
    """When no station hold sees the palette tag, targets_from must return no station target so unmeasured() reports it
    instead of crashing inside tag_in_base on empty views."""
    from types import SimpleNamespace

    meta = {"depth_units_m": 1e-4, "intrinsics": {"fx": 650.0, "fy": 650.0, "ppx": 32.0, "ppy": 32.0}}
    capture = SimpleNamespace(
        holds=[{"label": "station00", "region": "station", "q": np.zeros(7),
                "color": np.zeros((64, 64, 3), np.uint8), "depth_raw": np.zeros((64, 64), np.uint16)}],
        detector=SimpleNamespace(detect=lambda *a, **k: []),
        camera=SimpleNamespace(k=WRIST_K, dist=WRIST_DIST),
        model=0.023 * SQUARE,
        tile=None,
        camera_pose=lambda q: np.eye(4),
        depth_pose=lambda q: np.eye(4),
    )
    targets, clouds, said = overhead.targets_from(capture, np.eye(4), np.zeros((64, 64, 3), np.uint8), {}, meta)
    assert targets == [] and said["roof_tag_views"] == 0 and said["roof_tag_px"] == []
    assert "no palette tag" in overhead.unmeasured(targets, clouds)


def test_tile_in_base_excludes_markers_whose_reads_are_all_bad_and_handles_no_survivors():
    """Markers whose only wrist reads exceed BAD_READ_PX must be dropped from corners instead of leaking bad points,
    and rejecting every read must return empty corners instead of raising in np.concatenate."""
    good_c = corners([0.28, 0.10, 0.05], 0.009)
    bad_c = corners([0.32, 0.10, 0.05], 0.009)
    views = []
    for sign, aside in ((-1.0, (-0.02, 0.0)), (1.0, (0.02, 0.0))):
        b_c = look_down([0.30, 0.10, 0.05], 0.25, aside)
        cam_g = (np.linalg.inv(b_c)[:3, :3] @ good_c.T).T + np.linalg.inv(b_c)[:3, 3]
        cam_b = (np.linalg.inv(b_c)[:3, :3] @ bad_c.T).T + np.linalg.inv(b_c)[:3, 3]
        reads = {0: overhead.project(cam_g, WRIST_K, WRIST_DIST),
                 1: overhead.project(cam_b, WRIST_K, WRIST_DIST) + sign * 80.0}
        depths = {0: cam_g[:, 2], 1: cam_b[:, 2]}
        views.append((b_c, WRIST_K, WRIST_DIST, reads, depths))
    placed, rms, dropped = overhead.tile_in_base(views, {0: good_c, 1: bad_c})
    assert dropped == 2 and set(placed) == {0} and rms < 1.0
    assert np.max(np.linalg.norm(placed[0] - good_c, axis=1)) < 1e-4

    only_bad = [(b_c, k, d, {1: r[1]}, {1: dp[1]}) for b_c, k, d, r, dp in views]
    empty, empty_rms, all_dropped = overhead.tile_in_base(only_bad, {1: bad_c})
    assert empty == {} and empty_rms == 0.0 and all_dropped == 2


def test_solve_handles_empty_clouds_without_crashing_depth_alone_variant():
    """unmeasured() accepts a run with targets in both regions and no depth clouds; solve() must not crash when
    building the depth-alone diagnostic variant."""
    rng = np.random.default_rng(7)
    scene, _ = scene_and_clouds(TRUE, rng)
    ts = targets(TRUE, rng)
    assert overhead.unmeasured(ts, []) is None
    fitted, report = overhead.solve(START, ts, [], scene, K, DIST)
    assert turn_and_shift(fitted, TRUE)[0] < 0.05
    assert report["variants"]["depth alone"]["turn_deg"] == pytest.approx(0.0, abs=1e-9)


def test_overhead_run_closes_camera_and_finalizes_when_rig_fails(tmp_path, monkeypatch, capsys):
    """If Rig() fails after open_wrist_camera() succeeded, overhead.run must still close the camera and finalize."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, station, sweep, tool
    from tatbot_session import inspect as ins

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    station_file = tmp_path / "station.json"
    station_file.write_text(json.dumps(observed_record(fix)))
    reg_dir = tmp_path / "calib"
    reg_dir.mkdir()
    (reg_dir / "arm-registration-xarm-current.json").write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist()}))
    monkeypatch.setattr(register, "STACK_CALIB", reg_dir)
    monkeypatch.setattr(tool, "fitted_tool",
                        lambda repo, arm, stated: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(overhead, "load_holder_tile", lambda spec: SimpleNamespace())
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda cal, fix, motion: None)
    monkeypatch.setattr(overhead, "placed_station", lambda cal, fix, tid, urdf: None)
    monkeypatch.setattr(program, "place_station", lambda cal, placed: None)
    closed = []
    monkeypatch.setattr(ins, "open_wrist_camera", lambda **k: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(program, "Rig", lambda arm: (_ for _ in ()).throw(RuntimeError("no ROS stack")))
    finalized = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fake_run = SimpleNamespace(dir=run_dir, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file),
                           run_started=station.parse_utc(fix.measured_utc), max_age_s=1e12, tile="tile", adopt=False)
    assert overhead.run(args) == 1
    assert closed == [True] and finalized == [(1, "fail")]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False


@pytest.mark.parametrize("matched", [0, 2])
def test_depth_only_holder_needs_three_matched_views_before_writing(tmp_path, monkeypatch, matched):
    from types import SimpleNamespace

    rng = np.random.default_rng(7)
    scene, clouds = scene_and_clouds(TRUE, rng)
    roof = [t for t in targets(TRUE, rng) if t.region == "station"]
    holder = next(c for region, c in clouds if region == "holder")
    clouds = [("holder", holder if i < matched else holder + 1.0) for i in range(3)]
    assert overhead.unmeasured(roof, clouds) is None
    monkeypatch.setattr(overhead.Scene, "from_depth", lambda *args: scene)
    adopted = []
    monkeypatch.setattr(overhead, "adopt", lambda *args: adopted.append(args) or [])
    messages = []
    cal = SimpleNamespace(run=SimpleNamespace(dir=tmp_path), arm="xarm", say=messages.append)
    installed = {"world_from_arm_base": START.tolist(), "root_from_arm_base": np.eye(4).tolist()}
    code = overhead.write(cal, installed, roof, clouds, {"depth_m": []}, (K, DIST), {}, None, None, True)
    assert code == 1 and not adopted and not (tmp_path / "candidate.json").exists()
    assert any("matched" in message for message in messages)


@pytest.mark.parametrize("count", [0, 11])
def test_tags_in_both_regions_still_fit_when_the_d555_has_too_few_depth_points(count):
    depth = np.zeros((24, 24))
    depth[0, :2 * count:2] = 0.5
    scene = overhead.Scene.from_depth(depth, K, DIST)
    rng = np.random.default_rng(7)
    ts = targets(TRUE, rng)
    fitted, report = overhead.solve(START, ts, [], scene, K, DIST)
    np.testing.assert_allclose(fitted, overhead.fit(START, ts, [], scene, K, DIST, depth=False))
    assert "depth_points" not in report["variants"]["fitted"]["holder"]


def test_static_color_only_capture_keeps_a_readable_empty_depth_image(tmp_path):
    from types import SimpleNamespace

    closed = []
    camera = SimpleNamespace(capture=lambda stamp: {"image": np.zeros((2, 2, 3), np.uint8), "depth_m": None},
                             close=lambda: closed.append(True))
    shot = overhead.capture_static(camera, tmp_path)
    with np.load(tmp_path / "static.npz", allow_pickle=False) as frames:
        assert frames["overhead_depth_m"].shape == shot["depth_m"].shape == (0, 0)
    assert closed == [True]


def test_overhead_run_finalizes_run_log_when_registration_is_missing(tmp_path, monkeypatch):
    """If the installed registration file is missing after tatbot_runlog.init, overhead.run must still finalize."""
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from tatbot_calib import halo, program, station, sweep, tool

    fix = station.StationFix("xarm", np.eye(4), np.array([0.3, 0.2, 0.08]), "2026-11-21T18:00:00Z", "overhead_tag")
    (station_file := tmp_path / "station.json").write_text(json.dumps(observed_record(fix)))
    monkeypatch.setattr(register, "STACK_CALIB", tmp_path / "missing-calib")
    monkeypatch.setattr(tool, "fitted_tool", lambda *a: (SimpleNamespace(tool_id="lutin-7rl"), halo.Halo(0.001, 0.0003, 0.0006, 0.002)))
    monkeypatch.setattr(overhead, "load_holder_tile", lambda spec: SimpleNamespace())
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a, **k: SimpleNamespace(n=7))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(sweep, "equip", lambda *a: None)
    monkeypatch.setattr(overhead, "placed_station", lambda *a: None)
    monkeypatch.setattr(program, "place_station", lambda *a: None)
    finalized = []
    fake_run = SimpleNamespace(dir=tmp_path, finalize=lambda code, status="ok": finalized.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: fake_run))
    args = SimpleNamespace(arm="xarm", tool=None, station=str(station_file), run_started=station.parse_utc(fix.measured_utc),
                           max_age_s=1e12, tile="tile", adopt=False)
    with pytest.raises(FileNotFoundError):
        overhead.run(args)
    assert finalized == [(1, "fail")]


def test_report_uses_the_ball_placed_after_a_cartridge_swap_and_palette_shift(tmp_path, monkeypatch):
    """A 1.5 mm palette shift is carried along with the changed TCP in both the views and their gap report."""
    from types import SimpleNamespace

    from tatbot_calib import halo, station
    from tatbot_description import repo_root
    from tatbot_motion import station as model

    repo = repo_root(None)
    urdf = repo / "urdf" / "merged_palette_v9.urdf"
    ball_in_p = station.ball_in_palette(urdf)
    true_ball = np.array([0.30, 0.20, 0.080])
    # Through the installed registration START, the overhead fix sees the true physical ball off in base coordinates.
    fix_ball = (np.linalg.inv(START) @ (TRUE @ np.append(true_ball, 1.0)))[:3]
    palette = np.eye(4)
    palette[:3, 3] = fix_ball - ball_in_p
    fix = station.StationFix("xarm", palette, fix_ball, "2026-11-21T18:00:00Z", "overhead_tag")
    rotation = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    tip_old = np.array([0.0, 0.0, 0.070])
    tip_now = np.array([0.0, 0.0, 0.073])
    shift = np.array([0.0015, 0.0, 0.0])
    old_palette = palette.copy()
    old_palette[:3, 3] -= shift
    old_fix = fix.posed(old_palette, fix_ball - shift)
    touch_ball = true_ball - shift - rotation @ (tip_now - tip_old)
    touch = station.StationTouch("xarm", "lutin-3rl-bugpin", touch_ball, rotation, tip_old,
                                 station.joint_offsets(repo, "xarm"), old_fix, "touch", "2026-11-21T18:05:00Z")

    monkeypatch.setattr(model, "touch_path", lambda arm: tmp_path / "station-touch.json")
    touch.write()
    cal = SimpleNamespace(arm="xarm", repo=repo, tip0=tip_now, run=SimpleNamespace(dir=tmp_path), say=print)
    placed = overhead.placed_station(cal, fix, "lutin-7rl", urdf)
    assert placed is not None
    np.testing.assert_allclose(placed.ball, true_ball, atol=1e-9)

    rng = np.random.default_rng(11)
    scene, clouds = scene_and_clouds(TRUE, rng)
    ts = targets(TRUE, rng, noise_px=0.0)
    monkeypatch.setattr(overhead.Scene, "from_depth", lambda *args: scene)
    installed = {"world_from_arm_base": START.tolist(), "root_from_arm_base": np.eye(4).tolist()}
    assert overhead.write(cal, installed, ts, clouds, {"depth_m": []}, (K, DIST), {}, placed, fix, False) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    np.testing.assert_allclose(report["ball_gap_m"]["installed"], true_ball - fix_ball, atol=1e-12)
    assert np.linalg.norm(report["ball_gap_m"]["fitted"]) < 5e-4
