"""ROS Rerun scene geometry and replay timing from temporary configs and run logs."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from palette_fixture import copy_palettes
from tatbot_contracts import ros_scene as scene

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def wrist_frames():
    width, height = 641, 481
    col, row = 300, 180
    intrinsics = {"width": width, "height": height, "fx": 500, "fy": 500, "ppx": col, "ppy": row}
    depth = np.zeros((height, width), dtype="<u2")
    depth[row, col] = 2500
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[row, col] = [10, 140, 220]
    metadata = {"timestamps": {"normalized_unix_ns": 1}, "attributes": {
        "intrinsics": json.dumps(intrinsics), "ros_frame": "wrist", "depth_units_m": "0.0001",
        "aligned_to": "wrist_color"}}
    return {"wrist_depth": (metadata, {"width": width, "height": height}, depth.tobytes()),
            "wrist_color": ({}, {}, b"")}, rgb


@pytest.mark.parametrize("max_width", [641, 320])
def test_wrist_cloud_keeps_a_depth_return_on_its_optical_ray(wrist_frames, max_width):
    frames, _ = wrist_frames
    cloud = scene.wrist_cloud(frames, max_width=max_width)
    np.testing.assert_allclose(cloud["points"], [[0., 0., .25]], atol=1e-9)


def test_decimated_wrist_cloud_keeps_the_sampled_depth_pixels_colour(wrist_frames):
    frames, rgb = wrist_frames
    style = {**scene.WRIST_CLOUD, "tint_share": 0}
    cloud = scene.wrist_cloud(frames, decode=lambda _: rgb, max_width=320, style=style)
    np.testing.assert_array_equal(cloud["colors"], [[10, 140, 220]])


@pytest.fixture
def scene_repo(tmp_path):
    (tmp_path / "urdf").symlink_to(REPO / "urdf", target_is_directory=True)
    return copy_palettes(tmp_path)


@pytest.mark.parametrize("fixture_visuals", [scene.palette_visuals, scene.rinse_visuals])
def test_printed_fixture_meshes_get_the_arms_black_material(fixture_visuals, scene_repo):
    tag = {"family": "tag36h11", "ids": [1], "edge_m": 0.02}
    targets = {"palette": tag, "inkcap_palette": tag, "rinse": tag}
    (scene_repo / "config" / "fiducials.json").write_text(json.dumps({"targets": targets}))
    visuals = fixture_visuals(scene_repo, REPO / "urdf" / "xarm7.urdf")
    print_colors = {v["rgba"] for v in visuals if v["kind"] == "mesh" and not scene.is_tag_quad(v["path"])}
    assert print_colors == {(0, 0, 0, 255)}


@pytest.mark.parametrize("slot", ["inkcap_large_1", "rinse_cup"])
def test_absent_cap_ring_stays_at_the_seated_rim(capped_palette_repo, slot):
    config = capped_palette_repo / "config"

    def read_cup(present):
        (config / "palette_load.yaml").write_text(yaml.safe_dump({"slots": {slot: {"cap_present": present}}}))
        if slot == "rinse_cup":
            return scene.rinse_cup(capped_palette_repo, Counter())
        return next(cap for cap in scene.caps(capped_palette_repo, np.eye(4), Counter()) if cap["slot"] == slot)

    present, absent = read_cup(True), read_cup(False)
    assert absent["state"] == "absent" and absent["height"] == 0.0
    np.testing.assert_allclose(absent["rim"], present["rim"])

    def body(cap):   # the clear solid a cap or the cup that is there is drawn as
        layers = scene.rinse_layers(cap) if slot == "rinse_cup" else scene.palette_layers([cap], np.eye(4))
        return layers["body" if slot == "rinse_cup" else "bodies"][1]

    assert body(present)["lengths"] == [present["height"]] and body(present)["fill_mode"] == "solid"
    assert body(present)["colors"][0][3] < 255   # see-through, so the ink or water inside shows
    assert body(absent)["lengths"] == []


def test_unled_label_column_needs_no_leader_dimensions():
    marks = [[0.15, 0.1, 0.05], [0.2, 0.12, 0.08]]
    layout = {key: value for key, value in scene.CAP_LABELS.items() if key not in {"end_px", "stub_px"}}
    rows, points, leaders = scene.label_column(marks, [], ["L1 L2 empty"], None, layout=layout)
    assert rows == [("L1 L2 empty", None)]
    assert points.shape == (1, 3)
    assert leaders == {}


def test_demo_frames_the_whole_d555_boom_panel_and_worktable():
    import itertools
    import re

    from tatbot_contracts.overhead import placed

    rust = (REPO / "rust/visiond/src/rerun_viewer.rs").read_text()
    for key in ("eye", "look_at"):
        value = re.search(rf"const DEMO_{key.upper()}: .*? = (.*?);", rust)
        assert tuple(json.loads(value[1])) == scene.DEMO_VIEW[key]

    corners = np.asarray(list(itertools.product((-0.5, 0.5), repeat=3)))
    pane = np.asarray(scene.DEMO_VIEW["pane_px"])
    # The demo frames the work surface and its mount. The room extends past the viewport.
    subject = {part["id"] for part, _ in placed(REPO, None)} | {"lower_table_top"}
    assert {"hero_clamp", "hero_elbow", "panel_back", "d555_body"} <= subject
    for part, pose in placed(REPO, None, table=True):
        if part["id"] not in subject:
            continue
        subject.remove(part["id"])
        size = part.get("size_m") or [2 * part["radius_m"], 2 * part["radius_m"], part["height_m"]]
        pixels, depth = scene.to_screen(scene.transform(pose, corners * size))
        assert np.all(depth > 0), part["id"]
        assert np.all((pixels >= 16) & (pixels <= pane - 16)), part["id"]
    assert not subject


def test_label_column_stays_readable_under_touch_moved_eye(capped_palette_repo):
    pose = np.eye(4)
    pose[:3, 3] = [0.15, 0.35, 0.03]
    caps = scene.caps(capped_palette_repo, pose, Counter())
    assert len(caps) >= 4
    marks = scene.transform(pose, [c["rim"] + [0.0, 0.0, scene.CAP_LABELS["lift_m"]] for c in caps])
    led = [(f"{c['alias']} black ≥100% · 0 dips", i) for i, c in enumerate(caps[:4])]
    rows, points, _ = scene.label_column(marks, led, ["L1 L2 empty", "S1 S2 absent"], scene.CAP_FOOTNOTE)
    widths = np.array([scene.label_px(text) for text, _ in rows])
    eye0 = np.asarray(scene.DEMO_VIEW["eye"], float)
    look = np.asarray(scene.DEMO_VIEW["look_at"], float)
    offset = eye0 - look
    radius = float(np.linalg.norm(offset))
    az0, el0 = float(np.arctan2(offset[1], offset[0])), float(np.arcsin(offset[2] / radius))
    for yaw_deg in (-30, -15, 0, 15, 30):
        for pitch_deg in (-15, 0, 15):
            az, el = az0 + np.radians(yaw_deg), el0 + np.radians(pitch_deg)
            eye = look + radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            view = {**scene.DEMO_VIEW, "eye": tuple(eye)}
            px_lbl, _ = scene.to_screen(points, view)
            px_mrk, _ = scene.to_screen(marks, view)
            assert float(np.min(np.diff(np.sort(px_lbl[:, 1])))) >= scene.CAP_LABELS["box_px"]
            assert float(np.min(px_mrk[:, 0]) - np.max(px_lbl[:, 0] + widths / 2)) >= 0.0


def test_capless_palette_clears_cap_layers(tmp_path):
    import palette_fit

    repo = copy_palettes(tmp_path / "repo")   # its calib/ in tmp_path
    (repo / "urdf/meshes").symlink_to(REPO / "urdf/meshes")
    (repo / "config/palette_load.yaml").write_text("schema_version: 1\nslots: {}\n")
    (repo / "config/inks.yaml").symlink_to(REPO / "config/inks.yaml")
    palette_fit.fit(repo, "ultrasound_palette_v1")
    pose = np.eye(4)
    caps = scene.caps(repo, pose, Counter({"rinse_cup": 1}))
    assert caps == []
    layers = scene.palette_layers(caps, pose)
    for name in ("bodies", "caps", "ink"):
        assert layers[name][1]["centers"] == []
    assert layers["marks"][1]["positions"] == []
    assert layers["labels"][1]["positions"].shape == (0, 3)
    assert layers["labels"][1]["labels"] == []
    assert layers["leaders"][1]["strips"] == []


@pytest.mark.parametrize("ended_at", ["1970-01-01T00:00:02.750Z", "1970-01-01T01:00:02.750+01:00"])
def test_replay_clears_the_drawing_at_its_recorded_end(ended_at, tmp_path):
    run_dir = tmp_path / "19700101T000001Z-test"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({"status": "ok", "ended_at": ended_at}))
    run = scene.DrawState(run_dir, {}, "xarm")
    run.poll()
    assert run.drawing(2.749)
    assert not run.drawing(2.750)
    assert run.summary()["started_s"] == 1.0


@pytest.mark.parametrize("options,first_slot", [({}, "inkcap_medium_1"), ({"rinse_first": True}, "rinse_cup")])
def test_initial_rinse_is_highlighted_until_the_first_ink_dip(tmp_path, options, first_slot):
    program = {**options, "resources": [{"id": "yellow", "activation": {"method": "rinse", "slot": "rinse_cup"}}],
               "ops": [{"id": "t0", "op": "tool_change", "resource_id": "yellow", "initial": True},
                       {"id": "d1", "op": "dip", "resource_id": "yellow", "slot": "inkcap_medium_1"}]}
    run = scene.DrawState(tmp_path, program, "xarm")
    assert run.dip_slot(run.next_op()) == first_slot
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"arm": "xarm", "op": "t0", "event": "done"}) + "\n")
    run.poll()
    assert run.dip_slot(run.next_op()) == "inkcap_medium_1"


@pytest.mark.parametrize("next_ink,slot", [("yellow", "inkcap_medium_1"), ("black", "rinse_cup")])
def test_next_dip_skips_a_rinse_when_only_the_resource_changes(tmp_path, next_ink, slot):
    resource = {"id": "a", "tool": {"id": "liner"}, "ink_id": "yellow",
                "activation": {"method": "rinse", "slot": "rinse_cup"}}
    program = {"resources": [resource, {**resource, "id": "b", "ink_id": next_ink}],
               "ops": [{"id": "t0", "op": "tool_change", "resource_id": "a", "initial": True},
                       {"id": "s1", "op": "stroke", "resource_id": "a"},
                       {"id": "t2", "op": "tool_change", "resource_id": "b"},
                       {"id": "d3", "op": "dip", "resource_id": "b", "slot": "inkcap_medium_1"}]}
    run = scene.DrawState(tmp_path, program, "xarm")
    assert run.dip_slot(1) == slot
    assert run.dip_slot(2) == slot


def test_palette_fix_path_ignores_newer_station_runs_without_station_json(tmp_path):
    older = tmp_path / "ros-station" / "20261121T100000Z-node-1111"
    failed = tmp_path / "ros-station" / "20261121T103000Z-node-2222"
    older.mkdir(parents=True)
    failed.mkdir(parents=True)
    fix = older / "station.json"
    fix.write_text("{}\n")
    assert scene.palette_fix_path(tmp_path) == fix

    same_stamp = older.with_name("20261121T100000Z-node-3333")
    same_stamp.mkdir()
    other = same_stamp / "station.json"
    other.write_text("{}\n")
    assert scene.palette_fix_path(tmp_path) == other
    (failed / "station.json").write_text("{}\n")
    now = scene.stamp_s(older.name)
    assert scene.palette_fix_path(tmp_path, now_s=now) == other
    assert scene.palette_fix_path(tmp_path, now_s=now - 1) is None


def test_cut_clamps_negative_arc_without_extrapolating_backwards():
    pts = [[0.0, 0.0], [0.01, 0.0]]
    np.testing.assert_allclose(scene.cut(pts, -0.005), [[0.0, 0.0], [0.0, 0.0]])
    assert scene.cut([], -0.005).shape == (0, 2)


def test_closed_strokes_append_the_return_edge_once(tmp_path):
    vertices = [[0.0, 0.0], [0.012, 0.0], [0.012, 0.005]]
    loop = [*vertices, vertices[0]]
    ops = [{"id": "open", "op": "stroke", "closed": False, "points_m": vertices},
           {"id": "loop", "op": "stroke", "closed": True, "points_m": vertices},
           {"id": "explicit", "op": "stroke", "closed": True, "points_m": loop}]
    run = scene.DrawState(tmp_path, {"ops": ops}, "xarm")
    np.testing.assert_allclose(run.planned["open"], vertices)
    np.testing.assert_allclose(run.planned["loop"], loop)
    np.testing.assert_allclose(run.planned["explicit"], loop)
    np.testing.assert_allclose(run.current("loop", 0.0235), [*vertices, [0.006, 0.0025]], atol=1e-12)
    np.testing.assert_allclose(run.current("loop", 0.031), loop, atol=1e-12)
    np.testing.assert_allclose(run.current("explicit", 0.031), loop, atol=1e-12)


def test_newest_run_and_palette_fix_path_ignore_non_timestamp_directories(tmp_path):
    valid = tmp_path / "ros-station" / "20261121T100000Z-node-1111"
    stray = tmp_path / "ros-station" / "TESTZ-backup"
    for directory in (valid, stray):
        directory.mkdir(parents=True)
        (directory / "station.json").write_text("{}\n")
    now = scene.stamp_s(valid.name)
    assert scene.newest_run(tmp_path / "ros-station", containing="station.json") == valid
    assert scene.newest_run(tmp_path / "ros-station", now_s=now, containing="station.json") == valid
    assert scene.palette_fix_path(tmp_path) == valid / "station.json"
    assert scene.palette_fix_path(tmp_path, now_s=now) == valid / "station.json"

    run_dir = tmp_path / "ros-draw" / "20261121T100100Z-node-2222"
    own_a = run_dir / "station" / "d0001-20261121T100500Z"
    own_b = run_dir / "station" / "d0002-20261121T100500Z"
    own_stray = run_dir / "station" / "manual"
    for directory in (own_a, own_b, own_stray):
        directory.mkdir(parents=True)
        (directory / "station.json").write_text("{}\n")
    own_now = scene.stamp_s("20261121T100500Z")
    assert scene.palette_fix_path(tmp_path, run_dir) == own_b / "station.json"
    assert scene.palette_fix_path(tmp_path, run_dir, now_s=own_now) == own_b / "station.json"


def test_a_meta_rewrite_within_one_clock_tick_is_still_read(tmp_path):
    """A run that ends within one coarse kernel tick of its last meta.json write keeps the same mtime_ns."""
    import os

    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"status": "running"}))
    stamp = meta.stat().st_mtime_ns
    run = scene.DrawState(tmp_path, {}, "xarm")
    run.poll(1800000000.0)
    assert run.drawing(1800000000.0)
    meta.write_text(json.dumps({"status": "interrupted", "ended_at": "2027-01-15T08:00:00Z"}))
    os.utime(meta, ns=(stamp, stamp))
    run.poll(1800000000.5)
    assert not run.drawing(1800000000.5)


@pytest.mark.parametrize("with_hold_record", [False, True])
def test_hold_diagnostics_and_a_discarded_page_do_not_move_the_viewer(tmp_path, with_hold_record):
    hold = {"touch": 0, "xy": [.01, 0.]}
    if with_hold_record:
        hold.update(first_attempt=True, setup_index=0, side_step=0, height_step=0,
                    skin_tilt_rad=.12, skin_gap_m=-.002, nearest_hold_m=None)
    page = {"used": np.eye(4).tolist(), "gauge": [hold]}
    rows = [{"event": "page", "arm": "xarm", "t": 1., "page": page}]
    if with_hold_record:
        rows.append({"event": "page_aborted", "arm": "xarm", "t": 2., "op": "s0",
                     "page": {"gauge": [hold], "hold_apart": [{"touch": 0}]}})
    (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    run = scene.DrawState(tmp_path, {"ops": [{"id": "s0", "op": "stroke", "points_m": [[0., 0.], [.01, 0.]]}]}, "xarm")
    run.poll()
    assert run.page == page and run.next_op() == 0 and not run.lines


def test_constellation_design_stickers_transforms_and_medium_frames():
    base_from_page = np.eye(4)
    base_from_page[:3, 3] = [0.4, 0.1, 0.2]

    def square_at(x, y, half=0.005):
        return [
            [0.4 + x - half, 0.1 + y - half, 0.2],
            [0.4 + x + half, 0.1 + y - half, 0.2],
            [0.4 + x + half, 0.1 + y + half, 0.2],
            [0.4 + x - half, 0.1 + y + half, 0.2],
        ]

    ref = {
        "corners_base": {
            "12": square_at(0.015, 0.0),   # near the design perimeter (+15 mm)
            "3": square_at(-0.012, 0.0),   # near the design perimeter (-12 mm)
            "99": square_at(0.080, 0.0),   # far away (+80 mm) — excluded by medium framing
        }
    }
    page_stickers = scene.constellation_stickers_page(ref, base_from_page)
    assert list(page_stickers.keys()) == [3, 12, 99]
    np.testing.assert_allclose(page_stickers[3].mean(axis=0), [-0.012, 0.0, 0.0], atol=1e-9)

    size_m = (0.10, 0.10)
    # Design strokes around centre (50, 50) mm +/- 5 mm -> frame ~ [42.2, 57.8] mm
    stroke_mm = scene.design_mm([[-0.005, -0.005], [0.005, 0.005]], size_m)
    frame = scene.design_frame([stroke_mm])
    stickers = scene.constellation_design_stickers(ref, base_from_page, size_m, frame, pad_mm=15.0)
    assert [s["id"] for s in stickers] == ["3", "12"]
    assert stickers[0]["quad"].shape == (5, 2)
    np.testing.assert_allclose(stickers[0]["quad"][0], stickers[0]["quad"][-1])
    np.testing.assert_allclose(stickers[0]["center"], [38.0, 50.0], atol=1e-6)
    np.testing.assert_allclose(stickers[1]["center"], [65.0, 50.0], atol=1e-6)

    assert scene.constellation_stickers_page(None, base_from_page) == {}
    assert scene.constellation_design_stickers(ref, None, size_m, frame) == []
    assert scene.constellation_design_stickers(ref, base_from_page, size_m, None) == []


def test_draw_state_exposes_page_constellation(tmp_path):
    cfg = {"reference": {"corners_base": {"5": [[0, 0, 0]] * 4}}, "frame": np.eye(4).tolist()}
    state = scene.DrawState(tmp_path, {"page": {"kind": "constellation", "constellation": cfg}}, "xarm")
    assert state.page_kind == "constellation"
    assert state.page_constellation == cfg


def test_shared_overhead_matches_the_installed_reference_and_export():
    from tatbot_contracts.overhead import placed

    rig = json.loads((REPO / "config/studio-scene.json").read_text())["rig"]
    if (REPO / "config/sim2/overhead-rig.json").is_file():
        import export_studio_scene

        generated = export_studio_scene.build_contract()["rig"]
        for key in ("lower_table", "overhead", "palette_caps", "palette_revision", "palette_size_m"):
            assert rig[key] == json.loads(json.dumps(generated[key]))

    parts = {part["id"]: pose for part, pose in placed(REPO, None, table=True)}
    for part in rig["overhead"]["boom_parts"]:
        np.testing.assert_allclose(parts[part["id"]][:3, 3], part["center_m"], atol=1e-7)
    assert parts["panel_diffuser"][2, 3] > parts["d555_body"][2, 3]
    assert parts["panel_diffuser"][2, 2] < 0
    far = np.eye(4)
    far[2, 3] = 2
    with pytest.raises(ValueError, match="boom reach"):
        list(placed(REPO, far))
