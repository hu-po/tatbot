"""fiducial_layout_study: candidate prints, their synthetic views and the read scores."""

import json
import struct

import cv2
import fiducial_layout_study as s
import numpy as np
import pytest

SHEET = (111.0, 157.5)


def test_candidates_are_valid_prints_with_unique_ids():
    candidates = s.flat_candidates(SHEET)
    assert candidates
    assert {"grid-24", "grid-18", "grid-12-36h11", "two-40-14", "border-18"} <= {c.name for c in candidates}
    for layout in candidates:
        layout.check()
        assert len(layout.ids) == len(layout.markers)


def test_a_layout_past_16h5s_codes_is_refused():
    with pytest.raises(ValueError, match="30 codes"):
        s.grid("too-many", SHEET, 8, 4)


def test_a_clean_grid_reads_whole_at_the_1280x720_wrist_camera():
    # Uses the historical 1280x720 wrist_2 stream; the current session camera is wrist_1 (stack.yaml).
    layout = s.grid("g", SHEET, 18, 9)
    cams = s.fitted_cameras()
    image = s.albedo(layout, 12)
    pose = s.wrist_pose((55.5, 78.75), 190, 47, 90)
    row = s.view(layout, image, 12, cams["wrist_2"], pose, np.random.default_rng(0), (30, 40, 80, 110))
    assert row["in_frame"] == len(layout.markers)
    assert row["read"] >= len(layout.markers) - 1 and row["false"] == 0
    assert row["corner_px"] < 1.0 and row["pose"]["max_mm"] < 1.0


def test_ink_lands_where_the_program_page_frame_puts_it():
    # The page frame is metres about the print's centre, y up: a stroke at (+20, +30) mm lies right of and above
    # the middle, at print (75.5, 48.75) mm.
    layout = s.Layout("blank", SHEET, ())
    program = {"resources": [{"id": "k", "rgb": [0, 0, 0]}],
               "ops": [{"op": "stroke", "resource_id": "k", "points_m": [[0.019, 0.030], [0.021, 0.030]]}]}
    ink = s.program_ink(program, layout)
    np.testing.assert_allclose(ink[0][0][0], [74.5, 48.75])
    image = s.albedo(layout, 4, ink=ink)
    dark = np.argwhere(image.sum(-1) < 1.0)
    np.testing.assert_allclose(dark.mean(0) / 4, [48.75, 75.5], atol=0.5)


def test_a_wrapped_strip_lies_on_the_arm_by_arc_length_and_reads_unmirrored():
    arm = s.Forearm()
    pts, _ = arm.surface(np.linspace(-20, 20, 401), np.full(401, 60.0))
    assert np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() == pytest.approx(40.0, abs=0.01)
    layout = s.band("b", 110, [(60, 16)], height_mm=100)
    strip = s.Strip(layout)
    cams = s.fitted_cameras()
    image = s.albedo(layout, 10)
    p, n = arm.surface(np.array([0.0]), np.array([68.0]))
    camera_from_world = s.look_at(p[0] + 190 * n[0], p[0], up=np.array([0, 1.0, 0]))
    row = s.strip_view(strip, arm, (0.0, 0.0), cams["wrist_2"], camera_from_world, image, 10, np.random.default_rng(0))
    assert row["read"] >= 3


def test_fit_surface_recovers_a_quadric_exactly():
    rng = np.random.default_rng(0)
    uv = rng.uniform(-30, 30, (40, 2))
    xyz = np.c_[uv, 0.01 * uv[:, 0] ** 2 - 0.002 * uv[:, 0] * uv[:, 1]]
    fit = s.fit_surface(uv, xyz)
    probe = rng.uniform(-30, 30, (10, 2))
    np.testing.assert_allclose(fit(probe), np.c_[probe, 0.01 * probe[:, 0] ** 2 - 0.002 * probe[:, 0] * probe[:, 1]],
                               atol=1e-8)


def test_print_png_is_true_scale(tmp_path):
    layout = s.grid("g", SHEET, 24, 6)
    s.print_png(layout, tmp_path / "g.png", dpi=300, margin_mm=5)
    data = (tmp_path / "g.png").read_bytes()
    assert data[37:41] == b"pHYs"
    assert struct.unpack(">IIB", data[41:50]) == (11811, 11811, 1)  # 1 = metre unit
    page = cv2.imread(str(tmp_path / "g.png"), cv2.IMREAD_GRAYSCALE)
    px_per_mm = 300 / 25.4
    assert page.shape[1] / px_per_mm == pytest.approx(121.0, abs=0.1)
    # The ruler under the print: continuous baseline 110 mm from the print's left edge, 6 mm below the print.
    base_mm = 5 + 157.5 + 6
    base_row = page[round(base_mm * px_per_mm)]
    dark = np.flatnonzero(base_row < 128)
    assert (dark[-1] - dark[0]) / px_per_mm == pytest.approx(110.0, abs=0.3)
    assert dark[0] / px_per_mm == pytest.approx(5.0, abs=0.3)
    assert (base_row[dark[0]:dark[-1] + 1] < 128).all()

    def tick_centres_mm(offset_mm: float) -> np.ndarray:
        row = page[round((base_mm + offset_mm) * px_per_mm)] < 128
        edges = np.diff(np.r_[False, row, False].astype(int))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
        return ((starts + ends) / 2.0) / px_per_mm

    # Tick heights: 1.2 mm every 1 mm, 2.0 mm every 5 mm, 3.0 mm every 10 mm.
    t1 = tick_centres_mm(0.6)
    t5 = tick_centres_mm(1.6)
    t10 = tick_centres_mm(2.5)
    assert len(t1) == 111 and np.allclose(np.diff(t1), 1.0, atol=0.2)
    assert len(t5) == 23 and np.allclose(np.diff(t5), 5.0, atol=0.2)
    assert len(t10) == 12 and np.allclose(np.diff(t10), 10.0, atol=0.2)
    record = s.tile_record(layout)
    assert json.loads(json.dumps(record))["markers"][0]["corners_mm"][0] == [layout.markers[0].x_mm, layout.markers[0].y_mm]


def test_a_splatted_surface_has_no_dark_rim():
    # A flat white square splatted over the skin: its edge pixels lie between white and the skin, never darker,
    # and the square's interior renders visibly white against the skin-coloured background.
    cam = s.Camera("c", 160, 120, 150, 150, 79.5, 59.5, blur_px=0, noise=0)
    image = np.ones((200, 200, 3), np.float32)
    gx, gy = np.meshgrid((np.arange(200) + 0.5) / 4, (np.arange(200) + 0.5) / 4)
    pts = np.stack([gx - 25, gy - 25, np.zeros_like(gx)], -1)
    nrm = np.broadcast_to([0.0, 0.0, -1.0], pts.shape)
    frame = s.render_surface(image, cam, s.look_at(np.array([0, 0, -200.0]), np.zeros(3)), pts, nrm,
                             np.random.default_rng(0))
    skin = min(s.SKIN_RGB)
    assert frame.min() >= skin - 2
    assert frame[50:70, 70:90].min() >= 250
    np.testing.assert_allclose(frame[:10, :10].mean(axis=(0, 1)), s.SKIN_RGB[::-1], atol=2)


def test_a_code_read_off_the_print_is_not_counted(tmp_path, capsys):
    layout = s.grid("g", SHEET, 18, 9)
    pose = s.wrist_pose((55.5, 78.75), 190, 47, 90)
    cam = s.fitted_cameras()["wrist_2"]
    found = {m.tag_id: s.project(cam, pose, np.c_[m.corners_mm(), np.zeros(4)]) for m in layout.markers[:10]}
    found[layout.markers[20].tag_id] = found[layout.markers[0].tag_id] + [400.0, 250.0]   # zero supporting neighbours
    # Adjacent pair shifted together: each has exactly one supporting neighbour (the other) and three disagreeing ones.
    for m in layout.markers[10:12]:
        found[m.tag_id] = s.project(cam, pose, np.c_[m.corners_mm(), np.zeros(4)]) + [400.0, 250.0]
    kept = s.consistent(layout, found)
    assert sorted(kept) == [m.tag_id for m in layout.markers[:10]]

    # Exercise the CLI `read` command's consistent() call on a real rendered frame with one displaced marker.
    far_pose = s.wrist_pose((55.5, 78.75), 250, 35, 90)
    frame = s.render_flat(s.albedo(layout, 12), 12, cam, far_pose, np.random.default_rng(0))
    m0 = layout.markers[0]
    corners = s.project(cam, far_pose, np.c_[m0.corners_mm(), np.zeros(4)])
    x0, y0 = np.floor(corners.min(0)).astype(int) - 6
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 6
    patch = frame[y0:y1, x0:x1].copy()
    frame[y0:y1, x0:x1] = np.array(s.SKIN_RGB[::-1], np.uint8)
    frame[20:20 + patch.shape[0], 20:20 + patch.shape[1]] = patch
    frame_path = tmp_path / "real.png"
    tile_path = tmp_path / "g.json"
    cv2.imwrite(str(frame_path), frame)
    tile_path.write_text(json.dumps(s.tile_record(layout)))
    assert s.main(["read", str(frame_path), "--tile", str(tile_path), "--camera", "wrist_2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert m0.tag_id in out["decoded_elsewhere"]
    assert m0.tag_id not in out["ids"]
    assert out["read"] >= 10


def test_a_stencil_may_not_print_a_tag_the_rig_wears(tmp_path, monkeypatch):
    wide = "apriltag_36h11"
    default_taken = s.rig_ids()[wide]
    assert default_taken and max(default_taken) < s.STENCIL_36H11_FROM
    s.Layout("free", SHEET, (s.Marker(s.STENCIL_36H11_FROM, 16, 0, 0),), wide).check()

    fixture = tmp_path / "fiducials-two-families.json"
    fixture.write_text(json.dumps({
        "schema_version": 2,
        "family": wide,
        "detector": {"calibration": {"min_side_px": 8.0}, "live": {"min_side_px": 12.0}},
        "targets": {
            "wrist_16": {"family": s.FAMILY, "role": "rigid_ee", "parent_frame": "xarm/end_effector",
                         "ids": [3, 7], "edge_m": 0.03},
            "palette": {"family": wide, "role": "world_anchor", "ids": [0, 12], "edge_m": 0.046},
            "rinse_cup": {"family": wide, "role": "world_anchor", "ids": [42], "edge_m": 0.03},
        },
        "printing": {"spare_ids": []},
    }))
    monkeypatch.setenv("TATBOT_FIDUCIAL_CONFIG", str(fixture))
    assert s.rig_ids() == {
        s.FAMILY: {3: "wrist_16", 7: "wrist_16"},
        wide: {0: "palette", 12: "palette", 42: "rinse_cup"},
    }
    with pytest.raises(ValueError, match="wrist_16"):
        s.Layout("worn-16", SHEET, (s.Marker(7, 16, 0, 0),), s.FAMILY).check()
    with pytest.raises(ValueError, match="rinse_cup"):
        s.Layout("worn-36", SHEET, (s.Marker(42, 16, 0, 0),), wide).check()
    # Same numeric IDs in the other family are not owned and remain allowed.
    s.Layout("other-16", SHEET, (s.Marker(12, 16, 0, 0),), s.FAMILY).check()
    s.Layout("other-36", SHEET, (s.Marker(7, 16, 0, 0),), wide).check()

    example = s.Path(s.__file__).resolve().parents[2] / "config" / "examples" / "fiducials.json"
    monkeypatch.setenv("TATBOT_FIDUCIAL_CONFIG", str(example))
    assert s.rig_ids() == {wide: {0: "palette"}}


def test_a_mixed_sheet_reads_each_family_as_the_rig_would(tmp_path):
    wide = "apriltag_36h11"
    big = [s.Marker(i, 24, x, y) for i, (x, y) in enumerate([(0, 0), (87, 0), (0, 133.5), (87, 133.5)])]
    small = [s.Marker(s.STENCIL_36H11_FROM + k, 16, 30 + 19 * (k % 3), 30 + 19 * (k // 3), family=wide) for k in range(15)]
    layout = s.Layout("mixed", SHEET, tuple(big + small))
    layout.check()
    assert {f: len(part.markers) for f, part in layout.by_family().items()} == {s.FAMILY: 4, wide: 15}
    with pytest.raises(ValueError, match="one family"):
        s.tile_record(layout)
    pose = s.wrist_pose((55.5, 78.75), 190, 47, 90)
    cam = s.fitted_cameras()["wrist_2"]
    row = s.view(layout, s.albedo(layout, 12), 12, cam, pose, np.random.default_rng(0))
    assert row["read"] >= 17 and row["false"] == 0
    only = s.Layout("small", SHEET, tuple(small))     # every marker of the other family than the layout's own
    record = s.tile_record(only)
    assert record["family"] == wide
    tile_path = tmp_path / "small.json"
    tile_path.write_text(json.dumps(record))
    loaded = s.from_tile(json.loads(tile_path.read_text()), "small")
    loaded.check()
    assert loaded.family == wide
    assert {loaded.family_of(m) for m in loaded.markers} == {wide}
    assert loaded.by_family() == only.by_family()
    frame = s.render_flat(s.albedo(only, 12), 12, cam, pose, np.random.default_rng(0))
    orig_found = s.read(only, frame, cam.name)
    loaded_found = s.read(loaded, frame, cam.name)
    assert len(loaded_found) >= 13
    assert sorted(loaded_found) == sorted(orig_found)
    for tag_id in orig_found:
        np.testing.assert_allclose(loaded_found[tag_id], orig_found[tag_id])


def test_a_transfer_bleeds_rounds_and_drops_out():
    layout = s.grid("g", SHEET, 18, 9)
    clean = s.albedo(layout, 10)

    def dark(image):   # the share of the sheet nearer the transfer's colour than the skin's
        return float((image.sum(-1) < 1.5).mean())

    assert dark(s.albedo(layout, 10, transfer=s.Transfer(bleed_mm=0.4, round_mm=0.3))) > dark(clean) * 1.1
    assert dark(s.albedo(layout, 10, transfer=s.Transfer(bleed_mm=-0.4, round_mm=0.3))) < dark(clean) * 0.9
    assert dark(s.albedo(layout, 10, transfer=s.Transfer(dropout=0.2))) < dark(clean) * 0.9
    np.testing.assert_allclose(s.albedo(layout, 10, transfer=s.Transfer()), clean, atol=1e-6)


def test_outputs_refuse_paths_inside_checkout_and_overwrites_without_force(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    measured = fake_repo / "config" / "fiducials.json"
    measured.write_text('{"keep": true}\n')
    monkeypatch.setattr(s, "REPO", fake_repo)

    def fail_score(*args, **kwargs):
        raise AssertionError("score_flat should not run when output validation fails")

    monkeypatch.setattr(s, "score_flat", fail_score)

    # 1. In-tree relative paths are refused before scoring or creating anything.
    monkeypatch.chdir(fake_repo)
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["score", "--out", "config/scores.json"])
    assert not (fake_repo / "config" / "scores.json").exists()
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["print", "--out", "prints", "--only", "grid-24"])
    assert not (fake_repo / "prints").exists()
    with pytest.raises(ValueError, match="repository checkout"):
        s.print_png(s.grid("g", SHEET, 24, 6), s.Path("config/g.png"))
    assert not (fake_repo / "config" / "g.png").exists()

    # 2. Symlinks from outside pointing into the fake checkout are refused, even with --force.
    link_file = tmp_path / "escape.json"
    link_file.symlink_to(measured)
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["score", "--out", str(link_file), "--force"])
    assert measured.read_text() == '{"keep": true}\n'

    link_dir = tmp_path / "escape-dir"
    link_dir.symlink_to(fake_repo / "config")
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["score", "--out", str(link_dir / "scores.json")])
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["print", "--out", str(link_dir), "--only", "grid-24"])
    assert not (fake_repo / "config" / "grid-24-300dpi.png").exists()

    trapped_dir = tmp_path / "trapped"
    trapped_dir.mkdir()
    (trapped_dir / "grid-24.json").symlink_to(measured)
    with pytest.raises(ValueError, match="repository checkout"):
        s.main(["print", "--out", str(trapped_dir), "--only", "grid-24", "--force"])
    assert not (trapped_dir / "grid-24-300dpi.png").exists()
    assert measured.read_text() == '{"keep": true}\n'

    # 3. Existing external files are refused before scoring/writing unless --force is passed.
    ext_score = tmp_path / "scores.json"
    ext_score.write_text("existing")
    with pytest.raises(FileExistsError):
        s.main(["score", "--out", str(ext_score)])
    assert ext_score.read_text() == "existing"

    # 4. External temporary destinations succeed, refuse overwrite without --force, and overwrite with --force.
    out_dir = tmp_path / "prints-out"
    assert s.main(["print", "--out", str(out_dir), "--only", "grid-24"]) == 0
    png_out = out_dir / "grid-24-300dpi.png"
    json_out = out_dir / "grid-24.json"
    assert png_out.is_file() and json_out.is_file()
    json_out.write_text("sentinel")
    with pytest.raises(FileExistsError):
        s.main(["print", "--out", str(out_dir), "--only", "grid-24"])
    assert json_out.read_text() == "sentinel"
    assert s.main(["print", "--out", str(out_dir), "--only", "grid-24", "--force"]) == 0
    assert json.loads(json_out.read_text())["layout"] == "grid-24"

    with pytest.raises(FileExistsError):
        s.print_png(s.grid("g", SHEET, 24, 6), png_out)
    s.print_png(s.grid("g", SHEET, 24, 6), png_out, force=True)


def test_score_cli_writes_to_external_destination(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(s, "REPO", fake_repo)
    tile_path = tmp_path / "one.json"
    tile_path.write_text(json.dumps(s.tile_record(s.grid("g", SHEET, 24, 6))))
    out_path = tmp_path / "scores.json"
    monkeypatch.setattr(s, "score_flat", lambda layout, *a, **k: {"layout": layout.name, "markers": len(layout.markers)})
    assert s.main(["score", "--tile", str(tile_path), "--out", str(out_path)]) == 0
    rows = json.loads(out_path.read_text())
    assert rows == [{"layout": "one", "markers": 15}]
    with pytest.raises(FileExistsError):
        s.main(["score", "--tile", str(tile_path), "--out", str(out_path)])
    assert s.main(["score", "--tile", str(tile_path), "--out", str(out_path), "--force"]) == 0


def test_imported_tile_records_are_checked_by_score_and_read(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(s, "REPO", fake_repo)
    inv_path = tmp_path / "inventory.json"
    inv_path.write_text(json.dumps({
        "schema_version": 2,
        "family": "apriltag_36h11",
        "detector": {"calibration": {"min_side_px": 8.0}, "live": {"min_side_px": 12.0}},
        "targets": {
            "palette": {"family": "apriltag_36h11", "role": "world_anchor", "ids": [0], "edge_m": 0.046},
        },
        "printing": {"spare_ids": []},
    }))
    monkeypatch.setenv("TATBOT_FIDUCIAL_CONFIG", str(inv_path))

    def fail_score(*args, **kwargs):
        raise AssertionError("score_flat should not run for an invalid imported tile")

    monkeypatch.setattr(s, "score_flat", fail_score)
    frame_path = tmp_path / "frame.png"
    cv2.imwrite(str(frame_path), np.full((32, 32, 3), 128, np.uint8))

    worn_tile = tmp_path / "worn.json"
    worn_tile.write_text(json.dumps(s.tile_record(s.Layout("worn", SHEET, (s.Marker(0, 16, 0, 0),), "apriltag_36h11"))))
    out_path = tmp_path / "scores.json"
    with pytest.raises(ValueError, match="the rig's own"):
        s.main(["score", "--tile", str(worn_tile), "--out", str(out_path)])
    assert not out_path.exists()
    with pytest.raises(ValueError, match="the rig's own"):
        s.main(["read", str(frame_path), "--tile", str(worn_tile), "--camera", "wrist_1"])

    overlap_tile = tmp_path / "overlap.json"
    overlap_tile.write_text(json.dumps(s.tile_record(
        s.Layout("overlap", SHEET, (s.Marker(0, 20, 0, 0), s.Marker(1, 20, 10, 0)))
    )))
    with pytest.raises(ValueError, match="overlap"):
        s.main(["score", "--tile", str(overlap_tile), "--out", str(out_path)])
    with pytest.raises(ValueError, match="overlap"):
        s.main(["read", str(frame_path), "--tile", str(overlap_tile), "--camera", "wrist_1"])
