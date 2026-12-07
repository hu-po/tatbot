"""The fiducial-tile skin stencil: code separation, the printed seed-0 sheets, and that every marker reads back."""

import itertools
import json

import cv2
import numpy as np
import pytest
import stencil_tile

# The sheets printed (forearm and silicone 2026-10-17, forearm18 2026-10-23): layout -> marker ids in place order.
# A change here is a new print.
PRINTED = {
    "forearm": [8, 22, 12, 7, 15, 23, 4, 0, 20, 26, 27, 21],
    "forearm18": [6, 3, 9, 16, 17, 1],
    "silicone": [8, 20, 14, 11, 16, 12, 19, 17, 7, 27, 18, 6, 28, 26, 1, 9, 23, 21, 5, 22, 0, 15, 10],
    "silicone-ring": list(range(100, 148)),     # 36h11, printed 2026-11-16
    "wrist-band": list(range(200, 219)),        # 36h11, the fiducial study's W2 band, printed 2026-11-16
    "forearm-36h11": [300, *range(302, 322), 301],   # 36h11, laid out 2026-11-17
    "mini-36h11": [400, *range(402, 411), 401],      # 36h11, laid out 2026-11-18
}


def bits(code):
    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5), code, 6)
    return tag[1:5, 1:5] > 127


def distance(a, b):
    """Bits apart under every turn of b, and a code against its own turns."""
    turns = range(1, 4) if a == b else range(4)
    return min(int((bits(a) != np.rot90(bits(b), k)).sum()) for k in turns)


def test_forearm_codes_are_six_bits_apart():
    codes = stencil_tile.FOREARM_CODES
    assert min(distance(a, b) for a, b in itertools.combinations_with_replacement(codes, 2)) >= 6


def test_forearm18_codes_are_six_bits_apart_and_none_of_the_forearm_prints():
    """Both prints may sit on one forearm: none of forearm18's codes is the forearm sheet's, each 5 bits from all."""
    codes = stencil_tile.FOREARM18_CODES
    assert min(distance(a, b) for a, b in itertools.combinations_with_replacement(codes, 2)) >= 6
    assert min(distance(a, b) for a in codes for b in PRINTED["forearm"]) >= 5


@pytest.mark.parametrize("layout", sorted(stencil_tile.LAYOUTS))
def test_seed_zero_is_the_printed_sheet(tmp_path, layout):
    out = stencil_tile.generate(layout, 0, tmp_path)
    record = json.loads((tmp_path/f"{layout}-seed0.json").read_text())
    assert [m["id"] for m in record["markers"]] == PRINTED[layout]
    assert len(set(PRINTED[layout])) == len(PRINTED[layout])
    assert out["record"] == record


def test_silicone_anchors_fill_the_corners():
    record = stencil_tile.build("silicone", 0)[1]
    anchors = [m for m in record["markers"] if m["role"] == "anchor"]
    tw, th = record["tile_mm"]
    assert {(round(m["corners_mm"][0][0], 6), round(m["corners_mm"][0][1], 6)) for m in anchors} == {
        (0, 0), (tw - 40, 0), (0, th - 40), (tw - 40, th - 40)}
    assert {m["id"] for m in anchors} <= set(stencil_tile.FOREARM_CODES)
    assert record["stencil_mm"][0] <= 128 and record["stencil_mm"][1] <= 172


@pytest.mark.parametrize("layout", sorted(stencil_tile.LAYOUTS))
def test_every_marker_reads_back_where_the_record_puts_it(layout):
    img, record = stencil_tile.build(layout, 0)
    ppm = 300 / 25.4
    sheet = stencil_tile.to_dpi(img, 300)
    sheet = cv2.erode(sheet, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))  # a transfer's ~0.4 mm bleed
    sheet = cv2.copyMakeBorder(sheet, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    named = record["family"].removeprefix("apriltag_")
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, f"DICT_APRILTAG_{named}")))
    corners, ids, _ = detector.detectMarkers(sheet)
    seen = {int(i): (c.reshape(4, 2) - 40) / ppm for i, c in zip(ids.flatten(), corners, strict=True)}
    origin = np.array(record["tile_origin_in_stencil_mm"])
    for marker in record["markers"]:
        want = np.array(marker["corners_mm"]) + origin
        assert np.abs(seen[marker["id"]] - want).max() < 0.4, marker  # a few 300 dpi px of contour-corner bias


def test_generate_writes_an_installable_tile_reference(tmp_path, capsys):
    import stencil_generate
    import stencil_reference
    from fiducials import stencil

    assert {generator for _, _, generator in stencil_tile.FAMILIES.values()} == stencil_reference.TILE_GENERATORS
    argv = ["--design", "fiducial-tile", "--preset", "silicone", "--seed", "0", "--output", str(tmp_path / "art")]
    assert stencil_generate.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    installed = stencil_reference.install(tmp_path / "art" / "tracking.json", root=tmp_path / "logs")
    page = stencil_reference.installed_page(out["pattern_id"], root=tmp_path / "logs")
    assert page["size_m"] == page["clear_m"] == [0.111, 0.1575]
    tile = stencil.load(installed)
    assert tile.ids == set(PRINTED["silicone"]) and len(tile.anchors) == 4
    assert (tmp_path / "art" / "print" / "silicone-seed0-300dpi.png").is_file()
    (installed / "tile.json").write_text("{}")   # a layout that is not the one the manifest names
    with pytest.raises(ValueError, match="tile.json"):
        stencil_reference.load(installed / "tracking.json")


def test_install_refuses_an_image_replaced_after_validation(tmp_path, monkeypatch):
    import stencil_reference

    art = tmp_path / "art"
    reference = stencil_tile.artwork("forearm", 0, art)
    copyfile = stencil_reference.shutil.copyfile

    def replace_then_copy(source, staged):
        if source == art / "stencil.png":
            source.write_bytes(b"replacement artwork")
        return copyfile(source, staged)

    monkeypatch.setattr(stencil_reference.shutil, "copyfile", replace_then_copy)
    with pytest.raises(ValueError, match="stencil.png"):
        stencil_reference.install(art / "tracking.json", root=tmp_path)
    installed = stencil_reference.observer_references(tmp_path) / reference["pattern_id"]
    assert not (installed / "tracking.json").exists()


@pytest.mark.parametrize("with_settings", [False, True], ids=["missing-settings", "different-print-dpi"])
def test_reinstall_updates_generator_settings_without_republishing_the_print(tmp_path, with_settings):
    import stencil_reference

    art = tmp_path / "art"
    stencil_tile.artwork("forearm", 7, art, dpi=150)
    settings = art / "settings.json"
    if not with_settings:
        settings.unlink()
    installed = stencil_reference.install(art / "tracking.json", root=tmp_path)
    manifest = installed / "tracking.json"
    stamp = manifest.stat().st_mtime_ns

    stencil_tile.artwork("forearm", 7, art, dpi=300)
    stencil_reference.install(art / "tracking.json", root=tmp_path)
    assert (installed / "settings.json").read_bytes() == settings.read_bytes()
    assert manifest.stat().st_mtime_ns == stamp


def test_install_refuses_settings_from_another_print(tmp_path):
    import stencil_reference

    art, other = tmp_path / "art", tmp_path / "other"
    reference = stencil_tile.artwork("forearm", 7, art)
    stencil_tile.artwork("forearm", 8, other)
    (art / "settings.json").write_bytes((other / "settings.json").read_bytes())
    with pytest.raises(ValueError, match="settings.json"):
        stencil_reference.install(art / "tracking.json", root=tmp_path)
    installed = stencil_reference.observer_references(tmp_path) / reference["pattern_id"]
    assert not (installed / "settings.json").exists()


def test_replacing_a_reference_without_settings_removes_the_old_settings(tmp_path):
    import stencil_reference

    art = tmp_path / "art"
    stencil_tile.artwork("forearm", 7, art)
    manifest = art / "tracking.json"
    installed = stencil_reference.install(manifest, root=tmp_path)
    settings = art / "settings.json"
    revised = json.loads(settings.read_bytes())
    revised["margin_mm"] = 1
    settings.write_text(json.dumps(revised))
    reference = stencil_reference.export(settings)
    settings.unlink()

    assert stencil_reference.install(manifest, root=tmp_path) == installed
    assert stencil_reference.load(installed / "tracking.json")[0] == reference
    assert not (installed / "settings.json").exists()


def test_the_packed_sheet_is_an_installable_36h11_reference_clear_of_the_rigs_own_tags(tmp_path, capsys):
    import stencil_generate
    import stencil_reference
    from fiducials import stencil

    argv = ["--preset", "silicone-ring", "--seed", "0", "--output", str(tmp_path / "art")]
    assert stencil_generate.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reference"]["generator"]["generator_version"] == "tile-36h11-1"
    installed = stencil_reference.install(tmp_path / "art" / "tracking.json", root=tmp_path / "logs")
    tile = stencil.load(installed)
    assert tile.family == "apriltag_36h11" and tile.ids == set(range(100, 148)) and len(tile.anchors) == 20
    assert sorted(set(tile.sides_m.values())) == [0.014, 0.020] and tile.curve_radius_m == 0.10
    assert stencil.small_markers(tile)        # its 14 mm markers: the overhead reads the sheet upsampled
    # The rig's own tags are 36h11 too: no sheet of any seed prints one, and two seeds' sheets share no code.
    inventory = json.loads((stencil_tile.Path(stencil_tile.__file__).resolve().parents[2] / "config/fiducials.json").read_text())
    worn = {i for target in inventory["targets"].values() if target.get("family", inventory["family"]) == "apriltag_36h11"
            for i in target["ids"]}
    assert worn and max(worn) < min(spec["first_code"] for spec in stencil_tile.LAYOUTS.values() if "first_code" in spec)
    sheets = [set(stencil_tile.block_codes("silicone-ring", seed, 48)) for seed in range(10)]
    assert all(len(s) == 48 and not s & worn for s in sheets) and len(set().union(*sheets)) == 480
    assert stencil_tile.sheets("silicone-ring") == 10
    with pytest.raises(ValueError, match="room for 10 sheets"):
        stencil_tile.block_codes("silicone-ring", 10, 48)


def test_the_wrist_band_is_the_printed_w2_strip(tmp_path, capsys):
    """Two columns spread end to end down 190 mm: eleven 14 mm markers, then eight 20 mm anchors 3 mm beside them."""
    import stencil_generate
    import stencil_reference
    from fiducials import stencil

    argv = ["--preset", "wrist-band", "--seed", "0", "--output", str(tmp_path / "art")]
    assert stencil_generate.main(argv) == 0
    capsys.readouterr()
    tile = stencil.load(stencil_reference.install(tmp_path / "art" / "tracking.json", root=tmp_path / "logs"))
    assert tile.family == "apriltag_36h11" and tile.ids == set(range(200, 219)) and tile.anchors == set(range(211, 219))
    record = json.loads((tmp_path / "art" / "tile.json").read_text())
    first = {m["id"]: m["corners_mm"][0] for m in record["markers"]}
    assert first[200] == [0.0, 0.0] and first[210] == pytest.approx([0.0, 176.0])
    assert first[211] == [17.0, 0.0] and first[218] == pytest.approx([17.0, 170.0])
    assert tile.curve_radius_m == 0.10


def test_the_36h11_forearm_tile_is_an_installable_grid_read_as_a_forearm(tmp_path, capsys):
    """4 x 5 markers of 12 mm, 2.6 mm apart, fill the 56 x 71 mm tile a design is drawn on; a 20 mm anchor 3 mm past
    each end, centred across it, lengthens the page, which a practice half-skin holds, and leaves the tile its clear
    area. Read with a forearm's curve and the overhead's upsampled reading, its codes none a printed 36h11 sheet's
    seed 0 has."""
    import stencil_generate
    import stencil_reference
    from fiducials import stencil

    argv = ["--preset", "forearm-36h11", "--seed", "0", "--output", str(tmp_path / "art")]
    assert stencil_generate.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    installed = stencil_reference.install(tmp_path / "art" / "tracking.json", root=tmp_path / "logs")
    page = stencil_reference.installed_page(out["pattern_id"], root=tmp_path / "logs")
    assert page["size_m"] == [0.056, 0.117] and page["clear_m"] == [0.056, 0.071]
    half_skin = json.loads((stencil_tile.Path(stencil_tile.__file__).resolve().parents[2]
                            / "cad/half-skin-mount-v5/design.json").read_text())["skin_mm"][:2]
    assert all(p <= s for p, s in zip(sorted(page["size_m"]), sorted(v / 1000 for v in half_skin), strict=True))
    tile = stencil.load(installed)
    assert tile.family == "apriltag_36h11" and tile.ids == set(range(300, 322)) and tile.anchors == {300, 301}
    assert sorted(set(tile.sides_m.values())) == pytest.approx([0.012, 0.020]) and stencil.small_markers(tile)
    assert tile.curve_radius_m == stencil.CURVE_RADIUS_M["forearm"]
    record = json.loads((tmp_path / "art" / "tile.json").read_text())
    assert record["tile_mm"] == [56.0, 117.0] and record["clear_mm"] == [56.0, 71.0]
    grid = np.array([m["corners_mm"] for m in record["markers"] if m["role"] == "marker"])
    assert grid.min(axis=(0, 1)) == pytest.approx([0.1, 23.3]) and grid.max(axis=(0, 1)) == pytest.approx([55.9, 93.7])
    assert np.diff(sorted({round(c[0][0], 6) for c in grid})) == pytest.approx([14.6] * 3)   # 2.6 mm gaps
    anchors = {m["id"]: m["corners_mm"][0] for m in record["markers"] if m["role"] == "anchor"}
    assert anchors[300] == pytest.approx([18.0, 0.0]) and anchors[301] == pytest.approx([18.0, 97.0])
    assert not set(PRINTED["forearm-36h11"]) & (set(PRINTED["silicone-ring"]) | set(PRINTED["wrist-band"]))
    assert stencil_tile.sheets("forearm-36h11") == 13
    with pytest.raises(ValueError, match="room for 13 sheets"):
        stencil_tile.block_codes("forearm-36h11", 13, 22)


def test_the_mini_tile_is_the_forearm_grid_cut_to_three_by_three(tmp_path, capsys):
    """3 x 3 markers of 12 mm, 2.6 mm apart, fill a 42 x 42 mm tile, with the forearm grid's 20 mm anchors 3 mm past
    each end: a 42 x 88 mm page whose clear area is the tile, read with a forearm's curve. The ring of eight leaves a
    17.2 mm square round the centre marker's middle, where a 15 mm heart is drawn; its codes are none a printed
    36h11 sheet's seed 0 has."""
    import stencil_generate
    import stencil_reference
    from fiducials import stencil

    argv = ["--preset", "mini-36h11", "--seed", "0", "--output", str(tmp_path / "art")]
    assert stencil_generate.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    installed = stencil_reference.install(tmp_path / "art" / "tracking.json", root=tmp_path / "logs")
    page = stencil_reference.installed_page(out["pattern_id"], root=tmp_path / "logs")
    assert page["size_m"] == [0.042, 0.088] and page["clear_m"] == [0.042, 0.042]
    tile = stencil.load(installed)
    assert tile.family == "apriltag_36h11" and tile.ids == set(range(400, 411)) and tile.anchors == {400, 401}
    assert sorted(set(tile.sides_m.values())) == pytest.approx([0.012, 0.020]) and stencil.small_markers(tile)
    assert tile.curve_radius_m == stencil.CURVE_RADIUS_M["forearm"]
    record = json.loads((tmp_path / "art" / "tile.json").read_text())
    ring = np.array([m["corners_mm"] for m in record["markers"] if m["role"] == "marker" and (m["row"], m["col"]) != (1, 1)])
    middle = np.array(record["tile_mm"]) / 2
    nearest = np.abs(ring - middle).max(axis=2).min()   # each ring marker's nearest edge, in the larger of x or y
    assert nearest == pytest.approx(8.6) and stencil_tile.sheets("mini-36h11") == 17
    others = {code for layout in ("silicone-ring", "wrist-band", "forearm-36h11") for code in PRINTED[layout]}
    assert not set(PRINTED["mini-36h11"]) & others
    with pytest.raises(ValueError, match="room for 17 sheets"):
        stencil_tile.block_codes("mini-36h11", 17, 11)


@pytest.mark.parametrize("layout", sorted(stencil_tile.LAYOUTS))
def test_the_label_stays_on_the_sheet(layout):
    """Every layout's label stays on its sheet, except the wrist band's: its one line runs past the strip, kept so
    the band keeps its pattern id. The test asserts both, so a band label that starts fitting is noticed too."""
    img, record = stencil_tile.build(layout, 0)
    (_, top), (_, th) = record["tile_origin_in_stencil_mm"], record["tile_mm"]
    label = img[round((top + th + 1.0) * stencil_tile.PPM):, -round(stencil_tile.MARGIN_MM * stencil_tile.PPM / 2):]
    on_sheet = bool((label == 255).all())
    assert on_sheet == (layout != "wrist-band"), f"{layout}: label on the sheet is {on_sheet}"


def test_a_tile_seed_is_an_integer(capsys):
    import stencil_generate

    with pytest.raises(SystemExit):
        stencil_generate.main(["--seed", "tatbot-42", "--output", "x"])
    assert "seed is a non-negative integer" in capsys.readouterr().err


def test_a_retired_coded_reference_is_refused_by_name(tmp_path, capsys):
    """An old coded print's manifest left installed loads as nothing: the observer and the stack read tiles only."""
    import hashlib

    import stencil_generate
    import stencil_reference

    assert stencil_generate.main(["--seed", "0", "--output", str(tmp_path)]) == 0
    capsys.readouterr()
    manifest = json.loads((tmp_path / "tracking.json").read_text())
    manifest.pop("tile")
    manifest["generator"] = {"generator_version": "coded-fol-1", "svg_sha256": "0" * 64}
    manifest["pattern_id"] = "stencil-" + hashlib.sha256(json.dumps(manifest["generator"], sort_keys=True)
                                                         .encode()).hexdigest()
    manifest["reference_id"] = stencil_reference.reference_digest(manifest)
    (tmp_path / "tracking.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not a fiducial-tile print"):
        stencil_reference.load(tmp_path / "tracking.json")


def test_the_stack_draws_on_the_silicone_tile_seed_0(tmp_path, capsys):
    """stack.yaml's page.pattern_id is the silicone tile printed on 2026-10-17, regenerated."""
    import stencil_generate
    from cli_runner import REPO

    argv = ["--design", "fiducial-tile", "--preset", "silicone", "--seed", "0", "--output", str(tmp_path)]
    assert stencil_generate.main(argv) == 0
    pattern = json.loads(capsys.readouterr().out)["pattern_id"]
    assert f"pattern_id: {pattern}" in (REPO/"ros/tatbot_bringup/config/stack.yaml").read_text()


@pytest.mark.parametrize(("layout", "seed", "count"), [
    ("wrist-band", -1, 19),
    ("silicone-ring", -5, 48),
    ("forearm-36h11", -1, 22),
])
def test_block_codes_refuses_negative_seeds(layout, seed, count):
    with pytest.raises(ValueError, match="seed"):
        stencil_tile.block_codes(layout, seed, count)
