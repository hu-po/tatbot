"""python/tatbot_art offset fill: an ink's regions as passes one mark apart along their edges, a band too narrow for two
drawn once along its middle, frozen as acquired artwork; and separations that bind each ink to its own cartridge."""
import json
import math
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from tatbot_art import acquire, cli, pipeline
from tatbot_art.color import from_8bit
from tatbot_art.inks import load_catalog, look
from tatbot_art.offset import ADAPTER, Offset, artwork, generate, mark_mm
from tatbot_art.png import write_png
from tatbot_art.separate import Layer
from tatbot_contracts.artwork import require_acquired_artwork

PX = 10.0


def _band(width_mm, length_mm=30.0):
    region = np.zeros((200, 400), bool)
    w = int(round(width_mm * PX))
    region[100 - w // 2:100 - w // 2 + w, 50:50 + int(length_mm * PX)] = True
    return region


def _line(p):
    pts = np.vstack([p["points_mm"], p["points_mm"][:1]]) if p["closed"] else p["points_mm"]
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def test_a_band_one_mark_wide_is_one_pass_along_its_middle():
    paths, info = generate(_band(1.0), PX, Offset(pitch_mm=0.9))
    assert len(paths) == 1 and not paths[0]["closed"] and paths[0]["kind"] == "middle"
    assert _line(paths[0]) == pytest.approx(30.0, abs=1.5)
    assert np.allclose(paths[0]["points_mm"][:, 1], 10.0, atol=0.15)   # down its middle, y up from the lower left
    # Exact swept-disc coverage: a 0.9 mm mark across a 1.0 mm band covers 0.9/1.0 (~0.89 with rounded ends).
    assert 0.87 <= info["covered"] <= 0.92


def test_a_thin_diagonal_band_is_drawn_along_its_middle():
    """Thinning ate a four-pixel diagonal from its ends, so the offset fill of that band drew nothing."""
    region = np.zeros((200, 200), bool)
    for i in range(40, 160):
        region[i, i:i + 4] = True
    paths, info = generate(region, PX, Offset(pitch_mm=0.9))
    assert len(paths) == 1 and not paths[0]["closed"] and paths[0]["kind"] == "middle"
    assert _line(paths[0]) == pytest.approx(12.0 * math.sqrt(2), abs=2.0)
    assert info["covered"] > 0.85


def test_a_band_two_marks_wide_is_one_ring_of_two_passes():
    paths, info = generate(_band(1.9), PX, Offset(pitch_mm=0.9))
    assert [p["kind"] for p in paths] == ["ring"] and paths[0]["closed"]
    # Two 0.9 mm passes across a 1.9 mm band cover at most 1.8/1.9 (~0.933 with rounded ends).
    assert info["line_mm"] == pytest.approx(60.0, abs=3.0) and 0.92 <= info["covered"] <= 0.96


def test_a_disc_takes_about_one_line_per_pitch_and_is_covered():
    y, x = np.mgrid[:300, :300]
    paths, info = generate((x - 150) ** 2 + (y - 150) ** 2 < 100 ** 2, PX, Offset(pitch_mm=1.15))
    assert all(p["kind"] == "ring" for p in paths)
    assert info["line_per_mm2"] == pytest.approx(1 / 1.15, rel=0.1) and info["covered"] > 0.98


def _retraced_mm(pts: np.ndarray, tol_mm: float = 0.08) -> float:
    """Length of a polyline that runs back along an earlier part of itself."""
    if len(pts) < 3:
        return 0.0
    earlier: list[tuple[np.ndarray, np.ndarray]] = []
    retraced = 0.0
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        step = b - a
        length = float(np.linalg.norm(step))
        if length < 1e-6:
            continue
        mid = (a + b) / 2
        direction = step / length
        for c, d in earlier:
            edge = d - c
            span = float(np.linalg.norm(edge))
            if span < 1e-6:
                continue
            t = float(np.clip(np.dot(mid - c, edge) / (span * span), 0.0, 1.0))
            if np.linalg.norm(mid - (c + t * edge)) < tol_mm and abs(float(np.dot(direction, edge / span))) > 0.8:
                retraced += length
                break
        earlier.append((a, b))
    return retraced


def test_solid_spiral_traces_each_ring_once():
    """A finished ring's pen is at the entry. Stepping inward from another vertex draws that arc again."""
    y, x = np.mgrid[:400, :400]
    region = (x - 200) ** 2 + (y - 200) ** 2 < 80 ** 2
    paths, info = generate(region, PX, Offset(pitch_mm=1.0, mark_mm=1.0, solid=True))
    spirals = [p for p in paths if p["kind"] == "spiral"]
    assert len(spirals) == 1 and info["covered"] > 0.97
    assert _retraced_mm(spirals[0]["points_mm"]) < 1.0


def test_a_speck_of_a_hole_between_two_rings_is_no_path(monkeypatch):
    """Two lobes of a level can close on a hole a few pixels across. Its contour smooths to one point, which the
    program contract refuses as a path, or to two, a dab a twentieth of a millimetre long."""
    from tatbot_art import offset

    y, x = np.mgrid[0:300, 0:300]
    rings = offset._rings
    speck = np.array([[150, 150], [149, 151], [150, 152], [151, 152], [152, 151], [151, 150]])
    monkeypatch.setattr(offset, "_rings", lambda mask: [*rings(mask), (speck, True)])
    paths, _ = generate((x - 150) ** 2 + (y - 150) ** 2 < 100 ** 2, PX, Offset(pitch_mm=1.15))
    assert paths and all(p["closed"] and len(p["points_mm"]) > 2 or _line(p) >= 1.0 for p in paths)


def test_a_stretch_no_walk_reached_stays_open():
    """A line with no node on it is a loop only when it comes back to where it began. One a walk stopped short of
    was closed on its first pixel: a straight stroke from one end to the other, across the drawing."""
    from tatbot_art.offset import _segments

    skel = np.zeros((9, 40), bool)
    skel[4, 5:35] = True
    branches = np.where(skel, 2, 0).astype(np.int8)   # no pixel an end or a junction: nothing starts a walk
    (seg,) = _segments(skel, branches)
    assert len(seg) == 30 and np.abs(np.diff(seg, axis=0)).max() == 1
    ring = np.zeros((9, 9), bool)
    ring[2, 2:7] = ring[6, 2:7] = ring[2:7, 2] = ring[2:7, 6] = True
    (loop,) = _segments(ring, np.where(ring, 2, 0).astype(np.int8))
    assert np.array_equal(loop[0], loop[-1]) and np.abs(np.diff(loop, axis=0)).max() == 1


def test_a_curved_band_is_one_path_however_its_skeleton_steps():
    """A ring 1 mm wide: its skeleton is a pixel staircase all the way round, and stays one closed path."""
    y, x = np.mgrid[:400, :400]
    r = np.hypot(x - 200, y - 200)
    paths, info = generate((r >= 150) & (r < 160), PX, Offset(pitch_mm=0.9))
    assert len(paths) == 1 and paths[0]["kind"] == "middle" and paths[0]["closed"]
    assert _line(paths[0]) == pytest.approx(2 * math.pi * 15.5, rel=0.03)
    assert 0.88 <= info["covered"] <= 0.93


def test_a_crossing_runs_straight_through():
    region = np.zeros((300, 300), bool)
    region[145:155, 30:270] = True
    region[30:270, 145:155] = True
    paths, _ = generate(region, PX, Offset(pitch_mm=0.9))
    long = [p for p in paths if _line(p) > 20]
    assert len(long) == 2
    for p in long:   # each runs on through the crossing, along x or along y
        span = np.ptp(p["points_mm"], axis=0)
        assert max(span) > 22 and min(span) < 1.0


def test_an_inset_under_half_a_pitch_reaches_past_the_edge():
    region = _band(1.9)
    inside = generate(region, PX, Offset(pitch_mm=0.9))[1]
    under = generate(region, PX, Offset(pitch_mm=0.9, inset_mm=0.2))[1]
    assert under["inset_mm"] == 0.2 and under["outside_mm2"] > inside["outside_mm2"] + 5


def test_a_magnum_lays_no_offset_fill():
    assert mark_mm("lutin-11rl-wormhole") == pytest.approx(1.16, abs=0.05)
    with pytest.raises(ValueError, match="magnum"):
        mark_mm("lutin-9m-ex")


def test_an_offset_artwork_is_admitted_and_compiles_to_its_passes(tmp_path):
    import tatbot_ink

    region = np.zeros((150, 300), bool)
    region[40:60, 30:270] = True    # a 2.0 mm bar at 0.9 mm mark width: one ring plus a 0.2 mm bare centre middle
    region[100:110, 30:270] = True  # a 1.0 mm bar: one middle
    paths, info = generate(region, PX, Offset(pitch_mm=0.9))
    art = artwork(paths, (30.0, 15.0), "true-black", (0.2, 0.2, 0.2), info, name="bars", source_sha256="0" * 64,
                  identifier="bars")
    assert art["conversion"]["adapter"] == ADAPTER and require_acquired_artwork(art)
    (tmp_path / "artwork.json").write_text(json.dumps(art))
    result = tatbot_ink.compile(tmp_path / "artwork.json", repo=Path(__file__).resolve().parents[2],
                                tool_id="lutin-3rl-bugpin")
    strokes = [op for op in result["ops"] if op["op"] == "stroke"]
    assert len(strokes) == len(paths) == 3


def _image(tmp_path):
    img = np.ones((200, 200, 3))
    img[40:160, 40:150] = from_8bit((20, 20, 22))      # black, with a yellow letter body inside it
    img[50:150, 50:140] = from_8bit((253, 201, 73))
    write_png(tmp_path / "piece.png", np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
    return tmp_path / "piece.png"


@pytest.fixture
def fitted_3rl(monkeypatch, ink_compile_repo):
    """Run the ink compiler CLI with a known cartridge and test palette."""
    from tatbot_ink.__main__ import main as compile_main

    def compile_program(artworks, inks, out, extra):
        output = StringIO()
        with redirect_stdout(output):
            assert compile_main(["compile", *map(str, artworks), "--repo", str(ink_compile_repo),
                                 "--inks", str(inks), "-o", str(out), *extra]) == 0
        return json.loads(output.getvalue())

    monkeypatch.setattr(acquire, "fitted_tool", lambda: "lutin-3rl-bugpin")
    monkeypatch.setattr(acquire, "compile_program", compile_program)


def test_the_offset_fill_separates_without_dbv3_and_draws_each_ink_with_its_cartridge(tmp_path, fitted_3rl):
    out = tmp_path / "sep"
    assert cli.main(["separate", str(_image(tmp_path)), "--inks", "golden_yellow,true_black", "--width-mm", "20",
                     "--style", "linocut", "--no-mixes", "--fill", "offset", "--tool", "golden_yellow=lutin-11rl-wormhole",
                     "--overlap-mm", "0.4", "--out", str(out)]) == 0
    report = json.loads((out / "separation.json").read_text())
    assert [(lay["ink"], lay["fill"]) for lay in report["layers"]] == [("golden_yellow", "solid:offset"),
                                                                        ("true_black", "solid:offset")]
    assert report["tools"] == {"golden_yellow": "lutin-11rl-wormhole", "true_black": acquire.fitted_tool()}
    assert report["pitch_mm"]["golden_yellow"] == pytest.approx(1.16, abs=0.05)
    assert not list((out / "jobs").glob("*/job.json")) and len(list((out / "jobs").glob("*/offset.json"))) == 2
    inks = {r["id"]: r for r in yaml.safe_load((out / "inks.yaml").read_text())["resources"]}
    assert inks["golden_yellow"]["tool_id"] == "lutin-11rl-wormhole"
    assert {r["activation"]["method"] for r in inks.values()} == {"manual"}
    assert report["compile"]["tool_changes"] == 2 and report["time"]["swaps"] == 1
    sep, *_ = pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "flush",
                            width_mm=20.0, style="linocut", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1,
                            tone_path=None, solid_fill="offset", tools=report["tools"])
    body = sep.layers[0].source < 255
    rows, cols = np.nonzero(body)
    edge_mm = 2 * (np.ptp(rows) + np.ptp(cols)) / PX
    grown = report["layers"][0]["area_mm2"] - body.sum() / PX ** 2
    assert grown == pytest.approx(0.4 * edge_mm, rel=0.15)   # the body reaches 0.4 mm under the black round it


def test_an_ink_after_another_on_its_cartridge_is_rinsed_in_one_on_another_swapped_in(tmp_path):
    arts = []
    for ink in ("golden_yellow", "bright_red", "true_black"):
        art = tmp_path / f"{ink}.json"
        art.write_text(json.dumps({"content_sha256": ink[0] * 64, "program": {"inks": [{"id": ink.replace("_", "-")}]}}))
        arts.append((Layer(ink, "solid:offset", None, 0.0, 0.0), art))
    tools = {"golden_yellow": "lutin-11rl-wormhole", "bright_red": "lutin-11rl-wormhole", "true_black": "lutin-3rl-bugpin"}
    doc = yaml.safe_load(acquire.inks_file(tmp_path / "inks.yaml", arts, {}, tools).read_text())
    method = {r["id"]: r["activation"]["method"] for r in doc["resources"]}
    assert method == {"golden_yellow": "manual", "bright_red": "rinse", "true_black": "manual"}
    one = yaml.safe_load(acquire.inks_file(tmp_path / "one.yaml", arts, {}, "lutin-3rl-bugpin").read_text())
    assert {r["activation"]["method"] for r in one["resources"]} == {"rinse"}


def test_offset_settings_are_refused_without_the_offset_fill(tmp_path):
    with pytest.raises(ValueError, match="offset fill"):
        pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "out", width_mm=20.0,
                      style="flash", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1, tone_path=None,
                      pitch_mm={"true_black": 0.9})
    with pytest.raises(ValueError, match="does not hold"):
        pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "out", width_mm=20.0,
                      style="flash", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1, tone_path=None,
                      tools={"bright_red": "lutin-11rl-wormhole"})


def test_a_negative_overlap_separates_for_the_dark_ink_first_with_a_gap_and_compiles_in_that_order(tmp_path, fitted_3rl):
    """Dark first, the order the chicano lettering was drawn in (2026-11-10): the black's job comes first and the
    yellow keeps 0.4 mm clear of it, so the compile's ink-order check finds their marks apart."""
    out = tmp_path / "sep"
    assert cli.main(["separate", str(_image(tmp_path)), "--inks", "golden_yellow,true_black", "--width-mm", "20",
                     "--style", "linocut", "--no-mixes", "--fill", "offset", "--tool", "golden_yellow=lutin-11rl-wormhole",
                     "--overlap-mm", "-0.4", "--out", str(out)]) == 0
    report = json.loads((out / "separation.json").read_text())
    assert [lay["ink"] for lay in report["layers"]] == ["true_black", "golden_yellow"] and report["overlap_mm"] == -0.4
    order = report["compile"]["ink_order"]
    assert order["order"] == ["true_black", "golden_yellow"]
    assert [(p["darker"], p["lighter"], p["verdict"]) for p in order["pairs"]] == [("true_black", "golden_yellow",
                                                                                   "clear")]
    kw = {"width_mm": 20.0, "style": "linocut", "px_per_mm": PX, "line_width_mm": 0.6, "mixes": False, "seed": 1,
          "tone_path": None, "solid_fill": "offset", "tools": report["tools"]}
    flush, *_ = pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "flush", **kw)
    apart, *_ = pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "apart",
                              overlap_mm=-0.4, **kw)
    assert [lay.ink_id for lay in apart.layers] == ["true_black", "golden_yellow"]
    black, yellow = (lay.source < 255 for lay in apart.layers)
    whole = next(lay.source < 255 for lay in flush.layers if lay.ink_id == "golden_yellow")
    assert (black == next(lay.source < 255 for lay in flush.layers if lay.ink_id == "true_black")).all()
    assert yellow.sum() < whole.sum() and not (yellow & ~whole).any()
    from scipy import ndimage as ndi

    gap_px = ndi.distance_transform_edt(~black)[yellow].min()
    assert 0.4 * PX <= gap_px <= 0.4 * PX + 1.5
    with pytest.raises(ValueError, match="nothing of golden_yellow stays"):
        pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "none",
                      overlap_mm=-8.0, **kw)


def test_an_offset_acquisition_made_by_other_offset_code_is_made_again(tmp_path):
    layer = Layer("true_black", "solid:offset", np.where(_band(2.0), 0, 255).astype(np.uint8), 0.0, 60.0)
    ink = look(load_catalog(), "true_black")
    job = pipeline._write_offset_job(tmp_path / "jobs", "bar", layer, ink, "lutin-3rl-bugpin", 0.9, (40.0, 20.0), PX)
    art = pipeline._offset_artwork(job, tmp_path / "acq")
    made = art.parent / pipeline.OFFSET_SPEC
    current = json.loads(made.read_text())["code_sha256"]
    made.write_text(json.dumps({**json.loads(made.read_text()), "code_sha256": "0" * 64}))
    art.write_text("{}")
    assert pipeline._offset_artwork(job, tmp_path / "acq") == art   # same directory: bundles find it
    assert json.loads(made.read_text())["code_sha256"] == current and require_acquired_artwork(json.loads(art.read_text()))


@pytest.mark.parametrize(("rgb", "px_per_mm"), [([51, 51, 51], PX), ([0, 0, 0], PX + 0.0001)],
                         ids=["catalogue-colour", "pixel-scale"])
def test_offset_acquisition_matches_a_fresh_build_when_the_mask_is_unchanged(tmp_path, monkeypatch, rgb, px_per_mm):
    monkeypatch.setattr("tatbot_art.offset.mark_mm", lambda _tool: 0.9)
    image = tmp_path / "square.png"
    write_png(image, np.zeros((40, 40, 3), np.uint8))

    def acquire_square(out, colour, scale):
        catalog = {"true_black": {"rgb": colour}}
        _, _, jobs, _, _ = pipeline.plan(
            image, ["true_black"], catalog, out, width_mm=10, style="linocut", px_per_mm=scale,
            line_width_mm=0.6, mixes=False, seed=1, tone_path=None, solid_fill="offset",
            tools={"true_black": "round-liner"})
        art = pipeline._offset_artwork(jobs[0], out / "acq")
        return json.loads(art.read_text())

    reused = tmp_path / "reused"
    first = acquire_square(reused, [0, 0, 0], PX)
    current = acquire_square(reused, rgb, px_per_mm)
    fresh = acquire_square(tmp_path / "fresh", rgb, px_per_mm)
    assert first["content_sha256"] != fresh["content_sha256"]
    assert current["content_sha256"] == fresh["content_sha256"]


def test_offset_plan_refuses_unknown_or_non_positive_pitch(tmp_path):
    kw = {"width_mm": 20.0, "style": "linocut", "px_per_mm": PX, "line_width_mm": 0.6, "mixes": False, "seed": 1,
          "tone_path": None, "solid_fill": "offset", "tools": {"golden_yellow": "lutin-3rl-bugpin",
                                                               "true_black": "lutin-3rl-bugpin"}}
    with pytest.raises(ValueError, match="does not hold"):
        pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "u",
                      pitch_mm={"bright_red": 0.8}, **kw)
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="pitch"):
            pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "b",
                          pitch_mm={"true_black": bad}, **kw)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="overlap"):
            pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "o",
                          overlap_mm=bad, **kw)


def test_offset_plan_refuses_a_magnum_even_when_pitch_mm_is_given(tmp_path):
    """Supplying --pitch-mm must not bypass the magnum cartridge refusal under --fill offset."""
    with pytest.raises(ValueError, match="magnum"):
        pipeline.plan(_image(tmp_path), ["true_black"], load_catalog(), tmp_path / "m",
                      width_mm=20.0, style="linocut", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1,
                      tone_path=None, solid_fill="offset", tools={"true_black": "lutin-9m-ex"},
                      pitch_mm={"true_black": 1.0})


def test_dark_first_clears_lighter_inks_only_from_what_earlier_inks_actually_keep():
    """When a middle ink loses a patch that lay inside the darkest ink's gap, a still-lighter ink beside that
    dropped patch must stay clear only of what is actually drawn, not the ghost patch."""
    shape = (80, 140)
    black = np.full(shape, 255, np.uint8)
    black[:, 10:40] = 0
    red = np.full(shape, 255, np.uint8)
    red[:, 40:48] = 0     # 0.8 mm wide: completely cleared by a 1.0 mm gap from black
    red[:, 100:130] = 0   # far from black: stays drawn
    yellow = np.full(shape, 255, np.uint8)
    yellow[:, 48:80] = 0  # starts 0.8 mm from black; cols 50..80 are >= 1.0 mm clear of black and far from kept red
    layers = [
        Layer("golden_yellow", "solid:offset", yellow, 0.0, 10.0),
        Layer("bright_red", "solid:offset", red, 0.0, 10.0),
        Layer("true_black", "solid:offset", black, 0.0, 10.0),
    ]
    tools = dict.fromkeys(("golden_yellow", "bright_red", "true_black"), "lutin-3rl-bugpin")
    out = pipeline._dark_first(layers[::-1], tools, gap=10, px_per_mm=PX)
    kept_yellow = next(lay.source < 255 for lay in out if lay.ink_id == "golden_yellow")
    assert kept_yellow[40, 52] and not kept_yellow[40, 48]


def test_offset_generate_stays_inside_region_at_zero_inset_and_refuses_bad_settings():
    """Zero inset traces the region's own edge rather than the canvas border, and invalid pitch/inset fail cleanly."""
    region = np.zeros((300, 300), bool)
    region[100:200, 100:200] = True   # 10 x 10 mm square inside 30 x 30 mm canvas
    paths, info = generate(region, PX, Offset(pitch_mm=0.9, inset_mm=0.0))
    assert paths and info["inset_mm"] == 0.0
    xs = np.concatenate([p["points_mm"][:, 0] for p in paths])
    ys = np.concatenate([p["points_mm"][:, 1] for p in paths])
    assert xs.min() >= 9.5 and xs.max() <= 20.5 and ys.min() >= 9.5 and ys.max() <= 20.5
    empty_paths, empty_info = generate(np.zeros((100, 100), bool), PX, Offset(pitch_mm=0.9, inset_mm=0.0))
    assert empty_paths == [] and empty_info["outside_mm2"] == 0.0
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="pitch"):
            generate(region, PX, Offset(pitch_mm=bad))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="inset"):
            generate(region, PX, Offset(pitch_mm=0.9, inset_mm=bad))


def test_offset_build_refuses_a_layer_with_no_drawable_paths_and_compiles_the_rest(tmp_path, fitted_3rl):
    """A small offset layer that yields zero paths is recorded in refused instead of crashing the piece."""
    from tatbot_art import bundle
    from tatbot_art.separate import Separation

    shape = (200, 300)
    dots = np.full(shape, 255, np.uint8)
    for k in range(6):   # six 0.6 x 0.6 mm specks: > 2 mm^2 total, none large enough for a ring or 1 mm middle
        dots[20:26, 20 + k * 20:26 + k * 20] = 70
    bar = np.full(shape, 255, np.uint8)
    bar[100:130, 40:240] = 70
    layers = [
        Layer("bright_red", "solid:offset", dots, 0.0, 2.16),
        Layer("true_black", "solid:offset", bar, 0.0, 60.0),
    ]
    out = tmp_path / "sep"
    canvas_mm = (30.0, 20.0)
    catalog = load_catalog()
    jobs = [
        pipeline._write_offset_job(out / "jobs", "piece-00-bright-red-solid-offset", layers[0],
                                   look(catalog, "bright_red"), "lutin-3rl-bugpin", 0.9, canvas_mm, PX),
        pipeline._write_offset_job(out / "jobs", "piece-01-true-black-solid-offset", layers[1],
                                   look(catalog, "true_black"), "lutin-3rl-bugpin", 0.9, canvas_mm, PX),
    ]
    sep = Separation(np.ones((*shape, 3)), np.full(shape, -1), [], layers, PX, np.full(shape, -1))
    report = {
        "schema": "tatbot.art-separation/1", "image": "piece.png", "image_sha256": "0" * 64,
        "inks": {"bright_red": {"source": "nominal"}, "true_black": {"source": "nominal"}},
        "weakest_source": "nominal", "style": "linocut", "solid_fill": "offset",
        "tools": {"bright_red": "lutin-3rl-bugpin", "true_black": "lutin-3rl-bugpin"},
        "canvas_mm": [30.0, 20.0], "px_per_mm": PX, "colours": [],
        "layers": [{"job": j.name, "ink": lay.ink_id, "fill": lay.fill, "angle_deg": 0.0, "area_mm2": lay.area_mm2}
                   for lay, j in zip(layers, jobs, strict=True)],
    }

    built = pipeline.build(sep, catalog, jobs, canvas_mm, report, out, app=None, substrate="silicone")
    (out / "separation.json").write_text(json.dumps(built) + "\n")
    assert [r["job"] for r in built["refused"]] == ["piece-00-bright-red-solid-offset"]
    assert "no drawable paths" in built["refused"][0]["reason"]
    assert built["compile"]["strokes"] > 0 and list(built["line_mm"]) == ["true_black"]
    assert [lay["ink"] for lay in bundle.layers(out)] == ["true_black"]


def test_angled_junction_walks_every_arm_to_its_node_without_micro_loops():
    """Corner-cutting diagonals into junction nodes stranded corner pixels and severed arms before the crossing."""
    from tatbot_art import offset

    y, x = np.mgrid[:150, :150]
    dx, dy = math.cos(math.radians(15)), math.sin(math.radians(15))
    t_junction = np.zeros((150, 150), bool)
    t_junction[(np.abs(y - 75) <= 4) & (x >= 15) & (x <= 135)] = True
    along = (x - 75) * dx + (y - 75) * dy
    dist = np.abs(-(x - 75) * dy + (y - 75) * dx)
    t_junction[(dist <= 4) & (along >= 0) & (along <= 60)] = True

    skel = offset.thin(t_junction)
    branches = offset._branches(skel)
    segs = offset._segments(skel, branches)
    assert all(branches[tuple(s[0])] != 2 and branches[tuple(s[-1])] != 2 for s in segs)
    assert not any(len(s) > 2 and np.array_equal(s[0], s[-1]) for s in segs)

    paths, _ = generate(t_junction, PX, Offset(pitch_mm=0.9))
    assert not any(p["closed"] for p in paths)


def test_adjacent_junctions_share_one_edge():
    from tatbot_art import offset

    cross = np.zeros((120, 120), bool)
    cross[55:65, 10:110] = cross[10:65, 55:65] = cross[55:110, 56:66] = True
    skel = offset.thin(cross)
    branches = offset._branches(skel)
    junctions = {tuple(p) for p in np.argwhere(branches > 2)}
    assert len(junctions) == 2
    segments = offset._segments(skel, branches)
    assert sum(len(s) == 2 and {tuple(s[0]), tuple(s[1])} == junctions for s in segments) == 1
    assert all(branches[tuple(s[0])] != 2 and branches[tuple(s[-1])] != 2 for s in segments)


def test_zero_tolerance_and_zero_min_length_offset_fills_freeze_as_acquired_artwork():
    """Zero tol_mm wrote chord_error_m=0 and failed freeze_artwork; zero min_mm emitted 1-point gap paths."""
    paths, info = generate(_band(1.9), PX, Offset(pitch_mm=0.9, tol_mm=0.0))
    art = artwork(paths, (40.0, 20.0), "true-black", (0.2, 0.2, 0.2), info, name="exact",
                  source_sha256="0" * 64, identifier="exact")
    assert art["conversion"]["chord_error_m"] == 1e-9 and require_acquired_artwork(art)

    full = np.ones((100, 100), bool)
    min0_paths, min0_info = generate(full, PX, Offset(pitch_mm=0.9, min_mm=0.0))
    assert min0_paths and all(len(p["points_mm"]) >= (3 if p["closed"] else 2) for p in min0_paths)
    min0_art = artwork(min0_paths, (10.0, 10.0), "true-black", (0.2, 0.2, 0.2), min0_info, name="full",
                       source_sha256="0" * 64, identifier="full")
    assert require_acquired_artwork(min0_art)

    for kwargs in ({"tol_mm": -0.1}, {"tol_mm": float("nan")}, {"tol_mm": float("inf")},
                   {"min_mm": -0.1}, {"min_mm": float("nan")}, {"min_mm": float("inf")}):
        with pytest.raises(ValueError, match="tol_mm|min_mm"):
            generate(full, PX, Offset(pitch_mm=0.9, **kwargs))


def test_offset_raster_scales_endpoint_disc_radius_for_subpixel_shift():
    """Endpoint discs match exact physical radius without subpixel shift shrink or +1 px OpenCV over-paint."""
    from tatbot_art.offset import raster

    # Pixel (15, 15) centre is (1.55, 1.45) mm on a 30x30 canvas at 10 px/mm (radius 4.5 px reaches cols 11..19).
    centred = [{"points_mm": np.array([[1.55, 1.45]]), "closed": False, "kind": "middle"}]
    cov_centred = raster(centred, (30, 30), PX, width_mm=0.9)
    assert cov_centred[15, 15] and cov_centred[15, 11] and cov_centred[15, 19]
    assert not cov_centred[15, 10] and not cov_centred[15, 20] and cov_centred.sum() >= 60

    # At pixel boundary (1.5, 1.5) mm, cols 11..18 are inside (dist <= 3.54 px) while col 19 is outside (4.53 px > 4.5).
    boundary = [{"points_mm": np.array([[1.5, 1.5]]), "closed": False, "kind": "middle"}]
    cov_boundary = raster(boundary, (30, 30), PX, width_mm=0.9)
    assert cov_boundary[15, 15] and cov_boundary[15, 11] and cov_boundary[15, 18]
    assert not cov_boundary[15, 19] and cov_boundary.sum() >= 55


def test_simplify_closed_loop_does_not_double_count_repeated_seam_vertex():
    """_skeleton_paths returns closed loops with s[0]==s[-1]; circular smoothing duplicated the seam pixel."""
    from tatbot_art.offset import _branches, _segments, _simplify

    ring = np.zeros((30, 30), bool)
    ring[5, 5:20] = ring[19, 5:20] = ring[5:20, 5] = ring[5:20, 19] = True
    (seg,) = _segments(ring, _branches(ring))
    assert np.array_equal(seg[0], seg[-1])
    smoothed = _simplify(seg, closed=True, tol_px=0.0, smooth_px=2)
    expected = _simplify(seg[:-1], closed=True, tol_px=0.0, smooth_px=2)
    np.testing.assert_allclose(smoothed, expected)


@pytest.mark.parametrize("field", ["inset", "ink"])
def test_signed_zero_offset_inputs_freeze_the_same_artwork(field):
    def freeze(zero):
        settings = Offset(pitch_mm=0.9, inset_mm=zero if field == "inset" else 0.0)
        paths, info = generate(_band(1.9), PX, settings)
        colour = (zero if field == "ink" else 0.0, 0.2, 0.2)
        return artwork(paths, (40.0, 20.0), "true-black", colour, info, name="exact",
                       source_sha256="0" * 64, identifier="exact")

    assert freeze(-0.0)["content_sha256"] == freeze(0.0)["content_sha256"]


def _petal_mask(length_mm: float, width_mm: float, shape: tuple[int, int] = (200, 200)) -> np.ndarray:
    """Tapered elliptical petal centred in `shape`, `length_mm` long and `width_mm` wide at its belly."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    cy, cx = shape[0] / 2.0, shape[1] / 2.0
    dx = (x + 0.5 - cx) / (length_mm * PX / 2.0)
    dy = (y + 0.5 - cy) / (width_mm * PX / 2.0)
    return (dx * dx + dy * dy) <= 1.0


def test_lowering_pitch_below_mark_preserves_physical_width_m_in_artwork_and_pipeline(tmp_path, monkeypatch):
    """Lowering pitch_mm for pass overlap must keep the physical cartridge mark width_m in acquired artwork."""
    mark = 0.567
    pitch = 0.42
    paths, info = generate(_band(1.9), PX, Offset(pitch_mm=pitch, mark_mm=mark))
    assert info["pitch_mm"] == pytest.approx(pitch)
    assert info["mark_mm"] == pytest.approx(mark)
    assert info["inset_mm"] == pytest.approx(mark / 2.0, abs=1e-4)
    art = artwork(paths, (40.0, 20.0), "true-black", (0.2, 0.2, 0.2), info,
                  name="overlap", source_sha256="0" * 64, identifier="overlap")
    widths = {el["width_m"] for el in art["program"]["layers"][0]["elements"]}
    assert widths == {round(mark / 1000.0, 7)}

    monkeypatch.setattr("tatbot_art.offset.mark_mm", lambda _tool: mark)
    img = tmp_path / "bar.png"
    rgb_bar = np.repeat(np.where(_band(1.9)[..., None], 0, 255).astype(np.uint8), 3, axis=2)
    write_png(img, rgb_bar)
    _, _, jobs, _, _ = pipeline.plan(
        img, ["true_black"], {"true_black": {"rgb": [0, 0, 0]}}, tmp_path / "out", width_mm=40.0,
        style="linocut", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1, tone_path=None,
        solid_fill="offset", tools={"true_black": "round-liner"}, pitch_mm={"true_black": pitch},
    )
    art_path = pipeline._offset_artwork(jobs[0], tmp_path / "out" / "acq")
    pipe_art = json.loads(art_path.read_text())
    pipe_widths = {el["width_m"] for el in pipe_art["program"]["layers"][0]["elements"]}
    assert pipe_widths == {round(mark / 1000.0, 7)}


def test_offset_raster_matches_raster_py_physical_width_without_overpaint():
    """offset.raster must match tatbot_art.raster.add_stroke (>= 0.5) with no +1 px OpenCV LINE_8 bloat."""
    from tatbot_art.offset import coverage, raster
    from tatbot_art.raster import add_stroke

    shape = (40, 60)
    for width_mm, y_mm in ((0.567, 2.0), (0.567, 2.05), (0.9, 2.0), (0.9, 2.05)):
        line = [{"points_mm": np.array([[0.5, y_mm], [5.5, y_mm]]), "closed": False, "kind": "middle"}]
        cov = coverage(line, shape, PX, width_mm)
        ref = np.zeros(shape, float)
        add_stroke(ref, np.array([[5.0, shape[0] - y_mm * PX], [55.0, shape[0] - y_mm * PX]]), width_mm * PX, 1.0)
        np.testing.assert_allclose(cov, ref, atol=1e-12)
        covered = raster(line, shape, PX, width_mm)
        np.testing.assert_array_equal(covered, ref > 0.5)
        assert float(cov[:, 30].sum()) == pytest.approx(width_mm * PX, abs=1e-6)
        assert int(covered[:, 30].sum()) <= math.ceil(width_mm * PX)


@pytest.mark.parametrize(("kind", "width_mm"), [
    ("bar", 1.3),
    ("bar", 1.8),
    ("bar", 2.4),
    ("petal", 1.4),
    ("petal", 2.0),
    ("petal", 2.6),
])
def test_solid_fill_mode_eliminates_bare_cores_with_min_length_and_bounded_spill(kind, width_mm):
    """Opt-in solid fill closes bare cores on 1.2-2.6 mm shapes, keeps strokes >= 1.0 mm, and bounds outside spill."""
    from scipy import ndimage as ndi
    from tatbot_art.offset import coverage

    mark, pitch = 0.567, 0.42
    region = _band(width_mm, length_mm=14.0) if kind == "bar" else _petal_mask(10.0, width_mm)
    default_paths, _ = generate(region, PX, Offset(pitch_mm=mark))
    solid_paths, info = generate(region, PX, Offset(pitch_mm=pitch, mark_mm=mark, solid=True))
    assert solid_paths and info["solid"] is True and info["mark_mm"] == pytest.approx(mark)
    assert all(p["closed"] and len(p["points_mm"]) > 2 or _line(p) >= 1.0 for p in solid_paths)

    d = ndi.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1] / PX
    cov_solid = coverage(solid_paths, region.shape, PX, mark)
    core = region & (d > 0.45)
    assert core.any()
    assert float((cov_solid[core] > 0.5).mean()) > (0.99 if kind == "petal" else 0.98)
    bare_core = core & (cov_solid <= 0.5)
    lbl, n = ndi.label(bare_core)
    max_bare_mm2 = max((float((lbl == i).sum()) / PX ** 2 for i in range(1, n + 1)), default=0.0)
    assert max_bare_mm2 < 0.08

    cov_default = coverage(default_paths, region.shape, PX, mark)
    spill_solid = float(((cov_solid >= 0.5) & ~region).sum()) / PX ** 2
    spill_default = float(((cov_default >= 0.5) & ~region).sum()) / PX ** 2
    assert spill_solid <= spill_default + 1.5
    assert info["outside_mm2"] <= max(2.0, spill_default + 1.5)


def test_offset_solid_fill_cli_and_pipeline_wire_through_without_dbv3(tmp_path, fitted_3rl):
    """--fill offset-solid separates without DBV3, uses overlap pitch, and stamps physical cartridge width_m."""
    out = tmp_path / "sep-solid"
    assert cli.main(["separate", str(_image(tmp_path)), "--inks", "golden_yellow,true_black", "--width-mm", "20",
                     "--style", "linocut", "--no-mixes", "--fill", "offset-solid", "--out", str(out)]) == 0
    report = json.loads((out / "separation.json").read_text())
    assert report["solid_fill"] == "offset-solid"
    assert [(lay["ink"], lay["fill"]) for lay in report["layers"]] == [
        ("golden_yellow", "solid:offset-solid"),
        ("true_black", "solid:offset-solid"),
    ]
    mark = mark_mm("lutin-3rl-bugpin")
    assert report["pitch_mm"]["true_black"] < mark
    art_files = list((out / "acq").glob("*/artwork.json"))
    assert len(art_files) == 2
    for art_file in art_files:
        art = json.loads(art_file.read_text())
        assert require_acquired_artwork(art)
        widths = {el["width_m"] for el in art["program"]["layers"][0]["elements"]}
        assert widths == {round(mark / 1000.0, 7)}
