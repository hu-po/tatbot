"""python/tatbot_lab read: a drawn cell measured from before and after frames of a real tile print, rendered as a
wrist camera would see it (about 3.8 px/mm, turned and tilted, the after frame from a pose a few pixels off), with
ink of known darkness, width and run-out drawn into the after frame."""
import json

import cv2
import numpy as np
import pytest
import stencil_tile
from tatbot_lab import patterns, tile
from tatbot_lab.read import frames, measure, read_cell
from tatbot_lab.read.diff import Diff

SKIN = np.array([185.0, 195.0, 225.0])     # BGR
PRINT = np.array([125.0, 55.0, 105.0])     # the violet transfer
INK = np.array([35.0, 30.0, 30.0])         # black ink
PPM = stencil_tile.PPM
CAMERA = (900, 700)


def _linear(c):
    v = np.asarray(c, float) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb(lin):
    v = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
    return v * 255.0


SKIN_LIN = _linear(SKIN).astype(np.float32)
PRINT_LIN = _linear(PRINT).astype(np.float32)
INK_LIN = _linear(INK).astype(np.float32)


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    img, record = stencil_tile.build("forearm18", 0)
    directory = tmp_path_factory.mktemp("print")
    (directory / "tile.json").write_text(json.dumps(record))
    (directory / "tracking.json").write_text(json.dumps({"pattern_id": "stencil-" + "ab" * 32,
                                                         "page_mm": record["tile_mm"], "clear_center_uv": [0, 0, 1, 1]}))
    (left, top), (tw, th) = record["tile_origin_in_stencil_mm"], record["tile_mm"]
    page_to_px = np.array([[PPM, 0, (left + tw / 2) * PPM], [0, -PPM, (top + th / 2) * PPM], [0, 0, 1]])
    colour = np.where((img == 0)[..., None], PRINT, SKIN)
    linear = np.where((img == 0)[..., None], PRINT_LIN, SKIN_LIN)
    return {"colour": colour, "linear": linear, "blurred": {}, "page_to_px": page_to_px,
            "t": frames.tile(directory), "print": tile.load(directory)}


def _camera(shift_px=(0.0, 0.0), px_per_mm=3.8) -> np.ndarray:
    """Page mm -> camera px: 3.8 px/mm (the wrist's) unless told, turned 8 degrees, a little perspective, the tile in
    the middle."""
    a, k = np.radians(8), px_per_mm
    h = np.array([[k * np.cos(a), -k * np.sin(a), CAMERA[0] / 2], [-k * np.sin(a), -k * np.cos(a), CAMERA[1] / 2],
                  [0.0004 * k / 3.8, 0.0002 * k / 3.8, 1.0]])
    return np.array([[1, 0, shift_px[0]], [0, 1, shift_px[1]], [0, 0, 1]]) @ h


def _blend_linear(sheet, coverage: np.ndarray) -> np.ndarray:
    """Mix `INK` into `sheet["linear"]` in linear light only over the inked bounding box."""
    out = sheet["linear"].copy()
    ys, xs = np.nonzero(coverage)
    if len(ys):
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        w = np.asarray(coverage[y0:y1, x0:x1], np.float32)[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - w) + INK_LIN * w
    return out


def _ink(sheet, strokes, *, width_mm, opacity, ends_at=None):
    """The print with ink along `strokes` (page mm), `opacity` of the way to black, stopping `ends_at` mm into the
    drawing when given (a dip run out). Returns linear-light float32 for `_view`."""
    mask = np.zeros(sheet["colour"].shape[:2], np.uint8)
    drawn = 0.0
    for s in strokes:
        length = float(np.linalg.norm(s[-1] - s[0]))
        if ends_at is not None and drawn >= ends_at:
            break
        end = s[-1] if ends_at is None or drawn + length <= ends_at else s[0] + (s[-1] - s[0]) * (ends_at - drawn) / length
        px = cv2.perspectiveTransform(np.array([[s[0], end]], float), sheet["page_to_px"])[0]
        cv2.line(mask, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[1]).astype(int)), 255,
                 max(1, round(width_mm * PPM)))
        drawn += length
    return _blend_linear(sheet, (mask > 0).astype(np.float32) * float(opacity))


def _view(sheet, colour, shift_px=(0.0, 0.0), px_per_mm=3.8) -> np.ndarray:
    sigma = 0.5 * PPM / px_per_mm
    if colour is sheet["colour"]:
        blurred = sheet["blurred"].get(px_per_mm)
        if blurred is None:
            blurred = cv2.GaussianBlur(sheet["linear"], (0, 0), sigma)   # the lens's blur is in light
            sheet["blurred"][px_per_mm] = blurred
    else:
        lin = colour if colour.dtype == np.float32 else _linear(colour).astype(np.float32)
        blurred = cv2.GaussianBlur(lin, (0, 0), sigma)
    m = sheet["page_to_px"] @ np.linalg.inv(_camera(shift_px, px_per_mm))
    out = cv2.warpPerspective(blurred, m, CAMERA, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return np.clip(_srgb(out), 0, 255).astype(np.uint8)


def _cell(sheet, technique, settings, dips_mm=(0.0,)):
    c = tile.cells(sheet["print"], 16.0)[2]
    strokes = [pts for pts, _ in patterns.place(technique, settings, c.box_mm)]
    return {"id": c.id, "trial": "t0001", "strokes_mm": [s.tolist() for s in strokes], "dips_mm": list(dips_mm)}, \
        strokes


def test_a_line_cell_reads_its_darkening_and_ink_width(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.6, opacity=0.8), shift_px=(2.5, -1.5))
    out = read_cell(cell, "line", settings, [(before, after)], sheet["t"])
    assert out["noise_dL"] < 2.0
    assert min(out["per_line"]) > 8 * out["noise_dL"]
    # ink width: an opaque line holding the same ink, 0.8 of 0.6 mm, the ink taking 98% of the skin's light
    assert np.median(out["ink_width_mm"]) == pytest.approx(0.6 * 0.8 * 0.98, abs=0.1)
    assert out["speckle"]["share"] < 0.02


def test_a_carry_cell_finds_where_the_dip_ran_out_and_what_outlasted_its_cycle(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "carry", settings, dips_mm=(0.0, 120.0))
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes[:10], width_mm=0.5, opacity=0.8, ends_at=78.0), shift_px=(-2.0, 1.0))
    out = read_cell(cell, "carry", settings, [(before, after)], sheet["t"])
    first, second = out["carry"]
    assert first["from_mm"] == 0 and not first["outlasted"]
    assert first["strong_mm"] == pytest.approx(78, abs=12)   # ink stops 78 mm in, 6.5 strokes of 12 mm
    assert second["from_mm"] == 120 and second["peak"] < 3 * out["noise_dL"]   # nothing inked after the second dip


def test_a_flooded_dip_reads_wide_at_its_first_strokes_start_and_a_clean_one_does_not(sheet):
    """Five 10 mm lines on one dip. Clean: every stroke the same from end to end, so the stroke after the dip
    starts as wide as the steady line and as the other strokes' starts. Flooded: its first 3 mm 1.4 mm wide where
    the line is 0.5, and three drops thrown ahead of where the pen came down."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    before = _view(sheet, sheet["colour"])
    lines = _ink(sheet, strokes, width_mm=0.5, opacity=0.8)
    clean = read_cell(cell, "line", settings, [(before, _view(sheet, lines, shift_px=(1.5, -1.0)))], sheet["t"])
    flood = clean["flood"]
    assert flood["window_mm"] == 3.0 and [d["from_mm"] for d in flood["dips"]] == [0.0]
    assert flood["steady_width_mm"] == pytest.approx(0.5 * 0.8 * 0.98, abs=0.1)
    assert flood["over_steady"] == pytest.approx(1.0, abs=0.15) and flood["over_other_starts"] == pytest.approx(1.0, abs=0.15)
    assert flood["ahead_speckle"] < 0.02

    first = strokes[0]
    along = (first[-1] - first[0]) / np.linalg.norm(first[-1] - first[0])
    blob = [np.array([first[0], first[0] + 3.0 * along])]
    drops = [np.array([first[0] - k * along, first[0] - (k + 0.3) * along]) for k in (1.0, 2.0, 3.0)]
    wet = {**sheet, "linear": _ink({**sheet, "linear": lines}, blob, width_mm=1.4, opacity=0.8)}
    flooded = _ink(wet, drops, width_mm=0.8, opacity=0.8)
    out = read_cell(cell, "line", settings, [(before, _view(sheet, flooded, shift_px=(1.5, -1.0)))], sheet["t"])
    flood = out["flood"]
    assert flood["over_steady"] > 2.0 and flood["over_other_starts"] > 2.0
    assert flood["dips"][0]["start_width_mm"] == pytest.approx(1.4 * 0.8 * 0.98, abs=0.25)
    assert flood["other_starts_width_mm"] == pytest.approx(clean["flood"]["other_starts_width_mm"], abs=0.05)
    assert flood["ahead_speckle"] > 0.1 > clean["flood"]["ahead_speckle"]
    # a stroke's own numbers leave its ends out, so the flood does not move the line's width much
    assert np.median(out["ink_width_mm"]) == pytest.approx(np.median(clean["ink_width_mm"]), abs=0.05)


def test_a_carry_cells_flood_reads_each_dips_first_stroke(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "carry", settings, dips_mm=(0.0, 60.0))
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.5, opacity=0.8), shift_px=(-2.0, 1.0))
    flood = read_cell(cell, "carry", settings, [(before, after)], sheet["t"])["flood"]
    assert [d["from_mm"] for d in flood["dips"]] == [0.0, 60.0]
    assert flood["over_other_starts"] == pytest.approx(1.0, abs=0.2)


def test_a_glint_in_one_view_of_three_is_dropped(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    inked = _ink(sheet, strokes, width_mm=0.6, opacity=0.8)
    views = []
    for k, shift in enumerate(((0.0, 0.0), (3.0, 2.0), (-2.0, 3.0))):
        after = _view(sheet, inked, shift)
        if k == 1:   # a wet-ink glint over the middle stroke in one view only
            centre = cv2.perspectiveTransform(np.array([[strokes[2].mean(axis=0)]], float), _camera(shift))[0, 0]
            cv2.circle(after, tuple(np.round(centre).astype(int)), 6, (255, 255, 255), -1)
        views.append((_view(sheet, sheet["colour"], shift), after))
    fused = read_cell(cell, "line", settings, views, sheet["t"])
    glinted = read_cell(cell, "line", settings, [views[1]], sheet["t"])
    clean = read_cell(cell, "line", settings, [views[0]], sheet["t"])
    assert fused["views"] == 3
    assert abs(fused["per_line"][2] - clean["per_line"][2]) < abs(glinted["per_line"][2] - clean["per_line"][2])


def test_the_overheads_coarse_frames_read_a_cells_mean_darkening(sheet):
    """The overhead at ~0.9 px/mm: a 10 mm square of strokes is nine pixels, enough for its mean change."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "solid", settings)
    before = _view(sheet, sheet["colour"], px_per_mm=0.9)
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.5, opacity=0.9), shift_px=(0.6, -0.4), px_per_mm=0.9)
    out = read_cell(cell, "solid", settings, [(before, after)], sheet["t"], instrument="overhead")
    assert out["dL_mean"] > 10 * out["noise_dL"]


def test_a_region_reads_markers_only_inside_it(sheet):
    """Two sheets of one print in view read every marker twice; --roi keeps one sheet's."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.6, opacity=0.8), shift_px=(1.0, 0.0))
    whole = read_cell(cell, "line", settings, [(before, after)], sheet["t"], roi=(0, 0, CAMERA[0], CAMERA[1]))
    assert min(whole["per_line"]) > 8 * whole["noise_dL"]
    with pytest.raises(ValueError, match="fewer than"):
        read_cell(cell, "line", settings, [(before, after)], sheet["t"], roi=(0, 0, 40, 40))


def _facing(x_m, z_m=1.0):
    """A page centred at (x_m, 0, z_m) in the overhead's colour optical frame, its face toward the camera."""
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [x_m, 0.0, z_m]
    return pose


def test_a_chosen_sheets_region_holds_its_markers_and_none_of_the_other_mounts(sheet):
    """Two mounts carrying one print in the overhead's view at ~0.9 px/mm: the chosen sheet's pose and the capture's
    intrinsics bound the markers `lab read` takes, so every one is that sheet's, whichever reads larger."""
    optics = {"fx": 900.0, "fy": 900.0, "ppx": 450.0, "ppy": 350.0, "width": CAMERA[0], "height": CAMERA[1],
              "distortion_coefficients": [0.0] * 5}
    k = np.array([[optics["fx"], 0, optics["ppx"]], [0, optics["fy"], optics["ppy"]], [0, 0, 1]])
    colour = cv2.GaussianBlur(sheet["colour"].astype(np.float32), (0, 0), 0.5 * PPM / 0.9)
    frame = np.full((CAMERA[1], CAMERA[0], 3), SKIN, np.float32)
    left, right = _facing(-0.12), _facing(0.10)
    for pose in (left, right):
        h = k @ np.column_stack([pose[:3, 0] * 1e-3, pose[:3, 1] * 1e-3, pose[:3, 3]])   # page mm -> px
        warped = cv2.warpPerspective(colour, sheet["page_to_px"] @ np.linalg.inv(h), CAMERA,
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(-1, -1, -1))
        frame = np.where(warped >= 0, warped, frame)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    for pose, side in ((left, -1), (right, 1)):
        found = frames.markers(frame, sheet["t"], "overhead",
                               roi=frames.sheet_roi(pose, sheet["print"].tile_mm, optics))
        assert len(found) >= 4
        assert all(set(np.sign(c[:, 0] - optics["ppx"])) == {side} for c in found.values())
    assert frames.sheet_roi(_facing(3.0), sheet["print"].tile_mm, optics) is None   # out of the frame


def test_a_view_that_cannot_place_the_cell_is_left_out_of_its_read(sheet):
    """A run's holds aim one at each cell: the hold over a cell across the sheet sees none of this one's markers
    (the xArm's -3.25 A/A pair, 2026-11-09). It is left out; the cell reads from the views that place it."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.6, opacity=0.8), shift_px=(2.5, -1.5))
    blank = np.full_like(before, 128)
    out = read_cell(cell, "line", settings, [(blank, blank), (before, after)], sheet["t"])
    alone = read_cell(cell, "line", settings, [(before, after)], sheet["t"])
    assert out["views"] == 1 and out["per_line"] == alone["per_line"]


def _dotted(sheet, strokes, where=(), *, width_mm=0.35, opacity=0.5, dot_mm=1.1):
    """The print with ink along every chord of `strokes` (page mm polylines) and a dark dot at each of the page
    points `where`."""
    line, dots = np.zeros(sheet["colour"].shape[:2], np.uint8), np.zeros(sheet["colour"].shape[:2], np.uint8)
    for s in strokes:
        px = cv2.perspectiveTransform(np.array([s], float), sheet["page_to_px"])[0]
        cv2.polylines(line, [np.round(px).astype(np.int32)], False, 255, max(1, round(width_mm * PPM)))
    if len(where):
        for px in cv2.perspectiveTransform(np.array([where], float), sheet["page_to_px"])[0]:
            cv2.circle(dots, tuple(np.round(px).astype(int)), max(1, round(dot_mm * PPM / 2)), 255, -1)
    return _blend_linear(sheet, np.maximum((line > 0).astype(np.float32) * float(opacity), (dots > 0).astype(np.float32) * 0.9))


def test_a_line_cells_starts_and_stops_are_read_apart(sheet):
    """The pen dwells where it comes down and where it lifts, each differently (the dose model): a dark dot at every
    start darkens the starts alone, one at every stop the stops alone."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 3.5}
    before = _view(sheet, sheet["colour"])

    def read(cell, colour):
        out = read_cell(cell, "line", settings, [(before, _view(sheet, colour, (2.0, -1.5)))], sheet["t"])
        return out["stroke_ends"]

    cell, strokes = _cell(sheet, "line", settings)
    even = read(cell, _dotted(sheet, strokes))
    assert even["turns"] is None and even["turns_over_middles"] is None and even["middles"] > 4.0
    started = read(cell, _dotted(sheet, strokes, [s[0] for s in strokes]))
    assert started["starts"] > even["starts"] + 8.0 and abs(started["stops"] - even["stops"]) < 1.0
    assert started["starts_over_middles"] > even["starts_over_middles"] + 0.8
    stopped = read(cell, _dotted(sheet, strokes, [s[-1] for s in strokes]))
    assert stopped["stops"] > even["stops"] + 8.0 and abs(stopped["starts"] - even["starts"]) < 1.0
    assert abs(stopped["middles"] - even["middles"]) < 1.0


def test_a_corners_cells_turns_are_read_apart(sheet):
    """A dark dot on every inner turn darkens the turns alone without moving starts or stops."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 3.5}
    before = _view(sheet, sheet["colour"])

    def read(cell, colour):
        out = read_cell(cell, "corners", settings, [(before, _view(sheet, colour, (2.0, -1.5)))], sheet["t"])
        return out, out["stroke_ends"]

    # the corners cell: an L, a zigzag and three strokes too short to have a middle; the turns are the L's and the
    # zigzag's inner vertices
    cell, strokes = _cell(sheet, "corners", settings)
    plain, plain_ends = read(cell, _dotted(sheet, strokes))
    turned, turned_ends = read(cell, _dotted(sheet, strokes, [p for s in strokes for p in s[1:-1]]))
    assert plain_ends["turns"] is not None and turned_ends["turns"] > plain_ends["turns"] + 8.0
    assert abs(turned_ends["starts"] - plain_ends["starts"]) < 1.0 and abs(turned_ends["stops"] - plain_ends["stops"]) < 1.0
    assert turned_ends["turns_over_middles"] > plain_ends["turns_over_middles"] + 0.8
    assert turned["ends_over_middles"] > plain["ends_over_middles"] + 0.2   # the lumped reading sees them too


def _shaded(sheet, strokes, opacities, *, width_mm, soften_mm=0.0, shift_mm=(0.0, 0.0)):
    """The print with each of `strokes` (page mm) inked at its own opacity, `shift_mm` off its plan, its edges
    blurred by a Gaussian of `soften_mm` when given (ink that spread in the skin)."""
    cover = np.zeros(sheet["colour"].shape[:2], np.float32)
    for s, opacity in zip(strokes, opacities, strict=True):
        mask = np.zeros_like(cover)
        px = cv2.perspectiveTransform(np.array([s + np.asarray(shift_mm)], float), sheet["page_to_px"])[0]
        cv2.line(mask, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[-1]).astype(int)), 1.0,
                 max(1, round(width_mm * PPM)))
        cover = np.maximum(cover, mask * opacity)
    if soften_mm:
        cover = cv2.GaussianBlur(cover, (0, 0), soften_mm * PPM)
    return _blend_linear(sheet, cover)


def test_a_lines_width_edge_and_placement_are_fitted_through_the_blur(sheet):
    """Lines 0.7 mm wide drawn 0.3 mm to the left of their plan: their width, their edge's blur and their offset from
    the plan, as tatbot_site's scorecard.lines models a line. Ink that spread in the skin has a softer edge."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "line", settings)
    along = (strokes[0][-1] - strokes[0][0]) / np.linalg.norm(strokes[0][-1] - strokes[0][0])
    left = np.array([-along[1], along[0]])
    before = _view(sheet, sheet["colour"])

    def read(soften_mm):
        inked = _shaded(sheet, strokes, [0.8] * len(strokes), width_mm=0.7, soften_mm=soften_mm, shift_mm=0.3 * left)
        return read_cell(cell, "line", settings, [(before, _view(sheet, inked, shift_px=(2.5, -1.5)))],
                         sheet["t"])["line"]

    sharp, soft = read(0.0), read(0.3)
    assert sharp["width_mm"] == pytest.approx(0.7, abs=0.1)
    assert sharp["placement_mm"] == pytest.approx(0.3 * left, abs=0.05)
    assert sharp["edge_mm"] < 0.2
    assert soft["edge_mm"] > sharp["edge_mm"] + 0.1
    blank = read_cell(cell, "line", settings, [(before, _view(sheet, sheet["colour"], shift_px=(2.5, -1.5)))],
                      sheet["t"])
    assert blank["line"] is None   # no ink: no line


def test_lines_a_millimetre_apart_are_fitted_with_their_neighbours(sheet):
    """A carry block's strokes 1 mm apart leave half a millimetre of skin between them: the block is fitted whole,
    so the width is a line's, not the block's."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    cell, strokes = _cell(sheet, "carry", settings)
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _shaded(sheet, strokes, [0.8] * len(strokes), width_mm=0.5), shift_px=(-2.0, 1.0))
    line = read_cell(cell, "carry", settings, [(before, after)], sheet["t"])["line"]
    assert line["width_mm"] == pytest.approx(0.5, abs=0.12)
    assert abs(line["offset_mm"]) < 0.05


def test_a_bands_strength_is_its_amplitude_in_darkening_whatever_its_period():
    """Darkening that swings by 3 L* across the strokes every 5, 3.4 or 2 mm reads 3 at its period: the band
    profile's running mean takes most of a long period, and that share is given back."""
    rows, cols = np.mgrid[0:120, 0:140].astype(float) / 10.0   # a 12 x 14 mm raster at 10 px/mm
    for period in (10.0 / 2, 10.0 / 3, 10.0 / 5):   # each a whole number of cycles in the 10 mm profile
        dl = 3.0 * np.sin(2 * np.pi * cols / period)
        ones = np.ones_like(dl, bool)
        d = Diff(dl=dl, da=0 * dl, db=0 * dl, c=0 * dl, valid=ones, light=ones, noise=0.5)
        quarters = measure.bands(d, rows, cols, 0.0, 13.95, 12.0, 10.0)
        assert all(q["periods_mm"][0] == pytest.approx(period, rel=0.05) for q in quarters)
        assert all(q["amplitude_dL"][0] == pytest.approx(3.0, rel=0.05) for q in quarters)


def test_a_solid_whose_strokes_swing_in_darkness_reads_bands_and_an_even_one_none(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0, "length_mm": 14.0}
    cell, strokes = _cell(sheet, "solid", settings)
    before = _view(sheet, sheet["colour"])
    across = np.arange(len(strokes)) * 0.4

    def middle(swing):
        inked = _shaded(sheet, strokes, 0.5 + swing * np.sin(2 * np.pi * across / 5.0), width_mm=0.4)
        quarters = read_cell(cell, "solid", settings, [(before, _view(sheet, inked, (1.0, -1.0)))], sheet["t"])["bands"]
        return [q for q in quarters if q["quarter"] in ([0.25, 0.5], [0.5, 0.75])]

    banded, even = middle(0.25), middle(0.0)
    assert all(q["periods_mm"][0] == pytest.approx(5.0, rel=0.05) for q in banded)
    assert min(q["amplitude_dL"][0] for q in banded) > 4 * max(q["amplitude_dL"][0] for q in even)


@pytest.mark.parametrize("last", [-0.2, 0.2])
def test_carry_with_negative_darkening_is_never_strong_or_outlasted(last):
    """An uninked carry cell with negative noise has peak <= 0; it must report 0 strong mm, not outlasted."""
    levels = [-1.0] * 13 + [last]
    lengths = [12.0] * 14
    [cycle] = measure.carry_cycles(levels, lengths, noise=1.0, dips_mm=[0.0])
    assert cycle["strong_lines"] == 0 and cycle["strong_mm"] == 0.0 and not cycle["outlasted"]


@pytest.mark.parametrize(("tail", "strong_mm", "visible_mm"), [([0.0] * 13, 24.0, 23.0), ([-1.0] * 12 + [0.2], 23.0, 22.0)])
def test_a_dip_that_only_inks_the_first_line_still_has_a_strong_reading(tail, strong_mm, visible_mm):
    [cycle] = measure.carry_cycles([20.0] + tail, [12.0] * 14, noise=1.0, dips_mm=[0.0])
    assert cycle["peak"] <= 0 and cycle["strong_lines"] == 1
    assert cycle["strong_mm"] == strong_mm and cycle["visible_mm"] == visible_mm and not cycle["outlasted"]


def test_a_single_line_cell_measures_along_and_past_end(sheet):
    """A single rotated stroke (lo_v == hi_v) must still measure along and past_end across its line band."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0, "lines": 1, "angle_deg": 37.0}
    cell, strokes = _cell(sheet, "line", settings)
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.6, opacity=0.8), shift_px=(1.5, -1.0))
    out = read_cell(cell, "line", settings, [(before, after)], sheet["t"])
    assert all(v is not None for v in out["along"]["tenths"])
    assert out["along"]["first_over_last"] is not None
    assert out["past_end"] is not None


def test_a_view_that_sees_near_markers_but_not_the_cell_is_left_out(sheet):
    """A hold aimed elsewhere may see markers within 52 mm of a cell while the cell itself is off-frame or fails ECC."""
    settings = {"trim_mm": -2.0, "speed_mm_s": 4.0}
    c = tile.cells(sheet["print"], 16.0)[0]   # top-left cell: bottom-row markers are 44 and 49 mm away (< 52 mm)
    strokes = [pts for pts, _ in patterns.place("line", settings, c.box_mm)]
    cell = {"id": c.id, "trial": "t0001", "strokes_mm": [s.tolist() for s in strokes], "dips_mm": [0.0]}
    before = _view(sheet, sheet["colour"])
    after = _view(sheet, _ink(sheet, strokes, width_mm=0.6, opacity=0.8), shift_px=(2.0, -1.0))
    # shift up so the cell's whole raster is above y=0 while both bottom-row markers stay in view
    centre_px = cv2.perspectiveTransform(np.array([[np.vstack(strokes).mean(axis=0)]], float), _camera())[0, 0]
    off_shift = (0.0, -centre_px[1] - 90.0)
    off_before = _view(sheet, sheet["colour"], shift_px=off_shift)
    off_after = _view(sheet, sheet["colour"], shift_px=off_shift)
    # a view whose before sees the markers but whose after is unalignable (ECC fails to converge)
    bad_after = np.full_like(before, 128)
    out = read_cell(cell, "line", settings, [(off_before, off_after), (before, bad_after), (before, after)], sheet["t"])
    alone = read_cell(cell, "line", settings, [(before, after)], sheet["t"])
    assert out["views"] == 1 and out["per_line"] == alone["per_line"]
    with pytest.raises(ValueError, match="no view"):
        read_cell(cell, "line", settings, [], sheet["t"])


def test_alignment_requires_unchanged_skin_and_propagates_other_opencv_errors(sheet, monkeypatch):
    _, strokes = _cell(sheet, "line", {"trim_mm": -2.0, "speed_mm_s": 4.0})
    before = _view(sheet, sheet["colour"])
    frame = frames.frame_for(strokes)
    pts = np.vstack(strokes)
    box = (*pts.min(axis=0), *pts.max(axis=0))
    args = (before, before, sheet["t"], frame, pts.mean(axis=0))
    with pytest.raises(frames.UnplacedError, match="no unchanged pixels"):
        frames.pair(*args, [box, (-300., -300., 300., 300.)])

    def invalid_call(*args):
        cv2.cvtColor(np.zeros((2, 2), np.uint8), cv2.COLOR_BGR2GRAY)

    monkeypatch.setattr(cv2, "findTransformECC", invalid_call)
    with pytest.raises(cv2.error):
        frames.pair(*args, [box])


def test_a_wave_reads_how_much_of_its_line_broke(sheet):
    settings = {"trim_mm": -2.0, "speed_mm_s": 3.5}
    before = _view(sheet, sheet["colour"])
    cell, strokes = _cell(sheet, "wave", settings)
    whole = read_cell(cell, "wave", settings, [(before, _view(sheet, _dotted(sheet, strokes), (2.0, -1.5)))],
                      sheet["t"])
    # the cell sits over a marker: ink on its dark squares cannot be seen, so those stations are not judged
    assert whole["gaps"]["share"] < 0.05 and whole["gaps"]["median_dL"] > 4.0 and whole["dL_mean"] > 4.0
    assert 0.5 < whole["gaps"]["judged"] < 1.0
    broken = [strokes[0][:len(strokes[0]) // 3], strokes[0][len(strokes[0]) // 2:], *strokes[1:]]   # the top line torn
    torn = read_cell(cell, "wave", settings, [(before, _view(sheet, _dotted(sheet, broken), (2.0, -1.5)))],
                     sheet["t"])
    assert torn["gaps"]["share"] > whole["gaps"]["share"] + 0.03 and 0.75 <= torn["gaps"]["longest_mm"] <= 3.0
    blank = read_cell(cell, "wave", settings, [(before, _view(sheet, sheet["colour"], (2.0, -1.5)))], sheet["t"])
    assert blank["gaps"]["share"] is None


def test_a_wave_drawn_off_its_plan_is_read_where_it_lies(sheet):
    """Strokes drawn 0.75 mm off their plan are whole lines, not broken ones: the reader finds where they lie."""
    settings = {"trim_mm": 0.0, "speed_mm_s": 3.5}
    before = _view(sheet, sheet["colour"])
    cell, strokes = _cell(sheet, "wave", settings)
    off = np.array([0.75, -0.5])
    moved = read_cell(cell, "wave", settings,
                      [(before, _view(sheet, _dotted(sheet, [s + off for s in strokes]), (2.0, -1.5)))], sheet["t"])
    assert np.allclose(moved["placement_mm"], off, atol=0.26)
    assert moved["gaps"]["share"] < 0.05 and moved["dL_mean"] > 4.0
    blank = read_cell(cell, "wave", settings, [(before, _view(sheet, sheet["colour"], (2.0, -1.5)))], sheet["t"])
    assert blank["placement_mm"] == [0.0, 0.0]


def test_light_skin_parts_print_from_skin_at_any_exposure():
    """Unprinted skin is what stands lighter than the print in this raster, not what clears a fixed L*: a dim
    exposure of pale silicone (skin at L* 50, print at 30) still has its skin, and a raster with no print is all
    skin."""
    from tatbot_lab.read.diff import light_skin

    rng = np.random.default_rng(0)
    l_before = 50.0 + rng.normal(0, 1.0, (60, 60))
    l_before[:, :20] = 30.0 + rng.normal(0, 1.0, (60, 20))
    valid = np.ones((60, 60), bool)
    light = light_skin(l_before, valid)
    assert light[:, 20:].mean() > 0.99 and light[:, :20].mean() < 0.01
    assert light_skin(50.0 + rng.normal(0, 1.0, (60, 60)), valid).all()
