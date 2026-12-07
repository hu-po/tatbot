#!/usr/bin/env python3
"""The fiducial-tile skin stencil: a sheet of AprilTag markers with rulers on the left and bottom.

Seven layouts (LAYOUTS), three grids of 16h5 markers, two grids of 36h11 and two packed sheets of it:
  forearm   3 x 4 markers of 2 mm cells (12 mm) at a 16.5 mm pitch, centred in a 45 x 63 mm tile; its twelve
            codes come from FOREARM_CODES, sixteen 16h5 codes at least 6 bits apart under every turn
  forearm18 2 x 3 markers of 3 mm cells (18 mm) at a 22 mm pitch, 40 x 62 mm: two columns near the forearm's
            crest, cells the overhead D555 reads at ~3 px from 0.62 m (the forearm tile's are ~2 px), and codes
            FOREARM18_CODES, none of the forearm tile's, so a transfer of each on one arm cannot be mistaken
  forearm-36h11  4 x 5 markers of 36h11 in 1.5 mm cells (12 mm, the wrist cameras') at a 14.6 mm pitch, 2.6 mm
            apart, filling a 56 x 71 mm tile, the forearm tile a quarter wider and a little longer: the wrist reads
            them even with the far flank's column lost (the fiducial study's forearm model, 2026-11-17). A 20 mm
            anchor (the overhead's) sits 3 mm past each end, centred on the forearm's crest, where a design drawn on
            the tile never covers it: the page is 56 x 117 mm, which an 83 x 127 mm half-skin holds, and its clear
            area the tile
  mini-36h11  the forearm-36h11 grid cut to 3 x 3 (42 x 42 mm) with the same 20 mm end anchors, a page of 42 x 88 mm
            for a small design: a 15 mm heart on the centre marker leaves the ring of eight round it clean
  silicone  5 x 7 markers of 3 mm cells (18 mm) at a 23.25 mm pitch, 111 x 157.5 mm, inside the 128 x 172 mm a
            silicone skin takes; each corner's 2 x 2 markers are one 40 mm anchor the overhead D555 can decode
            (6.7 mm cells, ~6 px at 1280 x 720 colour), so the sheet is found and named without the wrist
  silicone-ring  the same 111 x 157.5 mm tile packed with 48 markers of 36h11, whose 587 codes do not cap a sheet at
            16h5's 30: a ring of twenty 20 mm markers round the edge (2.5 mm cells, which the overhead reads) and
            4 x 7 of 14 mm inside it (1.75 mm cells, the wrist cameras')
  wrist-band  a 37 x 190 mm strip of 36h11 laid along a curve: a column of eleven 14 mm markers (the wrist
            cameras') beside one of eight 20 mm anchors (the overhead's), each column spread end to end, codes
            down the small column and then the large; the fiducial study's W2 band, printed 2026-11-16
A 36h11 layout's codes start at its first_code, past every tag the rig itself wears, and each seed takes the next
block of them (block_codes), so two seeds' sheets share no code.
Every code on a sheet is distinct, so one decoded marker names its place. The seed picks the codes and their
order. Marker black is printed SHRINK_MM smaller per edge; a skin transfer bleeds it back (2026-10-17 forearm
test). A small label under the bottom ruler gives the layout, seed and sizes.

`generate(layout, seed, output)` writes `<layout>-seed<seed>.json` (every marker's id, role, grid place and
corners in mm: origin the tile's top-left, x right, y down, corners TL/TR/BR/BL of the upright marker, as
OpenCV and the AprilTag C library both report them) and `<layout>-seed<seed>-<dpi>dpi.png` for the stencil
printer app (it mis-scales PDFs). `artwork(layout, seed, output)` writes the print as a stencil reference
(`tatbot vision stencil generate --design fiducial-tile`): stencil.png (the tile, the print's page),
tile.json (the layout), settings.json and tracking.json, with the printable PNG in print/. Needs numpy,
OpenCV (with aruco) and Pillow.

    python3 stencil_tile.py --layout forearm --seed 0 --output DIR
"""

import argparse
import json
import os
import sys
from pathlib import Path

FAMILY = "apriltag_16h5"      # the grid layouts'; a layout that names its own "family" prints that one
# family -> (the marker's cells a side, border included; its code count; its generator version, one of
# stencil_reference.TILE_GENERATORS)
FAMILIES = {"apriltag_16h5": (6, 30, "tile-16h5-1"), "apriltag_36h11": (8, 587, "tile-36h11-1")}
ARTWORK_PPM = 20              # stencil.png's px per mm
CODES = 30                    # 16h5's code count
# The largest set of 16h5 codes at least 6 bits apart under every relative turn (no set of 4+ reaches 7); the
# whole family is 5 apart. scripts/tests/test_stencil_tile.py checks the distance.
FOREARM_CODES = (0, 2, 4, 7, 8, 11, 12, 14, 15, 20, 21, 22, 23, 26, 27, 28)
# six 16h5 codes 6 bits apart under every turn and 5 from every code of the forearm tile's seed-0 print
FOREARM18_CODES = (1, 3, 6, 9, 16, 17)
SHRINK_MM = 0.4               # marker black printed this much smaller per edge
PPM = 40                      # internal render px per mm; downsampled to the print dpi at the end
DPI = 300
PILLOW_REQUIREMENT = "Pillow==13.0.0"   # the CLI's managed environment for generating
MARGIN_MM = 1.0               # clear edge above and right of the tile
RULER_MM = 5.0                # ruler band width
TICK_MM = 0.5                 # tick line width
LABEL_MM = 2.2                # label cap height
# Each layout's geometry is config/stencil-tiles.json's, which Inkmap reads too; its code pool, where it has one, is
# here. Each layout sets `gap_mm` (clear skin between the tile and the rulers): at the overhead's 0.86 px/mm a 2 mm
# gap joins the edge markers to the ruler (the silicone sheet's three ruler-side anchors read in no synthetic view),
# while at the wrist's ~4 px/mm it does not.
_TILES = json.loads((Path(__file__).resolve().parents[2] / "config/stencil-tiles.json").read_text())["tiles"]
LAYOUTS = {name: {**spec, "codes": {"forearm": FOREARM_CODES, "forearm18": FOREARM18_CODES}.get(name)}
           for name, spec in _TILES.items()}
# The rig's own tags (config/fiducials.json: the end-effector cubes, the palette, the rinse cup) are 36h11 codes
# under 100; a 36h11 layout's first_code is 100 or past it, and block_codes refuses a sheet that would print one of
# the rig's all the same.
# The packed 36h11 sheet, here and not in config/stencil-tiles.json: it has no grid for that file's readers.
# edge and inner: the markers' side, then how many along the top (and bottom) and between them down each side;
# how many columns and rows inside. clear_mm: between the ring and the inner markers.
LAYOUTS["silicone-ring"] = {"name": "Silicone ring", "for": "silicone", "family": "apriltag_36h11", "first_code": 100,
                            "tile_mm": [111.0, 157.5], "edge_mm": 20.0, "edge": [5, 5], "inner_mm": 14.0,
                            "inner": [4, 7], "clear_mm": 3.0, "gap_mm": 4.0, "anchor_mm": 20.0, "codes": None}
# The wrist band: its columns left to right, each (marker side, count, role), and the gap between them.
LAYOUTS["wrist-band"] = {"name": "Wrist band", "for": "silicone", "family": "apriltag_36h11", "first_code": 200,
                         "tile_mm": [37.0, 190.0], "columns": [[14.0, 11, "marker"], [20.0, 8, "anchor"]],
                         "column_gap_mm": 3.0, "gap_mm": 4.0, "anchor_mm": 20.0, "codes": None}
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "Arial.ttf")


def places(spec):
    """(role, row, col, x_mm, y_mm, side_mm) of every marker in the tile's grid frame, row-major. An anchor takes a
    corner's 2 x 2 grid places and sits flush with the tile's outer corner; with end_anchor_gap_mm, one sits that far
    past each end of the tile instead, centred across it (rows -1 and `rows`), where no design drawn on the tile
    reaches it."""
    cols, rows, pitch = spec["cols"], spec["rows"], spec["pitch_mm"]
    side = FAMILIES[spec.get("family", FAMILY)][0] * spec["cell_mm"]
    anchor, beyond = spec["anchor_mm"], spec.get("end_anchor_gap_mm")
    out = []
    corners = {(0, 0), (0, cols - 2), (rows - 2, 0), (rows - 2, cols - 2)} if anchor and not beyond else set()
    covered = {(r + dr, c + dc) for r, c in corners for dr in (0, 1) for dc in (0, 1)}
    for r in range(rows):
        for c in range(cols):
            if (r, c) in corners:
                x = c * pitch + (pitch + side - anchor if c else 0)
                y = r * pitch + (pitch + side - anchor if r else 0)
                out.append(("anchor", r, c, x, y, anchor))
            elif (r, c) not in covered:
                out.append(("marker", r, c, c * pitch, r * pitch, side))
    if beyond:
        grid_w, grid_h = (cols - 1) * pitch + side, (rows - 1) * pitch + side
        x, edge = (grid_w - anchor) / 2, (spec["tile_mm"][1] - grid_h) / 2
        out = [("anchor", -1, 0, x, -edge - beyond - anchor, anchor), *out,
               ("anchor", rows, 0, x, grid_h + edge + beyond, anchor)]
    return out


def _spread(count, side, lo, hi):
    """`count` markers of `side` from lo to hi, the first and last flush with the ends, the gaps equal."""
    step = (hi - lo - count * side) / (count - 1)
    if step < 2.0:
        raise ValueError(f"{count} markers of {side:g} mm leave {step:.2f} mm between them: under 2 mm joins them")
    return [lo + k * (side + step) for k in range(count)]


def ring_places(spec):
    """(role, row, col, x_mm, y_mm, side_mm) of the packed sheet's markers in the tile's frame, in place order
    (down the sheet by each marker's middle, then left to right): the ring's are anchors, the overhead's."""
    (tw, th), edge, inner, clear = spec["tile_mm"], spec["edge_mm"], spec["inner_mm"], spec["clear_mm"]
    (n_top, n_side), (cols, rows) = spec["edge"], spec["inner"]
    spots = [("anchor", x, y, edge) for y in (0, th - edge) for x in _spread(n_top, edge, 0, tw)]
    spots += [("anchor", x, y, edge) for x in (0, tw - edge) for y in _spread(n_side + 2, edge, 0, th)[1:-1]]
    spots += [("marker", x, y, inner) for y in _spread(rows, inner, edge + clear, th - edge - clear)
              for x in _spread(cols, inner, edge + clear, tw - edge - clear)]
    spots.sort(key=lambda s: (round(s[2] + s[3] / 2), s[1]))
    out, row, last = [], -1, None
    for role, x, y, side in spots:
        middle = round(y + side / 2)
        if middle != last:
            row, col, last = row + 1, 0, middle
        out.append((role, row, col, x, y, side))
        col += 1
    return out


def band_places(spec):
    """(role, row, col, x_mm, y_mm, side_mm) of the band's markers in the tile's frame, down each column in turn."""
    th, out, x = spec["tile_mm"][1], [], 0.0
    for col, (side, count, role) in enumerate(spec["columns"]):
        out += [(role, row, col, x, y, side) for row, y in enumerate(_spread(count, side, 0.0, th))]
        x += side + spec["column_gap_mm"]
    return out


def _fiducial_inventory():
    """The inventory a caller states, else the deployment's, else the example a public checkout carries: the order
    scripts/vision/fiducials/config.py resolves it in."""
    config = Path(__file__).resolve().parents[2] / "config"
    stated, private = os.environ.get("TATBOT_FIDUCIAL_CONFIG"), config / "fiducials.json"
    return json.loads((Path(stated) if stated else private if private.is_file()
                       else config / "examples" / "fiducials.json").read_text())


def _clear_of_the_rig(family, codes):
    inventory = _fiducial_inventory()
    worn = {int(i): name for name, target in inventory["targets"].items()
            if target.get("family", inventory["family"]) == family for i in target["ids"]}
    if clash := sorted(set(codes) & set(worn)):
        raise ValueError(f"code {clash[0]} is the rig's own ({worn[clash[0]]}): a stencil may not print it")
    return codes


def layout_places(spec):
    """The layout's markers, (role, row, col, x_mm, y_mm, side_mm) each: a band's columns, a packed sheet's ring and
    inside, or a grid's places."""
    if "columns" in spec:
        return band_places(spec)
    if "edge" in spec:
        return ring_places(spec)
    return places(spec)


def sheets(layout):
    """How many seeds give a 36h11 layout sheets that share no code; None for a 16h5 layout, whose seed shuffles."""
    if "first_code" not in (spec := LAYOUTS[layout]):
        return None
    return (FAMILIES[spec["family"]][1] - spec["first_code"]) // len(layout_places(spec))


def block_codes(layout, seed, count):
    """A 36h11 sheet's codes in place order: the seed's block of `count` consecutive codes from the layout's
    first_code (seed 0 the first), so sheets of different seeds share none; never one the rig itself wears."""
    spec = LAYOUTS[layout]
    family, first = spec["family"], spec["first_code"]
    room = (FAMILIES[family][1] - first) // count
    if not 0 <= seed < room:
        raise ValueError(f"seed {seed}: {family.removeprefix('apriltag_')} has room for {room} sheets of {count} codes "
                         f"from {first}")
    return _clear_of_the_rig(family, [first + seed * count + k for k in range(count)])


def choose_codes(layout, seed, count, anchors):
    """The sheet's codes in place order: a 36h11 layout's seed's block (block_codes), else from the layout's own
    well-separated set (LAYOUTS codes), else anchors first from FOREARM_CODES, then the grid."""
    import numpy as np
    rng = np.random.default_rng(seed)
    if "first_code" in LAYOUTS[layout]:
        return block_codes(layout, seed, count)
    if pool := LAYOUTS[layout].get("codes"):
        return [int(i) for i in rng.choice(pool, count, replace=False)]
    anchor_ids = [int(i) for i in rng.choice(FOREARM_CODES, anchors, replace=False)]
    rest = [i for i in range(CODES) if i not in anchor_ids]
    return anchor_ids + [int(i) for i in rng.choice(rest, count - anchors, replace=False)]


def _layout_plan(layout, seed, spec, cells, page):
    """(marks, origin_mm, cell_mm, pitch_mm, code_of) for one layout and seed."""
    marks = layout_places(spec)
    if "columns" in spec or "edge" in spec:
        marker_mm = min(side for side, *_ in spec["columns"]) if "columns" in spec else spec["inner_mm"]
        codes = block_codes(layout, seed, len(marks))
        return marks, (0.0, 0.0), marker_mm / cells, None, dict(enumerate(codes))

    tw, th = page
    cell, pitch = spec["cell_mm"], spec["pitch_mm"]
    grid_w = (spec["cols"] - 1) * pitch + cells * cell
    grid_h = (spec["rows"] - 1) * pitch + cells * cell
    origin = ((tw - grid_w) / 2, (th - grid_h) / 2)
    n_anchor = sum(role == "anchor" for role, *_ in marks)
    codes = choose_codes(layout, seed, len(marks), n_anchor)
    # anchors take the first codes; the grid's follow in place order
    order = sorted(range(len(marks)), key=lambda k: marks[k][0] != "anchor")
    return marks, origin, cell, pitch, dict(zip(order, codes, strict=True))


def _render_markers(img, marks, code_of, origin, tile_origin, named, cells):
    """Stamp every marker onto `img`, preshrink black by SHRINK_MM, and return the dilated image and marker records."""
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, f"DICT_APRILTAG_{named}"))
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker   # OpenCV < 4.7: drawMarker
    ox, oy = origin
    left, top = tile_origin
    markers = []
    for k, (role, r, c, x, y, side) in enumerate(marks):
        x, y = ox + x, oy + y
        px = round(side * PPM)
        tag = cv2.resize(draw_marker(dictionary, code_of[k], cells), (px, px), interpolation=cv2.INTER_NEAREST)
        col, row = round((left + x) * PPM), round((top + y) * PPM)
        img[row:row + px, col:col + px] = tag
        markers.append({"id": code_of[k], "role": role, "row": r, "col": c, "side_mm": side,
                        "corners_mm": [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]})
    r_px = max(1, round(SHRINK_MM * PPM))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    return cv2.dilate(img, kernel), markers


def _draw_rulers(img, left, top, tw, th, gap):
    """Draw the left and bottom mm rulers onto `img` (ticks every 5 mm, longer at 10, longest at 50)."""
    import numpy as np

    def bar(x0, y0, x1, y1):
        img[round(y0 * PPM):round(y1 * PPM), round(x0 * PPM):round(x1 * PPM)] = 0

    def tick(v):
        return RULER_MM if v % 50 == 0 else RULER_MM * (0.75 if v % 10 == 0 else 0.4)

    t, by = TICK_MM / 2, top + th + gap
    bar(RULER_MM - t, top, RULER_MM + t, top + th + t)
    bar(left - t, by - t, left + tw, by + t)
    for v in np.arange(0, th + 1e-6, 5.0):
        bar(RULER_MM - tick(v), top + v - t, RULER_MM, top + v + t)
    for v in np.arange(0, tw + 1e-6, 5.0):
        bar(left + v - t, by, left + v + t, by + tick(v))


def build(layout, seed):
    """The sheet at PPM px/mm (uint8, 0 = ink) and its layout record."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    spec = LAYOUTS[layout]
    family = spec.get("family", FAMILY)
    cells = FAMILIES[family][0]
    tw, th = page_mm(spec)
    marks, origin, cell, pitch, code_of = _layout_plan(layout, seed, spec, cells, (tw, th))
    named = family.removeprefix("apriltag_")
    gap = spec["gap_mm"]
    left, top = RULER_MM + gap, MARGIN_MM
    width = left + tw + MARGIN_MM
    font = _font(round(LABEL_MM * 1.35 * PPM), ImageFont)
    label_top = top + th + gap + RULER_MM + 1.0
    height, lines = _label(font, f"{layout}  seed {seed}", f"apriltag {named}", f"cell {cell:g} mm", spec["tile_mm"],
                           width, label_top)
    img = np.full((round(height * PPM), round(width * PPM)), 255, np.uint8)
    img, markers = _render_markers(img, marks, code_of, origin, (left, top), named, cells)
    _draw_rulers(img, left, top, tw, th, gap)
    pil = Image.fromarray(img)
    canvas = ImageDraw.Draw(pil)
    for i, line in enumerate(lines):
        canvas.text((round(left * PPM), round((label_top + i * LABEL_MM * 1.45) * PPM)), line, fill=0, font=font)
    record = {"layout": layout, "seed": seed, "family": family, "cell_mm": cell, "pitch_mm": pitch,
              "marker_mm": cells * cell, "anchor_mm": spec["anchor_mm"], "black_preshrink_mm": SHRINK_MM,
              "tile_mm": [tw, th], **_clear(spec), "stencil_mm": [round(width, 2), round(height, 2)],
              "tile_origin_in_stencil_mm": [left, top],
              "rulers": "left (down from the tile top) and bottom (right from the tile left); a tick every 5 mm, "
                        "longer at 10, longest at 50",
              "markers": markers}
    return np.array(pil), record


def page_mm(spec):
    """The page a layout's print is tracked on: its tile, grown at both ends to hold anchors past them."""
    tw, th = spec["tile_mm"]
    return [tw, th + 2 * (spec["anchor_mm"] + spec["end_anchor_gap_mm"] if "end_anchor_gap_mm" in spec else 0.0)]


def _clear(spec):
    """The record's clear_mm where a design's area is not the whole page: the tile, centred on it."""
    return {"clear_mm": list(spec["tile_mm"])} if page_mm(spec) != list(spec["tile_mm"]) else {}


def _label(font, name, family, cell, tile_mm, width, above_mm):
    """The sheet's height and its label's lines: one under a tile over 150 mm tall (a silicone sheet's; the wrist
    band's runs past its edge, kept so its print keeps its pattern id), else the fewest of three, four or five whose
    every line fits under the tile."""
    tw, th = tile_mm
    for n_lines in (1,) if th > 150 else (3, 4, 5):
        height = above_mm + LABEL_MM * 1.45 * n_lines
        size, tile = f"stencil {width:.0f} x {height:.0f} mm", f"tile {tw:g} x {th:g} mm"
        lines = {1: [f"{name}  {family}  {cell}  {size}"], 3: [f"{name}  {family}", f"{cell}  {tile}", size],
                 4: [name, f"{family}  {cell}", tile, size], 5: [name, family, cell, tile, size]}[n_lines]
        if max(font.getlength(line) for line in lines) <= (tw + MARGIN_MM) * PPM:
            break
    return height, lines


def _font(px, image_font):
    for name in FONTS:
        try:
            return image_font.truetype(name, px)
        except OSError:
            pass
    return image_font.load_default()


def to_dpi(img, dpi):
    import cv2
    import numpy as np
    scale = dpi / 25.4 / PPM
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.where(out < 128, 0, 255).astype(np.uint8)


def generate(layout, seed, output, dpi=DPI):
    """Write the layout JSON and the print PNG; return their paths and the layout record."""
    from PIL import Image
    output = Path(output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    img, record = build(layout, seed)
    base = output / f"{layout}-seed{seed}"
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(record, indent=1) + "\n")
    png_path = output / f"{layout}-seed{seed}-{dpi}dpi.png"
    Image.fromarray(to_dpi(img, dpi)).convert("1").save(png_path, dpi=(dpi, dpi))
    return {"layout": str(json_path), "png": str(png_path), "record": record}


def artwork(layout, seed, output, dpi=DPI):
    """The print as a stencil reference in `output`, its printable PNG in output/print/; the tracking manifest."""
    import cv2
    import stencil_reference
    from PIL import Image
    from tatbot_digest import sha256_file

    output = Path(output).expanduser()
    (output / "print").mkdir(parents=True, exist_ok=True)
    img, record = build(layout, seed)
    (left, top), (tw, th) = record["tile_origin_in_stencil_mm"], record["tile_mm"]
    page = img[round(top * PPM):round((top + th) * PPM), round(left * PPM):round((left + tw) * PPM)]
    page = cv2.resize(page, (round(tw * ARTWORK_PPM), round(th * ARTWORK_PPM)), interpolation=cv2.INTER_AREA)
    Image.fromarray(page).save(output / "stencil.png")
    (output / stencil_reference.TILE_FILE).write_text(json.dumps(record, indent=1) + "\n")
    printable = output / "print" / f"{layout}-seed{seed}-{dpi}dpi.png"
    Image.fromarray(to_dpi(img, dpi)).convert("1").save(printable, dpi=(dpi, dpi))

    settings = {"generator_version": FAMILIES[record["family"]][2], "layout": layout, "seed": seed, "family": record["family"],
                "width_mm": tw, "height_mm": th, "margin_mm": 0.0, "frame_mm": 0.0, **_clear(LAYOUTS[layout]),
                "pixels": [page.shape[1], page.shape[0]], "stencil_mm": record["stencil_mm"],
                "files": {name: sha256_file(output / name) for name in ("stencil.png", stencil_reference.TILE_FILE)},
                "print": str(printable.relative_to(output))}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return stencil_reference.export(output / "settings.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--output", required=True, help="output folder, outside the repo")
    args = parser.parse_args(argv)
    out = generate(args.layout, args.seed, args.output, args.dpi)
    print(json.dumps({k: out[k] for k in ("layout", "png")} | {"stencil_mm": out["record"]["stencil_mm"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
