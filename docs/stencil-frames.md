---
summary: "The skin stencil, a fiducial tile of AprilTag markers: its layouts, printing, and how the wrist and overhead read it"
tags: [vision, stencil, reference]
updated: 2026-11-23
audience: [dev, artist]
---

# Stencils

The stencil transferred onto skin is a **fiducial tile**: a sheet of AprilTag
markers (16h5 grids, a 36h11 grid, or a packed sheet of 36h11) with millimetre rulers on the left and bottom and a small label
([`scripts/lib/stencil_tile.py`](../scripts/lib/stencil_tile.py)). Every code
on a sheet is distinct, so one decoded marker names its place on the print and
no fit can land a repeat away. The whole tile is the page and all of it is
clear: the design is drawn over the markers. The `forearm-36h11` and `mini-36h11` layouts also
print an anchor past each end of their tile: their page is the tile and the
anchors, and their clear area, where the compile keeps a design, is the tile.

## Layouts

The marker IDs in the table are for seed 0.

| `--preset` | Tile | Markers | Notes |
|---|---|---|---|
| `forearm` (default) | 45 × 63 mm (sheet 53 × 82) | 3 × 4 of 2 mm cells (12 mm) at 16.5 mm | codes at least 6 bits apart under every turn |
| `forearm18` | 40 × 62 mm | 2 × 3 of 3 mm cells (18 mm) at 22 mm | two columns near a forearm's crest; codes none of the `forearm` tile's |
| `forearm-36h11` | 56 × 71 mm (page 56 × 117, sheet 66 × 141) | 4 × 5 of 36h11 in 1.5 mm cells (12 mm) at 14.6 mm, 2.6 mm apart; a 20 mm anchor 3 mm past each end, centred; codes 300–321 | the `forearm` tile a quarter wider and a little longer; the anchors lie on the forearm's crest outside the design for the overhead; the page fits an 83 × 127 mm practice half-skin; needs the stack's OpenCV 5 |
| `mini-36h11` | 42 × 42 mm (page 42 × 88, sheet 52 × 112) | 3 × 3 of 36h11 in 1.5 mm cells (12 mm) at 14.6 mm, 2.6 mm apart; a 20 mm anchor 3 mm past each end, centred; codes 400–410 | the `forearm-36h11` grid cut to 3 × 3 for a small design: a 15 mm heart on the centre marker leaves the eight round it clean; needs the stack's OpenCV 5 |
| `silicone` | 111 × 157.5 mm (sheet 121 × 172) | 19 of 3 mm cells (18 mm) at 23.25 mm, four 40 mm corner anchors | the anchors decode overhead at 1280x720; a 4 mm ruler gap keeps the edge markers apart from the rulers |
| `silicone-ring` | 111 × 157.5 mm (sheet 121 × 172) | 48 of 36h11: a ring of twenty 20 mm markers round the edge, 4 × 7 of 14 mm inside | twice the silicone tile's markers in every view; needs the stack's OpenCV 5 (4.6 does not decode 36h11 this small) |
| `wrist-band` | 37 × 190 mm (sheet 47 × 204) | 19 of 36h11 in two columns: eleven 14 mm markers, then eight 20 mm anchors 3 mm beside them, each column spread end to end; codes 200–218 | the fiducial study's W2 band, laid along a curve; a design is drawn over it |

The `silicone-ring` sheet is 36h11 because 16h5 has 30 codes, which caps a
sheet of distinct codes at 30 markers. A 36h11 layout's codes start at its
first code (100 for `silicone-ring`, 200 for `wrist-band`, 300 for
`forearm-36h11`, 400 for `mini-36h11`), past every tag the rig itself wears (the end-effector cube,
the palette and the rinse cup are 36h11 codes under 100 in
`config/fiducials.json`), and the generator refuses a sheet that would print
one of those. Within each 36h11 layout, different seeds use disjoint blocks
of codes (seeds 0 to 9 for the ring, 0 to 19 for the wrist band, 0 to 12 for
the forearm grid, 0 to 16 for the mini grid). Blocks from different layouts
can overlap. For example, `silicone-ring` seed 2 uses IDs 196–243, including
all 19 IDs on `wrist-band` seed 0. On the two 36h11 grids the end anchors take
the first two codes, followed by the grid in row order. The ring assigns codes
by row from left to right, and the wrist band assigns them down each column. Read on the rig
(2026-11-16, one transfer on silicone, a 30 mm hover): each wrist camera 27 to
43 of the 48 a view, the overhead about 30, its 20 mm ring at 85 % and the
14 mm markers under half.

The `forearm-36h11` layout was chosen in the fiducial study's forearm model
([`scripts/vision/fiducial_layout_study.py`](../scripts/vision/fiducial_layout_study.py):
a tapering, twisting arm in 12 poses, synthetic views read by the rig's own
reader, 2026-11-17): small markers serve the wrist best. The session's wrist
camera read 20 of its 22 markers looking along the arm and 14 looking across
it. The markers it read placed the old `forearm` tile's 45 × 63 mm footprint
within 0.75 mm along the arm and 3.8 mm across it, worst of 24 views; the
`forearm` tile's own markers placed it within 1.3 and 19 mm, its far column
lost. The overhead needs larger
ones: on silicone, as a size ladder, it read 7 of 12 markers of 12 mm and every
one from 16 mm. Its two 20 mm anchors lie past the tile's ends, where a design
never covers them; how often the overhead reads them on skin is unmeasured.

The five grid layouts' geometry lives in `config/stencil-tiles.json`, which [Inkmap](inkmap.md#fit-and-cost) reads to judge a design's size; `silicone-ring` and `wrist-band` are defined in [`scripts/lib/stencil_tile.py`](../scripts/lib/stencil_tile.py) because they are not grid layouts.
`--seed` takes a non-negative integer. Without it, the generator chooses a
random seed except for `wrist-band`, which defaults to seed 0. Every
`forearm18` seed uses the same six codes, but their positions can change.
To make copies that share a tracking reference, reprint the same PNG.

Marker black is printed
0.4 mm smaller per edge; a skin transfer bleeds it back. The silicone layout's
seed 0 is the drawing stack's default page (`page.pattern_id` in
`ros/tatbot_bringup/config/stack.yaml`).

## Generate, print and install

```sh
scripts/tatbot vision stencil generate --preset silicone --seed 0 \
  --output ~/tatbot-logs/stencils/silicone-tile-0
```

The artwork goes into `--output`: `stencil.png` (the tile, the print's page),
`tile.json` (every marker's code and printed corners), `settings.json` and
`tracking.json` (the reference manifest, which binds `tile.json` by hash). The
printable PNG is `print/<layout>-seed<seed>-300dpi.png`, for the stencil printer
app (it mis-scales PDFs); print it at 100%.

Install the reference on the node that runs the stencil observer (the
overhead camera's owner), where the drawing stack's `ros up --pattern` finds it:

```sh
scripts/tatbot vision stencil reference --settings ~/tatbot-logs/stencils/silicone-tile-0/settings.json --install
```

The installer accepts fiducial-tile manifests only. It checks the staged image
and `tile.json` against the manifest's hashes before publishing `tracking.json`.
An install fails if either copy has a different hash. Reinstalling the same reference
restores missing or changed `settings.json` from the generator when available,
without triggering an observer reload. The installer checks that those settings
describe the reference before replacing any installed files.

## How it is read

[`scripts/vision/fiducials/stencil.py`](../scripts/vision/fiducials/stencil.py)
reads a tile with the fiducial module's detector using the `skin` detector
profile and only the print's own codes: the overhead reads the green channel
with its contrast evened (`skin_gray`: a violet transfer absorbs green, skin
reflects it), while wrist readings (`find`) read a violet-transfer contrast
image first (`violet_gray`, where skin and black ink read white so inked
strokes across markers do not join them) and fall back to `skin_gray` for any
missed codes.

- **Wrist D405** (`ros/README.md` §4.4): the gauge holds and every hover and
  lift reading find the markers in the camera's own frames and carry each
  corner onto the page, or a curved page's skin, through the map the page's
  rectification samples by. One rigid move that most markers agree with
  (2.5 mm) is fitted, accepted at corner rms up to 2.5 mm with two markers,
  or one whose read move is under half the way to its neighbour; the tracker
  trusts that rectified-map read on five or more markers (`MAP_MIN_MARKERS`),
  and on fewer falls back to lifting the frame's markers by its own depth in
  3-D (`lifted_hold`, accepted at corner rms up to 2.5 mm across each corner's
  ray with two or more agreeing markers). The locate
  views (before the holds, where a set-up makes them; on the rig the holds
  stand at each stroke's start instead) rectify a flat page's frames onto the plane of the
  overhead's pose and read the markers there. A curved locate view and a
  frame whose gauge misses the surface use `track.print_read`. It lifts the
  corners by local depth, fits the print layout to them in 3-D, and takes the
  fitted centre's XY and u-axis heading in the current page frame. On the rig no
  page is kept through a move: it is set up afresh where the sheet lies.
- **Overhead D555** ([vision](vision.md)): the stencil observer lifts each
  corner of every read of the tile's codes to the depth about its own pixel,
  keeps the reads within 15% of their printed size (a false read of a code
  elsewhere never hides the print's own) whose corners lie as far apart as
  printed, allowing for the curve of the skin the layout goes on (a 35 mm
  forearm for the forearm tile, 100 mm for the silicone tile; of equal groups,
  the one nearest its printed distances), and fits the tile's pose to them. No
  surface is fitted to the depth: the arm over part of a curved print moves
  the rest's points by the depth under 0.2 mm (one plane over the visible part
  moved them 2-6 mm). The pose itself is the layout laid round a cylinder
  through the markers in view, its origin the print's centre on the skin and
  its z the skin's normal there ([vision](vision.md#stencil-observer-stencild)); with markers along one row
  or column, or under three, the flat layout's rigid fit (their chord plane).
  Fewer than two agreeing markers is no pose for
  that turn (the arm over the sheet hides most of them). The support lists the
  agreeing markers' ids and their corners (`markers.ids[k]` names
  `anchor_points_m[4k:4k+4]`, each on its corner's camera ray): the drawing
  session judges a moved sheet by those same markers, never by the pose's tilt
  or height (`ros/README.md`, Page motion). A tile whose markers
  are under 15 mm (the forearm layout's 12 mm read at ~10 px) is read at twice
  the colour's resolution with a lower perimeter floor and threshold constant
  and a stronger contrast evening, in a window about its last placement and
  the whole frame when that finds nothing; the silicone layout keeps the plain
  reading.

Under full code correction other 4x4 patterns in a scene (another marker
sheet, an AprilTag 36h11 face) can decode as one of the tile's codes; the
layout and size checks are what refuse them.
