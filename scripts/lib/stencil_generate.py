#!/usr/bin/env python3
"""Generate the skin stencil: the fiducial tile of `stencil_tile.py`.

A sheet of AprilTag markers, every code on the sheet distinct, with rulers.
`--preset` names its layout (forearm, the default, forearm18, forearm-36h11,
mini-36h11, silicone, silicone-ring or wrist-band); `--seed` (an integer) picks its codes, a fresh one minted
without it (for a 36h11 grid or packed sheet, one of the seeds whose sheets share no code; the wrist
band's is its printed strip, seed 0). The artwork
(stencil.png, tile.json, settings.json, tracking.json) goes into `--output`;
the printable PNG is print/<layout>-seed<seed>-300dpi.png, for the stencil
printer app. Stdlib at import, so the CLI plans with it; generating needs
numpy, OpenCV and Pillow.
"""

import argparse
import json
import secrets
import sys
from pathlib import Path

import stencil_tile

DESIGNS = ("fiducial-tile",)
TILE = DESIGNS[0]


def add_arguments(parser):
    """Shared by the backend and the stdlib-only CLI registry."""
    parser.add_argument("--design", choices=DESIGNS, default=TILE,
                        help="fiducial-tile (the only design): a sheet of AprilTag markers")
    parser.add_argument("--preset", choices=sorted(stencil_tile.LAYOUTS),
                        help="the tile's layout: forearm (the default, 3 x 4 markers in 45 x 63 mm), forearm18 "
                             "(2 x 3 larger markers in 40 x 62 mm), forearm-36h11 (4 x 5 markers of 36h11 in "
                             "56 x 71 mm and a 20 mm anchor past each end), mini-36h11 (the same grid cut to 3 x 3, "
                             "42 x 42 mm, with its end anchors), silicone (5 x 7 places with corner "
                             "anchors, 111 x 157.5 mm) or silicone-ring (the same tile packed with 48 markers "
                             "of 36h11: a 20 mm ring, 14 mm inside) or wrist-band (a 37 x 190 mm strip of 36h11, "
                             "14 mm markers beside 20 mm)")
    parser.add_argument("--seed", help="a non-negative integer that picks the codes; omitted mints a fresh one")
    parser.add_argument("--output", required=True, help="directory for the artwork; the printable PNG goes into its print/")


def validate(args):
    """Refuse what the design does not take, before planning or writing anything."""
    if args.seed is not None and not str(args.seed).isdigit():
        raise ValueError("a fiducial-tile seed is a non-negative integer")


def forward(args):
    """Backend argv for parsed options: every given option and nothing defaulted."""
    argv = ["--design", args.design, "--output", args.output]
    argv += [] if args.seed is None else ["--seed", args.seed]
    argv += [] if args.preset is None else ["--preset", args.preset]
    return argv


def generate(args):
    """Write the artwork and its printable PNG; return the summary main prints."""
    output = Path(args.output).expanduser()
    layout = args.preset or "forearm"
    # A 36h11 sheet's seed names its block of codes (the band's is its printed strip); a 16h5 sheet's shuffles them.
    fresh = secrets.randbelow(1 if "columns" in stencil_tile.LAYOUTS[layout] else stencil_tile.sheets(layout) or 1_000_000)
    seed = fresh if args.seed is None else int(args.seed)
    reference = stencil_tile.artwork(layout, seed, output)
    return {"design": args.design, "seed": str(seed), "preset": layout, "output": str(output),
            "pattern_id": reference["pattern_id"], "reference": reference,
            "sheets": {"png": str(output/"print"/f"{layout}-seed{seed}-{stencil_tile.DPI}dpi.png")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate(args)
        result = generate(args)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
