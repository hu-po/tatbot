"""python -m tatbot_ink compile ARTWORK [ARTWORK ...] [--ee-tool ID] [--speed MM_S] [--inks FILE] [--max-segment-s S] [--max-stroke-mm MM] [--join-mm MM] [--repo DIR] [--at X,Y] [--width MM] [--site SITE] [--constellation FILE] [--min-stroke-mm MM] [--mark-width-mm MM] [--keep-region='X,Y;X,Y;...'] [--after PROGRAM]... [--wiped] [--allow-borrowed-dip] [-o DIR]

Writes DIR/program.json and DIR/preview.svg (DIR defaults to the current directory) and prints the
program's stats as one JSON line. --speed is mm/s like the CLI (`tatbot ros compile --speed 3.5`).
Repeat --after once per prior program, oldest first. --wiped applies to the last one and requires --after.
--out is an alias for -o.

python -m tatbot_ink drawn RUN reads a ros-draw run's program, motion settings and ledger, and writes beside them
what the pen did: dose.json (dose.drawn), passes.json (planned and drawn, tatbot_ink.passes) and drawn.svg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from tatbot_description import repo_root
from tatbot_description.names import ARMS

from tatbot_ink import CompileError, compile, write_preview, write_program
from tatbot_ink.place import MIN_STROKE_M


def drawn(run: Path) -> int:
    from tatbot_contracts import ros_drawn, ros_progress

    from tatbot_ink import dose, passes

    meta = json.loads((run / "meta.json").read_text())
    if meta["status"] == "running" and Path(f"/proc/{meta['node']['pid']}").is_dir():
        print(f"tatbot_ink drawn: {run.name} is still being drawn (process {meta['node']['pid']})", file=sys.stderr)
        return 1
    program = json.loads((run / "program.json").read_text())
    motion = yaml.safe_load((run / "motion.yaml").read_text())
    rows = ros_progress.read(run / "ledger.jsonl")
    lines = ros_drawn.from_rows(rows, program["arm"])
    if not lines:
        print(f"tatbot_ink drawn: {run.name} drew nothing", file=sys.stderr)
        return 1
    page = yaml.safe_load((repo_root(None) / "ros/tatbot_bringup/config/stack.yaml").read_text())["page"]
    ros_drawn.write(run / "drawn.svg", program, lines, size_m=page["size_m"], clear_m=page["clear_m"])
    counted = {"planned": passes.summary(passes.program_lines(program)),
               "drawn": passes.summary(passes.drawn_lines(program, lines)), "marks": passes.marks(program)}
    (run / "passes.json").write_text(json.dumps(counted) + "\n")
    record = dose.drawn(program, motion, ros_drawn.timed_from_rows(rows, program["arm"]))
    if record is None:
        print("dose drawn: the ledger does not say when its samples were taken")
        return 0
    (run / "dose.json").write_text(json.dumps(record) + "\n")
    print(dose.drawn_headline(record))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tatbot_ink", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("compile", help="acquired Artwork/2 paths -> program.json + preview.svg")
    run.add_argument("artwork", type=Path, nargs="+",
                     help="acquired Artwork/2 file from a supported adapter. Several files are drawn as layers in order.")
    run.add_argument("--ee-tool", dest="tool", default=None, help="config/tools/<id>.yaml instead of the fitted tool")
    run.add_argument("--speed", type=float, default=3.5, help="draw speed, mm/s (default 3.5)")
    run.add_argument("--inks", type=Path, default=None, help="inks file (format tatbot-inks)")
    run.add_argument("--max-segment-s", type=float, default=60.0, help="planned Cartesian seconds per computational chunk (default 60)")
    run.add_argument("--max-stroke-mm", type=float, default=None, metavar="MM",
                     help="draw a longer path as strokes of at most this length, each lifted and read again (default: whole)")
    run.add_argument("--join-mm", type=float, default=None, metavar="MM",
                     help="Join consecutive open paths with scalar full deposition and matching resource, artwork, "
                          "pen, placement, layer and generation width. Draw a straight connector to the nearer "
                          "endpoint of the next path when it is within the requested gap, reversing that path if its "
                          "end is nearer. The gap must be greater than 0 and at most 3 mm. Joining is off by default.")
    run.add_argument("--repo", type=Path, default=None, help="checkout holding config/ (default $TATBOT_REPO, else this checkout)")
    run.add_argument("--at", default=None, metavar="X,Y",
                     help="put the canvas centre here, mm in the page frame (x right, y toward the top of the print)")
    run.add_argument("--width", type=float, default=None, help="assert acquired canvas width in mm; regenerate the artwork to resize it")
    run.add_argument("--site", default=None, metavar="SITE",
                     help="target site or mount for constellation tracking (sets page kind to constellation)")
    run.add_argument("--constellation", type=Path, default=None, metavar="FILE",
                     help="constellation reference JSON file (sets page kind to constellation)")
    run.add_argument("--min-stroke-mm", type=float, default=MIN_STROKE_M * 1000, metavar="MM",
                     help="drop a path whose points are all less than this apart when it lies within a pen width of "
                          "full-deposition segments from larger paths of the same resource "
                          f"(default {MIN_STROKE_M * 1000:g}; 0 keeps all)")
    run.add_argument("--mark-width-mm", type=float, default=None, metavar="MM",
                     help="count the pen's passes at this mark width (default: the tool's line width, else each path's generation width)")
    run.add_argument("--keep-region", default=None, metavar="X,Y;X,Y;...",
                     help="Polygon in page mm (x right, y toward the top of the print). A crossing path stays whole "
                          "when at least half its length is inside, or is dropped otherwise. When both sides exceed "
                          "20 mm, only qualifying inside pieces remain. Use --keep-region=... for a negative first x.")
    run.add_argument("--after", type=Path, action="append", default=[], metavar="PROGRAM",
                     help="a program.json already drawn before this one (repeat, oldest first): a lighter ink is refused "
                          "over a darker one's mark it drew")
    run.add_argument("--wiped", action="store_true",
                     help="the print was wiped after the last --after program (requires --after), so its ink no longer refuses this one's")
    run.add_argument("--allow-borrowed-dip", action="store_true",
                     help="Permit a resource to dip using borrowed settings (dip.card.status borrowed).")
    run.add_argument("-o", "--out", type=Path, default=Path("."), help="output directory (default .)")
    report = commands.add_parser("drawn", help="a finished ros-draw run -> dose.json, passes.json and drawn.svg beside it")
    report.add_argument("run", type=Path, help="the run's directory")
    args = parser.parse_args(argv)
    if args.command == "drawn":
        if not (args.run / "program.json").is_file():
            parser.error(f"{args.run} is no ros-draw run: it has no program.json")
        return drawn(args.run)
    try:
        at_m = None if args.at is None else [float(v) / 1000.0 for v in args.at.split(",")]
        if at_m is not None and len(at_m) != 2:
            raise ValueError(f"--at takes X,Y in mm, got {args.at!r}")
        region_m = None if args.keep_region is None else [[float(v) / 1000.0 for v in pair.split(",")]
                                                          for pair in args.keep_region.replace(";", " ").split()]
        repo = repo_root(args.repo)
        program = compile(args.artwork[0] if len(args.artwork) == 1 else args.artwork, arm=ARMS[0], tool_id=args.tool, repo=repo, speed_m_s=args.speed / 1000.0,
                          inks_path=args.inks, max_segment_s=args.max_segment_s,
                          at_m=at_m, width_m=None if args.width is None else args.width / 1000.0,
                          site=args.site, constellation=args.constellation,
                          min_stroke_m=args.min_stroke_mm / 1000.0,
                          mark_width_m=None if args.mark_width_mm is None else args.mark_width_mm / 1000.0,
                          keep_region_m=region_m,
                          max_stroke_m=None if args.max_stroke_mm is None else args.max_stroke_mm / 1000.0,
                          after=args.after, wiped=args.wiped, allow_borrowed_dip=args.allow_borrowed_dip,
                          join_m=None if args.join_mm is None else args.join_mm / 1000.0)
    except (CompileError, OSError, KeyError, ValueError) as error:  # a malformed artwork is a refusal too
        print(f"tatbot_ink compile: {error}", file=sys.stderr)
        return 1
    program_path = write_program(program, args.out / "program.json")
    preview_path = write_preview(program, args.out / "preview.svg", repo=repo)
    print(json.dumps({**program["stats"], "program": str(program_path), "preview": str(preview_path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
