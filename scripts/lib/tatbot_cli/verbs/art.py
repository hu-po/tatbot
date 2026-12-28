"""The art studio: ink gamut and predicted appearance; offline, no robot."""
from __future__ import annotations

from tatbot_cli.registry import OFFLINE, declare_noun, verb

from ._common import sh

declare_noun("art", "development", "palette-aware design: ink gamut, predicted appearance and minutes")

SCRIPT = "scripts/art.sh"
WRAPS = (SCRIPT, "scripts/art.py", "scripts/lib/drawing_python.sh", "scripts/lib/drawing_python.py",
         "python/tatbot_art/src/tatbot_art/cli.py", "python/tatbot_art/src/tatbot_art/inks.py")
SUBSTRATES = ("paper", "silicone", "skin-1", "skin-2", "skin-3", "skin-4", "skin-5", "skin-6")


def _swatch_args(p):
    p.add_argument("--inks", required=True, help="comma-separated catalogue ink ids: the palette load")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES)
    p.add_argument("--width-mm", default="0.6", help="deposited line width")
    p.add_argument("--min-delta-e", help="CIEDE2000 below which two recipes are one colour (default 2)")
    p.add_argument("--out", required=True, help="output directory for swatches.png and swatches.json")


@verb(noun="art", verb="swatch", tier=OFFLINE, visibility="public", audience="primary",
      disposition="what a palette load can draw, before any image is generated or separated",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="the achievable-palette sheet: every tint and two-ink hatch mix a palette load can draw",
      args=_swatch_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/gamut.py",
                                "python/tatbot_art/src/tatbot_art/swatch.py"), doc="docs/art.md",
      example=("--inks", "golden_yellow,bright_red,light_green,light_purple,true_black", "--out", "/tmp/swatches"),
      invariants=("Colours come from config/inks.yaml; the report names the weakest evidence used.",
                  "No robot, camera or network access beyond provisioning the pinned interpreter."))
def art_swatch(ctx, ns, rest):
    optional = ["--min-delta-e", ns.min_delta_e] if ns.min_delta_e is not None else []
    return sh(ctx, SCRIPT, "swatch", "--inks", ns.inks, "--substrate", ns.substrate, "--width-mm", ns.width_mm,
              "--out", ns.out, *optional, *rest)


def _render_args(p):
    p.add_argument("program", help="a tatbot-program from `tatbot ros compile`")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES)
    p.add_argument("--width-mm", help="deposited line width where the tool has no measured one")
    p.add_argument("--spread-mm", default="0", help="ink spread blur for skin; larger previews ageing")
    p.add_argument("--out", required=True, help="output directory for render.png and render.json")


@verb(noun="art", verb="render", tier=OFFLINE, visibility="public", audience="primary",
      disposition="judges a colour drawing and its minutes without the robot",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="predicted appearance of a program as ink on a substrate, with dips, rinses and minutes",
      args=_render_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/render.py",
                                "python/tatbot_art/src/tatbot_art/raster.py",
                                "python/tatbot_art/src/tatbot_art/timing.py"), doc="docs/art.md",
      example=("/tmp/out/program.json", "--substrate", "skin-3", "--out", "/tmp/render"),
      invariants=("A prediction labelled with its weakest ink evidence, not the compile preview.",
                  "Minutes fill missing compiler costs with historical dip gaps and rinse/swap allowances."))
def art_render(ctx, ns, rest):
    optional = ["--width-mm", ns.width_mm] if ns.width_mm is not None else []
    return sh(ctx, SCRIPT, "render", ns.program, "--substrate", ns.substrate, "--spread-mm", ns.spread_mm,
              "--out", ns.out, *optional, *rest)


def _profile_args(p):
    p.add_argument("program", help="an original compiled program with its recorded duration estimate")
    p.add_argument("--out", required=True, help="directory for profile.html and profile.json")
    for kind in ("dip", "rinse", "swap"):
        p.add_argument(f"--{kind}-s", help=f"{kind} gap in seconds, overriding the historical allowance")


@verb(noun="art", verb="profile", tier=OFFLINE, visibility="public", audience="primary",
      disposition="explains what makes a saved design slow, without the rig",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="drawing, descent, lift, travel, dipping and rinse time from a saved compiled program",
      args=_profile_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/profile.py",
                                 "python/tatbot_art/src/tatbot_art/timing.py"), doc="docs/art.md",
      example=("/tmp/out/program.json", "--out", "/tmp/time-profile"),
      invariants=("Uses the program's recorded compiler estimate; no motion planning or rig access.",
                  "Fixed allowances fill missing workflow costs once; initial (without rinse_first) and same-tool/ink selections are free.",
                  "The report separates compiler estimates, historical gaps and user-supplied allowances."))
def art_profile(ctx, ns, rest):
    flags = [s for k in ("dip", "rinse", "swap") if getattr(ns, f"{k}_s") is not None
             for s in (f"--{k}-s", getattr(ns, f"{k}_s"))]
    return sh(ctx, SCRIPT, "profile", ns.program, "--out", ns.out, *flags, *rest)


def _separate_args(p):
    p.add_argument("image", nargs="?",
                   help="a flat-colour source image (PNG or JPEG); a tatbot.art-generation/1 sidecar beside it is read")
    p.add_argument("--inks", help="comma-separated catalogue ink ids, at most five (with --brief: the art's own)")
    p.add_argument("--width-mm", help="drawn width; the height follows the image (with --brief: the placed one)")
    p.add_argument("--fit", action="store_true",
                   help="fit the canvas to the page at --at (--frame, --constellation, or the nominal page)")
    p.add_argument("--brief", help="an Inkmap tattoo brief (tatbot.inkmap-brief/1): its image at its placed width")
    p.add_argument("--placement", help="with --brief, one placement; without it, every placement in drawing order")
    p.add_argument("--style", choices=("flash", "geometric", "linocut"),
                   help="default flash, or the art's own with --brief")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--app", help="activated DBV3 Premium 1.6.22 to acquire DBV3 layers. Omit to plan "
                                 "those jobs or to build a design made entirely of offset layers")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES)
    p.add_argument("--no-mixes", action="store_true", help="single-ink tints only")
    p.add_argument("--fill", default="packed",
                   help="DBV3 texture for regions an ink covers fully, offset (passes one mark apart), or offset-solid "
                        "(inward contour-spiral solid fill with tip-clipped core spines), both made without DBV3")
    p.add_argument("--tool", action="append", metavar="INK=TOOL",
                   help="the cartridge an ink is drawn with (default: the fitted one); another is a manual exchange")
    p.add_argument("--pitch-mm", action="append", metavar="INK=MM",
                   help="with --fill offset or offset-solid: an ink's passes this far apart (default: mark, or 0.74x mark for offset-solid)")
    p.add_argument("--overlap-mm", help="with --fill offset or offset-solid: a lighter ink reaches this far under the inks drawn after it; negative "
                                          "(--overlap-mm=-0.3) separates for the darkest ink first, lighter inks kept that far clear")
    p.add_argument("--frame", help="page frame id from config/page-frames.json (e.g. forearm18)")
    p.add_argument("--site", help="passed to tatbot ros compile: constellation target site or mount")
    p.add_argument("--constellation", help="passed to tatbot ros compile: constellation reference JSON")
    p.add_argument("--at", help="passed to tatbot ros compile: canvas centre X,Y in mm")
    p.add_argument("--tone", help="tone curve from `tatbot art tone` (default: the measured 0.6 mm one)")


@verb(noun="art", verb="separate", tier=OFFLINE, visibility="public", audience="primary",
      disposition="turns a generated image into the multi-ink DBV3 layers, program and render it would draw",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="a flat-colour image into per-ink DBV3 layers, a compiled program and a predicted render",
      args=_separate_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/separate.py",
                                  "python/tatbot_art/src/tatbot_art/acquire.py",
                                  "python/tatbot_art/src/tatbot_art/offset.py",
                                  "python/tatbot_art/src/tatbot_art/pipeline.py",
                                  "python/tatbot_art/src/tatbot_art/brief.py"), doc="docs/art.md",
      example=("flash.png", "--inks", "golden_yellow,bright_red,light_green,blue_sky,true_black", "--width-mm", "60",
               "--out", "/tmp/sep", "--app", "/opt/drawingbotv3"),
      invariants=("DBV3 makes every path but the offset fill's (tatbot_art.offset); the separation writes their sources.",
                  "With --brief the width is the one placed in Inkmap; the crop must match the brief's art_px.",
                  "With --fit the design keeps its orientation and fits the page room at --at.",
                  "A design that cannot fit its page is refused before DBV3 runs.",
                  "The inks file is a draft: its caps are assumed, not read from the palette."))
def art_separate(ctx, ns, rest):
    args = ["separate", *([ns.image] if ns.image else []), "--out", ns.out, "--substrate", ns.substrate,
            "--fill", ns.fill]
    for name in ("inks", "width_mm", "brief", "placement", "style", "app", "frame", "site", "constellation", "tone"):
        if (value := getattr(ns, name)) is not None:
            args += [f"--{name.replace('_', '-')}", value]
    for name in ("tool", "pitch_mm"):
        for value in getattr(ns, name) or []:
            args += [f"--{name.replace('_', '-')}", value]
    if ns.overlap_mm is not None:
        args += [f"--overlap-mm={ns.overlap_mm}"]
    if ns.at is not None:
        args += [f"--at={ns.at}"]
    for flag in ("no_mixes", "fit"):
        if getattr(ns, flag):
            args.append(f"--{flag.replace('_', '-')}")
    return sh(ctx, SCRIPT, *args, *rest)


def _tiles_args(p):
    p.add_argument("ids", nargs="*", help="the round's designs to take (default: all of them)")
    p.add_argument("--plan", required=True, help="the round's Flow prompt plan, from tatbot art propose --tile")
    p.add_argument("--corpus", required=True,
                   help="the art corpus: the round's flow/ images; their separations go to separations/<id>/")
    p.add_argument("--frame", required=True, help="page frame from config/page-frames.json the round was composed for")
    p.add_argument("--app", help="activated DBV3 Premium 1.6.22; without it the designs are only planned")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES)
    p.add_argument("--out", required=True, help="the index, tatbot.art-tiles/1 JSON")


@verb(noun="art", verb="tiles", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="separates a round composed for a small page frame at that frame's size, one program a tile",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="a round composed for a page frame, each design separated at its size and compiled",
      args=_tiles_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/tiles.py",
                               "python/tatbot_art/src/tatbot_art/pipeline.py",
                               "python/tatbot_art/src/tatbot_art/loop.py"), doc="docs/art.md",
      example=("--plan", "/tmp/corpus/flow/prompts-r6.json", "--corpus", "/tmp/corpus", "--frame",
               "forearm18", "--out", "/tmp/corpus/tiles-r6.json", "--app", "/opt/drawingbotv3"),
      invariants=("Only a round proposed with --tile, for the matching --frame: no design is fitted down to one.",
                  "Each design uses `tatbot art separate --fit --frame` at the page centre.",
                  "One design that fails does not stop the rest; the index lists it and the command exits nonzero.",
                  "Writes files only; drawing stays an explicit tatbot ros draw."))
def art_tiles(ctx, ns, rest):
    args = ["tiles", *ns.ids, "--plan", ns.plan, "--corpus", ns.corpus, "--frame", ns.frame,
            "--substrate", ns.substrate, "--out", ns.out, *(["--app", ns.app] if ns.app else [])]
    return sh(ctx, SCRIPT, *args, *rest)


def _stock_render_args(p):
    p.add_argument("--app", required=True, help="activated DBV3 Premium 1.6.22")
    p.add_argument("--widths", default="45,60", help="comma-separated drawn widths, mm")
    p.add_argument("--out", required=True, help="working directory: each separation, kept for review")


@verb(noun="art", verb="stock-renders", tier=OFFLINE, visibility="public", audience="primary",
      disposition="remakes the robot renders Inkmap shows for its stock designs",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="Inkmap's robot renders of its stock designs, each through DBV3 at its width",
      args=_stock_render_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/brief.py",
                                      "python/tatbot_art/src/tatbot_art/pipeline.py"), doc="docs/art.md",
      example=("--app", "/opt/drawingbotv3", "--out", "/tmp/stock-renders"),
      invariants=("Each render binds its art by digest; Inkmap's tests fail on one the collection has moved past.",
                  "Writes web/inkmap/public/designs/renders/ and the manifest's render list, nothing else in the tree."))
def art_stock_renders(ctx, ns, rest):
    return sh(ctx, SCRIPT, "stock-renders", "--app", ns.app, "--widths", ns.widths, "--out", ns.out, *rest)


def _tone_args(p):
    p.add_argument("--app", required=True, help="activated DBV3 Premium 1.6.22")
    p.add_argument("--width-mm", default="0.6", help="pen width the curve is for")
    p.add_argument("--out", required=True, help="output directory for tone.json")


@verb(noun="art", verb="tone", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="re-measures the hatch fill's grey-to-coverage curve when DBV3 or the pen width changes",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="measure the hatch fill's grey-to-coverage response with a DBV3 step wedge",
      args=_tone_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/tone.py"), doc="docs/art.md",
      example=("--app", "/opt/drawingbotv3", "--out", "/tmp/tone"))
def art_tone(ctx, ns, rest):
    return sh(ctx, SCRIPT, "tone", "--app", ns.app, "--width-mm", ns.width_mm, "--out", ns.out, *rest)


def _shade_args(p):
    p.add_argument("image", help="a tone image: darker is more ink, white and transparent draw nothing")
    p.add_argument("--width-mm", required=True, help="drawn width; the height follows the image")
    p.add_argument("--technique", default="whip", choices=("whip", "pendulum"),
                   help="whip: a stroke per run of tone; pendulum: runs joined into zigzags")
    p.add_argument("--angle-deg", help="stroke direction, dark to light, CCW from +x (default: the tone's descent)")
    p.add_argument("--tool", default="lutin-3rl-bugpin", help="the cartridge's datasheet id: its mark's width")
    p.add_argument("--row-deg", help="a magnum's needle row on the page, CCW from +x (default: along the print's x)")
    p.add_argument("--pitch-mm", help="between neighbouring strokes (default: the mark's width)")
    p.add_argument("--floor", help="tone under this draws nothing (default 0.05)")
    p.add_argument("--rise-mm", help="shortest path for deposition to rise from 0 to 1 (default 4)")
    p.add_argument("--ink", default="true_black", help="catalogue ink id the render draws with")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES)
    p.add_argument("--out", required=True,
                   help="output directory for render.png, artwork.json, preview-program.json and shade.json")


@verb(noun="art", verb="shade", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="designs whip or pendulum shading with per-point deposition, previews it and writes artwork for tatbot ros compile",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="a tone image as whip strokes or pendulum zigzags whose deposition fades with the tone, rendered",
      args=_shade_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/shade.py",
                               "python/tatbot_art/src/tatbot_art/cartridge.py",
                               "python/tatbot_art/src/tatbot_art/render.py",
                               "ros/tatbot_motion/tatbot_motion/estimate.py"), doc="docs/art.md",
      example=("/tmp/tone.png", "--width-mm", "30", "--technique", "pendulum", "--tool", "lutin-9m-ex",
               "--out", "/tmp/shade"),
      invariants=("artwork.json compiles with `tatbot ros compile` for a tool whose datasheet records "
                  "fade_lift_mm; preview-program.json only previews and times the strokes.",
                  "Deposition never rises along a stroke faster than 1 per --rise-mm (default 4 mm)."))
def art_shade(ctx, ns, rest):
    optional = [f"--{name.replace('_', '-')}={getattr(ns, name)}"
                for name in ("angle_deg", "row_deg") if getattr(ns, name) is not None]
    optional += [arg for name in ("pitch_mm", "floor", "rise_mm") if getattr(ns, name) is not None
                 for arg in (f"--{name.replace('_', '-')}", getattr(ns, name))]
    return sh(ctx, SCRIPT, "shade", ns.image, f"--width-mm={ns.width_mm}", "--technique", ns.technique,
              "--tool", ns.tool, "--ink", ns.ink, "--substrate", ns.substrate, "--out", ns.out, *optional, *rest)


def _palette_args(p):
    p.add_argument("images", nargs="+", help="flat-colour source images, one piece each")
    p.add_argument("--width-mm", required=True, help="drawn width of every piece")
    p.add_argument("--set", help="catalogue ink set to search (default: active)")
    p.add_argument("--inks", help="comma-separated catalogue ink ids to search (overrides --set)")
    p.add_argument("--out", required=True, help="output directory for palette.json")


@verb(noun="art", verb="palette", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="chooses the inks to load before separating, and which ink to order next",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="the inks to load per piece and for the collection, lightest first, with the mixes that earn "
              "their place and what each hue the catalogue lacks would be worth",
      args=_palette_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/palette.py",
                                 "python/tatbot_art/src/tatbot_art/gamut.py"), doc="docs/art.md",
      example=("/tmp/wave.png", "/tmp/starry.png", "--width-mm", "100", "--out", "/tmp/palette"),
      invariants=("Minutes are predicted from coverage to rank loads; `tatbot art render` times a compiled program.",))
def art_palette(ctx, ns, rest):
    pool = [arg for name in ("set", "inks") if (value := getattr(ns, name)) for arg in (f"--{name}", value)]
    return sh(ctx, SCRIPT, "palette", *ns.images, "--width-mm", ns.width_mm, "--out", ns.out, *pool, *rest)


def _wall_args(p):
    p.add_argument("--round", required=True, help="the round these designs belong to")
    p.add_argument("--plan", required=True, help="the round's Flow prompt plan (prompt ids and ink loads)")
    p.add_argument("--corpus", required=True, help="the art corpus: flow/ images and separations/")
    p.add_argument("--assets", required=True, help="the wall's uploaded asset ids, {assets: {<image>-<view>: id}}")
    p.add_argument("--out", required=True, help="the designs as {id: document}, for the wall's database")


@verb(noun="art", verb="wall", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="turns a round of generated designs into the voting wall's documents",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="a round's designs as voting-wall documents: genes, views, minutes and fidelity",
      args=_wall_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/loop.py",
                              "python/tatbot_art/src/tatbot_art/pyramid.py",
                              "python/tatbot_art/src/tatbot_art/wall_previews.py"), doc="docs/art.md",
      example=("--round", "1", "--plan", "/tmp/corpus/flow/prompts.json", "--corpus", "/tmp/corpus", "--assets",
               "/tmp/corpus/wall/assets.json", "--out", "/tmp/r1-designs.json"))
def art_wall(ctx, ns, rest):
    return sh(ctx, SCRIPT, "wall", "--round", ns.round, "--plan", ns.plan, "--corpus", ns.corpus, "--assets", ns.assets,
              "--out", ns.out, *rest)


def _propose_args(p):
    p.add_argument("--designs", required=True, help="the wall's designs, {id: document}")
    p.add_argument("--votes", required=True, help="the wall's votes, {viewer: {design: +1 or -1}}")
    p.add_argument("--round", required=True, help="the round being proposed")
    p.add_argument("--n", default="9", help="prompts, three images each")
    p.add_argument("--explore", default="0.34", help="share of prompts on untried genes, 0 to 1")
    p.add_argument("--seed", default="0", help="the draw; try several and keep the plan covering the most styles and fills")
    p.add_argument("--asks", help="the wall's asks, {id: document}; open ones take the first prompts")
    p.add_argument("--tile", help="compose every design for this page frame (config/page-frames.json), e.g. forearm18")
    p.add_argument("--out", required=True, help="the next round's Flow prompt plan")


@verb(noun="art", verb="propose", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="the voting loop's next step: votes into the next round's prompts",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="the next round's Flow prompts from the wall's votes: the best genes, plus some untried ones",
      args=_propose_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/loop.py"), doc="docs/art.md",
      example=("--designs", "/tmp/designs.json", "--votes", "/tmp/votes.json", "--round", "2", "--out", "/tmp/r2.json"))
def art_propose(ctx, ns, rest):
    optional = [arg for name in ("asks", "tile") if getattr(ns, name) for arg in (f"--{name}", getattr(ns, name))]
    return sh(ctx, SCRIPT, "propose", "--designs", ns.designs, "--votes", ns.votes, "--round", ns.round, "--n", ns.n,
              "--explore", ns.explore, "--seed", ns.seed, *optional, "--out", ns.out, *rest)


def _map_args(p):
    p.add_argument("--designs", required=True, help="the wall's designs, {id: document}")
    p.add_argument("--votes", help="the wall's votes, to score each neighbourhood")
    p.add_argument("--corpus", required=True, help="the art corpus: flow/ images")
    p.add_argument("--out", required=True, help="the map document for the wall's database")


@verb(noun="art", verb="map", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="lays the wall out as a browsable map of neighbourhoods, for asking for more of one",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="the voting wall's map: designs placed by genes and look, clustered, linked to their nearest",
      args=_map_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/atlas.py",
                             "python/tatbot_art/src/tatbot_art/pyramid.py"), doc="docs/art.md",
      example=("--designs", "/tmp/designs.json", "--corpus", "/tmp/corpus", "--out", "/tmp/map.json"))
def art_map(ctx, ns, rest):
    votes = ["--votes", ns.votes] if ns.votes else []
    return sh(ctx, SCRIPT, "map", "--designs", ns.designs, *votes, "--corpus", ns.corpus, "--out", ns.out, *rest)


def _promote_args(p):
    p.add_argument("--designs", required=True, help="the wall's designs, {id: document}")
    p.add_argument("--votes", required=True, help="the wall's vote documents, {viewer: {v, s}}")
    p.add_argument("--corpus", required=True, help="the art corpus: flow/ images and separations/")
    p.add_argument("--budget", default="40", help="DBV3 separations this pass may spend")
    p.add_argument("--fills", help="comma-separated fills a study tries (default: the contained ones)")
    p.add_argument("--app", help="activated DBV3 Premium 1.6.22; without it the pass is only planned")
    p.add_argument("--out", required=True, help="the pass's work list and tier counts")


@verb(noun="art", verb="promote", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="spends DBV3 time only where votes earned it: kept or starred sketches drawn, kept drawings fill-studied",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="the design pyramid's next pass: draw kept or starred sketches, study kept drawings in every fill",
      args=_promote_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/pyramid.py",
                                 "python/tatbot_art/src/tatbot_art/pipeline.py"), doc="docs/art.md",
      example=("--designs", "/tmp/designs.json", "--votes", "/tmp/votes.json", "--corpus", "/tmp/corpus", "--out",
               "/tmp/promote.json"),
      invariants=("Only votes promote; the budget is shared round-robin across styles.",
                  "A study variant reuses its source's acquisitions and re-acquires only the solid layers."))
def art_promote(ctx, ns, rest):
    args = ["promote", "--designs", ns.designs, "--votes", ns.votes, "--corpus", ns.corpus, "--budget", ns.budget,
            "--out", ns.out]
    for name in ("fills", "app"):
        if value := getattr(ns, name):
            args += [f"--{name}", value]
    return sh(ctx, SCRIPT, *args, *rest)


def _bundle_args(p):
    p.add_argument("ids", nargs="*", help="design ids: separations/<id> in the corpus")
    p.add_argument("--corpus", required=True, help="the art corpus: flow/ images and separations/")
    p.add_argument("--votes", help="the wall's vote documents; adds every starred design")
    p.add_argument("--kept", action="store_true", help="with --votes, also every design with a positive vote total")
    p.add_argument("--designs", help="the wall's designs, {id: document}, for genes and round")
    p.add_argument("--at", action="append", default=[],
                   help="the design's centre on the page, X,Y mm (x right, y toward the top); ID=X,Y poses one "
                        "design, so several share one page (repeatable)")
    p.add_argument("--site", help="passed to tatbot ros compile: constellation target site or mount")
    p.add_argument("--constellation", help="passed to tatbot ros compile: constellation reference JSON")
    p.add_argument("--substrate", default="silicone", choices=SUBSTRATES, help="the render's substrate")
    p.add_argument("--ink-substrate", choices=("silicon_skin", "human_skin"),
                   help="the tatbot-inks/3 substrate (default: the separation's draft)")
    p.add_argument("--one-load", action="store_true",
                   help="give every design the same caps, by their combined line, so none is swapped between them")
    p.add_argument("--out", required=True, help="one directory per design, and bundles.json")


@verb(noun="art", verb="bundle", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="hands a shortlisted design to review and the rig: its layers, inks, program, render, minutes",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="drawn designs as reviewable bundles: the acquired layers, their ink loads, program and render",
      args=_bundle_args, wraps=(*WRAPS, "python/tatbot_art/src/tatbot_art/bundle.py",
                                "python/tatbot_art/src/tatbot_art/acquire.py"), doc="docs/art.md",
      example=("--votes", "/tmp/votes.json", "--corpus", "/tmp/corpus", "--out", "/tmp/bundles"),
      invariants=("No DBV3: a bundle reuses the separation's acquisitions, so a sketch waits for promote.",
                  "Every layer shares one origin on the page; nothing is turned, rescaled or re-acquired.",
                  "Writes files only; drawing stays an explicit tatbot ros draw."))
def art_bundle(ctx, ns, rest):
    args = ["bundle", *ns.ids, "--corpus", ns.corpus, "--substrate", ns.substrate, "--out", ns.out]
    for name in ("votes", "designs", "site", "constellation", "ink_substrate"):
        if value := getattr(ns, name):
            args += [f"--{name.replace('_', '-')}", value]
    for pose in ns.at:
        args.append(f"--at={pose}")   # = keeps a negative X,Y from reading as an option
    for flag in ("kept", "one_load"):
        if getattr(ns, flag):
            args.append(f"--{flag.replace('_', '-')}")
    return sh(ctx, SCRIPT, *args, *rest)


def _decompose_args(p):
    p.add_argument("image", help="source PNG or JPEG image to decompose")
    p.add_argument("--inks", required=True, help="comma-separated catalogue ink ids (2 to 5)")
    p.add_argument("--out", required=True, help="output directory for layers/ and optional jobs/ + acq/")
    p.add_argument("--width-mm", default="60", help="square size in mm when acquiring DBV3 jobs")
    p.add_argument("--app", help="optional DrawingBotV3 path to acquire jobs/ and acq/ per layer")
    p.add_argument("--model", default="gemini-nano-banana-3", help="Gemini model ID")
    p.add_argument("--inkgen-url", help="optional running inkgen HTTP base URL")


@verb(noun="art", verb="decompose", tier=OFFLINE, visibility="public", audience="primary",
      disposition="splits an image into pixel-registered RGBA ink layers via Nano Banana 3",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="native AI layer decomposition into pixel-registered RGBA ink layers (and optional DBV3 jobs)",
      args=_decompose_args, wraps=("scripts/nb3_art.py", "web/inkgen/providers.py"), doc="docs/art.md",
      example=("source.png", "--inks", "dynamic_black,dynamic_blue,dynamic_fire_red", "--out", "/tmp/decomposed"),
      invariants=("Calls the paid Gemini API (or local inkgen) with GEMINI_API_KEY; never commands a robot.",
                  "Writes layers/layerN-<ink>.png and layers/recomposed.png; acquires DBV3 jobs only with --app."))
def art_decompose(ctx, ns, rest):
    args = ["decompose", ns.image, "--inks", ns.inks, "--out", ns.out,
            "--width-mm", ns.width_mm, "--model", ns.model]
    if ns.app:
        args += ["--app", ns.app]
    if ns.inkgen_url:
        args += ["--inkgen-url", ns.inkgen_url]
    return sh(ctx, "scripts/nb3_art.py", *args, *rest)


def _preview_skin_args(p):
    p.add_argument("design", help="source design PNG or JPEG")
    p.add_argument("--photo", help="optional skin/arm photo or 3D SOMA viewport capture; omit for studio preview")
    p.add_argument("--soma-render", action="store_true",
                   help="treat --photo as a 3D SOMA pose render and relight it into a photorealistic studio photo")
    p.add_argument("--site", help="optional 40-site ID or alias from config/body-site-setup-index.json")
    p.add_argument("--width-mm", default="60", help="approximate tattoo width in mm (default 60)")
    p.add_argument("--placement", default="", help="body location phrase (defaults to --site label or inner forearm)")
    p.add_argument("--size", default="1K", choices=("1K", "2K"), help="output resolution (default 1K)")
    p.add_argument("--out", required=True, help="output PNG path")
    p.add_argument("--model", default="gemini-nano-banana-3", help="Gemini model ID")
    p.add_argument("--inkgen-url", help="optional running inkgen HTTP base URL")


@verb(noun="art", verb="preview-skin", tier=OFFLINE, visibility="public", audience="primary",
      disposition="generates a realistic on-skin visual preview of a tattoo design via Nano Banana 3",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="realistic on-skin visual preview (site/pose-aware or SOMA-render-grounded; advisory only)",
      args=_preview_skin_args, wraps=("scripts/nb3_art.py", "web/inkgen/providers.py"), doc="docs/art.md",
      example=("source.png", "--site", "forearm.inner", "--width-mm", "55", "--out", "/tmp/preview.png"),
      invariants=("Advisory visual preview only; web/inkmap and tatbot ros compile own geometry and safety.",
                  "Calls the paid Gemini API (or local inkgen) with GEMINI_API_KEY; never commands a robot."))
def art_preview_skin(ctx, ns, rest):
    args = ["preview-skin", ns.design, "--width-mm", ns.width_mm, "--size", ns.size,
            "--out", ns.out, "--model", ns.model]
    if ns.placement:
        args += ["--placement", ns.placement]
    if ns.site:
        args += ["--site", ns.site]
    if ns.photo:
        args += ["--photo", ns.photo]
    if ns.soma_render:
        args.append("--soma-render")
    if ns.inkgen_url:
        args += ["--inkgen-url", ns.inkgen_url]
    return sh(ctx, "scripts/nb3_art.py", *args, *rest)


def _setup_cards_args(p):
    p.add_argument("--sites", help="comma-separated body-site IDs or aliases from config/body-site-setup-index.json")
    p.add_argument("--all", action="store_true", help="include all 40 sites in config/body-site-setup-index.json")
    p.add_argument("--out", required=True, help="output directory for <site_id>.png and manifest.json")
    p.add_argument("--source-dir", help="optional directory of <site_id>.png SOMA/QA renders to condition on")
    p.add_argument("--style", default="illustration", choices=("illustration", "photo"),
                   help="card visual style (default illustration)")
    p.add_argument("--batch-jsonl", help="write Gemini Batch API JSONL here instead of calling synchronously")
    p.add_argument("--model", default="gemini-nano-banana-3", help="Gemini model ID")


@verb(noun="art", verb="setup-cards", tier=OFFLINE, visibility="public", audience="primary",
      disposition="generates visitor-facing studio setup & sticker cards for the 40-site index via Nano Banana 3",
      effects=("read_files", "write_files", "start_process", "network"),
      summary="visitor studio setup & clear-canvas sticker cards (live or Gemini Batch JSONL; advisory only)",
      args=_setup_cards_args, wraps=("scripts/nb3_art.py", "web/inkgen/providers.py"), doc="docs/art.md",
      example=("--all", "--out", "/tmp/setup-cards", "--batch-jsonl", "/tmp/setup-cards/batch.jsonl"),
      invariants=("Advisory visual guide only; web/kiosk PlacementGuide and config/body-site-setup-index.json own geometry.",
                  "With --batch-jsonl writes a 40-site Batch API JSONL offline with zero API calls."))
def art_setup_cards(ctx, ns, rest):
    args = ["setup-cards", "--out", ns.out, "--style", ns.style, "--model", ns.model]
    if ns.all:
        args.append("--all")
    if ns.sites:
        args += ["--sites", ns.sites]
    if ns.source_dir:
        args += ["--source-dir", ns.source_dir]
    if ns.batch_jsonl:
        args += ["--batch-jsonl", ns.batch_jsonl]
    return sh(ctx, "scripts/nb3_art.py", *args, *rest)


def _studio_scene_args(p):
    p.add_argument("--out", default="config/studio-scene.json", help="output contract JSON path")
    p.add_argument("--check", action="store_true", help="verify config/studio-scene.json is up to date")
    p.add_argument("--assets", action="store_true", help="also rebuild low-poly GLB assets from urdf/ meshes")
    p.add_argument("--empirical-logs", default=None, help="ingest ros-draw logs from DIR into config/body-site-empirical.json")
    p.add_argument("--empirical-out", help="output aggregate JSON path (default: config/body-site-empirical.json)")
    p.add_argument("--empirical-evidence-root", default=None, help="private replay snapshot root, defaults under the run log root")


@verb(noun="art", verb="studio-scene", tier=OFFLINE, visibility="public", audience="advanced",
      disposition="compiles canonical sim2 supports, URDF arm links, palette, lights and GLB assets into config/studio-scene.json",
      effects=("read_files", "write_files", "start_process"),
      summary="compile shared studio-scene contract, fitted supports, and low-poly URDF GLBs for web/inkmap and web/kiosk",
      args=_studio_scene_args, wraps=("scripts/export_studio_scene.py", "scripts/build_studio_assets.py", "scripts/build_pose_supports.py"), doc="docs/art.md",
      example=("--check",),
      invariants=("Reads config/sim2/supports/*.yaml, config/sim2/rig-scene-obstacles.yaml, urdf/*.urdf, config/palette_geometry.json, config/lights.json.",))
def art_studio_scene(ctx, ns, rest):
    args = ["--out", ns.out]
    if ns.assets:
        args.append("--assets")
    if ns.empirical_logs:
        args.extend(["--empirical-logs", ns.empirical_logs])
    if ns.empirical_out:
        args.extend(["--empirical-out", ns.empirical_out])
    if ns.empirical_evidence_root:
        args.extend(["--empirical-evidence-root", ns.empirical_evidence_root])
    if ns.check:
        args.append("--check")
    return sh(ctx, "scripts/export_studio_scene.py", *args, *rest)
