"""track — offline tracker replay and scoring."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from tatbot_cli.registry import OFFLINE, REMOTE, Plan, declare_noun, verb

declare_noun("track", "development", "offline wrist tracker replay, status and scoring")

# Exact non-dense pins for --no-dense runs (matches vision.py and scripts/tests/requirements.txt).
_NO_DENSE_PINS = ("numpy==2.5.3", "opencv-python-headless==5.0.0.93", "pyyaml==6.0.3")
# The page filter's replay imports the stack's transforms, which need scipy (the simulator lock's version).
_SCIPY_PIN = "scipy==1.18.1"


def _replay_args(p) -> None:
    p.add_argument("runs", nargs="+", help="ros-draw run copy directories (track/, track.jsonl, events.jsonl or run.jsonl)")
    p.add_argument("--out", required=True, help="output directory for readings.jsonl and scoreboard.json")
    p.add_argument("--surface", help="context surface (config/substrates.yaml)")
    p.add_argument("--site", help="context body site or mount")
    p.add_argument("--contact", choices=("hover", "ink", "probe"), help="context contact")
    p.add_argument("--tool", default=None, help="fallback tool kind or unspecified")
    p.add_argument("--run-context", nargs=2, action="append", metavar=("RUN", "FIELD=VALUE"),
                        help="context fallback for one input basename (repeatable)")
    p.add_argument("--no-dense", action="store_true", help="skip learned dense matchers (torch/kornia not required)")
    p.add_argument("--hide-print", action="store_true", help="inpaint print, tags and ink before dense matching")
    p.add_argument("--cache-dir", default=None, help="directory for cached model weights (default: PyTorch hub cache)")
    p.add_argument("--fp16", action="store_true", help="use CUDA FP16 autocast for LoFTR")
    p.add_argument("--device", default=None, help="torch device for dense matching (default: cuda if available)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for RANSAC")
    p.add_argument("--python", default=None, help="use an existing Python environment (including CUDA torch)")


def _forward_args(ns) -> list[str]:
    argv = [*ns.runs, "--out", ns.out, "--seed", str(ns.seed)]
    for flag, val in (("--surface", ns.surface), ("--site", ns.site), ("--contact", ns.contact),
                      ("--tool", ns.tool),
                      ("--cache-dir", ns.cache_dir), ("--device", ns.device)):
        if val is not None:
            argv.extend((flag, val))
    for name, assignment in ns.run_context or ():
        argv.extend(("--run-context", name, assignment))
    if ns.no_dense:
        argv.append("--no-dense")
    if ns.fp16:
        argv.append("--fp16")
    if ns.hide_print:
        argv.append("--hide-print")
    return argv


def _replay_effects(effects, ns, rest):
    if ns.no_dense:
        effects.discard("network")
    return effects


@verb(
    refine_effects=_replay_effects,
    effects=("read_files", "write_files", "start_process", "network"),
    visibility="public",
    noun="track",
    verb="replay",
    tier=OFFLINE,
    summary="replay stored wrist frames through offline trackers and write reading rows and a scoreboard",
    wraps=("scripts/vision/track_replay.py",),
    args=_replay_args,
    example=("/tmp/run-copy", "--out", "/tmp/track-replay-out"),
    doc="docs/vision.md#tracker-replay",
    invariants=(
        "Writes validated tatbot.track-reading/1 rows for catalogued replay trackers (skin_dense, tattoo_ink_dense, skin_sift) to <out>/readings.jsonl.",
        "Writes pairwise per-axis sigmas and tri-variance own-error estimates (including tags1 and print baselines) to <out>/scoreboard.json.",
        "torch and kornia stay in the optional group scripts/vision/requirements-track-replay.txt; --no-dense runs without them.",
    ),
)
def track_replay(ctx, ns, rest):
    if Path(ns.out).resolve().is_relative_to(ctx.repo.resolve()):
        raise ValueError("--out must be outside the checkout")
    script = ctx.path("scripts/vision/track_replay.py")
    forwarded = _forward_args(ns)
    if ns.python:
        return Plan(argv=[ns.python, script, *forwarded])
    if ns.no_dense:
        uv_with = [token for pin in _NO_DENSE_PINS for token in ("--with", pin)]
        return Plan(
            argv=["uv", "run", "--no-project", "--python", "3.12", *uv_with, "python", script, *forwarded],
            notes=["--no-dense runs with numpy, OpenCV and PyYAML only (no torch or kornia)"],
        )
    reqs = ctx.path("scripts/vision/requirements-track-replay.txt")
    return Plan(
        argv=["uv", "run", "--no-project", "--python", "3.12", "--find-links",
              "https://download.pytorch.org/whl/cpu/torch/", "--with-requirements", reqs, "python", script, *forwarded],
        notes=[
            "uses optional hash-pinned replay group (scripts/vision/requirements-track-replay.txt); "
            "first dense run fetches digest-verified LoFTR outdoor weights into the cache"
        ],
    )


def _filter_replay_args(p) -> None:
    p.add_argument("runs", nargs="+", help="ros-draw run copies (track.jsonl, ledger.jsonl, program.json, run.jsonl or events.jsonl)")
    p.add_argument("--out", required=True, help="output directory for filter-replay.json (outside the checkout)")
    p.add_argument("--motions", action="append", help="a relative tracker's reading rows, e.g. track replay's readings.jsonl (repeatable)")
    p.add_argument("--frames", action="store_true", help="match each anchor's stored frame to the later ones here (torch/kornia)")
    p.add_argument("--gauge", action="append", metavar="[CAMERA=]FILE",
                   help="a camera's wrist-gauge calibration holding axis_cam; bare, the session camera's")
    p.add_argument("--camera", help="the session camera's role, for a copy that does not state it")
    p.add_argument("--tip", choices=("prefix", "file", "run"), default=None,
                   help="the pen tip in the camera: fitted to the readings logged up to the first anchor and frozen "
                        "(default), the calibration file's, or fitted to the whole run (not held out)")
    p.add_argument("--tracker", default=None, help="the tracker whose motions carry the print (default: skin_dense, the only one --frames makes)")
    p.add_argument("--reset", choices=("move", "setup"), default=None,
                   help="a new anchor at every set-up and recorded move (default), or at set-ups alone")
    p.add_argument("--max-hops", type=int, default=None, help="the most motions chained from an anchor to a frame (default: 1)")
    p.add_argument("--min-matches", type=int, default=None, help="the least agreeing matches of a motion taken (default: 60)")
    p.add_argument("--good", type=int, default=None, help="the least markers of a reading scored as good (default: 4)")
    p.add_argument("--filter", default=None, help="PageFilter keywords as JSON over the run's own")
    p.add_argument("--dev", default=None, help="another checkout whose page filter and replay to run (a historical revision)")
    p.add_argument("--seed", type=int, default=None, help="RANSAC seed with --frames, each pair on its own stream of it (default: 0)")
    p.add_argument("--hide-print", action="store_true", help="with --frames, inpaint print, tags and ink before matching")
    p.add_argument("--device", default=None, help="torch device with --frames")
    p.add_argument("--cache-dir", default=None, help="model weights cache with --frames")
    p.add_argument("--python", default=None, help="use an existing Python environment (including CUDA torch)")


def _filter_replay_effects(effects, ns, rest):
    if not ns.frames:
        effects.discard("network")
    return effects


@verb(
    refine_effects=_filter_replay_effects,
    effects=("read_files", "write_files", "start_process", "network"),
    noun="track",
    verb="filter-replay",
    tier=OFFLINE,
    audience="experimental",
    disposition="scores a relative tracker through the page filter's replay on finished run copies",
    summary="replay the page filter on a print read once a set-up and carried by a relative tracker's motions",
    wraps=("scripts/vision/track_filter_replay.py",),
    args=_filter_replay_args,
    example=("/tmp/run-copy", "--motions", "/tmp/track-replay-out/readings.jsonl", "--out", "/tmp/filter-replay-out"),
    doc="docs/vision.md#page-filter-replay",
    invariants=(
        "Each stop's tag reading is predicted from the filter and the page's follow as both stood before that stop's earliest reading.",
        "A stop's stored frame is its final capture's row of track.jsonl by its place, never by the pose it fitted.",
        "The session camera is the one the copy states or --camera names, never a motions or star file's.",
        "A print pose is carried only from the first stored tag reading after a set-up or, by default, a recorded move.",
        "By default no reading logged after a camera's first anchor moves the pen tip its made readings use.",
        "A motion is used on one run copy only, and never on frames of a camera other than its own.",
        "A motion is bound to the two captures it names and used forward in the order they were taken in.",
        "filter-replay.json records the OpenCV version that ran and the one behind each motions file.",
    ),
)
def track_filter_replay(ctx, ns, rest):
    if Path(ns.out).resolve().is_relative_to(ctx.repo.resolve()):
        raise ValueError("--out must be outside the checkout")
    script = ctx.path("scripts/vision/track_filter_replay.py")
    argv = [*ns.runs, "--out", ns.out]
    for flag in ("motions", "gauge"):
        for value in getattr(ns, flag) or ():
            argv.extend((f"--{flag}", value))
    for flag in ("camera", "tip", "tracker", "reset", "max_hops", "min_matches", "good", "filter", "dev", "seed", "device",
                 "cache_dir"):
        value = getattr(ns, flag)
        if value is not None:
            argv.extend(("--" + flag.replace("_", "-"), str(value)))
    argv.extend(flag for flag, on in (("--frames", ns.frames), ("--hide-print", ns.hide_print)) if on)
    if ns.python:
        return Plan(argv=[ns.python, script, *argv])
    if ns.frames:
        reqs = ctx.path("scripts/vision/requirements-track-replay.txt")
        return Plan(argv=["uv", "run", "--no-project", "--python", "3.12", "--find-links",
                          "https://download.pytorch.org/whl/cpu/torch/", "--with-requirements", reqs,
                          "--with", _SCIPY_PIN, "python", script, *argv],
                    notes=["--frames matches with the optional hash-pinned replay group, as track replay does"])
    uv_with = [token for pin in (*_NO_DENSE_PINS, _SCIPY_PIN) for token in ("--with", pin)]
    return Plan(argv=["uv", "run", "--no-project", "--python", "3.12", *uv_with, "python", script, *argv])


def _sources_args(p) -> None:
    p.add_argument("runs", nargs="+", help="ros-draw run copies holding track/constellation.jsonl")
    p.add_argument("--solves", type=int, default=150, help="the most solves made again, spread over each run (default: 150)")


@verb(
    effects=("read_files", "start_process"),
    noun="track",
    verb="sources",
    tier=OFFLINE,
    audience="experimental",
    disposition="measures the evidence for page.track.curved_weight from finished draws",
    summary="compare the overhead's two sticker readers, the tag detector and the curved-sticker model, on finished draws",
    wraps=("scripts/vision/track_sources.py",),
    args=_sources_args,
    example=("/tmp/run-copy",),
    doc="docs/tracking.md#two-readers-of-one-sticker",
    invariants=(
        "Each sticker is predicted by its solve made again without either reader's reading of it.",
        "Both readers are compared on the stickers both read, against one prediction.",
    ),
)
def track_sources(ctx, ns, rest):
    uv_with = [token for pin in (*_NO_DENSE_PINS, _SCIPY_PIN) for token in ("--with", pin)]
    return Plan(argv=["uv", "run", "--no-project", "--python", "3.12", *uv_with, "python",
                      ctx.path("scripts/vision/track_sources.py"), *ns.runs, "--solves", str(ns.solves)])


def _status_args(p) -> None:
    p.add_argument("--surface", help="context surface (config/substrates.yaml)")
    p.add_argument("--site", help="context body site or mount")
    p.add_argument("--contact", choices=("hover", "ink", "probe"), help="context contact")
    p.add_argument("--tool", default=None, help="tool datasheet kind")
    p.add_argument("--sim", action="store_true", help="resolve with simulator evidence enabled")


@verb(
    effects=("read_files",),
    visibility="public",
    native=True,
    output="json",
    noun="track",
    verb="status",
    tier=OFFLINE,
    summary="show the resolved tracking context, profile rule, and per-tracker mode",
    args=_status_args,
    example=(),
    doc="docs/vision.md#tracker-catalogue",
    invariants=("Read-only: resolves config/tracking-profiles.yaml against config/trackers.yaml without hardware.",),
)
def track_status(ctx, ns, rest):
    import tracker_catalogue as catalogue

    context = catalogue.workspace_context(
        ctx.repo,
        surface=ns.surface,
        site=ns.site,
        contact=ns.contact,
        tool=ns.tool,
    )
    profiles = catalogue.load_profiles(simulator=ns.sim)
    modes, rule = profiles.resolve(context)
    payload = {
        "context": dataclasses.asdict(context),
        "rule": rule.name,
        "simulator": bool(ns.sim),
        "modes": {
            name: {
                "mode": modes[name],
                "measures": profiles.trackers[name].measures,
                "evidence": profiles.trackers[name].evidence_for(context),
            }
            for name in sorted(modes)
        },
    }
    if ctx.json:
        print(json.dumps(payload, indent=2))
        return 0
    lines = [
        f"context: surface={context.surface} site={context.site} contact={context.contact} "
        f"tool={context.tool or 'unspecified'}",
        f"rule:    {rule.name} ({'simulator' if ns.sim else 'rig'})",
    ]
    for name, info in payload["modes"].items():
        ev = info["evidence"] or "baseline/none"
        lines.append(f"  {name:<18s} {info['mode']:<7s} ({info['measures']}, evidence={ev})")
    print("\n".join(lines))
    return 0


def _shadow_args(p):
    p.add_argument("--out", help="product directory root on the GPU owner (leaves source logs read-only)")
    p.add_argument("run_id", help="exact finished ros-draw run ID")
    p.add_argument("--python", help="CUDA replay interpreter on the GPU owner (default: ~/.venvs/tatbot-track-replay/bin/python)")
    p.add_argument("--seed", type=int, default=0, help="RANSAC seed")
    p.add_argument("--surface", help="legacy substrate fallback (default: unknown)")
    p.add_argument("--site", help="legacy body site or mount (default: unknown)")
    p.add_argument("--contact", choices=("hover", "ink", "probe"), help="contact fallback for ambiguous programs")
    p.add_argument("--tool", help="legacy tool kind fallback (default: unspecified)")


@verb(noun="track", verb="shadow", tier=REMOTE, role="ci-general", auto_hop=True,
      effects=("read_files", "write_files", "start_process", "network", "remote_exec", "remote_write", "gpu"),
      visibility="public", audience="experimental", disposition="scores shadow trackers on completed rig recordings",
      summary="score a finished draw’s stored wrist frames on the GPU owner and publish shadow readings to its log",
      wraps=("scripts/vision/track_shadow.py",), args=_shadow_args, example=("run-id",),
      doc="docs/vision.md#post-run-shadow",
      invariants=("Only a finished ros-draw log is eligible. An active draw or another shadow refuses.",
                  "One rate-capped rsync fetches the replay inputs. Temporary frame copies expire on exit.",
                  "Repeating the same replay returns the existing rows and summary."))
def track_shadow(ctx, ns, rest):
    argv = ["python3", ctx.path("scripts/vision/track_shadow.py"), ns.run_id, "--seed", str(ns.seed)]
    for field in ("out", "python", "surface", "site", "contact", "tool"):
        value = getattr(ns, field)
        if value is not None:
            argv.extend(["--" + field, value])
    return Plan(argv=argv)


def _overhead_replay_args(p) -> None:
    p.add_argument("burst", help="directory containing intrinsics.npz and f*.npz overhead RGB-D frames")
    p.add_argument("--out", required=True, help="output directory for readings.jsonl and scoreboard.json (outside the checkout)")
    p.add_argument("--model-dir", required=True, help="directory containing pinned mediapipe-face-v1 model files")
    p.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="fractional workspace crop [0..1]")
    p.add_argument("--surface", default="silicon_skin", help="context surface (config/substrates.yaml)")
    p.add_argument("--site", default="scalp", help="context body site")
    p.add_argument("--contact", choices=("hover", "ink", "probe"), default="hover", help="context contact")
    p.add_argument("--python", default=None, help="use an existing Python environment with mediapipe installed")


@verb(
    noun="track",
    verb="overhead-replay",
    tier=OFFLINE,
    effects=("read_files", "write_files", "start_process"),
    visibility="public",
    audience="experimental",
    disposition="replays overhead RGB-D captures through head_observer.py",
    summary="replay recorded overhead RGB-D frames through the head-pose observer and score stability",
    wraps=("scripts/vision/overhead_replay.py",),
    args=_overhead_replay_args,
    example=("/tmp/head-burst", "--model-dir", "~/.local/share/tatbot/models/mediapipe-face-v1", "--out", "/tmp/head-replay"),
    doc="docs/vision.md#tracker-replay",
    invariants=(
        "Writes validated tatbot.track-reading/1 rows (measures=head_pose) to <out>/readings.jsonl.",
        "Writes detection rate and stationary 3D translation/rotation jitter to <out>/scoreboard.json.",
    ),
)
def track_overhead_replay(ctx, ns, rest):
    if Path(ns.out).resolve().is_relative_to(ctx.repo.resolve()):
        raise ValueError("--out must be outside the checkout")
    script = ctx.path("scripts/vision/overhead_replay.py")
    forwarded = [ns.burst, "--out", ns.out, "--model-dir", ns.model_dir,
                 "--surface", ns.surface, "--site", ns.site, "--contact", ns.contact]
    if ns.roi is not None:
        forwarded.extend(["--roi", *(str(v) for v in ns.roi)])
    if ns.python:
        return Plan(argv=[ns.python, script, *forwarded])
    reqs = ctx.path("scripts/vision/requirements-head.txt")
    return Plan(argv=["uv", "run", "--no-project", "--python", "3.12",
                      "--with-requirements", reqs, "--with", "pyyaml",
                      "python", script, *forwarded])
