"""ros — the ROS 2 drawing stack (ros/README.md): deploy, run and drive it on the node owning `ros`.

Every verb execs one backend, scripts/lib/tatbot_cli/tatbot_ros.py, from this checkout. The
backend resolves the `ros` role owner in config/nodes.json and acts there over ssh inside
~/tatbot-ros (never that node's own git checkout), or locally on the owner. So these verbs declare
no role and never hop. A sim lane (`up --hardware sim`, or TATBOT_ROS_LANE for every verb) resolves
the `ros-sim` role's owner instead and runs the stack in a container there, never on the ros node.
"""

from __future__ import annotations

from tatbot_cli.arguments import decimal_token, positive_count
from tatbot_cli.registry import MOTION_AUTO, OFFLINE, REMOTE, SENSOR, verb
from tatbot_cli.verbs._common import py

BACKEND = "scripts/lib/tatbot_cli/tatbot_ros.py"
DOC = "ros/README.md"
WRAPS = (BACKEND, 'scripts/lib/drawing_python.sh', 'scripts/lib/drawing_python.py',
         'ros/tatbot_bringup/scripts/env.sh.in')


def _backend(ctx, name, *args):
    plan = py(ctx, BACKEND, name, *args)
    if ctx.dry_run:
        plan.notes.extend(_backend_plan(ctx, [name, *args]))
    return plan


def _backend_plan(ctx, argv: list[str]) -> list[str]:
    """The backend's own `--dry-run`, in process: every ssh, rsync and colcon command it would run on the
    ros node (TATBOT_ROS_ROOT / _DOMAIN / _PORT select a parallel workspace there)."""
    import contextlib
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("tatbot_ros_backend", ctx.path(BACKEND))
    module = importlib.util.module_from_spec(spec)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            spec.loader.exec_module(module)
            code = module.main(["--dry-run", *argv])
        except SystemExit as exc:  # argparse
            code = exc.code
    lines = [f"plan   {line}" for line in out.getvalue().splitlines() if line.strip()]
    return lines + ([f"the backend's dry run exits {code}"] if code else [])


def _place(p) -> None:
    p.add_argument("--at", metavar="X,Y", help="put the canvas centre here, mm in the page frame (x right, y toward the "
                                               "top of the print; write --at=-15,42 for a negative x)")
    p.add_argument("--width", metavar="MM", help="assert acquired canvas width in mm; regenerate to resize")
    p.add_argument("--stencil", metavar="DIR", help="the generated print it is drawn on (its directory): place the "
                                                    "artwork inside that print's clear centre, not the nominal page's")


def _cartridge_args(p):
    p.add_argument("action", choices=("status", "fit"),
                   help="status: the fitted cartridge, how its tip stands, what the station touch and wrist gauges "
                        "were measured with, and what to measure next; fit: record the cartridge now in the mount")
    p.add_argument("tool", nargs="?", default="", help="fit: its datasheet in config/tools/ (tatbot tool list)")
    p.add_argument("--instance", default="", help="fit: a label for this physical cartridge, kept with it")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "stop_process", "autonomous_motion"),
      noun="ros", verb="cartridge", tier=REMOTE, args=_cartridge_args, wraps=(*WRAPS, "scripts/lib/tatbot_cli/ros_cartridge.py"),
      output="json", doc=DOC, example=("fit", "lutin-5rl-mast"),
      summary="record the cartridge in an arm's mount on the ROS owner, starting at its type's last measured tip or "
              "its datasheet's nominal, or show it and what was measured with it",
      invariants=("Writes the owner's calib/cartridge-<arm>.json, which deploy never touches, over "
                  "config/workspace.yaml's tool and tip: no commit, land or deploy.",
                  "fit restarts a running stack with its own flags so it plans with the cartridge, its arms landed "
                  "first, when the tool, its tip, or a wrist gauge changed (a fresh cartridge of the fitted type keeps "
                  "its type's tip and the stack keeps running); refused (exit 6) while a draw, touch or calibration runs there.",
                  "Measures nothing: status names the calibrations a fresh cartridge still needs, `calib cartridge` "
                  "after a swap to a type the arm has measured (or nothing when fit restored a stored calibration)."))
def ros_cartridge(ctx, ns, rest):
    flags = [*(["--instance", ns.instance] if ns.instance else []), *(["--json"] if ctx.json else [])]
    return _backend(ctx, "cartridge", ns.action, *([ns.tool] if ns.tool else []), *flags, *rest)


def _palette_args(p):
    p.add_argument('action', choices=('status', 'load'))
    p.add_argument('caps', nargs='*', metavar='SLOT=INK', help='catalog ink ID, none (empty), absent, or unknown')
    p.add_argument('--level-mm', action='append', default=[], metavar='SLOT=HEIGHT',
                   help='measured ink-level lower bound above the inner cap floor, mm; required for each declared ink (the rinse cup, filled to its holder\'s tag, has a standard one)')


@verb(effects=('read_files', 'network', 'remote_exec', 'remote_write'), noun='ros', verb='palette', tier=REMOTE,
      args=_palette_args, output='json', wraps=(*WRAPS, 'scripts/lib/tatbot_cli/ros_palette.py'), doc=DOC,
      example=('load', 'M1=nighthawk_black', '--level-mm', 'M1=6'),
      summary="read or declare what each palette cap holds and its measured ink level, on the ROS owner",
      invariants=("Writes the owner's config/palette_load.yaml, which deploy leaves alone; a dip reads its level.",
                  "Moves nothing and estimates no volume."))
def ros_palette(ctx, ns, rest):
    flags = [part for value in ns.level_mm for part in ('--level-mm', value)]
    return _backend(ctx, 'palette', ns.action, *ns.caps, *flags, *rest)


def _place_flags(ns) -> list[str]:
    return [f"--{name}={value}" for name in ("at", "width", "stencil") if (value := getattr(ns, name, None))]


def _flags(ns, pairs) -> list[str]:
    out: list[str] = []
    for dest, flag in pairs:
        value = getattr(ns, dest, None)
        if isinstance(value, bool):
            if value:
                out.append(flag)
        elif value is not None:
            out += [flag, str(value)]
    return out


def _deploy_args(p):
    p.add_argument("--no-build", action="store_true", help="sync files only; skip the incremental colcon build")
    p.add_argument("--units", action="store_true", help="also (re)install the systemd units (sudo on the ros node)")
    p.add_argument("--clean", action="store_true", help="drop build/ and install/ first (a full rebuild)")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "environment_setup", "stop_process",
               "autonomous_motion"), noun="ros", verb="deploy",
      tier=REMOTE, args=_deploy_args, wraps=WRAPS, doc=DOC, example=("--no-build",),
      summary="sync this checkout's ros/, config/, urdf/ and scripts/ to the ros node's ~/tatbot-ros and colcon-build there",
      invariants=("Never touches the ros node's own git checkout.",
                  "A build of tatbot_interfaces, or a clean one, first lands and stops a running stack (as down), refused (exit 6) while a draw, touch or calibration runs there.",
                  "Copies the adopted arm registrations; writes no tracked config.",
                  "Never starts or restarts the stack (tatbot ros up does); it lands and stops one only before a "
                  "build it could no longer reach afterwards."))
def ros_deploy(ctx, ns, rest):
    return _backend(ctx, "deploy", *_flags(ns, (("no_build", "--no-build"), ("units", "--units"), ("clean", "--clean"))), *rest)


def _up_args(p):
    p.add_argument("--hardware", choices=("mock", "fake", "real", "sim"),
                   help="default: stack.yaml hardware (mock); sim: the sim lane TATBOT_ROS_LANE (required) on the "
                        "ros-sim owner, stepped by the sim server")
    p.add_argument("--config", metavar="STACK_YAML",
                   help="hardware sim: the run's stack.yaml (with the sim overlay), an absolute path on the ros-sim owner")
    p.add_argument("--estop", choices=("none", "serial", "udp"), help="e-stop source; default: stack.yaml estop.source")
    p.add_argument("--relay-addr", metavar="ADDR", help="udp: the relay's source address (default: role estop-relay `lan`)")
    p.add_argument("--page", choices=("stencil", "fixed", "constellation"), help="page source; default: stack.yaml page.source")
    p.add_argument("--pattern", metavar="ID", help="the print to draw on, installed on the ros node: its pattern id or "
                                                   "the hex digits its sheet prints; default: stack.yaml page.pattern_id")
    p.add_argument("--no-touch", action="store_true", help="skip the page touches at run start")
    p.add_argument("--rerun", action="store_true",
                   help="request the fleet viewer bridge if its SDK is available (enabled by default on "
                        "production, opt-in for other ROS roots, unavailable on sim lanes)")
    p.add_argument("--hold", action="store_true", help="restart a running stack without landing its arms first")
    p.add_argument("--probe", action="store_true",
                   help="read the station probe's PRB1 frames (from role estop-relay `lan`), so GUARD_PROBE can arm")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "start_process", "stop_process"), noun="ros",
      verb="up", tier=REMOTE, args=_up_args, wraps=WRAPS, doc=DOC, example=("--hardware", "mock"),
      summary="(re)start the stack on the ros node: router, controller_manager at 400 Hz, controllers, bridge, session",
      invariants=("--hardware real connects to the configured xArm.",
                  "--hardware sim runs on the ros-sim owner in a container, never on the ros node, and refuses "
                  "(exit 6) while CI runs there or its lane is up.",
                  "A running stack lands every arm that has not landed before the restart, unless --hold.",
                  "A running stack whose arms do not answer (no SafetyState) is refused, exit 3, while a driver may hold an arm, unless --hold.",
                  "The driver takes the exclusive arm-driver lock.",
                  "The e-stop source is configuration: none, serial or udp."))
def ros_up(ctx, ns, rest):
    return _backend(ctx, "up", *_flags(ns, (("hardware", "--hardware"), ("config", "--config"), ("estop", "--estop"),
                                            ("relay_addr", "--relay-addr"),
                                            ("page", "--page"), ("pattern", "--pattern"),
                                            ("no_touch", "--no-touch"),
                                            ("rerun", "--rerun"), ("hold", "--hold"), ("probe", "--probe"))), *rest)


def _down_args(p):
    p.add_argument("--router", action="store_true", help="also stop the ROS router")
    p.add_argument("--hold", action="store_true", help="stop without landing the arms first")


@verb(effects=("network", "remote_exec", "stop_process", "autonomous_motion"), noun="ros", verb="down", tier=REMOTE,
      args=_down_args, wraps=WRAPS, doc=DOC, example=(),
      summary="land every arm that has not landed, then stop the stack on the ros node",
      invariants=("An arm that has not landed can drop when its driver exits, so down lands it first unless --hold.",
                  "A landing that fails leaves the stack up and holding.",
                  "A running stack whose arms do not answer is refused, exit 3, while a driver may hold an arm, unless --hold."))
def ros_down(ctx, ns, rest):
    return _backend(ctx, "down", *_flags(ns, (("router", "--router"), ("hold", "--hold"))), *rest)


@verb(effects=("read_files", "network", "remote_exec", "sensor_read"), noun="ros", verb="status", tier=SENSOR,
      output="json", wraps=WRAPS, doc=DOC, example=(),
      summary="units, controllers, each arm's safety state, the page pose age and the newest run")
def ros_status(ctx, ns, rest):
    return _backend(ctx, "status", *(["--json"] if ctx.json else []), *rest)


def _page_args(p):
    p.add_argument("--seconds", type=float, default=5.0, help="how long to watch the tracker (default 5)")


@verb(effects=("network", "remote_exec", "sensor_read"), noun="ros", verb="page", tier=SENSOR, args=_page_args,
      output="json", wraps=WRAPS, doc=DOC, example=("--seconds", "10"),
      summary="the stencil page as the overhead tracker sees it now: measured or lost, its pose in the arm's base, "
              "and how far it stands from the page the newest set-up placed; moves nothing")
def ros_page(ctx, ns, rest):
    return _backend(ctx, "page", "--seconds", str(ns.seconds), *(["--json"] if ctx.json else []),
                    *rest)


def _station_args(p):
    p.add_argument("--against", default="",
                   help="an earlier ros-station run id or station.json on the ros node: exit 1 when the station moved")


@verb(effects=("network", "remote_exec", "sensor_read", "write_files"), noun="ros", verb="station", tier=SENSOR,
      args=_station_args, wraps=WRAPS, doc=DOC, example=(),
      summary="the station in an arm's frame, measured now from the palette's tag, never a stored pose")
def ros_station(ctx, ns, rest):
    return _backend(ctx, "station", *(["--against", ns.against] if ns.against else []), *rest)


def _register_args(p):
    p.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"),
                   help="the hold grid's centre in <arm>/base_link, m (default the configured page's)")
    p.add_argument("--table-z", dest="table_z", type=float, help="the table's height in <arm>/base_link, m")
    p.add_argument("--spread", type=float, help="the hold grid's half-width, m (default 0.07)")
    p.add_argument("--heights", type=float, nargs="+", help="tool heights over the table, m (default 0.12 0.17)")
    p.add_argument("--max-holds", dest="max_holds", type=int, default=0, help="stop after this many holds")
    p.add_argument("--prior", default="",
                   help="rest (the wrist tags the D555 sees at the arm's current pose; moves nothing) or an earlier "
                        "ros-register run id, whose camera plans upright holds for what they measure of the camera, "
                        "the tags' seat and the model's declared joint offsets")
    p.add_argument("--holds", type=int, default=0, help="with --prior: how many holds to plan (default 27)")
    p.add_argument("--adopt", action="store_true",
                   help="install a result that passes its gates on the ros node and restart the D555 owner")
    p.add_argument("--plan-only", dest="plan_only", action="store_true",
                   help="reach-check the holds and move nothing")


@verb(effects=("network", "remote_exec", "autonomous_motion", "sensor_read", "write_files"), noun="ros", verb="register",
      tier=MOTION_AUTO, args=_register_args, wraps=WRAPS, doc=DOC, example=("--adopt",),
      summary="register an arm to the overhead D555: wrist-tag holds the stack drives, one PnP, gated adoption",
      invariants=("The D555's colour optical frame is the world; the bundle holds its native optics at identity.",
                  "Each hold is a Touch MODE_MOVE with no guard; the arm lands at the end.",
                  "--adopt refuses a fit that fails its gates: holds, per-tag holds, corner residuals, hold-out."))
def ros_register(ctx, ns, rest):
    flags = [f"{flag}={value}" for flag, value in (("--table-z", ns.table_z), ("--spread", ns.spread))
             if value is not None]
    flags += [part for flag, value in (("--max-holds", ns.max_holds or None), ("--prior", ns.prior or None),
                                       ("--holds", ns.holds or None)) if value is not None
              for part in (flag, str(value))]
    if ns.center:
        flags += ["--center", *map(decimal_token, ns.center)]
    if ns.heights:
        flags += ["--heights", *map(decimal_token, ns.heights)]
    return _backend(ctx, "register", *flags, *(["--adopt"] if ns.adopt else []),
                    *(["--plan-only"] if ns.plan_only else []), *rest)


def _wait_arg(p, what: str):
    p.add_argument("--wait", nargs="?", const="", metavar="S",
                   help=f"read only: wait for the newest {what} from this computer to end or to hold for a person, at "
                        "most S seconds (default 540, under a ten-minute tool timeout), a line per step; exits with "
                        "the run's code once it ended, 6 while it runs on (held or not)")


def _wait_flags(ctx, ns) -> list[str]:
    """`--wait`, with the seconds when given (the backend's WAIT_S otherwise)."""
    return ["--wait" + (f"={ns.wait}" if ns.wait else ""), *(["--json"] if ctx.json else [])]


PROGRESS_OUTPUT_MODES = {"default": "text", "--progress": "json", "--wait": "json"}


def _wait_progress_output(ns, rest) -> str:
    return "json" if ns is not None and (ns.progress or ns.wait is not None) else "text"


def _setup_args(p):
    p.add_argument("--hardware", choices=("mock", "fake", "real"), help="default: stack.yaml hardware (mock)")
    p.add_argument("--estop", choices=("none", "serial", "udp"), help="e-stop source; default: stack.yaml estop.source")
    p.add_argument("--relay-addr", metavar="ADDR", help="udp: the relay's source address (default: role estop-relay `lan`)")
    p.add_argument("--pattern", metavar="ID", help="the print on the skin, installed on the ros node; default: "
                                                   "stack.yaml page.pattern_id")
    p.add_argument("--rerun", action="store_true",
                   help="request the fleet viewer bridge if its SDK is available (enabled by default on "
                        "production, opt-in for other ROS roots, unavailable on sim lanes)")
    p.add_argument("--detach", action="store_true",
                   help="watch startup (up to 45 s) then return instead of following its log (it always runs in its "
                        "own session, so a closed terminal or an agent's tool timeout cannot stop it partway); "
                        "--wait follows it")
    p.add_argument("--from", dest="start", choices=("register", "overhead", "station", "height", "gauge", "page"),
                   help="resume at this step (a failed setup prints which); earlier steps keep what they measured")
    p.add_argument("--heading-deg", dest="heading_deg", type=float,
                   help="the station touch's tool heading, which every dip and rinse then takes; default: calib "
                        "run's pick, the most caps dipped clear and then the widest clearance of the overhead post "
                        "and the station")
    p.add_argument("--progress", action="store_true",
                   help="read only: the newest setup from this computer, running or finished, in a few lines")
    _wait_arg(p, "setup")


@verb(effects=("network", "remote_exec", "remote_write", "autonomous_motion", "sensor_read", "write_files",
               "start_process", "stop_process"), noun="ros", verb="setup", tier=MOTION_AUTO, args=_setup_args,
      select_output=_wait_progress_output, output_modes=PROGRESS_OUTPUT_MODES, output="json",
      wraps=WRAPS, doc=DOC, example=("--hardware", "real", "--estop", "udp"),
      summary="measure an arm, the D555, the palette and the stencil afresh after setting the rig up: register, "
              "the D555 again through the wrist, station touch, page set-up, then land",
      invariants=("Nothing from an earlier layout is assumed: the registration's holds are planned from the tags the "
                  "D555 sees at rest.",
                  "The registration kept is the wrist camera's (calib overhead), not the tags', and is kept on this "
                  "node too, so the next deploy carries it.",
                  "A stack running an older commit of this checkout is deployed from it first (tatbot ros deploy, "
                  "its build included); one running a commit this checkout lacks is left as it is.",
                  "Each step stops the setup when it fails, except a gauge refusal (exit 3), which keeps the installed "
                  "gauge; the arm lands either way."))
def ros_setup(ctx, ns, rest):
    if ns.progress:
        return _backend(ctx, "setup", "--progress", *(["--json"] if ctx.json else []), *rest)
    if ns.wait is not None:
        return _backend(ctx, "setup", *_wait_flags(ctx, ns), *rest)
    return _backend(ctx, "setup", *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []),
                    *_flags(ns, (("hardware", "--hardware"), ("estop", "--estop"), ("relay_addr", "--relay-addr"),
                                 ("pattern", "--pattern"), ("rerun", "--rerun"),
                                 ("start", "--from"))),
                    *([f"--heading-deg={ns.heading_deg:g}"] if ns.heading_deg is not None else []),
                    *(["--detach"] if ns.detach else []), *rest)


def _chain_args(p):
    p.add_argument("runs", nargs="+", help="ros-register run ids on the ros node, all of one arm, pooled")


@verb(effects=("read_files", "write_files", "network", "remote_exec"), noun="ros", verb="chain", tier=OFFLINE,
      args=_chain_args, wraps=WRAPS, doc=DOC, example=("<run-id>", "<run-id>"),
      summary="what an arm's registrations leave: the wrist tags' seat and the joints' offsets, scored held out",
      invariants=("Nothing moves and nothing is adopted: chain.json and a wrist layout candidate go to its run log.",
                  "A model is scored on runs it was not fitted to; the best is the least held-out corner error."))
def ros_chain(ctx, ns, rest):
    return _backend(ctx, "chain", *ns.runs, *rest)


def _calib_args(p):
    p.add_argument("action", choices=("cartridge", "run", "sweep", "height", "wristcam", "gauge", "overhead", "swap",
                                      "apply"),
                   help="cartridge: the fitted cartridge, calibrated at the probe station after `cartridge fit`: the "
                        "palette camera's sweep (its tip across its axis), then both wrist gauges pinned at that tip "
                        "in one pass of holds, each adopted; run: measure the arm's tool tip across its axis on the "
                        "station probe; sweep: measure it "
                        "contact-free from the last wrist joint's turns and tilts about the tip the palette camera "
                        "watches, the tilts its length; height: the station touch's ball height from the palette "
                        "camera, the tip held over it; wristcam: a wrist camera on the tool mount from the palette's "
                        "tag (--adopt installs its gauge file: a camera's first); gauge: check the wrist gauge's tip "
                        "from known heights over the probe body's top. It uses at least three accepted holds. A mean "
                        "correction over 3 mm in magnitude is refused. Within that limit, a depth-pinned gauge reports "
                        "the offset and keeps its tip, and an unpinned gauge adopts the valid correction. "
                        "overhead: the overhead "
                        "D555 registered through the wrist D405 (the palette tag, the holder's tile, both depths), not the "
                        "wrist cube; swap: after a cartridge swap, the tip across its axis and every wrist gauge from "
                        "the pen's end as both wrist cameras see it in one pass, adopted; apply: adopt a run's tip")
    p.add_argument("--run", default="", help="apply: the ros-calib run id whose candidate to adopt")
    p.add_argument("--attitudes", default="", help="upright yaws as yaw/0 degrees about the base heading, comma "
                   "separated; none: S1 alone")
    p.add_argument("--heading-deg", dest="heading_deg", default="", help="the base attitude's tool heading")
    p.add_argument("--station-only", dest="station_only", action="store_true",
                   help="run: S1 alone, the station touch palette dips aim by; no tip is fitted")
    p.add_argument("--across-only", dest="across_only", action="store_true",
                   help="apply: a sweep's tip across its axis only, the installed length kept (a fresh cartridge's "
                        "longer tube, its needles reaching that much less past it)")
    p.add_argument("--derive-gauges", dest="derive_gauges", action="store_true",
                   help="apply: move each wrist gauge's tip as the adopted tip moved, through its camera's hand-eye, "
                        "in place of measuring it again per camera; without it apply only reports what each would "
                        "become")
    p.add_argument("--pattern", default="", help="overhead: the fiducial tile on the holder (default: the stack's)")
    p.add_argument("--camera", default="", help="wristcam, gauge: the wrist D405 by its vision.toml role (wrist_1, "
                   "wrist_2; default: the session's); height: the ball's height by that wrist camera's gauge in place "
                   "of the palette camera, while it cannot read (the gauge fitted to the fitted cartridge)")
    p.add_argument("--adopt", action="store_true", help="overhead: install the registration and restart its readers; "
                   "wristcam: install the camera's gauge file")
    p.add_argument("--force", action="store_true",
                   help="gauge: adopt the probe-top correction even when the installed gauge is depth-pinned (depth_seen_m)")


@verb(effects=("network", "remote_exec", "remote_write", "autonomous_motion", "sensor_read", "write_files",
               "stop_process"), noun="ros", verb="calib",
      tier=MOTION_AUTO, args=_calib_args, wraps=WRAPS, doc=DOC, example=("run",),
      summary="measure a tool tip across its axis on the station probe (station fix, side pairs at upright yaws, fit), "
              "or contact-free from turns of joint 7 and tilts about the installed tip under the palette camera (sweep). "
              "The sweep also measures its length when at least two tilt observations are retained; apply adopts a run's tip",
      invariants=("The tool is the arm's fitted cartridge (tatbot ros cartridge); a stated --ee-tool must be that one.",
                  "apply writes the tip into the ROS owner's fitted-cartridge record, no commit or deploy, and restarts "
                  "a running stack with its own flags so it plans with it; a wristcam run's palette tag seat goes into "
                  "this checkout's palette design.",
                  "apply leaves the wrist gauge files as they are unless --derive-gauges is given; it always reports "
                  "how each would follow the tip. A swap run's gauges, each its camera's own measurement, go in with "
                  "its tip.",
                  "swap adopts its tip and gauges and restarts the stack once, or refuses (exit 3) and adopts nothing: "
                  "a type never measured on the arm, a gauge with no hand-eye, a station touch that does not carry, "
                  "a pen's end or depth not made out, or cameras that disagree.",
                  "run checks the fitted tool before the station fix. A tool without a probe contact model "
                  "is refused (exit 3) before anything moves.",
                  "sweep: every hold uses the probe guard (Touch MODE_VIEW for shifts, turns and tilts when clear, "
                  "else MODE_MOVE); the turns and tilts go only once the park's still shows the tip clear of the "
                  "ball's top."))
def ros_calib(ctx, ns, rest):
    flags = [part for flag, value in (("--ee-tool", ctx.ee_tool), ("--run", ns.run), ("--pattern", ns.pattern),
                                      ("--camera", ns.camera))
             if value for part in (flag, value)] + \
        [f"{flag}={value}" for flag, value in (("--attitudes", ns.attitudes), ("--heading-deg", ns.heading_deg))
         if value] + (["--station-only"] if ns.station_only else []) + \
        (["--across-only"] if ns.across_only else []) + (["--derive-gauges"] if ns.derive_gauges else []) + \
        (["--adopt"] if ns.adopt else []) + (["--force"] if ns.force else [])
    return _backend(ctx, "calib", ns.action, *flags, *rest)


def _compile_args(p):
    p.add_argument("artwork", nargs="+", help="acquired Artwork/2 file from a supported adapter; several (one per pen) "
                                              "are layers, drawn in the order given")
    p.add_argument("--speed", metavar="MM_S", help="draw speed in mm/s (default 3.5)")
    p.add_argument("--inks", metavar="FILE", help="tatbot-inks/3 file binding acquired pens to physical resources")
    p.add_argument("--max-segment-s", metavar="SECONDS", help="planned Cartesian duration per computational chunk (default 60)")
    p.add_argument("--max-stroke-mm", metavar="MM", help="draw a longer path as strokes of at most this length, each "
                                                        "lifted and read again (default: whole)")
    p.add_argument("--min-stroke-mm", metavar="MM",
                   help="drop a path whose points are all less than this apart when it lies within a pen width of "
                        "full-deposition segments from larger paths of the same resource (default 1; 0 keeps every path)")
    p.add_argument("--join-mm", metavar="MM",
                   help="join consecutive open paths with scalar full deposition and matching resource, artwork, pen, "
                        "placement, layer and generation width by a straight connector to the nearer endpoint within "
                        "this gap, reversing the next path if its end is nearer (in (0, 3] mm; off by default)")
    p.add_argument("--mark-width-mm", metavar="MM", help="count the pen's passes at this mark width (default: the tool's "
                                                        "line width, else each path's generation width)")
    p.add_argument("--keep-region", metavar="X,Y;X,Y;...",
                   help="keep only the paths inside this polygon, mm in the page frame, as placed: a part of a design "
                        "drawn again over its own (a crossing path stays whole when at least half its length is inside, "
                        "or is cut at the edge when both sides exceed 20 mm); write --keep-region=... for a negative first x")
    p.add_argument("--after", metavar="PROGRAM", action="append",
                   help="a program.json already drawn on this print (repeat, oldest first): a lighter ink is refused "
                        "over a darker one's mark it drew, and its ink counts against the --stencil print's markers")
    p.add_argument("--wiped", action="store_true",
                   help="the print was wiped after the last --after program, so its ink no longer refuses this one's")
    p.add_argument("--allow-borrowed-dip", action="store_true",
                   help="draw with a cartridge whose datasheet says its dip values are another's, which is otherwise "
                        "refused until its dip card is read (tatbot lab propose STUDY --dip-card CARTRIDGE)")
    p.add_argument("--allow-marker-loss", action="store_true",
                   help="write a program whose ink leaves the --stencil print's markers under the marker budget "
                        "(stack.yaml page.markers): for a sheet fixed on its mount, drawn without tracking it")
    p.add_argument("-o", "--out", metavar="DIR", help="where program.json and preview.svg go (default .)")
    _place(p)


@verb(effects=("read_files", "write_files"), noun="ros", verb="compile", tier=OFFLINE, args=_compile_args,
      wraps=WRAPS, doc=DOC, example=("artwork.json", "--at=0,0"),
      summary="prepare acquired Artwork/2 files into program.json + preview.svg (tatbot_ink; no arm, no ROS)",
      invariants=("With --stencil naming a fiducial-tile print, a design whose ink would leave the cameras fewer of "
                  "its markers than stack.yaml's page.markers budget is noted in stats.notes and, when "
                  "page.markers.enforce is true, refused naming the stage and markers lost unless --allow-marker-loss.",))
def ros_compile(ctx, ns, rest):
    return _backend(ctx, "compile", *ns.artwork,
                    *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []),
                    *_flags(ns, (("speed", "--speed"), ("inks", "--inks"), ("max_segment_s", "--max-segment-s"),
                                 ("min_stroke_mm", "--min-stroke-mm"), ("mark_width_mm", "--mark-width-mm"),
                                 ("max_stroke_mm", "--max-stroke-mm"), ("join_mm", "--join-mm"),
                                 ("out", "--out"))), *_place_flags(ns),
                    *([f"--keep-region={ns.keep_region}"] if ns.keep_region else []),
                    *[flag for path in ns.after or [] for flag in ("--after", path)],
                    *_flags(ns, (("wiped", "--wiped"), ("allow_borrowed_dip", "--allow-borrowed-dip"),
                                 ("allow_marker_loss", "--allow-marker-loss"))), *rest)


SHEET_AT = ("X,Y", "the page is the sheet of the print nearest this point, mm in <arm>/base_link, from now on: "
                        "`tatbot ros page` says where each sheet in view stands (write --sheet-at=-40,520)")


def _draw_args(p):
    p.add_argument("program", nargs="?", help="program.json (or acquired artwork.json, prepared first)")
    p.add_argument("--from-op", metavar="ID", help="start at this op id")
    p.add_argument("--resume", metavar="RUN_ID", help="resume that run's ledger (after a cartridge swap, a landing)")
    p.add_argument("--sheet-at", dest="sheet_at", metavar=SHEET_AT[0], help=SHEET_AT[1])
    p.add_argument("--no-inspect", action="store_true", help="skip the wrist-camera look after a complete draw")
    p.add_argument("--rehearse", action="store_true",
                   help="draw the same program in the air: page setup, gauge holds, hover stops and the stencil's "
                        "follow as with ink, the pen held over the page, the machine off, no dips, no inspection")
    p.add_argument("--standoff-mm", metavar="MM",
                   help="with --rehearse: the pen this far over the measured page (default motion.yaml pen.hover, 6)")
    p.add_argument("--dry-dips", metavar="CAP",
                   help="with --rehearse: keep the program's dips, each to this cap's hover and back (L1 ... S10), "
                        "never into it, the machine off: the dips' travel without ink")
    p.add_argument("--real-dips", action="store_true",
                   help="with --rehearse: keep the program's dips and rinses, each into its own cap as with ink, "
                        "the machine off: the dips practised over empty caps declared with their inks")
    p.add_argument("--trim-mm", metavar="MM",
                   help="start the run's cartridge at this pen trim, mm (negative is deeper; write --trim-mm=-1.75): "
                        "as if Fn+S were pressed before the first stroke; a new run only")
    p.add_argument("--rinse-first", action="store_true",
                   help="rinse the cartridge in the rinse cup, the machine running, before the run's first ink: a "
                        "cartridge that drew another ink or was inked for its calibration; a new run only")
    p.add_argument("--ends", choices=("stop", "fly"),
                   help="draw this run's stroke ends stopping on the skin (today's) or moving (the pen eases in the "
                        "air and comes down and leaves at the draw speed), over motion.yaml draw.ends; a new run only")
    p.add_argument("--hold", action="store_true",
                   help="leave the arm holding at rest after the draw (default: land it, controller idle)")
    p.add_argument("--no-wake", action="store_true", help="do not automatically restart a landed arm")
    p.add_argument("--speed", metavar="MM_S", help="draw speed in mm/s when compiling artwork (default 3.5)")
    p.add_argument("--detach", action="store_true",
                   help="return once the ros node takes the draw (or after 60 s) instead of following its log (it "
                        "always runs in its own session, so a closed terminal or an agent's tool timeout cannot stop "
                        "it partway); --wait follows it")
    p.add_argument("--progress", action="store_true",
                   help="read only: the newest draw from this computer, running or finished, in a few lines")
    _wait_arg(p, "draw")
    _place(p)


@verb(effects=("read_files", "write_files", "network", "remote_exec", "autonomous_motion"), noun="ros", verb="draw",
      tier=MOTION_AUTO, args=_draw_args, select_output=_wait_progress_output, output_modes=PROGRESS_OUTPUT_MODES,
      output="json", wraps=WRAPS, doc=DOC, example=("program.json",),
      summary="draw a program with the running stack: page touches, then every op; waits on pause, lands on e-stop release",
      invariants=("The next op is the first op of the ledger that is not done; a crash-sent op waits for decide.",
                  "An e-stop press holds the arm; after release it lands automatically under stack.yaml's "
                  "session.estop_release: land (or waits for decide continue|land when set to decide).",
                  "A tool change to another cartridge lands the arm; Fn+Enter (or --resume after fitting) resumes it, "
                  "keeping the page only on an unmoved flat page with the same tool and calibration.",
                  "On the ros node's stack it first sends the fleet viewer its fixed blueprint again (`viewer reset`): "
                  "every window is live, in the fixed layout, when the arm wakes. A viewer that does not answer never "
                  "stops a draw."))
def ros_draw(ctx, ns, rest):
    if ns.progress:
        return _backend(ctx, "draw", "--progress", *(["--json"] if ctx.json else []), *rest)
    if ns.wait is not None:
        return _backend(ctx, "draw", *_wait_flags(ctx, ns), *rest)
    return _backend(ctx, "draw", *([ns.program] if ns.program else []),
                    *(["--detach"] if ns.detach else []),
                    *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []),
                    *_flags(ns, (("from_op", "--from-op"), ("resume", "--resume"), ("no_inspect", "--no-inspect"),
                                 ("hold", "--hold"), ("no_wake", "--no-wake"), ("speed", "--speed"),
                                 ("rehearse", "--rehearse"),
                                 ("dry_dips", "--dry-dips"), ("real_dips", "--real-dips"))),
                    *([f"--standoff-mm={ns.standoff_mm}"] if ns.standoff_mm is not None else []),
                    *([f"--trim-mm={ns.trim_mm}"] if ns.trim_mm is not None else []),
                    *(["--rinse-first"] if ns.rinse_first else []),
                    *([f"--ends={ns.ends}"] if ns.ends else []),
                    *([f"--sheet-at={ns.sheet_at}"] if ns.sheet_at else []), *_place_flags(ns), *rest)


def _touch_args(p):
    p.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="one touch from this tcp position in <arm>/base_link (m) instead of the page touches")
    p.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"),
                   help="the single touch's tcp orientation (URDF roll-pitch-yaw in <arm>/base_link, rad; "
                        "default the measured one)")
    p.add_argument("--direction", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                   help="the single touch's direction in <arm>/base_link (default straight down)")
    p.add_argument("--prior", type=float, help="the expected contact this far along the direction (m)")
    p.add_argument("--probe", action="store_true",
                   help="guard on the station probe (a touch needs --prior; the travel past it is capped)")
    p.add_argument("--move", action="store_true",
                   help="no touch: travel to --start under the guard and hold there (a view of the station)")
    p.add_argument("--speed", type=float, help="the slow leg (m/s; default motion.yaml)")
    p.add_argument("--max-travel", dest="max_travel", type=float, help="m (default motion.yaml)")
    p.add_argument("--sheet-at", dest="sheet_at", metavar=SHEET_AT[0], help=SHEET_AT[1])


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="touch", tier=MOTION_AUTO,
      args=_touch_args, wraps=WRAPS, doc=DOC, example=(),
      summary="guarded touches: three on the page (its plane beside the camera's), or one from --start")
def ros_touch(ctx, ns, rest):
    single = [part for flag, value in (("--start", ns.start), ("--rpy", ns.rpy), ("--direction", ns.direction))
              if value for part in (flag, *map(decimal_token, value))]
    return _backend(ctx, "touch", *single,
                    *_flags(ns, (("prior", "--prior"), ("speed", "--speed"), ("max_travel", "--max-travel"),
                                 ("probe", "--probe"), ("move", "--move"))),
                    *([f"--sheet-at={ns.sheet_at}"] if ns.sheet_at else []), *rest)


def _jog_args(p):
    p.add_argument("--joint", type=int, required=True, help="joint index 0–6 in controller order")
    p.add_argument("--delta", type=float, required=True, help="how far: rad")
    p.add_argument("--speed", type=float, help="peak speed in rad/s (default 0.02)")


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="jog", tier=MOTION_AUTO,
      args=_jog_args, wraps=WRAPS, doc=DOC, example=("--joint", "0", "--delta", "0.02"),
      summary="move one joint by a small delta from its measured position, through the trajectory controller",
      invariants=("A quintic joint move from the measured joints: no step, zero velocity at both ends.",
                  "An e-stop press holds the arm mid-jog like any other goal."))
def ros_jog(ctx, ns, rest):
    return _backend(ctx, "jog", "--joint", str(ns.joint), f"--delta={ns.delta}",
                    *_flags(ns, (("speed", "--speed"),)), *rest)


def _inspect_args(p):
    p.add_argument("--depth-only", action="store_true", help="retain native RGB-D at the current held pose without moving")
    p.add_argument("--run", help="the ros-draw run to look at (default the newest)")
    p.add_argument("--frames", type=positive_count, help="frames per pose (default 5)")
    p.add_argument("--poses", type=positive_count, help="camera poses (default 3)")


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="inspect", tier=MOTION_AUTO,
      args=_inspect_args, wraps=WRAPS, doc=DOC, example=(),
      summary="hover the wrist camera over the newest drawing and write page-frame views with the plan overlaid",
      invariants=("Lifts the pen straight up first, then joint moves with the pen at least 15 mm over the page.",
                  "Writes <run>/inspect/<time>/: raw frames (pose<n>-<j>.png), page<n>.png, overlay<n>.png, analysis.json, meta.json."))
def ros_inspect(ctx, ns, rest):
    return _backend(ctx, "inspect", *_flags(ns, (("run", "--run"), ("frames", "--frames"),
                                                                  ("poses", "--poses"), ("depth_only", "--depth-only"))), *rest)


def _views_args(p):
    p.add_argument("--label", required=True, help="names the capture: ~/tatbot-logs/ros-views/<label> on the ros node")
    p.add_argument("--points", help="page points in mm for wrist holds, e.g. '--points=-40,52;0,52'. "
                                    "Omit for sheet centres with --overhead-pages or one wrist view where the arm "
                                    "stands without it")
    p.add_argument("--run", help="the ros-draw or ros-touch run whose page to aim by (default the newest)")
    p.add_argument("--frames", type=positive_count, help="frames a view and camera, their median kept (default 9)")
    p.add_argument("--fetch", help="copy the frames and views.json into this directory here")
    p.add_argument("--hold", dest="land", action="store_false", help="leave the arm holding at rest after")
    p.add_argument("--no-wake", dest="wake", action="store_false", help="do not wake a landed arm first")
    p.add_argument("--overhead", action="store_true", help="the overhead D555's view too, taken first")
    p.add_argument("--no-wrist", dest="wrist", action="store_false",
                   help="no wrist views: with --overhead, a capture that never touches the arm")
    p.add_argument("--hover-mm", type=float, help="the pen's height over the page at a hold (default the close-up's, "
                                                  "page.inspect.closeup_hover_m)")
    p.add_argument("--depth", action="store_true", help="each wrist view's depth too, beside its frame as the tracker "
                                                        "keeps a hover's (v<NN>-<role>.npz): read with track.print_read")
    p.add_argument("--overhead-pages", help="aim by the overhead tracker, no set-up: a hold over every sheet of this "
                                            "print it reads (pattern id or leading hex), at --points or its centre")
    p.add_argument("--sheet-at", dest="sheet_at", metavar=SHEET_AT[0],
                   help="with --overhead-pages: only the sheet nearest this point, mm in <arm>/base_link")
    p.add_argument("--seconds", type=float, help="with --overhead-pages: how long to wait for the tracker to measure a "
                                                 "sheet (default 5)")


@verb(effects=("network", "remote_exec", "autonomous_motion", "read_files", "write_files"), noun="ros", verb="views",
      tier=MOTION_AUTO, args=_views_args, wraps=(*WRAPS, "ros/tatbot_session/tatbot_session/views.py"), doc=DOC,
      example=("--label", "card-p0001-run-01-before", "--points=-40,52;0,52", "--hold"),
      summary="photograph page points with every wrist camera from a close-up hold over each, and the overhead, for the lab",
      invariants=("Every hold is planned and its wrist checked before the arm moves; a view moves the pen down to the "
                  "close-up hover height, never into the page.",
                  "Writes v<NN>-<role>.png and views.json; an after capture names the before's page run so the poses "
                  "match."))
def ros_views(ctx, ns, rest):
    args = ["views", "--label", ns.label,
            *_flags(ns, (("run", "--run"), ("frames", "--frames"), ("fetch", "--fetch"),
                         ("overhead_pages", "--overhead-pages"), ("overhead", "--overhead"), ("depth", "--depth")))]
    args += [f"--points={ns.points}"] if ns.points else []   # one argument: a negative x is no flag
    args += [f"--sheet-at={ns.sheet_at}"] if ns.sheet_at else []
    args += [flag for flag, keep in (("--hold", ns.land), ("--no-wake", ns.wake), ("--no-wrist", ns.wrist))
             if not keep]
    args += [f"--hover-mm={ns.hover_mm:g}"] if ns.hover_mm is not None else []
    args += [f"--seconds={ns.seconds:g}"] if ns.seconds is not None else []
    return _backend(ctx, *args, *rest)


def _decide_args(p):
    p.add_argument("decision", choices=("continue", "land", "skip", "redraw"))


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="decide", tier=REMOTE,
      args=_decide_args, wraps=WRAPS, doc=DOC, example=("continue",),
      summary="answer a waiting arm: continue or land after an e-stop or pause; skip or redraw a crash-sent op",
      invariants=("continue never steps the arm: the driver unlatches only onto a command within 0.05 rad of its held pose.",
                  "land runs the driver's landing sequence; idle only after a verified landing."))
def ros_decide(ctx, ns, rest):
    return _backend(ctx, "decide", ns.decision, *rest)


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="cancel", tier=REMOTE,
      wraps=WRAPS, doc=DOC,
      summary="cancel every running draw or touch on the ros node; the arm holds where it is",
      invariants=("a cancelled goal stops at its next check and the arm holds; `decide land` or a new draw follows.",
                  "a dip cancelled in a cap holds there; landing is refused until the run is resumed, which withdraws it."))
def ros_cancel(ctx, ns, rest):
    return _backend(ctx, "cancel", *rest)


def _logs_args(p):
    p.add_argument("what", nargs="?", default="last", choices=("last", "list", "show", "tail"))
    p.add_argument("run_id", nargs="?", help="for show and tail")
    p.add_argument("--workflow", default="ros-draw", choices=("ros-draw", "ros-touch", "ros-stack", "ros-cli", "ros-station",
                                                                "ros-calib", "ros-register", "ros-chain"))


@verb(effects=("read_files", "network", "remote_exec"), noun="ros", verb="logs", tier=OFFLINE, args=_logs_args,
      wraps=WRAPS, doc=DOC, example=("last",),
      summary="the ros node's ros-draw, ros-touch, ros-stack, ros-station, ros-calib, ros-register and ros-chain runs; "
              "ros-cli reads this node's local ros wrapper runs")
def ros_logs(ctx, ns, rest):
    return _backend(ctx, "logs", ns.what, *([ns.run_id] if ns.run_id else []), "--workflow", ns.workflow, *rest)


def _relay_args(p):
    p.add_argument("--dest", metavar="HOST:PORT", action="append",
                   help="default: every reader's `lan` address: the e-stop's at stack.yaml estop.udp_port, the "
                        "probe's (the ros node) at probe.udp_port; repeatable")
    p.add_argument("--bind", metavar="ADDR", help="the relay node's IPv4 source address (when it has several interfaces)")
    p.add_argument("--probe", action="store_true",
                   help="install the station probe's relay (PRB1) as its own unit; the e-stop relay is not touched")
    p.add_argument("--machine", action="store_true",
                   help="install the tattoo machine's switch (stack.yaml machine.gpio) as its own unit; run the plain "
                        "install again after it, so the e-stop relay feeds it")
    p.add_argument("--keys", action="store_true",
                   help="install the station keyboard's relay on the station node: its Fn-layer drawing keys to the "
                        "stack's keypad node (stack.yaml keypad.port)")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "start_process"), noun="ros", verb="relay-install",
      tier=REMOTE, args=_relay_args, wraps=WRAPS + ("ros/tatbot_estop_relay/tatbot_estop_relay.py", "ros/tatbot_keys_relay/tatbot_keys_relay.py"),
      doc=DOC, example=(),
      summary="install the drawing e-stop relay (EST1 over UDP), or with --probe the station probe's relay and with "
              "--machine the tattoo machine's switch, on the estop-relay node; --keys the station keyboard's keys")
def ros_relay_install(ctx, ns, rest):
    dests = [arg for d in (ns.dest or []) for arg in ("--dest", d)]
    return _backend(ctx, "relay-install", *dests, *_flags(ns, (("bind", "--bind"), ("probe", "--probe"),
                                                                ("machine", "--machine"), ("keys", "--keys"))), *rest)


def _supply_args(p):
    p.add_argument("action", choices=("status", "on", "set", "off", "watch", "bench"),
                   help="status: what it is and delivers; on/set/off: its output; watch: a JSON line a reading; "
                        "bench: each voltage held with the machine running, for the current it draws")
    p.add_argument("--volts", metavar="V", help="on/set: the output voltage; bench: the voltages in order, as "
                                                "5,6,7,8 (default 5 to 12 in steps of 1)")
    p.add_argument("--amps", metavar="A", help="on/set: the current limit")
    p.add_argument("--hz", metavar="HZ", help="watch: readings a second (default 50)")
    p.add_argument("--seconds", metavar="S", help="watch: stop after this long (default: until interrupted)")
    p.add_argument("--dwell", metavar="S", help="bench: seconds at each voltage (default 3)")


@verb(effects=("read_files", "network", "remote_exec", "remote_write"), noun="ros", verb="supply", tier=REMOTE,
      args=_supply_args, output="json",
      wraps=(*WRAPS, "ros/tatbot_machine_supply/tatbot_dp100.py", "ros/tatbot_machine_supply/machine_hold.py"),
      doc=DOC, example=("status",),
      summary="read, switch and set the tattoo machine's bench supply on the estop-relay node, or bench the machine "
              "across voltages",
      invariants=("The supply's driver runs on the node its USB is on, sent from this checkout; nothing is installed.",
                  "The machine's switch stays the session's: the supply only sets what the switch passes on. A "
                  "supply left off leaves the machine dead while its switch reports it powered.",
                  "bench runs the machine in the air where the arm stands and moves nothing; it holds the switch "
                  "from the ros node and is refused (exit 6) while the stack is up; the supply is left as found.",
                  "Never asks for more than the machine's 12 V."))
def ros_supply(ctx, ns, rest):
    return _backend(ctx, "supply", ns.action, *_flags(ns, (("volts", "--volts"), ("amps", "--amps"), ("hz", "--hz"),
                                                            ("seconds", "--seconds"), ("dwell", "--dwell"))),
                    *(["--json"] if ctx.json else []), *rest)


def _timing_args(p):
    p.add_argument('run', help='local ros-draw run directory containing pipeline-timing.jsonl')
    p.add_argument('--write', action='store_true', help='save the JSON summary and Markdown report beside the log')


@verb(effects=('read_files', 'write_files'), noun='ros', verb='timing', tier=OFFLINE, args=_timing_args, output='json',
      wraps=('python/tatbot_contracts/src/tatbot_contracts/ros_pipeline.py',), doc=DOC,
      example=('/path/to/ros-draw/run',),
      summary='camera-to-controller timing and observation lineage from a local drawing run',
      invariants=('Reads retained evidence; missing timing stays unknown.',
                  'Frame ages start at host receipt; device clocks and controller clocks are never subtracted.'))
def ros_timing(ctx, ns, rest):
    return py(ctx, 'python/tatbot_contracts/src/tatbot_contracts/ros_pipeline.py', ns.run,
              *(['--json'] if ctx.json else []), *(['--write'] if ns.write else []), *rest)
