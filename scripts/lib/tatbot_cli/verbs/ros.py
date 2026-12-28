"""ros — the ROS 2 drawing stack (ros/README.md): deploy, run and drive it on the node owning `ros`.

Every verb execs one backend, scripts/lib/tatbot_cli/tatbot_ros.py, from this checkout. The
backend resolves the `ros` role owner in config/nodes.json and acts there over ssh inside
~/tatbot-ros (never that node's own git checkout), or locally on the owner. So these verbs declare
no role and never hop. A sim lane (`up --hardware sim`, or TATBOT_ROS_LANE for every verb) resolves
the `ros-sim` role's owner instead and runs the stack in a container there, never on the ros node.
"""

from __future__ import annotations

from tatbot_cli import rig_turn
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
    p.add_argument("--site", metavar="SITE", help="target site or mount for constellation tracking")
    p.add_argument("--constellation", metavar="FILE", help="constellation reference JSON file")


def _cartridge_args(p):
    p.add_argument("action", choices=("status", "observe", "fit"),
                   help="status: the fitted cartridge, how its tip stands, what the station touch and wrist gauges "
                        "were measured with, and what to measure next; observe: read visible overhead module tags; "
                        "fit: record the cartridge now in the mount")
    p.add_argument("tool", nargs="?", default="", help="fit: its datasheet in config/tools/ (tatbot tool list)")
    p.add_argument("--instance", default="", help="fit: a label for this physical cartridge, kept with it")


def _cartridge_effects(effects, ns, rest):
    if ns.action == "fit":
        return effects - {"sensor_read"}
    reads = effects - {"remote_write", "stop_process", "autonomous_motion"}
    return reads if ns.action == "observe" else reads - {"sensor_read"}


@verb(refine_effects=_cartridge_effects,
      effects=("read_files", "sensor_read", "network", "remote_exec", "remote_write", "stop_process", "autonomous_motion"),
      noun="ros", verb="cartridge", tier=REMOTE, args=_cartridge_args, wraps=(*WRAPS, "scripts/lib/tatbot_cli/ros_cartridge.py"),
      output="json", doc=DOC, example=("fit", "lutin-5rl-mast"),
      summary="record the cartridge in an arm's mount on the ROS owner, starting at its type's last measured tip or "
              "its datasheet's nominal, show its status or observe tool module tags",
      invariants=("fit writes the owner's calib/cartridge-<arm>.json, which deploy never touches, over "
                  "config/workspace.yaml's tool and tip: no commit, land or deploy.",
                  "fit restarts a running stack with its own flags so it plans with the cartridge, its arms landed "
                  "first, when the tool, its tip, or a wrist gauge changed (a fresh cartridge of the fitted type keeps "
                  "its type's tip and the stack keeps running); refused (exit 6) while a calibration or an arm run (draw, touch, jog, inspect, views) is in flight there.",
                  "observe passively reads one overhead frame. A visible module tag never changes the fitted tool.",
                  "status names the calibrations a fresh cartridge still needs, `calib cartridge` "
                  "after a swap to a type the arm has measured (or nothing when fit restored a stored calibration)."))
def ros_cartridge(ctx, ns, rest):
    flags = [*(["--instance", ns.instance] if ns.instance else []), *(["--json"] if ctx.json else [])]
    return _backend(ctx, "cartridge", ns.action, *([ns.tool] if ns.tool else []), *flags, *rest)


def _constellation_args(p):
    p.add_argument("action", choices=("enroll", "measure", "forget", "status", "patch", "watch", "unwatch"),
                   help="enroll: keep the limb's stickers, patches and ends from the overhead (moving it helps); "
                        "measure: watch it still and keep its prior, the stickers and the skin in the limb's own "
                        "frame; forget: drop a site's record; status: what is kept, what is in view and the watch's "
                        "state; patch: where a design of --width-mm by --height-mm goes on a head, bare skin clear of "
                        "the stickers; watch: learn the limb by itself from now on, detached (enroll as stickers show, "
                        "measure once it holds still); unwatch: stop that")
    p.add_argument("--site", default="", help="the body site, e.g. forearm:left (enroll, measure, forget, watch)")
    p.add_argument("--seconds", type=float, default=None,
                   help="how long to watch (enroll 20, measure 5, status 2 by default)")
    p.add_argument("--width-mm", type=float, default=0.0, help="patch: the design's width")
    p.add_argument("--height-mm", type=float, default=0.0, help="patch: the design's height")
    p.add_argument("--drop", default="", help="enroll: sticker ids to leave out, comma-separated")
    p.add_argument("--fresh", action="store_true", help="watch: forget every limb kept first, a new visitor's")


@verb(effects=("read_files", "network", "remote_exec", "remote_write"),
      noun="ros", verb="constellation", tier=REMOTE, args=_constellation_args,
      wraps=(*WRAPS, "scripts/lib/tatbot_cli/ros_constellation.py"),
      output="json", doc=DOC, example=("enroll", "--site", "forearm:left"),
      summary="a limb's fiducial constellation on the ROS owner, per site: enroll its stickers while it moves, "
              "measure them while it is still, forget, or show what is kept and in view",
      invariants=("Moves nothing: reads the overhead's sticker readings for --seconds; watch keeps reading them "
                  "in a detached process on the owner until unwatch or the next watch.",
                  "Writes ~/tatbot-ros/calib/constellations/<site>.json on the owner, which deploy never touches; a "
                  "draw on that site then sets its page up from the enrolled stickers and waits for each end patch.",
                  "Refused (exit 3) saying what to turn or hold when the overhead never sees a sticker, or one moves "
                  "while measuring."))
def ros_constellation(ctx, ns, rest):
    flags = [*(["--site", ns.site] if ns.site else []),
             *(["--seconds", f"{ns.seconds:g}"] if ns.seconds is not None else []),
             *(["--width-mm", f"{ns.width_mm:g}", "--height-mm", f"{ns.height_mm:g}"] if ns.action == "patch" else []),
             *(["--drop", ns.drop] if ns.drop else []), *(["--fresh"] if ns.fresh else []),
             *(["--json"] if ctx.json else [])]
    return _backend(ctx, "constellation", ns.action, *flags, *rest)


def _palette_args(p):
    p.add_argument('action', choices=('status', 'load', 'fit'),
                   help='status: the palette on the rig and its caps; load: declare caps; fit: put another palette on '
                        'the rig than the fitted tool\'s, until the next cartridge fit')
    p.add_argument('caps', nargs='*', metavar='SLOT=INK',
                   help='load: catalog ink ID, none (empty), absent, or unknown; fit: the palette (merged_palette_v9, '
                        'ultrasound_palette_v1)')
    p.add_argument('--level-mm', action='append', default=[], metavar='SLOT=HEIGHT',
                   help='measured ink-level lower bound above the inner cap floor, mm; required for each declared ink (the rinse cup, filled to its holder\'s tag, has a standard one)')


@verb(effects=('read_files', 'network', 'remote_exec', 'remote_write'), noun='ros', verb='palette', tier=REMOTE,
      args=_palette_args, output='json', wraps=(*WRAPS, 'scripts/lib/tatbot_cli/ros_palette.py'), doc=DOC,
      example=('load', 'M1=nighthawk_black', '--level-mm', 'M1=6'),
      summary="show which palette is on the rig, read or declare what each of its caps holds and its measured ink "
              "level, or fit another palette, on the ROS owner",
      invariants=("The palette follows the fitted tool's kind (config/palette_geometry.json `serves`): `cartridge "
                  "fit` of a needle cartridge fits merged_palette_v9, of the marker or ultrasound probe "
                  "ultrasound_palette_v1. fit overrides that in the owner's calib/palette.json until the next "
                  "cartridge fit, and restarts a running stack with its own flags; where the new palette's e-stop "
                  "plugs into another node it says to `relay-install` there and `up` instead.",
                  "load writes the owner's config/palette_load.yaml, which deploy leaves alone; a dip reads its "
                  "level. The caps of a palette not on the rig keep their recorded contents.",
                  "Moves nothing and estimates no volume."))
def ros_palette(ctx, ns, rest):
    flags = [part for value in ns.level_mm for part in ('--level-mm', value)]
    return _backend(ctx, 'palette', ns.action, *ns.caps, *flags, *rest)


def _place_flags(ns) -> list[str]:
    flags = [f"--{name}={value}" for name in ("at", "width") if (value := getattr(ns, name, None))]
    for name in ("site", "constellation"):
        if (value := getattr(ns, name, None)):
            flags += [f"--{name}", str(value)]
    return flags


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
                  "A build of tatbot_interfaces, or a clean one, first lands and stops a running stack (as down), refused (exit 6) while a calibration or an arm run (draw, touch, jog, inspect, views) is in flight there.",
                  "Copies the adopted arm registrations; writes no tracked config.",
                  "Never starts or restarts the stack (tatbot ros up does); it lands and stops one only before a "
                  "build it could no longer reach afterwards.",
                  "On the installed root it restarts the light service (tatbot-light.service), installing its unit "
                  "where there is none yet: lighting only, and nothing waits on it."))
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
    p.add_argument("--page", choices=("fixed", "constellation"), help="page source; default: stack.yaml page.source")
    p.add_argument("--no-touch", action="store_true", help="skip the page touches at run start")
    p.add_argument("--rerun", action="store_true",
                   help="request the fleet viewer bridge if its SDK is available (enabled by default on "
                        "production, opt-in for other ROS roots, unavailable on sim lanes)")
    p.add_argument("--hold", action="store_true", help="restart a running stack without landing its arms first")
    p.add_argument("--probe", action="store_true",
                   help="read the station probe's PRB1 frames (from role estop-relay `lan`), so GUARD_PROBE can arm")
    p.add_argument("--no-wait", action="store_true",
                   help="return right after systemctl restart without waiting for client status to answer")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "start_process", "stop_process"), noun="ros",
      verb="up", tier=REMOTE, args=_up_args, wraps=WRAPS, doc=DOC, example=("--hardware", "mock"),
      summary="(re)start the stack on the ros node: router, controller_manager at 400 Hz, controllers, bridge, session",
      invariants=("--hardware real connects to the configured xArm.",
                  "--hardware sim runs on the ros-sim owner in a container, never on the ros node, and refuses "
                  "(exit 6) while CI runs there or its lane is up.",
                  "A running stack is never restarted under a run: refused (exit 6) while a calibration or an arm run "
                  "(draw, touch, jog, inspect, views) is in flight on its node. `tatbot ros down` stops the stack "
                  "under one that is stuck, and up then starts it.",
                  "A running stack lands every arm that has not landed before the restart, unless --hold.",
                  "A running stack whose arms do not answer (no SafetyState) is refused, exit 3, while a driver may hold an arm, unless --hold.",
                  "The driver takes the exclusive arm-driver lock.",
                  "The e-stop source is configuration: none, serial or udp."))
def ros_up(ctx, ns, rest):
    return _backend(ctx, "up", *_flags(ns, (("hardware", "--hardware"), ("config", "--config"), ("estop", "--estop"),
                                            ("relay_addr", "--relay-addr"),
                                            ("page", "--page"),
                                            ("no_touch", "--no-touch"),
                                            ("rerun", "--rerun"), ("hold", "--hold"), ("probe", "--probe"),
                                            ("no_wait", "--no-wait"))), *rest)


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
      summary="overhead constellation tracking as page_watch sees it now: measured or lost, its markers in the arm's base, "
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
    p.add_argument("--palette-offsets-mm", type=int, nargs="+", metavar="MM",
                   help="one tool-frame X Y offset per heading in millimetres, up to 35 mm radial (default centered)")
    p.add_argument("--palette-heights-mm", type=int, nargs="+", metavar="MM",
                   help="one TCP height above the tag per --palette-headings entry, 80–125 mm (default 100)")
    p.add_argument("--palette-headings", type=int, nargs="+", metavar="DEG",
                   help="noncontact stereo and native depth at these ordered upright headings, no fit or adoption")
    p.add_argument("--inclination-test", nargs="+", metavar="ITEM",
                   help="registration RUN followed by 1–4 tilted hold numbers. Repeat each tilt between upright "
                        "views at the same position, without fitting or adoption")
    p.add_argument("--approach-test", choices=("upright", "tilted", "paired-wrist"),
                   help="matched returns or paired wrist calibration over a stationary palette, without adoption")
    p.add_argument("--verify", metavar="RUN", help="optional diagnostic at a second palette location at least 100 mm away")
    p.add_argument("--wrist-only", action="store_true", help="bootstrap from hub tags when no registration exists")
    p.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"),
                   help="the hold grid's centre in <arm>/base_link, m (default reachable views over the measured table)")
    p.add_argument("--table-z", dest="table_z", type=float, help="the table's height in <arm>/base_link, m")
    p.add_argument("--spread", type=float, help="the hold grid's half-width, m (default 0.07)")
    p.add_argument("--heights", type=float, nargs="+", help="tool heights over the table, m (default 0.12 0.17)")
    p.add_argument("--max-holds", dest="max_holds", type=int, default=0, help="stop after this many holds")
    p.add_argument("--prior", default="",
                   help="rest (the wrist tags the D555 sees at the arm's current pose; moves nothing) or an earlier "
                        "ros-register run id, whose camera plans upright holds for what they measure of the camera, "
                        "the tags' seat and the model's declared joint offsets")
    p.add_argument("--holds", type=int, default=None, help="with --prior: how many holds to plan (default 27)")
    p.add_argument("--adopt", action="store_true",
                   help="install a result that passes its gates on the ros node and restart the D555 owner")
    p.add_argument("--plan-only", dest="plan_only", action="store_true",
                   help="reach-check the holds and move nothing")


@verb(effects=("network", "remote_exec", "autonomous_motion", "sensor_read", "write_files"), noun="ros", verb="register",
      tier=MOTION_AUTO, args=_register_args, wraps=WRAPS, doc=DOC, example=("--adopt",),
      summary="fit and verify the D555 in one tour with the palette stationary",
      invariants=("The D555's colour optical frame is the world; the bundle holds its native optics at identity.",
                  "Joint registration checks travel and landing with the fitted tool. The arm lands after capture.",
                  "Use --verify RUN only for a second-location diagnostic. --wrist-only is the bootstrap path.",
                  "--adopt refuses a fit that fails its gates: holds, corner residuals, hold-out; a tag seen from fewer than 3 poses is left out of it."))
def ros_register(ctx, ns, rest):
    flags = [f"{flag}={value}" for flag, value in (("--table-z", ns.table_z), ("--spread", ns.spread))
             if value is not None]
    flags += [part for flag, value in (("--max-holds", ns.max_holds or None), ("--prior", ns.prior or None),
                                       ("--holds", ns.holds)) if value is not None
              for part in (flag, str(value))]
    if ns.center:
        flags += ["--center", *map(decimal_token, ns.center)]
    if ns.heights:
        flags += ["--heights", *map(decimal_token, ns.heights)]
    if ns.palette_offsets_mm:
        flags += ["--palette-offsets-mm", *map(str, ns.palette_offsets_mm)]
    if ns.palette_heights_mm:
        flags += ["--palette-heights-mm", *map(str, ns.palette_heights_mm)]
    if ns.inclination_test:
        flags += ["--inclination-test", *ns.inclination_test]
    if ns.palette_headings:
        flags += ["--palette-headings", *map(str, ns.palette_headings)]
    flags += _flags(ns, (("wrist_only", "--wrist-only"), ("verify", "--verify"), ("approach_test", "--approach-test")))
    return _backend(ctx, "register", *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []), *flags, *(["--adopt"] if ns.adopt else []),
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
    return "json" if ns is not None and (ns.progress or ns.wait is not None or getattr(ns, "due", False)) else "text"


def _setup_args(p):
    p.add_argument("--verify", metavar="RUN", help="optional diagnostic using a saved fit and a second palette location")
    p.add_argument("--hardware", choices=("mock", "fake", "real"), help="default: stack.yaml hardware (mock)")
    p.add_argument("--estop", choices=("none", "serial", "udp"), help="e-stop source; default: stack.yaml estop.source")
    p.add_argument("--relay-addr", metavar="ADDR", help="udp: the relay's source address (default: role estop-relay `lan`)")
    p.add_argument("--cartridge-only", action="store_true",
                   help="only calib cartridge: measure the fitted pen with the palette camera after a swap, contact-free, "
                        "in a few minutes")
    p.add_argument("--due", action="store_true",
                   help="read only: when the overhead camera, the wrist cameras and the fitted tool were measured, "
                        "and which of them are due")
    p.add_argument("--only", nargs="+", choices=("overhead", "wrist", "tool"), metavar="PART",
                   help="only these parts, on the palette, with no holder, page or stickers. overhead: the overhead "
                        "camera against the arm, the last registration's tour again. wrist: each wrist camera's mount. "
                        "tool: an ultrasound probe on the palette's touch probe, a pen or marker by the palette's camera")
    p.add_argument("--rig-only", action="store_true",
                   help="calibrate against the palette and wrist tags without a holder or page; resume at register "
                        "or station. The fitted tool selects the calibration method on the ROS owner.")
    p.add_argument("--prior", metavar="RUN", help="rig-only: use a registration run from this layout to plan "
                   "the views if no wrist tags show at rest. A fresh fit must pass all registration checks.")
    p.add_argument("--tile", default="", help="explicitly follow joint registration with a holder-tile refinement")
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
      summary="measure an arm, the D555, the palette and constellation tracking afresh after setting the rig up: register, "
              "check held-out views, measure the fitted tool and land",
      invariants=("By default the D555 plans from wrist tags at rest, falling back to a fixed grid. "
                  "Rig-only setup can also plan from a specified registration run on the same layout.",
                  "Keep the palette still. Setup verifies the fit with reserved observations from the same tour. "
                  "Both setup modes retain the verified registration for subsequent deployment.",
                  "A stack running an older commit of this checkout is deployed from it first (tatbot ros deploy, "
                  "its build included); one running a commit this checkout lacks is left as it is.",
                  "A failed measurement stops rig-only setup. Full setup can keep an installed gauge on exit 3. "
                  "Both attempt to land after starting the sequence."))
def ros_setup(ctx, ns, rest):
    if ns.progress:
        return _backend(ctx, "setup", "--progress", *(["--json"] if ctx.json else []), *rest)
    if ns.due:
        return _backend(ctx, "setup", "--due", *(["--json"] if ctx.json else []), *rest)
    if ns.wait is not None:
        return _backend(ctx, "setup", *_wait_flags(ctx, ns), *rest)
    return _backend(ctx, "setup", *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []),
                    *_flags(ns, (("hardware", "--hardware"), ("estop", "--estop"), ("relay_addr", "--relay-addr"),
                                 ("tile", "--tile"), ("rig_only", "--rig-only"), ("cartridge_only", "--cartridge-only"), ("prior", "--prior"), ("rerun", "--rerun"),
                                 ("verify", "--verify"),
                                 ("start", "--from"))),
                    *([f"--heading-deg={ns.heading_deg:g}"] if ns.heading_deg is not None else []),
                    *(["--only", *ns.only] if ns.only else []),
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
    p.add_argument("action", choices=("cartridge", "verify", "run", "sweep", "height", "wristcam", "gauge", "overhead", "swap",
                                      "apply"),
                   help="verify: check convex wand repeatability against the current palette without adoption or "
                        "re-registration. cartridge: calibrate a pen with the "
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
    optical = p.add_mutually_exclusive_group()
    optical.add_argument("--ball-reference", action="store_true",
                         help="wristcam with a convex wand: measure only the optical probe ball reference")
    optical.add_argument("--mount-only", action="store_true",
                   help="wristcam with a convex wand: measure only the camera mount from noncontact palette views")
    p.add_argument("--convex-tilts", action="store_true",
                   help="run: estimate convex wand length and station ball together using inclined lens arcs")
    p.add_argument("--attitudes", default="", help="upright yaws as yaw/0 degrees about the base heading, comma "
                   "separated; none: S1 alone")
    p.add_argument("--heading-deg", dest="heading_deg", default="", help="the base attitude's tool heading")
    p.add_argument("--station-only", dest="station_only", action="store_true",
                   help="run: S1 alone, the station touch palette dips aim by; no tip is fitted")
    p.add_argument("--palette-probe", metavar="JSON",
                   help="apply: measure the fitted small palette's probe from labelled stereo tours and an independent verification tour")
    p.add_argument("--across-only", dest="across_only", action="store_true",
                   help="apply: a sweep's tip across its axis only, the installed length kept (a fresh cartridge's "
                        "longer tube, its needles reaching that much less past it)")
    p.add_argument("--derive-gauges", dest="derive_gauges", action="store_true",
                   help="apply: move each wrist gauge's tip as the adopted tip moved, through its camera's hand-eye, "
                        "in place of measuring it again per camera; without it apply only reports what each would "
                        "become")
    p.add_argument("--tile", default="", help="overhead: the fiducial tile on the holder (default: forearm18)")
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
    flags = [part for flag, value in (("--ee-tool", ctx.ee_tool), ("--run", ns.run), ("--tile", ns.tile),
                                      ("--camera", ns.camera))
             if value for part in (flag, value)] + \
        [f"{flag}={value}" for flag, value in (("--attitudes", ns.attitudes), ("--heading-deg", ns.heading_deg))
         if value] + (["--station-only"] if ns.station_only else []) + \
        (["--across-only"] if ns.across_only else []) + (["--derive-gauges"] if ns.derive_gauges else []) + \
        (["--adopt"] if ns.adopt else []) + (["--force"] if ns.force else [])
    if ns.palette_probe:
        flags.extend(["--palette-probe", ns.palette_probe])
    if ns.ball_reference:
        flags.append("--ball-reference")
    if ns.mount_only:
        flags.append("--mount-only")
    if ns.convex_tilts:
        flags.append("--convex-tilts")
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
                   help="a program.json already drawn before this one (repeat, oldest first): a lighter ink is refused "
                        "over a darker one's mark it drew")
    p.add_argument("--wiped", action="store_true",
                   help="the print was wiped after the last --after program, so its ink no longer refuses this one's")
    p.add_argument("--allow-borrowed-dip", action="store_true",
                   help="draw with a cartridge whose datasheet says its dip values are another's, which is otherwise "
                        "refused until its dip card is measured and marked read in its datasheet")
    p.add_argument("-o", "--out", metavar="DIR", help="where program.json and preview.svg go (default .)")
    _place(p)


@verb(effects=("read_files", "write_files"), noun="ros", verb="compile", tier=OFFLINE, args=_compile_args,
      wraps=WRAPS, doc=DOC, example=("artwork.json", "--at=0,0"),
      summary="prepare acquired Artwork/2 files into program.json + preview.svg (tatbot_ink; no arm, no ROS)")
def ros_compile(ctx, ns, rest):
    return _backend(ctx, "compile", *ns.artwork,
                    *(["--ee-tool", ctx.ee_tool] if ctx.ee_tool else []),
                    *_flags(ns, (("speed", "--speed"), ("inks", "--inks"), ("max_segment_s", "--max-segment-s"),
                                 ("min_stroke_mm", "--min-stroke-mm"), ("mark_width_mm", "--mark-width-mm"),
                                 ("max_stroke_mm", "--max-stroke-mm"), ("join_mm", "--join-mm"),
                                 ("out", "--out"))), *_place_flags(ns),
                    *([f"--keep-region={ns.keep_region}"] if ns.keep_region else []),
                    *[flag for path in ns.after or [] for flag in ("--after", path)],
                    *_flags(ns, (("wiped", "--wiped"), ("allow_borrowed_dip", "--allow-borrowed-dip"))), *rest)


def _draw_args(p):
    p.add_argument("program", nargs="?", help="program.json (or acquired artwork.json, prepared first)")
    p.add_argument("--from-op", metavar="ID", help="start at this op id")
    p.add_argument("--resume", metavar="RUN_ID", help="resume that run's ledger (after a cartridge swap, a landing)")
    inspect_group = p.add_mutually_exclusive_group()
    inspect_group.add_argument("--inspect", action="store_true",
                               help="run the wrist-camera look after a complete draw even on human_skin "
                                    "(cannot combine with --rehearse)")
    inspect_group.add_argument("--no-inspect", action="store_true",
                               help="skip the wrist-camera look after a complete draw (already the default on human_skin)")
    p.add_argument("--rehearse", action="store_true",
                   help="draw the same program in the air: page setup, gauge holds, hover stops and constellation "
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
    p.add_argument("--depth-hold", action="store_true",
                   help="start the run at a depth hold, whatever its substrate and pen: the pen stops over its first "
                        "stroke's start (motion.yaml pen.trim.hold.start_m up, or --trim-mm), Fn+S lowers it until "
                        "the tip touches, Fn+W lifts it, Fn+E takes it, and every stroke draws at that trim; a new "
                        "run only, and none for a rehearsal")
    p.add_argument("--rinse-first", action="store_true",
                   help="rinse the cartridge in the rinse cup, the machine running, before the run's first ink: a "
                        "cartridge that drew another ink or was inked for its calibration; a new run only")
    p.add_argument("--ends", choices=("stop", "fly"),
                   help="draw this run's stroke ends stopping on the skin (today's) or moving (the pen eases in the "
                        "air and comes down and leaves at the draw speed), over motion.yaml draw.ends; a new run only")
    p.add_argument("--pace", choices=("fast", "balanced", "strict"),
                   help="speed/strictness preset (fast: markers/demos, balanced: brisk skin, strict: default tattooing); "
                        "all safety interlocks remain active")
    p.add_argument("--works-on", choices=("person", "practice"),
                   help="what the run works on, over the program's substrate. person: the body tracker is read, and the "
                        "arm keeps clear of them where it has a choice; practice (a silicone limb or head, an "
                        "ultrasound block): it is not, whoever stands behind the bench. A program that says neither "
                        "reads as practice; a new run only")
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
                    *_flags(ns, (("from_op", "--from-op"), ("resume", "--resume"), ("inspect", "--inspect"),
                                 ("no_inspect", "--no-inspect"),
                                 ("hold", "--hold"), ("no_wake", "--no-wake"), ("speed", "--speed"),
                                 ("rehearse", "--rehearse"),
                                 ("dry_dips", "--dry-dips"), ("real_dips", "--real-dips"))),
                    *([f"--standoff-mm={ns.standoff_mm}"] if ns.standoff_mm is not None else []),
                    *([f"--trim-mm={ns.trim_mm}"] if ns.trim_mm is not None else []),
                    *(["--depth-hold"] if ns.depth_hold else []),
                    *(["--rinse-first"] if ns.rinse_first else []),
                    *([f"--ends={ns.ends}"] if ns.ends else []),
                    *([f"--pace={ns.pace}"] if ns.pace else []),
                    *([f"--works-on={ns.works_on}"] if ns.works_on else []),
                    *_place_flags(ns), *rest)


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


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="touch", tier=MOTION_AUTO,
      args=_touch_args, wraps=WRAPS, doc=DOC, example=(),
      summary="guarded touches: three on the page (its plane beside the camera's), or one from --start")
def ros_touch(ctx, ns, rest):
    single = [part for flag, value in (("--start", ns.start), ("--rpy", ns.rpy), ("--direction", ns.direction))
              if value for part in (flag, *map(decimal_token, value))]
    return _backend(ctx, "touch", *single,
                    *_flags(ns, (("prior", "--prior"), ("speed", "--speed"), ("max_travel", "--max-travel"),
                                 ("probe", "--probe"), ("move", "--move"))),
                    *rest)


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
    p.add_argument("--photo", metavar="FILE", help="one picture of the drawing for the person who asked, into FILE here: "
                   "wakes a landed arm, one view with the pen off the design, lands after (about 45 s)")
    p.add_argument("--frames", type=positive_count, help="frames per pose (default 5)")
    p.add_argument("--poses", type=positive_count, help="camera poses (default 3)")
    closeup_group = p.add_mutually_exclusive_group()
    closeup_group.add_argument("--closeup", action="store_true",
                               help="include close-up ink holds after the far views (needed to opt in on human_skin)")
    closeup_group.add_argument("--no-closeup", action="store_true",
                               help="skip close-up ink holds after the far views (already the default on human_skin)")


@verb(effects=("network", "remote_exec", "autonomous_motion"), noun="ros", verb="inspect", tier=MOTION_AUTO,
      args=_inspect_args, wraps=WRAPS, doc=DOC, example=(),
      summary="hover the wrist camera over the newest drawing and write page-frame views with the plan overlaid",
      invariants=("Lifts the pen straight up first, then joint moves with the pen at least 15 mm over the page.",
                  "Writes <run>/inspect/<time>/: raw frames (pose<n>-<j>.png), page<n>.png, overlay<n>.png, analysis.json, meta.json."))
def ros_inspect(ctx, ns, rest):
    return _backend(ctx, "inspect", *_flags(ns, (("run", "--run"), ("photo", "--photo"), ("frames", "--frames"),
                                                                  ("poses", "--poses"), ("depth_only", "--depth-only"),
                                                                  ("closeup", "--closeup"),
                                                                  ("no_closeup", "--no-closeup"))), *rest)


def _views_args(p):
    p.add_argument("--reference-z-mm", type=float, help="independent horizontal plane Z in arm base, for a stationary "
                   "--depth wrist check only. Never affects motion or calibration.")
    p.add_argument("--wrist-profile", choices=("precision", "live"), default="precision",
                   help="wrist device mode for comparison captures (default precision)")
    p.add_argument("--label", required=True, help="names the capture: ~/tatbot-logs/ros-views/<label> on the ros node")
    p.add_argument("--points", help="page points in mm for wrist holds, e.g. '--points=-40,52;0,52'. "
                                    "Omit for one wrist view where the arm stands without it")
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
    p.add_argument("--depth", action="store_true", help="paired RGB-D bursts at rest, plus each wrist hold depth "
                                                        "beside its image (v<NN>-<role>.npz)")


@verb(effects=("network", "remote_exec", "autonomous_motion", "read_files", "write_files"), noun="ros", verb="views",
      tier=MOTION_AUTO, args=_views_args, wraps=(*WRAPS, "ros/tatbot_session/tatbot_session/views.py"), doc=DOC,
      example=("--label", "card-p0001-run-01-before", "--points=-40,52;0,52", "--hold"),
      summary="photograph page points with every wrist camera from a close-up hold over each, and the overhead, for the lab",
      invariants=("Every hold is planned and its wrist checked before the arm moves; a view moves the pen down to the "
                  "close-up hover height, never into the page.",
                  "Writes v<NN>-<role>.png and views.json; an after capture names the before's page run so the poses "
                  "match."))
def ros_views(ctx, ns, rest):
    args = ["views", "--label", ns.label, "--wrist-profile", ns.wrist_profile,
            *_flags(ns, (("run", "--run"), ("frames", "--frames"), ("fetch", "--fetch"),
                         ("overhead", "--overhead"), ("depth", "--depth")))]
    args += [f"--points={ns.points}"] if ns.points else []   # one argument: a negative x is no flag
    args += [flag for flag, keep in (("--hold", ns.land), ("--no-wake", ns.wake), ("--no-wrist", ns.wrist))
             if not keep]
    args += [f"--reference-z-mm={ns.reference_z_mm}"] if ns.reference_z_mm is not None else []
    args += [f"--hover-mm={ns.hover_mm:g}"] if ns.hover_mm is not None else []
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


def _turn_args(p):
    p.add_argument("action", nargs="?", default="show", choices=("show", "take", "release"),
                   help="show (the default): whose the rig is; take: this session has it for --minutes; "
                        "release: its turn ends now")
    p.add_argument("why", nargs="?", default="",
                   help="take: what the rig is taken for, shown to every session that is refused under the turn")
    p.add_argument("--minutes", type=float, default=rig_turn.TAKE_MINUTES,
                   help=f"take: how long (default {rig_turn.TAKE_MINUTES:g}, at most {rig_turn.MAX_MINUTES:g})")
    p.add_argument("--as", dest="holder", default="", metavar="NAME",
                   help=f"the session's name on the rig (default {rig_turn.ENV}, or a Claude Code session's id)")
    p.add_argument("--over", action="store_true",
                   help="take, or release, a turn another session holds: only once the owner has given you the rig")


@verb(effects=("network", "remote_exec", "remote_write"), noun="ros", verb="turn", tier=REMOTE, args=_turn_args,
      output="json", wraps=(*WRAPS, "scripts/lib/tatbot_cli/rig_turn.py", "scripts/lib/tatbot_cli/rig_turn_node.py"),
      doc=DOC, example=("take", "eleven hovers over the scalp", "--minutes", "20"),
      summary="whose the rig is: one session has the arm at a time, from its first arm verb until "
              f"{rig_turn.GRACE_S / 60:g} minutes after its last, or for as long as it takes it",
      invariants=("The arm verbs (deploy, up, down, draw, touch, jog, inspect, views, station, register, setup, calib, "
                  "cartridge fit, supply on|set|off|bench) exit 6 under another session's turn and say whose it is, "
                  "why, and until when. Verbs that read (status, page, logs, a run's --progress and --wait) and the "
                  "ones that stop an arm (cancel, decide) never wait for a turn.",
                  f"A session is named by {rig_turn.ENV}, or by its Claude Code session id. A named session's arm "
                  "verb starts or renews its turn, which outlasts the verb so the seconds between two of its runs are "
                  "its own; a session with no name holds no turn.",
                  "A turn always runs out by itself, and `take \"<why>\" --over` replaces one: it is an agreement between "
                  "sessions that share the rig, not an interlock. A turn file that cannot be read stops no verb.",
                  "The turn is a file on the ros node, written under one lock by that node's clock, and no deploy "
                  "changes the rule: the calling checkout sends it."))
def ros_turn(ctx, ns, rest):
    flags = [*(["--as", ns.holder] if ns.holder else []), *(["--over"] if ns.over else []),
             *(["--json"] if ctx.json else [])]
    return _backend(ctx, "turn", ns.action, *([ns.why] if ns.why else []), "--minutes", f"{ns.minutes:g}", *flags, *rest)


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


def _replay_args(p):
    p.add_argument("run_id", help="a ros-draw or ros-touch run on the ros node (`tatbot ros logs list`)")
    p.add_argument("--rate", type=float, default=1.0, help="playback speed; 1 = as it ran")
    p.add_argument("--no-viewer", action="store_true", help="write <run>/replay.rrd only, not into the fleet viewer")


@verb(effects=("read_files", "write_files", "network", "remote_exec", "start_process"), noun="ros", verb="replay",
      tier=OFFLINE, args=_replay_args, wraps=WRAPS + ("ros/tatbot_bringup/scripts/replay_run.py",), doc=DOC,
      example=("20261221T141558Z-node-0000",),
      summary="play a draw or touch run's bag into Rerun (<run>/replay.rrd, then the fleet viewer as replay-<run id>), "
              "in its own ROS domain beside the live stack; moves nothing",
      invariants=("Its own ROS domain and zenoh router on loopback and no tatbot bus: nothing it plays reaches the "
                  "live graph, the kiosk or the live recording.",
                  "Moves no arm and takes no rig turn; runs at low CPU priority."))
def ros_replay(ctx, ns, rest):
    return _backend(ctx, "replay", ns.run_id, "--rate", decimal_token(ns.rate), *(["--no-viewer"] if ns.no_viewer else []),
                    *rest)


def _history_args(p):
    p.add_argument("--type", default="", choices=("", "ultrasound", "drawing", "tattoo", "calibration", "experiment"),
                   help="only runs of this type")
    p.add_argument("--kept", type=int, default=100, metavar="N", help="at most this many runs of each type")


@verb(effects=("read_files", "network", "remote_exec"), noun="ros", verb="history", tier=OFFLINE, args=_history_args,
      output="json", wraps=WRAPS + ("scripts/lib/tatbot_run_history.py",), doc=DOC, example=("--type", "calibration"),
      summary="what the arm has done, newest first: each scan, drawing, tattoo, calibration and experiment with its "
              "site, length, end and the calibrations it used; --json for the kiosk's History",
      invariants=("Reads the runs' records and the calibration files only; moves no arm and takes no rig turn.",
                  "A run's calibrations are matched by what it recorded, a file's hash and a tip's numbers, never by date.",))
def ros_history(ctx, ns, rest):
    return _backend(ctx, "history", *(["--type", ns.type] if ns.type else []), "--kept", str(ns.kept),
                    *(["--json"] if ctx.json else []), *rest)


def _scan_report_args(p):
    p.add_argument("run_id", nargs="?", default="", help="a ros-draw or ros-touch run with the probe fitted (--list)")
    p.add_argument("--list", action="store_true", help="the newest probe runs as JSON, with each prepared scan's summary")
    p.add_argument("--surface-now", action="store_true",
                   help="the limb's surface from a fresh overhead frame, not the bag's best view; only while the limb "
                        "has not moved since the run")
    p.add_argument("--fetch", default="~/tatbot-reports", metavar="DIR",
                   help="where the scan is copied here, as <run id>/")
    p.add_argument("--no-fetch", action="store_true", help="leave the scan on the ros node only")


@verb(effects=("read_files", "write_files", "network", "remote_exec"), noun="ros", verb="scan-report",
      tier=OFFLINE, args=_scan_report_args, wraps=WRAPS + ("ros/tatbot_bringup/scripts/scan_report.py",), doc=DOC,
      example=("20261221T195756Z-node-0000",),
      summary="a probe run's scan: <run>/scan/ with report.html (its pictures and echoes in 3D, cuts, a timeline), "
              "summary.json (a verdict on the contact) and volume.nrrd (for 3D Slicer); copied here; moves nothing",
      invariants=("Reads the run's bag and files only; moves no arm and takes no rig turn.",
                  "Refuses (exit 6) while a draw or touch runs on the ros node.",
                  "The copy off the ros node is rate-capped like every copy from it."))
def ros_scan_report(ctx, ns, rest):
    if ns.list:
        return _backend(ctx, "scan-report", "--list", *rest)
    return _backend(ctx, "scan-report", *([ns.run_id] if ns.run_id else []), *(["--surface-now"] if ns.surface_now else []),
                    "--fetch", ns.fetch, *(["--no-fetch"] if ns.no_fetch else []), *rest)


def _relay_args(p):
    p.add_argument("--dest", metavar="HOST:PORT", action="append",
                   help="default: every reader's `lan` address: the e-stop's at stack.yaml estop.udp_port, the "
                        "probe's (the ros node) at probe.udp_port; repeatable")
    p.add_argument("--bind", metavar="ADDR", help="the relay node's IPv4 source address (when it has several interfaces)")
    p.add_argument("--probe", action="store_true",
                   help="install the station probe's relay (PRB1) as its own unit, on a palette whose probe is on a "
                        "GPIO line; the e-stop relay is not touched. A Pico's probe comes with the plain install")
    p.add_argument("--machine", action="store_true",
                   help="install the tattoo machine's switch (the palette's relay.machine line) as its own unit; run "
                        "the plain install again after it, so the e-stop relay feeds it")
    p.add_argument("--keys", action="store_true",
                   help="install the station keyboard's relay on the station node: its Fn-layer drawing keys to the "
                        "stack's keypad node (stack.yaml keypad.port)")


@verb(effects=("read_files", "network", "remote_exec", "remote_write", "start_process"), noun="ros", verb="relay-install",
      tier=REMOTE, args=_relay_args, wraps=WRAPS + ("ros/tatbot_estop_relay/tatbot_estop_relay.py", "ros/tatbot_keys_relay/tatbot_keys_relay.py"),
      doc=DOC, example=(),
      summary="install the drawing e-stop relay (EST1 over UDP) on the node the fitted palette's e-stop plugs into "
              "(a GPIO line, or a Pico on its USB that also reads the probe), or with --probe the station probe's "
              "relay and with --machine the tattoo machine's switch; --keys the station keyboard's keys")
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
      summary="read, switch and set the tattoo machine's bench supply on the palette Pi (the relay node of the "
              "palette with the machine switch), or bench the machine across voltages",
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


def _stop_report_args(p):
    p.add_argument("draw", help="local ros-draw directory with its recorded bag")
    p.add_argument("stack", help="matching local ros-stack directory with the flight ring")


@verb(effects=("read_files",), noun="ros", verb="stop-report", tier=OFFLINE, args=_stop_report_args, output="json",
      wraps=("ros/tatbot_bringup/scripts/stop_report.py", "ros/tatbot_bringup/scripts/flight_summary.py"), doc=DOC,
      example=("/path/to/draw", "/path/to/stack"),
      summary="offline latch timing and encoder-derived tool travel from a draw and its recorded stack",
      invariants=("Reads local logs only. Tool travel needs the recorded robot description and ROS Python packages.",
                  "No physical stop, contact or instrument verdict can be inferred from encoder feedback alone."))
def ros_stop_report(ctx, ns, rest):
    return py(ctx, "ros/tatbot_bringup/scripts/stop_report.py", ns.draw, ns.stack, *rest)
