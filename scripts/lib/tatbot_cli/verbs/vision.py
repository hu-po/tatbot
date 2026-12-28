"""vision — cameras, tracking, deploy."""

from __future__ import annotations

import os

from tatbot_cli import nodes
from tatbot_cli.registry import MUTATES_CONFIG, OFFLINE, REMOTE, SENSOR, Plan, RoleFrom, verb
from tatbot_cli.verbs._common import py, sh


def _depth_compare_args(p):
    p.add_argument('--capture', required=True)
    p.add_argument('--settings', required=True, help='JSON list of filter candidates')
    p.add_argument('--ground-truth', help='independently measured metric depth NPZ')


@verb(effects=('read_files', 'write_files', 'start_process'), noun='vision', verb='depth compare', tier=OFFLINE, visibility='public',
      summary='compare filters on a retained raw scan burst',
      example=('--capture', 'capture-1.npz', '--settings', 'filters.json'),
      wraps=('scripts/vision/depth_compare.py',), args=_depth_compare_args, doc='docs/vision.md')
def depth_compare(ctx, ns, rest):
    args = ['--capture', ns.capture, '--settings', ns.settings]
    if ns.ground_truth:
        args += ['--ground-truth', ns.ground_truth]
    return Plan(argv=['uv', 'run', '--no-project', '--with', 'numpy', 'python',
                      ctx.path('scripts/vision/depth_compare.py'), *args])


# The throwaway uv environments' exact pins for generating the wrist-tag print sheet.
NUMPY, OPENCV, PILLOW = "numpy==2.5.3", "opencv-python-headless==5.0.0.93", "Pillow==13.0.0"


# --- tags ------------------------------------------------------------------------


def _vision_py(ctx, rel, *args, **kw):
    """Vision solvers need numpy/opencv, which the stdlib CLI interpreter lacks;
    run them under ~/.venvs/tatbot-vision, falling back to system python3."""
    from pathlib import Path
    venv = Path(os.environ.get(
        "TATBOT_VISION_PYTHON", "~/.venvs/tatbot-vision/bin/python")).expanduser()
    interp = str(venv) if venv.exists() else "python3"
    return Plan(argv=[interp, ctx.path(rel), *args], **kw)


@verb(effects=('read_files', 'write_files'), visibility="public", noun="vision", verb="tags print", tier=OFFLINE, summary="render the wrist-tag print sheet",
      wraps=("scripts/vision/generate_wrist_tags.py",), passthrough="generate_wrist_tags.py", example=("--", "--help"), doc="docs/fiducials.md")
def tags_print(ctx, ns, rest):
    # cv2 lives on no operator node (the vision venv has numpy only; cv2 is on the camera node), and the
    # sheet is a tracked file in THIS checkout — so a throwaway uv env, not a hop.
    return Plan(argv=["uv", "run", "--no-project", "--with", OPENCV, "--with", NUMPY,
                      "--with", PILLOW, "python", ctx.path("scripts/vision/generate_wrist_tags.py"),
                      *rest],
                notes=["renders with a throwaway uv env (opencv-python-headless, Pillow): first run downloads it"])


@verb(effects=('read_files', 'write_config'), noun="vision", verb="tags export", tier=MUTATES_CONFIG,
      summary="check, preview or update a wrist-tag layout and its generated URDF block",
      wraps=("scripts/vision/export_wrist_tags.py",), passthrough="export_wrist_tags.py", example=("--", "--check"), doc="docs/fiducials.md",
      invariants=("With a robot_world.json solve, the exporter previews the layout and URDF block. Add --write to publish them.",
                  "--refresh-existing rewrites the existing layout and regenerates its URDF block.",
                  "--check verifies that the generated URDF agrees with the layout."))
def tags_export(ctx, ns, rest):
    return _vision_py(ctx, "scripts/vision/export_wrist_tags.py", *rest)


# --- deploy ----------------------------------------------------------------------


def _deploy_targets() -> tuple[str, ...]:
    """The node deploy_visualizer.sh knows: the fleet viewer (blueprint sender + scripts),
    from config/nodes.json roles."""
    return (nodes.example_node("rerun-server"), "all")


def _deploy_args(p):
    p.add_argument("target", nargs="?", choices=_deploy_targets(), default="all")


@verb(effects=('read_files', 'write_files', 'write_config', 'network', 'remote_exec'), noun="vision", verb="deploy", tier=REMOTE, summary="build + deploy the Rerun viewer stack from one pushed commit",
      wraps=("scripts/vision/deploy_visualizer.sh", "scripts/lib/tatbot_cli_install.py"), args=_deploy_args, example=(nodes.example_node("rerun-server"),), doc="docs/vision.md",
      invariants=("Deploys what is PUSHED, not the working tree.",
                  "Every deployed node exposes the launcher as /usr/local/bin/tatbot."))
def deploy(ctx, ns, rest):
    return sh(ctx, "scripts/vision/deploy_visualizer.sh", ns.target, *rest)


@verb(effects=('read_files', 'write_files', 'sensor_read', 'network'), noun="vision", verb="d", tier=SENSOR, summary="explicit access to the vision service's own subcommands (`-- --help` lists them)",
      wraps=("rust/visiond",), passthrough="tatbot-visiond", example=("--", "--help"), doc="rust/README.md")
def visiond(ctx, ns, rest):
    return Plan(argv=[ctx.path("rust/target/release/tatbot-visiond"), *rest],
                notes=["built by `cargo build --release --features rerun` (scripts/check rust builds without the release profile)"])


def _target_track_args(p):
    p.add_argument('--target', required=True, help='rigid_target entry in the canonical fiducial inventory')
    p.add_argument('--layout', required=True, help='measured target layout; tag transforms are target-from-tag')
    p.add_argument('--calibration', required=True, help='camera calibration used by the running frame owner')
    p.add_argument('--connect', required=True, help='existing session bus endpoint')
    p.add_argument('--socket', required=True, help='existing camera-owner frame socket')
    p.add_argument('--output', required=True, help='estimate JSONL outside the repository')


@verb(effects=('read_files', 'write_files', 'sensor_read', 'network'), noun='vision', verb='track-target',
      tier=SENSOR, role='track', args=_target_track_args, wraps=('scripts/vision_track_target.sh',), doc='docs/fleet.md',
      summary='track a rigid material target using the existing camera-owner socket',
      example=('--target', 'paper', '--layout', 'paper-layout.json', '--calibration', 'calibration.json',
               '--connect', 'tcp/127.0.0.1:7447', '--socket', '/tmp/frames.sock', '--output', '/tmp/target.jsonl'))
def track_target(ctx, ns, rest):
    import json
    from pathlib import Path

    inv = Path(ctx.path('config/fiducials.json'))
    targets = json.loads(inv.read_text()).get('targets', {}) if inv.is_file() else {}
    if (targets.get(ns.target) or {}).get('role') == 'rigid_ee':
        raise ValueError('track-target requires an independent material target, not an arm\'s wrist tags '
                         '(the trackd fleet service tracks those)')
    if Path(ns.output).resolve().is_relative_to(ctx.repo.resolve()):
        raise ValueError('target estimates must be written outside the source tree')
    return sh(ctx, 'scripts/vision_track_target.sh', '--target', ns.target, '--wrist-layout', ns.layout,
                      '--inventory', ctx.path('config/fiducials.json'), '--calibration', ns.calibration,
                      '--connect', ns.connect, '--socket', ns.socket, '--node', ctx.node,
                      '--output', ns.output, '--temporal-initializers')


# --- the wrist D405s without an executor ----------------------------------------------------------


def _capture_args(p):
    p.add_argument("mode", choices=("once",), help="once: one capture")
    p.add_argument("dir", help="where capture-<k>.npz go")
    p.add_argument("--fake", action="store_true", help="synthetic tilted-plane depth; no cameras opened")
    p.add_argument("--from-owner", action="store_true", help="subscribe to the existing D405 camera owner")


def _capture_owner_role(_ns) -> str:
    """The xArm's retained wrist camera owner from the vision registry
    (config/nodes.json maps the role to its node)."""
    from wrist_cameras import CAPTURE_ROLES, registry

    from tatbot_cli.registry import repo_root
    arm = "xarm"
    cameras = [camera for camera in registry(repo_root()) if camera.get("arm") == arm]
    retained = CAPTURE_ROLES.get(arm, ())
    unretained = [camera["role"] for camera in cameras if camera["role"] not in retained]
    owners = {camera["owner_role"] for camera in cameras}
    if not cameras or unretained or len(owners) != 1:
        raise ValueError(f"the {arm} arm's wrist cameras have no single capture owner in the vision registry "
                         f"(roles {[c['role'] for c in cameras] or 'none'}, retained {list(retained)}, "
                         f"owner roles {sorted(owners) or 'none'})")
    return owners.pop()


@verb(effects=('read_files', 'write_files', 'sensor_read'), noun="vision", verb="capture", tier=SENSOR,
      role_for=RoleFrom("the xArm wrist camera owner (the vision registry's `owner_role`)", _capture_owner_role),
      summary="the wrist D405s without an executor: one capture of the xArm's wrist cameras",
      wraps=("scripts/vision_capture.py",), passthrough="vision_capture.py", args=_capture_args,
      example=("once", "/tmp/capture"),
      doc="docs/surface-formats.md",
      invariants=("Each capture carries t_wall.",
                  "Runs on the owner of the xArm's wrist cameras (vision.toml `owner_role`)."))
def vision_capture(ctx, ns, rest):
    flags = []
    if ns.fake:
        flags.append("--fake")
    if ns.from_owner:
        flags.append("--from-owner")
    return py(ctx, "scripts/vision_capture.py", ns.mode, ns.dir, *flags, *rest)


def _snapshot_args(p):
    p.add_argument("--camera", choices=("overhead", "wrist_1", "wrist_2"), default="overhead",
                   help="camera view to sample passively from the fleet Zenoh bus")
    p.add_argument("--max-width", type=int, default=768, help="resize width ceiling in pixels (160..1920)")
    p.add_argument("--quality", type=int, default=80, help="JPEG quality (30..95)")
    p.add_argument("--timeout", type=float, default=4.0, help="capture wait timeout in seconds")
    p.add_argument("--out", help="optional path to write the JPEG image")


@verb(effects=("read_files", "sensor_read", "network"), noun="vision", verb="snapshot", tier=SENSOR,
      visibility="public", output="json", args=_snapshot_args,
      summary="capture one passive JPEG frame from the overhead D555 or wrist D405 bus stream",
      wraps=("scripts/vision/snapshot.py",), doc="docs/vision.md",
      example=("--camera", "overhead", "--json"),
      invariants=("Reads passively from the running vision bus; opens no USB device and moves no arm.",
                  "Resolves the overhead-depth owner and wrist sensor roles from config/nodes.json and vision.toml."))
def vision_snapshot(ctx, ns, rest):
    args = [
        "--camera", ns.camera,
        "--max-width", str(ns.max_width),
        "--quality", str(ns.quality),
        "--timeout", str(ns.timeout),
        *(["--out", ns.out] if ns.out else []),
        *(["--json"] if ctx.json else []),
        *rest,
    ]
    return py(ctx, "scripts/vision/snapshot.py", *args)
