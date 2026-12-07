"""Every systemd unit a manifested service supervises must actually exist.

`fleet_service.sh` names units it watches. A template unit's instance is a
runtime fact — the login user of the node that runs it — so it has to be
resolved, not written down. On 2026-09-09 an export-scrub refactor replaced the
live instance `tatbot-viewer@<user>.service` with the placeholder
`tatbot-viewer@viewer-host.service`, which reads as a node-free name and
supervises nothing: the reporter exited 5 with "supervised service is not
active" and systemd restarted it in a loop. Nothing caught it until the service
was deployed, so this is the check that would have.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVICE = REPO / "scripts/fleet_service.sh"
UNITS = REPO / "config/systemd"

# `--unit <name>` occurrences, in the order the script declares them.
UNIT_ARGUMENT = re.compile(r'--unit\s+"?([^\s"]+)"?')


def declared_units() -> list[str]:
    return UNIT_ARGUMENT.findall(SERVICE.read_text())


def manifested_units() -> set[str]:
    nodes = json.loads((REPO / "config/nodes.json").read_text())
    return {service["unit"] for node, record in nodes.items()
            if not node.startswith(("__", "//"))
            for service in record.get("services", [])}


def test_every_supervised_unit_is_a_real_unit_or_resolved_at_runtime():
    for unit in declared_units():
        if "$" in unit:
            continue  # resolved at runtime; covered by the tests below
        assert (UNITS / unit).is_file(), (
            f"{unit} is supervised but config/systemd/{unit} does not exist")


def test_a_template_instance_is_resolved_and_never_written_down():
    """`name@instance.service` where the instance is a host fact, not a constant."""
    for unit in declared_units():
        if "@" not in unit:
            continue
        instance = unit.split("@", 1)[1].removesuffix(".service")
        assert "$" in instance, (
            f"{unit} freezes a template instance; resolve it on the host that runs it")


def test_no_supervised_unit_name_carries_a_fleet_node_name():
    """The reason the placeholder was introduced is still a real requirement."""
    nodes = [n for n in json.loads((REPO / "config/nodes.json").read_text())
             if not n.startswith(("__", "//"))]
    for unit in declared_units():
        for node in nodes:
            assert not re.search(rf"(?<![a-z0-9]){re.escape(node)}(?![a-z0-9])", unit), \
                f"{unit} names node {node}; resolve it through config/nodes.json instead"


def test_the_manifest_and_the_script_agree_on_what_exists():
    units = manifested_units()
    assert units, "no node manifests any service"
    for unit in units:
        assert (UNITS / unit).is_file(), f"manifested {unit} has no template"


# --------------------------------------------------------------------------
# Readiness. `After=` orders process *starts*, so a Type=simple owner is
# "started" the moment it is exec'd -- ordering that reads like readiness and
# is not. A unit whose socket another unit orders against must therefore be
# Type=notify. On 2026-09-09 trackd exited 1 on ConnectionRefused against the
# capture owner's socket and only recovered on Restart=, ~6 s later.
# --------------------------------------------------------------------------

def directives(unit: str) -> list[tuple[str, str]]:
    """(key, value) for every `Key=value` line, comments and sections dropped."""
    pairs = []
    for line in (UNITS / unit).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", ";", "[")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        pairs.append((key.strip(), value.strip()))
    return pairs


def directive(unit: str, key: str) -> str | None:
    values = [value for name, value in directives(unit) if name == key]
    return values[-1] if values else None


def test_a_unit_ordered_after_a_socket_owner_requires_a_ready_owner():
    """Ordering only means "connectable" if the owner declares readiness."""
    checked = 0
    for unit in sorted(UNITS.glob("*.service")):
        for after in (directive(unit.name, "After") or "").split():
            if not after.endswith(".service") or not (UNITS / after).is_file():
                continue
            if not _publishes_a_socket(after):
                continue
            checked += 1
            assert directive(after, "Type") == "notify", (
                f"{unit.name} is ordered after {after}, which binds a frame "
                f"socket, but {after} is Type={directive(after, 'Type')}: systemd "
                "releases the consumer as soon as the owner forks, so this "
                "ordering cannot mean the socket is connectable. Whether this "
                "consumer subscribes today is not the point -- the next one will")
    assert checked, "no unit is ordered after a socket owner; this check went blind"


def _publishes_a_socket(unit: str) -> bool:
    """True when the unit's fleet_service.sh branch binds a frame socket.

    A branch runs from its `name)` or `a|name)` label to its `;;`, often over
    several lines, so the whole branch is searched, not the label line."""
    exec_start = directive(unit, "ExecStart") or ""
    if "fleet_service.sh" not in exec_start:
        return False
    service = exec_start.rsplit(None, 1)[-1]
    branch: list[str] = []
    for line in SERVICE.read_text().splitlines():
        label = re.match(r"\s*([\w|-]+)\)", line)
        if not branch and not (label and service in label.group(1).split("|")):
            continue
        branch.append(line)
        if line.rstrip().endswith(";;"):
            break
    return "--socket " in "\n".join(branch)


def test_zenohd_refuses_blank_and_colonless_credentials_with_exit_3(tmp_path):
    """Blank or colonless bus-credentials files must exit 3 with a clear message instead of crashing or allowing auth."""
    import shutil

    release = tmp_path / "release"
    root = release / "source"
    (release / "bin").mkdir(parents=True)
    stub = release / "bin" / "zenohd"
    stub.write_text("#!/usr/bin/env bash\nexit 0\n")
    stub.chmod(0o755)
    for rel in (
        "scripts/fleet_service.sh",
        "scripts/lib/cli_hint.sh",
        "scripts/lib/runlog.sh",
        "scripts/lib/tatbot_runlog.py",
        "scripts/lib/tatbot_cli/__init__.py",
        "scripts/lib/tatbot_cli/nodes.py",
        "config/nodes.json",
    ):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)

    node_name = next(n for n in json.loads((REPO / "config/nodes.json").read_text()) if not n.startswith(("__", "//")))
    for content in ("", "   \n\n", "fleetuser\n", "fleetuser:\n"):
        creds = tmp_path / "creds"
        creds.write_text(content)
        creds.chmod(0o600)
        env = {
            **os.environ,
            "TATBOT_NODE": node_name,
            "TATBOT_LOG_ROOT": str(tmp_path / "logs"),
            "TATBOT_BUS_CREDENTIALS": str(creds),
            "TATBOT_NO_HINT": "1",
        }
        proc = subprocess.run(["bash", str(root / "scripts/fleet_service.sh"), "zenohd"],
                              env=env, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 3, f"content={content!r} rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r}"
        assert "has no user:password line" in (proc.stdout + proc.stderr)

    creds = tmp_path / "creds"
    creds.write_text("fleetuser:secret:pw\n")
    creds.chmod(0o600)
    ok = subprocess.run(
        ["bash", str(root / "scripts/fleet_service.sh"), "zenohd"],
        env={
            **os.environ,
            "TATBOT_NODE": node_name,
            "TATBOT_LOG_ROOT": str(tmp_path / "logs"),
            "TATBOT_BUS_CREDENTIALS": str(creds),
            "TATBOT_NO_HINT": "1",
        },
        capture_output=True, text=True, timeout=15,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr


def test_posed_omits_output_by_default_and_records_when_requested(tmp_path):
    source, run_dir = tmp_path / "release/source", tmp_path / "run"
    lib = source / "scripts/lib"
    lib.mkdir(parents=True)
    (source / "scripts/fleet_service.sh").write_text(SERVICE.read_text())
    (lib / "tatbot_cli").symlink_to(REPO / "scripts/lib/tatbot_cli", target_is_directory=True)
    (source / "config").symlink_to(REPO / "config", target_is_directory=True)
    (lib / "cli_hint.sh").write_text("cli_hint::note() { :; }\n")
    (lib / "runlog.sh").write_text(f'runlog::init() {{ RUN_DIR={run_dir}; }}\nrunlog::run() {{ printf "%s\\n" "$@"; }}\n')
    cal = tmp_path / "home/tatbot-logs/vision/calibration-current.json"
    cal.parent.mkdir(parents=True)
    cal.write_text('{"cameras": {"overhead_depth_color": {}, "overhead_depth_depth": {}}}')
    node = next(n for n in json.loads((REPO / "config/nodes.json").read_text()) if not n.startswith(("__", "//")))
    env = {**os.environ, "HOME": str(tmp_path / "home"), "TATBOT_NODE": node, "TATBOT_POSE_MODEL_DIR": str(tmp_path)}
    env.pop("TATBOT_POSE_RECORD", None)
    off = subprocess.run(["bash", str(source / "scripts/fleet_service.sh"), "posed"], env=env, capture_output=True, text=True, timeout=15)
    assert off.returncode == 0 and "--output" not in off.stdout.splitlines() and "bodies.jsonl" not in off.stdout
    assert "pose recording off" in off.stderr and "TATBOT_POSE_RECORD=1" in off.stderr
    on = subprocess.run(["bash", str(source / "scripts/fleet_service.sh"), "posed"], env={**env, "TATBOT_POSE_RECORD": "1"}, capture_output=True, text=True, timeout=15)
    argv = on.stdout.splitlines()
    assert on.returncode == 0 and argv[argv.index("--output") + 1] == f"{run_dir}/bodies.jsonl"
    assert f"recording poses to {run_dir}/bodies.jsonl" in on.stderr
