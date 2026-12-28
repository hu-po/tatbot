"""Local observations and explicit, bounded fleet collection; never readiness gates."""

from __future__ import annotations

import concurrent.futures
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import tatbot_profile

from tatbot_cli import nodes

SCHEMA = "tatbot.status/2"
STATES = {"ok", "failed", "unknown", "not_applicable"}


def _cpu_counters(proc=Path('/proc')):
    fields = (proc / 'stat').read_text().splitlines()[0].split()
    if fields[0] != 'cpu' or len(fields) < 9:
        raise ValueError('aggregate CPU counters unavailable')
    # Guest time is already included in user/nice; do not count it twice.
    values = [int(value) for value in fields[1:9]]
    return sum(values), values[3] + values[4]


def _cpu_usage(timeout_s, proc, sleeper):
    if timeout_s < .2:
        raise TimeoutError('insufficient time for a CPU sample')
    before = _cpu_counters(proc)
    started = time.monotonic()
    sleeper(.2)
    after = _cpu_counters(proc)
    interval = time.monotonic() - started
    total, idle = after[0] - before[0], after[1] - before[1]
    if total <= 0 or idle < 0 or idle > total:
        raise ValueError('CPU counters reset or did not advance')
    return {'busy_percent': round(100 * (total - idle) / total, 2),
            'denominator': 'all host CPU capacity', 'sample_s': round(interval, 3)}


def _memory_usage(proc):
    memory = {}
    for line in (proc / 'meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in ('MemTotal', 'MemAvailable'):
            memory[name] = int(value.split()[0]) * 1024
    if not 0 <= memory['MemAvailable'] <= memory['MemTotal'] or memory['MemTotal'] == 0:
        raise ValueError('invalid memory counters')
    return {'total_bytes': memory['MemTotal'], 'available_bytes': memory['MemAvailable'],
            'used_bytes': memory['MemTotal'] - memory['MemAvailable']}


def _disk_usage(repo):
    import tatbot_runlog
    disks = []
    for path in dict.fromkeys((Path(repo), tatbot_runlog.log_root())):
        # A not-yet-created log directory uses its nearest existing parent.
        existing = path.expanduser().resolve()
        while not existing.exists() and existing != existing.parent:
            existing = existing.parent
        usage = shutil.disk_usage(existing)
        disks.append({'path': str(path), 'sampled_path': str(existing),
                      'total_bytes': usage.total, 'used_bytes': usage.used, 'free_bytes': usage.free})
    return disks


def _resources(repo, timeout_s, *, proc=Path('/proc'), sleeper=time.sleep):
    return {'cpu': _cpu_usage(timeout_s, proc, sleeper),
            'memory': _memory_usage(proc),
            'disks': _disk_usage(repo)}


def _systemctl(scope: str, deadline: float, runner, *args: str) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('service collection deadline expired')
    reply = runner(['systemctl', '--' + scope, *args], capture_output=True, text=True, timeout=remaining)
    if reply.returncode:
        raise ValueError(reply.stderr.strip()[:300] or f'systemctl exit {reply.returncode}')
    return reply.stdout


def _parse_systemd_show(output: str, units: list[str]) -> list[dict]:
    expected = set(units)
    values = []
    for block in output.strip().split('\n\n'):
        fields = dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
        if fields.get('Id') not in expected:
            raise ValueError('service observation identity missing')
        values.append({'unit': fields['Id'], 'load': fields.get('LoadState', 'unknown'),
                       'active': fields.get('ActiveState', 'unknown'),
                       'sub': fields.get('SubState', 'unknown'),
                       'restarts': int(fields['NRestarts']) if fields.get('NRestarts') else None})
    if {row['unit'] for row in values} != expected:
        raise ValueError('service observations incomplete')
    return values


def _systemd_scope(scope: str, deadline: float, runner) -> dict:
    listed = json.loads(_systemctl(scope, deadline, runner, 'list-units', '--all', '--no-pager',
                                   '--output=json', 'tatbot*.service'))
    units = sorted({row['unit'] for row in listed})
    if any(not re.fullmatch(r'tatbot[-\w@.]+\.service', unit) for unit in units):
        raise ValueError('unexpected service unit identity')
    values = []
    if units:
        properties = _systemctl(scope, deadline, runner, 'show', '--no-pager',
                                '--property=Id,LoadState,ActiveState,SubState,NRestarts', *units)
        values = _parse_systemd_show(properties, units)
    return {'status': 'ok', 'services': values,
            'coverage': 'loaded tatbot services; absence does not establish expected service readiness'}


def _systemd_services(timeout_s, *, runner=subprocess.run):
    deadline = time.monotonic() + min(3.0, timeout_s)
    result = {}
    for scope in ('system', 'user'):
        try:
            result[scope] = _systemd_scope(scope, deadline, runner)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            result[scope] = {'status': 'unknown', 'services': None, 'reason': str(exc)}
    return result


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _exists(path: Path) -> bool:
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


def _estop_relay(device: str, nmap: dict) -> str:
    """The relay a `udp://[HOST]:PORT?from=SOURCE` e-stop reads: SOURCE's IPv4 address, or the `lan` of the
    node carrying the role SOURCE names."""
    source = (urllib.parse.parse_qs(urllib.parse.urlsplit(device).query).get("from") or [""])[0]
    try:
        return str(ipaddress.IPv4Address(source))
    except ValueError:
        lan = nmap[nodes.require_role(nmap, source)].get("lan") if source else None
        if not lan:
            raise ValueError(f"e-stop {device}: no relay address for {source!r} in config/nodes.json") from None
        return str(ipaddress.IPv4Address(lan))


_ESTOP_SOURCES = {0: "none", 1: "serial", 2: "udp"}


def _ros_status(repo: Path, node: str, timeout_s: float, *, runner=None) -> dict:
    """Query the local ROS stack through the same client `tatbot ros status` uses (never SSH)."""
    from tatbot_cli import stack, tatbot_ros

    root = tatbot_ros.home_relative(os.environ.get("TATBOT_ROS_ROOT", "~/tatbot-ros"))
    domain = os.environ.get("TATBOT_ROS_DOMAIN", "0")
    port = os.environ.get("TATBOT_ROS_PORT", "7450")
    arm = stack.drawing_arm(repo) if (repo / stack.STACK_YAML).is_file() else stack.drawing_arm()
    target = tatbot_ros.Target(node, root=root, domain=domain, port=port, local=True)
    return tatbot_ros.read_status(target, arm=arm, timeout_s=min(10.0, max(0.001, timeout_s)), runner=runner)


def _estop_fields(row: dict, arm: str) -> dict:
    """Validate and extract e-stop fields from one arm's SafetyState dict."""
    source_id = row.get("estop_source")
    if isinstance(source_id, bool) or source_id not in _ESTOP_SOURCES:
        raise ValueError(f"invalid estop_source {source_id!r}")
    estop_ok = row.get("estop_ok")
    latched = row.get("latched")
    if not isinstance(estop_ok, bool) or not isinstance(latched, bool):
        raise ValueError("estop_ok and latched must be booleans")
    age_s = row.get("estop_age_s")
    if isinstance(age_s, bool) or not isinstance(age_s, (int, float)) or not math.isfinite(age_s):
        raise ValueError(f"invalid estop_age_s {age_s!r}")
    source = _ESTOP_SOURCES[source_id]
    latch_reason = str(row.get("latch_reason") or "none")
    return {"arm": arm, "source": source, "heard": source != "none" and age_s >= 0,
            "estop_ok": estop_ok, "estop_age_s": round(float(age_s), 3),
            "latched": latched, "latch_reason": latch_reason}


def _classify_estop(fields: dict) -> tuple[str, dict, str | None]:
    """Classify validated SafetyState e-stop fields into (status, value, reason). Never ok without a live reader."""
    if not fields["estop_ok"]:
        reason = (f"e-stop not ok; arm latched ({fields['latch_reason']})" if fields["latched"]
                  else "no e-stop frame heard" if not fields["heard"]
                  else f"e-stop not ok (age {fields['estop_age_s']:.3f} s)")
        return "failed", {**fields, "state": "stopped"}, reason
    if fields["latched"]:
        return "failed", {**fields, "state": "latched"}, f"arm latched ({fields['latch_reason']})"
    if fields["source"] == "none":
        return "unknown", {**fields, "state": "none"}, "stack runs with estop=none: e-stop unknown"
    if not fields["heard"]:
        return "unknown", {**fields, "state": "unknown"}, "no e-stop frame heard yet"
    return "ok", {**fields, "state": "ok"}, None


def _estop_from_ros_status(report: dict, arm: str | None = None) -> tuple[str, dict | None, str | None]:
    """Interpret a `tatbot ros status --json` report for the drawing arm's `estop_heartbeat` row."""
    if not isinstance(report, dict):
        return "unknown", None, "no stack: e-stop unknown"
    stack = report.get("stack")
    if not isinstance(stack, dict):
        return "unknown", None, "no stack: e-stop unknown"
    if "error" in stack:
        detail = str(stack["error"]).strip()[:120]
        return "unknown", None, f"no stack: e-stop unknown ({detail})" if detail else "no stack: e-stop unknown"
    safety = stack.get("safety")
    target_arm = arm or report.get("arm")
    if not isinstance(safety, dict) or not target_arm or not isinstance(safety.get(target_arm), dict):
        suffix = f" (no SafetyState for {target_arm})" if target_arm else " (no SafetyState)"
        return "unknown", None, f"no stack: e-stop unknown{suffix}"
    try:
        fields = _estop_fields(safety[target_arm], target_arm)
    except ValueError as exc:
        return "unknown", None, f"no stack: e-stop unknown ({exc})"
    return _classify_estop(fields)


def _read_json(path: Path) -> dict | None:
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"expected an object in {path}")
    return data


def _ping(ip: str, timeout_s: float = 1.0) -> bool:
    r = subprocess.run(["ping", "-c", "1", "-W", "1", ip], capture_output=True,
                       text=True, timeout=timeout_s)
    if r.returncode not in (0, 1):
        raise OSError(r.stderr.strip() or f"ping failed with {r.returncode}")
    return r.returncode == 0


def _git(repo: Path, timeout_s: float) -> dict:
    # Viewer nodes are deliberately installed from git archives. Report the
    # deployment receipt without inventing a Git cleanliness observation.
    if not (repo / ".git").exists():
        manifest = _read_json(repo / ".tatbot-deploy.json")
        if manifest is None:
            raise ValueError(f"no Git checkout or deployment receipt at {repo}")
        sha = manifest.get("source_commit")
        if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise ValueError("deployment manifest has invalid source_commit")
        return {"sha": sha[:7], "dirty": None, "source": "deployment_manifest",
                "source_commit": sha, "content_verified": False}
    start = time.monotonic()
    def run(*args):
        remaining = timeout_s - (time.monotonic() - start)
        if remaining <= 0:
            raise TimeoutError("repository probe deadline expired")
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              timeout=remaining, check=True).stdout.strip()
    return {"sha": run("rev-parse", "--short", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _tool(repo: Path) -> dict[str, str] | None:
    """The fitted tool recorded for each arm, including the local cartridge record."""
    import tool_spec

    path = repo / tool_spec.WORKSPACE_RELPATH
    if not _exists(path):
        return None
    tools = {arm: section["tool_id"] for arm, section in tool_spec.read_workspace(repo).items()
             if isinstance(section, dict) and isinstance(section.get("tool_id"), str) and section["tool_id"]}
    if not tools:
        raise ValueError(f"no tool_id in {path}")
    return tools


def _live_run_wait(rl, row: dict) -> dict | None:
    """Enriched live CI yield state from a running local run's meta.json, or None."""
    workflow, run_id = row.get("workflow"), row.get("run_id")
    if not isinstance(workflow, str) or not isinstance(run_id, str):
        return None
    meta = rl._read_meta(rl.log_root() / workflow / run_id)
    return rl.live_ci_wait(meta)


def _runs(node: str) -> list[dict]:
    import tatbot_runlog as rl
    out = []
    for row in rl.index_runs(strict=True):
        status = rl.resolve_status(row, node=node, strict=True)
        if status.startswith("running"):
            entry = {"run_id": row["run_id"], "workflow": row.get("workflow"), "status": status}
            if status == "running" and (wait := _live_run_wait(rl, row)) is not None:
                entry["phase"] = "yielding"
                entry["ci_wait"] = wait
                entry["detail"] = rl.format_ci_wait(wait)
            out.append(entry)
    return out


def _unlanded_work(repo: Path) -> dict:
    """Worktrees on this node holding work that is not on origin/main (docs/work.md)."""
    import tatbot_work

    s = tatbot_work.summary(tatbot_work.mirror_of(repo))
    return {"unlanded": s["unlanded"], "parked": s["parked"], "stale_remote": s["stale_remote"],
            "oldest_unlanded_hours": s["oldest_unlanded_hours"], "mirror_clean": s["mirror"]["clean"]}


def _rig_power() -> dict | None:
    from tatbot_cli import rig
    state = rig.read_state()
    if state is None:
        return None
    return {"state": state["state"], "since": state.get("since"), "by": state.get("by"),
            "run_id": state.get("run_id"), "nodes": sorted(state.get("nodes", {}))}


def _inkgen(timeout_s: float = 2.0) -> dict | None:
    """Is a design generator up on this node, and how long until it stops itself?

    A stopped generator is a negative fact, not a failed collection: it is meant
    to come and go, and `tatbot inkgen ctl -- start` starts one when it is needed.
    """
    import http.client
    import urllib.error
    import urllib.request

    from tatbot_cli.verbs.web import INKGEN_PORT

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{INKGEN_PORT}/api/health",
                                    timeout=max(0.001, timeout_s)) as response:
            document = json.loads(response.read(1 << 20))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return None
        raise
    except http.client.HTTPException as exc:
        raise ValueError(f"invalid Inkgen HTTP response: {exc}") from exc
    if not isinstance(document, dict) or document.get("ok") is not True:
        raise ValueError("Inkgen health response is missing ok: true")
    return {"running": True, "model": document.get("model"), "device": document.get("device"),
            "idle_stop_s": document.get("idle_stop_s"), "idle_stop_in_s": document.get("idle_stop_in_s"),
            "last_request_unix": document.get("last_request_unix"),
            "requests_in_flight": document.get("requests_in_flight")}


def _gpu_record(nmap: dict, node: str) -> tuple[dict | None, str]:
    """The node's `gpu` record (None: no lease here) and the row's reason."""
    gpu = nmap.get(node, {}).get("gpu")
    if gpu is None:
        return None, "no `gpu` record for this node in config/nodes.json: no GPU lease"
    return gpu, "slot holders, waiters and free memory; a GPU job takes its own slot"


def _gpu_lease(gpu: dict, timeout_s: float) -> dict:
    import gpu_lease
    return gpu_lease.status(gpu, timeout_s=timeout_s)


def _fleet_services(repo: Path, nmap: dict, timeout_s: float) -> dict:
    endpoint = nodes.bus_endpoint(nmap, address="lan")
    binary = repo / "rust/target/release/fleetctl"
    if not os.access(binary, os.X_OK):
        raise ValueError("fleetctl is not deployed on this node")
    result = subprocess.run([str(binary), "--connect", endpoint, "services"],
                            capture_output=True, text=True, timeout=min(5.0, max(0.001, timeout_s)))
    if result.returncode:
        raise ValueError(f"service discovery exit {result.returncode}: {result.stderr.strip()}")
    value = json.loads(result.stdout)
    if value.get("schema") != "tatbot.services/1":
        raise ValueError("invalid service discovery schema")
    return value


class _Observer:
    """Each observation of one local status pass, against one deadline. A required
    observation that cannot be made leaves the report incomplete; a negative fact
    does not."""

    def __init__(self, node: str, deadline: float):
        self.node, self.deadline = node, deadline
        self.observations: dict[str, dict] = {}
        self.complete = True

    def __call__(self, name, probe=None, *, applicable=True, reason=None, boolean=False, value=None,
                 informational=False):
        state = "ok"
        if not applicable:
            state, value = "not_applicable", None
            reason = reason or "not owned by this node's configured roles"
        elif probe is None:
            state = "unknown"
        elif time.monotonic() >= self.deadline:
            state, value, reason = "unknown", None, "collection deadline expired"
        else:
            try:
                value = probe()
                if boolean and value is False:
                    state = "failed"
            except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
                state, value, reason = "unknown", None, f"{type(exc).__name__}: {exc}"
        self.record(name, state, value, reason=reason, applicable=applicable, informational=informational)
        return value

    def failed(self, name: str, reason: str | None = None) -> None:
        self.observations[name]["status"] = "failed"
        if reason is not None:
            self.observations[name]["reason"] = reason

    def record(self, name: str, status: str, value=None, *, reason: str | None = None,
               applicable: bool = True, informational: bool = False) -> None:
        required = applicable and not informational
        if status == "unknown" and required:
            self.complete = False
        self.observations[name] = {"node": self.node, "vantage_node": self.node, "checked_at": _utc(),
                                   "status": status, "value": value, "reason": reason, "required": required}


RIG_TURN = "whose the rig is (tatbot ros turn): null when no session holds it"


def _observe_ros_estop(observe: _Observer, repo: Path, node: str, roles: list[str], deadline: float) -> None:
    """Populate `estop_heartbeat` from the local ROS stack's SafetyState for the drawing arm, and `rig_turn` from
    the same status probe."""
    from tatbot_cli import tatbot_ros

    if "ros" not in roles:
        observe("estop_heartbeat", applicable=False, informational=True)
        observe("rig_turn", applicable=False, informational=True)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        observe.record("estop_heartbeat", "unknown", None, reason="collection deadline expired", informational=True)
        observe.record("rig_turn", "unknown", None, reason="collection deadline expired", informational=True)
        return
    try:
        report = _ros_status(repo, node, remaining)
        state, value, reason = _estop_from_ros_status(report)
        observe.record("rig_turn", "ok", report.get("turn"), reason=RIG_TURN, informational=True)
    except (tatbot_ros.VerbError, OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        detail = str(exc).strip()[:160]
        reason = f"no stack: e-stop unknown ({detail})" if detail else "no stack: e-stop unknown"
        state, value = "unknown", None
        observe.record("rig_turn", "unknown", None, reason=f"no workspace answered ({detail})" if detail else None,
                       informational=True)
    observe.record("estop_heartbeat", state, value, reason=reason, informational=True)


def _observe_gpu_lease(observe: _Observer, nmap: dict, node: str, deadline: float) -> None:
    """Populate `gpu_lease` for nodes with a `gpu` record, surfacing host GPU faults clearly."""
    gpu, gpu_reason = _gpu_record(nmap, node)
    if gpu is None:
        observe("gpu_lease", applicable=False, reason=gpu_reason)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        observe.record("gpu_lease", "unknown", None, reason="collection deadline expired")
        return
    try:
        import gpu_lease
    except ImportError as exc:
        observe.record("gpu_lease", "unknown", None, reason=f"{type(exc).__name__}: {exc}")
        return
    try:
        value = _gpu_lease(gpu, min(5.0, max(0.001, remaining)))
    except gpu_lease.MemoryUnreadableError as exc:
        detail = str(exc).strip()
        reason = f"host GPU unavailable: {detail}" if detail else "host GPU unavailable"
        observe.record("gpu_lease", "unknown", None, reason=reason)
        return
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        observe.record("gpu_lease", "unknown", None, reason=f"{type(exc).__name__}: {exc}")
        return
    observe.record("gpu_lease", "ok", value, reason=gpu_reason)


def _lights(config, lamps: dict, timeout_s: float) -> dict:
    """Each ruled lamp this node drives, as its light service accounts for it."""
    import tatbot_light_driver

    reply = tatbot_light_driver.ask_service(config.port, {"op": "status"}, timeout_s)
    if reply is None:
        raise RuntimeError(f"no light service answers on 127.0.0.1:{config.port} (tatbot-light.service)")
    served = reply.get("lamps") or {}
    return {name: {"look": lamp["look"], "layer": lamp["layer"], "link": lamp["link"],
                   "claim": (lamp.get("claim") or {}).get("look")} if (lamp := served.get(name)) else None
            for name in lamps}


def _observe_lights(observe: _Observer, repo: Path, roles: list[str], deadline: float) -> None:
    """Populate `lights` on a node that drives a lamp with rules (config/lights.json): each lamp's look and link."""
    reason = "the light service's account of each lamp with rules this node drives; lighting only, never a gate"
    if not (repo / "config/lights.json").is_file():
        observe("lights", applicable=False, informational=True, reason="no config/lights.json in this checkout")
        return
    try:
        import tatbot_light_rules
        config = tatbot_light_rules.load(repo / "config/lights.json")
    except (ImportError, OSError, ValueError) as exc:
        observe.record("lights", "unknown", None, reason=f"{type(exc).__name__}: {exc}", informational=True)
        return
    lamps = config.ruled(roles)
    observe("lights", (lambda: _lights(config, lamps, min(2.0, max(0.001, deadline - time.monotonic())))) if lamps else None,
            applicable=bool(lamps), informational=True,
            reason=reason if lamps else "config/lights.json gives this node's roles no lamp with rules")


def collect(repo: Path, *, cams: bool = False, timeout_s: float = 15.0, service_discovery: bool = True) -> dict:
    """Local only. Unknown collection failures make complete false; negative facts do not."""
    nmap = nodes.load(repo)
    node = nodes.this_node(nmap)
    roles = nodes.roles_of(nmap, node)
    started = time.monotonic()
    deadline = started + timeout_s
    observe = _Observer(node, deadline)
    observations = observe.observations

    profile = observe("profile", lambda: tatbot_profile.load(repo))
    driver = (profile or {}).get("driver") or {}
    # The profile object is used internally, only the name is a status observation.
    if profile:
        observations["profile"]["value"] = profile["name"]
    observe("repo", lambda: _git(repo, max(0.001, deadline - time.monotonic())))
    observe("host_resources", lambda: _resources(repo, deadline - time.monotonic()), informational=True)
    observe("systemd_services", lambda: _systemd_services(deadline - time.monotonic()), informational=True)
    ip = driver.get("xarm_ip")
    observe("arms.xarm", (lambda: _ping(ip, min(1.5, deadline - time.monotonic()))) if ip else None,
            applicable="ros" in roles, boolean=True, reason=None if ip else "controller address not configured")
    estop = driver.get("estop_device")
    # A serial e-stop is present when its device node is; the palette relay's (udp://) when the relay answers.
    present = (lambda: _ping(_estop_relay(estop, nmap), min(1.5, deadline - time.monotonic()))) \
        if estop and estop.startswith("udp://") else (lambda: _exists(Path(estop)))
    observe("estop_device", present if estop else None,
            applicable="estop" in roles, boolean=True, reason=None if estop else "device path not configured")
    _observe_ros_estop(observe, repo, node, roles, deadline)
    observe("arm_connection_ready", applicable="ros" in roles, informational=True,
            reason="not probed: ping does not establish driver readiness; status never opens an arm connection")
    observe("fitted_tool_last_touchoff", lambda: _tool(repo),
            reason="config/workspace.yaml record (overlaid by fitted-cartridge record on a ROS owner), not physical tool verification")
    observe("runs_running", lambda: _runs(node))
    checkout = (repo / ".git").exists()
    observe("unlanded_work", lambda: _unlanded_work(repo), applicable=checkout, informational=True,
            reason="worktrees with uncommitted or unpushed-to-main changes (tatbot work status)"
            if checkout else "this installation has no Git checkout")
    rig_state = observe("rig_power", _rig_power, informational=True,
                        reason="the `tatbot rig sleep` marker on this node; absent means never slept here")
    if rig_state and rig_state.get("state") == "asleep":
        observe.failed("rig_power", "asleep: hardware verbs refuse until `tatbot rig wake`")
    _observe_lights(observe, repo, roles, deadline)
    _observe_gpu_lease(observe, nmap, node, deadline)
    observe("inkgen", lambda: _inkgen(min(2.0, max(0.001, deadline - time.monotonic()))),
            applicable="inkgen" in roles,
            reason="the generator is started on demand and stops itself when idle; absent is normal")
    if service_discovery:
        observe("fleet_services", lambda: _fleet_services(repo, nmap, deadline - time.monotonic()), informational=True)
    if cams:
        for name, ip in nodes.cameras(repo).items():
            observe(f"cameras.{name}", lambda ip=ip: _ping(ip, min(1.5, deadline - time.monotonic())),
                    applicable="cameras-lan" in roles, boolean=True)
    return {"schema": SCHEMA, "schema_version": 2, "scope": "local", "node": node,
            "vantage_node": node, "checked_at": _utc(), "roles": roles, "complete": observe.complete,
            "elapsed_s": round(time.monotonic() - started, 3), "observations": observations}


def legacy(report: dict) -> dict:
    """Compatibility projection; unknown/non-applicable values stay null, never false."""
    if report["scope"] == "fleet":
        return {"scope": "fleet", "node": report["node"], "complete": report["complete"],
                "nodes": {n: legacy(r) if r.get("scope") == "local" else r for n, r in report["nodes"].items()}}
    out = {"node": report["node"], "roles": report["roles"], "checked_at": report["checked_at"]}
    for name, obs in report["observations"].items():
        if name in ("estop_heartbeat", "arm_connection_ready"):
            continue
        if "." in name:
            group, key = name.split(".", 1)
            out.setdefault(group, {})[key] = obs["value"]
        else:
            out[name] = obs["value"]
    return out


def _checked_at(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("checked_at timestamp must be a string")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("checked_at timestamp lacks timezone")
    return stamp


def _validate_observation(obs, node: str) -> None:
    if not isinstance(obs, dict) or obs.get("node") != node or obs.get("status") not in STATES:
        raise ValueError("invalid observation identity/state")
    _checked_at(obs.get("checked_at"))
    if ("value" not in obs or "reason" not in obs
            or not isinstance(obs.get("required"), bool) or obs.get("vantage_node") != node):
        raise ValueError("invalid observation value/reason/required/vantage")


def _validate_remote(payload, node) -> datetime:
    """Validate the collector's report and return its timestamp for the clock offset."""
    if isinstance(payload, dict) and "schema" not in payload and "node" in payload:
        raise ValueError("remote CLI returned legacy status; update the idle node's CLI to "
                         "status schema 2, then retry (status does not deploy or sync)")
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA or payload.get("scope") != "local":
        raise ValueError("collector must return a version-2 local status report")
    if payload.get("node") != node or not isinstance(payload.get("complete"), bool):
        raise ValueError("collector identity/completion mismatch")
    if payload.get("vantage_node") != node or not isinstance(payload.get("roles"), list):
        raise ValueError("collector vantage/roles missing")
    remote_time = _checked_at(payload.get("checked_at"))
    if not isinstance(payload.get("observations"), dict) or not payload["observations"]:
        raise ValueError("collector returned no observations")
    for obs in payload["observations"].values():
        _validate_observation(obs, node)
    if payload["complete"] and any(o["required"] and o["status"] == "unknown" for o in payload["observations"].values()):
        raise ValueError("complete report contains required unknown observations")
    return remote_time


def _probe_fleet_services(repo: Path, nmap: dict, here: str, timeout_s: float) -> dict:
    try:
        return {'status': 'ok', 'value': _fleet_services(repo, nmap, min(2.0, timeout_s)),
                'vantage_node': here, 'checked_at': _utc(), 'reason': None}
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        return {'status': 'unknown', 'value': None, 'vantage_node': here,
                'checked_at': _utc(), 'reason': str(exc)}


def _run_node_collector(repo: Path, nmap: dict, node: str, here: str, *, cams: bool,
                        deadline: float, runner) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("fleet collection deadline expired")
    args = ["--json", "status", "--schema-version", "2", "--timeout-s", str(remaining),
            "--no-service-discovery"]
    if cams:
        args.append("--cams")
    cmd = ([sys.executable, str(repo / "scripts/lib/tatbot_cli"), *args] if node == here else
           nodes.hop_argv(nmap, node, args, tty=False, sync=False))
    reply = runner(cmd, capture_output=True, text=True, timeout=remaining)
    if reply.returncode not in (0, 1):
        raise ValueError(f"collector exit {reply.returncode}: {reply.stderr.strip()[:300]}")
    payload = json.loads(reply.stdout)
    remote_time = _validate_remote(payload, node)
    if (reply.returncode == 0) != payload["complete"]:
        raise ValueError("collector exit code disagrees with completeness")
    payload["transport"] = {
        "vantage_node": here, "received_at": _utc(), "status": "ok",
        "reported_clock_offset_s": round(remote_time.timestamp() - time.time(), 3),
    }
    return payload


def _collect_node(repo: Path, nmap: dict, node: str, here: str, *, cams: bool,
                  deadline: float, runner) -> dict:
    checked = _utc()
    if node != here and "checkout" in nmap[node] and nmap[node]["checkout"] is None:
        return {"node": node, "vantage_node": here, "checked_at": checked,
                "status": "not_applicable", "reason": "no configured checkout", "complete": True}
    if node != here and not nodes.roles_of(nmap, node):
        # A node with no roles is retired from the fleet: nothing runs there
        # and no verb routes to it, so it is not probed. It is typically off,
        # and an ssh that waits out the whole deadline would make every
        # fleet status slow and incomplete for a host nobody depends on.
        return {"node": node, "vantage_node": here, "checked_at": checked, "roles": [],
                "status": "retired", "reason": "no roles in config/nodes.json: not collected", "complete": True}
    try:
        return _run_node_collector(repo, nmap, node, here, cams=cams, deadline=deadline, runner=runner)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        return {"node": node, "vantage_node": here, "checked_at": _utc(), "status": "unknown",
                "reason": f"{type(exc).__name__}: {exc}", "complete": False,
                "roles": nodes.roles_of(nmap, node)}


def collect_fleet(repo: Path, *, cams: bool = False, timeout_s: float = 15.0, runner=subprocess.run) -> dict:
    """At most four status collectors, all with the same overall deadline; no sync/TTY."""
    nmap = nodes.load(repo)
    here = nodes.this_node(nmap)
    targets = sorted(set(nmap) | {here})
    deadline = time.monotonic() + timeout_s
    services = _probe_fleet_services(repo, nmap, here, timeout_s)
    # subprocess.run kills/reaps timed-out local children. Queued work checks the
    # same deadline before spawning. Context shutdown therefore waits only for
    # bounded cleanup, not another per-node timeout period.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(
            targets,
            pool.map(lambda node: _collect_node(repo, nmap, node, here, cams=cams, deadline=deadline, runner=runner),
                     targets),
            strict=True,
        ))
    return {"schema": SCHEMA, "schema_version": 2, "scope": "fleet", "node": here,
            "vantage_node": here, "checked_at": _utc(), "timeout_s": timeout_s,
            "complete": all(r["complete"] for r in results.values()), "nodes": results,
            "fleet_services": services}


def render(report: dict) -> str:
    lines = [f"tatbot status — {report['scope']} from {report['vantage_node']}  {report['checked_at']}"]
    if report["scope"] == "fleet":
        for node, result in report["nodes"].items():
            if result.get("scope") == "local":
                lines.extend("  " + row for row in render(result).splitlines())
            else:
                lines.append(f"  {node}: {result['status']} — {result['reason']}")
        observations = {"fleet_services": report["fleet_services"]}
    else:
        observations = report["observations"]
    for name, obs in observations.items():
        value = json.dumps(obs["value"], ensure_ascii=False, sort_keys=True)
        lines.append(f"  {name:<28} {obs['status']:<14} {value}")
        if obs["reason"]:
            lines.append(f"    {obs['reason']}")
    lines.append("  collection " + ("complete" if report["complete"] else "incomplete (see unknown observations)"))
    return "\n".join(lines)
