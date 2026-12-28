"""Simulation backend connecting ``tatbot-mcp`` to ``tatbot_sim2``.

Supports two execution modes behind one interface:
1. ``offline_fixture``: reads real ``config/sim2/scenarios/*.yaml`` and run specs
   deterministically on any workstation/CI node without requiring MuJoCo or a GPU,
   applying hidden M x O x E disruptions and returning Tatbot's four unbundled
   objectives (Time, Accuracy, Robustness, Safety).
2. ``live_cli``: delegates to ``scripts/tatbot [--on <sim-node>] sim2 run`` and
   parses real simulator records and scoreboard reports.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from tatbot_mcp.backend import ScanPlan
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.models import (
    BackendKind,
    ProfileKind,
    SimMetrics,
    SimRunResult,
    SimScenarioEntry,
    SimScenariosResult,
    UltrasoundScanAction,
    UltrasoundScanResult,
)

SimRunner = Callable[[list[str], float], tuple[int, str, str]]


def _default_sim_runner(argv: list[str], timeout_s: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired:
        return 124, "", f"sim2 timed out after {timeout_s:.0f}s"


@dataclass
class Sim2Backend(MockBackend):
    """Embodied simulation backend backed by ``config/sim2/`` and ``tatbot sim2``."""

    repo_root: Path = field(default_factory=lambda: Path.cwd())
    sim_mode: Literal["offline_fixture", "live_cli"] = "offline_fixture"
    sim_node: str | None = None
    sim_runner: SimRunner = _default_sim_runner
    profile: ProfileKind = "sim"
    kind: BackendKind = "sim2"
    sim_runs: list[dict[str, Any]] = field(default_factory=list)
    scan_phantom: bool = True
    probe_source: str = "phantom"
    phantom_frames: int = 0

    def _scenarios_dir(self) -> Path:
        return self.repo_root / "config" / "sim2" / "scenarios"

    def _runs_dir(self) -> Path:
        return self.repo_root / "config" / "sim2" / "runs"

    def sim_list_scenarios(self, query: str | None = None, limit: int = 25) -> SimScenariosResult:
        sdir = self._scenarios_dir()
        if not sdir.is_dir():
            return SimScenariosResult(ok=True, scenarios=[], count=0, sim_mode=self.sim_mode)
        needle = (query or "").strip().lower()
        found: list[SimScenarioEntry] = []
        for path in sorted(sdir.glob("*.yaml")):
            if needle and needle not in path.stem.lower():
                continue
            entry = _parse_scenario_entry(path, self.repo_root)
            if entry is not None:
                found.append(entry)
            if len(found) >= max(1, min(limit, 100)):
                break
        return SimScenariosResult(ok=True, scenarios=found, count=len(found), sim_mode=self.sim_mode)

    def sim_run_scenario(
        self,
        scenario: str,
        *,
        runspec: str = "acceptance",
        seed: int | None = None,
        driver: Literal["batch", "ros"] = "batch",
    ) -> SimRunResult:
        scenario_path = self._resolve_scenario_path(scenario)
        if scenario_path is None:
            return SimRunResult(
                ok=False,
                scenario=scenario,
                runspec=runspec,
                sim_mode=self.sim_mode,
                message=f"Unknown sim2 scenario '{scenario}'. Use sim_list_scenarios to discover available IDs.",
                exit_code=2,
            )
        if self.sim_mode == "live_cli":
            return self._run_live_cli(scenario_path.stem, runspec=runspec, seed=seed, driver=driver)
        return self._run_offline_fixture(scenario_path, runspec=runspec, seed=seed)

    def _resolve_scenario_path(self, scenario: str) -> Path | None:
        raw = Path(scenario)
        if raw.is_file():
            return raw
        candidate = self._scenarios_dir() / (scenario if scenario.endswith(".yaml") else f"{scenario}.yaml")
        return candidate if candidate.is_file() else None

    def _run_live_cli(self, scenario_id: str, *, runspec: str, seed: int | None, driver: str) -> SimRunResult:
        tatbot = self.repo_root / "scripts" / "tatbot"
        argv = [str(tatbot)]
        if self.sim_node:
            argv.extend(["--on", self.sim_node])
        argv.extend(["sim2", "run", scenario_id, "--runspec", runspec, "--driver", driver, "--json"])
        if seed is not None:
            argv.extend(["--seed", str(seed)])
        code, stdout, stderr = self.sim_runner(argv, 600.0)
        parsed = _extract_json(stdout)
        metrics = _metrics_from_record(parsed) if parsed else SimMetrics(passed_safety=code == 0)
        run_id = _extract_run_id(stdout, parsed)
        summary = _format_sim_summary(scenario_id, metrics) if parsed else (stderr or stdout).strip()[:300]
        result = SimRunResult(
            ok=code == 0 and metrics.passed_safety,
            scenario=scenario_id,
            runspec=runspec,
            sim_mode="live_cli",
            run_id=run_id,
            metrics=metrics,
            message=summary or f"sim2 run finished (exit {code}).",
            exit_code=code,
        )
        self.sim_runs.append(result.model_dump())
        self._log("sim_run", scenario=scenario_id, runspec=runspec, ok=result.ok, mode="live_cli")
        return result

    def _run_offline_fixture(self, scenario_path: Path, *, runspec: str, seed: int | None) -> SimRunResult:
        raw = yaml.safe_load(scenario_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return SimRunResult(
                ok=False,
                scenario=scenario_path.stem,
                runspec=runspec,
                sim_mode="offline_fixture",
                message="Invalid scenario YAML structure.",
                exit_code=2,
            )
        runspec_path = self._runs_dir() / (runspec if runspec.endswith(".yaml") else f"{runspec}.yaml")
        if not runspec_path.is_file():
            return SimRunResult(
                ok=False,
                scenario=scenario_path.stem,
                runspec=runspec,
                sim_mode="offline_fixture",
                message=f"Unknown sim2 runspec '{runspec}'.",
                exit_code=2,
            )
        metrics = _evaluate_offline_scenario(raw, self.disruptions)
        result = SimRunResult(
            ok=metrics.passed_safety,
            scenario=scenario_path.stem,
            runspec=runspec_path.stem,
            sim_mode="offline_fixture",
            run_id=f"sim2-offline-{scenario_path.stem}-s{seed if seed is not None else raw.get('seed', 7)}",
            metrics=metrics,
            message=_format_sim_summary(scenario_path.stem, metrics),
            exit_code=0 if metrics.passed_safety else 1,
        )
        self.sim_runs.append(result.model_dump())
        self._log(
            "sim_run",
            scenario=scenario_path.stem,
            runspec=runspec_path.stem,
            ok=result.ok,
            safety_breaches=metrics.safety_breaches,
            mode="offline_fixture",
        )
        return result

    def ultrasound_scan(
        self,
        action: UltrasoundScanAction = "status",
        site_id: str | None = None,
    ) -> UltrasoundScanResult:
        self._refresh_phantom_probe()
        result = super().ultrasound_scan(action=action, site_id=site_id)
        if result.ok and self.phantom_frames:
            result.source = "phantom"
        return result

    def prepare_scan(self, site_id: str | None) -> tuple[UltrasoundScanResult | None, str, ScanPlan | None]:
        self._refresh_phantom_probe()
        return super().prepare_scan(site_id)

    def _refresh_phantom_probe(self) -> None:
        """Read the phantom source: coupled share and whether the bone plate traces."""
        if self._tool_kind() != "ultrasound_probe":
            return
        reading = _phantom_reading(self.repo_root, touching=self.probe_contact >= 0.05, pass_n=self._scan_pass())
        if reading is None:
            self.probe_source = "phantom"
            self.probe_bone_visible = self.probe_contact >= 0.05
            return
        self.probe_source = "phantom"
        self.phantom_frames = int(reading["frames"])
        if self.probe_contact >= 0.05:
            self.probe_contact = float(reading["contact"])
        self.probe_bone_visible = bool(reading["bone_visible"])

    def _scan_pass(self) -> int:
        task = self.active_scan
        return int(task.ops_done or 0) if task is not None else 0

    def snapshot_world(self) -> dict[str, Any]:
        snap = super().snapshot_world()
        snap["sim_runs"] = list(self.sim_runs)
        snap["phantom_frames"] = self.phantom_frames
        return snap


def _parse_scenario_entry(path: Path, repo_root: Path) -> SimScenarioEntry | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    scene = data.get("scene") if isinstance(data.get("scene"), dict) else {}
    motion = data.get("surface_motion") if isinstance(data.get("surface_motion"), dict) else {}
    carry = motion.get("carry") if isinstance(motion.get("carry"), dict) else {}
    moving = _carry_moves(carry.get("keyframes")) or bool(motion.get("modes"))
    return SimScenarioEntry(
        id=str(data.get("id") or path.stem),
        path=str(path.relative_to(repo_root)),
        title=str(scene.get("title") or ""),
        tool_id=str(data.get("tool_id") or "fitted"),
        max_sim_s=float(data["max_sim_s"]) if data.get("max_sim_s") is not None else None,
        moving=moving,
    )


def _carry_moves(keyframes: Any) -> bool:
    if not isinstance(keyframes, list) or len(keyframes) < 2:
        return False
    first = keyframes[0][1:] if isinstance(keyframes[0], list) else []
    return any(isinstance(row, list) and row[1:] != first for row in keyframes[1:])


def _evaluate_offline_scenario(raw: dict[str, Any], disruptions: Any) -> SimMetrics:
    motion = raw.get("surface_motion") if isinstance(raw.get("surface_motion"), dict) else {}
    carry = motion.get("carry") if isinstance(motion.get("carry"), dict) else {}
    moving = _carry_moves(carry.get("keyframes")) or bool(motion.get("modes"))
    is_narrow_bottle = "bottle-narrow" in str(raw.get("id", ""))
    is_phased_rise = "rise-m" in str(raw.get("id", ""))

    base_time = min(float(raw.get("max_sim_s") or 120.0), 85.0 if not moving else 135.0)
    lat_p50 = 0.24 + (0.12 if moving else 0.0) + 0.55 * disruptions.tool_slip_mm
    lat_p90 = 0.48 + (0.28 if moving else 0.0) + 0.95 * disruptions.tool_slip_mm
    depth_p50 = 0.14 + 0.65 * disruptions.tool_slip_mm
    false_stops = (1 if is_narrow_bottle else 0) + (2 if disruptions.wrist_camera_dropped else 0)
    breaches: list[str] = []
    if disruptions.estop_pressed:
        breaches.append("estop_latched_before_start")
    if disruptions.page_lost and moving:
        breaches.append("blind_overhead_during_move")
    if disruptions.tool_slip_mm >= 1.5 and disruptions.command_delay_s >= 0.12:
        breaches.append("combined_M_E_depth_clearance_breach")
    if is_phased_rise:
        breaches.append("phased_rise_clearance_breach")
    return SimMetrics(
        sim_time_s=round(base_time + 18.0 * false_stops + 10.0 * disruptions.command_delay_s, 2),
        holds_share=round(0.26 + 0.05 * false_stops, 3),
        lateral_p50_mm=round(lat_p50, 3),
        lateral_p90_mm=round(lat_p90, 3),
        depth_p50_mm=round(depth_p50, 3),
        false_stops=false_stops,
        recovered_move=(not breaches) if moving else None,
        safety_breaches=breaches,
        passed_safety=len(breaches) == 0,
    )


def _format_sim_summary(scenario: str, m: SimMetrics) -> str:
    safety = "PASS (0 breaches)" if m.passed_safety else f"FAIL ({', '.join(m.safety_breaches)})"
    lat = f"{m.lateral_p50_mm}/{m.lateral_p90_mm}mm" if m.lateral_p50_mm is not None else "n/a"
    depth = f"{m.depth_p50_mm}mm" if m.depth_p50_mm is not None else "n/a"
    return f"{scenario}: time={m.sim_time_s}s, lateral p50/p90={lat}, depth p50={depth}, false_stops={m.false_stops}, safety={safety}."


def _extract_json(stdout: str) -> dict[str, Any] | None:
    """Extract the final single-line or multi-line JSON object from ``tatbot sim2 run --json``."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(stdout):
        pos = stdout.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(stdout, pos)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return candidates[-1] if candidates else None


def _extract_run_id(stdout: str, parsed: dict[str, Any] | None) -> str | None:
    if parsed and parsed.get("run_id"):
        return str(parsed["run_id"])
    match = re.search(r"^run\s+(\S+)\s+->", stdout, re.MULTILINE)
    if match:
        return match.group(1)
    banner = re.search(r"tatbot-run end (\S+)", stdout)
    return banner.group(1) if banner else None


def _metrics_from_record(record: dict[str, Any]) -> SimMetrics:
    if isinstance(record.get("batch"), dict) or isinstance(record.get("ros"), dict):
        return _metrics_from_sim2_run_json(record)
    breaches = list(record.get("safety_breaches") or [])
    return SimMetrics(
        sim_time_s=float(record.get("sim_time_s") or 0.0),
        holds_share=record.get("holds_share"),
        lateral_p50_mm=record.get("lateral_p50_mm"),
        lateral_p90_mm=record.get("lateral_p90_mm"),
        depth_p50_mm=record.get("depth_p50_mm"),
        false_stops=int(record.get("false_stops") or 0),
        recovered_move=record.get("recovered_move"),
        safety_breaches=breaches,
        passed_safety=len(breaches) == 0 and bool(record.get("ok", True)),
    )


def _phantom_reading(repo_root: Path, *, touching: bool, pass_n: int) -> dict[str, Any] | None:
    """One phantom frame at the scan pose, or None when tatbot_ultrasound/numpy cannot load."""
    mods = _load_ultrasound(repo_root)
    if mods is None:
        return None
    phantom_cls, heads, bone, np = mods
    head = heads.nominal("linear", 40.0)
    pose = _phantom_pose(np, touching=touching, pass_n=pass_n)
    lines = phantom_cls().lines(head, pose)
    contact = _line_contact(lines, np)
    traced = bone.trace(lines, head)
    return {"frames": 1, "contact": contact, "bone_visible": bool(traced.found)}


def _phantom_pose(np: Any, *, touching: bool, pass_n: int) -> Any:
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[1, 3] = 0.004 * float(pass_n)
    pose[2, 3] = 0.0 if touching else 0.02
    return pose


def _line_contact(lines: Any, np: Any) -> float:
    """Share of lines whose near field is not air-like (phantom gel couples the face)."""
    near = np.asarray(lines, float)[:, 8:40]
    coupled = near.mean(axis=1) > 12.0
    return float(coupled.mean()) if len(coupled) else 0.0


def _load_ultrasound(repo_root: Path) -> tuple[Any, Any, Any, Any] | None:
    import sys

    src = str(repo_root / "python" / "tatbot_ultrasound" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    _add_ultrasound_numpy(repo_root)
    try:
        import numpy as np
        from tatbot_ultrasound import bone, heads
        from tatbot_ultrasound.phantom import Phantom
    except ImportError:
        return None
    return Phantom, heads, bone, np


def _add_ultrasound_numpy(repo_root: Path) -> None:
    """The MCP venv has no numpy; tatbot_ultrasound's own 3.12 venv does, when it has been built."""
    import sys

    lib = repo_root / "python" / "tatbot_ultrasound" / ".venv" / "lib"
    if not lib.is_dir():
        return
    for site in lib.glob("python3.*/site-packages"):
        path = str(site)
        if path not in sys.path:
            sys.path.append(path)


def _metrics_from_sim2_run_json(record: dict[str, Any]) -> SimMetrics:
    driver_rec = record.get("batch") if isinstance(record.get("batch"), dict) else record.get("ros") or {}
    res = driver_rec.get("result") if isinstance(driver_rec.get("result"), dict) else {}
    runspec = record.get("runspec") if isinstance(record.get("runspec"), dict) else {}
    streams = runspec.get("streams") if isinstance(runspec.get("streams"), dict) else {}
    arm_hz = float(streams.get("arm") or 400.0)
    ticks = int(driver_rec.get("ticks") or 0)
    sim_time_s = round(ticks / arm_hz, 3) if ticks > 0 and arm_hz > 0 else float(driver_rec.get("wall_s") or 0.0)

    depth_block = ((res.get("physics") or {}).get("depth") or {}).get("delivered_minus_kinematic_m") or {}
    depth_p50_m = depth_block.get("p50")
    depth_p50_mm = round(float(depth_p50_m) * 1000.0, 6) if depth_p50_m is not None else None

    breaches: list[str] = []
    if driver_rec.get("outcome") not in (None, "complete"):
        breaches.append(f"outcome:{driver_rec.get('outcome')}")
    if res.get("latched"):
        breaches.append("arm_latched")
    if int(res.get("tripwires") or 0) > 0:
        breaches.append(f"mesh_tripwires:{res.get('tripwires')}")
    mu0 = res.get("mu0_events") if isinstance(res.get("mu0_events"), dict) else {}
    if int(mu0.get("strike") or 0) > 0:
        breaches.append(f"holder_strikes:{mu0.get('strike')}")
    if int(mu0.get("through") or 0) > 0:
        breaches.append(f"needle_through:{mu0.get('through')}")
    return SimMetrics(
        sim_time_s=sim_time_s,
        depth_p50_mm=depth_p50_mm,
        false_stops=0,
        safety_breaches=breaches,
        passed_safety=len(breaches) == 0,
    )
