"""Real-rig backend wrapping existing ``tatbot`` CLI and ``station/bin/*`` tools.

Keeps zero duplicated ROS, palette, or compile logic: every command routes through
the repository's single CLI contract (``scripts/tatbot``) and station helper scripts.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tatbot_mcp.backend import LIVE_DEMO_MIN, normalize_design_key, parse_palette_updates
from tatbot_mcp.models import (
    ArmSafetySnapshot,
    BackendKind,
    CalibrateResult,
    CameraKind,
    CameraSnapshotResult,
    DesignEntry,
    DesignsResult,
    DrawResult,
    LiveState,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotEvent,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    StopOrLandResult,
    TaskSnapshot,
    TaskStatusResult,
)


@dataclass(frozen=True)
class CmdResult:
    """Normalized subprocess output."""

    code: int
    stdout: str
    stderr: str = ""

    @property
    def combined(self) -> str:
        return "\n".join(part for part in (self.stdout.strip(), self.stderr.strip()) if part).strip()


Runner = Callable[[list[str], float], CmdResult]


def _subprocess_run(argv: list[str], timeout_s: float, env: dict[str, str] | None = None) -> CmdResult:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)
        return CmdResult(code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    except FileNotFoundError as exc:
        return CmdResult(code=127, stdout="", stderr=str(exc))
    except subprocess.TimeoutExpired:
        return CmdResult(code=124, stdout="", stderr=f"command timed out after {timeout_s:.0f}s")


def _last_json_object(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _tail(text: str, lines: int = 16) -> str:
    kept = [ln for ln in text.splitlines() if not ln.startswith("Follow it with")]
    return "\n".join(kept[-lines:])


def _clean_ink_error(text: str) -> str:
    cleaned = re.sub(r" \(station-inks water=CUP\)", "", text)
    return re.sub(
        r" ?Load (?:the ink|it), declare it with `tatbot ros palette load`, then prepare again\.",
        " Nothing was started. Tell the person what is missing and record it with palette once loaded.",
        cleaned,
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass
class RealBackend:
    """Thin adapter delegating directly to ``tatbot`` and ``station/bin/*``."""

    repo_root: Path
    station_dir: Path | None = None
    profile: ProfileKind = "station"
    kind: BackendKind = "real"
    runner: Runner | None = None
    ros_status_ttl_s: float = 15.0
    cancel_poll_s: float = 2.0
    cancel_wait_polls: int = 30
    _land_refused_reason: str | None = field(default=None, init=False)
    _ros_cache: dict[str, Any] | None = field(default=None, init=False)
    _ros_cache_err: str | None = field(default=None, init=False)
    _ros_cache_at: float = field(default=0.0, init=False)
    _seen_tasks: dict[str, str] = field(default_factory=dict, init=False)
    _events: list[RobotEvent] = field(default_factory=list, init=False)
    _next_event_id: int = field(default=1, init=False)

    def _run(self, argv: list[str], timeout_s: float) -> CmdResult:
        if self.runner is not None:
            return self.runner(argv, timeout_s)
        return _subprocess_run(argv, timeout_s, env=self._cmd_env())

    def _cmd_env(self) -> dict[str, str]:
        env = dict(os.environ)
        prefixes: list[str] = []
        if self.station_dir:
            prefixes.append(str(self.station_dir / "bin"))
        prefixes.append(str(self.repo_root / "scripts"))
        local_bin = str(Path.home() / ".local" / "bin")
        prefixes.append(local_bin)
        existing = env.get("PATH", "")
        env["PATH"] = ":".join([*prefixes, existing]) if existing else ":".join(prefixes)
        if self.station_dir:
            env.setdefault("TATBOT_STATION_DIR", str(self.station_dir))
        return env

    def _tatbot(self) -> str:
        script = self.repo_root / "scripts" / "tatbot"
        return str(script) if script.exists() else "tatbot"

    def _station_bin(self, name: str) -> str:
        if self.station_dir:
            candidate = self.station_dir / "bin" / name
            if candidate.exists():
                return str(candidate)
        repo_candidate = self.repo_root / "station" / "bin" / name
        if repo_candidate.exists():
            return str(repo_candidate)
        return name

    def _station_root(self) -> Path:
        return self.station_dir or Path(os.environ.get("TATBOT_STATION_DIR", "") or ".")

    def _invalidate_ros_cache(self) -> None:
        self._ros_cache_at = 0.0

    def _run_progress(self, verb: Literal["draw", "setup"]) -> TaskSnapshot | None:
        res = self._run([self._station_bin("station-progress"), verb], 20.0)
        if res.code != 0:
            return None
        data = _last_json_object(res.stdout)
        if not data or data.get("status") == "no_run" or not data.get("run"):
            return None
        return _task_from_progress(verb, data)

    def _ros_status_json(self, *, force: bool = False) -> tuple[dict[str, Any] | None, str | None]:
        now = time.monotonic()
        if not force and self._ros_cache_at > 0 and (now - self._ros_cache_at) < self.ros_status_ttl_s:
            return self._ros_cache, self._ros_cache_err
        res = self._run([self._tatbot(), "ros", "status", "--json"], 30.0)
        self._ros_cache_at = now
        if res.code != 0:
            self._ros_cache, self._ros_cache_err = None, _tail(res.combined, 4) or f"exit {res.code}"
            return self._ros_cache, self._ros_cache_err
        data = _last_json_object(res.stdout)
        self._ros_cache, self._ros_cache_err = (data, None) if data else (None, "invalid JSON from ros status")
        return self._ros_cache, self._ros_cache_err

    def _live_stack_flags(self) -> list[str]:
        status, _ = self._ros_status_json()
        effective = str((status or {}).get("effective") or "")
        match = re.search(r"\bpattern=(\S+)", effective)
        return ["--pattern", match.group(1)] if match else []

    def live_state(self, *, force_ros: bool = False) -> LiveState:
        status, err = self._ros_status_json(force=force_ros)
        draw = self._run_progress("draw")
        cal = self._run_progress("setup")
        asleep = _read_rig_asleep()
        self._record_transition("draw", draw)
        self._record_transition("calibrate", cal)
        if err or status is None:
            return LiveState(
                backend="real",
                profile=self.profile,
                reachable=False,
                unreachable_reason=err or "ros status unavailable",
                rig_asleep=asleep,
                active_draw=draw,
                active_calibrate=cal,
            )
        arm_snap = _arm_snapshot_from_status(status, draw, cal, self._land_refused_reason)
        if asleep:
            arm_snap.blockers.insert(0, "rig is asleep (call rig_power(action='wake') first)")
            arm_snap.ready_to_draw = False
        if arm_snap.landed:
            self._land_refused_reason = None
        return LiveState(
            backend="real",
            profile=self.profile,
            reachable=True,
            rig_asleep=asleep,
            arm=arm_snap,
            active_draw=draw,
            active_calibrate=cal,
        )

    def _record_transition(self, verb: str, snap: TaskSnapshot | None) -> None:
        if snap is None or not snap.task_id:
            return
        key = f"{snap.task_id}:{snap.status}:{snap.held_reason or ''}"
        prev = self._seen_tasks.get(verb)
        self._seen_tasks[verb] = key
        if prev is None or prev == key:
            return
        was_running = prev.startswith(f"{snap.task_id}:running:")
        if snap.status == "held" and snap.held_reason:
            self._push_event("task_held", f"The {verb} is HELD: {snap.held_reason}.", snap.task_id)
        elif was_running and snap.status != "running":
            summary = " ".join(part for part in (verb, snap.design, snap.status) if part)
            if snap.not_landed_reason:
                summary += f" (arm held over skin: {snap.not_landed_reason})"
            kind_map: dict[str, Literal["task_finished", "task_cancelled", "task_failed"]] = {
                "completed": "task_finished",
                "cancelled": "task_cancelled",
            }
            self._push_event(kind_map.get(snap.status, "task_failed"), summary, snap.task_id)

    def _push_event(
        self,
        kind: Literal["task_started", "task_held", "task_finished", "task_failed", "task_cancelled", "safety", "info"],
        message: str,
        task_id: str | None,
    ) -> None:
        self._events.append(RobotEvent(seq=self._next_event_id, kind=kind, message=message, task_id=task_id))
        self._next_event_id += 1
        if len(self._events) > 64:
            self._events = self._events[-64:]

    def robot_state(self, detail: Literal["summary", "hardware", "stencil"] = "summary") -> RobotStateResult:
        state = self.live_state(force_ros=True)
        if detail == "hardware":
            res = self._run([self._tatbot(), "rig", "check"], 120.0)
            ok = res.code == 0
            return RobotStateResult(ok=ok, detail=detail, state=state, report=_tail(res.combined, 24), exit_code=res.code)
        if detail == "stencil":
            res = self._run([self._tatbot(), "ros", "page", "--seconds", "5"], 60.0)
            return RobotStateResult(
                ok=res.code == 0,
                detail=detail,
                state=state,
                report=_tail(res.combined, 12),
                exit_code=res.code,
                error=None if res.code == 0 else _tail(res.combined, 4),
            )
        if not state.reachable:
            return RobotStateResult(
                ok=False,
                detail=detail,
                state=state,
                report=f"Hardware unreachable: {state.unreachable_reason}",
                exit_code=5,
                error=state.unreachable_reason,
            )
        msg = "Ready to draw." if state.arm.ready_to_draw else f"Not ready: {'; '.join(state.arm.blockers)}."
        return RobotStateResult(ok=True, detail=detail, state=state, report=msg, exit_code=0)

    def camera_snapshot(
        self,
        camera: CameraKind = "overhead",
        max_width: int = 768,
    ) -> tuple[CameraSnapshotResult, bytes | None]:
        clamped = max(160, min(1920, int(max_width)))
        argv = [self._tatbot(), "vision", "snapshot", "--camera", camera, "--max-width", str(clamped), "--json"]
        res = self._run(argv, 25.0)
        data = _last_json_object(res.stdout)
        if res.code != 0 or not data or not data.get("ok") or not data.get("data_base64"):
            err = (data or {}).get("error") or _tail(res.combined, 4) or f"exit {res.code}"
            return (
                CameraSnapshotResult(ok=False, camera=camera, message=str(err), exit_code=res.code or 5, error=str(err)),
                None,
            )
        raw = base64.b64decode(str(data["data_base64"]))
        width = int(data.get("width") or 0)
        height = int(data.get("height") or 0)
        meta = CameraSnapshotResult(
            ok=True,
            camera=camera,
            sensor=str(data.get("sensor") or ""),
            width=width,
            height=height,
            mime_type=str(data.get("mime_type") or "image/jpeg"),
            stamp_ns=int(data.get("stamp_ns") or 0),
            bytes_len=len(raw),
            source=str(data.get("source") or "zenoh_bus"),
            message=f"Captured {camera} frame ({width}x{height} JPEG, {len(raw)} B).",
            exit_code=0,
        )
        return meta, raw

    def designs(self, action: Literal["list", "show"] = "list", design: str | None = None) -> DesignsResult:
        if action == "list":
            return self._list_designs()
        if not design or not design.strip():
            return DesignsResult(ok=False, action="show", message="Specify a design name.", exit_code=2)
        resolved = self._resolve_design(normalize_design_key(design))
        if resolved is None:
            return DesignsResult(ok=False, action="show", message=f"No design named '{design}'.", exit_code=2)
        kind, target = resolved
        err = self._ensure_preview_ready(kind, target)
        if err:
            return DesignsResult(ok=False, action="show", message=err, exit_code=3)
        program = target / "prepared" / "program.json"
        if program.is_file():
            self._run([self._station_bin("station-preview"), str(program)], 30.0)
        minutes = _minutes_of(target)
        entry = DesignEntry(name=target.name, kind=kind, minutes=minutes)
        suffix = f" (about {minutes} min)" if minutes else ""
        return DesignsResult(
            ok=True,
            action="show",
            shown=entry,
            preview_ready=True,
            message=f"Preview ready for {target.name}{suffix}.",
            exit_code=0,
        )

    def _list_designs(self) -> DesignsResult:
        res = self._run([self._station_bin("station-demo")], 30.0)
        base = self._station_root()
        entries = _parse_demo_list(res.stdout, base / "demo") if res.code == 0 else []
        entries.extend(_list_station_designs(base / "designs"))
        return DesignsResult(
            ok=res.code == 0 or bool(entries),
            action="list",
            designs=entries,
            message=_tail(res.combined, 20) if res.code else f"{len(entries)} design(s) available.",
            exit_code=0 if (res.code == 0 or entries) else res.code,
        )

    def _ensure_preview_ready(self, kind: Literal["demo", "station"], target: Path) -> str | None:
        layered = kind == "demo" or (target / "jobs").is_dir()
        if not layered or (target / "prepared" / "preview.svg").is_file():
            return None
        arg = target.name if kind == "demo" else str(target)
        prep = self._run([self._station_bin("station-demo"), "prepare", arg], 180.0)
        if prep.code != 0:
            return _clean_ink_error(_tail(prep.combined, 6))
        return None

    def _resolve_design(self, key: str) -> tuple[Literal["demo", "station"], Path] | None:
        base = self._station_root()
        demo_dir = base / "demo" / key
        if demo_dir.is_dir() and (demo_dir / "jobs").is_dir():
            return "demo", demo_dir
        designs_root = base / "designs"
        if not designs_root.is_dir():
            return None
        exact = designs_root / key
        if exact.is_dir():
            return "station", exact
        for child in sorted(designs_root.iterdir(), reverse=True):
            if child.is_dir() and key in child.name:
                return "station", child
        return None

    def _prepare_target(
        self,
        kind: Literal["demo", "station"],
        target: Path,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
    ) -> tuple[str | None, int | None, bool, str]:
        existing = target / "prepared" / "program.json"
        summary = _read_json(target / "prepared" / "summary.json")
        is_default = kind == "demo" and summary.get("default") is True
        if dry_dips and kind == "station" and not (target / "jobs").is_dir():
            return self._compile_black_station_design(target, dry_dips=dry_dips)
        if in_air and existing.is_file() and _program_has_dips_if_needed(existing, dry_dips):
            return str(existing), _minutes_of(target), is_default, ""
        if kind == "demo" or (target / "jobs").is_dir():
            arg = target.name if kind == "demo" else str(target)
            prep = self._run([self._station_bin("station-demo"), "prepare", arg], 180.0)
            match = re.search(r"tatbot ros draw (\S+)", prep.stdout)
            if prep.code != 0 or not match:
                return None, None, False, _clean_ink_error(_tail(prep.combined, 6))
            minutes = _minutes_of(target) or _extract_minutes(prep.stdout)
            return match.group(1), minutes, is_default, ""
        return self._compile_black_station_design(target)

    def _fitted_tool_id(self) -> str | None:
        res = self._run([self._tatbot(), "ros", "cartridge", "status", "--json"], 20.0)
        if res.code != 0:
            return None
        data = _last_json_object(res.stdout)
        tool_id = (data or {}).get("tool_id")
        return str(tool_id) if tool_id else None

    def _palette_ink_for_cap(self, cap_slot: str) -> str:
        res = self._run([self._station_bin("station-inks")], 30.0)
        data = _last_json_object(res.stdout) if res.code == 0 else None
        slot = ((data or {}).get("slots") or {}).get(cap_slot) if isinstance(data, dict) else None
        ink_id = slot.get("ink_id") if isinstance(slot, dict) else None
        return str(ink_id) if ink_id else "nighthawk_black"

    def _compile_black_station_design(
        self,
        target: Path,
        *,
        dry_dips: str | None = None,
    ) -> tuple[str | None, int | None, bool, str]:
        out_dir = target / "prepared" / f"dry-dips-{dry_dips.lower()}" if dry_dips else target / "prepared"
        program = out_dir / "program.json"
        summary_path = out_dir / "summary.json"
        fitted_tool = self._fitted_tool_id()
        if program.is_file() and summary_path.is_file() and _program_matches_tool(program, fitted_tool):
            return str(program), _minutes_of_summary(summary_path), False, ""
        argv = self._compile_argv(target, out_dir, fitted_tool, dry_dips)
        res = self._run(argv, 180.0)
        stats = _last_json_object(res.stdout)
        if res.code != 0 or not stats:
            return None, None, False, f"compile failed: {_tail(res.combined, 5)}"
        minutes = round(float(stats.get("est_s") or 0) / 60.0)
        summary = {"minutes": minutes, "strokes": stats.get("strokes"), "dips": stats.get("dips")}
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
        return str(program), minutes, False, ""

    def _compile_argv(self, target: Path, out_dir: Path, fitted_tool: str | None, dry_dips: str | None) -> list[str]:
        size_mm = (_read_json(target / "job.json").get("size_mm") or [None])[0]
        argv = [self._tatbot()]
        if fitted_tool and not dry_dips:
            argv.extend(["--ee-tool", fitted_tool])
        argv.extend(["ros", "compile", str(target / "acq" / "artwork.json"), "--at=0,0"])
        if dry_dips:
            inks_path = self._write_dry_dip_inks(target, out_dir, fitted_tool or "lutin-3rl-bugpin", dry_dips)
            argv.extend(["--inks", str(inks_path)])
        if size_mm:
            argv.extend(["--width", str(size_mm)])
        argv.extend(["-o", str(out_dir)])
        return argv

    def _write_dry_dip_inks(self, target: Path, out_dir: Path, tool_id: str, cap: str) -> Path:
        cap_slot = _cap_slot_name(cap)
        ink_id = self._palette_ink_for_cap(cap_slot)
        artwork = _read_json(target / "acq" / "artwork.json")
        job = _read_json(target / "job.json")
        pens = ((job.get("drawing_set") or {}).get("pens") or [{}])
        pen_id = str(pens[0].get("id") or "pen0")
        sha = str(artwork.get("content_sha256") or "")
        out_dir.mkdir(parents=True, exist_ok=True)
        inks_path = out_dir / "inks.yaml"
        lines = [
            "format: tatbot-inks",
            "version: 3",
            "substrate: silicon_skin",
            "resources:",
            f"- id: {ink_id}",
            f"  tool_id: {tool_id}",
            f"  ink_id: {ink_id}",
            "  pen_mode: ride",
            f"  slot: {cap_slot}",
            "  activation:",
            "    method: rinse",
            "    slot: rinse_cup",
            "    ink_id: water",
            "bindings:",
            f"- artwork_sha256: {sha}",
            f"  pen_id: {pen_id}",
            f"  resource_id: {ink_id}",
        ]
        inks_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return inks_path

    def make_design(self, subject: str, size_mm: int = 35, colour: bool = False) -> MakeDesignResult:
        clamped = max(20, min(60, int(size_mm)))
        argv = [self._station_bin("station-design"), subject, "--size-mm", str(clamped), "--no-show"]
        if colour:
            argv.append("--colour")
        res = self._run(argv, 300.0)
        match = re.search(r"^design:\s*(.+)$", res.stdout, re.MULTILINE)
        if res.code != 0 or not match:
            return MakeDesignResult(
                ok=False,
                size_mm=clamped,
                colour=colour,
                message=_tail(res.combined, 6),
                exit_code=res.code or 1,
            )
        design_dir = Path(match.group(1).strip())
        program, minutes, _, err = self._prepare_target("station", design_dir)
        if err or not program:
            return MakeDesignResult(
                ok=False,
                design=design_dir.name,
                size_mm=clamped,
                colour=colour,
                message=f"Created {design_dir.name}, but {err}",
                exit_code=1,
            )
        self._run([self._station_bin("station-preview"), program], 30.0)
        return MakeDesignResult(
            ok=True,
            design=design_dir.name,
            size_mm=clamped,
            colour=colour,
            minutes=minutes,
            message=f"Created {design_dir.name} ({clamped} mm, about {minutes or '?'} min).",
        )

    def palette(self, assignments: str | None = None, drop: str | None = None) -> PaletteResult:
        updates, levels = parse_palette_updates(assignments, drop)
        if (assignments or drop) and not updates and not levels:
            return PaletteResult(
                ok=False,
                message="No valid palette slot updates parsed (use ink=SLOT such as true_blue=M1).",
                exit_code=2,
            )
        argv = [self._station_bin("station-inks")]
        if updates or levels:
            tokens = [
                f"{ink}={slot}@{levels[slot]:g}" if slot in levels else f"{ink}={slot}"
                for slot, ink in sorted(updates.items())
            ]
            argv.extend(["--update", *tokens])
        res = self._run(argv, 120.0)
        return PaletteResult(ok=res.code == 0, message=_tail(res.combined, 20), exit_code=res.code)

    def prepare_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> tuple[DrawResult | None, str]:
        cap = _normalize_dry_dip_cap(dry_dips)
        if dry_dips and cap is None:
            msg = "dry_dips requires a valid cap (L1..L3, M1..M4, S1..S10)."
            return DrawResult(ok=False, status="refused", message=msg, exit_code=2), ""
        if resume:
            return self._prepare_resume(from_stroke, in_air=in_air, dry_dips=cap)
        if dry_dips and not in_air:
            return DrawResult(ok=False, status="refused", message="dry_dips requires in_air=True.", exit_code=2), ""
        if not design or not design.strip():
            return DrawResult(ok=False, status="refused", message="Specify a design name.", exit_code=2), ""
        resolved = self._resolve_design(normalize_design_key(design))
        if resolved is None:
            return DrawResult(ok=False, status="refused", design=design, message=f"No design named '{design}'.", exit_code=2), ""
        kind, target = resolved
        program, minutes, is_default, err = self._prepare_target(kind, target, in_air=in_air, dry_dips=cap)
        if err or not program:
            status: Literal["failed", "missing_inks"] = "failed" if err.startswith("compile failed") else "missing_inks"
            return DrawResult(ok=False, status=status, design=target.name, message=err, exit_code=1 if status == "failed" else 3), ""
        if (minutes or 0) > LIVE_DEMO_MIN and not long_ok and not is_default:
            return (
                DrawResult(
                    ok=False,
                    status="needs_long_confirmation",
                    design=target.name,
                    minutes=minutes,
                    alternatives=["lettering-top", "lettering-bottom"],
                    message=f"{target.name} takes about {minutes} min (over {LIVE_DEMO_MIN} min). Confirm with long_ok=True.",
                    exit_code=3,
                ),
                "",
            )
        mode = f" in the air (dry dips over {cap})" if (in_air and cap) else (" in the air" if in_air else "")
        return None, f"{target.name}{mode}, about {minutes or '?'} min"

    def _prepare_resume(self, from_stroke: str | None, *, in_air: bool, dry_dips: str | None) -> tuple[DrawResult | None, str]:
        prev = self._run_progress("draw")
        if not prev or not prev.program:
            return DrawResult(ok=False, status="refused", message="No previous draw to resume.", exit_code=2), ""
        if prev.status in ("running", "held"):
            return DrawResult(ok=False, status="refused", task=prev, message="A draw is still running.", exit_code=6), ""
        rehearse = in_air or prev.rehearse
        mode = f" in the air (dry dips over {dry_dips})" if (rehearse and dry_dips) else (" in the air" if rehearse else "")
        where = f"from {from_stroke}" if from_stroke else "where it stopped"
        return None, f"resume {prev.design or 'drawing'}{mode} {where}"

    def execute_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> DrawResult:
        cap = _normalize_dry_dip_cap(dry_dips)
        if resume:
            return self._execute_resume(from_stroke, in_air=in_air, dry_dips=cap)
        resolved = self._resolve_design(normalize_design_key(design or ""))
        if resolved is None:
            return DrawResult(ok=False, status="refused", design=design, message=f"No design named '{design}'.", exit_code=2)
        kind, target = resolved
        program, _, _, err = self._prepare_target(kind, target, in_air=in_air, dry_dips=cap)
        if err or not program:
            return DrawResult(ok=False, status="failed", design=target.name, message=err, exit_code=1)
        self._run([self._station_bin("station-preview"), "--clear"], 30.0)
        argv = [self._tatbot(), "ros", "draw", program, "--detach"]
        if in_air:
            argv.append("--rehearse")
        if in_air and cap:
            argv.extend(["--dry-dips", cap])
        res = self._run(argv, 150.0)
        self._invalidate_ros_cache()
        if res.code == 0:
            self._land_refused_reason = None
        return DrawResult(
            ok=res.code == 0,
            status="started" if res.code == 0 else ("refused" if res.code == 3 else "failed"),
            task=self._run_progress("draw"),
            design=target.name,
            message=_tail(res.combined, 10),
            exit_code=res.code,
        )

    def _execute_resume(self, from_stroke: str | None, *, in_air: bool = False, dry_dips: str | None = None) -> DrawResult:
        prev = self._run_progress("draw")
        if not prev or not prev.program or not prev.task_id:
            return DrawResult(ok=False, status="refused", message="No previous draw to resume.", exit_code=2)
        argv = [self._tatbot(), "ros", "draw", prev.program, "--resume", prev.task_id, "--detach"]
        if in_air or prev.rehearse:
            argv.append("--rehearse")
        if (in_air or prev.rehearse) and dry_dips:
            argv.extend(["--dry-dips", dry_dips])
        if from_stroke:
            digits = re.search(r"\d+", from_stroke)
            if digits:
                argv.extend(["--from-op", f"s{int(digits.group(0)):04d}"])
        res = self._run(argv, 150.0)
        self._invalidate_ros_cache()
        if res.code == 0:
            self._land_refused_reason = None
        return DrawResult(
            ok=res.code == 0,
            status="resumed" if res.code == 0 else "failed",
            task=self._run_progress("draw"),
            design=prev.design,
            message=_tail(res.combined, 10),
            exit_code=res.code,
        )

    def prepare_stop_or_land(self) -> tuple[StopOrLandResult | None, bool, str]:
        draw = self._run_progress("draw")
        if draw and draw.status in ("running", "held"):
            return None, False, ""
        cal = self._run_progress("setup")
        if cal and cal.status == "running":
            return (
                StopOrLandResult(
                    ok=False,
                    status="calibration_active",
                    task=cal,
                    message="Calibration cannot be stopped from software; use the e-stop.",
                    exit_code=3,
                ),
                False,
                "",
            )
        state = self.live_state(force_ros=True)
        if state.reachable and state.arm.landed:
            return StopOrLandResult(ok=True, status="already_landed", message="Arm is already landed."), False, ""
        if self._land_refused_reason:
            return None, True, "land the arm from over the skin (everyone must be clear of the needles)"
        return None, True, "land the arm"

    def execute_stop_or_land(self, *, land: bool) -> StopOrLandResult:
        self._invalidate_ros_cache()
        if not land:
            return self._execute_cancel()
        state = self.live_state(force_ros=True)
        arm = state.arm.arm or "xarm"
        res = self._run([self._tatbot(), "ros", "decide", arm, "land"], 180.0)
        self._invalidate_ros_cache()
        refused = re.search(r'not landing:\s*([^"]*?)(?:\. The arm holds there|")', res.combined)
        if res.code == 0:
            self._land_refused_reason = None
            return StopOrLandResult(ok=True, status="landed", message=_tail(res.combined, 6))
        if refused:
            self._land_refused_reason = refused.group(1)
            return StopOrLandResult(
                ok=False,
                status="held_over_skin",
                held_over_skin_reason=refused.group(1),
                message=f"NOT landed ({refused.group(1)}). Clear needles before asking to land again.",
                exit_code=res.code,
            )
        return StopOrLandResult(ok=False, status="failed", message=_tail(res.combined, 6), exit_code=res.code)

    def _execute_cancel(self) -> StopOrLandResult:
        res = self._run([self._tatbot(), "ros", "cancel"], 60.0)
        if res.code != 0:
            return StopOrLandResult(
                ok=False,
                status="failed",
                task=self._run_progress("draw"),
                message=_tail(res.combined, 6) or "Cancel command failed; suggest the e-stop.",
                exit_code=res.code,
            )
        snap = self._wait_cancel_settle()
        self._invalidate_ros_cache()
        if snap and snap.not_landed_reason:
            self._land_refused_reason = snap.not_landed_reason
            return StopOrLandResult(
                ok=True,
                status="held_over_skin",
                task=snap,
                held_over_skin_reason=snap.not_landed_reason,
                message=f"Stopped, but arm holds over skin ({snap.not_landed_reason}); clear needles before landing.",
                exit_code=0,
            )
        return StopOrLandResult(
            ok=True,
            status="cancelled",
            task=snap,
            message="Stopped drawing; arm lifted and landed." if (snap and snap.status != "running") else _tail(res.combined, 6),
            exit_code=0,
        )

    def _wait_cancel_settle(self) -> TaskSnapshot | None:
        snap: TaskSnapshot | None = None
        for _ in range(max(1, self.cancel_wait_polls)):
            snap = self._run_progress("draw")
            if snap is None or snap.status != "running":
                return snap
            if self.cancel_poll_s > 0:
                time.sleep(self.cancel_poll_s)
        return snap

    def execute_calibrate(self, resume_from: str | None = None) -> CalibrateResult:
        argv = [
            self._tatbot(),
            "ros",
            "setup",
            "--hardware",
            "real",
            "--estop",
            "udp",
            "--rerun",
            *self._live_stack_flags(),
        ]
        if resume_from:
            argv.extend(["--from", resume_from])
        argv.append("--detach")
        res = self._run(argv, 150.0)
        self._invalidate_ros_cache()
        return CalibrateResult(
            ok=res.code == 0,
            status="started" if res.code == 0 else ("refused" if res.code == 3 else "failed"),
            task=self._run_progress("setup"),
            resume_from=resume_from,
            message=_tail(res.combined, 10),
            exit_code=res.code,
        )

    def task_status(self, events_since: int = 0) -> TaskStatusResult:
        draw = self._run_progress("draw")
        cal = self._run_progress("setup")
        self._record_transition("draw", draw)
        self._record_transition("calibrate", cal)
        unread = [e for e in self._events if e.seq > events_since]
        cursor = self._events[-1].seq if self._events else events_since
        return TaskStatusResult(
            ok=True,
            draw=draw,
            calibrate=cal,
            event_cursor=cursor,
            events=unread,
            message="Queried live task status.",
        )

    def milestone(self, name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult:
        if not name:
            res = self._run([self._station_bin("station-timeline")], 60.0)
            warn = "CHECK BEFORE MORE DIPS" if "CHECK BEFORE MORE DIPS" in res.stdout else None
            return MilestoneResult(ok=res.code == 0, timeline=_tail(res.stdout, 40), warning=warn, exit_code=res.code)
        argv = [self._station_bin("station-mark")]
        if at:
            argv.extend(["--at", at])
        argv.append(name)
        if note:
            argv.append(note)
        res = self._run(argv, 30.0)
        return MilestoneResult(ok=res.code == 0, recorded=name, timeline=_tail(res.combined, 6), exit_code=res.code)

    def rig_power(self, action: RigPowerAction = "status") -> RigPowerResult:
        timeouts: dict[RigPowerAction, float] = {"status": 30.0, "sleep": 180.0, "wake": 240.0}
        res = self._run([self._tatbot(), "--json", "rig", action], timeouts[action])
        if action != "status":
            self._invalidate_ros_cache()
        result = _rig_power_from_cmd(action, res)
        if result.ok and action != "status":
            self._push_event("info", result.message, None)
        return result

    def execute_power_off(self) -> PowerOffResult:
        res = self._run([self._tatbot(), "rig", "off"], 300.0)
        self._invalidate_ros_cache()
        return PowerOffResult(
            ok=res.code == 0,
            status="shutting_down" if res.code == 0 else "failed",
            message=_tail(res.combined, 10),
            exit_code=res.code,
        )

    def sim_list_scenarios(self, query: str | None = None, limit: int = 25) -> SimScenariosResult:
        return SimScenariosResult(ok=False, scenarios=[], count=0)

    def sim_run_scenario(
        self,
        scenario: str,
        *,
        runspec: str = "acceptance",
        seed: int | None = None,
        driver: Literal["batch", "ros"] = "batch",
    ) -> SimRunResult:
        return SimRunResult(
            ok=False,
            scenario=scenario,
            runspec=runspec,
            sim_mode="live_cli",
            message="Simulation tools are disabled on the real hardware backend.",
            exit_code=3,
        )


def _design_name_from_program(program: str | None) -> str | None:
    if not program:
        return None
    parts = Path(program).parts
    for idx, part in enumerate(parts):
        if part in ("demo", "designs") and idx + 1 < len(parts):
            return parts[idx + 1]
    return Path(program).name


def _task_from_progress(verb: Literal["draw", "setup"], data: dict[str, Any]) -> TaskSnapshot:
    raw_status = str(data.get("status", "none"))
    if data.get("held"):
        status = "held"
    elif raw_status == "running":
        status = "running"
    elif raw_status == "ok":
        status = "completed"
    elif data.get("ended") == "cancelled":
        status = "cancelled"
    else:
        status = "failed"
    program = data.get("program")
    return TaskSnapshot(
        task_id=str(data.get("run")),
        verb="draw" if verb == "draw" else "calibrate",
        status=status,  # type: ignore[arg-type]
        design=_design_name_from_program(program),
        program=program,
        rehearse=bool(data.get("rehearse", False)),
        minutes=float(data.get("minutes") or 0.0),
        ops_done=int(data.get("ops_done") or 0),
        ops_total=data.get("ops"),
        step=data.get("step"),
        held_reason=data.get("held"),
        error=data.get("error"),
        not_landed_reason=data.get("not_landed"),
    )


def _arm_snapshot_from_status(
    status: dict[str, Any],
    draw: TaskSnapshot | None,
    cal: TaskSnapshot | None,
    land_refused: str | None,
) -> ArmSafetySnapshot:
    arm_name = str(status.get("arm") or "xarm")
    safety = ((status.get("stack") or {}).get("safety") or {}).get(arm_name) or {}
    units = list((status.get("units") or {}).values())
    stack_up = bool(units) and all(u == "active" for u in units)
    page_measured = int((((status.get("page") or {}).get("summary") or {}).get("measured")) or 0)
    held_reason = land_refused or (draw.not_landed_reason if draw and draw.status != "running" else None)
    landed = bool(safety.get("landed", False))
    blockers = _collect_blockers(stack_up, safety, held_reason, landed, page_measured, draw, cal)
    return ArmSafetySnapshot(
        arm=arm_name,
        stack_up=stack_up,
        estop_ok=bool(safety.get("estop_ok", True)),
        latched=bool(safety.get("latched", False)),
        latch_reason=str(safety.get("latch_reason") or "none"),
        controller_error=bool(safety.get("controller_error", False)),
        landed=landed,
        held_over_skin_reason=held_reason if not landed else None,
        stencil_visible=page_measured > 0,
        ready_to_draw=not blockers,
        blockers=blockers,
    )


def _collect_blockers(
    stack_up: bool,
    safety: dict[str, Any],
    held_reason: str | None,
    landed: bool,
    page_measured: int,
    draw: TaskSnapshot | None,
    cal: TaskSnapshot | None,
) -> list[str]:
    blockers: list[str] = []
    if not stack_up:
        blockers.append("drawing stack is down")
    if not safety.get("estop_ok", True):
        blockers.append("e-stop is pressed")
    if safety.get("latched"):
        blockers.append(f"arm is latched ({safety.get('latch_reason', 'unknown')})")
    if safety.get("controller_error"):
        blockers.append("controller error active")
    if held_reason and not landed:
        blockers.append("arm holds over skin after refused landing")
    if page_measured <= 0:
        blockers.append("overhead camera does not see the stencil")
    if (draw and draw.status in ("running", "held")) or (cal and cal.status == "running"):
        blockers.append("another run is active")
    return blockers


def _read_rig_asleep() -> bool:
    override = os.environ.get("TATBOT_RIG_STATE")
    path = Path(override).expanduser() if override else Path.home() / "tatbot-logs" / "rig" / "state.json"
    data = _read_json(path)
    return data.get("state") == "asleep"


def _rig_power_from_cmd(action: RigPowerAction, res: CmdResult) -> RigPowerResult:
    data = _last_json_object(res.stdout) or {}
    raw_state = str(data.get("state") or "")
    nodes_map = data.get("nodes") if isinstance(data.get("nodes"), dict) else {}
    notes = [str(n) for n in (data.get("notes") or [])] if isinstance(data.get("notes"), list) else []
    asleep = raw_state == "asleep" if raw_state else (action == "sleep" if res.code == 0 else _read_rig_asleep())
    if res.code == 0:
        status: Literal["awake", "asleep", "unknown"] = "asleep" if asleep else ("awake" if raw_state == "awake" else "unknown")
        summary = f"Rig is {status}." if status != "unknown" else f"Rig power state: {raw_state or 'unknown'}."
        if notes:
            summary = f"{summary} {'; '.join(notes[:2])}"
        return RigPowerResult(
            ok=True,
            action=action,
            status=status,
            rig_asleep=asleep,
            nodes=nodes_map,
            notes=notes,
            message=summary,
            exit_code=0,
        )
    fail_status: Literal["refused", "busy", "failed"] = (
        "refused" if res.code == 3 else ("busy" if res.code == 6 else "failed")
    )
    msg = _tail(res.stderr or res.stdout, 6) or "; ".join(notes[:2]) or f"rig {action} failed (exit {res.code})"
    return RigPowerResult(
        ok=False,
        action=action,
        status=fail_status,
        rig_asleep=asleep,
        nodes=nodes_map,
        notes=notes,
        message=msg,
        exit_code=res.code,
    )


def _normalize_dry_dip_cap(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    cap = raw.strip().upper()
    if re.fullmatch(r"L[1-3]|M[1-4]|S(?:[1-9]|10)", cap):
        return cap
    return None


def _cap_slot_name(cap: str) -> str:
    prefix = {"L": "inkcap_large_", "M": "inkcap_medium_", "S": "inkcap_small_"}[cap[0]]
    return f"{prefix}{cap[1:]}"


def _program_has_dips_if_needed(program_path: Path, dry_dips: str | None) -> bool:
    if not dry_dips:
        return True
    data = _read_json(program_path)
    return any(isinstance(op, dict) and op.get("kind") == "dip" for op in (data.get("ops") or ()))


def _minutes_of_summary(summary_path: Path) -> int | None:
    raw = _read_json(summary_path).get("minutes")
    return int(round(float(raw))) if raw is not None else None


def _program_matches_tool(program_path: Path, fitted_tool: str | None) -> bool:
    if not fitted_tool:
        return True
    data = _read_json(program_path)
    for res in data.get("resources") or ():
        tool = res.get("tool") if isinstance(res, dict) else None
        if isinstance(tool, dict) and tool.get("id"):
            return str(tool["id"]) == fitted_tool
    return False


def _minutes_of(design_dir: Path) -> int | None:
    raw = _read_json(design_dir / "prepared" / "summary.json").get("minutes")
    return int(round(float(raw))) if raw is not None else None


def _parse_demo_list(stdout: str, demo_root: Path) -> list[DesignEntry]:
    entries: list[DesignEntry] = []
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        name, summary = line.split(":", 1)
        clean_name = name.strip()
        minutes = _minutes_of(demo_root / clean_name) if demo_root.is_dir() else None
        entries.append(
            DesignEntry(
                name=clean_name,
                kind="demo",
                summary=summary.strip(),
                minutes=minutes,
                default="DEFAULT" in summary,
            )
        )
    return entries


def _list_station_designs(designs_root: Path, limit: int = 8) -> list[DesignEntry]:
    if not designs_root.is_dir():
        return []
    dirs = sorted((p for p in designs_root.iterdir() if p.is_dir()), reverse=True)[:limit]
    return [DesignEntry(name=d.name, kind="station", minutes=_minutes_of(d)) for d in dirs]


def _extract_minutes(text: str) -> int | None:
    match = re.search(r"about\s+(\d+)\s+min", text)
    return int(match.group(1)) if match else None
