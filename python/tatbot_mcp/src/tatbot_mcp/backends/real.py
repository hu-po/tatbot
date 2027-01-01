"""Real-rig backend wrapping existing ``tatbot`` CLI and ``station/bin/*`` tools.

ROS, compile and the palette write go through ``scripts/tatbot`` and
``station/bin/station-inks``. An assignment's cap names (L1–L3, M1–M4, S1–S10,
and the rinse cup) are recognised here first, the same caps ``station-inks`` accepts.
Ink words are sent as typed — that command maps them onto catalog ids — except
``none``, which it spells ``empty``. The write is ``station-inks --update``.
"""

from __future__ import annotations

import base64
import calendar
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from tatbot_mcp.backend import (
    BOX_STOP_WORDS,
    BOX_STOPPED,
    CALIB_STEPS,
    CARTRIDGE_STEP,
    DEPTH_HOLD_WORDS,
    DESIGN_MM,
    DRAWING_ONLY,
    LIVE_DEMO_MIN,
    PALETTE_UNREAD,
    PROBE_FITTED,
    SWAP_TOOL_IDS,
    DrawPlan,
    ScanPlan,
    already_fitted_swap,
    calibration_stopped,
    cartridge_step_result,
    closeup_failed,
    closeup_refusal,
    design_size_mm,
    draw_changed_while_waiting,
    explain_fault_from_state,
    guided_swap_result,
    held_words,
    is_palette_slot,
    live_faults,
    log_words,
    normalize_design_key,
    parse_palette_updates,
    program_sha256,
    restart_refusal,
    run_busy,
    same_draw_request,
    stale_started,
    stale_up_to_date,
    steps_from_cartridge_next,
    stop_pressed_result,
    swap_busy_refusal,
    swapped_result,
    take_draw_plan,
    tool_kind_for,
    unreadable_from_stroke,
)
from tatbot_mcp.backends.cmd import CmdResult, Runner
from tatbot_mcp.backends.cmd import last_json_object as _last_json_object
from tatbot_mcp.backends.cmd import tail as _tail
from tatbot_mcp.backends.real_scan import (
    WAKE_S,
    RealScan,
    is_scan_program,
    landing_kept,
    not_landed_words,
    over_skin,
)
from tatbot_mcp.backends.spot_keeper import NOT_LEARNED, SpotKeeper, write_spot_page
from tatbot_mcp.models import (
    ArmSafetySnapshot,
    BackendKind,
    CalibrateResult,
    CalibrationPart,
    CameraKind,
    CameraSnapshotResult,
    ConstellationAction,
    ConstellationResult,
    DesignEntry,
    DesignsResult,
    DrawResult,
    LiveState,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PlaceResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotEvent,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    SkinPreviewResult,
    StopOrLandResult,
    TaskSnapshot,
    TaskStatusResult,
    ToolSwapTarget,
)
from tatbot_mcp.placement import (
    FOREARM_LAYOUT_FILE,
    Placement,
    at_spot,
    check_centred_placement,
    choose_place,
    corridor_from_layout,
    design_extent,
    is_forearm_site,
    is_head_site,
    layout_from_constellation_record,
    layout_from_mapping,
    load_design_strokes,
    not_drawn_on,
    read_layout_file,
)
from tatbot_mcp.spots import Board, Shape, SpotWord, design_shape

# How a fitted marker draws, as in the paint-marker runs on a real forearm that worked: the balanced pace lifts a pen
# that is no needle with skin that reads over the field and drops a needle's slow touchdowns, stroke ends move rather
# than stop on the skin, and nobody sits under minutes of wrist-camera views after the drawing. A program compiled
# from the fitted marker carries no substrate, so `tatbot ros draw` would choose none of this by itself.
HOLD_BUTTONS = " On this screen: Down until the tip touches, then Take depth."
MARKER_LINE_MM = 3.0   # its line on silicone with the depth taken by hand, about 1 mm past the touch
MARKER_RUN_OPTIONS = ("--pace=balanced", "--ends=fly", "--no-inspect")
# Every drawing that meets the skin starts at a depth hold, set by hand (owner, 2026-12-16): the pen stops over its
# first stroke, Fn+S lowers it until the tip touches, Fn+W lifts it, Fn+E takes the depth for the whole run. ROS owns
# the first sample's height (pen.trim.hold.start_m) and the ledger owns a resumed trim.
DEPTH_HOLD = "--depth-hold"
STOPPED_BEFORE_START = "The drawing was stopped, or the chat was cleared, before it started. The arm did not draw."
LAST_PROBE_FILE = "last-probe"   # in the station directory: the ultrasound probe the arm had last
# A head's page is where the overhead camera last found bare skin on it: kept this long, so that the drawing sent is the
# one that was approved, and measured again after it or once the head may have moved.
HEAD_PAGE_FILE, HEAD_PAGE_TTL_S = "head-page.json", 300.0


def _subprocess_run(argv: list[str], timeout_s: float, env: dict[str, str] | None = None) -> CmdResult:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)
        return CmdResult(code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    except FileNotFoundError as exc:
        return CmdResult(code=127, stdout="", stderr=str(exc))
    except subprocess.TimeoutExpired:
        return CmdResult(code=124, stdout="", stderr=f"command timed out after {timeout_s:.0f}s")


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


# How long `tatbot ros constellation` watches the overhead for each action (its own defaults).
CONSTELLATION_WATCH_S: dict[str, float] = {"enroll": 20.0, "measure": 5.0, "status": 2.0, "forget": 0.0}


@dataclass
class RealBackend(RealScan, SpotKeeper):
    """Thin adapter delegating directly to ``tatbot`` and ``station/bin/*``."""

    repo_root: Path
    station_dir: Path | None = None
    profile: ProfileKind = "station"
    kind: BackendKind = "real"
    runner: Runner | None = None
    ros_status_ttl_s: float = 15.0
    # How many pictures a new single-colour design offers the visitor to pick from on the kiosk's screen.
    design_options: int = 2
    cancel_poll_s: float = 2.0
    cancel_wait_polls: int = 30
    _land_refused_reason: str | None = field(default=None, init=False)
    _ros_cache: dict[str, Any] | None = field(default=None, init=False)
    _ros_cache_err: str | None = field(default=None, init=False)
    _ros_cache_at: float = field(default=0.0, init=False)
    _ros_refresh: threading.Thread | None = field(default=None, init=False)
    _tool_refresh: threading.Thread | None = field(default=None, init=False)
    _ros_generation: int = field(default=0, init=False)   # counts invalidations; a reading from before one is dropped
    _ros_refresh_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _wake_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _tool_cache: str | None = field(default=None, init=False)
    _tool_cache_at: float = field(default=0.0, init=False)
    _seen_tasks: dict[str, str] = field(default_factory=dict, init=False)
    _events: list[RobotEvent] = field(default_factory=list, init=False)
    # From the clock, so that a restarted daemon's notices come after the last the page has read.
    _next_event_id: int = field(default_factory=lambda: int(time.time()), init=False)
    _draw_plan: DrawPlan | None = field(default=None, init=False)
    _stops: int = field(default=0, init=False)              # stops asked for; a draw prepared before one never starts
    _draw_pending: bool = field(default=False, init=False)  # a draw is being prepared, approved or sent
    _swap_unfinished: str | None = field(default=None, init=False)   # recorded, with the stack still on the last tool
    _seen_open: dict[str, float] = field(default_factory=dict, init=False)   # when each run was last seen going
    ultrasound_status: dict[str, Any] | None = None
    active_scan: TaskSnapshot | None = field(default=None, init=False)
    _scan_plan: ScanPlan | None = field(default=None, init=False)   # the scan whose command is starting it now
    probe_bone_visible: bool | None = field(default=None, init=False)
    forearm_layout: dict[str, Any] | None = None
    last_placement_mm: tuple[float, float] | None = field(default=None, init=False)
    # The design the 3D limb shows at the spot, and since when: a clear drops it.
    _shown_design: tuple[Path, float] | None = field(default=None, init=False)
    _spot_shown: tuple[Any, ...] | None = field(default=None, init=False)
    _spot_board: Board = field(default_factory=Board, init=False)
    _drawn_program: str | None = field(default=None, init=False)   # the run whose drawing was kept last
    _spot_words: str = field(default="", init=False)               # where the draw being prepared goes on the limb
    _limb_shapes: dict[str, bool] = field(default_factory=dict, init=False)   # the scan sites the arm has measured

    def _run(self, argv: list[str], timeout_s: float) -> CmdResult:
        if self.runner is not None:
            return self.runner(argv, timeout_s)
        return _subprocess_run(argv, timeout_s, env=self._cmd_env())

    def _cmd_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # The daemon runs in its own uv environment: `uv run` sets VIRTUAL_ENV and puts that environment's bin first
        # on PATH. What it runs are the station's scripts and the tatbot CLI, made for the system Python, and a
        # `#!/usr/bin/env python3` script would otherwise start this environment's Python, which has no Pillow for
        # station-design and station-preview.
        own_bins = {str(Path(sys.prefix) / "bin")}
        if venv := env.pop("VIRTUAL_ENV", None):
            own_bins.add(str(Path(venv) / "bin"))
        prefixes: list[str] = []
        if self.station_dir:
            prefixes.append(str(self.station_dir / "bin"))
        prefixes.append(str(self.repo_root / "scripts"))
        local_bin = str(Path.home() / ".local" / "bin")
        prefixes.append(local_bin)
        existing = ":".join(part for part in env.get("PATH", "").split(":") if part and part not in own_bins)
        env["PATH"] = ":".join([*prefixes, existing]) if existing else ":".join(prefixes)
        if self.station_dir:
            env.setdefault("TATBOT_STATION_DIR", str(self.station_dir))
        # Its name on the rig (`tatbot ros turn`): a visitor's drawing holds the arm between its runs like any
        # session's, and is refused, saying whose turn it is, while another session holds it.
        env.setdefault("TATBOT_RIG_TURN", "kiosk")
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
        self._ros_generation += 1
        self._ros_cache_at = 0.0
        self._tool_cache_at = 0.0

    def _run_progress(self, verb: Literal["draw", "setup"]) -> TaskSnapshot | None:
        """The newest setup's or drawing's state. A scan is a draw run too: it goes to `active_scan`, not here."""
        res = self._run([self._station_bin("station-progress"), verb], 20.0)
        if res.code != 0:
            return None
        data = _last_json_object(res.stdout)
        if not data or data.get("status") == "no_run" or not data.get("run"):
            return None
        task = _task_from_progress(verb, data)
        return None if verb == "draw" and self._note_scan(task, data) else task

    def _ros_status_json(self, *, force: bool = False) -> tuple[dict[str, Any] | None, str | None]:
        """`tatbot ros status`, which takes about 4.5 s on the station (ssh and the stack's client). A stale reading
        is returned at once and refreshed in the background: the kiosk's page reads the state every 4 s and gives up
        after a few, which blanked its robot status whenever a read waited out the refresh. The first reading, a
        forced one and the one after `_invalidate_ros_cache` wait for it."""
        if force or self._ros_cache_at <= 0:
            if not force and self._ros_refresh is not None and self._ros_refresh.is_alive():
                self._ros_refresh.join(timeout=30.0)   # a warm-up's reading is on its way: take it, not a second one
                if self._ros_cache_at > 0:
                    return self._ros_cache, self._ros_cache_err
            return self._read_ros_status()
        if time.monotonic() - self._ros_cache_at >= self.ros_status_ttl_s:
            self._refresh_ros_status_soon()
        return self._ros_cache, self._ros_cache_err

    def warm_up(self) -> None:
        """Read the arm's status in the background now, so the first state read finds a reading to serve."""
        self._refresh_ros_status_soon()
        self._refresh_fitted_tool_soon()

    def _refresh_ros_status_soon(self) -> None:
        with self._ros_refresh_lock:
            if self._ros_refresh is not None and self._ros_refresh.is_alive():
                return
            self._ros_refresh = threading.Thread(target=self._read_ros_status, name="ros-status", daemon=True)
            self._ros_refresh.start()

    def _read_ros_status(self) -> tuple[dict[str, Any] | None, str | None]:
        generation, now = self._ros_generation, time.monotonic()
        res = self._run([self._tatbot(), "ros", "status", "--json"], 30.0)
        if res.code != 0:
            reading: tuple[dict[str, Any] | None, str | None] = (None, _tail(res.combined, 4) or f"exit {res.code}")
        else:
            data = _last_json_object(res.stdout)
            reading = (data, None) if data else (None, "invalid JSON from ros status")
        if generation == self._ros_generation:   # not from before a draw or a stop that changed the arm
            self._ros_cache, self._ros_cache_err = reading
            self._ros_cache_at = now
        return reading

    def live_state(self, *, force_ros: bool = False) -> LiveState:
        if not force_ros and self._tool_cache_at <= 0:
            self._refresh_fitted_tool_soon()   # beside the arm's status, not after it: each takes about 4.5 s
        status, err = self._ros_status_json(force=force_ros)
        draw = self._run_progress("draw")
        cal = self._run_progress("setup")
        asleep = _read_rig_asleep()
        # The chat's notices follow the drawing this visitor can see. One the clear hid is still in the
        # progress record, and the arm snapshot below keeps its not-landed reason.
        self._record_transition("draw", self._this_visitors(draw))
        self._record_transition("calibrate", self._this_visitors(cal))
        if err or status is None:
            down = LiveState(
                backend="real",
                profile=self.profile,
                reachable=False,
                unreachable_reason=err or "ros status unavailable",
                # nothing is known of the arm: not that it has landed, nor what the overhead sees
                arm=ArmSafetySnapshot.unreachable(err or "ros status unavailable").model_copy(
                    update={"landed": None, "page_visible": None}),
                rig_asleep=asleep,
                active_draw=self._this_visitors(draw),
                active_calibrate=self._this_visitors(cal),
                active_scan=self._visitors_scan(),
            )
            down.faults = live_faults(down)
            return down
        fitted_tool = self._fitted_tool_id(force=force_ros, old_ok=True)
        fitted_kind = tool_kind_for(fitted_tool, self.repo_root)
        arm_snap = _arm_snapshot_from_status(status, draw, cal, self._land_refused_reason, self.active_scan)
        if asleep:
            for blockers in (arm_snap.blockers, arm_snap.calibration_blockers):
                blockers.insert(0, "rig is asleep (call rig_power(action='wake') first)")
            arm_snap.ready_to_draw = False
        if arm_snap.landed:
            self._land_refused_reason = None
        self.show_spot()
        state = LiveState(
            backend="real",
            profile=self.profile,
            reachable=True,
            rig_asleep=asleep,
            arm=arm_snap,
            active_draw=self._this_visitors(draw),
            active_calibrate=self._this_visitors(cal),
            fitted_tool=fitted_tool,
            fitted_tool_kind=fitted_kind,
            active_scan=self._visitors_scan(),
            probe_wifi=_probe_wifi(status),
        )
        state.faults = live_faults(state)
        return state

    def _refused_cleared_resume(self, snap: TaskSnapshot | None) -> DrawResult | None:
        """A resume of a drawing the chat clear hid.

        Checked again when the draw runs: approval can wait while the chat is cleared.
        """
        if snap is None or self._started_since_clear(snap) is not None:
            return None
        return DrawResult(
            ok=False,
            status="refused",
            message="The last drawing was before the chat was cleared: draw a design from the start, not a resume.",
            exit_code=2,
        )

    def _this_visitors(self, snap: TaskSnapshot | None) -> TaskSnapshot | None:
        """`snap`, unless it ended before the kiosk's chat was last cleared: the last visitor's task, None to this
        one. One still going stays, as a clear stops no arm, and so does how it ends."""
        if snap is None or self._seen_after_clear(snap):
            return snap
        return self._started_since_clear(snap)

    def _seen_after_clear(self, snap: TaskSnapshot) -> bool:
        if snap.status in ("running", "held"):
            self._seen_open[snap.task_id or ""] = time.time()
            return True
        cleared = self._stop_mark()[1]
        return cleared is None or self._seen_open.get(snap.task_id or "", 0.0) >= cleared

    def _started_since_clear(self, snap: TaskSnapshot | None) -> TaskSnapshot | None:
        """`snap`, unless it has ended and started before the clear: what a resume may go on with."""
        if snap is None or snap.status in ("running", "held") or self.station_dir is None:
            return snap
        from tatbot_mcp.ui.scene import VISITOR_STATE_FILE, load_visitor_reset

        cleared = load_visitor_reset(self.station_dir / VISITOR_STATE_FILE)
        started = _run_started_unix(snap.task_id)
        return None if cleared is not None and started is not None and started < cleared else snap

    def _visitors_scan(self) -> TaskSnapshot | None:
        scan = self._this_visitors(self.active_scan)
        return scan.model_copy() if scan is not None else None

    def _record_transition(self, verb: str, snap: TaskSnapshot | None) -> None:
        if snap is None or not snap.task_id:
            return
        key = f"{snap.task_id}:{snap.status}:{snap.held_reason or ''}"
        prev = self._seen_tasks.get(verb)
        self._seen_tasks[verb] = key
        if prev == key:
            return
        if snap.status != "running":
            self._refresh_ros_status_soon()   # as a scan's (real_scan._set_scan)
        if verb == "draw" and _drew_nothing(snap):
            self._forget_undrawn(snap.program)
        what = "calibration" if verb == "calibrate" else "drawing"
        # A drawing that meets the skin starts already held, so the first read is the hold, and it can
        # finish straight from there. Either one is a change the kiosk's chat has to hear.
        if snap.status == "held" and snap.held_reason:
            buttons = HOLD_BUTTONS if snap.held_reason.startswith(DEPTH_HOLD_WORDS) else ""
            self._push_event("task_held", f"The {what} waits: {snap.held_reason}.{buttons}", snap.task_id)
            return
        was_open = prev is not None and (
            prev.startswith(f"{snap.task_id}:running:") or prev.startswith(f"{snap.task_id}:held:")
        )
        if was_open and snap.status not in ("running", "held"):
            named = f"{what} of {snap.design}" if verb == "draw" and snap.design else what
            ended = {"completed": "is finished", "cancelled": "was stopped"}.get(snap.status, "stopped")
            error = snap.error.rstrip(". ") if snap.status == "failed" and snap.error else ""
            summary = (calibration_stopped(error) if error and verb == "calibrate"
                       else f"The {named} {ended}: {error}." if error else f"The {named} {ended}.")
            if snap.not_landed_reason:
                summary += (" The arm did not land. Keep clear of it and ask the operator to land it." if verb == "calibrate"
                            else not_landed_words(snap.not_landed_reason))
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

    def robot_state(self, detail: Literal["summary", "hardware", "page"] = "summary") -> RobotStateResult:
        state = self.live_state(force_ros=True)
        if detail == "hardware":
            res = self._run([self._tatbot(), "rig", "check"], 120.0)
            ok = res.code == 0
            return RobotStateResult(ok=ok, detail=detail, state=state, report=_tail(res.combined, 24), exit_code=res.code)
        if detail == "page":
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
        msg = "Ready to draw." if state.arm.ready_to_draw else f"Not ready to draw: {'; '.join(state.arm.blockers)}."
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
            if "no live wrist frame" in str(err):
                err = ("The wrist cameras send pictures only while the arm is working, and it is not using this one now. "
                       "That says nothing about whether the camera or its cable works.")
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

    def drawing_closeup(self) -> tuple[CameraSnapshotResult, bytes | None]:
        """The wrist camera flown over the newest drawing (`tatbot ros inspect --photo`): the parked arm's own view
        never shows it. The arm wakes, looks once and lands again."""
        refused = closeup_refusal(self.live_state(force_ros=True))
        if refused is not None:
            return refused, None
        with tempfile.TemporaryDirectory(prefix="tatbot-closeup-") as folder:
            picture = Path(folder) / "drawing.jpg"
            res = self._run([self._tatbot(), "ros", "inspect", "--photo", str(picture)], 180.0)
            self._invalidate_ros_cache()
            raw = picture.read_bytes() if res.code == 0 and picture.is_file() else None
        if raw is None:
            why = re.search(r"^photo: (.+)$", res.combined, re.MULTILINE)
            spoken = f"No picture: {why.group(1)}." if why else (_tail(res.combined, 4) or "The picture failed.")
            if self.live_state(force_ros=True).arm.control_box_stop:   # a person's doing, said as such
                spoken = " ".join(("No picture.", *BOX_STOP_WORDS))
            return closeup_failed(spoken, res.code or 5), None
        return CameraSnapshotResult(
            camera="drawing", bytes_len=len(raw), source="wrist_camera",
            message="A close-up of the newest drawing is on the screen. The arm has landed again.",
        ), raw

    def designs(
        self, action: Literal["list", "show"] = "list", design: str | None = None, *, in_air: bool = False,
    ) -> DesignsResult:
        if action == "list":
            return self._list_designs(in_air=in_air)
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
        self._shown_design = target, time.time()   # the 3D limb shows it where it would go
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

    def _list_designs(self, *, in_air: bool = False) -> DesignsResult:
        res = self._run([self._station_bin("station-demo")], 30.0)
        base = self._station_root()
        entries = _parse_demo_list(res.stdout, base / "demo") if res.code == 0 else []
        entries.extend(_list_station_designs(base / "designs"))
        # A layered design is drawn in palette inks, which a marker does not dip; in the air it dips nothing.
        if self._marker_fitted() and not in_air:
            entries = [e for e in entries if not _is_layered(e.kind, base / "designs" / e.name)]
        return DesignsResult(
            ok=res.code == 0 or bool(entries),
            action="list",
            designs=entries,
            message=_tail(res.combined, 20) if res.code else f"{len(entries)} design(s) available.",
            exit_code=0 if (res.code == 0 or entries) else res.code,
        )

    def _line_options(self) -> list[str]:
        """A design made for the marker has each line once; one for a needle goes round both edges of it."""
        marker = tool_kind_for(self._drawing_tool_id(), self.repo_root) == "marker"
        return ["--mark-mm", f"{MARKER_LINE_MM:g}"] if marker else []

    def _drawing_tool_id(self) -> str | None:
        """The tool a design is traced and compiled for: the one fitted, or the marker while that one draws nothing.
        A design is made before the tools are changed, and with the ultrasound probe on none could be (2026-12-31)."""
        fitted = self._fitted_tool_id()
        draws = tool_kind_for(fitted, self.repo_root) not in ("ultrasound_probe", "laser")
        return fitted if draws else SWAP_TOOL_IDS["marker"]

    def _marker_fitted(self) -> bool:
        return tool_kind_for(self._fitted_tool_id(), self.repo_root) == "marker"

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
            if key in child.name and _is_drawable(child):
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
        if kind == "station" and not (target / "jobs").is_dir():
            # A rehearsal too: a program kept from another tool, site or head moves the arm somewhere else.
            return self._compile_black_station_design(target, dry_dips=dry_dips)
        spot, self._spot_words, why = self._spot_for(_design_shape(target))
        if why:
            return None, None, False, why
        if (in_air and existing.is_file() and _program_has_dips_if_needed(existing, dry_dips)
                and _program_spot(existing) == spot):
            return str(existing), _minutes_of(target), is_default, ""
        arg = target.name if kind == "demo" else str(target)
        at_spot = [] if spot is None else [
            "--site", str(self._active_site_id()), "--constellation", str(write_spot_page(target / "prepared", spot))]
        prep = self._run([self._station_bin("station-demo"), "prepare", arg, *at_spot], 180.0)
        match = re.search(r"tatbot ros draw (\S+)", prep.stdout)
        if prep.code != 0 or not match:
            return None, None, False, _clean_ink_error(_tail(prep.combined, 6))
        minutes = _minutes_of(target) or _extract_minutes(prep.stdout)
        return match.group(1), minutes, is_default, ""

    def _fitted_tool_id(self, *, force: bool = False, old_ok: bool = False) -> str | None:
        """The arm's fitted tool, read again once the last reading is `ros_status_ttl_s` old. The state the page polls
        takes the old reading (`old_ok`) while the next is read in the background: waiting for it every 15 s made
        that poll outlast the page server's patience, and the kiosk flashed OFFLINE (2026-12-27)."""
        if not force:
            if self._tool_cache_at <= 0 and self._tool_refresh is not None and self._tool_refresh.is_alive():
                self._tool_refresh.join(timeout=20.0)
            if self._tool_cache_at > 0:
                if (time.monotonic() - self._tool_cache_at) < self.ros_status_ttl_s:
                    return self._tool_cache
                if old_ok:
                    self._refresh_fitted_tool_soon()
                    return self._tool_cache
        return self._read_fitted_tool()

    def _refresh_fitted_tool_soon(self) -> None:
        with self._ros_refresh_lock:
            if self._tool_refresh is not None and self._tool_refresh.is_alive():
                return
            self._tool_refresh = threading.Thread(target=self._read_fitted_tool, name="fitted-tool", daemon=True)
            self._tool_refresh.start()

    def _read_fitted_tool(self) -> str | None:
        generation, now = self._ros_generation, time.monotonic()
        res = self._run([self._tatbot(), "ros", "cartridge", "status", "--json"], 20.0)
        data = _last_json_object(res.stdout) if res.code == 0 else None
        tool_id = (data or {}).get("tool_id")
        fitted = str(tool_id) if tool_id else None
        self._note_probe(fitted)
        if generation == self._ros_generation:   # not from before a tool change
            self._tool_cache, self._tool_cache_at = fitted, now
        return fitted

    def _last_probe(self) -> str | None:
        """The ultrasound probe the arm had last. It has two heads, and "I put the probe back on" names neither."""
        if self.station_dir is None:
            return None
        with contextlib.suppress(OSError):
            tool = (self.station_dir / LAST_PROBE_FILE).read_text(encoding="utf-8").strip()
            return tool if tool_kind_for(tool, self.repo_root) == "ultrasound_probe" else None
        return None

    def _note_probe(self, fitted: str | None) -> None:
        if self.station_dir is None or tool_kind_for(fitted, self.repo_root) != "ultrasound_probe" or fitted == self._last_probe():
            return
        with contextlib.suppress(OSError):
            (self.station_dir / LAST_PROBE_FILE).write_text(f"{fitted}\n", encoding="utf-8")

    def _refuse_marker_colour(self, size_mm: int, design: str | None = None) -> MakeDesignResult | None:
        fitted = self._fitted_tool_id()
        if tool_kind_for(fitted, self.repo_root) != "marker":
            return None
        return MakeDesignResult(
            ok=False,
            design=design,
            size_mm=size_mm,
            colour=True,
            message=(
                "The marker on the arm draws in one colour. Ask for the design as a one-colour outline; several colours need "
                "the tattoo pen."
            ),
            exit_code=2,
        )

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
        fitted_tool = self._drawing_tool_id()
        # The kiosk's body site goes into the program (`ros compile --site`): its constellation profile comes from it,
        # and without one a forearm was scanned as a scalp, one sticker patch and the design centred inside it.
        site = self._active_site_id()
        placed = self._forearm_placement(target)
        if placed is not None and not placed.ok:
            return None, None, False, placed.message
        at_mm = (0.0, 0.0)
        page: Path | None = None
        if is_head_site(site):
            page, at_mm, why = self._head_page(target)
            if page is None:
                return None, None, False, why
        self.last_placement_mm = at_mm
        spot, self._spot_words, why = self._spot_for(_design_shape(target))
        if why:
            return None, None, False, why
        if (program.is_file() and summary_path.is_file() and _program_matches_tool(program, fitted_tool)
                and _program_site(program) == site and _summary_at_mm(summary_path) == at_mm
                and _program_spot(program) == spot
                and (page is None or program.stat().st_mtime >= page.stat().st_mtime)):
            return str(program), _minutes_of_summary(summary_path), False, ""
        argv = self._compile_argv(target, out_dir, fitted_tool, dry_dips, site, at_mm)
        if page is None and spot is not None:
            page = write_spot_page(out_dir, spot)
        if page is not None:
            argv.extend(["--constellation", str(page)])
        res = self._run(argv, 180.0)
        stats = _last_json_object(res.stdout)
        if res.code != 0 or not stats:
            return None, None, False, f"compile failed: {_tail(res.combined, 5)}"
        minutes = round(float(stats.get("est_s") or 0) / 60.0)
        summary = {"minutes": minutes, "strokes": stats.get("strokes"), "dips": stats.get("dips"),
                   "at_mm": [at_mm[0], at_mm[1]]}
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
        return str(program), minutes, False, ""

    def _compile_argv(
        self, target: Path, out_dir: Path, fitted_tool: str | None, dry_dips: str | None, site: str | None = None,
        at_mm: tuple[float, float] = (0.0, 0.0),
    ) -> list[str]:
        size_mm = (_read_json(target / "job.json").get("size_mm") or [None])[0]
        argv = [self._tatbot()]
        if fitted_tool and not dry_dips:
            argv.extend(["--ee-tool", fitted_tool])
        argv.extend(["ros", "compile", str(target / "acq" / "artwork.json"), _at_flag(at_mm)])
        if site:
            argv.extend(["--site", site])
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

    def _finish_station_design(
        self, stdout: str, combined: str, code: int, size_mm: int, colour: bool, *, preview: bool = True,
    ) -> MakeDesignResult:
        match = re.search(r"^design:\s*(.+)$", stdout, re.MULTILINE)
        if code != 0 or not match:
            return MakeDesignResult(
                ok=False, size_mm=size_mm, colour=colour,
                message=_tail(combined, 6), exit_code=code or 1,
            )
        design_dir = Path(match.group(1).strip())
        program, minutes, _, err = self._prepare_target("station", design_dir)
        if err or not program:
            return MakeDesignResult(
                ok=False, design=design_dir.name, size_mm=size_mm, colour=colour,
                message=f"Created {design_dir.name}, but {err}", exit_code=1,
            )
        if preview:
            self._run([self._station_bin("station-preview"), program], 30.0)
        return MakeDesignResult(
            ok=True, design=design_dir.name, size_mm=size_mm, colour=colour,
            minutes=minutes, message=f"Created {design_dir.name} ({size_mm} mm, {_takes(minutes)}).",
        )

    def make_design(
        self,
        subject: str,
        size_mm: int | None = None,
        colour: bool = False,
        decompose: bool = False,
        site_id: str | None = None,
    ) -> MakeDesignResult:
        clamped = design_size_mm(size_mm, colour, self._widest_design_mm() if size_mm is None else None)
        if colour and (refused := self._refuse_marker_colour(clamped)) is not None:
            return refused
        argv = [self._station_bin("station-design"), subject, "--size-mm", str(clamped), *self._line_options()]
        if site_id:
            argv += ["--site", site_id]
        if colour:
            argv.append("--colour")
            if decompose:
                argv.append("--decompose")
        if not colour and self.design_options > 1:
            return self._design_options(argv, clamped)
        res = self._run(argv, 300.0)
        return self._show_made(self._finish_station_design(res.stdout, res.combined, res.code, clamped, colour))

    def _show_made(self, made: MakeDesignResult) -> MakeDesignResult:
        """The design just made is what the 3D limb shows where it would go."""
        if made.ok and made.design and (resolved := self._resolve_design(made.design)) is not None:
            self._shown_design = resolved[1], time.time()
        return made

    def _design_options(self, argv: list[str], size_mm: int) -> MakeDesignResult:
        """`design_options` pictures of one request, each a design of its own, traced and compiled, for the visitor
        to pick from on the kiosk's screen. They run side by side: the generator draws one picture at a time, so the
        second waits for the GPU while the first is traced. None goes to the demo viewer until one is picked."""
        def one(_: int) -> MakeDesignResult:
            res = self._run(argv, 300.0)
            return self._finish_station_design(res.stdout, res.combined, res.code, size_mm, False, preview=False)

        with ThreadPoolExecutor(max_workers=self.design_options) as pool:
            made = list(pool.map(one, range(self.design_options)))
        good = [m for m in made if m.ok and m.design]
        if len(good) < 2:
            return self._show_made(good[0] if good else made[0])
        self._shown_design = None   # until one is picked, neither is what goes there
        listed = "; ".join(f"option {i}: {m.design} ({_takes(m.minutes)})" for i, m in enumerate(good, 1))
        return good[0].model_copy(update={
            "options": [m.design for m in good],
            "message": f"Made {len(good)} options, shown side by side on the screen: {listed}. Ask which one the "
                       "person wants, and draw only the one they pick.",
        })

    def edit_design(
        self,
        design: str,
        instruction: str,
        size_mm: int | None = None,
        colour: bool | None = None,
    ) -> MakeDesignResult:
        resolved = self._resolve_design(normalize_design_key(design))
        if resolved is None:
            return MakeDesignResult(ok=False, message=f"No design named '{design}'. List designs first.", exit_code=2)
        kind, target = resolved
        if kind != "station":
            return MakeDesignResult(
                ok=False, design=target.name,
                message=f"{target.name} is a fixed event design and cannot be edited; use make_design instead.",
                exit_code=2,
            )
        layered = (target / "jobs").is_dir() if colour is None else colour
        kept = size_mm if size_mm is not None else _design_asked_mm(target)
        clamped = design_size_mm(kept, layered)
        if layered and (refused := self._refuse_marker_colour(clamped, target.name)) is not None:
            return refused
        argv = [self._station_bin("station-design"), instruction, "--edit", str(target),
                "--size-mm", str(clamped), *self._line_options()]
        if colour:
            argv.append("--colour")
        res = self._run(argv, 300.0)
        return self._show_made(self._finish_station_design(res.stdout, res.combined, res.code, clamped, layered))

    def preview_on_skin(
        self,
        design: str,
        placement: str = "center of the inner forearm",
        width_mm: int = 50,
        site_id: str | None = None,
    ) -> tuple[SkinPreviewResult, bytes | None]:
        if os.environ.get("TATBOT_STATION_OFFLINE", "").strip().lower() in {"1", "t", "true", "yes"}:
            return (
                SkinPreviewResult(ok=False, placement=placement, width_mm=width_mm, exit_code=2,
                                  message="A picture of the design on skin needs the internet, which this station does not "
                                          "use. The 3D view on the screen shows where the drawing goes."),
                None,
            )
        resolved = self._resolve_design(normalize_design_key(design))
        if resolved is None:
            return (
                SkinPreviewResult(ok=False, placement=placement, width_mm=width_mm,
                                  message=f"No design named '{design}'. List designs first.", exit_code=2),
                None,
            )
        _kind, target = resolved
        src = target / "input" / "source.png"
        if not src.is_file():
            return (
                SkinPreviewResult(ok=False, design=target.name, placement=placement, width_mm=width_mm,
                                  message=f"{target.name} has no source picture to preview on skin.", exit_code=2),
                None,
            )
        clamped = max(20, min(120, int(width_mm)))
        out = target / "input" / "skin-preview.png"
        argv = [
            str(self.repo_root / "scripts" / "tatbot"), "art", "preview-skin", str(src),
            "--width-mm", str(clamped), "--out", str(out),
            "--inkgen-url", "http://127.0.0.1:8600",
        ]
        if site_id:
            argv += ["--site", site_id]
        if placement:
            argv += ["--placement", placement]
        res = self._run(argv, 180.0)
        if res.code != 0 or not out.is_file():
            return (
                SkinPreviewResult(ok=False, design=target.name, placement=placement, width_mm=clamped,
                                  message=_tail(res.combined, 6), exit_code=res.code or 1),
                None,
            )
        return (
            SkinPreviewResult(
                ok=True, design=target.name, placement=placement, width_mm=clamped,
                message=f"Showing advisory on-skin preview of {target.name} ({clamped} mm on the {placement}).",
            ),
            out.read_bytes(),
        )

    def palette(self, assignments: str | None = None, drop: str | None = None) -> PaletteResult:
        updates, levels = parse_palette_updates(assignments, drop, resolve_inks=False)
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

    def _stop_mark(self) -> tuple[int, float | None]:
        """The stops asked for and the last clear, as they stand: a draw prepared under another mark does not start."""
        if self.station_dir is None:
            return self._stops, None
        from tatbot_mcp.ui.scene import VISITOR_STATE_FILE, load_visitor_reset

        return self._stops, load_visitor_reset(self.station_dir / VISITOR_STATE_FILE)

    def _launch_draw(self, argv: list[str], mark: tuple[int, float | None]) -> CmdResult:
        """Send a draw, unless a stop or a clear came first. A stop that came while it was being sent is passed on to
        the run it started: nothing was running yet for that stop to reach."""
        off = self._wake_for_draw() if self._stop_mark() == mark else None
        if self._stop_mark() != mark:   # also one that came while the arm's software was starting
            return CmdResult(3, "", STOPPED_BEFORE_START)
        if off is not None:
            return off
        res = self._run(argv, 150.0)
        self._invalidate_ros_cache()
        if res.code == 0 and self._stops != mark[0]:
            return CmdResult(3, "", self._execute_cancel().message)
        return res

    def _wake_for_draw(self) -> CmdResult | None:
        """Start the arm's software for an approved drawing when it is off, as a scan and a calibration do; or why not."""
        if self.live_state().arm.stack_up:
            return None
        with self._wake_lock:
            state = self.live_state(force_ros=True)
            if not state.reachable:
                return CmdResult(5, "", "I cannot reach the robot, so I have not started the drawing.")
            if state.arm.stack_up:
                return None
            failed = self._start_software(then="Once it is out, ask for the drawing again.")
            if failed is not None:
                return CmdResult(failed.exit_code or 5, "", failed.message)
            until = time.monotonic() + WAKE_S
            while time.monotonic() < until:
                if self.live_state(force_ros=True).arm.stack_up:
                    return None
                time.sleep(self.cancel_poll_s)
        return CmdResult(5, "", "I started the arm's software, but the arm is not answering yet. Ask for the drawing again in a "
                                "minute.")

    def discard_draw_plan(self, plan: DrawPlan | None = None) -> None:
        self._draw_pending = False
        if plan is None or self._draw_plan is plan:
            self._draw_plan = None

    def _reject_changed_draw(
        self,
        explicit: DrawPlan | None,
        design: str | None,
        *,
        in_air: bool,
        dry_dips: str | None,
        long_ok: bool,
        resume: bool,
        from_stroke: str | None,
    ) -> tuple[DrawPlan | None, DrawResult | None]:
        """Bind this call's plan and refuse when the drawing it names is no longer that plan."""
        plan, self._draw_plan = take_draw_plan(self._draw_plan, explicit)
        if plan is None:
            return None, None
        if not same_draw_request(
            plan, design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
        ) or not self._draw_world_matches(plan):
            return None, draw_changed_while_waiting()
        return plan, None

    def _draw_world_matches(self, plan: DrawPlan) -> bool:
        # A fresh cartridge read: the status cache is allowed to be minutes old, and a swap during
        # approval has to be visible here.
        if plan.fitted_tool != self._fitted_tool_id(force=True):
            return False
        if plan.program_sha256 != program_sha256(plan.program):
            return False
        if plan.resume:
            prev = self._this_visitors(self._run_progress("draw"))
            if prev is None or prev.task_id != plan.resume_task or prev.design != plan.resolved_design:
                return False
            if prev.program != plan.program or bool(prev.rehearse) != plan.rehearse:
                return False
            if int(prev.ops_done or 0) != plan.ops_done:
                return False
            # A resume that drew nothing starts that design again, compiled for the site as it is now,
            # still the directory this plan resolved.
            if plan.drew_nothing:
                return plan.site_id == self._place() and self._design_key_still(
                    plan.resolved_design, plan.resolved_design,
                )
            return True
        return self._design_key_still(plan.design, plan.resolved_design) and plan.site_id == self._place()

    def _design_key_still(self, key: str | None, resolved_name: str | None) -> bool:
        found = self._resolve_design(normalize_design_key(key or ""))
        return found is not None and found[1].name == resolved_name

    def _remember_draw_plan(
        self,
        design: str | None,
        *,
        in_air: bool,
        dry_dips: str | None,
        long_ok: bool,
        resume: bool,
        from_stroke: str | None,
        resolved_design: str | None,
        program: str | None,
        fitted_tool: str | None,
        prev: TaskSnapshot | None = None,
    ) -> DrawPlan:
        plan = DrawPlan(
            design=design,
            in_air=in_air,
            dry_dips=dry_dips,
            long_ok=long_ok,
            resume=resume,
            from_stroke=from_stroke,
            resolved_design=resolved_design,
            program=program,
            program_sha256=program_sha256(program),
            site_id=self._place(),
            resume_task=None if prev is None else prev.task_id,
            rehearse=in_air if prev is None else bool(prev.rehearse),
            ops_done=0 if prev is None else int(prev.ops_done or 0),
            drew_nothing=bool(prev is not None and _drew_nothing(prev)),
            fitted_tool=fitted_tool,
        )
        self._draw_plan = plan
        return plan

    def prepare_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        self._draw_plan = None
        mark = self._stop_mark()
        self._draw_pending = True
        try:
            early, summary, plan = self._prepare_draw(
                design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
            )
        except BaseException:
            self._draw_pending = False   # no draw is coming, so the next press lands the arm
            raise
        if early is None and self._stop_mark() != mark:
            early = DrawResult(ok=False, status="refused", design=design, message=STOPPED_BEFORE_START, exit_code=3)
        if early is not None or plan is None:
            self.discard_draw_plan()
            return early, summary, None
        plan = self._draw_plan = replace(plan, stop_mark=mark)
        return early, summary, plan

    def _prepare_draw(
        self,
        design: str | None,
        *,
        in_air: bool,
        dry_dips: str | None,
        long_ok: bool,
        resume: bool,
        from_stroke: str | None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        fitted = self._fitted_tool_id()
        if tool_kind_for(fitted, self.repo_root) == "ultrasound_probe":
            return DrawResult(ok=False, status="refused", design=design, message=PROBE_FITTED, exit_code=2), "", None
        if fitted is not None and fitted == self._swap_unfinished:
            msg = "The tool change did not finish: say again that the tool is on, so that I can finish it before drawing."
            return DrawResult(ok=False, status="refused", design=design, message=msg, exit_code=2), "", None
        if why := not_drawn_on(self._place()):
            return DrawResult(ok=False, status="refused", design=design, message=why, exit_code=2), "", None
        cap = _normalize_dry_dip_cap(dry_dips)
        if dry_dips and cap is None:
            msg = "dry_dips requires a valid cap (L1..L3, M1..M4, S1..S10)."
            return DrawResult(ok=False, status="refused", message=msg, exit_code=2), "", None
        if resume:
            if unreadable_from_stroke(from_stroke):
                return (
                    DrawResult(ok=False, status="refused", message="from_stroke needs a stroke number.", exit_code=2),
                    "",
                    None,
                )
            return self._prepare_resume_draw(
                design, in_air=in_air, cap=cap, long_ok=long_ok, from_stroke=from_stroke, fitted=fitted,
            )
        return self._prepare_new_draw(
            design, in_air=in_air, cap=cap, long_ok=long_ok, from_stroke=from_stroke, fitted=fitted, dry_dips=dry_dips,
        )

    def _prepare_resume_draw(
        self,
        design: str | None,
        *,
        in_air: bool,
        cap: str | None,
        long_ok: bool,
        from_stroke: str | None,
        fitted: str | None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        early, summary, prev = self._prepare_resume(from_stroke, in_air=in_air, dry_dips=cap)
        if early is not None:
            return early, summary, None
        resolved = None if prev is None else prev.design
        if prev is not None and _drew_nothing(prev) and not from_stroke and resolved:
            hit = self._resolve_design(normalize_design_key(resolved))
            if hit is not None:
                resolved = hit[1].name
        plan = self._remember_draw_plan(
            design, in_air=in_air, dry_dips=cap, long_ok=long_ok, resume=True, from_stroke=from_stroke,
            resolved_design=resolved, program=None if prev is None else prev.program, fitted_tool=fitted, prev=prev,
        )
        return None, summary, plan

    def _prepare_new_draw(
        self,
        design: str | None,
        *,
        in_air: bool,
        cap: str | None,
        long_ok: bool,
        from_stroke: str | None,
        fitted: str | None,
        dry_dips: str | None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        if dry_dips and not in_air:
            return DrawResult(ok=False, status="refused", message="dry_dips requires in_air=True.", exit_code=2), "", None
        opened = self._opened_design(design)
        if isinstance(opened, DrawResult):
            return opened, "", None
        kind, target = opened
        if _is_layered(kind, target) and tool_kind_for(fitted, self.repo_root) == "marker" and (not in_air or cap):
            msg = (f"{target.name} is drawn with tattoo inks, and a marker is fitted. "
                   "Offer to make a new single-colour design of it instead.")
            return DrawResult(ok=False, status="refused", design=target.name, message=msg, exit_code=2), "", None
        self._shown_design = target, time.time()
        refused = self._refuse_unclear_forearm(target)
        if refused is not None:
            return refused, "", None
        program, minutes, is_default, err = self._prepare_target(kind, target, in_air=in_air, dry_dips=cap)
        if err or not program:
            if err and err.startswith("compile failed"):
                return DrawResult(ok=False, status="failed", design=target.name, message=err, exit_code=1), "", None
            station_single = kind == "station" and not (target / "jobs").is_dir()
            if station_single or (err and ("does not fit clear of the stickers" in err or err == NOT_LEARNED)):
                return DrawResult(ok=False, status="refused", design=target.name, message=err, exit_code=2), "", None
            return DrawResult(ok=False, status="missing_inks", design=target.name, message=err, exit_code=3), "", None
        if _over_live_demo(minutes, long_ok=long_ok, is_default=is_default):
            return _needs_long_confirmation(target.name, minutes, marker=self._marker_fitted()), "", None
        plan = self._remember_draw_plan(
            design, in_air=in_air, dry_dips=cap, long_ok=long_ok, resume=False, from_stroke=from_stroke,
            resolved_design=target.name, program=program, fitted_tool=fitted,
        )
        summary = f"{target.name}{_air_mode(in_air, cap)}, {_takes(minutes)}"
        if self._spot_words:
            summary += f", {self._spot_words}"
        if self.last_placement_mm is not None and self.last_placement_mm != (0.0, 0.0):
            x_mm, y_mm = self.last_placement_mm
            summary += f" --at={x_mm:.1f},{y_mm:.1f}"
        return None, summary, plan

    def _opened_design(self, design: str | None) -> DrawResult | tuple[Literal["demo", "station"], Path]:
        if not design or not design.strip():
            return DrawResult(ok=False, status="refused", message="Specify a design name.", exit_code=2)
        resolved = self._resolve_design(normalize_design_key(design))
        if resolved is None:
            return DrawResult(ok=False, status="refused", design=design, message=f"No design named '{design}'.", exit_code=2)
        return resolved

    def _prepare_resume(
        self, from_stroke: str | None, *, in_air: bool, dry_dips: str | None,
    ) -> tuple[DrawResult | None, str, TaskSnapshot | None]:
        last = self._run_progress("draw")
        if (hidden := self._refused_cleared_resume(last)) is not None:
            return hidden, "", None
        prev = self._this_visitors(last)
        if not prev or not prev.program:
            return DrawResult(ok=False, status="refused", message="No previous draw to resume.", exit_code=2), "", None
        if prev.status in ("running", "held"):
            return DrawResult(ok=False, status="refused", task=prev, message="A draw is still running.", exit_code=6), "", None
        rehearse = in_air or prev.rehearse
        mode = f" in the air (dry dips over {dry_dips})" if (rehearse and dry_dips) else (" in the air" if rehearse else "")
        if _drew_nothing(prev) and not from_stroke:
            return None, f"draw {prev.design}{mode} again from the start: the last run drew nothing", prev
        where = "where it stopped"
        if from_stroke:
            strokes, asked = _stroke_asked(prev.program, from_stroke)
            if asked is None:
                return _no_such_stroke(strokes, prev), "", None
            where = f"from stroke {asked + 1} of {len(strokes)}"
        return None, f"resume {prev.design or 'drawing'}{mode} {where}", prev

    def _active_site_id(self) -> str | None:
        """The body site a drawing is laid out for: the chosen place's own, or None where that is no part of a body (the
        block), which the state file goes on naming the last body site beside."""
        if self.station_dir is None:
            return None
        from tatbot_mcp.ui.places import body_site
        from tatbot_mcp.ui.scene import SITE_STATE_FILE, load_site_state

        loaded, place = load_site_state(self.station_dir / SITE_STATE_FILE), self._place()
        return loaded[0] if loaded is not None and (place is None or body_site(place)) else None

    def _place(self) -> str | None:
        """The place the screen shows: that site, or a practice part."""
        from tatbot_mcp.ui.scene import SITE_STATE_FILE, load_place

        return load_place(self.station_dir / SITE_STATE_FILE) if self.station_dir is not None else None

    def _head_page(self, target: Path) -> tuple[Path | None, tuple[float, float], str]:
        """The page a design is drawn on on a head and its centre there (`tatbot ros constellation patch`): its file for
        `ros compile --constellation`, or None and why, in plain words."""
        path = target / "prepared" / HEAD_PAGE_FILE
        kept = _read_json(path)
        if kept and time.time() - path.stat().st_mtime < HEAD_PAGE_TTL_S:
            x_mm, y_mm = _read_json(path.with_suffix(".at.json"))["at_mm"]
            return path, (x_mm, y_mm), ""
        width, height = design_extent(target)
        res = self._run([self._tatbot(), "ros", "constellation", "patch", "--site", str(self._active_site_id()),
                         "--width-mm", f"{width:.1f}", "--height-mm", f"{height:.1f}", "--json"], 60.0)
        found = _last_json_object(res.stdout) if res.code == 0 else None
        if not found or "frame" not in found:
            return None, (0.0, 0.0), _tail(res.combined, 2) or "the overhead camera could not find where to draw"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".at.json").write_text(json.dumps({"at_mm": found["at_mm"], "tilt_deg": found.get("tilt_deg")}) + "\n")
        path.write_text(json.dumps({key: found[key] for key in ("frame", "profile", "size_m", "clear_m")}) + "\n")
        return path, (found["at_mm"][0], found["at_mm"][1]), ""

    def _read_forearm_layout(self) -> dict[str, Any] | None:
        site = self._active_site_id()
        injected = layout_from_mapping(self.forearm_layout) or layout_from_constellation_record(self.forearm_layout)
        if injected is not None and (site is None or injected.get("site") in (None, site)):
            return injected
        if self.station_dir is None:
            return None
        return read_layout_file(self.station_dir / FOREARM_LAYOUT_FILE, site)

    def _forearm_placement(self, target: Path) -> Placement | None:
        if not is_forearm_site(self._active_site_id()) or self._chosen_spot() is not None:
            return None   # at a chosen spot, _spot_for checks it there
        layout = self._read_forearm_layout()
        if layout is None:
            return None
        strokes, width = load_design_strokes(target)
        corridor = corridor_from_layout(
            layout["stickers"], forearm_width_mm=layout.get("forearm_width_mm"), patches=layout.get("patches"),
        )
        return check_centred_placement(strokes, layout["stickers"], corridor, width_mm=width)

    def _widest_design_mm(self) -> float | None:
        """The widest square clear of the stickers and the edge of the forearm on the screen; None where nothing says."""
        layout = self._read_forearm_layout() if is_forearm_site(self._active_site_id()) else None
        if layout is None:
            return None
        corridor = corridor_from_layout(
            layout["stickers"], forearm_width_mm=layout.get("forearm_width_mm"), patches=layout.get("patches"),
        )
        half = DESIGN_MM / 2.0
        square = [[(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]]
        placed = check_centred_placement(square, layout["stickers"], corridor, width_mm=DESIGN_MM)
        return None if placed.ok else placed.max_width_mm

    def _refuse_unclear_forearm(self, target: Path) -> DrawResult | None:
        placed = self._forearm_placement(target)
        self.last_placement_mm = None
        if placed is None or placed.ok:
            return None
        return DrawResult(ok=False, status="refused", design=target.name, message=placed.message, exit_code=2)

    def _remember_forearm_layout(
        self, action: str, site: str | None, report: dict[str, Any], ok: bool,
    ) -> None:
        """Keep a measured limb's stickers for the clearance check. An enroll or a forget starts another limb, so the
        last one's go. The kiosk's page keeps the same file from the limb watch, and a clear drops it."""
        if self.station_dir is None or not ok:
            return
        path = self.station_dir / FOREARM_LAYOUT_FILE
        if action in ("enroll", "forget"):
            path.unlink(missing_ok=True)
            return
        if not site:
            return
        record = report.get("record") if isinstance(report.get("record"), dict) else report
        layout = layout_from_constellation_record(record) or layout_from_mapping(record)
        if layout is None:
            return
        layout["site"] = site
        path.write_text(json.dumps(layout) + "\n", encoding="utf-8")

    def execute_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
        plan: DrawPlan | None = None,
    ) -> DrawResult:
        self._draw_pending = True
        try:
            return self._execute_draw(
                design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
                plan=plan or self._draw_plan,
            )
        finally:
            self._draw_pending = False

    def _execute_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
        plan: DrawPlan | None = None,
    ) -> DrawResult:
        mark = plan.stop_mark if plan is not None and plan.stop_mark is not None else self._stop_mark()
        fitted = self._fitted_tool_id(force=True)
        tool_kind = tool_kind_for(fitted, self.repo_root)
        cap = _normalize_dry_dip_cap(dry_dips)
        progress = self._run_progress("draw") if resume else None
        if resume and (hidden := self._refused_cleared_resume(progress)) is not None:
            self._draw_plan = take_draw_plan(self._draw_plan, plan)[1]
            return hidden
        bound, changed = self._reject_changed_draw(
            plan, design, in_air=in_air, dry_dips=cap, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
        )
        if changed is not None:
            return changed
        if tool_kind == "ultrasound_probe":
            return DrawResult(ok=False, status="refused", design=design, message=PROBE_FITTED, exit_code=2)
        if resume:
            if unreadable_from_stroke(from_stroke):
                return DrawResult(ok=False, status="refused", message="from_stroke needs a stroke number.", exit_code=2)
            prev = self._this_visitors(progress)
            if prev is not None and _drew_nothing(prev) and not from_stroke:
                # A resume keeps its run's program as it was sent; one that drew nothing (a refused placement, a
                # page lost in its setup) starts again, compiled for the page and the site as they are now.
                return self._restart_empty_draw(bound, prev, in_air=in_air, dry_dips=dry_dips, cap=cap)
            return self._execute_resume(from_stroke, in_air=in_air, dry_dips=cap, marker=tool_kind == "marker", mark=mark)
        program, design_name, refused = self._program_for_approved_draw(bound, design, in_air=in_air, cap=cap)
        if refused is not None or program is None or design_name is None:
            return refused or DrawResult(
                ok=False, status="failed", design=design, message="The drawing was not prepared.", exit_code=1,
            )
        self._run([self._station_bin("station-preview"), "--clear"], 30.0)
        argv = [self._tatbot(), "ros", "draw", program, "--detach", *self._draw_options(tool_kind, in_air, cap)]
        res = self._launch_draw(argv, mark)
        if res.code == 0:
            self._land_refused_reason = None
            Path(program).with_name(HEAD_PAGE_FILE).unlink(missing_ok=True)   # that skin is drawn on now
            if not in_air and (drawn := self._resolve_design(design_name)) is not None:
                self._note_drawn(_design_shape(drawn[1]), program)
        return DrawResult(
            ok=res.code == 0,
            status="started" if res.code == 0 else ("refused" if res.code == 3 else "failed"),
            task=self._run_progress("draw"),
            design=design_name,
            message=_launch_words(res),
            exit_code=res.code,
        )

    def _restart_empty_draw(
        self,
        bound: DrawPlan | None,
        prev: TaskSnapshot,
        *,
        in_air: bool,
        dry_dips: str | None,
        cap: str | None,
    ) -> DrawResult:
        """Start again the design the resume resolved, not whatever that key finds now."""
        rehearse = in_air or bool(prev.rehearse)
        if bound is None or not bound.resolved_design:
            return self._execute_draw(prev.design, in_air=rehearse, dry_dips=dry_dips, long_ok=True)
        restart = DrawPlan(
            design=bound.resolved_design,
            in_air=rehearse,
            dry_dips=cap,
            long_ok=True,
            resume=False,
            from_stroke=None,
            resolved_design=bound.resolved_design,
            program=None,
            program_sha256=None,
            site_id=bound.site_id,
            resume_task=None,
            rehearse=rehearse,
            ops_done=0,
            drew_nothing=False,
            fitted_tool=bound.fitted_tool,
            stop_mark=bound.stop_mark,
        )
        return self._execute_draw(
            bound.resolved_design, in_air=rehearse, dry_dips=dry_dips, long_ok=True, plan=restart,
        )

    def _program_for_approved_draw(
        self,
        bound: DrawPlan | None,
        design: str | None,
        *,
        in_air: bool,
        cap: str | None,
    ) -> tuple[str | None, str | None, DrawResult | None]:
        """The program to send and its design name, or a refusal.

        A bound plan is prepared again. A different path or different bytes is not the program
        that was approved, so the draw does not start.
        """
        resolved = self._resolve_design(normalize_design_key(design or ""))
        if resolved is None or (bound is not None and resolved[1].name != bound.resolved_design):
            if bound is not None:
                return None, None, draw_changed_while_waiting()
            return None, None, DrawResult(
                ok=False, status="refused", design=design, message=f"No design named '{design}'.", exit_code=2,
            )
        kind, target = resolved
        program, _, _, err = self._prepare_target(kind, target, in_air=in_air, dry_dips=cap)
        if bound is not None and bound.program is not None:
            if err or not program or program != bound.program or program_sha256(program) != bound.program_sha256:
                return None, None, draw_changed_while_waiting()
        elif err or not program:
            return None, None, DrawResult(ok=False, status="failed", design=target.name, message=err, exit_code=1)
        return program, target.name, None

    def _draw_options(self, tool_kind: str, in_air: bool, cap: str | None) -> list[str]:
        """A new run's `tatbot ros draw` options: a person or a practice part, the kiosk's site, a rehearsal and its dry dips, a marker's run
        options, and the depth hold every drawing that meets the skin starts at."""
        from tatbot_mcp.ui.places import works_on

        options = ["--works-on", works_on(self._place())]
        if site_id := self._active_site_id():
            options.extend(["--site", site_id])
        if in_air:
            options.append("--rehearse")
            if cap:
                options.extend(["--dry-dips", cap])
        if tool_kind == "marker":
            options.extend(MARKER_RUN_OPTIONS)
        if not in_air:   # a rehearsal's pen never meets the skin, so it has no depth to take
            options.append(DEPTH_HOLD)
        return options

    def _execute_resume(
        self, from_stroke: str | None, *, mark: tuple[int, float | None], in_air: bool = False,
        dry_dips: str | None = None, marker: bool = False,
    ) -> DrawResult:
        prev = self._run_progress("draw")
        if not prev or not prev.program or not prev.task_id:
            return DrawResult(ok=False, status="refused", message="No previous draw to resume.", exit_code=2)
        argv = [self._tatbot(), "ros", "draw", prev.program, "--resume", prev.task_id, "--detach"]
        if in_air or prev.rehearse:
            argv.append("--rehearse")
        if (in_air or prev.rehearse) and dry_dips:
            argv.extend(["--dry-dips", dry_dips])
        if marker and not (in_air or prev.rehearse):
            argv.append("--no-inspect")   # a resume keeps the run's pace and ends; only the inspection is asked again
        if from_stroke:
            strokes, asked = _stroke_asked(prev.program, from_stroke)
            if asked is None:
                return _no_such_stroke(strokes, prev)
            argv.extend(["--from-op", strokes[asked]])
        res = self._launch_draw(argv, mark)
        if res.code == 0:
            self._land_refused_reason = None
        return DrawResult(
            ok=res.code == 0,
            status="resumed" if res.code == 0 else "failed",
            task=self._run_progress("draw"),
            design=prev.design,
            message=_launch_words(res),
            exit_code=res.code,
        )

    def prepare_stop_or_land(self, *, land: bool = True) -> tuple[StopOrLandResult | None, bool, str]:
        self._stops += 1   # a draw prepared or approved before this does not start
        draw = self._run_progress("draw")
        if draw and draw.status in ("running", "held"):
            return None, False, ""
        if run_busy(self.active_scan):
            return None, False, ""
        if self._draw_pending:
            self._draw_pending = False   # said once: the next press lands an arm that is awake
            stopped = "Stopped: the drawing being prepared will not start."
            return StopOrLandResult(ok=True, status="cancelled", message=stopped), False, ""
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
        if not land:
            return StopOrLandResult(ok=True, status="cancelled", message="Nothing was running; the arm was not asked to land."), False, ""
        state = self.live_state(force_ros=True)
        if state.reachable and state.arm.landed:
            return StopOrLandResult(ok=True, status="already_landed", message="Arm is already landed."), False, ""
        if self._land_refused_reason or state.arm.held_over_skin_reason:   # the second: a drawing's own landing was refused
            return None, True, "land the arm from over the skin (everyone must be clear of the needles)"
        return None, True, "land the arm"

    def execute_stop_or_land(self, *, land: bool) -> StopOrLandResult:
        self._invalidate_ros_cache()
        if not land and run_busy(self.active_scan):
            return self._stop_scan_or_land()
        if not land:
            return self._execute_cancel()
        res = self._run([self._tatbot(), "ros", "decide", "land"], 180.0)
        self._invalidate_ros_cache()
        refused = re.search(r'not landing:\s*([^"]*?)(?:\. The arm holds there|")', res.combined)
        if res.code == 0:
            self._land_refused_reason = None
            return StopOrLandResult(ok=True, status="landed", message="The arm has landed.")
        if refused and (kept := landing_kept(refused.group(1))):   # it may stand anywhere, not over skin
            return StopOrLandResult(ok=False, status="failed", exit_code=res.code, message=kept.strip())
        if refused:
            self._land_refused_reason = why = over_skin(refused.group(1))
            return StopOrLandResult(
                ok=False,
                status="held_over_skin",
                held_over_skin_reason=why,
                message=f"NOT landed: {why}. Clear needles before asking to land again.",
                exit_code=res.code,
            )
        return StopOrLandResult(ok=False, status="failed", message=_LAND_FAILED.get(res.code, _LAND_FAILED[1]), exit_code=res.code)

    def _execute_cancel(self) -> StopOrLandResult:
        res, reached = self._cancel_until_reached()
        if res.code != 0:
            return StopOrLandResult(
                ok=False,
                status="failed",
                task=self._run_progress("draw"),
                message="The stop did not reach the arm. Press the emergency stop.",
                exit_code=res.code,
            )
        snap = self._wait_cancel_settle()
        self._invalidate_ros_cache()
        if snap and snap.status in ("running", "held"):
            message = ("The drawing is stopping, but the arm has not landed yet. Stay clear of it." if reached else
                       "The drawing has not taken the stop and may still start. Press the red emergency stop.")
            return StopOrLandResult(ok=reached, status="cancelled" if reached else "failed", task=snap,
                                    message=message, exit_code=0 if reached else 5)
        if snap and (held := over_skin(snap.not_landed_reason)):
            self._land_refused_reason = held
            return StopOrLandResult(
                ok=True,
                status="held_over_skin",
                task=snap,
                held_over_skin_reason=held,
                message=f"Stopped, but arm holds over skin ({held}); clear needles before landing.",
                exit_code=0,
            )
        if snap and snap.not_landed_reason:
            return StopOrLandResult(ok=True, status="cancelled", task=snap, exit_code=0,
                                    message="Stopped drawing." + not_landed_words(snap.not_landed_reason))
        return StopOrLandResult(
            ok=True,
            status="cancelled",
            task=snap,
            message="Stopped drawing; arm lifted and landed." if snap else "Stopped.",
            exit_code=0,
        )

    def _cancel_until_reached(self) -> tuple[CmdResult, bool]:
        """Cancel the drawing, again while it is still on its way to the arm: `tatbot ros draw` shows as running for
        some 15 s before the session has a goal, and a cancel finds nothing to stop until then."""
        res = CmdResult(1, "")
        for _ in range(max(1, self.cancel_wait_polls)):
            res = self._run([self._tatbot(), "ros", "cancel"], 60.0)
            if res.code != 0 or (_last_json_object(res.stdout) or {}).get("canceling") != 0:
                return res, res.code == 0
            snap = self._run_progress("draw")
            if snap is None or snap.status not in ("running", "held"):
                return res, True
            if self.cancel_poll_s > 0:
                time.sleep(self.cancel_poll_s)
        return res, False

    def _wait_cancel_settle(self) -> TaskSnapshot | None:
        snap: TaskSnapshot | None = None
        for _ in range(max(1, self.cancel_wait_polls)):
            snap = self._run_progress("draw")
            if snap is None or snap.status not in ("running", "held"):   # held stays set until the pen has lifted
                return snap
            if self.cancel_poll_s > 0:
                time.sleep(self.cancel_poll_s)
        return snap

    def execute_calibrate(self, resume_from: str | None = None, *, parts: Sequence[str] = ()) -> CalibrateResult:
        self._run_progress("draw")
        if run_busy(self.active_scan):
            spoken = "A scan is running; stop it before calibrating."
            return CalibrateResult(
                ok=False, status="refused", task=self.active_scan.model_copy(), resume_from=resume_from,
                spoken=spoken, message=spoken, exit_code=6,
            )
        argv = [
            self._tatbot(),
            "ros",
            "setup",
            "--hardware",
            "real",
            "--estop",
            "udp",
            "--rerun",
        ]
        if resume_from == CARTRIDGE_STEP:
            argv.append("--cartridge-only")
        elif resume_from:
            argv.extend(["--from", resume_from])
        elif parts:
            argv.extend(["--only", *parts])
        argv.append("--detach")
        res = self._run(argv, 150.0)
        self._invalidate_ros_cache()
        if (stop := stop_pressed_result("calibrate", res.combined, resume_from)) is not None:
            return stop
        # A refusal starts no run, and the newest one is then an earlier calibration's: its failure is not this one's.
        ran = res.code == 0 or "did NOT start" in res.combined
        task = self._run_progress("setup") if ran else None
        return CalibrateResult(
            ok=res.code == 0,
            status="started" if res.code == 0 else ("refused" if res.code == 3 else "failed"),
            task=task,
            resume_from=resume_from,
            message=_tail(res.combined, 10) if res.code == 0 else _why_not_started(res, task),
            exit_code=res.code,
        )

    def calibration_parts(self) -> tuple[list[CalibrationPart], str | None]:
        res = self._run([self._tatbot(), "ros", "setup", "--due", "--json"], 30.0)
        data = _last_json_object(res.stdout) if res.code == 0 else None
        if not data or not data.get("parts"):
            return [], _tail(res.combined, 2) or "The arm's node did not answer."
        return [CalibrationPart.model_validate(row) for row in data["parts"]], None

    def explain_fault(self) -> CalibrateResult:
        try:
            return explain_fault_from_state(self.live_state())
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            spoken = "I could not read the last fault. There may be none."
            return CalibrateResult(ok=True, status="explained", action="explain_fault", spoken=spoken, message=spoken)

    def _start_software(self, **words: str) -> CalibrateResult | None:
        """(Re)start the arm's software, or say why it did not start."""
        refused = restart_refusal(self.live_state(force_ros=True))
        if refused is not None:
            return refused
        res = self._run([self._tatbot(), "ros", "up", "--hardware", "real", "--estop", "udp"], 180.0)
        self._invalidate_ros_cache()
        if (stop := stop_pressed_result("restart_stack", res.combined, **words)) is not None:
            return stop
        if res.code == 0:
            return None
        spoken = _tail(res.combined, 6) or "Restarting the drawing software failed."
        return CalibrateResult(
            ok=False, status="refused" if res.code in (3, 6) else "failed", action="restart_stack", spoken=spoken,
            message=spoken, exit_code=res.code,
        )

    def restart_stack(self) -> CalibrateResult:
        if (failed := self._start_software()) is not None:
            return failed
        state = self.live_state(force_ros=True)
        if not (state.reachable and state.arm.stack_up):   # `ros up` ends well when the stack has not answered yet
            spoken = "I restarted the drawing software, but the arm is not answering yet. Ask me again in a minute."
            return CalibrateResult(
                ok=False, status="failed", action="restart_stack", spoken=spoken, message=spoken, exit_code=5,
            )
        self._swap_unfinished = None
        spoken = "The drawing software is running again."
        return CalibrateResult(ok=True, status="restarted", action="restart_stack", spoken=spoken, message=spoken)

    def _read_stale_calibration(self) -> tuple[list[str], str | None]:
        """The steps of its chain a fitted pen's record asks for (`calibration_parts` is every other tool's)."""
        res = self._run([self._tatbot(), "ros", "cartridge", "status", "--json"], 20.0)
        data = _last_json_object(res.stdout) if res.code == 0 else None
        if data is None:
            return [], _tail(res.combined, 4) or "Could not read calibration status."
        todo = data.get("next") or []
        return steps_from_cartridge_next([str(item) for item in todo] if isinstance(todo, list) else [str(todo)]), None

    def stale_calibration_steps(self) -> list[str]:
        stale, _err = self._read_stale_calibration()
        return stale

    def calibrate_stale(self) -> CalibrateResult:
        stale, err = self._read_stale_calibration()
        if err is not None:
            spoken = "I could not check which calibration steps are out of date."
            return CalibrateResult(ok=False, status="failed", spoken=spoken, message=err, exit_code=5)
        skipped = [step for step in CALIB_STEPS if step not in stale]
        if not stale:
            return stale_up_to_date()
        if stale == [CARTRIDGE_STEP]:
            return cartridge_step_result(self.execute_calibrate(resume_from=CARTRIDGE_STEP))
        started = self.execute_calibrate(resume_from=stale[0])
        return stale_started(started, stale, skipped)

    def guide_tool_swap(self, target: ToolSwapTarget, *, apply: bool = False) -> CalibrateResult:
        state = self.live_state()
        busy = swap_busy_refusal(state)
        if busy is not None:
            return busy
        unfinished = self._swap_unfinished is not None and self._swap_unfinished == state.fitted_tool
        already = None if unfinished else already_fitted_swap(state, target)
        if already is not None:
            return already
        if not apply:
            return guided_swap_result(state, target)
        if not state.arm.estop_ok or state.arm.latched:   # the record is written before the arm has to land
            return _swap_failed("The arm has to be landed before I record a tool: release the emergency stop, move clear "
                                "and press LAND, then tell me again that the tool is on.", target, 3, "refused")
        tool_id = (self._last_probe() if target == "ultrasound_probe" else None) or SWAP_TOOL_IDS[target]
        if unfinished and state.fitted_tool_kind == target:   # recorded already: a second fit would restart nothing
            argv = [self._tatbot(), "ros", "up", "--hardware", "real", "--estop", "udp"]
        else:
            argv = [self._tatbot(), "ros", "cartridge", "fit", tool_id]
        res = self._run(argv, 240.0)   # it lands an awake arm, then restarts the stack for the tool's shape
        self._invalidate_ros_cache()
        if res.code != 0:
            self._swap_unfinished = tool_id
            on_record = self.live_state(force_ros=True).fitted_tool   # it is written before the stack restarts
            if (stop := stop_pressed_result("guide_tool_swap", res.combined, target=target,
                                            recorded=on_record if on_record == tool_id else None)) is not None:
                return stop
            return _swap_failed("I could not finish the tool change, so do not draw yet. Check that the arm is landed, "
                                "then tell me again that the tool is on.", target, res.code, "failed", _tail(res.combined, 6))
        self._swap_unfinished = None
        return swapped_result(tool_id, target)

    def unread_events(self, events_since: int = 0) -> tuple[list[RobotEvent], int]:
        unread = [e for e in self._events if e.seq > events_since]
        return unread, self._events[-1].seq if self._events else events_since

    def task_status(self, events_since: int = 0) -> TaskStatusResult:
        draw = self._this_visitors(self._run_progress("draw"))
        cal = self._this_visitors(self._run_progress("setup"))
        self._record_transition("draw", draw)
        self._record_transition("calibrate", cal)
        unread, cursor = self.unread_events(events_since)
        return TaskStatusResult(
            ok=True,
            draw=draw,
            calibrate=cal,
            scan=self._visitors_scan(),
            event_cursor=cursor,
            events=unread,
            message="Queried live task status.",
        )

    def milestone(self, name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult:
        if not name:
            res = self._run([self._station_bin("station-timeline")], 60.0)
            return MilestoneResult(ok=res.code == 0, timeline=_tail(res.stdout, 40), exit_code=res.code)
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

    def choose_place(self, place: str | None = None, spot: SpotWord | None = None) -> PlaceResult:
        """`choose_place`, kept where the kiosk's page and the next drawing both read it, then the spot on that limb."""
        shown = self._place() or self._active_site_id()
        chosen = self._choose_place(place) if place or not shown else PlaceResult(place=shown)
        return chosen if not chosen.ok or spot is None else at_spot(chosen, self.choose_spot(spot))

    def _shape(self) -> Shape | None:
        """What would go at the spot now: the fitted probe's reach, or the design last made or shown."""
        tool = self._fitted_tool_id(old_ok=True)
        if tool_kind_for(tool, self.repo_root) == "ultrasound_probe":
            return self._scan_shape(str(self._place() or self._active_site_id()), str(tool))
        from tatbot_mcp.ui.scene import VISITOR_STATE_FILE, load_visitor_reset

        target, since = self._shown_design or (None, 0.0)
        cleared = load_visitor_reset(self.station_dir / VISITOR_STATE_FILE) if self.station_dir is not None else None
        if target is None or not target.is_dir() or (cleared is not None and since < cleared):
            return None
        return _design_shape(target)

    def _choose_place(self, place: str | None) -> PlaceResult:
        chosen = choose_place(place or "")
        if chosen.ok and self.station_dir is not None:
            from tatbot_mcp.ui.places import body_site
            from tatbot_mcp.ui.scene import SITE_STATE_FILE, load_site_state, save_site_state

            path = self.station_dir / SITE_STATE_FILE
            shown = (load_site_state(path) or ("forearm:left", True))[0]
            save_site_state(path, body_site(chosen.place, shown) or shown, False, place=chosen.place)
        return chosen

    def constellation(self, action: ConstellationAction = "status") -> ConstellationResult:
        """`tatbot ros constellation` for the kiosk's body site, the record a draw on a limb sets its page up from.
        Moves nothing: it watches the overhead for CONSTELLATION_WATCH_S, enroll while the person moves the limb."""
        site = self._active_site_id()
        if not site and action != "status":
            return ConstellationResult(ok=False, action=action, status="refused", exit_code=2,
                                       message="The place chosen is no part of a body, so there is no limb to learn.")
        argv = [self._tatbot(), "ros", "constellation", action, "--json", *(["--site", site] if site else [])]
        res = self._run(argv, CONSTELLATION_WATCH_S[action] + 60.0)
        result = _constellation_from_cmd(action, site, res)
        report = _last_json_object(res.stdout) or {}
        if result.ok and site and self.station_dir is not None:
            from tatbot_mcp.ui.scene import CONSTELLATION_STATE_FILE, save_constellation_state

            save_constellation_state(self.station_dir / CONSTELLATION_STATE_FILE, site, result.patches,
                                     _constellation_ends(action, site, report),
                                     fresh=action in ("enroll", "measure"))
        self._remember_forearm_layout(action, site, report, result.ok)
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
    ) -> SimRunResult:
        return SimRunResult(
            ok=False,
            scenario=scenario,
            runspec=runspec,
            sim_mode="live_cli",
            message="Simulation tools are disabled on the real hardware backend.",
            exit_code=3,
        )

    def _probe_reading(self) -> tuple[str | None, float | None, str | None]:
        status = self.ultrasound_status if self.ultrasound_status is not None else self._live_ultrasound_status()
        link = status.get("link")
        if isinstance(link, dict):
            link = link.get("state")
        contact = status.get("contact")
        if isinstance(contact, dict):
            contact = contact.get("fraction")
        source = status.get("source")
        link_s = str(link) if link is not None else None
        contact_f = float(contact) if isinstance(contact, (int, float)) else None
        source_s = str(source) if source else None
        bone = status.get("bone_visible")
        self.probe_bone_visible = bool(bone) if isinstance(bone, bool) else self.probe_bone_visible
        return link_s, contact_f, source_s

    def _live_ultrasound_status(self) -> dict[str, Any]:
        """Newest kiosk ultrasound status from the fleet bus. Tests inject ``ultrasound_status`` instead."""
        if self.runner is not None:
            return {}
        return _zenoh_ultrasound_status(self.repo_root)


def _probe_wifi(status: dict[str, Any]) -> Literal["joined", "away"] | None:
    """The arm computer's link to the probe's own access point; None where it keeps no such connection."""
    link = str(status.get("probe_wifi") or "")
    return ("joined" if link == "activated" else "away") if link else None


def _zenoh_ultrasound_status(repo_root: Path, *, timeout_s: float = 1.5) -> dict[str, Any]:
    """One short bus read of the kiosk ultrasound status. Empty when the bus is down."""
    endpoint, creds = _bus_endpoint(repo_root)
    if not endpoint:
        return {}
    try:
        import zenoh
    except ImportError:
        return {}
    session = None
    sub = None
    try:
        session = zenoh.open(_zenoh_client(zenoh, endpoint, creds))
        got = threading.Event()
        latest: dict[str, Any] = {}

        def _on_sample(sample: Any) -> None:
            if got.is_set():
                return
            parsed = _json_payload(getattr(sample, "payload", None))
            if parsed:
                latest.update(parsed)
                got.set()

        sub = session.declare_subscriber("tatbot/display/kiosk/ultrasound_status", _on_sample)
        got.wait(timeout_s)
        return latest
    except Exception:
        return {}
    finally:
        if sub is not None:
            with contextlib.suppress(Exception):
                sub.undeclare()
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()


def _bus_endpoint(repo_root: Path) -> tuple[str | None, tuple[str, str] | None]:
    lib_dir = str(repo_root / "scripts" / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    try:
        from tatbot_cli import nodes  # type: ignore[import-not-found]

        nmap = nodes.load(repo_root)
        return nodes.bus_endpoint(nmap, address="lan"), nodes.bus_credentials()
    except Exception:
        return None, None


def _zenoh_client(zenoh: Any, endpoint: str, creds: tuple[str, str] | None) -> Any:
    cfg = zenoh.Config()
    settings: list[tuple[str, Any]] = [
        ("mode", "client"),
        ("connect/endpoints", [endpoint]),
        ("scouting/multicast/enabled", False),
        ("connect/timeout_ms", 400),
        ("connect/exit_on_failure", False),
    ]
    if creds:
        settings += [("transport/auth/usrpwd/user", creds[0]), ("transport/auth/usrpwd/password", creds[1])]
    for key, value in settings:
        cfg.insert_json5(key, json.dumps(value))
    return cfg


def _json_payload(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    raw = payload.to_bytes() if hasattr(payload, "to_bytes") else bytes(payload)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    inner = data.get("payload")
    return inner if isinstance(inner, dict) else data


def _design_name_from_program(program: str | None) -> str | None:
    if not program:
        return None
    parts = Path(program).parts
    for idx, part in enumerate(parts):
        if part in ("demo", "designs") and idx + 1 < len(parts):
            return parts[idx + 1]
    return Path(program).name


# Why LAND did not land, by the command's exit code, when the session gave no reason of its own: the page shows these as they
# are, and it showed the command's last lines.
_LAND_FAILED = {
    6: "The arm did not land: another session has it now. Keep clear of it and ask the operator.",
    5: "The arm did not land: its computer did not answer. Keep clear of it and ask the operator.",
    1: "The arm did not land, and it did not say why. Keep clear of it and ask the operator.",
}

# How a run ends that a person stopped: Stop, LAND in a stroke, and LAND where it waited.
_STOPPED_BY_A_PERSON = ("cancelled", "stopped to land", "landed (the operator chose to land)")


def _task_from_progress(verb: Literal["draw", "setup"], data: dict[str, Any]) -> TaskSnapshot:
    raw_status = str(data.get("status", "none"))
    if data.get("held"):
        status = "held"
    elif raw_status == "running":
        status = "running"
    elif raw_status == "ok":
        status = "completed"
    elif data.get("ended") in _STOPPED_BY_A_PERSON:
        status = "cancelled"
    else:
        status = "failed"
    program = data.get("program")
    # A calibration names its own next step, and a scan's words say what to do (real_scan._running_words).
    words = held_words if verb == "draw" and not is_scan_program(program) else log_words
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
        drew=bool(data.get("ops_done") or data.get("resumes") or data.get("drew")),
        step=data.get("step"),
        held_reason=words(data["held"]) if data.get("held") else None,
        error=_failed_error(verb, data) if status == "failed" else data.get("error"),
        not_landed_reason=data.get("not_landed"),
    )


def _swap_failed(
    spoken: str, target: ToolSwapTarget, code: int, status: Literal["refused", "failed"], detail: str = "",
) -> CalibrateResult:
    return CalibrateResult(ok=False, status=status, action="guide_tool_swap", spoken=spoken,
                           message=f"{spoken}\n{detail}".strip(), target=target, exit_code=code)


# What a program on the arm's node says of a wrist camera, in words for the people at the kiosk; {camera} is the step's.
_CAMERA_REASONS = (
    (r"is not on USB|No device connected|Couldn't resolve requests", "{camera} is not connected, so check its USB cable"),
    # one dropout does not make a dead cable: told to replug it, the assistant would not try again (2026-12-29)
    (r"Frame didn't arrive|no frame from (?:its owner|visiond)|no fresh wrist RGB-D pair",
     "{camera} stopped sending pictures, so ask me again; if it happens twice, unplug its USB cable and plug it back in"),
    (r"missing palette tag|holds saw the palette tag|too few usable views of the tag",
     "{camera} lost sight of the palette's fiducial, so check that nothing is covering it"),
    # not the palette's own parts, what it stands on, or the space no camera sees: nothing to move it away from
    (r"no complete paired wrist route.*: the (?!palette|stool|floor|behind|unseen)(?P<what>[\w ]+) is in the way",
     "the arm has no room for all its views of the palette beside the {what}, so move the palette a few centimetres away "
     "from there"),
    (r"no complete paired wrist route",
     "the arm cannot reach all its views of the palette where it stands, so turn or move the palette a little"),
    (r"under the floor at",
     "the tool would have had to go lower than it is allowed to, so it stopped: check that the tool sits all the way in "
     "its holder, then ask again"),
    # before the search's own reason: what it was aimed by had moved (tatbot_calib.moved, convex_reference)
    (r"overhead camera has moved since it was calibrated",
     "the overhead camera has moved since it was calibrated, so keep it where it is now and ask me again: I will "
     "calibrate it first"),
    (r"the palette or (that|the overhead) camera (has )?moved",
     "the palette or the overhead camera moved while I was measuring, so I stopped: check that both stand firmly, then "
     "ask me again"),
    (r"preflight: .*not sent",
     "the arm cannot reach the palette's touch probe where it stands, so turn or move the palette a little"),
    # the lens is 8 mm wide, and the overhead's place alone put it 4 mm aside (2026-12-30): not the tool's seat
    (r"no contact within the guarded station search; no compatible optical ball reference",
     "the wrist cameras could not agree where the palette's touch probe stands, so the tool came down beside it: ask me "
     "again, and if it happens twice, move the palette a few centimetres further from the arm"),
    (r"no contact within the guarded station search",
     "the tool on the arm never met the palette's touch probe: check that it is the tool I have recorded, and that it "
     "sits all the way in its holder"),
    # palette.rs reload: the measurement is saved, and asked how it went the kiosk offered to measure it again
    (r"it started with, and it did not restart",
     "what I measured is saved, but the drawing software did not restart to use it: ask me to restart the drawing "
     "software, and nothing needs measuring again"),
    (r"no safety state", "the drawing software is not running"),
    (r"latched: estop\b|emergency stop was pressed", "the emergency stop was pressed"),
    (r"latched: estop_stale|stop button stopped answering",
     "the palette's emergency stop button stopped answering, so check that the palette is plugged in"),
    # the overhead camera's own registration (tatbot_calib.register's gates)
    (r"distinct poses|holds saw a wrist tag",
     "the overhead camera saw too few of the stickers on the arm's wrist, so check that nothing stands between them"),
    (r"corner residual|one view moves the registration",
     "the overhead camera's views of the arm's wrist do not agree with each other, so check that the camera is held "
     "firmly and that no sticker on the wrist has come loose"),
)
# What a step prints as it goes, which is never why it failed: a kiosk gave a fit's own numbers as the reason.
_PROGRESS_LINE = re.compile(r"# |hold \d+: tags ")
_SAID_NOTHING = "its program ended without saying why, so the operator has to read its log"


def _failed_error(verb: str, data: dict[str, Any]) -> str | None:
    """Why a run failed, in words for the people at the kiosk. A setup's error may name no more than a program and its
    exit code ("wristcam failed (exit 1)"); its reason is then the last thing the step said ("16:24:06 stopped: no
    contact within the guarded station search"). A reason that names its own camera needs no step: the step's camera
    was blamed for the overhead one's covered view."""
    error = data.get("error") or _ended_error(data.get("ended"))
    step = data.get("step")
    if verb != "setup":
        return log_words(str(error or _SAID_NOTHING))
    if not error or not step:
        return error
    said = re.sub(r"^\d\d:\d\d:\d\d (stopped: )?", "", str(data.get("last") or "")).strip()
    if _PROGRESS_LINE.match(said):
        said = ""
    why = str(error).split("; once fixed, resume", 1)[0]
    if re.search(r"failed \(exit \d+\)$|\(the line above says why\)$", why):
        why = said or _SAID_NOTHING
    seen = re.search(r"wrist camera \d", step)
    for pattern, words in _CAMERA_REASONS:
        if found := re.search(pattern, why):
            return words.format(camera=seen.group() if seen else "a wrist camera", **found.groupdict())
    if why.startswith("the overhead camera"):
        return why
    return f"could not {step}: {why}"


def _launch_words(res: CmdResult) -> str:
    """What a drawing's command said: when it did not start, its own reason in words for the people at the kiosk."""
    said = re.findall(r"^(?:tatbot ros draw|tatbot_session client): (.+)$", res.combined, re.MULTILINE) if res.code else []
    return f"The drawing did not start: {log_words(said[-1])}." if said else _tail(res.combined, 10)


def _why_not_started(res: CmdResult, task: TaskSnapshot | None) -> str:
    """What stopped a calibration as it was asked for: a run that ended at once says it in its error, a refusal in the
    command's last word."""
    if task is not None and task.error:
        return calibration_stopped(task.error)
    if res.code == 6:
        return "The arm is busy with something else, so I have not started. Ask me again when it is done."
    said = re.findall(r"^tatbot ros setup: (?!this session has no name)(.+)$", res.combined, re.MULTILINE)
    if not said:
        return _tail(res.combined, 10)
    return f"{said[-1][:1].upper()}{said[-1][1:]}. I have not started anything, so tell me once that is put right."


def _ended_error(ended: Any) -> str | None:
    """Why a run failed, from its progress record's `ended` (``"error: constellation placement refused: ..."``,
    ``"landed (the xarm arm's way brings ...)"`` of one that stopped by itself and landed, or ``"not landed: ..."`` of
    one that could not): its `error` stays empty for a refusal the stack itself made, and the kiosk said only "failed"."""
    text = str(ended or "").strip()
    if held := re.fullmatch(r"not landed: (.+?)(?:\. The arm holds there.*)?", text, re.DOTALL):
        return f"the arm did not land: {log_words(held[1])}"
    why = re.fullmatch(r"error:\s*(.+)|landed \((.+)\)", text, re.DOTALL)
    return (why[1] or why[2]).strip() if why else None


def _arm_snapshot_from_status(
    status: dict[str, Any],
    draw: TaskSnapshot | None,
    cal: TaskSnapshot | None,
    land_refused: str | None,
    scan: TaskSnapshot | None = None,
) -> ArmSafetySnapshot:
    arm_name = str(status.get("arm") or "xarm")
    safety = ((status.get("stack") or {}).get("safety") or {}).get(arm_name) or {}
    # Not the lights: they run beside the stack, and a restart neither starts nor stops them.
    units = [state for name, state in (status.get("units") or {}).items() if "light" not in name]
    # Units that run with no arm answering are no stack: every missing safety field would read as healthy.
    running = bool(units) and all(u == "active" for u in units)
    stack_up = running and bool(safety)
    page_measured = int((((status.get("page") or {}).get("summary") or {}).get("measured")) or 0)
    # With the program off nobody knows. One that runs and gives no reading keeps its LAND button.
    page_visible = page_measured > 0 if running else None
    last = draw or scan   # the newest run is one or the other
    held_reason = land_refused or (over_skin(last.not_landed_reason) if last and last.status != "running" else None)
    landed = bool(safety.get("landed", False)) if running else None
    # At rest nothing latches: the driver has closed its session, and only the controller itself knows of the button. So
    # it is with the software down: a start refused for the button leaves it so (2026-12-31).
    box_stop = status.get("control_box_stop") is True and (
        not safety or (safety.get("controller_error") is True and safety.get("latch_reason") == "controller_error")
        or (landed is True and safety.get("latched") is False))
    blockers = _collect_blockers(stack_up, safety, held_reason, landed, page_visible, draw, cal, scan, box_stop)
    return ArmSafetySnapshot(
        arm=arm_name,
        stack_up=stack_up,
        estop_ok=bool(safety.get("estop_ok", True)),
        latched=bool(safety.get("latched", False)),
        latch_reason=str(safety.get("latch_reason") or "none"),
        controller_error=bool(safety.get("controller_error", False)),
        control_box_stop=box_stop,
        landed=landed,
        held_over_skin_reason=held_reason if not landed else None,
        page_visible=page_visible,
        overhead_moved=_overhead_moved(status.get("registration_watch")),
        ready_to_draw=not blockers,
        blockers=blockers,
        calibration_blockers=[why for why in blockers if why not in DRAWING_ONLY],
    )


def _overhead_moved(watch: Any) -> bool:
    """Whether the arm's program would hold a run for the overhead camera's place, as it reads the watch itself
    (tatbot_session native: follow.cpp alarm)."""
    return isinstance(watch, dict) and watch.get("wrist_alert") is True and (watch.get("last") or {}).get("high") is True


def _collect_blockers(
    stack_up: bool,
    safety: dict[str, Any],
    held_reason: str | None,
    landed: bool | None,
    page_visible: bool | None,
    draw: TaskSnapshot | None,
    cal: TaskSnapshot | None,
    scan: TaskSnapshot | None = None,
    box_stop: bool = False,
) -> list[str]:
    blockers: list[str] = []
    if not stack_up and not box_stop:
        blockers.append(DRAWING_ONLY[0])
    if not safety.get("estop_ok", True):
        blockers.append("e-stop is pressed")
    if box_stop:   # the latch and the controller's error are both that button's
        blockers.extend((BOX_STOPPED,) if stack_up else (BOX_STOPPED, PALETTE_UNREAD))
    elif safety.get("latched"):
        blockers.append(f"arm is latched ({safety.get('latch_reason', 'unknown')})")
    if safety.get("controller_error") and not box_stop:
        blockers.append("controller error active")
    if held_reason and not landed:
        blockers.append("arm holds over skin after refused landing")
    if page_visible is False:
        blockers.append(DRAWING_ONLY[1])
    if (draw and draw.status in ("running", "held")) or (cal and cal.status == "running"):
        blockers.append("another run is active")
    if run_busy(scan):
        blockers.append("a scan is active")
    return blockers


def _read_rig_asleep() -> bool:
    override = os.environ.get("TATBOT_RIG_STATE")
    path = Path(override).expanduser() if override else Path.home() / "tatbot-logs" / "rig" / "state.json"
    data = _read_json(path)
    return data.get("state") == "asleep"


def _run_started_unix(run_id: str | None) -> float | None:
    """When a run started, from its id (`20261216T180052Z-<node>-<hex>`), in unix seconds; None for another id."""
    stamp = re.match(r"\d{8}T\d{6}Z", run_id or "")
    if stamp is None:
        return None
    return float(calendar.timegm(time.strptime(stamp.group(0), "%Y%m%dT%H%M%SZ")))


def _constellation_from_cmd(action: ConstellationAction, site: str | None, res: CmdResult) -> ConstellationResult:
    report = _last_json_object(res.stdout)
    if res.code != 0 or not report or not report.get("ok"):
        said = [line.split(": ", 1)[1] for line in res.stdout.splitlines()
                if line.startswith("tatbot ros constellation: ")]
        message = said[-1] if said else (_tail(res.combined, 4) or f"constellation {action} failed (exit {res.code})")
        return ConstellationResult(ok=False, action=action, status="refused" if res.code in (2, 3) else "failed",
                                   site=site, message=message, exit_code=res.code or 1)
    if action == "forget":
        forgot = bool(report.get("forgot"))
        return ConstellationResult(ok=True, action=action, status="forgotten" if forgot else "not_enrolled", site=site,
                                   message=f"Forgot the stickers enrolled for {site}." if forgot
                                   else f"Nothing was enrolled for {site}.")
    if action == "status":
        return _constellation_status(site, report)
    return _constellation_kept(action, site, report.get("record") or {})


def _constellation_ends(action: ConstellationAction, site: str, report: dict[str, Any]) -> list[int]:
    """The enrolled limb's two end stickers (the page goes between them) from a constellation report."""
    kept = report.get("record") if action in ("enroll", "measure") else (report.get("sites") or {}).get(site)
    return [int(m) for m in (kept or {}).get("ends") or ()]


def _constellation_status(site: str | None, report: dict[str, Any]) -> ConstellationResult:
    in_view = sorted(int(m) for m in report.get("in_view") or ())
    kept = (report.get("sites") or {}).get(site) if site else None
    if not kept:
        return ConstellationResult(ok=True, action="status", status="not_enrolled", site=site, in_view=in_view,
                                   message=f"Nothing is enrolled for {site or 'this body site'}; the overhead sees "
                                   f"{len(in_view)} stickers now.")
    patches = [[int(m) for m in p] for p in kept.get("patches") or ()]
    now = ", ".join(f"patch {i + 1} {sum(m in in_view for m in p)} of {len(p)}" for i, p in enumerate(patches))
    measured = (f"measured, {kept.get('clear_mm')} mm of clear skin between the patches" if kept.get("measured_utc")
                else "not measured")
    return ConstellationResult(ok=True, action="status", status="kept", site=site, patches=patches, in_view=in_view,
                               clear_mm=kept.get("clear_mm"),
                               message=f"{site}: {len(patches)} sticker patches enrolled, {measured}. In view now: {now}.")


def _constellation_kept(action: ConstellationAction, site: str | None, record: dict[str, Any]) -> ConstellationResult:
    patches = [[int(m) for m in p] for p in record.get("patches") or ()]
    stickers = sum(len(p) for p in patches)
    if action == "enroll":
        apart = f", {record['span_mm']} mm apart" if record.get("span_mm") else ""
        others = len(record.get("strays") or ())
        message = (f"Enrolled {stickers} stickers in {len(patches)} patches{apart}"
                   + (f"; {others} other stickers in view stayed put and are left out" if others else "")
                   + ". Next: the person holds the limb still where it will be drawn on, then measure.")
        return ConstellationResult(ok=True, action=action, status="enrolled", site=site, patches=patches,
                                   message=message)
    measured = record.get("measured") or {}
    clear, unseen, prior = measured.get("clear_mm"), measured.get("unseen") or [], measured.get("prior") or {}
    message = (f"Measured {stickers - len(unseen)} of the {stickers} stickers held still, each patch in view"
               + (f" ({len(unseen)} turned from the camera in this pose)" if unseen else "")
               + (f"; {clear} mm of clear skin between the patches" if clear is not None else "")
               + (f"; learned the skin's shape along {prior['coverage'] * 100:.0f}% of the limb between them"
                  if prior.get("coverage") is not None else "") + ".")
    return ConstellationResult(ok=True, action=action, status="measured", site=site, patches=patches, clear_mm=clear,
                               message=message)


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
    if cap != "CUP" and is_palette_slot(cap):
        return cap
    return None


def _cap_slot_name(cap: str) -> str:
    prefix = {"L": "inkcap_large_", "M": "inkcap_medium_", "S": "inkcap_small_"}[cap[0]]
    return f"{prefix}{cap[1:]}"


def _program_has_dips_if_needed(program_path: Path, dry_dips: str | None) -> bool:
    if not dry_dips:
        return True
    data = _read_json(program_path)
    return any(
        isinstance(op, dict) and (op.get("op") == "dip" or op.get("kind") == "dip")
        for op in (data.get("ops") or ())
    )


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


def _over_live_demo(minutes: int | None, *, long_ok: bool, is_default: bool) -> bool:
    return (minutes or 0) > LIVE_DEMO_MIN and not long_ok and not is_default


def _needs_long_confirmation(name: str, minutes: int | None, *, marker: bool) -> DrawResult:
    return DrawResult(
        ok=False,
        status="needs_long_confirmation",
        design=name,
        minutes=minutes,
        alternatives=[] if marker else ["lettering-top", "lettering-bottom"],
        message=(f"{name} takes about {minutes} min (over {LIVE_DEMO_MIN} min). Confirm with long_ok=True."
                 + (" Or offer to make it again smaller and simpler." if marker else "")),
        exit_code=3,
    )


def _air_mode(in_air: bool, cap: str | None) -> str:
    if in_air and cap:
        return f" in the air (dry dips over {cap})"
    if in_air:
        return " in the air"
    return ""


def _stroke_asked(program: str, from_stroke: str) -> tuple[list[str], int | None]:
    """A program's strokes, and which of them "stroke 4" is: the fourth, as they are counted for the person. An op's number
    counts the dips and the changes of tool before it too; an op named by its id is that one."""
    strokes = [str(op["id"]) for op in _read_json(Path(program)).get("ops") or () if op.get("op") not in ("tool_change", "dip")]
    named = next((k for k, op in enumerate(strokes) if re.search(rf"\b{re.escape(op)}\b", from_stroke)), None)
    if named is not None:
        return strokes, named
    number = re.search(r"\d+", from_stroke)
    return strokes, int(number[0]) - 1 if number and 1 <= int(number[0]) <= len(strokes) else None


def _no_such_stroke(strokes: list[str], prev: TaskSnapshot) -> DrawResult:
    return DrawResult(ok=False, status="refused", design=prev.design, exit_code=2,
                      message=f"The last drawing has {len(strokes)} stroke{'' if len(strokes) == 1 else 's'}, and that is none of them.")


def _drew_nothing(prev: TaskSnapshot) -> bool:
    """A finished run that ended before its first stroke (a refused placement, a page lost in its setup). Not one that
    stopped within its first stroke, nor one that went on with an older run: their lines are on the skin."""
    return prev.status not in ("running", "held") and not prev.ops_done and not prev.drew and bool(prev.design)


def _program_site(program_path: Path) -> str | None:
    """The body site a compiled program was placed for (`placement.site`), or None."""
    site = (_read_json(program_path).get("placement") or {}).get("site")
    return str(site) if site else None


def _design_shape(design_dir: Path) -> Shape:
    made = [f.stat().st_mtime for name in ("job.json", "acq", "acq/artwork.json", "prepared/program.json")
            if (f := design_dir / name).exists()]
    return _read_shape(design_dir, max(made, default=0.0))


@lru_cache(maxsize=8)
def _read_shape(design_dir: Path, _made: float) -> Shape:
    return design_shape(design_dir.name, load_design_strokes(design_dir)[0])


def _program_spot(program_path: Path) -> dict[str, Any] | None:
    """The spot on the limb a compiled program is for (`page.constellation.spot`), or None for the middle."""
    return ((_read_json(program_path).get("page") or {}).get("constellation") or {}).get("spot")


def _at_flag(at_mm: tuple[float, float]) -> str:
    if at_mm == (0.0, 0.0):
        return "--at=0,0"
    return f"--at={at_mm[0]:.1f},{at_mm[1]:.1f}"


def _summary_at_mm(summary_path: Path) -> tuple[float, float]:
    raw = _read_json(summary_path).get("at_mm") or [0.0, 0.0]
    try:
        return float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0


def _takes(minutes: int | None) -> str:
    return "time not known" if minutes is None else f"about {minutes} min" if minutes else "under a minute of drawing"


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


def _is_drawable(design_dir: Path) -> bool:
    """Whether a station design got as far as its pen paths: a picture or a trace that failed leaves its folder."""
    return (design_dir / "acq" / "artwork.json").is_file() or (design_dir / "jobs").is_dir()


def _is_layered(kind: str, design_dir: Path) -> bool:
    return kind == "demo" or (design_dir / "jobs").is_dir()


def _design_asked_mm(design_dir: Path) -> int | None:
    """The size a station design was asked for: an outline's longer side, or the width of a colour design's layers."""
    for job in (design_dir / "job.json", *sorted(design_dir.glob("jobs/*/job.json"))):
        size = _read_json(job).get("size_mm")
        width = (max(size) if job.parent == design_dir else size[0]) if isinstance(size, list) and size else size
        if isinstance(width, (int, float)):
            return round(width)
    return None


def _list_station_designs(designs_root: Path, limit: int = 8) -> list[DesignEntry]:
    if not designs_root.is_dir():
        return []
    dirs = sorted((p for p in designs_root.iterdir() if _is_drawable(p)), reverse=True)[:limit]
    return [DesignEntry(name=d.name, kind="station", minutes=_minutes_of(d)) for d in dirs]


def _extract_minutes(text: str) -> int | None:
    match = re.search(r"about\s+(\d+)\s+min", text)
    return int(match.group(1)) if match else None
