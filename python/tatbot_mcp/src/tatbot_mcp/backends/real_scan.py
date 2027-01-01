"""An ultrasound scan on the real arm.

A scan is an ordinary `tatbot ros draw` of the site's saved scan plan (config/scans) made into a probe program
(tatbot_ultrasound.aimed): press, one look round to find the best angle, short taps there. So the drawing stack's own
gates, depth bound, collision guard and touch guard hold for it, and its state is read from the run's log like a
drawing's. A run is known as a scan by its program, which `write_program` puts in the station's `scans` folder, so a
restarted daemon still knows the run under way.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tatbot_mcp.backend import (
    BOX_STOPPED,
    DEFAULT_SCAN_SITE,
    LIFTED,
    PALETTE_UNREAD,
    STACK_DOWN,
    ScanPlan,
    held_words,
    log_words,
    probe_words,
    run_busy,
    scan_refusal,
    scan_site_id,
)
from tatbot_mcp.backends.cmd import last_json_object, tail
from tatbot_mcp.backends.spot_keeper import NOT_LEARNED
from tatbot_mcp.models import (
    LiveState,
    StopOrLandResult,
    TaskSnapshot,
    UltrasoundScanAction,
    UltrasoundScanResult,
)
from tatbot_mcp.scan_sites import catalogue, hold_still, is_limb, scan_plans, site_words, starting_words

if TYPE_CHECKING:
    from tatbot_mcp.backends.real import RealBackend

    _Host = RealBackend
else:
    _Host = object

SCANS_DIR = "scans"
PROBE_TOOL = re.compile(r"eagleview-dual-(convex|linear)")
STAMP = re.compile(r"\d{8}T\d{6}Z")
CHECK_FRESH_S = 15.0        # approval given within this of the checks: they are not made again
# What keeps the arm from moving at all. The page's own readiness is not here: a scan asks the overhead for the limb.
CAMERA_MOVED = "The overhead camera has moved since it was calibrated. Ask me to calibrate the overhead camera, then start the scan again."
BOX_FIRST = "The red button on the arm's control box was pressed: twist it out if it is still in."
NO_BLOCK = ("overhead camera does not see the constellation", "another run is active", "a scan is active")
BY_STICKERS = " I could not tell which way the body lies there, so the pictures are turned to the stickers."
WAKE_S = 45.0               # after the arm's software starts: until the arm answers and the probe's pictures come
SOFTWARE_OFF = "The arm's software is off, so I have not started the scan. Start it again in a minute."
READ_STICKERS_S = 5         # watching a part's stickers that nothing watched for before: about 15 pictures
OVER_SKIN = " The arm is still over the skin. Keep clear of it and ask the operator to land it."
# What keeps a landing besides skin under the tool, by the session's words (native arm.cpp, touch.cpp), and what to say:
# the arm stands where that caught it, not known to be over skin. The button refuses while it is in, or latches the move.
_KEPT = ((re.compile(r"\bthe e-stop is pressed|\blatched(?: on the way down)?: estop|\bthe latch \(estop"),
          " The arm has not landed, because the emergency stop is pressed: release it, then press LAND."),
         (re.compile(r"\bthe tool may be in (?:a|the) cap\b"),
          " The arm has not landed, because its tool may be in an ink cap: ask the operator to take it out."))
Status = Literal["idle", "started", "running", "completed", "stopped", "refused", "failed"]


def landing_kept(not_landed: str | None) -> str | None:
    """What to say of a landing that something other than skin under the tool kept, or None."""
    return next((words for pattern, words in _KEPT if pattern.search(not_landed or "")), None)


def over_skin(not_landed: str | None) -> str | None:
    """Why the arm holds over the skin, in plain words, from the session's reason for not landing
    (``"xarm: not landing: ..."``); None when it landed, or when `landing_kept` says what kept it."""
    if not not_landed or landing_kept(not_landed):
        return None
    why = re.sub(r"^(?:\w+: )?not land(?:ed|ing): |\. The arm holds there.*$", "", not_landed.strip(), flags=re.DOTALL)
    # "the needle is held (latched: guard_snag): free it, then `tatbot ros decide land`": the screen's LAND does that
    why = re.sub(r" \(latched: \w+\)", "", why).replace("`tatbot ros decide land`", "press LAND")
    why_all = why
    if "`" in why:   # the rest is the operator's command ("...: `tatbot ros up` starts the stack again"): what held it comes first
        before = why[:why.index("`")]
        cut = max(before.rfind(mark) for mark in ":.;")
        why = (before[:cut] if cut > 0 else before).strip()
        if not why:   # it opens with the command: drop the command, keep the words around it
            why = re.sub(r"`[^`]*`", "", why_all).strip(" :.;") or "the arm did not say why"
    return log_words(why)


def not_landed_words(not_landed: str | None) -> str:
    """What to say after a run's end of an arm that did not land, or nothing."""
    if not not_landed:
        return ""
    return landing_kept(not_landed) or OVER_SKIN


def bone_seen(site: str | None, seen: bool | None) -> bool | None:
    """Whether the probe's picture shows a bone line, of a part that has one: the practice block stands for no part of a
    body, and a bright line in its picture is no bone."""
    row = catalogue().get((site or "").partition(":")[0], {})
    return None if row.get("practice") and not row.get("of") else seen


def is_scan_program(program: str | None) -> bool:
    path = Path(program or "")
    return path.parent.name == SCANS_DIR and path.name.startswith("scan-")


def write_program(repo: Path, folder: Path, *, site: str, tool_id: str, limb_deg: float, practice: bool = False,
                  spot: dict[str, Any] | None = None) -> Path:
    """The site's scan plan as a program for the way this part lies, written where `is_scan_program` knows it.
    ImportError in a copy without the ultrasound software."""
    head = PROBE_TOOL.fullmatch(tool_id)
    if head is None:
        raise ValueError(f"there are no scan settings for {tool_id}")
    saved = scan_plans(repo)
    from tatbot_ultrasound import aimed  # type: ignore[import-not-found]

    plan = saved.for_site(repo, site)
    if plan is None:
        raise ValueError(f"there is no scan plan for the {site_words(site)}")
    made = aimed.program(repo, plan, along_deg=limb_deg, head=head.group(1), side=site.partition(":")[2],
                         substrate="silicon_skin" if practice else "human_skin", site=site, spot=spot)
    slug = re.sub(r"[^a-z0-9]+", "-", site.lower()).strip("-")
    path = folder / SCANS_DIR / f"scan-{slug}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    return path.absolute()


def scan_task(base: TaskSnapshot, data: dict[str, Any], site: str) -> TaskSnapshot:
    """A scan's state from its run's progress record (`base` is that record read as a drawing's)."""
    ended = str(data.get("ended") or "").strip()
    refused = base.status == "failed" and not base.ops_done   # no pass done: the probe took no picture
    task = base.model_copy(update={"verb": "ultrasound_scan", "design": site, "refused": refused})
    task.step = _running_words(task, ended, str(data.get("held") or "")) if run_busy(task) else ended_words(task)
    return task


def _running_words(task: TaskSnapshot, ended: str, held: str) -> str:
    if task.status == "held":
        words = held_words(held, "Tap Stop scan and the arm lifts off and moves away")
        return f"The scan is waiting: {words.replace('the drawing', 'the scan')}."
    if ended:   # the run is over and its command still lands the arm
        said = {"complete": "The pictures are taken.", "cancelled": "Stopping the scan."}
        return f"{said.get(ended, 'The scan has stopped.')} The arm is lifting off and moving away."
    if task.ops_total is None:
        return starting_words(task.design)
    if task.ops_total - task.ops_done > 1:
        return "Finding the skin and the best angle." + hold_still(task.design)
    return "Taking the pictures." + hold_still(task.design)


def ended_words(task: TaskSnapshot) -> str:
    """How a scan ended, in plain words: finished, stopped, refused or faulted."""
    if task.status == "completed":
        words = f"The scan of the {site_words(task.design)} is finished. Its pictures will be under History in a few minutes."
    elif task.status == "cancelled":
        words = f"Stopped the scan of the {site_words(task.design)}." + ("" if task.not_landed_reason else LIFTED)
    elif task.refused:
        words = f"The robot did not do the scan: {_short(task.error)}."
    else:
        words = f"The scan stopped: {_short(task.error)}."
    return words + not_landed_words(task.not_landed_reason)


def _short(why: str | None) -> str:
    return " ".join((why or "no reason was given").split())[:240].rstrip(". ")


def _started(task: TaskSnapshot) -> str:
    """When a run or a program about to run started, as its sortable stamp."""
    stamp = STAMP.search(task.task_id or "")
    return stamp.group(0) if stamp else ""


class RealScan(_Host):
    """`RealBackend`'s ultrasound_scan."""

    def ultrasound_scan(
        self,
        action: UltrasoundScanAction = "status",
        site_id: str | None = None,
    ) -> UltrasoundScanResult:
        """`start` here asks nobody: the MCP server gets the approval first (tatbot_mcp.scan_desk)."""
        if action == "stop":
            return self._scan_stop()
        if action == "status":
            return self._scan_status()
        early, _summary, plan = self.prepare_scan(site_id)
        return early if early is not None or plan is None else self.execute_scan(plan)

    # ---- the run's state ----

    def _note_scan(self, base: TaskSnapshot, data: dict[str, Any]) -> bool:
        """Take the newest draw run into `active_scan`; whether it is a scan."""
        mine, scan = self.active_scan, is_scan_program(base.program)
        if mine is not None and _started(base) < _started(mine):
            return scan   # the run before the one now starting
        if scan:
            self._set_scan(scan_task(base, data, self._scan_site(base.program)))
        elif mine is not None and run_busy(mine):
            why = "another run has started since, and how the scan ended was not read"
            lost = mine.model_copy(update={"status": "failed", "error": why})
            self._set_scan(lost.model_copy(update={"step": ended_words(lost)}))
        return scan

    def _scan_site(self, program: str | None) -> str:
        try:
            return str(json.loads(Path(program or "").read_text(encoding="utf-8"))["placement"]["site"])
        except (OSError, ValueError, KeyError, TypeError):
            return DEFAULT_SCAN_SITE

    def _set_scan(self, task: TaskSnapshot) -> None:
        """Keep the scan's state, and tell the chat once when it is held or ends."""
        before, self.active_scan = self.active_scan, task
        if before is None or not run_busy(before) or before.status == task.status != "held" or before.step == task.step:
            return
        self._refresh_ros_status_soon()   # what held or ended it may be the emergency stop: the header says so at once
        kinds = {"held": "task_held", "completed": "task_finished", "cancelled": "task_cancelled", "failed": "task_failed"}
        if task.status in kinds:
            self._push_event(kinds[task.status], task.step or "", task.task_id)  # type: ignore[arg-type]

    # ---- start ----

    def prepare_scan(self, site_id: str | None) -> tuple[UltrasoundScanResult | None, str, ScanPlan | None]:
        """Everything a scan needs, read at once; a refusal, or what to approve and the plan to run. Moves nothing. With
        the arm's software off its emergency stop and the probe's pictures cannot be read: the plan starts it first."""
        site = scan_site_id(site_id, self._place())
        with ThreadPoolExecutor(3) as pool:
            reading = pool.submit(self.live_state, force_ros=True)
            probe = pool.submit(self._probe_reading)
            limb = pool.submit(self._limb_direction, site)
            state, (link, contact, source), (limb_deg, unseen, note) = reading.result(), probe.result(), limb.result()
        refused = self._scan_blocked(state, link, contact, source)
        off = not state.arm.stack_up
        if refused is None and unseen:
            refused = _refused(unseen, 3)
        spot, there, why = self._scan_spot(site, state.fitted_tool) if refused is None else (None, "", "")
        if why:
            refused = _refused(why, 3)
        if refused is not None:
            refused.site_id = site
            return refused, "", None
        where, first = f"an ultrasound scan of the {site_words(site)}" + (f", {there}" if there else ""), ""
        if off:
            first = "the arm's software is off, so it starts first, about a minute; then "
        summary = f"{where}: {first}the arm presses the probe on the skin, about 2 min"
        return None, summary, ScanPlan(site=site, fitted_tool=state.fitted_tool, limb_deg=limb_deg, note=note,
                                       software_off=off, spot=spot)

    def _scan_spot(self, site: str, tool: str | None) -> tuple[dict[str, Any] | None, str, str]:
        """The spot chosen on the limb the screen shows, for a scan of that limb: as its program states it, in words, and
        why it cannot be used. With none chosen a scan goes in the middle, whatever is known of the limb."""
        from tatbot_mcp.ui.places import stands_for

        if self._chosen_spot() is None or not stands_for(self._place() or self._active_site_id(), site):
            return None, "", ""
        shape = self._scan_shape(site, tool or "")
        if shape is None:
            return None, "", ""
        spot, words, why = self._spot_for(shape)
        if why:   # a probe that covers the limb's whole clear skin has the middle alone
            return None, "in the middle, the one place the probe fits", ""
        if spot is not None and self._limb_shapes.get(site) is False:
            return None, "", NOT_LEARNED
        return spot, words, ""

    def _scan_blocked(
        self, state: LiveState, link: str | None, contact: float | None, source: str | None,
    ) -> UltrasoundScanResult | None:
        if not state.reachable:
            return _refused("I cannot reach the robot, so I will not start a scan.", 5)
        # The arm brings the probe down itself, so a probe still in the air is no reason to refuse.
        refused = scan_refusal(
            action="start", fitted_tool=state.fitted_tool, fitted_kind=state.fitted_tool_kind,
            link=link or ("not joined" if state.probe_wifi == "away" else None),
            contact=contact, phantom=source in ("sim", "phantom", "mock"), must_touch=False,
            software_off=not state.arm.stack_up,
        )
        if refused is not None:
            if BOX_STOPPED in state.arm.blockers:   # else they put the probe right, ask again, and only then hear of it
                refused.message = refused.narration = f"{BOX_FIRST} {refused.message}"
            return refused
        if run_busy(self.active_scan):
            return _refused("A scan is already running.", 6)
        if run_busy(state.active_draw):
            return _refused("A drawing is running; stop it before a scan.", 6)
        if run_busy(state.active_calibrate):
            return _refused("A calibration is running; a scan cannot start.", 6)
        # The scan starts software that is down itself, and that start finds out whether the red button is still in.
        starts = () if state.arm.stack_up else (STACK_DOWN, BOX_STOPPED, PALETTE_UNREAD)
        blockers = [why for why in state.arm.blockers if why not in (*NO_BLOCK, *starts)]
        if blockers:
            return _refused(f"The robot is not ready to scan: {'; '.join(blockers)}.", 3 if state.arm.stack_up else 5)
        return _refused(CAMERA_MOVED, 3) if state.arm.overhead_moved else None   # the run would wait for it and never go on

    def wake_for_scan(self) -> UltrasoundScanResult | None:
        """Start the arm's software for an approved scan, as a calibration does, and wait until the arm answers and the
        probe's pictures come; or why it did not start. What is still missing after that, the scan's own checks say."""
        with self._wake_lock:   # a stopped start may still be bringing it up
            if not self.live_state(force_ros=True).arm.stack_up:
                failed = self._start_software(then="Once it is out, start the scan again.")
                if failed is not None:
                    return _refused(failed.message, failed.exit_code or 5)
            until = time.monotonic() + WAKE_S
            while time.monotonic() < until:
                if self.live_state(force_ros=True).arm.stack_up and self._probe_reading()[0] == "streaming":
                    break
                time.sleep(self.cancel_poll_s)
        return None

    def _scans_on(self, site: str) -> str:
        """A person or a practice part: "the right calf" too is the silicone one while the screen shows that."""
        from tatbot_mcp.ui.places import stands_for, works_on

        place = self._place()
        return works_on(place if stands_for(place, site) else site)

    def _constellation_report(self, action: str, site: str, *more: str) -> dict[str, Any] | None:
        res = self._run([self._tatbot(), "ros", "constellation", action, "--site", site, *more, "--json"], 60.0)
        return last_json_object(res.stdout) if res.code == 0 else None

    def _stickers(self, site: str) -> tuple[dict[str, Any] | None, str]:
        """What the overhead knows of this part's stickers, or why not. The robot watches for one part, the screen's;
        the stickers now under the camera are read again for any other, whatever part they were kept as."""
        where = site_words(site)
        report = self._constellation_report("status", site)
        if report is None:
            return None, f"The overhead camera did not answer, so I cannot tell where the {where} is."
        watch, kept = report.get("watch") or {}, (report.get("sites") or {}).get(site)
        self._limb_shapes[site] = bool(kept and kept.get("measured_utc"))
        if watch.get("site") == site and watch.get("running"):
            return kept, "" if kept else (f"The robot has not learned the stickers on the {where} yet. Keep them all in the "
                                          "overhead camera's view.")
        if self._constellation_report("enroll", site, "--seconds", str(READ_STICKERS_S)) is not None:
            self._constellation_report("measure", site, "--seconds", "3")   # its curve, where it can be read: no matter if not
            kept = ((self._constellation_report("status", site) or {}).get("sites") or {}).get(site)
            self._limb_shapes[site] = bool(kept and kept.get("measured_utc"))
        if kept is not None:
            return kept, ""
        if is_limb(site, self.repo_root) and report.get("in_view"):
            return None, f"The overhead camera needs to see a sticker at each end of the {where}. Turn or move it into view."
        return None, f"The overhead camera sees no stickers on the {where}. Put them where it can see them."

    def _limb_direction(self, site: str) -> tuple[float, str, str]:
        """Which way the part lies on the page there, in degrees, from the overhead's view of its stickers; or why not;
        and what to tell the person of it."""
        where, region = site_words(site), site.partition(":")[0]
        kept, unseen = self._stickers(site)
        if kept is None:
            return 0.0, unseen, ""
        if "stickers_deg" not in kept:
            return 0.0, f"The arm computer runs older software than this screen, and cannot tell which way the {where} lies.", ""
        practice = self._scans_on(site) == "practice"
        tracked = None if practice else kept.get("tracked_deg")   # it follows whoever stands behind a silicone head
        ends, limb = kept.get("limb_deg"), is_limb(site, self.repo_root)
        for told, note in ((ends if limb or practice else None, ""), (tracked, ""), (ends, BY_STICKERS)):
            if told is not None:
                return float(told), "", note
        if not practice and region == "neck":
            return 0.0, (f"The robot sees the {where}, but cannot tell yet which way the body lies there. Let the "
                         "overhead camera see the head and the shoulders."), ""
        if not practice and limb:
            return 0.0, f"The overhead camera needs to see a sticker at each end of the {where}. Turn or move it into view.", ""
        if kept["stickers_deg"] is None:
            return 0.0, f"The overhead camera sees none of the stickers on the {where}. Put them where it can see them.", ""
        return float(kept["stickers_deg"]), "", "" if practice else BY_STICKERS

    def _changed_since(self, plan: ScanPlan) -> UltrasoundScanResult | None:
        """Why an approved scan may no longer start: after a while the arm, the tool or the limb may have changed."""
        if time.monotonic() - plan.checked_at > CHECK_FRESH_S:
            early, _summary, fresh = self.prepare_scan(plan.site)
            if early is not None or fresh is None:
                return early or _refused("The scan was not prepared.", 3)
            if fresh.fitted_tool != plan.fitted_tool:
                return _refused("The fitted tool changed while the scan waited. Ask for it again.", 3)
            if fresh.spot != plan.spot:
                return _refused("The spot changed while the scan waited. Ask for it again.", 3)
            plan.limb_deg, plan.note, plan.software_off = fresh.limb_deg, fresh.note, fresh.software_off
        return _refused(SOFTWARE_OFF, 5) if plan.software_off else None

    def execute_scan(self, plan: ScanPlan) -> UltrasoundScanResult:
        """Start the approved scan: `tatbot ros draw <program> --detach`, as a drawing starts."""
        if (refused := self._changed_since(plan)) is not None:
            return refused
        try:
            program = write_program(self.repo_root, self._station_root(), site=plan.site,
                                    tool_id=plan.fitted_tool or "", limb_deg=plan.limb_deg,
                                    practice=self._scans_on(plan.site) == "practice", spot=plan.spot)
        except ImportError:
            return _refused("The ultrasound software is not installed here.", 5)
        except (OSError, ValueError) as why:
            return _refused(f"The scan could not be prepared: {_short(str(why))}.", 3)
        if plan.stopped.is_set():
            return _refused("Stopped the scan before it started.", 0)
        self._scan_plan = plan
        self.active_scan = TaskSnapshot(
            task_id=program.stem, verb="ultrasound_scan", status="running", design=plan.site, program=str(program),
            step=starting_words(plan.site),
        )
        try:
            # No depth hold: the probe finds the skin by its own guarded touch. No wrist-camera views after it.
            res = self._run([self._tatbot(), "ros", "draw", str(program), "--detach", "--works-on",
                             self._scans_on(plan.site),
                             "--site", plan.site, "--no-inspect"], 150.0)
        finally:
            self._scan_plan = None
        self._invalidate_ros_cache()
        self._run_progress("draw")
        if res.code != 0:
            self._scan_not_started(str(program), res.combined)
            return self._scan_result("start", self.active_scan, exit_code=res.code)
        self._land_refused_reason = None
        if plan.stopped.is_set():
            return self._scan_stop()
        result = self._scan_result("start", self.active_scan)
        if result.status == "running":
            result.status = "started"
            result.message = result.narration = result.message + plan.note
            self._push_event("task_started", f"Started the scan of the {site_words(plan.site)}.", self.active_scan.task_id)
        return result

    def _scan_not_started(self, program: str, said: str) -> None:
        """The CLI ended without a scan: unless its run's log already says how, its own last words do."""
        task = self.active_scan
        if task is None or task.program != program or not run_busy(task):
            return
        lines = [line.split(": ", 1)[1] for line in said.splitlines() if line.startswith("tatbot ros draw: ")]
        why = log_words(re.sub(r"^goal refused: ", "", lines[-1])) if lines else tail(said, 2)
        failed = task.model_copy(update={"status": "failed", "refused": True, "error": why})
        self._set_scan(failed.model_copy(update={"step": ended_words(failed)}))

    # ---- status and stop ----

    def _scan_status(self) -> UltrasoundScanResult:
        self._run_progress("draw")
        return self._scan_result("status", self._this_visitors(self.active_scan))

    def _scan_stop(self) -> UltrasoundScanResult:
        """Cancel the run and wait for the arm to have lifted off and landed. One still starting has no goal to cancel
        yet, and `ros cancel` says so: it is asked again until it has reached the run."""
        if (plan := self._scan_plan) is not None:
            plan.stopped.set()
        self._run_progress("draw")
        if not run_busy(self.active_scan):
            return self._scan_result("stop", None)
        reached, failures = False, 0
        for _ in range(max(1, self.cancel_wait_polls)):
            if not reached:
                res = self._run([self._tatbot(), "ros", "cancel"], 60.0)
                reached = res.code == 0 and bool((last_json_object(res.stdout) or {}).get("canceling"))
                failures += res.code != 0
            self._run_progress("draw")
            if not run_busy(self.active_scan) or failures >= 3:
                break
            time.sleep(self.cancel_poll_s)
        self._invalidate_ros_cache()
        task = self.active_scan
        if run_busy(task) and not reached:
            words = "The stop did not reach the arm. Press the emergency stop."
            return self._scan_result("stop", task).model_copy(
                update={"ok": False, "status": "failed", "message": words, "narration": words, "exit_code": 5})
        if task is not None and (held := over_skin(task.not_landed_reason)):
            self._land_refused_reason = held
        return self._scan_result("stop", task)

    def _stop_scan_or_land(self) -> StopOrLandResult:
        """The red STOP while a scan runs."""
        res = self._scan_stop()
        held = over_skin(res.task.not_landed_reason) if res.task else None
        return StopOrLandResult(
            ok=res.ok, status="failed" if not res.ok else ("held_over_skin" if held else "cancelled"),
            task=res.task, held_over_skin_reason=held, message=res.message, exit_code=res.exit_code,
        )

    def _scan_result(
        self, action: UltrasoundScanAction, task: TaskSnapshot | None, *, exit_code: int = 0,
    ) -> UltrasoundScanResult:
        link, contact, source = self._probe_reading()
        status: Status = "idle"
        words, progress = "No scan is running.", None
        if task is None and action == "status":   # what somebody who asks about the probe wants to know
            state = self.live_state()
            if state.fitted_tool_kind == "ultrasound_probe":
                words += " " + probe_words(link, state.probe_wifi, stack_up=state.arm.stack_up)
        if task is not None:
            ended: dict[str, Status] = {"completed": "completed", "cancelled": "stopped",
                                        "failed": "refused" if task.refused else "failed"}
            status, words = ended.get(task.status, "running"), task.step or words
            progress = round(task.ops_done / task.ops_total, 3) if task.ops_total else 0.0
        ok = status not in ("refused", "failed")
        return UltrasoundScanResult(
            ok=ok, action=action, status=status, site_id=task.design if task else None, narration=words, message=words,
            fitted_tool=self._fitted_tool_id(), link=link, contact=contact,
            bone_visible=bone_seen(task.design if task else None, self.probe_bone_visible),
            source=source, progress=progress, task=task.model_copy() if task else None,
            exit_code=0 if ok else exit_code or (3 if status == "refused" else 1),
        )


def _refused(words: str, code: int) -> UltrasoundScanResult:
    return UltrasoundScanResult(ok=False, action="start", status="refused", message=words, narration=words, exit_code=code)
