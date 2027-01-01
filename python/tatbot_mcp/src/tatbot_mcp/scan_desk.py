"""One scan at a time from ask to arm: its checks, the operator's approval, its start, and a stop that reaches each.

The kiosk's button and the agent's tool share it, so either can stop what the other began. The button's page gives up on
a request after some seconds, and an approval or a start takes longer: it gets an answer in time, then asks for status.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Any

from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backend import RobotBackend, ScanPlan
from tatbot_mcp.models import StopOrLandResult, UltrasoundScanResult
from tatbot_mcp.scan_sites import listed, planned_sites, site_words, starting_words

ANSWER_S = 8.0   # the kiosk's page waits 15 s for an answer
CHECKING = "Checking the robot before the scan."
ASKING = "Waiting for an OK to start the scan."
WAKING = "Starting the arm's software first. It takes about a minute, and then the scan starts."


@dataclass
class ScanDesk:
    backend: RobotBackend
    gate: ApprovalGate
    _start: asyncio.Task[UltrasoundScanResult] | None = field(default=None, init=False)
    _steps: asyncio.Task[UltrasoundScanResult] | None = field(default=None, init=False)
    _stopping: asyncio.Task[UltrasoundScanResult] | None = field(default=None, init=False)
    _plan: ScanPlan | None = field(default=None, init=False)   # set once its start can no longer be called off here
    _words: str = field(default="", init=False)
    _untold: bool = field(default=False, init=False)           # a start's refusal that nobody was given yet
    _withdrawn: bool = field(default=False, init=False)

    @property
    def sites(self) -> tuple[str, ...]:
        """The sites a scan may name: those with a saved scan plan. The isolated evaluation backend has its own one."""
        return getattr(self.backend, "scan_sites", None) or planned_sites()

    @property
    def starting(self) -> bool:
        return self._start is not None and not self._start.done()

    async def start(self, site_id: str | None, *, ctx: Any | None = None, by_button: bool = False) -> UltrasoundScanResult:
        if by_button and site_id is not None and site_id not in self.sites:
            return self._no_plan(site_id)
        if not by_button and site_id not in self.sites:
            return _said("start", "refused", f"Say which part to scan: {listed(self.sites)}. "
                         "Of a person's arm, leg or anything they have two of, say left or right too.", ok=False, code=2)
        if self.starting:
            return _said("start", "refused", "A scan is already starting.", ok=False, code=6)
        self._plan, self._withdrawn, self._untold, self._words = None, False, False, CHECKING
        self._start = asyncio.create_task(self._run(site_id, ctx, by_button))
        if not by_button:
            return await self._start
        await asyncio.wait({self._start}, timeout=ANSWER_S)
        if self._start.done():
            return self._start.result()
        self._untold = True
        return _said("start", "started", self._words)

    async def _run(self, site_id: str | None, ctx: Any | None, by_button: bool) -> UltrasoundScanResult:
        self._steps = asyncio.create_task(self._approved_start(site_id, ctx, by_button))
        try:
            return await self._steps
        except asyncio.CancelledError:
            if self._withdrawn:
                return _said("start", "stopped", "Stopped the scan before it started.")
            raise
        except Exception as why:
            return _said("start", "failed", f"The scan could not start: {why}", ok=False, code=1)

    async def _approved_start(self, site_id: str | None, ctx: Any | None, by_button: bool) -> UltrasoundScanResult:
        early, summary, plan = await asyncio.to_thread(self.backend.prepare_scan, site_id)
        if early is not None or plan is None:
            return early or _said("start", "refused", "The scan was not prepared.", ok=False, code=3)
        if plan.site not in self.sites:   # the button on the screen's own site
            return self._no_plan(plan.site)
        # A tap on a kiosk that moves no arm is its own approval. The real arm asks as it does for a drawing.
        if not by_button or self.backend.kind == "real":
            self._words = ASKING
            decision = await self.gate.request("ultrasound_scan", summary, ctx)
            if not decision.approved:
                return _said("start", "refused", decision.reason or "The scan was not approved.", ok=False, code=3)
        if plan.software_off:   # until it runs nobody can read the probe, the emergency stop or the arm
            self._words = WAKING
            if (refused := await asyncio.to_thread(self.backend.wake_for_scan)) is not None:
                return refused
            plan.checked_at = float("-inf")   # so the start reads everything again
        self._plan, self._words = plan, starting_words(plan.site)
        return await asyncio.to_thread(self.backend.execute_scan, plan)

    def _no_plan(self, site: str) -> UltrasoundScanResult:
        """The button, on a site the screen shows and nothing can scan."""
        return _said("start", "refused", f"There is no scan for the {site_words(site)} yet. "
                     "Tap its name at the top of the screen and choose another place.", ok=False, code=2)

    async def status(self) -> UltrasoundScanResult:
        if self.starting and self._plan is None:
            return _said("status", "running", self._words)
        if self._untold and self._start is not None and self._start.done():
            self._untold = False
            if not (told := self._start.result()).ok:
                return told
        now = await asyncio.to_thread(self.backend.ultrasound_scan, action="status")
        # Until the robot has the run, the last one's end, or none at all, is not this one's.
        return _said("status", "running", self._words) if self.starting and now.status != "running" else now

    async def stop(self, *, by_button: bool = False) -> UltrasoundScanResult:
        if self.starting and self._plan is None:
            self._withdrawn, self._untold = True, False
            if self._steps is not None:
                self._steps.cancel()
            return _said("stop", "stopped", "Stopped the scan before it started.")
        if self.starting and self._plan is not None:
            self._plan.stopped.set()
        call: Coroutine[Any, Any, UltrasoundScanResult] = asyncio.to_thread(self.backend.ultrasound_scan, action="stop")
        self._stopping = asyncio.create_task(call)
        if by_button:
            await asyncio.wait({self._stopping}, timeout=ANSWER_S)
            if not self._stopping.done():
                return _said("stop", "running", "Stopping the scan. The arm is lifting off and moving away.")
        return await self._stopping

    async def stop_start(self) -> StopOrLandResult:
        """The red STOP while a scan is still starting."""
        res = await self.stop()
        return StopOrLandResult(ok=res.ok, status="cancelled" if res.ok else "failed", task=res.task,
                                message=res.message, exit_code=res.exit_code)


def _said(action: str, status: str, words: str, *, ok: bool = True, code: int = 0) -> UltrasoundScanResult:
    return UltrasoundScanResult(ok=ok, action=action, status=status, message=words, narration=words, exit_code=code)  # type: ignore[arg-type]
