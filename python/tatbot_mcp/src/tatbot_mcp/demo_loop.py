"""The passive demo: the kiosk keeps showing what the robot does while nobody stands at it.

An operator starts it from the kiosk, with the e-stop in reach; nothing starts it on its own, and it is gone when the
kiosk restarts. It works only on practice parts. A visitor who speaks, types or taps, the red STOP, the e-stop or any
fault pauses it at once: the demo's own scan or drawing is stopped, and the visitor has the kiosk. The operator resumes
it, which sets up afresh from the robot's state now, or ends it. Each arm cycle asks for the operator's OK exactly as a
visitor's request does: the demo weakens no approval and no interlock.

    idle --start--> running --pause (visitor, stop, e-stop, fault)--> paused --resume--> running
                       \\______________________ stop ______________________/--> idle
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from urllib.parse import quote

from tatbot_mcp.backend import LIVE_DEMO_MIN

State = Literal["idle", "running", "paused"]
Reason = Literal["visitor", "stop", "fault", "operator"]

PROMPT = "Say hello, or tap the screen, to talk to me."
TICK_S = 2.0            # how often a running cycle reads the robot's state
START_WAIT_S = 330.0    # a scan or drawing that has not begun by then did not start (an OK waits up to 300 s)
CYCLE_CAP_S = 20 * 60.0
QUIET_S = 120.0         # the showcase, which moves nothing, comes back after a visitor has been quiet this long
REHEARSE_DESIGNS = 3   # the drawing in the air takes turns among this many of the shortest demo designs
_DOING: dict[str, str] = {"visitor": "Your turn. The demo waits.", "stop": "Stopped.", "fault": "The demo stopped.",
                          "operator": "The demo is paused."}
STOP_UNSURE = "The demo could not confirm that the arm stopped. Use the e-stop if it keeps moving."


@dataclass(frozen=True)
class Slide:
    place: str | None
    words: str
    picture: str | None = None


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    summary: str
    moves_arm: bool
    places: tuple[str, ...]
    rest_s: float


PRESETS: dict[str, Preset] = {p.id: p for p in (
    Preset("scan", "Ultrasound sweep", "The probe sweeps the silicone arm, rests, and sweeps again. "
           "Each sweep asks for your OK.", True, ("silicone-arm",), 25.0),
    Preset("rehearse", "Drawing in the air", "The fitted pen or marker traces a demo design just above the silicone "
           "arm, then the silicone head, without touching. Each pass asks for your OK.", True,
           ("silicone-arm", "silicone-head"), 25.0),
    Preset("showcase", "Picture showcase", "The screen shows the practice parts and the designs, one after another. "
           "The arm does not move.", False, ("silicone-arm", "silicone-head", "block"), 12.0),
)}

PLACE_WORDS = {"silicone-arm": "silicone arm", "silicone-head": "silicone head", "block": "practice block"}
SHOWCASE_SLIDES = (
    Slide("silicone-arm", "I draw with a felt marker. This is my silicone practice arm."),
    Slide("silicone-arm", "I can look under the skin with an ultrasound probe."),
    Slide("silicone-head", "I can draw on a head, too."),
    Slide("block", "I practise new designs on this block."),
)


class DemoRobot(Protocol):
    """What the demo asks of the robot: the kiosk's own buttons and tools, gates included."""

    async def live(self) -> dict[str, Any]: ...
    async def busy(self) -> bool: ...   # a visitor's drawing, scan, calibration or an OK waiting
    async def scan(self, action: str, site: str | None = None) -> dict[str, Any]: ...
    async def choose_design(self, place: str, turn: int) -> dict[str, Any]: ...
    async def rehearse(self, design: str) -> dict[str, Any]: ...
    async def stop_draw(self) -> dict[str, Any]: ...
    async def turn_down_approvals(self) -> None: ...
    def place(self) -> str | None: ...
    def show(self, place: str) -> None: ...
    def pictures(self) -> list[str]: ...


class DemoHaltError(Exception):
    """A cycle met something that stops the demo: its words are said on the screen."""


def _runs(live: dict[str, Any], key: str) -> bool:
    return (live.get(key) or {}).get("status") in ("running", "held")


def blocker(live: dict[str, Any] | None, *, moves_arm: bool) -> str | None:
    """What keeps the demo from going on, in plain words; None when nothing does. Only the arm's own stops count:
    ``live["faults"]`` also names a stack that is down (a scan or drawing starts it), stickers out of view (the arm
    hides them as it moves) and an earlier visitor's failed run, none of which stops the demo."""
    if not isinstance(live, dict):
        return "The kiosk cannot read the robot's state."
    arm = live.get("arm") or {}
    if arm.get("estop_ok") is False or arm.get("latched") is True or arm.get("control_box_stop") is True:
        return "The emergency stop is pressed, or the arm has stopped itself. Release it, then tap Resume."
    if arm.get("controller_error") is True:
        return "The arm's controller reports an error."
    if arm.get("held_over_skin_reason"):
        return f"The arm is held over the skin: {arm['held_over_skin_reason']}"
    if moves_arm and live.get("reachable") is False:
        return "The arm's computer does not answer."
    if moves_arm and live.get("rig_asleep"):
        return "The robot is asleep. Wake it, then tap Resume."
    return None


def _words(result: dict[str, Any], fallback: str) -> str:
    for key in ("narration", "spoken", "message", "error"):
        if isinstance(text := result.get(key), str) and text.strip():
            return text.strip()
    return fallback


@dataclass
class PassiveDemo:
    robot: DemoRobot
    tick_s: float = TICK_S
    quiet_s: float = QUIET_S
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep
    state: State = "idle"
    preset: Preset | None = None
    reason: Reason | None = None
    doing: str = ""
    message: str = ""
    picture: str | None = None
    cycle: int = 0
    _task: asyncio.Task[None] | None = field(default=None, init=False)
    _work: str | None = field(default=None, init=False)   # "scan" or "draw": the demo's own, which a pause stops
    _before: str | None = field(default=None, init=False)   # the kiosk's place before the demo, for its end
    _heard_at: float = field(default=0.0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state, "reason": self.reason, "doing": self.doing, "message": self.message,
            "picture": self.picture, "cycle": self.cycle, "prompt": PROMPT,
            "preset": None if self.preset is None else self.preset.id,
            "presets": [{"id": p.id, "title": p.title, "summary": p.summary, "moves_arm": p.moves_arm}
                        for p in PRESETS.values()],
        }

    async def start(self, preset_id: str) -> dict[str, Any]:
        preset = PRESETS.get(preset_id)
        if preset is None:
            return {"ok": False, "error": f"No demo called {preset_id!r}: choose {', '.join(PRESETS)}."}
        async with self._lock:
            if self.state != "idle":
                await self._halt("operator")
            else:
                self._before = self.robot.place()
            self.preset, self.cycle = preset, 0
            self._go()
        return {"ok": True, **self.status()}

    async def resume(self) -> dict[str, Any]:
        async with self._lock:
            if self.state != "paused":
                return {"ok": False, "error": "The demo is not paused.", **self.status()}
            self._go()
        return {"ok": True, **self.status()}

    async def pause(self, reason: Reason = "operator", words: str = "") -> dict[str, Any]:
        """Pause now: the cycle is cancelled before anything is awaited, then the demo's own arm work is stopped."""
        if reason == "visitor":
            self._heard_at = self.clock()
        async with self._lock:
            if self.state != "running":
                if self.state == "paused" and self.reason == "visitor" and reason != "visitor":
                    # STOP or Pause over a visitor's pause: the showcase no longer comes back by itself.
                    self.reason, self.doing = reason, _DOING[reason]
                return {"ok": self.state == "paused", **self.status()}
            await self._halt(reason, words)
        return {"ok": True, **self.status()}

    async def heard(self) -> None:
        """A visitor spoke or typed: the demo yields to them. Through the lock even when it looks paused: a fault
        may be stopping the demo's arm work just now, and the visitor has the arm once that is done."""
        if self.state != "idle":
            await self.pause("visitor")

    def touched(self, at: float) -> None:
        """The screen was touched then (on ``clock``): a paused showcase waits for the visitor to go quiet."""
        self._heard_at = max(self._heard_at, at)

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if self.state == "running":
                await self._halt("operator")
            if self.state != "idle" and self._before:
                with contextlib.suppress(Exception):
                    self.robot.show(self._before)
            self.state, self.preset, self.reason, self.doing, self.message, self.picture = "idle", None, None, "", "", None
            self._before = None
        return {"ok": True, **self.status()}

    def _go(self) -> None:
        self.state, self.reason, self.message, self.doing, self.picture = "running", None, "", "Getting ready.", None
        self._task = asyncio.create_task(self._run(), name="passive-demo")

    async def _halt(self, reason: Reason, words: str = "") -> None:
        task, self._task = self._task, None
        self.state, self.reason, self.message, self.picture = "paused", reason, words, None
        self.doing = _DOING[reason]
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await self._stop_work(reason)

    async def _stop_work(self, reason: Reason) -> None:
        """Stop the demo's own scan or drawing. The red STOP has stopped both already (``stop_or_land``)."""
        work, self._work = self._work, None
        if reason == "stop" and work == "scan":
            return
        try:
            if work == "scan":
                await self.robot.scan("stop")
            elif work == "draw":
                # Stop first, then turn down its OK: a drawing being prepared, approved or sent is not in the arm's
                # state yet, and the stop tells the server not to send it, even one ALLOWed just now. The stop only
                # stops: with nothing running it asks nothing and lands nothing.
                if reason != "stop":
                    await self.robot.stop_draw()
                await self.robot.turn_down_approvals()
        except Exception:
            self.reason, self.message = "fault", STOP_UNSURE

    async def come_back(self) -> None:
        """The showcase moves nothing: once the visitor has gone quiet, and nothing of theirs runs or waits for an
        OK, it starts again by itself."""
        if not self._may_come_back():
            return
        async with self._lock:
            # Again after ``busy``: a touch while it was asked keeps the showcase paused.
            if self._may_come_back() and not await self.robot.busy() and self._may_come_back():
                self._go()

    def _may_come_back(self) -> bool:
        return (self.state == "paused" and self.reason == "visitor" and self.preset is not None
                and not self.preset.moves_arm and self.clock() - self._heard_at >= self.quiet_s)

    async def _run(self) -> None:
        assert self.preset is not None
        preset = self.preset
        try:
            while True:
                self.cycle += 1
                if preset.id == "scan":
                    await self._scan_cycle(preset)
                elif preset.id == "rehearse":
                    await self._rehearse_cycle(preset)
                else:
                    await self._showcase_cycle(preset)
        except asyncio.CancelledError:
            raise
        except DemoHaltError as why:
            await self._fault(str(why))
        except Exception as exc:
            await self._fault(f"The demo met an error: {exc}")

    async def _fault(self, words: str) -> None:
        """Under the lock, as every other change of state: a visitor, Resume or End waits until the arm work stopped.
        A pause, start or stop that holds the lock now cancels this task and stops the work itself."""
        async with self._lock:
            if self._task is asyncio.current_task():
                await self._halt("fault", words)

    async def _check(self, moves_arm: bool) -> dict[str, Any]:
        live = await self.robot.live()
        if (why := blocker(live, moves_arm=moves_arm)) is not None:
            raise DemoHaltError(why)
        return live

    async def _ready_arm(self, place: str) -> None:
        live = await self._check(True)
        if any(_runs(live, key) for key in ("active_draw", "active_scan", "active_calibrate")):
            raise DemoHaltError("The arm is busy with another job. Tap Resume once it is done.")
        self.robot.show(place)

    async def _rest(self, preset: Preset, seconds: float) -> None:
        end = self.clock() + seconds
        while (left := end - self.clock()) > 0:
            self.doing = "Resting before the next one." if preset.moves_arm else self.doing
            await self.sleep(min(self.tick_s, left))
            await self._check(preset.moves_arm)

    async def _scan_cycle(self, preset: Preset) -> None:
        place = preset.places[(self.cycle - 1) % len(preset.places)]
        self.doing = f"Getting ready to scan the {PLACE_WORDS[place]} with ultrasound."
        await self._ready_arm(place)
        self._work = "scan"
        said = await self.robot.scan("start", place)
        if not said.get("ok"):
            raise DemoHaltError(_words(said, "The scan did not start."))
        began, seen, words = self.clock(), False, _words(said, self.doing)
        while True:
            self.doing = words
            await self.sleep(self.tick_s)
            await self._check(True)
            said = await self.robot.scan("status")
            status, words = said.get("status"), _words(said, f"Scanning the {PLACE_WORDS[place]} with ultrasound.")
            if status in ("failed", "refused") or said.get("ok") is False:
                raise DemoHaltError(words)
            if status == "stopped":   # somebody stopped it: stop, and wait for the operator
                raise DemoHaltError("The scan was stopped, so the demo waits.")
            if status == "completed" or (status == "idle" and seen):
                break
            seen = seen or status == "running"
            waited = self.clock() - began
            if (not seen and waited > START_WAIT_S) or waited > CYCLE_CAP_S:
                raise DemoHaltError("The scan took too long, so the demo stopped it.")
        self._work = None
        await self._rest(preset, preset.rest_s)

    async def _rehearse_cycle(self, preset: Preset) -> None:
        place = preset.places[(self.cycle - 1) % len(preset.places)]
        words = f"Tracing a design in the air above the {PLACE_WORDS[place]}. The marker does not touch it."
        self.doing = f"Getting ready to draw in the air above the {PLACE_WORDS[place]}."
        await self._ready_arm(place)
        chose = await self.robot.choose_design(place, self.cycle)
        if not chose.get("ok") or not chose.get("design"):
            raise DemoHaltError(_words(chose, "There is no demo design to trace."))
        self.doing = "Waiting for the operator's OK."
        self._work = "draw"
        said = await self.robot.rehearse(str(chose["design"]))
        if not said.get("ok") or said.get("status") not in ("started", "running"):
            raise DemoHaltError(_words(said, "The drawing in the air did not start."))
        began, seen = self.clock(), False
        mine = (said.get("task") or {}).get("task_id")   # the run it started, not the one before
        while True:
            self.doing = words
            await self.sleep(self.tick_s)
            live = await self._check(True)
            draw = live.get("active_draw") or {}
            status = draw.get("status")
            if mine is not None and draw.get("task_id") != mine:
                pass
            elif status in ("running", "held"):
                seen = True
            elif status == "failed":
                raise DemoHaltError(_words(draw, "The drawing in the air failed."))
            elif status == "cancelled" and (seen or mine is not None):
                raise DemoHaltError("The drawing in the air was stopped, so the demo waits.")
            elif seen or (mine is not None and status == "completed"):
                break
            waited = self.clock() - began
            if (not seen and waited > START_WAIT_S) or waited > CYCLE_CAP_S:
                raise DemoHaltError("The drawing in the air took too long, so the demo stopped it.")
        self._work = None
        await self._rest(preset, preset.rest_s)

    async def _showcase_cycle(self, preset: Preset) -> None:
        slides = [*SHOWCASE_SLIDES, *(Slide(None, f"One of my designs: {name.replace('-', ' ')}.",
                                            f"/api/preview/{quote(name, safe='')}?from=demo")
                                      for name in self.robot.pictures())]
        for slide in slides:
            await self._check(False)
            if slide.place:
                self.robot.show(slide.place)
            self.doing, self.picture = slide.words, slide.picture
            await self._rest(preset, preset.rest_s)


@dataclass
class SessionRobot:
    """The demo's robot through the kiosk's session: its scan button, its MCP tools with the kiosk's approvals, and
    its red STOP. ``show`` and ``place`` are the kiosk screen's place."""

    session: Any
    show: Callable[[str], None]
    place: Callable[[], str | None]
    pictures: Callable[[], list[str]] = list

    async def live(self) -> dict[str, Any]:
        return (await self.session.fetch_state()).get("live") or {}

    async def busy(self) -> bool:
        data = await self.session.fetch_state()
        live = data.get("live") or {}
        return bool(data.get("pending_approvals")) or any(
            _runs(live, key) for key in ("active_draw", "active_scan", "active_calibrate"))

    async def scan(self, action: str, site: str | None = None) -> dict[str, Any]:
        return await self.session.ultrasound_scan(action, site)

    async def stop_draw(self) -> dict[str, Any]:
        """Stop the demo's drawing, running or about to start; never a landing of an arm at rest."""
        return await self.session.stop_now(only_stop=True)

    async def turn_down_approvals(self) -> None:
        for item in await self.session.fetch_pending_approvals():
            await self.session.resolve_approval_async(str(item["id"]), approve=False, note="The demo paused.")

    async def choose_design(self, place: str, turn: int) -> dict[str, Any]:
        """Choose the practice part, then one of the shortest demo designs in turn, as traced in the air: with a
        marker fitted the designs drawn in tattoo inks are listed too, since the pen touches nothing."""
        async with self._mcp() as mcp:
            chose = await self._call(mcp, "choose_place", {"place": place})
            if chose.get("ok") is False:
                return chose
            listed = await self._call(mcp, "designs", {"in_air": True})
        entries = [d for d in listed.get("designs") or [] if isinstance(d, dict) and d.get("kind") == "demo"]
        if not entries:
            return {"ok": False, "message": "There is no demo design to trace."}
        # The shortest few that draw without the long drawing's confirmation, in turn: a passer-by sees one begin and
        # end. None of them short: the shortest, which the draw tool then refuses in words.
        entries = sorted(entries, key=lambda d: d.get("minutes") or float("inf"))
        entries = [d for d in entries if (d.get("minutes") or 0) <= LIVE_DEMO_MIN or d.get("default")] or entries
        entries = entries[:REHEARSE_DESIGNS]
        return {"ok": True, "design": entries[(turn - 1) % len(entries)]["name"]}

    async def rehearse(self, design: str) -> dict[str, Any]:
        """Trace the design in the air (``draw(in_air=True)``): the draw tool asks the operator, as for any drawing."""
        async with self._mcp() as mcp:
            return await self._call(mcp, "draw", {"design": design, "in_air": True})

    @contextlib.asynccontextmanager
    async def _mcp(self) -> AsyncIterator[Any]:
        from mcp.client.streamable_http import streamable_http_client

        async with (
            streamable_http_client(self.session.mcp_url) as (read, write),
            self.session._client_session(read, write) as mcp,   # the kiosk's approvals answer the draw's ask
        ):
            await mcp.initialize()
            yield mcp

    @staticmethod
    async def _call(mcp: Any, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        from tatbot_mcp.ui.session import extract_structured

        return extract_structured(await mcp.call_tool(tool, args))
