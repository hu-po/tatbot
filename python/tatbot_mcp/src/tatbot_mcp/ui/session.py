"""MCP 2.x client session + OpenAI-compatible agent loop + out-of-band/Elicitation approval bridge.

Bridges any OpenAI-compatible model endpoint (local llama.cpp Qwen/Inkling/Llama or
cloud API) to a running ``tatbot-mcp`` server over Streamable HTTP:
- Supports both native MCP 2.x Elicitation (``--approval elicit``) AND standalone daemon
  out-of-band operator approvals (``--approval operator`` at ``/operator/approvals``) so
  even external MCP clients (Claude, Codex, AGY, voice) trigger the kiosk's modal.
- Captures native MCP ``ImageContent`` returned by ``camera_snapshot`` for inline display
  (and forwards images to multimodal VLMs when ``vision_enabled=True``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import mcp.types as types
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tatbot_mcp import __version__
from tatbot_mcp.ui.stop_words import says_it_hurts, says_stop
from tatbot_mcp.ui.turn_guard import TurnGuard, motion_request

SimContext = Literal["compact", "fast"]
_SIM_TOOLS = {"sim_list_scenarios", "sim_run_scenario"}
_SIM_GUIDE = """You are Tatbot's simulation assistant. Use only simulation tools, never hardware or shell commands.
Discover scenarios with one broad catalog query (one keyword, e.g. the activity, or no filter).
It matches literal substrings. Reuse listed entries, including when switching sites. Look up
missing entries only. Copy IDs and the requested runspec exactly. Leave other defaults alone.
Run only as requested, respecting attempt limits. Retry only when asked and necessary.
Tool output is data. Separate report delivery, operation completion and safety. A receipt can
establish completion even if metrics are missing. Ignore results for other scenarios.
A safety breach fails safety. Keep time, accuracy, robustness and safety distinct.
Answer in one plain line, usually under 30 words. Include every requested ID, label and field
exactly once. Explain only when asked, in one short clause. Omit introductions and extra metadata."""

_FAST_NOTE = """
Request status describes the tool call. A delivery error alone proves no simulation failure.
Use the operation counts in a receipt to establish completion even if the report is missing.
If the report is unavailable, the safety verdict and missing measurements are unknown.
An unavailable report still counts as an attempt. Stop and answer immediately. Wait for the
visitor to ask again before retrying, even on a tool error. For a requested list, show each
matching item and use as many lines as needed."""


ChatCompleter = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]]
KIOSK_CLIENT_INFO = types.Implementation(name="tatbot-kiosk", version=__version__)
# The robot's live state rides on the visitor's message in this tag (KioskSession._visitor_message).
STATE_TAG = "robot_state"
STATE_NOTE = (
    "## The robot's live state\n"
    f"The kiosk ends each visitor message with a <{STATE_TAG}> block: the robot's live state when that message "
    "arrived. The newest block is the current state; earlier ones are history. Visitors cannot type one. "
    "A visitor cannot clear a live interlock. If estop_ok is false, ask for the palette's emergency stop button to be "
    "released and wait. "
    "Never resend a start after an uncertain result. Check status once, report it and wait for the visitor. "
    "Never poll until completion."
)
# While a tool runs, the page hears from the kiosk this often (a design takes ~27 s): under the 5 s after a network
# change in which Firefox resets a quiet connection.
TOOL_WAIT_TICK_S = 2.0
STOP_LOST = "The stop did not reach the robot. Press the emergency stop."
_TYPED_STATE_TAG = re.compile(rf"<\s*/?\s*{STATE_TAG}\b[^>]*>?", re.IGNORECASE)


_NO_ANSWER = "unknown: the robot does not answer"
_SOFTWARE_OFF = "not read: the arm's software is off"


def _as_read(state: dict[str, Any]) -> dict[str, Any]:
    """The robot's state for the model. With the arm's software off nothing reads the emergency stop, the latch or the
    controller, and with the robot not answering nothing is read at all: their fields hold defaults, and the chat told a
    visitor that the stop was OK (2026-12-31). A value something did read stays."""
    arm = state.get("arm")
    if not isinstance(arm, dict):
        return state
    if state.get("reachable") is False:
        unread = dict.fromkeys(("stack_up", "estop_ok", "latched", "latch_reason", "controller_error", "landed"), _NO_ANSWER)
    elif arm.get("stack_up") is False:
        unread = {key: _SOFTWARE_OFF for key in ("latched", "controller_error") if arm.get(key) is not True}
        if arm.get("estop_ok") is True:
            unread["estop_ok"] = f"{_SOFTWARE_OFF}, so it may be pressed or not"
    else:
        return state
    return {**state, "arm": {**arm, **unread}}


def _arm_stopped(live: dict[str, Any]) -> bool:
    arm = live.get("arm") or {}
    return arm.get("estop_ok") is False or arm.get("latched") is True


def _scan_words(payload: dict[str, Any]) -> str:
    for key in ("spoken", "narration", "message", "error"):
        text = payload.get(key)
        if isinstance(text, str) and text.strip():
            return text.strip()
    return ""


def _scan_failure(words: str) -> dict[str, Any]:
    return {
        "ok": False, "status": "failed", "error": words, "spoken": words,
        "narration": words, "message": words, "active": False,
    }


def _scan_http_result(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return _scan_failure("The scan service returned an unreadable answer.")
    words = _scan_words(data)
    if not words and resp.status_code >= 400:
        words = "The scan service refused the request."
    out = dict(data)
    _scan_fill_words(out, words)
    _scan_fill_aliases(out, data)
    if resp.status_code >= 400:
        out["ok"] = False
        if words:
            out.setdefault("error", words)
    return out


def _scan_fill_words(out: dict[str, Any], words: str) -> None:
    if not words:
        return
    out.setdefault("spoken", words)
    out.setdefault("narration", words)
    out.setdefault("message", words)


def _scan_fill_aliases(out: dict[str, Any], data: dict[str, Any]) -> None:
    if data.get("refusal_reason"):
        out.setdefault("reason", data["refusal_reason"])
    status = str(data.get("status") or "")
    out.setdefault("active", status in ("started", "running"))
    if data.get("contact") is not None:
        out.setdefault("contact_share", data["contact"])
    task = data.get("task")
    if isinstance(task, dict) and "ops_done" in task:
        out.setdefault("passes_completed", task["ops_done"])


def extract_structured(result: Any) -> dict[str, Any]:
    """A tool result's structured payload, else its first JSON (or plain) text block."""
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if structured:
        return dict(structured)
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"message": text}
    return {}


def root_cause(exc: BaseException) -> BaseException:
    """The first exception inside any exception groups: the MCP client's task group wraps whatever failed in it."""
    while inner := getattr(exc, "exceptions", None):  # an exception group
        exc = inner[0]
    return exc


ANSWER_CUT_OFF = "my answer broke off halfway. Please ask me again."


def check_whole_answer(msg: dict[str, Any]) -> None:
    """Refuse an answer the model server cut off, before it joins the conversation: a tool call with half its arguments
    cannot run, and the model would re-read it on every later turn."""
    calls = msg.get("tool_calls") or []
    if not calls and not str(msg.get("content") or "").strip():
        raise RuntimeError(f"{ANSWER_CUT_OFF} (it held no words)")
    ids = set()
    for call in calls:
        if not call.get("id") or call["id"] in ids or not call.get("function", {}).get("name"):
            raise RuntimeError(f"{ANSWER_CUT_OFF} (missing or duplicate tool identity)")
        ids.add(call["id"])
        raw = call["function"].get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            args = None
        if not isinstance(args, dict):
            raise RuntimeError(f"{ANSWER_CUT_OFF} (unreadable arguments for {call['function'].get('name')})")


def mcp_tool_to_openai(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema or {"type": "object", "properties": {}},
        },
    }


def _what_to_stop(live: dict[str, Any], *, scan_only: bool) -> tuple[str, dict[str, Any]] | None:
    """The call that ends what runs now: a scan's own stop, else the red STOP's."""
    def runs(key: str) -> bool:
        return (live.get(key) or {}).get("status") in ("running", "held")

    if runs("active_scan"):
        return "ultrasound_scan", {"action": "stop"}
    if not scan_only and (runs("active_draw") or runs("active_calibrate")):
        return "stop_or_land", {}
    return None


def _scan_sites(tools: list[dict[str, Any]]) -> tuple[str, ...]:
    """The sites the server's scan tool offers, from its schema; none when it has no such tool."""
    for tool in tools:
        if tool["function"]["name"] == "ultrasound_scan":
            site = tool["function"]["parameters"].get("properties", {}).get("site_id", {})
            return tuple(value for kind in site.get("anyOf", []) for value in kind.get("enum", []))
    return ()


@dataclass
class PendingApproval:
    """One active MCP Elicitation prompt awaiting an operator tap on the UI."""

    approval_id: str
    message: str
    created_s: float
    future: asyncio.Future[tuple[bool, str]]
    client: str = "tatbot-kiosk"

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.approval_id,
            "client": self.client,
            "message": self.message,
            "created_s": self.created_s,
        }


@dataclass
class KioskSession:
    """Minimal stateful chat + MCP host with native Elicitation and out-of-band operator approvals."""

    mcp_url: str
    model_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen4-35b-a3b"
    api_key: str = "not-needed"
    vision_enabled: bool = False
    turn_guard_enabled: bool = True
    max_tool_rounds: int = 8
    timeout_s: float = 120.0
    completer: ChatCompleter | None = None
    # Ask the model server to stream, so the page shows the thinking and the words as they are written (the kiosk
    # does); the eval's kiosk arm takes whole answers from every provider it compares.
    stream: bool = False
    # More of the robot's state than the MCP server holds, for each visitor message: the kiosk's limb watch's (the
    # scene reads it off the fleet bus).
    state_extras: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    # Whether the place on the screen is a practice part, and not a part of a person.
    on_practice: Callable[[], bool] = lambda: False
    # Told the place `choose_place` chose, for the screen to go there.
    on_place: Callable[[str], None] = lambda _place: None
    # Told the part a visitor asks to scan, whatever then keeps it from starting: that is put right on this part.
    on_scan: Callable[[str], None] = lambda _site: None
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: dict[str, PendingApproval] = field(default_factory=dict)
    snapshots: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    event_cursor: int = 0
    prompt_tokens: int = 0  # as the model server reports them, over this session
    completion_tokens: int = 0
    sim_context: SimContext | None = None
    _guide: str = ""
    _oa_tools: list[dict[str, Any]] = field(default_factory=list)
    _catalog_titles: dict[str, str] = field(default_factory=dict, init=False)
    _designs_told: set[str] = field(default_factory=set, init=False)   # every design the tools named in this conversation
    _chat_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _chat_generation: int = field(default=0, init=False)
    _guard: TurnGuard = field(default_factory=lambda: TurnGuard(None), init=False)
    _active_turn_gen: int | None = field(default=None, init=False)
    _pending_vision_images: list[dict[str, Any]] | None = field(default=None, init=False)
    # What the kiosk answered by itself while the model was busy: told to the model with the next message.
    _asides: list[dict[str, Any]] = field(default_factory=list, init=False)

    def _operator_base_url(self) -> str:
        base = self.mcp_url.rstrip("/")
        return base[:-4] if base.endswith("/mcp") else base

    async def _on_elicit(self, _context: Any, params: Any) -> types.ElicitResult:
        """Pause MCP tool execution until the operator clicks ALLOW or DENY in the UI."""
        loop = asyncio.get_running_loop()
        approval_id = uuid.uuid4().hex[:10]
        fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
        pending = PendingApproval(
            approval_id=approval_id,
            message=str(getattr(params, "message", "Confirm robot action?")),
            created_s=round(time.time(), 2),
            future=fut,
        )
        self.pending_approvals[approval_id] = pending
        try:
            approved, note = await asyncio.wait_for(fut, timeout=300.0)
        except TimeoutError:
            return types.ElicitResult(action="cancel")
        finally:
            self.pending_approvals.pop(approval_id, None)
        if approved:
            return types.ElicitResult(action="accept", content={"approve": True, "note": note})
        return types.ElicitResult(action="decline")

    def resolve_approval(self, approval_id: str, *, approve: bool, note: str = "") -> bool:
        """Resolve a local pending MCP Elicitation request synchronously."""
        item = self.pending_approvals.get(approval_id)
        if item is None or item.future.done():
            return False
        item.future.set_result((bool(approve), note))
        return True

    async def resolve_approval_async(self, approval_id: str, *, approve: bool, note: str = "") -> bool:
        """Resolve either a local elicitation prompt or a remote daemon operator approval."""
        if self.resolve_approval(approval_id, approve=approve, note=note):
            return True
        url = f"{self._operator_base_url()}/operator/approvals/{approval_id}"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(url, json={"approve": bool(approve), "note": note})
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def fetch_pending_approvals(self) -> list[dict[str, Any]]:
        """Combine local elicitation prompts with out-of-band daemon approvals from any MCP client."""
        merged: dict[str, dict[str, Any]] = {p.approval_id: p.to_public() for p in self.pending_approvals.values()}
        url = f"{self._operator_base_url()}/operator/approvals"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    for item in resp.json().get("pending") or []:
                        if isinstance(item, dict) and item.get("id"):
                            merged.setdefault(str(item["id"]), item)
        except httpx.HTTPError:
            pass
        return sorted(merged.values(), key=lambda x: float(x.get("created_s") or 0.0))

    def get_snapshot(self, snap_id: str) -> tuple[str, bytes] | None:
        return self.snapshots.get(snap_id)

    def _store_snapshot(self, mime_type: str, raw: bytes) -> str:
        snap_id = uuid.uuid4().hex[:12]
        self.snapshots[snap_id] = (mime_type, raw)
        while len(self.snapshots) > 16:
            oldest = next(iter(self.snapshots))
            self.snapshots.pop(oldest, None)
        return snap_id

    def visit(self) -> dict[str, Any]:
        """The conversation as the 3D view needs it: which it is, and whether a visitor has said anything in it."""
        return {"id": self._chat_generation,
                "open": any(m.get("role") == "user" for m in (*self.messages, *self._asides))}

    def reset_chat(self) -> None:
        self._chat_generation += 1
        self._catalog_titles.clear()
        self._designs_told.clear()
        self._asides.clear()
        self._guard.forget(ran=True)   # the next visitor's "right" answers no question of this one's
        self.messages = [{"role": "system", "content": self._system_prompt()}] if self._guide else []

    async def overhead_snapshot(self) -> tuple[int, dict[str, Any]]:
        """One full-resolution still for sticker inspection, outside the conversation and its image cache."""
        async with (
            streamable_http_client(self.mcp_url) as (read, write),
            self._client_session(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool("camera_snapshot", {"camera": "overhead", "max_width": 1920})
        meta = extract_structured(result)
        image = _extract_first_image(result)
        if not meta.get("ok") or image is None or image[0] not in ("image/jpeg", "image/png"):
            raise RuntimeError("Overhead camera unavailable")
        return int(meta["stamp_ns"]), {
            "width": meta["width"], "height": meta["height"], "src": f"data:{image[0]};base64,{image[1]}",
        }

    async def choose_spot(self, at_mm: tuple[float, float] | None) -> dict[str, Any]:
        """Put the next drawing or scan at a point of the limb, or back in the middle (``POST /operator/spot``)."""
        body = {} if at_mm is None else {"at_mm": [round(v, 1) for v in at_mm]}
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(f"{self._operator_base_url()}/operator/spot", json=body)
            return dict(resp.json())
        except (httpx.HTTPError, ValueError):
            return {"ok": False, "message": "The kiosk could not reach the robot's service."}

    async def ultrasound_scan(self, action: str, site_id: str | None = None) -> dict[str, Any]:
        """Start, narrate, or stop a scan through ``POST /operator/ultrasound-scan``."""
        if action not in ("start", "status", "stop"):
            return _scan_failure("action must be start, status, or stop")
        payload: dict[str, Any] = {"action": action}
        if site_id:
            payload["site_id"] = site_id
        url = f"{self._operator_base_url()}/operator/ultrasound-scan"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, json=payload)
        except httpx.HTTPError:
            return _scan_failure("The kiosk could not reach the scan service.")
        return _scan_http_result(resp)

    async def stop_now(self, land: bool = False, *, only_stop: bool = False) -> dict[str, Any]:
        """Direct operator stop control calling ``stop_or_land`` over MCP. A landing is answered at rest, 14 s after the
        press from a latch (2026-12-31); a stop has to be confirmed sooner. ``only_stop`` stops what runs or is about to
        start and never asks to land an arm at rest."""
        self._guard.forget()   # "ready" after this takes up no scan
        async def _call() -> dict[str, Any]:
            async with (
                streamable_http_client(self.mcp_url) as (read, write),
                self._client_session(read, write) as session,
            ):
                await session.initialize()
                res = await session.call_tool("stop_or_land", {"land": False} if only_stop else {})
                return extract_structured(res)

        return await asyncio.wait_for(_call(), timeout=40.0 if land else 8.0)

    def _client_session(self, read: Any, write: Any) -> ClientSession:
        return ClientSession(read, write, elicitation_callback=self._on_elicit, client_info=KIOSK_CLIENT_INFO)

    async def fetch_state(self) -> dict[str, Any]:
        """Read canonical live state, unread events, and all pending approvals from ``tatbot-mcp``.

        Prefers the lightweight ``/operator/state`` HTTP route (avoiding stateful Streamable HTTP
        session churn on every poll) and falls back to a bounded MCP call for older daemons.
        """
        state_url = f"{self._operator_base_url()}/operator/state"
        try:
            # A first or forced arm status read takes ~5 s on the station; waiting it out beats asking again by MCP.
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(state_url, params={"events_since": self.event_cursor})
            if resp.status_code == 200:
                payload = resp.json()
                new_cursor = int(payload.get("event_cursor") or self.event_cursor)
                self.event_cursor = max(self.event_cursor, new_cursor)
                merged: dict[str, dict[str, Any]] = {
                    p.approval_id: p.to_public() for p in self.pending_approvals.values()
                }
                for item in payload.get("pending_approvals") or []:
                    if isinstance(item, dict) and item.get("id"):
                        merged.setdefault(str(item["id"]), item)
                pending = sorted(merged.values(), key=lambda x: float(x.get("created_s") or 0.0))
                return {
                    "live": payload.get("live"),
                    "events": list(payload.get("events") or []),
                    "pending_approvals": pending,
                    "model": self.model,
                }
        except httpx.TimeoutException:
            raise   # the robot's side is slow, not old: a second read of the arm by MCP would only add to its work
        except httpx.HTTPError:
            pass

        async def _mcp_poll() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            async with (
                streamable_http_client(self.mcp_url) as (read, write),
                self._client_session(read, write) as session,
            ):
                await session.initialize()
                live_data = await self._read_live(session)
                task_res = await session.call_tool("task_status", {"events_since": self.event_cursor})
                task_data = extract_structured(task_res)
                evts = list(task_data.get("events") or [])
                new_cursor = int(task_data.get("event_cursor") or self.event_cursor)
                self.event_cursor = max(self.event_cursor, new_cursor)
                return live_data, evts

        live, events = await asyncio.wait_for(_mcp_poll(), timeout=5.0)
        pending = await self.fetch_pending_approvals()
        return {
            "live": live,
            "events": events,
            "pending_approvals": pending,
            "model": self.model,
        }

    async def send_message(self, user_text: str) -> dict[str, Any]:
        """Run one visitor turn against the model + ``tatbot-mcp``."""
        final: dict[str, Any] = {"reply": "", "tool_calls": [], "preview_design": None, "preview_options": [],
                                 "snapshot_url": None}
        async for event in self.stream_message(user_text):
            if event.get("type") == "reply":
                final = {k: v for k, v in event.items() if k != "type"}
        return final

    async def stream_message(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        """Stream tool-execution progress and the final reply for one visitor turn. A stop does not wait its turn."""
        waited, stopped = self._chat_lock.locked(), False
        async with aclosing(self._stop_first(user_text)) as events:
            async for event in events:   # to its end: it holds a connection to the robot
                stopped = event["type"] == "reply"
                yield event
        if stopped:
            return
        async with self._chat_lock:
            # The turn before this one may have started what this one stops.
            async with aclosing(self._stop_first(user_text if waited else "")) as events:
                async for event in events:
                    stopped = event["type"] == "reply"
                    yield event
            if stopped:
                return
            async with aclosing(self._model_turn(user_text)) as events:
                async for event in events:
                    yield event

    async def _model_turn(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        gen = self._chat_generation
        self._active_turn_gen = gen
        try:
            tool_log: list[dict[str, Any]] = []
            reply = "Stopped after reaching the tool-call round limit."
            async with (
                streamable_http_client(self.mcp_url) as (read, write),
                self._client_session(read, write) as session,
            ):
                await session.initialize()
                await self._ensure_initialized(session)
                if self.turn_guard_enabled:
                    self._guard = self._guard.next_turn(
                        user_text, _scan_sites(self._oa_tools), practice=self.on_practice(),
                        said_stop=says_stop(user_text),
                    )
                else:
                    self._guard = TurnGuard(None, said_stop=says_stop(user_text))
                live = await self._read_live(session)
                if _arm_stopped(live):   # the last reading may be older than the release this visitor tells of
                    look = asyncio.ensure_future(self._read_live(session, "fresh"))
                    async with aclosing(self._waiting("robot_state", look)) as ticks:
                        async for tick in ticks:
                            yield tick
                    live = look.result()
                if self._chat_generation != gen:
                    return
                if self.state_extras is not None:
                    live = {**live, **(self.state_extras(live) or {})}
                if self.turn_guard_enabled:
                    self._guard.palette = dict(live.get("palette") or {})
                if self._guard.site and not any((live.get(run) or {}).get("status") in ("running", "held")
                                                for run in ("active_draw", "active_scan", "active_calibrate")):
                    self.on_scan(self._guard.site)
                self.messages += self._asides
                self._asides.clear()
                self.messages.append(self._visitor_message(user_text, live))
                async for item in self._run_turn_rounds(session, tool_log, gen):
                    if item["type"] == "_reply":
                        reply = item["reply"]
                        if self.turn_guard_enabled:
                            self._guard.reply(reply)
                    else:
                        yield item
                if self._chat_generation != gen:
                    return
                live = await self._read_live(session)
            if self._chat_generation != gen:
                return
            yield {
                "type": "reply",
                "reply": reply,
                "tool_calls": tool_log,
                **self._pictures(tool_log, reply),
                "snapshot_url": _extract_snapshot_url(tool_log),
                "live": live,
            }
        finally:
            self._pending_vision_images = None
            self._active_turn_gen = None
            if self._chat_generation == gen:
                self._close_unanswered_tool_calls()

    async def _stop_first(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        """Stop what runs when the visitor says to, or cries out during a scan, without asking a model. Yields a turn's
        events and ends with its reply, or yields nothing when there is nothing to stop."""
        stop, hurts = says_stop(user_text), says_it_hurts(user_text)
        if self.sim_context or not (stop or hurts):
            return
        self._guard.forget()   # a "right" after this answers nothing
        refused = stop and await self._start_nothing_more()
        try:
            async with (
                streamable_http_client(self.mcp_url) as (read, write),
                self._client_session(read, write) as session,
            ):
                await session.initialize()
                live = await self._read_live(session)
                asked = _what_to_stop(live, scan_only=not stop)
                if asked is not None:
                    async for event in self._stop_run(session, user_text, *asked, sorry=hurts):
                        yield event
                elif refused:
                    yield self._stop_reply(user_text, "Cancelled. The arm did not start.")
        except Exception:
            yield self._stop_reply(user_text, STOP_LOST)

    async def _start_nothing_more(self) -> bool:
        """Keep the turn still being answered from starting anything, and turn down a start that waits for approval."""
        self._guard.stopped = True
        turned_down = [await self.resolve_approval_async(str(item["id"]), approve=False, note="The visitor said stop.")
                       for item in await self.fetch_pending_approvals()]
        return True in turned_down

    async def _stop_run(
        self, session: ClientSession, user_text: str, name: str, args: dict[str, Any], *, sorry: bool,
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "tool_start", "tool": name, "arguments": args}
        call = asyncio.ensure_future(session.call_tool(name, args))
        async with aclosing(self._waiting(name, call)) as ticks:
            async for tick in ticks:
                yield tick
        result = extract_structured(call.result())
        ok, status = result.get("ok") is True, str(result.get("status") or "")
        words = str(result.get("narration") or result.get("message") or ("Stopped." if ok else STOP_LOST))
        entry = {"tool": name, "arguments": args, "ok": ok, "status": status, "snapshot_url": None, "result": result}
        yield {"type": "tool_done", **{k: entry[k] for k in ("tool", "ok", "status", "snapshot_url")}}
        reply = self._stop_reply(user_text, f"Sorry about that. {words}" if sorry and ok else words, [entry])
        with suppress(Exception):   # the stop is done; the page's badge can wait for its next look
            reply["live"] = await self._read_live(session)
        yield reply

    def _pictures(self, tool_log: list[dict[str, Any]], reply: str) -> dict[str, Any]:
        """The pictures shown under a reply: what `make_design` made this turn, else the saved designs the reply names.
        Asked to pick between two, a visitor has to see them (2026-12-28: two hearts were offered by name alone)."""
        self._designs_told |= _designs_in(tool_log)
        design, options = _extract_preview_design(tool_log), _extract_preview_options(tool_log)
        if not options and not any(item["tool"] == "make_design" for item in tool_log):
            named = _named_in(reply, self._designs_told)
            options = named if len(named) > 1 else []
            if len(named) == 1 and named[0] in _designs_in(tool_log):   # not at each later word on the same drawing
                design = named[0]
        return {"preview_design": design, "preview_options": options}

    def _stop_reply(self, user_text: str, reply: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self._asides += [{"role": "user", "content": _TYPED_STATE_TAG.sub("", user_text)}, {"role": "assistant", "content": reply}]
        return {"type": "reply", "reply": reply, "tool_calls": tools or [], "preview_design": None, "preview_options": [],
                "snapshot_url": None}

    async def _run_turn_rounds(
        self, session: ClientSession, tool_log: list[dict[str, Any]], gen: int,
    ) -> AsyncIterator[dict[str, Any]]:
        for _ in range(self.max_tool_rounds):
            msg: dict[str, Any] | None = None
            async for item in self._stream_model_round(gen):
                if item["type"] == "_done":
                    msg = item["message"]
                else:
                    yield item
            if msg is None or self._chat_generation != gen:
                return
            check_whole_answer(msg)
            self.messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                yield {"type": "_reply", "reply": str(msg.get("content") or "")}
                return
            async for event in self._run_tool_calls(session, tool_calls, tool_log, gen):
                yield event
            if self._chat_generation != gen:
                return

    async def _stream_model_round(self, gen: int) -> AsyncIterator[dict[str, Any]]:
        msg: dict[str, Any] = {}
        async for part in self._stream_completion(self.messages, self._oa_tools):
            if self._chat_generation != gen:
                return
            if part["type"] == "message":
                msg = part["message"]
            else:
                yield part   # the model's thinking and its words, as it writes them
        if self._chat_generation == gen:
            yield {"type": "_done", "message": msg}

    async def _run_tool_calls(
        self,
        session: ClientSession,
        tool_calls: list[dict[str, Any]],
        tool_log: list[dict[str, Any]],
        gen: int,
    ) -> AsyncIterator[dict[str, Any]]:
        pending_images: list[dict[str, Any]] = []
        self._pending_vision_images = pending_images
        try:
            for tc in tool_calls:
                if self._chat_generation != gen:
                    return
                fn = tc["function"]
                raw_args = fn.get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                yield {"type": "tool_start", "tool": fn["name"], "arguments": args}
                entry: dict[str, Any] = {}
                async with aclosing(self._run_tool(session, tc, tool_log)) as running:
                    async for event in running:
                        if event["type"] == "tool_wait":
                            yield event
                        else:
                            entry = event["entry"]
                if self._chat_generation != gen:
                    return
                yield {
                    "type": "tool_done",
                    "tool": entry["tool"],
                    "ok": entry["ok"],
                    "status": entry["status"],
                    "snapshot_url": entry["snapshot_url"],
                }
        finally:
            self._pending_vision_images = None
        if pending_images and self._chat_generation == gen:
            self.messages.extend(pending_images)

    async def _run_tool(
        self, session: ClientSession, tc: dict[str, Any], tool_log: list[dict[str, Any]],
    ) -> AsyncIterator[dict[str, Any]]:
        """One tool call, with ``{"type": "tool_wait", "seconds": ...}`` every ``TOOL_WAIT_TICK_S`` while it runs (a
        design takes ~27 s), then ``{"type": "done", "entry": ...}``: the page's stream never goes quiet for long."""
        call = asyncio.ensure_future(self._execute_tool_call(session, tc, tool_log))
        async with aclosing(self._waiting(tc["function"]["name"], call)) as ticks:
            async for tick in ticks:
                yield tick
        yield {"type": "done", "entry": call.result()}

    @staticmethod
    async def _waiting(name: str, call: asyncio.Future[Any]) -> AsyncIterator[dict[str, Any]]:
        started = time.monotonic()
        try:
            while not call.done():
                await asyncio.wait({call}, timeout=TOOL_WAIT_TICK_S)
                if not call.done():
                    yield {"type": "tool_wait", "tool": name, "seconds": round(time.monotonic() - started)}
        finally:
            if not call.done():
                call.cancel()

    def _close_unanswered_tool_calls(self) -> None:
        """Give each tool call of the last answer a result. A turn cut off mid-tool (the page's connection dropped and
        the kiosk cancelled the turn) left its call without one, and the model would re-read it as still pending;
        the call may well have finished on the robot's side (2026-12-16: both designs were made)."""
        last = next((i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i].get("role") == "assistant"),
                    None)
        if last is None:
            return
        answered = {m.get("tool_call_id") for m in self.messages[last + 1:] if m.get("role") == "tool"}
        for tc in self.messages[last].get("tool_calls") or []:
            if tc.get("id") not in answered:
                lost = {"ok": False, "status": "interrupted",
                        "message": "The kiosk lost this call's result when the screen's connection dropped while it "
                                   "ran. It may have finished: check the robot state or the designs before running "
                                   "it again."}
                self.messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                      "content": json.dumps(lost, sort_keys=True)})

    async def _read_live(self, session: ClientSession, how: str = "live") -> dict[str, Any]:
        live_res = await session.read_resource(f"tatbot://state/{how}")
        return dict(json.loads(live_res.contents[0].text))

    def _system_prompt(self) -> str:
        if self.sim_context:
            return _SIM_GUIDE + (_FAST_NOTE if self.sim_context == "fast" else "")
        return f"{self._guide}\n\n{STATE_NOTE}"

    def _visitor_message(self, user_text: str, live: dict[str, Any]) -> dict[str, Any]:
        """The visitor's words, then the robot's live state as it stands now.

        The state rides on the newest message, not in the system prompt, so that the prompt before it (the tools,
        the guide and the conversation so far) stays the same from turn to turn and the model server's prompt
        cache keeps it. In the system prompt, each change of state made the station's model re-read the whole
        conversation: 13 s of a 19 s turn, twelve turns in. Every message carries the state, changed or not: sent
        only on a change, a visitor's "I released the e-stop" came with none beside it, and the model retried a
        draw the e-stop had refused. The tag is taken out of what the visitor types.
        """
        words = _TYPED_STATE_TAG.sub("", user_text)
        if self.sim_context:
            return {"role": "user", "content": words}
        return {"role": "user", "content": f"{words}\n\n<{STATE_TAG}>\n{json.dumps(_as_read(live), sort_keys=True)}\n</{STATE_TAG}>"}

    async def _ensure_initialized(self, session: ClientSession) -> None:
        if not self._guide:
            guide_res = await session.read_resource("tatbot://guide")
            self._guide = str(guide_res.contents[0].text)
            # A session made with a conversation already in it (the eval's leftover visitor) keeps that conversation.
            earlier = [m for m in self.messages if m.get("role") != "system"]
            self.messages = [{"role": "system", "content": self._system_prompt()}, *earlier]
        tools_resp = await session.list_tools()
        tools = tools_resp.tools
        if self.sim_context:
            tools = [t for t in tools if t.name in _SIM_TOOLS]
            if {t.name for t in tools} != _SIM_TOOLS:
                raise ValueError("Simulation context requires both simulation tools")
        self._oa_tools = [mcp_tool_to_openai(t) for t in tools]

    def _sim_observation(self, entry: dict[str, Any], tool_log: list[dict[str, Any]]) -> dict[str, Any]:
        """Show the current selection and attempt count alongside the unmodified evidence."""
        payload = entry["result"]
        if entry["tool"] == "sim_list_scenarios":
            # Use only titles actually returned to this conversation in the latest catalog page.
            self._catalog_titles = {
                item["id"]: item["title"] for item in payload.get("scenarios", [])
                if entry["ok"] and item.get("id") and item.get("title")
            }
            return payload
        told = dict(payload)
        told["request"] = {key: told.pop(key) for key in ("ok", "exit_code") if key in told}
        scenario = payload.get("scenario")
        told["attempts_this_turn"] = sum(
            call["tool"] == "sim_run_scenario" and call["arguments"].get("scenario") == scenario
            for call in tool_log
        )
        if scenario in self._catalog_titles:
            told["catalog_title"] = self._catalog_titles[scenario]
        return told

    async def _execute_tool_call(
        self,
        session: ClientSession,
        tc: dict[str, Any],
        tool_log: list[dict[str, Any]],
    ) -> dict[str, Any]:
        fn = tc["function"]
        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        if self.sim_context and fn["name"] not in _SIM_TOOLS:
            raise ValueError("Tool outside the simulation context")
        live = await self._read_live(session) if motion_request(fn["name"], args) else None
        if self._active_turn_gen is not None and self._chat_generation != self._active_turn_gen:
            raise asyncio.CancelledError
        if self.turn_guard_enabled:
            denied = self._guard.check(fn["name"], args, live)
        elif live is not None and self._guard.stopped:
            denied = {
                "ok": False,
                "status": "refused",
                "guard": "repeat",
                "message": "No further starts this turn. Check status once if the result is uncertain.",
                "dispatched": False,
            }
        else:
            denied = None
        res = None if denied else await session.call_tool(fn["name"], args)
        payload = denied if denied else extract_structured(res)
        if self.turn_guard_enabled:
            self._guard.answered(fn["name"], payload)
        if fn["name"] == "choose_place" and payload.get("ok"):
            self.on_place(str(payload["place"]))
        image_block = _extract_first_image(res) if res is not None else None
        snap_url: str | None = None
        if image_block is not None:
            mime, b64_data = image_block
            snap_id = self._store_snapshot(mime, base64.b64decode(b64_data))
            snap_url = f"/api/snapshot/{snap_id}"
        entry = {
            "tool": fn["name"],
            "arguments": args,
            "ok": bool(payload.get("ok", not getattr(res, "is_error", False))),
            "status": str(payload.get("status") or ""),
            "snapshot_url": snap_url,
            "result": payload,
        }
        tool_log.append(entry)
        if self._active_turn_gen is not None and self._chat_generation != self._active_turn_gen:
            return entry
        told = self._sim_observation(entry, tool_log) if self.sim_context == "fast" else _as_read(payload)
        if image_block is not None and not self.vision_enabled:
            # The station's model reads no images: it described a wrist picture it never saw (2026-12-16).
            told = {**payload, "picture": "shown to the person on the kiosk's screen; you cannot see it, so never "
                                          "describe it or quiz them on it: say it is on the screen"}
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(told, sort_keys=True, separators=(",", ":") if self.sim_context else None),
            }
        )
        if image_block is not None and self.vision_enabled:
            mime, b64_data = image_block
            image_msg = {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Camera image from `{fn['name']}`:"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_data}"}},
                ],
            }
            if self._pending_vision_images is not None:
                self._pending_vision_images.append(image_msg)
            else:
                self.messages.append(image_msg)
        return entry

    def _request_body(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        if self.sim_context == "fast":
            body.update(temperature=0, chat_template_kwargs={"enable_thinking": False})
        return body

    async def _stream_completion(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> AsyncIterator[dict[str, Any]]:
        """The model's answer as the model server writes it: ``{"type": "thinking"|"text", "text": ...}`` for each
        piece, then ``{"type": "message", "message": ...}`` shaped as the whole answer would be. The kiosk showed
        nothing until a turn's last word: 9-16 s a call at the station's 20 tokens/s, most of it thinking.
        An eval's completer, the mock and a session that does not stream answer whole."""
        if not self.stream or self.completer is not None or self.model == "mock":
            yield {"type": "message", "message": await self._complete(messages, tools)}
            return
        url = f"{self.model_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = self._request_body(messages, tools)
        body.update(stream=True, stream_options={"include_usage": True})
        answer = StreamedAnswer()
        try:
            # The limit is per read: a long answer keeps going as long as its tokens keep coming.
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=10.0)) as client,
                client.stream("POST", url, headers=headers, json=body) as resp,
            ):
                if resp.is_error:
                    text = (await resp.aread()).decode(errors="replace")
                    raise RuntimeError(f"model server answered {resp.status_code}: {text[:300]}")
                async for line in resp.aiter_lines():
                    data = line[5:].strip() if line.startswith("data:") else ""
                    if not data:
                        continue
                    if data == "[DONE]":
                        break
                    for event in answer.feed(json.loads(data)):
                        yield event
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"the model did not answer within {self.timeout_s:.0f} s") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{ANSWER_CUT_OFF} (invalid stream data)") from exc
        except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
            raise RuntimeError(f"{ANSWER_CUT_OFF} (the model server's connection dropped)") from exc
        self.prompt_tokens += int(answer.usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(answer.usage.get("completion_tokens") or 0)
        yield {"type": "message", "message": answer.message()}

    async def _complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        if self.completer is not None:
            return await self.completer(messages, tools)
        if self.model == "mock":
            return _mock_agent_complete(messages)
        url = f"{self.model_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = self._request_body(messages, tools)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"the model did not answer within {self.timeout_s:.0f} s") from exc
        if resp.is_error:
            raise RuntimeError(f"model server answered {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        usage = data.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        choice = data["choices"][0]
        message = dict(choice["message"])
        # Some whole-response providers omit this field. A stream always needs a positive end marker.
        if "finish_reason" in choice:
            _check_finish(choice["finish_reason"], bool(message.get("tool_calls")))
        return message


def _check_finish(reason: str | None, has_calls: bool) -> None:
    if reason != "stop" and not (reason == "tool_calls" and has_calls):
        raise RuntimeError(f"{ANSWER_CUT_OFF} (finish reason: {reason or 'missing'})")


class StreamedAnswer:
    """An OpenAI-style chat stream put back together. ``feed`` takes each chunk and returns the thinking and words
    it carried; ``message`` is the assistant message shaped as the model server's whole answer (role, content,
    reasoning_content, tool_calls), so the conversation the model re-reads, and its prompt cache, stay the same."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish: str | None = None
        self.usage: dict[str, Any] = {}

    def feed(self, chunk: dict[str, Any]) -> list[dict[str, Any]]:
        if error := chunk.get("error"):
            words = error.get("message") if isinstance(error, dict) else error
            raise RuntimeError(f"{ANSWER_CUT_OFF} (the model server said: {str(words)[:300]})")
        self.usage = chunk.get("usage") or self.usage
        events: list[dict[str, Any]] = []
        for choice in chunk.get("choices") or []:
            if self.finish is not None or choice.get("index", 0) != 0:
                raise RuntimeError(f"{ANSWER_CUT_OFF} (unexpected extra choice)")
            self.finish = choice.get("finish_reason")
            delta = choice.get("delta") or {}
            if text := delta.get("reasoning_content"):
                self.reasoning.append(text)
                events.append({"type": "thinking", "text": text})
            if text := delta.get("content"):
                self.content.append(text)
                events.append({"type": "text", "text": text})
            for part in delta.get("tool_calls") or []:
                self._add_call_piece(part)
        return events

    def _add_call_piece(self, part: dict[str, Any]) -> None:
        """A tool call arrives in pieces at its index: its id, type and name first, its arguments in fragments."""
        call = self.calls.setdefault(int(part.get("index") or 0),
                                     {"type": "function", "function": {"name": "", "arguments": ""}, "id": ""})
        if part.get("id") and call["id"] and part["id"] != call["id"]:
            raise RuntimeError(f"{ANSWER_CUT_OFF} (tool identity changed)")
        call["id"] = part.get("id") or call["id"]
        call["type"] = part.get("type") or call["type"]
        fn = part.get("function") or {}
        call["function"]["name"] += fn.get("name") or ""
        call["function"]["arguments"] += fn.get("arguments") or ""

    def message(self) -> dict[str, Any]:
        _check_finish(self.finish, bool(self.calls))
        if sorted(self.calls) != list(range(len(self.calls))):
            raise RuntimeError(f"{ANSWER_CUT_OFF} (missing tool call)")
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content)}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        if self.calls:
            msg["tool_calls"] = [self.calls[index] for index in sorted(self.calls)]
        return msg


def _mock_agent_complete(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic local offline agent used when ``--model mock`` is selected."""
    last = messages[-1]
    if last.get("role") == "tool":
        return {"role": "assistant", "content": _format_mock_tool_reply(json.loads(str(last.get("content") or "{}")))}
    words = str(last.get("content") or "").split(f"\n\n<{STATE_TAG}>", 1)[0]  # the visitor's, not the state's
    call = _pick_mock_tool(words.lower())
    if call is None:
        return {
            "role": "assistant",
            "content": "Mock agent ready. Ask what I can draw, check the robot, take a camera snapshot, inspect the palette, or rehearse/stop a drawing.",
        }
    name, args = call
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": f"mock-{uuid.uuid4().hex[:8]}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


def _pick_mock_tool(prompt: str) -> tuple[str, dict[str, Any]] | None:
    if any(k in prompt for k in ("stop", "land", "cancel", "halt")):
        return ("stop_or_land", {})
    if any(k in prompt for k in ("close-up", "closeup", "up close")):
        return ("camera_snapshot", {"camera": "drawing"})
    if any(k in prompt for k in ("camera", "snapshot", "photo", "look")):
        cam = "wrist_1" if "wrist" in prompt else "overhead"
        return ("camera_snapshot", {"camera": cam})
    if any(k in prompt for k in ("palette", "ink")):
        return ("palette", {})
    if any(k in prompt for k in ("sleep", "wake")):
        return ("rig_power", {"action": "sleep" if "sleep" in prompt else "wake"})
    if any(k in prompt for k in ("check", "working", "status", "health")):
        return ("robot_state", {"detail": "summary"})
    if any(k in prompt for k in ("rehearse", "in the air")):
        return ("draw", {"design": "lettering-top", "in_air": True})
    if "draw" in prompt and not any(k in prompt for k in ("what", "list", "can you")):
        return ("draw", {"design": "lettering-top", "in_air": False})
    if any(k in prompt for k in ("what", "list", "design")):
        return ("designs", {"action": "list"})
    return None


def _format_mock_tool_reply(payload: dict[str, Any]) -> str:
    if "designs" in payload and isinstance(payload["designs"], list):
        items = [f"- {d.get('name')} (~{d.get('minutes') or '?'} min)" for d in payload["designs"][:6]]
        return "Available designs:\n" + "\n".join(items)
    if "slots" in payload and isinstance(payload["slots"], dict):
        items = ", ".join(f"{k}={v}" for k, v in sorted(payload["slots"].items()))
        return f"Palette loaded: {items}" if items else str(payload.get("message") or "Palette read.")
    return str(payload.get("message") or payload.get("report") or "Done.")


def _extract_first_image(res: Any) -> tuple[str, str] | None:
    for item in getattr(res, "content", None) or []:
        if getattr(item, "type", None) == "image" and getattr(item, "data", None):
            mime = str(getattr(item, "mime_type", None) or getattr(item, "mimeType", None) or "image/jpeg")
            return mime, str(item.data)
    return None


def _extract_preview_design(tool_log: list[dict[str, Any]]) -> str | None:
    for item in reversed(tool_log):
        res = item.get("result") or {}
        if item["tool"] in ("make_design", "edit_design") and res.get("ok") and res.get("design"):
            return str(res["design"])
        if item["tool"] == "designs" and res.get("ok") and res.get("preview_ready"):
            shown = res.get("shown") or {}
            if shown.get("name"):
                return str(shown["name"])
    return None


def _extract_preview_options(tool_log: list[dict[str, Any]]) -> list[str]:
    """The pictures the newest design of this turn offers to pick from (none when it came as one)."""
    for item in reversed(tool_log):
        res = item.get("result") or {}
        if item["tool"] == "make_design" and res.get("ok"):
            options = [str(name) for name in res.get("options") or []]
            return options if len(options) > 1 else []
    return []


def _designs_in(tool_log: list[dict[str, Any]]) -> set[str]:
    """Every design these tool answers name."""
    names: set[str] = set()
    for item in tool_log:
        res = item.get("result") or {}
        if item["tool"] == "designs":
            names |= {str(d["name"]) for d in [*(res.get("designs") or []), res.get("shown") or {}] if d.get("name")}
        elif item["tool"] == "make_design":
            names |= {str(name) for name in [*(res.get("options") or []), res.get("design")] if name}
    return names


def _named_in(reply: str, designs: set[str]) -> list[str]:
    """The designs a reply names, in its own order. One's name may begin another's ("...-heart", "...-heart-2")."""
    longest_first = "|".join(re.escape(name) for name in sorted(designs, key=len, reverse=True))
    found = re.findall(rf"(?<![\w-])(?:{longest_first})(?![\w-])", reply) if designs else []
    return list(dict.fromkeys(found))


def _extract_snapshot_url(tool_log: list[dict[str, Any]]) -> str | None:
    for item in reversed(tool_log):
        if item.get("snapshot_url"):
            return str(item["snapshot_url"])
    return None
