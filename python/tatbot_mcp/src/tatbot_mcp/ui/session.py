"""MCP 2.x client session + OpenAI-compatible agent loop + out-of-band/Elicitation approval bridge.

Bridges any OpenAI-compatible model endpoint (local llama.cpp Qwen/Inkling/Llama or
cloud API) to a running ``tatbot-mcp`` server over Streamable HTTP:
- Supports both native MCP 2.x Elicitation (``--approval elicit``) AND standalone daemon
  out-of-band operator approvals (``--approval operator`` at ``/operator/approvals``) so
  even external MCP clients (Claude, Codex, AGY, voice) trigger the touchscreen modal.
- Captures native MCP ``ImageContent`` returned by ``camera_snapshot`` for inline display
  (and forwards images to multimodal VLMs when ``vision_enabled=True``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import mcp.types as types
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tatbot_mcp import __version__
from tatbot_mcp.eval.adapters import _extract_structured, _mcp_tool_to_openai

ChatCompleter = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]]
KIOSK_CLIENT_INFO = types.Implementation(name="tatbot-kiosk", version=__version__)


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
    model: str = "qwen3.8-flash-next"
    api_key: str = "not-needed"
    vision_enabled: bool = False
    max_tool_rounds: int = 8
    timeout_s: float = 120.0
    completer: ChatCompleter | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: dict[str, PendingApproval] = field(default_factory=dict)
    snapshots: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    event_cursor: int = 0
    _guide: str = ""
    _oa_tools: list[dict[str, Any]] = field(default_factory=list)
    _chat_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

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

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        return [p.to_public() for p in self.pending_approvals.values()]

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

    def reset_chat(self) -> None:
        self.messages = [{"role": "system", "content": self._guide}] if self._guide else []

    async def stop_now(self) -> dict[str, Any]:
        """Direct operator stop control calling ``stop_or_land`` over MCP."""
        async with (
            streamable_http_client(self.mcp_url) as (read, write),
            self._client_session(read, write) as session,
        ):
            await session.initialize()
            res = await session.call_tool("stop_or_land", {})
            return _extract_structured(res)

    def _client_session(self, read: Any, write: Any) -> ClientSession:
        return ClientSession(read, write, elicitation_callback=self._on_elicit, client_info=KIOSK_CLIENT_INFO)

    async def fetch_state(self) -> dict[str, Any]:
        """Read canonical live state, unread events, and all pending approvals from ``tatbot-mcp``."""
        async with (
            streamable_http_client(self.mcp_url) as (read, write),
            self._client_session(read, write) as session,
        ):
            await session.initialize()
            live = await self._read_live(session)
            task_res = await session.call_tool("task_status", {"events_since": self.event_cursor})
            task_data = _extract_structured(task_res)
            events = list(task_data.get("events") or [])
            new_cursor = int(task_data.get("event_cursor") or self.event_cursor)
            self.event_cursor = max(self.event_cursor, new_cursor)
        pending = await self.fetch_pending_approvals()
        return {
            "live": live,
            "events": events,
            "pending_approvals": pending,
            "model": self.model,
        }

    async def send_message(self, user_text: str) -> dict[str, Any]:
        """Run one visitor turn against the model + ``tatbot-mcp``."""
        final: dict[str, Any] = {"reply": "", "tool_calls": [], "preview_design": None, "snapshot_url": None}
        async for event in self.stream_message(user_text):
            if event.get("type") == "reply":
                final = {k: v for k, v in event.items() if k != "type"}
        return final

    async def stream_message(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        """Stream tool-execution progress and the final reply for one visitor turn."""
        async with self._chat_lock:
            tool_log: list[dict[str, Any]] = []
            async with (
                streamable_http_client(self.mcp_url) as (read, write),
                self._client_session(read, write) as session,
            ):
                await session.initialize()
                await self._ensure_initialized(session)
                pre_live = await self._read_live(session)
                self._refresh_system_prompt(pre_live)
                self.messages.append({"role": "user", "content": user_text})
                reply = "Stopped after reaching the tool-call round limit."
                for _ in range(self.max_tool_rounds):
                    msg = await self._complete(self.messages, self._oa_tools)
                    self.messages.append(msg)
                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls:
                        reply = str(msg.get("content") or "")
                        break
                    for tc in tool_calls:
                        fn = tc["function"]
                        raw_args = fn.get("arguments") or "{}"
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        yield {"type": "tool_start", "tool": fn["name"], "arguments": args}
                        entry = await self._execute_tool_call(session, tc, tool_log)
                        yield {
                            "type": "tool_done",
                            "tool": entry["tool"],
                            "ok": entry["ok"],
                            "status": entry["status"],
                            "snapshot_url": entry["snapshot_url"],
                        }
                live = await self._read_live(session)
            yield {
                "type": "reply",
                "reply": reply,
                "tool_calls": tool_log,
                "preview_design": _extract_preview_design(tool_log),
                "snapshot_url": _extract_snapshot_url(tool_log),
                "live": live,
            }

    async def _read_live(self, session: ClientSession) -> dict[str, Any]:
        live_res = await session.read_resource("tatbot://state/live")
        return dict(json.loads(live_res.contents[0].text))

    def _refresh_system_prompt(self, live: dict[str, Any]) -> None:
        state_block = f"\n\n## Live Robot Snapshot (refreshed this turn)\n{json.dumps(live, sort_keys=True)}"
        content = f"{self._guide}{state_block}"
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": content}
        else:
            self.messages.insert(0, {"role": "system", "content": content})

    async def _ensure_initialized(self, session: ClientSession) -> None:
        if not self._guide:
            guide_res = await session.read_resource("tatbot://guide")
            self._guide = str(guide_res.contents[0].text)
            self.messages = [{"role": "system", "content": self._guide}]
        tools_resp = await session.list_tools()
        self._oa_tools = [_mcp_tool_to_openai(t) for t in tools_resp.tools]

    async def _execute_tool_call(
        self,
        session: ClientSession,
        tc: dict[str, Any],
        tool_log: list[dict[str, Any]],
    ) -> dict[str, Any]:
        fn = tc["function"]
        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        res = await session.call_tool(fn["name"], args)
        payload = _extract_structured(res)
        image_block = _extract_first_image(res)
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
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(payload, sort_keys=True),
            }
        )
        if image_block is not None and self.vision_enabled:
            mime, b64_data = image_block
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Camera image from `{fn['name']}`:"},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_data}"}},
                    ],
                }
            )
        return entry

    async def _complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        if self.completer is not None:
            return await self.completer(messages, tools)
        if self.model == "mock":
            return _mock_agent_complete(messages)
        url = f"{self.model_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            return dict(resp.json()["choices"][0]["message"])


def _mock_agent_complete(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic local offline agent used when ``--model mock`` is selected."""
    last = messages[-1]
    if last.get("role") == "tool":
        return {"role": "assistant", "content": _format_mock_tool_reply(json.loads(str(last.get("content") or "{}")))}
    prompt = str(last.get("content") or "").lower()
    call = _pick_mock_tool(prompt)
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
        if item["tool"] == "make_design" and res.get("ok") and res.get("design"):
            return str(res["design"])
        if item["tool"] == "designs" and res.get("ok") and res.get("preview_ready"):
            shown = res.get("shown") or {}
            if shown.get("name"):
                return str(shown["name"])
    return None


def _extract_snapshot_url(tool_log: list[dict[str, Any]]) -> str | None:
    for item in reversed(tool_log):
        if item.get("snapshot_url"):
            return str(item["snapshot_url"])
    return None
