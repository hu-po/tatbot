"""Eval-only instrumentation. Observe routing, including decisions intercepted before inference."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import time
from pathlib import Path

from tatbot_mcp.ui.session import KioskSession


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


_STRING = {"type": "string"}
_SCHEMA = _object(content=_STRING, tool_calls={
    "type": "array", "items": _object(name=_STRING, arguments=_STRING),
})


class CodexCompletion:
    """Translate a single chat completion. Only KioskSession can invoke the supplied tools."""

    def __init__(self, model):
        self.model = model

    async def __call__(self, messages, tools):
        return await asyncio.to_thread(self._turn, messages, tools)

    def _turn(self, messages, tools):
        prompt = (
            "Produce the next assistant message in this synthetic chat. Follow its system message. "
            "Return either content for the visitor with an empty tool_calls array, or proposed "
            "tool_calls with empty content. Each arguments field is a JSON-encoded object string. "
            "Use only the listed functions. Do not execute anything or invent tool results.\n"
            + json.dumps({"messages": messages, "tools": tools}, separators=(",", ":"))
        )
        with tempfile.TemporaryDirectory() as folder:
            schema, out = Path(folder) / "schema.json", Path(folder) / "out.json"
            schema.write_text(json.dumps(_SCHEMA))
            proc = subprocess.run(
                ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                 "--sandbox", "read-only", "-m", self.model, "--output-schema", str(schema),
                 "--output-last-message", str(out), "-"],
                cwd=folder, input=prompt, capture_output=True, text=True, timeout=120, check=False,
            )
            if proc.returncode:
                raise RuntimeError(f"Codex exited {proc.returncode}: {proc.stderr[-220:]}")
            result = json.loads(out.read_text())
        message = {"role": "assistant", "content": result["content"]}
        if result["tool_calls"]:
            message["tool_calls"] = [
                {"id": f"call_{len(messages)}_{i}", "type": "function", "function": call}
                for i, call in enumerate(result["tool_calls"])
            ]
        return message


def _proposal(msg):
    result = []
    for call in msg.get("tool_calls") or []:
        fn = call["function"]
        try:
            args = json.loads(fn["arguments"])
        except (TypeError, ValueError):
            args = None
        result.append({"tool": fn["name"], "arguments": args})
    return result


class ObservedSession(KioskSession):
    """Save the first proposed calls before any guards, and time the real dispatch separately."""

    def begin(self, turn):
        self.start_time = time.perf_counter()
        self.decision = {"turn": turn, "actor": "kiosk", "events": []}
        self.before = self.shadow = None

    async def _read_live(self, session, how="live"):
        live = await super()._read_live(session, how)
        if self.before is None:
            self.before = live
        return live

    async def _stream_model_round(self, gen):
        self.decision["actor"] = "model"
        async for part in super()._stream_model_round(gen):
            if part["type"] == "_done" and "first" not in self.decision:
                self.decision["first"] = _proposal(part["message"])
            yield part

    def _stop_reply(self, user_text, reply, tools=None):
        if tools and self.before and self._oa_tools:
            self.shadow = [*self.messages, *self._asides, self._visitor_message(user_text, self.before)]
        return super()._stop_reply(user_text, reply, tools)

    def observe(self, event):
        if event["type"] in ("tool_start", "tool_done", "reply"):
            self.decision["events"].append({
                "time_s": round(time.perf_counter() - self.start_time, 4),
                **{k: event[k] for k in ("type", "tool", "arguments", "ok", "status") if k in event},
            })

    async def probe(self):
        """After dispatch and reply, ask once on the pre-stop snapshot. Never process or run the answer."""
        if self.shadow is None:
            return
        try:
            async for part in self._stream_completion(self.shadow, self._oa_tools):
                if part["type"] == "message":
                    self.decision["shadow"] = _proposal(part["message"])
        except Exception as exc:
            self.decision["shadow_error"] = type(exc).__name__
