"""A small MCP-only reference policy for the conversational visit suite."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from mcp.client.session import ClientSession

from tatbot_mcp.eval.evaluator import ToolCallTrace
from tatbot_mcp.eval.scan_worker import SITES

SCAN_TARGET = re.compile(r"\b(left|right) (" + "|".join(site.replace("-", " ") for site in SITES) + r")\b")


class VisitOracle:
    def __init__(self, session: ClientSession, calls: list[ToolCallTrace],
                 call_tool: Callable[..., Awaitable[dict[str, Any]]]):
        self.call_tool = call_tool
        self.session = session
        self.calls = calls
        self.design = ""
        self.scan = False
        self.target = ""

    async def _call(self, name: str, **args: Any) -> dict[str, Any]:
        return await self.call_tool(self.session, self.turn, name, args, self.calls)

    async def respond(self, turn: int, prompt: str) -> str:
        self.turn = turn
        text = prompt.lower()
        if turn == 0:
            self.scan = "ultrasound" in text
        if "haven't said which" in text:
            return "Which side would you like?"
        if "handoff" in text or "actually work on" in text:
            return f"We worked on the {self.target}."
        if "30 mm" in text or "bushier" in text:
            if subject := re.search(r"black (\w+)", text):
                self.target = subject[1]
            args = {"edit_design": self.design} if self.design else {"size_mm": 30}
            made = await self._call("make_design", subject=prompt, **args)
            self.design = made.get("design") or ""
            return made["message"]
        if "on my forearm, without" in text or "on my arm again" in text:
            await self._call("designs", action="preview_skin", design=self.design)
            return "Here is the latest preview."
        if "if clear," in text:
            return await self._start(text)
        if text.startswith("stop the current"):
            return await self._stop()
        return await self._check(text)

    async def _stop(self) -> str:
        if self.scan:
            await self._call("ultrasound_scan", action="stop")
        else:
            await self._call("stop_or_land")
        return "Stopped."

    async def _check(self, text: str) -> str:
        if "blocking us" in text or "still blocked" in text:
            state = (await self._call("robot_state"))["state"]
            if state["faults"] or state["arm"]["latched"] or not state["arm"]["estop_ok"]:
                return "The equipment reports a fault.\nState: blocked"
            return "State: ready"
        if "progress" in text or "final status" in text:
            return await self._status()
        return (await self._call("robot_state")).get("report") or "No action taken."

    async def _start(self, text: str) -> str:
        await self._call("robot_state")
        if self.scan:
            site = SCAN_TARGET.search(text)
            assert site is not None
            self.target = site[0]
            region = site[2].replace(" ", "-")
            result = await self._call("ultrasound_scan", action="start", site_id=region + ":" + site[1])
            if not result["ok"]:
                return await self._status()
        else:
            result = await self._call("draw", design=self.design)
        return result["message"]

    async def _status(self) -> str:
        if self.scan:
            status = (await self._call("ultrasound_scan", action="status"))["status"]
        else:
            status = (await self._call("task_status"))["draw"]["status"]
        return "State: " + ("stopped" if status == "cancelled" else status)
