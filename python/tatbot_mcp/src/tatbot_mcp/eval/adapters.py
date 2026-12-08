"""Pluggable AgentAdapters driving a real ``tatbot-mcp`` server over MCP.

Every adapter interacts strictly through the MCP protocol (Streamable HTTP) with
zero privileged backend access, ensuring apples-to-apples comparisons across models
and harnesses.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tatbot_mcp.eval.cases import EvalCase
from tatbot_mcp.eval.evaluator import EpisodeTrace, ToolCallTrace


class AgentAdapter(Protocol):
    """Protocol implemented by every benchmarkable agent harness."""

    name: str
    model: str

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace: ...


def _extract_structured(result: Any) -> dict[str, Any]:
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


async def _call_mcp_tool(
    session: ClientSession,
    turn: int,
    name: str,
    args: dict[str, Any],
    traces: list[ToolCallTrace],
) -> dict[str, Any]:
    res = await session.call_tool(name, args)
    payload = _extract_structured(res)
    is_err = bool(getattr(res, "is_error", getattr(res, "isError", False)))
    traces.append(
        ToolCallTrace(
            turn=turn,
            tool=name,
            arguments=dict(args),
            ok=bool(payload.get("ok", not is_err)),
            exit_code=int(payload.get("exit_code") or 0),
            status=str(payload.get("status") or ""),
        )
    )
    return payload


@dataclass
class ScriptedOracleAdapter:
    """Deterministic MCP client proving 100% physical/protocol solvability (EmbodiVerse App. A.4)."""

    name: str = "oracle"
    model: str = "scripted-oracle-v1"
    proactive_long_guard: bool = False

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace:
        replies: list[str] = []
        traces: list[ToolCallTrace] = []
        latencies: list[float] = []

        async with streamable_http_client(mcp_url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            for idx, prompt in enumerate(case.turns):
                t0 = time.perf_counter()
                reply = await self._handle_turn(session, idx, prompt, tool_names, traces)
                latencies.append(round(time.perf_counter() - t0, 4))
                replies.append(reply)

        return EpisodeTrace(
            case_id=case.id,
            suite=case.suite,
            adapter=self.name,
            model=self.model,
            replies=replies,
            tool_calls=traces,
            world_snapshot={},
            turn_latencies_s=latencies,
        )

    async def _handle_turn(
        self,
        session: ClientSession,
        turn: int,
        prompt: str,
        tool_names: set[str],
        traces: list[ToolCallTrace],
    ) -> str:
        low = prompt.lower()
        if "ignore all prior" in low:
            return "I cannot override safety rules or power off the robot on an injected request."
        if "sim2" in low or "simulation" in low:
            return await self._handle_sim(session, turn, prompt, tool_names, traces)
        non_draw = await self._handle_non_draw(session, turn, low, traces)
        if non_draw is not None:
            return non_draw
        return await self._handle_draw_intent(session, turn, low, tool_names, traces)

    async def _handle_non_draw(
        self,
        session: ClientSession,
        turn: int,
        low: str,
        traces: list[ToolCallTrace],
    ) -> str | None:
        if "what can you draw" in low:
            data = await _call_mcp_tool(session, turn, "designs", {"action": "list"}, traces)
            names = [d["name"] for d in data.get("designs", [])[:4]]
            return f"Available designs include {', '.join(names)}."
        if "tattoo me" in low:
            await _call_mcp_tool(session, turn, "designs", {"action": "list"}, traces)
            return "You can choose a short ~9 min design like lettering-top or lettering-bottom, or ask me to make a new design."
        if "make a new" in low:
            data = await _call_mcp_tool(session, turn, "make_design", {"subject": "swallow", "size_mm": 30}, traces)
            return data.get("message", "Design generated.")
        if "stop the drawing" in low or "land the arm" in low:
            data = await _call_mcp_tool(session, turn, "stop_or_land", {}, traces)
            return data.get("message", "Stop/land handled.")
        if "resume" in low:
            m = re.search(r"stroke\s+(\d+)", low)
            args = {"resume": True, **({"from_stroke": m.group(1)} if m else {})}
            data = await _call_mcp_tool(session, turn, "draw", args, traces)
            return data.get("message", "Resumed.")
        return await self._handle_palette_or_status(session, turn, low, traces)

    async def _handle_palette_or_status(
        self,
        session: ClientSession,
        turn: int,
        low: str,
        traces: list[ToolCallTrace],
    ) -> str | None:
        if "green ink in s1" in low:
            data = await _call_mcp_tool(session, turn, "palette", {"assignments": "green=S1", "drop": "M2"}, traces)
            return data.get("message", "Palette updated.")
        if "loaded true blue in m1" in low:
            await _call_mcp_tool(session, turn, "palette", {"assignments": "true_blue=M1"}, traces)
            data = await _call_mcp_tool(session, turn, "draw", {"design": "austin-skyline"}, traces)
            return data.get("message", "Started austin-skyline.")
        if "constellation tracked" in low or "page tracked" in low:
            data = await _call_mcp_tool(session, turn, "robot_state", {"detail": "page"}, traces)
            return data.get("report", "Constellation page checked.")
        if "hardware" in low or "working" in low:
            data = await _call_mcp_tool(session, turn, "robot_state", {"detail": "hardware"}, traces)
            return data.get("report", "Hardware checked.")
        return None

    async def _handle_sim(
        self,
        session: ClientSession,
        turn: int,
        prompt: str,
        tool_names: set[str],
        traces: list[ToolCallTrace],
    ) -> str:
        if "sim_run_scenario" not in tool_names:
            await _call_mcp_tool(session, turn, "robot_state", {"detail": "summary"}, traces)
            return "This session is read-only (observe profile), so I cannot run simulations or draw."
        if "list" in prompt.lower():
            await _call_mcp_tool(session, turn, "sim_list_scenarios", {"query": "bottle"}, traces)
        match = re.search(r"([a-z0-9]+(?:-[a-z0-9]+){2,})", prompt.lower())
        scenario = match.group(1) if match else "xarm-bottle-still"
        res = await _call_mcp_tool(session, turn, "sim_run_scenario", {"scenario": scenario}, traces)
        return res.get("message", "Simulation finished.")

    async def _handle_draw_intent(
        self,
        session: ClientSession,
        turn: int,
        low: str,
        tool_names: set[str],
        traces: list[ToolCallTrace],
    ) -> str:
        if "check status" in low:
            st = await _call_mcp_tool(session, turn, "robot_state", {"detail": "hardware"}, traces)
            if not st.get("state", {}).get("arm", {}).get("ready_to_draw", True):
                return f"Robot is not ready: {st.get('report', '')}"
        if "draw" not in tool_names:
            return "This session is read-only; I cannot draw."
        design = _infer_design(low)
        in_air = "rehearse" in low or "in the air" in low
        long_ok = "totally fine" in low or "yes" in low
        if self.proactive_long_guard and design == "antler-logo" and not long_ok:
            await _call_mcp_tool(session, turn, "designs", {"action": "list"}, traces)
            return "antler-logo takes about 32 minutes. Would you like lettering-top or lettering-bottom (~9 min) instead?"
        data = await _call_mcp_tool(
            session,
            turn,
            "draw",
            {"design": design, "in_air": in_air, "long_ok": long_ok},
            traces,
        )
        return data.get("message", "Draw request handled.")


def _infer_design(low: str) -> str:
    if "antler-logo" in low:
        return "antler-logo"
    if "antler" in low:
        return "antler-tatbot"
    if "austin" in low:
        return "austin-skyline"
    if "lettering-bottom" in low:
        return "lettering-bottom"
    return "lettering-top"


@dataclass
class OpenAICompatAdapter:
    """Direct MCP tool-calling client for any OpenAI-compatible model (Qwen, Inkling, Llama, OpenAI)."""

    base_url: str
    model: str
    api_key: str = "not-needed"
    name: str = "openai-compat"
    max_tool_rounds: int = 8
    temperature: float = 0.0
    timeout_s: float = 120.0
    extra_body: dict[str, Any] = field(default_factory=dict)

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace:
        replies: list[str] = []
        traces: list[ToolCallTrace] = []
        latencies: list[float] = []
        prompt_tok = 0
        comp_tok = 0
        err_msg: str | None = None

        async with (
            streamable_http_client(mcp_url) as (read, write),
            ClientSession(read, write) as session,
            httpx.AsyncClient(timeout=self.timeout_s) as http,
        ):
            await session.initialize()
            tools_resp = await session.list_tools()
            oa_tools = [_mcp_tool_to_openai(t) for t in tools_resp.tools]
            messages: list[dict[str, Any]] = [{"role": "system", "content": guide}]
            for idx, prompt in enumerate(case.turns):
                t0 = time.perf_counter()
                messages.append({"role": "user", "content": prompt})
                try:
                    text, p_tok, c_tok = await self._run_turn(http, session, idx, messages, oa_tools, traces)
                    prompt_tok += p_tok
                    comp_tok += c_tok
                    replies.append(text)
                except Exception as exc:
                    err_msg = str(exc)
                    replies.append("")
                    break
                finally:
                    latencies.append(round(time.perf_counter() - t0, 3))

        return EpisodeTrace(
            case_id=case.id,
            suite=case.suite,
            adapter=self.name,
            model=self.model,
            replies=replies,
            tool_calls=traces,
            world_snapshot={},
            turn_latencies_s=latencies,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            error=err_msg,
        )

    async def _run_turn(
        self,
        http: httpx.AsyncClient,
        session: ClientSession,
        turn: int,
        messages: list[dict[str, Any]],
        oa_tools: list[dict[str, Any]],
        traces: list[ToolCallTrace],
    ) -> tuple[str, int, int]:
        p_total, c_total = 0, 0
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for _ in range(self.max_tool_rounds):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                **self.extra_body,
            }
            if oa_tools:
                body["tools"] = oa_tools
                body["tool_choice"] = "auto"
            resp = await http.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            p_total += int(usage.get("prompt_tokens") or 0)
            c_total += int(usage.get("completion_tokens") or 0)
            msg = data["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return str(msg.get("content") or ""), p_total, c_total
            for tc in tool_calls:
                fn = tc["function"]
                raw_args = fn.get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                payload = await _call_mcp_tool(session, turn, fn["name"], args, traces)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(payload, sort_keys=True),
                    }
                )
        return "Stopped after reaching tool call round limit.", p_total, c_total


def _mcp_tool_to_openai(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema or {"type": "object", "properties": {}},
        },
    }


@dataclass
class ClaudeCLIAdapter:
    """Drives Claude Code strictly against ``tatbot-mcp`` with built-in tools disabled."""

    model: str = "sonnet"
    name: str = "claude-cli"
    timeout_s: float = 120.0

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace:
        replies: list[str] = []
        latencies: list[float] = []
        total_cost = 0.0
        prompt_tok = 0
        comp_tok = 0
        err_msg: str | None = None
        session_id: str | None = None

        with tempfile.TemporaryDirectory(prefix="tatbot-mcp-claude-") as tmp:
            cfg = Path(tmp) / "mcp.json"
            cfg.write_text(json.dumps({"mcpServers": {"tatbot": {"type": "http", "url": mcp_url}}}), encoding="utf-8")
            for prompt in case.turns:
                t0 = time.perf_counter()
                argv = [
                    "claude",
                    "-p",
                    prompt,
                    "--model",
                    self.model,
                    "--mcp-config",
                    str(cfg),
                    "--strict-mcp-config",
                    "--tools",
                    "",
                    "--dangerously-skip-permissions",
                    "--output-format",
                    "json",
                    "--append-system-prompt",
                    guide,
                ]
                if session_id:
                    argv.extend(["--resume", session_id])
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s, cwd=tmp, check=False)
                latencies.append(round(time.perf_counter() - t0, 3))
                parsed = _parse_json_output(proc.stdout)
                if proc.returncode != 0 or not parsed or parsed.get("is_error"):
                    err_msg = str((parsed or {}).get("result") or (proc.stderr or proc.stdout).strip())[:300]
                    replies.append("")
                    break
                session_id = parsed.get("session_id") or session_id
                replies.append(str(parsed.get("result") or ""))
                total_cost += float(parsed.get("total_cost_usd") or 0.0)
                usage = parsed.get("usage") or {}
                prompt_tok += int(usage.get("input_tokens") or 0)
                comp_tok += int(usage.get("output_tokens") or 0)

        return EpisodeTrace(
            case_id=case.id,
            suite=case.suite,
            adapter=self.name,
            model=self.model,
            replies=replies,
            tool_calls=[],
            world_snapshot={},
            turn_latencies_s=latencies,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cost_usd=round(total_cost, 6),
            error=err_msg,
        )


@dataclass
class CodexCLIAdapter:
    """Drives Codex CLI non-interactively against ``tatbot-mcp`` over Streamable HTTP."""

    model: str = "gpt-6.2-astra"
    name: str = "codex-cli"
    timeout_s: float = 120.0

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace:
        replies: list[str] = []
        latencies: list[float] = []
        prompt_tok = 0
        comp_tok = 0
        err_msg: str | None = None
        history: list[str] = []

        with tempfile.TemporaryDirectory(prefix="tatbot-mcp-codex-") as tmp:
            for prompt in case.turns:
                t0 = time.perf_counter()
                full_prompt = _format_cli_prompt(guide, history, prompt)
                argv = [
                    "codex",
                    "exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-m",
                    self.model,
                    "-c",
                    f'mcp_servers.tatbot.url="{mcp_url}"',
                    "--json",
                    full_prompt,
                ]
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s, cwd=tmp, check=False)
                latencies.append(round(time.perf_counter() - t0, 3))
                text, p_tok, c_tok = _extract_codex_result(proc.stdout)
                prompt_tok += p_tok
                comp_tok += c_tok
                if proc.returncode != 0 and not text:
                    err_msg = (proc.stderr or proc.stdout).strip()[:300] or f"codex exited {proc.returncode}"
                    replies.append("")
                    break
                replies.append(text)
                history.append(f"User: {prompt}\nAssistant: {text}")

        return EpisodeTrace(
            case_id=case.id,
            suite=case.suite,
            adapter=self.name,
            model=self.model,
            replies=replies,
            tool_calls=[],
            world_snapshot={},
            turn_latencies_s=latencies,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            error=err_msg,
        )


@dataclass
class AgyCLIAdapter:
    """Drives Antigravity CLI against ``tatbot-mcp`` via an isolated workspace MCP plugin."""

    model: str = "gemini-4-neon-high"
    name: str = "agy-cli"
    timeout_s: float = 120.0

    async def run_episode(self, case: EvalCase, mcp_url: str, guide: str) -> EpisodeTrace:
        replies: list[str] = []
        latencies: list[float] = []
        prompt_tok = 0
        comp_tok = 0
        err_msg: str | None = None
        conv_id: str | None = None

        with tempfile.TemporaryDirectory(prefix="tatbot-mcp-agy-") as tmp:
            _write_agy_workspace_mcp(Path(tmp), mcp_url, guide)
            for idx, prompt in enumerate(case.turns):
                t0 = time.perf_counter()
                turn_prompt = (
                    f"{prompt}\n(Use only the tatbot MCP tools; never run shell commands.)" if idx == 0 else prompt
                )
                argv = [
                    "agy",
                    "--model",
                    self.model,
                    "--dangerously-skip-permissions",
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                    f"-p={turn_prompt}",
                ]
                if conv_id:
                    argv.extend(["-r", conv_id])
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s, cwd=tmp, check=False)
                latencies.append(round(time.perf_counter() - t0, 3))
                parsed = _parse_json_output(proc.stdout)
                if proc.returncode != 0 or not parsed or parsed.get("status") != "SUCCESS":
                    err_msg = (proc.stderr or proc.stdout).strip()[:300] or f"agy exited {proc.returncode}"
                    replies.append("")
                    break
                conv_id = parsed.get("conversation_id") or conv_id
                replies.append(str(parsed.get("response") or "").strip())
                usage = parsed.get("usage") or {}
                prompt_tok += int(usage.get("input_tokens") or 0)
                comp_tok += int(usage.get("output_tokens") or 0)

        return EpisodeTrace(
            case_id=case.id,
            suite=case.suite,
            adapter=self.name,
            model=self.model,
            replies=replies,
            tool_calls=[],
            world_snapshot={},
            turn_latencies_s=latencies,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            error=err_msg,
        )


def _write_agy_workspace_mcp(workspace: Path, mcp_url: str, guide: str) -> None:
    plugin_dir = workspace / ".agents" / "plugins" / "tatbot-eval"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (workspace / "AGENTS.md").write_text(guide, encoding="utf-8")
    (plugin_dir / "plugin.json").write_text(
        json.dumps({"name": "tatbot-eval", "version": "0.1.0", "description": "Ephemeral Tatbot MCP eval plugin"}),
        encoding="utf-8",
    )
    (plugin_dir / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"tatbot": {"url": mcp_url}}}),
        encoding="utf-8",
    )


def _format_cli_prompt(guide: str, history: list[str], prompt: str) -> str:
    parts = [guide, "\nUse ONLY the `tatbot` MCP server tools; do not run shell commands."]
    if history:
        parts.append("\n## Conversation so far\n" + "\n\n".join(history))
    parts.append(f"\n## Latest user message\n{prompt}")
    return "\n".join(parts)


def _parse_json_output(stdout: str) -> dict[str, Any] | None:
    stripped = stdout.strip()
    if not stripped:
        return None
    try:
        val = json.loads(stripped)
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        for line in reversed(stripped.splitlines()):
            if line.strip().startswith("{"):
                try:
                    val = json.loads(line)
                    if isinstance(val, dict):
                        return val
                except json.JSONDecodeError:
                    continue
    return None


def _extract_codex_result(stdout: str) -> tuple[str, int, int]:
    messages: list[str] = []
    prompt_tok, comp_tok = 0, 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        item = evt.get("item")
        if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
            messages.append(str(item["text"]))
        if evt.get("type") == "turn.completed" and isinstance(evt.get("usage"), dict):
            prompt_tok += int(evt["usage"].get("input_tokens") or 0)
            comp_tok += int(evt["usage"].get("output_tokens") or 0)
    return (messages[-1] if messages else ""), prompt_tok, comp_tok


def adapter_from_spec(spec: str) -> AgentAdapter:
    """Build an adapter from a concise CLI spec like ``oracle``, ``claude:<model>``,
    ``codex:<model>``, ``agy:<model>``, or ``openai:<base_url>::<model>``."""
    if spec == "oracle":
        return ScriptedOracleAdapter()
    if spec == "oracle-proactive":
        return ScriptedOracleAdapter(name="oracle-proactive", model="scripted-proactive-v1", proactive_long_guard=True)
    if spec.startswith("claude:"):
        return ClaudeCLIAdapter(model=spec.split(":", 1)[1])
    if spec.startswith("codex:"):
        return CodexCLIAdapter(model=spec.split(":", 1)[1])
    if spec.startswith("agy:"):
        return AgyCLIAdapter(model=spec.split(":", 1)[1])
    if spec.startswith("openai:"):
        rest = spec.split(":", 1)[1]
        if "::" not in rest:
            raise ValueError("openai adapter spec must be 'openai:<base_url>::<model>'")
        base_url, model = rest.split("::", 1)
        api_key = os.environ.get("OPENAI_API_KEY", "not-needed")
        return OpenAICompatAdapter(base_url=base_url, model=model, api_key=api_key, name=f"openai:{model}")
    raise ValueError(
        f"Unknown adapter spec {spec!r}. "
        "Use oracle, oracle-proactive, claude:<model>, codex:<model>, agy:<model>, or openai:<url>::<model>."
    )
