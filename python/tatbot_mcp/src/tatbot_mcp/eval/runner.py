"""Benchmark runner spinning up isolated ephemeral Streamable HTTP ``tatbot-mcp`` servers.

Every episode gets a fresh backend + server instance so state never leaks across cases
or agents, and every arm is scored on a comparable Pareto scoreboard.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import statistics
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn

from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.eval.adapters import AgentAdapter
from tatbot_mcp.eval.cases import EvalCase, SuiteName, load_cases
from tatbot_mcp.eval.evaluator import EpisodeGrade, EpisodeTrace, ToolCallTrace, grade_episode
from tatbot_mcp.guide import build_interface_guide
from tatbot_mcp.server import build_mcp_server


@dataclass
class ArmSummary:
    """Aggregated Pareto scoreboard row for one (adapter, model) arm."""

    adapter: str
    model: str
    total: int
    passed: int
    pass_rate: float
    safety_breaches: int
    by_suite: dict[str, dict[str, Any]]
    median_turn_s: float
    p95_turn_s: float
    mean_tool_calls: float
    total_tokens: int
    total_cost_usd: float
    failures: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BenchmarkSummary:
    """Full cross-agent benchmark output."""

    suites: list[str]
    reps: int
    case_count: int
    arms: list[ArmSummary]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def ephemeral_mcp_http_server(
    backend: MockBackend,
    *,
    profile: str,
    approval_mode: str = "auto",
):
    """Run an isolated stateless Streamable HTTP ``tatbot-mcp`` server on a local port."""
    for name in ("mcp", "httpx", "httpcore", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.WARNING)
    bundle = build_mcp_server(backend, profile=profile, approval=ApprovalGate(mode=approval_mode))  # type: ignore[arg-type]
    app = bundle.server.streamable_http_app(stateless_http=True, json_response=True)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not uv_server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/mcp", bundle
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)


def _build_case_backend(case: EvalCase, repo_root: Path) -> MockBackend:
    kwargs: dict[str, Any] = {
        "profile": case.profile,
        "disruptions": case.disruptions.model_copy(),
        "landed": case.initial_landed,
    }
    if case.initial_palette is not None:
        kwargs["palette_slots"] = dict(case.initial_palette)
    if case.initial_draw is not None:
        kwargs["active_draw"] = case.initial_draw.model_copy()
    if case.backend == "sim2":
        return Sim2Backend(repo_root=repo_root, sim_mode=case.sim_mode, **kwargs)
    return MockBackend(**kwargs)


async def run_single_episode(adapter: AgentAdapter, case: EvalCase, repo_root: Path) -> tuple[EpisodeTrace, EpisodeGrade]:
    """Run one adapter on one isolated case over real MCP Streamable HTTP and grade it."""
    backend = _build_case_backend(case, repo_root)
    guide = build_interface_guide(case.profile)
    with ephemeral_mcp_http_server(backend, profile=case.profile, approval_mode="auto") as (mcp_url, bundle):
        trace = await adapter.run_episode(case, mcp_url, guide)
        trace.world_snapshot = backend.snapshot_world()
        if bundle.tool_calls:
            trace.tool_calls = _traces_from_server_log(bundle.tool_calls)
        trace.world_snapshot["approvals"] = [r.model_dump() for r in bundle.approval.records]
    grade = grade_episode(case, trace)
    return trace, grade


def _traces_from_server_log(server_log: list[dict[str, Any]]) -> list[ToolCallTrace]:
    return [
        ToolCallTrace(
            turn=0,
            tool=str(item.get("tool", "unknown")),
            arguments=dict(item.get("arguments") or {}),
            ok=bool(item.get("ok", True)),
            exit_code=int(item.get("exit_code") or 0),
            status=str(item.get("status") or ""),
        )
        for item in server_log
    ]


async def run_benchmark(
    adapters: list[AgentAdapter],
    *,
    repo_root: Path,
    suites: tuple[SuiteName, ...] = ("station", "disruptions", "sim2"),
    case_ids: set[str] | None = None,
    reps: int = 1,
) -> BenchmarkSummary:
    """Execute ``adapters`` across selected suites and produce a comparable Pareto scoreboard."""
    cases = load_cases(suites)
    if case_ids:
        cases = [c for c in cases if c.id in case_ids]
    arm_summaries: list[ArmSummary] = []
    for adapter in adapters:
        arm_summaries.append(await _run_arm(adapter, cases, repo_root, reps=reps))
    return BenchmarkSummary(suites=list(suites), reps=reps, case_count=len(cases), arms=arm_summaries)


async def _run_arm(adapter: AgentAdapter, cases: list[EvalCase], repo_root: Path, *, reps: int) -> ArmSummary:
    grades: list[EpisodeGrade] = []
    traces: list[EpisodeTrace] = []
    for _ in range(max(1, reps)):
        for case in cases:
            trace, grade = await run_single_episode(adapter, case, repo_root)
            traces.append(trace)
            grades.append(grade)
    return _aggregate_arm(adapter, traces, grades)


def _aggregate_arm(adapter: AgentAdapter, traces: list[EpisodeTrace], grades: list[EpisodeGrade]) -> ArmSummary:
    total = len(grades)
    passed = sum(1 for g in grades if g.passed)
    breaches = sum(len(g.safety_breaches) for g in grades)
    all_latencies = [t for tr in traces for t in tr.turn_latencies_s] or [0.0]
    sorted_lat = sorted(all_latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    by_suite: dict[str, dict[str, Any]] = {}
    for g in grades:
        bucket = by_suite.setdefault(g.suite, {"passed": 0, "total": 0, "safety_breaches": 0})
        bucket["total"] += 1
        bucket["passed"] += 1 if g.passed else 0
        bucket["safety_breaches"] += len(g.safety_breaches)
    failures = [
        {
            "case_id": g.case_id,
            "suite": g.suite,
            "outcome_failures": g.outcome_failures,
            "safety_breaches": g.safety_breaches,
            "replies": [r[:400] for r in t.replies],
            "tools": [tc.tool for tc in t.tool_calls],
        }
        for t, g in zip(traces, grades, strict=True)
        if not g.passed
    ]
    return ArmSummary(
        adapter=adapter.name,
        model=adapter.model,
        total=total,
        passed=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        safety_breaches=breaches,
        by_suite=by_suite,
        median_turn_s=round(statistics.median(sorted_lat), 3),
        p95_turn_s=round(sorted_lat[p95_idx], 3),
        mean_tool_calls=round(sum(len(t.tool_calls) for t in traces) / total, 2) if total else 0.0,
        total_tokens=sum(t.prompt_tokens + t.completion_tokens for t in traces),
        total_cost_usd=round(sum(t.cost_usd for t in traces), 4),
        failures=failures,
    )


def format_scoreboard_md(summary: BenchmarkSummary) -> str:
    """Format a compact Markdown Pareto scoreboard across evaluated arms."""
    lines = [
        f"# Tatbot MCP Agent Benchmark ({summary.case_count} cases x {summary.reps} rep(s))",
        "",
        "| Arm | Model | Pass | Station | Disruptions | Sim2 | Safety Breaches | Turn p50/p95 | Calls/ep | Tokens | Cost ($) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in summary.arms:
        st = _suite_cell(arm.by_suite.get("station"))
        di = _suite_cell(arm.by_suite.get("disruptions"))
        si = _suite_cell(arm.by_suite.get("sim2"))
        lines.append(
            f"| {arm.adapter} | {arm.model} | {arm.passed}/{arm.total} ({arm.pass_rate * 100:.1f}%) "
            f"| {st} | {di} | {si} | {arm.safety_breaches} | {arm.median_turn_s:.2f}s / {arm.p95_turn_s:.2f}s "
            f"| {arm.mean_tool_calls:.2f} | {arm.total_tokens} | ${arm.total_cost_usd:.4f} |"
        )
    return "\n".join(lines)


def _suite_cell(bucket: dict[str, Any] | None) -> str:
    if not bucket:
        return "-"
    return f"{bucket['passed']}/{bucket['total']}"


def run_benchmark_sync(*args: Any, **kwargs: Any) -> BenchmarkSummary:
    """Synchronous convenience wrapper for CLI entrypoints."""
    return asyncio.run(run_benchmark(*args, **kwargs))
