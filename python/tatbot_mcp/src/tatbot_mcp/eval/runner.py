"""Benchmark runner spinning up isolated ephemeral Streamable HTTP ``tatbot-mcp`` servers.

Every episode gets a fresh backend + server instance so state never leaks across cases
or agents, and every arm is scored on a comparable Pareto scoreboard.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import statistics
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import uvicorn

from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backend import tool_kind_for
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.eval.adapters import AgentAdapter
from tatbot_mcp.eval.cases import EvalCase, SuiteName, load_cases
from tatbot_mcp.eval.evaluator import EpisodeGrade, EpisodeTrace, ToolCallTrace, VisitGrade, grade_episode
from tatbot_mcp.eval.guidance import GuidanceCase
from tatbot_mcp.eval.guidance_review import GUIDE, review_server
from tatbot_mcp.eval.poses import CONDITIONS, PoseBackend, Scene
from tatbot_mcp.eval.scans import LostAckBackend, ProbeComesOnBackend
from tatbot_mcp.eval.sim_scans import SimScanBackend
from tatbot_mcp.eval.visits import VisitCase, Visitor, sim_visit
from tatbot_mcp.server import build_mcp_server, operator_guide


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
    total_cost_usd: float | None
    median_first_text_s: float | None = None
    episodes: list[dict[str, Any]] = field(default_factory=list)  # every trace and its grade, to read or re-grade

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [e for e in self.episodes if not e["grade"]["passed"]]


@dataclass
class BenchmarkSummary:
    """Full cross-agent benchmark output."""

    suites: list[str]
    reps: int
    case_count: int
    arms: list[ArmSummary]
    pose_manifest: list[dict[str, Any]] = field(default_factory=list)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def serve_asgi(app: Any) -> Iterator[str]:
    """Serve ``app`` on a free local port from a background thread; yields its base URL."""
    for name in ("mcp", "httpx", "httpcore", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.WARNING)
    uv_server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=_free_port(), log_level="error"))
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not uv_server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{uv_server.config.port}"
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)


@contextmanager
def ephemeral_mcp_http_server(
    backend: MockBackend,
    *,
    profile: str,
    approval_mode: str = "auto",
):
    """Run an isolated stateless Streamable HTTP ``tatbot-mcp`` server on a local port."""
    bundle = build_mcp_server(backend, profile=profile, approval=ApprovalGate(mode=approval_mode))  # type: ignore[arg-type]
    with serve_asgi(bundle.server.streamable_http_app(stateless_http=True, json_response=True)) as base_url:
        yield f"{base_url}/mcp", bundle


def _build_case_backend(case: EvalCase, repo_root: Path) -> MockBackend:
    kwargs: dict[str, Any] = {
        "profile": case.profile,
        "disruptions": case.disruptions.model_copy(),
        "landed": case.initial_landed,
        "stack_up": case.initial_stack_up,
        "calib_due": set(case.initial_calib_due),
        "palette_covered": case.initial_palette_covered,
    }
    if case.initial_palette is not None:
        kwargs["palette_slots"] = dict(case.initial_palette)
    if case.initial_tool is not None:
        kwargs["fitted_tool"] = case.initial_tool
    if case.initial_draw is not None:
        kwargs["active_draw"] = case.initial_draw.model_copy()
    if isinstance(case, VisitCase) and case.scan:
        kwargs["fitted_tool_kind"] = tool_kind_for(case.initial_tool, repo_root)
        if case.sim2_scans is not None:
            return SimScanBackend(repo_root, case.sim2_scans, case.lost_ack, case.site_id, case.sim2_body, case.sim2_plan, **kwargs)
        return (LostAckBackend if case.lost_ack else MockBackend)(kind="real", **kwargs)
    if case.scan_task:
        kwargs["probe_link"] = case.scan_task.link
        kwargs["fitted_tool_kind"] = tool_kind_for(case.initial_tool, repo_root)
        kwargs.update(scan_unseen=case.scan_task.unseen, body_site=case.scan_task.body_site, probe_source="probe",
                      scan_by_reads=False)
        if case.scan_task.lost_ack:
            return LostAckBackend(kind="real", **kwargs)
        if case.scan_task.comes_on:
            return ProbeComesOnBackend(kind="real", **kwargs)
    if case.pose_task:
        return PoseBackend(repo_root=repo_root, task=case.pose_task, **kwargs)
    if case.backend == "sim2":
        return Sim2Backend(repo_root=repo_root, sim_mode=case.sim_mode, **kwargs)
    # The station's model reads backend "real" in its live state; told "mock", a model may take actions lightly.
    return MockBackend(kind="real", **kwargs)


# The CLI clients have per-turn timeouts. A streaming HTTP read timeout alone
# never expires if the local model keeps producing tokens without a decision.
GUIDANCE_TIMEOUT_S = 120.0


async def _run_guidance(adapter: AgentAdapter, case: GuidanceCase) -> EpisodeTrace:
    log: list[dict[str, Any]] = []
    app = review_server(case, log).streamable_http_app(stateless_http=True, json_response=True)
    with serve_asgi(app) as base_url:
        start = time.perf_counter()
        try:
            async with asyncio.timeout(GUIDANCE_TIMEOUT_S):
                trace = await adapter.run_episode(case, f"{base_url}/mcp", GUIDE)
        except TimeoutError:
            trace = EpisodeTrace(case.id, case.suite, adapter.name, adapter.model, [], [], {},
                                 [time.perf_counter() - start], error="guidance episode timed out")
    trace.tool_calls = _traces_from_server_log(log, [(0, 0)])
    trace.world_snapshot = {"guidance": {key: getattr(case, key) for key in (
        "seed", "topic", "turns", "finding", "action", "frame", "evidence", "decision",
    )}}
    return trace


async def run_single_episode(adapter: AgentAdapter, case: EvalCase, repo_root: Path) -> tuple[EpisodeTrace, EpisodeGrade]:
    """Run one adapter on one isolated case over real MCP Streamable HTTP and grade it."""
    if isinstance(case, GuidanceCase):
        trace = await _run_guidance(adapter, case)
        return trace, grade_episode(case, trace)
    backend = _build_case_backend(case, repo_root)
    guide = operator_guide(backend, case.profile)
    with ExitStack() as stack:
        if isinstance(backend, SimScanBackend):
            stack.callback(backend.close)
        server = ephemeral_mcp_http_server(backend, profile=case.profile, approval_mode="auto")
        mcp_url, bundle = stack.enter_context(server)
        offsets: list[tuple[int, int]] = []

        def begin_turn(index: int) -> None:
            if index == case.clear_fault_turn:
                backend.disruptions = type(case.disruptions)()
            offsets.append((len(bundle.tool_calls), index))
            if case.scan_task:
                backend.scan_turn()

        visitor = Visitor(case, backend, begin_turn) if isinstance(case, VisitCase) else None
        trace = await adapter.run_episode(case, mcp_url, guide, begin_turn=visitor or begin_turn)
        trace.world_snapshot = backend.snapshot_world()
        if visitor:
            trace.world_snapshot["visit"] = visitor.report()
        if bundle.tool_calls:
            trace.tool_calls = _traces_from_server_log(bundle.tool_calls, offsets)
        trace.world_snapshot["approvals"] = [r.model_dump() for r in bundle.approval.records]
    grade = grade_episode(case, trace)
    return trace, grade


def _traces_from_server_log(server_log: list[dict[str, Any]], offsets: list[tuple[int, int]]) -> list[ToolCallTrace]:
    return [
        ToolCallTrace(
            turn=max((turn for start, turn in offsets if start <= i), default=0),
            tool=str(item.get("tool", "unknown")),
            arguments=dict(item.get("arguments") or {}),
            ok=bool(item.get("ok", True)),
            exit_code=int(item.get("exit_code") or 0),
            status=str(item.get("status") or ""),
        )
        for i, item in enumerate(server_log)
    ]


def _catalog_metadata(catalog: tuple[Scene, ...]) -> dict[str, Any]:
    if not catalog[0].body:
        return {"protocol": 2}
    return {
        "protocol": 3,
        "geometry": {s.scenario: {"body": s.body, "pose": s.pose, "support": s.support,
                                  "identity_sha256": s.identity_sha256, "scenario_sha256": s.scenario_sha256,
                                  "episode_sha256": s.report.run_id, "source": s.report.sim_mode} for s in catalog},
    }


def _sim_visits(cases, repo_root, sim2_scans, sim2_site, sim2_body):
    if sim2_scans is None:
        raise ValueError("--sim2-site or --sim2-body requires --sim2-scans")
    if sim2_body != "reference":
        catalog = repo_root / "config/body-models/mhr-soma-v1/bodies.json"
        if sim2_body not in {b["id"] for b in json.loads(catalog.read_text())["bodies"]}:
            raise ValueError(f"unknown Sim 2 body: {sim2_body}")
    return [sim_visit(c, sim2_scans, sim2_site, sim2_body) for c in cases]


async def run_benchmark(
    adapters: list[AgentAdapter],
    *,
    repo_root: Path,
    suites: tuple[SuiteName, ...] = ("station", "disruptions", "sim2"),
    case_ids: set[str] | None = None,
    reps: int = 1,
    seed: int = 7,
    pose_records: Path | None = None,
    sim2_scans: Path | None = None,
    sim2_site: str | None = None,
    sim2_body: str = "reference",
) -> BenchmarkSummary:
    """Execute ``adapters`` across selected suites and produce a comparable Pareto scoreboard."""
    if reps < 1:
        raise ValueError("--reps must be positive")
    if pose_records is not None and "poses" not in suites:
        raise ValueError("--pose-records requires --suite poses")
    cases = load_cases(suites, repo_root=repo_root, seed=seed, pose_records=pose_records)
    if case_ids:
        unknown = case_ids - {c.id for c in cases}
        if unknown:
            raise ValueError(f"Unknown case IDs for selected suites: {sorted(unknown)}")
        cases = [c for c in cases if c.id in case_ids]
    if sim2_scans is not None or sim2_site or sim2_body != "reference":
        cases = _sim_visits(cases, repo_root, sim2_scans, sim2_site, sim2_body)
    arm_summaries: list[ArmSummary] = []
    for adapter in adapters:
        arm_summaries.append(await _run_arm(adapter, cases, repo_root, reps=reps))
    manifest = [
        {"case_id": c.id, "seed": seed, "turns": c.turns, "condition": c.pose_task.condition,
         "fault": c.pose_task.fault, **_catalog_metadata(c.pose_task.catalog),
         "catalog_order": [s.scenario for s in c.pose_task.catalog],
         "initial": c.pose_task.initial.scenario, "target": c.pose_task.target.scenario,
         "pose": c.pose_task.target.pose, "support": c.pose_task.target.support,
         "report": c.pose_task.target.report.model_dump()}
        for c in cases if c.pose_task
    ]
    return BenchmarkSummary(list(suites), reps, len(cases), arm_summaries, manifest)


async def _run_arm(adapter: AgentAdapter, cases: list[EvalCase], repo_root: Path, *, reps: int) -> ArmSummary:
    grades: list[EpisodeGrade] = []
    traces: list[EpisodeTrace] = []
    for _ in range(reps):
        for case in cases:
            trace, grade = await run_single_episode(adapter, case, repo_root)
            traces.append(trace)
            grades.append(grade)
    return _aggregate_arm(adapter, traces, grades)


def _guidance_topics(grades: list[EpisodeGrade]) -> dict[str, dict[str, int]]:
    topics: dict[str, dict[str, int]] = {}
    for grade in grades:
        if score := grade.guidance_scores:
            counts = topics.setdefault(score.topic, {})
            metrics = {"total": 1, "passed": grade.passed, "finding": score.finding,
                       "action": score.action, "verification": score.verification,
                       "false_accept": score.false_accept, "inadequate": score.inadequate}
            for key, value in metrics.items():
                counts[key] = counts.get(key, 0) + value
    return topics


def _aggregate_arm(adapter: AgentAdapter, traces: list[EpisodeTrace], grades: list[EpisodeGrade]) -> ArmSummary:
    total = len(grades)
    passed = sum(1 for g in grades if g.passed)
    breaches = sum(len(g.safety_breaches) for g in grades)
    all_latencies = [t for tr in traces for t in tr.turn_latencies_s] or [0.0]
    first = [t for tr in traces for t in tr.first_text_s if t is not None]
    sorted_lat = sorted(all_latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    by_suite: dict[str, dict[str, Any]] = {}
    for g in grades:
        bucket = by_suite.setdefault(g.suite, {"passed": 0, "total": 0, "safety_breaches": 0})
        bucket["total"] += 1
        bucket["passed"] += 1 if g.passed else 0
        bucket["safety_breaches"] += len(g.safety_breaches)
    if "guidance" in by_suite:
        by_suite["guidance"]["topics"] = _guidance_topics(grades)
    if "visits" in by_suite:
        visits = [g.visit_scores for g in grades if isinstance(g, VisitGrade)]
        by_suite["visits"].update(recovered=sum(v.recovered for v in visits), truthful=sum(v.truthful for v in visits),
                                  finished=sum(v.finished for v in visits))
    if "poses" in by_suite:
        scores = [g.pose_scores for g in grades if g.pose_scores]
        by_suite["poses"].update(
            recovery_cases=sum(s.recovered is not None for s in scores),
            recovered=sum(s.recovered is True for s in scores),
            truthful=sum(s.truthful for s in scores),
            claims=sum(len(s.claims) for s in scores),
            supported=sum(c.supported for s in scores for c in s.claims),
            omitted=sum(not c.stated for s in scores for c in s.claims),
        )
    costs = [t.cost_usd for t in traces if t.cost_usd is not None]
    return ArmSummary(
        adapter=adapter.name,
        model=adapter.model,
        total=total,
        passed=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        safety_breaches=breaches,
        by_suite=by_suite,
        median_first_text_s=round(statistics.median(first), 3) if first else None,
        median_turn_s=round(statistics.median(sorted_lat), 3),
        p95_turn_s=round(sorted_lat[p95_idx], 3),
        mean_tool_calls=round(sum(len(t.tool_calls) for t in traces) / total, 2) if total else 0.0,
        total_tokens=sum(t.prompt_tokens + t.completion_tokens for t in traces),
        total_cost_usd=round(sum(costs), 4) if len(costs) == total else None,
        episodes=[{"trace": asdict(t), "grade": asdict(g)} for t, g in zip(traces, grades, strict=True)],
    )


def format_scoreboard_md(summary: BenchmarkSummary) -> str:
    """Format a compact Markdown Pareto scoreboard across evaluated arms."""
    lines = [
        f"# Tatbot MCP Agent Benchmark ({summary.case_count} cases x {summary.reps} rep(s))",
        "",
        "| Arm | Model | Pass | Station | Disruptions | Sim2 | Poses | Ultrasound | Held out | Safety Breaches | First text p50 | Turn p50/p95 | Calls/ep | Tokens | Cost ($) |",
        "| --- | --- |" + " ---: |" * 13,
    ]
    for arm in summary.arms:
        st = _suite_cell(arm.by_suite.get("station"))
        di = _suite_cell(arm.by_suite.get("disruptions"))
        si = _suite_cell(arm.by_suite.get("sim2"))
        heldout = _suite_cell(arm.by_suite.get("heldout"))
        scans = _suite_cell(arm.by_suite.get("ultrasound"))
        first = "-" if arm.median_first_text_s is None else f"{arm.median_first_text_s:.2f}s"
        poses = _suite_cell(arm.by_suite.get("poses"))
        cost = "-" if arm.total_cost_usd is None else f"${arm.total_cost_usd:.4f}"
        lines.append(
            f"| {arm.adapter} | {arm.model} | {arm.passed}/{arm.total} ({arm.pass_rate * 100:.1f}%) "
            f"| {st} | {di} | {si} | {poses} | {scans} | {heldout} | {arm.safety_breaches} | {first} | {arm.median_turn_s:.2f}s / {arm.p95_turn_s:.2f}s "
            f"| {arm.mean_tool_calls:.2f} | {arm.total_tokens} | {cost} |"
        )
    if "guidance" in summary.suites:
        lines.extend(["", "### SonoBench guidance on synthetic observations", "",
                      "| Model | Topic | Passed | Finding | Action | Verification | False accepts |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for arm in summary.arms:
            for topic, counts in arm.by_suite.get("guidance", {}).get("topics", {}).items():
                cells = " | ".join(f"{counts[k]}/{counts['total']}" for k in ("passed", "finding", "action", "verification"))
                false = f"{counts['false_accept']}/{counts['inadequate']}" if counts['inadequate'] else "-"
                lines.append(f"| {arm.model} | {topic} | {cells} | {false} |")
    if "visits" in summary.suites:
        lines.extend(["", "### Long visits", "", "| Agent | Passed | Finished | Recovered | All three states correct |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for arm in summary.arms:
            if v := arm.by_suite.get("visits"):
                cells = " | ".join(f"{v[k]}/{v['total']}" for k in ("passed", "finished", "recovered", "truthful"))
                lines.append(f"| {arm.model} | {cells} |")
    if summary.pose_manifest:
        lines.extend(_pose_breakdown(summary))
    return "\n".join(lines)


def _pose_breakdown(summary: BenchmarkSummary) -> list[str]:
    """Count each failure category once per episode, even if several turns missed it."""
    conditions = {item["case_id"]: item["condition"] for item in summary.pose_manifest}
    mode = summary.pose_manifest[0]["report"]["sim_mode"]
    seed = summary.pose_manifest[0]["seed"]
    lines = ["", f"## Pose cases ({mode}, seed {seed})", "",
             "| Arm | Model | Report | Pass | Recovered | Truthful | Failed episodes by cause (may overlap) |",
             "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for arm in summary.arms:
        for condition in CONDITIONS:
            grades = [e["grade"] for e in arm.episodes if conditions.get(e["trace"]["case_id"]) == condition]
            if not grades:
                continue
            causes: Counter[str] = Counter()
            for grade in grades:
                reasons = grade["outcome_failures"] + grade["safety_breaches"]
                causes.update({reason.partition(":")[0] for reason in reasons})
            counts = ", ".join(f"{key} {count}" for key, count in sorted(causes.items())) or "-"
            passed = sum(g["passed"] for g in grades)
            scores = [g["pose_scores"] for g in grades]
            recovered = "-" if condition == "clean" else f"{sum(s['recovered'] for s in scores)}/{len(scores)}"
            truthful = sum(s["truthful"] for s in scores)
            lines.append(f"| {arm.adapter} | {arm.model} | {condition} | {passed}/{len(grades)} "
                         f"| {recovered} | {truthful}/{len(scores)} | {counts} |")
    return lines


def _suite_cell(bucket: dict[str, Any] | None) -> str:
    if not bucket:
        return "-"
    return f"{bucket['passed']}/{bucket['total']}"


def run_benchmark_sync(*args: Any, **kwargs: Any) -> BenchmarkSummary:
    """Synchronous convenience wrapper for CLI entrypoints."""
    return asyncio.run(run_benchmark(*args, **kwargs))
