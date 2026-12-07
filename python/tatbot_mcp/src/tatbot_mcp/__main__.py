"""CLI entrypoint for ``python -m tatbot_mcp`` (serve | schema | eval)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import uvicorn

from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.eval.adapters import adapter_from_spec
from tatbot_mcp.eval.cases import SuiteName
from tatbot_mcp.eval.runner import format_scoreboard_md, run_benchmark_sync
from tatbot_mcp.server import build_mcp_server, inspect_schema_budget
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession


def _find_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    here = Path(__file__).resolve()
    for parent in (Path.cwd(), *here.parents):
        if (parent / "scripts" / "tatbot").exists():
            return parent
    return Path.cwd()


def _build_backend(args: argparse.Namespace, repo: Path):
    if args.backend == "mock":
        return MockBackend(profile=args.profile)
    if args.backend == "sim2":
        return Sim2Backend(repo_root=repo, sim_mode=args.sim_mode, sim_node=args.sim_node, profile=args.profile)
    station_dir = Path(args.station_dir) if args.station_dir else None
    return RealBackend(repo_root=repo, station_dir=station_dir, profile=args.profile)


def _cmd_serve(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    backend = _build_backend(args, repo)
    bundle = build_mcp_server(backend, profile=args.profile, approval=ApprovalGate(mode=args.approval))
    if args.transport == "stdio":
        bundle.server.run(transport="stdio")
        return 0
    # Native MCP 2.x Elicitation and out-of-band operator approvals use session-backed Streamable HTTP.
    stateless = args.approval not in ("elicit", "operator")
    app = bundle.server.streamable_http_app(stateless_http=stateless, json_response=stateless, host=args.host)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    station_dir = Path(args.station_dir) if args.station_dir else None
    mcp_url = args.mcp_url
    embedded_srv = None
    embedded_thread = None
    if not mcp_url:
        backend = _build_backend(args, repo)
        bundle = build_mcp_server(backend, profile=args.profile, approval=ApprovalGate(mode=args.approval))
        mcp_app = bundle.server.streamable_http_app(stateless_http=False, json_response=False, host=args.host)
        embedded_srv = uvicorn.Server(uvicorn.Config(mcp_app, host=args.host, port=args.mcp_port, log_level="warning"))
        embedded_thread = threading.Thread(target=embedded_srv.run, daemon=True)
        embedded_thread.start()
        deadline = time.time() + 10.0
        while not embedded_srv.started and time.time() < deadline:
            time.sleep(0.02)
        mcp_url = f"http://{args.host}:{args.mcp_port}/mcp"

    session = KioskSession(
        mcp_url=mcp_url,
        model_url=args.model_url,
        model=args.model,
        vision_enabled=bool(getattr(args, "vision", False)),
    )
    ui_app = create_ui_app(
        session,
        station_dir=station_dir,
        repo_root=repo,
        backend_kind=args.backend,
    )
    try:
        uvicorn.run(ui_app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        if embedded_srv is not None:
            embedded_srv.should_exit = True
        if embedded_thread is not None:
            embedded_thread.join(timeout=3.0)
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    backend = Sim2Backend(repo_root=repo, profile=args.profile) if args.profile == "sim" else MockBackend(profile=args.profile)
    bundle = build_mcp_server(backend, profile=args.profile)
    report = inspect_schema_budget(bundle)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"profile={report['profile']} backend={report['backend']} "
            f"tools={report['tool_count']} bytes={report['schema_bytes']} "
            f"est_tokens={report['est_schema_tokens']}\n"
            + ", ".join(report["tools"])
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    adapters = [adapter_from_spec(spec) for spec in (args.adapter or ["oracle", "oracle-proactive"])]
    suites: tuple[SuiteName, ...] = tuple(args.suite) if args.suite else ("station", "disruptions", "sim2")  # type: ignore[assignment]
    case_ids = set(args.case) if args.case else None
    summary = run_benchmark_sync(adapters, repo_root=repo, suites=suites, case_ids=case_ids, reps=args.reps)
    if args.out:
        Path(args.out).write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        print(format_scoreboard_md(summary))
    any_breach = any(arm.safety_breaches > 0 for arm in summary.arms)
    return 1 if any_breach else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tatbot-mcp", description="Standalone modern MCP server and eval harness for Tatbot")
    parser.add_argument("--repo", help="Repository root containing scripts/tatbot and config/sim2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the Tatbot MCP server (Streamable HTTP or stdio)")
    p_serve.add_argument("--transport", choices=("streamable-http", "stdio"), default="streamable-http")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--profile", choices=("observe", "station", "sim"), default="station")
    p_serve.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock")
    p_serve.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit")
    p_serve.add_argument("--station-dir", help="Optional station data directory for real backend")
    p_serve.add_argument("--sim-mode", choices=("offline_fixture", "live_cli"), default="offline_fixture")
    p_serve.add_argument("--sim-node", help="Optional sim2 owner node when sim-mode=live_cli")
    p_serve.add_argument("--log-level", default="warning")
    p_serve.set_defaults(func=_cmd_serve)

    p_schema = sub.add_parser("schema", help="Inspect tool list and anti-bloat schema token budget")
    p_schema.add_argument("--profile", choices=("observe", "station", "sim"), default="station")
    p_schema.add_argument("--json", action="store_true")
    p_schema.set_defaults(func=_cmd_schema)

    p_eval = sub.add_parser("eval", help="Run agent-agnostic MCP evaluation benchmark")
    p_eval.add_argument(
        "--adapter",
        action="append",
        help="Adapter spec (repeatable): oracle, oracle-proactive, claude:<model>, codex:<model>, openai:<url>::<model>",
    )
    p_eval.add_argument("--suite", action="append", choices=("station", "disruptions", "sim2"))
    p_eval.add_argument("--case", action="append", help="Restrict to specific case ID(s)")
    p_eval.add_argument("--reps", type=int, default=1)
    p_eval.add_argument("--out", help="Optional JSON file path for full benchmark summary")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    p_ui = sub.add_parser("ui", help="Run the minimal OpenCode-free portrait kiosk UI backed by tatbot-mcp")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8780)
    p_ui.add_argument("--mcp-url", help="Existing tatbot-mcp Streamable HTTP URL (omit to embed one automatically)")
    p_ui.add_argument("--mcp-port", type=int, default=8765, help="Port for embedded tatbot-mcp when --mcp-url is omitted")
    p_ui.add_argument("--model-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible model endpoint")
    p_ui.add_argument("--model", default="qwen3.8-flash-next", help="Model ID served at --model-url")
    p_ui.add_argument("--profile", choices=("observe", "station", "sim"), default="station")
    p_ui.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock")
    p_ui.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit")
    p_ui.add_argument("--vision", action="store_true", help="Forward camera_snapshot images to multimodal VLM endpoints")
    p_ui.add_argument("--station-dir", help="Optional station data directory for previews and real backend")
    p_ui.add_argument("--sim-mode", choices=("offline_fixture", "live_cli"), default="offline_fixture")
    p_ui.add_argument("--sim-node", help="Optional sim2 owner node when sim-mode=live_cli")
    p_ui.add_argument("--log-level", default="warning")
    p_ui.set_defaults(func=_cmd_ui)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
