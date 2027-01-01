"""CLI entrypoint for ``python -m tatbot_mcp`` (serve | schema | eval | ui)."""

from __future__ import annotations

import argparse
import json
import subprocess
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
from tatbot_mcp.eval.scan_worker import PLAN_SITES, SITES
from tatbot_mcp.server import build_mcp_server, inspect_schema_budget
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.voice import Synthesizer, Transcriber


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
        return MockBackend(profile=args.profile, station_dir=Path(args.station_dir) if args.station_dir else None)
    if args.backend == "sim2":
        return Sim2Backend(repo_root=repo, sim_mode=args.sim_mode, sim_node=args.sim_node, profile=args.profile)
    station_dir = Path(args.station_dir) if args.station_dir else None
    return RealBackend(repo_root=repo, station_dir=station_dir, profile=args.profile)


def _cmd_serve(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    backend = _build_backend(args, repo)
    if isinstance(backend, RealBackend):
        # The arm's status takes ~4.5 s to read: read it now, so the first visitor after a start is not kept waiting.
        backend.warm_up()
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
    if args.sim_context and (args.profile != "sim" or args.backend == "real"):
        raise ValueError("--sim-context requires --profile sim with a simulation backend")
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
        turn_guard_enabled=not bool(getattr(args, "no_turn_guard", False)),
        stream=True,
        sim_context=args.sim_context,
    )
    ui_app = create_ui_app(
        session,
        station_dir=station_dir,
        repo_root=repo,
        backend_kind=args.backend,
        transcriber=Transcriber(base_url=args.stt_url, model=args.stt_model) if args.stt_url else None,
        synthesizer=Synthesizer(base_url=args.tts_url, voice=args.tts_voice) if args.tts_url else None,
        limb_watch=args.backend == "real",
    )
    try:
        # The page holds the scene stream open for good; without a bound a stop waits out systemd's 90 s, then a kill.
        uvicorn.run(ui_app, host=args.host, port=args.port, log_level=args.log_level, timeout_graceful_shutdown=3)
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


def _phantom(args: argparse.Namespace) -> int:
    if any((args.render_scans, args.prepare_sweeps, args.sim2_site, args.sim2_body, args.sim2_scans, args.pose_records)):
        raise ValueError("run phantom as a standalone image evaluation")
    if args.phantom_report:
        from tatbot_mcp.eval.phantom_report import build_report

        if not args.out or args.reps != 1 or any((args.adapter, args.case, args.suite)):
            raise ValueError("use --phantom-report FILE (repeatable) with --out REPORT.html")
        build_report(args.phantom_report, Path(args.out))
        return 0
    from tatbot_mcp.eval.phantom_eval import run_phantom

    if args.suite != ["phantom"]:
        raise ValueError("run phantom as a standalone image evaluation")
    return run_phantom(args)


def _cmd_eval(args: argparse.Namespace) -> int:
    repo = _find_repo_root(args.repo)
    if args.phantom_report or "phantom" in (args.suite or []):
        return _phantom(args)
    if args.sim2_body and not args.sim2_scans:
        raise ValueError("--sim2-body requires --sim2-scans")
    if args.sim2_site and not args.sim2_scans:
        raise ValueError("--sim2-site requires --sim2-scans")
    if args.render_scans:
        if any((args.prepare_sweeps, args.sim2_scans, args.pose_records, args.adapter, args.suite, args.case,
                args.out, args.reps != 1)):
            raise ValueError("--render-scans takes only a saved evaluation JSON")
        return subprocess.run(
            ["uv", "run", "--isolated", "--locked", "--project", "python/tatbot_sim2", "--extra", "viz",
             "--extra", "macro", "--extra", "drive", "python", str(Path(__file__).parent / "eval/scan_video.py"),
             str(args.render_scans.resolve())], cwd=repo, check=False,
        ).returncode
    if args.prepare_sweeps:
        from tatbot_mcp.eval.sweeps import prepare_sweeps

        if args.sim2_scans or args.pose_records or args.adapter or args.suite or args.case or args.out or args.reps != 1:
            raise ValueError("--prepare-sweeps takes only --seed and a new output directory")
        prepare_sweeps(repo, args.prepare_sweeps, args.seed)
        print(json.dumps({"directory": str(args.prepare_sweeps), "seed": args.seed}))
        return 0
    adapters = [adapter_from_spec(spec, repo) for spec in (args.adapter or ["oracle", "oracle-proactive"])]
    suites: tuple[SuiteName, ...] = tuple(args.suite) if args.suite else ("station", "disruptions", "sim2")  # type: ignore[assignment]
    case_ids = set(args.case) if args.case else None
    summary = run_benchmark_sync(
        adapters, repo_root=repo, suites=suites, case_ids=case_ids, reps=args.reps,
        seed=args.seed, pose_records=args.pose_records, sim2_scans=args.sim2_scans, sim2_site=args.sim2_site,
        sim2_body=args.sim2_body or "reference",
    )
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
        help="Adapter spec (repeatable): oracle, oracle-proactive, claude:<model>, codex:<model>, agy:<model>, "
        "kiosk:<provider or base_url>::<model>, kiosk-sim:<provider or base_url>::<model>, "
        "kiosk-sim-fast:<base_url>::<model> (append -unguarded to disable TurnGuard and/or -stream for SSE)",
    )
    p_eval.add_argument("--suite", action="append", choices=("station", "disruptions", "sim2", "poses", "ultrasound", "heldout", "neck", "visits", "guidance", "phantom"))
    p_eval.add_argument("--seed", type=int, default=7, help="Pose pairing, visit, guidance or phantom seed")
    p_eval.add_argument("--prepare-sweeps", type=Path, help="Write body sweep inputs to a new directory and exit")
    p_eval.add_argument("--phantom-report", type=Path, action="append", help="Compare phantom JSON runs in --out HTML")
    p_eval.add_argument("--render-scans", type=Path, help="Render saved Sim 2 visits from an evaluation JSON")
    p_eval.add_argument("--sim2-site", choices=(*SITES, *PLAN_SITES),
                        help="Select a fixed scan site for Sim 2 visits")
    p_eval.add_argument("--sim2-body", help="Select the simulated body for a SonoBench position")
    p_eval.add_argument("--sim2-scans", type=Path, help="Drive Sim 2 for ultrasound visits and record episodes here")
    p_eval.add_argument("--pose-records", type=Path, help="Directory of recorded Sim 2 run summaries")
    p_eval.add_argument("--case", action="append", help="Restrict to specific case ID(s)")
    p_eval.add_argument("--reps", type=int, default=1)
    p_eval.add_argument("--out", help="JSON output path (required for phantom), or HTML for --phantom-report")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    p_ui = sub.add_parser("ui", help="Run the portrait kiosk UI backed by tatbot-mcp")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8780)
    p_ui.add_argument("--mcp-url", help="Existing tatbot-mcp Streamable HTTP URL (omit to embed one automatically)")
    p_ui.add_argument("--mcp-port", type=int, default=8765, help="Port for embedded tatbot-mcp when --mcp-url is omitted")
    p_ui.add_argument("--model-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible model endpoint")
    p_ui.add_argument("--model", default=KioskSession.model, help="Model ID served at --model-url")
    p_ui.add_argument("--stt-url", help="OpenAI-compatible speech-to-text endpoint for the talk button (omit: no button)")
    p_ui.add_argument("--stt-model", default="whisper-large-v3-turbo", help="Model ID served at --stt-url")
    p_ui.add_argument("--tts-url", help="OpenAI-compatible text-to-speech endpoint (omit: no spoken answers)")
    p_ui.add_argument("--tts-voice", default="am_onyx", help="Voice ID served at --tts-url")
    p_ui.add_argument("--profile", choices=("observe", "station", "sim"), default="station")
    p_ui.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock")
    p_ui.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit")
    p_ui.add_argument("--sim-context", choices=("compact", "fast"),
                      help="Only simulation tools and guide. Fast requests zero temperature and enable_thinking=false.")
    p_ui.add_argument("--vision", action="store_true", help="Forward camera_snapshot images to multimodal VLM endpoints")
    p_ui.add_argument(
        "--no-turn-guard",
        action="store_true",
        help="Disable client-side regex TurnGuard heuristics (keeps backend interlocks and server approvals)",
    )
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
