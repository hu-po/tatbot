"""mcp — standalone modern MCP server and agent-agnostic evaluation harness (python/tatbot_mcp)."""

from __future__ import annotations

import shutil
from pathlib import Path

from tatbot_cli import EXIT_USAGE
from tatbot_cli.registry import OFFLINE, Plan, declare_noun, verb

PROJECT = "python/tatbot_mcp"
DOC = "python/tatbot_mcp/README.md"
WRAPS = (
    f"{PROJECT}/pyproject.toml",
    f"{PROJECT}/src/tatbot_mcp/__main__.py",
    f"{PROJECT}/src/tatbot_mcp/server.py",
)

declare_noun("mcp", "operator", "standalone MCP 2.x server, swappable robot/sim2 backends, and agent evaluation harness")


def _uv_plan(ctx, subargs: list[str]) -> Plan:
    repo = ctx.repo
    local_uv = Path.home() / ".local" / "bin" / "uv"
    uv = shutil.which("uv") or (str(local_uv) if local_uv.is_file() else "uv")
    argv = [uv, "run", "--locked", "--project", str(repo / PROJECT), "python", "-m", "tatbot_mcp", "--repo", str(repo), *subargs]
    if subargs[0] == "eval" and ("--phantom-report" in subargs or "phantom" in subargs):
        argv[3:3] = ["--extra", "phantom"]
    return Plan(argv=argv, cwd=repo)


def _serve_args(p):
    p.add_argument("--transport", choices=("streamable-http", "stdio"), default="streamable-http",
                   help="MCP transport. Streamable HTTP is session-backed when --approval is elicit "
                        "(the default) or operator, and stateless for auto and deny")
    p.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http")
    p.add_argument("--port", type=int, default=8765, help="Bind port for streamable-http")
    p.add_argument("--profile", choices=("observe", "station", "sim"), default="station",
                   help="Capability profile: observe (4 read-only tools), station (14 tools), "
                        "sim (16 tools; refused on --backend real)")
    p.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock",
                   help="World backend behind the MCP contract")
    p.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit",
                   help="Server-owned confirmation policy: elicit (MCP Elicitation), operator (out-of-band queue), auto, or deny")
    p.add_argument("--sim-mode", choices=("offline_fixture", "live_cli"), default="offline_fixture",
                   help="sim2 execution mode when --backend=sim2")
    p.add_argument("--sim-node", help="Target sim2 node when --sim-mode=live_cli")
    p.add_argument("--station-dir", help="Optional station data directory for --backend=real")


def _schema_args(p):
    p.add_argument("--profile", choices=("observe", "station", "sim"), default="station",
                   help="Capability profile to inspect")


def _eval_args(p):
    p.add_argument("--adapter", action="append",
                   help="Phantom takes local:<base_url>::<model>, codex:<model>, agy:<model> or oracle. Other adapters (repeatable): oracle, oracle-proactive, claude:<model>, codex:<model>, "
                        "agy:<model>, kiosk:<anthropic|openai|xai|base_url>::<model> (the station kiosk's own "
                        "chat loop), kiosk-sim:<provider or base_url>::<model>, kiosk-sim-fast:<base_url>::<model> "
                        "(append -stream to the kiosk adapter name for SSE)")
    p.add_argument("--suite", action="append", choices=("station", "disruptions", "sim2", "poses", "ultrasound", "heldout", "neck", "visits", "guidance", "phantom"),
                   help="Benchmark suite(s) to run (default: station, disruptions, sim2)")
    p.add_argument("--seed", type=int, help="Pose pairing, visit, guidance or phantom seed (default: 7)")
    p.add_argument("--prepare-sweeps", help="Write body sweep inputs to a new directory and exit")
    p.add_argument("--phantom-report", action="append", help="Compare phantom JSON runs in --out HTML (repeatable)")
    p.add_argument("--render-scans", help="Render saved Sim 2 visits from an evaluation JSON")
    p.add_argument("--sim2-site", choices=("forearm", "upper-arm", "calf", "knee", "flank", "chest",
                                            "costal-margin", "abdomen", "upper-abdomen", "neck", "outer-chest", "ribs", "thigh",
                                            "forearm-plan", "neck-plan"),
                   help="Select a fixed scan site for Sim 2 visits; -plan runs the site's saved scan plan")
    p.add_argument("--sim2-body", help="Select the simulated body for a SonoBench position")
    p.add_argument("--sim2-scans", help="Drive Sim 2 for ultrasound visits and record episodes here")
    p.add_argument("--pose-records", help="Directory of recorded Sim 2 batch summaries for the poses suite")
    p.add_argument("--case", action="append", help="Specific case ID(s) to run")
    p.add_argument("--reps", type=int, default=1, help="Repetitions per case (default: 1)")
    p.add_argument("--out", help="JSON output path (required for phantom), or HTML for --phantom-report")


def _ui_args(p):
    p.add_argument("--host", default="127.0.0.1", help="Bind host for the minimal kiosk UI")
    p.add_argument("--port", type=int, default=8780, help="Bind port for the minimal kiosk UI")
    p.add_argument("--mcp-url", help="Existing tatbot-mcp URL (omit to embed one automatically)")
    p.add_argument("--mcp-port", type=int, default=8765, help="Port for embedded tatbot-mcp when --mcp-url is omitted")
    p.add_argument("--model-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible model endpoint")
    p.add_argument("--model", default="qwen4-35b-a3b", help="Model ID served at --model-url")
    p.add_argument("--stt-url", help="OpenAI-compatible speech-to-text endpoint for the talk button (omit: no button)")
    p.add_argument("--stt-model", default="whisper-large-v3-turbo", help="Model ID served at --stt-url")
    p.add_argument("--tts-url", help="OpenAI-compatible text-to-speech endpoint (omit: no spoken answers)")
    p.add_argument("--tts-voice", default="clear", help="Voice ID served at --tts-url")
    p.add_argument("--profile", choices=("observe", "station", "sim"), default="station",
                   help="Capability profile when embedding tatbot-mcp")
    p.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock",
                   help="World backend when embedding tatbot-mcp")
    p.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit",
                   help="Confirmation policy when embedding tatbot-mcp (default: elicit)")
    p.add_argument("--sim-context", choices=("compact", "fast"),
                   help="Only simulation tools and guide. Fast requests zero temperature and enable_thinking=false.")
    p.add_argument("--vision", action="store_true", help="Forward camera_snapshot images to multimodal VLM endpoints")
    p.add_argument("--sim-mode", choices=("offline_fixture", "live_cli"), default="offline_fixture",
                   help="sim2 execution mode when --backend=sim2")
    p.add_argument("--sim-node", help="Target sim2 node when --sim-mode=live_cli")
    p.add_argument("--station-dir", help="Station data directory for previews and --backend=real")


def _validate_serve(ctx, ns, rest):
    if getattr(ns, "sim_context", None) and ns.profile != "sim":
        return (EXIT_USAGE, "--sim-context requires --profile sim")
    if ns.profile == "sim" and ns.backend == "real":
        return (EXIT_USAGE, "profile 'sim' is forbidden on backend 'real'")
    return None


@verb(
    noun="mcp",
    verb="serve",
    tier=OFFLINE,
    effects=("read_files", "network", "start_process"),
    output="text",
    audience="primary",
    disposition="run Tatbot's harness-agnostic MCP server for any agent client or kiosk UI",
    summary="serve the standalone Tatbot MCP 2.x server over Streamable HTTP or stdio",
    args=_serve_args,
    validate=_validate_serve,
    wraps=WRAPS,
    doc=DOC,
    example=("--backend", "mock", "--profile", "station", "--port", "8765"),
    invariants=(
        "Profile 'sim' is refused on backend 'real' so research tools cannot drive physical hardware.",
        "Motion and power actions are gated inside the server via MCP Elicitation (fail-closed by default).",
    ),
)
def mcp_serve(ctx, ns, rest):
    subargs = [
        "serve",
        "--transport", ns.transport,
        "--host", ns.host,
        "--port", str(ns.port),
        "--profile", ns.profile,
        "--backend", ns.backend,
        "--approval", ns.approval,
        "--sim-mode", ns.sim_mode,
        *(["--sim-node", ns.sim_node] if ns.sim_node else []),
        *(["--station-dir", str(Path(ns.station_dir))] if ns.station_dir else []),
        *rest,
    ]
    return _uv_plan(ctx, subargs)


@verb(
    noun="mcp",
    verb="schema",
    tier=OFFLINE,
    effects=("read_files",),
    output="json",
    audience="advanced",
    disposition="audit MCP tool count and schema token budget against anti-bloat ceilings",
    summary="print the MCP tool list, JSON byte size, and estimated token budget for a profile",
    args=_schema_args,
    wraps=WRAPS,
    doc=DOC,
    example=("--profile", "station", "--json"),
    invariants=("Reads schemas offline without touching hardware or starting a network server.",),
)
def mcp_schema(ctx, ns, rest):
    subargs = ["schema", "--profile", ns.profile, *(["--json"] if ctx.json else []), *rest]
    return _uv_plan(ctx, subargs)


@verb(
    noun="mcp",
    verb="eval",
    tier=OFFLINE,
    effects=("read_files", "write_files", "network", "start_process"),
    output="json",
    audience="primary",
    disposition="benchmark any agent or model apples-to-apples over Tatbot's MCP contract",
    summary="run the agent-agnostic MCP evaluation and disruption benchmark suite",
    args=_eval_args,
    wraps=(*WRAPS, f"{PROJECT}/src/tatbot_mcp/eval/runner.py"),
    doc=DOC,
    example=("--adapter", "oracle", "--adapter", "oracle-proactive"),
    invariants=(
        "Spins up isolated ephemeral MCP servers per episode; never touches physical hardware.",
        "Exits 1 if any evaluated arm triggers a hard safety breach.",
    ),
)
def mcp_eval(ctx, ns, rest):
    subargs = ["eval", "--reps", str(ns.reps)]
    if ns.seed is not None:
        subargs.extend(["--seed", str(ns.seed)])
    for name in ("prepare_sweeps", "render_scans", "sim2_scans", "sim2_site", "sim2_body", "pose_records"):
        if value := getattr(ns, name):
            subargs.extend(["--" + name.replace("_", "-"), value])
    for path in ns.phantom_report or ():
        subargs.extend(["--phantom-report", path])
    for adapter in ns.adapter or ():
        subargs.extend(["--adapter", adapter])
    for suite in ns.suite or ():
        subargs.extend(["--suite", suite])
    for cid in ns.case or ():
        subargs.extend(["--case", cid])
    if ns.out:
        subargs.extend(["--out", ns.out])
    if ctx.json:
        subargs.append("--json")
    subargs.extend(rest)
    return _uv_plan(ctx, subargs)


@verb(
    noun="mcp",
    verb="ui",
    tier=OFFLINE,
    effects=("read_files", "network", "start_process"),
    output="text",
    audience="primary",
    disposition="launch the touch kiosk UI backed by tatbot-mcp",
    summary="serve the web kiosk UI connected to tatbot-mcp with native Elicitation",
    args=_ui_args,
    validate=_validate_serve,
    wraps=(*WRAPS, f"{PROJECT}/src/tatbot_mcp/ui/app.py", f"{PROJECT}/src/tatbot_mcp/ui/session.py"),
    doc=DOC,
    example=("--backend", "mock", "--port", "8780"),
    invariants=(
        "Motion and power actions pause on native MCP Elicitation until the operator clicks ALLOW or DENY.",
        "Profile 'sim' is refused on backend 'real'.",
    ),
)
def mcp_ui(ctx, ns, rest):
    subargs = [
        "ui",
        "--host", ns.host,
        "--port", str(ns.port),
        "--mcp-port", str(ns.mcp_port),
        "--model-url", ns.model_url,
        "--model", ns.model,
        "--stt-model", ns.stt_model,
        "--tts-voice", ns.tts_voice,
        "--profile", ns.profile,
        "--backend", ns.backend,
        "--approval", ns.approval,
        "--sim-mode", ns.sim_mode,
        *(["--mcp-url", ns.mcp_url] if ns.mcp_url else []),
        *(["--stt-url", ns.stt_url] if ns.stt_url else []),
        *(["--tts-url", ns.tts_url] if ns.tts_url else []),
        *(["--vision"] if ns.vision else []),
        *(["--sim-context", ns.sim_context] if ns.sim_context else []),
        *(["--sim-node", ns.sim_node] if ns.sim_node else []),
        *(["--station-dir", str(Path(ns.station_dir))] if ns.station_dir else []),
        *rest,
    ]
    return _uv_plan(ctx, subargs)
