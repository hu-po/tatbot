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
    return Plan(argv=argv, cwd=repo)


def _serve_args(p):
    p.add_argument("--transport", choices=("streamable-http", "stdio"), default="streamable-http",
                   help="MCP transport (default: stateless streamable-http)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http")
    p.add_argument("--port", type=int, default=8765, help="Bind port for streamable-http")
    p.add_argument("--profile", choices=("observe", "station", "sim"), default="station",
                   help="Capability profile: observe (3 read-only tools), station (10 tools), sim (12 tools, sim2 only)")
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
                   help="Agent adapter spec (repeatable): oracle, oracle-proactive, claude:<model>, codex:<model>, openai:<url>::<model>")
    p.add_argument("--suite", action="append", choices=("station", "disruptions", "sim2"),
                   help="Benchmark suite(s) to run (default: all)")
    p.add_argument("--case", action="append", help="Specific case ID(s) to run")
    p.add_argument("--reps", type=int, default=1, help="Repetitions per case (default: 1)")
    p.add_argument("--out", help="Optional path to write full JSON benchmark summary")


def _ui_args(p):
    p.add_argument("--host", default="127.0.0.1", help="Bind host for the minimal kiosk UI")
    p.add_argument("--port", type=int, default=8780, help="Bind port for the minimal kiosk UI")
    p.add_argument("--mcp-url", help="Existing tatbot-mcp URL (omit to embed one automatically)")
    p.add_argument("--mcp-port", type=int, default=8765, help="Port for embedded tatbot-mcp when --mcp-url is omitted")
    p.add_argument("--model-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible model endpoint")
    p.add_argument("--model", default="qwen3.8-flash-next", help="Model ID served at --model-url")
    p.add_argument("--profile", choices=("observe", "station", "sim"), default="station",
                   help="Capability profile when embedding tatbot-mcp")
    p.add_argument("--backend", choices=("mock", "real", "sim2"), default="mock",
                   help="World backend when embedding tatbot-mcp")
    p.add_argument("--approval", choices=("elicit", "operator", "auto", "deny"), default="elicit",
                   help="Confirmation policy when embedding tatbot-mcp (default: elicit)")
    p.add_argument("--vision", action="store_true", help="Forward camera_snapshot images to multimodal VLM endpoints")
    p.add_argument("--sim-mode", choices=("offline_fixture", "live_cli"), default="offline_fixture",
                   help="sim2 execution mode when --backend=sim2")
    p.add_argument("--sim-node", help="Target sim2 node when --sim-mode=live_cli")
    p.add_argument("--station-dir", help="Station data directory for previews and --backend=real")


def _validate_serve(ctx, ns, rest):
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
    disposition="launch the minimal OpenCode-free portrait touchscreen UI backed by tatbot-mcp",
    summary="serve the minimal OpenCode-free web kiosk UI connected to tatbot-mcp with native Elicitation",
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
        "--profile", ns.profile,
        "--backend", ns.backend,
        "--approval", ns.approval,
        "--sim-mode", ns.sim_mode,
        *(["--mcp-url", ns.mcp_url] if ns.mcp_url else []),
        *(["--vision"] if ns.vision else []),
        *(["--sim-node", ns.sim_node] if ns.sim_node else []),
        *(["--station-dir", str(Path(ns.station_dir))] if ns.station_dir else []),
        *rest,
    ]
    return _uv_plan(ctx, subargs)
