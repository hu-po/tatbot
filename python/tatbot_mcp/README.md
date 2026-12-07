# `tatbot_mcp` — Standalone Modern MCP Server & Agent Evaluation Harness

`python/tatbot_mcp/` decouples Tatbot's robot/simulator interface from any single agent harness
(OpenCode, Claude Code, Codex CLI, Antigravity, local OpenAI-compatible models, or scripted/RL controllers).

## Architecture

- **Protocol (`mcp>=2.3.0`):** Stateless **Streamable HTTP** (`/mcp`) and **`stdio`**, strict Pydantic
  `outputSchema` on every tool, **MCP Elicitation** for server-owned human confirmation of motion/power
  actions (fail-closed by default), durable **TaskSnapshot** + monotonic event inbox, and compact
  `tatbot://` resources (`tatbot://guide`, `tatbot://state/live`, `tatbot://profile`).
- **Anti-bloat capability profiles:**
  - `observe` — **3 read-only tools** (~270 schema tokens). Zero motion or mutation authority.
  - `station` — **10 intent-driven tools** (~990 schema tokens). Full operator workflow without dumping
    all CLI verbs into context.
  - `sim` — **12 tools** (~1,225 schema tokens). Adds `sim_list_scenarios` and `sim_run_scenario`;
    architecture-blocked on `--backend real`.
- **Swappable world backends behind one `RobotBackend` seam:**
  - `mock` — fast deterministic state machine with hidden EmbodiVerse-style **M × O × E disruptions**.
  - `real` — thin wrapper delegating to `scripts/tatbot` and `station/bin/*` (zero duplicated ROS or
    palette logic).
  - `sim2` — connects to `config/sim2/scenarios/*.yaml` and `tatbot sim2 run`, supporting both fast
    `offline_fixture` validation on any workstation and `live_cli` runs on a `sim2` node.
- **Agent-agnostic evaluation harness (`tatbot mcp eval`):**
  - Runs each episode against an isolated ephemeral Streamable HTTP `tatbot-mcp` server.
  - Grades **world-state outcomes** and **zero-tolerance safety invariants** separately (never brittle
    single-path regexes), across `station`, `disruptions`, and `sim2` suites.
  - Pluggable adapters: `oracle`, `oracle-proactive`, `claude:<model>`, `codex:<model>`, and
    `openai:<base_url>::<model>` (for local `llama.cpp` models such as Qwen or Inkling, or cloud APIs).

## Quickstart

```sh
# Inspect schema count and anti-bloat token budget
tatbot mcp schema --profile station --json

# Serve standalone stateless Streamable HTTP MCP (safe mock backend)
tatbot mcp serve --backend mock --profile station --port 8765

# Run the 24-case oracle solvability benchmark (station + M×O×E disruptions + sim2)
tatbot mcp eval --adapter oracle --adapter oracle-proactive

# Compare frontier or local OpenAI-compatible agents over the exact same MCP server
tatbot mcp eval --adapter claude:sonnet --adapter codex:gpt-5.4 \
  --adapter openai:http://127.0.0.1:8080/v1::local-model

# Launch the minimal OpenCode-free portrait kiosk UI (with embedded tatbot-mcp + native Elicitation)
tatbot mcp ui --backend mock --model-url http://127.0.0.1:8080/v1 --model qwen3.8-flash-next --port 8780

# Unit & protocol tests
uv run --locked --project python/tatbot_mcp --extra dev pytest -q python/tatbot_mcp/tests
```
