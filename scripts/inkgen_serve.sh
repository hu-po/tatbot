#!/usr/bin/env bash
# Run the Inkgen design generator (web/inkgen/app.py) on this machine.
#   scripts/inkgen_serve.sh [--port 8600] [--host ADDRESS] [--model <hf id>] [--cpu]
# First run creates ~/.cache/tatbot/inkgen/venv with uv: for the default local
# provider (INKGEN_PROVIDER=inkgen), it installs requirements.txt.local (torch
# + diffusers) and loads the model from the Hugging Face cache; for an explicit
# cloud provider (fal, gemini, openai), it installs requirements.txt.api with no
# local weights. Same code as the ZeroGPU Space; no Hub account required.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/lib/cli_hint.sh
source "$repo/scripts/lib/cli_hint.sh"; cli_hint::note "tatbot inkgen serve"
port=8600; host=""; model=""; cpu=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --host) host="$2"; shift 2 ;;
    --model) model="$2"; shift 2 ;;
    --cpu) cpu=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "inkgen_serve: unknown argument $1" >&2; exit 2 ;;
  esac
done
# shellcheck source=scripts/lib/nodes.sh
source "$repo/scripts/lib/nodes.sh"; host="${host:-$(tatbot_nodes::listen)}"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || { echo "inkgen_serve: uv is required (curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2; exit 3; }
root="${INKGEN_HOME:-$HOME/.cache/tatbot/inkgen}"
mkdir -p "$root"
if [ ! -x "$root/venv/bin/python" ]; then
  echo "inkgen_serve: creating $root/venv (first run; torch is large)"
  uv venv -q -p 3.12 "$root/venv"
fi
provider=$(python3 - "$repo/web/inkgen" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from configuration import default_provider, server_environment
print(default_provider(server_environment(sys.argv[1] + "/app.py")))
PY
)
requirements="$repo/web/inkgen/requirements.txt.api"
imports="import gradio, httpx, PIL"
if [[ "$provider" == inkgen ]]; then
  requirements="$repo/web/inkgen/requirements.txt.local"
  imports="import diffusers, gradio, torch"
fi
"$root/venv/bin/python" -c "$imports" 2>/dev/null || \
  uv pip install -q -p "$root/venv/bin/python" -r "$requirements"
[ -n "$model" ] && export INKGEN_MODEL="$model"
[ "$cpu" = 1 ] && export CUDA_VISIBLE_DEVICES=""
export INKGEN_HOST="$host" INKGEN_PORT="$port"
echo "inkgen_serve: http://$host:$port/  (health: /api/health)  provider=$provider"
cd "$repo/web/inkgen" && exec "$root/venv/bin/python" app.py
