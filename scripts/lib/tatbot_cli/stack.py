"""The drawing stack's configuration as the CLI reads it: this checkout's stack.yaml, the file `tatbot ros deploy`
sends and the stack starts from. It is the one place that says which arm draws: the first of its `arms`
(tatbot_description.drawing_arm reads the same line on the ROS side). Stdlib, so every verb can read it."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STACK_YAML = "ros/tatbot_bringup/config/stack.yaml"

# stack.yaml's nested settings stack_defaults reads, by (top-level block, key): the name it gives each
STACK_KEYS = {("estop", "source"): "estop", ("page", "source"): "page",
              ("keypad", "port"): "keypad_port",
              ("keypad", "from_addr"): "keypad_from", ("page", "camera"): "session_camera"}


def stack_defaults(repo: Path = REPO) -> dict:
    """hardware, arms, STACK_KEYS and direct scalar machine.* keys from this checkout's stack.yaml (the one deploy
    sends). A line reader, so the backend stays stdlib."""
    out, block = {}, None
    for line in (repo / STACK_YAML).read_text().splitlines():
        body = line.split("#", 1)[0].rstrip()
        if not body.strip():
            continue
        indent = len(body) - len(body.lstrip(" "))
        key, _, raw_value = body.strip().partition(":")
        value = raw_value.strip().strip('"')
        if indent == 0:
            block = key
            if key in ("hardware", "arms"):
                out[key] = value.strip("[]").replace(" ", "")
        elif block == "machine":
            if indent == 2 and raw_value.strip():
                out[f"machine_{key}"] = value
        elif (block, key) in STACK_KEYS:
            out[STACK_KEYS[block, key]] = value
    return out


def drawing_arm(repo: Path = REPO) -> str:
    """The drawing arm in stack.yaml: the first entry of `arms`."""
    return stack_defaults(repo)["arms"].split(",")[0]


SIMULATED_HARDWARE = ("mock", "fake", "sim")   # stacks that drive no arm
SUPPLY_DEFAULT_VOLTS = 6.5
SUPPLY_DEFAULT_AMPS = 1.5


def stack_hardware(effective: str, repo: Path = REPO, *, defaults: dict | None = None) -> str:
    """The hardware a running stack drives, from its stack.env TATBOT_ROS_EFFECTIVE; stack.yaml's when that line is
    absent (the stack then runs stack.yaml's defaults). '' when the line names none."""
    if not effective:
        return (stack_defaults(repo) if defaults is None else defaults).get("hardware") or ""
    return next((item.partition("=")[2] for item in effective.split() if item.startswith("hardware=")), "")


def supply_defaults(repo: Path | None = None) -> tuple[float, float]:
    """Configured machine supply (volts, amps) from stack.yaml machine.supply, falling back to Lutin 3RL defaults."""
    path = (repo or REPO) / STACK_YAML
    volts, amps = SUPPLY_DEFAULT_VOLTS, SUPPLY_DEFAULT_AMPS
    try:
        text = path.read_text()
    except OSError:
        return volts, amps
    in_machine = in_supply = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            in_machine = stripped == "machine:"
            in_supply = False
        elif in_machine and indent == 2:
            in_supply = stripped == "supply:"
        elif in_supply and indent == 4 and ":" in stripped:
            key, val = (p.strip() for p in stripped.split(":", 1))
            if key == "volts":
                volts = float(val)
            elif key == "amps":
                amps = float(val)
    return volts, amps
