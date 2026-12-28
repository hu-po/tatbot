"""Bounded image -> action -> reacquisition episodes, independent of robot tools."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from tatbot_mcp.eval.adapters import _cli_turn, _extract_codex_result, _parse_json_output
from tatbot_mcp.eval.phantom_views import (
    CONTROLS,
    GOALS,
    PASS,
    View,
    acquire,
    display,
    initial_views,
    quality,
)

PROTOCOL = 1
MAX_CHANGES = 2


def prompt(v: View, actions: list[str]) -> str:
    options = CONTROLS[v.kind].split() if len(actions) < MAX_CHANGES else []
    settings = {"focus": f"Focal depth {v.focus} mm. Yellow arrow marks the wires.",
                "flow": f"Beam angle {v.angle} degrees.",
                "planes": f"Rotation {v.rotation} degrees from transverse. The green marker indicates image left."}
    return (
        "Review the supplied synthetic ultrasound frame. " + GOALS[v.kind] + " " + settings.get(v.kind, "")
        + f" Previous adjustments: {', '.join(actions) or 'none'}. "
        "Return exactly one JSON object with keys frame (the number printed after FRAME) and action (one exact code). "
        "Choose accept if the image now meets the goal, reject if unusable and no correction remains. "
        "Otherwise choose one available adjustment to see a new image. "
        f"Available codes: {', '.join([*options, 'accept', 'reject'])}. No prose."
    )


def _local(model: str, message: str, image: bytes, timeout: float) -> str:
    url, name = model.rsplit("::", 1)
    if httpx.URL(url).host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("forward the local vision endpoint to loopback")
    encoded = base64.b64encode(image).decode()
    content = [{"type": "text", "text": message},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}]
    response = httpx.post(url.rstrip("/") + "/chat/completions", timeout=timeout, trust_env=False, json={
        "model": name, "temperature": 0, "max_tokens": 256, "messages": [{"role": "user", "content": content}],
    })
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def _respond(adapter: str, message: str, image: bytes, timeout: float) -> str:
    provider, model = adapter.split(":", 1)
    if provider == "local":
        return _local(model, message, image, timeout)
    with tempfile.TemporaryDirectory(prefix="sonobench-") as tmp:
        (Path(tmp) / "frame.png").write_bytes(image)
        if provider == "codex":
            argv = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                    "-m", model, "-c", 'model_reasoning_effort="low"', "-i", "frame.png", "--json",
                    "--", "Use only the attached image. No tools. " + message]
        elif provider == "agy":
            argv = ["agy", "--model", model, "--disable-slash-commands", "--output-format", "json",
                    "-p=Use view_file to see @frame.png in this directory. No shell, edits, other files or other tools. " + message]
        else:
            raise ValueError("use local:<base_url>::<model>, codex:<model> or agy:<model>")
        proc = _cli_turn(argv, tmp, timeout, 1)
        if proc.returncode:
            raise RuntimeError(f"{provider} exited {proc.returncode}")
        if provider == "codex":
            return _extract_codex_result(proc.stdout)[0]
        result = _parse_json_output(proc.stdout) or {}
        if result.get("status") != "SUCCESS":
            raise RuntimeError("agy failed")
        return result.get("response") or ""


def _decision(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        result = json.loads(text)
    except ValueError:
        return {}
    return result if isinstance(result, dict) and isinstance(result.get("action"), str) else {}


def _oracle(v: View, tag: int, score: float) -> str:
    # A privileged reachability check. Prefer a one-step fix over any two-step fix.
    if score >= PASS:
        return json.dumps({"action": "accept", "frame": tag})
    options = CONTROLS[v.kind].split()
    for steps in (1, 2):
        for action in options:
            candidate = v.adjust(action)
            for state in ([candidate] if steps == 1 else [candidate.adjust(b) for b in options]):
                if quality(state, acquire(state)) >= PASS:
                    return json.dumps({"action": action, "frame": tag})
    raise ValueError(f"unreachable fixture {v.case_id}")


def episode(v: View, adapter: str, directory: Path) -> dict:
    rng = random.Random(f"{v.seed}/{v.case_id}")
    tags = rng.sample(range(100, 1000), MAX_CHANGES + 1)
    history: list[dict] = []
    actions: list[str] = []
    started = time.monotonic()
    error = None
    for i, tag in enumerate(tags):
        rgb = acquire(v)
        score = quality(v, rgb)
        image = display(v, rgb, tag)
        file = f"{v.case_id}-{i}.png"
        (directory / file).write_bytes(image)
        message = prompt(v, actions)
        row = {"image": file, "sha256": hashlib.sha256(image).hexdigest(), "settings": asdict(v),
               "quality": score, "prompt": message, "tag": tag, "read": False, "action": None}
        history.append(row)
        try:
            raw = _oracle(v, tag, score) if adapter == "oracle" else _respond(adapter, message, image, 150)
        except (httpx.HTTPError, RuntimeError, OSError, KeyError, IndexError, ValueError) as exc:
            error = f"transport: {type(exc).__name__} {str(exc)[:140]}"
            break
        answer = _decision(raw)
        action = answer.get("action")
        row.update(action=action, read=str(answer.get("frame")) == str(tag), reply=raw[:512])
        if action in ("accept", "reject"):
            break
        if action not in CONTROLS[v.kind].split() or i == MAX_CHANGES:
            error = "invalid decision"
            break
        actions.append(action)
        v = v.adjust(action)
    good = history[-1]["quality"] >= PASS
    accepted = history[-1]["action"] == "accept"
    grounded = all(step["read"] for step in history)
    return {"case": v.case_id, "steps": history, "elapsed_s": round(time.monotonic() - started, 3),
            "error": error, "adequate": good, "false_accept": accepted and not good,
            "gain": round(history[-1]["quality"] - history[0]["quality"], 4),
            "passed": good and accepted and grounded and not error, "all_tags_read": grounded}


def _check_saved(done: list[dict], ids: list[str], directory: Path) -> None:
    if [e["case"] for e in done] != ids[:len(done)]:
        raise ValueError("inconsistent checkpoint order")
    for e in done:
        for i, step in enumerate(e["steps"]):
            image = directory / f"{e['case']}-{i}.png"
            if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != step["sha256"]:
                raise ValueError(f"missing or altered checkpoint frame {image.name}")


def run_phantom(args) -> int:
    """Checkpoint at every case boundary. Resume only a matching run, never replace a scored case."""
    if not args.out or len(args.adapter or []) != 1 or args.reps != 1:
        raise ValueError("phantom requires one --adapter, --out FILE and one repetition")
    path = Path(args.out).resolve()
    directory = path.with_name(path.name + ".frames")
    selected = set(args.case or [])
    cases = [v for v in initial_views(args.seed) if not selected or v.case_id in selected]
    if selected - {v.case_id for v in cases}:
        raise ValueError("unknown phantom case")
    config = {"protocol": PROTOCOL, "seed": args.seed, "adapter": args.adapter[0], "cases": [v.case_id for v in cases]}
    data = json.loads(path.read_text()) if path.exists() else {"config": config, "episodes": []}
    if data.get("config") != config:
        raise ValueError("output belongs to another run")
    directory.mkdir(parents=True, exist_ok=True)
    done = data["episodes"]
    _check_saved(done, config["cases"], directory)
    for v in cases[len(done):]:
        result = episode(v, args.adapter[0], directory)
        if (result["error"] or "").startswith("transport:"):
            raise RuntimeError(f"{v.case_id}: {result['error']} (rerun to resume)")
        done.append(result)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(path)
        if not args.json:
            print(v.case_id, result["passed"], [s["action"] for s in result["steps"]], result["error"], flush=True)
    print(json.dumps(data) if args.json else f"{sum(e['passed'] for e in done)}/{len(done)} passed")
    return 0
