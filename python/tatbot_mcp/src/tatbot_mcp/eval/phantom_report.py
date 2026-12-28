"""Matched, offline image review. Verify the case order and frame content before comparing."""

from __future__ import annotations

import base64
import hashlib
import json
import statistics
from pathlib import Path

from tatbot_mcp.eval.phantom_eval import PROTOCOL
from tatbot_mcp.eval.phantom_views import GOALS, PASS

CATEGORIES = {
    "Depth & focus": ("range", "focus"),
    "Gain & contrast": ("brightness", "contrast"),
    "Colour flow": ("flow",),
    "Artifacts & contact": ("path", "bands"),
    "Probe alignment": ("marker", "planes"),
    "Frequency": ("probe",),
}


def _categories(cases: list[str]) -> dict[str, list[int]]:
    """Partition the matched case list once, preserving the indices for frame review."""
    groups: dict[str, list[int]] = {label: [] for label in CATEGORIES}
    for index, case in enumerate(cases):
        kind = case.split("-")[1]
        (label,) = (name for name, kinds in CATEGORIES.items() if kind in kinds)
        groups[label].append(index)
    return {label: indices for label, indices in groups.items() if indices}


def _episode(entry: dict, folder: Path, images: dict) -> dict:
    steps = []
    for i, row in enumerate(entry["steps"]):
        filename = f"{entry['case']}-{i}.png"
        if row["image"] != filename or Path(filename).name != filename:
            raise ValueError("unexpected frame path")
        raw = (folder / filename).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"frame mismatch: {filename}")
        if digest not in images:
            images[digest] = base64.b64encode(raw).decode()
        steps.append({k: row[k] for k in ("sha256", "quality", "read", "action", "reply", "prompt")})
    return {**entry, "steps": steps, "reached": any(s["quality"] >= PASS for s in steps)}


def _arm(path: Path, images: dict) -> dict:
    data = json.loads(path.read_text())
    config = data["config"]
    cases = config["cases"]
    if config["protocol"] != PROTOCOL or [e["case"] for e in data["episodes"]] != cases or not cases:
        raise ValueError(f"incomplete or incompatible run: {path.name}")
    entries = [_episode(e, path.with_name(path.name + ".frames"), images) for e in data["episodes"]]
    provider, _, model = config["adapter"].partition(":")
    totals = {k: sum(int(e[k]) for e in entries) for k in ("passed", "adequate", "false_accept", "reached", "all_tags_read")}
    return {"provider": provider, "model": model.split("::")[-1] or provider, "episodes": entries,
            "seed": config["seed"], "cases": cases, **totals,
            "seconds": round(statistics.median(e["elapsed_s"] for e in entries), 1),
            "gain": round(statistics.mean(e["gain"] for e in entries), 2)}


def build_report(paths: list[Path], out: Path) -> None:
    if out.suffix.lower() != ".html":
        raise ValueError("choose an HTML output path")
    images: dict[str, str] = {}
    arms = [_arm(path, images) for path in paths]
    first = arms[0]
    for arm in arms[1:]:
        if (arm["seed"], arm["cases"]) != (first["seed"], first["cases"]):
            raise ValueError("compare the same cases and seed")
        for a, b in zip(arm["episodes"], first["episodes"], strict=True):
            if any(a["steps"][0][k] != b["steps"][0][k] for k in ("sha256", "prompt", "quality")):
                raise ValueError("different initial observations")
    arms.sort(key=lambda arm: (-arm["passed"], -arm["adequate"], arm["seconds"]))
    template = Path(__file__).with_name("phantom_report.html").read_text()
    results = {"arms": arms, "images": images, "goals": GOALS, "threshold": PASS, "categories": _categories(first["cases"])}
    payload = json.dumps(results, separators=(",", ":"))
    out.write_text(template.replace("/*RESULTS*/", payload.replace("<", "\\u003c")))
