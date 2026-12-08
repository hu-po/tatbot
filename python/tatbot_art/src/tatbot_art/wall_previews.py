"""Recorded robot renditions and scale previews for the Flash Wall."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml

from .acquire import REPO
from .inks import look
from .loop import measured


@lru_cache(maxsize=32)
def cartridge_name(tool_id: str) -> str:
    path = REPO / "config" / "tools" / f"{Path(tool_id).name}.yaml"
    if path.is_file():
        label = yaml.safe_load(path.read_text()).get("cartridge")
        if label:
            return label.split(",", 1)[0]
    return tool_id


def recipe(report: dict, catalog: dict) -> dict:
    refused = {layer["job"] for layer in report.get("refused", [])}
    layers = [layer for layer in report.get("layers", []) if layer.get("job") not in refused]
    inks = report.get("line_mm", dict.fromkeys(layer["ink"] for layer in layers))
    tools = report.get("tools", {})
    return {
        "strokes": list(dict.fromkeys(layer["fill"] for layer in layers)),
        "inks": [{"name": look(catalog, ink).name, "cartridge": cartridge_name(tools[ink]) if ink in tools else None}
                 for ink in inks],
    }


def read_report(directory: Path) -> dict:
    path = directory / "separation.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def describe(directory: Path, report: dict, catalog: dict) -> dict:
    return {"recipe": recipe(report, catalog), "canvas_mm": report.get("canvas_mm")}


def enrich(designs: dict, corpus: Path, catalog: dict, assets: dict) -> None:
    """Add rendition metadata without creating new voting records."""
    root = corpus / "separations"
    reports = {did: read_report(root / did) for did in designs}
    for did, design in designs.items():
        if report := reports[did]:
            design.update(describe(root / did, report, catalog))

    # Non-study alternates are opt-in via the uploaded asset and must come from the same original image.
    for directory in sorted(root.glob("*~*")):
        did, _, label = directory.name.partition("~")
        key = f"{directory.name}-drawn"
        if directory.name in designs or did not in designs or key not in assets or (directory / "study.json").is_file():
            continue
        report = read_report(directory)
        digest = reports[did].get("image_sha256")
        if not digest or digest != report.get("image_sha256") or "time" not in report:
            continue
        designs[did].setdefault("renditions", []).append({
            "id": directory.name, "label": label.replace("-", " "),
            "views": {"drawn": f"/_blob/{assets[key]}"}, **measured(report),
            **describe(directory, report, catalog),
        })
