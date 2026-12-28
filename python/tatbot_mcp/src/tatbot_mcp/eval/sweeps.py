"""Build input files and bind recorded batches to the exact body, pose, support and seed."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import yaml

SITES = {
    "forearm-armrest": "right inner forearm",
    "calf-bed": "outer right calf",
    "chest-bed": "chest",
    "upper-arm-bed": "right upper arm",
}
VARIANTS = {
    "female-small": ("forearm-armrest", "seated-forearm-present"),
    "female-average": ("chest-bed", "supine-neck-extended-center"),
    "female-large": ("upper-arm-bed", "supine-arm-abducted-elbow-flexed-right"),
    "male-lean": ("calf-bed", "prone-feet-over-edge"),
    "male-average": ("upper-arm-bed", "supine-arm-overhead-right"),
    "male-large": ("chest-bed", "supine-knee-bolster"),
}
CATALOG = "sweeps.json"


def sweep_inputs(root: Path) -> Iterable[tuple[str, str, dict, dict]]:
    """Retain each golden's anatomical face and design when changing bodies and supports."""
    sim = root / "config/sim2"
    for key in (*SITES, *VARIANTS):
        site, pose = VARIANTS.get(key, (key, None))
        body = key if pose else "reference"
        raw = yaml.safe_load((sim / "scenarios" / f"{site}-ultrasound-sweep.yaml").read_text())
        golden = yaml.safe_load((sim / "golden" / f"{raw['golden_id']}.yaml").read_text())
        if pose:
            choice = golden["face_choice"]
            raw["body"] = body
            raw["body_placement"] = {"region": choice["region"], "pose": pose, "face": choice["chosen_face"]}
            raw["id"] = f"{site}-{body}-ultrasound-sweep"
            raw["scene"].update(id=raw["id"], title=f"Synthetic sweep {body} {pose}")
        yield site, body, raw, golden


def _geometry(root: Path) -> str:
    model = root / "config/body-models/mhr-soma-v1"
    paths = [model / "bodies.json", model / "poses.json", *sorted(model.glob("bodies/*.npy.xz")),
             *sorted((root / "config/sim2/supports").glob("*.yaml"))]
    digest = hashlib.sha256(json.dumps(list(sweep_inputs(root)), sort_keys=True).encode())
    for path in paths:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_sweeps(root: Path, directory: Path, seed: int) -> None:
    """Stamp before running Sim 2. Each output directory must contain the unedited batch artifacts."""
    directory.mkdir(parents=True, exist_ok=False)
    for _, _, raw, _ in sweep_inputs(root):
        (directory / f"{raw['id']}.yaml").write_text(yaml.safe_dump(raw))
    stamp = {"protocol": 3, "seed": seed, "geometry_sha256": _geometry(root)}
    (directory / CATALOG).write_text(json.dumps(stamp, indent=2) + "\n")


def _batch(root: Path, directory: Path, expected: dict) -> dict:
    src = str(root / "python/tatbot_contracts/src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tatbot_contracts.canonical import canonical_digest  # type: ignore[import-not-found]

    summary = json.loads((directory / "summary.json").read_text())
    scene = json.loads((directory / "inputs/scenario.json").read_text())
    episode = json.loads((directory / "batch/episode.json").read_text())
    batch = summary["batch"]
    if not (canonical_digest(scene) == scene["content_sha256"] == summary["scenario_sha256"] == episode["scenario_sha256"]
            and canonical_digest(episode) == episode["content_sha256"] == batch["content_sha256"]
            and episode["runspec_sha256"] == summary["runspec_sha256"]
            and episode["driver"] == summary["runspec"]["driver"]
            and episode["fidelity"] == summary["runspec"]["fidelity"]
            and episode["result"] == batch["result"] and episode["outcome"] == batch["outcome"]):
        raise ValueError(f"Unmatched Sim 2 records for {directory.name}")
    actual = {
        "design": scene["design"]["sha256"], "seed": scene["seed"], "pose": scene["pose_id"],
        "support": scene["support_id"], "identity": scene["identity"]["params"]["identity_sha256"],
        "golden": scene["golden_id"], "face": scene["placement"]["anchor"]["face"], "tool": scene["handpiece"]["id"],
    }
    if actual != expected or episode["seed"] != expected["seed"]:
        raise ValueError(f"Wrong geometry or seed for {directory.name}")
    return summary


def recorded_sweeps(root: Path, directory: Path, seed: int) -> Iterable[tuple[str, str, dict, dict]]:
    stamp = json.loads((directory / CATALOG).read_text())
    if stamp != {"protocol": 3, "seed": seed, "geometry_sha256": _geometry(root)}:
        raise ValueError("Stale sweep catalog or wrong seed. Regenerate inputs and batches together.")
    model = root / "config/body-models/mhr-soma-v1"
    poses = json.loads((model / "poses.json").read_text())["poses"]
    bodies = json.loads((model / "bodies.json").read_text())["bodies"]
    identities = {b["id"]: b["identity_sha256"] for b in bodies}
    for site, body, raw, golden in sweep_inputs(root):
        name = raw["id"]
        if yaml.safe_load((directory / f"{name}.yaml").read_text()) != raw:
            raise ValueError(f"Unexpected sweep input for {name}")
        pose = raw.get("body_placement", {}).get("pose", golden["pose_id"])
        expected = {
            "design": raw["design"]["sha256"], "seed": seed, "pose": pose, "support": poses[pose]["support_id"],
            "identity": identities[body], "golden": raw["golden_id"], "face": golden["face_choice"]["chosen_face"],
            "tool": raw["tool_id"],
        }
        summary = _batch(root, directory / name, expected)
        if summary["scenario"] != name:
            raise ValueError(f"Wrong scenario for {name}")
        yield site, body, expected, summary
