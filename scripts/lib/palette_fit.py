"""Which palette is on the rig, and what each palette is.

The rig carries one palette at a time and swaps it with the work: merged palette v9 with its seventeen ink caps for
a tattoo, the capless ultrasound palette v1 for a marker drawing or an ultrasound scan. `config/palette_geometry.json`
describes every palette: its URDF, its CAD design, the tool kinds it `serves`, and its `relay` (the e-stop, probe and
machine switch on it and the node they plug into). Its caps are `config/palette.yaml`'s (ink_spec.load_palette).

The fitted palette follows the fitted tool: it is the one that `serves` the tool's kind (tool_spec.active_tool_id,
so the ROS owner's fitted cartridge, else git's seed). Fitting a needle cartridge (`tatbot ros cartridge fit`) fits
the ink palette; fitting the marker or the ultrasound probe fits the capless one. `tatbot ros palette fit` overrides
that on the ROS owner, in `calib/palette.json` beside its deployed repo (the directory `tatbot ros deploy` makes and
never syncs, as cartridge_fit's), until the next cartridge fit clears it. Stdlib only: the CLI reads it.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cartridge_fit
import tool_spec

SCHEMA = "tatbot.palette-fit/1"
REGISTRY = "config/palette_geometry.json"
RELAY_LINES = ("estop", "probe")   # a GPIO line name, or USB: a Pico on the relay node's USB
USB = "usb"


@dataclass(frozen=True)
class Relay:
    """The electronics a palette carries, and the node they plug into (config/nodes.json `role`)."""
    role: str
    estop: str
    probe: str
    probe_touched: str   # the probe line's level while touched: high or low
    machine: str | None
    camera: bool


@dataclass(frozen=True)
class Palette:
    """A palette as the CLI and the stack choose by it; its measured rims are ink_spec.palette_geometry's."""
    revision: str
    urdf: str          # repo-relative
    cad_design: str
    serves: tuple[str, ...]
    relay: Relay

    def urdf_path(self, repo) -> Path:
        return Path(repo) / self.urdf


def registry(repo) -> dict:
    return json.loads((Path(repo) / REGISTRY).read_text())


def revisions(repo) -> list[str]:
    return list(registry(repo)["palettes"])


def spec(repo, revision: str | None = None) -> Palette:
    """The palette `revision`, else the fitted one; ValueError for one the registry does not describe."""
    reg = registry(repo)
    revision = revision or fitted(repo)
    entry = reg["palettes"].get(revision)
    if entry is None:
        raise ValueError(f"{REGISTRY} describes no palette {revision!r} (it has {', '.join(reg['palettes'])})")
    relay = entry["relay"]
    lines = {line: relay.get(line) for line in RELAY_LINES}
    if relay.get("machine") is not None:
        lines["machine"] = relay["machine"]
    for line, value in lines.items():   # baked into a relay's systemd unit: a bare word
        if not isinstance(value, str) or not re.fullmatch(r"\w+", value):
            raise ValueError(f"{REGISTRY} {revision}: relay.{line} is a GPIO line name or {USB!r}, not {value!r}")
    if relay.get("probe_touched") not in ("high", "low"):
        raise ValueError(f"{REGISTRY} {revision}: relay.probe_touched is high or low, not {relay.get('probe_touched')!r}")
    return Palette(revision=revision, urdf=entry["urdf"], cad_design=entry["cad_design"], serves=tuple(entry["serves"]),
                   relay=Relay(role=relay["role"], estop=relay["estop"], probe=relay["probe"],
                               probe_touched=relay["probe_touched"], machine=relay.get("machine"),
                               camera=bool(relay.get("camera"))))


def urdf(repo, revision: str | None = None) -> Path:
    """The fitted (or named) palette's URDF."""
    return spec(repo, revision).urdf_path(repo)


def carrying(repo, part: str) -> Palette:
    """The one palette whose relay carries `part` (`machine`, the tattoo machine's switch and its bench supply on the
    same node; `camera`, the probe-ball camera): what they hang off whichever palette is fitted."""
    found = [spec(repo, rev) for rev in revisions(repo)]
    found = [palette for palette in found if getattr(palette.relay, part)]
    if len(found) != 1:
        raise ValueError(f"{REGISTRY}: {len(found)} palettes carry a {part}; the verbs for it expect one")
    return found[0]


def serving(repo, kind: str) -> str | None:
    """The palette whose `serves` names this tool kind, or None where none does."""
    found = [rev for rev, entry in registry(repo)["palettes"].items() if kind in entry["serves"]]
    if len(found) > 1:
        raise ValueError(f"{REGISTRY}: {', '.join(found)} all serve {kind!r}; one palette serves a kind")
    return found[0] if found else None


# --- the owner's record -------------------------------------------------------------------------
def path(repo) -> Path:
    """The override, beside the fitted cartridge's record in the ROS owner's calib/."""
    return cartridge_fit.calib_dir(repo) / "palette.json"


def load(repo) -> dict | None:
    """The record, or None where none was written."""
    try:
        record = json.loads(path(repo).read_text())
    except FileNotFoundError:
        return None
    if record.get("schema") != SCHEMA or not isinstance(record.get("revision"), str):
        raise ValueError(f"{path(repo)}: not a {SCHEMA} record")
    return record


def for_tool(repo) -> tuple[str, str]:
    """(the palette serving the fitted tool's kind, that tool); ValueError when no palette serves it."""
    tool = tool_spec.load_active_tool(repo)
    revision = serving(repo, tool.kind)
    if revision is None:
        raise ValueError(f"no palette in {REGISTRY} serves {tool.tool_id}'s kind {tool.kind!r}: name it in one's "
                         "`serves`, or fit one with `tatbot ros palette fit`")
    return revision, tool.tool_id


def fitted(repo) -> str:
    """The palette on the rig: the owner's override, else the one serving the fitted tool."""
    record = load(repo)
    return record["revision"] if record else for_tool(repo)[0]


def fit(repo, revision: str, *, note: str = "") -> dict:
    """Override the tool's palette with `revision` until the next cartridge fit (clear)."""
    spec(repo, revision)   # one the registry describes
    record = {"schema": SCHEMA, "revision": revision, "note": note,
              "fitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    target = path(repo)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(target.name + ".tmp")
    staged.write_text(json.dumps(record, indent=1) + "\n")
    staged.replace(target)
    return record


def clear(repo) -> dict | None:
    """Drop the override, so the palette follows the tool again; the record it was, or None."""
    record = load(repo)
    if record is not None:
        path(repo).unlink()
    return record


def status(repo) -> dict:
    """The fitted palette, where that comes from, and what it carries: the report `tatbot ros palette` prints."""
    record = load(repo)
    palette = spec(repo)
    if record:
        source = {"source": "override", "fitted_utc": record["fitted_utc"], "note": record.get("note", "")}
    else:
        source = {"source": "tool", "tool_id": for_tool(repo)[1]}
    return {"revision": palette.revision, **source, "serves": list(palette.serves), "relay": vars(palette.relay),
            "revisions": revisions(repo)}
