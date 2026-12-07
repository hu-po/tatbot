"""Hardware profiles supply this deployment's controller addresses and e-stop.

A profile is a JSON file under config/profiles/ naming the driver backend,
controller addresses, e-stop device, and limit provenance for the shared CLI
motion gate.

Structural rules (decisions 2026-08-31):
- synthetic/example profiles carry ``"hardware": false`` and no driver
  stanza — they can never satisfy the gate by editing one field;
- the scrubbed public xArm profile ships with a null controller address;
- the private Tatbot profile (config/profiles/tatbot.json) carries the real
  addresses and is the implicit default ONLY where it exists — a public
  clone has no default profile and therefore no implicit hardware path.

Resolution: explicit name/path > $TATBOT_PROFILE > "tatbot" if present.
STDLIB ONLY — loaded by path from every interpreter, like tatbot_runlog.py.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SCHEMA = 1
ENV = "TATBOT_PROFILE"
DEFAULT_NAME = "tatbot"  # only used when its file exists (private rig)


class ProfileError(RuntimeError):
    """Profile missing, unreadable, or invalid; message says how to fix it."""


def profiles_dir(repo: Path) -> Path:
    return repo / "config" / "profiles"


def available(repo: Path) -> list[str]:
    d = profiles_dir(repo)
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def resolve_name(repo: Path, stated: str | None = None) -> str | None:
    """The profile to use, or None when nothing is stated and no default exists."""
    if stated:
        return stated
    env = os.environ.get(ENV, "").strip()
    if env:
        return env
    if (profiles_dir(repo) / f"{DEFAULT_NAME}.json").is_file():
        return DEFAULT_NAME
    return None


def load(repo: Path, stated: str | None = None) -> dict:
    """Load and schema-check a profile; raises ProfileError with guidance."""
    name = resolve_name(repo, stated)
    if name is None:
        known = ", ".join(available(repo)) or "none found"
        raise ProfileError(
            "no hardware profile stated: pass --profile <name> or set "
            f"{ENV}. Known profiles: {known}. Synthetic work can use "
            "'example'; driving an arm needs a completed hardware profile.")
    path = Path(name).expanduser()
    if path.suffix != ".json" or not path.is_file():
        path = profiles_dir(repo) / f"{name}.json"
    if not path.is_file():
        known = ", ".join(available(repo)) or "none found"
        raise ProfileError(f"profile '{name}' not found at {path}. Known: {known}")
    try:
        raw = path.read_bytes()
        p = json.loads(raw)
    except (OSError, json.JSONDecodeError) as e:
        raise ProfileError(f"profile {path} unreadable: {e}") from e
    if p.get("schema") != SCHEMA:
        raise ProfileError(f"profile {path}: unsupported schema {p.get('schema')!r}")
    if not p.get("name"):
        raise ProfileError(f"profile {path}: missing name")
    p["_path"] = str(path.resolve())
    p["_sha256"] = hashlib.sha256(raw).hexdigest()
    return p


def drawing_controller_field(repo: Path) -> str:
    """The xArm controller's profile field, bound by config/arms.json."""
    from tatbot_cli import arms

    try:
        return arms.load(repo)["xarm"].profile_ip_field
    except (KeyError, ValueError) as exc:
        raise ProfileError(f"config/arms.json: cannot resolve xarm controller binding ({exc})") from exc


def hardware_errors(repo: Path, p: dict) -> list[str]:
    """Structural prerequisites for the shared CLI motion gate."""
    try:
        controller_field = drawing_controller_field(repo)
    except ProfileError as exc:
        return [str(exc)]
    errs = []
    if p.get("hardware") is not True:
        errs.append("profile is not a hardware profile (hardware != true)")
    driver = p.get("driver")
    if not isinstance(driver, dict):
        errs.append("no driver stanza")
        return errs  # nothing more to check without one
    if not driver.get("backend"):
        errs.append("driver.backend missing")
    for field in (controller_field, "estop_device"):
        if not driver.get(field):
            errs.append(f"driver.{field} not stated — complete the profile "
                        "with your deployment's value")
    arm = p.get("arm") or {}
    if not (arm.get("limits") or {}).get("source"):
        errs.append("arm.limits.source missing (e.g. 'controller')")
    if not arm.get("provenance"):
        errs.append("arm.provenance missing — state where the values came from")
    return errs


def env_exports(p: dict) -> dict[str, str]:
    """Environment the launchers and drivers consume, from a gated profile."""
    driver = p.get("driver") or {}
    out = {ENV: p["name"]}
    if p.get("_path") and p.get("_sha256"):
        out["TATBOT_PROFILE_PATH"] = p["_path"]
        out["TATBOT_PROFILE_SHA256"] = p["_sha256"]
    if driver.get("estop_device"):
        out["TATBOT_ESTOP_DEVICE"] = str(driver["estop_device"])
    return out
