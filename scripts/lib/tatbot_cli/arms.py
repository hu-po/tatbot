"""Physical arm identities and their configuration bindings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PhysicalArm:
    id: str
    model: str  # config/arm-models/<model>.yaml: the kind of arm
    control_role: str
    profile_ip_field: str
    workspace_section: str
    urdf_prefix: str


def _physical_arm(arm_id: str, entry: dict) -> PhysicalArm:
    fields = set(PhysicalArm.__dataclass_fields__) - {"id"}
    if not isinstance(arm_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", arm_id):
        raise ValueError(f"invalid physical arm ID: {arm_id!r}")
    if (not isinstance(entry, dict) or set(entry) != fields
            or any(not (isinstance(v, str) and v.strip()) for v in entry.values())):
        raise ValueError(f"invalid physical arm entry: {arm_id}")
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", entry[field])
               for field in ("model", "workspace_section", "urdf_prefix", "profile_ip_field", "control_role")):
        raise ValueError(f"{arm_id}: invalid arm binding")
    if entry["workspace_section"] != entry["urdf_prefix"]:
        raise ValueError(f"{arm_id}: workspace and URDF must name the same physical chain")
    return PhysicalArm(id=arm_id, **entry)


def load(repo: Path) -> dict[str, PhysicalArm]:
    """Read identity references only; never open controller or calibration files."""
    path = repo / "config/arms.json"
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read arm registry: {exc}") from exc
    if (not isinstance(document, dict) or set(document) != {"schema", "arms"}
            or document["schema"] != "tatbot.arms/2"
            or not isinstance(document["arms"], dict) or not document["arms"]):
        raise ValueError("arm registry requires tatbot.arms/2 and at least one arm")
    result = {arm_id: _physical_arm(arm_id, entry) for arm_id, entry in document["arms"].items()}
    # Renaming an ID may keep the installed URDF and calibration sections, but
    # two IDs may never address one controller, kinematic chain or tool fit.
    for field in ("profile_ip_field", "workspace_section", "urdf_prefix"):
        values = [getattr(arm, field) for arm in result.values()]
        if len(values) != len(set(values)):
            raise ValueError(f"physical arms must have distinct {field} references")
    return result
