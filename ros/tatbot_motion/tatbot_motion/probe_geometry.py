"""An owner-local tag-to-ball measurement. Nominal CAD remains the default for other fixtures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "tatbot.palette-probe/1"


def path(urdf: Path) -> Path:
    # Deployed layout: <workspace>/repo/urdf/<revision>.urdf and <workspace>/calib/.
    return urdf.resolve().parent.parent.parent / "calib" / f"probe-{urdf.stem}.json"


def validate(urdf, record):
    from tatbot_motion import station

    if (record["schema"] != SCHEMA or record["revision"] != urdf.stem
            or record["urdf_sha256"] != hashlib.sha256(urdf.read_bytes()).hexdigest()
            or station.palette_target(urdf) != "palette"):
        raise ValueError("probe calibration does not match this fixture")
    point = np.asarray(record["ball_m"], float)
    if point.shape != (3,) or not np.linalg.norm(point - station.nominal_ball(urdf)) <= station.FIX_HEIGHT_M:
        raise ValueError("measured probe lies outside the station tolerance")
    return record


def read(urdf: Path):
    source = path(urdf)
    if not source.exists():
        return None
    return validate(urdf, json.loads(source.read_text()))
