"""Adopt fixture-local ball geometry from labelled stereo holds and a separate verification tour."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tatbot_bridge import stack
from tatbot_bridge.station import installed_identity
from tatbot_description import repo_root
from tatbot_motion import probe_geometry, station

from tatbot_calib import joint_registration, paired_wrist


def _read(folder, marks, palette, arm):
    report = json.loads((folder / "approach.json").read_text())
    binding = report["binding"]
    identity = dict(binding["palette"])
    identity.pop("probe_m", None)
    if (report["mode"] != "palette" or report["plan_only"] or not report["ok"]
            or report["reference"]["moved"] or binding["arm"] != arm or identity != palette):
        raise ValueError("need a completed, stationary tour of the fitted palette")
    roles = list(binding["eyes"])
    rows = [json.loads(line) for line in (folder / "returns.jsonl").read_text().splitlines()]
    if len(rows) != len(marks) or len(roles) != 2:
        raise ValueError("supply a ball pair or null for every hold")
    for i, (row, mark) in enumerate(zip(rows, marks, strict=True)):
        views = row["views"]
        if row["step"] != i or [v["role"] for v in views] != roles:
            raise ValueError("unexpected hold or camera order")
        if mark is not None and (np.shape(mark) != (2, 2) or not np.isfinite(mark).all()):
            raise ValueError("expected two finite colour pixel coordinates")
        for v in views:
            if v["depth_metadata"]["serial"] != binding["eyes"][v["role"]][0]:
                raise ValueError("wrist serial changed")
        yield views, mark, row["heading_deg"]


def _observation(views, points, relative, model):
    # Use the first camera as the origin. The ball and square share one pair of images.
    pair = [dict(v, base_from_camera=m) for v, m in zip(views, (np.eye(4), np.linalg.inv(relative)), strict=True)]
    corners, gap = joint_registration.triangulate(pair)
    edge = np.linalg.norm(np.roll(corners, 1, axis=0) - corners, axis=1)
    if np.max(abs(edge - np.linalg.norm(model[1] - model[0]))) > 0.001:
        raise ValueError("reconstructed square disagrees with the inventory edge")
    rays = [dict(v, pixels=[p]) for v, p in zip(pair, points, strict=True)]
    ball, miss = joint_registration.triangulate(rays, count=1)
    if max(miss, gap) > 0.001:
        raise ValueError("inconsistent ball or tag rays")
    center = corners.mean(axis=0)
    rotation, _ = Rotation.align_vectors(corners - center, model)
    return rotation.inv().apply(ball[0] - center)


def _group(samples, relative, model):
    points = [_observation(v, mark, relative, model) for v, mark, _ in samples if mark is not None]
    headings = {h for _, mark, h in samples if mark is not None}
    if len(headings) < 3:
        raise ValueError("need at least three distinct labelled headings per group")
    center = np.mean(points, axis=0)
    worst = float(np.max(np.linalg.norm(points - center, axis=1)))
    if not worst <= 0.001:
        raise ValueError("ball observations disagree by over 1 mm")
    return {"tag_ball_m": center.tolist(), "holds": len(points), "max_error_m": worst}


def solve(fit, verify, edge):
    from fiducials import tag_model_corners

    model = tag_model_corners(edge)
    optics = [(np.array(v["k"]), np.array(v["dist"])) for v in fit[0][0]]
    for pair, _, _ in fit + verify:
        for v, (k, d) in zip(pair, optics, strict=True):
            if not np.array_equal(v["k"], k) or not np.array_equal(v["dist"], d):
                raise ValueError("wrist optics changed")
    pixels = [[p[j]["pixels"] for p, _, _ in fit] for j in range(2)]
    relative, rms = paired_wrist._relative(optics, pixels, model)
    train, holdout = (_group(group, relative, model) for group in (fit, verify))
    gap = np.linalg.norm(np.subtract(train["tag_ball_m"], holdout["tag_ball_m"]))
    if not (rms <= 1.0 and gap <= 0.001):
        raise ValueError("probe calibration exceeds 1 px stereo RMS or 1 mm held-out disagreement")
    return {"fit": train, "verify": holdout, "stereo_rms_px": rms, "verification_gap_m": float(gap)}


def candidate(root, annotations, arm, urdf, palette):
    groups = {}
    used = set()
    for group in ("fit", "verify"):
        samples = []
        for name, marks in annotations[group].items():
            if not name or Path(name).name != name or name == ".." or name in used:
                raise ValueError("need distinct fit and verification runs")
            used.add(name)
            samples.extend(_read(root / name, marks, palette, arm))
        if not samples:
            raise ValueError("empty palette tour")
        groups[group] = samples
    result = solve(groups["fit"], groups["verify"], palette["edge_m"])
    ball = np.asarray(palette["seat"]) @ np.r_[result["fit"]["tag_ball_m"], 1.]
    return probe_geometry.validate(urdf, {
        "schema": probe_geometry.SCHEMA, "revision": urdf.stem, "palette": palette,
        "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(), "ball_m": ball[:3].tolist(),
        "observations": annotations, **result,
    })


def main(arm):
    repo = repo_root()
    palette = installed_identity(repo)
    palette.pop("probe_m", None)
    urdf = station.fitted_palette_urdf(repo)
    record = candidate(stack.log_root() / "ros-approach", json.load(sys.stdin), arm, urdf, palette)
    target = probe_geometry.path(urdf)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        file = Path(folder) / target.name
        file.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        file.replace(target)
    print(json.dumps({k: v for k, v in record.items() if k != "observations"}))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except (OSError, KeyError, TypeError, ValueError, IndexError, cv2.error, np.linalg.LinAlgError) as exc:
        sys.exit(f"Cannot adopt probe geometry: {exc}")
