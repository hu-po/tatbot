"""Compare opposite wrist tilts with the same physical hub stickers in the D555.

Diagnostic only. A common wrist error could be caused by rigid translation of
the hub. Test that prediction in a different camera without fitting a correction.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from tatbot_bridge import capture

from tatbot_calib import paired_route, register


def _detector(inventory, name):
    """An extra decode pass for small, oblique hub tags on the noncontact tour."""
    from fiducials.detector import DetectorConfig, FiducialDetector

    config = DetectorConfig(scale=2., min_side_px=8., cell_margin=.30, refinement="edges")
    return FiducialDetector.from_inventory(inventory, config, target=name)


def additional(det, gray, stamp, primary):
    """Upsampling proposes an ID. Require four edges in the original image."""
    from fiducials.detector import refine_edges

    hits = det.detect(capture.COLOR, gray, stamp)
    counts = Counter(hit.tag_id for hit in hits)
    extra = {}
    for hit in hits:
        key = str(hit.tag_id)
        if key in primary or counts[hit.tag_id] != 1:
            continue
        uv = refine_edges(gray, hit.corners_px)
        if uv is None or not np.isfinite(uv).all():
            continue
        if np.linalg.norm(uv - hit.corners_px, axis=1).max() > 1.5:
            continue
        extra[key] = uv.tolist()
    return extra


def _rms(residual):
    rms = float(np.sqrt(np.mean(np.sum(np.square(residual), axis=-1))))
    if not np.isfinite(rms):
        raise ValueError("nonfinite hub projection")
    return rms


def _difference(plus, minus, tag, world, points, shift):
    """Change in corner error with the observed center discrepancy split symmetrically."""
    def error(r, offset):
        k, d = capture.k_dist(r["hub_intrinsics"])
        predicted = register._project(world, points(r, tag) + offset, k, d)
        return predicted - (r.get("extra_tags", {}) | r["tags"])[tag]

    # If FK overestimates the stationary palette's X, the physical camera
    # would have to be further toward -X than the reported pose.
    return error(plus, -shift / 2) - error(minus, shift / 2)


def _sensitivity(rows, matched, world, points):
    """Linearize the difference of mean squared errors for a fixed shift of each sticker.

    One nuisance vector per ID in mount coordinates, shared across all its
    sightings. Sum each sticker's derivatives before taking their norms.
    """
    by_step = {r["step"]: r for r in rows}
    gradient = {}
    for pair in matched:
        plus, minus = (by_step[step] for step in pair["steps"])
        shift = np.array(pair["center_change_mm"]) / 1000
        for tag in pair["tags"]:
            grad = _gradient(plus, minus, tag, world, points, shift)
            gradient[tag] = gradient.get(tag, 0.) + grad / (len(matched) * len(pair["tags"]))
    slope = {key: float(np.linalg.norm(g)) for key, g in gradient.items()}
    gap = float(np.mean([p["translated_rms_px"]**2 - p["fk_rms_px"]**2 for p in matched]))
    return {"mse_gap_px2": gap, "sensitivity_px2_per_mm": slope,
            "linearized_tie_mm": abs(gap) / sum(slope.values()) if sum(slope.values()) > 1e-9 else None}


def _gradient(plus, minus, tag, world, points, shift):
    def gap(offset):
        def shifted(row, key):
            rotation = np.asarray(row["base_from_mount"])[:3, :3]
            return points(row, key) + rotation @ offset

        def mse(delta):
            return _rms(_difference(plus, minus, tag, world, shifted, delta)) ** 2

        return mse(shift) - mse(np.zeros(3))

    # Central difference over a total displacement of one millimetre.
    return np.array([gap(axis) - gap(-axis) for axis in np.eye(3) * .0005])


def contrast(rows, scores, world, points):
    """Match by heading, height, absolute tilt and sticker. Weight each pose pair equally."""
    deltas = {step: np.asarray(delta) for score in scores.values()
              for step, delta in zip(score["candidate"]["steps"], score["candidate"]["delta_mm"], strict=True)}
    pairs = []
    for plus, minus in paired_route.opposite_tilts(rows):
        a, b = plus["step"], minus["step"]
        shift = deltas[a] - deltas[b]
        common = sorted(set(plus["tags"] | plus.get("extra_tags", {})) &
                        set(minus["tags"] | minus.get("extra_tags", {})))
        pair = {"steps": [a, b], "heading_deg": plus["heading_deg"], "height_mm": plus["height_mm"],
                "tilt_deg": plus["tilt_deg"], "tags": common, "center_change_mm": shift.tolist()}
        if common:
            for key, delta in (("fk_rms_px", np.zeros(3)), ("translated_rms_px", shift / 1000)):
                pair[key] = _rms([_difference(plus, minus, tag, world, points, delta) for tag in common])
        pairs.append(pair)
    matched = [p for p in pairs if p["tags"]]
    result = {"diagnostic_only": True, "pairs": pairs, "matched_pairs": len(matched)}
    if matched:
        result["placement"] = _sensitivity(rows, matched, world, points)
        for key in ("fk_rms_px", "translated_rms_px"):
            result[key] = float(np.sqrt(np.mean([p[key] ** 2 for p in matched])))
    return result


def _replay(folder, rows, det):
    """Keep raw captures primary. Recover extra references from the saved JPEGs after landing."""
    import cv2

    holds = {h["hold"]: h for h in map(json.loads, (folder / "holds.jsonl").read_text().splitlines())}
    for row in rows:
        step = row["step"]
        hold = holds[step]
        if hold["tags"] != row["tags"] or not 0 <= hold["still_rad"] <= register.STILL_RAD:
            raise ValueError("unmatched or moving overhead hold")
        path = folder / f"overhead-{step}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
        extra = {} if image is None else additional(det, image, hold["stamp_ns"], row["tags"])
        yield dict(row, extra_tags=extra, hub_intrinsics=hold["intrinsics"])


def report(exp, rows, scores):
    """Incomplete reference evidence never changes the paired calibration decision."""
    import cv2
    from fiducials import load_inventory

    cal = exp.cal
    try:
        inventory = load_inventory(cal.repo / "config/fiducials.json")
        name = register.wrist_target(cal.repo, cal.arm)
        target = inventory.target(name)

        def points(row, tag):
            return register.corner_points(cal.kin, cal.arm, row["q"], int(tag), target.edge_of(int(tag)))

        observed = list(_replay(cal.run.dir, rows, _detector(inventory, name)))
        result = contrast(observed, scores, exp.installed, points)
        result["jpeg_additions"] = {str(r["step"]): r["extra_tags"] for r in observed if r["extra_tags"]}
        result["primary_only"] = contrast([dict(r, extra_tags={}) for r in observed], scores, exp.installed, points)
        return result
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as error:
        return {"diagnostic_only": True, "why": str(error)}
