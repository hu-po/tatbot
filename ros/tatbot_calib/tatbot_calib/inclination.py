"""Check repeated D555 residuals at fixed TCP position, with a neutral view around each tilt."""
from __future__ import annotations

import json
import math
import time
from contextlib import closing

import numpy as np
from tatbot_bridge import capture
from tatbot_motion import station

from tatbot_calib import approach_plan as plan
from tatbot_calib import geometry, register, registration_watch, wristcam

PHASES = ("neutral", "tilted", "neutral", "tilted", "neutral")


def neutral(pose):
    """Remove the shortest swing from tool-down, keeping the twist about vertical."""
    rotation = pose[:3, :3] @ np.diag([1., -1., -1.])
    angle = math.degrees(math.atan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1]))
    upright = register._hold_pose(pose[:3, 3], angle, "x", 0.)
    if not 0.1 < geometry.turn_deg(pose, upright) <= 20.00001:
        raise ValueError("expected a tilted registration hold of at most 20 degrees")
    return upright, angle


def _targets(exp, run, numbers):
    folder = register.run_path(run)
    report = json.loads((folder / "report.json").read_text())
    if report["refused"] or report["joint"]["site"]["binding"] != exp.binding:
        raise ValueError("need a passing joint tour with the same arm, tool, cameras, palette and registration")
    rows = [json.loads(line) for line in (folder / "holds.jsonl").read_text().splitlines()]
    reached = {row["hold"]: row for row in rows if row["reached"] and row["still_rad"] <= register.STILL_RAD}
    for number in numbers:
        row = reached.get(int(number))
        if row is None:
            raise ValueError(f"missing still registration hold {number}")
        pose = np.asarray(row["tcp_target"], float)
        q = np.asarray(row["q"], float)
        if (pose.shape != (4, 4) or q.shape != (exp.cal.kin.n,) or not np.isfinite(pose).all()
                or not np.isfinite(q).all() or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
                or np.linalg.det(pose[:3, :3]) < 0 or register.off_hold(exp.cal.kin, q, pose)):
            raise ValueError(f"invalid registration hold {number}")
        yield int(number), pose


def _block(cal, start, number, pose, via):
    upright, heading = neutral(pose)
    steps = []
    q = start
    if via is not None:
        staging = register._hold_pose(upright[:3, 3], via, "x", 0.)
        q = plan.checked(cal, q, staging)
        steps.append(plan.Step(staging, q, 0))
    for phase in PHASES:
        goal = upright if phase == "neutral" else pose
        q = plan.checked(cal, q, goal)
        plan.check_pose(cal.kin, q, goal)
        sample = {"source_hold": number, "phase": phase}
        steps.append(plan.Step(goal, q, 0, heading_deg=heading, sample=sample))
    return steps


def route(exp, start, run, *numbers):
    """Replan every leg and landing from scratch. Never command a saved joint vector."""
    if not exp.cal.world_parts():
        raise ValueError("inclination test requires the station collision scene")
    home = register.rest_heading_deg(exp.cal.kin)
    turns = sorted(wristcam.HEADINGS_DEG, key=lambda angle: abs(math.remainder(angle - home, 360.)))
    steps = []
    for number, pose in _targets(exp, run, numbers):
        neutral(pose)
        for via in [None, *turns]:
            try:
                block = _block(exp.cal, start, number, pose, via)
            except (RuntimeError, ValueError) as error:
                exp.cal.say(f"skip entry to hold {number} via {via}: {error}")
                continue
            steps.extend(block)
            start = block[-1].q
            break
        else:
            raise ValueError(f"no checked inclination route to hold {number}")
    return steps


def _exposure(exp, detector, target, camera, step, number, q):
    import cv2

    cal = exp.cal
    shot = camera.capture(time.time_ns())
    after = cal.rig.joints()
    tags = detector.detect(capture.COLOR, shot["image"], shot["stamp_ns"])
    row = register.hold_row(number, step.pose, q, after, shot, tags)
    if row["calibration_id"] != exp.binding["bundle"] or not row["still_rad"] <= register.STILL_RAD:
        raise ValueError("overhead optics changed or the arm moved during capture")
    scores = registration_watch.errors(cal.kin, target, exp.installed, np.asarray(row["q"]),
                                       {int(k): v for k, v in row["tags"].items()},
                                       *capture.k_dist(row["intrinsics"]))
    row.update(step.sample, tags_px=scores, median_px=float(np.median(list(scores.values()))) if scores else None)
    if not cv2.imwrite(str(cal.run.dir / f"overhead-{number}.jpg"), shot["image"]):
        raise OSError("could not save overhead image")
    cal.log("holds.jsonl", row)
    return row


def observe(ns, exp, detector, steps, move):
    from fiducials import load_inventory

    cal = exp.cal
    inventory = load_inventory(cal.repo / "config/fiducials.json")
    target = inventory.target(register.wrist_target(cal.repo, cal.arm))
    rows = []
    with closing(capture.Camera(cal.repo)) as camera:
        for n, step in enumerate(steps):
            station.require_fresh(exp.fix, ns.run_started)
            q, _ = move(cal, step, n)
            # Keep the pose stationary across the running observer's confirmation window.
            if step.sample is None:
                continue
            time.sleep(registration_watch.CONFIRM)
            row = _exposure(exp, detector, target, camera, step, n, q)
            rows.append(row)
            score = "no tags" if row["median_px"] is None else f"{row['median_px']:.2f} px"
            cal.say(f"view {n + 1}/{len(steps)} source {row['source_hold']} {row['phase']}: {score}")
    return rows


def summary(rows):
    """Count only complete blocks. Keep missing views explicit in the report."""
    blocks = []
    for i in range(0, len(rows), len(PHASES)):
        group = rows[i:i + len(PHASES)]
        if tuple(r["phase"] for r in group) != PHASES or len({r["source_hold"] for r in group}) != 1:
            raise ValueError("incomplete inclination block")
        medians = [row["median_px"] for row in group]
        common = sorted(set.intersection(*(set(row["tags_px"]) for row in group)))
        blocks.append({"source_hold": group[0]["source_hold"], "median_px": medians,
                       "common_tags_px": {tag: [row["tags_px"][tag] for row in group] for tag in common}})
    why = [f"hold {b['source_hold']}: no sticker common to all five views"
           for b in blocks if not b["common_tags_px"]]
    return {"ok": bool(blocks) and not why, "why": why, "blocks": blocks}
