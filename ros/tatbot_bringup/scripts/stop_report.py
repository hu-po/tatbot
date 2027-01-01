"""Offline latch replay for a local draw and its recorded stack. No ROS graph or motion."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import flight_summary
import numpy as np

# Analysis conventions, never sent to the controller. As in flight_summary, compare joint speed in rad/s.
QUIET = 0.005
DWELL = 0.100
MAX_GAP = 0.010
STALE = 2  # names.hpp kLatchEstopStale


def _ms(seconds):
    return round(float(seconds * 1000), 3)


def _health(rows):
    """Repeated controller reports are expected between updates. Never count them as new observations."""
    if not all(np.isfinite(rows[k]).all() for k in ("q", "qd", "t")):
        return "nonfinite feedback"
    dt = np.diff(rows["t"])
    if np.any(dt <= 0) or np.any(dt > MAX_GAP):
        return "driver clock reversal or gap"
    stamps = rows["controller_us"].astype(np.int64)
    if np.any(stamps <= 0) or np.any(np.diff(stamps) < 0):
        return "missing or reversed controller clock"
    updates = np.flatnonzero(np.diff(stamps) > 0) + 1
    if np.any((np.diff(stamps) == 0) & np.any(np.diff(rows["q"], axis=0) != 0, axis=1)):
        return "position changed without controller update"
    if np.any(np.diff(stamps) > MAX_GAP * 1e6) or np.any(
            np.diff(rows["t"][np.r_[0, updates, len(rows) - 1]]) > MAX_GAP):
        return "controller feedback gap"
    return None


def _excursion(rows, kin):
    """Endpoint alone hides overshoot. Resolve excursions along and across the tool axis at the first sample."""
    poses = np.array([kin.fk(q.astype(float)) for q in rows["q"]])
    delta = (poses[:, :3, 3] - poses[0, :3, 3]) * 1000
    axial = delta @ poses[0, :3, 2]
    radial = np.linalg.norm(delta, axis=1)
    transverse = np.linalg.norm(delta - np.outer(axial, poses[0, :3, 2]), axis=1)
    step = np.linalg.norm(np.diff(delta, axis=0), axis=1)
    # Differentiate on the controller clock, not the host's repeated copies of a report.
    dt = np.diff(rows["controller_us"].astype(np.int64)) / 1e6
    speed = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
    return {key: round(float(value), 5) for key, value in {
        "path_mm": step.sum(), "peak_mm": radial.max(), "final_mm": radial[-1],
        "peak_at_ms": _ms(rows["t"][radial.argmax()] - rows["t"][0]),
        "forward_mm": axial.max(), "reverse_mm": -axial.min(), "transverse_mm": transverse.max(),
        "return_from_forward_peak_mm": axial.max() - axial[-1],
        "peak_sampled_speed_mm_s": speed.max(initial=0),
    }.items()}


def _heartbeat(rows, i, end, kin, timeout):
    age = float(rows["estop_age_s"][i])
    if not np.isfinite(age) or age < 0:
        return {"gap": "no last heartbeat time"}
    result = {"age_at_latch_ms": _ms(age)}
    if timeout is not None:
        result["timeout_ms"] = _ms(timeout)
        result["age_minus_timeout_ms"] = _ms(age - timeout)
    # Last receive time is inferred from age. Bracket it, then start at the first driver sample on/after it.
    start = int(np.searchsorted(rows["t"], rows["t"][i] - age))
    if not 0 < start < i or _health(rows[start - 1:i + 1]):
        return {**result, "gap": "no continuous pre-latch bracket"}
    result["start_offset_ms"] = _ms(rows["t"][start] - rows["t"][i] + age)
    if kin is not None:
        result["before_latch_tcp"] = _excursion(rows[start:i + 1], kin)
        if not _health(rows[i:end]):
            result["through_hold_tcp"] = _excursion(rows[start:end], kin)
    return result


def _hold(rows, kin):
    """Bound the analysis by the latch. Never use a subsequent recovery or another stop to supply stillness."""
    issue = _health(rows)
    if issue:
        return {"gap": issue}
    t = rows["t"]
    above = np.flatnonzero(np.max(np.abs(rows["qd"]), axis=1) >= QUIET)
    quiet = int(above[-1] + 1) if len(above) else 0
    out = {"observed_ms": _ms(t[-1] - t[0]), "controller_updates": int(np.count_nonzero(np.diff(rows["controller_us"])))}
    if quiet == len(t) or t[-1] - t[quiet] < DWELL:
        return {**out, "gap": "insufficient terminal quiet interval"}
    out["terminal_quiet_start_ms"] = _ms(t[quiet] - t[0])
    if kin is not None:
        out["tcp_to_quiet"] = _excursion(rows[:quiet + 1], kin)
        out["tcp_full_hold"] = _excursion(rows, kin)
    return out


def analyze(rows, kin=None, timeout=None):
    """Input is a single draw window from a v2 flight ring. All durations use driver ticks unless labelled."""
    if len(rows) < 2 or not np.isfinite(rows["t"]).all() or np.any(np.diff(rows["t"]) <= 0):
        raise ValueError("missing or unordered flight window")
    events = []
    edges = np.diff(np.r_[0, rows["latched"].astype(int), 0])
    for i, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        reason = int(rows["latch_reason"][i])
        hold = rows[i:end]
        event = {"reason": reason, "flight_s": float(rows["t"][i]), "samples": len(hold)}
        if not i:
            event["gap"] = "already latched at start"
        elif _health(rows[i - 1:i + 1]):
            event["gap"] = "gap across latch"
        else:
            event.update(_hold(hold, kin))
            if reason == STALE:
                event["heartbeat"] = _heartbeat(rows, i, end, kin, timeout)
        if end < len(rows) and not _health(rows[end - 1:end + 1]):
            event["unlatch_ms"] = _ms(rows["t"][end] - rows["t"][i])
        else:
            event["recovery_gap"] = "unlatch not observed continuously"
        events.append(event)
    return events


def _geometry(draw):
    """Prefer a missing measurement over today's tool or calibration."""
    from scan_report import Bag

    descriptions = {msg.data for _, msg, _ in Bag(draw).read(["/robot_description"])}
    if len(descriptions) != 1:
        raise ValueError("need one consistent recorded robot description")
    urdf = descriptions.pop()
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "tatbot_description"), str(root / "tatbot_motion")]
    from tatbot_motion import Kinematics

    text = ElementTree.fromstring(urdf).findtext(".//param[@name='estop_timeout_s']")
    return Kinematics(urdf, "xarm"), float(text) if text else None, hashlib.sha256(urdf.encode()).hexdigest()


def report(draw, stack):
    meta, owner = (json.loads((p / "meta.json").read_text()) for p in (draw, stack))
    ran = [row["stack_run"] for row in map(json.loads, (draw / "run.jsonl").read_text().splitlines()) if row["kind"] == "stack_run"]
    ref = ran[-1] if ran else None   # a drawing resumed under another stack names that one last
    if owner["run_id"] != ref or owner["workflow"] != "ros-stack":
        raise ValueError(f"the drawing ran under {ref}, not under this stack")
    path = flight_summary.ring_path(stack, "xarm")
    header = flight_summary.header(path)
    if header.get("version") != 2 or "realtime0" not in header or header["arm"] != "xarm":
        raise ValueError("need a v2 xarm flight ring with realtime0")
    rows = flight_summary.read(path)
    start, end = (datetime.fromisoformat(meta[key]).timestamp() - header["realtime0"]
                  for key in ("started_at", "ended_at"))
    window = rows[(rows["t"] >= start) & (rows["t"] <= end)]
    gaps = []
    if not len(window) or window["t"][0] - start > MAX_GAP or end - window["t"][-1] > MAX_GAP:
        gaps.append("incomplete flight coverage")
    if len(window) and np.any(np.diff(window["t"]) > MAX_GAP):
        gaps.append("driver sample gap")
    try:
        kin, timeout, digest = _geometry(draw)
    except (ImportError, RuntimeError, ValueError, OSError, ElementTree.ParseError) as exc:
        gaps.append(f"recorded geometry unavailable: {exc}")
        kin = timeout = digest = None
    events = analyze(window, kin, timeout)
    if not events:
        gaps.append("no latch observed in this window")
    return {"schema": "tatbot.stop-report/1", "draw": meta["run_id"], "stack": ref,
            "revision": meta.get("revision"), "hardware": owner.get("hardware"),
            "recorded_urdf_sha256": digest, "realtime0": header["realtime0"], "samples": len(window),
            "quiet_rad_s": QUIET, "minimum_quiet_ms": _ms(DWELL), "max_gap_ms": _ms(MAX_GAP),
            "gaps": gaps, "latches": events, "physical_verdict": "inconclusive",
            "limitations": "Driver feedback and recorded kinematics only. No switch edge, independent motion, "
                           "load, electrical output, needle cycles or punctures."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draw", type=Path)
    parser.add_argument("stack", type=Path)
    args = parser.parse_args()
    try:
        result = report(args.draw, args.stack)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (subprocess.CalledProcessError, KeyError, IndexError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"physical_verdict": "inconclusive", "error": str(exc)}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
