"""`ros2 run tatbot_bridge page_watch [--seconds 30] [--json]`: monitor overhead constellation tracking on the tatbot bus.

Subscribes (read only) to `tatbot/tracking/constellation/overhead` (`tatbot.overhead-corners/1`) on the tatbot bus,
transforms observed marker corners into `<arm>/base_link` through the arm's adopted registration when available,
and prints per-sample summaries (and optional `--until-measured` early exit).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from contextlib import closing

import numpy as np

from tatbot_bridge import constellation, stack


def finite(value, digits=3):
    return round(float(value), digits) if np.isfinite(value) else None


def describe(sample: dict, world_from_arm_base, now_ns: int) -> dict:
    corners_w = sample["corners_world"]
    stamp_ns = sample["capture_ns"] or sample["stamp_ns"]
    row = {
        "source": sample["source"],
        "marker_count": len(corners_w),
        "marker_ids": sorted(corners_w),
        "age_ms": round((now_ns - stamp_ns) / 1e6, 1) if stamp_ns else None,
        "sigma_mm": finite(sample["sigma_m"] * 1000),
    }
    if corners_w:
        pts_w = np.concatenate(list(corners_w.values()), axis=0)
        row["world_xyz_mm"] = np.round(pts_w.mean(axis=0) * 1000, 2).tolist()
        if world_from_arm_base is not None:
            corners_b = constellation.base_from_world_corners(world_from_arm_base, corners_w)
            pts_b = np.concatenate(list(corners_b.values()), axis=0)
            row["base_xyz_mm"] = np.round(pts_b.mean(axis=0) * 1000, 2).tolist()
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="page_watch", description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--config", default="", help="stack.yaml (default: the installed one)")
    ap.add_argument("--registration", default="", help="arm-registration-xarm-current.json (default: stack.yaml registration.xarm)")
    ap.add_argument("--endpoint", default="", help="default: the bus router's lan endpoint (config/nodes.json)")
    ap.add_argument("--json", action="store_true", help="one JSON line per sample, then a summary line")
    ap.add_argument("--until-measured", action="store_true", help="end at the first measured sample, not --seconds")
    a = ap.parse_args(argv)
    cfg = stack.load(a.config)
    arm = "xarm"
    if a.registration:
        cfg["registration"] = {**(cfg.get("registration") or {}), arm: a.registration}
    wfb = stack.world_from_arm_base(cfg, arm)
    reg_path = stack.registration_path(cfg, arm)
    reg_calibration = json.loads(reg_path.read_text()).get("calibration_id") if wfb is not None else None
    endpoint = a.endpoint or stack.bus_endpoint()
    print(f"# {constellation.TOPIC} on {endpoint} for {a.seconds:g} s (read only); registration "
          f"{reg_path if wfb is not None else 'absent'}", file=sys.stderr)
    rows, lock, measured_seen, closed = [], threading.Lock(), threading.Event(), threading.Event()

    def on_sample(zsample):
        sample = constellation.parse(zsample.payload.to_bytes())
        if sample is None:
            return
        with lock:
            if closed.is_set():
                return
            row = describe(sample, wfb, time.time_ns())
            rows.append(row)
            print(json.dumps(row) if a.json else
                  f"{row['source']:8s} markers {row['marker_count']} ids {row['marker_ids']} "
                  f"age {row['age_ms']} ms sigma {row['sigma_mm']} mm "
                  f"world {row.get('world_xyz_mm')} base {row.get('base_xyz_mm')}", flush=True)
            if row["source"] == "measured" and a.until_measured:
                measured_seen.set()

    try:
        bus = stack.open_bus(endpoint)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 5
    with closing(bus):
        sub = bus.declare_subscriber(constellation.TOPIC, on_sample)
        try:
            measured_seen.wait(a.seconds)
        except KeyboardInterrupt:
            pass
        finally:
            sub.undeclare()
    with lock:
        closed.set()
        measured = [r for r in rows if r["source"] == "measured"]
        summary = {
            "topic": constellation.TOPIC,
            "endpoint": endpoint,
            "seconds": a.seconds,
            "samples": len(rows),
            "measured": len(measured),
            "lost": len(rows) - len(measured),
            "registration": str(reg_path) if wfb is not None else None,
            "registration_calibration_id": reg_calibration,
            "last": measured[-1] if measured else (rows[-1] if rows else None),
        }
        print(json.dumps({"summary": summary}) if a.json else "summary " + json.dumps(summary, indent=1))
    return 0 if measured else 1


if __name__ == "__main__":
    sys.exit(main())
