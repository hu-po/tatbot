#!/usr/bin/env python3
"""The bench M0 numbers from a driver flight ring (<run>/<arm>-flight.bin, or .bin.zst once a later stack has
compressed it; ros/README.md "Flight log").

    python3 flight_summary.py RUN_DIR [--no-tip] [--since S] [--until S]

RUN_DIR is a ros-stack run (`tatbot ros logs last --workflow ros-stack`). Prints one JSON line:
  records, seconds         what the ring holds
  period_max_ms            the longest gap between records (400 Hz = 2.5 ms); jitter_ms = that - 2.5
  rt_period_max_ms         the driver's own read-to-read maximum
  latches                  each latch: reason, e-stop state and frame age at the latch, the fastest
                           joint in the 50 ms before, and how long until every joint read < 5 mrad/s
  tip_lag_mm               signed lag of the measured tip behind the command along the commanded tcp +z
                           (toward the paper) while running unlatched: p50, p99, max (the guard trips
                           at 0.8 mm held 0.15 s). Needs tatbot_motion and $TATBOT_REPO; --no-tip skips it.
  tracking                 while the commanded tip moves at drawing speed (1-20 mm/s, held 0.3 s): the
                           measured tip minus the sent one in mm along the path, across it and along the
                           tool axis (p50, p95, p99), per-joint |error| in encoder counts (p95), how much
                           larger it is in the 0.3 s after a joint reverses, and the seconds measured.
                           --since/--until (Unix s, version 2 rings) narrow it to one draw or wave.
Both compare each measurement with the command it answers, the arm model's command_delay_s before it, as the
driver's guards do: 95 ms earlier on the xArm.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

J = ("q", "qd", "effort", "cmd_q", "sent_q", "sent_qd")
_TAIL = [("estop_age_s", "<f4"), ("rt_period_max_ms", "<f4"), ("estop_ok", "u1"), ("latched", "u1"),
         ("latch_reason", "u1"), ("phase", "u1")]
DTYPES = {
    1: np.dtype([("t", "<f8"), *((name, "<f4", 7) for name in J), *_TAIL]),
    # 2 adds the controller's compensation effort, rotor temperatures and output header (id, its µs clock)
    2: np.dtype([("t", "<f8"), *((name, "<f4", 7) for name in (*J, "compensation", "rotor_temp")),
                 ("controller_id", "<u4"), ("controller_us", "<u8"), *_TAIL]),
}
DTYPE = DTYPES[2]
RUNNING = 1
ENCODER_RAD = 2 * np.pi / 16471   # nominal encoder resolution reference for quantization checks


def ring_path(run_dir: Path, arm: str) -> Path:
    """The run's flight ring: <arm>-flight.bin, or .bin.zst once a later stack has compressed it."""
    plain = Path(run_dir).expanduser() / f"{arm}-flight.bin"
    packed = plain.with_name(plain.name + ".zst")
    return packed if packed.is_file() and not plain.is_file() else plain


def _raw(path: Path) -> bytes:
    if path.suffix == ".zst":
        return subprocess.run(["zstd", "-dcq", str(path)], check=True, capture_output=True).stdout
    return path.read_bytes()


def _first_line(path: Path) -> bytes:
    if path.suffix != ".zst":
        with open(path, "rb") as f:
            return f.readline()
    with subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        line = proc.stdout.readline()
        proc.kill()
    return line


def header(path: Path) -> dict:
    """The ring's header line: version, arm, record bytes and, from version 2, realtime0 (Unix s at t == 0), or
    clock=sim on a sim arm, whose t is the sim server's clock."""
    words = _first_line(path).decode().split()
    out = {"version": int(words[1]), "arm": words[2], "record_bytes": int(words[-1])}
    out.update((k, v if k == "clock" else float(v)) for k, _, v in (w.partition("=") for w in words[3:-1]) if v)
    return out


def read(path: Path) -> np.ndarray:
    raw = _raw(path)
    line, _, body = raw.partition(b"\n")
    words = line.split()
    dtype = DTYPES.get(int(words[1]))
    size = int(words[-1])
    if dtype is None or size != dtype.itemsize:
        raise ValueError(f"{path}: version {words[1].decode()} with {size}-byte records, which this reader does not know")
    return np.frombuffer(body[: len(body) // size * size], dtype=dtype)


def summarize(r: np.ndarray, model, kin=None) -> dict:
    """The ring's numbers, its columns read by the arm's model (scripts/lib/arm_model.py): the revolute chain's speed."""
    t = r["t"] - r["t"][0] if len(r) else r["t"]
    gaps = np.diff(t) * 1000 if len(t) > 1 else np.zeros(1)
    out = {"records": int(len(r)), "seconds": round(float(t[-1]) if len(t) else 0.0, 1),
           "period_max_ms": round(float(gaps.max()), 3), "jitter_ms": round(float(gaps.max()) - 2.5, 3),
           "rt_period_max_ms": round(float(r["rt_period_max_ms"].max()) if len(r) else 0.0, 3), "latches": []}
    speed = np.abs(r["qd"][:, model.arm_index]).max(axis=1) if len(r) else np.zeros(0)
    for i in np.flatnonzero(np.diff(r["latched"].astype(int)) == 1) + 1:
        before = speed[(t >= t[i] - 0.05) & (t < t[i])]
        still = np.flatnonzero((t >= t[i]) & (speed < 0.005))
        out["latches"].append({"t": round(float(t[i]), 3), "reason": int(r["latch_reason"][i]),
                               "estop_ok": int(r["estop_ok"][i]), "estop_age_s": round(float(r["estop_age_s"][i]), 3),
                               "qd_max_before": round(float(before.max()) if len(before) else 0.0, 4),
                               "still_after_ms": round(float(t[still[0]] - t[i]) * 1000, 1) if len(still) else None})
    running = (r["phase"] == RUNNING) & (r["latched"] == 0)
    if kin is not None and running.any():
        out.update(_tip(answered(r, model.command_delay_s), kin, model))
    return out


def answered(r: np.ndarray, delay_s: float) -> np.ndarray:
    """The ring with each record's commands (cmd_q, sent_q, sent_qd) the ones its measurement answers, sent `delay_s`
    before it (the arm model's command_delay_s); a record with none that old goes. A delay of 0 leaves the ring."""
    if delay_s <= 0 or not len(r):
        return r
    sent = np.searchsorted(r["t"], r["t"] - delay_s, side="right") - 1
    out = r[sent >= 0].copy()
    for name in ("cmd_q", "sent_q", "sent_qd"):
        out[name] = r[name][sent[sent >= 0]]
    return out


def _tip(r: np.ndarray, kin, model) -> dict:
    """tip_lag_mm and tracking over the running, unlatched records of a ring whose commands are the answered ones."""
    running = (r["phase"] == RUNNING) & (r["latched"] == 0)
    if not running.any():
        return {}
    lag = []
    for i in np.flatnonzero(running)[:: max(1, int(running.sum()) // 20000)]:
        cmd, meas = kin.fk(r["cmd_q"][i].astype(float)), kin.fk(r["q"][i].astype(float))
        lag.append(float((cmd[:3, 3] - meas[:3, 3]) @ cmd[:3, 2]))
    lag = np.asarray(lag) * 1000
    return {"tip_lag_mm": {"p50": round(float(np.median(lag)), 3), "p99": round(float(np.percentile(lag, 99)), 3),
                           "max": round(float(lag.max()), 3), "samples": int(len(lag))},
            "tracking": tracking(r[running], kin, model)}


def _pct(x, ps=(50, 95, 99)) -> dict:
    return {f"p{p}": round(float(np.percentile(x, p)), 3) for p in ps}


def tracking(r: np.ndarray, kin, model, step: int = 4, min_mm_s: float = 1.0, max_mm_s: float = 20.0) -> dict:
    """Measured minus sent tip while the command moves at drawing speed (every `step`th record), split along the
    commanded path, across it and along the tool axis; the revolute joints' errors in encoder counts, and near
    reversals."""
    r = r[np.isfinite(r["sent_q"][:, 0])][::step]
    if len(r) < 50:
        return {"seconds": 0.0}
    t = r["t"]
    pc, pm, z = np.empty((len(r), 3)), np.empty((len(r), 3)), np.empty((len(r), 3))
    for k in range(len(r)):
        cmd = kin.fk(r["sent_q"][k].astype(float))
        pc[k], z[k] = cmd[:3, 3], cmd[:3, 2]
        pm[k] = kin.fk(r["q"][k].astype(float))[:3, 3]
    dt = np.gradient(t)
    v = np.gradient(pc, axis=0) / dt[:, None]
    speed = np.linalg.norm(v, axis=1) * 1000
    contiguous = np.r_[True, np.diff(t) < 0.03]
    window = max(1, int(round(0.3 / (0.0025 * step))))
    steady = np.convolve((speed > min_mm_s) & (speed < max_mm_s) & contiguous, np.ones(window) / window, "same") > 0.99
    if not steady.any():
        return {"seconds": 0.0}
    e = (pm - pc) * 1000
    u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    along, depth = (e * u).sum(1), (e * z).sum(1)
    cross = np.linalg.norm(e - along[:, None] * u - depth[:, None] * z, axis=1)
    counts = np.abs(r["q"][:, model.arm_index] - r["sent_q"][:, model.arm_index]).astype(float) / ENCODER_RAD
    reversal = []
    for c, j in enumerate(model.arm):
        s = np.sign(r["sent_qd"][:, j])
        near = np.zeros(len(r), bool)
        for i in np.flatnonzero((s[1:] != s[:-1]) & (s[1:] != 0)) + 1:
            near |= (t >= t[i]) & (t < t[i] + 0.3)
        a, b = counts[steady & near, c], counts[steady & ~near, c]
        reversal.append(round(float(np.percentile(a, 95) / max(np.percentile(b, 95), 1e-9)), 2)
                        if len(a) > 20 and len(b) > 20 else None)
    return {"seconds": round(float(steady.sum() * np.median(np.diff(t))), 1),
            "speed_mm_s": _pct(speed[steady], (50, 95)),
            "along_mm": _pct(along[steady]), "cross_mm": _pct(cross[steady]), "depth_mm": _pct(depth[steady]),
            "joint_counts_p95": [round(float(np.percentile(counts[steady, c], 95)), 2) for c in range(len(model.arm))],
            "reversal_ratio_p95": reversal}


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(prog="flight_summary.py", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir")
    parser.set_defaults(arm="xarm")
    parser.add_argument("--no-tip", action="store_true")
    parser.add_argument("--since", type=float, help="Unix s: only records from then")
    parser.add_argument("--until", type=float, help="Unix s: only records until then")
    args = parser.parse_args(argv)
    ring = ring_path(Path(args.run_dir), args.arm)
    if not ring.is_file():
        print(f"no flight ring at {ring}", file=sys.stderr)
        return 2
    from tatbot_description import arm_model

    kin = None
    if not args.no_tip:
        from tatbot_description import robot_description
        from tatbot_motion import Kinematics

        kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
    r = read(ring)
    realtime0 = header(ring).get("realtime0")
    if args.since or args.until:
        if realtime0 is None:
            print("--since/--until need a version 2 ring (its header carries realtime0)", file=sys.stderr)
            return 2
        wall = r["t"] + realtime0
        r = r[(wall >= (args.since or -np.inf)) & (wall <= (args.until or np.inf))]
    print(json.dumps({"ring": str(ring), "realtime0": realtime0, **summarize(r, arm_model.for_arm(args.arm), kin)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
