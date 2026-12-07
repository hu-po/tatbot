"""Prepare a short local Inkmap preview from one observer's body-pose JSONL."""

import argparse
import base64
import bisect
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tatbot_surface._rest_joints import REST_JOINTS_M
from tatbot_surface.anatomy import EXPECTED_BODY
from tatbot_surface.repo import repo_root
from tatbot_surface.tracked import TrackedSurface, pose_inputs, read_body_pose

MAX_BYTES = 64 * 1024**2
MAX_GAP_S = 0.5


def demo_messages():
    """Turn the catalogue's standing-neutral left limb, then remove its support."""
    names = list(REST_JOINTS_M)
    rest = np.array(list(REST_JOINTS_M.values()))
    elbow = rest[names.index("LeftForeArm")]
    axis = rest[names.index("LeftHand")] - elbow
    visible = {"LeftForeArm", "LeftHand", "LeftHandMiddle2", "LeftHandIndex2", "LeftHandPinky2"}
    for seq, degrees in [(0, 0), (1, 30), (2, 60), (3, 90), (6, 90), (7, 90), (8, 0)]:
        rotation = Rotation.from_rotvec(np.deg2rad(degrees) * axis / np.linalg.norm(axis))
        seen = [name in visible and not (seq == 6 and name == "LeftForeArm") for name in names]
        payload = {
            "frame": "world",
            "skeleton": "soma77",
            "body_id": "demo",
            "source": "measured",
            "motion_authority": False,
            "joint_names": names,
            "parents": [-1] * len(names),
            "pixels": [[0, 0]] * len(names),
            "visible_count": sum(seen),
            "on_arm_count": 0,
            "scale": 1.0,
            "reason": None,
            "camera": "synthetic",
            "calibration_id": "standing-neutral",
            "observer_epoch": "demo",
            "model": "catalogue",
            "visible": seen,
            "joints_m": (elbow + rotation.apply(rest - elbow)).tolist(),
        }
        version = 1 if seq == 0 else 2
        if seq == 7:
            payload.update(
                source="lost",
                joints_m=None,
                pixels=None,
                visible=None,
                visible_count=0,
                scale=None,
                reason="demo loss",
            )
        elif version == 2:
            payload.update(
                world_from_camera_xyzw=[0, 0, 0, 1],
                joint_rotations_camera_xyzw=[rotation.as_quat().tolist() if v else None for v in seen],
            )
        yield {
            "schema": f"tatbot.body-pose/{version}",
            "payload": payload,
            "seq": seq,
            "stamp": {"wall_ns": seq * 100_000_000, "mono_ns": 0, "basis": "normalized_unix_ns"},
            "producer": {"node": "synthetic", "sha": "demo", "pid": 0, "run_id": "demo"},
        }


def catalogue_forearm():
    """Synthetic right forearm clip from catalogue root orientations, with roll and loss."""
    catalog = json.loads((repo_root() / "config/inkmap/body-poses.json").read_text())
    names, rest = list(REST_JOINTS_M), np.array(list(REST_JOINTS_M.values()))
    elbow = rest[names.index("RightForeArm")]
    axis = rest[names.index("RightHand")] - elbow
    axis /= np.linalg.norm(axis)
    seen = [name in {"RightForeArm", "RightHand", "RightHandIndex2", "RightHandPinky2"} for name in names]
    reclined = Rotation.from_quat(catalog["poses"]["reclined-right-arm-supported"]["body_rotation_xyzw"])
    schedule = [
        (0, 0, 1, Rotation.identity(), "measured", None),
        (1, 200_000_000, 2, reclined, "measured", None),
        (3, 600_000_000, 2, Rotation.from_rotvec(np.deg2rad(20) * axis) * reclined, "measured", None),
        (4, 1_400_000_000, 2, None, "lost", "arm occludes view"),
        (5, 1_600_000_000, 2, Rotation.from_rotvec(np.deg2rad(40) * axis) * reclined, "measured", None),
    ]
    out = []
    for seq, dt_ns, version, rot, source, reason in schedule:
        lost = source == "lost"
        payload = {
            "frame": "world", "skeleton": "soma77", "body_id": "overhead", "source": source,
            "motion_authority": False, "joint_names": names, "parents": [-1] * len(names),
            "pixels": None if lost else [[0, 0]] * len(names), "visible": None if lost else seen,
            "visible_count": 0 if lost else sum(seen), "on_arm_count": 0, "scale": None if lost else 1.0,
            "reason": reason, "camera": "overhead_depth_color", "calibration_id": "catalogue-cal",
            "observer_epoch": "synth-1", "model": "catalogue",
            "joints_m": None if lost else (elbow + rot.apply(rest - elbow)).tolist(),
        }
        if not lost and version == 2:
            payload.update(world_from_camera_xyzw=[0, 0, 0, 1],
                           joint_rotations_camera_xyzw=[rot.as_quat().tolist() if v else None for v in seen])
        out.append({"schema": f"tatbot.body-pose/{version}", "payload": payload, "seq": seq,
                    "stamp": {"wall_ns": dt_ns, "mono_ns": 0, "basis": "normalized_unix_ns"},
                    "producer": {"node": "synthetic", "sha": "catalogue", "pid": 0, "run_id": "synthetic"}})
    return out


def _encoded(array, dtype):
    return base64.b64encode(array.astype(dtype).tobytes()).decode("ascii")


def _frame(message, time_ms):
    surface = read_body_pose(message)
    body = message["payload"]
    hidden = (
        list(REST_JOINTS_M)
        if body["source"] == "lost"
        else [name for name, seen in zip(body["joint_names"], body["visible"], strict=True) if not seen]
    )
    return {
        "time_ms": time_ms,
        "state": body["source"],
        "lost_joints": hidden,
        "roll": {**dict.fromkeys(surface.unposed_segments, "lost"), **surface.roll_sources},
        "faces": _encoded(surface.face_ids, "<u2"),
        "xyz": _encoded(surface.triangles_m, "<f4"),
    }


def _envelope_meta(message):
    if not isinstance(message, dict) or not isinstance(message.get("stamp"), dict) or not isinstance(message.get("payload"), dict):
        raise ValueError("expected a body-pose envelope object")
    stamp, seq = message["stamp"]["wall_ns"], message["seq"]
    if type(stamp) is not int or type(seq) is not int or min(stamp, seq) < 0:
        raise ValueError("expected nonnegative integer wall_ns and seq")
    body = message["payload"]
    stream = tuple(body.get(k) for k in ("body_id", "camera", "calibration_id", "observer_epoch"))
    return stamp, seq, stream


def _gap_time(old_time, time_ms, delta, seq_step, frame_ms):
    covered = min(frame_ms, delta / seq_step)
    if covered >= delta:
        return None
    at = old_time + covered
    if not (old_time < at < time_ms):
        at = (old_time + time_ms) / 2
    if not (old_time < at < time_ms):
        raise ValueError("exposure interval too small to place a distinct gap")
    return at


def prepare(messages, frame_ms):
    """Display each sample for at most frame_ms. Mark missing sequence slots too."""
    if isinstance(frame_ms, bool) or not isinstance(frame_ms, (int, float)) or not math.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("frame duration must be positive")
    frames = []
    size = 0
    previous = None
    for message in messages:
        stamp, seq, stream = _envelope_meta(message)
        if previous is None:
            start = stamp
            time_ms = 0.0
        else:
            old_stamp, old_seq, old_stream = previous
            old_time = (old_stamp - start) / 1e6
            time_ms = (stamp - start) / 1e6
            if stamp <= old_stamp or seq <= old_seq or stream != old_stream or time_ms <= old_time:
                raise ValueError("select one ordered body stream within a single registration and epoch")
            at = _gap_time(old_time, time_ms, (stamp - old_stamp) / 1e6, seq - old_seq, frame_ms)
            if at is not None:
                frames.append({"time_ms": at, "state": "gap"})
        frame = _frame(message, time_ms)
        size += len(json.dumps(frame)) + 128
        if size + 1024 > MAX_BYTES:
            raise ValueError("select a shorter excerpt (64 MiB replay limit)")
        frames.append(frame)
        previous = stamp, seq, stream
    if not frames:
        raise ValueError("empty body-pose track")
    return {"schema": "inkmap-pose-replay/1", "body": EXPECTED_BODY, "frames": frames}


@dataclass(frozen=True)
class ReplayPose:
    """Posed limb at one replay-clock instant; gaps and lost turns hold, never interpolate."""

    time_s: float
    state: str
    held: bool
    surface: TrackedSurface | None
    reason: str | None = None


def _parse_replay_rows(messages):
    rows, previous, start_ns = [], None, 0
    for message in messages:
        stamp, seq, stream = _envelope_meta(message)
        body = message["payload"]
        pose_inputs(message)  # validate even turns between render frames; pose the mesh on demand
        identity = (*stream, body.get("model"))
        if previous is None:
            start_ns = stamp
        elif stamp <= previous[0] or seq <= previous[1] or identity != previous[2]:
            raise ValueError("select one ordered body stream within a single registration and epoch")
        time_s = (stamp - start_ns) / 1_000_000_000
        if rows and time_s <= rows[-1][0]:
            raise ValueError("select one ordered body stream within a single registration and epoch")
        rows.append((time_s, seq, body["source"], message, body.get("reason")))
        previous = stamp, seq, identity
    if not rows:
        raise ValueError("empty body-pose track")
    return rows, previous[2]


class BodyReplay:
    """Ordered body-pose recording starting at t = 0 (holds on gaps and lost turns)."""

    def __init__(self, messages):
        rows, identity = _parse_replay_rows(messages)
        _, _, self.calibration_id, self.observer_epoch, self.model = identity
        self.synthetic = self.model == "catalogue" or any(
            isinstance(row[3].get("producer"), dict) and row[3]["producer"].get("node") == "synthetic" for row in rows
        )
        samples, last_message = [], None
        for idx, (time_s, seq, source, message, reason) in enumerate(rows):
            if source == "measured":
                last_message = message
            valid_until = time_s + MAX_GAP_S
            if idx + 1 < len(rows):
                next_t, next_seq = rows[idx + 1][0], rows[idx + 1][1]
                if next_seq - seq > 1:
                    valid_until = min(valid_until, time_s + (next_t - time_s) / (next_seq - seq))
            samples.append((time_s, source, last_message, reason if source == "lost" else None, valid_until))
        self._cached = (None, None)
        self._samples = tuple(samples)
        self._times = tuple(row[0] for row in samples)
        self.count, self.duration_s = len(samples), self._times[-1] - self._times[0]

    def at(self, t_s: float) -> ReplayPose:
        """Posed limb at replay time t_s. Gaps and lost samples report held=True without interpolation."""
        if isinstance(t_s, bool) or not isinstance(t_s, (int, float)) or not math.isfinite(t_s):
            raise ValueError("t_s must be finite")
        t = float(t_s)
        idx = bisect.bisect_right(self._times, t) - 1
        if idx < 0:
            return ReplayPose(t, "gap", True, None)
        sample_time, source, message, reason, valid_until = self._samples[idx]
        if message is not self._cached[0]:
            self._cached = (message, read_body_pose(message) if message is not None else None)
        surface = self._cached[1]
        if source == "lost":
            return ReplayPose(t, "lost", True, surface, reason)
        if t > sample_time and t >= valid_until:
            return ReplayPose(t, "gap", True, surface)
        return ReplayPose(t, "measured", False, surface)


def read_body_replay(path: Path | str) -> BodyReplay:
    """Load one body-pose JSONL recording (bodies.jsonl) starting at time zero."""
    with Path(path).open(encoding="utf-8") as stream:
        return BodyReplay(json.loads(line) for line in stream if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-ms", type=float, default=100)
    args = parser.parse_args()
    try:
        if args.demo:
            track = prepare(demo_messages(), args.frame_ms)
        else:
            with args.input.open() as f:
                track = prepare((json.loads(line) for line in f if line.strip()), args.frame_ms)
        encoded = json.dumps(track, separators=(",", ":"), allow_nan=False)
        with open(args.output, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            try:
                f.write(encoded)
                f.flush()
            except OSError:
                args.output.unlink()
                raise
    except (OSError, TypeError, KeyError, ValueError) as exc:
        parser.exit(2, f"body-pose replay: {exc}\n")


if __name__ == "__main__":
    main()
