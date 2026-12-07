#!/usr/bin/env python3
"""Wrist D405 captures without an executor (`tatbot vision capture`).

Each capture is capture-<k>.npz (per-pixel median depth of 8 to 255 frames per
camera, the depth intrinsics, the depth unit, one colour frame, the joints it
was asked to stamp) followed by capture-<k>.done. docs/surface-formats.md
"Wrist captures" is the contract; the keys written here are exactly the ones
listed there.

    vision_capture.py once <dir> --k 1 --joints j1..j7
    vision_capture.py once ... --fake          # tilted-plane synthetic depth

Direct capture runs in the wrist camera owner's system Python. It stores the
D405's native Z16 samples and their measured metres per unit from the active
depth sensor. Synthetic capture needs only numpy.

This process never touches the arm.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

DEPTH_W, DEPTH_H, DEPTH_FPS = 640, 480, 30
MIN_FRAMES = 8
MAX_FRAMES = 255  # valid_<role> stores the number of samples in a uint8.
D405_UNITS_M = 0.0001
D405_RANGE_M = (0.07, 0.5)
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts/lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()

import arm_model  # noqa: E402
import wrist_claim  # noqa: E402
from wrist_cameras import capture_roles, optical_frames  # noqa: E402

ARM = "xarm"


def registry_cameras() -> dict[str, str]:
    """Map the xArm's locally owned wrist camera roles to serials."""
    from tatbot_cli import nodes
    from wrist_cameras import for_arm

    try:
        cams = for_arm(REPO, ARM, nodes.this_node(nodes.load(REPO)))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"vision_capture: wrist ownership refused: {e}")
    roles = {c.get("role"): c["serial"] for c in cams if c.get("role")}
    try:
        retained = optical_frames(REPO, arm=ARM, stream='depth')
    except (OSError, ValueError) as error:
        sys.exit(f'vision_capture: {ARM} camera roles lack retained wrist geometry: {error}')
    if not roles or not set(roles).issubset(retained):
        sys.exit(f'vision_capture: {ARM} camera roles lack retained wrist geometry '
                 f'(registry {sorted(roles)}; retained {list(retained)})')
    return {r: roles[r] for r in retained if r in roles}


def valid_mask(raw: np.ndarray) -> np.ndarray:
    """0 means no measurement; 65535 means the stereo match saturated."""
    return (raw > 0) & (raw < 65535)


# --- cameras -----------------------------------------------------------------


class RealSense:
    """One serial-bound D405 supplying native depth and RGB from the same frameset."""

    def __init__(self, role: str, serial: str):
        import pyrealsense2 as rs

        self.role, self.serial = role, serial
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, DEPTH_W, DEPTH_H, rs.format.z16, DEPTH_FPS)
        cfg.enable_stream(rs.stream.color, DEPTH_W, DEPTH_H, rs.format.rgb8, DEPTH_FPS)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        try:
            self.units_m = float(profile.get_device().first_depth_sensor().get_depth_scale())
            if not np.isfinite(self.units_m) or self.units_m <= 0:
                raise ValueError(f"{role}: invalid device depth scale {self.units_m}")
            i = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
            self.intrinsics = np.array([i.fx, i.fy, i.ppx, i.ppy, i.width, i.height], dtype=np.float64)
            for _ in range(DEPTH_FPS):  # one second for auto-exposure before the retained burst
                self.pipe.wait_for_frames()
        except BaseException:
            self.pipe.stop()
            raise
        self.color_frame = None

    def read_depth(self) -> np.ndarray:
        frames = self.pipe.wait_for_frames()
        self.color_frame = frames.get_color_frame()
        return np.asanyarray(frames.get_depth_frame().get_data()).copy()

    def read_color(self) -> np.ndarray | None:
        return np.asanyarray(self.color_frame.get_data()).copy() if self.color_frame else None

    def close(self) -> None:
        self.color_frame = None
        self.pipe.stop()


# The synthetic plane's tilt per role: the xArm's two carriers look at it from either side.
FAKE_TILT_RAD = {"wrist_2": 0.12, "wrist_1": -0.08}


class FakeCamera:
    """A tilted plane ~150 mm away with a hole and D405-like noise, for dry runs."""

    def __init__(self, role: str, seed: int):
        self.role, self.serial = role, f"fake-{role}"
        self.units_m = D405_UNITS_M
        self.intrinsics = np.array([385.0, 385.0, DEPTH_W / 2, DEPTH_H / 2, DEPTH_W, DEPTH_H])
        self.rng = np.random.default_rng(seed)
        tilt = FAKE_TILT_RAD.get(role, 0.10 + 0.02 * seed)
        fx, fy, ppx, ppy = self.intrinsics[:4]
        v, u = np.mgrid[0:DEPTH_H, 0:DEPTH_W]
        rays = np.stack([(u - ppx) / fx, (v - ppy) / fy, np.ones_like(u, dtype=np.float64)], -1)
        n = np.array([np.sin(tilt), 0.3 * np.sin(tilt), np.cos(tilt)])
        n /= np.linalg.norm(n)
        self.z_m = 0.15 / (rays @ n)  # ray-plane intersection, plane 150 mm along its normal
        self.hole = (u - 200) ** 2 + (v - 300) ** 2 < 40**2

    def read_depth(self) -> np.ndarray:
        noise = self.rng.normal(0.0, 0.0004, self.z_m.shape)
        raw = np.round((self.z_m + noise) / self.units_m).astype(np.uint16)
        raw[self.hole] = 0
        raw[self.rng.random(raw.shape) < 0.02] = 0
        return raw

    def read_color(self) -> np.ndarray:
        return np.full((DEPTH_H, DEPTH_W, 3), 200, dtype=np.uint8)

    def close(self) -> None:
        pass


def open_cameras(fake: bool, from_owner: bool) -> list:
    """Open the xArm's registered cameras or the selected synthetic or owner feed."""
    if fake and from_owner:
        raise ValueError('fake and owner capture are mutually exclusive')
    roles = capture_roles(REPO).get(ARM)
    if not roles:
        raise ValueError(f'{ARM}: no wrist camera is configured')
    if from_owner:
        from capture_owner import OwnerCameras
        cams = OwnerCameras(registry_cameras(), repo=REPO)
    elif fake:
        cams = [FakeCamera(r, seed=i) for i, r in enumerate(roles)]
    else:
        cams = []
        with contextlib.ExitStack() as opening:
            for role, serial in registry_cameras().items():
                cam = RealSense(role, serial)
                opening.callback(cam.close)
                cams.append(cam)
            opening.pop_all()  # all cameras opened; the caller owns them now
    for c in cams:
        fx, fy, ppx, ppy, w, h = c.intrinsics
        print(f"vision_capture: {c.role} ({c.serial}) depth {int(w)}x{int(h)} fx {fx:.1f} fy {fy:.1f} "
              f"pp ({ppx:.1f}, {ppy:.1f}); {c.units_m * 1000:.4f} mm per unit", flush=True)
    return cams


# --- one capture ---------------------------------------------------------------


def median_depth(cam, frames: int = MIN_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel median of the valid samples of `frames` depth frames, and the valid count."""
    stack = np.stack([cam.read_depth() for _ in range(frames)]).astype(np.float32)
    cam.raw_depth = stack.astype(np.uint16)
    valid = valid_mask(stack)
    stack[~valid] = np.nan
    count = valid.sum(axis=0).astype(np.uint8)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are holes, handled below
        med = np.nanmedian(stack, axis=0)
        mad = np.nanmedian(np.abs(stack-med[None]), axis=0)
    cam.temporal_mad_m = np.nan_to_num(mad, nan=0.0)*cam.units_m
    med = np.where(count > 0, np.nan_to_num(med, nan=0.0), 0.0)
    return np.clip(np.round(med), 0, 65534).astype(np.uint16), count


def _camera_arrays(cam, frames: int, arrays: dict) -> str:
    """Fill `arrays` with one camera's evidence; return its report line."""
    depth, count = median_depth(cam, frames)
    if hasattr(cam, "evidence_arrays"):
        arrays.update(cam.evidence_arrays())
    color = cam.read_color()
    arrays[f"depth_{cam.role}"] = depth
    arrays[f"valid_{cam.role}"] = count
    arrays[f"temporal_mad_m_{cam.role}"] = cam.temporal_mad_m.astype(np.float32)
    arrays[f"raw_depth_{cam.role}"] = cam.raw_depth
    arrays[f"frames_{cam.role}"] = np.int64(frames)
    arrays[f"units_m_{cam.role}"] = np.float64(cam.units_m)
    arrays[f"intrinsics_{cam.role}"] = np.asarray(cam.intrinsics, dtype=np.float64)
    if color is not None and color.ndim == 3 and color.shape[2] == 3:
        arrays[f"color_{cam.role}"] = color
    good = count > 0
    med_mm = float(np.median(depth[good])) * cam.units_m * 1000.0 if good.any() else float("nan")
    flag = "" if D405_RANGE_M[0] * 1000 <= med_mm <= D405_RANGE_M[1] * 1000 else " !range"
    return f"{cam.role} valid {100 * good.mean():5.1f}% median {med_mm:6.1f} mm{flag}"


def _wrist_window(cams) -> dict[str, int] | None:
    """The intersection of the selected wrist intervals, not their union."""
    timestamps = [[r['metadata']['timestamps'].get('normalized_unix_ns') for r in cam.records]
                  for cam in cams]
    if not timestamps or not all(row and all(type(t) is int and t > 0 for t in row) for row in timestamps):
        return None
    window = {'after_ns': max(min(row) for row in timestamps),
              'before_ns': min(max(row) for row in timestamps)}
    if window['after_ns'] > window['before_ns']:
        raise ValueError('wrist capture windows do not overlap')
    return window


def _check_frame_count(frames: int) -> None:
    if not MIN_FRAMES <= frames <= MAX_FRAMES:
        raise ValueError(f"--frames must be between {MIN_FRAMES} and {MAX_FRAMES}")


def capture(cams: list, out_dir: Path, k: int, joints, t_wall: float,
            frames: int = MIN_FRAMES) -> Path:
    _check_frame_count(frames)
    if hasattr(cams, "begin_capture"):
        cams.begin_capture(frames)
    arrays: dict[str, np.ndarray] = {
        "camera_roles": np.array(json.dumps([cam.role for cam in cams])),
        "joints": np.asarray(joints, dtype=np.float64).reshape(-1),   # the arm's, in its model's order
        "k": np.int64(k),
        "t_wall": np.float64(t_wall),
    }
    report = []
    for cam in cams:
        report.append(_camera_arrays(cam, frames, arrays))
    window = _wrist_window(cams) if hasattr(cams, 'begin_capture') else None

    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"capture-{k}.npz"
    sidecar = out_dir / f"capture-{k}.window.json"
    done = out_dir / f"capture-{k}.done"
    tmp = out_dir / f".capture-{k}.tmp.npz"
    with open(tmp, "wb") as fh:  # a file object keeps numpy from appending a second .npz
        np.savez_compressed(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    done.unlink(missing_ok=True)  # an earlier capture at this index must not vouch for this one
    sidecar.unlink(missing_ok=True)
    os.replace(tmp, final)
    if window is not None:
        sidecar.write_text(json.dumps(window) + "\n")
    done.touch()
    print(f"capture {k}: " + " | ".join(report), flush=True)
    return final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("once", help="one capture without the executor (bench aid)")
    o.add_argument("dir", type=Path)
    o.add_argument("--k", type=int, default=1)
    o.add_argument("--joints", type=float, nargs="+", metavar="J",
                   help="the arm's joint readings, rad, in its model's order (config/arm-models; default zeros)")
    source = o.add_mutually_exclusive_group()
    source.add_argument("--fake", action="store_true", help="synthetic tilted-plane depth; no cameras opened")
    source.add_argument("--from-owner", action="store_true", help="subscribe to the existing D405 owner; never open a camera")
    o.add_argument("--frames", type=int, default=MIN_FRAMES,
                   help=f"frames per camera per capture ({MIN_FRAMES} to {MAX_FRAMES})")
    a = ap.parse_args(argv)
    try:
        _check_frame_count(a.frames)
    except ValueError as error:
        ap.error(str(error))
    count = len(arm_model.for_arm(ARM, REPO).arm)
    joints = a.joints or [0.0] * count
    if len(joints) != count:
        ap.error(f"--joints takes the {ARM}'s {count} joints, not {len(joints)}")
    # the devices themselves: claimed first, so the drawing stack's idle viewer feed lets go of them (wrist_claim)
    with contextlib.ExitStack() as stack:
        if not (a.fake or a.from_owner):
            stack.callback(wrist_claim.Claim().release)
        cams = open_cameras(a.fake, a.from_owner)
        for cam in cams:
            stack.callback(cam.close)
        path = capture(cams, a.dir, a.k, joints, time.time(), a.frames)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
