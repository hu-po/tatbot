#!/usr/bin/env python3
"""The scan of one draw or touch run with an ultrasound probe (`tatbot ros scan-report RUN_ID`), on the ros node.

    python3 scan_report.py RUN_ID [--surface-now]
    python3 scan_report.py --list
    python3 scan_report.py --newest

Reads the run's bag and writes <run>/scan/, which outlives the bag:
- report.html: one self-contained page, laid out for the kiosk's portrait screen, that also opens from disk;
- summary.json: the readings and a verdict on the contact, what `--list` and the kiosk's History show;
- place-N.png: at each place the probe tilted on the skin, its pictures averaged into one wide one;
- volume.nrrd: the echoes compounded into one grid (mm), for 3D Slicer and other medical viewers.

What it takes from the bag:
- the raw lines, re-read through the stack's own ContactWatch (tatbot_ultrasound.contact) and echo filter
  (tatbot_ultrasound.echo), so "coupled" and "echo" mean here what they mean live;
- display-only Bone, Muscle and Vessel labels on each coupled picture (tatbot_ultrasound.labels); air and
  uncoupled frames carry none. The words name what the picture shows and make no medical claim;
- each picture's bone surfaces (the bone topic, paired by stamp);
- the probe's pose per frame from tf (world <- the ultrasound frame), the run's events and draw phases;
- the overhead depth frame that best sees the limb around the coupled frames. The arm hides the limb in most of a
  run's frames, so `--surface-now` takes a fresh frame instead: valid only while the limb has not moved since.

Frames: every frame from PAD_S before the first coupled frame to PAD_S after the last, one per EVERY_S elsewhere,
at most MAX_FRAMES. It reads files only and moves nothing. It refuses (exit 6) while a draw or touch runs: a bag is
hundreds of megabytes, and the arm's loop shares this node. A scan already made by this version is not made again.

The ultrasound node starts `--newest` when it starts and after each draw run, so the scan is ready before anyone opens
it. That one waits until the arm has been idle for QUIET_S, and starts over when a run begins while it works.
"""
from __future__ import annotations

import argparse
import base64
import bisect
import contextlib
import dataclasses
import fcntl
import gzip
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKFLOWS = ("ros-draw", "ros-touch")
ARM_WORKFLOWS = (*WORKFLOWS, "ros-register", "ros-calib", "ros-approach", "ros-station")   # runs a scan waits for
QUIET_S = 5.0                # --newest: the arm idle this long first
POLL_S = 0.5
PAD_S = 12.0                 # every frame this long either side of the coupled stretch
EVERY_S = 1.0                # one frame per this elsewhere
MAX_FRAMES = 1500            # keeps the page under ~10 MB
PHANTOM_FLOOR = 8            # a simulated line off the skin stays under this level (the fake link's blank is 2)
PIXEL_MM = 0.4               # the picture's pixel
JPEG_QUALITY = 70
VOXEL_M = 0.0008             # the echo volume's voxel, coarser when the scan would pass MAX_VOXELS
MAX_VOXELS = 4_000_000
MAX_COMPOUNDED = 3000        # coupled frames compounded at most, evenly spread
GOOD_SHARE = 0.5             # of the face's lines, on the median coupled frame: a scan worth reading
FILL_GAP_MM = 4.0            # slices this close are joined into one block; farther apart, what is between was not seen
FLAT_MM = 2.0                # pictures that span less than this across their plane are one slice
ON_SKIN_SHARE = 0.05         # of the face's lines: fewer, as the probe lifts and hops, is not a place on the skin
DEEP_FRAMES = 15             # that heard deep at least, before silence counts as air
LISTED, LOOKED_AT = 30, 400  # --list: the newest probe runs shown, and the newest runs looked through for them
BUSY = 6                     # the CLI's exit code for a rig in use
CLEAR_VIEW, UNLIKE_LEVEL = 0.9, 40      # the limb seen at least this much; a pixel this far off, of 255, shows something else
PHOTO_HALF_M = (0.55, 0.38)  # a session photo is cropped to this around the scan, so whoever else is in the room stays out
SURFACE_BOX_MM = 120.0       # the limb's surface kept within this of the scan's centre
ABOVE_FACE_MM = 40.0         # and below this over the face: the arm stands above it
PHASES = {0: "idle", 1: "plan", 2: "travel", 3: "descend", 4: "settle", 5: "draw", 6: "lift", 7: "touch",
          8: "paused", 9: "latched", 10: "landing"}
ON_SKIN_PHASES = ("descend", "settle", "draw", "lift", "touch")
TEMPLATE = Path(__file__).with_name("scan_report.html")
DISPLAY_NOTE = "Display labels only — not a medical diagnosis"
LABEL_ORDER = ("Bone", "Muscle", "Vessel")
NO_ANATOMY = "block"         # the practice block's site: a band of its gel was labelled "Muscle" (2026-12-30)


def find_run(log_root: Path, run_id: str) -> Path:
    """The run of this id under log_root, or the run directory itself (a simulated run kept somewhere else)."""
    if (Path(run_id) / "bag").is_dir():
        return Path(run_id).resolve()
    for workflow in WORKFLOWS:
        run = log_root / workflow / run_id
        if (run / "bag").is_dir():
            return run
    raise SystemExit(f"scan-report: no ros-draw or ros-touch run {run_id} with a bag/ under {log_root}")


# ---- what to keep, and where it goes on the page (pure, tested) ----

def pick_frames(t: np.ndarray, coupled: np.ndarray, pad_s: float = PAD_S, every_s: float = EVERY_S,
                limit: int = MAX_FRAMES) -> np.ndarray:
    """Indices of the frames on the timeline: every frame within pad_s of a coupled one, a sparse sample elsewhere."""
    t = np.asarray(t, float)
    hot_t = t[np.asarray(coupled, bool)]
    keep = np.zeros(len(t), bool)
    if len(hot_t):                                   # within pad_s of any coupled frame
        k = np.searchsorted(hot_t, t)
        before = np.abs(t - hot_t[np.clip(k - 1, 0, len(hot_t) - 1)])
        after = np.abs(hot_t[np.clip(k, 0, len(hot_t) - 1)] - t)
        keep = np.minimum(before, after) <= pad_s
    sparse = np.zeros(len(t), bool)
    if len(t):
        slot = np.floor((t - t[0]) / every_s).astype(int)
        sparse[np.r_[True, np.diff(slot) > 0]] = True
    out = np.flatnonzero(keep | sparse)
    if len(out) > limit:                             # thin the sparse part first, then the rest
        out = np.flatnonzero(keep) if keep.sum() <= limit else out
        out = out[np.linspace(0, len(out) - 1, min(limit, len(out))).round().astype(int)]
    return np.unique(out)


def display_frame(poses: np.ndarray, coupled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, rows) of the page's frame: centred on the probe's face over the coupled frames (all frames when
    none coupled), at its median height, because the light first touches lift the mean; z up against the beam, x along
    the array levelled. A world point p shows at rows @ (p - centre)."""
    poses = np.asarray(poses, float)
    use = poses[np.asarray(coupled, bool)] if np.any(coupled) else poses
    centre = use[:, :3, 3].mean(0)
    up = -use[:, :3, 2].mean(0)
    up /= np.linalg.norm(up)
    centre = centre + up * np.median((use[:, :3, 3] - centre) @ up)
    x = use[:, :3, 0].mean(0)
    x -= up * (x @ up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(up, [0.0, 1.0, 0.0] if abs(up[1]) < .9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    return centre, np.stack([x, np.cross(up, x), up])


def to_display(points_m, centre, rows) -> np.ndarray:
    """World metres to the page's millimetres."""
    return (np.asarray(points_m, float) - centre) @ rows.T * 1000.0


def image_to_world(pose: np.ndarray, xz_mm) -> np.ndarray:
    """Image-frame (x, z) millimetres (y = 0) to world metres through the frame's pose."""
    xz = np.asarray(xz_mm, float).reshape(-1, 2) / 1000.0
    local = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1], np.ones(len(xz))])
    return (pose @ local.T).T[:, :3]


def pair_by_stamp(stamps_ns: list[int], records: dict[int, object], tolerance_ns: int = 20_000_000) -> list:
    """Each frame's record with the nearest stamp within tolerance, else None (the bone topic shares the
    picture's stamp; a resampled bag may shift it a little)."""
    keys = sorted(records)
    out = []
    for s in stamps_ns:
        k = bisect.bisect_left(keys, s)
        near = [keys[j] for j in (k - 1, k) if 0 <= j < len(keys)]
        best = min(near, key=lambda key: abs(key - s), default=None)
        out.append(records[best] if best is not None and abs(best - s) <= tolerance_ns else None)
    return out


def pack_jpegs(jpegs: list[bytes]) -> tuple[str, list[tuple[int, int]]]:
    """One base64 blob and each picture's (offset, length) in it."""
    blob, spans = bytearray(), []
    for jpg in jpegs:
        spans.append((len(blob), len(jpg)))
        blob += jpg
    return base64.b64encode(bytes(blob)).decode(), spans


def render(template: str, data: dict) -> str:
    """The page: the template with the report's data in its one placeholder. `</` is escaped so no string in the
    data can close the script element that holds it."""
    return template.replace("__REPORT_DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))


def verdict(fractions: np.ndarray, lines: int, referenced: bool, pad_mm: float = 0.0) -> dict:
    """What the contact was worth, in words the kiosk shows first: `grade` is unknown, none, weak or good. Over a gel pad
    the lens's contact is with the pad, which says nothing of the skin."""
    hot = fractions[fractions > 0]
    if not referenced:
        return {"grade": "unknown", "text": "Contact unknown: the run did not start with the probe in air."}
    if not len(hot):
        return {"grade": "none", "text": "No contact: the probe saw only air."}
    typical = float(np.median(hot))
    reach = f"{round(typical * lines)} of {lines} lines"
    if pad_mm:
        return {"grade": "unknown", "text": f"The lens was on the gel pad: typically {reach}. This does not show that the "
                                            "pad was on the skin."}
    if typical < GOOD_SHARE:
        return {"grade": "weak", "text": f"Weak contact: typically {reach} touched. Add gel or press more evenly."}
    return {"grade": "good", "text": f"Good contact: typically {reach} touched."}


def summary(t: np.ndarray, fractions: np.ndarray, lines: int, bones: list, referenced: bool, pad_mm: float = 0.0) -> dict:
    """The readings above the fold."""
    coupled = fractions > 0
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    out = {"frames": int(len(t)), "seconds": round(float(t[-1] - t[0]), 1) if len(t) else 0.0,
           "coupled_frames": int(coupled.sum()), "coupled_s": round(float(coupled.sum() * dt), 1),
           "peak_lines": int(round(float(fractions.max(initial=0.0)) * lines)), "lines": int(lines),
           "bone_frames": int(sum(1 for b in bones if b)), "verdict": verdict(fractions, lines, referenced, pad_mm)}
    return out


def ultrasound_src() -> None:
    """Put tatbot_ultrasound on sys.path for ROS and standalone imports."""
    root = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
    src = str(root / "python" / "tatbot_ultrasound" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def display_labels(frame_lines, head, coupled, settings: dict, picture: dict, fraction: float, pad_mm: float = 0.0
                   ) -> list[dict]:
    """Compact display-only labels for one saved picture, read from under a gel pad when there was one. Empty on air or
    uncoupled frames."""
    if fraction <= 0 or coupled is None or not np.asarray(coupled, bool).any():
        return []
    ultrasound_src()
    try:
        from tatbot_ultrasound import labels
        from tatbot_ultrasound.frame import UltrasoundFrame
    except ImportError:
        return []
    arr = np.asarray(frame_lines)
    if pad_mm and len(arr) != head.lines:                # a flow picture's box is placed from the lens
        return []
    arr, seen = under_pad(arr, _head_for(head, arr), pad_mm)
    frame = UltrasoundFrame(arr, seen, 0, 0, 0, "probe", settings=settings or {})
    found = labels.detect(frame, coupled=np.asarray(coupled, bool), pixel_mm=float(picture["pixel_mm"]))
    return compact_labels(found, picture, pad_mm)


def under_pad(lines, head, pad_mm: float):
    """The lines and head as they would be with the lens on the skin a gel pad covers."""
    if not pad_mm:
        return lines, head
    under = head.below(pad_mm)
    return lines[:, -under.samples:], under


def bones_under_pad(lines, flags, head, pad_mm: float) -> list[list]:
    """Each picture's bone surfaces, traced again from the skin down: the live trace takes the pad for tissue."""
    ultrasound_src()
    from tatbot_ultrasound.bone import trace
    out = []
    for frame, coupled in zip(lines, flags, strict=True):
        if len(frame) != head.lines or coupled is None or not np.any(coupled):
            out.append([])
            continue
        traced = trace(*under_pad(frame, head, pad_mm), coupled)
        out.append([np.round(points + (0.0, pad_mm), 2).tolist() for points in traced.points_mm()])
    return out


def compact_labels(found, picture: dict, pad_mm: float = 0.0) -> list[dict]:
    """JSON rows for one frame: kind, text, pixel (x, z), uv, depth_mm (under the skin, `pad_mm` under the lens)."""
    rows, cols = int(picture["h"]), int(picture["w"])
    pixel_mm, x0, z0 = float(picture["pixel_mm"]), float(picture["x0"]), float(picture["z0"])
    radii = list(getattr(found, "vessel_r_mm", ()) or ())
    vessel_i, out = 0, []
    for item in found.labels:
        x = (item.x_mm - x0) / pixel_mm
        z = (item.z_mm + pad_mm - z0) / pixel_mm
        entry = {"kind": item.kind, "text": item.text, "x": round(float(x), 1), "z": round(float(z), 1),
                 "u": round((x + 0.5) / cols, 4), "v": round((z + 0.5) / rows, 4),
                 "depth_mm": round(float(item.depth_mm), 2), "display_only": True}
        if item.kind == "vessel" and vessel_i < len(radii):
            entry["r_mm"] = round(float(radii[vessel_i]), 2)
            vessel_i += 1
        out.append(entry)
    return out


def label_summary(rows: list[dict]) -> dict:
    """Which display labels the scan showed, and the non-medical note."""
    seen = {str(item.get("text") or "").split()[0] for row in rows for item in row.get("labels") or []}
    return {"labels_present": [name for name in LABEL_ORDER if name in seen], "disclaimer": DISPLAY_NOTE}


# ---- the runs with a scan ----

def recorded(run: Path) -> dict | None:
    """What the metadata of the run's bags says of its probe frames; None without a bag or a frame in it."""
    frames, nanoseconds = 0, 0
    for metadata in run.glob("bag*/metadata.yaml"):
        text = metadata.read_text()
        lines = re.search(r"name: /tatbot/ultrasound/lines\n.*?message_count: (\d+)", text, re.S)
        length = re.search(r"duration:\s+nanoseconds: (\d+)", text)
        if lines and int(lines[1]) and length:
            frames, nanoseconds = frames + int(lines[1]), nanoseconds + int(length[1])
    return {"frames": frames, "seconds": round(nanoseconds / 1e9, 1)} if frames else None


def list_scans(log_root: Path) -> list[dict]:
    """The newest probe runs, newest first: a prepared one's summary, else what its bag says it holds."""
    runs = sorted((run for w in WORKFLOWS for run in (log_root / w).glob("*T*Z-*")), key=lambda run: run.name, reverse=True)
    out = []
    for run in runs[:LOOKED_AT]:
        try:
            scan = {**json.loads((run / "scan" / "summary.json").read_text()), "prepared": True}
        except (OSError, ValueError):
            scan = recorded(run)
        if scan:
            out.append({"run_id": run.name, "workflow": run.parent.name, "prepared": False, **scan})
        if len(out) == LISTED:
            break
    return out


def running(log_root: Path) -> str | None:
    """An arm run that is still going, by its record and its process."""
    for workflow in ARM_WORKFLOWS:
        for run in sorted((log_root / workflow).glob("*T*Z-*"), reverse=True)[:3]:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                meta = json.loads((run / "meta.json").read_text())
                if meta.get("status") == "running" and Path(f"/proc/{int(meta['node']['pid'])}").is_dir():
                    return run.name
    return None


def current(run: Path) -> bool:
    """Whether the run's scan is made, and by this version of the script and its page."""
    with contextlib.suppress(OSError):
        made = (run / "scan" / "summary.json").stat().st_mtime
        return made >= max(Path(__file__).stat().st_mtime, TEMPLATE.stat().st_mtime)
    return False


def newest_draw(log_root: Path) -> Path | None:
    """The newest draw run that recorded the probe. Touch runs are left out: a calibration makes dozens."""
    runs = sorted((log_root / "ros-draw").glob("*T*Z-*"), key=lambda run: run.name, reverse=True)
    return next((run for run in runs[:LOOKED_AT] if recorded(run)), None)


def wait_for_quiet(log_root: Path) -> None:
    idle_since = time.monotonic()
    while time.monotonic() - idle_since < QUIET_S:
        if running(log_root):
            idle_since = time.monotonic()
        time.sleep(POLL_S)


def start_over_on_a_run(log_root: Path) -> None:
    """Give the node back to the arm: once a run begins, this process becomes a new one that waits for it to end."""
    while not running(log_root):
        time.sleep(POLL_S)
    os.execv(sys.executable, [sys.executable, *sys.argv])


# ---- the bag (ROS; on the ros node) ----

class Bag:
    """All a run recorded: each time it was resumed it went on in a bag of its own (bag, bag-2, ...)."""

    def __init__(self, run: Path):
        self.files = sorted(run.glob("bag*/*.mcap"), key=lambda file: (len(file.parent.name), str(file)))

    def read(self, topics):
        for file in self.files:
            yield from self._read(file, topics)

    @staticmethod
    def _read(file: Path, topics):
        import rosbag2_py as rb
        r = rb.SequentialReader()
        r.open(rb.StorageOptions(uri=str(file), storage_id="mcap"), rb.ConverterOptions("", ""))
        types = {t.name: t.type for t in r.get_all_topics_and_types()}
        recorded = [t for t in topics if t in types]
        if not recorded:                              # an empty filter would read every topic
            return
        r.set_filter(rb.StorageFilter(topics=recorded))
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
        while r.has_next():
            topic, data, ts = r.read_next()
            yield topic, deserialize_message(data, get_message(types[topic])), ts


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def read_lines(bag: Bag) -> tuple[list, np.ndarray, list[int], list[dict]]:
    """Raw line frames, their stamps (s and ns) and the geometry records in order."""
    lines, t, ns, geometry = [], [], [], []
    for topic, msg, _ in bag.read(["/tatbot/ultrasound/lines", "/tatbot/ultrasound/geometry"]):
        if topic.endswith("geometry"):
            geometry.append(json.loads(msg.data))
            continue
        lines.append(np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width))
        t.append(stamp_s(msg))
        ns.append(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec)
    if not lines or not geometry:
        raise SystemExit("scan-report: the bag holds no ultrasound lines or geometry (was a probe fitted?)")
    return lines, np.array(t), ns, geometry


def read_bones(bag: Bag) -> dict[int, list]:
    out = {}
    for _, msg, _ in bag.read(["/tatbot/ultrasound/bone"]):
        record = json.loads(msg.data)
        out[int(record["stamp_ns"])] = record.get("surfaces") or []
    return out


def read_deep(bag: Bag, depth_mm: float, under_mm: float = 0.0) -> dict[int, float | None]:
    """By picture, the share of its lines that hear something deep (tatbot_ultrasound.echo.deep_share), from the node's
    own reading of it against the lens as it was in the air when it was dry."""
    from tatbot_ultrasound.echo import deep_share
    out = {}
    for _, msg, _ in bag.read(["/tatbot/ultrasound/profile"]):
        record = json.loads(msg.data)
        out[int(record["stamp_ns"])] = deep_share(record.get("lines"), depth_mm, under_mm, float(record["band_mm"]))
    return out


def read_body(bag: Bag) -> dict[str, np.ndarray]:
    """The person's joints in `world`, from the body observer's turns that come with the overhead's stickers."""
    turns: list[dict] = []
    for _, msg, _ in bag.read(["/tatbot/constellation_overhead"]):
        turns += (json.loads(msg.data).get("body") or {}).get("turns") or []
    if not turns:
        return {}
    ultrasound_src()
    try:
        from tatbot_ultrasound import placement as scan_placement
    except ImportError:
        return {}
    return scan_placement.skeleton_bones(turns)


def tf_buffer(bag: Bag):
    """Every transform in the bag, to look poses up at any stamp it covers."""
    import tf2_ros
    from rclpy.duration import Duration
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=24 * 3600))
    for topic, msg, _ in bag.read(["/tf", "/tf_static"]):
        for tr in msg.transforms:
            (buf.set_transform_static if topic == "/tf_static" else buf.set_transform)(tr, "bag")
    return buf


def poses(buf, frame_id: str, t: np.ndarray, index) -> tuple[np.ndarray, np.ndarray]:
    """world <- frame_id at each of these frames; the frames tf cannot place are dropped."""
    from rclpy.time import Time
    kept, out = [], []
    for i in index:
        sec = int(t[i])
        try:
            tr = buf.lookup_transform("world", frame_id, Time(seconds=sec, nanoseconds=int(round((t[i] - sec) * 1e9))))
        except Exception:      # before the first transform or past the last
            continue
        kept.append(i)
        out.append(matrix(tr.transform))
    return np.array(kept, int), np.array(out).reshape(-1, 4, 4)


def matrix(tf) -> np.ndarray:
    x, y, z, w = tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                 [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                 [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]
    m[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
    return m


def timeline(bag: Bag, t0: float) -> dict:
    """The run's events and its draw phases (each change of op or phase), in seconds from the first frame."""
    events, phases, last = [], [], None
    for topic, msg, ts in bag.read(["/tatbot/events", "/tatbot/draw/_action/feedback"]):
        at = round(ts / 1e9 - t0, 2)
        if topic == "/tatbot/events":
            events.append({"t": at, "kind": msg.kind, "op": msg.op_id, "text": msg.text[:200]})
            continue
        fb = msg.feedback
        if (fb.op_id, fb.phase) != last:
            last = (fb.op_id, fb.phase)
            phases.append({"t": at, "op": fb.op_id, "phase": PHASES.get(fb.phase, str(fb.phase))})
    return {"events": events, "phases": phases}


# ---- the ultrasound ----

def head_of(record: dict):
    from tatbot_ultrasound.geometry import HeadGeometry
    h = record["head"]
    return HeadGeometry(kind=h["kind"], lines=int(h["lines"]), samples=int(h["samples"]), depth_mm=float(h["depth_mm"]),
                        width_mm=float(h.get("width_mm") or 0.0), radius_mm=float(h.get("radius_mm") or 0.0),
                        fov_deg=float(h.get("fov_deg") or 0.0))


def _head_for(head, frame):
    shape = frame.shape
    return head if shape == (head.lines, head.samples) else dataclasses.replace(head, lines=shape[0], samples=shape[1])


def _ref_for(reference, shape):
    if isinstance(reference, dict):
        return reference.get(shape)
    return reference if reference is not None and reference.lines.shape == shape else None


def _converter_for(cache: dict, head, frame):
    shape = frame.shape
    convert = cache.get(shape)
    if convert is None:
        from tatbot_ultrasound.geometry import ScanConverter
        convert = cache[shape] = ScanConverter(_head_for(head, frame), pixel_mm=PIXEL_MM)
    return convert


def in_the_air(deep: list) -> np.ndarray:
    """The frames of a lens in the air by what they hear deep down (`read_deep`): nothing, in a run whose other frames do.
    Gel left on the lens rings as skin does, so ContactWatch calls it coupled wherever it is. Where no frame hears deep, on
    a thin pad or over bone, silence says nothing. A picture the node had no reading of came before its first air."""
    from tatbot_ultrasound.echo import DEEP_SHARE
    share = np.array([np.nan if d is None else d for d in deep], float)
    if np.count_nonzero(share >= 2 * DEEP_SHARE) < DEEP_FRAMES:
        return np.zeros(len(share), bool)
    return ~(share >= DEEP_SHARE)


def coupling(lines: list, head, settings: dict, air: np.ndarray | None = None) -> tuple[np.ndarray, list, object]:
    """Each frame's coupled share and coupled lines, through the probe node's own ContactWatch; and the air
    reference it settled on (None: the run never started in air, so nothing reads as coupled). No frame of `air`
    (`in_the_air`) is coupled, and a run that began with a wet lens takes its reference from them."""
    from tatbot_ultrasound.contact import AirReference, ContactWatch, head_air
    watch = ContactWatch()
    base_key = (settings.get("head"), round(head.depth_mm, 1), settings.get("gain_db"))
    air = np.zeros(len(lines), bool) if air is None else air

    def read() -> tuple[np.ndarray, list]:
        fractions, flags = np.zeros(len(lines)), []
        for i, frame in enumerate(lines):
            reading = watch.feed(frame, (*base_key, frame.shape), head.sample_mm, head.kind)
            on = reading is not None and not air[i]
            flags.append(reading.coupled if on else np.zeros(len(frame), bool))
            fractions[i] = reading.fraction if on else 0.0
        return fractions, flags

    fractions, flags = read()
    if not watch.references and air.sum() >= watch.frames:
        some = [lines[i] for i in np.flatnonzero(air)[np.linspace(0, air.sum() - 1, min(int(air.sum()), 60)).astype(int)]]
        same = [frame for frame in some if frame.shape == some[0].shape]
        key = (*base_key, some[0].shape)
        watch.references[key] = AirReference.from_frames(key, np.stack(same), "asked", head_air(head.kind))
        fractions, flags = read()
    refs = {k[-1]: ref for k, ref in watch.references.items()}
    if not refs:
        return fractions, flags, None
    if len(refs) == 1:
        return fractions, flags, next(iter(refs.values()))
    return fractions, flags, refs


def phantom_coupling(lines: list, t: np.ndarray, phases: list[dict]) -> tuple[np.ndarray, list, dict]:
    """`coupling` for a simulated probe. The phantom has no lens to ring, so ContactWatch never learns its air: a line
    off the skin is blank, and one on it holds echoes. Its skin is an endless plane, which an arm at rest beside the
    page can hang under, so only the phases that reach for the skin count."""
    from tatbot_ultrasound.contact import AirReference
    starts = [p["t"] for p in phases]
    at = np.searchsorted(starts, np.asarray(t) - t[0], side="right") - 1
    flags = [(frame.max(axis=1) > PHANTOM_FLOOR) & bool(k >= 0 and phases[k]["op"] and phases[k]["phase"] in ON_SKIN_PHASES)
             for frame, k in zip(lines, at, strict=True)]
    silent = {shape: AirReference.from_frames(shape, np.zeros((1, *shape), np.uint8), "phantom")
              for shape in {frame.shape for frame in lines}}
    return np.array([on.mean() for on in flags]), flags, silent


def origin(meta: dict, record: dict) -> dict:
    """Where the pictures came from: the run's hardware, the node's picture source, and whether either was simulated
    (None: neither says)."""
    hardware, source = meta.get("hardware"), record.get("source")
    known = [value for value in (hardware, source) if value]
    return {"hardware": hardware, "source": source,
            "simulated": any(v not in ("real", "probe", "mirror") for v in known) if known else None}


def _frame_confidences(lines, flags, reference, frames: list[int]) -> tuple[dict[int, object], dict | None]:
    """Karamalis confidence maps for coupled frames, plus run-level summary for summary.json."""
    from tatbot_ultrasound.confidence import estimate
    from tatbot_ultrasound.echo import echo_lines
    maps = {i: estimate(echo_lines(lines[i], flags[i], _ref_for(reference, lines[i].shape)), flags[i]) for i in frames}
    if not maps:
        return maps, None
    depth_scores = [m.depth_score for m in maps.values()]
    means = [m.mean for m in maps.values()]
    effs = [m.effective_depth for m in maps.values()]
    return maps, {
        "median_depth_score": round(float(np.median(depth_scores)), 3),
        "peak_depth_score": round(float(np.max(depth_scores)), 3),
        "median_mean": round(float(np.median(means)), 3),
        "median_effective_depth": round(float(np.median(effs)), 3),
    }


def _pixel_weights(convert, conf_map, shape: tuple[int, int]) -> np.ndarray:
    """Scan-converted pixel confidence weights in `[0.05, 1.0]` matching `convert(lines).pixels`."""
    up = np.clip(conf_map.upsample(shape) * 255.0, 1.0, 255.0).astype(np.uint8)
    return np.clip(convert(up).pixels.astype(np.float64) / 255.0, 0.05, 1.0)


def _align_drift(frames: list[int], shown_poses: dict, images: dict, weights: dict,
                 low: np.ndarray, voxel: float, shape: tuple[int, int, int]):
    """Pairwise axial Z-drift alignment across multi-frame spots; no-op when fewer than two spots overlap."""
    from tatbot_ultrasound.align import align_spots_z, group_spots
    from tatbot_ultrasound.compound import VolumeGrid
    spot_ids = group_spots([shown_poses[i] for i in frames])
    n_spots = int(spot_ids.max() + 1) if len(spot_ids) and spot_ids.max() >= 0 else 0
    if n_spots < 2:
        return None, {}
    spot_grids = [VolumeGrid(low - voxel / 2, voxel, shape, interpolation="trilinear") for _ in range(n_spots)]
    for k, i in enumerate(frames):
        s = int(spot_ids[k])
        if s >= 0:
            spot_grids[s].add(images[i], shown_poses[i], weights=weights.get(i))
    result = align_spots_z(spot_grids)
    if not result.edges or result.span_mm < 0.05:
        return None, {}
    shifts = {frames[k]: float(result.shifts_m[int(spot_ids[k])]) for k in range(len(frames)) if spot_ids[k] >= 0}
    return result, shifts


def compound(lines, flags, reference, head, shown_poses: dict, *, return_meta: bool = False):
    """The coupled frames' echoes compounded into one trilinear confidence-weighted grid in the page's frame
    (metres), with pairwise axial drift correction across overlapping spots; None without coupled frames."""
    from tatbot_ultrasound.compound import VolumeGrid
    from tatbot_ultrasound.echo import echo_lines
    frames = [i for i in shown_poses if flags[i].any() and _ref_for(reference, lines[i].shape) is not None]
    if reference is None or not frames:
        return (None, None, None) if return_meta else None
    frames = [frames[k] for k in np.unique(np.linspace(0, len(frames) - 1, min(MAX_COMPOUNDED, len(frames))).astype(int))]
    ends_cache = {}

    def _ends(frame):
        if frame.shape not in ends_cache:
            ends_cache[frame.shape] = _head_for(head, frame).sample_points()[:, [0, -1]]
        return ends_cache[frame.shape]

    reach = np.concatenate([image_to_world(shown_poses[i], _ends(lines[i])[flags[i]]) for i in frames])
    low, size = reach.min(0), np.ptp(reach, axis=0) + VOXEL_M
    voxel = max(VOXEL_M, float((np.prod(size) / MAX_VOXELS) ** (1 / 3)))
    shape = tuple(np.ceil(size / voxel).astype(int) + 1)
    conf_maps, conf_summary = _frame_confidences(lines, flags, reference, frames)
    converters, images, weights = {}, {}, {}
    for i in frames:
        convert = _converter_for(converters, head, lines[i])
        image = convert(echo_lines(lines[i], flags[i], _ref_for(reference, lines[i].shape)))
        images[i] = dataclasses.replace(image, mask=image.mask & convert.lines_field(flags[i]))
        weights[i] = _pixel_weights(convert, conf_maps[i], lines[i].shape)
    drift, shifts = _align_drift(frames, shown_poses, images, weights, low, voxel, shape)
    grid = VolumeGrid(low - voxel / 2, voxel, shape, interpolation="trilinear")
    for i in frames:
        pose = shown_poses[i]
        if i in shifts:
            pose = pose.copy()
            pose[2, 3] += shifts[i]
        grid.add(images[i], pose, weights=weights[i])
    return (grid, conf_summary, drift) if return_meta else grid


def wide_places(lines, t, flags, reference, head, world_poses: dict) -> tuple[list[dict], dict[str, bytes], np.ndarray]:
    """Each place the probe tilted on the skin (compound.tilted_places): its frames' echoes averaged into one picture,
    wider than any one of them: what the summary says of them, their PNGs by name, and their frames."""
    import cv2
    ultrasound_src()
    from tatbot_ultrasound.compound import tilted_places, wide_picture
    from tatbot_ultrasound.echo import echo_lines
    placed = np.array(sorted(world_poses))
    if reference is None or not len(placed):
        return [], {}, np.zeros(0, int)
    beams = np.stack([world_poses[i][:3, 2] for i in placed])
    converters, places, files = {}, [], {}
    on_skin = np.array([flags[i].mean() >= ON_SKIN_SHARE and _ref_for(reference, lines[i].shape) is not None
                        for i in placed])
    stretches = tilted_places(np.asarray(t)[placed], on_skin, beams)
    for stretch in stretches:
        frames = [int(i) for i in placed[stretch]]
        images = []
        by_shape: dict[int, list] = {}
        for i in frames:
            convert = _converter_for(converters, head, lines[i])
            image = convert(echo_lines(lines[i], flags[i], _ref_for(reference, lines[i].shape)))
            images.append(dataclasses.replace(image, mask=image.mask & convert.lines_field(flags[i])))
            by_shape.setdefault(len(flags[i]), []).append(flags[i])
        picture = wide_picture(images, [world_poses[i] for i in frames], PIXEL_MM)
        ok, png = cv2.imencode(".png", picture.pixels)
        if not ok:
            continue
        name = f"place-{len(places) + 1}.png"
        files[name] = png.tobytes()
        lines_ever = max(int(np.any(group, axis=0).sum()) for group in by_shape.values())
        places.append({"picture": name, "from_s": round(float(t[frames[0]] - t[0]), 1),
                       "to_s": round(float(t[frames[-1]] - t[0]), 1), "frames": len(frames),
                       "lines_ever": lines_ever, "pixel_mm": PIXEL_MM})
    return places, files, np.concatenate([placed[s] for s in stretches]) if stretches else np.zeros(0, int)


def joined(mean: np.ndarray, reach: int) -> np.ndarray:
    """The volume with each unscanned voxel between two scanned ones at most `reach` apart along j, across the
    pictures, on the straight line between their levels. Nothing is added beyond the outermost pictures."""
    seen, places = np.isfinite(mean), np.arange(mean.shape[1])[None, :, None]
    before = np.maximum.accumulate(np.where(seen, places, -1), axis=1)
    after = np.minimum.accumulate(np.where(seen, places, mean.shape[1])[:, ::-1], axis=1)[:, ::-1]
    i, j, k = np.nonzero(~seen & (before >= 0) & (after < mean.shape[1]) & (after - before <= reach))
    a, b = before[i, j, k], after[i, j, k]
    share = (j - a) / (b - a)
    out = mean.copy()
    out[i, j, k] = (1 - share) * mean[i, a, k] + share * mean[i, b, k]
    return out


def block(shown_poses: dict, frames, depth_mm: float) -> dict | None:
    """Whether the pictures on the skin make a block or one flat slice: how far they span across their plane, and the
    widest gap between neighbours, read at the face and half way down (a fan closes at one and opens at the other)."""
    if not len(frames):
        return None
    poses_ = np.stack([shown_poses[i] for i in frames])
    levels = [np.sort((poses_[:, 1, 3] + poses_[:, 1, 2] * down) * 1000) for down in (0.0, depth_mm / 2000)]
    thick, gap = max(float(np.ptp(y)) for y in levels), max(float(np.diff(y).max(initial=0.0)) for y in levels)
    if thick < FLAT_MM:
        text = "One flat slice, not a 3D block"
    elif gap > FILL_GAP_MM:
        text = f"{thick:.0f} mm thick with gaps up to {gap:.0f} mm between pictures"
    else:
        text = f"A 3D block {thick:.0f} mm thick, pictures at most {gap:.1f} mm apart"
    return {"thick_mm": round(thick, 1), "gap_mm": round(gap, 1), "solid": bool(thick >= FLAT_MM and gap <= FILL_GAP_MM),
            "text": text}


def volume_levels(grid) -> np.ndarray:
    """The grid as bytes `[i, j, k]`: 0 where nothing was scanned, else 1 + the mean echo level (to 254), slices up
    to FILL_GAP_MM apart joined."""
    mean = joined(grid.mean(), int(FILL_GAP_MM / (grid.voxel_m * 1000) + 1e-6))
    return np.where(np.isfinite(mean), 1 + np.clip(np.nan_to_num(mean), 0, 254), 0).astype(np.uint8)


def nrrd(levels_gz: bytes, grid) -> bytes:
    """An NRRD file of the grid's gzipped bytes, x fastest, in the page's frame."""
    edge = grid.voxel_m * 1000
    x, y, z = grid.origin_m * 1000 + edge / 2                    # NRRD's origin is the first voxel's centre
    head = ["NRRD0004", "# tatbot ultrasound echoes: 0 = not scanned, else 1 + mean echo level", "type: uchar",
            "dimension: 3", "space dimension: 3", f"sizes: {' '.join(map(str, grid.shape))}",
            f"space directions: ({edge:.4f},0,0) (0,{edge:.4f},0) (0,0,{edge:.4f})", 'space units: "mm" "mm" "mm"',
            "kinds: domain domain domain", "encoding: gzip", f"space origin: ({x:.4f},{y:.4f},{z:.4f})"]
    return ("\n".join(head) + "\n\n").encode() + levels_gz


def pictures(lines, index, head) -> tuple[list[bytes], dict]:
    """Each picked frame's B-mode picture as JPEG, and where its pixels lie in the image frame."""
    import cv2
    converters, jpegs, frame = {}, [], None
    for i in index:
        image = _converter_for(converters, head, lines[i])(lines[i])
        ok, jpg = cv2.imencode(".jpg", image.pixels, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        jpegs.append(jpg.tobytes() if ok else b"")
        frame = image
    rows, cols = frame.pixels.shape
    x0, x1, z0, z1 = frame.extent_mm()
    return jpegs, {"w": cols, "h": rows, "x0": x0, "x1": x1, "z0": z0, "z1": z1, "pixel_mm": PIXEL_MM}


# ---- the limb's surface ----

def overhead_frames(bag: Bag) -> tuple[dict | None, list, list]:
    info, depth, colour = None, [], []
    for topic, msg, _ in bag.read(["/tatbot/overhead/info", "/tatbot/overhead/depth", "/tatbot/overhead/image"]):
        if topic.endswith("info"):
            info = json.loads(msg.data)
        elif topic.endswith("depth"):
            depth.append((stamp_s(msg), bytes(msg.data)))
        else:
            colour.append((stamp_s(msg), bytes(msg.data)))
    return info, depth, colour


def photo_crop(size: tuple[int, int], k: dict, centre) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the part of an overhead picture kept: PHOTO_HALF_M around the scan's centre."""
    u, v = k["fx"] * centre[0] / centre[2] + k["ppx"], k["fy"] * centre[1] / centre[2] + k["ppy"]
    du, dv = (half * k["fx"] / centre[2] for half in PHOTO_HALF_M)
    return max(0, round(u - du)), max(0, round(v - dv)), min(size[0], round(u + du)), min(size[1], round(v + dv))


def clearest(depths: list, colours: list, info: dict, centre) -> tuple[float, bytes, bytes | None]:
    """How much of the limb around the scan the run's best depth frame saw, that frame, and the picture taken with it."""
    cov, s, depth = max(((coverage(decode_depth(d, info["depth_units_m"]), info["intrinsics"], centre), s, d) for s, d in depths), key=lambda x: x[0])
    near = min(colours, key=lambda c: abs(c[0] - s), default=None)
    return cov, depth, near[1] if near and abs(near[0] - s) < 1.5 else None


def hidden(still: np.ndarray, clear: np.ndarray, k: dict, centre, half_px: int = 40) -> bool:
    """Whether something, most often the arm, lay over the scan's place in `still`: most of it looks unlike the clear view."""
    u, v = (int(k[f] * centre[n] / centre[2] + k[p]) for n, f, p in ((0, "fx", "ppx"), (1, "fy", "ppy")))
    a, b = (im[max(0, v - half_px):v + half_px, max(0, u - half_px):u + half_px].astype(float) for im in (still, clear))
    return a.shape == b.shape and a.size > 0 and float((np.abs(a - b).max(-1) > UNLIKE_LEVEL).mean()) > 0.5


def photos(bag: Bag, run: Path, centre, contact_at_s: float | None) -> list[dict]:
    """The overhead's view of the session, cropped to the scan: at set-up, or the run's clearest view when the arm hid the
    place then, and with the probe on the skin. Each carries the camera that took it, so a point of the scan can be drawn on it."""
    import cv2
    info, depths, colours = overhead_frames(bag)
    if info is None or info.get("frame_id") != "world":            # a world point is drawn through the camera's own frame
        return []
    k, taken = info["intrinsics"], []
    setup = sorted(run.glob("station/prime-*/overhead.jpg"))
    if setup:
        still = setup[-1].read_bytes()
        cov, _, clear = clearest(depths, colours, info, centre) if depths else (0.0, b"", None)
        if clear and cov >= CLEAR_VIEW and hidden(*(cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR) for d in (still, clear)), k, centre):
            still = clear
        taken.append(("setup", still))
    if colours and contact_at_s is not None:
        taken.append(("contact", min(colours, key=lambda c: abs(c[0] - contact_at_s))[1]))
    out = []
    for kind, data in taken:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (k["height"], k["width"]):
            continue
        left, top, right, bottom = photo_crop((k["width"], k["height"]), k, centre)
        if right - left < 50 or bottom - top < 50:                 # the scan lies outside the overhead's view
            continue
        ok, jpg = cv2.imencode(".jpg", image[top:bottom, left:right], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            out.append({"kind": kind, "w": right - left, "h": bottom - top, "fx": k["fx"], "fy": k["fy"],
                        "ppx": k["ppx"] - left, "ppy": k["ppy"] - top, "jpeg": base64.b64encode(jpg.tobytes()).decode()})
    return out


def decode_depth(data: bytes, units_m: float) -> np.ndarray:
    import cv2
    png = data[data.find(b"\x89PNG"):]          # a compressedDepth payload carries a header before its PNG
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) * units_m


def coverage(depth_m: np.ndarray, k: dict, centre: np.ndarray, half_px: int = 40, near_m: float = 0.06) -> float:
    """The share of pixels around the scan's centre whose depth lies near the centre's own: how much of the
    limb the camera saw there, rather than the arm above it."""
    u = int(round(k["fx"] * centre[0] / centre[2] + k["ppx"]))
    v = int(round(k["fy"] * centre[1] / centre[2] + k["ppy"]))
    win = depth_m[max(0, v - half_px):v + half_px, max(0, u - half_px):u + half_px]
    return float(((win > 0.1) & (np.abs(win - centre[2]) < near_m)).mean()) if win.size else 0.0


def surface_points(depth_m: np.ndarray, rgb: np.ndarray | None, k: dict, centre, rows, stride: int = 2):
    """The depth frame's points in the page's frame near the scan, with their colours."""
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    xyz = np.stack([(u - k["ppx"]) / k["fx"] * d, (v - k["ppy"]) / k["fy"] * d, d], -1).reshape(-1, 3)
    ok = d.reshape(-1) > 0.1
    shown = to_display(xyz[ok], centre, rows)
    near = (np.abs(shown[:, 0]) < SURFACE_BOX_MM) & (np.abs(shown[:, 1]) < SURFACE_BOX_MM) & \
           (shown[:, 2] > -SURFACE_BOX_MM - 20) & (shown[:, 2] < ABOVE_FACE_MM)
    colour = None
    if rgb is not None and rgb.shape[:2] == depth_m.shape:
        colour = rgb[::stride, ::stride].reshape(-1, 3)[ok][near]
    return shown[near], colour


def surface(bag: Bag, centre, rows, now: bool) -> dict | None:
    """The limb around the scan from the overhead: the bag's best view of it, or a fresh frame (`now`)."""
    import cv2
    info, depths, colours = overhead_frames(bag)
    if info is None:
        return None
    k = info["intrinsics"]
    if now:
        import time

        from tatbot_bridge import capture
        from tatbot_description import repo_root
        shot = capture.Camera(repo_root(None)).capture(time.time_ns() - 500_000_000, timeout_s=6.0)
        depth, rgb, note = shot["depth_m"].astype(np.float32), shot["image"][:, :, ::-1], "taken after the run"
    else:
        if not depths:
            return None
        cov, data, picture = clearest(depths, colours, info, centre)
        depth = decode_depth(data, info["depth_units_m"])
        rgb, note = None, f"from the run, {cov:.0%} of the limb around the scan in view"
        if picture:
            rgb = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    pts, colour = surface_points(depth, rgb, k, centre, rows)
    near = (np.abs(pts[:, 0]) < 8) & (np.abs(pts[:, 1]) < 8)
    top = float(np.median(pts[near][:, 2])) if near.sum() >= 10 else None
    return {"points": pts, "colour": colour, "note": note, "top_mm": top}


# ---- the report ----

def b64(array, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype).tobytes()).decode()


def _primary_geometry(lines: list, geometry: list[dict]) -> dict:
    """The geometry record whose (lines, samples) matches the most frames, breaking ties by latest."""
    counts: dict[tuple[int, int], int] = {}
    for frame in lines:
        counts[frame.shape] = counts.get(frame.shape, 0) + 1
    return max(
        enumerate(geometry),
        key=lambda pair: (counts.get((int((pair[1].get("head") or {}).get("lines", 0)),
                                      int((pair[1].get("head") or {}).get("samples", 0))), 0), pair[0]),
    )[1]


def _plan_site(program: dict) -> str:
    """Fallback body site from `preparation.scan_plan` when `placement.site` was omitted."""
    plan_id = (program.get("preparation") or {}).get("scan_plan")
    if not plan_id:
        return ""
    ultrasound_src()
    try:
        from tatbot_ultrasound import scan_plan

        root = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
        return scan_plan.site(scan_plan.load(root, str(plan_id)), root)
    except (ImportError, OSError, ValueError, KeyError):
        return ""


def _resolve_body(program: dict, record: dict, run: Path | None, body_bones: dict | None,
                  centre: np.ndarray, rows: np.ndarray) -> dict:
    """Resolve `about["body"]` from simulated ground truth, program placement, run `placement.json`, and skeleton."""
    extra = None
    if run is not None and (run / "placement.json").is_file():
        try:
            loaded = json.loads((run / "placement.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                extra = loaded
        except (OSError, ValueError):
            extra = None
    ultrasound_src()
    try:
        from tatbot_ultrasound import placement as scan_placement

        placed = scan_placement.merge(program, simulated_body=record.get("body"), bones=body_bones,
                                      beam=-rows[2], centre_m=centre, site_fallback=_plan_site(program), extra=extra)
    except ImportError:
        placed = dict(record.get("body") or program.get("placement") or {})
        if extra:
            placed.update(extra)
    return {"site": placed.get("site"), "substrate": program.get("substrate"), "placement": placed or None}


def build(run: Path, surface_now: bool) -> dict[str, bytes]:
    """The scan's files by name, from the run's bag."""
    bag = Bag(run)
    lines, t, ns, geometry = read_lines(bag)
    record = _primary_geometry(lines, geometry)
    phases = timeline(bag, float(t[0]))
    request = run / "imaging.json"
    record["plan"] = json.loads(request.read_text()) if request.is_file() else {}
    trial = run / "comparison.json"
    if trial.is_file():
        from tatbot_ultrasound.comparison import recorded_contact
        record["comparison"] = json.loads(trial.read_text())
        fractions, flags, reference = recorded_contact(record["comparison"], ns, lines)
        record["selection"] = record["comparison"].get("choice")
    elif record.get("source") in ("sim", "fake"):
        fractions, flags, reference = phantom_coupling(lines, t, phases["phases"])
    else:
        head = head_of(record)
        air = in_the_air(pair_by_stamp(ns, read_deep(bag, head.depth_mm, float(record["plan"].get("pad_mm") or 0))))
        fractions, flags, reference = coupling(lines, head, record.get("settings") or {}, air)
    buf, frame_id = tf_buffer(bag), record.get("frame_id", "xarm/ultrasound")
    index = pick_frames(t, fractions > 0)
    # placed: the timeline's frames and every coupled one, which the volume takes
    placed = poses(buf, frame_id, t, np.union1d(index, np.flatnonzero(fractions > 0)))
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").is_file() else {}
    program = json.loads((run / "program.json").read_text()) if (run / "program.json").is_file() else {}
    record["plan"]["cross_plane"] = any(op.get("cross_plane") for op in program.get("ops", []))
    if record["plan"].get("accepted") is False:
        record.pop("selection", None)
    tools = [r.get("tool", {}).get("id") for r in program.get("resources", [])]
    about = {"run_id": run.name, "workflow": run.parent.name, "started": meta.get("started_at"),
             "tool": next((tool for tool in tools if tool), (record.get("settings") or {}).get("model")),
             "scan_plan": str((program.get("preparation") or {}).get("scan_plan") or "")}
    placement = record.get("body") or program.get("placement") or {}      # a simulated body says itself what it is
    about |= {"origin": origin(meta, record), "outcome": meta.get("outcome") or meta.get("status"),
              "body": {"site": placement.get("site"), "substrate": program.get("substrate"), "placement": placement or None}}
    body_bones = read_body(bag)
    from tatbot_ultrasound.acquisition import pad_mm
    bones = (bones_under_pad(lines, flags, head_of(record), pad_mm(record)) if pad_mm(record)
             else pair_by_stamp(ns, read_bones(bag)))
    if placement.get("site") == NO_ANATOMY:
        bones = [None] * len(bones)
    return compose(about, record, lines, t, (fractions, flags, reference), index, dict(zip(placed[0].tolist(), placed[1], strict=True)),
                   bones, phases,
                   lambda centre, rows: surface(bag, centre, rows, surface_now),
                   lambda centre, at_s: photos(bag, run, centre, at_s),
                   about_at=lambda centre, rows: {"body": _resolve_body(program, record, run, body_bones, centre, rows)})


def compose(about: dict, record: dict, lines, t, contact: tuple, index, world_poses: dict, bones: list, phases: dict,
            limb_around, photographed=lambda centre, at_s: [], about_at=lambda centre, rows: {}) -> dict[str, bytes]:
    """The scan's files from its frames, poses and readings; `limb_around(centre, rows)` finds the limb's surface and
    `photographed(centre, at_s)` the session's photos, one of them near the time of the best contact."""
    head, (fractions, flags, reference) = head_of(record), contact
    settings = record.get("settings") or {}
    index = [int(i) for i in index if int(i) in world_poses]
    if not index:
        raise SystemExit("scan-report: tf places none of the probe's frames (no transforms in the bag?)")
    placed = sorted(world_poses)
    centre, rows = display_frame(np.stack([world_poses[i] for i in placed]), fractions[placed] > 0)
    about = {**about, **about_at(centre, rows)}
    on_block = (about.get("body") or {}).get("site") == NO_ANATOMY
    shown = {}
    for i in placed:
        shown[i] = np.eye(4)
        shown[i][:3, :3], shown[i][:3, 3] = rows @ world_poses[i][:3, :3], rows @ (world_poses[i][:3, 3] - centre)
    grid, conf_summary, drift = compound(lines, flags, reference, head, shown, return_meta=True)
    from tatbot_ultrasound import acquisition
    pad = acquisition.pad_mm(record)
    evidence = acquisition.assess(record, head, np.asarray(t), world_poses, lines, flags, phases["phases"])
    # Always retain the evidence pair, even when the timeline is downsampled.
    index = sorted(set(index).union(evidence["pair"].pop("indices", []),
                                    evidence.get("comparison", {}).pop("indices", [])))
    jpegs, picture = pictures(lines, index, head)
    blob, spans = pack_jpegs(jpegs)
    rows_out = []
    for i, span in zip(index, spans, strict=True):
        pose, bone = shown[i], bones[i] or []
        corners = image_to_world(pose, [(picture["x0"], picture["z0"]), (picture["x1"], picture["z0"]),
                                        (picture["x1"], picture["z1"]), (picture["x0"], picture["z1"])])
        marks = [] if on_block else display_labels(lines[i], head, flags[i], settings, picture, float(fractions[i]), pad)
        rows_out.append({"t": round(float(t[i] - t[0]), 3), "span": span, "frac": round(float(fractions[i]), 3),
                         "corners": (corners * 1000).round(1).ravel().tolist(),
                         "face": (pose[:3, 3] * 1000).round(1).tolist(), "beam": pose[:3, 2].round(4).tolist(),
                         "bone": bone, "bone3d": [(image_to_world(pose, s) * 1000).round(1).ravel().tolist() for s in bone],
                         "labels": marks})
    read = {**{k: about[k] for k in ("started", "tool")}, **summary(t, fractions, head.lines, bones, reference is not None, pad),
            **label_summary(rows_out)}
    if "comparison" in evidence:
        result = evidence["comparison"]
        read["verdict"] = {"grade": "unknown" if result["status"] == "inconclusive" else read["verdict"]["grade"],
                           "text": "Tube comparison " + result["status"] + ". " + result.get("reason", "")}
    read["strategy"] = evidence
    read["reasoning"] = acquisition.explanation(evidence, record["head"], settings)
    read["places"], files, scanning = wide_places(lines, t, flags, reference, head, world_poses)
    if len(scanning):                                  # the scan's own contact, not the slow touches before it
        read["verdict"] = verdict(fractions[scanning], head.lines, reference is not None, pad)
    if "comparison" in evidence:
        read["block"] = None
    else:
        read["block"] = block(shown, [i for i in placed if fractions[i] >= ON_SKIN_SHARE], head.depth_mm)
    if conf_summary is not None:
        read["confidence"] = conf_summary
    if drift is not None:
        read["drift"] = drift.as_dict()
    volume = None
    if grid is not None:
        levels = volume_levels(grid)
        packed = gzip.compress(levels.tobytes(order="F"), 6, mtime=0)
        read["area_cm2"] = round(float((levels > 0).any(axis=2).sum()) * (grid.voxel_m * 100) ** 2, 1)
        volume = {"shape": list(grid.shape), "voxel_mm": grid.voxel_m * 1000, "origin_mm": (grid.origin_m * 1000).tolist(),
                  "levels": base64.b64encode(packed).decode()}
        files["volume.nrrd"] = nrrd(packed, grid)
    limb = limb_around(centre, rows)
    fullest = float(t[int(np.argmax(fractions))]) if fractions.max(initial=0.0) > 0 else None
    data = {"schema": "tatbot.scan-report/2", **about, "photos": photographed(centre, fullest),
            "frame": {"centre_m": centre.tolist(), "rows": rows.tolist()}, "head": record["head"], "settings": record.get("settings"),
            "pad_mm": pad, "picture": picture, "summary": read, "frames_blob": blob, "rows": rows_out, "timeline": phases,
            "t_end": float(t[-1] - t[0]), "volume": volume, "disclaimer": DISPLAY_NOTE,
            "surface": None if limb is None else {
                "points": b64(limb["points"], "<f4"), "note": limb["note"], "top_mm": limb["top_mm"],
                "colour": None if limb["colour"] is None else b64(limb["colour"], "u1")}}
    files["report.html"] = render(TEMPLATE.read_text(), data).encode()
    files["summary.json"] = (json.dumps(read, indent=1) + "\n").encode()
    return files


@contextlib.contextmanager
def one_build(run: Path):
    """One build of a run at a time: a second one waits here, then finds the scan made."""
    lock = os.open(run, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def make(run: Path, surface_now: bool) -> int:
    out = run / "scan"
    if current(run) and not surface_now:
        print(f"scan-report: {out} (made before)")
        return 0
    files = build(run, surface_now)
    out.mkdir(exist_ok=True)
    for name, content in files.items():                # summary.json last: it is what marks the scan as prepared
        (out / name).write_bytes(content)
    read = json.loads(files["summary.json"])
    print(f"scan-report: {out} ({sum(map(len, files.values())) / 1e6:.1f} MB): {read['frames']} frames, "
          f"{read['coupled_frames']} coupled; {read['verdict']['text']}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scan_report.py", description=__doc__.split("\n\n")[0])
    p.add_argument("run_id", nargs="?")
    p.add_argument("--list", action="store_true", help="the newest probe runs as JSON, prepared or not")
    p.add_argument("--newest", action="store_true", help="the newest draw run's scan, once the arm is idle")
    p.add_argument("--surface-now", action="store_true",
                   help="the limb's surface from a fresh overhead frame, not the bag's (only while the limb is unmoved)")
    ns = p.parse_args(argv)
    log_root = Path.home() / "tatbot-logs"
    if ns.list:
        print(json.dumps({"scans": list_scans(log_root)}))
        return 0
    if not ns.run_id and not ns.newest:
        p.error("a run id, --newest or --list")
    with contextlib.suppress(OSError):
        os.nice(10)
    if ns.newest:
        signal.signal(signal.SIGINT, signal.SIG_DFL)     # the stack's stop ends it without a traceback
        wait_for_quiet(log_root)
        run = newest_draw(log_root)
        if run is None or current(run):
            return 0
        threading.Thread(target=start_over_on_a_run, args=(log_root,), daemon=True).start()
    else:
        busy = running(log_root)
        if busy:
            print(f"scan-report: {busy} is running on this node; ask again when it ends")
            return BUSY
        run = find_run(log_root, ns.run_id)
    root = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
    sys.path.insert(0, str(root / "python" / "tatbot_ultrasound" / "src"))
    with one_build(run):
        return make(run, ns.surface_now)


if __name__ == "__main__":
    sys.exit(main())
