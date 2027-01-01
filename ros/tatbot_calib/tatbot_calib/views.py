"""Page-point views: frames of page points taken before a draw and again after it so callers can pair and difference them.

A view holds the pen over a page point the way a close-up hold does (camera.py flies it). Every wrist D405 the arm
carries grabs `frames` frames there and its per-pixel median is kept, as v<NN>-<role>.png. Without `--points`, the
wrist cameras take one view where the arm stands.

When aiming by a recorded page, the after capture names the run whose page the before capture used
(views.json's `page_run`).

The overhead D555 is a view of its own, overhead.png: the median of `frames` exposures from its owner's capture over
the bus (tatbot_bridge.capture), each newer than the last. It is taken before any hold, with the arm where it stands
(at rest, once a capture has woken it), so the arm hides the same part of the table before and after; it moves
nothing and sees every mount at about 0.86 px/mm, enough for a cell's mean change, never a line.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

WORKFLOWS = ("ros-draw", "ros-touch")   # the runs that leave a page set-up (page.json with `used`)
OVERHEAD = "overhead.png"
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")


def name(index: int, role: str) -> str:
    return f"v{index:02d}-{role}.png"


def points_mm(text: str, flag: str = "--points") -> list[tuple[float, float]]:
    """Page points `x,y;x,y` in mm (the page frame: about the page centre, x right, y toward the print's top)."""
    out = []
    for item in filter(None, (part.strip() for part in text.split(";"))):
        x, sep, y = item.partition(",")
        if not sep:
            raise ValueError(f"{flag}: expected x,y in mm, got {item!r}")
        out.append((float(x), float(y)))
    if not np.all(np.isfinite(np.asarray(out, float))):
        raise ValueError(f"{flag}: every coordinate must be finite")
    return out


def page_run(log_root: Path, run: str = "") -> Path:
    """The run whose page set-up the views aim by: `run` (a ros-draw or ros-touch run id), else the newest of
    either with a finished set-up."""
    roots = [Path(log_root).expanduser() / workflow for workflow in WORKFLOWS]
    if run:
        found = [root / run for root in roots if (root / run / "page.json").is_file()]
        if not found:
            raise ValueError(f"no ros-draw or ros-touch run {run} with a page set-up under {log_root}")
        return found[0]
    runs = sorted((p for root in roots for p in root.glob("2*")
                   if (p / "page.json").is_file() and "used" in json.loads((p / "page.json").read_text())),
                  key=lambda p: p.name)
    if not runs:
        raise ValueError(f"no run under {log_root} has a page set-up: set one up first (tatbot ros touch)")
    return runs[-1]


def page_record(run: Path) -> tuple[np.ndarray, dict]:
    """base_from_page of a run's finished set-up, and its record."""
    page = json.loads((run / "page.json").read_text())
    if "used" not in page:
        raise ValueError(f"{run.name}: its page set-up never finished, so there is no page to aim by")
    return np.array(page["used"], dtype=float), page


def heading(page: dict, fk_now: np.ndarray) -> np.ndarray:
    """The tcp pose a hold keeps its wrist turned as: the set-up's first gauge hold or touch, else where it stands."""
    rows = page.get("gauge") or page.get("touches") or []
    return np.array(rows[0]["tcp"], float) if rows else np.asarray(fk_now, float)


def take(cameras: dict, index: int, q, tcp, frames: int, out_dir: Path) -> dict:
    """View `index` where the arm stands (joints `q`, tcp pose `tcp`): each camera's median frame, and for a camera
    opened with depth every frame's depth too, v<NN>-<role>.npz as the inspections keep theirs, and the whole burst
    as v<NN>-<role>-<NNNN>.npz. Its record for views.json."""
    import cv2

    q, names = np.asarray(q, float), []
    for role, cam in cameras.items():
        colors, _ = cam.grab_both(frames)
        frame = out_dir / name(index, role)
        cv2.imwrite(str(frame), np.median(np.stack(colors), axis=0).astype(np.uint8))
        names.append(frame.name)
        if not cam.raw_depth:
            continue
        meta = json.dumps(cam.depth_metadata)
        np.savez_compressed(frame.with_suffix(".npz"), depth_raw=cam.raw_depth[0], q=q, meta=meta)
        for i, raw in enumerate(cam.raw_depth):
            np.savez(out_dir / f"v{index:02d}-{role}-{i:04}.npz", depth_raw=raw, bgr=colors[i], q=q, meta=meta,
                     stamps=json.dumps(cam.capture_timestamps[i:i + 1]))
    return {"view": index, "names": names, "q": q.tolist(), "base_from_tcp": np.asarray(tcp, float).tolist()}


def overhead(camera, frames: int, *, out_dir: Path, depth=False) -> dict:
    """`frames` overhead exposures, each newer than the last (camera.capture(after_ns), tatbot_bridge.capture), their
    per-pixel median written as overhead.png; returns its record: the exposures' stamps and the owner's optics."""
    import cv2

    after, images, stamps, metadata = time.time_ns(), [], [], {}
    for _ in range(frames):
        shot = camera.capture(after)
        images.append(np.asarray(shot["image"]))
        if depth:
            if shot.get("depth_m") is None:
                raise RuntimeError("no paired overhead depth")
            np.savez(out_dir / f"overhead-{len(stamps):04}.npz", depth_m=shot["depth_sent_m"], bgr=images[-1],
                     meta=json.dumps({"color": shot["metadata"], "depth": shot["depth_metadata"]}),
                     stamps=json.dumps([{"stamp_ns": int(shot["stamp_ns"])}]))
        stamps.append(int(shot["stamp_ns"]))
        metadata, after = shot["metadata"], int(shot["stamp_ns"]) + 1
    cv2.imwrite(str(out_dir / OVERHEAD), np.median(np.stack(images), axis=0).astype(np.uint8))
    optics = (metadata.get("attributes") or {}).get("intrinsics")
    return {"name": OVERHEAD, "stamps_ns": stamps, "intrinsics": json.loads(optics) if optics else None}
