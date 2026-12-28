"""Bounded, asynchronous raw evidence for wrist interruptions. No control decisions."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import deque
from threading import BoundedSemaphore

import numpy as np


def support(frame):
    """Angular coverage and sensitivity of a quadratic centre estimate to removing a sector."""
    from tatbot_session import gauge

    points = gauge.ring(frame) - frame.c
    axis = np.cross(frame.n, np.eye(3)[np.argmin(np.abs(frame.n))])
    axis /= np.linalg.norm(axis)
    x, y, z = (points @ v * 1000 for v in (axis, np.cross(frame.n, axis), frame.n))
    angles = np.mod(np.arctan2(y, x), 2 * np.pi)
    sector = np.floor(angles * (6 / np.pi)).astype(int) % 12
    counts = np.bincount(sector, minlength=12)
    gap = np.diff(np.r_[np.sort(angles), angles.min() + 2 * np.pi]).max() if len(x) else 2 * np.pi
    design = np.column_stack((x, y, x*x, x*y, y*y, np.ones_like(x)))
    shifts = []
    for i in [-1, *np.flatnonzero(counts)]:
        keep = sector != i
        beta, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        if rank != 6:
            break
        shifts.append(float(beta[-1]))
    complete = len(shifts) == 1 + np.count_nonzero(counts) and len(shifts) > 1
    return {"points": len(x), "counts": counts.tolist(), "sectors_ge10": int(sum(counts >= 10)),
                "largest_gap_deg": float(np.degrees(gap)), "surrounds_tip": bool(gap < np.pi),
                "max_sector_shift_mm": max(abs(v-shifts[0]) for v in shifts[1:]) if complete else None,
                "rms_mm": float(frame.rms * 1000)}


def _json(value):
    return json.dumps(value, default=lambda a: np.asarray(a).tolist(), allow_nan=False)


class Recorder:
    """One per run. Retain at most 16 recent and 32 queued exposures, save at most 256."""
    def __init__(self, ex):
        self.out = ex.run_dir / "depth-events" / str(time.time_ns())
        self.writer = ex._writes
        self.recent = deque(maxlen=16)
        self.seen = deque(maxlen=16)
        self.next_control = time.monotonic() + 30
        self.controls = 0
        self.setup = None
        self.slots = BoundedSemaphore(32)
        self.until = self.saved = self.dropped = self.sequence = 0

    def _seen_exposure(self, role, stamp_key, depth) -> bool:
        has_stamp = any(v is not None for v in stamp_key)
        return any(
            seen_role == role
            and seen_stamp == stamp_key
            and (seen_depth is depth if depth is not None else has_stamp and seen_depth is None)
            for _, seen_role, seen_stamp, seen_depth in self.seen
        )

    def observe(self, job, q, at, stamps, role, op, source):
        now = time.monotonic()
        while self.seen and self.seen[0][0] < now - 2:
            self.seen.popleft()
        while self.recent and self.recent[0][-1]["observed_s"] < now - 2:
            self.recent.popleft()
        stamp = (stamps or [{}])[-1]
        stamp_key = (stamp.get("received_at_ns"), stamp.get("depth_ms"))
        depth = job["depth"]
        if self._seen_exposure(role, stamp_key, depth):
            return
        self.seen.append((now, role, stamp_key, depth))
        self.sequence += 1
        context = {k: job.get(k) for k in ("cal", "used", "base_from_camera", "move_tcp", "tilt", "pen_confirmed")}
        context.update(camera=role, op_id=op, source=source, at=at, timestamps=stamps,
                       observed_s=now, setup_index=self.setup)
        item = (self.sequence, job["bgr"], job["depth"], job["meta"], q, context)
        if now >= self.next_control and self.controls < 16 and now > self.until:
            self.controls += 1
            self.next_control = now + 30
            context["control"] = True
            self._queue(item)
        elif now <= self.until:
            self._queue(item)
        else:
            self.recent.append(item)

    def _queue(self, item):
        if self.saved >= 256 or not self.slots.acquire(blocking=False):
            self.dropped += 1
            return
        try:
            self.writer.submit(self._write, item)
            self.saved += 1
        except RuntimeError:
            self.slots.release()
            self.dropped += 1

    def _write(self, item):
        index, bgr, depth, meta, q, context = item
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            target = self.out / f"{index:06}.npz"
            staged = target.with_suffix(".tmp")
            context["cal_sha256"] = hashlib.sha256(_json(context.get("cal")).encode()).hexdigest()
            with staged.open("wb") as stream:
                np.savez(stream, bgr=bgr, depth_raw=depth, q=q, meta=_json(meta), context=_json(context))
            staged.replace(target)
        except Exception:
            logging.exception("Could not save depth exposure %d", index)
        finally:
            self.slots.release()

    def trigger(self, op, reason, **values):
        self.until = time.monotonic() + 1
        while self.recent:
            item = self.recent.popleft()
            if item[-1]["observed_s"] >= self.until - 3:
                self._queue(item)
        self.writer.submit(self._event, dict(op_id=op, reason=reason, sequence=self.sequence,
                                             utc_ns=time.time_ns(), dropped=self.dropped, **values))

    def _event(self, row):
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            with (self.out / "events.jsonl").open("a") as stream:
                print(_json(row), file=stream)
        except Exception:
            logging.exception("Could not save depth event")


def trigger(ex, *args, **kwargs):
    recorder = getattr(ex, "_depth_evidence", None)
    if recorder is not None:
        try:
            recorder.trigger(*args, **kwargs)
        except Exception:
            logging.exception("Depth event unavailable")


def attach(ex):
    if ex.stack.get("hardware") != "real" or not getattr(ex, "run_dir", None) or not hasattr(ex, "_writes"):
        return None
    recorder = getattr(ex, "_depth_evidence", None)
    if recorder is None or recorder.out.parent.parent != ex.run_dir:
        ex._depth_evidence = recorder = Recorder(ex)
    recorder.setup = (getattr(ex, "page_record", None) or {}).get("setup_index")
    return recorder


def burst(tracker, frames, q, op, source):
    if recorder := getattr(tracker, "_evidence", None):
        for i, raw in enumerate(frames.raw_depth):
            job = {"depth": raw, "bgr": frames.colors[i], "meta": frames.meta, "cal": tracker.cal}
            recorder.observe(job, q, None, frames.timestamps[i:i+1], tracker._session_role, op, source)
